# Mixed Precision Architecture v1 (`F32` / `Bf16` / `F16`)

`fast-audio` supports strict IEEE FP32 execution and explicit mixed-precision execution (`Bf16`,
`F16`, and `TF32`) under a single, non-ambiguous type and storage contract.

## 1. Zero-Overhead Strict FP32 Invariant

- `Tensor` (48 bytes on 64-bit hosts) and `cuda::DeviceTensor` (40 bytes) remain strictly `DType::F32`
  and preserve their exact size ceilings and zero-dispatch-overhead execution paths (`cpu::Tape`,
  `cuda::Tape`, and all FP32 inference/training plans).
- `cpu::Tape` and `cuda::Tape` reject non-`F32` graphs or bindings with a clear `Error::Unsupported`
  directing callers to `cpu::TypedTape` / `cuda::TypedTape`.

## 2. Unified Typed Storage, Views, and Frozen Inference Weights

| Layer | Strict FP32 | BFloat16 | IEEE Float16 | Unified Floating-Point Enum |
| --- | --- | --- | --- | --- |
| CPU Storage | `Tensor` | `Bf16Tensor` | `F16Tensor` | `TypedTensor` |
| CPU Borrowed Views | `TensorView` / `Mut` | `Bf16View` / `Mut` | `F16View` / `Mut` | `TypedView` / `Mut` |
| CUDA Storage | `DeviceTensor` (40B) | `DeviceBf16Tensor` (40B) | `DeviceF16Tensor` (40B) | `DeviceTypedTensor` |
| CUDA Borrowed Views | `DeviceView` / `Mut` | `DeviceBf16View` / `Mut` | `DeviceF16View` / `Mut` | `DeviceTypedView` / `Mut` |

- All storage types implement the sealed `Trackable` trait (`shape(&self) -> &Shape`,
  `dtype(&self) -> DType`), so `Tracked<T>`, `Shared<T>`, `SavedValue<T>`, and `SavedRead<T>` work
  uniformly across strict FP32 and mixed precision.
- `FrozenWeight<T>` (`WeightLayout::{RowMajor, ColMajor, ChannelsLast, Packed(u32)}`) wraps
  immutable inference parameters in `Arc<T>` with zero `RwLock` acquisition and zero `Tracked`
  generation checks (`FrozenWeight::from_tracked`, `FrozenWeight::from_shared`).

## 3. Explicit `Cast` Semantics (No Implicit Casts)

- Every `autograd::Value` carries an immutable `DType` (`Builder::dtype`, `Program::dtype`),
  defaulting to `DType::F32` for `Builder::leaf` and set explicitly via `Builder::leaf_typed`.
- Multi-input compute builders (`binary`, `matmul`, `bmm`, `sdpa`, `conv*`, `cat`) **require exact
  operand dtype equality** and fail at graph construction time if dtypes differ. No hidden or
  implicit dtype promotion occurs.
- Spectral transforms (`stft`, `centered_stft`, `istft`) require explicit `DType::F32` inputs to
  protect phase and overlap-add accuracy in audio workloads.
- `Builder::cast(value, dst)` inserts an explicit `Operation::Cast(CastSpec)` node:
  - Supports all 9 pairs of `{F32, Bf16, F16} × {F32, Bf16, F16}` across contiguous and arbitrary
    signed-stride layouts.
  - Uses exact round-to-nearest-even (RNE) semantics (with runtime AVX2 contiguous fast paths for
    `F32 <-> Bf16` on x86_64 CPUs, and 128-bit `float4`/`uint4` 8-element vectorized kernels on
    CUDA GPUs).
  - Local VJP (`CastBackward`) is payload-free (`input_required() == false`, zero saved activations)
    and accumulates in FP32 before rounding when `GradientMode::Accumulate` is requested.

## 4. Mixed-Precision `TypedTape` Execution & Accounting

- `cpu::TypedTape` and `cuda::TypedTape` share `autograd::engine::Core`:
  - `F32` nodes execute directly through native FP32 plans with zero cast scratch.
  - `Cast` nodes execute directly through `CastPlan` / `CastBackward`.
  - On CUDA, contiguous `Bf16` `Matmul` (Tensor Core GEMM) and `Norm` (`LayerNorm`/`RmsNorm`) run
    natively in BF16 without FP32 promotion scratch; `A2–A6` extend native Tensor Core dispatch to
    `cublasLt` epilogues/GEMV, cuDNN v9 Convolutions, `cp.async` FlashAttention-2, BF16 NVRTC
    fusion + FP32-master AdamW, and full IEEE `FP16` Tensor Cores + `CudaGradScaler`.
  - Any remaining `Bf16`/`F16` operator or non-contiguous view uses preallocated FP32 conversion
    scratch owned by the prepared plan: **zero hot-path allocations** and **full CUDA Graph capture
    safety** (`cuda::TypedTape::step_captured` / `step_scalar_captured`).
- `tape.resources()` accounts exact `shape.len() * dtype.byte_size()` for activations, gradients,
  edge scratch, and scalar seeds, and keys activation liveness reuse on `(Shape, DType)`.
