---
mode: maintenance
generated_at: 2026-10-20
---

## Summary

Checked host/device storage and prepared CPU/CUDA operators with explicit output ownership.

## Task Guide

| Task | Domain | Target | Also Check |
| --- | --- | --- | --- |
| Change shape validation or tensor storage | Storage | `tensor.rs`, `dtype.rs`, `layout.rs`, `view.rs`, `spec.rs` | `cast.rs`, `copy.rs`, `cpu.rs`, `cuda.rs`, `../docs/tensor-layout-v1.md`, `../docs/mixed-precision-v1.md`, relevant tests |
| Change explicit floating-point Cast or mixed-precision storage | Mixed precision | `dtype.rs`, `cast.rs`, `view.rs`, `storage.rs`, `autograd/typed_host.rs` | `cuda/cast.rs`, `cuda/typed_tape.rs`, `../native/cast.cu`, `../docs/mixed-precision-v1.md`, `../tests/mixed_precision.rs`, `../tests/mixed_precision_cuda.rs`, `../tests/a5_mixed_cpu.rs` |
| Change tracked/shared ownership or saved payload access | Training storage | `storage.rs`, `error.rs` | `../docs/storage-versions-v1.md`, `../docs/saved-values-v1.md`, `tensor.rs`, `cuda.rs`, `../tests/storage.rs`, `../tests/saved.rs` |
| Change view adjoints or gradient accumulation | Gradients | `adjoint.rs`, `cuda/adjoint.rs` | `copy.rs`, `layout.rs`, `../native/view_backward.cu`, `../docs/view-backward-v1.md`, `../tests/adjoint.rs` |
| Change general unary/binary math or broadcasting | Tensor algebra | `pointwise.rs`, `simd_math.rs`, `cuda/pointwise.rs` | `layout.rs`, `view.rs`, `../native/pointwise.cu`, `../docs/pointwise-v1.md`, `../tests/pointwise.rs` |
| Change Complex64 audio primitives or local VJPs | Audio / Gradients | `complex.rs`, `dtype.rs`, `view.rs`, `cuda/{aux,complex}.rs` | `layout.rs`, `storage.rs`, `../native/complex.{h,cu}`, `../tests/complex_cpu.rs`, `../tests/complex_cuda.rs` |
| Change typed Embedding, IndexSelect, Gather or ScatterAdd | Indexing / Gradients | `indexing.rs`, `embedding.rs`, `cuda/indexing.rs` | `dtype.rs`, `storage.rs`, `../native/indexing.{h,cu}`, `../docs/indexing-v1.md`, `../tests/indexing_{cpu,cuda}.rs` |
| Change unary/binary local VJPs or broadcast contraction | Gradients | `pointwise_backward.rs`, `cuda/pointwise_backward.rs` | `pointwise.rs`, `reduce.rs`, `storage.rs`, `../docs/pointwise-backward-v1.md`, independent CPU/CUDA gradient tests |
| Change general Sum/Mean/Max/Min/LogSumExp or local derivatives | Reductions | `reduce.rs`, `cuda/reduce.rs` | `copy.rs`, `layout.rs`, `../native/reduce.cu`, `../docs/reduction-v1.md`, `../tests/reduce.rs`, `../tests/reduce_cuda.rs`, `../tests/norm.rs`, `../tests/norm_cuda.rs` |
| Change LayerNorm/RmsNorm/GroupNorm or Softmax/LogSoftmax | Numerical blocks / Gradients | `norm.rs`, `softmax.rs`, `cuda/norm.rs`, `cuda/softmax.rs` | `../native/norm.cu`, `../native/softmax.cu`, `../docs/norm-v1.md`, `../docs/softmax-v1.md`, `../tests/norm.rs`, `../tests/norm_cuda.rs` |
| Change broadcast batched matmul, Flash SDPA, masked/packed SDPA or extended RoPE | Sequence / Dense algebra | `bmm.rs`, `sdpa.rs`, `sdpa_masked.rs`, `rope.rs`, `step_ctrl.rs`, `cuda/{bmm,sdpa,sdpa_masked,audio_ops,aux}.rs` | `../native/{bmm,sdpa,sdpa_masked,rope_b3}.{h,cu}`, `../docs/bmm-v1.md`, `../docs/sdpa-v1.md`, `../docs/attention-mask-rope-v1.md`, `../tests/bmm_sdpa*.rs`, `../tests/b3_attention_rope_*.rs` |
| Change strided matrix multiplication or either local VJP | Dense algebra / Gradients | `matmul.rs`, `cuda/matmul.rs` | `../native/mkl.c`, `../native/matmul.cu`, `../docs/matmul-v1.md`, independent matrix/training oracles and explicit workspace/ownership checks |
| Change strided 1D/2D or transposed convolution or either local VJP | Spatial / Gradients | `conv.rs`, `cuda/conv.rs`, `spec.rs` | `../native/conv_backward.cu`, `../native/conv_backward.h`, `../docs/conv-backward-v1.md`, `../tests/conv_backward.rs`, `../tests/conv_transpose_structural.rs`, `../tests/conv_transpose_structural_cuda.rs` |
| Change differentiable Pad or Cat structural primitives | Tensor algebra / Gradients | `structural.rs`, `cuda/structural.rs` | `../native/structural.cu`, `../native/structural.h`, `../docs/structural-v1.md`, `../tests/conv_transpose_structural.rs`, `../tests/conv_transpose_structural_cuda.rs` |
| Change strided STFT/CenteredSTFT/iSTFT or local VJPs | Audio / Gradients | `stft.rs`, `cuda/stft.rs`, `spec.rs` | `../native/stft_backward.cu`, `../native/stft_backward.h`, `../docs/stft-backward-v1.md`, `../tests/stft_backward.rs`, `../tests/stft_backward_cuda.rs`, `../tools/check_stft_backward.py` |
| Change native reverse-mode programs, tapes, SGD, AdamW or checkpoints | Training | `autograd.rs`, `autograd/CODEMAP.md`, `optim.rs` | `storage.rs`, `cuda/tape.rs`, `../native/training.cu`, `../docs/autodiff-v1.md`, `../docs/optim-v1.md`, `../tests/optim.rs`, `../tests/optim_cuda.rs` |
| Optimize CPU GEMM, convolution or FFT | Intel | `cpu.rs`, `onednn.rs` | `../native/onednn.cpp`, `../native/mkl.c`, workloads and tests |
| Change CUDA ownership, stream execution or timing | NVIDIA | `cuda.rs` | `../native/cuda.cu`, `../tests/` |
| Change GRU equations, layout or prepared parameters | Sequence | `gru.rs`, `cpu.rs`, `cuda.rs` | `../native/gru.cu`, `../tests/gru.rs`, actual GTCRN captures |
| Change spatial forward/transpose convolution | Spatial | `conv2d.rs`, `onednn.rs`, `cuda/CODEMAP.md` | Native adapters, `../tests/conv2d.rs` and actual model layers |
| Change explicit spectral windows | Audio | `spec.rs`, `cpu.rs`, `cuda.rs` | `../tests/window.rs`, exact GTCRN coefficients and inverse NOLA |
| Change graph validation, lifetime or tensor transforms | Graph | `graph.rs`, `graph/CODEMAP.md`, `cuda/graph.rs` | `../native/tensor_ops.cu`, `../tests/graph.rs`, architecture contract |
| Change complete GTCRN lowering or weight folding | Model | `models/CODEMAP.md` | Immutable upstream source, complete model traces and waveform checker |
| Change benchmark CLI/workload execution | Measurement | `bin/CODEMAP.md` | `../tools/compare_torch.py` and workload schema |

## Subdirectories

| Dir | Domain | Depends On | Purpose |
| --- | --- | --- | --- |
| [bin/](bin/CODEMAP.md) | Measurement | Public library API; serde | Standalone benchmark and output serialization |
| [cuda/](cuda/CODEMAP.md) | NVIDIA | Parent CUDA session/storage API; cuDNN | Prepared tensor, gradient, spatial and graph plans sharing parent session/storage ownership |
| [graph/](graph/CODEMAP.md) | Graph / addressing | Shared graph descriptors; public CPU plans | Prepared CPU graph backend, tensor kernels and shared coalesced/32-bit mapping preparation |
| [models/](models/CODEMAP.md) | Model | Public graph and primitive contracts | Architecture adapters for complete native inference |
| [autograd/](autograd/CODEMAP.md) | Training | Shared owners/layouts and verified local plans | Prepared forward/reverse/update execution and CPU adapter, with CUDA supplied by the sibling backend |

## Files

| File | Domain | Deps | Function |
| --- | --- | --- | --- |
| `lib.rs` | — | → `../tests/`, `bin/` | Module routing and public type re-exports |
| `error.rs` | Storage | ← storage identity/version types | Argument/allocation/capability/native and structured mutation/identity/exhaustion/borrow errors, status handling and integer limits |
| `storage.rs` | Training / Inference storage | ← owned host/device tensors and layouts | Opt-in identities/generations (`Tracked`, `Shared`, `SavedValue`, `SavedRead`), zero-lock `FrozenWeight`/`WeightLayout`, nonblocking guards, checked versioned writers and poison recovery across `F32`/`Bf16`/`F16`/auxiliary/complex `TypedTensor` storage |
| `dtype.rs` | Storage / Mixed precision | ← `tensor.rs`, `view.rs`, `layout.rs` | `DType`, `PrecisionPolicy`, exact IEEE RNE `F32 <-> Bf16`/`F16` converters, owned `Bf16`/`F16`/`U32`/`Bool`/`Complex64` tensors, `TypedTensor` and `IndexTensor` |
| `cast.rs` | Mixed precision / Gradients | ← `dtype.rs`, `view.rs`, `layout.rs`, `adjoint.rs` | Explicit floating-point `CastSpec`, CPU `CastPlan` (runtime AVX2 `F32 <-> Bf16` Overwrite/Accumulate & `bf16_to_bf16_accumulate` fast paths + arbitrary signed-stride traversal), `bf16_sgd_update_avx2` and payload-free `CastBackward` across all 9 `{F32, Bf16, F16}` pairs |
| `autograd.rs` | Training topology / API | ← layouts, shapes, `DType`, primitive specs and shared owners; → `autograd/`, CPU/CUDA tapes | Branded checked typed DAG (`leaf_typed`, explicit `cast`, no implicit casts), metadata/detach views, forward/gradient reachability, bindings, seeds, guarded outputs, gradient validity and resource API |
| `tensor.rs` | Storage | ← layout/view contracts | Initialized dense host tensors, scalar/empty-aware bounded shapes, borrowed view binding and matmul dimensions |
| `layout.rs` | Geometry / Storage | ← `Shape` | Signed strides, cached reachable spans/injectivity, arbitrary-rank permutation/slice/broadcast and no-copy chunk reshape |
| `view.rs` | Storage | ← `Layout`, initialized slices | Shared/exclusive borrowed views for FP32, half, auxiliary and Complex64 storage, checked bindings, exact logical iteration, proved unique mutable references and zero-copy Complex64 trailing-pair views |
| `complex.rs` | Audio / Gradients | ← `dtype.rs`, `view.rs`, `layout.rs`, pointwise broadcast geometry | Prepared CPU Complex64 conjugate, broadcast binary, epsilon-stabilized magnitude and local VJP plans with runtime AVX2+FMA contiguous/NT-store & spectral-broadcast fast paths plus arbitrary signed-stride traversal |
| `indexing.rs` | Indexing / Gradients | ← `dtype.rs`, `view.rs`, `layout.rs`, `adjoint.rs` | Prepared CPU `Embedding`, `IndexSelect`, `Gather` and deterministic `ScatterAdd` (`F32`/`Bf16`/`F16` values, `I64`/`U32` indices) with AVX2+FMA row accumulation, zero-heap stack-CSR single-pass AVX2+NT `index_select_bwd_f32_csr_avx2`, scratch binning, NT-store fast paths and exact local VJPs |
| `embedding.rs` | Indexing / Audio | ← `tensor.rs`, `dtype.rs`, `indexing.rs` | FP32 & typed embedding specifications (`EmbeddingSpec`), AVX2 `_MM_HINT_T0` prefetch / `copy_nonoverlapping` row-gather kernels and legacy standalone CPU embedding helpers |
| `copy.rs` | Data movement | ← layout/view contracts; → copy/adjoint plans | Shared immutable coalesced mappings, proved copy destinations and allocation-free row copy/add kernels with exact rebinding checks |
| `adjoint.rs` | Gradients | ← layouts/mapping/views; → CPU and CUDA adjoints | Explicit gradient modes/strategies, analytical broadcasts, bounded ordered index tables, interval coverage proof, fixed CPU lane trees and resource metadata |
| `pointwise.rs` | Tensor algebra | ← layouts/borrowed views, `simd_math.rs`, `../native/mkl.c` (mkl); → CPU/CUDA plans | Explicit broadcast inference, output-ordered normalized/coalesced geometry, twelve stable/bit-defined unary and four binary operations, runtime AVX2+FMA SIMD fast paths (including 2D 8x8 transpose and strided tiles), optional single-threaded oneMKL VML (`VML_HA`) contiguous fast paths, dense/broadcast CPU rows and signed-stride traversal |
| `simd_math.rs` | Tensor algebra / SIMD | ← `pointwise.rs`, `embedding.rs`; → `pointwise.rs`, `pointwise_backward.rs`, `autograd/fusion.rs` | Pure-Rust runtime-dispatched x86_64 AVX2+FMA 8-wide SIMD math (`exp256_ps` Estrin, zero-division `log256_ps`, `sigmoid256_ps`, `silu256_ps`, `tanh256_ps`, `softplus256_ps`), NT-streaming contiguous unary/binary loops, cache-blocked 8x8 2D transpose, strided/maskstore-stride-2 tiles, and unary backward kernels |
| `pointwise_backward.rs` | Gradients | ← pointwise/reduction/layout/view contracts; → CPU/CUDA local VJPs | Operand selection, selective dependencies, ordered broadcast contraction, stable derivatives and exact empty/bit rules; CPU preselects operation/strategy kernels with mode-hoisted slice/VML rows and bit-exact chunked 1D/2D contraction |
| `reduce.rs` | Reductions / Gradients | ← shapes/layouts/mapping/borrowed views; → CPU/CUDA plans | Explicit `Sum`/`Mean`/`Max`/`Min`/`LogSumExp` and empty/NaN/inf/tie rules, ordered coalesced mappings, fixed lane trees and MKL VML `vmsExp` fast paths |
| `norm.rs` | Numerical blocks / Gradients | ← shapes/layouts/views; → CPU/CUDA plans | Parameter-free strided `LayerNorm` and `RmsNorm` forward and local VJPs with runtime AVX2+FMA contiguous row kernels (`GroupNorm` composed via `Builder::group_norm`) |
| `softmax.rs` | Numerical blocks / Gradients | ← shapes/layouts/views; → CPU/CUDA plans | Arbitrary-axis strided numerically stable `Softmax` and `LogSoftmax` forward and local VJPs (`run` and stateless `run_from_output`) with runtime AVX2+FMA Cody-Waite `exp256_ps`, zero-allocation `.bss` forward-probability cache (`SOFTMAX_FWD_CACHE`), MKL VML `vmsExp` and 8-way accumulators |
| `loss.rs` | Training losses | ← `tensor.rs`, `dtype.rs`, `softmax.rs`, gradient modes; → CPU and CUDA loss plans | Cross-entropy geometry, ignore indices, label smoothing, shifted mean loss, AVX2/FMA row operations and destination reuse in the overwrite VJP |
| `matmul.rs` | Dense algebra / Gradients | ← layouts/borrowed views, CPU and gradient contracts; → CPU/CUDA plans | Rank-two forward/either-operand VJPs, exact geometry and selective payloads, transpose/leading-dimension routing, bounded MKL packing, zero/accumulation rules and resource queries |
| `bmm.rs` | Dense algebra / Gradients | ← layouts/borrowed views, CPU/MKL contracts; → CPU/CUDA plans | Arbitrary-rank (`rank >= 2`) broadcast batched matrix multiplication (`BmmSpec`, `BatchedMatmulPlan`, `BatchedMatmulBackward`) with `Collapsed2d` single-GEMM fast path and zero-atomic broadcast contraction |
| `sdpa.rs` | Sequence / Gradients | ← layouts/borrowed views, MKL VML; → CPU/CUDA plans | `SdpaSpec` & `SdpaMask` (`None`/`Causal`/`SlidingWindow`/`StreamingChunk`/`PackedCuSeqlens`/`BoolMask`/`AdditiveBias`), strict-FP32 O(T)-memory Flash-style `SdpaPlan`/`SdpaBackward` supporting MHA/GQA (`H % H_kv == 0`), causal masking, arbitrary signed-stride 4D views, runtime AVX2+FMA `exp256_ps`/dots/axpy, `.bss` backward-tile cache and selective `dV` saves |
| `sdpa_masked.rs` | Sequence / Attention / Gradients | ← `sdpa.rs`, `step_ctrl.rs`, `dtype.rs`, `view.rs`; → `cpu.rs`, `autograd/typed_host.rs` | Prepared CPU `MaskedSdpaPlan` & `MaskedSdpaBackward` (`F32`/`Bf16`/`F16`) for all 7 `SdpaMask` variants (including differentiable `dBias`), `BR=48, BC=64` Flash tiling, 4×-unrolled `6×16` AVX2+FMA GEMM microkernels (or MKL SGEMM), 8×8 AVX2 per-head K/V pre-transpose, exact block skipping, zero-NaN all-masked rows and fused 5-GEMM `run_all` using saved forward `LSE` + `o_f32` |
| `rope.rs` | Sequence / Attention / Gradients | ← `step_ctrl.rs`, `dtype.rs`, `view.rs`, `layout.rs`; → `cpu.rs`, `cuda/audio_ops.rs`, `autograd/typed_host.rs` | `RopeSpec`, `RopeLayout` (`HalfSplit`/`Interleaved`), `RopeScaling` (`None`/`Linear`/`NtkAware`/`Yarn` + `mscale`), packed `cu_seqlens` with sentinel padded-tail zeroing, dynamic `pos_offset` / `StepControlBlock` angle-addition shift identity, and AVX2+FMA(+F16C) `RopePlan`/`RopeBackward` (`F32`) & `TypedRopePlan`/`TypedRopeBackward` (`F32`/`Bf16`/`F16`) |
| `step_ctrl.rs` | Runtime metadata | — | Unified 64-byte `#[repr(C, align(64))] StepControlBlock` (`pos_offset`, `kv_len`, `active_batch`, `active_tokens`, `num_segments`, `pad_sentinel`, `step`) shared across CPU and CUDA for zero-recapture CUDA Graph dynamic metadata |
| `conv.rs` | Spatial / Gradients | ← `spec.rs`, `conv2d.rs`, `matmul.rs`, layouts/borrowed views, CPU and gradient contracts; → CPU/CUDA plans | Unified rank-three/four strided 1D/2D cross-correlation (`Conv1dPlan`/`Conv2dPlan`) and transposed convolution (`ConvTranspose1dPlan`/`ConvTranspose2dPlan`) forward and either-operand local VJPs (`dX`/`dW`), pointwise BLAS compatibility, bounded 64 KiB tiled MKL packing and selective operand dependencies |
| `structural.rs` | Tensor algebra / Gradients | ← layouts/borrowed views; → CPU/CUDA plans | Arbitrary-rank strided `Pad` (`Constant`/`Reflect`/`Replicate`, zero-atomic backward gather, `input_required == false`) and `Cat` (`input_dependencies == [false, false]`) forward and local VJPs |
| `optim.rs` | Optimizers / Checkpointing | ← `autograd.rs`, `storage.rs`, `tensor.rs`, `cuda.rs`; → `cpu::AdamW`, `cuda::AdamW`, `Checkpoint` | Decoupled `AdamWConfig`, preallocated CPU/CUDA `AdamW` with strict-FP32 & lazy FP32-master-weight (`F32`/`Bf16`/`F16`) modes, mirror sync, deterministic FP64 global L2 gradient clipping, dynamic device-scalar LR for zero-recapture CUDA Graph training, and FNV-1a checksummed cross-device binary `Checkpoint` (`from_*_typed_state`/`restore_*_typed_state`) |
| `spec.rs` | Geometry | — | `Conv1dSpec`, `ConvTranspose1dSpec`, `StftSpec` geometry, validated reflection centering, explicit finite windows and inverse NOLA envelope |
| `stft.rs` | Audio / Gradients | ← `spec.rs`, `cpu.rs` (mkl), layouts/borrowed views, RustFFT; → CPU/CUDA spectral plans | Shared strided rank-2/rank-4 spectral view geometry and 100% safe-Rust CPU `StftPlan`/`StftBackward`/`CenteredStftPlan`/`CenteredStftBackward`/`IstftPlan`/`IstftBackward` with deterministic zero-allocation RustFFT/oneMKL execution |
| `cpu.rs` | Intel | ← `../native/mkl.c`, `onednn.rs`, `autograd/`; RustFFT | Reference/MKL GEMM, convolution, explicit-window spectral plans and public prepared-operator/tape re-exports |
| `conv2d.rs` | Spatial | ← `cpu.rs`, `onednn.rs`, `tensor.rs` | Checked NCHW geometry and 76-byte native ABI, immutable CPU parameters, pointwise/GEMM/oneDNN forward and transpose execution |
| `gru.rs` | Sequence | ← `cpu.rs`, `tensor.rs` | Checked one-layer reset-after geometry, snapshot parameters, batched input projections and allocation-free CPU recurrent execution |
| `graph.rs` | Graph | ← tensor/primitive contracts; → CPU/CUDA graph executors and model lowering | Builder-owned value identities, checked DAG/shape inference, 112-byte tensor-kernel ABI, prepared buffers and explicit state/output execution |
| `models.rs` | Model | → `models/` | Public architecture-adapter module route |
| `onednn.rs` | Intel | ← `../native/onednn.cpp`, `conv2d.rs` | Runtime CPU ISA & BF16 support detection (`Bf16Support`, `effective_cpu_isa`), oneDNN BF16 `Matmul` (`Bf16Matmul`) and trainable `TrainConvPlan` (`Bf16Conv1d`/`Bf16Conv2d` fwd/`dX`/`dW` returning `Ok(None)` on `DNNL_UNIMPLEMENTED`), plus packed FP32 1D/2D convolution/deconvolution |
| `cuda.rs` | NVIDIA | ← `../native/cuda.cu`, `../native/cudnn.cu`, `../native/gru.cu` | Session lifetime and immutable convolution policy, Conv1d/GRU/spectral plans, prepared-operator/tape re-exports and event timing |

## File Dependencies

| File | Imports (in-dir) | Exposed To (in-dir) |
| --- | --- | --- |
| `error.rs` | `storage.rs` | `tensor.rs`, `storage.rs`, `spec.rs`, `cpu.rs`, `cuda.rs` |
| `storage.rs` | `tensor.rs`, `layout.rs`, `error.rs`, `cuda.rs` (feature-gated) | `lib.rs`, `error.rs`, `autograd/` |
| `autograd.rs` | `layout.rs`, `tensor.rs`, `storage.rs`, `pointwise.rs`, `reduce.rs` | `lib.rs`, `cpu.rs`, `autograd/`, `cuda/tape.rs` |
| `adjoint.rs` | `layout.rs`, `copy.rs`, `tensor.rs`, `view.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/adjoint.rs` |
| `pointwise.rs` | `layout.rs`, `view.rs`, `simd_math.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/pointwise.rs`, `pointwise_backward.rs` |
| `simd_math.rs` | `pointwise.rs`, `embedding.rs` | `pointwise.rs`, `pointwise_backward.rs`, `autograd/fusion.rs` |
| `complex.rs` | `dtype.rs`, `view.rs`, `layout.rs`, `pointwise.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `autograd/typed_host.rs`, `cuda/complex.rs` |
| `indexing.rs` | `dtype.rs`, `view.rs`, `layout.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `autograd/typed_host.rs`, `cuda/indexing.rs` |
| `pointwise_backward.rs` | `pointwise.rs`, `reduce.rs`, `layout.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/pointwise_backward.rs` |
| `reduce.rs` | `copy.rs`, `layout.rs`, `tensor.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/reduce.rs`, `pointwise_backward.rs` |
| `norm.rs` | `layout.rs`, `tensor.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/norm.rs`, `autograd.rs` |
| `softmax.rs` | `layout.rs`, `tensor.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/softmax.rs`, `autograd.rs` |
| `matmul.rs` | `layout.rs`, `view.rs`, `cpu.rs`, `pointwise_backward.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/matmul.rs`, `conv.rs` |
| `bmm.rs` | `layout.rs`, `view.rs`, `cpu.rs`, `matmul.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/bmm.rs`, `autograd.rs` |
| `sdpa.rs` | `layout.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `sdpa_masked.rs`, `cuda/sdpa.rs`, `cuda/sdpa_masked.rs`, `autograd.rs` |
| `sdpa_masked.rs` | `sdpa.rs`, `step_ctrl.rs`, `dtype.rs`, `view.rs`, `layout.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `autograd/typed_host.rs` |
| `rope.rs` | `step_ctrl.rs`, `dtype.rs`, `view.rs`, `layout.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/audio_ops.rs`, `autograd.rs`, `autograd/typed_host.rs` |
| `step_ctrl.rs` | — | `lib.rs`, `rope.rs`, `sdpa_masked.rs`, `cuda/aux.rs`, `cuda/audio_ops.rs`, `cuda/sdpa_masked.rs` |
| `conv.rs` | `spec.rs`, `conv2d.rs`, `matmul.rs`, `layout.rs`, `view.rs`, `cpu.rs`, `pointwise_backward.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/conv.rs` |
| `structural.rs` | `layout.rs`, `view.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/structural.rs`, `autograd.rs` |
| `optim.rs` | `autograd.rs`, `storage.rs`, `tensor.rs`, `layout.rs`, `error.rs`, `cuda.rs` (feature-gated) | `lib.rs`, `cpu.rs`, `cuda.rs`, `autograd/host.rs`, `cuda/tape.rs` |
| `stft.rs` | `spec.rs`, `layout.rs`, `view.rs`, `tensor.rs`, `cpu.rs`, `adjoint.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda/stft.rs` |
| `tensor.rs` | `error.rs` | `spec.rs`, `cpu.rs`, `cuda.rs` |
| `spec.rs` | `error.rs`, `tensor.rs` | `cpu.rs`, `cuda.rs` |
| `cpu.rs` | `spec.rs`, `tensor.rs`, `error.rs`, `onednn.rs`, `gru.rs`, `conv2d.rs`, `graph/`, `autograd/` | `lib.rs`, `gru.rs`, `conv2d.rs`, `graph/`, `autograd/` |
| `conv2d.rs` | `cpu.rs`, `tensor.rs`, `error.rs`, `onednn.rs` | `lib.rs`, `cpu.rs`, `onednn.rs`, `cuda/` |
| `gru.rs` | `cpu.rs`, `tensor.rs`, `error.rs` | `lib.rs`, `cpu.rs`, `cuda.rs` |
| `onednn.rs` | `spec.rs`, `conv2d.rs`, `tensor.rs`, `error.rs` | `cpu.rs`, `conv2d.rs`, `lib.rs` |
| `cuda.rs` | `spec.rs`, `tensor.rs`, `error.rs`, `cuda/` | `lib.rs`, `cuda/` |
| `graph.rs` | `tensor.rs`, `error.rs`, `conv2d.rs`, `gru.rs`, `graph/` | `lib.rs`, `models/`, `cuda/` |
| `models.rs` | `models/` | `lib.rs` |
