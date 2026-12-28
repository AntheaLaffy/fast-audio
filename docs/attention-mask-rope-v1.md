# Arbitrary Audio Attention Masks, Sequence Packing, Device-Offset RoPE, and `StepControlBlock` Contract (`v1`)

Ticket `B3` extends `RoPE` and `Sdpa` across CPU and CUDA (`F32`, `Bf16`, `F16`) with arbitrary
boolean and differentiable additive attention masks, exact block-skipping sparse masks, packed
variable-length utterances (`cu_seqlens`), extended RoPE layouts and context scaling, and a
unified 64-byte `StepControlBlock` enabling single-CUDA-Graph capture/replay across dynamic
sequence lengths and position offsets with zero recapture.

## 1. Unified 64-Byte `StepControlBlock`

`StepControlBlock` (`src/step_ctrl.rs`, C ABI `FaStepControlBlock` in `native/cuda_backend.h`) is
`#[repr(C, align(64))]`, size `64` bytes, and holds device-resident dynamic metadata:

| Field | Type | Semantics |
| --- | --- | --- |
| `pos_offset` | `i32` | Runtime RoPE position shift added to each active token's local position |
| `kv_len` | `i32` | Optional active KV length (`> 0` clamps `eff_t_k`; `<= 0` uses static `seq_k`) |
| `active_batch` | `i32` | Optional active batch rows (`> 0` clamps active batch; `<= 0` uses static `batch`) |
| `active_tokens` | `i32` | Optional active query/packed tokens (`> 0` clamps `eff_t_q`; `<= 0` uses static `seq_q` / `cu_seqlens`) |
| `num_segments` | `i32` | Optional active packed segment cap (`> 0` caps `max_segments`) |
| `pad_sentinel` | `i32` | Reserved sentinel marker (`-1` default) |
| `step` | `u64` | Monotonic execution step counter |
| `reserved` | `[u64; 4]` | Reserved zero-initialized payload for future C2/C6 fields |

On CUDA, `DeviceStepControlBlock` (`Cuda::step_control_block`, `Cuda::upload_step_control_block`)
lives at a fixed device address updated in place via `DeviceStepControlBlock::update` on the active
stream, so captured CUDA Graphs replay across changing `pos_offset`, `active_tokens`, `kv_len`, and
packed `cu_seqlens` without invalidation or host-to-device synchronization.

## 2. Extended Rotary Position Embeddings (`RoPE`)

`RopeSpec` (`src/rope.rs`) supports:

- **Layouts (`RopeLayout`):**
  - `HalfSplit`: pairs `(x[i], x[i + half])` for `i in 0..half`.
  - `Interleaved`: pairs `(x[2*i], x[2*i + 1])` for `i in 0..half`.
- **Context Scaling (`RopeScaling`):**
  - `None`: standard `inv_freq[i] = base^(-2i / rotary_dim)`.
  - `Linear { factor }`: divides effective position by `factor`.
  - `NtkAware { factor }`: rescales base via `base * factor^(d / (d - 2))`.
  - `Yarn { factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor }`:
    smooth linear-ramp interpolation between high-frequency unscaled and low-frequency scaled
    bands with exact `mscale` (`0.1 * ln(factor) + 1.0` unless overridden by `attention_factor`).
- **Packed Segments (`cu_seqlens`) & Sentinel Padded Tails:**
  - Accepts non-differentiable `U32` or `I64` `cu_seqlens[max_segments + 1]` where unused slots
    hold sentinel values (`u32::MAX` or `< 0`).
  - Each active token `t` resets its rotary position to `t - seg_start` within its owning segment
    `[seg_start, seg_end)`.
  - Tokens beyond the final active segment (`t >= active_tokens`) are padded lanes that emit exact
    `0.0` in forward and backward Overwrite mode (and preserve untouched values in Accumulate mode).
- **Dynamic Position Offset:**
  - `with_dynamic_pos_offset()` reads a 1-element device/host `U32`/`I64` scalar or
    `StepControlBlock.pos_offset` at runtime.
  - On CPU, dynamic `pos_offset` applies the trigonometric angle-addition shift identity
    (`half` trig evaluations total + AVX2 FMA shift) rather than recomputing per-token trig tables.
- **Typed Plans & Autograd:**
  - `cpu::{TypedRopePlan, TypedRopeBackward}` and `cuda::{TypedRopePlan, TypedRopeBackward}` cover
    `F32`, `Bf16`, and `F16` across contiguous and arbitrary signed-stride layouts (`seq_axis`
    arbitrary, partial `rotary_dim <= head_dim`, `Overwrite` & `Accumulate`).
  - `autograd::Builder::rope_with_spec(x, spec, cu_seqlens, pos_offset)` integrates directly into
    `cpu::TypedTape` and `cuda::TypedTape` (arity-4 autograd core).

## 3. Arbitrary Masks & Block-Skipping Sparse `Sdpa`

`SdpaMask` (`src/sdpa.rs`) defines seven explicit attention mask variants:

| Variant | Mask Input | Differentiable Mask | Block Skipping / Interior Optimization |
| --- | --- | --- | --- |
| `None` | none | no | Full dense |
| `Causal` | none | no | Exact upper-triangle block skip + zero-branch interior tiles |
| `SlidingWindow { left, right }` | none | no | Exact monotonic `[k_lo(r), k_hi(r))` & dual `[q_lo(c), q_hi(c))` tile bounds |
| `StreamingChunk { chunk_size, left_chunks, causal_in_chunk }` | none | no | Exact monotonic chunk-window block skip + interior tile fast path |
| `PackedCuSeqlens { max_segments, is_causal, window_left }` | `U32`/`I64` `[max_segments + 1]` | no | Exact block-diagonal segment isolation (+ optional causal / sliding window) + padded-tail zero emission |
| `BoolMask { mask_batch, mask_heads }` | `Bool` `[1,1,Tq,Tk]` or `[Bm,Hm,Tq,Tk]` | no | Pre-K/V tile scan skips all-false tiles before loading K/V; all-true tiles take zero-branch interior path |
| `AdditiveBias { mask_batch, mask_heads, bias_dtype }` | `F32`/`Bf16`/`F16` `[1,1,Tq,Tk]` or `[Bm,Hm,Tq,Tk]` | yes (`dBias`) | Supports `-inf` masked entries; exact broadcast reduction for `dBias` across `(B, H)` |

### Numerical & Structural Invariants

- **Zero NaNs on all-masked rows:** Any query row with zero valid keys (all-false `BoolMask` row,
  all-`-inf` `AdditiveBias` row, or padded `PackedCuSeqlens` tail row) emits exact `0.0` in forward
  `O`, `-inf` in saved `LSE`, and exact `0.0` in `dQ`/`dK`/`dV`/`dBias` (Overwrite mode).
- **Exact monotonicity invariant:** For all five structural masks (`None`, `Causal`, `SlidingWindow`,
  `StreamingChunk`, `PackedCuSeqlens`), both `k_lo(r)` and `k_hi(r)` are monotonically
  non-decreasing in active `r`, and dual `q_lo(c)` / `q_hi(c)` are monotonically non-decreasing in
  active `c`. Block bounds require only two boundary evaluations (`q_block` and `q_last`), and
  interior tiles satisfy `k_start >= last_k_lo && k_start + BC <= first_k_hi`.
- **Single-pass `TypedTape` backward:** `Builder::{sdpa_window, sdpa_chunk, sdpa_packed,
  sdpa_masked}` wire into `cpu::TypedTape` and `cuda::TypedTape`, reusing saved forward `LSE` and
  pinned `O`. Existing standard-mask `HalfSdpa` (`Bf16SdpaPlan`/`F16SdpaPlan`) and `SdpaPlan`
  paths remain untouched for zero regression on closed A0–B2 receipts.
- **CUDA Graph serialization safety:** `TypedBackward::MaskedSdpa` declares `GRAPH_RES_SERIAL` in
  `cuda::TypedTape` so sibling `dK`/`dV`/`dBias` cache-copy edges never race across aux streams
  with the fused launcher edge during multi-stream CUDA Graph capture.

## 4. Hardware Execution Paths

- **CPU (`src/rope.rs`, `src/sdpa_masked.rs`):**
  - RoPE: angle-addition shift identity for dynamic offsets, O(1) packed-segment cursor, and
    runtime-dispatched AVX2+FMA(+F16C) `F32`/`Bf16`/`F16` kernels.
  - Masked SDPA: `BR=48, BC=64` Flash-style tiled forward & fused 5-GEMM backward (`run_all` using
    saved `LSE` + `O`), 4×-unrolled pointer-stepped `6×16` AVX2+FMA GEMM microkernels with 8×8
    AVX2 per-head K/V pre-transposition (or oneMKL SGEMM when `feature = "mkl"`), and AVX2
    `scale_row_max`/`bias_row_max`/`compute_ds_row` helpers.
- **CUDA (`native/rope_b3.cu`, `native/sdpa_masked.cu`):**
  - RoPE: 128-bit vectorized `float4`/`uint4` (`F32`/`Bf16`/`F16`) kernels with 0 B spills
    (`28–48` regs) plus arbitrary signed-stride fallback.
  - Masked SDPA (`BF16`/`FP16`): SM80+ `cp.async` `m16n8k16` & Turing SM75 `m16n8k8` Tensor Core
    `64×64` forward (`D in {32,64,80,96,128}`) and single-pass 5-matmul fused backward (`4w` for
    `D=32,64`, `8w` 2D-split for `D=80,96,128`). Boolean masks use streaming 128-bit `uint4`
    (`__ldcs`) SWAR scans into a 512-byte bit-packed `uint64_t s_bool_bits[64]` shared tile
    (preserving `2` blocks/SM occupancy at `49.0 KB` SMEM on `D=64`) plus a stream-ordered
    forward-to-backward `bool_tile_state` summary (`0=empty, 1=mixed, 2=all-true`, freshly
    recomputed every forward call via `run_saving_lse_with_tile_state`/`run_all_with_tile_state`,
    with a standalone `sdpa_masked_bool_tile_summary_kernel` fallback when backward runs alone).
    Differentiable `AdditiveBias` uses vectorized `uint32_t`/`float2` bias loads, `batch`-innermost
    L2-locked broadcast grids when `mask_batch == 1`, coalesced 128-byte `dBias` atomic drains
    directly from `s_dS`, vectorized `float4 -> uint2/float4` `launch_f32_to_contig` conversion
    for `dBias` and contiguous `dQ`, and vectorized `sdpa_masked_bwd_prep_kernel` with fused
    `dq_accum` zeroing.
  - Masked SDPA (`F32`): compile-time-`D` (`D in {32,64,96,128}`) zero-atomic FlashAttention-2
    forward (`fwd_fast`/`fwd_fast256`) and split backward (`bwd_dkdv_fast256` with coalesced
    `LDG.128` bias tile prefetch + `bwd_dq_fast256` with batch-outermost grid ordering for
    uncontended broadcast `dBias`), using transposed `s_P`/`s_dS` for single-instruction `LDS.128`
    row-group loads and `#pragma unroll 8` full-tile loops.
  - Universal warp-cooperative deterministic zero-atomic fallback handles arbitrary `D`, non-unit
    signed strides, strict determinism, and SM75 SMEM-exceeding shapes.

## 5. Verification & Performance Summary

- **CPU (`Intel Core i5-13420H`, portable non-MKL AVX2, receipt `b3-intel-i5/20261227T142242353909Z.json`):**
  - `cargo test --test b3_attention_rope_cpu`: **14/14 PASS**; Miri (`miri_b3_rope_and_masked_sdpa_smoke`): **0 UB**.
  - PyTorch `2.14.1+cpu` parity (`F.scaled_dot_product_attention` + `flex_attention`): **10/10 PASS, 0 NaNs** (`max_abs <= 2.98e-7`).
  - Paired benchmark (`--strict-gates`): **10/10 PASS** (`worst = 0.9812×` on `sdpa_additive_bias_f32`; geomean **`3.736×`** vs Eager / **`2.6033×`** vs strongest PyTorch; packed vs padded-dense **`2.57×`** `>= 1.80×`).
- **CUDA (`Tesla T4`, `sm_75`, FP16 + F32, receipt `b3-t4/20261228T063044503200Z.json`):**
  - `cargo test --features cuda,cudnn --test b3_attention_rope_cuda`: **9/9 PASS** (including single-CUDA-Graph dynamic `(cu_seqlens, pos_offset)` replay with `0` heap allocations and `0` recapture).
  - `compute-sanitizer`: `memcheck` **0 errors**, `racecheck` **0 hazards (0 errors, 0 warnings)**, `synccheck` **0 errors**.
  - PyTorch `2.14.1+cu130` parity (`F.scaled_dot_product_attention` + `flex_attention`): **14/14 PASS, 0 NaNs** (`max_abs <= 3.58e-7` F32, `<= 2.44e-4` FP16).
  - Paired benchmark (`--strict-gates`): **14/14 PASS** (`worst = 1.0425×` on `sdpa_additive_bias_f32`; geomean **`6.286×`** vs Eager / **`2.9272×`** vs strongest PyTorch; packed vs padded-dense **`3.13×`** FP16 / **`2.79×`** F32 `>= 1.80×`).
- **CUDA (`RTX 3090`, `sm_86`, CUDA 13.0, cuDNN 9.14, BF16 + FP16 + F32, receipt `b3-rtx3090/20261228T091823222296Z.json`):**
  - CUDA tests (`--test-threads=1`): **30/30 PASS** (`b3_attention_rope_cuda` 9/9, `a5_mixed_cuda` 6/6, `a6_fp16_cuda` 5/5, `audio_ops_cuda` 4/4, `bmm_sdpa_cuda` 2/2, `sdpa_bf16_cuda` 4/4).
  - `compute-sanitizer` (6/6 runs covering both `b3_attention_rope_cuda` and all 23 `bench_b3_gpu --verify` BF16/FP16/F32 paths): `memcheck` **0 errors**, `racecheck` **0 hazards (0 errors, 0 warnings)**, `synccheck` **0 errors**.
  - PyTorch `2.12.1+cu130` parity (`F.scaled_dot_product_attention` + `flex_attention`): **23/23 PASS, 0 NaNs**.
  - Paired benchmark (`--strict-gates`, `warmup=10, iters=30`): **23/23 PASS** (`worst = 0.9845×` on `sdpa_additive_bias_f32`, all other 22 cases `> 1.035×`; geomean **`6.611×`** vs Eager / **`1.5517×`** vs strongest PyTorch; packed vs padded-dense **`2.32×`** BF16 / **`2.39×`** FP16 / **`2.73×`** F32 `>= 1.80×`).
