# Indexing, Embedding, Gather, and Deterministic ScatterAdd Contract (`v1`)

Ticket `B2` defines four differentiable indexing primitives on both CPU and CUDA (`F32`, `Bf16`,
`F16` value storage indexed by non-differentiable `I64` or `U32` auxiliary indices), wired into
`autograd::Builder` and CPU/CUDA `TypedTape`:

1. **`Embedding`**: `table[V, D]` indexed by `indices[...idx_shape]` -> `output[...idx_shape, D]`,
   with optional `padding_idx` excluded from `dTable` updates.
2. **`IndexSelect`**: arbitrary-rank `input[d_0, ..., S, ..., d_{R-1}]` indexed along `axis` by 1D
   `indices[K]` -> `output[d_0, ..., K, ..., d_{R-1}]`.
3. **`Gather`**: arbitrary-rank `input[d_0, ..., S, ..., d_{R-1}]` indexed along `axis` by
   same-rank `indices[e_0, ..., K, ..., e_{R-1}]` (`e_j <= d_j` for all `j != axis`) ->
   `output[e_0, ..., K, ..., e_{R-1}]`.
4. **`ScatterAdd`**: accumulates `src[e_0, ..., K, ..., e_{R-1}]` into `out[d_0, ..., S, ..., d_{R-1}]`
   along `axis` at positions given by `indices[e_0, ..., K, ..., e_{R-1}]`, starting from either an
   explicit differentiable `base` tensor (`Builder::scatter_add`) or zeros
   (`Builder::scatter_add_zeros`).

## Mathematical Duality & Local VJPs

- `Embedding` backward (`dTable`): deterministic row-wise scatter-add of `dOut` into `dTable`
  excluding `padding_idx`; saves only `indices` (`table` is not saved).
- `IndexSelect` backward (`dInput`): deterministic slice-wise scatter-add along `axis`; saves only
  `indices`.
- `Gather` backward (`dInput`): exact dual `ScatterAdd` of `dOut` into `dInput` along `axis`;
  saves only `indices`.
- `ScatterAdd` backward:
  - `dSrc = Gather(dOut, axis, indices)` (exact dual; saves only `indices`).
  - `dBase = dOut` (identity copy/accumulate when a differentiable `base` is provided; saves
    nothing).
- **RVQ Codebooks & Straight-Through Estimator (STE):** `Builder::embedding` / `Builder::gather`
  compose directly with `Builder::detach` (`z_ste = z_e + detach(z_q - z_e)`), propagating
  decoder gradients straight through to encoder latents `z_e` while updating codebook weights via
  deterministic zero-atomic scatter-add inside a single CUDA Graph.

## Bounds, Dtype & Zero-Implicit-Cast Rules

- Value tensors must be floating-point (`F32`, `Bf16`, `F16`) and match across operands and
  outputs; no silent implicit casts occur.
- Index tensors must be `I64` (`IndexTensor` / `DeviceIndexTensor`) or `U32`
  (`U32Tensor` / `DeviceU32Tensor`), are non-differentiable, and must satisfy `0 <= idx < S`.
- On CPU, bounds are checked before writing outputs. On CUDA, `DeviceIndexTensor` and
  `DeviceU32Tensor` track host-uploaded min/max bounds so bounds validation requires zero GPU
  synchronizations and remains 100% CUDA-Graph-capture-safe; device kernels additionally guard
  against out-of-range offsets.
- Strict-FP32 `cpu::Tape` and `cuda::Tape` reject indexing ops (which require typed auxiliary
  index leaves); use `cpu::TypedTape` and `cuda::TypedTape`.

## Zero-FP-Atomic Determinism & Hardware Execution

- **CPU:** Contiguous slice copies, zero-alloc scratch row-binning + AVX2+FMA vertical
  accumulation for high-collision `Bf16`/`F16` and `F32` embeddings, and 64-byte NT-store /
  streaming-memcpy fast paths in fixed ascending index order. Half-precision (`Bf16`/`F16`)
  scatter-adds accumulate in FP32 to prevent rounding drift under high duplicate-index collisions.
- **CUDA:** Zero floating-point `atomicAdd` instructions across all backward and `ScatterAdd`
  paths (integer `u32` histogram counters only, followed by deterministic ascending-position
  sorting per row/bin before FP32 accumulation):
  - `EmbeddingBackward` and `IndexSelectBackward` (dense `V <= 2048` and `V <= 65536` regimes)
    run a zero-sync, CUDA-Graph-capture-safe 3-stage dense prefix (`count_rows_dense` ->
    `scan_rows_dense_vec4` -> `scatter_pos_dense` restoring counts to zero), followed by:
    - `index_rows_block_split_sorted_kernel` (`V <= 2048`, 128-thread block/row: warp bitonic
      sort for `count <= 32`, 2 KiB SMEM `cub::BlockRadixSort` + 4-warp deterministic split
      reduction for `32 < count <= 512`, and multi-pass chunked accumulation for larger rows).
    - `index_rows_dense_warp_sorted_kernel` (`2048 < V <= 65536`: warp-per-row cyclic SM
      spread, bitonic sort, zero-empty fast fill, and `__stcs` streaming stores for large
      tables `>= 4 MiB`).
    - Larger/sparse vocabularies (`V > 65536`) fall back to `cub::DeviceRadixSort::SortPairs`
      + run-length encode + exclusive scan using preallocated plan scratch.
  - `ScatterAdd` / `GatherBackward` dispatches between two zero-FP-atomic regimes:
    - **Fiber regime** (`outer * inner >= 4096 && K <= 4096` with matched non-axis dims): 0 B
      workspace, 1 thread per `(outer, inner)` fiber looping in ascending `k` order with coalesced
      loads.
    - **1D block-histogram / sorted reduce-by-key regime**: for 1D `dst_len <= 1024`, a
      single-launch shared-memory per-block deterministic histogram + cross-block FP32 merge
      achieves full SM occupancy even under 100% single-index collisions; larger general
      sub-shapes use `cub::DeviceRadixSort::SortPairs` + `cub::DeviceReduce::ReduceByKey` in
      FP32 followed by an exclusive unique-destination write kernel.
