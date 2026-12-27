#pragma once
#include "cuda_backend.h"
#include <cstddef>
#include <cstdint>

// Value dtype codes for typed CUDA indexing kernels.
#define FA_IDX_VAL_F32 0
#define FA_IDX_VAL_BF16 1
#define FA_IDX_VAL_F16 2

// Index dtype codes.
#define FA_IDX_I64 0
#define FA_IDX_U32 1

// Maximum tensor rank supported for general sub-shape Gather / ScatterAdd metadata.
#define FA_MAX_INDEX_RANK 16

struct FaIndexScratch;

// Compact by-value rank metadata for general sub-shape Gather / ScatterAdd (zero device allocs).
struct FaRankMeta {
    uint32_t idx_dims[FA_MAX_INDEX_RANK];
    uint64_t target_strides[FA_MAX_INDEX_RANK];
    int32_t rank;
    int32_t axis;
};

extern "C" {

// Preallocate reusable CUB sort + RLE + prefix-sum scratch for EmbeddingBackward / IndexSelectBackward.
// Zero hot allocations and zero host syncs on execution (100% CUDA Graph capture-safe).
int fa_cuda_index_scratch_create_embed_bwd(
    Context *ctx,
    uint64_t outer,
    uint64_t num_indices,
    uint64_t axis_dim,
    uint64_t inner,
    int val_dtype,
    size_t *workspace_bytes_out,
    FaIndexScratch **out);

// Preallocate reusable CUB sort + reduce-by-key scratch for Regime B ScatterAdd / GatherBackward.
int fa_cuda_index_scratch_create_scatter(
    Context *ctx,
    uint64_t num_elements,
    uint64_t out_len,
    size_t *workspace_bytes_out,
    FaIndexScratch **out);

void fa_cuda_index_scratch_destroy(FaIndexScratch *scratch);

// Configure SMEM carveout for Regime A tiled fiber scatter (call at plan creation, outside capture).
int fa_cuda_scatter_fiber_prepare(Context *ctx);

// 1. Typed Embedding forward (`F32`/`BF16`/`F16` table + `I64`/`U32` indices).
int fa_cuda_embedding_fwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t vocab_size,
    uint64_t embed_dim,
    uint64_t num_indices,
    const void *table,
    const void *indices,
    void *out);

// 2. Typed deterministic zero-atomic Embedding backward (`dTable`).
int fa_cuda_embedding_bwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t vocab_size,
    uint64_t embed_dim,
    uint64_t num_indices,
    int64_t padding_idx,
    int has_padding_idx,
    FaIndexScratch *scratch,
    const void *indices,
    const void *upstream,
    void *grad_table,
    int accumulate);

// 3. Typed IndexSelect forward (`[outer, axis_dim, inner]` x `indices[K]` -> `[outer, K, inner]`).
int fa_cuda_index_select_fwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner,
    const void *input,
    const void *indices,
    void *out);

// 4. Typed deterministic zero-atomic IndexSelect backward (`dInput`).
int fa_cuda_index_select_bwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner,
    FaIndexScratch *scratch,
    const void *indices,
    const void *upstream,
    void *grad_input,
    int accumulate);

// 5. Typed Gather forward (also implements ScatterAdd backward for `src` with `accumulate`).
int fa_cuda_gather_fwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    int matched_other_dims,
    uint64_t outer,
    uint64_t in_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    uint64_t total,
    const FaRankMeta *meta_opt,
    const void *input,
    const void *indices,
    void *out,
    int accumulate);

// 6. Typed deterministic zero-atomic ScatterAdd (also implements Gather backward).
int fa_cuda_scatter_add_fwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    int matched_other_dims,
    int use_fiber_regime,
    uint64_t outer,
    uint64_t out_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    uint64_t src_len,
    uint64_t out_len,
    const FaRankMeta *meta_opt,
    FaIndexScratch *scratch_opt,
    const void *base_opt,
    const void *indices,
    const void *src,
    void *out,
    int accumulate);

} // extern "C"
