#pragma once
#include "cuda_backend.h"
#include <cstdint>

extern "C" {

// Typed 4D RoPE descriptor (F32 / BF16 / F16, HalfSplit / Interleaved, Packed / Dynamic Offset).
struct NativeTypedRopeDims {
    uint64_t dims[4];
    int64_t in_strides[4];
    int64_t out_strides[4];
    int64_t in_offset;
    int64_t out_offset;
    int32_t seq_axis;        // 1 ([B,T,H,D]) or 2 ([B,H,T,D])
    int32_t rotary_dim;      // positive, even, <= dims[3]
    int32_t dtype;           // 0 = F32, 1 = BF16, 2 = F16
    int32_t layout;          // 0 = HalfSplit, 1 = Interleaved
    int32_t max_segments;    // 0 = unpacked, >0 = packed cu_seqlens length (max_segments + 1)
    int32_t pos_offset_base; // static base offset from RopeSpec
    float mscale;            // 1.0f or YaRN attention_factor
    int32_t inner_contig;    // 1 iff in_strides[3] == 1 && out_strides[3] == 1
};

static_assert(sizeof(NativeTypedRopeDims) == 144, "NativeTypedRopeDims ABI size");

int fa_cuda_typed_rope_create(
    Context *ctx,
    NativeTypedRopeDims dims,
    const float *cos_host,
    const float *sin_host,
    const double *inv_freq_host,
    size_t *workspace,
    size_t *shared,
    void **out);

int fa_cuda_typed_rope_run(
    void *plan,
    const void *input,
    const void *cu_seqlens_opt,
    int cu_is_i64,
    const void *pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *ctrl_opt,
    void *output,
    int inverse,
    int accumulate);

void fa_cuda_typed_rope_destroy(void *plan);

} // extern "C"
