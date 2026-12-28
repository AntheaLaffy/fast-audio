#pragma once
#include "cuda_backend.h"
#include <cstdint>

extern "C" {

enum FaSdpaMaskKind : int32_t {
    FA_SDPA_MASK_NONE = 0,
    FA_SDPA_MASK_CAUSAL = 1,
    FA_SDPA_MASK_SLIDING_WINDOW = 2,
    FA_SDPA_MASK_STREAMING_CHUNK = 3,
    FA_SDPA_MASK_PACKED_CU_SEQLENS = 4,
    FA_SDPA_MASK_BOOL = 5,
    FA_SDPA_MASK_ADDITIVE_BIAS = 6,
};

struct FaMaskedSdpaStrides {
    int64_t sb;
    int64_t sh;
    int64_t st;
    int64_t sd;
};

static_assert(sizeof(FaMaskedSdpaStrides) == 32, "FaMaskedSdpaStrides ABI size");

struct FaSdpaMaskDesc {
    int32_t kind;            // FaSdpaMaskKind
    int32_t is_causal;       // Causal / PackedCuSeqlens / StreamingChunk causal_in_chunk
    int32_t window_left;     // >= 0, or -1 if none
    int32_t window_right;    // >= 0, or -1 if unbounded
    int32_t chunk_size;      // StreamingChunk chunk_size
    int32_t left_chunks;     // StreamingChunk left_chunks
    int32_t max_segments;    // PackedCuSeqlens max_segments
    int32_t cu_seqlens_i64;  // 0 = u32*, 1 = i64*
    int32_t mask_batch;      // 1 or B (BoolMask / AdditiveBias)
    int32_t mask_heads;      // 1 or H (BoolMask / AdditiveBias)
    int32_t bias_dtype;      // 0 = F32, 1 = BF16, 2 = F16
    int32_t reserved;
    const void *mask_ptr;                // u8* (bool), float*/u16* (bias), or u32*/i64* (cu_seqlens)
    const FaStepControlBlock *ctrl_opt;  // optional dynamic StepControlBlock
};

static_assert(sizeof(FaSdpaMaskDesc) == 64, "FaSdpaMaskDesc ABI size");

// Pre-configures opt-in dynamic shared memory for all masked FlashAttention-2 kernels outside capture.
int fa_cuda_sdpa_masked_prepare(Context *ctx);

// Masked / block-sparse / packed SDPA forward (`dtype`: 0 = F32, 1 = BF16, 2 = F16).
// `lse_f32_opt` may be nullptr for zero-LSE inference fast path.
int fa_cuda_sdpa_masked_fwd(
    Context *ctx,
    int32_t dtype,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    FaSdpaMaskDesc mask,
    const void *q, FaMaskedSdpaStrides sq,
    const void *k, FaMaskedSdpaStrides sk,
    const void *v, FaMaskedSdpaStrides sv,
    void *out, FaMaskedSdpaStrides so,
    float *lse_f32_opt,
    uint8_t *bool_tile_state_out_opt);

// Backward prep: D_row[b, h_q, q] = sum_d O[b, h_q, q, d] * dO[b, h_q, q, d].
int fa_cuda_sdpa_masked_bwd_prep(
    Context *ctx,
    int32_t dtype,
    uint64_t batch,
    uint64_t h_q,
    uint64_t t_q,
    uint64_t d,
    const void *o, FaMaskedSdpaStrides so,
    const void *do_in, FaMaskedSdpaStrides sdo,
    float *d_row_f32);

// Combined backward (`dQ`, `dK`, `dV`, and optional `dBias`), selecting fused 5-matmul Tensor Core
// backward when `allow_nondeterministic != 0` and scratch is provided, or deterministic zero-atomic
// backward otherwise. Any of `dq_opt`, `dk_opt`, `dv_opt`, `dbias_opt` may be nullptr.
int fa_cuda_sdpa_masked_bwd(
    Context *ctx,
    int32_t dtype,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    FaSdpaMaskDesc mask,
    int allow_nondeterministic,
    const void *q, FaMaskedSdpaStrides sq,
    const void *k, FaMaskedSdpaStrides sk,
    const void *v_opt, FaMaskedSdpaStrides sv,
    const void *o_opt, FaMaskedSdpaStrides so,
    const void *do_in, FaMaskedSdpaStrides sdo,
    float *lse_f32,
    int lse_valid,
    float *d_row_f32,
    float *dq_accum_f32_opt,
    float *dk_accum_f32_opt,
    float *dv_accum_f32_opt,
    float *dbias_accum_f32_opt,
    uint8_t *bool_tile_state_opt,
    int bool_tile_state_valid,
    void *dq_opt, FaMaskedSdpaStrides sdq,
    void *dk_opt, FaMaskedSdpaStrides sdk,
    void *dv_opt, FaMaskedSdpaStrides sdv,
    void *dbias_opt,
    int accumulate_dq,
    int accumulate_dk,
    int accumulate_dv,
    int accumulate_dbias);

} // extern "C"
