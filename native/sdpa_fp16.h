#pragma once
#include "cuda_backend.h"
#include <cstdint>

extern "C" {

// Strided 4D FP16 descriptor (stride_d == 1 required for fast Tensor Core path).
struct F16SdpaStrides {
    int64_t sb;
    int64_t sh;
    int64_t st;
    int64_t sd;
};

// Pre-configures opt-in dynamic shared memory for all FP16 FlashAttention-2 TC kernels
// (SM80+ cp.async kernels and SM75 compact-SMEM kernels, D in {32, 64, 80, 96, 128, 256})
// outside CUDA Graph capture.
int fa_cuda_sdpa_f16_prepare(Context *ctx);

// High-throughput O(T)-memory FP16 Tensor Core FlashAttention-2 forward
// (SM80+ cp.async pipelined mma.sync.aligned.m16n8k16, SM75 compact-SMEM mma.sync.aligned.m16n8k8,
// D in {32,64,80,96,128,256}, plus warp-cooperative signed-stride fallback for arbitrary D/strides).
// lse_f32_opt may be nullptr for zero-LSE-write inference fast path.
int fa_cuda_sdpa_f16_fwd(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    uint16_t *out, F16SdpaStrides so,
    float *lse_f32_opt);

// Backward prep: D_row[b, h_q, q] = sum_d O[b, h_q, q, d] * dO[b, h_q, q, d].
int fa_cuda_sdpa_f16_bwd_prep(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t t_q,
    uint64_t d,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    float *d_row_f32);

// Individual dQ backward (reuses saved lse_f32 and d_row_f32).
int fa_cuda_sdpa_f16_bwd_dq(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32,
    const float *d_row_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    int accumulate_dq);

// Individual or fused dK/dV backward (zero-scratch direct GQA accumulation).
// Either dk_opt or dv_opt may be nullptr if only one gradient is required.
int fa_cuda_sdpa_f16_bwd_dkdv(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32,
    const float *d_row_f32,
    uint16_t *dk_opt, F16SdpaStrides sdk,
    uint16_t *dv_opt, F16SdpaStrides sdv,
    int accumulate_dk,
    int accumulate_dv);

// Combined O(T)-memory zero-atomic FP16 Tensor Core FlashAttention-2 backward (prep + dQ + dK/dV).
// Zero GQA scratch required (gqa_dk_f32 / gqa_dv_f32 may be nullptr).
int fa_cuda_sdpa_f16_bwd(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32,
    float *d_row_f32,
    float *gqa_dk_f32,
    float *gqa_dv_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    uint16_t *dk, F16SdpaStrides sdk,
    uint16_t *dv, F16SdpaStrides sdv,
    int accumulate_dq,
    int accumulate_dk,
    int accumulate_dv);

// Same-stream FP16 dense copy or accumulate (used by TypedTape for O save and fused dK/dV handoff).
int fa_cuda_sdpa_f16_copy_or_acc(
    Context *ctx,
    uint64_t n,
    const uint16_t *src,
    uint16_t *dst,
    int accumulate);

// 5-matmul 2D-warp-split fused FP16 FlashAttention-2 backward (SM80+ D in {64, 96, 128, 256}),
// falling back to zero-atomic fa_cuda_sdpa_f16_bwd (SM75 TC or generic) if unsupported or dq_accum_f32 is nullptr.
int fa_cuda_sdpa_f16_bwd_fused(
    Context *ctx,
    uint64_t batch,
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    uint64_t d,
    float scale,
    int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32,
    float *d_row_f32,
    float *dq_accum_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    uint16_t *dk_opt, F16SdpaStrides sdk,
    uint16_t *dv_opt, F16SdpaStrides sdv,
    int accumulate_dq,
    int accumulate_dk,
    int accumulate_dv);

} // extern "C"
