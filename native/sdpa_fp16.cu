#include "sdpa_fp16.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace {

__host__ __device__ __forceinline__ uint64_t umin64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

template<typename... Args>
__device__ __forceinline__ void fa_unused(const Args &...) {}

__device__ __forceinline__ uint32_t pack_f16_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    __half2 p = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&p);
#else
    __half arr[2] = {__float2half_rn(a), __float2half_rn(b)};
    return *reinterpret_cast<const uint32_t *>(arr);
#endif
}

__device__ __forceinline__ float2 unpack_f16_u32(uint32_t p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    return __half22float2(*reinterpret_cast<const __half2 *>(&p));
#else
    const __half *arr = reinterpret_cast<const __half *>(&p);
    return make_float2(__half2float(arr[0]), __half2float(arr[1]));
#endif
}

// Bank-conflict-free XOR swizzle traits (shared by host SMEM sizing and device TC kernels).
// D8_SMEM is padded to {4, 8, 16, 32}; for D8_SMEM==4 we swizzle by (row>>1)&3 for 0 conflicts.
template<int D>
struct SmemTraits {
    static constexpr int D8_SMEM = (D <= 32) ? 4 : ((D <= 64) ? 8 : ((D <= 128) ? 16 : 32));
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr float LOG2E_F = 1.44269504088896340736f;
constexpr float LN2_F = 0.69314718055994530942f;

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template<int D8_SMEM>
__device__ __forceinline__ uint4 *smem_ptr(uint4 *base, int row, int c8) {
    int swz = (D8_SMEM == 4) ? ((row >> 1) & 3) : (row & 7);
    return base + row * D8_SMEM + (c8 ^ swz);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

// IEEE FP16 -> FP32 Tensor Core MMA:
// - SM80+: single mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// - SM75:  two consecutive mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 with identical fragment layout
__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    float t0, t1, t2, t3;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
        : "r"(a0), "r"(a1),
          "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a2), "r"(a3),
          "r"(b1),
          "f"(t0), "f"(t1), "f"(t2), "f"(t3));
#endif
}

template<int D8_SMEM>
__device__ __forceinline__ void load_frag_A(
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    uint4 *smem, int row_off, int k_off, int lane)
{
    int mat = lane >> 3;
    int r = row_off + ((mat & 1) << 3) + (lane & 7);
    int c8 = (k_off >> 3) + (mat >> 1);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr<D8_SMEM>(smem, r, c8)));
    ldmatrix_x4(a0, a1, a2, a3, addr);
}

template<int D8_SMEM>
__device__ __forceinline__ void load_frag_B_nt(
    uint32_t &b0_0, uint32_t &b1_0, uint32_t &b0_1, uint32_t &b1_1,
    uint4 *smem, int n_off, int k_off, int lane)
{
    int mat = lane >> 3;
    int n = n_off + ((mat >> 1) << 3) + (lane & 7);
    int c8 = (k_off >> 3) + (mat & 1);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr<D8_SMEM>(smem, n, c8)));
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, addr);
}

template<int D8_SMEM>
__device__ __forceinline__ void load_frag_B_trans(
    uint32_t &b0_0, uint32_t &b1_0, uint32_t &b0_1, uint32_t &b1_1,
    uint4 *smem, int k_off, int d_off, int lane)
{
    int mat = lane >> 3;
    int k = k_off + ((mat & 1) << 3) + (lane & 7);
    int c8 = (d_off >> 3) + (mat >> 1);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr<D8_SMEM>(smem, k, c8)));
    ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, addr);
}

template<int D8_SMEM>
__device__ __forceinline__ void load_frag_A_trans(
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    uint4 *smem, int row_off, int k_off, int lane)
{
    int mat = lane >> 3;
    int r = k_off + ((mat >> 1) << 3) + (lane & 7);
    int c8 = (row_off >> 3) + (mat & 1);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr<D8_SMEM>(smem, r, c8)));
    ldmatrix_x4_trans(a0, a1, a2, a3, addr);
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
#endif // __CUDA_ARCH__ >= 750

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16(void *smem_dst, const void *gmem_src, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// SM80+ coalesced async cp.async.cg load of [ROWS, D] FP16 tile into swizzled [ROWS, D8_SMEM] SMEM.
// Clamps OOB global pointer to gmem_head_base with src_bytes=0 for hardware zero-fill + 0 memcheck issues.
template<int ROWS, int D, int THREADS, bool CHECK_BOUNDS = true>
__device__ __forceinline__ void load_tile_cp_async(
    uint4 *smem,
    const __half *gmem_head_base,
    int64_t stride_t,
    int row_start,
    int max_rows)
{
    constexpr int D8 = D >> 3;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int TOTAL = ROWS * D8;
    if constexpr (!CHECK_BOUNDS) {
        (void)max_rows;
    }
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL; idx += THREADS) {
        int r = idx / D8;
        int c8 = idx - r * D8;
        int gr = row_start + r;
        if constexpr (CHECK_BOUNDS) {
            bool valid = (gr < max_rows);
            const void *src = valid
                ? static_cast<const void *>(gmem_head_base + static_cast<int64_t>(gr) * stride_t + (c8 << 3))
                : static_cast<const void *>(gmem_head_base);
            cp_async_16(smem_ptr<D8_SMEM>(smem, r, c8), src, valid ? 16 : 0);
        } else {
            const void *src = static_cast<const void *>(
                gmem_head_base + static_cast<int64_t>(gr) * stride_t + (c8 << 3));
            cp_async_16(smem_ptr<D8_SMEM>(smem, r, c8), src, 16);
        }
    }
}
#endif // __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
// SM75 synchronous coalesced 128-bit load of [ROWS, D] FP16 tile into swizzled [ROWS, D8_SMEM] SMEM.
// Zero-fills OOB rows without dereferencing global memory.
template<int ROWS, int D, int THREADS>
__device__ __forceinline__ void load_tile_sync(
    uint4 *smem,
    const __half *gmem_head_base,
    int64_t stride_t,
    int row_start,
    int max_rows)
{
    constexpr int D8 = D >> 3;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int TOTAL = ROWS * D8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL; idx += THREADS) {
        int r = idx / D8;
        int c8 = idx - r * D8;
        int gr = row_start + r;
        uint4 v = (gr < max_rows)
            ? *reinterpret_cast<const uint4 *>(
                  gmem_head_base + static_cast<int64_t>(gr) * stride_t + (c8 << 3))
            : zero4;
        *smem_ptr<D8_SMEM>(smem, r, c8) = v;
    }
}
#endif // __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 FORWARD (D in {32,64,80,96,128})
// BR=128, BC=64, 8 warps = 256 thr, 2-stage cp.async K/V pipeline (only 2 syncs/tile!)
// ============================================================================
template<int D, bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__(256, (D <= 64 ? 2 : 1)) sdpa_f16_tc_fwd_128x64_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BR = 128;
    constexpr int BC = 64;
    constexpr int THREADS = 256;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr int TILE_U4 = BC * D8_SMEM;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K0 = dyn_smem;
    uint4 *s_K1 = s_K0 + TILE_U4;
    uint4 *s_V0 = s_K1 + TILE_U4;
    uint4 *s_V1 = s_V0 + TILE_U4;

    // 3D L2 head-group swizzle: grid = (G, num_q_tiles, ceil(total_bh / G)).
    // Reverse Q-tile ordering for causal launches heavy tiles in Wave 1 while staying L2-resident.
    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_blk = CAUSAL ? static_cast<int>(gridDim.y - 1u - blockIdx.y)
                       : static_cast<int>(blockIdx.y);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    // Prologue: overlap Q load (via s_V0/s_V1) with cold K[0] load (into s_K0)
    if (q_block + BR <= static_cast<int>(t_q)) {
        load_tile_cp_async<64, D, THREADS, false>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
        load_tile_cp_async<64, D, THREADS, false>(s_V1, Q_head, sq.st, q_block + 64, static_cast<int>(t_q));
    } else {
        load_tile_cp_async<64, D, THREADS, true>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
        load_tile_cp_async<64, D, THREADS, true>(s_V1, Q_head, sq.st, q_block + 64, static_cast<int>(t_q));
    }
    cp_async_commit();
    if (BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint4 *s_Q_half = (warp < 4) ? s_V0 : s_V1;
    int q_warp_row = (warp & 3) * 16;
    uint32_t q_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        load_frag_A<D8_SMEM>(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                             s_Q_half, q_warp_row, kt * 16, lane);
    }
    __syncthreads();

    float O_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    int unmasked_end = CAUSAL ? min(static_cast<int>(t_k), q_block) : static_cast<int>(t_k);
    int unmasked_tiles = unmasked_end / BC;
    if (unmasked_tiles > num_tiles) unmasked_tiles = num_tiles;

#define PROCESS_TILE(K_START_EXPR, ITER_EXPR, NEED_MASK_VAL) \
    do { \
        const int pt_k_start = (K_START_EXPR); \
        const int pt_iter = (ITER_EXPR); \
        constexpr bool pt_need_mask = (NEED_MASK_VAL); \
        int cur = pt_iter & 1; \
        uint4 *s_K_cur = cur ? s_K1 : s_K0; \
        uint4 *s_K_nxt = cur ? s_K0 : s_K1; \
        uint4 *s_V_cur = cur ? s_V1 : s_V0; \
        load_tile_cp_async<BC, D, THREADS, pt_need_mask>(s_V_cur, V_head, sv.st, pt_k_start, static_cast<int>(t_k)); \
        cp_async_commit(); \
        cp_async_wait<1>(); \
        __syncthreads(); \
        float S[8][4]; \
        _Pragma("unroll") \
        for (int nt = 0; nt < 8; ++nt) { \
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (int kt = 0; kt < KT; ++kt) { \
            uint32_t a0 = q_reg[kt][0], a1 = q_reg[kt][1], a2 = q_reg[kt][2], a3 = q_reg[kt][3]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 4; ++nb) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane); \
                int n0 = nb * 2, n1 = n0 + 1; \
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]); \
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]); \
            } \
        } \
        float row_m0 = -INFINITY; \
        float row_m1 = -INFINITY; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 8; ++nt) { \
                int c0 = pt_k_start + nt * 8 + 2 * t; \
                int c1 = c0 + 1; \
                float s0 = S[nt][0] * scale_log2; \
                float s1 = S[nt][1] * scale_log2; \
                float s2 = S[nt][2] * scale_log2; \
                float s3 = S[nt][3] * scale_log2; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) s0 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) s1 = -INFINITY; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) s2 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) s3 = -INFINITY; \
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3; \
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1)); \
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3)); \
            } \
            row_m0 = quad_max(row_m0); \
            row_m1 = quad_max(row_m1); \
        } else { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 8; ++nt) { \
                row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1])); \
                row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3])); \
            } \
            row_m0 = quad_max(row_m0) * scale_log2; \
            row_m1 = quad_max(row_m1) * scale_log2; \
        } \
        float m0_new = fmaxf(m0, row_m0); \
        float m1_new = fmaxf(m1, row_m1); \
        float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new; \
        float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new; \
        if (pt_iter > 0) { \
            float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new); \
            float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new); \
            l0 *= alpha0; \
            l1 *= alpha1; \
            _Pragma("unroll") \
            for (int dt = 0; dt < DT; ++dt) { \
                O_acc[dt][0] *= alpha0; \
                O_acc[dt][1] *= alpha0; \
                O_acc[dt][2] *= alpha1; \
                O_acc[dt][3] *= alpha1; \
            } \
        } \
        float p_sum0 = 0.0f, p_sum1 = 0.0f; \
        uint32_t P_frag[4][4]; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 4; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(S[n0][0] + m0_sub); \
                float p01 = fast_exp2f(S[n0][1] + m0_sub); \
                float p02 = fast_exp2f(S[n0][2] + m1_sub); \
                float p03 = fast_exp2f(S[n0][3] + m1_sub); \
                float p10 = fast_exp2f(S[n1][0] + m0_sub); \
                float p11 = fast_exp2f(S[n1][1] + m0_sub); \
                float p12 = fast_exp2f(S[n1][2] + m1_sub); \
                float p13 = fast_exp2f(S[n1][3] + m1_sub); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 4; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(fmaf(S[n0][0], scale_log2, m0_sub)); \
                float p01 = fast_exp2f(fmaf(S[n0][1], scale_log2, m0_sub)); \
                float p02 = fast_exp2f(fmaf(S[n0][2], scale_log2, m1_sub)); \
                float p03 = fast_exp2f(fmaf(S[n0][3], scale_log2, m1_sub)); \
                float p10 = fast_exp2f(fmaf(S[n1][0], scale_log2, m0_sub)); \
                float p11 = fast_exp2f(fmaf(S[n1][1], scale_log2, m0_sub)); \
                float p12 = fast_exp2f(fmaf(S[n1][2], scale_log2, m1_sub)); \
                float p13 = fast_exp2f(fmaf(S[n1][3], scale_log2, m1_sub)); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } \
        l0 += quad_sum(p_sum0); \
        l1 += quad_sum(p_sum1); \
        m0 = m0_new; \
        m1 = m1_new; \
        bool has_next = (pt_iter + 1 < num_tiles); \
        if (has_next) { \
            if (!pt_need_mask && (pt_iter + 1 < unmasked_tiles)) { \
                load_tile_cp_async<BC, D, THREADS, false>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } else { \
                load_tile_cp_async<BC, D, THREADS, true>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } \
            cp_async_commit(); \
            cp_async_wait<1>(); \
        } else { \
            cp_async_wait<0>(); \
        } \
        __syncthreads(); \
        _Pragma("unroll") \
        for (int kb = 0; kb < 4; ++kb) { \
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3]; \
            _Pragma("unroll") \
            for (int db = 0; db < DT / 2; ++db) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V_cur, kb * 16, db * 16, lane); \
                int d0 = db * 2, d1 = d0 + 1; \
                mma_m16n8k16_f16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]); \
                mma_m16n8k16_f16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]); \
            } \
        } \
    } while (0)

    for (int iter = 0; iter < unmasked_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, false);
    }
    for (int iter = unmasked_tiles; iter < num_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, true);
    }
#undef PROCESS_TILE

    // Stage O[128, D] via free s_K0+s_K1 for 100% coalesced 128-bit uint4 stores!
    uint4 *s_O = s_K0;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int lr0 = warp * 16 + g;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr0, dt))[t] =
            pack_f16_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr1, dt))[t] =
            pack_f16_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
    }
    if constexpr (WRITE_LSE) {
        if (t == 0) {
            if (r0 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
            if (r1 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
    __syncthreads();
    constexpr int D8 = D >> 3;
    constexpr int TOTAL_O_U4 = BR * D8;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_O_U4; idx += THREADS) {
        int r = idx / D8;
        int c8 = idx - r * D8;
        int gr = q_block + r;
        if (gr < static_cast<int>(t_q)) {
            reinterpret_cast<uint4 *>(O_head + static_cast<int64_t>(gr) * so.st)[c8] =
                *smem_ptr<D8_SMEM>(s_O, r, c8);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, total_bh);
#endif
}

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 FORWARD for D=64 (BR=128, BC=64, 4 warps, 32 KB SMEM -> 2 blk/SM)
// Each warp owns 32 Q rows (2 x m16 strips): reuses K/V B-fragments across both strips (2x fewer ldmatrix)!
// ============================================================================
template<bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__(128, 2) sdpa_f16_tc_fwd_d64_128x64_4w_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 64;
    constexpr int BR = 128;
    constexpr int BC = 64;
    constexpr int THREADS = 128;
    constexpr int D8_SMEM = 8;
    constexpr int DT = 8;
    constexpr int KT = 4;
    constexpr int TILE_U4 = BC * D8_SMEM;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K0 = dyn_smem;
    uint4 *s_K1 = s_K0 + TILE_U4;
    uint4 *s_V0 = s_K1 + TILE_U4;
    uint4 *s_V1 = s_V0 + TILE_U4;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_blk = CAUSAL ? static_cast<int>(gridDim.y - 1u - blockIdx.y)
                       : static_cast<int>(blockIdx.y);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0[2] = {q_block + warp * 32 + g, q_block + warp * 32 + 16 + g};
    int r1[2] = {r0[0] + 8, r0[1] + 8};

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    // Overlap Q[128, 64] load (s_V0/s_V1) with cold K[0] load (s_K0)!
    if (q_block + BR <= static_cast<int>(t_q)) {
        load_tile_cp_async<64, D, THREADS, false>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
        load_tile_cp_async<64, D, THREADS, false>(s_V1, Q_head, sq.st, q_block + 64, static_cast<int>(t_q));
    } else {
        load_tile_cp_async<64, D, THREADS, true>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
        load_tile_cp_async<64, D, THREADS, true>(s_V1, Q_head, sq.st, q_block + 64, static_cast<int>(t_q));
    }
    cp_async_commit();
    if (BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint4 *s_Q_half = (warp < 2) ? s_V0 : s_V1;
    int q_half_off = (warp & 1) * 32;
    uint32_t q_reg[2][KT][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            load_frag_A<D8_SMEM>(q_reg[m][kt][0], q_reg[m][kt][1], q_reg[m][kt][2], q_reg[m][kt][3],
                                 s_Q_half, q_half_off + m * 16, kt * 16, lane);
        }
    }
    __syncthreads();

    float O_acc[2][DT][4];
    float m0[2] = {-INFINITY, -INFINITY};
    float m1[2] = {-INFINITY, -INFINITY};
    float l0[2] = {0.0f, 0.0f};
    float l1[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            O_acc[m][dt][0] = 0.0f; O_acc[m][dt][1] = 0.0f;
            O_acc[m][dt][2] = 0.0f; O_acc[m][dt][3] = 0.0f;
        }
    }
    const float scale_log2 = scale * LOG2E_F;

    int unmasked_end = CAUSAL ? min(static_cast<int>(t_k), q_block) : static_cast<int>(t_k);
    int unmasked_tiles = unmasked_end / BC;
    if (unmasked_tiles > num_tiles) unmasked_tiles = num_tiles;

#define PROCESS_TILE(K_START_EXPR, ITER_EXPR, NEED_MASK_VAL) \
    do { \
        const int pt_k_start = (K_START_EXPR); \
        const int pt_iter = (ITER_EXPR); \
        constexpr bool pt_need_mask = (NEED_MASK_VAL); \
        int cur = pt_iter & 1; \
        uint4 *s_K_cur = cur ? s_K1 : s_K0; \
        uint4 *s_K_nxt = cur ? s_K0 : s_K1; \
        uint4 *s_V_cur = cur ? s_V1 : s_V0; \
        load_tile_cp_async<BC, D, THREADS, pt_need_mask>(s_V_cur, V_head, sv.st, pt_k_start, static_cast<int>(t_k)); \
        cp_async_commit(); \
        cp_async_wait<1>(); \
        __syncthreads(); \
        const bool warp_active = !pt_need_mask || !CAUSAL || (q_block + warp * 32 + 31 >= pt_k_start); \
        uint32_t P_frag[2][4][4]; \
        if (warp_active) { \
            float S[2][8][4]; \
            _Pragma("unroll") \
            for (int m = 0; m < 2; ++m) { \
                _Pragma("unroll") \
                for (int nt = 0; nt < 8; ++nt) { \
                    S[m][nt][0] = 0.0f; S[m][nt][1] = 0.0f; \
                    S[m][nt][2] = 0.0f; S[m][nt][3] = 0.0f; \
                } \
            } \
            _Pragma("unroll") \
            for (int kt = 0; kt < KT; ++kt) { \
                _Pragma("unroll") \
                for (int nb = 0; nb < 4; ++nb) { \
                    uint32_t b0_0, b1_0, b0_1, b1_1; \
                    load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane); \
                    int n0 = nb * 2, n1 = n0 + 1; \
                    _Pragma("unroll") \
                    for (int m = 0; m < 2; ++m) { \
                        mma_m16n8k16_f16(S[m][n0][0], S[m][n0][1], S[m][n0][2], S[m][n0][3], \
                                         q_reg[m][kt][0], q_reg[m][kt][1], q_reg[m][kt][2], q_reg[m][kt][3], \
                                         b0_0, b1_0, \
                                         S[m][n0][0], S[m][n0][1], S[m][n0][2], S[m][n0][3]); \
                        mma_m16n8k16_f16(S[m][n1][0], S[m][n1][1], S[m][n1][2], S[m][n1][3], \
                                         q_reg[m][kt][0], q_reg[m][kt][1], q_reg[m][kt][2], q_reg[m][kt][3], \
                                         b0_1, b1_1, \
                                         S[m][n1][0], S[m][n1][1], S[m][n1][2], S[m][n1][3]); \
                    } \
                } \
            } \
            _Pragma("unroll") \
            for (int m = 0; m < 2; ++m) { \
                float row_m0 = -INFINITY, row_m1 = -INFINITY; \
                if constexpr (pt_need_mask) { \
                    _Pragma("unroll") \
                    for (int nt = 0; nt < 8; ++nt) { \
                        int c0 = pt_k_start + nt * 8 + 2 * t; \
                        int c1 = c0 + 1; \
                        float s0 = S[m][nt][0] * scale_log2; \
                        float s1 = S[m][nt][1] * scale_log2; \
                        float s2 = S[m][nt][2] * scale_log2; \
                        float s3 = S[m][nt][3] * scale_log2; \
                        if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0[m])) s0 = -INFINITY; \
                        if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0[m])) s1 = -INFINITY; \
                        if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1[m])) s2 = -INFINITY; \
                        if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1[m])) s3 = -INFINITY; \
                        S[m][nt][0] = s0; S[m][nt][1] = s1; S[m][nt][2] = s2; S[m][nt][3] = s3; \
                        row_m0 = fmaxf(row_m0, fmaxf(s0, s1)); \
                        row_m1 = fmaxf(row_m1, fmaxf(s2, s3)); \
                    } \
                    row_m0 = quad_max(row_m0); \
                    row_m1 = quad_max(row_m1); \
                } else { \
                    _Pragma("unroll") \
                    for (int nt = 0; nt < 8; ++nt) { \
                        row_m0 = fmaxf(row_m0, fmaxf(S[m][nt][0], S[m][nt][1])); \
                        row_m1 = fmaxf(row_m1, fmaxf(S[m][nt][2], S[m][nt][3])); \
                    } \
                    row_m0 = quad_max(row_m0) * scale_log2; \
                    row_m1 = quad_max(row_m1) * scale_log2; \
                } \
                float m0_new = fmaxf(m0[m], row_m0); \
                float m1_new = fmaxf(m1[m], row_m1); \
                float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new; \
                float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new; \
                if (pt_iter > 0) { \
                    float alpha0 = (m0[m] == -INFINITY) ? 0.0f : fast_exp2f(m0[m] - m0_new); \
                    float alpha1 = (m1[m] == -INFINITY) ? 0.0f : fast_exp2f(m1[m] - m1_new); \
                    l0[m] *= alpha0; \
                    l1[m] *= alpha1; \
                    _Pragma("unroll") \
                    for (int dt = 0; dt < DT; ++dt) { \
                        O_acc[m][dt][0] *= alpha0; \
                        O_acc[m][dt][1] *= alpha0; \
                        O_acc[m][dt][2] *= alpha1; \
                        O_acc[m][dt][3] *= alpha1; \
                    } \
                } \
                float p_sum0 = 0.0f, p_sum1 = 0.0f; \
                if constexpr (pt_need_mask) { \
                    _Pragma("unroll") \
                    for (int kb = 0; kb < 4; ++kb) { \
                        int n0 = kb * 2, n1 = n0 + 1; \
                        float p00 = fast_exp2f(S[m][n0][0] + m0_sub); \
                        float p01 = fast_exp2f(S[m][n0][1] + m0_sub); \
                        float p02 = fast_exp2f(S[m][n0][2] + m1_sub); \
                        float p03 = fast_exp2f(S[m][n0][3] + m1_sub); \
                        float p10 = fast_exp2f(S[m][n1][0] + m0_sub); \
                        float p11 = fast_exp2f(S[m][n1][1] + m0_sub); \
                        float p12 = fast_exp2f(S[m][n1][2] + m1_sub); \
                        float p13 = fast_exp2f(S[m][n1][3] + m1_sub); \
                        p_sum0 += (p00 + p01) + (p10 + p11); \
                        p_sum1 += (p02 + p03) + (p12 + p13); \
                        P_frag[m][kb][0] = pack_f16_u32(p00, p01); \
                        P_frag[m][kb][1] = pack_f16_u32(p02, p03); \
                        P_frag[m][kb][2] = pack_f16_u32(p10, p11); \
                        P_frag[m][kb][3] = pack_f16_u32(p12, p13); \
                    } \
                } else { \
                    _Pragma("unroll") \
                    for (int kb = 0; kb < 4; ++kb) { \
                        int n0 = kb * 2, n1 = n0 + 1; \
                        float p00 = fast_exp2f(fmaf(S[m][n0][0], scale_log2, m0_sub)); \
                        float p01 = fast_exp2f(fmaf(S[m][n0][1], scale_log2, m0_sub)); \
                        float p02 = fast_exp2f(fmaf(S[m][n0][2], scale_log2, m1_sub)); \
                        float p03 = fast_exp2f(fmaf(S[m][n0][3], scale_log2, m1_sub)); \
                        float p10 = fast_exp2f(fmaf(S[m][n1][0], scale_log2, m0_sub)); \
                        float p11 = fast_exp2f(fmaf(S[m][n1][1], scale_log2, m0_sub)); \
                        float p12 = fast_exp2f(fmaf(S[m][n1][2], scale_log2, m1_sub)); \
                        float p13 = fast_exp2f(fmaf(S[m][n1][3], scale_log2, m1_sub)); \
                        p_sum0 += (p00 + p01) + (p10 + p11); \
                        p_sum1 += (p02 + p03) + (p12 + p13); \
                        P_frag[m][kb][0] = pack_f16_u32(p00, p01); \
                        P_frag[m][kb][1] = pack_f16_u32(p02, p03); \
                        P_frag[m][kb][2] = pack_f16_u32(p10, p11); \
                        P_frag[m][kb][3] = pack_f16_u32(p12, p13); \
                    } \
                } \
                l0[m] += quad_sum(p_sum0); \
                l1[m] += quad_sum(p_sum1); \
                m0[m] = m0_new; \
                m1[m] = m1_new; \
            } \
        } \
        if (pt_iter + 1 < num_tiles) { \
            if (!pt_need_mask && (pt_iter + 1 < unmasked_tiles)) { \
                load_tile_cp_async<BC, D, THREADS, false>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } else { \
                load_tile_cp_async<BC, D, THREADS, true>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } \
            cp_async_commit(); \
            cp_async_wait<1>(); \
        } else { \
            cp_async_wait<0>(); \
        } \
        __syncthreads(); \
        if (warp_active) { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 4; ++kb) { \
                _Pragma("unroll") \
                for (int db = 0; db < DT / 2; ++db) { \
                    uint32_t b0_0, b1_0, b0_1, b1_1; \
                    load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V_cur, kb * 16, db * 16, lane); \
                    int d0 = db * 2, d1 = d0 + 1; \
                    _Pragma("unroll") \
                    for (int m = 0; m < 2; ++m) { \
                        mma_m16n8k16_f16(O_acc[m][d0][0], O_acc[m][d0][1], O_acc[m][d0][2], O_acc[m][d0][3], \
                                         P_frag[m][kb][0], P_frag[m][kb][1], P_frag[m][kb][2], P_frag[m][kb][3], \
                                         b0_0, b1_0, \
                                         O_acc[m][d0][0], O_acc[m][d0][1], O_acc[m][d0][2], O_acc[m][d0][3]); \
                        mma_m16n8k16_f16(O_acc[m][d1][0], O_acc[m][d1][1], O_acc[m][d1][2], O_acc[m][d1][3], \
                                         P_frag[m][kb][0], P_frag[m][kb][1], P_frag[m][kb][2], P_frag[m][kb][3], \
                                         b0_1, b1_1, \
                                         O_acc[m][d1][0], O_acc[m][d1][1], O_acc[m][d1][2], O_acc[m][d1][3]); \
                    } \
                } \
            } \
        } \
    } while (0)

    for (int iter = 0; iter < unmasked_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, false);
    }
    for (int iter = unmasked_tiles; iter < num_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, true);
    }
#undef PROCESS_TILE

    // Stage O[128, 64] via free s_K0+s_K1 (16 KB) for 100% coalesced 128-bit uint4 stores!
    uint4 *s_O = s_K0;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        float inv_l0 = (l0[m] > 0.0f) ? (1.0f / l0[m]) : 0.0f;
        float inv_l1 = (l1[m] > 0.0f) ? (1.0f / l1[m]) : 0.0f;
        int lr0 = warp * 32 + m * 16 + g;
        int lr1 = lr0 + 8;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr0, dt))[t] =
                pack_f16_u32(O_acc[m][dt][0] * inv_l0, O_acc[m][dt][1] * inv_l0);
            reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr1, dt))[t] =
                pack_f16_u32(O_acc[m][dt][2] * inv_l1, O_acc[m][dt][3] * inv_l1);
        }
        if constexpr (WRITE_LSE) {
            if (t == 0) {
                if (r0[m] < static_cast<int>(t_q)) {
                    LSE[bh * t_q + static_cast<uint64_t>(r0[m])] =
                        (l0[m] > 0.0f) ? ((m0[m] + log2f(l0[m])) * LN2_F) : -INFINITY;
                }
                if (r1[m] < static_cast<int>(t_q)) {
                    LSE[bh * t_q + static_cast<uint64_t>(r1[m])] =
                        (l1[m] > 0.0f) ? ((m1[m] + log2f(l1[m])) * LN2_F) : -INFINITY;
                }
            }
        }
    }
    __syncthreads();
    constexpr int TOTAL_O_U4 = BR * (D >> 3);
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_O_U4; idx += THREADS) {
        int r = idx >> 3;
        int c8 = idx & 7;
        int gr = q_block + r;
        if (gr < static_cast<int>(t_q)) {
            reinterpret_cast<uint4 *>(O_head + static_cast<int64_t>(gr) * so.st)[c8] =
                *smem_ptr<D8_SMEM>(s_O, r, c8);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, total_bh);
#endif
}

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 FORWARD for D=128 (BR=64, BC=64, 4 warps, 48 KB SMEM -> 2 blk/SM)
// s_K0(16KB) + s_K1(16KB) + s_V(16KB) = 48 KB, doubling occupancy on Ada L4 (58 SMs).
// ============================================================================
template<bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__(128, 2) sdpa_f16_tc_fwd_d128_64x64_4w_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int BR = 64;
    constexpr int BC = 64;
    constexpr int THREADS = 128;
    constexpr int D8_SMEM = 16;
    constexpr int DT = 16;
    constexpr int KT = 8;
    constexpr int TILE_U4 = BC * D8_SMEM;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K0 = dyn_smem;
    uint4 *s_K1 = s_K0 + TILE_U4;
    uint4 *s_V  = s_K1 + TILE_U4;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_blk = CAUSAL ? static_cast<int>(gridDim.y - 1u - blockIdx.y)
                       : static_cast<int>(blockIdx.y);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    // Overlap Q[64, 128] load (s_V) with cold K[0] load (s_K0)!
    if (q_block + BR <= static_cast<int>(t_q)) {
        load_tile_cp_async<BR, D, THREADS, false>(s_V, Q_head, sq.st, q_block, static_cast<int>(t_q));
    } else {
        load_tile_cp_async<BR, D, THREADS, true>(s_V, Q_head, sq.st, q_block, static_cast<int>(t_q));
    }
    cp_async_commit();
    if (BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint32_t q_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        load_frag_A<D8_SMEM>(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                             s_V, warp * 16, kt * 16, lane);
    }
    __syncthreads();

    float O_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    int unmasked_end = CAUSAL ? min(static_cast<int>(t_k), q_block) : static_cast<int>(t_k);
    int unmasked_tiles = unmasked_end / BC;
    if (unmasked_tiles > num_tiles) unmasked_tiles = num_tiles;

#define PROCESS_TILE(K_START_EXPR, ITER_EXPR, NEED_MASK_VAL) \
    do { \
        const int pt_k_start = (K_START_EXPR); \
        const int pt_iter = (ITER_EXPR); \
        constexpr bool pt_need_mask = (NEED_MASK_VAL); \
        int cur = pt_iter & 1; \
        uint4 *s_K_cur = cur ? s_K1 : s_K0; \
        uint4 *s_K_nxt = cur ? s_K0 : s_K1; \
        load_tile_cp_async<BC, D, THREADS, pt_need_mask>(s_V, V_head, sv.st, pt_k_start, static_cast<int>(t_k)); \
        cp_async_commit(); \
        cp_async_wait<1>(); \
        __syncthreads(); \
        float S[8][4]; \
        _Pragma("unroll") \
        for (int nt = 0; nt < 8; ++nt) { \
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (int kt = 0; kt < KT; ++kt) { \
            uint32_t a0 = q_reg[kt][0], a1 = q_reg[kt][1], a2 = q_reg[kt][2], a3 = q_reg[kt][3]; \
            _Pragma("unroll") \
            for (int nb = 0; nb < 4; ++nb) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane); \
                int n0 = nb * 2, n1 = n0 + 1; \
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]); \
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]); \
            } \
        } \
        float row_m0 = -INFINITY, row_m1 = -INFINITY; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 8; ++nt) { \
                int c0 = pt_k_start + nt * 8 + 2 * t; \
                int c1 = c0 + 1; \
                float s0 = S[nt][0] * scale_log2; \
                float s1 = S[nt][1] * scale_log2; \
                float s2 = S[nt][2] * scale_log2; \
                float s3 = S[nt][3] * scale_log2; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) s0 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) s1 = -INFINITY; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) s2 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) s3 = -INFINITY; \
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3; \
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1)); \
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3)); \
            } \
            row_m0 = quad_max(row_m0); \
            row_m1 = quad_max(row_m1); \
        } else { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 8; ++nt) { \
                row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1])); \
                row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3])); \
            } \
            row_m0 = quad_max(row_m0) * scale_log2; \
            row_m1 = quad_max(row_m1) * scale_log2; \
        } \
        float m0_new = fmaxf(m0, row_m0); \
        float m1_new = fmaxf(m1, row_m1); \
        float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new; \
        float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new; \
        if (pt_iter > 0) { \
            float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new); \
            float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new); \
            l0 *= alpha0; \
            l1 *= alpha1; \
            _Pragma("unroll") \
            for (int dt = 0; dt < DT; ++dt) { \
                O_acc[dt][0] *= alpha0; \
                O_acc[dt][1] *= alpha0; \
                O_acc[dt][2] *= alpha1; \
                O_acc[dt][3] *= alpha1; \
            } \
        } \
        float p_sum0 = 0.0f, p_sum1 = 0.0f; \
        uint32_t P_frag[4][4]; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 4; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(S[n0][0] + m0_sub); \
                float p01 = fast_exp2f(S[n0][1] + m0_sub); \
                float p02 = fast_exp2f(S[n0][2] + m1_sub); \
                float p03 = fast_exp2f(S[n0][3] + m1_sub); \
                float p10 = fast_exp2f(S[n1][0] + m0_sub); \
                float p11 = fast_exp2f(S[n1][1] + m0_sub); \
                float p12 = fast_exp2f(S[n1][2] + m1_sub); \
                float p13 = fast_exp2f(S[n1][3] + m1_sub); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 4; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(fmaf(S[n0][0], scale_log2, m0_sub)); \
                float p01 = fast_exp2f(fmaf(S[n0][1], scale_log2, m0_sub)); \
                float p02 = fast_exp2f(fmaf(S[n0][2], scale_log2, m1_sub)); \
                float p03 = fast_exp2f(fmaf(S[n0][3], scale_log2, m1_sub)); \
                float p10 = fast_exp2f(fmaf(S[n1][0], scale_log2, m0_sub)); \
                float p11 = fast_exp2f(fmaf(S[n1][1], scale_log2, m0_sub)); \
                float p12 = fast_exp2f(fmaf(S[n1][2], scale_log2, m1_sub)); \
                float p13 = fast_exp2f(fmaf(S[n1][3], scale_log2, m1_sub)); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } \
        l0 += quad_sum(p_sum0); \
        l1 += quad_sum(p_sum1); \
        m0 = m0_new; \
        m1 = m1_new; \
        if (pt_iter + 1 < num_tiles) { \
            if (!pt_need_mask && (pt_iter + 1 < unmasked_tiles)) { \
                load_tile_cp_async<BC, D, THREADS, false>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } else { \
                load_tile_cp_async<BC, D, THREADS, true>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } \
            cp_async_commit(); \
            cp_async_wait<1>(); \
        } else { \
            cp_async_wait<0>(); \
        } \
        __syncthreads(); \
        _Pragma("unroll") \
        for (int kb = 0; kb < 4; ++kb) { \
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3]; \
            _Pragma("unroll") \
            for (int db = 0; db < DT / 2; ++db) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, kb * 16, db * 16, lane); \
                int d0 = db * 2, d1 = d0 + 1; \
                mma_m16n8k16_f16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]); \
                mma_m16n8k16_f16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]); \
            } \
        } \
        if (pt_iter + 1 < num_tiles) __syncthreads(); \
    } while (0)

    for (int iter = 0; iter < unmasked_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, false);
    }
    for (int iter = unmasked_tiles; iter < num_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, true);
    }
#undef PROCESS_TILE

    // Stage O[64, 128] via free s_K0 (16 KB) for 100% coalesced 128-bit uint4 stores!
    uint4 *s_O = s_K0;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int lr0 = warp * 16 + g;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr0, dt))[t] =
            pack_f16_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr1, dt))[t] =
            pack_f16_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
    }
    if constexpr (WRITE_LSE) {
        if (t == 0) {
            if (r0 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
            if (r1 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
    __syncthreads();
    constexpr int TOTAL_O_U4 = BR * (D >> 3);
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_O_U4; idx += THREADS) {
        int r = idx >> 4;
        int c8 = idx & 15;
        int gr = q_block + r;
        if (gr < static_cast<int>(t_q)) {
            reinterpret_cast<uint4 *>(O_head + static_cast<int64_t>(gr) * so.st)[c8] =
                *smem_ptr<D8_SMEM>(s_O, r, c8);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, total_bh);
#endif
}

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 FORWARD for D=256 (BR=64, BC=32, 4 warps)
// s_Q(32KB) + s_K[2](32KB) + s_V(16KB) = 80 KB SMEM, zero register spills.
// ============================================================================
template<bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__(128, 1) sdpa_f16_tc_fwd_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 256;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int THREADS = 128;
    constexpr int D8_SMEM = 32;
    constexpr int DT = 32;
    constexpr int KT = 16;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_K0 = s_Q  + BR * D8_SMEM;
    uint4 *s_K1 = s_K0 + BC * D8_SMEM;
    uint4 *s_V  = s_K1 + BC * D8_SMEM;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_blk = CAUSAL ? static_cast<int>(gridDim.y - 1u - blockIdx.y)
                       : static_cast<int>(blockIdx.y);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    if (q_block + BR <= static_cast<int>(t_q)) {
        load_tile_cp_async<BR, D, THREADS, false>(s_Q, Q_head, sq.st, q_block, static_cast<int>(t_q));
    } else {
        load_tile_cp_async<BR, D, THREADS, true>(s_Q, Q_head, sq.st, q_block, static_cast<int>(t_q));
    }
    if (BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K0, K_head, sk.st, 0, static_cast<int>(t_k));
    }
    cp_async_commit();

    float O_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    int unmasked_end = CAUSAL ? min(static_cast<int>(t_k), q_block) : static_cast<int>(t_k);
    int unmasked_tiles = unmasked_end / BC;
    if (unmasked_tiles > num_tiles) unmasked_tiles = num_tiles;

#define PROCESS_TILE(K_START_EXPR, ITER_EXPR, NEED_MASK_VAL) \
    do { \
        const int pt_k_start = (K_START_EXPR); \
        const int pt_iter = (ITER_EXPR); \
        constexpr bool pt_need_mask = (NEED_MASK_VAL); \
        int cur = pt_iter & 1; \
        uint4 *s_K_cur = cur ? s_K1 : s_K0; \
        uint4 *s_K_nxt = cur ? s_K0 : s_K1; \
        load_tile_cp_async<BC, D, THREADS, pt_need_mask>(s_V, V_head, sv.st, pt_k_start, static_cast<int>(t_k)); \
        cp_async_commit(); \
        cp_async_wait<1>(); \
        __syncthreads(); \
        float S[4][4]; \
        _Pragma("unroll") \
        for (int nt = 0; nt < 4; ++nt) { \
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (int kt = 0; kt < KT; ++kt) { \
            uint32_t a0, a1, a2, a3; \
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane); \
            _Pragma("unroll") \
            for (int nb = 0; nb < 2; ++nb) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane); \
                int n0 = nb * 2, n1 = n0 + 1; \
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]); \
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]); \
            } \
        } \
        float row_m0 = -INFINITY, row_m1 = -INFINITY; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 4; ++nt) { \
                int c0 = pt_k_start + nt * 8 + 2 * t; \
                int c1 = c0 + 1; \
                float s0 = S[nt][0] * scale_log2; \
                float s1 = S[nt][1] * scale_log2; \
                float s2 = S[nt][2] * scale_log2; \
                float s3 = S[nt][3] * scale_log2; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) s0 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) s1 = -INFINITY; \
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) s2 = -INFINITY; \
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) s3 = -INFINITY; \
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3; \
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1)); \
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3)); \
            } \
            row_m0 = quad_max(row_m0); \
            row_m1 = quad_max(row_m1); \
        } else { \
            _Pragma("unroll") \
            for (int nt = 0; nt < 4; ++nt) { \
                row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1])); \
                row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3])); \
            } \
            row_m0 = quad_max(row_m0) * scale_log2; \
            row_m1 = quad_max(row_m1) * scale_log2; \
        } \
        float m0_new = fmaxf(m0, row_m0); \
        float m1_new = fmaxf(m1, row_m1); \
        float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new; \
        float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new; \
        if (pt_iter > 0) { \
            float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new); \
            float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new); \
            l0 *= alpha0; l1 *= alpha1; \
            _Pragma("unroll") \
            for (int dt = 0; dt < DT; ++dt) { \
                O_acc[dt][0] *= alpha0; O_acc[dt][1] *= alpha0; \
                O_acc[dt][2] *= alpha1; O_acc[dt][3] *= alpha1; \
            } \
        } \
        float p_sum0 = 0.0f, p_sum1 = 0.0f; \
        uint32_t P_frag[2][4]; \
        if constexpr (pt_need_mask) { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 2; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(S[n0][0] + m0_sub); \
                float p01 = fast_exp2f(S[n0][1] + m0_sub); \
                float p02 = fast_exp2f(S[n0][2] + m1_sub); \
                float p03 = fast_exp2f(S[n0][3] + m1_sub); \
                float p10 = fast_exp2f(S[n1][0] + m0_sub); \
                float p11 = fast_exp2f(S[n1][1] + m0_sub); \
                float p12 = fast_exp2f(S[n1][2] + m1_sub); \
                float p13 = fast_exp2f(S[n1][3] + m1_sub); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int kb = 0; kb < 2; ++kb) { \
                int n0 = kb * 2, n1 = n0 + 1; \
                float p00 = fast_exp2f(fmaf(S[n0][0], scale_log2, m0_sub)); \
                float p01 = fast_exp2f(fmaf(S[n0][1], scale_log2, m0_sub)); \
                float p02 = fast_exp2f(fmaf(S[n0][2], scale_log2, m1_sub)); \
                float p03 = fast_exp2f(fmaf(S[n0][3], scale_log2, m1_sub)); \
                float p10 = fast_exp2f(fmaf(S[n1][0], scale_log2, m0_sub)); \
                float p11 = fast_exp2f(fmaf(S[n1][1], scale_log2, m0_sub)); \
                float p12 = fast_exp2f(fmaf(S[n1][2], scale_log2, m1_sub)); \
                float p13 = fast_exp2f(fmaf(S[n1][3], scale_log2, m1_sub)); \
                p_sum0 += (p00 + p01) + (p10 + p11); \
                p_sum1 += (p02 + p03) + (p12 + p13); \
                P_frag[kb][0] = pack_f16_u32(p00, p01); \
                P_frag[kb][1] = pack_f16_u32(p02, p03); \
                P_frag[kb][2] = pack_f16_u32(p10, p11); \
                P_frag[kb][3] = pack_f16_u32(p12, p13); \
            } \
        } \
        l0 += quad_sum(p_sum0); \
        l1 += quad_sum(p_sum1); \
        m0 = m0_new; m1 = m1_new; \
        if (pt_iter + 1 < num_tiles) { \
            if (!pt_need_mask && (pt_iter + 1 < unmasked_tiles)) { \
                load_tile_cp_async<BC, D, THREADS, false>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } else { \
                load_tile_cp_async<BC, D, THREADS, true>(s_K_nxt, K_head, sk.st, pt_k_start + BC, static_cast<int>(t_k)); \
            } \
            cp_async_commit(); \
            cp_async_wait<1>(); \
        } else { \
            cp_async_wait<0>(); \
        } \
        __syncthreads(); \
        _Pragma("unroll") \
        for (int kb = 0; kb < 2; ++kb) { \
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3]; \
            _Pragma("unroll") \
            for (int db = 0; db < DT / 2; ++db) { \
                uint32_t b0_0, b1_0, b0_1, b1_1; \
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, kb * 16, db * 16, lane); \
                int d0 = db * 2, d1 = d0 + 1; \
                mma_m16n8k16_f16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]); \
                mma_m16n8k16_f16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]); \
            } \
        } \
        __syncthreads(); \
    } while (0)

    for (int iter = 0; iter < unmasked_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, false);
    }
    for (int iter = unmasked_tiles; iter < num_tiles; ++iter) {
        PROCESS_TILE(iter * BC, iter, true);
    }
#undef PROCESS_TILE

    // Stage O[64, 256] via free s_Q (32 KB) for 100% coalesced 128-bit uint4 stores!
    uint4 *s_O = s_Q;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int lr0 = warp * 16 + g;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr0, dt))[t] =
            pack_f16_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr1, dt))[t] =
            pack_f16_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
    }
    if constexpr (WRITE_LSE) {
        if (t == 0) {
            if (r0 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
            if (r1 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
    __syncthreads();
    constexpr int TOTAL_O_U4 = BR * (D >> 3);
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_O_U4; idx += THREADS) {
        int r = idx >> 5;
        int c8 = idx & 31;
        int gr = q_block + r;
        if (gr < static_cast<int>(t_q)) {
            reinterpret_cast<uint4 *>(O_head + static_cast<int64_t>(gr) * so.st)[c8] =
                *smem_ptr<D8_SMEM>(s_O, r, c8);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, total_bh);
#endif
}

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 BACKWARD dQ (Q-parallel, ZERO atomics)
// D<=64: BR=128, BC=64, 8 warps, s_Q+s_dO+s_K[2]+s_V[2] (32KB/64KB)
// D=80,96,128: BR=64, BC=64, 4 warps, s_Q+s_dO+s_K[2]+s_V[1] (80KB)
// ============================================================================
template<int D, bool CAUSAL>
__global__ void __launch_bounds__((D <= 64 ? 256 : 128), 1) sdpa_f16_tc_bwd_dq_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BR = (D <= 64) ? 128 : 64;
    constexpr int BC = 64;
    constexpr int THREADS = (D <= 64) ? 256 : 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr bool DOUBLE_V = (D <= 64);

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_dO = s_Q  + BR * D8_SMEM;
    uint4 *s_K0 = s_dO + BR * D8_SMEM;
    uint4 *s_K1 = s_K0 + BC * D8_SMEM;
    uint4 *s_V0 = s_K1 + BC * D8_SMEM;
    uint4 *s_V1 = DOUBLE_V ? (s_V0 + BC * D8_SMEM) : s_V0;

    int q_blk = CAUSAL ? static_cast<int>(gridDim.x - 1 - blockIdx.x) : static_cast<int>(blockIdx.x);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = blockIdx.y;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq)  * sq.sh;
    const __half *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;
    const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq)  * sdo.sh;
    __half *dQ_head = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    load_tile_cp_async<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_block, static_cast<int>(t_q));
    load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_block, static_cast<int>(t_q));
    load_tile_cp_async<BC, D, THREADS>(s_K0, K_head,  sk.st,  0,       static_cast<int>(t_k));
    cp_async_commit();

    float lse0 = (r0 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r0)] * LOG2E_F) : 0.0f;
    float lse1 = (r1 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r1)] * LOG2E_F) : 0.0f;
    float dr0  = (r0 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r0)] : 0.0f;
    float dr1  = (r1 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r1)] : 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    float dQ_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dQ_acc[dt][0] = 0.0f; dQ_acc[dt][1] = 0.0f;
        dQ_acc[dt][2] = 0.0f; dQ_acc[dt][3] = 0.0f;
    }

    for (int iter = 0; iter < num_tiles; ++iter) {
        int k_start = iter * BC;
        int cur = iter & 1;
        uint4 *s_K_cur = cur ? s_K1 : s_K0;
        uint4 *s_K_nxt = cur ? s_K0 : s_K1;
        uint4 *s_V_cur = cur ? s_V1 : s_V0;

        load_tile_cp_async<BC, D, THREADS>(s_V_cur, V_head, sv.st, k_start, static_cast<int>(t_k));
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        // 1. S = Q @ K^T
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        bool need_mask = (k_start + BC > static_cast<int>(t_k)) ||
                         (CAUSAL && (k_start + BC - 1 > q_block + warp * 16));
        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = k_start + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                S[nt][0] = (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) ? 0.0f : fast_exp2f(fmaf(S[nt][0], scale_log2, -lse0));
                S[nt][1] = (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) ? 0.0f : fast_exp2f(fmaf(S[nt][1], scale_log2, -lse0));
                S[nt][2] = (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) ? 0.0f : fast_exp2f(fmaf(S[nt][2], scale_log2, -lse1));
                S[nt][3] = (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) ? 0.0f : fast_exp2f(fmaf(S[nt][3], scale_log2, -lse1));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                S[nt][0] = fast_exp2f(fmaf(S[nt][0], scale_log2, -lse0));
                S[nt][1] = fast_exp2f(fmaf(S[nt][1], scale_log2, -lse0));
                S[nt][2] = fast_exp2f(fmaf(S[nt][2], scale_log2, -lse1));
                S[nt][3] = fast_exp2f(fmaf(S[nt][3], scale_log2, -lse1));
            }
        }

        // Wait for V[iter] before dP = dO @ V^T (s_K_cur is still needed in step 3, so prefetch K_nxt after step 2)
        cp_async_wait<0>();
        __syncthreads();

        // 2. dP = dO @ V^T
        float dP[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V_cur, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
            }
        }

        // Overlap K[iter+1] load into s_K_nxt with dQ += dS @ s_K_cur.
        // Safe because s_K_nxt was last read in iter-1 (2 syncthreads ago).
        if (iter + 1 < num_tiles) {
            load_tile_cp_async<BC, D, THREADS>(s_K_nxt, K_head, sk.st, k_start + BC, static_cast<int>(t_k));
            cp_async_commit();
        }

        // 3. dQ += dS @ s_K_cur
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            uint32_t a0 = pack_f16_u32(S[n0][0] * (dP[n0][0] - dr0) * scale, S[n0][1] * (dP[n0][1] - dr0) * scale);
            uint32_t a1 = pack_f16_u32(S[n0][2] * (dP[n0][2] - dr1) * scale, S[n0][3] * (dP[n0][3] - dr1) * scale);
            uint32_t a2 = pack_f16_u32(S[n1][0] * (dP[n1][0] - dr0) * scale, S[n1][1] * (dP[n1][1] - dr0) * scale);
            uint32_t a3 = pack_f16_u32(S[n1][2] * (dP[n1][2] - dr1) * scale, S[n1][3] * (dP[n1][3] - dr1) * scale);
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3]);
                mma_m16n8k16_f16(dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3]);
            }
        }
        if constexpr (!DOUBLE_V) {
            __syncthreads();
        }
    }

    if (r0 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r0) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][0], v1 = dQ_acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) {
                float2 prev = unpack_f16_u32(*dst);
                v0 += prev.x; v1 += prev.y;
            }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r1) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][2], v1 = dQ_acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) {
                float2 prev = unpack_f16_u32(*dst);
                v0 += prev.x; v1 += prev.y;
            }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row, dQ, sdq, accumulate_dq);
#endif
}

// SM80+ D=256 Backward dQ (BR=64, BC=32, 4 warps = 128 thr, 96 KB SMEM)
template<bool CAUSAL>
__global__ void __launch_bounds__(128, 1) sdpa_f16_tc_bwd_dq_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 256, BR = 64, BC = 32, THREADS = 128, D8_SMEM = 32, DT = 32, KT = 16;
    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_dO = s_Q  + BR * D8_SMEM;
    uint4 *s_K  = s_dO + BR * D8_SMEM;
    uint4 *s_V  = s_K  + BC * D8_SMEM;

    int q_blk = CAUSAL ? static_cast<int>(gridDim.x - 1 - blockIdx.x) : static_cast<int>(blockIdx.x);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = blockIdx.y;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq)  * sq.sh;
    const __half *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;
    const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq)  * sdo.sh;
    __half *dQ_head = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int r0 = q_block + warp * 16 + g, r1 = r0 + 8;

    load_tile_cp_async<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_block, static_cast<int>(t_q));
    load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_block, static_cast<int>(t_q));
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float lse0 = (r0 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r0)] * LOG2E_F) : 0.0f;
    float lse1 = (r1 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r1)] * LOG2E_F) : 0.0f;
    float dr0  = (r0 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r0)] : 0.0f;
    float dr1  = (r1 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r1)] : 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    float dQ_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dQ_acc[dt][0] = 0.0f; dQ_acc[dt][1] = 0.0f; dQ_acc[dt][2] = 0.0f; dQ_acc[dt][3] = 0.0f;
    }

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }

    for (int k_start = 0; k_start < k_limit; k_start += BC) {
        load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_start, static_cast<int>(t_k));
        load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_start, static_cast<int>(t_k));
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float S[4][4], dP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
            dP[nt][0] = dP[nt][1] = dP[nt][2] = dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
            }
        }
        bool need_mask = (k_start + BC > static_cast<int>(t_k)) ||
                         (CAUSAL && (k_start + BC - 1 > q_block + warp * 16));
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            int c00 = k_start + n0 * 8 + 2 * t, c01 = c00 + 1;
            int c10 = k_start + n1 * 8 + 2 * t, c11 = c10 + 1;
            float p00 = (need_mask && (c00 >= static_cast<int>(t_k) || (CAUSAL && c00 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n0][0], scale_log2, -lse0));
            float p01 = (need_mask && (c01 >= static_cast<int>(t_k) || (CAUSAL && c01 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n0][1], scale_log2, -lse0));
            float p02 = (need_mask && (c00 >= static_cast<int>(t_k) || (CAUSAL && c00 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n0][2], scale_log2, -lse1));
            float p03 = (need_mask && (c01 >= static_cast<int>(t_k) || (CAUSAL && c01 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n0][3], scale_log2, -lse1));
            float p10 = (need_mask && (c10 >= static_cast<int>(t_k) || (CAUSAL && c10 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n1][0], scale_log2, -lse0));
            float p11 = (need_mask && (c11 >= static_cast<int>(t_k) || (CAUSAL && c11 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n1][1], scale_log2, -lse0));
            float p12 = (need_mask && (c10 >= static_cast<int>(t_k) || (CAUSAL && c10 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n1][2], scale_log2, -lse1));
            float p13 = (need_mask && (c11 >= static_cast<int>(t_k) || (CAUSAL && c11 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n1][3], scale_log2, -lse1));

            uint32_t a0 = pack_f16_u32(p00 * (dP[n0][0] - dr0) * scale, p01 * (dP[n0][1] - dr0) * scale);
            uint32_t a1 = pack_f16_u32(p02 * (dP[n0][2] - dr1) * scale, p03 * (dP[n0][3] - dr1) * scale);
            uint32_t a2 = pack_f16_u32(p10 * (dP[n1][0] - dr0) * scale, p11 * (dP[n1][1] - dr0) * scale);
            uint32_t a3 = pack_f16_u32(p12 * (dP[n1][2] - dr1) * scale, p13 * (dP[n1][3] - dr1) * scale);
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3]);
                mma_m16n8k16_f16(dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3]);
            }
        }
        __syncthreads();
    }

    if (r0 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r0) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][0], v1 = dQ_acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) { float2 prev = unpack_f16_u32(*dst); v0 += prev.x; v1 += prev.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r1) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][2], v1 = dQ_acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) { float2 prev = unpack_f16_u32(*dst); v0 += prev.x; v1 += prev.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row, dQ, sdq, accumulate_dq);
#endif
}

// ============================================================================
// SM80+ FP16 Tensor Core FlashAttention-2 BACKWARD dK + dV (KV-parallel, ZERO atomics, ZERO GQA scratch)
// Grid: (ceil(t_k / BC), batch * h_kv). Loops over all gqa = h_q / h_kv query heads in registers.
// D<=64: BC=128, BR=64, 8 warps, s_K+s_V+s_Q[2]+s_dO[2] (33KB/65KB)
// D=80,96,128: BC=64, BR=64, 4 warps, s_K+s_V+s_Q[2]+s_dO[1] (80.75KB)
// ============================================================================
template<int D, bool CAUSAL>
__global__ void __launch_bounds__((D <= 64 ? 256 : 128), 1) sdpa_f16_tc_bwd_dkdv_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = (D <= 64) ? 128 : 64;
    constexpr int BR = 64;
    constexpr int THREADS = (D <= 64) ? 256 : 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr bool DOUBLE_DO = (D <= 64);

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K   = dyn_smem;
    uint4 *s_V   = s_K   + BC * D8_SMEM;
    uint4 *s_Q0  = s_V   + BC * D8_SMEM;
    uint4 *s_Q1  = s_Q0  + BR * D8_SMEM;
    uint4 *s_dO0 = s_Q1  + BR * D8_SMEM;
    uint4 *s_dO1 = DOUBLE_DO ? (s_dO0 + BR * D8_SMEM) : s_dO0;
    float *s_lse0  = reinterpret_cast<float *>(s_dO1 + BR * D8_SMEM);
    float *s_lse1  = s_lse0 + BR;
    float *s_drow0 = s_lse1 + BR;
    float *s_drow1 = DOUBLE_DO ? (s_drow0 + BR) : s_drow0;

    int k_block = static_cast<int>(blockIdx.x) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t bkv = blockIdx.y;
    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = dK_opt ? (V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh) : nullptr;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + warp * 16 + g;
    int k1 = k0 + 8;

    load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    if (dK_opt) {
        load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dK_acc[DT][4];
    float dV_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int q_begin = CAUSAL ? k_block : 0;
    const int num_q_tiles = (static_cast<int>(t_q) > q_begin)
        ? ((static_cast<int>(t_q) - q_begin + BR - 1) / BR)
        : 0;

    if (num_q_tiles > 0) {
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hkv * gqa + gq;
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;

            // Prefetch first Q tile for this query head into s_Q0
            load_tile_cp_async<BR, D, THREADS>(s_Q0, Q_head, sq.st, q_begin, static_cast<int>(t_q));
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q_begin + threadIdx.x;
                s_lse0[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
            }

            for (int iter = 0; iter < num_q_tiles; ++iter) {
                int q_start = q_begin + iter * BR;
                int cur = iter & 1;
                uint4 *s_Q_cur  = cur ? s_Q1  : s_Q0;
                uint4 *s_Q_nxt  = cur ? s_Q0  : s_Q1;
                uint4 *s_dO_cur = cur ? s_dO1 : s_dO0;
                float *s_lse_c  = cur ? s_lse1 : s_lse0;
                float *s_lse_n  = cur ? s_lse0 : s_lse1;
                float *s_drow_c = cur ? s_drow1 : s_drow0;

                // Overlap dO[iter] cp.async with S^T = K @ Q[iter]^T
                load_tile_cp_async<BR, D, THREADS>(s_dO_cur, dO_head, sdo.st, q_start, static_cast<int>(t_q));
                cp_async_commit();
                if (threadIdx.x < BR) {
                    int qr = q_start + threadIdx.x;
                    s_drow_c[threadIdx.x] = (qr < static_cast<int>(t_q))
                        ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                }
                cp_async_wait<1>();
                __syncthreads();

                // 1. S^T[16, 64] = K[16, D] @ Q[64, D]^T
                float ST[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    ST[nt][0] = 0.0f; ST[nt][1] = 0.0f; ST[nt][2] = 0.0f; ST[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q_cur, nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                        mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                    }
                }

                // 2. Compute P^T -> PT_frag
                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (CAUSAL && (q_start < k_block + warp * 16 + 16));
                uint32_t PT_frag[4][4];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    int q00 = q_start + n0 * 8 + 2 * t, q01 = q00 + 1;
                    int q10 = q_start + n1 * 8 + 2 * t, q11 = q10 + 1;
                    float lse00 = s_lse_c[n0 * 8 + 2 * t];
                    float lse01 = s_lse_c[n0 * 8 + 2 * t + 1];
                    float lse10 = s_lse_c[n1 * 8 + 2 * t];
                    float lse11 = s_lse_c[n1 * 8 + 2 * t + 1];

                    float p00 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][0], scale_log2, -lse00));
                    float p01 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][1], scale_log2, -lse01));
                    float p02 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][2], scale_log2, -lse00));
                    float p03 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][3], scale_log2, -lse01));
                    float p10 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][0], scale_log2, -lse10));
                    float p11 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][1], scale_log2, -lse11));
                    float p12 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][2], scale_log2, -lse10));
                    float p13 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][3], scale_log2, -lse11));

                    PT_frag[kb][0] = pack_f16_u32(p00, p01);
                    PT_frag[kb][1] = pack_f16_u32(p02, p03);
                    PT_frag[kb][2] = pack_f16_u32(p10, p11);
                    PT_frag[kb][3] = pack_f16_u32(p12, p13);
                }

                // Wait for dO[iter], then overlap Q[iter+1] load into s_Q_nxt during steps 3-5
                cp_async_wait<0>();
                __syncthreads();
                if (iter + 1 < num_q_tiles) {
                    int q_nxt = q_start + BR;
                    load_tile_cp_async<BR, D, THREADS>(s_Q_nxt, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse_n[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                    }
                }

                // 3. dV_acc += P^T @ dO
                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0 = PT_frag[kb][0], a1 = PT_frag[kb][1], a2 = PT_frag[kb][2], a3 = PT_frag[kb][3];
                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO_cur, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }

                // 4. dP^T = V @ dO^T & 5. dK_acc += dS^T @ Q
                if (dK_opt) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        ST[nt][0] = 0.0f; ST[nt][1] = 0.0f; ST[nt][2] = 0.0f; ST[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_V, warp * 16, kt * 16, lane);
                        #pragma unroll
                        for (int nb = 0; nb < 4; ++nb) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO_cur, nb * 16, kt * 16, lane);
                            int n0 = nb * 2, n1 = n0 + 1;
                            mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                            mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                        }
                    }
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        int n0 = kb * 2, n1 = n0 + 1;
                        float2 p0_lo = unpack_f16_u32(PT_frag[kb][0]);
                        float2 p0_hi = unpack_f16_u32(PT_frag[kb][1]);
                        float2 p1_lo = unpack_f16_u32(PT_frag[kb][2]);
                        float2 p1_hi = unpack_f16_u32(PT_frag[kb][3]);
                        float dr00 = s_drow_c[n0 * 8 + 2 * t];
                        float dr01 = s_drow_c[n0 * 8 + 2 * t + 1];
                        float dr10 = s_drow_c[n1 * 8 + 2 * t];
                        float dr11 = s_drow_c[n1 * 8 + 2 * t + 1];

                        uint32_t a0 = pack_f16_u32(p0_lo.x * (ST[n0][0] - dr00) * scale, p0_lo.y * (ST[n0][1] - dr01) * scale);
                        uint32_t a1 = pack_f16_u32(p0_hi.x * (ST[n0][2] - dr00) * scale, p0_hi.y * (ST[n0][3] - dr01) * scale);
                        uint32_t a2 = pack_f16_u32(p1_lo.x * (ST[n1][0] - dr10) * scale, p1_lo.y * (ST[n1][1] - dr11) * scale);
                        uint32_t a3 = pack_f16_u32(p1_hi.x * (ST[n1][2] - dr10) * scale, p1_hi.y * (ST[n1][3] - dr11) * scale);

                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q_cur, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }
                if constexpr (!DOUBLE_DO) {
                    __syncthreads();
                }
            }
            // Barrier before next GQA query head reuses s_Q0/s_lse0
            if (gq + 1 < gqa) {
                __syncthreads();
            }
        }
    }

    if (dK_opt) {
        __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        if (k0 < static_cast<int>(t_k)) {
            __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = pack_f16_u32(kv0, kv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = pack_f16_u32(kv0, kv1);
            }
        }
    }
    if (dV_opt) {
        __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        if (k0 < static_cast<int>(t_k)) {
            __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = pack_f16_u32(vv0, vv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = pack_f16_u32(vv0, vv1);
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv);
#endif
}

// SM80+ D=256 Backward dK / dV (BC=32, BR=32, 2 warps = 64 thr, grid.z=0 -> dV, grid.z=1 -> dK; 64.25 KB SMEM, 0 spills)
template<bool CAUSAL>
__global__ void __launch_bounds__(64, 1) sdpa_f16_tc_bwd_dkdv_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 256, BC = 32, BR = 32, THREADS = 64, D8_SMEM = 32, DT = 32, KT = 16;
    const bool compute_dk = (blockIdx.z == 1);
    if (compute_dk && !dK_opt) return;
    if (!compute_dk && !dV_opt) return;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K  = dyn_smem;
    uint4 *s_V  = s_K  + BC * D8_SMEM;
    uint4 *s_Q  = s_V  + BC * D8_SMEM;
    uint4 *s_dO = s_Q  + BR * D8_SMEM;
    float *s_lse  = reinterpret_cast<float *>(s_dO + BR * D8_SMEM);
    float *s_drow = s_lse + BR;

    int k_block = static_cast<int>(blockIdx.x) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t bkv = blockIdx.y;
    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = compute_dk ? (V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh) : nullptr;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int k0 = k_block + warp * 16 + g, k1 = k0 + 8;

    load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    if (compute_dk) {
        load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f; acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int q_begin = CAUSAL ? k_block : 0;

    for (uint64_t gq = 0; gq < gqa; ++gq) {
        uint64_t hq = hkv * gqa + gq;
        uint64_t bh = b * h_q + hq;
        const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
        const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;

        for (int q_start = q_begin; q_start < static_cast<int>(t_q); q_start += BR) {
            load_tile_cp_async<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_start, static_cast<int>(t_q));
            load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_start, static_cast<int>(t_q));
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q_start + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }
            cp_async_wait<0>();
            __syncthreads();

            float ST[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { ST[nt][0] = ST[nt][1] = ST[nt][2] = ST[nt][3] = 0.0f; }
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint32_t a0, a1, a2, a3;
                load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                #pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, nb * 16, kt * 16, lane);
                    int n0 = nb * 2, n1 = n0 + 1;
                    mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                    mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                }
            }
            bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                             (CAUSAL && (q_start < k_block + warp * 16 + 16));
            uint32_t PT_frag[2][4];
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int n0 = kb * 2, n1 = n0 + 1;
                int q00 = q_start + n0 * 8 + 2 * t, q01 = q00 + 1;
                int q10 = q_start + n1 * 8 + 2 * t, q11 = q10 + 1;
                float lse00 = s_lse[n0 * 8 + 2 * t], lse01 = s_lse[n0 * 8 + 2 * t + 1];
                float lse10 = s_lse[n1 * 8 + 2 * t], lse11 = s_lse[n1 * 8 + 2 * t + 1];
                float p00 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][0], scale_log2, -lse00));
                float p01 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][1], scale_log2, -lse01));
                float p02 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][2], scale_log2, -lse00));
                float p03 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][3], scale_log2, -lse01));
                float p10 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][0], scale_log2, -lse10));
                float p11 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][1], scale_log2, -lse11));
                float p12 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][2], scale_log2, -lse10));
                float p13 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][3], scale_log2, -lse11));
                PT_frag[kb][0] = pack_f16_u32(p00, p01);
                PT_frag[kb][1] = pack_f16_u32(p02, p03);
                PT_frag[kb][2] = pack_f16_u32(p10, p11);
                PT_frag[kb][3] = pack_f16_u32(p12, p13);
            }

            if (!compute_dk) {
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint32_t a0 = PT_frag[kb][0], a1 = PT_frag[kb][1], a2 = PT_frag[kb][2], a3 = PT_frag[kb][3];
                    #pragma unroll
                    for (int db = 0; db < DT / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3]);
                        mma_m16n8k16_f16(acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3]);
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) { ST[nt][0] = ST[nt][1] = ST[nt][2] = ST[nt][3] = 0.0f; }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_V, warp * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 2; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                        mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                    }
                }
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    float2 p0_lo = unpack_f16_u32(PT_frag[kb][0]);
                    float2 p0_hi = unpack_f16_u32(PT_frag[kb][1]);
                    float2 p1_lo = unpack_f16_u32(PT_frag[kb][2]);
                    float2 p1_hi = unpack_f16_u32(PT_frag[kb][3]);
                    float dr00 = s_drow[n0 * 8 + 2 * t], dr01 = s_drow[n0 * 8 + 2 * t + 1];
                    float dr10 = s_drow[n1 * 8 + 2 * t], dr11 = s_drow[n1 * 8 + 2 * t + 1];
                    uint32_t a0 = pack_f16_u32(p0_lo.x * (ST[n0][0] - dr00) * scale, p0_lo.y * (ST[n0][1] - dr01) * scale);
                    uint32_t a1 = pack_f16_u32(p0_hi.x * (ST[n0][2] - dr00) * scale, p0_hi.y * (ST[n0][3] - dr01) * scale);
                    uint32_t a2 = pack_f16_u32(p1_lo.x * (ST[n1][0] - dr10) * scale, p1_lo.y * (ST[n1][1] - dr11) * scale);
                    uint32_t a3 = pack_f16_u32(p1_hi.x * (ST[n1][2] - dr10) * scale, p1_hi.y * (ST[n1][3] - dr11) * scale);
                    #pragma unroll
                    for (int db = 0; db < DT / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3]);
                        mma_m16n8k16_f16(acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    __half *dst_head = compute_dk
        ? (dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh)
        : (dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh);
    int64_t st = compute_dk ? sdk.st : sdv.st;
    int accum = compute_dk ? accumulate_dk : accumulate_dv;

    if (k0 < static_cast<int>(t_k)) {
        __half *row = dst_head + static_cast<int64_t>(k0) * st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = acc[dt][0], v1 = acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accum) { float2 p = unpack_f16_u32(*dst); v0 += p.x; v1 += p.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (k1 < static_cast<int>(t_k)) {
        __half *row = dst_head + static_cast<int64_t>(k1) * st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = acc[dt][2], v1 = acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accum) { float2 p = unpack_f16_u32(*dst); v0 += p.x; v1 += p.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv);
#endif
}

// ============================================================================
// SM80+ Single-Pass 5-Matmul Fused FP16 Backward Kernels + Shared Utilities
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void atomic_add_f16x2(uint32_t *addr, float v0, float v1) {
    if (v0 == 0.0f && v1 == 0.0f) return;
    uint32_t old = *addr;
    uint32_t assumed;
    do {
        assumed = old;
        float2 cur = unpack_f16_u32(assumed);
        uint32_t desired = pack_f16_u32(cur.x + v0, cur.y + v1);
        old = atomicCAS(addr, assumed, desired);
    } while (assumed != old);
}
#endif

__global__ void sdpa_f16_zero_kv_kernel(
    uint64_t h_kv, uint64_t t_k, uint64_t d,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk, int zero_dk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv, int zero_dv)
{
    uint64_t k_idx = static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint64_t bkv = blockIdx.y;
    if (k_idx >= t_k) return;
    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    unsigned lane = threadIdx.x & 31u;
    const uint64_t d8 = d >> 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (zero_dk && dK_opt) {
        uint4 *dst = reinterpret_cast<uint4 *>(
            dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh + static_cast<int64_t>(k_idx) * sdk.st);
        for (uint64_t i = lane; i < d8; i += 32) {
            dst[i] = z4;
        }
    }
    if (zero_dv && dV_opt) {
        uint4 *dst = reinterpret_cast<uint4 *>(
            dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh + static_cast<int64_t>(k_idx) * sdv.st);
        for (uint64_t i = lane; i < d8; i += 32) {
            dst[i] = z4;
        }
    }
}

// SM80+ 4-Warp (128-thread) 1D-Split Fused Backward for D=64 (BC=64, BR=64, 48.5 KB SMEM -> 2 blk/SM on L4)
// Register dS_frag -> dQ_tmp, coalesced XOR-swizzled SMEM dQ staging, optional GQA atomic K/V parallelism.
template<bool CAUSAL, bool GQA_ATOMIC_KV>
__global__ void __launch_bounds__(128, 2) sdpa_f16_tc_bwd_fused_d64_4w_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t h_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 64, BC = 64, BR = 64, THREADS = 128, D8_SMEM = 8, DT = 8, KT = 4;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_P    = s_dO + BR * D8_SMEM;
    uint4 *s_dS   = s_P  + BR * 8;
    float *s_lse  = reinterpret_cast<float *>(s_dS + BR * 8);
    float *s_drow = s_lse + BR;

    // 3D L2 head-group swizzle: grid = (G, num_k_tiles, ceil(h_dim / G))
    uint64_t h_block = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
    if (h_block >= h_dim) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t b, hkv, hq_self, gq_idx = 0ULL;
    if constexpr (GQA_ATOMIC_KV) {
        uint64_t total_bkv = h_dim / gqa;
        gq_idx = h_block / total_bkv;
        uint64_t bkv_idx = h_block - gq_idx * total_bkv;
        b = bkv_idx / h_kv;
        hkv = bkv_idx - b * h_kv;
        hq_self = hkv * gqa + gq_idx;
    } else {
        b = h_block / h_kv;
        hkv = h_block - b * h_kv;
        hq_self = hkv * gqa;
    }

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;

    int wg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;

    load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dK_acc[DT][4];
    float dV_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int total_q_tiles = (static_cast<int>(t_q) + BR - 1) / BR;
    const int q_start_tile = CAUSAL ? (k_block / BR) : 0;
    const int num_active_q = total_q_tiles - q_start_tile;

    if (num_active_q > 0) {
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_start_tile + rel) * BR;
        };
        constexpr uint64_t GQ_COUNT = 1ULL;
        uint64_t gq_iters = GQA_ATOMIC_KV ? GQ_COUNT : gqa;
        for (uint64_t gq = 0; gq < gq_iters; ++gq) {
            uint64_t hq = GQA_ATOMIC_KV ? hq_self : (hq_self + gq);
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum + (bh * t_q) * static_cast<uint64_t>(D);

            int q0 = q_start_of(0);
            load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q0, static_cast<int>(t_q));
            load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q0 + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                cp_async_wait<0>();
                __syncthreads();

                // 1. S = Q @ K^T -> P -> s_P
                float P_reg[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    P_reg[nt][0] = 0.0f; P_reg[nt][1] = 0.0f; P_reg[nt][2] = 0.0f; P_reg[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, wg * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3], a0, a1, a2, a3, b0_0, b1_0, P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3]);
                        mma_m16n8k16_f16(P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3], a0, a1, a2, a3, b0_1, b1_1, P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3]);
                    }
                }
                float lse0 = s_lse[wg * 16 + g], lse1 = s_lse[wg * 16 + g + 8];
                int qr0 = q_start + wg * 16 + g, qr1 = qr0 + 8;
                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (k_block + BC > static_cast<int>(t_k)) ||
                                 (CAUSAL && (q_start < k_block + BC));
                if (need_mask) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int kc0 = k_block + nt * 8 + 2 * t, kc1 = kc0 + 1;
                        float p0 = (qr0 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr0))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0));
                        float p1 = (qr0 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr0))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0));
                        float p2 = (qr1 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr1))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1));
                        float p3 = (qr1 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr1))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1));
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = pack_f16_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = pack_f16_u32(p2, p3);
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        float p0 = fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0));
                        float p1 = fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0));
                        float p2 = fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1));
                        float p3 = fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1));
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = pack_f16_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = pack_f16_u32(p2, p3);
                    }
                }

                // 2. dP = dO @ V^T -> dS_frag (reg) + s_dS (SMEM)
                float dP[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, wg * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                        mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
                    }
                }
                float dr0 = s_drow[wg * 16 + g], dr1 = s_drow[wg * 16 + g + 8];
                uint32_t dS_frag[4][4];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    float ds0 = P_reg[n0][0] * (dP[n0][0] - dr0) * scale;
                    float ds1 = P_reg[n0][1] * (dP[n0][1] - dr0) * scale;
                    float ds2 = P_reg[n0][2] * (dP[n0][2] - dr1) * scale;
                    float ds3 = P_reg[n0][3] * (dP[n0][3] - dr1) * scale;
                    float ds4 = P_reg[n1][0] * (dP[n1][0] - dr0) * scale;
                    float ds5 = P_reg[n1][1] * (dP[n1][1] - dr0) * scale;
                    float ds6 = P_reg[n1][2] * (dP[n1][2] - dr1) * scale;
                    float ds7 = P_reg[n1][3] * (dP[n1][3] - dr1) * scale;
                    uint32_t u0 = pack_f16_u32(ds0, ds1);
                    uint32_t u1 = pack_f16_u32(ds2, ds3);
                    uint32_t u2 = pack_f16_u32(ds4, ds5);
                    uint32_t u3 = pack_f16_u32(ds6, ds7);
                    dS_frag[kb][0] = u0; dS_frag[kb][1] = u1; dS_frag[kb][2] = u2; dS_frag[kb][3] = u3;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     n0))[t] = u0;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, n0))[t] = u1;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     n1))[t] = u2;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, n1))[t] = u3;
                }

                // 3. dQ_tmp = dS_frag (reg) @ s_K -> ZERO SMEM read of s_dS
                float dQ_tmp[DT][4];
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    dQ_tmp[dt][0] = 0.0f; dQ_tmp[dt][1] = 0.0f; dQ_tmp[dt][2] = 0.0f; dQ_tmp[dt][3] = 0.0f;
                }
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    uint32_t a0 = dS_frag[kb][0], a1 = dS_frag[kb][1], a2 = dS_frag[kb][2], a3 = dS_frag[kb][3];
                    #pragma unroll
                    for (int db = 0; db < DT / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        mma_m16n8k16_f16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                    }
                }

                // Wait for s_P & s_dS to be visible to all warps
                __syncthreads();

                // 4. dV_acc += s_P^T @ s_dO; dK_acc += s_dS^T @ s_Q
                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_P, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }
                if (dK_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }

                // All warps finished reading s_Q, s_dO, s_P, s_dS, s_lse, s_drow
                __syncthreads();
                if (iter + 1 < num_active_q) {
                    int q_nxt = q_start_of(iter + 1);
                    load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                        s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                    }
                }

                // 5. Stage all 64x64 FP32 dQ_tmp into s_P+s_dS (16 KB) & emit 100% coalesced 128B warp atomicAdds
                float2 *s_dQ2 = reinterpret_cast<float2 *>(s_P);
                int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                int swz0 = (lr0 & 7) << 2, swz1 = (lr1 & 7) << 2;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    int c2 = dt * 4 + t;
                    s_dQ2[lr0 * 32 + (c2 ^ swz0)] = make_float2(dQ_tmp[dt][0], dQ_tmp[dt][1]);
                    s_dQ2[lr1 * 32 + (c2 ^ swz1)] = make_float2(dQ_tmp[dt][2], dQ_tmp[dt][3]);
                }
                __syncthreads();
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    int lr = wg * 16 + step;
                    int qr = q_start + lr;
                    if (qr < static_cast<int>(t_q)) {
                        const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lr * 32);
                        float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                        int swz = (lr & 7) << 3;
                        atomicAdd(g_row + lane,      s_row[lane ^ swz]);
                        atomicAdd(g_row + lane + 32, s_row[(lane + 32) ^ swz]);
                    }
                }
            }
        }
    }

    if constexpr (GQA_ATOMIC_KV) {
        for (int phase = 0; phase < 2; ++phase) {
            bool do_dk = (phase == static_cast<int>(gq_idx & 1ULL));
            if (do_dk && dK_opt) {
                __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][0], dK_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][2], dK_acc[dt][3]);
                    }
                }
            }
            if (!do_dk && dV_opt) {
                __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][0], dV_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][2], dV_acc[dt][3]);
                    }
                }
            }
        }
    } else {
        if (dK_opt) {
            __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
        }
        if (dV_opt) {
            __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dQ_accum, dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv, h_dim);
#endif
}

// SM80+ 5-Matmul 2D-Warp-Split Fused Backward for D in {96, 128} (BC=64, BR=64, 8 warps = 256 thr)
// SMEM: 80.5 KB (D=96, 2-pass 16 KB staging) / 96.5 KB (D=128, 1-pass 32 KB staging).
template<int D, bool CAUSAL, bool GQA_ATOMIC_KV>
__global__ void __launch_bounds__(256, 1) sdpa_f16_tc_bwd_fused_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t h_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = 64;
    constexpr int BR = 64;
    constexpr int THREADS = 256;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT_HALF = (D >> 3) / 2;
    constexpr int KT = D >> 4;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_P    = s_dO + BR * D8_SMEM;
    uint4 *s_dS   = s_P  + BR * 8;
    constexpr int STAGING_U4 = (D == 128) ? 2048 : 1024;
    float *s_lse  = reinterpret_cast<float *>(s_P + STAGING_U4);
    float *s_drow = s_lse + BR;

    // 3D L2 head-group swizzle: grid = (G, num_k_tiles, ceil(h_dim / G))
    uint64_t h_block = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
    if (h_block >= h_dim) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t b, hkv, hq_self, gq_idx = 0ULL;
    if constexpr (GQA_ATOMIC_KV) {
        uint64_t total_bkv = h_dim / gqa;
        gq_idx = h_block / total_bkv;
        uint64_t bkv_idx = h_block - gq_idx * total_bkv;
        b = bkv_idx / h_kv;
        hkv = bkv_idx - b * h_kv;
        hq_self = hkv * gqa + gq_idx;
    } else {
        b = h_block / h_kv;
        hkv = h_block - b * h_kv;
        hq_self = hkv * gqa;
    }

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;

    int warp = threadIdx.x >> 5;
    int wg = warp & 3;
    int wh = warp >> 2;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;
    int d_base = wh * (D / 2);

    load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dK_acc[DT_HALF][4];
    float dV_acc[DT_HALF][4];
    #pragma unroll
    for (int dt = 0; dt < DT_HALF; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int total_q_tiles = (static_cast<int>(t_q) + BR - 1) / BR;
    const int q_start_tile = CAUSAL ? (k_block / BR) : 0;
    const int num_active_q = total_q_tiles - q_start_tile;

    if (num_active_q > 0) {
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_start_tile + rel) * BR;
        };
        constexpr uint64_t GQ_COUNT = 1ULL;
        uint64_t gq_iters = GQA_ATOMIC_KV ? GQ_COUNT : gqa;
        for (uint64_t gq = 0; gq < gq_iters; ++gq) {
            uint64_t hq = GQA_ATOMIC_KV ? hq_self : (hq_self + gq);
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum + (bh * t_q) * static_cast<uint64_t>(D);

            int q0 = q_start_of(0);
            load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q0, static_cast<int>(t_q));
            load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q0 + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                cp_async_wait<0>();
                __syncthreads();

                // 1. S = Q @ K^T -> P -> s_P
                float P_reg[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    P_reg[nt][0] = 0.0f; P_reg[nt][1] = 0.0f; P_reg[nt][2] = 0.0f; P_reg[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, wg * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 2; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, wh * 32 + nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3], a0, a1, a2, a3, b0_0, b1_0, P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3]);
                        mma_m16n8k16_f16(P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3], a0, a1, a2, a3, b0_1, b1_1, P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3]);
                    }
                }
                float lse0 = s_lse[wg * 16 + g], lse1 = s_lse[wg * 16 + g + 8];
                int qr0 = q_start + wg * 16 + g, qr1 = qr0 + 8;
                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (k_block + BC > static_cast<int>(t_k)) ||
                                 (CAUSAL && (q_start < k_block + BC));
                if (need_mask) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int kc0 = k_block + wh * 32 + nt * 8 + 2 * t, kc1 = kc0 + 1;
                        float p0 = (qr0 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr0))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0));
                        float p1 = (qr0 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr0))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0));
                        float p2 = (qr1 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr1))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1));
                        float p3 = (qr1 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr1))
                            ? 0.0f : fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1));
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = pack_f16_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = pack_f16_u32(p2, p3);
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float p0 = fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0));
                        float p1 = fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0));
                        float p2 = fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1));
                        float p3 = fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1));
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = pack_f16_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = pack_f16_u32(p2, p3);
                    }
                }

                // 2. dP = dO @ V^T -> dS -> s_dS
                float dP[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, wg * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < 2; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, wh * 32 + nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                        mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
                    }
                }
                float dr0 = s_drow[wg * 16 + g], dr1 = s_drow[wg * 16 + g + 8];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float ds0 = P_reg[nt][0] * (dP[nt][0] - dr0) * scale;
                    float ds1 = P_reg[nt][1] * (dP[nt][1] - dr0) * scale;
                    float ds2 = P_reg[nt][2] * (dP[nt][2] - dr1) * scale;
                    float ds3 = P_reg[nt][3] * (dP[nt][3] - dr1) * scale;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     wh * 4 + nt))[t] = pack_f16_u32(ds0, ds1);
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, wh * 4 + nt))[t] = pack_f16_u32(ds2, ds3);
                }

                // Wait for s_P & s_dS to be visible to all warps
                __syncthreads();

                // 3. dV_acc += s_P^T @ s_dO; dK_acc += s_dS^T @ s_Q; dQ_tmp = s_dS @ s_K
                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_P, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }
                if (dK_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }
                float dQ_tmp[DT_HALF][4];
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    dQ_tmp[dt][0] = 0.0f; dQ_tmp[dt][1] = 0.0f; dQ_tmp[dt][2] = 0.0f; dQ_tmp[dt][3] = 0.0f;
                }
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<8>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                    #pragma unroll
                    for (int db = 0; db < DT_HALF / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, d_base + db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        mma_m16n8k16_f16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                    }
                }

                // Wait for all warps to finish reading s_Q, s_dO, s_P, s_dS, s_lse, s_drow
                __syncthreads();
                if (iter + 1 < num_active_q) {
                    int q_nxt = q_start_of(iter + 1);
                    load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                        s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                    }
                }

                // 4. Coalesced SMEM dQ staging into s_P union (1-pass 32KB for D=128; 2-pass 16KB for D=96)
                if constexpr (D == 128) {
                    float2 *s_dQ2 = reinterpret_cast<float2 *>(s_P);
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    int swz0 = (lr0 & 7) << 2, swz1 = (lr1 & 7) << 2;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        int c2 = wh * 32 + dt * 4 + t;
                        s_dQ2[lr0 * 64 + (c2 ^ swz0)] = make_float2(dQ_tmp[dt][0], dQ_tmp[dt][1]);
                        s_dQ2[lr1 * 64 + (c2 ^ swz1)] = make_float2(dQ_tmp[dt][2], dQ_tmp[dt][3]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 8; ++step) {
                        int lr = warp * 8 + step;
                        int qr = q_start + lr;
                        if (qr < static_cast<int>(t_q)) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lr * 64);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                            int swz = (lr & 7) << 3;
                            #pragma unroll
                            for (int cb = 0; cb < 4; ++cb) {
                                int c = cb * 32 + lane;
                                atomicAdd(g_row + c, s_row[c ^ swz]);
                            }
                        }
                    }
                } else {
                    int lr_half = wg * 8 + g;
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        float *s_dQ = reinterpret_cast<float *>(s_P);
                        float *my_row = s_dQ + lr_half * 100 + d_base;
                        #pragma unroll
                        for (int dt = 0; dt < DT_HALF; ++dt) {
                            my_row[dt * 8 + 2 * t]     = dQ_tmp[dt][pass * 2];
                            my_row[dt * 8 + 2 * t + 1] = dQ_tmp[dt][pass * 2 + 1];
                        }
                        __syncthreads();
                        #pragma unroll
                        for (int step = 0; step < 4; ++step) {
                            int lrh = warp * 4 + step;
                            int lr = (lrh >> 3) * 16 + (lrh & 7) + pass * 8;
                            int qr = q_start + lr;
                            if (qr < static_cast<int>(t_q)) {
                                const float *s_row = s_dQ + lrh * 100;
                                float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                                #pragma unroll
                                for (int cb = 0; cb < 3; ++cb) {
                                    int c = cb * 32 + lane;
                                    atomicAdd(g_row + c, s_row[c]);
                                }
                            }
                        }
                        if (pass == 0) __syncthreads();
                    }
                }
            }
        }
    }

    if constexpr (GQA_ATOMIC_KV) {
        for (int phase = 0; phase < 2; ++phase) {
            bool do_dk = (phase == static_cast<int>(gq_idx & 1ULL));
            if (do_dk && dK_opt) {
                __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][0], dK_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][2], dK_acc[dt][3]);
                    }
                }
            }
            if (!do_dk && dV_opt) {
                __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][0], dV_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][2], dV_acc[dt][3]);
                    }
                }
            }
        }
    } else {
        if (dK_opt) {
            __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
        }
        if (dV_opt) {
            __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dQ_accum, dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv, h_dim);
#endif
}

// SM80+ 5-Matmul 2D-Warp-Split Fused Backward for D=256 (BC=32, BR=32, 4 warps = 128 thr, 68.25 KB SMEM)
// Coalesced 2-pass SMEM dQ staging in s_dO (16 KB) + optional GQA atomic K/V parallelism.
template<bool CAUSAL, bool GQA_ATOMIC_KV>
__global__ void __launch_bounds__(128, 1) sdpa_f16_tc_bwd_fused_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t h_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 256, BC = 32, BR = 32, THREADS = 128, D8_SMEM = 32, DT_HALF = 16, KT = 16;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_P    = s_dO + BR * D8_SMEM;
    uint4 *s_dS   = s_P  + BR * 4;
    float *s_lse  = reinterpret_cast<float *>(s_dS + BR * 4);
    float *s_drow = s_lse + BR;

    // 3D L2 head-group swizzle: grid = (G, num_k_tiles, ceil(h_dim / G))
    uint64_t h_block = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
    if (h_block >= h_dim) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t b, hkv, hq_self, gq_idx = 0ULL;
    if constexpr (GQA_ATOMIC_KV) {
        uint64_t total_bkv = h_dim / gqa;
        gq_idx = h_block / total_bkv;
        uint64_t bkv_idx = h_block - gq_idx * total_bkv;
        b = bkv_idx / h_kv;
        hkv = bkv_idx - b * h_kv;
        hq_self = hkv * gqa + gq_idx;
    } else {
        b = h_block / h_kv;
        hkv = h_block - b * h_kv;
        hq_self = hkv * gqa;
    }

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;

    int warp = threadIdx.x >> 5;
    int wg = warp & 1;
    int wh = warp >> 1;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;
    int d_base = wh * 128;

    load_tile_cp_async<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    load_tile_cp_async<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dK_acc[DT_HALF][4];
    float dV_acc[DT_HALF][4];
    #pragma unroll
    for (int dt = 0; dt < DT_HALF; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int total_q_tiles = (static_cast<int>(t_q) + BR - 1) / BR;
    const int q_start_tile = CAUSAL ? (k_block / BR) : 0;
    const int num_active_q = total_q_tiles - q_start_tile;

    if (num_active_q > 0) {
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_start_tile + rel) * BR;
        };
        constexpr uint64_t GQ_COUNT = 1ULL;
        uint64_t gq_iters = GQA_ATOMIC_KV ? GQ_COUNT : gqa;
        for (uint64_t gq = 0; gq < gq_iters; ++gq) {
            uint64_t hq = GQA_ATOMIC_KV ? hq_self : (hq_self + gq);
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum + (bh * t_q) * static_cast<uint64_t>(D);

            int q0 = q_start_of(0);
            load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q0, static_cast<int>(t_q));
            load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q0 + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                cp_async_wait<0>();
                __syncthreads();

                float P_reg[2][4];
                P_reg[0][0] = P_reg[0][1] = P_reg[0][2] = P_reg[0][3] = 0.0f;
                P_reg[1][0] = P_reg[1][1] = P_reg[1][2] = P_reg[1][3] = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, wg * 16, kt * 16, lane);
                    load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, wh * 16, kt * 16, lane);
                    mma_m16n8k16_f16(P_reg[0][0], P_reg[0][1], P_reg[0][2], P_reg[0][3], a0, a1, a2, a3, b0_0, b1_0, P_reg[0][0], P_reg[0][1], P_reg[0][2], P_reg[0][3]);
                    mma_m16n8k16_f16(P_reg[1][0], P_reg[1][1], P_reg[1][2], P_reg[1][3], a0, a1, a2, a3, b0_1, b1_1, P_reg[1][0], P_reg[1][1], P_reg[1][2], P_reg[1][3]);
                }
                float lse0 = s_lse[wg * 16 + g], lse1 = s_lse[wg * 16 + g + 8];
                int qr0 = q_start + wg * 16 + g, qr1 = qr0 + 8;
                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (k_block + BC > static_cast<int>(t_k)) ||
                                 (CAUSAL && (q_start < k_block + BC));
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int kc0 = k_block + wh * 16 + nt * 8 + 2 * t, kc1 = kc0 + 1;
                    float p0 = (need_mask && (qr0 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr0)))
                        ? 0.0f : fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0));
                    float p1 = (need_mask && (qr0 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr0)))
                        ? 0.0f : fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0));
                    float p2 = (need_mask && (qr1 >= static_cast<int>(t_q) || kc0 >= static_cast<int>(t_k) || (CAUSAL && kc0 > qr1)))
                        ? 0.0f : fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1));
                    float p3 = (need_mask && (qr1 >= static_cast<int>(t_q) || kc1 >= static_cast<int>(t_k) || (CAUSAL && kc1 > qr1)))
                        ? 0.0f : fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1));
                    P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                    reinterpret_cast<uint32_t *>(smem_ptr<4>(s_P, wg * 16 + g,     wh * 2 + nt))[t] = pack_f16_u32(p0, p1);
                    reinterpret_cast<uint32_t *>(smem_ptr<4>(s_P, wg * 16 + g + 8, wh * 2 + nt))[t] = pack_f16_u32(p2, p3);
                }

                float dP[2][4];
                dP[0][0] = dP[0][1] = dP[0][2] = dP[0][3] = 0.0f;
                dP[1][0] = dP[1][1] = dP[1][2] = dP[1][3] = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, wg * 16, kt * 16, lane);
                    load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, wh * 16, kt * 16, lane);
                    mma_m16n8k16_f16(dP[0][0], dP[0][1], dP[0][2], dP[0][3], a0, a1, a2, a3, b0_0, b1_0, dP[0][0], dP[0][1], dP[0][2], dP[0][3]);
                    mma_m16n8k16_f16(dP[1][0], dP[1][1], dP[1][2], dP[1][3], a0, a1, a2, a3, b0_1, b1_1, dP[1][0], dP[1][1], dP[1][2], dP[1][3]);
                }
                float dr0 = s_drow[wg * 16 + g], dr1 = s_drow[wg * 16 + g + 8];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    float ds0 = P_reg[nt][0] * (dP[nt][0] - dr0) * scale;
                    float ds1 = P_reg[nt][1] * (dP[nt][1] - dr0) * scale;
                    float ds2 = P_reg[nt][2] * (dP[nt][2] - dr1) * scale;
                    float ds3 = P_reg[nt][3] * (dP[nt][3] - dr1) * scale;
                    reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g,     wh * 2 + nt))[t] = pack_f16_u32(ds0, ds1);
                    reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g + 8, wh * 2 + nt))[t] = pack_f16_u32(ds2, ds3);
                }

                __syncthreads();

                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 2; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<4>(a0, a1, a2, a3, s_P, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }
                if (dK_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 2; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<4>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }
                float dQ_tmp[DT_HALF][4];
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    dQ_tmp[dt][0] = 0.0f; dQ_tmp[dt][1] = 0.0f; dQ_tmp[dt][2] = 0.0f; dQ_tmp[dt][3] = 0.0f;
                }
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<4>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                    #pragma unroll
                    for (int db = 0; db < DT_HALF / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, d_base + db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        mma_m16n8k16_f16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                    }
                }

                __syncthreads();
                int q_nxt = (iter + 1 < num_active_q) ? q_start_of(iter + 1) : 0;
                if (iter + 1 < num_active_q) {
                    load_tile_cp_async<BR, D, THREADS>(s_Q, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                        s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                    }
                }

                // Stage dQ_tmp in s_dO (16 KB = 16 rows x 128 float2) in 2 coalesced passes
                float2 *s_dQ2 = reinterpret_cast<float2 *>(s_dO);
                int lr_half = wg * 8 + g;
                int swz2 = (lr_half & 7) << 2;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        int c2 = wh * 64 + dt * 4 + t;
                        s_dQ2[lr_half * 128 + (c2 ^ swz2)] =
                            make_float2(dQ_tmp[dt][pass * 2], dQ_tmp[dt][pass * 2 + 1]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        int lrh = warp * 4 + step;
                        int lr = (lrh >> 3) * 16 + (lrh & 7) + pass * 8;
                        int qr = q_start + lr;
                        if (qr < static_cast<int>(t_q)) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lrh * 128);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                            int swz = (lrh & 7) << 3;
                            #pragma unroll
                            for (int cb = 0; cb < 8; ++cb) {
                                int c = cb * 32 + lane;
                                atomicAdd(g_row + c, s_row[c ^ swz]);
                            }
                        }
                    }
                    if (pass == 0) __syncthreads();
                }

                if (iter + 1 < num_active_q) {
                    __syncthreads();
                    load_tile_cp_async<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    cp_async_commit();
                }
            }
            if (gq + 1 < gq_iters) __syncthreads();
        }
    }

    if constexpr (GQA_ATOMIC_KV) {
        for (int phase = 0; phase < 2; ++phase) {
            bool do_dk = (phase == static_cast<int>(gq_idx & 1ULL));
            if (do_dk && dK_opt) {
                __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][0], dK_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][2], dK_acc[dt][3]);
                    }
                }
            }
            if (!do_dk && dV_opt) {
                __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][0], dV_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][2], dV_acc[dt][3]);
                    }
                }
            }
        }
    } else {
        if (dK_opt) {
            __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
        }
        if (dV_opt) {
            __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dQ_accum, dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv, h_dim);
#endif
}

// ============================================================================
// SM80+ K-Row-Owner Fused Backward for D in {64, 128} (BC=128, BR=64, 8 warps = 256 thr)
// - V[128, D] staged once via s_Q+s_dO into V_reg (0 s_V, 0 s_P!).
// - D=128: s_K(32K) + s_Q(16K) + s_dO(16K) + s_dS/s_dQ2(32K) + lse/drow(0.5K) = 96.5 KiB <= 99 KiB.
// - D=64:  s_K(16K) + s_Q(8K)  + s_dO(8K)  + s_dS/s_dQ2(16K) + lse/drow(0.5K) = 48.5 KiB (255 regs/thr).
// - 2x fewer global Q/dO reads & 2x fewer dQ_accum atomicAdds; overlapped next-Q/dO prefetch.
// ============================================================================
template<int D, bool CAUSAL, bool GQA_ATOMIC_KV>
__global__ void __launch_bounds__(256, 1) sdpa_f16_tc_bwd_fused_krow_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t h_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(D == 64 || D == 128, "krow kernel supports D=64 and D=128");
    constexpr int BC = 128;
    constexpr int BR = 64;
    constexpr int THREADS = 256;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int DT_HALF = DT / 2;
    constexpr int KT = D >> 4;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_Q    = s_K  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_dS   = s_dO + BR * D8_SMEM; // dS^T[BC=128, BR=64] (16 KB), reused as 1-pass s_dQ2 (16 KB D=64 / 32 KB D=128)
    float *s_lse  = reinterpret_cast<float *>(s_dS + ((D == 128) ? 2048 : 1024));
    float *s_drow = s_lse + BR;

    // 3D L2 head-group swizzle: grid = (G, num_k_tiles, ceil(h_dim / G))
    uint64_t h_block = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
    if (h_block >= h_dim) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t b, hkv, hq_self, gq_idx = 0ULL;
    if constexpr (GQA_ATOMIC_KV) {
        uint64_t total_bkv = h_dim / gqa;
        gq_idx = h_block / total_bkv;
        uint64_t bkv_idx = h_block - gq_idx * total_bkv;
        b = bkv_idx / h_kv;
        hkv = bkv_idx - b * h_kv;
        hq_self = hkv * gqa + gq_idx;
    } else {
        b = h_block / h_kv;
        hkv = h_block - b * h_kv;
        hq_self = hkv * gqa;
    }

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;

    int warp = threadIdx.x >> 5;
    int wg = warp & 3;
    int wh = warp >> 2;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + warp * 16 + g;
    int k1 = k0 + 8;
    int d_base = wh * (D / 2);

    // Prologue: load K[128, D] into s_K, and stage V[128, D] via contiguous s_Q+s_dO into V_reg!
    if (k_block + BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
        load_tile_cp_async<BC, D, THREADS, false>(s_Q, V_head, sv.st, k_block, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
        load_tile_cp_async<BC, D, THREADS, true>(s_Q, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t V_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        load_frag_A<D8_SMEM>(V_reg[kt][0], V_reg[kt][1], V_reg[kt][2], V_reg[kt][3],
                             s_Q, warp * 16, kt * 16, lane);
    }
    __syncthreads();

    float dK_acc[DT][4];
    float dV_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int total_q_tiles = (static_cast<int>(t_q) + BR - 1) / BR;
    const int q_start_tile = CAUSAL ? (k_block / BR) : 0;
    const int num_active_q = total_q_tiles - q_start_tile;

    if (num_active_q > 0) {
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_start_tile + rel) * BR;
        };
        constexpr uint64_t GQ_COUNT = 1ULL;
        uint64_t gq_iters = GQA_ATOMIC_KV ? GQ_COUNT : gqa;
        for (uint64_t gq = 0; gq < gq_iters; ++gq) {
            uint64_t hq = GQA_ATOMIC_KV ? hq_self : (hq_self + gq);
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum + (bh * t_q) * static_cast<uint64_t>(D);

            int q0 = q_start_of(0);
            if (q0 + BR <= static_cast<int>(t_q)) {
                load_tile_cp_async<BR, D, THREADS, false>(s_Q,  Q_head,  sq.st,  q0, static_cast<int>(t_q));
                load_tile_cp_async<BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            } else {
                load_tile_cp_async<BR, D, THREADS, true>(s_Q,  Q_head,  sq.st,  q0, static_cast<int>(t_q));
                load_tile_cp_async<BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            }
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q0 + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                cp_async_wait<0>();
                __syncthreads();

                const bool k_warp_active = !CAUSAL || (k_block + warp * 16 < q_start + BR);
                const bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                       (k_block + BC > static_cast<int>(t_k)) ||
                                       (CAUSAL && (q_start < k_block + BC));

                if (!k_warp_active) {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll
                    for (int r = 0; r < 16; r += 4) {
                        int lr = warp * 16 + r + (lane >> 3);
                        int c8 = lane & 7;
                        *smem_ptr<8>(s_dS, lr, c8) = z4;
                    }
                } else if constexpr (D == 64) {
                    // Per-kb fused Steps 1-4 keeps peak registers <= 112 for zero-spill 2 CTAs/SM!
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        float ST[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                        #pragma unroll
                        for (int kt = 0; kt < KT; ++kt) {
                            uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, kt * 16, lane);
                            mma_m16n8k16_f16(ST[0][0], ST[0][1], ST[0][2], ST[0][3], a0, a1, a2, a3, b0_0, b1_0, ST[0][0], ST[0][1], ST[0][2], ST[0][3]);
                            mma_m16n8k16_f16(ST[1][0], ST[1][1], ST[1][2], ST[1][3], a0, a1, a2, a3, b0_1, b1_1, ST[1][0], ST[1][1], ST[1][2], ST[1][3]);
                        }
                        int q00 = q_start + kb * 16 + 2 * t, q01 = q00 + 1;
                        int q10 = q00 + 8,                   q11 = q10 + 1;
                        float lse00 = s_lse[kb * 16 + 2 * t],     lse01 = s_lse[kb * 16 + 2 * t + 1];
                        float lse10 = s_lse[kb * 16 + 8 + 2 * t], lse11 = s_lse[kb * 16 + 8 + 2 * t + 1];
                        float p00, p01, p02, p03, p10, p11, p12, p13;
                        if (need_mask) {
                            bool k0_oob = (k0 >= static_cast<int>(t_k));
                            bool k1_oob = (k1 >= static_cast<int>(t_k));
                            p00 = (k0_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[0][0], scale_log2, -lse00));
                            p01 = (k0_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[0][1], scale_log2, -lse01));
                            p02 = (k1_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[0][2], scale_log2, -lse00));
                            p03 = (k1_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[0][3], scale_log2, -lse01));
                            p10 = (k0_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[1][0], scale_log2, -lse10));
                            p11 = (k0_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[1][1], scale_log2, -lse11));
                            p12 = (k1_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[1][2], scale_log2, -lse10));
                            p13 = (k1_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[1][3], scale_log2, -lse11));
                        } else {
                            p00 = fast_exp2f(fmaf(ST[0][0], scale_log2, -lse00));
                            p01 = fast_exp2f(fmaf(ST[0][1], scale_log2, -lse01));
                            p02 = fast_exp2f(fmaf(ST[0][2], scale_log2, -lse00));
                            p03 = fast_exp2f(fmaf(ST[0][3], scale_log2, -lse01));
                            p10 = fast_exp2f(fmaf(ST[1][0], scale_log2, -lse10));
                            p11 = fast_exp2f(fmaf(ST[1][1], scale_log2, -lse11));
                            p12 = fast_exp2f(fmaf(ST[1][2], scale_log2, -lse10));
                            p13 = fast_exp2f(fmaf(ST[1][3], scale_log2, -lse11));
                        }
                        uint32_t pt0 = pack_f16_u32(p00, p01);
                        uint32_t pt1 = pack_f16_u32(p02, p03);
                        uint32_t pt2 = pack_f16_u32(p10, p11);
                        uint32_t pt3 = pack_f16_u32(p12, p13);

                        if (dV_opt) {
                            #pragma unroll
                            for (int db = 0; db < DT / 2; ++db) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, db * 16, lane);
                                int d0 = db * 2, d1 = d0 + 1;
                                mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], pt0, pt1, pt2, pt3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                                mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], pt0, pt1, pt2, pt3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                            }
                        }

                        ST[0][0] = ST[0][1] = ST[0][2] = ST[0][3] = 0.0f;
                        ST[1][0] = ST[1][1] = ST[1][2] = ST[1][3] = 0.0f;
                        #pragma unroll
                        for (int kt = 0; kt < KT; ++kt) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, kt * 16, lane);
                            mma_m16n8k16_f16(ST[0][0], ST[0][1], ST[0][2], ST[0][3], V_reg[kt][0], V_reg[kt][1], V_reg[kt][2], V_reg[kt][3], b0_0, b1_0, ST[0][0], ST[0][1], ST[0][2], ST[0][3]);
                            mma_m16n8k16_f16(ST[1][0], ST[1][1], ST[1][2], ST[1][3], V_reg[kt][0], V_reg[kt][1], V_reg[kt][2], V_reg[kt][3], b0_1, b1_1, ST[1][0], ST[1][1], ST[1][2], ST[1][3]);
                        }
                        float2 p0_lo = unpack_f16_u32(pt0);
                        float2 p0_hi = unpack_f16_u32(pt1);
                        float2 p1_lo = unpack_f16_u32(pt2);
                        float2 p1_hi = unpack_f16_u32(pt3);
                        float dr00 = s_drow[kb * 16 + 2 * t],     dr01 = s_drow[kb * 16 + 2 * t + 1];
                        float dr10 = s_drow[kb * 16 + 8 + 2 * t], dr11 = s_drow[kb * 16 + 8 + 2 * t + 1];
                        uint32_t a0 = pack_f16_u32(p0_lo.x * (ST[0][0] - dr00) * scale, p0_lo.y * (ST[0][1] - dr01) * scale);
                        uint32_t a1 = pack_f16_u32(p0_hi.x * (ST[0][2] - dr00) * scale, p0_hi.y * (ST[0][3] - dr01) * scale);
                        uint32_t a2 = pack_f16_u32(p1_lo.x * (ST[1][0] - dr10) * scale, p1_lo.y * (ST[1][1] - dr11) * scale);
                        uint32_t a3 = pack_f16_u32(p1_hi.x * (ST[1][2] - dr10) * scale, p1_hi.y * (ST[1][3] - dr11) * scale);

                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g,     kb * 2    ))[t] = a0;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g + 8, kb * 2    ))[t] = a1;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g,     kb * 2 + 1))[t] = a2;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g + 8, kb * 2 + 1))[t] = a3;

                        if (dK_opt) {
                            #pragma unroll
                            for (int db = 0; db < DT / 2; ++db) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, db * 16, lane);
                                int d0 = db * 2, d1 = d0 + 1;
                                mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                                mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                            }
                        }
                    }
                } else {
                    // D=128: reuse each s_K frag across all 4 Q-blocks for S^T, then chunk dP^T per-kb for 0 spills!
                    float ST[8][4];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        ST[nt][0] = 0.0f; ST[nt][1] = 0.0f; ST[nt][2] = 0.0f; ST[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                        #pragma unroll
                        for (int nb = 0; nb < 4; ++nb) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, nb * 16, kt * 16, lane);
                            int n0 = nb * 2, n1 = n0 + 1;
                            mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                            mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                        }
                    }

                    uint32_t PT_frag[4][4];
                    if (need_mask) {
                        bool k0_oob = (k0 >= static_cast<int>(t_k));
                        bool k1_oob = (k1 >= static_cast<int>(t_k));
                        #pragma unroll
                        for (int kb = 0; kb < 4; ++kb) {
                            int n0 = kb * 2, n1 = n0 + 1;
                            int q00 = q_start + n0 * 8 + 2 * t, q01 = q00 + 1;
                            int q10 = q_start + n1 * 8 + 2 * t, q11 = q10 + 1;
                            float lse00 = s_lse[n0 * 8 + 2 * t], lse01 = s_lse[n0 * 8 + 2 * t + 1];
                            float lse10 = s_lse[n1 * 8 + 2 * t], lse11 = s_lse[n1 * 8 + 2 * t + 1];
                            float p00 = (k0_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[n0][0], scale_log2, -lse00));
                            float p01 = (k0_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[n0][1], scale_log2, -lse01));
                            float p02 = (k1_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[n0][2], scale_log2, -lse00));
                            float p03 = (k1_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[n0][3], scale_log2, -lse01));
                            float p10 = (k0_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[n1][0], scale_log2, -lse10));
                            float p11 = (k0_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[n1][1], scale_log2, -lse11));
                            float p12 = (k1_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[n1][2], scale_log2, -lse10));
                            float p13 = (k1_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[n1][3], scale_log2, -lse11));
                            PT_frag[kb][0] = pack_f16_u32(p00, p01);
                            PT_frag[kb][1] = pack_f16_u32(p02, p03);
                            PT_frag[kb][2] = pack_f16_u32(p10, p11);
                            PT_frag[kb][3] = pack_f16_u32(p12, p13);
                        }
                    } else {
                        #pragma unroll
                        for (int kb = 0; kb < 4; ++kb) {
                            int n0 = kb * 2, n1 = n0 + 1;
                            float lse00 = s_lse[n0 * 8 + 2 * t], lse01 = s_lse[n0 * 8 + 2 * t + 1];
                            float lse10 = s_lse[n1 * 8 + 2 * t], lse11 = s_lse[n1 * 8 + 2 * t + 1];
                            float p00 = fast_exp2f(fmaf(ST[n0][0], scale_log2, -lse00));
                            float p01 = fast_exp2f(fmaf(ST[n0][1], scale_log2, -lse01));
                            float p02 = fast_exp2f(fmaf(ST[n0][2], scale_log2, -lse00));
                            float p03 = fast_exp2f(fmaf(ST[n0][3], scale_log2, -lse01));
                            float p10 = fast_exp2f(fmaf(ST[n1][0], scale_log2, -lse10));
                            float p11 = fast_exp2f(fmaf(ST[n1][1], scale_log2, -lse11));
                            float p12 = fast_exp2f(fmaf(ST[n1][2], scale_log2, -lse10));
                            float p13 = fast_exp2f(fmaf(ST[n1][3], scale_log2, -lse11));
                            PT_frag[kb][0] = pack_f16_u32(p00, p01);
                            PT_frag[kb][1] = pack_f16_u32(p02, p03);
                            PT_frag[kb][2] = pack_f16_u32(p10, p11);
                            PT_frag[kb][3] = pack_f16_u32(p12, p13);
                        }
                    }

                    if (dV_opt) {
                        #pragma unroll
                        for (int kb = 0; kb < 4; ++kb) {
                            uint32_t a0 = PT_frag[kb][0], a1 = PT_frag[kb][1], a2 = PT_frag[kb][2], a3 = PT_frag[kb][3];
                            #pragma unroll
                            for (int db = 0; db < DT / 2; ++db) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, db * 16, lane);
                                int d0 = db * 2, d1 = d0 + 1;
                                mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                                mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                            }
                        }
                    }

                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        float dP_kb[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                        #pragma unroll
                        for (int kt = 0; kt < KT; ++kt) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, kt * 16, lane);
                            mma_m16n8k16_f16(dP_kb[0][0], dP_kb[0][1], dP_kb[0][2], dP_kb[0][3], V_reg[kt][0], V_reg[kt][1], V_reg[kt][2], V_reg[kt][3], b0_0, b1_0, dP_kb[0][0], dP_kb[0][1], dP_kb[0][2], dP_kb[0][3]);
                            mma_m16n8k16_f16(dP_kb[1][0], dP_kb[1][1], dP_kb[1][2], dP_kb[1][3], V_reg[kt][0], V_reg[kt][1], V_reg[kt][2], V_reg[kt][3], b0_1, b1_1, dP_kb[1][0], dP_kb[1][1], dP_kb[1][2], dP_kb[1][3]);
                        }
                        float2 p0_lo = unpack_f16_u32(PT_frag[kb][0]);
                        float2 p0_hi = unpack_f16_u32(PT_frag[kb][1]);
                        float2 p1_lo = unpack_f16_u32(PT_frag[kb][2]);
                        float2 p1_hi = unpack_f16_u32(PT_frag[kb][3]);
                        float dr00 = s_drow[kb * 16 + 2 * t],     dr01 = s_drow[kb * 16 + 2 * t + 1];
                        float dr10 = s_drow[kb * 16 + 8 + 2 * t], dr11 = s_drow[kb * 16 + 8 + 2 * t + 1];
                        uint32_t a0 = pack_f16_u32(p0_lo.x * (dP_kb[0][0] - dr00) * scale, p0_lo.y * (dP_kb[0][1] - dr01) * scale);
                        uint32_t a1 = pack_f16_u32(p0_hi.x * (dP_kb[0][2] - dr00) * scale, p0_hi.y * (dP_kb[0][3] - dr01) * scale);
                        uint32_t a2 = pack_f16_u32(p1_lo.x * (dP_kb[1][0] - dr10) * scale, p1_lo.y * (dP_kb[1][1] - dr11) * scale);
                        uint32_t a3 = pack_f16_u32(p1_hi.x * (dP_kb[1][2] - dr10) * scale, p1_hi.y * (dP_kb[1][3] - dr11) * scale);

                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g,     kb * 2    ))[t] = a0;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g + 8, kb * 2    ))[t] = a1;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g,     kb * 2 + 1))[t] = a2;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, warp * 16 + g + 8, kb * 2 + 1))[t] = a3;

                        if (dK_opt) {
                            #pragma unroll
                            for (int db = 0; db < DT / 2; ++db) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, db * 16, lane);
                                int d0 = db * 2, d1 = d0 + 1;
                                mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                                mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                            }
                        }
                    }
                }

                // All warps finished reading s_Q, s_dO, s_lse, s_drow and writing s_dS!
                // Overlap next Q+dO cp.async load with BOTH Step 5 (dQ GEMM) AND Step 6 (dQ staging + atomics)!
                __syncthreads();
                if (iter + 1 < num_active_q) {
                    int q_nxt = q_start_of(iter + 1);
                    if (q_nxt + BR <= static_cast<int>(t_q)) {
                        load_tile_cp_async<BR, D, THREADS, false>(s_Q,  Q_head,  sq.st,  q_nxt, static_cast<int>(t_q));
                        load_tile_cp_async<BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    } else {
                        load_tile_cp_async<BR, D, THREADS, true>(s_Q,  Q_head,  sq.st,  q_nxt, static_cast<int>(t_q));
                        load_tile_cp_async<BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    }
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                        s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                    }
                }

                // Step 5: dQ_tmp[16, D/2] = (s_dS^T)[wg*16..+16, 0..128] @ s_K[0..128, d_base..+D/2]
                float dQ_tmp[DT_HALF][4];
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    dQ_tmp[dt][0] = 0.0f; dQ_tmp[dt][1] = 0.0f; dQ_tmp[dt][2] = 0.0f; dQ_tmp[dt][3] = 0.0f;
                }
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A_trans<8>(a0, a1, a2, a3, s_dS, wg * 16, kk * 16, lane);
                    #pragma unroll
                    for (int db = 0; db < DT_HALF / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kk * 16, d_base + db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        mma_m16n8k16_f16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                    }
                }

                // Step 6: Stage dQ_tmp in s_dS (1-pass 16 KB D=64 / 32 KB D=128) & emit 100% coalesced 128B warp atomicAdds!
                __syncthreads();
                float2 *s_dQ2 = reinterpret_cast<float2 *>(s_dS);
                if constexpr (D == 64) {
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    int swz0 = (lr0 & 7) << 2, swz1 = (lr1 & 7) << 2;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        int c2 = wh * 16 + dt * 4 + t;
                        s_dQ2[lr0 * 32 + (c2 ^ swz0)] = make_float2(dQ_tmp[dt][0], dQ_tmp[dt][1]);
                        s_dQ2[lr1 * 32 + (c2 ^ swz1)] = make_float2(dQ_tmp[dt][2], dQ_tmp[dt][3]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 8; ++step) {
                        int lr = warp * 8 + step;
                        int qr = q_start + lr;
                        if (qr < static_cast<int>(t_q)) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lr * 32);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * 64;
                            int swz = (lr & 7) << 3;
                            atomicAdd(g_row + lane,      s_row[lane ^ swz]);
                            atomicAdd(g_row + lane + 32, s_row[(lane + 32) ^ swz]);
                        }
                    }
                } else {
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    int swz0 = (lr0 & 7) << 2, swz1 = (lr1 & 7) << 2;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        int c2 = wh * 32 + dt * 4 + t;
                        s_dQ2[lr0 * 64 + (c2 ^ swz0)] = make_float2(dQ_tmp[dt][0], dQ_tmp[dt][1]);
                        s_dQ2[lr1 * 64 + (c2 ^ swz1)] = make_float2(dQ_tmp[dt][2], dQ_tmp[dt][3]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 8; ++step) {
                        int lr = warp * 8 + step;
                        int qr = q_start + lr;
                        if (qr < static_cast<int>(t_q)) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lr * 64);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * 128;
                            int swz = (lr & 7) << 3;
                            #pragma unroll
                            for (int cb = 0; cb < 4; ++cb) {
                                int c = cb * 32 + lane;
                                atomicAdd(g_row + c, s_row[c ^ swz]);
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (GQA_ATOMIC_KV) {
        for (int phase = 0; phase < 2; ++phase) {
            bool do_dk = (phase == static_cast<int>(gq_idx & 1ULL));
            if (do_dk && dK_opt) {
                __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][0], dK_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][2], dK_acc[dt][3]);
                    }
                }
            }
            if (!do_dk && dV_opt) {
                __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][0], dV_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][2], dV_acc[dt][3]);
                    }
                }
            }
        }
    } else {
        if (dK_opt) {
            __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
        }
        if (dV_opt) {
            __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dQ_accum, dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv, h_dim);
#endif
}

// ============================================================================
// SM80+ K-Row-Owner Fused Backward for D=256 (BC=64, BR=32, 8 warps = 256 thr, 98.25 KiB SMEM)
// - s_K(32K) + s_V(32K) + s_Q(16K) + s_dO(16K) + lse/drow(0.25K) + s_exch(2K) = 98.25 KiB <= 99 KiB.
// - wh=0/1 split S^T & dP^T across Q-halves (2x fewer MMAs, 0 redundant compute) via bank-free s_exch.
// - s_dO is reused for s_dS (4K, written in parallel by wh=0/1) + 2-pass coalesced dQ staging (16K).
// ============================================================================
template<bool CAUSAL, bool GQA_ATOMIC_KV>
__global__ void __launch_bounds__(256, 1) sdpa_f16_tc_bwd_fused_d256_krow_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t h_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 256, BC = 64, BR = 32, THREADS = 256, D8_SMEM = 32;
    constexpr int DT_HALF = 16, DT_QTR = 8, KT = 16;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM; // Reused for s_dS (4 KB) and s_dQ2 (16 KB)
    float *s_lse  = reinterpret_cast<float *>(s_dO + BR * D8_SMEM);
    float *s_drow = s_lse + BR;
    uint32_t *s_exch = reinterpret_cast<uint32_t *>(s_drow + BR); // [4][4][32] = 2 KB, 0 bank conflicts

    // 3D L2 head-group swizzle: grid = (G, num_k_tiles, ceil(h_dim / G))
    uint64_t h_block = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
    if (h_block >= h_dim) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t b, hkv, hq_self, gq_idx = 0ULL;
    if constexpr (GQA_ATOMIC_KV) {
        uint64_t total_bkv = h_dim / gqa;
        gq_idx = h_block / total_bkv;
        uint64_t bkv_idx = h_block - gq_idx * total_bkv;
        b = bkv_idx / h_kv;
        hkv = bkv_idx - b * h_kv;
        hq_self = hkv * gqa + gq_idx;
    } else {
        b = h_block / h_kv;
        hkv = h_block - b * h_kv;
        hq_self = hkv * gqa;
    }

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;

    int warp = threadIdx.x >> 5;
    int wg = warp & 3;       // 4 K-strips of 16 rows = 64
    int wh = warp >> 2;      // 2 D-halves of 128 cols = 256
    int qw = warp & 1;       // 2 Q-strips of 16 rows = 32 (for dQ)
    int dq_h = warp >> 1;    // 4 D-quarters of 64 cols = 256 (for dQ)
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;
    int d_base = wh * 128;
    int dq_d_base = dq_h * 64;

    if (k_block + BC <= static_cast<int>(t_k)) {
        load_tile_cp_async<BC, D, THREADS, false>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
        load_tile_cp_async<BC, D, THREADS, false>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    } else {
        load_tile_cp_async<BC, D, THREADS, true>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
        load_tile_cp_async<BC, D, THREADS, true>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dK_acc[DT_HALF][4];
    float dV_acc[DT_HALF][4];
    #pragma unroll
    for (int dt = 0; dt < DT_HALF; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int total_q_tiles = (static_cast<int>(t_q) + BR - 1) / BR;
    const int q_start_tile = CAUSAL ? (k_block / BR) : 0;
    const int num_active_q = total_q_tiles - q_start_tile;

    if (num_active_q > 0) {
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_start_tile + rel) * BR;
        };
        constexpr uint64_t GQ_COUNT = 1ULL;
        uint64_t gq_iters = GQA_ATOMIC_KV ? GQ_COUNT : gqa;
        for (uint64_t gq = 0; gq < gq_iters; ++gq) {
            uint64_t hq = GQA_ATOMIC_KV ? hq_self : (hq_self + gq);
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum + (bh * t_q) * static_cast<uint64_t>(D);

            int q0 = q_start_of(0);
            if (q0 + BR <= static_cast<int>(t_q)) {
                load_tile_cp_async<BR, D, THREADS, false>(s_Q,  Q_head,  sq.st,  q0, static_cast<int>(t_q));
                load_tile_cp_async<BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            } else {
                load_tile_cp_async<BR, D, THREADS, true>(s_Q,  Q_head,  sq.st,  q0, static_cast<int>(t_q));
                load_tile_cp_async<BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q0, static_cast<int>(t_q));
            }
            cp_async_commit();
            if (threadIdx.x < BR) {
                int qr = q0 + threadIdx.x;
                s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                    ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                    ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
            }

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                cp_async_wait<0>();
                __syncthreads();

                const bool k_warp_active = !CAUSAL || (k_block + wg * 16 < q_start + BR);
                const bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                       (k_block + BC > static_cast<int>(t_k)) ||
                                       (CAUSAL && (q_start < k_block + BC));

                const int q_own_off = wh * 16;
                const int q_peer_off = (wh ^ 1) * 16;
                uint32_t pt_own[4] = {0u, 0u, 0u, 0u};
                if (k_warp_active) {
                    // 1. S^T[16, 16] = s_K[wg*16..+16] @ s_Q[wh*16..+16]^T -> own half of P^T
                    float ST[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, wg * 16, kt * 16, lane);
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, q_own_off, kt * 16, lane);
                        mma_m16n8k16_f16(ST[0][0], ST[0][1], ST[0][2], ST[0][3], a0, a1, a2, a3, b0_0, b1_0, ST[0][0], ST[0][1], ST[0][2], ST[0][3]);
                        mma_m16n8k16_f16(ST[1][0], ST[1][1], ST[1][2], ST[1][3], a0, a1, a2, a3, b0_1, b1_1, ST[1][0], ST[1][1], ST[1][2], ST[1][3]);
                    }
                    float lse00 = s_lse[q_own_off + 2 * t],     lse01 = s_lse[q_own_off + 2 * t + 1];
                    float lse10 = s_lse[q_own_off + 8 + 2 * t], lse11 = s_lse[q_own_off + 8 + 2 * t + 1];
                    float p00, p01, p02, p03, p10, p11, p12, p13;
                    if (need_mask) {
                        bool k0_oob = (k0 >= static_cast<int>(t_k));
                        bool k1_oob = (k1 >= static_cast<int>(t_k));
                        int q00 = q_start + q_own_off + 2 * t, q01 = q00 + 1;
                        int q10 = q00 + 8,                     q11 = q10 + 1;
                        p00 = (k0_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[0][0], scale_log2, -lse00));
                        p01 = (k0_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[0][1], scale_log2, -lse01));
                        p02 = (k1_oob || q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00)) ? 0.0f : fast_exp2f(fmaf(ST[0][2], scale_log2, -lse00));
                        p03 = (k1_oob || q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01)) ? 0.0f : fast_exp2f(fmaf(ST[0][3], scale_log2, -lse01));
                        p10 = (k0_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[1][0], scale_log2, -lse10));
                        p11 = (k0_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[1][1], scale_log2, -lse11));
                        p12 = (k1_oob || q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10)) ? 0.0f : fast_exp2f(fmaf(ST[1][2], scale_log2, -lse10));
                        p13 = (k1_oob || q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11)) ? 0.0f : fast_exp2f(fmaf(ST[1][3], scale_log2, -lse11));
                    } else {
                        p00 = fast_exp2f(fmaf(ST[0][0], scale_log2, -lse00));
                        p01 = fast_exp2f(fmaf(ST[0][1], scale_log2, -lse01));
                        p02 = fast_exp2f(fmaf(ST[0][2], scale_log2, -lse00));
                        p03 = fast_exp2f(fmaf(ST[0][3], scale_log2, -lse01));
                        p10 = fast_exp2f(fmaf(ST[1][0], scale_log2, -lse10));
                        p11 = fast_exp2f(fmaf(ST[1][1], scale_log2, -lse11));
                        p12 = fast_exp2f(fmaf(ST[1][2], scale_log2, -lse10));
                        p13 = fast_exp2f(fmaf(ST[1][3], scale_log2, -lse11));
                    }
                    pt_own[0] = pack_f16_u32(p00, p01);
                    pt_own[1] = pack_f16_u32(p02, p03);
                    pt_own[2] = pack_f16_u32(p10, p11);
                    pt_own[3] = pack_f16_u32(p12, p13);
                }

                // 2. dV_acc += PT_frag @ s_dO[:, d_base..+128] (2-sync bank-free s_exch swap between wh=0 and wh=1)
                if (dV_opt) {
                    if (k_warp_active) {
                        if (wh == 0) {
                            s_exch[wg * 128 + 0 * 32 + lane] = pt_own[0];
                            s_exch[wg * 128 + 1 * 32 + lane] = pt_own[1];
                            s_exch[wg * 128 + 2 * 32 + lane] = pt_own[2];
                            s_exch[wg * 128 + 3 * 32 + lane] = pt_own[3];
                        }
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, q_own_off, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], pt_own[0], pt_own[1], pt_own[2], pt_own[3], b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], pt_own[0], pt_own[1], pt_own[2], pt_own[3], b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                    __syncthreads();
                    uint32_t pt_peer[4];
                    if (k_warp_active && wh == 1) {
                        pt_peer[0] = s_exch[wg * 128 + 0 * 32 + lane];
                        pt_peer[1] = s_exch[wg * 128 + 1 * 32 + lane];
                        pt_peer[2] = s_exch[wg * 128 + 2 * 32 + lane];
                        pt_peer[3] = s_exch[wg * 128 + 3 * 32 + lane];
                        s_exch[wg * 128 + 0 * 32 + lane] = pt_own[0];
                        s_exch[wg * 128 + 1 * 32 + lane] = pt_own[1];
                        s_exch[wg * 128 + 2 * 32 + lane] = pt_own[2];
                        s_exch[wg * 128 + 3 * 32 + lane] = pt_own[3];
                    }
                    __syncthreads();
                    if (k_warp_active) {
                        if (wh == 0) {
                            pt_peer[0] = s_exch[wg * 128 + 0 * 32 + lane];
                            pt_peer[1] = s_exch[wg * 128 + 1 * 32 + lane];
                            pt_peer[2] = s_exch[wg * 128 + 2 * 32 + lane];
                            pt_peer[3] = s_exch[wg * 128 + 3 * 32 + lane];
                        }
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, q_peer_off, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], pt_peer[0], pt_peer[1], pt_peer[2], pt_peer[3], b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], pt_peer[0], pt_peer[1], pt_peer[2], pt_peer[3], b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }

                // 3. dP^T[16, 16] = s_V[wg*16..+16] @ s_dO[wh*16..+16]^T -> own half of dS
                uint32_t ds_own[4] = {0u, 0u, 0u, 0u};
                if (k_warp_active) {
                    float dPT[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_V, wg * 16, kt * 16, lane);
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, q_own_off, kt * 16, lane);
                        mma_m16n8k16_f16(dPT[0][0], dPT[0][1], dPT[0][2], dPT[0][3], a0, a1, a2, a3, b0_0, b1_0, dPT[0][0], dPT[0][1], dPT[0][2], dPT[0][3]);
                        mma_m16n8k16_f16(dPT[1][0], dPT[1][1], dPT[1][2], dPT[1][3], a0, a1, a2, a3, b0_1, b1_1, dPT[1][0], dPT[1][1], dPT[1][2], dPT[1][3]);
                    }
                    float2 p0_lo = unpack_f16_u32(pt_own[0]);
                    float2 p0_hi = unpack_f16_u32(pt_own[1]);
                    float2 p1_lo = unpack_f16_u32(pt_own[2]);
                    float2 p1_hi = unpack_f16_u32(pt_own[3]);
                    float dr00 = s_drow[q_own_off + 2 * t],     dr01 = s_drow[q_own_off + 2 * t + 1];
                    float dr10 = s_drow[q_own_off + 8 + 2 * t], dr11 = s_drow[q_own_off + 8 + 2 * t + 1];
                    ds_own[0] = pack_f16_u32(p0_lo.x * (dPT[0][0] - dr00) * scale, p0_lo.y * (dPT[0][1] - dr01) * scale);
                    ds_own[1] = pack_f16_u32(p0_hi.x * (dPT[0][2] - dr00) * scale, p0_hi.y * (dPT[0][3] - dr01) * scale);
                    ds_own[2] = pack_f16_u32(p1_lo.x * (dPT[1][0] - dr10) * scale, p1_lo.y * (dPT[1][1] - dr11) * scale);
                    ds_own[3] = pack_f16_u32(p1_hi.x * (dPT[1][2] - dr10) * scale, p1_hi.y * (dPT[1][3] - dr11) * scale);
                }

                // 4. dK_acc += dS_frag @ s_Q[:, d_base..+128] (2-sync bank-free s_exch swap between wh=0 and wh=1)
                if (dK_opt) {
                    if (k_warp_active) {
                        if (wh == 0) {
                            s_exch[wg * 128 + 0 * 32 + lane] = ds_own[0];
                            s_exch[wg * 128 + 1 * 32 + lane] = ds_own[1];
                            s_exch[wg * 128 + 2 * 32 + lane] = ds_own[2];
                            s_exch[wg * 128 + 3 * 32 + lane] = ds_own[3];
                        }
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, q_own_off, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], ds_own[0], ds_own[1], ds_own[2], ds_own[3], b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], ds_own[0], ds_own[1], ds_own[2], ds_own[3], b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                    __syncthreads();
                    uint32_t ds_peer[4];
                    if (k_warp_active && wh == 1) {
                        ds_peer[0] = s_exch[wg * 128 + 0 * 32 + lane];
                        ds_peer[1] = s_exch[wg * 128 + 1 * 32 + lane];
                        ds_peer[2] = s_exch[wg * 128 + 2 * 32 + lane];
                        ds_peer[3] = s_exch[wg * 128 + 3 * 32 + lane];
                        s_exch[wg * 128 + 0 * 32 + lane] = ds_own[0];
                        s_exch[wg * 128 + 1 * 32 + lane] = ds_own[1];
                        s_exch[wg * 128 + 2 * 32 + lane] = ds_own[2];
                        s_exch[wg * 128 + 3 * 32 + lane] = ds_own[3];
                    }
                    __syncthreads();
                    if (k_warp_active) {
                        if (wh == 0) {
                            ds_peer[0] = s_exch[wg * 128 + 0 * 32 + lane];
                            ds_peer[1] = s_exch[wg * 128 + 1 * 32 + lane];
                            ds_peer[2] = s_exch[wg * 128 + 2 * 32 + lane];
                            ds_peer[3] = s_exch[wg * 128 + 3 * 32 + lane];
                        }
                        #pragma unroll
                        for (int db = 0; db < DT_HALF / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, q_peer_off, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], ds_peer[0], ds_peer[1], ds_peer[2], ds_peer[3], b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], ds_peer[0], ds_peer[1], ds_peer[2], ds_peer[3], b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }

                // All warps finished reading s_Q, s_dO, s_lse, s_drow!
                // Reuse s_dO (16 KB) for s_dS (4 KB = [64, 32] FP16), and prefetch next s_Q/lse/drow!
                __syncthreads();
                int q_nxt = (iter + 1 < num_active_q) ? q_start_of(iter + 1) : 0;
                if (iter + 1 < num_active_q) {
                    if (q_nxt + BR <= static_cast<int>(t_q)) {
                        load_tile_cp_async<BR, D, THREADS, false>(s_Q, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    } else {
                        load_tile_cp_async<BR, D, THREADS, true>(s_Q, Q_head, sq.st, q_nxt, static_cast<int>(t_q));
                    }
                    cp_async_commit();
                    if (threadIdx.x < BR) {
                        int qr = q_nxt + threadIdx.x;
                        s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                            ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                        s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                            ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                    }
                }

                uint4 *s_dS = s_dO; // dS^T[BC=64, BR=32], D8_SMEM_DS=4; wh=0/1 write disjoint Q-halves in parallel!
                reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g,     wh * 2    ))[t] = ds_own[0];
                reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g + 8, wh * 2    ))[t] = ds_own[1];
                reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g,     wh * 2 + 1))[t] = ds_own[2];
                reinterpret_cast<uint32_t *>(smem_ptr<4>(s_dS, wg * 16 + g + 8, wh * 2 + 1))[t] = ds_own[3];
                __syncthreads();

                // 5. dQ_tmp[16, 64] = (s_dS^T)[qw*16..+16, 0..64] @ s_K[0..64, dq_d_base..+64]
                float dQ_tmp[DT_QTR][4];
                #pragma unroll
                for (int dt = 0; dt < DT_QTR; ++dt) {
                    dQ_tmp[dt][0] = 0.0f; dQ_tmp[dt][1] = 0.0f; dQ_tmp[dt][2] = 0.0f; dQ_tmp[dt][3] = 0.0f;
                }
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A_trans<4>(a0, a1, a2, a3, s_dS, qw * 16, kk * 16, lane);
                    #pragma unroll
                    for (int db = 0; db < DT_QTR / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kk * 16, dq_d_base + db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        mma_m16n8k16_f16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                    }
                }

                // 6. Stage dQ_tmp in s_dO (16 KB = 16 rows x 128 float2) in 2 coalesced passes
                __syncthreads();
                float2 *s_dQ2 = reinterpret_cast<float2 *>(s_dO);
                int lr_half = qw * 8 + g;
                int swz2 = (lr_half & 7) << 2;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    #pragma unroll
                    for (int dt = 0; dt < DT_QTR; ++dt) {
                        int c2 = dq_h * 32 + dt * 4 + t;
                        s_dQ2[lr_half * 128 + (c2 ^ swz2)] =
                            make_float2(dQ_tmp[dt][pass * 2], dQ_tmp[dt][pass * 2 + 1]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        int lrh = warp * 2 + step;
                        int lr = (lrh >> 3) * 16 + (lrh & 7) + pass * 8;
                        int qr = q_start + lr;
                        if (qr < static_cast<int>(t_q)) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lrh * 128);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                            int swz = (lrh & 7) << 3;
                            #pragma unroll
                            for (int cb = 0; cb < 8; ++cb) {
                                int c = cb * 32 + lane;
                                atomicAdd(g_row + c, s_row[c ^ swz]);
                            }
                        }
                    }
                    if (pass == 0) __syncthreads();
                }

                if (iter + 1 < num_active_q) {
                    __syncthreads();
                    if (q_nxt + BR <= static_cast<int>(t_q)) {
                        load_tile_cp_async<BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    } else {
                        load_tile_cp_async<BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q_nxt, static_cast<int>(t_q));
                    }
                    cp_async_commit();
                }
            }
            if (gq + 1 < gq_iters) __syncthreads();
        }
    }

    if constexpr (GQA_ATOMIC_KV) {
        for (int phase = 0; phase < 2; ++phase) {
            bool do_dk = (phase == static_cast<int>(gq_idx & 1ULL));
            if (do_dk && dK_opt) {
                __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][0], dK_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                        atomic_add_f16x2(kdst, dK_acc[dt][2], dK_acc[dt][3]);
                    }
                }
            }
            if (!do_dk && dV_opt) {
                __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
                if (k0 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][0], dV_acc[dt][1]);
                    }
                }
                if (k1 < static_cast<int>(t_k)) {
                    __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < DT_HALF; ++dt) {
                        uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                        atomic_add_f16x2(vdst, dV_acc[dt][2], dV_acc[dt][3]);
                    }
                }
            }
        }
    } else {
        if (dK_opt) {
            __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                    uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                    if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                    *kdst = pack_f16_u32(kv0, kv1);
                }
            }
        }
        if (dV_opt) {
            __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
            if (k0 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
            if (k1 < static_cast<int>(t_k)) {
                __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
                #pragma unroll
                for (int dt = 0; dt < DT_HALF; ++dt) {
                    float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                    uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                    if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                    *vdst = pack_f16_u32(vv0, vv1);
                }
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dQ_accum, dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv, h_dim);
#endif
}

// Vectorized dQ FP32 -> FP16 cast: 4 rows/warp (D=64), 2 rows/warp (D=128), 1 row/warp (D=256)
// 100% lane utilization, coalesced 128-bit stores, up to 4x fewer CTAs.
template<int D>
__global__ void sdpa_f16_dq_f32_to_f16_fast_kernel(
    uint64_t h_q, uint64_t t_q,
    const float *__restrict__ dq_accum,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
    static_assert(D == 64 || D == 128 || D == 256, "D must be 64, 128, or 256");
    constexpr int SUB_LANES = D >> 3;
    constexpr int SUB_SHIFT = (D == 64) ? 3 : ((D == 128) ? 4 : 5);
    constexpr int ROWS_PER_CTA = 128 >> SUB_SHIFT;

    const uint64_t q_idx = static_cast<uint64_t>(blockIdx.x) * ROWS_PER_CTA
                         + (threadIdx.x >> SUB_SHIFT);
    if (q_idx >= t_q) return;
    const uint64_t bh = blockIdx.y;
    const uint64_t b = bh / h_q;
    const uint64_t h = bh - b * h_q;
    const unsigned sub_lane = threadIdx.x & (SUB_LANES - 1);

    const float4 *s4 = reinterpret_cast<const float4 *>(dq_accum + (bh * t_q + q_idx) * static_cast<uint64_t>(D));
    uint4 *d8_out = reinterpret_cast<uint4 *>(
        dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(h) * sdq.sh + static_cast<int64_t>(q_idx) * sdq.st);
    float4 va = s4[2 * sub_lane];
    float4 vb = s4[2 * sub_lane + 1];
    if (accumulate_dq) {
        uint4 prev = d8_out[sub_lane];
        float2 p0 = unpack_f16_u32(prev.x);
        float2 p1 = unpack_f16_u32(prev.y);
        float2 p2 = unpack_f16_u32(prev.z);
        float2 p3 = unpack_f16_u32(prev.w);
        va.x += p0.x; va.y += p0.y; va.z += p1.x; va.w += p1.y;
        vb.x += p2.x; vb.y += p2.y; vb.z += p3.x; vb.w += p3.y;
    }
    d8_out[sub_lane] = make_uint4(
        pack_f16_u32(va.x, va.y), pack_f16_u32(va.z, va.w),
        pack_f16_u32(vb.x, vb.y), pack_f16_u32(vb.z, vb.w));
}

// Vectorized Backward prep: 4 rows/warp (D=64), 2 rows/warp (D=128), 1 row/warp (D=256)
// Sub-warp XOR reduction (100% lane utilization, up to 4x fewer CTAs) + fused dq_accum zeroing.
template<int D>
__global__ void sdpa_f16_bwd_prep_fast_kernel(
    uint64_t h_q, uint64_t t_q,
    const __half *__restrict__ O, F16SdpaStrides so,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    float *__restrict__ D_row,
    float *__restrict__ dq_accum_opt)
{
    static_assert(D == 64 || D == 128 || D == 256, "D must be 64, 128, or 256");
    constexpr int SUB_LANES = D >> 3;
    constexpr int SUB_SHIFT = (D == 64) ? 3 : ((D == 128) ? 4 : 5);
    constexpr int ROWS_PER_CTA = 128 >> SUB_SHIFT;

    const uint64_t q_idx = static_cast<uint64_t>(blockIdx.x) * ROWS_PER_CTA
                         + (threadIdx.x >> SUB_SHIFT);
    const uint64_t bh = blockIdx.y;
    const unsigned sub_lane = threadIdx.x & (SUB_LANES - 1);
    const bool row_valid = (q_idx < t_q);

    float acc = 0.0f;
    if (row_valid) {
        const uint64_t b = bh / h_q;
        const uint64_t h = bh - b * h_q;
        const __half *o_r  = O  + static_cast<int64_t>(b) * so.sb  + static_cast<int64_t>(h) * so.sh  + static_cast<int64_t>(q_idx) * so.st;
        const __half *do_r = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(h) * sdo.sh + static_cast<int64_t>(q_idx) * sdo.st;
        const uint4 a  = reinterpret_cast<const uint4 *>(o_r)[sub_lane];
        const uint4 b4 = reinterpret_cast<const uint4 *>(do_r)[sub_lane];
        const float2 a0 = unpack_f16_u32(a.x), b0 = unpack_f16_u32(b4.x);
        const float2 a1 = unpack_f16_u32(a.y), b1 = unpack_f16_u32(b4.y);
        const float2 a2 = unpack_f16_u32(a.z), b2 = unpack_f16_u32(b4.z);
        const float2 a3 = unpack_f16_u32(a.w), b3 = unpack_f16_u32(b4.w);
        acc = a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y
            + a2.x * b2.x + a2.y * b2.y + a3.x * b3.x + a3.y * b3.y;
    }
    if constexpr (SUB_LANES >= 32) acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    if constexpr (SUB_LANES >= 16) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (row_valid) {
        if (sub_lane == 0) {
            D_row[bh * t_q + q_idx] = acc;
        }
        if (dq_accum_opt) {
            float4 *dq4 = reinterpret_cast<float4 *>(dq_accum_opt + (bh * t_q + q_idx) * static_cast<uint64_t>(D));
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            dq4[sub_lane]             = z4;
            dq4[sub_lane + SUB_LANES] = z4;
        }
    }
}

__global__ void sdpa_f16_dq_f32_to_f16_kernel(
    uint64_t h_q, uint64_t t_q, uint64_t d,
    const float *__restrict__ dq_accum,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
    uint64_t q_idx = static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint64_t bh = blockIdx.y;
    if (q_idx >= t_q) return;
    uint64_t b = bh / h_q;
    uint64_t h = bh - b * h_q;
    const float *src = dq_accum + (bh * t_q + q_idx) * d;
    __half *dst = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(h) * sdq.sh + static_cast<int64_t>(q_idx) * sdq.st;
    unsigned lane = threadIdx.x & 31u;
    if ((d & 7ULL) == 0ULL && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
        const uint64_t d8 = d >> 3;
        const float4 *s4 = reinterpret_cast<const float4 *>(src);
        uint4 *d8_out = reinterpret_cast<uint4 *>(dst);
        for (uint64_t i = lane; i < d8; i += 32) {
            float4 va = s4[2 * i];
            float4 vb = s4[2 * i + 1];
            if (accumulate_dq) {
                uint4 prev = d8_out[i];
                float2 p0 = unpack_f16_u32(prev.x);
                float2 p1 = unpack_f16_u32(prev.y);
                float2 p2 = unpack_f16_u32(prev.z);
                float2 p3 = unpack_f16_u32(prev.w);
                va.x += p0.x; va.y += p0.y; va.z += p1.x; va.w += p1.y;
                vb.x += p2.x; vb.y += p2.y; vb.z += p3.x; vb.w += p3.y;
            }
            d8_out[i] = make_uint4(
                pack_f16_u32(va.x, va.y), pack_f16_u32(va.z, va.w),
                pack_f16_u32(vb.x, vb.y), pack_f16_u32(vb.z, vb.w));
        }
    } else {
        const uint64_t d4 = d >> 2;
        const float4 *s4 = reinterpret_cast<const float4 *>(src);
        uint2 *d4_out = reinterpret_cast<uint2 *>(dst);
        for (uint64_t i = lane; i < d4; i += 32) {
            float4 v = s4[i];
            if (accumulate_dq) {
                uint2 prev = d4_out[i];
                float2 p0 = unpack_f16_u32(prev.x);
                float2 p1 = unpack_f16_u32(prev.y);
                v.x += p0.x; v.y += p0.y; v.z += p1.x; v.w += p1.y;
            }
            d4_out[i] = make_uint2(pack_f16_u32(v.x, v.y), pack_f16_u32(v.z, v.w));
        }
    }
}

// --- Vectorized Backward prep: D_row[b, h, q] = sum_d O[q, d] * dO[q, d] (1 warp per row) ---
// Optionally zeroes dq_accum_opt (FP32 [B, H_q, T_q, D]) when non-null to eliminate separate memset launch.
__global__ void sdpa_f16_bwd_prep_kernel(
    uint64_t h_q, uint64_t t_q, uint64_t d,
    const __half *__restrict__ O, F16SdpaStrides so,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    float *__restrict__ D_row,
    float *__restrict__ dq_accum_opt,
    int vec8_ok)
{
    uint64_t q_idx = static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint64_t bh = blockIdx.y;
    if (q_idx >= t_q) return;
    uint64_t b = bh / h_q;
    uint64_t h = bh - b * h_q;
    const __half *o_r  = O  + static_cast<int64_t>(b) * so.sb  + static_cast<int64_t>(h) * so.sh  + static_cast<int64_t>(q_idx) * so.st;
    const __half *do_r = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(h) * sdo.sh + static_cast<int64_t>(q_idx) * sdo.st;
    unsigned lane = threadIdx.x & 31u;
    float acc = 0.0f;
    if (vec8_ok) {
        const uint64_t d8 = d >> 3;
        const uint4 *ov = reinterpret_cast<const uint4 *>(o_r);
        const uint4 *dv = reinterpret_cast<const uint4 *>(do_r);
        for (uint64_t i = lane; i < d8; i += 32) {
            uint4 a = ov[i], b4 = dv[i];
            float2 a0 = unpack_f16_u32(a.x), b0 = unpack_f16_u32(b4.x);
            float2 a1 = unpack_f16_u32(a.y), b1 = unpack_f16_u32(b4.y);
            float2 a2 = unpack_f16_u32(a.z), b2 = unpack_f16_u32(b4.z);
            float2 a3 = unpack_f16_u32(a.w), b3 = unpack_f16_u32(b4.w);
            acc += a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y
                 + a2.x * b2.x + a2.y * b2.y + a3.x * b3.x + a3.y * b3.y;
        }
    } else {
        for (uint64_t i = lane; i < d; i += 32) {
            acc += __half2float(o_r[static_cast<int64_t>(i) * so.sd])
                 * __half2float(do_r[static_cast<int64_t>(i) * sdo.sd]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        D_row[bh * t_q + q_idx] = acc;
    }
    if (dq_accum_opt) {
        float4 *dq4 = reinterpret_cast<float4 *>(dq_accum_opt + (bh * t_q + q_idx) * d);
        const uint64_t d4 = d >> 2;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint64_t i = lane; i < d4; i += 32) {
            dq4[i] = z4;
        }
    }
}

__global__ void f16_acc_kernel(uint64_t n, const __half *__restrict__ src, __half *__restrict__ dst) {
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t n2 = n >> 1;
    const uint32_t *s2 = reinterpret_cast<const uint32_t *>(src);
    uint32_t *d2 = reinterpret_cast<uint32_t *>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n2; i += stride) {
        float2 a = unpack_f16_u32(s2[i]);
        float2 b = unpack_f16_u32(d2[i]);
        d2[i] = pack_f16_u32(a.x + b.x, a.y + b.y);
    }
    if ((n & 1ULL) && blockIdx.x == 0 && threadIdx.x == 0) {
        dst[n - 1] = __float2half_rn(__half2float(src[n - 1]) + __half2float(dst[n - 1]));
    }
}

__global__ void f16_acc_scalar_kernel(uint64_t n, const __half *__restrict__ src, __half *__restrict__ dst) {
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __float2half_rn(__half2float(src[i]) + __half2float(dst[i]));
    }
}

// ============================================================================
// Turing SM75 (T4, <= 48.5 KB SMEM) Compact FP16 Tensor Core Kernels
// Synchronous coalesced 128-bit uint4 tile loads + ldmatrix + 2x mma.sync.aligned.m16n8k8
// ============================================================================

// SM75 FP16 Tensor Core FlashAttention-2 FORWARD (D in {32,64,80,96,128})
// D<=64: BR=128, BC=64, 8 warps (8 KB / 16 KB SMEM)
// D=80,96,128: BR=64, BC=64, 4 warps (32 KB SMEM -> 2 blk/SM on T4)
template<int D, bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__((D <= 64 ? 256 : 128), (D == 64 ? 1 : 2)) sdpa_f16_sm75_fwd_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    int head_outer)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int BR = (D <= 64) ? 128 : 64;
    constexpr int BC = 64;
    constexpr int THREADS = (D <= 64) ? 256 : 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr int TILE_U4 = BC * D8_SMEM;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K = dyn_smem;
    uint4 *s_V = s_K + TILE_U4;

    unsigned q_idx = head_outer ? blockIdx.x : blockIdx.y;
    unsigned q_cnt = head_outer ? gridDim.x  : gridDim.y;
    int q_blk = CAUSAL ? static_cast<int>(q_cnt - 1u - q_idx) : static_cast<int>(q_idx);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = head_outer ? blockIdx.y : blockIdx.x;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    // Stage Q[BR, D] into registers via s_K (+ s_V when BR==128)
    if constexpr (BR == 128) {
        load_tile_sync<64, D, THREADS>(s_K, Q_head, sq.st, q_block, static_cast<int>(t_q));
        load_tile_sync<64, D, THREADS>(s_V, Q_head, sq.st, q_block + 64, static_cast<int>(t_q));
    } else {
        load_tile_sync<64, D, THREADS>(s_K, Q_head, sq.st, q_block, static_cast<int>(t_q));
    }
    __syncthreads();

    uint4 *s_Q_half = (BR == 128 && warp >= 4) ? s_V : s_K;
    int q_warp_row = (warp & 3) * 16;
    uint32_t q_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        load_frag_A<D8_SMEM>(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                             s_Q_half, q_warp_row, kt * 16, lane);
    }
    __syncthreads();

    float O_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    auto process_tile = [&](int k_start, int iter, bool need_mask) __attribute__((always_inline)) {
        load_tile_sync<BC, D, THREADS>(s_K, K_head, sk.st, k_start, static_cast<int>(t_k));
        load_tile_sync<BC, D, THREADS>(s_V, V_head, sv.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        // 1. S[16, 64] = Q_reg @ s_K^T
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0 = q_reg[kt][0], a1 = q_reg[kt][1], a2 = q_reg[kt][2], a3 = q_reg[kt][3];
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        // 2. Online softmax in FP32
        float row_m0 = -INFINITY;
        float row_m1 = -INFINITY;
        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = k_start + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                float s0 = S[nt][0] * scale_log2;
                float s1 = S[nt][1] * scale_log2;
                float s2 = S[nt][2] * scale_log2;
                float s3 = S[nt][3] * scale_log2;
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) s0 = -INFINITY;
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) s1 = -INFINITY;
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) s2 = -INFINITY;
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) s3 = -INFINITY;
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
            }
            row_m0 = quad_max(row_m0);
            row_m1 = quad_max(row_m1);
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1]));
                row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3]));
            }
            row_m0 = quad_max(row_m0) * scale_log2;
            row_m1 = quad_max(row_m1) * scale_log2;
        }

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new);
        float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new;
        float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new;

        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            O_acc[dt][0] *= alpha0;
            O_acc[dt][1] *= alpha0;
            O_acc[dt][2] *= alpha1;
            O_acc[dt][3] *= alpha1;
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint32_t P_frag[4][4];
        if (need_mask) {
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int n0 = kb * 2, n1 = n0 + 1;
                float p00 = fast_exp2f(S[n0][0] + m0_sub);
                float p01 = fast_exp2f(S[n0][1] + m0_sub);
                float p02 = fast_exp2f(S[n0][2] + m1_sub);
                float p03 = fast_exp2f(S[n0][3] + m1_sub);
                float p10 = fast_exp2f(S[n1][0] + m0_sub);
                float p11 = fast_exp2f(S[n1][1] + m0_sub);
                float p12 = fast_exp2f(S[n1][2] + m1_sub);
                float p13 = fast_exp2f(S[n1][3] + m1_sub);
                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);
                P_frag[kb][0] = pack_f16_u32(p00, p01);
                P_frag[kb][1] = pack_f16_u32(p02, p03);
                P_frag[kb][2] = pack_f16_u32(p10, p11);
                P_frag[kb][3] = pack_f16_u32(p12, p13);
            }
        } else {
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int n0 = kb * 2, n1 = n0 + 1;
                float p00 = fast_exp2f(fmaf(S[n0][0], scale_log2, m0_sub));
                float p01 = fast_exp2f(fmaf(S[n0][1], scale_log2, m0_sub));
                float p02 = fast_exp2f(fmaf(S[n0][2], scale_log2, m1_sub));
                float p03 = fast_exp2f(fmaf(S[n0][3], scale_log2, m1_sub));
                float p10 = fast_exp2f(fmaf(S[n1][0], scale_log2, m0_sub));
                float p11 = fast_exp2f(fmaf(S[n1][1], scale_log2, m0_sub));
                float p12 = fast_exp2f(fmaf(S[n1][2], scale_log2, m1_sub));
                float p13 = fast_exp2f(fmaf(S[n1][3], scale_log2, m1_sub));
                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);
                P_frag[kb][0] = pack_f16_u32(p00, p01);
                P_frag[kb][1] = pack_f16_u32(p02, p03);
                P_frag[kb][2] = pack_f16_u32(p10, p11);
                P_frag[kb][3] = pack_f16_u32(p12, p13);
            }
        }
        l0 += quad_sum(p_sum0);
        l1 += quad_sum(p_sum1);
        m0 = m0_new;
        m1 = m1_new;

        // 3. O_acc += P_frag @ s_V
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3];
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]);
                mma_m16n8k16_f16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]);
            }
        }

        // Prevent WAR race before next iteration overwrites s_K / s_V
        if (iter + 1 < num_tiles) __syncthreads();
    };

    int unmasked_end = CAUSAL ? min(static_cast<int>(t_k), q_block) : static_cast<int>(t_k);
    int unmasked_tiles = unmasked_end / BC;
    if (unmasked_tiles > num_tiles) unmasked_tiles = num_tiles;

    for (int iter = 0; iter < unmasked_tiles; ++iter) {
        process_tile(iter * BC, iter, false);
    }
    for (int iter = unmasked_tiles; iter < num_tiles; ++iter) {
        process_tile(iter * BC, iter, true);
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < static_cast<int>(t_q)) {
        __half *o_row = O_head + static_cast<int64_t>(r0) * so.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            *reinterpret_cast<uint32_t *>(o_row + dt * 8 + 2 * t) =
                pack_f16_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        }
        if constexpr (WRITE_LSE) {
            if (t == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *o_row = O_head + static_cast<int64_t>(r1) * so.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            *reinterpret_cast<uint32_t *>(o_row + dt * 8 + 2 * t) =
                pack_f16_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
        }
        if constexpr (WRITE_LSE) {
            if (t == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, head_outer);
#endif
}

// SM75 FP16 Tensor Core FlashAttention-2 FORWARD for D=256 (BR=64, BC=32, 4 warps)
// s_Q(32KB) + s_KV(16KB, shared sequentially between K and V) = 48 KB SMEM, 0 spills.
template<bool CAUSAL, bool WRITE_LSE>
__global__ void __launch_bounds__(128, 1) sdpa_f16_sm75_fwd_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE,
    int head_outer)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int D = 256;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int THREADS = 128;
    constexpr int D8_SMEM = 32;
    constexpr int DT = 32;
    constexpr int KT = 16;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_KV = s_Q + BR * D8_SMEM;

    unsigned q_idx = head_outer ? blockIdx.x : blockIdx.y;
    unsigned q_cnt = head_outer ? gridDim.x  : gridDim.y;
    int q_blk = CAUSAL ? static_cast<int>(q_cnt - 1u - q_idx) : static_cast<int>(q_idx);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = head_outer ? blockIdx.y : blockIdx.x;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    __half *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }
    int num_tiles = (k_limit + BC - 1) / BC;
    if (num_tiles <= 0) return;

    load_tile_sync<BR, D, THREADS>(s_Q, Q_head, sq.st, q_block, static_cast<int>(t_q));
    __syncthreads();

    float O_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
        O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    for (int iter = 0; iter < num_tiles; ++iter) {
        int k_start = iter * BC;

        // 1. Load K into s_KV and compute S = s_Q @ s_KV^T
        load_tile_sync<BC, D, THREADS>(s_KV, K_head, sk.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        float S[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        // 2. Online softmax in FP32
        bool need_mask = (k_start + BC > static_cast<int>(t_k)) ||
                         (CAUSAL && (k_start + BC - 1 > q_block + warp * 16));
        float row_m0 = -INFINITY, row_m1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = k_start + nt * 8 + 2 * t;
            int c1 = c0 + 1;
            float s0 = S[nt][0] * scale_log2;
            float s1 = S[nt][1] * scale_log2;
            float s2 = S[nt][2] * scale_log2;
            float s3 = S[nt][3] * scale_log2;
            if (need_mask) {
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) s0 = -INFINITY;
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) s1 = -INFINITY;
                if (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) s2 = -INFINITY;
                if (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) s3 = -INFINITY;
            }
            S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
            row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
            row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
        }
        row_m0 = quad_max(row_m0);
        row_m1 = quad_max(row_m1);
        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new);
        float m0_sub = (m0_new == -INFINITY) ? 0.0f : -m0_new;
        float m1_sub = (m1_new == -INFINITY) ? 0.0f : -m1_new;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            O_acc[dt][0] *= alpha0; O_acc[dt][1] *= alpha0;
            O_acc[dt][2] *= alpha1; O_acc[dt][3] *= alpha1;
        }
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint32_t P_frag[2][4];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            float p00 = fast_exp2f(S[n0][0] + m0_sub);
            float p01 = fast_exp2f(S[n0][1] + m0_sub);
            float p02 = fast_exp2f(S[n0][2] + m1_sub);
            float p03 = fast_exp2f(S[n0][3] + m1_sub);
            float p10 = fast_exp2f(S[n1][0] + m0_sub);
            float p11 = fast_exp2f(S[n1][1] + m0_sub);
            float p12 = fast_exp2f(S[n1][2] + m1_sub);
            float p13 = fast_exp2f(S[n1][3] + m1_sub);
            p_sum0 += (p00 + p01) + (p10 + p11);
            p_sum1 += (p02 + p03) + (p12 + p13);
            P_frag[kb][0] = pack_f16_u32(p00, p01);
            P_frag[kb][1] = pack_f16_u32(p02, p03);
            P_frag[kb][2] = pack_f16_u32(p10, p11);
            P_frag[kb][3] = pack_f16_u32(p12, p13);
        }
        l0 += quad_sum(p_sum0);
        l1 += quad_sum(p_sum1);
        m0 = m0_new; m1 = m1_new;

        // 3. Load V into s_KV (after barrier ensuring K reads finished) and accumulate O_acc += P @ s_KV
        __syncthreads();
        load_tile_sync<BC, D, THREADS>(s_KV, V_head, sv.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3];
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]);
                mma_m16n8k16_f16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]);
            }
        }
        if (iter + 1 < num_tiles) __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < static_cast<int>(t_q)) {
        __half *o_row = O_head + static_cast<int64_t>(r0) * so.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            *reinterpret_cast<uint32_t *>(o_row + dt * 8 + 2 * t) =
                pack_f16_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        }
        if constexpr (WRITE_LSE) {
            if (t == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *o_row = O_head + static_cast<int64_t>(r1) * so.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            *reinterpret_cast<uint32_t *>(o_row + dt * 8 + 2 * t) =
                pack_f16_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
        }
        if constexpr (WRITE_LSE) {
            if (t == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, O, so, LSE, head_outer);
#endif
}

// SM75 FP16 Tensor Core BACKWARD dQ (Q-parallel, ZERO atomics, V-then-K s_KV reuse)
// D<=64: BR=128, BC=64, 8 warps (20 KB / 40 KB SMEM)
// D=80,96,128: BR=64, BC=64, 4 warps (48 KB SMEM)
// Loads V once (for dP = dO @ V^T), then K once (for S = Q @ K^T and dQ += dS @ K).
template<int D, bool CAUSAL>
__global__ void __launch_bounds__((D <= 64 ? 256 : 128), 1) sdpa_f16_sm75_bwd_dq_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int BR = (D <= 64) ? 128 : 64;
    constexpr int BC = 64;
    constexpr int THREADS = (D <= 64) ? 256 : 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_dO = s_Q  + BR * D8_SMEM;
    uint4 *s_KV = s_dO + BR * D8_SMEM;

    int q_blk = CAUSAL ? static_cast<int>(gridDim.x - 1 - blockIdx.x) : static_cast<int>(blockIdx.x);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = blockIdx.y;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq)  * sq.sh;
    const __half *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;
    const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq)  * sdo.sh;
    __half *dQ_head = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    load_tile_sync<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_block, static_cast<int>(t_q));
    load_tile_sync<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_block, static_cast<int>(t_q));
    __syncthreads();

    float lse0 = (r0 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r0)] * LOG2E_F) : 0.0f;
    float lse1 = (r1 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r1)] * LOG2E_F) : 0.0f;
    float dr0  = (r0 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r0)] : 0.0f;
    float dr1  = (r1 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r1)] : 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    float dQ_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dQ_acc[dt][0] = 0.0f; dQ_acc[dt][1] = 0.0f;
        dQ_acc[dt][2] = 0.0f; dQ_acc[dt][3] = 0.0f;
    }

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }

    for (int k_start = 0; k_start < k_limit; k_start += BC) {
        // 1. Load V into s_KV and compute dP = dO @ V^T
        load_tile_sync<BC, D, THREADS>(s_KV, V_head, sv.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        float dP[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
            }
        }

        // 2. Load K into s_KV (after barrier ensuring V reads finished), compute S = Q @ K^T and dQ += dS @ K
        __syncthreads();
        load_tile_sync<BC, D, THREADS>(s_KV, K_head, sk.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        bool need_mask = (k_start + BC > static_cast<int>(t_k)) ||
                         (CAUSAL && (k_start + BC - 1 > q_block + warp * 16));
        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = k_start + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                S[nt][0] = (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r0)) ? 0.0f : fast_exp2f(fmaf(S[nt][0], scale_log2, -lse0));
                S[nt][1] = (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r0)) ? 0.0f : fast_exp2f(fmaf(S[nt][1], scale_log2, -lse0));
                S[nt][2] = (c0 >= static_cast<int>(t_k) || (CAUSAL && c0 > r1)) ? 0.0f : fast_exp2f(fmaf(S[nt][2], scale_log2, -lse1));
                S[nt][3] = (c1 >= static_cast<int>(t_k) || (CAUSAL && c1 > r1)) ? 0.0f : fast_exp2f(fmaf(S[nt][3], scale_log2, -lse1));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                S[nt][0] = fast_exp2f(fmaf(S[nt][0], scale_log2, -lse0));
                S[nt][1] = fast_exp2f(fmaf(S[nt][1], scale_log2, -lse0));
                S[nt][2] = fast_exp2f(fmaf(S[nt][2], scale_log2, -lse1));
                S[nt][3] = fast_exp2f(fmaf(S[nt][3], scale_log2, -lse1));
            }
        }

        // 3. dQ += dS @ K (s_KV still holds K)
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            uint32_t a0 = pack_f16_u32(S[n0][0] * (dP[n0][0] - dr0) * scale, S[n0][1] * (dP[n0][1] - dr0) * scale);
            uint32_t a1 = pack_f16_u32(S[n0][2] * (dP[n0][2] - dr1) * scale, S[n0][3] * (dP[n0][3] - dr1) * scale);
            uint32_t a2 = pack_f16_u32(S[n1][0] * (dP[n1][0] - dr0) * scale, S[n1][1] * (dP[n1][1] - dr0) * scale);
            uint32_t a3 = pack_f16_u32(S[n1][2] * (dP[n1][2] - dr1) * scale, S[n1][3] * (dP[n1][3] - dr1) * scale);
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3]);
                mma_m16n8k16_f16(dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3]);
            }
        }
        if (k_start + BC < k_limit) __syncthreads();
    }

    if (r0 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r0) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][0], v1 = dQ_acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) {
                float2 prev = unpack_f16_u32(*dst);
                v0 += prev.x; v1 += prev.y;
            }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r1) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][2], v1 = dQ_acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) {
                float2 prev = unpack_f16_u32(*dst);
                v0 += prev.x; v1 += prev.y;
            }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row, dQ, sdq, accumulate_dq);
#endif
}

// SM75 FP16 Tensor Core BACKWARD dQ for D=256 (BR=32, BC=32, 2 warps = 64 thr, 48 KB SMEM)
// s_Q(16KB) + s_dO(16KB) + s_KV(16KB, V-then-K reuse) = 48 KB SMEM, 0 spills.
template<bool CAUSAL>
__global__ void __launch_bounds__(64, 1) sdpa_f16_sm75_bwd_dq_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dQ, F16SdpaStrides sdq,
    int accumulate_dq)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int D = 256, BR = 32, BC = 32, THREADS = 64, D8_SMEM = 32, DT = 32, KT = 16;
    extern __shared__ uint4 dyn_smem[];
    uint4 *s_Q  = dyn_smem;
    uint4 *s_dO = s_Q  + BR * D8_SMEM;
    uint4 *s_KV = s_dO + BR * D8_SMEM;

    int q_blk = CAUSAL ? static_cast<int>(gridDim.x - 1 - blockIdx.x) : static_cast<int>(blockIdx.x);
    int q_block = q_blk * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = blockIdx.y;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq)  * sq.sh;
    const __half *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;
    const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq)  * sdo.sh;
    __half *dQ_head = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int r0 = q_block + warp * 16 + g, r1 = r0 + 8;

    load_tile_sync<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_block, static_cast<int>(t_q));
    load_tile_sync<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_block, static_cast<int>(t_q));
    __syncthreads();

    float lse0 = (r0 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r0)] * LOG2E_F) : 0.0f;
    float lse1 = (r1 < static_cast<int>(t_q)) ? (LSE[bh * t_q + static_cast<uint64_t>(r1)] * LOG2E_F) : 0.0f;
    float dr0  = (r0 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r0)] : 0.0f;
    float dr1  = (r1 < static_cast<int>(t_q)) ? D_row[bh * t_q + static_cast<uint64_t>(r1)] : 0.0f;
    const float scale_log2 = scale * LOG2E_F;

    float dQ_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dQ_acc[dt][0] = 0.0f; dQ_acc[dt][1] = 0.0f; dQ_acc[dt][2] = 0.0f; dQ_acc[dt][3] = 0.0f;
    }

    int k_limit = static_cast<int>(t_k);
    if constexpr (CAUSAL) {
        int max_k = q_block + BR;
        if (max_k < k_limit) k_limit = max_k;
    }

    for (int k_start = 0; k_start < k_limit; k_start += BC) {
        // 1. Load V into s_KV -> dP = dO @ V^T
        load_tile_sync<BC, D, THREADS>(s_KV, V_head, sv.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        float dP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dP[nt][0] = dP[nt][1] = dP[nt][2] = dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_dO, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                mma_m16n8k16_f16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
            }
        }

        // 2. Load K into s_KV -> S = Q @ K^T -> dQ += dS @ K
        __syncthreads();
        load_tile_sync<BC, D, THREADS>(s_KV, K_head, sk.st, k_start, static_cast<int>(t_k));
        __syncthreads();

        float S[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_Q, warp * 16, kt * 16, lane);
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                mma_m16n8k16_f16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                mma_m16n8k16_f16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        bool need_mask = (k_start + BC > static_cast<int>(t_k)) ||
                         (CAUSAL && (k_start + BC - 1 > q_block + warp * 16));
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            int c00 = k_start + n0 * 8 + 2 * t, c01 = c00 + 1;
            int c10 = k_start + n1 * 8 + 2 * t, c11 = c10 + 1;
            float p00 = (need_mask && (c00 >= static_cast<int>(t_k) || (CAUSAL && c00 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n0][0], scale_log2, -lse0));
            float p01 = (need_mask && (c01 >= static_cast<int>(t_k) || (CAUSAL && c01 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n0][1], scale_log2, -lse0));
            float p02 = (need_mask && (c00 >= static_cast<int>(t_k) || (CAUSAL && c00 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n0][2], scale_log2, -lse1));
            float p03 = (need_mask && (c01 >= static_cast<int>(t_k) || (CAUSAL && c01 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n0][3], scale_log2, -lse1));
            float p10 = (need_mask && (c10 >= static_cast<int>(t_k) || (CAUSAL && c10 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n1][0], scale_log2, -lse0));
            float p11 = (need_mask && (c11 >= static_cast<int>(t_k) || (CAUSAL && c11 > r0))) ? 0.0f : fast_exp2f(fmaf(S[n1][1], scale_log2, -lse0));
            float p12 = (need_mask && (c10 >= static_cast<int>(t_k) || (CAUSAL && c10 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n1][2], scale_log2, -lse1));
            float p13 = (need_mask && (c11 >= static_cast<int>(t_k) || (CAUSAL && c11 > r1))) ? 0.0f : fast_exp2f(fmaf(S[n1][3], scale_log2, -lse1));

            uint32_t a0 = pack_f16_u32(p00 * (dP[n0][0] - dr0) * scale, p01 * (dP[n0][1] - dr0) * scale);
            uint32_t a1 = pack_f16_u32(p02 * (dP[n0][2] - dr1) * scale, p03 * (dP[n0][3] - dr1) * scale);
            uint32_t a2 = pack_f16_u32(p10 * (dP[n1][0] - dr0) * scale, p11 * (dP[n1][1] - dr0) * scale);
            uint32_t a3 = pack_f16_u32(p12 * (dP[n1][2] - dr1) * scale, p13 * (dP[n1][3] - dr1) * scale);
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_KV, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                mma_m16n8k16_f16(dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_acc[d0][0], dQ_acc[d0][1], dQ_acc[d0][2], dQ_acc[d0][3]);
                mma_m16n8k16_f16(dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_acc[d1][0], dQ_acc[d1][1], dQ_acc[d1][2], dQ_acc[d1][3]);
            }
        }
        if (k_start + BC < k_limit) __syncthreads();
    }

    if (r0 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r0) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][0], v1 = dQ_acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) { float2 prev = unpack_f16_u32(*dst); v0 += prev.x; v1 += prev.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (r1 < static_cast<int>(t_q)) {
        __half *row = dQ_head + static_cast<int64_t>(r1) * sdq.st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = dQ_acc[dt][2], v1 = dQ_acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accumulate_dq) { float2 prev = unpack_f16_u32(*dst); v0 += prev.x; v1 += prev.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row, dQ, sdq, accumulate_dq);
#endif
}

// SM75 FP16 Tensor Core BACKWARD dK + dV (KV-parallel, ZERO atomics, ZERO GQA scratch)
// D=32: BC=128, BR=64, 8 warps (24.5 KB SMEM)
// D=64: BC=128, BR=64, 8 warps (48.5 KB SMEM -> opt-in on T4 64 KB)
// D=80,96,128: BC=64, BR=32, 4 warps (48.25 KB SMEM -> opt-in on T4 64 KB)
template<int D, bool CAUSAL>
__global__ void __launch_bounds__((D <= 64 ? 256 : 128), 1) sdpa_f16_sm75_bwd_dkdv_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int BC = (D <= 64) ? 128 : 64;
    constexpr int BR = (D <= 64) ? 64 : 32;
    constexpr int THREADS = (D <= 64) ? 256 : 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr int KB = BR >> 4;
    constexpr int NT = BR >> 3;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    float *s_lse  = reinterpret_cast<float *>(s_dO + BR * D8_SMEM);
    float *s_drow = s_lse + BR;

    int k_block = static_cast<int>(blockIdx.x) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t bkv = blockIdx.y;
    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = dK_opt ? (V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh) : nullptr;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + warp * 16 + g;
    int k1 = k0 + 8;

    load_tile_sync<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    if (dK_opt) {
        load_tile_sync<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    __syncthreads();

    float dK_acc[DT][4];
    float dV_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int q_begin = CAUSAL ? k_block : 0;

    if (static_cast<int>(t_q) > q_begin) {
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hkv * gqa + gq;
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;

            for (int q_start = q_begin; q_start < static_cast<int>(t_q); q_start += BR) {
                load_tile_sync<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_start, static_cast<int>(t_q));
                load_tile_sync<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_start, static_cast<int>(t_q));
                if (threadIdx.x < BR) {
                    int qr = q_start + threadIdx.x;
                    s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                        ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                    s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                        ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                }
                __syncthreads();

                // 1. S^T[16, BR] = K[16, D] @ Q[BR, D]^T
                float ST[NT][4];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    ST[nt][0] = 0.0f; ST[nt][1] = 0.0f; ST[nt][2] = 0.0f; ST[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                    #pragma unroll
                    for (int nb = 0; nb < KB; ++nb) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, nb * 16, kt * 16, lane);
                        int n0 = nb * 2, n1 = n0 + 1;
                        mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                        mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                    }
                }

                // 2. Compute P^T -> PT_frag
                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (CAUSAL && (q_start < k_block + warp * 16 + 16));
                uint32_t PT_frag[KB][4];
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    int q00 = q_start + n0 * 8 + 2 * t, q01 = q00 + 1;
                    int q10 = q_start + n1 * 8 + 2 * t, q11 = q10 + 1;
                    float lse00 = s_lse[n0 * 8 + 2 * t];
                    float lse01 = s_lse[n0 * 8 + 2 * t + 1];
                    float lse10 = s_lse[n1 * 8 + 2 * t];
                    float lse11 = s_lse[n1 * 8 + 2 * t + 1];

                    float p00 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][0], scale_log2, -lse00));
                    float p01 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][1], scale_log2, -lse01));
                    float p02 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[n0][2], scale_log2, -lse00));
                    float p03 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[n0][3], scale_log2, -lse01));
                    float p10 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][0], scale_log2, -lse10));
                    float p11 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][1], scale_log2, -lse11));
                    float p12 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[n1][2], scale_log2, -lse10));
                    float p13 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[n1][3], scale_log2, -lse11));

                    PT_frag[kb][0] = pack_f16_u32(p00, p01);
                    PT_frag[kb][1] = pack_f16_u32(p02, p03);
                    PT_frag[kb][2] = pack_f16_u32(p10, p11);
                    PT_frag[kb][3] = pack_f16_u32(p12, p13);
                }

                // 3. dV_acc += P^T @ dO
                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < KB; ++kb) {
                        uint32_t a0 = PT_frag[kb][0], a1 = PT_frag[kb][1], a2 = PT_frag[kb][2], a3 = PT_frag[kb][3];
                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            mma_m16n8k16_f16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                    }
                }

                // 4. dP^T = V @ dO^T & 5. dK_acc += dS^T @ Q
                if (dK_opt) {
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        ST[nt][0] = 0.0f; ST[nt][1] = 0.0f; ST[nt][2] = 0.0f; ST[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_V, warp * 16, kt * 16, lane);
                        #pragma unroll
                        for (int nb = 0; nb < KB; ++nb) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, nb * 16, kt * 16, lane);
                            int n0 = nb * 2, n1 = n0 + 1;
                            mma_m16n8k16_f16(ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3], a0, a1, a2, a3, b0_0, b1_0, ST[n0][0], ST[n0][1], ST[n0][2], ST[n0][3]);
                            mma_m16n8k16_f16(ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3], a0, a1, a2, a3, b0_1, b1_1, ST[n1][0], ST[n1][1], ST[n1][2], ST[n1][3]);
                        }
                    }
                    #pragma unroll
                    for (int kb = 0; kb < KB; ++kb) {
                        int n0 = kb * 2, n1 = n0 + 1;
                        float2 p0_lo = unpack_f16_u32(PT_frag[kb][0]);
                        float2 p0_hi = unpack_f16_u32(PT_frag[kb][1]);
                        float2 p1_lo = unpack_f16_u32(PT_frag[kb][2]);
                        float2 p1_hi = unpack_f16_u32(PT_frag[kb][3]);
                        float dr00 = s_drow[n0 * 8 + 2 * t];
                        float dr01 = s_drow[n0 * 8 + 2 * t + 1];
                        float dr10 = s_drow[n1 * 8 + 2 * t];
                        float dr11 = s_drow[n1 * 8 + 2 * t + 1];

                        uint32_t a0 = pack_f16_u32(p0_lo.x * (ST[n0][0] - dr00) * scale, p0_lo.y * (ST[n0][1] - dr01) * scale);
                        uint32_t a1 = pack_f16_u32(p0_hi.x * (ST[n0][2] - dr00) * scale, p0_hi.y * (ST[n0][3] - dr01) * scale);
                        uint32_t a2 = pack_f16_u32(p1_lo.x * (ST[n1][0] - dr10) * scale, p1_lo.y * (ST[n1][1] - dr11) * scale);
                        uint32_t a3 = pack_f16_u32(p1_hi.x * (ST[n1][2] - dr10) * scale, p1_hi.y * (ST[n1][3] - dr11) * scale);

                        #pragma unroll
                        for (int db = 0; db < DT / 2; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            mma_m16n8k16_f16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            mma_m16n8k16_f16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }
                // Barrier before next q_start tile or next GQA head overwrites s_Q / s_dO / s_lse / s_drow
                __syncthreads();
            }
        }
    }

    if (dK_opt) {
        __half *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        if (k0 < static_cast<int>(t_k)) {
            __half *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = pack_f16_u32(kv0, kv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            __half *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = unpack_f16_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = pack_f16_u32(kv0, kv1);
            }
        }
    }
    if (dV_opt) {
        __half *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        if (k0 < static_cast<int>(t_k)) {
            __half *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = pack_f16_u32(vv0, vv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            __half *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = unpack_f16_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = pack_f16_u32(vv0, vv1);
            }
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv);
#endif
}

// SM75 FP16 Tensor Core BACKWARD dK / dV for D=256 (BC=32, BR=16, 2 warps = 64 thr, grid.z=0 -> dV, grid.z=1 -> dK)
// SMEM: s_K(16KB) + s_V(16KB) + s_Q(8KB) + s_dO(8KB) + lse/drow(128B) = 48.125 KB SMEM, 0 spills.
template<bool CAUSAL>
__global__ void __launch_bounds__(64, 1) sdpa_f16_sm75_bwd_dkdv_d256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int D = 256, BC = 32, BR = 16, THREADS = 64, D8_SMEM = 32, DT = 32, KT = 16;
    const bool compute_dk = (blockIdx.z == 1);
    if (compute_dk && !dK_opt) return;
    if (!compute_dk && !dV_opt) return;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    float *s_lse  = reinterpret_cast<float *>(s_dO + BR * D8_SMEM);
    float *s_drow = s_lse + BR;

    int k_block = static_cast<int>(blockIdx.x) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t bkv = blockIdx.y;
    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;

    const __half *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const __half *V_head = compute_dk ? (V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh) : nullptr;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int k0 = k_block + warp * 16 + g, k1 = k0 + 8;

    load_tile_sync<BC, D, THREADS>(s_K, K_head, sk.st, k_block, static_cast<int>(t_k));
    if (compute_dk) {
        load_tile_sync<BC, D, THREADS>(s_V, V_head, sv.st, k_block, static_cast<int>(t_k));
    }
    __syncthreads();

    float acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f; acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }

    const float scale_log2 = scale * LOG2E_F;
    const int q_begin = CAUSAL ? k_block : 0;

    if (static_cast<int>(t_q) > q_begin) {
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hkv * gqa + gq;
            uint64_t bh = b * h_q + hq;
            const __half *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const __half *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;

            for (int q_start = q_begin; q_start < static_cast<int>(t_q); q_start += BR) {
                load_tile_sync<BR, D, THREADS>(s_Q,  Q_head,  sq.st,  q_start, static_cast<int>(t_q));
                load_tile_sync<BR, D, THREADS>(s_dO, dO_head, sdo.st, q_start, static_cast<int>(t_q));
                if (threadIdx.x < BR) {
                    int qr = q_start + threadIdx.x;
                    s_lse[threadIdx.x]  = (qr < static_cast<int>(t_q))
                        ? (LSE[bh * t_q + static_cast<uint64_t>(qr)] * LOG2E_F) : 0.0f;
                    s_drow[threadIdx.x] = (qr < static_cast<int>(t_q))
                        ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                }
                __syncthreads();

                float ST[2][4];
                ST[0][0] = ST[0][1] = ST[0][2] = ST[0][3] = 0.0f;
                ST[1][0] = ST[1][1] = ST[1][2] = ST[1][3] = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_K, warp * 16, kt * 16, lane);
                    load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, 0, kt * 16, lane);
                    mma_m16n8k16_f16(ST[0][0], ST[0][1], ST[0][2], ST[0][3], a0, a1, a2, a3, b0_0, b1_0, ST[0][0], ST[0][1], ST[0][2], ST[0][3]);
                    mma_m16n8k16_f16(ST[1][0], ST[1][1], ST[1][2], ST[1][3], a0, a1, a2, a3, b0_1, b1_1, ST[1][0], ST[1][1], ST[1][2], ST[1][3]);
                }

                bool need_mask = (q_start + BR > static_cast<int>(t_q)) ||
                                 (CAUSAL && (q_start < k_block + warp * 16 + 16));
                int q00 = q_start + 2 * t, q01 = q00 + 1;
                int q10 = q_start + 8 + 2 * t, q11 = q10 + 1;
                float lse00 = s_lse[2 * t], lse01 = s_lse[2 * t + 1];
                float lse10 = s_lse[8 + 2 * t], lse11 = s_lse[8 + 2 * t + 1];
                float p00 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k0 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[0][0], scale_log2, -lse00));
                float p01 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k0 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[0][1], scale_log2, -lse01));
                float p02 = (need_mask && (q00 >= static_cast<int>(t_q) || (CAUSAL && k1 > q00))) ? 0.0f : fast_exp2f(fmaf(ST[0][2], scale_log2, -lse00));
                float p03 = (need_mask && (q01 >= static_cast<int>(t_q) || (CAUSAL && k1 > q01))) ? 0.0f : fast_exp2f(fmaf(ST[0][3], scale_log2, -lse01));
                float p10 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k0 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[1][0], scale_log2, -lse10));
                float p11 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k0 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[1][1], scale_log2, -lse11));
                float p12 = (need_mask && (q10 >= static_cast<int>(t_q) || (CAUSAL && k1 > q10))) ? 0.0f : fast_exp2f(fmaf(ST[1][2], scale_log2, -lse10));
                float p13 = (need_mask && (q11 >= static_cast<int>(t_q) || (CAUSAL && k1 > q11))) ? 0.0f : fast_exp2f(fmaf(ST[1][3], scale_log2, -lse11));
                uint32_t pt0 = pack_f16_u32(p00, p01);
                uint32_t pt1 = pack_f16_u32(p02, p03);
                uint32_t pt2 = pack_f16_u32(p10, p11);
                uint32_t pt3 = pack_f16_u32(p12, p13);

                if (!compute_dk) {
                    #pragma unroll
                    for (int db = 0; db < DT / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, 0, db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3], pt0, pt1, pt2, pt3, b0_0, b1_0, acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3]);
                        mma_m16n8k16_f16(acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3], pt0, pt1, pt2, pt3, b0_1, b1_1, acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3]);
                    }
                } else {
                    ST[0][0] = ST[0][1] = ST[0][2] = ST[0][3] = 0.0f;
                    ST[1][0] = ST[1][1] = ST[1][2] = ST[1][3] = 0.0f;
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                        load_frag_A<D8_SMEM>(a0, a1, a2, a3, s_V, warp * 16, kt * 16, lane);
                        load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, 0, kt * 16, lane);
                        mma_m16n8k16_f16(ST[0][0], ST[0][1], ST[0][2], ST[0][3], a0, a1, a2, a3, b0_0, b1_0, ST[0][0], ST[0][1], ST[0][2], ST[0][3]);
                        mma_m16n8k16_f16(ST[1][0], ST[1][1], ST[1][2], ST[1][3], a0, a1, a2, a3, b0_1, b1_1, ST[1][0], ST[1][1], ST[1][2], ST[1][3]);
                    }
                    float2 p0_lo = unpack_f16_u32(pt0);
                    float2 p0_hi = unpack_f16_u32(pt1);
                    float2 p1_lo = unpack_f16_u32(pt2);
                    float2 p1_hi = unpack_f16_u32(pt3);
                    float dr00 = s_drow[2 * t], dr01 = s_drow[2 * t + 1];
                    float dr10 = s_drow[8 + 2 * t], dr11 = s_drow[8 + 2 * t + 1];
                    uint32_t a0 = pack_f16_u32(p0_lo.x * (ST[0][0] - dr00) * scale, p0_lo.y * (ST[0][1] - dr01) * scale);
                    uint32_t a1 = pack_f16_u32(p0_hi.x * (ST[0][2] - dr00) * scale, p0_hi.y * (ST[0][3] - dr01) * scale);
                    uint32_t a2 = pack_f16_u32(p1_lo.x * (ST[1][0] - dr10) * scale, p1_lo.y * (ST[1][1] - dr11) * scale);
                    uint32_t a3 = pack_f16_u32(p1_hi.x * (ST[1][2] - dr10) * scale, p1_hi.y * (ST[1][3] - dr11) * scale);
                    #pragma unroll
                    for (int db = 0; db < DT / 2; ++db) {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, 0, db * 16, lane);
                        int d0 = db * 2, d1 = d0 + 1;
                        mma_m16n8k16_f16(acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, acc[d0][0], acc[d0][1], acc[d0][2], acc[d0][3]);
                        mma_m16n8k16_f16(acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, acc[d1][0], acc[d1][1], acc[d1][2], acc[d1][3]);
                    }
                }
                __syncthreads();
            }
        }
    }

    __half *dst_head = compute_dk
        ? (dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh)
        : (dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh);
    int64_t st = compute_dk ? sdk.st : sdv.st;
    int accum = compute_dk ? accumulate_dk : accumulate_dv;

    if (k0 < static_cast<int>(t_k)) {
        __half *row = dst_head + static_cast<int64_t>(k0) * st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = acc[dt][0], v1 = acc[dt][1];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accum) { float2 p = unpack_f16_u32(*dst); v0 += p.x; v1 += p.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
    if (k1 < static_cast<int>(t_k)) {
        __half *row = dst_head + static_cast<int64_t>(k1) * st;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            float v0 = acc[dt][2], v1 = acc[dt][3];
            uint32_t *dst = reinterpret_cast<uint32_t *>(row + dt * 8 + 2 * t);
            if (accum) { float2 p = unpack_f16_u32(*dst); v0 += p.x; v1 += p.y; }
            *dst = pack_f16_u32(v0, v1);
        }
    }
#else
    fa_unused(h_q, h_kv, t_q, t_k, scale, Q, sq, K, sk, V, sv, dO, sdo, LSE, D_row,
              dK_opt, sdk, dV_opt, sdv, accumulate_dk, accumulate_dv);
#endif
}

// ============================================================================
// General signed-stride warp-cooperative fallback (arbitrary D & strides)
// ============================================================================
constexpr unsigned FALLBACK_ROWS_PER_BLOCK = 4;
constexpr unsigned FALLBACK_CHANNELS_PER_LANE = 4;
constexpr unsigned FALLBACK_TILE = 32 * FALLBACK_CHANNELS_PER_LANE;

template<class T>
__device__ __forceinline__ T *strided_row(
    T *ptr, F16SdpaStrides s, uint64_t b, uint64_t h, uint64_t t)
{
    return ptr + (static_cast<int64_t>(b) * s.sb + static_cast<int64_t>(h) * s.sh
                  + static_cast<int64_t>(t) * s.st);
}

__device__ __forceinline__ float load_channel(
    const __half *row, uint64_t col, int64_t stride)
{
    return __half2float(row[static_cast<int64_t>(col) * stride]);
}

__device__ __forceinline__ float fallback_dot(
    const __half *x, int64_t sx, const __half *y, int64_t sy,
    uint64_t d, unsigned lane)
{
    float sum = 0.0f;
    for (uint64_t col = lane; col < d; col += 32) {
        sum += load_channel(x, col, sx) * load_channel(y, col, sy);
    }
    for (int shift = 16; shift > 0; shift >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, shift);
    }
    return __shfl_sync(0xffffffffu, sum, 0);
}

__global__ void sdpa_f16_generic_fwd_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    __half *__restrict__ O, F16SdpaStrides so,
    float *__restrict__ LSE)
{
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t qi = static_cast<uint64_t>(blockIdx.x) * FALLBACK_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (qi >= t_q) return;
    const uint64_t bh = blockIdx.y;
    const uint64_t b = bh / h_q;
    const uint64_t hq = bh % h_q;
    const uint64_t hkv = hq / (h_q / h_kv);
    const auto *q = strided_row(Q, sq, b, hq, qi);
    auto *out = strided_row(O, so, b, hq, qi);
    const uint64_t key_end = is_causal ? umin64(t_k, qi + 1) : t_k;

    for (uint64_t tile = 0; tile < d; tile += FALLBACK_TILE) {
        float max_score = -INFINITY;
        float sum_exp = 0.0f;
        float sums[FALLBACK_CHANNELS_PER_LANE] = {};
        for (uint64_t ki = 0; ki < key_end; ++ki) {
            const auto *k = strided_row(K, sk, b, hkv, ki);
            const auto *v = strided_row(V, sv, b, hkv, ki);
            const float score = scale * fallback_dot(q, sq.sd, k, sk.sd, d, lane);
            const float next_max = fmaxf(max_score, score);
            const float alpha = max_score == -INFINITY ? 0.0f : expf(max_score - next_max);
            const float beta = expf(score - next_max);
            sum_exp = alpha * sum_exp + beta;
            max_score = next_max;
            #pragma unroll
            for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
                const uint64_t col = tile + i * 32 + lane;
                if (col < d) sums[i] = alpha * sums[i] + beta * load_channel(v, col, sv.sd);
            }
        }
        if (LSE && tile == 0 && lane == 0) {
            LSE[bh * t_q + qi] = max_score + logf(sum_exp);
        }
        const float inv_sum = 1.0f / sum_exp;
        #pragma unroll
        for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
            const uint64_t col = tile + i * 32 + lane;
            if (col < d) {
                out[static_cast<int64_t>(col) * so.sd] = __float2half_rn(sums[i] * inv_sum);
            }
        }
    }
}

__global__ void sdpa_f16_generic_bwd_dq_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dQ, F16SdpaStrides sdq, int accumulate_dq)
{
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t qi = static_cast<uint64_t>(blockIdx.x) * FALLBACK_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (qi >= t_q) return;
    const uint64_t bh = blockIdx.y;
    const uint64_t b = bh / h_q;
    const uint64_t hq = bh % h_q;
    const uint64_t hkv = hq / (h_q / h_kv);
    const auto *q = strided_row(Q, sq, b, hq, qi);
    const auto *dout = strided_row(dO, sdo, b, hq, qi);
    auto *dq = strided_row(dQ, sdq, b, hq, qi);
    const uint64_t key_end = is_causal ? umin64(t_k, qi + 1) : t_k;
    const float lse = LSE[bh * t_q + qi];
    const float row_delta = D_row[bh * t_q + qi];

    for (uint64_t tile = 0; tile < d; tile += FALLBACK_TILE) {
        float sums[FALLBACK_CHANNELS_PER_LANE] = {};
        for (uint64_t ki = 0; ki < key_end; ++ki) {
            const auto *k = strided_row(K, sk, b, hkv, ki);
            const auto *v = strided_row(V, sv, b, hkv, ki);
            const float s = fallback_dot(q, sq.sd, k, sk.sd, d, lane);
            const float dp = fallback_dot(dout, sdo.sd, v, sv.sd, d, lane);
            const float ds = expf(s * scale - lse) * (dp - row_delta) * scale;
            #pragma unroll
            for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
                const uint64_t col = tile + i * 32 + lane;
                if (col < d) sums[i] += ds * load_channel(k, col, sk.sd);
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
            const uint64_t col = tile + i * 32 + lane;
            if (col < d) {
                float value = sums[i];
                if (accumulate_dq) value += load_channel(dq, col, sdq.sd);
                dq[static_cast<int64_t>(col) * sdq.sd] = __float2half_rn(value);
            }
        }
    }
}

__global__ void sdpa_f16_generic_bwd_dkdv_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const __half *__restrict__ Q, F16SdpaStrides sq,
    const __half *__restrict__ K, F16SdpaStrides sk,
    const __half *__restrict__ V, F16SdpaStrides sv,
    const __half *__restrict__ dO, F16SdpaStrides sdo,
    const float *__restrict__ LSE, const float *__restrict__ D_row,
    __half *__restrict__ dK_opt, F16SdpaStrides sdk,
    __half *__restrict__ dV_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t ki = static_cast<uint64_t>(blockIdx.x) * FALLBACK_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (ki >= t_k) return;
    const uint64_t b = blockIdx.y / h_kv;
    const uint64_t hkv = blockIdx.y % h_kv;
    const uint64_t group = h_q / h_kv;
    const auto *k = strided_row(K, sk, b, hkv, ki);
    const auto *v = dK_opt ? strided_row(V, sv, b, hkv, ki) : nullptr;
    auto *dk = dK_opt ? strided_row(dK_opt, sdk, b, hkv, ki) : nullptr;
    auto *dv = dV_opt ? strided_row(dV_opt, sdv, b, hkv, ki) : nullptr;
    const uint64_t query_start = is_causal ? ki : 0;

    for (uint64_t tile = 0; tile < d; tile += FALLBACK_TILE) {
        float sum_k[FALLBACK_CHANNELS_PER_LANE] = {};
        float sum_v[FALLBACK_CHANNELS_PER_LANE] = {};
        for (uint64_t hq = hkv * group; hq < (hkv + 1) * group; ++hq) {
            const uint64_t bh = b * h_q + hq;
            for (uint64_t qi = query_start; qi < t_q; ++qi) {
                const auto *q = strided_row(Q, sq, b, hq, qi);
                const auto *dout = strided_row(dO, sdo, b, hq, qi);
                const float s = fallback_dot(q, sq.sd, k, sk.sd, d, lane);
                const float p = expf(s * scale - LSE[bh * t_q + qi]);
                float ds = 0.0f;
                if (dk) {
                    const float dp = fallback_dot(dout, sdo.sd, v, sv.sd, d, lane);
                    ds = p * (dp - D_row[bh * t_q + qi]) * scale;
                }
                #pragma unroll
                for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
                    const uint64_t col = tile + i * 32 + lane;
                    if (col < d) {
                        if (dk) sum_k[i] += ds * load_channel(q, col, sq.sd);
                        if (dv) sum_v[i] += p * load_channel(dout, col, sdo.sd);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < FALLBACK_CHANNELS_PER_LANE; ++i) {
            const uint64_t col = tile + i * 32 + lane;
            if (col < d) {
                if (dk) {
                    float value_k = sum_k[i];
                    if (accumulate_dk) value_k += load_channel(dk, col, sdk.sd);
                    dk[static_cast<int64_t>(col) * sdk.sd] = __float2half_rn(value_k);
                }
                if (dv) {
                    float value_v = sum_v[i];
                    if (accumulate_dv) value_v += load_channel(dv, col, sdv.sd);
                    dv[static_cast<int64_t>(col) * sdv.sd] = __float2half_rn(value_v);
                }
            }
        }
    }
}

static bool stride_aligned8(const void *ptr, F16SdpaStrides s) {
    return s.sd == 1 &&
           ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) &&
           ((s.sb & 7LL) == 0LL) &&
           ((s.sh & 7LL) == 0LL) &&
           ((s.st & 7LL) == 0LL);
}

static bool tc_head_dim_ok(uint64_t d) {
    return d == 32 || d == 64 || d == 80 || d == 96 || d == 128 || d == 256;
}

// --- SM80+ dynamic SMEM sizes ---
template<int D>
constexpr size_t fwd_smem_bytes() {
    return 4ULL * 64ULL * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4);
}
constexpr size_t fwd_d256_smem_bytes() {
    return (64ULL + 32ULL + 32ULL + 32ULL) * 32ULL * sizeof(uint4); // 80 KB
}
template<int D>
constexpr size_t dq_smem_bytes() {
    constexpr size_t br = (D <= 64) ? 128ULL : 64ULL;
    constexpr size_t nv = (D <= 64) ? 2ULL : 1ULL;
    return (2ULL * br + (2ULL + nv) * 64ULL) * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4);
}
constexpr size_t dq_d256_smem_bytes() {
    return (64ULL + 64ULL + 32ULL + 32ULL) * 32ULL * sizeof(uint4); // 96 KB
}
template<int D>
constexpr size_t dkdv_smem_bytes() {
    constexpr size_t bc = (D <= 64) ? 128ULL : 64ULL;
    constexpr size_t ndo = (D <= 64) ? 2ULL : 1ULL;
    return (2ULL * bc + (2ULL + ndo) * 64ULL) * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4)
           + (2ULL + ndo) * 64ULL * sizeof(float);
}
constexpr size_t dkdv_d256_smem_bytes() {
    return 4ULL * 32ULL * 32ULL * sizeof(uint4) + 64ULL * sizeof(float); // 64.25 KB
}
constexpr size_t fwd_d64_4w_smem_bytes() {
    return 4ULL * 64ULL * 8ULL * sizeof(uint4); // 32 KB
}
constexpr size_t fwd_d128_4w_smem_bytes() {
    return 3ULL * 64ULL * 16ULL * sizeof(uint4); // 48 KB
}
constexpr size_t bwd_fused_d64_4w_smem_bytes() {
    return 6ULL * 64ULL * 8ULL * sizeof(uint4) + 2ULL * 64ULL * sizeof(float); // 49,664 B = 48.5 KB
}
template<int D>
constexpr size_t bwd_fused_smem_bytes() {
    constexpr size_t staging_bytes = (D == 128) ? (32ULL * 1024ULL) : (16ULL * 1024ULL);
    return 4ULL * 64ULL * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4)
           + staging_bytes
           + 2ULL * 64ULL * sizeof(float); // 98,816 B (96.5 KB) for D=128; 82,432 B (80.5 KB) for D=96
}
constexpr size_t bwd_fused_d256_smem_bytes() {
    return 4ULL * 32ULL * 32ULL * sizeof(uint4)
           + 2ULL * 32ULL * 4ULL * sizeof(uint4)
           + 2ULL * 32ULL * sizeof(float); // 69,888 B = 68.25 KB
}
template<int D>
constexpr size_t bwd_fused_krow_smem_bytes() {
    constexpr size_t ds_u4 = (D == 128) ? 2048ULL : 1024ULL;
    return (128ULL + 64ULL + 64ULL) * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4)
           + ds_u4 * sizeof(uint4)
           + 2ULL * 64ULL * sizeof(float); // 49,664 B (48.5 KiB) for D=64; 98,816 B (96.5 KiB) for D=128
}
constexpr size_t bwd_fused_d256_krow_smem_bytes() {
    return (64ULL + 64ULL + 32ULL + 32ULL) * 32ULL * sizeof(uint4)
           + 2ULL * 32ULL * sizeof(float)
           + 4ULL * 4ULL * 32ULL * sizeof(uint32_t); // 100,608 B (98.25 KiB <= 99 KiB)
}

static std::atomic<uint64_t> g_sdpa_f16_prepared_mask{0ULL};

// 3D L2 head-group swizzle for SM80+ forward: grid = (G, num_q_tiles, ceil(total_bh / G)).
// For causal, launch all heads together (grid_z=1) so heaviest causal tiles run in Wave 1 with no tail straggler.
static dim3 compute_fwd_l2_grid(
    const Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv,
    uint64_t t_k, uint64_t d, uint64_t num_q_tiles, int is_causal)
{
    uint64_t total_bh = batch * h_q;
    if (is_causal && total_bh <= 65535ULL) {
        return dim3(static_cast<unsigned>(total_bh),
                    static_cast<unsigned>(num_q_tiles),
                    1u);
    }
    uint64_t total_bkv = batch * h_kv;
    uint64_t gqa = h_q / h_kv;
    uint64_t kv_per_head = t_k * d * 4ULL; // K + V in FP16 (2 + 2 bytes)
    uint64_t l2_bytes = (ctx->l2_bytes > 0) ? static_cast<uint64_t>(ctx->l2_bytes)
                                            : (4ULL * 1024ULL * 1024ULL);
    uint64_t l2_budget = (l2_bytes * 3ULL) / 4ULL;
    uint64_t kv_group = total_bkv;
    if (kv_per_head > 0 && total_bkv * kv_per_head > l2_budget) {
        uint64_t max_kv = l2_budget / kv_per_head;
        if (max_kv < 1ULL) max_kv = 1ULL;
        if (max_kv < total_bkv) {
            uint64_t num_groups = (total_bkv + max_kv - 1ULL) / max_kv;
            if (num_groups > 65535ULL) num_groups = 65535ULL;
            kv_group = (total_bkv + num_groups - 1ULL) / num_groups;
        }
    }
    uint64_t G = kv_group * gqa;
    if (G > total_bh) G = total_bh;
    if (G < 1ULL) G = 1ULL;
    uint64_t grid_z = (total_bh + G - 1ULL) / G;
    if (grid_z > 65535ULL) {
        G = (total_bh + 65534ULL) / 65535ULL;
        grid_z = (total_bh + G - 1ULL) / G;
    }
    return dim3(static_cast<unsigned>(G),
                static_cast<unsigned>(num_q_tiles),
                static_cast<unsigned>(grid_z));
}

// 3D L2 head-group swizzle for SM80+ fused backward: grid = (G, num_k_tiles, ceil(h_dim / G)).
// For causal, launch all heads together (grid_z=1) so heaviest k_tile=0 tiles run in Wave 1 with no tail straggler.
static dim3 compute_bwd_l2_grid(
    const Context *ctx, uint64_t h_dim, uint64_t t_q, uint64_t d, uint64_t num_k_tiles, int is_causal)
{
    if (is_causal && h_dim <= 65535ULL) {
        return dim3(static_cast<unsigned>(h_dim),
                    static_cast<unsigned>(num_k_tiles),
                    1u);
    }
    uint64_t q_bytes_per_head = t_q * d * 8ULL;
    uint64_t l2_bytes = (ctx->l2_bytes > 0) ? static_cast<uint64_t>(ctx->l2_bytes)
                                            : (4ULL * 1024ULL * 1024ULL);
    uint64_t l2_budget = (l2_bytes * 3ULL) / 4ULL;
    uint64_t G = h_dim;
    if (q_bytes_per_head > 0 && h_dim * q_bytes_per_head > l2_budget) {
        uint64_t max_h = l2_budget / q_bytes_per_head;
        if (max_h < 1ULL) max_h = 1ULL;
        if (max_h < h_dim) {
            uint64_t num_groups = (h_dim + max_h - 1ULL) / max_h;
            if (num_groups > 65535ULL) num_groups = 65535ULL;
            G = (h_dim + num_groups - 1ULL) / num_groups;
        }
    }
    if (G > h_dim) G = h_dim;
    if (G < 1ULL) G = 1ULL;
    uint64_t grid_z = (h_dim + G - 1ULL) / G;
    if (grid_z > 65535ULL) {
        G = (h_dim + 65534ULL) / 65535ULL;
        grid_z = (h_dim + G - 1ULL) / G;
    }
    return dim3(static_cast<unsigned>(G),
                static_cast<unsigned>(num_k_tiles),
                static_cast<unsigned>(grid_z));
}

// --- SM75 (T4, 64 KB max dynamic SMEM) compact SMEM sizes (all <= 48.5 KB) ---
template<int D>
constexpr size_t sm75_fwd_smem_bytes() {
    return 2ULL * 64ULL * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4); // 8 / 16 / 32 KB
}
constexpr size_t sm75_fwd_d256_smem_bytes() {
    return (64ULL + 32ULL) * 32ULL * sizeof(uint4); // 48 KB
}
template<int D>
constexpr size_t sm75_dq_smem_bytes() {
    constexpr size_t br = (D <= 64) ? 128ULL : 64ULL;
    return (2ULL * br + 64ULL) * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4); // 20 / 40 / 48 KB
}
constexpr size_t sm75_dq_d256_smem_bytes() {
    return (32ULL + 32ULL + 32ULL) * 32ULL * sizeof(uint4); // 48 KB
}
template<int D>
constexpr size_t sm75_dkdv_smem_bytes() {
    constexpr size_t bc = (D <= 64) ? 128ULL : 64ULL;
    constexpr size_t br = (D <= 64) ? 64ULL : 32ULL;
    return (2ULL * bc + 2ULL * br) * static_cast<size_t>(SmemTraits<D>::D8_SMEM) * sizeof(uint4)
           + 2ULL * br * sizeof(float); // 24.5 KB (D=32) / 48.5 KB (D=64) / 48.25 KB (D=80,96,128)
}
constexpr size_t sm75_dkdv_d256_smem_bytes() {
    return (2ULL * 32ULL + 2ULL * 16ULL) * 32ULL * sizeof(uint4) + 2ULL * 16ULL * sizeof(float); // 49,280 B = 48.125 KB
}

static int ensure_smem(const void *func, size_t bytes) {
    if (bytes <= 48 * 1024) return 0;
    return rt(cudaFuncSetAttribute(
        func, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

template<int D>
static int prepare_dim_kernels() {
    int code = 0;
    const size_t fs = fwd_smem_bytes<D>();
    const size_t qs = dq_smem_bytes<D>();
    const size_t ks = dkdv_smem_bytes<D>();
    if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_128x64_kernel<D, true, true>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_128x64_kernel<D, true, false>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_128x64_kernel<D, false, true>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_128x64_kernel<D, false, false>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dq_kernel<D, true>, qs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dq_kernel<D, false>, qs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dkdv_kernel<D, true>, ks))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dkdv_kernel<D, false>, ks))) return code;
    if constexpr (D == 96 || D == 128) {
        const size_t bf = bwd_fused_smem_bytes<D>();
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_kernel<D, true,  false>, bf))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_kernel<D, false, false>, bf))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_kernel<D, true,  true>,  bf))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_kernel<D, false, true>,  bf))) return code;
    }
    if constexpr (D == 64 || D == 128) {
        const size_t kr = bwd_fused_krow_smem_bytes<D>();
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_krow_kernel<D, true,  false>, kr))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_krow_kernel<D, false, false>, kr))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_krow_kernel<D, true,  true>,  kr))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_krow_kernel<D, false, true>,  kr))) return code;
    }
    return 0;
}

template<int D>
static int prepare_sm75_dim_kernels() {
    int code = 0;
    const size_t fs = sm75_fwd_smem_bytes<D>();
    const size_t qs = sm75_dq_smem_bytes<D>();
    const size_t ks = sm75_dkdv_smem_bytes<D>();
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_kernel<D, true, true>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_kernel<D, true, false>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_kernel<D, false, true>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_kernel<D, false, false>, fs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dq_kernel<D, true>, qs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dq_kernel<D, false>, qs))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dkdv_kernel<D, true>, ks))) return code;
    if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dkdv_kernel<D, false>, ks))) return code;
    return 0;
}

template<int D>
static int launch_bwd_fused(
    Context *ctx, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal, bool gqa_atomic_kv, uint64_t h_dim, dim3 bwd_grid,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_accum_f32,
    __half *dkp, F16SdpaStrides sdk,
    __half *dvp, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    constexpr size_t smem = bwd_fused_smem_bytes<D>();
    if (gqa_atomic_kv) {
        if (is_causal) {
            sdpa_f16_tc_bwd_fused_kernel<D, true, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        } else {
            sdpa_f16_tc_bwd_fused_kernel<D, false, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        }
    } else {
        if (is_causal) {
            sdpa_f16_tc_bwd_fused_kernel<D, true, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        } else {
            sdpa_f16_tc_bwd_fused_kernel<D, false, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        }
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_bwd_fused_krow(
    Context *ctx, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal, bool gqa_atomic_kv, uint64_t h_dim, dim3 bwd_grid,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_accum_f32,
    __half *dkp, F16SdpaStrides sdk,
    __half *dvp, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    constexpr size_t smem = bwd_fused_krow_smem_bytes<D>();
    if (gqa_atomic_kv) {
        if (is_causal) {
            sdpa_f16_tc_bwd_fused_krow_kernel<D, true, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        } else {
            sdpa_f16_tc_bwd_fused_krow_kernel<D, false, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        }
    } else {
        if (is_causal) {
            sdpa_f16_tc_bwd_fused_krow_kernel<D, true, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        } else {
            sdpa_f16_tc_bwd_fused_krow_kernel<D, false, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
        }
    }
    return rt(cudaGetLastError());
}

static int launch_bwd_prep_impl(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t t_q, uint64_t d,
    const __half *op, F16SdpaStrides so,
    const __half *dop, F16SdpaStrides sdo,
    float *d_row_f32, float *dq_accum_opt, int vec8)
{
    uint64_t total_bh = batch * h_q;
    if (vec8 && d == 64ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 15ULL) / 16ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_bwd_prep_fast_kernel<64><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, op, so, dop, sdo, d_row_f32, dq_accum_opt);
    } else if (vec8 && d == 128ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 7ULL) / 8ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_bwd_prep_fast_kernel<128><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, op, so, dop, sdo, d_row_f32, dq_accum_opt);
    } else if (vec8 && d == 256ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_bwd_prep_fast_kernel<256><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, op, so, dop, sdo, d_row_f32, dq_accum_opt);
    } else {
        dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_bwd_prep_kernel<<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, d, op, so, dop, sdo, d_row_f32, dq_accum_opt, vec8);
    }
    return rt(cudaGetLastError());
}

static int launch_dq_f32_to_f16_impl(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t t_q, uint64_t d,
    const float *dq_accum_f32, __half *dqp, F16SdpaStrides sdq, int accumulate_dq)
{
    uint64_t total_bh = batch * h_q;
    if (d == 64ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 15ULL) / 16ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_dq_f32_to_f16_fast_kernel<64><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, dq_accum_f32, dqp, sdq, accumulate_dq);
    } else if (d == 128ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 7ULL) / 8ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_dq_f32_to_f16_fast_kernel<128><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, dq_accum_f32, dqp, sdq, accumulate_dq);
    } else if (d == 256ULL) {
        dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_dq_f32_to_f16_fast_kernel<256><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, dq_accum_f32, dqp, sdq, accumulate_dq);
    } else {
        dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh));
        sdpa_f16_dq_f32_to_f16_kernel<<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, d, dq_accum_f32, dqp, sdq, accumulate_dq);
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_fwd_128x64(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    __half *op, F16SdpaStrides so,
    float *lse_opt)
{
    uint64_t total_bh = batch * h_q;
    uint64_t num_q_tiles = (t_q + 127ULL) / 128ULL;
    dim3 grid = compute_fwd_l2_grid(ctx, batch, h_q, h_kv, t_k, static_cast<uint64_t>(D), num_q_tiles, is_causal);
    constexpr size_t smem = fwd_smem_bytes<D>();
    if (is_causal) {
        if (lse_opt) {
            sdpa_f16_tc_fwd_128x64_kernel<D, true, true><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        } else {
            sdpa_f16_tc_fwd_128x64_kernel<D, true, false><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
        }
    } else {
        if (lse_opt) {
            sdpa_f16_tc_fwd_128x64_kernel<D, false, true><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        } else {
            sdpa_f16_tc_fwd_128x64_kernel<D, false, false><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
        }
    }
    return rt(cudaGetLastError());
}

static int launch_fwd_d64_128x64_4w(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    __half *op, F16SdpaStrides so,
    float *lse_opt)
{
    uint64_t total_bh = batch * h_q;
    uint64_t num_q_tiles = (t_q + 127ULL) / 128ULL;
    dim3 grid = compute_fwd_l2_grid(ctx, batch, h_q, h_kv, t_k, 64ULL, num_q_tiles, is_causal);
    constexpr size_t smem = fwd_d64_4w_smem_bytes();
    if (is_causal) {
        if (lse_opt) sdpa_f16_tc_fwd_d64_128x64_4w_kernel<true, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d64_128x64_4w_kernel<true, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    } else {
        if (lse_opt) sdpa_f16_tc_fwd_d64_128x64_4w_kernel<false, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d64_128x64_4w_kernel<false, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

static int launch_fwd_d128_64x64_4w(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    __half *op, F16SdpaStrides so,
    float *lse_opt)
{
    uint64_t total_bh = batch * h_q;
    uint64_t num_q_tiles = (t_q + 63ULL) / 64ULL;
    dim3 grid = compute_fwd_l2_grid(ctx, batch, h_q, h_kv, t_k, 128ULL, num_q_tiles, is_causal);
    constexpr size_t smem = fwd_d128_4w_smem_bytes();
    if (is_causal) {
        if (lse_opt) sdpa_f16_tc_fwd_d128_64x64_4w_kernel<true, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d128_64x64_4w_kernel<true, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    } else {
        if (lse_opt) sdpa_f16_tc_fwd_d128_64x64_4w_kernel<false, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d128_64x64_4w_kernel<false, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

static int launch_fwd_d256(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    __half *op, F16SdpaStrides so,
    float *lse_opt)
{
    uint64_t total_bh = batch * h_q;
    uint64_t num_q_tiles = (t_q + 63ULL) / 64ULL;
    dim3 grid = compute_fwd_l2_grid(ctx, batch, h_q, h_kv, t_k, 256ULL, num_q_tiles, is_causal);
    constexpr size_t smem = fwd_d256_smem_bytes();
    if (is_causal) {
        if (lse_opt) sdpa_f16_tc_fwd_d256_kernel<true, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d256_kernel<true, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    } else {
        if (lse_opt) sdpa_f16_tc_fwd_d256_kernel<false, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, total_bh);
        else         sdpa_f16_tc_fwd_d256_kernel<false, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_bwd_dq(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    __half *dqp, F16SdpaStrides sdq, int accumulate_dq)
{
    constexpr uint64_t br = (D <= 64) ? 128ULL : 64ULL;
    constexpr unsigned thr = (D <= 64) ? 256u : 128u;
    constexpr size_t smem = dq_smem_bytes<D>();
    dim3 grid(static_cast<unsigned>((t_q + br - 1ULL) / br), static_cast<unsigned>(batch * h_q));
    if (is_causal) {
        sdpa_f16_tc_bwd_dq_kernel<D, true><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
    } else {
        sdpa_f16_tc_bwd_dq_kernel<D, false><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_bwd_dkdv(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    __half *dkp, F16SdpaStrides sdk,
    __half *dvp, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    constexpr uint64_t bc = (D <= 64) ? 128ULL : 64ULL;
    constexpr unsigned thr = (D <= 64) ? 256u : 128u;
    constexpr size_t smem = dkdv_smem_bytes<D>();
    dim3 grid(static_cast<unsigned>((t_k + bc - 1ULL) / bc), static_cast<unsigned>(batch * h_kv));
    if (is_causal) {
        sdpa_f16_tc_bwd_dkdv_kernel<D, true><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
    } else {
        sdpa_f16_tc_bwd_dkdv_kernel<D, false><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_sm75_fwd(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    __half *op, F16SdpaStrides so,
    float *lse_opt)
{
    constexpr uint64_t br = (D <= 64) ? 128ULL : 64ULL;
    constexpr unsigned thr = (D <= 64) ? 256u : 128u;
    constexpr size_t smem = sm75_fwd_smem_bytes<D>();
    uint64_t num_q_tiles = (t_q + br - 1ULL) / br;
    int head_outer = (t_k >= 2048ULL && (batch * h_q * t_k * static_cast<uint64_t>(D) * 4ULL > 4ULL * 1024ULL * 1024ULL)) ? 1 : 0;
    dim3 grid = head_outer
        ? dim3(static_cast<unsigned>(num_q_tiles), static_cast<unsigned>(batch * h_q))
        : dim3(static_cast<unsigned>(batch * h_q), static_cast<unsigned>(num_q_tiles));
    if (is_causal) {
        if (lse_opt) {
            sdpa_f16_sm75_fwd_kernel<D, true, true><<<grid, thr, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, head_outer);
        } else {
            sdpa_f16_sm75_fwd_kernel<D, true, false><<<grid, thr, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, head_outer);
        }
    } else {
        if (lse_opt) {
            sdpa_f16_sm75_fwd_kernel<D, false, true><<<grid, thr, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_opt, head_outer);
        } else {
            sdpa_f16_sm75_fwd_kernel<D, false, false><<<grid, thr, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, head_outer);
        }
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_sm75_bwd_dq(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    __half *dqp, F16SdpaStrides sdq, int accumulate_dq)
{
    constexpr uint64_t br = (D <= 64) ? 128ULL : 64ULL;
    constexpr unsigned thr = (D <= 64) ? 256u : 128u;
    constexpr size_t smem = sm75_dq_smem_bytes<D>();
    dim3 grid(static_cast<unsigned>((t_q + br - 1ULL) / br), static_cast<unsigned>(batch * h_q));
    if (is_causal) {
        sdpa_f16_sm75_bwd_dq_kernel<D, true><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
    } else {
        sdpa_f16_sm75_bwd_dq_kernel<D, false><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
    }
    return rt(cudaGetLastError());
}

template<int D>
static int launch_sm75_bwd_dkdv(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, int is_causal,
    const __half *qp, F16SdpaStrides sq,
    const __half *kp, F16SdpaStrides sk,
    const __half *vp, F16SdpaStrides sv,
    const __half *dop, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    __half *dkp, F16SdpaStrides sdk,
    __half *dvp, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    constexpr uint64_t bc = (D <= 64) ? 128ULL : 64ULL;
    constexpr unsigned thr = (D <= 64) ? 256u : 128u;
    constexpr size_t smem = sm75_dkdv_smem_bytes<D>();
    dim3 grid(static_cast<unsigned>((t_k + bc - 1ULL) / bc), static_cast<unsigned>(batch * h_kv));
    if (is_causal) {
        sdpa_f16_sm75_bwd_dkdv_kernel<D, true><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
    } else {
        sdpa_f16_sm75_bwd_dkdv_kernel<D, false><<<grid, thr, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
    }
    return rt(cudaGetLastError());
}

} // namespace

// ============================================================================
// extern "C" Entrypoints
// ============================================================================
extern "C" int fa_cuda_sdpa_f16_prepare(Context *ctx) {
    if (!ctx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    const bool track_dev = (ctx->device >= 0 && ctx->device < 64);
    const uint64_t dev_bit = track_dev ? (1ULL << static_cast<unsigned>(ctx->device)) : 0ULL;
    if (track_dev && (g_sdpa_f16_prepared_mask.load(std::memory_order_acquire) & dev_bit)) {
        return 0;
    }
    // NEVER call cudaFuncSetAttribute during CUDA Graph capture.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx->stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return 0;
    }
    if (ctx->cc_major >= 8) {
        if ((code = prepare_dim_kernels<32>())) return code;
        if ((code = prepare_dim_kernels<64>())) return code;
        if ((code = prepare_dim_kernels<80>())) return code;
        if ((code = prepare_dim_kernels<96>())) return code;
        if ((code = prepare_dim_kernels<128>())) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d256_kernel<true, true>, fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d256_kernel<true, false>, fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d256_kernel<false, true>, fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d256_kernel<false, false>, fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dq_d256_kernel<true>, dq_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dq_d256_kernel<false>, dq_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dkdv_d256_kernel<true>, dkdv_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_dkdv_d256_kernel<false>, dkdv_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d64_128x64_4w_kernel<true, true>, fwd_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d64_128x64_4w_kernel<true, false>, fwd_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d64_128x64_4w_kernel<false, true>, fwd_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d64_128x64_4w_kernel<false, false>, fwd_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d128_64x64_4w_kernel<true, true>, fwd_d128_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d128_64x64_4w_kernel<true, false>, fwd_d128_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d128_64x64_4w_kernel<false, true>, fwd_d128_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_fwd_d128_64x64_4w_kernel<false, false>, fwd_d128_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d64_4w_kernel<true,  false>, bwd_fused_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d64_4w_kernel<false, false>, bwd_fused_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d64_4w_kernel<true,  true>,  bwd_fused_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d64_4w_kernel<false, true>,  bwd_fused_d64_4w_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_kernel<true,  false>, bwd_fused_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_kernel<false, false>, bwd_fused_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_kernel<true,  true>,  bwd_fused_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_kernel<false, true>,  bwd_fused_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_krow_kernel<true,  false>, bwd_fused_d256_krow_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_krow_kernel<false, false>, bwd_fused_d256_krow_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_krow_kernel<true,  true>,  bwd_fused_d256_krow_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_tc_bwd_fused_d256_krow_kernel<false, true>,  bwd_fused_d256_krow_smem_bytes()))) return code;
        if (track_dev) g_sdpa_f16_prepared_mask.fetch_or(dev_bit, std::memory_order_release);
        return 0;
    }
    if (ctx->cc_major == 7 && ctx->cc_minor >= 5) {
        if ((code = prepare_sm75_dim_kernels<32>())) return code;
        if ((code = prepare_sm75_dim_kernels<64>())) return code;
        if ((code = prepare_sm75_dim_kernels<80>())) return code;
        if ((code = prepare_sm75_dim_kernels<96>())) return code;
        if ((code = prepare_sm75_dim_kernels<128>())) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_d256_kernel<true, true>, sm75_fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_d256_kernel<true, false>, sm75_fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_d256_kernel<false, true>, sm75_fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_fwd_d256_kernel<false, false>, sm75_fwd_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dq_d256_kernel<true>, sm75_dq_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dq_d256_kernel<false>, sm75_dq_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dkdv_d256_kernel<true>, sm75_dkdv_d256_smem_bytes()))) return code;
        if ((code = ensure_smem((const void *)sdpa_f16_sm75_bwd_dkdv_d256_kernel<false>, sm75_dkdv_d256_smem_bytes()))) return code;
        if (track_dev) g_sdpa_f16_prepared_mask.fetch_or(dev_bit, std::memory_order_release);
        return 0;
    }
    return 0;
}

extern "C" int fa_cuda_sdpa_f16_fwd(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    uint16_t *out, F16SdpaStrides so,
    float *lse_f32_opt)
{
    if (!ctx || h_q == 0 || h_kv == 0 || (h_q % h_kv) != 0 || d == 0) {
        return rt(cudaErrorInvalidValue);
    }
    if (batch == 0 || t_q == 0) return 0;
    if (!q || !k || !v || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;

    const __half *qp = reinterpret_cast<const __half *>(q);
    const __half *kp = reinterpret_cast<const __half *>(k);
    const __half *vp = reinterpret_cast<const __half *>(v);
    __half *op = reinterpret_cast<__half *>(out);

    bool aligned_tc = tc_head_dim_ok(d) && (t_k > 0) &&
                      stride_aligned8(q, sq) && stride_aligned8(k, sk) &&
                      stride_aligned8(v, sv) && stride_aligned8(out, so);

    if (aligned_tc && ctx->cc_major >= 8) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_fwd_128x64<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 64:  return launch_fwd_d64_128x64_4w(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 80:  return launch_fwd_128x64<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 96:  return launch_fwd_128x64<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 128: return launch_fwd_d128_64x64_4w(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 256: return launch_fwd_d256(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            default: break;
        }
    } else if (aligned_tc && ctx->cc_major == 7 && ctx->cc_minor >= 5) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_sm75_fwd<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 64:  return launch_sm75_fwd<64>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 80:  return launch_sm75_fwd<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 96:  return launch_sm75_fwd<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 128: return launch_sm75_fwd<128>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
            case 256: {
                uint64_t num_q_tiles = (t_q + 63ULL) / 64ULL;
                int head_outer = (t_k >= 2048ULL && (batch * h_q * t_k * 256ULL * 4ULL > 4ULL * 1024ULL * 1024ULL)) ? 1 : 0;
                dim3 grid = head_outer
                    ? dim3(static_cast<unsigned>(num_q_tiles), static_cast<unsigned>(batch * h_q))
                    : dim3(static_cast<unsigned>(batch * h_q), static_cast<unsigned>(num_q_tiles));
                constexpr size_t smem = sm75_fwd_d256_smem_bytes();
                if (is_causal) {
                    if (lse_f32_opt) sdpa_f16_sm75_fwd_d256_kernel<true, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt, head_outer);
                    else             sdpa_f16_sm75_fwd_d256_kernel<true, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, head_outer);
                } else {
                    if (lse_f32_opt) sdpa_f16_sm75_fwd_d256_kernel<false, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt, head_outer);
                    else             sdpa_f16_sm75_fwd_d256_kernel<false, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, op, so, nullptr, head_outer);
                }
                return rt(cudaGetLastError());
            }
            default: break;
        }
    }

    dim3 grid(static_cast<unsigned>((t_q + FALLBACK_ROWS_PER_BLOCK - 1) / FALLBACK_ROWS_PER_BLOCK),
              static_cast<unsigned>(batch * h_q));
    sdpa_f16_generic_fwd_kernel<<<grid, 32 * FALLBACK_ROWS_PER_BLOCK, 0, ctx->stream>>>(
        h_q, h_kv, t_q, t_k, d, scale, is_causal, qp, sq, kp, sk, vp, sv, op, so, lse_f32_opt);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_f16_bwd_prep(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t t_q, uint64_t d,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    float *d_row_f32)
{
    if (!ctx || h_q == 0 || d == 0) return rt(cudaErrorInvalidValue);
    if (batch == 0 || t_q == 0) return 0;
    if (!o || !do_in || !d_row_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    int vec8 = ((d & 7ULL) == 0ULL) && stride_aligned8(o, so) && stride_aligned8(do_in, sdo);
    return launch_bwd_prep_impl(
        ctx, batch, h_q, t_q, d,
        reinterpret_cast<const __half *>(o), so,
        reinterpret_cast<const __half *>(do_in), sdo,
        d_row_f32, nullptr, vec8);
}

extern "C" int fa_cuda_sdpa_f16_bwd_dq(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    int accumulate_dq)
{
    if (!ctx || h_q == 0 || h_kv == 0 || (h_q % h_kv) != 0 || d == 0) return rt(cudaErrorInvalidValue);
    if (batch == 0 || t_q == 0 || t_k == 0) return 0;
    if (!q || !k || !v || !do_in || !lse_f32 || !d_row_f32 || !dq) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;

    const __half *qp = reinterpret_cast<const __half *>(q);
    const __half *kp = reinterpret_cast<const __half *>(k);
    const __half *vp = reinterpret_cast<const __half *>(v);
    const __half *dop = reinterpret_cast<const __half *>(do_in);
    __half *dqp = reinterpret_cast<__half *>(dq);

    bool aligned_tc = tc_head_dim_ok(d) &&
                      stride_aligned8(q, sq) && stride_aligned8(k, sk) && stride_aligned8(v, sv) &&
                      stride_aligned8(do_in, sdo) && stride_aligned8(dq, sdq);

    if (aligned_tc && ctx->cc_major >= 8) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_bwd_dq<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 64:  return launch_bwd_dq<64>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 80:  return launch_bwd_dq<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 96:  return launch_bwd_dq<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 128: return launch_bwd_dq<128>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 256: {
                dim3 grid(static_cast<unsigned>((t_q + 63ULL) / 64ULL), static_cast<unsigned>(batch * h_q));
                constexpr size_t smem = dq_d256_smem_bytes();
                if (is_causal) sdpa_f16_tc_bwd_dq_d256_kernel<true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
                else           sdpa_f16_tc_bwd_dq_d256_kernel<false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
                return rt(cudaGetLastError());
            }
            default: break;
        }
    } else if (aligned_tc && ctx->cc_major == 7 && ctx->cc_minor >= 5) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_sm75_bwd_dq<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 64:  return launch_sm75_bwd_dq<64>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 80:  return launch_sm75_bwd_dq<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 96:  return launch_sm75_bwd_dq<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 128: return launch_sm75_bwd_dq<128>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
            case 256: {
                dim3 grid(static_cast<unsigned>((t_q + 31ULL) / 32ULL), static_cast<unsigned>(batch * h_q));
                constexpr size_t smem = sm75_dq_d256_smem_bytes();
                if (is_causal) sdpa_f16_sm75_bwd_dq_d256_kernel<true><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
                else           sdpa_f16_sm75_bwd_dq_d256_kernel<false><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
                return rt(cudaGetLastError());
            }
            default: break;
        }
    }

    dim3 grid(static_cast<unsigned>((t_q + FALLBACK_ROWS_PER_BLOCK - 1) / FALLBACK_ROWS_PER_BLOCK),
              static_cast<unsigned>(batch * h_q));
    sdpa_f16_generic_bwd_dq_kernel<<<grid, 32 * FALLBACK_ROWS_PER_BLOCK, 0, ctx->stream>>>(
        h_q, h_kv, t_q, t_k, d, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dqp, sdq, accumulate_dq);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_f16_bwd_dkdv(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    uint16_t *dk_opt, F16SdpaStrides sdk,
    uint16_t *dv_opt, F16SdpaStrides sdv,
    int accumulate_dk, int accumulate_dv)
{
    if (!ctx || h_q == 0 || h_kv == 0 || (h_q % h_kv) != 0 || d == 0) return rt(cudaErrorInvalidValue);
    if (batch == 0 || t_q == 0 || t_k == 0 || (!dk_opt && !dv_opt)) return 0;
    if (!q || !k || (dk_opt && !v) || !do_in || !lse_f32 || !d_row_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;

    const __half *qp = reinterpret_cast<const __half *>(q);
    const __half *kp = reinterpret_cast<const __half *>(k);
    const __half *vp = reinterpret_cast<const __half *>(v);
    const __half *dop = reinterpret_cast<const __half *>(do_in);
    __half *dkp = reinterpret_cast<__half *>(dk_opt);
    __half *dvp = reinterpret_cast<__half *>(dv_opt);

    bool v_ok = !dk_opt || stride_aligned8(v, sv);
    bool dk_ok = !dk_opt || stride_aligned8(dk_opt, sdk);
    bool dv_ok = !dv_opt || stride_aligned8(dv_opt, sdv);
    bool aligned_tc = tc_head_dim_ok(d) &&
                      stride_aligned8(q, sq) && stride_aligned8(k, sk) && v_ok &&
                      stride_aligned8(do_in, sdo) && dk_ok && dv_ok;

    if (aligned_tc && ctx->cc_major >= 8) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_bwd_dkdv<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 64:  return launch_bwd_dkdv<64>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 80:  return launch_bwd_dkdv<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 96:  return launch_bwd_dkdv<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 128: return launch_bwd_dkdv<128>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 256: {
                dim3 grid(static_cast<unsigned>((t_k + 31ULL) / 32ULL), static_cast<unsigned>(batch * h_kv), 2u);
                constexpr size_t smem = dkdv_d256_smem_bytes();
                if (is_causal) sdpa_f16_tc_bwd_dkdv_d256_kernel<true><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
                else           sdpa_f16_tc_bwd_dkdv_d256_kernel<false><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
                return rt(cudaGetLastError());
            }
            default: break;
        }
    } else if (aligned_tc && ctx->cc_major == 7 && ctx->cc_minor >= 5) {
        if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;
        switch (d) {
            case 32:  return launch_sm75_bwd_dkdv<32>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 64:  return launch_sm75_bwd_dkdv<64>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 80:  return launch_sm75_bwd_dkdv<80>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 96:  return launch_sm75_bwd_dkdv<96>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 128: return launch_sm75_bwd_dkdv<128>(ctx, batch, h_q, h_kv, t_q, t_k, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            case 256: {
                dim3 grid(static_cast<unsigned>((t_k + 31ULL) / 32ULL), static_cast<unsigned>(batch * h_kv), 2u);
                constexpr size_t smem = sm75_dkdv_d256_smem_bytes();
                if (is_causal) sdpa_f16_sm75_bwd_dkdv_d256_kernel<true><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
                else           sdpa_f16_sm75_bwd_dkdv_d256_kernel<false><<<grid, 64, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
                return rt(cudaGetLastError());
            }
            default: break;
        }
    }

    dim3 grid(static_cast<unsigned>((t_k + FALLBACK_ROWS_PER_BLOCK - 1) / FALLBACK_ROWS_PER_BLOCK),
              static_cast<unsigned>(batch * h_kv));
    sdpa_f16_generic_bwd_dkdv_kernel<<<grid, 32 * FALLBACK_ROWS_PER_BLOCK, 0, ctx->stream>>>(
        h_q, h_kv, t_q, t_k, d, scale, is_causal, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_f16_bwd(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32, float *d_row_f32,
    float *gqa_dk_f32, float *gqa_dv_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    uint16_t *dk, F16SdpaStrides sdk,
    uint16_t *dv, F16SdpaStrides sdv,
    int accumulate_dq, int accumulate_dk, int accumulate_dv)
{
    (void)gqa_dk_f32;
    (void)gqa_dv_f32;
    int code = fa_cuda_sdpa_f16_bwd_prep(ctx, batch, h_q, t_q, d, o, so, do_in, sdo, d_row_f32);
    if (code) return code;
    code = fa_cuda_sdpa_f16_bwd_dq(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, is_causal,
        q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq, sdq, accumulate_dq);
    if (code) return code;
    return fa_cuda_sdpa_f16_bwd_dkdv(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, is_causal,
        q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dk, sdk, dv, sdv, accumulate_dk, accumulate_dv);
}

extern "C" int fa_cuda_sdpa_f16_copy_or_acc(
    Context *ctx, uint64_t n, const uint16_t *src, uint16_t *dst, int accumulate)
{
    if (!ctx) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!src || !dst) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (!accumulate) {
        if (src == dst) return 0;
        return rt(cudaMemcpyAsync(dst, src, static_cast<size_t>(n) * sizeof(uint16_t),
                                  cudaMemcpyDeviceToDevice, ctx->stream));
    }
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3ULL) == 0ULL) {
        uint64_t n2 = (n + 1ULL) >> 1;
        unsigned grid = static_cast<unsigned>(umin64((n2 + 255ULL) / 256ULL, 65535ULL));
        f16_acc_kernel<<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const __half *>(src), reinterpret_cast<__half *>(dst));
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        f16_acc_scalar_kernel<<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const __half *>(src), reinterpret_cast<__half *>(dst));
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_f16_bwd_fused(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, int is_causal,
    const uint16_t *q, F16SdpaStrides sq,
    const uint16_t *k, F16SdpaStrides sk,
    const uint16_t *v, F16SdpaStrides sv,
    const uint16_t *o, F16SdpaStrides so,
    const uint16_t *do_in, F16SdpaStrides sdo,
    const float *lse_f32, float *d_row_f32,
    float *dq_accum_f32,
    uint16_t *dq, F16SdpaStrides sdq,
    uint16_t *dk_opt, F16SdpaStrides sdk,
    uint16_t *dv_opt, F16SdpaStrides sdv,
    int accumulate_dq, int accumulate_dk, int accumulate_dv)
{
    if (!ctx || h_q == 0 || h_kv == 0 || (h_q % h_kv) != 0 || d == 0) return rt(cudaErrorInvalidValue);
    if (batch == 0 || t_q == 0 || t_k == 0) return 0;
    if (!q || !k || !v || !o || !do_in || !lse_f32 || !d_row_f32 || !dq) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;

    bool dk_ok = !dk_opt || stride_aligned8(dk_opt, sdk);
    bool dv_ok = !dv_opt || stride_aligned8(dv_opt, sdv);
    bool tc_fused_ok = (ctx->cc_major >= 8) && dq_accum_f32 != nullptr &&
                       (d == 64 || d == 96 || d == 128 || d == 256) &&
                       stride_aligned8(q, sq) && stride_aligned8(k, sk) && stride_aligned8(v, sv) &&
                       stride_aligned8(do_in, sdo) && stride_aligned8(dq, sdq) && dk_ok && dv_ok;

    if (!tc_fused_ok) {
        code = fa_cuda_sdpa_f16_bwd_prep(ctx, batch, h_q, t_q, d, o, so, do_in, sdo, d_row_f32);
        if (code) return code;
        code = fa_cuda_sdpa_f16_bwd_dq(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, is_causal,
            q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq, sdq, accumulate_dq);
        if (code) return code;
        if (dk_opt || dv_opt) {
            return fa_cuda_sdpa_f16_bwd_dkdv(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, is_causal,
                q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32,
                dk_opt, sdk, dv_opt, sdv, accumulate_dk, accumulate_dv);
        }
        return 0;
    }

    if ((code = fa_cuda_sdpa_f16_prepare(ctx))) return code;

    const __half *qp  = reinterpret_cast<const __half *>(q);
    const __half *kp  = reinterpret_cast<const __half *>(k);
    const __half *vp  = reinterpret_cast<const __half *>(v);
    const __half *op  = reinterpret_cast<const __half *>(o);
    const __half *dop = reinterpret_cast<const __half *>(do_in);
    __half *dqp = reinterpret_cast<__half *>(dq);
    __half *dkp = reinterpret_cast<__half *>(dk_opt);
    __half *dvp = reinterpret_cast<__half *>(dv_opt);

    int vec8 = stride_aligned8(o, so) && stride_aligned8(do_in, sdo);
    if ((code = launch_bwd_prep_impl(ctx, batch, h_q, t_q, d, op, so, dop, sdo, d_row_f32, dq_accum_f32, vec8))) {
        return code;
    }

    const uint64_t sm_count = (ctx->sm_count > 0) ? static_cast<uint64_t>(ctx->sm_count) : 58ULL;
    const bool gqa_eligible = (h_q > h_kv) && ((h_q / h_kv) <= 8ULL) && (dkp || dvp);
    const uint64_t gqa_atomic_thresh = is_causal
        ? std::max<uint64_t>(512ULL, 8ULL * sm_count)
        : std::max<uint64_t>(256ULL, 4ULL * sm_count);
    bool use_krow = false;
    uint64_t bc = 64ULL;
    if (d == 64ULL) {
        use_krow = (t_k >= 2048ULL);
        bc = use_krow ? 128ULL : 64ULL;
    } else if (d == 128ULL) {
        uint64_t nk128 = (t_k + 127ULL) / 128ULL;
        uint64_t cta_est = (gqa_eligible && (batch * h_kv * nk128 < gqa_atomic_thresh))
            ? (batch * h_q * nk128) : (batch * h_kv * nk128);
        use_krow = (t_k >= 256ULL) && (cta_est >= sm_count);
        bc = use_krow ? 128ULL : 64ULL;
    } else if (d == 256ULL) {
        uint64_t nk64 = (t_k + 63ULL) / 64ULL;
        uint64_t cta_est = (gqa_eligible && (batch * h_kv * nk64 < gqa_atomic_thresh))
            ? (batch * h_q * nk64) : (batch * h_kv * nk64);
        use_krow = (t_k >= 128ULL) && (cta_est >= sm_count);
        bc = use_krow ? 64ULL : 32ULL;
    }

    uint64_t num_k_tiles = (t_k + bc - 1ULL) / bc;
    bool gqa_atomic_kv = gqa_eligible && (batch * h_kv * num_k_tiles < gqa_atomic_thresh);
    if (gqa_atomic_kv && ((dkp && !accumulate_dk) || (dvp && !accumulate_dv))) {
        dim3 zgrid(static_cast<unsigned>((t_k + 3ULL) / 4ULL), static_cast<unsigned>(batch * h_kv));
        sdpa_f16_zero_kv_kernel<<<zgrid, 128, 0, ctx->stream>>>(
            h_kv, t_k, d, dkp, sdk, (dkp && !accumulate_dk) ? 1 : 0,
            dvp, sdv, (dvp && !accumulate_dv) ? 1 : 0);
        if ((code = rt(cudaGetLastError()))) return code;
    }
    uint64_t h_dim = batch * (gqa_atomic_kv ? h_q : h_kv);
    dim3 bwd_grid = compute_bwd_l2_grid(ctx, h_dim, t_q, d, num_k_tiles, is_causal);

    switch (d) {
        case 64: {
            if (use_krow) {
                code = launch_bwd_fused_krow<64>(ctx, h_q, h_kv, t_q, t_k, scale, is_causal, gqa_atomic_kv, h_dim, bwd_grid, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            } else {
                constexpr size_t smem = bwd_fused_d64_4w_smem_bytes();
                if (gqa_atomic_kv) {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d64_4w_kernel<true, true><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d64_4w_kernel<false, true><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                } else {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d64_4w_kernel<true, false><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d64_4w_kernel<false, false><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                }
                code = rt(cudaGetLastError());
            }
            break;
        }
        case 96:
            code = launch_bwd_fused<96>(ctx, h_q, h_kv, t_q, t_k, scale, is_causal, gqa_atomic_kv, h_dim, bwd_grid, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            break;
        case 128:
            if (use_krow) {
                code = launch_bwd_fused_krow<128>(ctx, h_q, h_kv, t_q, t_k, scale, is_causal, gqa_atomic_kv, h_dim, bwd_grid, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            } else {
                code = launch_bwd_fused<128>(ctx, h_q, h_kv, t_q, t_k, scale, is_causal, gqa_atomic_kv, h_dim, bwd_grid, qp, sq, kp, sk, vp, sv, dop, sdo, lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv);
            }
            break;
        case 256: {
            if (use_krow) {
                constexpr size_t smem = bwd_fused_d256_krow_smem_bytes();
                if (gqa_atomic_kv) {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d256_krow_kernel<true, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d256_krow_kernel<false, true><<<bwd_grid, 256, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                } else {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d256_krow_kernel<true, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d256_krow_kernel<false, false><<<bwd_grid, 256, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                }
            } else {
                constexpr size_t smem = bwd_fused_d256_smem_bytes();
                if (gqa_atomic_kv) {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d256_kernel<true, true><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d256_kernel<false, true><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                } else {
                    if (is_causal) {
                        sdpa_f16_tc_bwd_fused_d256_kernel<true, false><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    } else {
                        sdpa_f16_tc_bwd_fused_d256_kernel<false, false><<<bwd_grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, scale, qp, sq, kp, sk, vp, sv, dop, sdo,
                            lse_f32, d_row_f32, dq_accum_f32, dkp, sdk, dvp, sdv, accumulate_dk, accumulate_dv, h_dim);
                    }
                }
            }
            code = rt(cudaGetLastError());
            break;
        }
        default: return rt(cudaErrorInvalidValue);
    }
    if (code) return code;

    return launch_dq_f32_to_f16_impl(ctx, batch, h_q, t_q, d, dq_accum_f32, dqp, sdq, accumulate_dq);
}
