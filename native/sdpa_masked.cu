#include "sdpa_masked.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr float LOG2E_F = 1.44269504088896340736f;
constexpr float LN2_F = 0.69314718055994530942f;

enum MaskMode : int {
    MODE_RANGE = 0,
    MODE_BOOL = 1,
    MODE_BIAS = 2,
};

__host__ __device__ __forceinline__ int imin32(int a, int b) { return a < b ? a : b; }
__host__ __device__ __forceinline__ int imax32(int a, int b) { return a > b ? a : b; }
__host__ __device__ __forceinline__ uint64_t umin64(uint64_t a, uint64_t b) { return a < b ? a : b; }

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template<typename T>
struct Elem;

template<>
struct Elem<float> {
    static constexpr bool IS_BF16 = false;
    static constexpr bool IS_F16 = false;
    static constexpr int DTYPE_CODE = 0;
    static __device__ __forceinline__ float to_f32(float v) { return v; }
    static __device__ __forceinline__ float from_f32(float v) { return v; }
    static __device__ __forceinline__ float zero() { return 0.0f; }
};

template<>
struct Elem<__nv_bfloat16> {
    static constexpr bool IS_BF16 = true;
    static constexpr bool IS_F16 = false;
    static constexpr int DTYPE_CODE = 1;
    static __device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __device__ __forceinline__ __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    static __device__ __forceinline__ __nv_bfloat16 zero() {
        uint16_t z = 0u;
        return *reinterpret_cast<const __nv_bfloat16 *>(&z);
    }
    static __device__ __forceinline__ uint32_t pack_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&p);
#else
        __nv_bfloat16 arr[2] = {__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
        return *reinterpret_cast<const uint32_t *>(arr);
#endif
    }
    static __device__ __forceinline__ float2 unpack_u32(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u));
#else
        const __nv_bfloat16 *arr = reinterpret_cast<const __nv_bfloat16 *>(&u);
        return make_float2(__bfloat162float(arr[0]), __bfloat162float(arr[1]));
#endif
    }
    static __device__ __forceinline__ void mma_m16n8k16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
        (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
        d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
    }
};

template<>
struct Elem<__half> {
    static constexpr bool IS_BF16 = false;
    static constexpr bool IS_F16 = true;
    static constexpr int DTYPE_CODE = 2;
    static __device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
    static __device__ __forceinline__ __half from_f32(float v) { return __float2half_rn(v); }
    static __device__ __forceinline__ __half zero() {
        uint16_t z = 0u;
        return *reinterpret_cast<const __half *>(&z);
    }
    static __device__ __forceinline__ uint32_t pack_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        __half2 p = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&p);
#else
        __half arr[2] = {__float2half_rn(a), __float2half_rn(b)};
        return *reinterpret_cast<const uint32_t *>(arr);
#endif
    }
    static __device__ __forceinline__ float2 unpack_u32(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        return __half22float2(*reinterpret_cast<const __half2 *>(&u));
#else
        const __half *arr = reinterpret_cast<const __half *>(&u);
        return make_float2(__half2float(arr[0]), __half2float(arr[1]));
#endif
    }
    static __device__ __forceinline__ void mma_m16n8k16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
#else
        (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
        d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
    }
};

template<int D>
struct SmemTraits {
    static constexpr int D8_SMEM = (D <= 32) ? 4 : ((D <= 64) ? 8 : ((D <= 128) ? 16 : 32));
};

template<int D8_SMEM>
__device__ __forceinline__ uint4 *smem_ptr(uint4 *base, int row, int c8) {
    int swz = (D8_SMEM == 4) ? ((row >> 1) & 3) : (row & 7);
    return base + row * D8_SMEM + (c8 ^ swz);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = r2 = r3 = 0u;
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

__device__ __forceinline__ void cp_async_16(void *smem_dst, const void *gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
#else
    (void)smem_dst; (void)gmem_src; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template<typename T, int ROWS, int D, int THREADS, bool CHECK_BOUNDS = true>
__device__ __forceinline__ void load_tile_half(
    uint4 *smem,
    const T *gmem_head_base,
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#else
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL; idx += THREADS) {
        int r = idx / D8;
        int c8 = idx - r * D8;
        int gr = row_start + r;
        uint4 v = (!CHECK_BOUNDS || gr < max_rows)
            ? *reinterpret_cast<const uint4 *>(
                  gmem_head_base + static_cast<int64_t>(gr) * stride_t + (c8 << 3))
            : zero4;
        *smem_ptr<D8_SMEM>(smem, r, c8) = v;
    }
#endif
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

__device__ __forceinline__ float oct_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float oct_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float hex_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float hex_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ============================================================================
// Exact Mask, Sequence-Packing (`cu_seqlens`), and StepControlBlock Device Math
// ============================================================================

__device__ __forceinline__ int read_cu_valid_dev(const void *ptr, int is_i64, int idx, int total_t) {
    if (is_i64) {
        int64_t v = reinterpret_cast<const int64_t *>(ptr)[idx];
        return (v < 0 || v > total_t) ? -1 : static_cast<int>(v);
    }
    uint32_t v = reinterpret_cast<const uint32_t *>(ptr)[idx];
    return (v == 0xFFFFFFFFu || static_cast<int64_t>(v) > total_t) ? -1 : static_cast<int>(v);
}

__device__ __forceinline__ void parse_packed_dev(
    const FaSdpaMaskDesc &mask,
    int total_t,
    int &active_segs,
    int &active_tokens)
{
    int lim = mask.max_segments;
    if (mask.ctrl_opt && mask.ctrl_opt->num_segments > 0 && mask.ctrl_opt->num_segments < lim) {
        lim = mask.ctrl_opt->num_segments;
    }
    int segs = 0;
    int prev = 0;
    for (int s = 0; s < lim; ++s) {
        int end = read_cu_valid_dev(mask.mask_ptr, mask.cu_seqlens_i64, s + 1, total_t);
        if (end < 0 || end < prev) break;
        prev = end;
        segs = s + 1;
    }
    int toks = prev;
    if (mask.ctrl_opt && mask.ctrl_opt->active_tokens > 0 && mask.ctrl_opt->active_tokens < toks) {
        toks = mask.ctrl_opt->active_tokens;
    }
    active_segs = segs;
    active_tokens = toks;
}

__device__ __forceinline__ bool packed_segment_dev(
    const FaSdpaMaskDesc &mask,
    int active_segs,
    int active_tokens,
    int total_t,
    int pos,
    int &s0_out,
    int &s1_out)
{
    if (pos < 0 || pos >= active_tokens || active_segs <= 0) {
        s0_out = 0;
        s1_out = 0;
        return false;
    }
    int lo = 0, hi = active_segs;
    while (lo + 1 < hi) {
        int mid = lo + ((hi - lo) >> 1);
        int v = read_cu_valid_dev(mask.mask_ptr, mask.cu_seqlens_i64, mid, total_t);
        if (v < 0) v = active_tokens;
        if (v <= pos) lo = mid;
        else hi = mid;
    }
    int s0 = read_cu_valid_dev(mask.mask_ptr, mask.cu_seqlens_i64, lo, total_t);
    int s1 = read_cu_valid_dev(mask.mask_ptr, mask.cu_seqlens_i64, lo + 1, total_t);
    if (s0 < 0) s0 = active_tokens;
    if (s1 < 0 || s1 > active_tokens) s1 = active_tokens;
    if (pos < s0 || pos >= s1) {
        s0_out = 0;
        s1_out = 0;
        return false;
    }
    s0_out = s0;
    s1_out = s1;
    return true;
}

__device__ __forceinline__ int effective_t_q_dev(const FaSdpaMaskDesc &mask, int t_q, int active_tokens) {
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        return active_tokens;
    }
    if (mask.ctrl_opt && mask.ctrl_opt->active_tokens > 0 && mask.ctrl_opt->active_tokens < t_q) {
        return mask.ctrl_opt->active_tokens;
    }
    return t_q;
}

__device__ __forceinline__ int effective_t_k_dev(const FaSdpaMaskDesc &mask, int t_k, int active_tokens) {
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        return active_tokens;
    }
    if (mask.ctrl_opt && mask.ctrl_opt->kv_len > 0 && mask.ctrl_opt->kv_len < t_k) {
        return mask.ctrl_opt->kv_len;
    }
    return t_k;
}

__device__ __forceinline__ bool batch_is_active_dev(const FaSdpaMaskDesc &mask, uint64_t b) {
    if (mask.ctrl_opt && mask.ctrl_opt->active_batch > 0) {
        return b < static_cast<uint64_t>(mask.ctrl_opt->active_batch);
    }
    return true;
}

// Exact per-row valid key interval [k_lo, k_hi) for query index `r` (monotonic in `r` across active rows).
__device__ __forceinline__ void row_key_bounds_dev(
    const FaSdpaMaskDesc &mask,
    int t_q,
    int eff_t_k,
    int active_segs,
    int active_tokens,
    int r,
    int &k_lo,
    int &k_hi)
{
    if (r < 0 || r >= t_q) {
        k_lo = 0;
        k_hi = 0;
        return;
    }
    switch (mask.kind) {
        case FA_SDPA_MASK_NONE:
        case FA_SDPA_MASK_BOOL:
        case FA_SDPA_MASK_ADDITIVE_BIAS:
            k_lo = 0;
            k_hi = eff_t_k;
            break;
        case FA_SDPA_MASK_CAUSAL:
            k_lo = 0;
            k_hi = imin32(r + 1, eff_t_k);
            break;
        case FA_SDPA_MASK_SLIDING_WINDOW: {
            int lo = imax32(0, r - mask.window_left);
            if (lo > eff_t_k) lo = eff_t_k;
            int hi = (mask.window_right >= 0) ? imin32(r + mask.window_right + 1, eff_t_k) : eff_t_k;
            k_lo = lo;
            k_hi = imax32(lo, hi);
            break;
        }
        case FA_SDPA_MASK_STREAMING_CHUNK: {
            int cs = mask.chunk_size;
            int c = r / cs;
            int c_lo = imax32(0, c - mask.left_chunks);
            int lo = imin32(c_lo * cs, eff_t_k);
            int hi = mask.is_causal ? imin32(r + 1, eff_t_k) : imin32((c + 1) * cs, eff_t_k);
            k_lo = lo;
            k_hi = imax32(lo, hi);
            break;
        }
        case FA_SDPA_MASK_PACKED_CU_SEQLENS: {
            int s0 = 0, s1 = 0;
            if (!packed_segment_dev(mask, active_segs, active_tokens, t_q, r, s0, s1)) {
                k_lo = 0;
                k_hi = 0;
                return;
            }
            int lo = (mask.window_left >= 0) ? imax32(s0, r - mask.window_left) : s0;
            int hi = mask.is_causal ? imin32(s1, r + 1) : s1;
            k_lo = lo;
            k_hi = imax32(lo, hi);
            break;
        }
        default:
            k_lo = 0;
            k_hi = eff_t_k;
            break;
    }
}

// Exact dual per-key valid query interval [q_lo, q_hi) for key index `c` (monotonic in `c` across active keys).
__device__ __forceinline__ void col_query_bounds_dev(
    const FaSdpaMaskDesc &mask,
    int eff_t_q,
    int eff_t_k,
    int active_segs,
    int active_tokens,
    int c,
    int &q_lo,
    int &q_hi)
{
    if (c < 0 || c >= eff_t_k) {
        q_lo = 0;
        q_hi = 0;
        return;
    }
    switch (mask.kind) {
        case FA_SDPA_MASK_NONE:
        case FA_SDPA_MASK_BOOL:
        case FA_SDPA_MASK_ADDITIVE_BIAS:
            q_lo = 0;
            q_hi = eff_t_q;
            break;
        case FA_SDPA_MASK_CAUSAL:
            q_lo = imin32(c, eff_t_q);
            q_hi = eff_t_q;
            break;
        case FA_SDPA_MASK_SLIDING_WINDOW: {
            int lo = (mask.window_right >= 0) ? imin32(imax32(0, c - mask.window_right), eff_t_q) : 0;
            int hi = imin32(c + mask.window_left + 1, eff_t_q);
            q_lo = lo;
            q_hi = imax32(lo, hi);
            break;
        }
        case FA_SDPA_MASK_STREAMING_CHUNK: {
            int cs = mask.chunk_size;
            int ck = c / cs;
            int lo = mask.is_causal ? imin32(c, eff_t_q) : imin32(ck * cs, eff_t_q);
            int hi = imin32((ck + mask.left_chunks + 1) * cs, eff_t_q);
            q_lo = lo;
            q_hi = imax32(lo, hi);
            break;
        }
        case FA_SDPA_MASK_PACKED_CU_SEQLENS: {
            int s0 = 0, s1 = 0;
            if (!packed_segment_dev(mask, active_segs, active_tokens, eff_t_q, c, s0, s1)) {
                q_lo = 0;
                q_hi = 0;
                return;
            }
            int lo = mask.is_causal ? c : s0;
            int hi = (mask.window_left >= 0) ? imin32(s1, c + mask.window_left + 1) : s1;
            q_lo = lo;
            q_hi = imax32(lo, hi);
            break;
        }
        default:
            q_lo = 0;
            q_hi = eff_t_q;
            break;
    }
}

__device__ __forceinline__ uint64_t mask_plane_offset(
    const FaSdpaMaskDesc &mask, uint64_t b, uint64_t hq, uint64_t t_q, uint64_t t_k)
{
    uint64_t bm = (mask.mask_batch == 1) ? 0ULL : b;
    uint64_t hm = (mask.mask_heads == 1) ? 0ULL : hq;
    return (bm * static_cast<uint64_t>(mask.mask_heads) + hm) * t_q * t_k;
}

__device__ __forceinline__ float load_bias_at(const FaSdpaMaskDesc &mask, uint64_t idx) {
    if (mask.bias_dtype == 0) {
        return reinterpret_cast<const float *>(mask.mask_ptr)[idx];
    }
    if (mask.bias_dtype == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(mask.mask_ptr)[idx]);
    }
    return __half2float(reinterpret_cast<const __half *>(mask.mask_ptr)[idx]);
}

__device__ __forceinline__ bool swar_any_zero_u32(uint32_t w) {
    return ((w - 0x01010101u) & ~w & 0x80808080u) != 0u;
}

__device__ __forceinline__ uint16_t pack_u4_to_mask16(uint4 v) {
    auto b4 = [](uint32_t w) __attribute__((always_inline)) -> uint32_t {
        return (((w & 0x000000ffu) != 0u) ? 1u : 0u)
             | (((w & 0x0000ff00u) != 0u) ? 2u : 0u)
             | (((w & 0x00ff0000u) != 0u) ? 4u : 0u)
             | (((w & 0xff000000u) != 0u) ? 8u : 0u);
    };
    return static_cast<uint16_t>(
        b4(v.x) | (b4(v.y) << 4) | (b4(v.z) << 8) | (b4(v.w) << 12));
}

// ============================================================================
// Tensor Core Half (`BF16` / `FP16`) Masked FlashAttention-2 FORWARD
// BR=64, BC=64, 4 warps = 128 threads, D in {32, 64, 80, 96, 128}
// ============================================================================
template<typename T, int D, int MODE, bool WRITE_LSE>
__global__ void __launch_bounds__(128, (D <= 64 ? 2 : 1)) sdpa_masked_tc_fwd_64x64_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    T *__restrict__ O, FaMaskedSdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh,
    int grid_b_inner,
    uint8_t *__restrict__ bool_tile_state_out_opt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (Elem<T>::IS_BF16 && __CUDA_ARCH__ < 800) {
        return;
    }
    constexpr int BR = 64;
    constexpr int BC = 64;
    constexpr int THREADS = 128;
    constexpr int D8 = D >> 3;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;
    constexpr int TILE_U4 = BC * D8_SMEM;
#if __CUDA_ARCH__ >= 800
    constexpr bool DOUBLE_BUF = (MODE != MODE_BOOL);
#else
    constexpr bool DOUBLE_BUF = false;
#endif

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K0 = dyn_smem;
    uint4 *s_K1 = DOUBLE_BUF ? (s_K0 + TILE_U4) : s_K0;
    uint4 *s_V0 = DOUBLE_BUF ? (s_K1 + TILE_U4) : (s_K0 + TILE_U4);
    uint4 *s_V1 = DOUBLE_BUF ? (s_V0 + TILE_U4) : s_V0;
    uint64_t *s_bool_bits = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint64_t *>(s_V0 + TILE_U4)
        : nullptr;

    uint64_t b, hq, bh;
    if (grid_b_inner) {
        b = static_cast<uint64_t>(blockIdx.x);
        hq = static_cast<uint64_t>(blockIdx.z);
        bh = b * h_q + hq;
    } else {
        bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
           + static_cast<uint64_t>(blockIdx.x);
        if (bh >= total_bh) return;
        b = bh / h_q;
        hq = bh - b * h_q;
    }
    int q_block = static_cast<int>(blockIdx.y) * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t hkv = hq / (h_q / h_kv);

    const T *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const T *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const T *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    T *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);
    const uint64_t q_tiles_total = (t_q + 63ULL) / 64ULL;
    const uint64_t k_tiles_total = (t_k + 63ULL) / 64ULL;
    uint8_t *ts_row_out = nullptr;
    if constexpr (MODE == MODE_BOOL) {
        if (bool_tile_state_out_opt != nullptr
            && (mask.mask_batch > 1 || b == 0ULL)
            && (mask.mask_heads > 1 || hq == 0ULL))
        {
            uint64_t bm = (mask.mask_batch == 1) ? 0ULL : b;
            uint64_t hm = (mask.mask_heads == 1) ? 0ULL : hq;
            uint64_t plane = bm * static_cast<uint64_t>(mask.mask_heads) + hm;
            ts_row_out = bool_tile_state_out_opt
                + (plane * q_tiles_total + static_cast<uint64_t>(blockIdx.y)) * k_tiles_total;
        }
    }

    auto emit_zero_block = [&]() {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        constexpr int TOTAL_O_U4 = BR * D8;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_O_U4; idx += THREADS) {
            int r = idx / D8;
            int c8 = idx - r * D8;
            int gr = q_block + r;
            if (gr < static_cast<int>(t_q)) {
                reinterpret_cast<uint4 *>(O_head + static_cast<int64_t>(gr) * so.st)[c8] = z4;
            }
        }
        if constexpr (WRITE_LSE) {
            if (threadIdx.x < BR) {
                int gr = q_block + threadIdx.x;
                if (gr < static_cast<int>(t_q)) {
                    LSE[bh * t_q + static_cast<uint64_t>(gr)] = -INFINITY;
                }
            }
        }
        if constexpr (MODE == MODE_BOOL) {
            if (ts_row_out != nullptr) {
                for (uint64_t kt = threadIdx.x; kt < k_tiles_total; kt += THREADS) {
                    ts_row_out[kt] = 0u;
                }
            }
        }
    };

    if (!batch_is_active_dev(mask, b) || q_block >= eff_t_q || eff_t_k <= 0) {
        emit_zero_block();
        return;
    }

    int q_last_active = imin32(q_block + BR, eff_t_q) - 1;
    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0;
    int int_k_hi = eff_t_k;

    if constexpr (MODE == MODE_RANGE) {
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last_active, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            emit_zero_block();
            return;
        }
        tile_start = blk_k_lo / BC;
        tile_end = (blk_k_hi + BC - 1) / BC;
        int_k_lo = last_k_lo;
        int_k_hi = first_k_hi;
    }

    int num_tiles = tile_end - tile_start;
    if (num_tiles <= 0) {
        emit_zero_block();
        return;
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = q_block + warp * 16 + g;
    int r1 = r0 + 8;

    int k_lo0 = 0, k_hi0 = eff_t_k, k_lo1 = 0, k_hi1 = eff_t_k;
    if constexpr (MODE == MODE_RANGE) {
        if (r0 < eff_t_q) {
            row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                               r0, k_lo0, k_hi0);
        } else {
            k_lo0 = 0; k_hi0 = 0;
        }
        if (r1 < eff_t_q) {
            row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                               r1, k_lo1, k_hi1);
        } else {
            k_lo1 = 0; k_hi1 = 0;
        }
    }

    // Load Q[64, D] into s_V0 -> registers q_reg[KT][4]
    if (q_block + BR <= static_cast<int>(t_q)) {
        load_tile_half<T, BR, D, THREADS, false>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
    } else {
        load_tile_half<T, BR, D, THREADS, true>(s_V0, Q_head, sq.st, q_block, static_cast<int>(t_q));
    }
    cp_async_commit();
    if constexpr (DOUBLE_BUF) {
        int k_first = tile_start * BC;
        if (k_first + BC <= eff_t_k) {
            load_tile_half<T, BC, D, THREADS, false>(s_K0, K_head, sk.st, k_first, eff_t_k);
        } else {
            load_tile_half<T, BC, D, THREADS, true>(s_K0, K_head, sk.st, k_first, eff_t_k);
        }
        cp_async_commit();
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    uint32_t q_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        load_frag_A<D8_SMEM>(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                             s_V0, warp * 16, kt * 16, lane);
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
    const uint64_t mask_base = (MODE != MODE_RANGE)
        ? mask_plane_offset(mask, b, hq, t_q, t_k)
        : 0ULL;
    const bool bias_same_vec_ok = (MODE == MODE_BIAS)
        && (mask.bias_dtype == Elem<T>::DTYPE_CODE)
        && ((t_k & 1ULL) == 0ULL)
        && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(T)) & 3ULL) == 0ULL)
        && (q_block + BR <= eff_t_q);
    const T *bias_same_r0 = bias_same_vec_ok
        ? (reinterpret_cast<const T *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(r0) * t_k)
        : nullptr;
    const T *bias_same_r1 = bias_same_vec_ok
        ? (reinterpret_cast<const T *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(r1) * t_k)
        : nullptr;
    const bool bias_f32_vec_ok = (MODE == MODE_BIAS)
        && (mask.bias_dtype == 0)
        && ((t_k & 1ULL) == 0ULL)
        && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(float)) & 7ULL) == 0ULL)
        && (q_block + BR <= eff_t_q);
    const float *bias_f32_r0 = bias_f32_vec_ok
        ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(r0) * t_k)
        : nullptr;
    const float *bias_f32_r1 = bias_f32_vec_ok
        ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(r1) * t_k)
        : nullptr;
    const uint8_t *bm_ptr = (MODE == MODE_BOOL)
        ? (reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base)
        : nullptr;
    const bool bool_vec_aligned = (MODE == MODE_BOOL)
        && ((t_k & 15ULL) == 0ULL)
        && ((reinterpret_cast<uintptr_t>(bm_ptr) & 15ULL) == 0ULL)
        && (q_block + BR <= eff_t_q);

    for (int iter = 0; iter < num_tiles; ++iter) {
        int k_start = (tile_start + iter) * BC;
        uint4 *s_K_cur = (DOUBLE_BUF && (iter & 1)) ? s_K1 : s_K0;
        uint4 *s_K_nxt = (DOUBLE_BUF && (iter & 1)) ? s_K0 : s_K1;
        uint4 *s_V_cur = (DOUBLE_BUF && (iter & 1)) ? s_V1 : s_V0;

        bool bool_all_true = false;
        if constexpr (MODE == MODE_BOOL) {
            if (bool_vec_aligned && k_start + BC <= eff_t_k) {
                int lr0 = threadIdx.x >> 2;
                int chunk = threadIdx.x & 3;
                int lc = chunk << 4;
                int lr1 = lr0 + 32;
                uint4 v0 = __ldcs(reinterpret_cast<const uint4 *>(
                    bm_ptr + static_cast<uint64_t>(q_block + lr0) * t_k + static_cast<uint64_t>(k_start + lc)));
                uint4 v1 = __ldcs(reinterpret_cast<const uint4 *>(
                    bm_ptr + static_cast<uint64_t>(q_block + lr1) * t_k + static_cast<uint64_t>(k_start + lc)));
                uint32_t any_nz = (v0.x | v0.y | v0.z | v0.w) | (v1.x | v1.y | v1.z | v1.w);
                if (!__syncthreads_or(any_nz != 0u)) {
                    if (ts_row_out != nullptr && threadIdx.x == 0) {
                        ts_row_out[tile_start + iter] = 0u;
                    }
                    continue;
                }
                int any_z = swar_any_zero_u32(v0.x) | swar_any_zero_u32(v0.y)
                          | swar_any_zero_u32(v0.z) | swar_any_zero_u32(v0.w)
                          | swar_any_zero_u32(v1.x) | swar_any_zero_u32(v1.y)
                          | swar_any_zero_u32(v1.z) | swar_any_zero_u32(v1.w);
                bool_all_true = !__syncthreads_or(any_z);
                if (ts_row_out != nullptr && threadIdx.x == 0) {
                    ts_row_out[tile_start + iter] = bool_all_true ? 2u : 1u;
                }
                if (!bool_all_true) {
                    uint16_t *sb16 = reinterpret_cast<uint16_t *>(s_bool_bits);
                    sb16[(lr0 << 2) + chunk] = pack_u4_to_mask16(v0);
                    sb16[(lr1 << 2) + chunk] = pack_u4_to_mask16(v1);
                }
            } else {
                int lr = threadIdx.x >> 1;
                int half = threadIdx.x & 1;
                int gr = q_block + lr;
                uint32_t m32 = 0u;
                int local_any_false = 0;
                if (gr < eff_t_q) {
                    const uint8_t *row_p = bm_ptr + static_cast<uint64_t>(gr) * t_k;
                    int c_base = k_start + (half << 5);
                    #pragma unroll 8
                    for (int i = 0; i < 32; ++i) {
                        int gc = c_base + i;
                        if (gc < eff_t_k && row_p[gc] != 0) {
                            m32 |= (1u << i);
                        } else {
                            local_any_false = 1;
                        }
                    }
                } else {
                    local_any_false = 1;
                }
                reinterpret_cast<uint32_t *>(s_bool_bits)[(lr << 1) + half] = m32;
                if (!__syncthreads_or(m32 != 0u)) {
                    if (ts_row_out != nullptr && threadIdx.x == 0) {
                        ts_row_out[tile_start + iter] = 0u;
                    }
                    continue;
                }
                int block_any_false = __syncthreads_or(local_any_false);
                bool_all_true = (block_any_false == 0) && (q_block + BR <= eff_t_q) && (k_start + BC <= eff_t_k);
                if (ts_row_out != nullptr && threadIdx.x == 0) {
                    ts_row_out[tile_start + iter] = bool_all_true ? 2u : 1u;
                }
            }
        }

        if constexpr (DOUBLE_BUF) {
            if (k_start + BC <= eff_t_k) {
                load_tile_half<T, BC, D, THREADS, false>(s_V_cur, V_head, sv.st, k_start, eff_t_k);
            } else {
                load_tile_half<T, BC, D, THREADS, true>(s_V_cur, V_head, sv.st, k_start, eff_t_k);
            }
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();
        } else {
            if (k_start + BC <= eff_t_k) {
                load_tile_half<T, BC, D, THREADS, false>(s_K_cur, K_head, sk.st, k_start, eff_t_k);
                cp_async_commit();
                load_tile_half<T, BC, D, THREADS, false>(s_V_cur, V_head, sv.st, k_start, eff_t_k);
                cp_async_commit();
            } else {
                load_tile_half<T, BC, D, THREADS, true>(s_K_cur, K_head, sk.st, k_start, eff_t_k);
                cp_async_commit();
                load_tile_half<T, BC, D, THREADS, true>(s_V_cur, V_head, sv.st, k_start, eff_t_k);
                cp_async_commit();
            }
            cp_async_wait<1>();
            __syncthreads();
        }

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
                load_frag_B_nt<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K_cur, nb * 16, kt * 16, lane);
                int n0 = nb * 2, n1 = n0 + 1;
                Elem<T>::mma_m16n8k16(S[n0][0], S[n0][1], S[n0][2], S[n0][3], a0, a1, a2, a3, b0_0, b1_0, S[n0][0], S[n0][1], S[n0][2], S[n0][3]);
                Elem<T>::mma_m16n8k16(S[n1][0], S[n1][1], S[n1][2], S[n1][3], a0, a1, a2, a3, b0_1, b1_1, S[n1][0], S[n1][1], S[n1][2], S[n1][3]);
            }
        }

        bool is_interior = false;
        if constexpr (MODE == MODE_RANGE) {
            is_interior = (q_block + BR <= eff_t_q)
                       && (k_start >= int_k_lo)
                       && (k_start + BC <= int_k_hi)
                       && (k_start + BC <= eff_t_k);
        } else if constexpr (MODE == MODE_BOOL) {
            is_interior = bool_all_true;
        }

        float row_m0 = -INFINITY, row_m1 = -INFINITY;
        if (is_interior) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                row_m0 = fmaxf(row_m0, fmaxf(S[nt][0], S[nt][1]));
                row_m1 = fmaxf(row_m1, fmaxf(S[nt][2], S[nt][3]));
            }
            row_m0 = quad_max(row_m0) * scale_log2;
            row_m1 = quad_max(row_m1) * scale_log2;
        } else if constexpr (MODE == MODE_RANGE) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = k_start + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                float s0 = (c0 >= k_lo0 && c0 < k_hi0) ? (S[nt][0] * scale_log2) : -INFINITY;
                float s1 = (c1 >= k_lo0 && c1 < k_hi0) ? (S[nt][1] * scale_log2) : -INFINITY;
                float s2 = (c0 >= k_lo1 && c0 < k_hi1) ? (S[nt][2] * scale_log2) : -INFINITY;
                float s3 = (c1 >= k_lo1 && c1 < k_hi1) ? (S[nt][3] * scale_log2) : -INFINITY;
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
            }
            row_m0 = quad_max(row_m0);
            row_m1 = quad_max(row_m1);
        } else if constexpr (MODE == MODE_BOOL) {
            int lr0 = warp * 16 + g;
            int lr1 = lr0 + 8;
            uint64_t bm0 = s_bool_bits[lr0];
            uint64_t bm1 = s_bool_bits[lr1];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int lc0 = nt * 8 + 2 * t;
                int lc1 = lc0 + 1;
                float s0 = ((bm0 >> lc0) & 1ULL) ? (S[nt][0] * scale_log2) : -INFINITY;
                float s1 = ((bm0 >> lc1) & 1ULL) ? (S[nt][1] * scale_log2) : -INFINITY;
                float s2 = ((bm1 >> lc0) & 1ULL) ? (S[nt][2] * scale_log2) : -INFINITY;
                float s3 = ((bm1 >> lc1) & 1ULL) ? (S[nt][3] * scale_log2) : -INFINITY;
                S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
            }
            row_m0 = quad_max(row_m0);
            row_m1 = quad_max(row_m1);
        } else { // MODE_BIAS
            if (bias_same_vec_ok && k_start + BC <= eff_t_k) {
                const uint32_t *br0 = reinterpret_cast<const uint32_t *>(bias_same_r0 + k_start);
                const uint32_t *br1 = reinterpret_cast<const uint32_t *>(bias_same_r1 + k_start);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c2 = nt * 4 + t;
                    float2 b0 = Elem<T>::unpack_u32(br0[c2]);
                    float2 b1 = Elem<T>::unpack_u32(br1[c2]);
                    float s0 = (b0.x == -INFINITY) ? -INFINITY : fmaf(S[nt][0], scale_log2, b0.x * LOG2E_F);
                    float s1 = (b0.y == -INFINITY) ? -INFINITY : fmaf(S[nt][1], scale_log2, b0.y * LOG2E_F);
                    float s2 = (b1.x == -INFINITY) ? -INFINITY : fmaf(S[nt][2], scale_log2, b1.x * LOG2E_F);
                    float s3 = (b1.y == -INFINITY) ? -INFINITY : fmaf(S[nt][3], scale_log2, b1.y * LOG2E_F);
                    S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                    row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                    row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
                }
            } else if (bias_f32_vec_ok && k_start + BC <= eff_t_k) {
                const float2 *br0 = reinterpret_cast<const float2 *>(bias_f32_r0 + k_start);
                const float2 *br1 = reinterpret_cast<const float2 *>(bias_f32_r1 + k_start);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c2 = nt * 4 + t;
                    float2 b0 = br0[c2];
                    float2 b1 = br1[c2];
                    float s0 = (b0.x == -INFINITY) ? -INFINITY : fmaf(S[nt][0], scale_log2, b0.x * LOG2E_F);
                    float s1 = (b0.y == -INFINITY) ? -INFINITY : fmaf(S[nt][1], scale_log2, b0.y * LOG2E_F);
                    float s2 = (b1.x == -INFINITY) ? -INFINITY : fmaf(S[nt][2], scale_log2, b1.x * LOG2E_F);
                    float s3 = (b1.y == -INFINITY) ? -INFINITY : fmaf(S[nt][3], scale_log2, b1.y * LOG2E_F);
                    S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                    row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                    row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c0 = k_start + nt * 8 + 2 * t;
                    int c1 = c0 + 1;
                    float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
                    if (r0 < eff_t_q) {
                        uint64_t rbase0 = mask_base + static_cast<uint64_t>(r0) * t_k;
                        if (c0 < eff_t_k) {
                            float bv = load_bias_at(mask, rbase0 + static_cast<uint64_t>(c0));
                            s0 = (bv == -INFINITY) ? -INFINITY : fmaf(S[nt][0], scale_log2, bv * LOG2E_F);
                        }
                        if (c1 < eff_t_k) {
                            float bv = load_bias_at(mask, rbase0 + static_cast<uint64_t>(c1));
                            s1 = (bv == -INFINITY) ? -INFINITY : fmaf(S[nt][1], scale_log2, bv * LOG2E_F);
                        }
                    }
                    if (r1 < eff_t_q) {
                        uint64_t rbase1 = mask_base + static_cast<uint64_t>(r1) * t_k;
                        if (c0 < eff_t_k) {
                            float bv = load_bias_at(mask, rbase1 + static_cast<uint64_t>(c0));
                            s2 = (bv == -INFINITY) ? -INFINITY : fmaf(S[nt][2], scale_log2, bv * LOG2E_F);
                        }
                        if (c1 < eff_t_k) {
                            float bv = load_bias_at(mask, rbase1 + static_cast<uint64_t>(c1));
                            s3 = (bv == -INFINITY) ? -INFINITY : fmaf(S[nt][3], scale_log2, bv * LOG2E_F);
                        }
                    }
                    S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
                    row_m0 = fmaxf(row_m0, fmaxf(s0, s1));
                    row_m1 = fmaxf(row_m1, fmaxf(s2, s3));
                }
            }
            row_m0 = quad_max(row_m0);
            row_m1 = quad_max(row_m1);
        }

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        bool fin0 = isfinite(m0_new);
        bool fin1 = isfinite(m1_new);
        float m0_sub = fin0 ? -m0_new : 0.0f;
        float m1_sub = fin1 ? -m1_new : 0.0f;

        if (iter > 0) {
            float alpha0 = (isfinite(m0) && fin0) ? fast_exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (isfinite(m1) && fin1) ? fast_exp2f(m1 - m1_new) : 0.0f;
            l0 *= alpha0;
            l1 *= alpha1;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                O_acc[dt][0] *= alpha0;
                O_acc[dt][1] *= alpha0;
                O_acc[dt][2] *= alpha1;
                O_acc[dt][3] *= alpha1;
            }
        }

        uint32_t P_frag[4][4];
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        if (is_interior) {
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
                P_frag[kb][0] = Elem<T>::pack_u32(p00, p01);
                P_frag[kb][1] = Elem<T>::pack_u32(p02, p03);
                P_frag[kb][2] = Elem<T>::pack_u32(p10, p11);
                P_frag[kb][3] = Elem<T>::pack_u32(p12, p13);
            }
        } else {
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int n0 = kb * 2, n1 = n0 + 1;
                float p00 = (fin0 && S[n0][0] != -INFINITY) ? fast_exp2f(S[n0][0] + m0_sub) : 0.0f;
                float p01 = (fin0 && S[n0][1] != -INFINITY) ? fast_exp2f(S[n0][1] + m0_sub) : 0.0f;
                float p02 = (fin1 && S[n0][2] != -INFINITY) ? fast_exp2f(S[n0][2] + m1_sub) : 0.0f;
                float p03 = (fin1 && S[n0][3] != -INFINITY) ? fast_exp2f(S[n0][3] + m1_sub) : 0.0f;
                float p10 = (fin0 && S[n1][0] != -INFINITY) ? fast_exp2f(S[n1][0] + m0_sub) : 0.0f;
                float p11 = (fin0 && S[n1][1] != -INFINITY) ? fast_exp2f(S[n1][1] + m0_sub) : 0.0f;
                float p12 = (fin1 && S[n1][2] != -INFINITY) ? fast_exp2f(S[n1][2] + m1_sub) : 0.0f;
                float p13 = (fin1 && S[n1][3] != -INFINITY) ? fast_exp2f(S[n1][3] + m1_sub) : 0.0f;
                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);
                P_frag[kb][0] = Elem<T>::pack_u32(p00, p01);
                P_frag[kb][1] = Elem<T>::pack_u32(p02, p03);
                P_frag[kb][2] = Elem<T>::pack_u32(p10, p11);
                P_frag[kb][3] = Elem<T>::pack_u32(p12, p13);
            }
        }
        l0 += quad_sum(p_sum0);
        l1 += quad_sum(p_sum1);
        m0 = m0_new;
        m1 = m1_new;

        if constexpr (DOUBLE_BUF) {
            if (iter + 1 < num_tiles) {
                int k_nxt = k_start + BC;
                if (k_nxt + BC <= eff_t_k) {
                    load_tile_half<T, BC, D, THREADS, false>(s_K_nxt, K_head, sk.st, k_nxt, eff_t_k);
                } else {
                    load_tile_half<T, BC, D, THREADS, true>(s_K_nxt, K_head, sk.st, k_nxt, eff_t_k);
                }
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            cp_async_wait<0>();
            __syncthreads();
        }

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0 = P_frag[kb][0], a1 = P_frag[kb][1], a2 = P_frag[kb][2], a3 = P_frag[kb][3];
            #pragma unroll
            for (int db = 0; db < DT / 2; ++db) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_V_cur, kb * 16, db * 16, lane);
                int d0 = db * 2, d1 = d0 + 1;
                Elem<T>::mma_m16n8k16(O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, O_acc[d0][0], O_acc[d0][1], O_acc[d0][2], O_acc[d0][3]);
                Elem<T>::mma_m16n8k16(O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, O_acc[d1][0], O_acc[d1][1], O_acc[d1][2], O_acc[d1][3]);
            }
        }
        if constexpr (!DOUBLE_BUF) {
            __syncthreads();
        }
    }

    if constexpr (MODE == MODE_BOOL) {
        if (ts_row_out != nullptr) {
            for (uint64_t kt = static_cast<uint64_t>(tile_end) + threadIdx.x; kt < k_tiles_total; kt += THREADS) {
                ts_row_out[kt] = 0u;
            }
        }
    }

    // Coalesced 128-bit store via s_K0
    __syncthreads();
    uint4 *s_O = s_K0;
    float inv_l0 = (l0 > 0.0f && isfinite(m0)) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f && isfinite(m1)) ? (1.0f / l1) : 0.0f;
    int lr0 = warp * 16 + g;
    int lr1 = lr0 + 8;
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr0, dt))[t] =
            Elem<T>::pack_u32(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
        reinterpret_cast<uint32_t *>(smem_ptr<D8_SMEM>(s_O, lr1, dt))[t] =
            Elem<T>::pack_u32(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
    }
    if constexpr (WRITE_LSE) {
        if (t == 0) {
            if (r0 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r0)] =
                    (l0 > 0.0f && isfinite(m0)) ? ((m0 + log2f(l0)) * LN2_F) : -INFINITY;
            }
            if (r1 < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(r1)] =
                    (l1 > 0.0f && isfinite(m1)) ? ((m1 + log2f(l1)) * LN2_F) : -INFINITY;
            }
        }
    }
    __syncthreads();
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
    (void)h_q; (void)h_kv; (void)t_q; (void)t_k; (void)scale; (void)mask;
    (void)Q; (void)sq; (void)K; (void)sk; (void)V; (void)sv; (void)O; (void)so;
    (void)LSE; (void)total_bh; (void)grid_b_inner; (void)bool_tile_state_out_opt;
#endif
}

// ============================================================================
// Tensor Core Half (`BF16` / `FP16`) Fused 5-Matmul Backward
// 4-warp (`D in {32, 64}`) & 8-warp 2D-split (`D in {80, 96, 128}`)
// ============================================================================
template<typename T, int D, int MODE>
__global__ void __launch_bounds__(128, 2) sdpa_masked_tc_bwd_fused_4w_kernel(
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    T *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    T *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    float *__restrict__ dBias_f32_opt,
    int direct_dbias,
    int accumulate_dk, int accumulate_dv, int accumulate_dbias,
    uint64_t total_bkv,
    int grid_b_inner,
    const uint8_t *__restrict__ bool_tile_state_opt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (Elem<T>::IS_BF16 && __CUDA_ARCH__ < 800) {
        return;
    }
    constexpr int BC = 64, BR = 64, THREADS = 128;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT = D >> 3;
    constexpr int KT = D >> 4;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_P    = s_dO + BR * D8_SMEM;
    uint4 *s_dS   = s_P  + BR * 8;
    float *s_lse  = reinterpret_cast<float *>(s_dS + BR * 8);
    float *s_drow = s_lse + BR;
    uint64_t *s_bool_bits = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint64_t *>(s_drow + BR)
        : nullptr;

    uint64_t b, hkv;
    if (grid_b_inner) {
        b = static_cast<uint64_t>(blockIdx.x);
        hkv = static_cast<uint64_t>(blockIdx.z);
    } else {
        uint64_t bkv = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
        if (bkv >= total_bkv) return;
        b = bkv / h_kv;
        hkv = bkv - b * h_kv;
    }
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    int wg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dK_acc[DT][4];
    float dV_acc[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    int q_tile_start = 0;
    int q_tile_end = (eff_t_q + BR - 1) / BR;
    int int_q_lo = 0;
    int int_q_hi = eff_t_q;
    bool block_active = batch_is_active_dev(mask, b) && (k_block < eff_t_k) && (eff_t_q > 0);

    if (block_active && MODE == MODE_RANGE) {
        int k_last = imin32(k_block + BC, eff_t_k) - 1;
        int blk_q_lo = 0, first_q_hi = 0, last_q_lo = 0, blk_q_hi = 0;
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens,
                             k_block, blk_q_lo, first_q_hi);
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens,
                             k_last, last_q_lo, blk_q_hi);
        if (blk_q_lo >= blk_q_hi) {
            block_active = false;
        } else {
            q_tile_start = blk_q_lo / BR;
            q_tile_end = (blk_q_hi + BR - 1) / BR;
            int_q_lo = last_q_lo;
            int_q_hi = first_q_hi;
        }
    }

    int num_active_q = block_active ? (q_tile_end - q_tile_start) : 0;
    const uint64_t q_tiles_total = (t_q + 63ULL) / 64ULL;
    const uint64_t k_tiles_total = (t_k + 63ULL) / 64ULL;
    if constexpr (MODE == MODE_BOOL) {
        if (num_active_q > 0 && bool_tile_state_opt != nullptr && gqa == 1ULL) {
            uint64_t bm0 = (mask.mask_batch == 1) ? 0ULL : b;
            uint64_t hm0 = (mask.mask_heads == 1) ? 0ULL : hq_base;
            const uint8_t *ts0 = bool_tile_state_opt
                + (bm0 * static_cast<uint64_t>(mask.mask_heads) + hm0) * q_tiles_total * k_tiles_total;
            int col_any = 0;
            for (int qt = q_tile_start + threadIdx.x; qt < q_tile_end; qt += THREADS) {
                if (ts0[static_cast<uint64_t>(qt) * k_tiles_total + static_cast<uint64_t>(k_tile_idx)] != 0u) {
                    col_any = 1;
                }
            }
            if (!__syncthreads_or(col_any)) {
                num_active_q = 0;
            }
        }
    }
    if (num_active_q > 0) {
        const T *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
        const T *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
        const bool k_full_tile = (k_block + BC <= eff_t_k);
        if (k_full_tile) {
            load_tile_half<T, BC, D, THREADS, false>(s_K, K_head, sk.st, k_block, eff_t_k);
            load_tile_half<T, BC, D, THREADS, false>(s_V, V_head, sv.st, k_block, eff_t_k);
        } else {
            load_tile_half<T, BC, D, THREADS, true>(s_K, K_head, sk.st, k_block, eff_t_k);
            load_tile_half<T, BC, D, THREADS, true>(s_V, V_head, sv.st, k_block, eff_t_k);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        const float scale_log2 = scale * LOG2E_F;
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_tile_start + rel) * BR;
        };

        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const T *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const T *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum ? (dQ_accum + (bh * t_q) * static_cast<uint64_t>(D)) : nullptr;
            const uint64_t mask_base = (MODE != MODE_RANGE)
                ? mask_plane_offset(mask, b, hq, t_q, t_k)
                : 0ULL;
            const uint8_t *bm_ptr = (MODE == MODE_BOOL)
                ? (reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base)
                : nullptr;
            const uint8_t *ts_plane = nullptr;
            if constexpr (MODE == MODE_BOOL) {
                if (bool_tile_state_opt != nullptr) {
                    uint64_t bm = (mask.mask_batch == 1) ? 0ULL : b;
                    uint64_t hm = (mask.mask_heads == 1) ? 0ULL : hq;
                    ts_plane = bool_tile_state_opt
                        + (bm * static_cast<uint64_t>(mask.mask_heads) + hm) * q_tiles_total * k_tiles_total;
                }
            }
            const bool bool_vec_aligned = (MODE == MODE_BOOL)
                && k_full_tile
                && ((t_k & 15ULL) == 0ULL)
                && ((reinterpret_cast<uintptr_t>(bm_ptr) & 15ULL) == 0ULL);
            const bool bias_same_vec_ok = (MODE == MODE_BIAS)
                && k_full_tile
                && (mask.bias_dtype == Elem<T>::DTYPE_CODE)
                && ((t_k & 1ULL) == 0ULL)
                && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(T)) & 3ULL) == 0ULL);
            const T *bias_same_col_base = bias_same_vec_ok
                ? (reinterpret_cast<const T *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(k_block))
                : nullptr;
            const bool bias_f32_vec_ok = (MODE == MODE_BIAS)
                && k_full_tile
                && (mask.bias_dtype == 0)
                && ((t_k & 1ULL) == 0ULL)
                && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(float)) & 7ULL) == 0ULL);
            const float *bias_f32_col_base = bias_f32_vec_ok
                ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(k_block))
                : nullptr;

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                const bool q_full_tile = (q_start + BR <= eff_t_q);

                bool bool_all_true = false;
                if constexpr (MODE == MODE_BOOL) {
                    if (ts_plane != nullptr) {
                        uint8_t ts = ts_plane[static_cast<uint64_t>(q_start >> 6) * k_tiles_total + static_cast<uint64_t>(k_tile_idx)];
                        if (ts == 0u) {
                            continue;
                        }
                        bool_all_true = (ts == 2u) && q_full_tile && k_full_tile;
                        if (!bool_all_true) {
                            if (bool_vec_aligned && q_full_tile) {
                                int lr0 = threadIdx.x >> 2;
                                int chunk = threadIdx.x & 3;
                                int lc = chunk << 4;
                                int lr1 = lr0 + 32;
                                uint4 v0 = __ldcs(reinterpret_cast<const uint4 *>(
                                    bm_ptr + static_cast<uint64_t>(q_start + lr0) * t_k + static_cast<uint64_t>(k_block + lc)));
                                uint4 v1 = __ldcs(reinterpret_cast<const uint4 *>(
                                    bm_ptr + static_cast<uint64_t>(q_start + lr1) * t_k + static_cast<uint64_t>(k_block + lc)));
                                uint16_t *sb16 = reinterpret_cast<uint16_t *>(s_bool_bits);
                                sb16[(lr0 << 2) + chunk] = pack_u4_to_mask16(v0);
                                sb16[(lr1 << 2) + chunk] = pack_u4_to_mask16(v1);
                            } else {
                                int lr = threadIdx.x >> 1;
                                int half = threadIdx.x & 1;
                                int gr = q_start + lr;
                                uint32_t m32 = 0u;
                                if (gr < eff_t_q) {
                                    const uint8_t *row_p = bm_ptr + static_cast<uint64_t>(gr) * t_k;
                                    int c_base = k_block + (half << 5);
                                    #pragma unroll 8
                                    for (int i = 0; i < 32; ++i) {
                                        int gc = c_base + i;
                                        if (gc < eff_t_k && row_p[gc] != 0) m32 |= (1u << i);
                                    }
                                }
                                reinterpret_cast<uint32_t *>(s_bool_bits)[(lr << 1) + half] = m32;
                            }
                        }
                    } else if (bool_vec_aligned && q_full_tile) {
                        int lr0 = threadIdx.x >> 2;
                        int chunk = threadIdx.x & 3;
                        int lc = chunk << 4;
                        int lr1 = lr0 + 32;
                        uint4 v0 = __ldcs(reinterpret_cast<const uint4 *>(
                            bm_ptr + static_cast<uint64_t>(q_start + lr0) * t_k + static_cast<uint64_t>(k_block + lc)));
                        uint4 v1 = __ldcs(reinterpret_cast<const uint4 *>(
                            bm_ptr + static_cast<uint64_t>(q_start + lr1) * t_k + static_cast<uint64_t>(k_block + lc)));
                        uint32_t any_nz = (v0.x | v0.y | v0.z | v0.w) | (v1.x | v1.y | v1.z | v1.w);
                        if (!__syncthreads_or(any_nz != 0u)) {
                            continue;
                        }
                        int any_z = swar_any_zero_u32(v0.x) | swar_any_zero_u32(v0.y)
                                  | swar_any_zero_u32(v0.z) | swar_any_zero_u32(v0.w)
                                  | swar_any_zero_u32(v1.x) | swar_any_zero_u32(v1.y)
                                  | swar_any_zero_u32(v1.z) | swar_any_zero_u32(v1.w);
                        bool_all_true = !__syncthreads_or(any_z);
                        if (!bool_all_true) {
                            uint16_t *sb16 = reinterpret_cast<uint16_t *>(s_bool_bits);
                            sb16[(lr0 << 2) + chunk] = pack_u4_to_mask16(v0);
                            sb16[(lr1 << 2) + chunk] = pack_u4_to_mask16(v1);
                        }
                    } else {
                        int lr = threadIdx.x >> 1;
                        int half = threadIdx.x & 1;
                        int gr = q_start + lr;
                        uint32_t m32 = 0u;
                        int local_any_false = 0;
                        if (gr < eff_t_q) {
                            const uint8_t *row_p = bm_ptr + static_cast<uint64_t>(gr) * t_k;
                            int c_base = k_block + (half << 5);
                            #pragma unroll 8
                            for (int i = 0; i < 32; ++i) {
                                int gc = c_base + i;
                                if (gc < eff_t_k && row_p[gc] != 0) m32 |= (1u << i);
                                else local_any_false = 1;
                            }
                        } else {
                            local_any_false = 1;
                        }
                        reinterpret_cast<uint32_t *>(s_bool_bits)[(lr << 1) + half] = m32;
                        if (!__syncthreads_or(m32 != 0u)) {
                            continue;
                        }
                        int block_any_false = __syncthreads_or(local_any_false);
                        bool_all_true = (block_any_false == 0) && q_full_tile && k_full_tile;
                    }
                }

                if (q_full_tile) {
                    load_tile_half<T, BR, D, THREADS, false>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                    load_tile_half<T, BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                } else {
                    load_tile_half<T, BR, D, THREADS, true>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                    load_tile_half<T, BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                }
                cp_async_commit();
                if (threadIdx.x < BR) {
                    int qr = q_start + threadIdx.x;
                    float lv = (qr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(qr)] : -INFINITY;
                    s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
                    s_drow[threadIdx.x] = (qr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                }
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
                        Elem<T>::mma_m16n8k16(P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3], a0, a1, a2, a3, b0_0, b1_0, P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3]);
                        Elem<T>::mma_m16n8k16(P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3], a0, a1, a2, a3, b0_1, b1_1, P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3]);
                    }
                }

                float lse0 = s_lse[wg * 16 + g], lse1 = s_lse[wg * 16 + g + 8];
                bool fin0 = isfinite(lse0), fin1 = isfinite(lse1);
                int qr0 = q_start + wg * 16 + g, qr1 = qr0 + 8;

                bool is_interior = false;
                if constexpr (MODE == MODE_RANGE) {
                    is_interior = (q_start >= int_q_lo)
                               && (q_start + BR <= int_q_hi)
                               && (q_start + BR <= eff_t_q)
                               && (k_block + BC <= eff_t_k);
                } else if constexpr (MODE == MODE_BOOL) {
                    is_interior = bool_all_true;
                }

                if (is_interior) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        float p0 = fin0 ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = fin0 ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = fin1 ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = fin1 ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else if constexpr (MODE == MODE_RANGE) {
                    int rlo0 = 0, rhi0 = 0, rlo1 = 0, rhi1 = 0;
                    if (qr0 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, qr0, rlo0, rhi0);
                    if (qr1 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, qr1, rlo1, rhi1);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int kc0 = k_block + nt * 8 + 2 * t, kc1 = kc0 + 1;
                        float p0 = (fin0 && kc0 >= rlo0 && kc0 < rhi0) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = (fin0 && kc1 >= rlo0 && kc1 < rhi0) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = (fin1 && kc0 >= rlo1 && kc0 < rhi1) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = (fin1 && kc1 >= rlo1 && kc1 < rhi1) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else if constexpr (MODE == MODE_BOOL) {
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    uint64_t bm0 = s_bool_bits[lr0];
                    uint64_t bm1 = s_bool_bits[lr1];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int lc0 = nt * 8 + 2 * t, lc1 = lc0 + 1;
                        float p0 = (fin0 && ((bm0 >> lc0) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = (fin0 && ((bm0 >> lc1) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = (fin1 && ((bm1 >> lc0) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = (fin1 && ((bm1 >> lc1) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else { // MODE_BIAS
                    if (bias_same_vec_ok && q_full_tile) {
                        const uint32_t *br0 = reinterpret_cast<const uint32_t *>(
                            bias_same_col_base + static_cast<uint64_t>(qr0) * t_k);
                        const uint32_t *br1 = reinterpret_cast<const uint32_t *>(
                            bias_same_col_base + static_cast<uint64_t>(qr1) * t_k);
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int c2 = nt * 4 + t;
                            float2 b0 = Elem<T>::unpack_u32(br0[c2]);
                            float2 b1 = Elem<T>::unpack_u32(br1[c2]);
                            float p0 = (fin0 && b0.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, b0.x * LOG2E_F - lse0)) : 0.0f;
                            float p1 = (fin0 && b0.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, b0.y * LOG2E_F - lse0)) : 0.0f;
                            float p2 = (fin1 && b1.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, b1.x * LOG2E_F - lse1)) : 0.0f;
                            float p3 = (fin1 && b1.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, b1.y * LOG2E_F - lse1)) : 0.0f;
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    } else if (bias_f32_vec_ok && q_full_tile) {
                        const float2 *br0 = reinterpret_cast<const float2 *>(
                            bias_f32_col_base + static_cast<uint64_t>(qr0) * t_k);
                        const float2 *br1 = reinterpret_cast<const float2 *>(
                            bias_f32_col_base + static_cast<uint64_t>(qr1) * t_k);
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int c2 = nt * 4 + t;
                            float2 b0 = br0[c2];
                            float2 b1 = br1[c2];
                            float p0 = (fin0 && b0.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, b0.x * LOG2E_F - lse0)) : 0.0f;
                            float p1 = (fin0 && b0.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, b0.y * LOG2E_F - lse0)) : 0.0f;
                            float p2 = (fin1 && b1.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, b1.x * LOG2E_F - lse1)) : 0.0f;
                            float p3 = (fin1 && b1.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, b1.y * LOG2E_F - lse1)) : 0.0f;
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int kc0 = k_block + nt * 8 + 2 * t, kc1 = kc0 + 1;
                            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                            if (fin0 && qr0 < eff_t_q) {
                                uint64_t rb = mask_base + static_cast<uint64_t>(qr0) * t_k;
                                if (kc0 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc0));
                                    if (bv != -INFINITY) p0 = fast_exp2f(fmaf(P_reg[nt][0], scale_log2, bv * LOG2E_F - lse0));
                                }
                                if (kc1 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc1));
                                    if (bv != -INFINITY) p1 = fast_exp2f(fmaf(P_reg[nt][1], scale_log2, bv * LOG2E_F - lse0));
                                }
                            }
                            if (fin1 && qr1 < eff_t_q) {
                                uint64_t rb = mask_base + static_cast<uint64_t>(qr1) * t_k;
                                if (kc0 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc0));
                                    if (bv != -INFINITY) p2 = fast_exp2f(fmaf(P_reg[nt][2], scale_log2, bv * LOG2E_F - lse1));
                                }
                                if (kc1 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc1));
                                    if (bv != -INFINITY) p3 = fast_exp2f(fmaf(P_reg[nt][3], scale_log2, bv * LOG2E_F - lse1));
                                }
                            }
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    }
                }

                // 2. dP = dO @ V^T -> dS_frag + s_dS (+ optional dBias)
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
                        Elem<T>::mma_m16n8k16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                        Elem<T>::mma_m16n8k16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
                    }
                }

                float dr0 = s_drow[wg * 16 + g], dr1 = s_drow[wg * 16 + g + 8];
                const bool use_sds_dbias_drain = (MODE == MODE_BIAS)
                    && (dBias_f32_opt != nullptr)
                    && !direct_dbias
                    && (mask.bias_dtype == Elem<T>::DTYPE_CODE)
                    && q_full_tile && k_full_tile
                    && (scale != 0.0f);
                float *db_r0 = (MODE == MODE_BIAS && dBias_f32_opt && !use_sds_dbias_drain && q_full_tile && k_full_tile)
                    ? (dBias_f32_opt + mask_base + static_cast<uint64_t>(qr0) * t_k + static_cast<uint64_t>(k_block))
                    : nullptr;
                float *db_r1 = (MODE == MODE_BIAS && dBias_f32_opt && !use_sds_dbias_drain && q_full_tile && k_full_tile)
                    ? (dBias_f32_opt + mask_base + static_cast<uint64_t>(qr1) * t_k + static_cast<uint64_t>(k_block))
                    : nullptr;
                uint32_t dS_frag[4][4];
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    float du0 = P_reg[n0][0] * (dP[n0][0] - dr0);
                    float du1 = P_reg[n0][1] * (dP[n0][1] - dr0);
                    float du2 = P_reg[n0][2] * (dP[n0][2] - dr1);
                    float du3 = P_reg[n0][3] * (dP[n0][3] - dr1);
                    float du4 = P_reg[n1][0] * (dP[n1][0] - dr0);
                    float du5 = P_reg[n1][1] * (dP[n1][1] - dr0);
                    float du6 = P_reg[n1][2] * (dP[n1][2] - dr1);
                    float du7 = P_reg[n1][3] * (dP[n1][3] - dr1);
                    if constexpr (MODE == MODE_BIAS) {
                        if (dBias_f32_opt && !use_sds_dbias_drain) {
                            if (db_r0) {
                                int c00 = n0 * 8 + 2 * t;
                                int c10 = n1 * 8 + 2 * t;
                                if (!direct_dbias) {
                                    atomicAdd(db_r0 + c00,     du0);
                                    atomicAdd(db_r0 + c00 + 1, du1);
                                    atomicAdd(db_r1 + c00,     du2);
                                    atomicAdd(db_r1 + c00 + 1, du3);
                                    atomicAdd(db_r0 + c10,     du4);
                                    atomicAdd(db_r0 + c10 + 1, du5);
                                    atomicAdd(db_r1 + c10,     du6);
                                    atomicAdd(db_r1 + c10 + 1, du7);
                                } else if (accumulate_dbias) {
                                    db_r0[c00]     += du0; db_r0[c00 + 1] += du1;
                                    db_r1[c00]     += du2; db_r1[c00 + 1] += du3;
                                    db_r0[c10]     += du4; db_r0[c10 + 1] += du5;
                                    db_r1[c10]     += du6; db_r1[c10 + 1] += du7;
                                } else {
                                    db_r0[c00]     = du0; db_r0[c00 + 1] = du1;
                                    db_r1[c00]     = du2; db_r1[c00 + 1] = du3;
                                    db_r0[c10]     = du4; db_r0[c10 + 1] = du5;
                                    db_r1[c10]     = du6; db_r1[c10 + 1] = du7;
                                }
                            } else {
                                int kc00 = k_block + n0 * 8 + 2 * t, kc01 = kc00 + 1;
                                int kc10 = k_block + n1 * 8 + 2 * t, kc11 = kc10 + 1;
                                auto emit_db = [&](int qr, int kc, float val) {
                                    if (qr < eff_t_q && kc < eff_t_k) {
                                        uint64_t idx = mask_base + static_cast<uint64_t>(qr) * t_k + static_cast<uint64_t>(kc);
                                        if (direct_dbias) {
                                            if (accumulate_dbias) dBias_f32_opt[idx] += val;
                                            else dBias_f32_opt[idx] = val;
                                        } else {
                                            atomicAdd(dBias_f32_opt + idx, val);
                                        }
                                    }
                                };
                                emit_db(qr0, kc00, du0); emit_db(qr0, kc01, du1);
                                emit_db(qr1, kc00, du2); emit_db(qr1, kc01, du3);
                                emit_db(qr0, kc10, du4); emit_db(qr0, kc11, du5);
                                emit_db(qr1, kc10, du6); emit_db(qr1, kc11, du7);
                            }
                        }
                    }
                    uint32_t u0 = Elem<T>::pack_u32(du0 * scale, du1 * scale);
                    uint32_t u1 = Elem<T>::pack_u32(du2 * scale, du3 * scale);
                    uint32_t u2 = Elem<T>::pack_u32(du4 * scale, du5 * scale);
                    uint32_t u3 = Elem<T>::pack_u32(du6 * scale, du7 * scale);
                    dS_frag[kb][0] = u0; dS_frag[kb][1] = u1; dS_frag[kb][2] = u2; dS_frag[kb][3] = u3;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     n0))[t] = u0;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, n0))[t] = u1;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     n1))[t] = u2;
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, n1))[t] = u3;
                }

                // 3. dQ_tmp = dS_frag @ s_K
                float dQ_tmp[DT][4];
                if (dQ_head) {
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
                            Elem<T>::mma_m16n8k16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                            Elem<T>::mma_m16n8k16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                        }
                    }
                }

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
                            Elem<T>::mma_m16n8k16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            Elem<T>::mma_m16n8k16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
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
                            Elem<T>::mma_m16n8k16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            Elem<T>::mma_m16n8k16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                    }
                }
                if constexpr (MODE == MODE_BIAS) {
                    if (use_sds_dbias_drain) {
                        const float inv_scale = 1.0f / scale;
                        const int c8_0 = lane >> 3;
                        const int c8_1 = c8_0 + 4;
                        const int c_in_8 = lane & 7;
                        float *db_tile_base = dBias_f32_opt + mask_base + static_cast<uint64_t>(k_block);
                        #pragma unroll
                        for (int step = 0; step < 16; ++step) {
                            int lr = wg * 16 + step;
                            float *db_row = db_tile_base + static_cast<uint64_t>(q_start + lr) * t_k;
                            const T *p0 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_0));
                            const T *p1 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_1));
                            atomicAdd(db_row + lane,      Elem<T>::to_f32(p0[c_in_8]) * inv_scale);
                            atomicAdd(db_row + lane + 32, Elem<T>::to_f32(p1[c_in_8]) * inv_scale);
                        }
                    }
                }
                __syncthreads();

                // 5. Coalesced SMEM dQ staging into s_P+s_dS (16 KB) -> warp atomicAdd into dQ_accum
                if (dQ_head) {
                    float2 *s_dQ2 = reinterpret_cast<float2 *>(s_P);
                    constexpr int D2 = D >> 1;
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    int swz0 = (D == 32) ? ((lr0 & 3) << 2) : ((lr0 & 7) << 2);
                    int swz1 = (D == 32) ? ((lr1 & 3) << 2) : ((lr1 & 7) << 2);
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        int c2 = dt * 4 + t;
                        s_dQ2[lr0 * D2 + (c2 ^ swz0)] = make_float2(dQ_tmp[dt][0], dQ_tmp[dt][1]);
                        s_dQ2[lr1 * D2 + (c2 ^ swz1)] = make_float2(dQ_tmp[dt][2], dQ_tmp[dt][3]);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        int lr = wg * 16 + step;
                        int qr = q_start + lr;
                        if (qr < eff_t_q) {
                            const float *s_row = reinterpret_cast<const float *>(s_dQ2 + lr * D2);
                            float *g_row = dQ_head + static_cast<int64_t>(qr) * D;
                            int swz = (D == 32) ? ((lr & 3) << 3) : ((lr & 7) << 3);
                            atomicAdd(g_row + lane, s_row[lane ^ swz]);
                            if constexpr (D == 64) {
                                atomicAdd(g_row + lane + 32, s_row[(lane + 32) ^ swz]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Write/accumulate dK and dV (zero atomics since each block owns [b, hkv, k_block..k_block+64)!)
    if (dK_opt) {
        T *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        if (k0 < static_cast<int>(t_k)) {
            T *kr = dK_head + static_cast<int64_t>(k0) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = Elem<T>::unpack_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = Elem<T>::pack_u32(kv0, kv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            T *kr = dK_head + static_cast<int64_t>(k1) * sdk.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = Elem<T>::unpack_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = Elem<T>::pack_u32(kv0, kv1);
            }
        }
    }
    if (dV_opt) {
        T *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        if (k0 < static_cast<int>(t_k)) {
            T *vr = dV_head + static_cast<int64_t>(k0) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = Elem<T>::unpack_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = Elem<T>::pack_u32(vv0, vv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            T *vr = dV_head + static_cast<int64_t>(k1) * sdv.st;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = Elem<T>::unpack_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = Elem<T>::pack_u32(vv0, vv1);
            }
        }
    }
    (void)batch;
#else
    (void)batch; (void)h_q; (void)h_kv; (void)t_q; (void)t_k; (void)scale; (void)mask;
    (void)Q; (void)sq; (void)K; (void)sk; (void)V; (void)sv; (void)dO; (void)sdo;
    (void)LSE; (void)D_row; (void)dQ_accum; (void)dK_opt; (void)sdk; (void)dV_opt; (void)sdv;
    (void)dBias_f32_opt; (void)direct_dbias; (void)accumulate_dk; (void)accumulate_dv;
    (void)accumulate_dbias; (void)total_bkv; (void)grid_b_inner; (void)bool_tile_state_opt;
#endif
}

// 8-warp (256-thread) 2D-Split Fused Backward for D in {80, 96, 128} (SM80+, zero spills)
template<typename T, int D, int MODE>
__global__ void __launch_bounds__(256, 1) sdpa_masked_tc_bwd_fused_8w_kernel(
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    T *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    T *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    float *__restrict__ dBias_f32_opt,
    int direct_dbias,
    int accumulate_dk, int accumulate_dv, int accumulate_dbias,
    uint64_t total_bkv,
    int grid_b_inner,
    const uint8_t *__restrict__ bool_tile_state_opt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BC = 64, BR = 64, THREADS = 256;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int DT_HALF = D >> 4; // D / 16 (5 for 80, 6 for 96, 8 for 128)
    constexpr int KT = D >> 4;
    constexpr int D_HALF = D >> 1;

    extern __shared__ uint4 dyn_smem[];
    uint4 *s_K    = dyn_smem;
    uint4 *s_V    = s_K  + BC * D8_SMEM;
    uint4 *s_Q    = s_V  + BC * D8_SMEM;
    uint4 *s_dO   = s_Q  + BR * D8_SMEM;
    uint4 *s_P    = s_dO + BR * D8_SMEM;
    uint4 *s_dS   = s_P  + BR * 8;
    float *s_lse  = reinterpret_cast<float *>(s_dS + BR * 8);
    float *s_drow = s_lse + BR;
    uint64_t *s_bool_bits = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint64_t *>(s_drow + BR)
        : nullptr;

    uint64_t b, hkv;
    if (grid_b_inner) {
        b = static_cast<uint64_t>(blockIdx.x);
        hkv = static_cast<uint64_t>(blockIdx.z);
    } else {
        uint64_t bkv = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                     + static_cast<uint64_t>(blockIdx.x);
        if (bkv >= total_bkv) return;
        b = bkv / h_kv;
        hkv = bkv - b * h_kv;
    }
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    int warp = threadIdx.x >> 5;
    int wg = warp & 3;
    int wh = warp >> 2;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k0 = k_block + wg * 16 + g;
    int k1 = k0 + 8;
    int d_base = wh * D_HALF;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dK_acc[DT_HALF][4];
    float dV_acc[DT_HALF][4];
    #pragma unroll
    for (int dt = 0; dt < DT_HALF; ++dt) {
        dK_acc[dt][0] = 0.0f; dK_acc[dt][1] = 0.0f; dK_acc[dt][2] = 0.0f; dK_acc[dt][3] = 0.0f;
        dV_acc[dt][0] = 0.0f; dV_acc[dt][1] = 0.0f; dV_acc[dt][2] = 0.0f; dV_acc[dt][3] = 0.0f;
    }

    int q_tile_start = 0;
    int q_tile_end = (eff_t_q + BR - 1) / BR;
    int int_q_lo = 0;
    int int_q_hi = eff_t_q;
    bool block_active = batch_is_active_dev(mask, b) && (k_block < eff_t_k) && (eff_t_q > 0);

    if (block_active && MODE == MODE_RANGE) {
        int k_last = imin32(k_block + BC, eff_t_k) - 1;
        int blk_q_lo = 0, first_q_hi = 0, last_q_lo = 0, blk_q_hi = 0;
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens,
                             k_block, blk_q_lo, first_q_hi);
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens,
                             k_last, last_q_lo, blk_q_hi);
        if (blk_q_lo >= blk_q_hi) {
            block_active = false;
        } else {
            q_tile_start = blk_q_lo / BR;
            q_tile_end = (blk_q_hi + BR - 1) / BR;
            int_q_lo = last_q_lo;
            int_q_hi = first_q_hi;
        }
    }

    int num_active_q = block_active ? (q_tile_end - q_tile_start) : 0;
    const uint64_t q_tiles_total = (t_q + 63ULL) / 64ULL;
    const uint64_t k_tiles_total = (t_k + 63ULL) / 64ULL;
    if constexpr (MODE == MODE_BOOL) {
        if (num_active_q > 0 && bool_tile_state_opt != nullptr && gqa == 1ULL) {
            uint64_t bm0 = (mask.mask_batch == 1) ? 0ULL : b;
            uint64_t hm0 = (mask.mask_heads == 1) ? 0ULL : hq_base;
            const uint8_t *ts0 = bool_tile_state_opt
                + (bm0 * static_cast<uint64_t>(mask.mask_heads) + hm0) * q_tiles_total * k_tiles_total;
            int col_any = 0;
            for (int qt = q_tile_start + threadIdx.x; qt < q_tile_end; qt += THREADS) {
                if (ts0[static_cast<uint64_t>(qt) * k_tiles_total + static_cast<uint64_t>(k_tile_idx)] != 0u) {
                    col_any = 1;
                }
            }
            if (!__syncthreads_or(col_any)) {
                num_active_q = 0;
            }
        }
    }
    if (num_active_q > 0) {
        const T *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
        const T *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
        const bool k_full_tile = (k_block + BC <= eff_t_k);
        if (k_full_tile) {
            load_tile_half<T, BC, D, THREADS, false>(s_K, K_head, sk.st, k_block, eff_t_k);
            load_tile_half<T, BC, D, THREADS, false>(s_V, V_head, sv.st, k_block, eff_t_k);
        } else {
            load_tile_half<T, BC, D, THREADS, true>(s_K, K_head, sk.st, k_block, eff_t_k);
            load_tile_half<T, BC, D, THREADS, true>(s_V, V_head, sv.st, k_block, eff_t_k);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        const float scale_log2 = scale * LOG2E_F;
        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_tile_start + rel) * BR;
        };

        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const T *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const T *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum ? (dQ_accum + (bh * t_q) * static_cast<uint64_t>(D)) : nullptr;
            const uint64_t mask_base = (MODE != MODE_RANGE)
                ? mask_plane_offset(mask, b, hq, t_q, t_k)
                : 0ULL;
            const uint8_t *bm_ptr = (MODE == MODE_BOOL)
                ? (reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base)
                : nullptr;
            const uint8_t *ts_plane = nullptr;
            if constexpr (MODE == MODE_BOOL) {
                if (bool_tile_state_opt != nullptr) {
                    uint64_t bm = (mask.mask_batch == 1) ? 0ULL : b;
                    uint64_t hm = (mask.mask_heads == 1) ? 0ULL : hq;
                    ts_plane = bool_tile_state_opt
                        + (bm * static_cast<uint64_t>(mask.mask_heads) + hm) * q_tiles_total * k_tiles_total;
                }
            }
            const bool bool_vec_aligned = (MODE == MODE_BOOL)
                && k_full_tile
                && ((t_k & 15ULL) == 0ULL)
                && ((reinterpret_cast<uintptr_t>(bm_ptr) & 15ULL) == 0ULL);
            const bool bias_same_vec_ok = (MODE == MODE_BIAS)
                && k_full_tile
                && (mask.bias_dtype == Elem<T>::DTYPE_CODE)
                && ((t_k & 1ULL) == 0ULL)
                && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(T)) & 3ULL) == 0ULL);
            const T *bias_same_col_base = bias_same_vec_ok
                ? (reinterpret_cast<const T *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(k_block))
                : nullptr;
            const bool bias_f32_vec_ok = (MODE == MODE_BIAS)
                && k_full_tile
                && (mask.bias_dtype == 0)
                && ((t_k & 1ULL) == 0ULL)
                && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(float)) & 7ULL) == 0ULL);
            const float *bias_f32_col_base = bias_f32_vec_ok
                ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base + static_cast<uint64_t>(k_block))
                : nullptr;

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                const bool q_full_tile = (q_start + BR <= eff_t_q);

                bool bool_all_true = false;
                if constexpr (MODE == MODE_BOOL) {
                    if (ts_plane != nullptr) {
                        uint8_t ts = ts_plane[static_cast<uint64_t>(q_start >> 6) * k_tiles_total + static_cast<uint64_t>(k_tile_idx)];
                        if (ts == 0u) {
                            continue;
                        }
                        bool_all_true = (ts == 2u) && q_full_tile && k_full_tile;
                        if (!bool_all_true) {
                            if (bool_vec_aligned && q_full_tile) {
                                int lr = threadIdx.x >> 2;
                                int chunk = threadIdx.x & 3;
                                int lc = chunk << 4;
                                uint4 v0 = __ldcs(reinterpret_cast<const uint4 *>(
                                    bm_ptr + static_cast<uint64_t>(q_start + lr) * t_k + static_cast<uint64_t>(k_block + lc)));
                                reinterpret_cast<uint16_t *>(s_bool_bits)[(lr << 2) + chunk] = pack_u4_to_mask16(v0);
                            } else {
                                int lr = threadIdx.x >> 2;
                                int chunk = threadIdx.x & 3;
                                int gr = q_start + lr;
                                uint16_t m16 = 0u;
                                if (gr < eff_t_q) {
                                    const uint8_t *row_p = bm_ptr + static_cast<uint64_t>(gr) * t_k;
                                    int c_base = k_block + (chunk << 4);
                                    #pragma unroll
                                    for (int i = 0; i < 16; ++i) {
                                        int gc = c_base + i;
                                        if (gc < eff_t_k && row_p[gc] != 0) m16 |= static_cast<uint16_t>(1u << i);
                                    }
                                }
                                reinterpret_cast<uint16_t *>(s_bool_bits)[(lr << 2) + chunk] = m16;
                            }
                        }
                    } else if (bool_vec_aligned && q_full_tile) {
                        int lr = threadIdx.x >> 2;
                        int chunk = threadIdx.x & 3;
                        int lc = chunk << 4;
                        uint4 v0 = __ldcs(reinterpret_cast<const uint4 *>(
                            bm_ptr + static_cast<uint64_t>(q_start + lr) * t_k + static_cast<uint64_t>(k_block + lc)));
                        uint32_t any_nz = v0.x | v0.y | v0.z | v0.w;
                        if (!__syncthreads_or(any_nz != 0u)) {
                            continue;
                        }
                        int any_z = swar_any_zero_u32(v0.x) | swar_any_zero_u32(v0.y)
                                  | swar_any_zero_u32(v0.z) | swar_any_zero_u32(v0.w);
                        bool_all_true = !__syncthreads_or(any_z);
                        if (!bool_all_true) {
                            reinterpret_cast<uint16_t *>(s_bool_bits)[(lr << 2) + chunk] = pack_u4_to_mask16(v0);
                        }
                    } else {
                        int lr = threadIdx.x >> 2;
                        int chunk = threadIdx.x & 3;
                        int gr = q_start + lr;
                        uint16_t m16 = 0u;
                        int local_any_false = 0;
                        if (gr < eff_t_q) {
                            const uint8_t *row_p = bm_ptr + static_cast<uint64_t>(gr) * t_k;
                            int c_base = k_block + (chunk << 4);
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) {
                                int gc = c_base + i;
                                if (gc < eff_t_k && row_p[gc] != 0) m16 |= static_cast<uint16_t>(1u << i);
                                else local_any_false = 1;
                            }
                        } else {
                            local_any_false = 1;
                        }
                        reinterpret_cast<uint16_t *>(s_bool_bits)[(lr << 2) + chunk] = m16;
                        if (!__syncthreads_or(m16 != 0u)) {
                            continue;
                        }
                        int block_any_false = __syncthreads_or(local_any_false);
                        bool_all_true = (block_any_false == 0) && q_full_tile && k_full_tile;
                    }
                }

                if (q_full_tile) {
                    load_tile_half<T, BR, D, THREADS, false>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                    load_tile_half<T, BR, D, THREADS, false>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                } else {
                    load_tile_half<T, BR, D, THREADS, true>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                    load_tile_half<T, BR, D, THREADS, true>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                }
                cp_async_commit();
                if (threadIdx.x < BR) {
                    int qr = q_start + threadIdx.x;
                    float lv = (qr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(qr)] : -INFINITY;
                    s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
                    s_drow[threadIdx.x] = (qr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(qr)] : 0.0f;
                }
                cp_async_wait<0>();
                __syncthreads();

                // 1. S = Q @ K^T -> P -> s_P (wh splits BC=64 into two 32-col halves)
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
                        Elem<T>::mma_m16n8k16(P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3], a0, a1, a2, a3, b0_0, b1_0, P_reg[n0][0], P_reg[n0][1], P_reg[n0][2], P_reg[n0][3]);
                        Elem<T>::mma_m16n8k16(P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3], a0, a1, a2, a3, b0_1, b1_1, P_reg[n1][0], P_reg[n1][1], P_reg[n1][2], P_reg[n1][3]);
                    }
                }

                float lse0 = s_lse[wg * 16 + g], lse1 = s_lse[wg * 16 + g + 8];
                bool fin0 = isfinite(lse0), fin1 = isfinite(lse1);
                int qr0 = q_start + wg * 16 + g, qr1 = qr0 + 8;

                bool is_interior = false;
                if constexpr (MODE == MODE_RANGE) {
                    is_interior = (q_start >= int_q_lo)
                               && (q_start + BR <= int_q_hi)
                               && (q_start + BR <= eff_t_q)
                               && (k_block + BC <= eff_t_k);
                } else if constexpr (MODE == MODE_BOOL) {
                    is_interior = bool_all_true;
                }

                if (is_interior) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float p0 = fin0 ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = fin0 ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = fin1 ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = fin1 ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else if constexpr (MODE == MODE_RANGE) {
                    int rlo0 = 0, rhi0 = 0, rlo1 = 0, rhi1 = 0;
                    if (qr0 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, qr0, rlo0, rhi0);
                    if (qr1 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, qr1, rlo1, rhi1);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int kc0 = k_block + wh * 32 + nt * 8 + 2 * t, kc1 = kc0 + 1;
                        float p0 = (fin0 && kc0 >= rlo0 && kc0 < rhi0) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = (fin0 && kc1 >= rlo0 && kc1 < rhi0) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = (fin1 && kc0 >= rlo1 && kc0 < rhi1) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = (fin1 && kc1 >= rlo1 && kc1 < rhi1) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else if constexpr (MODE == MODE_BOOL) {
                    int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                    uint64_t bm0 = s_bool_bits[lr0];
                    uint64_t bm1 = s_bool_bits[lr1];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int lc0 = wh * 32 + nt * 8 + 2 * t, lc1 = lc0 + 1;
                        float p0 = (fin0 && ((bm0 >> lc0) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, -lse0)) : 0.0f;
                        float p1 = (fin0 && ((bm0 >> lc1) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, -lse0)) : 0.0f;
                        float p2 = (fin1 && ((bm1 >> lc0) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, -lse1)) : 0.0f;
                        float p3 = (fin1 && ((bm1 >> lc1) & 1ULL)) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, -lse1)) : 0.0f;
                        P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                        reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                    }
                } else { // MODE_BIAS
                    if (bias_same_vec_ok && q_full_tile) {
                        const uint32_t *br0 = reinterpret_cast<const uint32_t *>(
                            bias_same_col_base + static_cast<uint64_t>(qr0) * t_k);
                        const uint32_t *br1 = reinterpret_cast<const uint32_t *>(
                            bias_same_col_base + static_cast<uint64_t>(qr1) * t_k);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int c2 = wh * 16 + nt * 4 + t;
                            float2 b0 = Elem<T>::unpack_u32(br0[c2]);
                            float2 b1 = Elem<T>::unpack_u32(br1[c2]);
                            float p0 = (fin0 && b0.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, b0.x * LOG2E_F - lse0)) : 0.0f;
                            float p1 = (fin0 && b0.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, b0.y * LOG2E_F - lse0)) : 0.0f;
                            float p2 = (fin1 && b1.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, b1.x * LOG2E_F - lse1)) : 0.0f;
                            float p3 = (fin1 && b1.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, b1.y * LOG2E_F - lse1)) : 0.0f;
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    } else if (bias_f32_vec_ok && q_full_tile) {
                        const float2 *br0 = reinterpret_cast<const float2 *>(
                            bias_f32_col_base + static_cast<uint64_t>(qr0) * t_k);
                        const float2 *br1 = reinterpret_cast<const float2 *>(
                            bias_f32_col_base + static_cast<uint64_t>(qr1) * t_k);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int c2 = wh * 16 + nt * 4 + t;
                            float2 b0 = br0[c2];
                            float2 b1 = br1[c2];
                            float p0 = (fin0 && b0.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][0], scale_log2, b0.x * LOG2E_F - lse0)) : 0.0f;
                            float p1 = (fin0 && b0.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][1], scale_log2, b0.y * LOG2E_F - lse0)) : 0.0f;
                            float p2 = (fin1 && b1.x != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][2], scale_log2, b1.x * LOG2E_F - lse1)) : 0.0f;
                            float p3 = (fin1 && b1.y != -INFINITY) ? fast_exp2f(fmaf(P_reg[nt][3], scale_log2, b1.y * LOG2E_F - lse1)) : 0.0f;
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int kc0 = k_block + wh * 32 + nt * 8 + 2 * t, kc1 = kc0 + 1;
                            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                            if (fin0 && qr0 < eff_t_q) {
                                uint64_t rb = mask_base + static_cast<uint64_t>(qr0) * t_k;
                                if (kc0 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc0));
                                    if (bv != -INFINITY) p0 = fast_exp2f(fmaf(P_reg[nt][0], scale_log2, bv * LOG2E_F - lse0));
                                }
                                if (kc1 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc1));
                                    if (bv != -INFINITY) p1 = fast_exp2f(fmaf(P_reg[nt][1], scale_log2, bv * LOG2E_F - lse0));
                                }
                            }
                            if (fin1 && qr1 < eff_t_q) {
                                uint64_t rb = mask_base + static_cast<uint64_t>(qr1) * t_k;
                                if (kc0 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc0));
                                    if (bv != -INFINITY) p2 = fast_exp2f(fmaf(P_reg[nt][2], scale_log2, bv * LOG2E_F - lse1));
                                }
                                if (kc1 < eff_t_k) {
                                    float bv = load_bias_at(mask, rb + static_cast<uint64_t>(kc1));
                                    if (bv != -INFINITY) p3 = fast_exp2f(fmaf(P_reg[nt][3], scale_log2, bv * LOG2E_F - lse1));
                                }
                            }
                            P_reg[nt][0] = p0; P_reg[nt][1] = p1; P_reg[nt][2] = p2; P_reg[nt][3] = p3;
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(p0, p1);
                            reinterpret_cast<uint32_t *>(smem_ptr<8>(s_P, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(p2, p3);
                        }
                    }
                }

                // 2. dP = dO @ V^T -> s_dS (+ optional dBias)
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
                        Elem<T>::mma_m16n8k16(dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3], a0, a1, a2, a3, b0_0, b1_0, dP[n0][0], dP[n0][1], dP[n0][2], dP[n0][3]);
                        Elem<T>::mma_m16n8k16(dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3], a0, a1, a2, a3, b0_1, b1_1, dP[n1][0], dP[n1][1], dP[n1][2], dP[n1][3]);
                    }
                }

                float dr0 = s_drow[wg * 16 + g], dr1 = s_drow[wg * 16 + g + 8];
                const bool use_sds_dbias_drain = (MODE == MODE_BIAS)
                    && (dBias_f32_opt != nullptr)
                    && !direct_dbias
                    && (mask.bias_dtype == Elem<T>::DTYPE_CODE)
                    && q_full_tile && k_full_tile
                    && (scale != 0.0f);
                float *db_r0 = (MODE == MODE_BIAS && dBias_f32_opt && !use_sds_dbias_drain && q_full_tile && k_full_tile)
                    ? (dBias_f32_opt + mask_base + static_cast<uint64_t>(qr0) * t_k + static_cast<uint64_t>(k_block))
                    : nullptr;
                float *db_r1 = (MODE == MODE_BIAS && dBias_f32_opt && !use_sds_dbias_drain && q_full_tile && k_full_tile)
                    ? (dBias_f32_opt + mask_base + static_cast<uint64_t>(qr1) * t_k + static_cast<uint64_t>(k_block))
                    : nullptr;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float du0 = P_reg[nt][0] * (dP[nt][0] - dr0);
                    float du1 = P_reg[nt][1] * (dP[nt][1] - dr0);
                    float du2 = P_reg[nt][2] * (dP[nt][2] - dr1);
                    float du3 = P_reg[nt][3] * (dP[nt][3] - dr1);
                    if constexpr (MODE == MODE_BIAS) {
                        if (dBias_f32_opt && !use_sds_dbias_drain) {
                            if (db_r0) {
                                int c0 = wh * 32 + nt * 8 + 2 * t;
                                if (!direct_dbias) {
                                    atomicAdd(db_r0 + c0,     du0);
                                    atomicAdd(db_r0 + c0 + 1, du1);
                                    atomicAdd(db_r1 + c0,     du2);
                                    atomicAdd(db_r1 + c0 + 1, du3);
                                } else if (accumulate_dbias) {
                                    db_r0[c0] += du0; db_r0[c0 + 1] += du1;
                                    db_r1[c0] += du2; db_r1[c0 + 1] += du3;
                                } else {
                                    db_r0[c0] = du0; db_r0[c0 + 1] = du1;
                                    db_r1[c0] = du2; db_r1[c0 + 1] = du3;
                                }
                            } else {
                                int kc0 = k_block + wh * 32 + nt * 8 + 2 * t, kc1 = kc0 + 1;
                                auto emit_db = [&](int qr, int kc, float val) {
                                    if (qr < eff_t_q && kc < eff_t_k) {
                                        uint64_t idx = mask_base + static_cast<uint64_t>(qr) * t_k + static_cast<uint64_t>(kc);
                                        if (direct_dbias) {
                                            if (accumulate_dbias) dBias_f32_opt[idx] += val;
                                            else dBias_f32_opt[idx] = val;
                                        } else {
                                            atomicAdd(dBias_f32_opt + idx, val);
                                        }
                                    }
                                };
                                emit_db(qr0, kc0, du0); emit_db(qr0, kc1, du1);
                                emit_db(qr1, kc0, du2); emit_db(qr1, kc1, du3);
                            }
                        }
                    }
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g,     wh * 4 + nt))[t] = Elem<T>::pack_u32(du0 * scale, du1 * scale);
                    reinterpret_cast<uint32_t *>(smem_ptr<8>(s_dS, wg * 16 + g + 8, wh * 4 + nt))[t] = Elem<T>::pack_u32(du2 * scale, du3 * scale);
                }
                __syncthreads();

                // 3. dV_acc += s_P^T @ s_dO; dK_acc += s_dS^T @ s_Q; dQ_tmp = s_dS @ s_K
                // Note: for D=80, DT_HALF=5 (odd); loop db pairs + tail!
                constexpr int DB_PAIRS = DT_HALF / 2;
                constexpr bool HAS_ODD_DT = (DT_HALF & 1) != 0;
                if (dV_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_P, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DB_PAIRS; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            Elem<T>::mma_m16n8k16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                            Elem<T>::mma_m16n8k16(dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dV_acc[d1][0], dV_acc[d1][1], dV_acc[d1][2], dV_acc[d1][3]);
                        }
                        if constexpr (HAS_ODD_DT) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_dO, kb * 16, d_base + DB_PAIRS * 16, lane);
                            int d0 = DB_PAIRS * 2;
                            Elem<T>::mma_m16n8k16(dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dV_acc[d0][0], dV_acc[d0][1], dV_acc[d0][2], dV_acc[d0][3]);
                        }
                    }
                }
                if (dK_opt) {
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint32_t a0, a1, a2, a3;
                        load_frag_A_trans<8>(a0, a1, a2, a3, s_dS, wg * 16, kb * 16, lane);
                        #pragma unroll
                        for (int db = 0; db < DB_PAIRS; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            Elem<T>::mma_m16n8k16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                            Elem<T>::mma_m16n8k16(dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3], a0, a1, a2, a3, b0_1, b1_1, dK_acc[d1][0], dK_acc[d1][1], dK_acc[d1][2], dK_acc[d1][3]);
                        }
                        if constexpr (HAS_ODD_DT) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_Q, kb * 16, d_base + DB_PAIRS * 16, lane);
                            int d0 = DB_PAIRS * 2;
                            Elem<T>::mma_m16n8k16(dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3], a0, a1, a2, a3, b0_0, b1_0, dK_acc[d0][0], dK_acc[d0][1], dK_acc[d0][2], dK_acc[d0][3]);
                        }
                    }
                }
                if (dQ_head) {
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
                        for (int db = 0; db < DB_PAIRS; ++db) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, d_base + db * 16, lane);
                            int d0 = db * 2, d1 = d0 + 1;
                            Elem<T>::mma_m16n8k16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                            Elem<T>::mma_m16n8k16(dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3], a0, a1, a2, a3, b0_1, b1_1, dQ_tmp[d1][0], dQ_tmp[d1][1], dQ_tmp[d1][2], dQ_tmp[d1][3]);
                        }
                        if constexpr (HAS_ODD_DT) {
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            load_frag_B_trans<D8_SMEM>(b0_0, b1_0, b0_1, b1_1, s_K, kb * 16, d_base + DB_PAIRS * 16, lane);
                            int d0 = DB_PAIRS * 2;
                            Elem<T>::mma_m16n8k16(dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3], a0, a1, a2, a3, b0_0, b1_0, dQ_tmp[d0][0], dQ_tmp[d0][1], dQ_tmp[d0][2], dQ_tmp[d0][3]);
                        }
                    }
                    if constexpr (MODE == MODE_BIAS) {
                        if (use_sds_dbias_drain) {
                            const float inv_scale = 1.0f / scale;
                            const int c8_0 = lane >> 3;
                            const int c8_1 = c8_0 + 4;
                            const int c_in_8 = lane & 7;
                            float *db_tile_base = dBias_f32_opt + mask_base + static_cast<uint64_t>(k_block);
                            #pragma unroll
                            for (int step = 0; step < 8; ++step) {
                                int lr = warp * 8 + step;
                                float *db_row = db_tile_base + static_cast<uint64_t>(q_start + lr) * t_k;
                                const T *p0 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_0));
                                const T *p1 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_1));
                                atomicAdd(db_row + lane,      Elem<T>::to_f32(p0[c_in_8]) * inv_scale);
                                atomicAdd(db_row + lane + 32, Elem<T>::to_f32(p1[c_in_8]) * inv_scale);
                            }
                        }
                    }
                    __syncthreads();
                    // Stage in 2 half-passes (wh == 0 then wh == 1) through s_P+s_dS (16 KB) for 100% coalesced atomicAdds
                    float *s_dQ = reinterpret_cast<float *>(s_P);
                    constexpr int STRIDE_Q = 64;
                    for (int pass = 0; pass < 2; ++pass) {
                        if (wh == pass) {
                            int lr0 = wg * 16 + g, lr1 = lr0 + 8;
                            #pragma unroll
                            for (int dt = 0; dt < DT_HALF; ++dt) {
                                int col = dt * 8 + 2 * t;
                                s_dQ[lr0 * STRIDE_Q + col]     = dQ_tmp[dt][0];
                                s_dQ[lr0 * STRIDE_Q + col + 1] = dQ_tmp[dt][1];
                                s_dQ[lr1 * STRIDE_Q + col]     = dQ_tmp[dt][2];
                                s_dQ[lr1 * STRIDE_Q + col + 1] = dQ_tmp[dt][3];
                            }
                        }
                        __syncthreads();
                        int col_base = pass * D_HALF;
                        for (int idx = threadIdx.x; idx < BR * D_HALF; idx += THREADS) {
                            int lr = idx / D_HALF;
                            int lc = idx - lr * D_HALF;
                            int qr = q_start + lr;
                            if (qr < eff_t_q) {
                                atomicAdd(dQ_head + static_cast<int64_t>(qr) * D + col_base + lc,
                                          s_dQ[lr * STRIDE_Q + lc]);
                            }
                        }
                        __syncthreads();
                    }
                } else {
                    if constexpr (MODE == MODE_BIAS) {
                        if (use_sds_dbias_drain) {
                            const float inv_scale = 1.0f / scale;
                            const int c8_0 = lane >> 3;
                            const int c8_1 = c8_0 + 4;
                            const int c_in_8 = lane & 7;
                            float *db_tile_base = dBias_f32_opt + mask_base + static_cast<uint64_t>(k_block);
                            #pragma unroll
                            for (int step = 0; step < 8; ++step) {
                                int lr = warp * 8 + step;
                                float *db_row = db_tile_base + static_cast<uint64_t>(q_start + lr) * t_k;
                                const T *p0 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_0));
                                const T *p1 = reinterpret_cast<const T *>(smem_ptr<8>(s_dS, lr, c8_1));
                                atomicAdd(db_row + lane,      Elem<T>::to_f32(p0[c_in_8]) * inv_scale);
                                atomicAdd(db_row + lane + 32, Elem<T>::to_f32(p1[c_in_8]) * inv_scale);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (dK_opt) {
        T *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        if (k0 < static_cast<int>(t_k)) {
            T *kr = dK_head + static_cast<int64_t>(k0) * sdk.st + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT_HALF; ++dt) {
                float kv0 = dK_acc[dt][0], kv1 = dK_acc[dt][1];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = Elem<T>::unpack_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = Elem<T>::pack_u32(kv0, kv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            T *kr = dK_head + static_cast<int64_t>(k1) * sdk.st + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT_HALF; ++dt) {
                float kv0 = dK_acc[dt][2], kv1 = dK_acc[dt][3];
                uint32_t *kdst = reinterpret_cast<uint32_t *>(kr + dt * 8 + 2 * t);
                if (accumulate_dk) { float2 p = Elem<T>::unpack_u32(*kdst); kv0 += p.x; kv1 += p.y; }
                *kdst = Elem<T>::pack_u32(kv0, kv1);
            }
        }
    }
    if (dV_opt) {
        T *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        if (k0 < static_cast<int>(t_k)) {
            T *vr = dV_head + static_cast<int64_t>(k0) * sdv.st + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT_HALF; ++dt) {
                float vv0 = dV_acc[dt][0], vv1 = dV_acc[dt][1];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = Elem<T>::unpack_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = Elem<T>::pack_u32(vv0, vv1);
            }
        }
        if (k1 < static_cast<int>(t_k)) {
            T *vr = dV_head + static_cast<int64_t>(k1) * sdv.st + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT_HALF; ++dt) {
                float vv0 = dV_acc[dt][2], vv1 = dV_acc[dt][3];
                uint32_t *vdst = reinterpret_cast<uint32_t *>(vr + dt * 8 + 2 * t);
                if (accumulate_dv) { float2 p = Elem<T>::unpack_u32(*vdst); vv0 += p.x; vv1 += p.y; }
                *vdst = Elem<T>::pack_u32(vv0, vv1);
            }
        }
    }
    (void)batch;
#else
    (void)batch; (void)h_q; (void)h_kv; (void)t_q; (void)t_k; (void)scale; (void)mask;
    (void)Q; (void)sq; (void)K; (void)sk; (void)V; (void)sv; (void)dO; (void)sdo;
    (void)LSE; (void)D_row; (void)dQ_accum; (void)dK_opt; (void)sdk; (void)dV_opt; (void)sdv;
    (void)dBias_f32_opt; (void)direct_dbias; (void)accumulate_dk; (void)accumulate_dv;
    (void)accumulate_dbias; (void)total_bkv; (void)grid_b_inner; (void)bool_tile_state_opt;
#endif
}

// ============================================================================
// Register-Tiled FP32 Masked FlashAttention-2 FORWARD (BR=32, BC=32, 128 thr, D <= 128, sd==1)
// Fits in 48 KB static SMEM on ALL GPUs (SM75/80/86/89), 0 spills, high occupancy.
// ============================================================================
template<int MODE, bool WRITE_LSE>
__global__ void __launch_bounds__(128) sdpa_masked_f32_fwd_32x32_kernel(
    uint64_t h_q,
    uint64_t h_kv,
    uint64_t t_q,
    uint64_t t_k,
    int d,
    float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    float *__restrict__ O, FaMaskedSdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int THREADS = 128;

    extern __shared__ float f32_smem[];
    const int d_pad = d + 1;
    float *s_Q  = f32_smem;                     // [32, d_pad]
    float *s_KV = s_Q + BR * d_pad;             // [32, d_pad] reused for K then V
    float *s_P  = s_KV + BC * d_pad;            // [32, 33]
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_P + BR * 33)
        : nullptr;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_block = static_cast<int>(blockIdx.y) * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const float *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    float *O_head = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    auto emit_zero_block = [&]() {
        for (int idx = threadIdx.x; idx < BR * d; idx += THREADS) {
            int r = idx / d;
            int c = idx - r * d;
            int gr = q_block + r;
            if (gr < static_cast<int>(t_q)) {
                O_head[static_cast<int64_t>(gr) * so.st + c] = 0.0f;
            }
        }
        if constexpr (WRITE_LSE) {
            if (threadIdx.x < BR) {
                int gr = q_block + threadIdx.x;
                if (gr < static_cast<int>(t_q)) {
                    LSE[bh * t_q + static_cast<uint64_t>(gr)] = -INFINITY;
                }
            }
        }
    };

    if (!batch_is_active_dev(mask, b) || q_block >= eff_t_q || eff_t_k <= 0) {
        emit_zero_block();
        return;
    }

    int q_last_active = imin32(q_block + BR, eff_t_q) - 1;
    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0, int_k_hi = eff_t_k;

    if constexpr (MODE == MODE_RANGE) {
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last_active, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            emit_zero_block();
            return;
        }
        tile_start = blk_k_lo / BC;
        tile_end = (blk_k_hi + BC - 1) / BC;
        int_k_lo = last_k_lo;
        int_k_hi = first_k_hi;
    }

    // Load Q[32, d] into s_Q
    for (int idx = threadIdx.x; idx < BR * d; idx += THREADS) {
        int r = idx / d;
        int c = idx - r * d;
        int gr = q_block + r;
        s_Q[r * d_pad + c] = (gr < eff_t_q) ? Q_head[static_cast<int64_t>(gr) * sq.st + c] : 0.0f;
    }
    __syncthreads();

    int sub = threadIdx.x >> 3; // 0..15, owns rows (2*sub, 2*sub + 1)
    int tx = threadIdx.x & 7;   // 0..7
    int lr0 = sub * 2;
    int lr1 = lr0 + 1;
    int gr0 = q_block + lr0;
    int gr1 = q_block + lr1;

    int k_lo0 = 0, k_hi0 = eff_t_k, k_lo1 = 0, k_hi1 = eff_t_k;
    if constexpr (MODE == MODE_RANGE) {
        if (gr0 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, gr0, k_lo0, k_hi0);
        else { k_lo0 = 0; k_hi0 = 0; }
        if (gr1 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, gr1, k_lo1, k_hi1);
        else { k_lo1 = 0; k_hi1 = 0; }
    }

    float o0[16], o1[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        int k_start = tile * BC;

        bool bool_all_true = false;
        if constexpr (MODE == MODE_BOOL) {
            const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
            int local_any_true = 0, local_any_false = 0;
            for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                int lr = idx >> 5;
                int lc = idx & 31;
                int gr = q_block + lr;
                int gc = k_start + lc;
                uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                    ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                    : 0u;
                s_bool[idx] = mv;
                local_any_true |= (mv != 0);
                if (gr < eff_t_q) local_any_false |= (mv == 0);
            }
            if (!__syncthreads_or(local_any_true)) continue;
            bool_all_true = (!__syncthreads_or(local_any_false)) && (k_start + BC <= eff_t_k);
        }

        // Load K[32, d] into s_KV
        for (int idx = threadIdx.x; idx < BC * d; idx += THREADS) {
            int r = idx / d;
            int c = idx - r * d;
            int gk = k_start + r;
            s_KV[r * d_pad + c] = (gk < eff_t_k) ? K_head[static_cast<int64_t>(gk) * sk.st + c] : 0.0f;
        }
        __syncthreads();

        // 2x4 register-tiled S = Q @ K^T
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int cbase = tx * 4;
        const float *qrow0 = s_Q + lr0 * d_pad;
        const float *qrow1 = s_Q + lr1 * d_pad;
        const float *krow0 = s_KV + (cbase + 0) * d_pad;
        const float *krow1 = s_KV + (cbase + 1) * d_pad;
        const float *krow2 = s_KV + (cbase + 2) * d_pad;
        const float *krow3 = s_KV + (cbase + 3) * d_pad;
        for (int kk = 0; kk < d; ++kk) {
            float qa = qrow0[kk], qb = qrow1[kk];
            float k0 = krow0[kk], k1 = krow1[kk], k2 = krow2[kk], k3 = krow3[kk];
            s0[0] = fmaf(qa, k0, s0[0]); s0[1] = fmaf(qa, k1, s0[1]);
            s0[2] = fmaf(qa, k2, s0[2]); s0[3] = fmaf(qa, k3, s0[3]);
            s1[0] = fmaf(qb, k0, s1[0]); s1[1] = fmaf(qb, k1, s1[1]);
            s1[2] = fmaf(qb, k2, s1[2]); s1[3] = fmaf(qb, k3, s1[3]);
        }

        bool is_interior = false;
        if constexpr (MODE == MODE_RANGE) {
            is_interior = (q_block + BR <= eff_t_q)
                       && (k_start >= int_k_lo) && (k_start + BC <= int_k_hi)
                       && (k_start + BC <= eff_t_k);
        } else if constexpr (MODE == MODE_BOOL) {
            is_interior = bool_all_true;
        }

        float rm0 = -INFINITY, rm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gc = k_start + cbase + j;
            if (is_interior) {
                s0[j] *= scale;
                s1[j] *= scale;
            } else if constexpr (MODE == MODE_RANGE) {
                s0[j] = (gc >= k_lo0 && gc < k_hi0) ? (s0[j] * scale) : -INFINITY;
                s1[j] = (gc >= k_lo1 && gc < k_hi1) ? (s1[j] * scale) : -INFINITY;
            } else if constexpr (MODE == MODE_BOOL) {
                s0[j] = s_bool[(lr0 << 5) + cbase + j] ? (s0[j] * scale) : -INFINITY;
                s1[j] = s_bool[(lr1 << 5) + cbase + j] ? (s1[j] * scale) : -INFINITY;
            } else {
                if (gr0 < eff_t_q && gc < eff_t_k) {
                    float bv = load_bias_at(mask, mask_base + static_cast<uint64_t>(gr0) * t_k + static_cast<uint64_t>(gc));
                    s0[j] = (bv == -INFINITY) ? -INFINITY : fmaf(s0[j], scale, bv);
                } else {
                    s0[j] = -INFINITY;
                }
                if (gr1 < eff_t_q && gc < eff_t_k) {
                    float bv = load_bias_at(mask, mask_base + static_cast<uint64_t>(gr1) * t_k + static_cast<uint64_t>(gc));
                    s1[j] = (bv == -INFINITY) ? -INFINITY : fmaf(s1[j], scale, bv);
                } else {
                    s1[j] = -INFINITY;
                }
            }
            rm0 = fmaxf(rm0, s0[j]);
            rm1 = fmaxf(rm1, s1[j]);
        }
        rm0 = oct_max(rm0);
        rm1 = oct_max(rm1);

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        bool fin0 = isfinite(m0_new), fin1 = isfinite(m1_new);
        float a0 = (isfinite(m0) && fin0) ? expf(m0 - m0_new) : 0.0f;
        float a1 = (isfinite(m1) && fin1) ? expf(m1 - m1_new) : 0.0f;
        l0 *= a0;
        l1 *= a1;
        for (int j = 0; j < 16; ++j) {
            if (tx + j * 8 < d) {
                o0[j] *= a0;
                o1[j] *= a1;
            }
        }

        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float p0 = (fin0 && s0[j] != -INFINITY) ? expf(s0[j] - m0_new) : 0.0f;
            float p1 = (fin1 && s1[j] != -INFINITY) ? expf(s1[j] - m1_new) : 0.0f;
            s_P[lr0 * 33 + cbase + j] = p0;
            s_P[lr1 * 33 + cbase + j] = p1;
            ps0 += p0;
            ps1 += p1;
        }
        l0 += oct_sum(ps0);
        l1 += oct_sum(ps1);
        m0 = m0_new;
        m1 = m1_new;

        __syncthreads();
        // Load V[32, d] into s_KV
        for (int idx = threadIdx.x; idx < BC * d; idx += THREADS) {
            int r = idx / d;
            int c = idx - r * d;
            int gk = k_start + r;
            s_KV[r * d_pad + c] = (gk < eff_t_k) ? V_head[static_cast<int64_t>(gk) * sv.st + c] : 0.0f;
        }
        __syncthreads();

        // O += P @ V
        int c_limit = imin32(BC, eff_t_k - k_start);
        for (int cc = 0; cc < c_limit; ++cc) {
            float p0 = s_P[lr0 * 33 + cc];
            float p1 = s_P[lr1 * 33 + cc];
            const float *vrow = s_KV + cc * d_pad;
            for (int j = 0; tx + j * 8 < d; ++j) {
                float vv = vrow[tx + j * 8];
                o0[j] = fmaf(p0, vv, o0[j]);
                o1[j] = fmaf(p1, vv, o1[j]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f && isfinite(m0)) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f && isfinite(m1)) ? (1.0f / l1) : 0.0f;
    if (gr0 < static_cast<int>(t_q)) {
        float *out0 = O_head + static_cast<int64_t>(gr0) * so.st;
        for (int j = 0; tx + j * 8 < d; ++j) {
            out0[tx + j * 8] = o0[j] * inv_l0;
        }
        if constexpr (WRITE_LSE) {
            if (tx == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(gr0)] =
                    (l0 > 0.0f && isfinite(m0)) ? (m0 + logf(l0)) : -INFINITY;
            }
        }
    }
    if (gr1 < static_cast<int>(t_q)) {
        float *out1 = O_head + static_cast<int64_t>(gr1) * so.st;
        for (int j = 0; tx + j * 8 < d; ++j) {
            out1[tx + j * 8] = o1[j] * inv_l1;
        }
        if constexpr (WRITE_LSE) {
            if (tx == 0) {
                LSE[bh * t_q + static_cast<uint64_t>(gr1)] =
                    (l1 > 0.0f && isfinite(m1)) ? (m1 + logf(l1)) : -INFINITY;
            }
        }
    }
}

// ============================================================================
// Register-Tiled FP32 Fused 5-Matmul Backward (BC=32, BR=32, 128 thr, D <= 128, sd==1)
// ============================================================================
template<int MODE>
__global__ void __launch_bounds__(128) sdpa_masked_f32_bwd_fused_32x32_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    const float *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_accum,
    float *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    float *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    float *__restrict__ dBias_f32_opt,
    int direct_dbias,
    int accumulate_dk, int accumulate_dv, int accumulate_dbias,
    uint64_t total_bkv)
{
    constexpr int BC = 32, BR = 32, THREADS = 128;
    const int d_pad = d + 1;
    extern __shared__ float f32_smem[];
    // For D<=64: s_K, s_V, s_Q_or_dO all fit; to fit D<=128 in 48KB, hold s_K + s_V (33KB),
    // and stream s_Q / s_dO via a single s_tmp [32, d_pad]? Even better: s_K[32, d_pad] + s_V[32, d_pad]
    // + s_Q[32, d_pad] + s_dO[32, d_pad] = 4*32*65*4 = 33.3KB for D=64, 66KB for D=128 (opt-in SMEM!).
    // Wait: reuse s_buf0 for Q/dO -> only 3*32*d_pad + 2*32*33: for D=128 = 49.5 + 8.5 = 58KB.
    // Let's keep s_K, s_V, s_Q, s_dO, s_P, s_dS for full reuse (<= 75 KB on D=128, 42 KB on D=64)!
    float *s_K    = f32_smem;
    float *s_V    = s_K  + BC * d_pad;
    float *s_Q    = s_V  + BC * d_pad;
    float *s_dO   = s_Q  + BR * d_pad;
    float *s_P    = s_dO + BR * d_pad;          // [32, 33]
    float *s_dS   = s_P  + BR * 33;             // [32, 33]
    float *s_lse  = s_dS + BR * 33;             // [32]
    float *s_drow = s_lse + BR;                 // [32]
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_drow + BR)
        : nullptr;

    uint64_t bkv = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                 + static_cast<uint64_t>(blockIdx.x);
    if (bkv >= total_bkv) return;
    int k_tile_idx = static_cast<int>(blockIdx.y);
    int k_block = k_tile_idx * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    int sub = threadIdx.x >> 3; // 0..15 (owns 2 rows!)
    int tx = threadIdx.x & 7;   // 0..7
    int lr0 = sub * 2;
    int lr1 = lr0 + 1;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dk0[16], dk1[16], dv0[16], dv1[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { dk0[j] = 0.0f; dk1[j] = 0.0f; dv0[j] = 0.0f; dv1[j] = 0.0f; }

    int q_tile_start = 0;
    int q_tile_end = (eff_t_q + BR - 1) / BR;
    int int_q_lo = 0, int_q_hi = eff_t_q;
    bool block_active = batch_is_active_dev(mask, b) && (k_block < eff_t_k) && (eff_t_q > 0);

    if (block_active && MODE == MODE_RANGE) {
        int k_last = imin32(k_block + BC, eff_t_k) - 1;
        int blk_q_lo = 0, first_q_hi = 0, last_q_lo = 0, blk_q_hi = 0;
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_block, blk_q_lo, first_q_hi);
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_last, last_q_lo, blk_q_hi);
        if (blk_q_lo >= blk_q_hi) {
            block_active = false;
        } else {
            q_tile_start = blk_q_lo / BR;
            q_tile_end = (blk_q_hi + BR - 1) / BR;
            int_q_lo = last_q_lo;
            int_q_hi = first_q_hi;
        }
    }

    int num_active_q = block_active ? (q_tile_end - q_tile_start) : 0;
    if (num_active_q > 0) {
        const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
        const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
        for (int idx = threadIdx.x; idx < BC * d; idx += THREADS) {
            int r = idx / d, c = idx - r * d;
            int gk = k_block + r;
            s_K[r * d_pad + c] = (gk < eff_t_k) ? K_head[static_cast<int64_t>(gk) * sk.st + c] : 0.0f;
            s_V[r * d_pad + c] = (gk < eff_t_k) ? V_head[static_cast<int64_t>(gk) * sv.st + c] : 0.0f;
        }
        __syncthreads();

        const int q_tile_off = k_tile_idx % num_active_q;
        auto q_start_of = [&](int it) __attribute__((always_inline)) {
            int rel = it + q_tile_off;
            if (rel >= num_active_q) rel -= num_active_q;
            return (q_tile_start + rel) * BR;
        };

        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const float *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const float *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            float *dQ_head = dQ_accum ? (dQ_accum + (bh * t_q) * static_cast<uint64_t>(d)) : nullptr;
            const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

            for (int iter = 0; iter < num_active_q; ++iter) {
                int q_start = q_start_of(iter);
                bool bool_all_true = false;
                if constexpr (MODE == MODE_BOOL) {
                    const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                    int local_any_true = 0, local_any_false = 0;
                    for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                        int lr = idx >> 5, lc = idx & 31;
                        int gr = q_start + lr, gc = k_block + lc;
                        uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                            ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                            : 0u;
                        s_bool[idx] = mv;
                        local_any_true |= (mv != 0);
                        if (gr < eff_t_q && gc < eff_t_k) local_any_false |= (mv == 0);
                    }
                    if (!__syncthreads_or(local_any_true)) continue;
                    bool_all_true = (!__syncthreads_or(local_any_false)) && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                }

                for (int idx = threadIdx.x; idx < BR * d; idx += THREADS) {
                    int r = idx / d, c = idx - r * d;
                    int gr = q_start + r;
                    s_Q[r * d_pad + c]  = (gr < eff_t_q) ? Q_head[static_cast<int64_t>(gr) * sq.st + c] : 0.0f;
                    s_dO[r * d_pad + c] = (gr < eff_t_q) ? dO_head[static_cast<int64_t>(gr) * sdo.st + c] : 0.0f;
                }
                if (threadIdx.x < BR) {
                    int gr = q_start + threadIdx.x;
                    s_lse[threadIdx.x]  = (gr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(gr)] : -INFINITY;
                    s_drow[threadIdx.x] = (gr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(gr)] : 0.0f;
                }
                __syncthreads();

                int gr0 = q_start + lr0, gr1 = q_start + lr1;
                int cbase = tx * 4;
                float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
                float dp0[4] = {0, 0, 0, 0}, dp1[4] = {0, 0, 0, 0};
                const float *qrow0 = s_Q + lr0 * d_pad, *qrow1 = s_Q + lr1 * d_pad;
                const float *dor0  = s_dO + lr0 * d_pad, *dor1 = s_dO + lr1 * d_pad;
                const float *kr0 = s_K + (cbase + 0) * d_pad, *kr1 = s_K + (cbase + 1) * d_pad;
                const float *kr2 = s_K + (cbase + 2) * d_pad, *kr3 = s_K + (cbase + 3) * d_pad;
                const float *vr0 = s_V + (cbase + 0) * d_pad, *vr1 = s_V + (cbase + 1) * d_pad;
                const float *vr2 = s_V + (cbase + 2) * d_pad, *vr3 = s_V + (cbase + 3) * d_pad;
                for (int kk = 0; kk < d; ++kk) {
                    float qa = qrow0[kk], qb = qrow1[kk];
                    float k0 = kr0[kk], k1 = kr1[kk], k2 = kr2[kk], k3 = kr3[kk];
                    s0[0] = fmaf(qa, k0, s0[0]); s0[1] = fmaf(qa, k1, s0[1]);
                    s0[2] = fmaf(qa, k2, s0[2]); s0[3] = fmaf(qa, k3, s0[3]);
                    s1[0] = fmaf(qb, k0, s1[0]); s1[1] = fmaf(qb, k1, s1[1]);
                    s1[2] = fmaf(qb, k2, s1[2]); s1[3] = fmaf(qb, k3, s1[3]);
                    float da = dor0[kk], db = dor1[kk];
                    float v0 = vr0[kk], v1 = vr1[kk], v2 = vr2[kk], v3 = vr3[kk];
                    dp0[0] = fmaf(da, v0, dp0[0]); dp0[1] = fmaf(da, v1, dp0[1]);
                    dp0[2] = fmaf(da, v2, dp0[2]); dp0[3] = fmaf(da, v3, dp0[3]);
                    dp1[0] = fmaf(db, v0, dp1[0]); dp1[1] = fmaf(db, v1, dp1[1]);
                    dp1[2] = fmaf(db, v2, dp1[2]); dp1[3] = fmaf(db, v3, dp1[3]);
                }

                float lse0 = s_lse[lr0], lse1 = s_lse[lr1];
                bool fin0 = isfinite(lse0), fin1 = isfinite(lse1);
                float dr0 = s_drow[lr0], dr1 = s_drow[lr1];
                bool is_interior = false;
                if constexpr (MODE == MODE_RANGE) {
                    is_interior = (q_start >= int_q_lo) && (q_start + BR <= int_q_hi)
                               && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                } else if constexpr (MODE == MODE_BOOL) {
                    is_interior = bool_all_true;
                }
                int rlo0 = 0, rhi0 = 0, rlo1 = 0, rhi1 = 0;
                if constexpr (MODE == MODE_RANGE) {
                    if (!is_interior) {
                        if (gr0 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, gr0, rlo0, rhi0);
                        if (gr1 < eff_t_q) row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, gr1, rlo1, rhi1);
                    }
                }

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int gc = k_block + cbase + j;
                    float p0 = 0.0f, p1 = 0.0f;
                    if (is_interior) {
                        if (fin0) p0 = expf(fmaf(s0[j], scale, -lse0));
                        if (fin1) p1 = expf(fmaf(s1[j], scale, -lse1));
                    } else if constexpr (MODE == MODE_RANGE) {
                        if (fin0 && gc >= rlo0 && gc < rhi0) p0 = expf(fmaf(s0[j], scale, -lse0));
                        if (fin1 && gc >= rlo1 && gc < rhi1) p1 = expf(fmaf(s1[j], scale, -lse1));
                    } else if constexpr (MODE == MODE_BOOL) {
                        if (fin0 && s_bool[(lr0 << 5) + cbase + j]) p0 = expf(fmaf(s0[j], scale, -lse0));
                        if (fin1 && s_bool[(lr1 << 5) + cbase + j]) p1 = expf(fmaf(s1[j], scale, -lse1));
                    } else {
                        if (fin0 && gr0 < eff_t_q && gc < eff_t_k) {
                            float bv = load_bias_at(mask, mask_base + static_cast<uint64_t>(gr0) * t_k + static_cast<uint64_t>(gc));
                            if (bv != -INFINITY) p0 = expf(fmaf(s0[j], scale, bv - lse0));
                        }
                        if (fin1 && gr1 < eff_t_q && gc < eff_t_k) {
                            float bv = load_bias_at(mask, mask_base + static_cast<uint64_t>(gr1) * t_k + static_cast<uint64_t>(gc));
                            if (bv != -INFINITY) p1 = expf(fmaf(s1[j], scale, bv - lse1));
                        }
                    }
                    float du0 = p0 * (dp0[j] - dr0);
                    float du1 = p1 * (dp1[j] - dr1);
                    if constexpr (MODE == MODE_BIAS) {
                        if (dBias_f32_opt && gc < eff_t_k) {
                            if (gr0 < eff_t_q) {
                                uint64_t idx = mask_base + static_cast<uint64_t>(gr0) * t_k + static_cast<uint64_t>(gc);
                                if (direct_dbias) {
                                    if (accumulate_dbias) dBias_f32_opt[idx] += du0;
                                    else dBias_f32_opt[idx] = du0;
                                } else {
                                    atomicAdd(dBias_f32_opt + idx, du0);
                                }
                            }
                            if (gr1 < eff_t_q) {
                                uint64_t idx = mask_base + static_cast<uint64_t>(gr1) * t_k + static_cast<uint64_t>(gc);
                                if (direct_dbias) {
                                    if (accumulate_dbias) dBias_f32_opt[idx] += du1;
                                    else dBias_f32_opt[idx] = du1;
                                } else {
                                    atomicAdd(dBias_f32_opt + idx, du1);
                                }
                            }
                        }
                    }
                    s_P[lr0 * 33 + cbase + j]  = p0;
                    s_P[lr1 * 33 + cbase + j]  = p1;
                    s_dS[lr0 * 33 + cbase + j] = du0 * scale;
                    s_dS[lr1 * 33 + cbase + j] = du1 * scale;
                }
                __syncthreads();

                int r_limit = imin32(BR, eff_t_q - q_start);
                int c_limit = imin32(BC, eff_t_k - k_block);

                // dQ_accum += s_dS @ s_K (subwarp owns Q rows lr0, lr1; tx owns d = tx + j*8)
                if (dQ_head) {
                    float dq0[16], dq1[16];
                    for (int j = 0; tx + j * 8 < d; ++j) { dq0[j] = 0.0f; dq1[j] = 0.0f; }
                    for (int cc = 0; cc < c_limit; ++cc) {
                        float ds0 = s_dS[lr0 * 33 + cc];
                        float ds1 = s_dS[lr1 * 33 + cc];
                        const float *krow = s_K + cc * d_pad;
                        for (int j = 0; tx + j * 8 < d; ++j) {
                            float kv = krow[tx + j * 8];
                            dq0[j] = fmaf(ds0, kv, dq0[j]);
                            dq1[j] = fmaf(ds1, kv, dq1[j]);
                        }
                    }
                    if (gr0 < eff_t_q) {
                        float *dst = dQ_head + static_cast<int64_t>(gr0) * d;
                        for (int j = 0; tx + j * 8 < d; ++j) atomicAdd(dst + tx + j * 8, dq0[j]);
                    }
                    if (gr1 < eff_t_q) {
                        float *dst = dQ_head + static_cast<int64_t>(gr1) * d;
                        for (int j = 0; tx + j * 8 < d; ++j) atomicAdd(dst + tx + j * 8, dq1[j]);
                    }
                }

                // dV_acc += s_P^T @ s_dO; dK_acc += s_dS^T @ s_Q (subwarp owns K rows lr0, lr1!)
                if (dV_opt || dK_opt) {
                    for (int rr = 0; rr < r_limit; ++rr) {
                        float p0 = s_P[rr * 33 + lr0];
                        float p1 = s_P[rr * 33 + lr1];
                        float ds0 = s_dS[rr * 33 + lr0];
                        float ds1 = s_dS[rr * 33 + lr1];
                        const float *dor = s_dO + rr * d_pad;
                        const float *qr  = s_Q  + rr * d_pad;
                        for (int j = 0; tx + j * 8 < d; ++j) {
                            int dd = tx + j * 8;
                            if (dV_opt) {
                                float dov = dor[dd];
                                dv0[j] = fmaf(p0, dov, dv0[j]);
                                dv1[j] = fmaf(p1, dov, dv1[j]);
                            }
                            if (dK_opt) {
                                float qv = qr[dd];
                                dk0[j] = fmaf(ds0, qv, dk0[j]);
                                dk1[j] = fmaf(ds1, qv, dk1[j]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    int gk0 = k_block + lr0, gk1 = k_block + lr1;
    if (dK_opt) {
        float *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        if (gk0 < static_cast<int>(t_k)) {
            float *dst = dK_head + static_cast<int64_t>(gk0) * sdk.st;
            for (int j = 0; tx + j * 8 < d; ++j) {
                if (accumulate_dk) dst[tx + j * 8] += dk0[j];
                else dst[tx + j * 8] = dk0[j];
            }
        }
        if (gk1 < static_cast<int>(t_k)) {
            float *dst = dK_head + static_cast<int64_t>(gk1) * sdk.st;
            for (int j = 0; tx + j * 8 < d; ++j) {
                if (accumulate_dk) dst[tx + j * 8] += dk1[j];
                else dst[tx + j * 8] = dk1[j];
            }
        }
    }
    if (dV_opt) {
        float *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        if (gk0 < static_cast<int>(t_k)) {
            float *dst = dV_head + static_cast<int64_t>(gk0) * sdv.st;
            for (int j = 0; tx + j * 8 < d; ++j) {
                if (accumulate_dv) dst[tx + j * 8] += dv0[j];
                else dst[tx + j * 8] = dv0[j];
            }
        }
        if (gk1 < static_cast<int>(t_k)) {
            float *dst = dV_head + static_cast<int64_t>(gk1) * sdv.st;
            for (int j = 0; tx + j * 8 < d; ++j) {
                if (accumulate_dv) dst[tx + j * 8] += dv1[j];
                else dst[tx + j * 8] = dv1[j];
            }
        }
    }
}

// ============================================================================
// Compile-Time-D Register-Tiled FP32 FlashAttention-2 Forward & Zero-Atomic
// Backward (D in {32, 64, 96, 128}, sd == 1, 0-byte stack frame, LDS.128)
// ============================================================================

template<int D>
struct F32FastTraits {
    static constexpr int BR_FWD   = (D <= 64) ? 64 : 32;
    static constexpr int BC_FWD   = 32;
    static constexpr int BC_DKDV  = (D <= 64) ? 64 : 32;
    static constexpr int BR_DKDV  = 32;
    static constexpr int BR_DQ    = (D <= 64) ? 64 : 32;
    static constexpr int BC_DQ    = 32;
    static constexpr int D_STRIDE = D + 4; // % 32 == 4 -> 0 bank conflicts for LDS.128
    static constexpr int VEC4     = D >> 5;
    static constexpr int D_PER_TX = D >> 3;
};

template<int ROWS, int D, int D_STRIDE, int THREADS>
__device__ __forceinline__ void load_tile_f32(
    float *smem,
    const float *gmem_head,
    int64_t stride_t,
    int row_start,
    int max_rows)
{
    bool aligned4 = ((stride_t & 3) == 0) && ((reinterpret_cast<uintptr_t>(gmem_head) & 15ULL) == 0);
    if (aligned4) {
        constexpr int D4 = D >> 2;
        constexpr int TOTAL4 = ROWS * D4;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL4; idx += THREADS) {
            int r = idx / D4;
            int c4 = idx - r * D4;
            int gr = row_start + r;
            float4 v = (gr < max_rows)
                ? *reinterpret_cast<const float4 *>(
                      gmem_head + static_cast<int64_t>(gr) * stride_t + (c4 << 2))
                : z4;
            *reinterpret_cast<float4 *>(smem + r * D_STRIDE + (c4 << 2)) = v;
        }
    } else {
        constexpr int TOTAL = ROWS * D;
        for (int idx = threadIdx.x; idx < TOTAL; idx += THREADS) {
            int r = idx / D;
            int c = idx - r * D;
            int gr = row_start + r;
            smem[r * D_STRIDE + c] =
                (gr < max_rows) ? gmem_head[static_cast<int64_t>(gr) * stride_t + c] : 0.0f;
        }
    }
}

template<int RM, int VEC4>
__device__ __forceinline__ void store_tile_f32(
    float *gmem_head,
    int64_t stride_t,
    int row_base,
    int max_rows,
    int sub,
    int tx,
    const float acc[RM][VEC4 * 4],
    int accumulate)
{
    bool aligned4 = ((stride_t & 3) == 0) && ((reinterpret_cast<uintptr_t>(gmem_head) & 15ULL) == 0);
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        int gr = row_base + sub + m * 16;
        if (gr < max_rows) {
            float *dst = gmem_head + static_cast<int64_t>(gr) * stride_t;
            if (aligned4) {
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    int off = p * 32 + (tx << 2);
                    float4 val = make_float4(
                        acc[m][p * 4 + 0], acc[m][p * 4 + 1], acc[m][p * 4 + 2], acc[m][p * 4 + 3]);
                    if (accumulate) {
                        float4 cur = *reinterpret_cast<const float4 *>(dst + off);
                        val.x += cur.x; val.y += cur.y; val.z += cur.z; val.w += cur.w;
                    }
                    *reinterpret_cast<float4 *>(dst + off) = val;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    int off = p * 32 + (tx << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (accumulate) dst[off + j] += acc[m][p * 4 + j];
                        else dst[off + j] = acc[m][p * 4 + j];
                    }
                }
            }
        }
    }
}

template<int D, int MODE, bool WRITE_LSE>
__global__ void __launch_bounds__(128) sdpa_masked_f32_fwd_fast_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    float *__restrict__ O, FaMaskedSdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
    constexpr int BR = F32FastTraits<D>::BR_FWD;
    constexpr int BC = F32FastTraits<D>::BC_FWD;
    constexpr int RM = BR / 16;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    constexpr int VEC4 = F32FastTraits<D>::VEC4;
    constexpr int THREADS = 128;

    extern __shared__ float smem[];
    float *s_Q  = smem;                           // [BR, D_STRIDE]
    float *s_KV = s_Q  + BR * D_STRIDE;           // [BC, D_STRIDE]
    float *s_P  = s_KV + BC * D_STRIDE;           // [BR, 33]
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_P + BR * 33)
        : nullptr;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_block = static_cast<int>(blockIdx.y) * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const float *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    float *O_head       = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    int sub = threadIdx.x >> 3; // 0..15
    int tx  = threadIdx.x & 7;  // 0..7

    float o[RM][VEC4 * 4];
    float m_val[RM], l_val[RM];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        m_val[m] = -INFINITY;
        l_val[m] = 0.0f;
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) o[m][j] = 0.0f;
    }

    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0, int_k_hi = eff_t_k;
    bool block_active = batch_is_active_dev(mask, b) && (q_block < eff_t_q) && (eff_t_k > 0);

    if (block_active && MODE == MODE_RANGE) {
        int q_last = imin32(q_block + BR, eff_t_q) - 1;
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            block_active = false;
        } else {
            tile_start = blk_k_lo / BC;
            tile_end = (blk_k_hi + BC - 1) / BC;
            int_k_lo = last_k_lo;
            int_k_hi = first_k_hi;
        }
    }

    if (block_active) {
        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_block, eff_t_q);
        __syncthreads();

        int k_lo[RM], k_hi[RM];
        #pragma unroll
        for (int m = 0; m < RM; ++m) {
            int gr = q_block + sub + m * 16;
            if constexpr (MODE == MODE_RANGE) {
                if (gr < eff_t_q) {
                    row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                       gr, k_lo[m], k_hi[m]);
                } else {
                    k_lo[m] = 0;
                    k_hi[m] = 0;
                }
            } else {
                k_lo[m] = 0;
                k_hi[m] = eff_t_k;
            }
        }

        const float scale_log2 = scale * LOG2E_F;
        const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

        for (int tile = tile_start; tile < tile_end; ++tile) {
            int k_start = tile * BC;

            bool bool_all_true = false;
            if constexpr (MODE == MODE_BOOL) {
                const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                int local_any_true = 0, local_any_false = 0;
                #pragma unroll
                for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                    int lr = idx >> 5;
                    int lc = idx & 31;
                    int gr = q_block + lr;
                    int gc = k_start + lc;
                    uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                        ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                        : 0u;
                    s_bool[idx] = mv;
                    local_any_true |= (mv != 0);
                    if (gr < eff_t_q) local_any_false |= (mv == 0);
                }
                if (!__syncthreads_or(local_any_true)) continue;
                bool_all_true = (!__syncthreads_or(local_any_false)) && (k_start + BC <= eff_t_k);
            }

            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_KV, K_head, sk.st, k_start, eff_t_k);
            __syncthreads();

            float s[RM][4];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                s[m][0] = 0.0f; s[m][1] = 0.0f; s[m][2] = 0.0f; s[m][3] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 qv[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    qv[m] = *reinterpret_cast<const float4 *>(s_Q + (sub + m * 16) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float4 kv = *reinterpret_cast<const float4 *>(s_KV + (tx + n * 8) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        s[m][n] = fmaf(qv[m].x, kv.x, s[m][n]);
                        s[m][n] = fmaf(qv[m].y, kv.y, s[m][n]);
                        s[m][n] = fmaf(qv[m].z, kv.z, s[m][n]);
                        s[m][n] = fmaf(qv[m].w, kv.w, s[m][n]);
                    }
                }
            }

            bool is_interior = false;
            if constexpr (MODE == MODE_RANGE) {
                is_interior = (q_block + BR <= eff_t_q)
                           && (k_start >= int_k_lo) && (k_start + BC <= int_k_hi)
                           && (k_start + BC <= eff_t_k);
            } else if constexpr (MODE == MODE_BOOL) {
                is_interior = bool_all_true;
            }

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int lr = sub + m * 16;
                int gr = q_block + lr;
                float rm = -INFINITY;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int lc = tx + n * 8;
                    int gc = k_start + lc;
                    if (is_interior) {
                        s[m][n] *= scale_log2;
                    } else if constexpr (MODE == MODE_RANGE) {
                        s[m][n] = (gc >= k_lo[m] && gc < k_hi[m]) ? (s[m][n] * scale_log2) : -INFINITY;
                    } else if constexpr (MODE == MODE_BOOL) {
                        s[m][n] = s_bool[(lr << 5) + lc] ? (s[m][n] * scale_log2) : -INFINITY;
                    } else {
                        if (gr < eff_t_q && gc < eff_t_k) {
                            float bv = load_bias_at(
                                mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                            s[m][n] = (bv == -INFINITY) ? -INFINITY : fmaf(s[m][n], scale_log2, bv * LOG2E_F);
                        } else {
                            s[m][n] = -INFINITY;
                        }
                    }
                    rm = fmaxf(rm, s[m][n]);
                }
                rm = oct_max(rm);
                float m_new = fmaxf(m_val[m], rm);
                bool fin = isfinite(m_new);
                float alpha = (isfinite(m_val[m]) && fin) ? exp2f(m_val[m] - m_new) : 0.0f;
                l_val[m] *= alpha;
                #pragma unroll
                for (int j = 0; j < VEC4 * 4; ++j) o[m][j] *= alpha;
                float ps = 0.0f;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float pv = (fin && s[m][n] != -INFINITY) ? exp2f(s[m][n] - m_new) : 0.0f;
                    s_P[lr * 33 + tx + n * 8] = pv;
                    ps += pv;
                }
                l_val[m] += oct_sum(ps);
                m_val[m] = m_new;
            }

            __syncthreads();
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_KV, V_head, sv.st, k_start, eff_t_k);
            __syncthreads();

            int c_limit = imin32(BC, eff_t_k - k_start);
            for (int cc = 0; cc < c_limit; ++cc) {
                float pv[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) pv[m] = s_P[(sub + m * 16) * 33 + cc];
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    float4 v4 = *reinterpret_cast<const float4 *>(s_KV + cc * D_STRIDE + p * 32 + (tx << 2));
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        o[m][p * 4 + 0] = fmaf(pv[m], v4.x, o[m][p * 4 + 0]);
                        o[m][p * 4 + 1] = fmaf(pv[m], v4.y, o[m][p * 4 + 1]);
                        o[m][p * 4 + 2] = fmaf(pv[m], v4.z, o[m][p * 4 + 2]);
                        o[m][p * 4 + 3] = fmaf(pv[m], v4.w, o[m][p * 4 + 3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        float inv_l = (l_val[m] > 0.0f && isfinite(m_val[m])) ? (1.0f / l_val[m]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) o[m][j] *= inv_l;
        if constexpr (WRITE_LSE) {
            int gr = q_block + sub + m * 16;
            if (tx == 0 && gr < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(gr)] =
                    (l_val[m] > 0.0f && isfinite(m_val[m])) ? ((m_val[m] + log2f(l_val[m])) * LN2_F) : -INFINITY;
            }
        }
    }
    store_tile_f32<RM, VEC4>(O_head, so.st, q_block, static_cast<int>(t_q), sub, tx, o, 0);
}

template<int D, int MODE>
__global__ void __launch_bounds__(128) sdpa_masked_f32_bwd_dkdv_fast_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    const float *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    float *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t total_bkv)
{
    constexpr int BC = F32FastTraits<D>::BC_DKDV;
    constexpr int BR = F32FastTraits<D>::BR_DKDV;
    constexpr int RM = BC / 16;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    constexpr int MAT_STRIDE = BC + 4;
    constexpr int VEC4 = F32FastTraits<D>::VEC4;
    constexpr int THREADS = 128;

    extern __shared__ float smem[];
    float *s_K    = smem;                          // [BC, D_STRIDE]
    float *s_V    = s_K   + BC * D_STRIDE;         // [BC, D_STRIDE]
    float *s_Q    = s_V   + BC * D_STRIDE;         // [BR, D_STRIDE]
    float *s_dO   = s_Q   + BR * D_STRIDE;         // [BR, D_STRIDE]
    float *s_mat  = s_dO  + BR * D_STRIDE;         // [BR, MAT_STRIDE]
    float *s_lse  = s_mat + BR * MAT_STRIDE;       // [BR]
    float *s_drow = s_lse + BR;                    // [BR]
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_drow + BR)
        : nullptr;

    uint64_t bkv = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                 + static_cast<uint64_t>(blockIdx.x);
    if (bkv >= total_bkv) return;
    int k_block = static_cast<int>(blockIdx.y) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    int sub = threadIdx.x >> 3; // 0..15 (owns RM key rows: sub + m*16)
    int tx  = threadIdx.x & 7;  // 0..7  (owns 4 query rows: tx + n*8; or VEC4*4 D cols)

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dk[RM][VEC4 * 4];
    float dv[RM][VEC4 * 4];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) {
            dk[m][j] = 0.0f;
            dv[m][j] = 0.0f;
        }
    }

    int q_tile_start = 0;
    int q_tile_end = (eff_t_q + BR - 1) / BR;
    int int_q_lo = 0, int_q_hi = eff_t_q;
    bool block_active = batch_is_active_dev(mask, b) && (k_block < eff_t_k) && (eff_t_q > 0);

    if (block_active && MODE == MODE_RANGE) {
        int k_last = imin32(k_block + BC, eff_t_k) - 1;
        int blk_q_lo = 0, first_q_hi = 0, last_q_lo = 0, blk_q_hi = 0;
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_block, blk_q_lo, first_q_hi);
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_last, last_q_lo, blk_q_hi);
        if (blk_q_lo >= blk_q_hi) {
            block_active = false;
        } else {
            q_tile_start = blk_q_lo / BR;
            q_tile_end = (blk_q_hi + BR - 1) / BR;
            int_q_lo = last_q_lo;
            int_q_hi = first_q_hi;
        }
    }

    if (block_active) {
        const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
        const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
        load_tile_f32<BC, D, D_STRIDE, THREADS>(s_K, K_head, sk.st, k_block, eff_t_k);
        if (dK_opt) {
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_V, V_head, sv.st, k_block, eff_t_k);
        }
        __syncthreads();

        const float scale_log2 = scale * LOG2E_F;
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const float *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const float *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

            for (int qt = q_tile_start; qt < q_tile_end; ++qt) {
                int q_start = qt * BR;

                bool bool_all_true = false;
                if constexpr (MODE == MODE_BOOL) {
                    const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                    int local_any_true = 0, local_any_false = 0;
                    #pragma unroll
                    for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                        int lr = idx / BC;
                        int lc = idx - lr * BC;
                        int gr = q_start + lr;
                        int gc = k_block + lc;
                        uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                            ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                            : 0u;
                        s_bool[idx] = mv;
                        local_any_true |= (mv != 0);
                        if (gr < eff_t_q && gc < eff_t_k) local_any_false |= (mv == 0);
                    }
                    if (!__syncthreads_or(local_any_true)) continue;
                    bool_all_true = (!__syncthreads_or(local_any_false))
                                 && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                }

                load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                load_tile_f32<BR, D, D_STRIDE, THREADS>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                if (threadIdx.x < BR) {
                    int gr = q_start + threadIdx.x;
                    float lv = (gr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(gr)] : -INFINITY;
                    s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
                    s_drow[threadIdx.x] = (gr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(gr)] : 0.0f;
                }
                __syncthreads();

                // 1. S = K @ Q^T -> P in s_mat[qr, kc]
                float acc[RM][4];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
                }
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 4) {
                    float4 kv[RM];
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        kv[m] = *reinterpret_cast<const float4 *>(s_K + (sub + m * 16) * D_STRIDE + kk);
                    }
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        float4 qv = *reinterpret_cast<const float4 *>(s_Q + (tx + n * 8) * D_STRIDE + kk);
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            acc[m][n] = fmaf(kv[m].x, qv.x, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].y, qv.y, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].z, qv.z, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].w, qv.w, acc[m][n]);
                        }
                    }
                }

                bool is_interior = false;
                if constexpr (MODE == MODE_RANGE) {
                    is_interior = (q_start >= int_q_lo) && (q_start + BR <= int_q_hi)
                               && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                } else if constexpr (MODE == MODE_BOOL) {
                    is_interior = bool_all_true;
                }
                int rlo[4], rhi[4];
                if constexpr (MODE == MODE_RANGE) {
                    if (!is_interior) {
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            int gr = q_start + tx + n * 8;
                            if (gr < eff_t_q) {
                                row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                                   gr, rlo[n], rhi[n]);
                            } else {
                                rlo[n] = 0;
                                rhi[n] = 0;
                            }
                        }
                    }
                }

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int qr = tx + n * 8;
                    int gr = q_start + qr;
                    float lse_l2 = s_lse[qr];
                    bool fin = isfinite(lse_l2);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        int kc = sub + m * 16;
                        int gc = k_block + kc;
                        float pv = 0.0f;
                        if (fin) {
                            if (is_interior) {
                                pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                            } else if constexpr (MODE == MODE_RANGE) {
                                if (gc >= rlo[n] && gc < rhi[n]) {
                                    pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                                }
                            } else if constexpr (MODE == MODE_BOOL) {
                                if (s_bool[qr * BC + kc]) {
                                    pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                                }
                            } else {
                                if (gr < eff_t_q && gc < eff_t_k) {
                                    float bv = load_bias_at(
                                        mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                                    if (bv != -INFINITY) {
                                        pv = exp2f(fmaf(acc[m][n], scale_log2, fmaf(bv, LOG2E_F, -lse_l2)));
                                    }
                                }
                            }
                        }
                        s_mat[qr * MAT_STRIDE + kc] = pv;
                    }
                }
                __syncthreads();

                int r_limit = imin32(BR, eff_t_q - q_start);

                // 2. dV += P^T @ dO
                if (dV_opt) {
                    for (int rr = 0; rr < r_limit; ++rr) {
                        float pv[RM];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) pv[m] = s_mat[rr * MAT_STRIDE + sub + m * 16];
                        #pragma unroll
                        for (int p = 0; p < VEC4; ++p) {
                            float4 do4 = *reinterpret_cast<const float4 *>(
                                s_dO + rr * D_STRIDE + p * 32 + (tx << 2));
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                dv[m][p * 4 + 0] = fmaf(pv[m], do4.x, dv[m][p * 4 + 0]);
                                dv[m][p * 4 + 1] = fmaf(pv[m], do4.y, dv[m][p * 4 + 1]);
                                dv[m][p * 4 + 2] = fmaf(pv[m], do4.z, dv[m][p * 4 + 2]);
                                dv[m][p * 4 + 3] = fmaf(pv[m], do4.w, dv[m][p * 4 + 3]);
                            }
                        }
                    }
                }

                // 3. dP = V @ dO^T -> dS in s_mat[qr, kc] -> dK += dS^T @ Q
                if (dK_opt) {
                    if (dV_opt) __syncthreads();
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
                    }
                    #pragma unroll 4
                    for (int kk = 0; kk < D; kk += 4) {
                        float4 vv[RM];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            vv[m] = *reinterpret_cast<const float4 *>(s_V + (sub + m * 16) * D_STRIDE + kk);
                        }
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            float4 dov = *reinterpret_cast<const float4 *>(s_dO + (tx + n * 8) * D_STRIDE + kk);
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                acc[m][n] = fmaf(vv[m].x, dov.x, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].y, dov.y, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].z, dov.z, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].w, dov.w, acc[m][n]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        int qr = tx + n * 8;
                        float dr = s_drow[qr];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            int kc = sub + m * 16;
                            float pv = s_mat[qr * MAT_STRIDE + kc];
                            s_mat[qr * MAT_STRIDE + kc] = pv * (acc[m][n] - dr) * scale;
                        }
                    }
                    __syncthreads();

                    for (int rr = 0; rr < r_limit; ++rr) {
                        float dsv[RM];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) dsv[m] = s_mat[rr * MAT_STRIDE + sub + m * 16];
                        #pragma unroll
                        for (int p = 0; p < VEC4; ++p) {
                            float4 q4 = *reinterpret_cast<const float4 *>(
                                s_Q + rr * D_STRIDE + p * 32 + (tx << 2));
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                dk[m][p * 4 + 0] = fmaf(dsv[m], q4.x, dk[m][p * 4 + 0]);
                                dk[m][p * 4 + 1] = fmaf(dsv[m], q4.y, dk[m][p * 4 + 1]);
                                dk[m][p * 4 + 2] = fmaf(dsv[m], q4.z, dk[m][p * 4 + 2]);
                                dk[m][p * 4 + 3] = fmaf(dsv[m], q4.w, dk[m][p * 4 + 3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (dK_opt) {
        float *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        store_tile_f32<RM, VEC4>(dK_head, sdk.st, k_block, static_cast<int>(t_k), sub, tx, dk, accumulate_dk);
    }
    if (dV_opt) {
        float *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        store_tile_f32<RM, VEC4>(dV_head, sdv.st, k_block, static_cast<int>(t_k), sub, tx, dv, accumulate_dv);
    }
}

template<int D, int MODE>
__global__ void __launch_bounds__(128) sdpa_masked_f32_bwd_dq_fast_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    const float *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_opt, FaMaskedSdpaStrides sdq,
    float *__restrict__ dBias_f32_opt,
    int direct_dbias,
    int accumulate_dq, int accumulate_dbias)
{
    constexpr int BR = F32FastTraits<D>::BR_DQ;
    constexpr int BC = F32FastTraits<D>::BC_DQ;
    constexpr int RM = BR / 16;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    constexpr int VDS_FLOATS = (BC * D_STRIDE > BR * 36) ? (BC * D_STRIDE) : (BR * 36);
    constexpr int VEC4 = F32FastTraits<D>::VEC4;
    constexpr int THREADS = 128;

    extern __shared__ float smem[];
    float *s_Q    = smem;                           // [BR, D_STRIDE]
    float *s_dO   = s_Q    + BR * D_STRIDE;         // [BR, D_STRIDE]
    float *s_K    = s_dO   + BR * D_STRIDE;         // [BC, D_STRIDE]
    float *s_V_dS = s_K    + BC * D_STRIDE;         // aliases s_V[BC, D_STRIDE] and s_dS[BR, 36]
    float *s_lse  = s_V_dS + VDS_FLOATS;            // [BR]
    float *s_drow = s_lse  + BR;                    // [BR]
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_drow + BR)
        : nullptr;

    // Grid ordering: x = q_tile, y = hq, z = b (keeps batch outermost so broadcast dBias atomics are uncontended!)
    int q_block = static_cast<int>(blockIdx.x) * BR;
    uint64_t hq = static_cast<uint64_t>(blockIdx.y);
    uint64_t b  = static_cast<uint64_t>(blockIdx.z);
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = b * h_q + hq;
    uint64_t hkv = hq / (h_q / h_kv);

    int sub = threadIdx.x >> 3; // 0..15 (owns RM Q rows: sub + m*16)
    int tx  = threadIdx.x & 7;  // 0..7  (owns 4 K cols: tx + n*8; or VEC4*4 D cols)

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dq[RM][VEC4 * 4];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) dq[m][j] = 0.0f;
    }

    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0, int_k_hi = eff_t_k;
    bool block_active = batch_is_active_dev(mask, b) && (q_block < eff_t_q) && (eff_t_k > 0);

    if (block_active && MODE == MODE_RANGE) {
        int q_last = imin32(q_block + BR, eff_t_q) - 1;
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            block_active = false;
        } else {
            tile_start = blk_k_lo / BC;
            tile_end = (blk_k_hi + BC - 1) / BC;
            int_k_lo = last_k_lo;
            int_k_hi = first_k_hi;
        }
    }

    if (block_active) {
        const float *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
        const float *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
        const float *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
        const float *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;

        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_block, eff_t_q);
        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_dO, dO_head, sdo.st, q_block, eff_t_q);
        if (threadIdx.x < BR) {
            int gr = q_block + threadIdx.x;
            float lv = (gr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(gr)] : -INFINITY;
            s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
            s_drow[threadIdx.x] = (gr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(gr)] : 0.0f;
        }
        __syncthreads();

        int k_lo[RM], k_hi[RM];
        float lse_l2[RM], drow_r[RM];
        #pragma unroll
        for (int m = 0; m < RM; ++m) {
            int lr = sub + m * 16;
            int gr = q_block + lr;
            lse_l2[m] = s_lse[lr];
            drow_r[m] = s_drow[lr];
            if constexpr (MODE == MODE_RANGE) {
                if (gr < eff_t_q) {
                    row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                       gr, k_lo[m], k_hi[m]);
                } else {
                    k_lo[m] = 0;
                    k_hi[m] = 0;
                }
            } else {
                k_lo[m] = 0;
                k_hi[m] = eff_t_k;
            }
        }

        const float scale_log2 = scale * LOG2E_F;
        const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

        for (int tile = tile_start; tile < tile_end; ++tile) {
            int k_start = tile * BC;

            bool bool_all_true = false;
            if constexpr (MODE == MODE_BOOL) {
                const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                int local_any_true = 0, local_any_false = 0;
                #pragma unroll
                for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                    int lr = idx >> 5;
                    int lc = idx & 31;
                    int gr = q_block + lr;
                    int gc = k_start + lc;
                    uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                        ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                        : 0u;
                    s_bool[idx] = mv;
                    local_any_true |= (mv != 0);
                    if (gr < eff_t_q) local_any_false |= (mv == 0);
                }
                if (!__syncthreads_or(local_any_true)) continue;
                bool_all_true = (!__syncthreads_or(local_any_false)) && (k_start + BC <= eff_t_k);
            }

            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_K, K_head, sk.st, k_start, eff_t_k);
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_V_dS, V_head, sv.st, k_start, eff_t_k);
            __syncthreads();

            // 1. S = Q @ K^T -> P in registers
            float p_reg[RM][4];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                p_reg[m][0] = 0.0f; p_reg[m][1] = 0.0f; p_reg[m][2] = 0.0f; p_reg[m][3] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 qv[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    qv[m] = *reinterpret_cast<const float4 *>(s_Q + (sub + m * 16) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float4 kv = *reinterpret_cast<const float4 *>(s_K + (tx + n * 8) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        p_reg[m][n] = fmaf(qv[m].x, kv.x, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].y, kv.y, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].z, kv.z, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].w, kv.w, p_reg[m][n]);
                    }
                }
            }

            bool is_interior = false;
            if constexpr (MODE == MODE_RANGE) {
                is_interior = (q_block + BR <= eff_t_q)
                           && (k_start >= int_k_lo) && (k_start + BC <= int_k_hi)
                           && (k_start + BC <= eff_t_k);
            } else if constexpr (MODE == MODE_BOOL) {
                is_interior = bool_all_true;
            }

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int lr = sub + m * 16;
                int gr = q_block + lr;
                bool fin = isfinite(lse_l2[m]);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int lc = tx + n * 8;
                    int gc = k_start + lc;
                    float pv = 0.0f;
                    if (fin) {
                        if (is_interior) {
                            pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                        } else if constexpr (MODE == MODE_RANGE) {
                            if (gc >= k_lo[m] && gc < k_hi[m]) {
                                pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                            }
                        } else if constexpr (MODE == MODE_BOOL) {
                            if (s_bool[(lr << 5) + lc]) {
                                pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                            }
                        } else {
                            if (gr < eff_t_q && gc < eff_t_k) {
                                float bv = load_bias_at(
                                    mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                                if (bv != -INFINITY) {
                                    pv = exp2f(fmaf(p_reg[m][n], scale_log2, fmaf(bv, LOG2E_F, -lse_l2[m])));
                                }
                            }
                        }
                    }
                    p_reg[m][n] = pv;
                }
            }

            // 2. dP = dO @ V^T -> du = P * (dP - D_row)
            float dp[RM][4];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                dp[m][0] = 0.0f; dp[m][1] = 0.0f; dp[m][2] = 0.0f; dp[m][3] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 dov[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    dov[m] = *reinterpret_cast<const float4 *>(s_dO + (sub + m * 16) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float4 vv = *reinterpret_cast<const float4 *>(s_V_dS + (tx + n * 8) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        dp[m][n] = fmaf(dov[m].x, vv.x, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].y, vv.y, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].z, vv.z, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].w, vv.w, dp[m][n]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int gr = q_block + sub + m * 16;
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float du = p_reg[m][n] * (dp[m][n] - drow_r[m]);
                    dp[m][n] = du * scale;
                    if constexpr (MODE == MODE_BIAS) {
                        if (dBias_f32_opt) {
                            int gc = k_start + tx + n * 8;
                            if (gr < eff_t_q && gc < eff_t_k) {
                                uint64_t idx = mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc);
                                if (direct_dbias) {
                                    if (accumulate_dbias) dBias_f32_opt[idx] += du;
                                    else dBias_f32_opt[idx] = du;
                                } else {
                                    atomicAdd(dBias_f32_opt + idx, du);
                                }
                            }
                        }
                    }
                }
            }

            if (dQ_opt) {
                __syncthreads();
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    int lr = sub + m * 16;
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        s_V_dS[lr * 36 + tx + n * 8] = dp[m][n];
                    }
                }
                __syncthreads();

                int c_limit = imin32(BC, eff_t_k - k_start);
                for (int cc = 0; cc < c_limit; ++cc) {
                    float dsv[RM];
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) dsv[m] = s_V_dS[(sub + m * 16) * 36 + cc];
                    #pragma unroll
                    for (int p = 0; p < VEC4; ++p) {
                        float4 k4 = *reinterpret_cast<const float4 *>(
                            s_K + cc * D_STRIDE + p * 32 + (tx << 2));
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            dq[m][p * 4 + 0] = fmaf(dsv[m], k4.x, dq[m][p * 4 + 0]);
                            dq[m][p * 4 + 1] = fmaf(dsv[m], k4.y, dq[m][p * 4 + 1]);
                            dq[m][p * 4 + 2] = fmaf(dsv[m], k4.z, dq[m][p * 4 + 2]);
                            dq[m][p * 4 + 3] = fmaf(dsv[m], k4.w, dq[m][p * 4 + 3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (dQ_opt) {
        float *dQ_head = dQ_opt + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;
        store_tile_f32<RM, VEC4>(dQ_head, sdq.st, q_block, static_cast<int>(t_q), sub, tx, dq, accumulate_dq);
    }
}

// ============================================================================
// High-Occupancy 256-Thread (8-Warp, 16x16) FP32 FlashAttention-2 Kernels
// Specialized for D in {64, 128} (exact float4/tx, ~64-72 regs, 0 spills,
// 2 warps/scheduler on SM75/SM80/SM86/SM89, coalesced LDG.128 bias prefetch).
// ============================================================================

template<int D>
struct F32Fast256Traits {
    static constexpr int BR_FWD   = (D == 64) ? 64 : 32;
    static constexpr int BC_FWD   = (D == 64) ? 64 : 32;
    static constexpr int BC_DKDV  = (D == 64) ? 64 : 32;
    static constexpr int BR_DKDV  = 32;
    static constexpr int BR_DQ    = (D == 64) ? 64 : 32;
    static constexpr int BC_DQ    = 32;
    static constexpr int D_STRIDE = D + 4;
    static constexpr int VEC4     = D >> 6; // 1 for D=64, 2 for D=128
};

template<int RM, int VEC4>
__device__ __forceinline__ void store_tile_f32_256(
    float *gmem_head,
    int64_t stride_t,
    int row_base,
    int max_rows,
    int sub,
    int tx,
    const float acc[RM][VEC4 * 4],
    int accumulate)
{
    bool aligned4 = ((stride_t & 3) == 0) && ((reinterpret_cast<uintptr_t>(gmem_head) & 15ULL) == 0);
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        int gr = row_base + sub * RM + m;
        if (gr < max_rows) {
            float *dst = gmem_head + static_cast<int64_t>(gr) * stride_t;
            if (aligned4) {
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    int off = p * 64 + (tx << 2);
                    float4 val = make_float4(
                        acc[m][p * 4 + 0], acc[m][p * 4 + 1], acc[m][p * 4 + 2], acc[m][p * 4 + 3]);
                    if (accumulate) {
                        float4 cur = *reinterpret_cast<const float4 *>(dst + off);
                        val.x += cur.x; val.y += cur.y; val.z += cur.z; val.w += cur.w;
                    }
                    *reinterpret_cast<float4 *>(dst + off) = val;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    int off = p * 64 + (tx << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (accumulate) dst[off + j] += acc[m][p * 4 + j];
                        else dst[off + j] = acc[m][p * 4 + j];
                    }
                }
            }
        }
    }
}

template<int D, int MODE, bool WRITE_LSE>
__global__ void __launch_bounds__(256) sdpa_masked_f32_fwd_fast256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    float *__restrict__ O, FaMaskedSdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
    constexpr int BR = F32Fast256Traits<D>::BR_FWD;
    constexpr int BC = F32Fast256Traits<D>::BC_FWD;
    constexpr int RM = BR / 16;
    constexpr int RN = BC / 16;
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    constexpr int P_STRIDE = BR + 4; // s_P transposed [BC, BR + 4] for 1x LDS.128 per row-group!
    constexpr int VEC4 = F32Fast256Traits<D>::VEC4;
    constexpr int THREADS = 256;

    extern __shared__ float smem[];
    float *s_Q  = smem;
    float *s_KV = s_Q  + BR * D_STRIDE;
    float *s_P  = s_KV + BC * D_STRIDE;
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_P + BC * P_STRIDE)
        : nullptr;

    uint64_t bh = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                + static_cast<uint64_t>(blockIdx.x);
    if (bh >= total_bh) return;
    int q_block = static_cast<int>(blockIdx.y) * BR;
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const float *Q_head = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh;
    const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    float *O_head       = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    int sub = threadIdx.x >> 4; // 0..15
    int tx  = threadIdx.x & 15; // 0..15

    float o[RM][VEC4 * 4];
    float m_val[RM], l_val[RM];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        m_val[m] = -INFINITY;
        l_val[m] = 0.0f;
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) o[m][j] = 0.0f;
    }

    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0, int_k_hi = eff_t_k;
    bool block_active = batch_is_active_dev(mask, b) && (q_block < eff_t_q) && (eff_t_k > 0);

    if (block_active && MODE == MODE_RANGE) {
        int q_last = imin32(q_block + BR, eff_t_q) - 1;
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            block_active = false;
        } else {
            tile_start = blk_k_lo / BC;
            tile_end = (blk_k_hi + BC - 1) / BC;
            int_k_lo = last_k_lo;
            int_k_hi = first_k_hi;
        }
    }

    if (block_active) {
        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_block, eff_t_q);
        __syncthreads();

        int k_lo[RM], k_hi[RM];
        #pragma unroll
        for (int m = 0; m < RM; ++m) {
            int gr = q_block + sub * RM + m;
            if constexpr (MODE == MODE_RANGE) {
                if (gr < eff_t_q) {
                    row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                       gr, k_lo[m], k_hi[m]);
                } else {
                    k_lo[m] = 0;
                    k_hi[m] = 0;
                }
            } else {
                k_lo[m] = 0;
                k_hi[m] = eff_t_k;
            }
        }

        const float scale_log2 = scale * LOG2E_F;
        const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;
        const float *bias_f32_base = (MODE == MODE_BIAS && mask.bias_dtype == 0)
            ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base)
            : nullptr;
        const float *bias_rows[RM];
        if constexpr (MODE == MODE_BIAS) {
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int gr = q_block + sub * RM + m;
                bias_rows[m] = (bias_f32_base && gr < eff_t_q)
                    ? (bias_f32_base + static_cast<uint64_t>(gr) * t_k)
                    : nullptr;
            }
        }

        for (int tile = tile_start; tile < tile_end; ++tile) {
            int k_start = tile * BC;

            bool bool_all_true = false;
            if constexpr (MODE == MODE_BOOL) {
                const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                int local_any_true = 0, local_any_false = 0;
                #pragma unroll
                for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                    int lr = idx / BC;
                    int lc = idx - lr * BC;
                    int gr = q_block + lr;
                    int gc = k_start + lc;
                    uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                        ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                        : 0u;
                    s_bool[idx] = mv;
                    local_any_true |= (mv != 0);
                    if (gr < eff_t_q) local_any_false |= (mv == 0);
                }
                if (!__syncthreads_or(local_any_true)) continue;
                bool_all_true = (!__syncthreads_or(local_any_false)) && (k_start + BC <= eff_t_k);
            }

            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_KV, K_head, sk.st, k_start, eff_t_k);
            __syncthreads();

            float s[RM][RN];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                #pragma unroll
                for (int n = 0; n < RN; ++n) s[m][n] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 qv[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    qv[m] = *reinterpret_cast<const float4 *>(s_Q + (sub * RM + m) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    float4 kv = *reinterpret_cast<const float4 *>(s_KV + (tx + n * 16) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        s[m][n] = fmaf(qv[m].x, kv.x, s[m][n]);
                        s[m][n] = fmaf(qv[m].y, kv.y, s[m][n]);
                        s[m][n] = fmaf(qv[m].z, kv.z, s[m][n]);
                        s[m][n] = fmaf(qv[m].w, kv.w, s[m][n]);
                    }
                }
            }

            bool is_interior = false;
            if constexpr (MODE == MODE_RANGE) {
                is_interior = (q_block + BR <= eff_t_q)
                           && (k_start >= int_k_lo) && (k_start + BC <= int_k_hi)
                           && (k_start + BC <= eff_t_k);
            } else if constexpr (MODE == MODE_BOOL) {
                is_interior = bool_all_true;
            }
            const bool bias_fast_full = (MODE == MODE_BIAS) && (bias_f32_base != nullptr)
                                     && (q_block + BR <= eff_t_q) && (k_start + BC <= eff_t_k);

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int lr = sub * RM + m;
                int gr = q_block + lr;
                float rm = -INFINITY;
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    int lc = tx + n * 16;
                    int gc = k_start + lc;
                    if (is_interior) {
                        s[m][n] *= scale_log2;
                    } else if constexpr (MODE == MODE_RANGE) {
                        s[m][n] = (gc >= k_lo[m] && gc < k_hi[m]) ? (s[m][n] * scale_log2) : -INFINITY;
                    } else if constexpr (MODE == MODE_BOOL) {
                        s[m][n] = s_bool[lr * BC + lc] ? (s[m][n] * scale_log2) : -INFINITY;
                    } else if (bias_fast_full) {
                        float bv = bias_rows[m][gc];
                        s[m][n] = (bv == -INFINITY) ? -INFINITY : fmaf(s[m][n], scale_log2, bv * LOG2E_F);
                    } else {
                        if (gr < eff_t_q && gc < eff_t_k) {
                            float bv = bias_rows[m]
                                ? bias_rows[m][gc]
                                : load_bias_at(mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                            s[m][n] = (bv == -INFINITY) ? -INFINITY : fmaf(s[m][n], scale_log2, bv * LOG2E_F);
                        } else {
                            s[m][n] = -INFINITY;
                        }
                    }
                    rm = fmaxf(rm, s[m][n]);
                }
                rm = hex_max(rm);
                float m_new = fmaxf(m_val[m], rm);
                bool fin = isfinite(m_new);
                float alpha = (isfinite(m_val[m]) && fin) ? exp2f(m_val[m] - m_new) : 0.0f;
                l_val[m] *= alpha;
                #pragma unroll
                for (int j = 0; j < VEC4 * 4; ++j) o[m][j] *= alpha;
                float ps = 0.0f;
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    float pv = (fin && s[m][n] != -INFINITY) ? exp2f(s[m][n] - m_new) : 0.0f;
                    s_P[(tx + n * 16) * P_STRIDE + lr] = pv;
                    ps += pv;
                }
                l_val[m] += hex_sum(ps);
                m_val[m] = m_new;
            }

            __syncthreads();
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_KV, V_head, sv.st, k_start, eff_t_k);
            __syncthreads();

            int c_limit = imin32(BC, eff_t_k - k_start);
            auto accum_pv_step = [&](int cc) __attribute__((always_inline)) {
                float pv[RM];
                if constexpr (RM == 4) {
                    float4 p4 = *reinterpret_cast<const float4 *>(s_P + cc * P_STRIDE + sub * 4);
                    pv[0] = p4.x; pv[1] = p4.y; pv[2] = p4.z; pv[3] = p4.w;
                } else {
                    float2 p2 = *reinterpret_cast<const float2 *>(s_P + cc * P_STRIDE + sub * 2);
                    pv[0] = p2.x; pv[1] = p2.y;
                }
                #pragma unroll
                for (int p = 0; p < VEC4; ++p) {
                    float4 v4 = *reinterpret_cast<const float4 *>(s_KV + cc * D_STRIDE + p * 64 + (tx << 2));
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        o[m][p * 4 + 0] = fmaf(pv[m], v4.x, o[m][p * 4 + 0]);
                        o[m][p * 4 + 1] = fmaf(pv[m], v4.y, o[m][p * 4 + 1]);
                        o[m][p * 4 + 2] = fmaf(pv[m], v4.z, o[m][p * 4 + 2]);
                        o[m][p * 4 + 3] = fmaf(pv[m], v4.w, o[m][p * 4 + 3]);
                    }
                }
            };
            if (c_limit == BC) {
                #pragma unroll 8
                for (int cc = 0; cc < BC; ++cc) accum_pv_step(cc);
            } else {
                for (int cc = 0; cc < c_limit; ++cc) accum_pv_step(cc);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        float inv_l = (l_val[m] > 0.0f && isfinite(m_val[m])) ? (1.0f / l_val[m]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) o[m][j] *= inv_l;
        if constexpr (WRITE_LSE) {
            int gr = q_block + sub * RM + m;
            if (tx == 0 && gr < static_cast<int>(t_q)) {
                LSE[bh * t_q + static_cast<uint64_t>(gr)] =
                    (l_val[m] > 0.0f && isfinite(m_val[m])) ? ((m_val[m] + log2f(l_val[m])) * LN2_F) : -INFINITY;
            }
        }
    }
    store_tile_f32_256<RM, VEC4>(O_head, so.st, q_block, static_cast<int>(t_q), sub, tx, o, 0);
}

template<int D, int MODE>
__global__ void __launch_bounds__(256) sdpa_masked_f32_bwd_dkdv_fast256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    const float *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    float *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t total_bkv)
{
    constexpr int BC = F32Fast256Traits<D>::BC_DKDV;
    constexpr int BR = F32Fast256Traits<D>::BR_DKDV;
    constexpr int RM = BC / 16;
    constexpr int RN = BR / 16; // 2
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    constexpr int MAT_STRIDE = BC + 4;
    constexpr int VEC4 = F32Fast256Traits<D>::VEC4;
    constexpr int THREADS = 256;

    extern __shared__ float smem[];
    float *s_K    = smem;
    float *s_V    = s_K   + BC * D_STRIDE;
    float *s_Q    = s_V   + BC * D_STRIDE;
    float *s_dO   = s_Q   + BR * D_STRIDE;
    float *s_mat  = s_dO  + BR * D_STRIDE; // holds coalesced bias -> P -> dS!
    float *s_lse  = s_mat + BR * MAT_STRIDE;
    float *s_drow = s_lse + BR;
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_drow + BR)
        : nullptr;

    uint64_t bkv = static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.x)
                 + static_cast<uint64_t>(blockIdx.x);
    if (bkv >= total_bkv) return;
    int k_block = static_cast<int>(blockIdx.y) * BC;
    if (k_block >= static_cast<int>(t_k)) return;

    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    int sub = threadIdx.x >> 4; // 0..15 (owns RM K rows: sub + m*16)
    int tx  = threadIdx.x & 15; // 0..15 (owns RN=2 Q rows: tx + n*16; or VEC4*4 D cols)

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dk[RM][VEC4 * 4];
    float dv[RM][VEC4 * 4];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) {
            dk[m][j] = 0.0f;
            dv[m][j] = 0.0f;
        }
    }

    int q_tile_start = 0;
    int q_tile_end = (eff_t_q + BR - 1) / BR;
    int int_q_lo = 0, int_q_hi = eff_t_q;
    bool block_active = batch_is_active_dev(mask, b) && (k_block < eff_t_k) && (eff_t_q > 0);

    if (block_active && MODE == MODE_RANGE) {
        int k_last = imin32(k_block + BC, eff_t_k) - 1;
        int blk_q_lo = 0, first_q_hi = 0, last_q_lo = 0, blk_q_hi = 0;
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_block, blk_q_lo, first_q_hi);
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_last, last_q_lo, blk_q_hi);
        if (blk_q_lo >= blk_q_hi) {
            block_active = false;
        } else {
            q_tile_start = blk_q_lo / BR;
            q_tile_end = (blk_q_hi + BR - 1) / BR;
            int_q_lo = last_q_lo;
            int_q_hi = first_q_hi;
        }
    }

    if (block_active) {
        const float *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
        const float *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
        load_tile_f32<BC, D, D_STRIDE, THREADS>(s_K, K_head, sk.st, k_block, eff_t_k);
        if (dK_opt) {
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_V, V_head, sv.st, k_block, eff_t_k);
        }
        __syncthreads();

        const float scale_log2 = scale * LOG2E_F;
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const float *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const float *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;

            for (int qt = q_tile_start; qt < q_tile_end; ++qt) {
                int q_start = qt * BR;

                bool bool_all_true = false;
                if constexpr (MODE == MODE_BOOL) {
                    const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                    int local_any_true = 0, local_any_false = 0;
                    #pragma unroll
                    for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                        int lr = idx / BC;
                        int lc = idx - lr * BC;
                        int gr = q_start + lr;
                        int gc = k_block + lc;
                        uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                            ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                            : 0u;
                        s_bool[idx] = mv;
                        local_any_true |= (mv != 0);
                        if (gr < eff_t_q && gc < eff_t_k) local_any_false |= (mv == 0);
                    }
                    if (!__syncthreads_or(local_any_true)) continue;
                    bool_all_true = (!__syncthreads_or(local_any_false))
                                 && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                }

                load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_start, eff_t_q);
                load_tile_f32<BR, D, D_STRIDE, THREADS>(s_dO, dO_head, sdo.st, q_start, eff_t_q);
                if constexpr (MODE == MODE_BIAS) {
                    // Coalesced LDG.128 bias tile load into s_mat (eliminates 8x stride-T_k DRAM reads!).
                    bool aligned_bias = (mask.bias_dtype == 0)
                        && ((t_k & 3ULL) == 0ULL)
                        && (((reinterpret_cast<uintptr_t>(mask.mask_ptr) + mask_base * sizeof(float)) & 15ULL) == 0ULL);
                    if (aligned_bias) {
                        const float *bp = reinterpret_cast<const float *>(mask.mask_ptr) + mask_base;
                        constexpr int BC4 = BC >> 2;
                        constexpr int TOTAL4 = BR * BC4;
                        const float4 ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                        #pragma unroll
                        for (int idx = threadIdx.x; idx < TOTAL4; idx += THREADS) {
                            int r = idx / BC4;
                            int c4 = idx - r * BC4;
                            int gr = q_start + r;
                            int gc = k_block + (c4 << 2);
                            float4 bv = ninf4;
                            if (gr < eff_t_q) {
                                if (gc + 3 < eff_t_k) {
                                    bv = *reinterpret_cast<const float4 *>(
                                        bp + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                                } else if (gc < eff_t_k) {
                                    const float *rowp = bp + static_cast<uint64_t>(gr) * t_k;
                                    bv.x = rowp[gc];
                                    if (gc + 1 < eff_t_k) bv.y = rowp[gc + 1];
                                    if (gc + 2 < eff_t_k) bv.z = rowp[gc + 2];
                                }
                            }
                            *reinterpret_cast<float4 *>(s_mat + r * MAT_STRIDE + (c4 << 2)) = bv;
                        }
                    } else {
                        #pragma unroll
                        for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                            int r = idx / BC;
                            int c = idx - r * BC;
                            int gr = q_start + r;
                            int gc = k_block + c;
                            s_mat[r * MAT_STRIDE + c] = (gr < eff_t_q && gc < eff_t_k)
                                ? load_bias_at(mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc))
                                : -INFINITY;
                        }
                    }
                }
                if (threadIdx.x < BR) {
                    int gr = q_start + threadIdx.x;
                    float lv = (gr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(gr)] : -INFINITY;
                    s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
                    s_drow[threadIdx.x] = (gr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(gr)] : 0.0f;
                }
                __syncthreads();

                // 1. S = K @ Q^T -> P in s_mat[qr, kc] (kc = sub * RM + m for 1x LDS.128!)
                float acc[RM][RN];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    #pragma unroll
                    for (int n = 0; n < RN; ++n) acc[m][n] = 0.0f;
                }
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 4) {
                    float4 kv[RM];
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        kv[m] = *reinterpret_cast<const float4 *>(s_K + (sub * RM + m) * D_STRIDE + kk);
                    }
                    #pragma unroll
                    for (int n = 0; n < RN; ++n) {
                        float4 qv = *reinterpret_cast<const float4 *>(s_Q + (tx + n * 16) * D_STRIDE + kk);
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            acc[m][n] = fmaf(kv[m].x, qv.x, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].y, qv.y, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].z, qv.z, acc[m][n]);
                            acc[m][n] = fmaf(kv[m].w, qv.w, acc[m][n]);
                        }
                    }
                }

                bool is_interior = false;
                if constexpr (MODE == MODE_RANGE) {
                    is_interior = (q_start >= int_q_lo) && (q_start + BR <= int_q_hi)
                               && (q_start + BR <= eff_t_q) && (k_block + BC <= eff_t_k);
                } else if constexpr (MODE == MODE_BOOL) {
                    is_interior = bool_all_true;
                }
                int rlo[RN], rhi[RN];
                if constexpr (MODE == MODE_RANGE) {
                    if (!is_interior) {
                        #pragma unroll
                        for (int n = 0; n < RN; ++n) {
                            int gr = q_start + tx + n * 16;
                            if (gr < eff_t_q) {
                                row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                                   gr, rlo[n], rhi[n]);
                            } else {
                                rlo[n] = 0;
                                rhi[n] = 0;
                            }
                        }
                    }
                }

                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    int qr = tx + n * 16;
                    float lse_l2 = s_lse[qr];
                    bool fin = isfinite(lse_l2);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        int kc = sub * RM + m;
                        int gc = k_block + kc;
                        float pv = 0.0f;
                        if (fin) {
                            if (is_interior) {
                                pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                            } else if constexpr (MODE == MODE_RANGE) {
                                if (gc >= rlo[n] && gc < rhi[n]) {
                                    pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                                }
                            } else if constexpr (MODE == MODE_BOOL) {
                                if (s_bool[qr * BC + kc]) {
                                    pv = exp2f(fmaf(acc[m][n], scale_log2, -lse_l2));
                                }
                            } else {
                                float bv = s_mat[qr * MAT_STRIDE + kc];
                                if (bv != -INFINITY) {
                                    pv = exp2f(fmaf(acc[m][n], scale_log2, fmaf(bv, LOG2E_F, -lse_l2)));
                                }
                            }
                        }
                        s_mat[qr * MAT_STRIDE + kc] = pv;
                    }
                }
                __syncthreads();

                int r_limit = imin32(BR, eff_t_q - q_start);

                // 2. dV += P^T @ dO (1x LDS.128 for P + 1x LDS.128 for dO!)
                if (dV_opt) {
                    auto accum_dv_step = [&](int rr) __attribute__((always_inline)) {
                        float pv[RM];
                        if constexpr (RM == 4) {
                            float4 p4 = *reinterpret_cast<const float4 *>(s_mat + rr * MAT_STRIDE + sub * 4);
                            pv[0] = p4.x; pv[1] = p4.y; pv[2] = p4.z; pv[3] = p4.w;
                        } else {
                            float2 p2 = *reinterpret_cast<const float2 *>(s_mat + rr * MAT_STRIDE + sub * 2);
                            pv[0] = p2.x; pv[1] = p2.y;
                        }
                        #pragma unroll
                        for (int p = 0; p < VEC4; ++p) {
                            float4 do4 = *reinterpret_cast<const float4 *>(
                                s_dO + rr * D_STRIDE + p * 64 + (tx << 2));
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                dv[m][p * 4 + 0] = fmaf(pv[m], do4.x, dv[m][p * 4 + 0]);
                                dv[m][p * 4 + 1] = fmaf(pv[m], do4.y, dv[m][p * 4 + 1]);
                                dv[m][p * 4 + 2] = fmaf(pv[m], do4.z, dv[m][p * 4 + 2]);
                                dv[m][p * 4 + 3] = fmaf(pv[m], do4.w, dv[m][p * 4 + 3]);
                            }
                        }
                    };
                    if (r_limit == BR) {
                        #pragma unroll 8
                        for (int rr = 0; rr < BR; ++rr) accum_dv_step(rr);
                    } else {
                        for (int rr = 0; rr < r_limit; ++rr) accum_dv_step(rr);
                    }
                }

                // 3. dP = V @ dO^T -> dS in s_mat -> dK += dS^T @ Q
                if (dK_opt) {
                    if (dV_opt) __syncthreads();
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        #pragma unroll
                        for (int n = 0; n < RN; ++n) acc[m][n] = 0.0f;
                    }
                    #pragma unroll 4
                    for (int kk = 0; kk < D; kk += 4) {
                        float4 vv[RM];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            vv[m] = *reinterpret_cast<const float4 *>(s_V + (sub * RM + m) * D_STRIDE + kk);
                        }
                        #pragma unroll
                        for (int n = 0; n < RN; ++n) {
                            float4 dov = *reinterpret_cast<const float4 *>(s_dO + (tx + n * 16) * D_STRIDE + kk);
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                acc[m][n] = fmaf(vv[m].x, dov.x, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].y, dov.y, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].z, dov.z, acc[m][n]);
                                acc[m][n] = fmaf(vv[m].w, dov.w, acc[m][n]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n = 0; n < RN; ++n) {
                        int qr = tx + n * 16;
                        float dr = s_drow[qr];
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            int kc = sub * RM + m;
                            float pv = s_mat[qr * MAT_STRIDE + kc];
                            s_mat[qr * MAT_STRIDE + kc] = pv * (acc[m][n] - dr) * scale;
                        }
                    }
                    __syncthreads();

                    auto accum_dk_step = [&](int rr) __attribute__((always_inline)) {
                        float dsv[RM];
                        if constexpr (RM == 4) {
                            float4 ds4 = *reinterpret_cast<const float4 *>(s_mat + rr * MAT_STRIDE + sub * 4);
                            dsv[0] = ds4.x; dsv[1] = ds4.y; dsv[2] = ds4.z; dsv[3] = ds4.w;
                        } else {
                            float2 ds2 = *reinterpret_cast<const float2 *>(s_mat + rr * MAT_STRIDE + sub * 2);
                            dsv[0] = ds2.x; dsv[1] = ds2.y;
                        }
                        #pragma unroll
                        for (int p = 0; p < VEC4; ++p) {
                            float4 q4 = *reinterpret_cast<const float4 *>(
                                s_Q + rr * D_STRIDE + p * 64 + (tx << 2));
                            #pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                dk[m][p * 4 + 0] = fmaf(dsv[m], q4.x, dk[m][p * 4 + 0]);
                                dk[m][p * 4 + 1] = fmaf(dsv[m], q4.y, dk[m][p * 4 + 1]);
                                dk[m][p * 4 + 2] = fmaf(dsv[m], q4.z, dk[m][p * 4 + 2]);
                                dk[m][p * 4 + 3] = fmaf(dsv[m], q4.w, dk[m][p * 4 + 3]);
                            }
                        }
                    };
                    if (r_limit == BR) {
                        #pragma unroll 8
                        for (int rr = 0; rr < BR; ++rr) accum_dk_step(rr);
                    } else {
                        for (int rr = 0; rr < r_limit; ++rr) accum_dk_step(rr);
                    }
                }
                __syncthreads();
            }
        }
    }

    if (dK_opt) {
        float *dK_head = dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh;
        store_tile_f32_256<RM, VEC4>(dK_head, sdk.st, k_block, static_cast<int>(t_k), sub, tx, dk, accumulate_dk);
    }
    if (dV_opt) {
        float *dV_head = dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh;
        store_tile_f32_256<RM, VEC4>(dV_head, sdv.st, k_block, static_cast<int>(t_k), sub, tx, dv, accumulate_dv);
    }
}

template<int D, int MODE>
__global__ void __launch_bounds__(256) sdpa_masked_f32_bwd_dq_fast256_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, float scale,
    FaSdpaMaskDesc mask,
    const float *__restrict__ Q, FaMaskedSdpaStrides sq,
    const float *__restrict__ K, FaMaskedSdpaStrides sk,
    const float *__restrict__ V, FaMaskedSdpaStrides sv,
    const float *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    float *__restrict__ dQ_opt, FaMaskedSdpaStrides sdq,
    float *__restrict__ dBias_f32_opt,
    int direct_dbias,
    int accumulate_dq, int accumulate_dbias)
{
    constexpr int BR = F32Fast256Traits<D>::BR_DQ;
    constexpr int BC = F32Fast256Traits<D>::BC_DQ;
    constexpr int RM = BR / 16;
    constexpr int RN = BC / 16; // 2
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    constexpr int DS_STRIDE = BR + 4; // s_dS transposed [BC, BR + 4] for 1x LDS.128!
    constexpr int VDS_FLOATS = (BC * D_STRIDE > BC * DS_STRIDE) ? (BC * D_STRIDE) : (BC * DS_STRIDE);
    constexpr int VEC4 = F32Fast256Traits<D>::VEC4;
    constexpr int THREADS = 256;

    extern __shared__ float smem[];
    float *s_Q    = smem;
    float *s_dO   = s_Q    + BR * D_STRIDE;
    float *s_K    = s_dO   + BR * D_STRIDE;
    float *s_V_dS = s_K    + BC * D_STRIDE;
    float *s_lse  = s_V_dS + VDS_FLOATS;
    float *s_drow = s_lse  + BR;
    uint8_t *s_bool = (MODE == MODE_BOOL)
        ? reinterpret_cast<uint8_t *>(s_drow + BR)
        : nullptr;

    int q_block = static_cast<int>(blockIdx.x) * BR;
    uint64_t hq = static_cast<uint64_t>(blockIdx.y);
    uint64_t b  = static_cast<uint64_t>(blockIdx.z);
    if (q_block >= static_cast<int>(t_q)) return;

    uint64_t bh = b * h_q + hq;
    uint64_t hkv = hq / (h_q / h_kv);

    int sub = threadIdx.x >> 4; // 0..15 (owns RM Q rows: sub + m*16)
    int tx  = threadIdx.x & 15; // 0..15 (owns RN=2 K cols: tx + n*16; or VEC4*4 D cols)

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if constexpr (MODE == MODE_RANGE) {
        if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
            parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
        }
    }
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    float dq[RM][VEC4 * 4];
    #pragma unroll
    for (int m = 0; m < RM; ++m) {
        #pragma unroll
        for (int j = 0; j < VEC4 * 4; ++j) dq[m][j] = 0.0f;
    }

    int tile_start = 0;
    int tile_end = (eff_t_k + BC - 1) / BC;
    int int_k_lo = 0, int_k_hi = eff_t_k;
    bool block_active = batch_is_active_dev(mask, b) && (q_block < eff_t_q) && (eff_t_k > 0);

    if (block_active && MODE == MODE_RANGE) {
        int q_last = imin32(q_block + BR, eff_t_q) - 1;
        int blk_k_lo = 0, first_k_hi = 0, last_k_lo = 0, blk_k_hi = 0;
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_block, blk_k_lo, first_k_hi);
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_last, last_k_lo, blk_k_hi);
        if (blk_k_lo >= blk_k_hi) {
            block_active = false;
        } else {
            tile_start = blk_k_lo / BC;
            tile_end = (blk_k_hi + BC - 1) / BC;
            int_k_lo = last_k_lo;
            int_k_hi = first_k_hi;
        }
    }

    if (block_active) {
        const float *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
        const float *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
        const float *K_head  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
        const float *V_head  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;

        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_Q, Q_head, sq.st, q_block, eff_t_q);
        load_tile_f32<BR, D, D_STRIDE, THREADS>(s_dO, dO_head, sdo.st, q_block, eff_t_q);
        if (threadIdx.x < BR) {
            int gr = q_block + threadIdx.x;
            float lv = (gr < eff_t_q) ? LSE[bh * t_q + static_cast<uint64_t>(gr)] : -INFINITY;
            s_lse[threadIdx.x]  = isfinite(lv) ? (lv * LOG2E_F) : -INFINITY;
            s_drow[threadIdx.x] = (gr < eff_t_q) ? D_row[bh * t_q + static_cast<uint64_t>(gr)] : 0.0f;
        }
        __syncthreads();

        int k_lo[RM], k_hi[RM];
        float lse_l2[RM], drow_r[RM];
        #pragma unroll
        for (int m = 0; m < RM; ++m) {
            int lr = sub * RM + m;
            int gr = q_block + lr;
            lse_l2[m] = s_lse[lr];
            drow_r[m] = s_drow[lr];
            if constexpr (MODE == MODE_RANGE) {
                if (gr < eff_t_q) {
                    row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                                       gr, k_lo[m], k_hi[m]);
                } else {
                    k_lo[m] = 0;
                    k_hi[m] = 0;
                }
            } else {
                k_lo[m] = 0;
                k_hi[m] = eff_t_k;
            }
        }

        const float scale_log2 = scale * LOG2E_F;
        const uint64_t mask_base = (MODE != MODE_RANGE) ? mask_plane_offset(mask, b, hq, t_q, t_k) : 0ULL;
        const float *bias_f32_base = (MODE == MODE_BIAS && mask.bias_dtype == 0)
            ? (reinterpret_cast<const float *>(mask.mask_ptr) + mask_base)
            : nullptr;
        const float *bias_rows[RM];
        float *dbias_rows[RM];
        if constexpr (MODE == MODE_BIAS) {
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int gr = q_block + sub * RM + m;
                bias_rows[m] = (bias_f32_base && gr < eff_t_q)
                    ? (bias_f32_base + static_cast<uint64_t>(gr) * t_k)
                    : nullptr;
                dbias_rows[m] = (dBias_f32_opt && gr < eff_t_q)
                    ? (dBias_f32_opt + mask_base + static_cast<uint64_t>(gr) * t_k)
                    : nullptr;
            }
        }

        for (int tile = tile_start; tile < tile_end; ++tile) {
            int k_start = tile * BC;

            bool bool_all_true = false;
            if constexpr (MODE == MODE_BOOL) {
                const uint8_t *bm_ptr = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + mask_base;
                int local_any_true = 0, local_any_false = 0;
                #pragma unroll
                for (int idx = threadIdx.x; idx < BR * BC; idx += THREADS) {
                    int lr = idx >> 5;
                    int lc = idx & 31;
                    int gr = q_block + lr;
                    int gc = k_start + lc;
                    uint8_t mv = (gr < eff_t_q && gc < eff_t_k)
                        ? (bm_ptr[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)] != 0 ? 1u : 0u)
                        : 0u;
                    s_bool[idx] = mv;
                    local_any_true |= (mv != 0);
                    if (gr < eff_t_q) local_any_false |= (mv == 0);
                }
                if (!__syncthreads_or(local_any_true)) continue;
                bool_all_true = (!__syncthreads_or(local_any_false)) && (k_start + BC <= eff_t_k);
            }

            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_K, K_head, sk.st, k_start, eff_t_k);
            load_tile_f32<BC, D, D_STRIDE, THREADS>(s_V_dS, V_head, sv.st, k_start, eff_t_k);
            __syncthreads();

            float p_reg[RM][RN];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                #pragma unroll
                for (int n = 0; n < RN; ++n) p_reg[m][n] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 qv[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    qv[m] = *reinterpret_cast<const float4 *>(s_Q + (sub * RM + m) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    float4 kv = *reinterpret_cast<const float4 *>(s_K + (tx + n * 16) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        p_reg[m][n] = fmaf(qv[m].x, kv.x, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].y, kv.y, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].z, kv.z, p_reg[m][n]);
                        p_reg[m][n] = fmaf(qv[m].w, kv.w, p_reg[m][n]);
                    }
                }
            }

            bool is_interior = false;
            if constexpr (MODE == MODE_RANGE) {
                is_interior = (q_block + BR <= eff_t_q)
                           && (k_start >= int_k_lo) && (k_start + BC <= int_k_hi)
                           && (k_start + BC <= eff_t_k);
            } else if constexpr (MODE == MODE_BOOL) {
                is_interior = bool_all_true;
            }
            const bool bias_fast_full = (MODE == MODE_BIAS) && (bias_f32_base != nullptr)
                                     && (q_block + BR <= eff_t_q) && (k_start + BC <= eff_t_k);

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                int lr = sub * RM + m;
                int gr = q_block + lr;
                bool fin = isfinite(lse_l2[m]);
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    int lc = tx + n * 16;
                    int gc = k_start + lc;
                    float pv = 0.0f;
                    if (fin) {
                        if (is_interior) {
                            pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                        } else if constexpr (MODE == MODE_RANGE) {
                            if (gc >= k_lo[m] && gc < k_hi[m]) {
                                pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                            }
                        } else if constexpr (MODE == MODE_BOOL) {
                            if (s_bool[(lr << 5) + lc]) {
                                pv = exp2f(fmaf(p_reg[m][n], scale_log2, -lse_l2[m]));
                            }
                        } else if (bias_fast_full) {
                            float bv = bias_rows[m][gc];
                            if (bv != -INFINITY) {
                                pv = exp2f(fmaf(p_reg[m][n], scale_log2, fmaf(bv, LOG2E_F, -lse_l2[m])));
                            }
                        } else {
                            if (gr < eff_t_q && gc < eff_t_k) {
                                float bv = bias_rows[m]
                                    ? bias_rows[m][gc]
                                    : load_bias_at(mask, mask_base + static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc));
                                if (bv != -INFINITY) {
                                    pv = exp2f(fmaf(p_reg[m][n], scale_log2, fmaf(bv, LOG2E_F, -lse_l2[m])));
                                }
                            }
                        }
                    }
                    p_reg[m][n] = pv;
                }
            }

            float dp[RM][RN];
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                #pragma unroll
                for (int n = 0; n < RN; ++n) dp[m][n] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < D; kk += 4) {
                float4 dov[RM];
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    dov[m] = *reinterpret_cast<const float4 *>(s_dO + (sub * RM + m) * D_STRIDE + kk);
                }
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    float4 vv = *reinterpret_cast<const float4 *>(s_V_dS + (tx + n * 16) * D_STRIDE + kk);
                    #pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        dp[m][n] = fmaf(dov[m].x, vv.x, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].y, vv.y, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].z, vv.z, dp[m][n]);
                        dp[m][n] = fmaf(dov[m].w, vv.w, dp[m][n]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                #pragma unroll
                for (int n = 0; n < RN; ++n) {
                    float du = p_reg[m][n] * (dp[m][n] - drow_r[m]);
                    dp[m][n] = du * scale;
                    if constexpr (MODE == MODE_BIAS) {
                        if (dbias_rows[m]) {
                            int gc = k_start + tx + n * 16;
                            if (gc < eff_t_k) {
                                if (direct_dbias) {
                                    if (accumulate_dbias) dbias_rows[m][gc] += du;
                                    else dbias_rows[m][gc] = du;
                                } else {
                                    atomicAdd(dbias_rows[m] + gc, du);
                                }
                            }
                        }
                    }
                }
            }

            if (dQ_opt) {
                __syncthreads();
                #pragma unroll
                for (int m = 0; m < RM; ++m) {
                    int lr = sub * RM + m;
                    #pragma unroll
                    for (int n = 0; n < RN; ++n) {
                        s_V_dS[(tx + n * 16) * DS_STRIDE + lr] = dp[m][n];
                    }
                }
                __syncthreads();

                int c_limit = imin32(BC, eff_t_k - k_start);
                auto accum_dq_step = [&](int cc) __attribute__((always_inline)) {
                    float dsv[RM];
                    if constexpr (RM == 4) {
                        float4 ds4 = *reinterpret_cast<const float4 *>(s_V_dS + cc * DS_STRIDE + sub * 4);
                        dsv[0] = ds4.x; dsv[1] = ds4.y; dsv[2] = ds4.z; dsv[3] = ds4.w;
                    } else {
                        float2 ds2 = *reinterpret_cast<const float2 *>(s_V_dS + cc * DS_STRIDE + sub * 2);
                        dsv[0] = ds2.x; dsv[1] = ds2.y;
                    }
                    #pragma unroll
                    for (int p = 0; p < VEC4; ++p) {
                        float4 k4 = *reinterpret_cast<const float4 *>(
                            s_K + cc * D_STRIDE + p * 64 + (tx << 2));
                        #pragma unroll
                        for (int m = 0; m < RM; ++m) {
                            dq[m][p * 4 + 0] = fmaf(dsv[m], k4.x, dq[m][p * 4 + 0]);
                            dq[m][p * 4 + 1] = fmaf(dsv[m], k4.y, dq[m][p * 4 + 1]);
                            dq[m][p * 4 + 2] = fmaf(dsv[m], k4.z, dq[m][p * 4 + 2]);
                            dq[m][p * 4 + 3] = fmaf(dsv[m], k4.w, dq[m][p * 4 + 3]);
                        }
                    }
                };
                if (c_limit == BC) {
                    #pragma unroll 8
                    for (int cc = 0; cc < BC; ++cc) accum_dq_step(cc);
                } else {
                    for (int cc = 0; cc < c_limit; ++cc) accum_dq_step(cc);
                }
            }
            __syncthreads();
        }
    }

    if (dQ_opt) {
        float *dQ_head = dQ_opt + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh;
        store_tile_f32_256<RM, VEC4>(dQ_head, sdq.st, q_block, static_cast<int>(t_q), sub, tx, dq, accumulate_dq);
    }
}

// ============================================================================
// Universal Warp-Cooperative General Forward / Deterministic Backward Kernels
// Handles arbitrary D (including D=256 or non-multiple of 8), non-unit signed
// strides (`sd != 1`), SM75 fallback, and 100% deterministic zero-atomic backward.
// ============================================================================

template<typename T>
__device__ __forceinline__ float dot_warp(
    const T *a, int64_t sa, const T *b, int64_t sb, int d, int lane)
{
    float acc = 0.0f;
    for (int i = lane; i < d; i += 32) {
        acc = fmaf(Elem<T>::to_f32(a[i * sa]), Elem<T>::to_f32(b[i * sb]), acc);
    }
    return warp_sum(acc);
}

template<typename T>
__device__ __forceinline__ bool eval_score_dev(
    const FaSdpaMaskDesc &mask,
    uint64_t mask_base,
    uint64_t t_k,
    int k_lo, int k_hi,
    int r, int c,
    float raw_dot,
    float scale,
    float &score_out)
{
    if (mask.kind == FA_SDPA_MASK_BOOL) {
        uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
            mask_base + static_cast<uint64_t>(r) * t_k + static_cast<uint64_t>(c)];
        if (!mv) return false;
        score_out = raw_dot * scale;
        return true;
    }
    if (mask.kind == FA_SDPA_MASK_ADDITIVE_BIAS) {
        float bv = load_bias_at(mask, mask_base + static_cast<uint64_t>(r) * t_k + static_cast<uint64_t>(c));
        if (bv == -INFINITY) return false;
        score_out = fmaf(raw_dot, scale, bv);
        return true;
    }
    if (c < k_lo || c >= k_hi) return false;
    score_out = raw_dot * scale;
    return true;
}

// 1 warp per (b, h_q, q) row: exact online softmax, handles any D and arbitrary signed strides.
template<typename T, bool WRITE_LSE>
__global__ void sdpa_masked_general_fwd_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    T *__restrict__ O, FaMaskedSdpaStrides so,
    float *__restrict__ LSE,
    uint64_t total_bh)
{
    int warps_per_block = blockDim.x >> 5;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_blk;
    uint64_t bh = blockIdx.y;
    if (bh >= total_bh || q_idx >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);

    const T *Q_row = Q + static_cast<int64_t>(b) * sq.sb + static_cast<int64_t>(hq) * sq.sh
                       + static_cast<int64_t>(q_idx) * sq.st;
    const T *K_head = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh;
    const T *V_head = V + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
    T *O_row = O + static_cast<int64_t>(b) * so.sb + static_cast<int64_t>(hq) * so.sh
                 + static_cast<int64_t>(q_idx) * so.st;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
    }
    int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    int k_lo = 0, k_hi = 0;
    if (batch_is_active_dev(mask, b) && q_idx < eff_t_q && eff_t_k > 0) {
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens,
                           q_idx, k_lo, k_hi);
    }

    if (k_lo >= k_hi) {
        for (int i = lane; i < d; i += 32) O_row[i * so.sd] = Elem<T>::zero();
        if constexpr (WRITE_LSE) {
            if (lane == 0) LSE[bh * t_q + static_cast<uint64_t>(q_idx)] = -INFINITY;
        }
        return;
    }

    uint64_t mask_base = (mask.kind == FA_SDPA_MASK_BOOL || mask.kind == FA_SDPA_MASK_ADDITIVE_BIAS)
        ? mask_plane_offset(mask, b, hq, t_q, t_k)
        : 0ULL;

    // Pass 1: find exact row max & sum -> LSE (supports arbitrary D > 512 with zero extra regs!)
    float m = -INFINITY;
    float l = 0.0f;
    for (int c = k_lo; c < k_hi; ++c) {
        if (mask.kind == FA_SDPA_MASK_BOOL) {
            uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                mask_base + static_cast<uint64_t>(q_idx) * t_k + static_cast<uint64_t>(c)];
            if (!mv) continue;
        }
        float raw = dot_warp<T>(Q_row, sq.sd, K_head + static_cast<int64_t>(c) * sk.st, sk.sd, d, lane);
        float s = -INFINITY;
        if (!eval_score_dev<T>(mask, mask_base, t_k, k_lo, k_hi, q_idx, c, raw, scale, s)) continue;
        if (s > m) {
            l = isfinite(m) ? (l * expf(m - s) + 1.0f) : 1.0f;
            m = s;
        } else {
            l += expf(s - m);
        }
    }

    float lse = (l > 0.0f && isfinite(m)) ? (m + logf(l)) : -INFINITY;
    if constexpr (WRITE_LSE) {
        if (lane == 0) LSE[bh * t_q + static_cast<uint64_t>(q_idx)] = lse;
    }
    if (!isfinite(lse)) {
        for (int i = lane; i < d; i += 32) O_row[i * so.sd] = Elem<T>::zero();
        return;
    }

    // Pass 2: accumulate O_row in chunks of 32 dims (works for ANY D!)
    for (int d0 = 0; d0 < d; d0 += 32) {
        int di = d0 + lane;
        float acc = 0.0f;
        for (int c = k_lo; c < k_hi; ++c) {
            if (mask.kind == FA_SDPA_MASK_BOOL) {
                uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                    mask_base + static_cast<uint64_t>(q_idx) * t_k + static_cast<uint64_t>(c)];
                if (!mv) continue;
            }
            float raw = dot_warp<T>(Q_row, sq.sd, K_head + static_cast<int64_t>(c) * sk.st, sk.sd, d, lane);
            float s = -INFINITY;
            if (!eval_score_dev<T>(mask, mask_base, t_k, k_lo, k_hi, q_idx, c, raw, scale, s)) continue;
            float p = expf(s - lse);
            if (di < d) {
                acc = fmaf(p, Elem<T>::to_f32(V_head[static_cast<int64_t>(c) * sv.st + di * sv.sd]), acc);
            }
        }
        if (di < d) {
            O_row[di * so.sd] = Elem<T>::from_f32(acc);
        }
    }
}

// Streaming coalesced 64x64 boolean tile summary: 0 = all-false, 1 = mixed, 2 = all-true.
__global__ void sdpa_masked_bool_tile_summary_kernel(
    uint64_t t_q, uint64_t t_k,
    FaSdpaMaskDesc mask,
    uint8_t *__restrict__ tile_state)
{
    const uint64_t plane = static_cast<uint64_t>(blockIdx.y);
    const uint64_t qt = static_cast<uint64_t>(blockIdx.x);
    const uint64_t q_tiles = (t_q + 63ULL) / 64ULL;
    const uint64_t k_tiles = (t_k + 63ULL) / 64ULL;
    const int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), static_cast<int>(t_q));
    const int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), static_cast<int>(t_k));
    const int q_start = static_cast<int>(qt) * 64;
    const uint8_t *bm_plane = reinterpret_cast<const uint8_t *>(mask.mask_ptr) + plane * t_q * t_k;
    uint8_t *out_row = tile_state + (plane * q_tiles + qt) * k_tiles;

    if ((t_k & 63ULL) == 0ULL
        && (reinterpret_cast<uintptr_t>(mask.mask_ptr) & 15ULL) == 0ULL
        && eff_t_k == static_cast<int>(t_k))
    {
        __shared__ uint32_t s_nz[4][16];
        __shared__ uint32_t s_z[4][16];
        const int r_grp = threadIdx.x >> 6;
        const int c_u4 = threadIdx.x & 63;
        const int kt_loc = c_u4 >> 2;
        const bool full_q_slab = (q_start + 64 <= eff_t_q);
        const uint64_t row_stride_u4 = (t_k >> 4) * 4ULL;

        for (uint64_t kt_base = 0; kt_base < k_tiles; kt_base += 16ULL) {
            uint64_t kt = kt_base + static_cast<uint64_t>(kt_loc);
            uint32_t any_nz = 0u;
            uint32_t any_z = 0u;
            if (kt < k_tiles) {
                uint64_t col_u4 = kt_base * 4ULL + static_cast<uint64_t>(c_u4);
                if (full_q_slab) {
                    const uint4 *row_u4 = reinterpret_cast<const uint4 *>(
                        bm_plane + static_cast<uint64_t>(q_start + r_grp) * t_k) + col_u4;
                    #pragma unroll 4
                    for (int step = 0; step < 16; ++step) {
                        uint4 v = __ldcs(row_u4 + static_cast<uint64_t>(step) * row_stride_u4);
                        any_nz |= v.x | v.y | v.z | v.w;
                        any_z |= static_cast<uint32_t>(
                            swar_any_zero_u32(v.x) | swar_any_zero_u32(v.y)
                          | swar_any_zero_u32(v.z) | swar_any_zero_u32(v.w));
                    }
                } else {
                    any_z = 1u;
                    for (int step = 0; step < 16; ++step) {
                        int gr = q_start + step * 4 + r_grp;
                        if (gr < eff_t_q) {
                            uint4 v = __ldcs(reinterpret_cast<const uint4 *>(
                                bm_plane + static_cast<uint64_t>(gr) * t_k) + col_u4);
                            any_nz |= v.x | v.y | v.z | v.w;
                        }
                    }
                }
            }
            any_nz |= __shfl_xor_sync(0xffffffffu, any_nz, 1);
            any_nz |= __shfl_xor_sync(0xffffffffu, any_nz, 2);
            any_z  |= __shfl_xor_sync(0xffffffffu, any_z,  1);
            any_z  |= __shfl_xor_sync(0xffffffffu, any_z,  2);
            if ((c_u4 & 3) == 0) {
                s_nz[r_grp][kt_loc] = any_nz;
                s_z[r_grp][kt_loc]  = any_z;
            }
            __syncthreads();
            if (threadIdx.x < 16) {
                uint64_t kt_out = kt_base + static_cast<uint64_t>(threadIdx.x);
                if (kt_out < k_tiles) {
                    uint32_t nz = s_nz[0][threadIdx.x] | s_nz[1][threadIdx.x]
                                | s_nz[2][threadIdx.x] | s_nz[3][threadIdx.x];
                    uint32_t z  = s_z[0][threadIdx.x]  | s_z[1][threadIdx.x]
                                | s_z[2][threadIdx.x]  | s_z[3][threadIdx.x];
                    out_row[kt_out] = (nz == 0u) ? 0u : (z == 0u ? 2u : 1u);
                }
            }
            if (kt_base + 16ULL < k_tiles) {
                __syncthreads();
            }
        }
        return;
    }

    for (uint64_t kt = 0; kt < k_tiles; ++kt) {
        int k_start = static_cast<int>(kt) * 64;
        int local_nz = 0;
        int local_z = (q_start + 64 > eff_t_q || k_start + 64 > eff_t_k) ? 1 : 0;
        for (int idx = threadIdx.x; idx < 4096; idx += 256) {
            int gr = q_start + (idx >> 6);
            int gc = k_start + (idx & 63);
            if (gr < eff_t_q && gc < eff_t_k) {
                uint8_t v = bm_plane[static_cast<uint64_t>(gr) * t_k + static_cast<uint64_t>(gc)];
                local_nz |= (v != 0);
                local_z  |= (v == 0);
            }
        }
        int blk_nz = __syncthreads_or(local_nz);
        int blk_z  = __syncthreads_or(local_z);
        if (threadIdx.x == 0) {
            out_row[kt] = (blk_nz == 0) ? 0u : (blk_z == 0 ? 2u : 1u);
        }
    }
}

// Backward prep: D_row[b, h_q, q] = sum_d O[b, h_q, q, d] * dO[b, h_q, q, d]
// Optionally zeroes dq_accum_opt (FP32 [B, H_q, T_q, D]) in the same pass.
template<typename T>
__global__ void sdpa_masked_bwd_prep_kernel(
    uint64_t h_q, uint64_t t_q, int d,
    const T *__restrict__ O, FaMaskedSdpaStrides so,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    float *__restrict__ D_row,
    float *__restrict__ dq_accum_opt,
    uint64_t total_bh)
{
    int warps_per_block = blockDim.x >> 5;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_blk;
    uint64_t bh = blockIdx.y;
    if (bh >= total_bh || q_idx >= static_cast<int>(t_q)) return;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    const T *O_row  = O  + static_cast<int64_t>(b) * so.sb  + static_cast<int64_t>(hq) * so.sh  + static_cast<int64_t>(q_idx) * so.st;
    const T *dO_row = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh + static_cast<int64_t>(q_idx) * sdo.st;
    float sum = 0.0f;
    if constexpr (Elem<T>::IS_BF16 || Elem<T>::IS_F16) {
        if (so.sd == 1 && sdo.sd == 1 && (d & 7) == 0
            && (reinterpret_cast<uintptr_t>(O_row) & 15ULL) == 0ULL
            && (reinterpret_cast<uintptr_t>(dO_row) & 15ULL) == 0ULL)
        {
            const int d8 = d >> 3;
            const uint4 *ov = reinterpret_cast<const uint4 *>(O_row);
            const uint4 *dv = reinterpret_cast<const uint4 *>(dO_row);
            for (int i = lane; i < d8; i += 32) {
                uint4 a = ov[i], b4 = dv[i];
                float2 a0 = Elem<T>::unpack_u32(a.x), b0 = Elem<T>::unpack_u32(b4.x);
                float2 a1 = Elem<T>::unpack_u32(a.y), b1 = Elem<T>::unpack_u32(b4.y);
                float2 a2 = Elem<T>::unpack_u32(a.z), b2 = Elem<T>::unpack_u32(b4.z);
                float2 a3 = Elem<T>::unpack_u32(a.w), b3 = Elem<T>::unpack_u32(b4.w);
                sum += a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y
                     + a2.x * b2.x + a2.y * b2.y + a3.x * b3.x + a3.y * b3.y;
            }
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
        } else {
            sum = dot_warp<T>(O_row, so.sd, dO_row, sdo.sd, d, lane);
        }
    } else {
        sum = dot_warp<T>(O_row, so.sd, dO_row, sdo.sd, d, lane);
    }
    if (lane == 0) {
        D_row[bh * t_q + static_cast<uint64_t>(q_idx)] = sum;
    }
    if (dq_accum_opt) {
        float *dq_row = dq_accum_opt + (bh * t_q + static_cast<uint64_t>(q_idx)) * static_cast<uint64_t>(d);
        if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(dq_row) & 15ULL) == 0ULL) {
            float4 *dq4 = reinterpret_cast<float4 *>(dq_row);
            const int d4 = d >> 2;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = lane; i < d4; i += 32) {
                __stcs(dq4 + i, z4);
            }
        } else {
            for (int i = lane; i < d; i += 32) {
                dq_row[i] = 0.0f;
            }
        }
    }
}

// Recompute LSE (when !lse_valid) and/or D_row (when !has_o) without materializing O.
template<typename T>
__global__ void sdpa_masked_recompute_lse_drow_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V_opt, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    float *__restrict__ LSE,
    float *__restrict__ D_row,
    int need_lse,
    int need_drow,
    uint64_t total_bh)
{
    int warps_per_block = blockDim.x >> 5;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_blk;
    uint64_t bh = blockIdx.y;
    if (bh >= total_bh || q_idx >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);
    const T *Q_row  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh  + static_cast<int64_t>(q_idx) * sq.st;
    const T *K_head = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const T *dO_row = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh + static_cast<int64_t>(q_idx) * sdo.st;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
    }
    int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);
    int k_lo = 0, k_hi = 0;
    if (batch_is_active_dev(mask, b) && q_idx < eff_t_q && eff_t_k > 0) {
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, q_idx, k_lo, k_hi);
    }
    uint64_t mask_base = (mask.kind == FA_SDPA_MASK_BOOL || mask.kind == FA_SDPA_MASK_ADDITIVE_BIAS)
        ? mask_plane_offset(mask, b, hq, t_q, t_k)
        : 0ULL;

    float lse = need_lse ? -INFINITY : LSE[bh * t_q + static_cast<uint64_t>(q_idx)];
    if (need_lse) {
        float m = -INFINITY, l = 0.0f;
        for (int c = k_lo; c < k_hi; ++c) {
            if (mask.kind == FA_SDPA_MASK_BOOL) {
                uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                    mask_base + static_cast<uint64_t>(q_idx) * t_k + static_cast<uint64_t>(c)];
                if (!mv) continue;
            }
            float raw = dot_warp<T>(Q_row, sq.sd, K_head + static_cast<int64_t>(c) * sk.st, sk.sd, d, lane);
            float s = -INFINITY;
            if (!eval_score_dev<T>(mask, mask_base, t_k, k_lo, k_hi, q_idx, c, raw, scale, s)) continue;
            if (s > m) {
                l = isfinite(m) ? (l * expf(m - s) + 1.0f) : 1.0f;
                m = s;
            } else {
                l += expf(s - m);
            }
        }
        lse = (l > 0.0f && isfinite(m)) ? (m + logf(l)) : -INFINITY;
        if (lane == 0) LSE[bh * t_q + static_cast<uint64_t>(q_idx)] = lse;
    }

    if (need_drow) {
        float drow = 0.0f;
        if (isfinite(lse) && V_opt) {
            const T *V_head = V_opt + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh;
            for (int c = k_lo; c < k_hi; ++c) {
                if (mask.kind == FA_SDPA_MASK_BOOL) {
                    uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                        mask_base + static_cast<uint64_t>(q_idx) * t_k + static_cast<uint64_t>(c)];
                    if (!mv) continue;
                }
                float raw = dot_warp<T>(Q_row, sq.sd, K_head + static_cast<int64_t>(c) * sk.st, sk.sd, d, lane);
                float s = -INFINITY;
                if (!eval_score_dev<T>(mask, mask_base, t_k, k_lo, k_hi, q_idx, c, raw, scale, s)) continue;
                float p = expf(s - lse);
                float dp = dot_warp<T>(dO_row, sdo.sd, V_head + static_cast<int64_t>(c) * sv.st, sv.sd, d, lane);
                drow = fmaf(p, dp, drow);
            }
        }
        if (lane == 0) D_row[bh * t_q + static_cast<uint64_t>(q_idx)] = drow;
    }
}

// Deterministic zero-atomic dQ (1 warp per (b, h_q, q) row)
template<typename T>
__global__ void sdpa_masked_det_bwd_dq_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    T *__restrict__ dQ, FaMaskedSdpaStrides sdq,
    int accumulate_dq,
    uint64_t total_bh)
{
    int warps_per_block = blockDim.x >> 5;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_blk;
    uint64_t bh = blockIdx.y;
    if (bh >= total_bh || q_idx >= static_cast<int>(t_q)) return;

    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    uint64_t hkv = hq / (h_q / h_kv);
    const T *Q_row  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh  + static_cast<int64_t>(q_idx) * sq.st;
    const T *K_head = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh;
    const T *V_head = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh;
    const T *dO_row = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh + static_cast<int64_t>(q_idx) * sdo.st;
    T *dQ_row       = dQ + static_cast<int64_t>(b) * sdq.sb + static_cast<int64_t>(hq) * sdq.sh + static_cast<int64_t>(q_idx) * sdq.st;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
    }
    int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);
    float lse = LSE[bh * t_q + static_cast<uint64_t>(q_idx)];
    float dr  = D_row[bh * t_q + static_cast<uint64_t>(q_idx)];

    int k_lo = 0, k_hi = 0;
    if (batch_is_active_dev(mask, b) && q_idx < eff_t_q && eff_t_k > 0 && isfinite(lse)) {
        row_key_bounds_dev(mask, static_cast<int>(t_q), eff_t_k, active_segs, active_tokens, q_idx, k_lo, k_hi);
    }
    uint64_t mask_base = (mask.kind == FA_SDPA_MASK_BOOL || mask.kind == FA_SDPA_MASK_ADDITIVE_BIAS)
        ? mask_plane_offset(mask, b, hq, t_q, t_k)
        : 0ULL;

    for (int d0 = 0; d0 < d; d0 += 32) {
        int di = d0 + lane;
        float acc = 0.0f;
        for (int c = k_lo; c < k_hi; ++c) {
            if (mask.kind == FA_SDPA_MASK_BOOL) {
                uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                    mask_base + static_cast<uint64_t>(q_idx) * t_k + static_cast<uint64_t>(c)];
                if (!mv) continue;
            }
            const T *K_row = K_head + static_cast<int64_t>(c) * sk.st;
            float raw = dot_warp<T>(Q_row, sq.sd, K_row, sk.sd, d, lane);
            float s = -INFINITY;
            if (!eval_score_dev<T>(mask, mask_base, t_k, k_lo, k_hi, q_idx, c, raw, scale, s)) continue;
            float p = expf(s - lse);
            float dp = dot_warp<T>(dO_row, sdo.sd, V_head + static_cast<int64_t>(c) * sv.st, sv.sd, d, lane);
            float ds = p * (dp - dr) * scale;
            if (di < d) {
                acc = fmaf(ds, Elem<T>::to_f32(K_row[di * sk.sd]), acc);
            }
        }
        if (di < d) {
            float v = accumulate_dq ? (Elem<T>::to_f32(dQ_row[di * sdq.sd]) + acc) : acc;
            dQ_row[di * sdq.sd] = Elem<T>::from_f32(v);
        }
    }
}

// Deterministic zero-atomic dK & dV (1 warp per (b, h_kv, k) row, loops over GQA query heads)
template<typename T>
__global__ void sdpa_masked_det_bwd_dkdv_kernel(
    uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V_opt, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    T *__restrict__ dK_opt, FaMaskedSdpaStrides sdk,
    T *__restrict__ dV_opt, FaMaskedSdpaStrides sdv,
    int accumulate_dk, int accumulate_dv,
    uint64_t total_bkv)
{
    int warps_per_block = blockDim.x >> 5;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_idx = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_blk;
    uint64_t bkv = blockIdx.y;
    if (bkv >= total_bkv || k_idx >= static_cast<int>(t_k)) return;

    uint64_t b = bkv / h_kv;
    uint64_t hkv = bkv - b * h_kv;
    uint64_t gqa = h_q / h_kv;
    uint64_t hq_base = hkv * gqa;

    const T *K_row = K + static_cast<int64_t>(b) * sk.sb + static_cast<int64_t>(hkv) * sk.sh + static_cast<int64_t>(k_idx) * sk.st;
    const T *V_row = V_opt ? (V_opt + static_cast<int64_t>(b) * sv.sb + static_cast<int64_t>(hkv) * sv.sh + static_cast<int64_t>(k_idx) * sv.st) : nullptr;
    T *dK_row = dK_opt ? (dK_opt + static_cast<int64_t>(b) * sdk.sb + static_cast<int64_t>(hkv) * sdk.sh + static_cast<int64_t>(k_idx) * sdk.st) : nullptr;
    T *dV_row = dV_opt ? (dV_opt + static_cast<int64_t>(b) * sdv.sb + static_cast<int64_t>(hkv) * sdv.sh + static_cast<int64_t>(k_idx) * sdv.st) : nullptr;

    int active_segs = 0;
    int active_tokens = static_cast<int>(t_q);
    if (mask.kind == FA_SDPA_MASK_PACKED_CU_SEQLENS) {
        parse_packed_dev(mask, static_cast<int>(t_q), active_segs, active_tokens);
    }
    int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), active_tokens);
    int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), active_tokens);

    int q_lo = 0, q_hi = 0;
    if (batch_is_active_dev(mask, b) && k_idx < eff_t_k && eff_t_q > 0) {
        col_query_bounds_dev(mask, eff_t_q, eff_t_k, active_segs, active_tokens, k_idx, q_lo, q_hi);
    }

    for (int d0 = 0; d0 < d; d0 += 32) {
        int di = d0 + lane;
        float dk_acc = 0.0f;
        float dv_acc = 0.0f;
        for (uint64_t gq = 0; gq < gqa; ++gq) {
            uint64_t hq = hq_base + gq;
            uint64_t bh = b * h_q + hq;
            const T *Q_head  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh;
            const T *dO_head = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh;
            uint64_t mask_base = (mask.kind == FA_SDPA_MASK_BOOL || mask.kind == FA_SDPA_MASK_ADDITIVE_BIAS)
                ? mask_plane_offset(mask, b, hq, t_q, t_k)
                : 0ULL;

            for (int r = q_lo; r < q_hi; ++r) {
                float lse = LSE[bh * t_q + static_cast<uint64_t>(r)];
                if (!isfinite(lse)) continue;
                if (mask.kind == FA_SDPA_MASK_BOOL) {
                    uint8_t mv = reinterpret_cast<const uint8_t *>(mask.mask_ptr)[
                        mask_base + static_cast<uint64_t>(r) * t_k + static_cast<uint64_t>(k_idx)];
                    if (!mv) continue;
                }
                const T *Q_row  = Q_head  + static_cast<int64_t>(r) * sq.st;
                const T *dO_row = dO_head + static_cast<int64_t>(r) * sdo.st;
                float raw = dot_warp<T>(Q_row, sq.sd, K_row, sk.sd, d, lane);
                float s = -INFINITY;
                if (!eval_score_dev<T>(mask, mask_base, t_k, 0, eff_t_k, r, k_idx, raw, scale, s)) continue;
                float p = expf(s - lse);
                if (dV_row && di < d) {
                    dv_acc = fmaf(p, Elem<T>::to_f32(dO_row[di * sdo.sd]), dv_acc);
                }
                if (dK_row) {
                    float dp = dot_warp<T>(dO_row, sdo.sd, V_row, sv.sd, d, lane);
                    float ds = p * (dp - D_row[bh * t_q + static_cast<uint64_t>(r)]) * scale;
                    if (di < d) {
                        dk_acc = fmaf(ds, Elem<T>::to_f32(Q_row[di * sq.sd]), dk_acc);
                    }
                }
            }
        }
        if (di < d) {
            if (dK_row) {
                float v = accumulate_dk ? (Elem<T>::to_f32(dK_row[di * sdk.sd]) + dk_acc) : dk_acc;
                dK_row[di * sdk.sd] = Elem<T>::from_f32(v);
            }
            if (dV_row) {
                float v = accumulate_dv ? (Elem<T>::to_f32(dV_row[di * sdv.sd]) + dv_acc) : dv_acc;
                dV_row[di * sdv.sd] = Elem<T>::from_f32(v);
            }
        }
    }
}

// Deterministic zero-atomic dBias (1 warp per (bm, hm, q, k) output element!)
template<typename T, typename BiasT>
__global__ void sdpa_masked_det_bwd_dbias_kernel(
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, int d, float scale,
    FaSdpaMaskDesc mask,
    const T *__restrict__ Q, FaMaskedSdpaStrides sq,
    const T *__restrict__ K, FaMaskedSdpaStrides sk,
    const T *__restrict__ V, FaMaskedSdpaStrides sv,
    const T *__restrict__ dO, FaMaskedSdpaStrides sdo,
    const float *__restrict__ LSE,
    const float *__restrict__ D_row,
    BiasT *__restrict__ dBias,
    int accumulate_dbias)
{
    uint64_t warps_per_blk = blockDim.x >> 5;
    uint64_t elem = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    uint64_t mb = static_cast<uint64_t>(mask.mask_batch);
    uint64_t mh = static_cast<uint64_t>(mask.mask_heads);
    uint64_t total = mb * mh * t_q * t_k;
    if (elem >= total) return;

    uint64_t rem = elem;
    int kc = static_cast<int>(rem % t_k); rem /= t_k;
    int qr = static_cast<int>(rem % t_q); rem /= t_q;
    uint64_t hm = rem % mh; rem /= mh;
    uint64_t bm = rem;

    uint64_t b0 = (mb == 1) ? 0ULL : bm;
    uint64_t b1 = (mb == 1) ? batch : (bm + 1);
    uint64_t h0 = (mh == 1) ? 0ULL : hm;
    uint64_t h1 = (mh == 1) ? h_q : (hm + 1);
    uint64_t gqa = h_q / h_kv;

    int eff_t_q = effective_t_q_dev(mask, static_cast<int>(t_q), static_cast<int>(t_q));
    int eff_t_k = effective_t_k_dev(mask, static_cast<int>(t_k), static_cast<int>(t_k));
    float bv = load_bias_at(mask, elem);

    float sum = 0.0f;
    if (bv != -INFINITY && qr < eff_t_q && kc < eff_t_k) {
        for (uint64_t b = b0; b < b1; ++b) {
            if (!batch_is_active_dev(mask, b)) continue;
            for (uint64_t hq = h0; hq < h1; ++hq) {
                uint64_t bh = b * h_q + hq;
                float lse = LSE[bh * t_q + static_cast<uint64_t>(qr)];
                if (!isfinite(lse)) continue;
                uint64_t hkv = hq / gqa;
                const T *Q_row  = Q  + static_cast<int64_t>(b) * sq.sb  + static_cast<int64_t>(hq) * sq.sh  + static_cast<int64_t>(qr) * sq.st;
                const T *K_row  = K  + static_cast<int64_t>(b) * sk.sb  + static_cast<int64_t>(hkv) * sk.sh + static_cast<int64_t>(kc) * sk.st;
                const T *V_row  = V  + static_cast<int64_t>(b) * sv.sb  + static_cast<int64_t>(hkv) * sv.sh + static_cast<int64_t>(kc) * sv.st;
                const T *dO_row = dO + static_cast<int64_t>(b) * sdo.sb + static_cast<int64_t>(hq) * sdo.sh + static_cast<int64_t>(qr) * sdo.st;
                float raw = dot_warp<T>(Q_row, sq.sd, K_row, sk.sd, d, lane);
                float p = expf(fmaf(raw, scale, bv - lse));
                float dp = dot_warp<T>(dO_row, sdo.sd, V_row, sv.sd, d, lane);
                sum += p * (dp - D_row[bh * t_q + static_cast<uint64_t>(qr)]);
            }
        }
    }
    if (lane == 0) {
        float v = accumulate_dbias ? (Elem<BiasT>::to_f32(dBias[elem]) + sum) : sum;
        dBias[elem] = Elem<BiasT>::from_f32(v);
    }
}

// Vectorized FP32 -> T epilogue for dQ (and dBias)
template<typename T>
__global__ void sdpa_masked_f32_to_strided_kernel(
    uint64_t h_q, uint64_t t_q, uint64_t d,
    const float *__restrict__ src,
    T *__restrict__ dst, FaMaskedSdpaStrides sdst,
    int accumulate,
    uint64_t total_elems)
{
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    uint64_t di = idx % d;
    uint64_t tmp = idx / d;
    uint64_t qi = tmp % t_q;
    uint64_t bh = tmp / t_q;
    uint64_t b = bh / h_q;
    uint64_t hq = bh - b * h_q;
    T *out_p = dst + static_cast<int64_t>(b) * sdst.sb + static_cast<int64_t>(hq) * sdst.sh
                   + static_cast<int64_t>(qi) * sdst.st + static_cast<int64_t>(di) * sdst.sd;
    float v = src[idx];
    if (accumulate) v += Elem<T>::to_f32(*out_p);
    *out_p = Elem<T>::from_f32(v);
}

template<typename BiasT>
__global__ void sdpa_masked_f32_to_contig_kernel(
    uint64_t total,
    const float *__restrict__ src,
    BiasT *__restrict__ dst,
    int accumulate)
{
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = src[idx];
    if (accumulate) v += Elem<BiasT>::to_f32(dst[idx]);
    dst[idx] = Elem<BiasT>::from_f32(v);
}

template<typename BiasT>
__global__ void sdpa_masked_f32_to_contig_vec4_kernel(
    uint64_t total4,
    const float4 *__restrict__ src,
    BiasT *__restrict__ dst,
    int accumulate)
{
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    float4 v = __ldcs(src + idx);
    if constexpr (Elem<BiasT>::IS_BF16 || Elem<BiasT>::IS_F16) {
        uint2 *dst2 = reinterpret_cast<uint2 *>(dst) + idx;
        if (accumulate) {
            uint2 old = *dst2;
            float2 a = Elem<BiasT>::unpack_u32(old.x);
            float2 b = Elem<BiasT>::unpack_u32(old.y);
            v.x += a.x; v.y += a.y; v.z += b.x; v.w += b.y;
        }
        uint2 out = make_uint2(Elem<BiasT>::pack_u32(v.x, v.y), Elem<BiasT>::pack_u32(v.z, v.w));
        __stcs(dst2, out);
    } else {
        float4 *dst4 = reinterpret_cast<float4 *>(dst) + idx;
        if (accumulate) {
            float4 old = *dst4;
            v.x += old.x; v.y += old.y; v.z += old.z; v.w += old.w;
        }
        __stcs(dst4, v);
    }
}

template<typename BiasT>
inline int launch_f32_to_contig(
    Context *ctx, uint64_t total, const float *src, BiasT *dst, int accumulate)
{
    if (total == 0) return 0;
    size_t dst_align = (Elem<BiasT>::IS_BF16 || Elem<BiasT>::IS_F16) ? 8 : 16;
    if ((total & 3ULL) == 0ULL
        && (reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL
        && (reinterpret_cast<uintptr_t>(dst) & (dst_align - 1)) == 0ULL)
    {
        uint64_t total4 = total >> 2;
        unsigned blks = static_cast<unsigned>((total4 + 255ULL) / 256ULL);
        sdpa_masked_f32_to_contig_vec4_kernel<BiasT><<<blks, 256, 0, ctx->stream>>>(
            total4, reinterpret_cast<const float4 *>(src), dst, accumulate);
    } else {
        unsigned blks = static_cast<unsigned>((total + 255ULL) / 256ULL);
        sdpa_masked_f32_to_contig_kernel<BiasT><<<blks, 256, 0, ctx->stream>>>(
            total, src, dst, accumulate);
    }
    return rt(cudaGetLastError());
}

// ============================================================================
// Dynamic SMEM Sizing & Opt-In Preparation
// ============================================================================

inline int mask_mode_of(int32_t kind) {
    if (kind == FA_SDPA_MASK_BOOL) return MODE_BOOL;
    if (kind == FA_SDPA_MASK_ADDITIVE_BIAS) return MODE_BIAS;
    return MODE_RANGE;
}

template<int D, int MODE>
inline size_t tc_fwd_smem_bytes(int cc_major) {
    constexpr int BC = 64;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    constexpr int TILE_BYTES = BC * D8_SMEM * 16;
    if constexpr (MODE == MODE_BOOL) {
        return static_cast<size_t>(2 * TILE_BYTES + 64 * 8);
    } else {
        int bufs = (cc_major >= 8) ? 4 : 2;
        return static_cast<size_t>(bufs * TILE_BYTES);
    }
}

template<int D, int MODE>
inline size_t tc_bwd_fused_smem_bytes() {
    constexpr int BC = 64, BR = 64;
    constexpr int D8_SMEM = SmemTraits<D>::D8_SMEM;
    size_t base = static_cast<size_t>((2 * BC + 2 * BR) * D8_SMEM * 16
                                    + 2 * BR * 8 * 16
                                    + 2 * BR * 4);
    if constexpr (MODE == MODE_BOOL) base += 64 * 8;
    return base;
}

inline size_t f32_fwd_smem_bytes(int d, int mode) {
    size_t floats = static_cast<size_t>(64 * (d + 1) + 32 * 33);
    size_t bytes = floats * sizeof(float);
    if (mode == MODE_BOOL) bytes += 32 * 32;
    return bytes;
}

inline size_t f32_bwd_smem_bytes(int d, int mode) {
    size_t floats = static_cast<size_t>(128 * (d + 1) + 64 * 33 + 64);
    size_t bytes = floats * sizeof(float);
    if (mode == MODE_BOOL) bytes += 32 * 32;
    return bytes;
}

template<int D, int MODE>
inline size_t f32_fwd_fast_smem_bytes() {
    constexpr int BR = F32FastTraits<D>::BR_FWD;
    constexpr int BC = F32FastTraits<D>::BC_FWD;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    size_t bytes = static_cast<size_t>((BR + BC) * D_STRIDE + BR * 33) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<int D, int MODE>
inline size_t f32_bwd_dkdv_fast_smem_bytes() {
    constexpr int BC = F32FastTraits<D>::BC_DKDV;
    constexpr int BR = F32FastTraits<D>::BR_DKDV;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    size_t bytes = static_cast<size_t>(2 * (BC + BR) * D_STRIDE + BR * (BC + 4) + 2 * BR) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<int D, int MODE>
inline size_t f32_bwd_dq_fast_smem_bytes() {
    constexpr int BR = F32FastTraits<D>::BR_DQ;
    constexpr int BC = F32FastTraits<D>::BC_DQ;
    constexpr int D_STRIDE = F32FastTraits<D>::D_STRIDE;
    constexpr int VDS_FLOATS = (BC * D_STRIDE > BR * 36) ? (BC * D_STRIDE) : (BR * 36);
    size_t bytes = static_cast<size_t>((2 * BR + BC) * D_STRIDE + VDS_FLOATS + 2 * BR) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<typename KernelT>
inline void try_optin_smem(KernelT kernel, size_t bytes, int max_optin) {
    size_t cap = static_cast<size_t>(max_optin);
    size_t target = (bytes <= cap) ? bytes : cap;
    if (target > 48 * 1024) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(target));
        cudaGetLastError();
    }
}

template<int D, int MODE>
void prepare_f32_fast_one(int max_optin) {
    try_optin_smem(sdpa_masked_f32_fwd_fast_kernel<D, MODE, false>, f32_fwd_fast_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_fwd_fast_kernel<D, MODE, true>, f32_fwd_fast_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_dkdv_fast_kernel<D, MODE>, f32_bwd_dkdv_fast_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_dq_fast_kernel<D, MODE>, f32_bwd_dq_fast_smem_bytes<D, MODE>(), max_optin);
}

template<int D, int MODE>
inline size_t f32_fwd_fast256_smem_bytes() {
    constexpr int BR = F32Fast256Traits<D>::BR_FWD;
    constexpr int BC = F32Fast256Traits<D>::BC_FWD;
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    size_t bytes = static_cast<size_t>((BR + BC) * D_STRIDE + BC * (BR + 4)) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<int D, int MODE>
inline size_t f32_bwd_dkdv_fast256_smem_bytes() {
    constexpr int BC = F32Fast256Traits<D>::BC_DKDV;
    constexpr int BR = F32Fast256Traits<D>::BR_DKDV;
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    size_t bytes = static_cast<size_t>(2 * (BC + BR) * D_STRIDE + BR * (BC + 4) + 2 * BR) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<int D, int MODE>
inline size_t f32_bwd_dq_fast256_smem_bytes() {
    constexpr int BR = F32Fast256Traits<D>::BR_DQ;
    constexpr int BC = F32Fast256Traits<D>::BC_DQ;
    constexpr int D_STRIDE = F32Fast256Traits<D>::D_STRIDE;
    constexpr int DS_STRIDE = BR + 4;
    constexpr int VDS_FLOATS = (BC * D_STRIDE > BC * DS_STRIDE) ? (BC * D_STRIDE) : (BC * DS_STRIDE);
    size_t bytes = static_cast<size_t>((2 * BR + BC) * D_STRIDE + VDS_FLOATS + 2 * BR) * sizeof(float);
    if constexpr (MODE == MODE_BOOL) bytes += static_cast<size_t>(BR * BC);
    return bytes;
}

template<int D, int MODE>
void prepare_f32_fast256_one(int max_optin) {
    try_optin_smem(sdpa_masked_f32_fwd_fast256_kernel<D, MODE, false>, f32_fwd_fast256_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_fwd_fast256_kernel<D, MODE, true>, f32_fwd_fast256_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_dkdv_fast256_kernel<D, MODE>, f32_bwd_dkdv_fast256_smem_bytes<D, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_dq_fast256_kernel<D, MODE>, f32_bwd_dq_fast256_smem_bytes<D, MODE>(), max_optin);
}

template<int MODE>
void prepare_f32_fast_all_d(int max_optin) {
    prepare_f32_fast_one<32, MODE>(max_optin);
    prepare_f32_fast_one<96, MODE>(max_optin);
    prepare_f32_fast256_one<64, MODE>(max_optin);
    prepare_f32_fast256_one<128, MODE>(max_optin);
}

inline dim3 make_bh_grid(uint64_t total_bh, uint64_t tiles) {
    uint64_t group = umin64(total_bh, 8ULL);
    uint64_t z = (total_bh + group - 1ULL) / group;
    return dim3(static_cast<unsigned>(group), static_cast<unsigned>(tiles), static_cast<unsigned>(z));
}

template<int D, int MODE>
int launch_f32_fwd_fast_d(
    Context *ctx, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, FaSdpaMaskDesc mask,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    float *out, FaMaskedSdpaStrides so,
    float *lse_opt, uint64_t total_bh)
{
    constexpr uint64_t BR = static_cast<uint64_t>(F32FastTraits<D>::BR_FWD);
    size_t smem = f32_fwd_fast_smem_bytes<D, MODE>();
    dim3 grid = make_bh_grid(total_bh, (t_q + BR - 1ULL) / BR);
    if (lse_opt) {
        sdpa_masked_f32_fwd_fast_kernel<D, MODE, true><<<grid, 128, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
    } else {
        sdpa_masked_f32_fwd_fast_kernel<D, MODE, false><<<grid, 128, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

template<int D, int MODE>
int launch_f32_fwd_fast256_d(
    Context *ctx, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, FaSdpaMaskDesc mask,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    float *out, FaMaskedSdpaStrides so,
    float *lse_opt, uint64_t total_bh)
{
    constexpr uint64_t BR = static_cast<uint64_t>(F32Fast256Traits<D>::BR_FWD);
    size_t smem = f32_fwd_fast256_smem_bytes<D, MODE>();
    dim3 grid = make_bh_grid(total_bh, (t_q + BR - 1ULL) / BR);
    if (lse_opt) {
        sdpa_masked_f32_fwd_fast256_kernel<D, MODE, true><<<grid, 256, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
    } else {
        sdpa_masked_f32_fwd_fast256_kernel<D, MODE, false><<<grid, 256, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

template<int MODE>
int dispatch_f32_fwd_fast_mode(
    Context *ctx, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    float *out, FaMaskedSdpaStrides so,
    float *lse_opt, uint64_t total_bh)
{
    switch (d) {
        case 32:  return launch_f32_fwd_fast_d<32, MODE>(ctx, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
        case 64:  return launch_f32_fwd_fast256_d<64, MODE>(ctx, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
        case 96:  return launch_f32_fwd_fast_d<96, MODE>(ctx, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
        case 128: return launch_f32_fwd_fast256_d<128, MODE>(ctx, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
        default: return -1;
    }
}

template<int D, int MODE>
int launch_f32_bwd_fast256_d(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, FaSdpaMaskDesc mask, int max_optin,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    const float *do_in, FaMaskedSdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_opt, FaMaskedSdpaStrides sdq,
    float *dk_opt, FaMaskedSdpaStrides sdk,
    float *dv_opt, FaMaskedSdpaStrides sdv,
    float *dbias_f32_opt, int direct_dbias,
    int acc_dq, int acc_dk, int acc_dv, int acc_dbias,
    bool &ran_dq, bool &ran_dkdv)
{
    ran_dq = false;
    ran_dkdv = false;
    if ((dq_opt || dbias_f32_opt) && batch <= 65535ULL && h_q <= 65535ULL) {
        size_t smem = f32_bwd_dq_fast256_smem_bytes<D, MODE>();
        if (smem <= static_cast<size_t>(max_optin)) {
            constexpr uint64_t BR = static_cast<uint64_t>(F32Fast256Traits<D>::BR_DQ);
            dim3 grid(static_cast<unsigned>((t_q + BR - 1ULL) / BR),
                      static_cast<unsigned>(h_q),
                      static_cast<unsigned>(batch));
            sdpa_masked_f32_bwd_dq_fast256_kernel<D, MODE><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, mask,
                q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32,
                dq_opt, sdq, dbias_f32_opt, direct_dbias, acc_dq, acc_dbias);
            int st = rt(cudaGetLastError());
            if (st != 0) return st;
            ran_dq = true;
        }
    }
    if (dk_opt || dv_opt) {
        size_t smem = f32_bwd_dkdv_fast256_smem_bytes<D, MODE>();
        if (smem <= static_cast<size_t>(max_optin)) {
            constexpr uint64_t BC = static_cast<uint64_t>(F32Fast256Traits<D>::BC_DKDV);
            uint64_t total_bkv = batch * h_kv;
            dim3 grid = make_bh_grid(total_bkv, (t_k + BC - 1ULL) / BC);
            sdpa_masked_f32_bwd_dkdv_fast256_kernel<D, MODE><<<grid, 256, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, mask,
                q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32,
                dk_opt, sdk, dv_opt, sdv, acc_dk, acc_dv, total_bkv);
            int st = rt(cudaGetLastError());
            if (st != 0) return st;
            ran_dkdv = true;
        }
    }
    return 0;
}

template<int D, int MODE>
int launch_f32_bwd_fast_d(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, FaSdpaMaskDesc mask, int max_optin,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    const float *do_in, FaMaskedSdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_opt, FaMaskedSdpaStrides sdq,
    float *dk_opt, FaMaskedSdpaStrides sdk,
    float *dv_opt, FaMaskedSdpaStrides sdv,
    float *dbias_f32_opt, int direct_dbias,
    int acc_dq, int acc_dk, int acc_dv, int acc_dbias,
    bool &ran_dq, bool &ran_dkdv)
{
    ran_dq = false;
    ran_dkdv = false;
    if ((dq_opt || dbias_f32_opt) && batch <= 65535ULL && h_q <= 65535ULL) {
        size_t smem = f32_bwd_dq_fast_smem_bytes<D, MODE>();
        if (smem <= static_cast<size_t>(max_optin)) {
            constexpr uint64_t BR = static_cast<uint64_t>(F32FastTraits<D>::BR_DQ);
            dim3 grid(static_cast<unsigned>((t_q + BR - 1ULL) / BR),
                      static_cast<unsigned>(h_q),
                      static_cast<unsigned>(batch));
            sdpa_masked_f32_bwd_dq_fast_kernel<D, MODE><<<grid, 128, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, mask,
                q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32,
                dq_opt, sdq, dbias_f32_opt, direct_dbias, acc_dq, acc_dbias);
            int st = rt(cudaGetLastError());
            if (st != 0) return st;
            ran_dq = true;
        }
    }
    if (dk_opt || dv_opt) {
        size_t smem = f32_bwd_dkdv_fast_smem_bytes<D, MODE>();
        if (smem <= static_cast<size_t>(max_optin)) {
            constexpr uint64_t BC = static_cast<uint64_t>(F32FastTraits<D>::BC_DKDV);
            uint64_t total_bkv = batch * h_kv;
            dim3 grid = make_bh_grid(total_bkv, (t_k + BC - 1ULL) / BC);
            sdpa_masked_f32_bwd_dkdv_fast_kernel<D, MODE><<<grid, 128, smem, ctx->stream>>>(
                h_q, h_kv, t_q, t_k, scale, mask,
                q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32,
                dk_opt, sdk, dv_opt, sdv, acc_dk, acc_dv, total_bkv);
            int st = rt(cudaGetLastError());
            if (st != 0) return st;
            ran_dkdv = true;
        }
    }
    return 0;
}

template<int MODE>
int dispatch_f32_bwd_fast_mode(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask, int max_optin,
    const float *q, FaMaskedSdpaStrides sq,
    const float *k, FaMaskedSdpaStrides sk,
    const float *v, FaMaskedSdpaStrides sv,
    const float *do_in, FaMaskedSdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_opt, FaMaskedSdpaStrides sdq,
    float *dk_opt, FaMaskedSdpaStrides sdk,
    float *dv_opt, FaMaskedSdpaStrides sdv,
    float *dbias_f32_opt, int direct_dbias,
    int acc_dq, int acc_dk, int acc_dv, int acc_dbias,
    bool &ran_dq, bool &ran_dkdv)
{
    switch (d) {
        case 32:  return launch_f32_bwd_fast_d<32, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, max_optin, q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, dbias_f32_opt, direct_dbias, acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
        case 64:  return launch_f32_bwd_fast256_d<64, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, max_optin, q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, dbias_f32_opt, direct_dbias, acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
        case 96:  return launch_f32_bwd_fast_d<96, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, max_optin, q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, dbias_f32_opt, direct_dbias, acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
        case 128: return launch_f32_bwd_fast256_d<128, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, max_optin, q, sq, k, sk, v, sv, do_in, sdo, lse_f32, d_row_f32, dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, dbias_f32_opt, direct_dbias, acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
        default: ran_dq = false; ran_dkdv = false; return 0;
    }
}

template<typename T, int D, int MODE>
void prepare_tc_fwd_one(int cc_major, int max_optin) {
    size_t smem = tc_fwd_smem_bytes<D, MODE>(cc_major);
    try_optin_smem(sdpa_masked_tc_fwd_64x64_kernel<T, D, MODE, false>, smem, max_optin);
    try_optin_smem(sdpa_masked_tc_fwd_64x64_kernel<T, D, MODE, true>, smem, max_optin);
}

template<typename T, int MODE>
void prepare_tc_all_d(int cc_major, int max_optin) {
    prepare_tc_fwd_one<T, 32, MODE>(cc_major, max_optin);
    prepare_tc_fwd_one<T, 64, MODE>(cc_major, max_optin);
    prepare_tc_fwd_one<T, 80, MODE>(cc_major, max_optin);
    prepare_tc_fwd_one<T, 96, MODE>(cc_major, max_optin);
    prepare_tc_fwd_one<T, 128, MODE>(cc_major, max_optin);
    try_optin_smem(sdpa_masked_tc_bwd_fused_4w_kernel<T, 32, MODE>, tc_bwd_fused_smem_bytes<32, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_tc_bwd_fused_4w_kernel<T, 64, MODE>, tc_bwd_fused_smem_bytes<64, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_tc_bwd_fused_8w_kernel<T, 80, MODE>, tc_bwd_fused_smem_bytes<80, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_tc_bwd_fused_8w_kernel<T, 96, MODE>, tc_bwd_fused_smem_bytes<96, MODE>(), max_optin);
    try_optin_smem(sdpa_masked_tc_bwd_fused_8w_kernel<T, 128, MODE>, tc_bwd_fused_smem_bytes<128, MODE>(), max_optin);
}

// ============================================================================
// Launch Dispatch Helpers
// ============================================================================

template<typename T, int D, int MODE>
int launch_tc_fwd_d(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k,
    float scale, FaSdpaMaskDesc mask,
    const T *q, FaMaskedSdpaStrides sq,
    const T *k, FaMaskedSdpaStrides sk,
    const T *v, FaMaskedSdpaStrides sv,
    T *out, FaMaskedSdpaStrides so,
    float *lse_opt, uint64_t total_bh,
    uint8_t *bool_tile_state_out_opt)
{
    size_t smem = tc_fwd_smem_bytes<D, MODE>(ctx->cc_major);
    uint64_t q_tiles = (t_q + 63ULL) / 64ULL;
    int grid_b_inner = ((MODE == MODE_BIAS || MODE == MODE_BOOL)
                        && mask.mask_batch == 1 && batch > 1
                        && batch <= 65535ULL && h_q <= 65535ULL && q_tiles <= 65535ULL)
                     ? 1 : 0;
    dim3 grid = grid_b_inner
        ? dim3(static_cast<unsigned>(batch), static_cast<unsigned>(q_tiles), static_cast<unsigned>(h_q))
        : make_bh_grid(total_bh, q_tiles);
    if (lse_opt) {
        sdpa_masked_tc_fwd_64x64_kernel<T, D, MODE, true><<<grid, 128, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, grid_b_inner, bool_tile_state_out_opt);
    } else {
        sdpa_masked_tc_fwd_64x64_kernel<T, D, MODE, false><<<grid, 128, smem, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, nullptr, total_bh, grid_b_inner, bool_tile_state_out_opt);
    }
    return rt(cudaGetLastError());
}

template<typename T, int MODE>
int dispatch_tc_fwd_mode(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask,
    const T *q, FaMaskedSdpaStrides sq,
    const T *k, FaMaskedSdpaStrides sk,
    const T *v, FaMaskedSdpaStrides sv,
    T *out, FaMaskedSdpaStrides so,
    float *lse_opt, uint64_t total_bh,
    uint8_t *bool_tile_state_out_opt)
{
    switch (d) {
        case 32:  return launch_tc_fwd_d<T, 32, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        case 64:  return launch_tc_fwd_d<T, 64, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        case 80:  return launch_tc_fwd_d<T, 80, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        case 96:  return launch_tc_fwd_d<T, 96, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        case 128: return launch_tc_fwd_d<T, 128, MODE>(ctx, batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        default: return -1;
    }
}

template<typename T>
int dispatch_half_fwd(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask,
    const T *q, FaMaskedSdpaStrides sq,
    const T *k, FaMaskedSdpaStrides sk,
    const T *v, FaMaskedSdpaStrides sv,
    T *out, FaMaskedSdpaStrides so,
    float *lse_opt,
    uint8_t *bool_tile_state_out_opt)
{
    uint64_t total_bh = batch * h_q;
    bool tc_arch_ok = Elem<T>::IS_BF16 ? (ctx->cc_major >= 8)
                                       : (ctx->cc_major > 7 || (ctx->cc_major == 7 && ctx->cc_minor >= 5));
    bool tc_shape_ok = (d == 32 || d == 64 || d == 80 || d == 96 || d == 128)
                    && sq.sd == 1 && sk.sd == 1 && sv.sd == 1 && so.sd == 1
                    && (sq.st % 8 == 0) && (sk.st % 8 == 0) && (sv.st % 8 == 0) && (so.st % 8 == 0)
                    && (reinterpret_cast<uintptr_t>(q) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(k) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(v) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(out) % 16 == 0);
    if (tc_arch_ok && tc_shape_ok) {
        int mode = mask_mode_of(mask.kind);
        if (mode == MODE_RANGE) return dispatch_tc_fwd_mode<T, MODE_RANGE>(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, nullptr);
        if (mode == MODE_BOOL)  return dispatch_tc_fwd_mode<T, MODE_BOOL>(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, bool_tile_state_out_opt);
        return dispatch_tc_fwd_mode<T, MODE_BIAS>(ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh, nullptr);
    }

    dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
    if (lse_opt) {
        sdpa_masked_general_fwd_kernel<T, true><<<grid, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, q, sq, k, sk, v, sv, out, so, lse_opt, total_bh);
    } else {
        sdpa_masked_general_fwd_kernel<T, false><<<grid, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, q, sq, k, sk, v, sv, out, so, nullptr, total_bh);
    }
    int st = rt(cudaGetLastError());
    if (st != 0) return st;
    if (mask.kind == FA_SDPA_MASK_BOOL && bool_tile_state_out_opt != nullptr) {
        uint64_t q_tiles = (t_q + 63ULL) / 64ULL;
        uint64_t mask_planes = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads);
        if (q_tiles <= 65535ULL && mask_planes <= 65535ULL) {
            dim3 gsum(static_cast<unsigned>(q_tiles), static_cast<unsigned>(mask_planes), 1);
            sdpa_masked_bool_tile_summary_kernel<<<gsum, 256, 0, ctx->stream>>>(
                t_q, t_k, mask, bool_tile_state_out_opt);
            st = rt(cudaGetLastError());
        }
    }
    return st;
}

template<typename T, int MODE>
int dispatch_tc_bwd_fused_mode(
    Context *ctx, uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask,
    const T *q, FaMaskedSdpaStrides sq,
    const T *k, FaMaskedSdpaStrides sk,
    const T *v, FaMaskedSdpaStrides sv,
    const T *do_in, FaMaskedSdpaStrides sdo,
    const float *lse_f32, const float *d_row_f32,
    float *dq_accum,
    T *dk_opt, FaMaskedSdpaStrides sdk,
    T *dv_opt, FaMaskedSdpaStrides sdv,
    float *dbias_f32_opt, int direct_dbias,
    int acc_dk, int acc_dv, int acc_dbias,
    const uint8_t *bool_tile_state_opt)
{
    uint64_t total_bkv = batch * h_kv;
    uint64_t k_tiles = (t_k + 63ULL) / 64ULL;
    int grid_b_inner = ((MODE == MODE_BIAS || MODE == MODE_BOOL)
                        && mask.mask_batch == 1 && batch > 1
                        && batch <= 65535ULL && h_kv <= 65535ULL && k_tiles <= 65535ULL)
                     ? 1 : 0;
    dim3 grid = grid_b_inner
        ? dim3(static_cast<unsigned>(batch), static_cast<unsigned>(k_tiles), static_cast<unsigned>(h_kv))
        : make_bh_grid(total_bkv, k_tiles);
    switch (d) {
        case 32:
            sdpa_masked_tc_bwd_fused_4w_kernel<T, 32, MODE><<<grid, 128, tc_bwd_fused_smem_bytes<32, MODE>(), ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, do_in, sdo,
                lse_f32, d_row_f32, dq_accum, dk_opt, sdk, dv_opt, sdv,
                dbias_f32_opt, direct_dbias, acc_dk, acc_dv, acc_dbias, total_bkv, grid_b_inner, bool_tile_state_opt);
            return rt(cudaGetLastError());
        case 64:
            sdpa_masked_tc_bwd_fused_4w_kernel<T, 64, MODE><<<grid, 128, tc_bwd_fused_smem_bytes<64, MODE>(), ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, do_in, sdo,
                lse_f32, d_row_f32, dq_accum, dk_opt, sdk, dv_opt, sdv,
                dbias_f32_opt, direct_dbias, acc_dk, acc_dv, acc_dbias, total_bkv, grid_b_inner, bool_tile_state_opt);
            return rt(cudaGetLastError());
        case 80:
            sdpa_masked_tc_bwd_fused_8w_kernel<T, 80, MODE><<<grid, 256, tc_bwd_fused_smem_bytes<80, MODE>(), ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, do_in, sdo,
                lse_f32, d_row_f32, dq_accum, dk_opt, sdk, dv_opt, sdv,
                dbias_f32_opt, direct_dbias, acc_dk, acc_dv, acc_dbias, total_bkv, grid_b_inner, bool_tile_state_opt);
            return rt(cudaGetLastError());
        case 96:
            sdpa_masked_tc_bwd_fused_8w_kernel<T, 96, MODE><<<grid, 256, tc_bwd_fused_smem_bytes<96, MODE>(), ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, do_in, sdo,
                lse_f32, d_row_f32, dq_accum, dk_opt, sdk, dv_opt, sdv,
                dbias_f32_opt, direct_dbias, acc_dk, acc_dv, acc_dbias, total_bkv, grid_b_inner, bool_tile_state_opt);
            return rt(cudaGetLastError());
        case 128:
            sdpa_masked_tc_bwd_fused_8w_kernel<T, 128, MODE><<<grid, 256, tc_bwd_fused_smem_bytes<128, MODE>(), ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, scale, mask, q, sq, k, sk, v, sv, do_in, sdo,
                lse_f32, d_row_f32, dq_accum, dk_opt, sdk, dv_opt, sdv,
                dbias_f32_opt, direct_dbias, acc_dk, acc_dv, acc_dbias, total_bkv, grid_b_inner, bool_tile_state_opt);
            return rt(cudaGetLastError());
        default:
            return -1;
    }
}

template<typename T>
int dispatch_bwd_typed(
    Context *ctx,
    uint64_t batch, uint64_t h_q, uint64_t h_kv, uint64_t t_q, uint64_t t_k, uint64_t d,
    float scale, FaSdpaMaskDesc mask, int allow_nondeterministic,
    const T *q, FaMaskedSdpaStrides sq,
    const T *k, FaMaskedSdpaStrides sk,
    const T *v_opt, FaMaskedSdpaStrides sv,
    const T *o_opt, FaMaskedSdpaStrides so,
    const T *do_in, FaMaskedSdpaStrides sdo,
    float *lse_f32, int lse_valid,
    float *d_row_f32,
    float *dq_accum_f32_opt,
    float *dbias_accum_f32_opt,
    uint8_t *bool_tile_state_opt,
    int bool_tile_state_valid,
    T *dq_opt, FaMaskedSdpaStrides sdq,
    T *dk_opt, FaMaskedSdpaStrides sdk,
    T *dv_opt, FaMaskedSdpaStrides sdv,
    void *dbias_opt,
    int acc_dq, int acc_dk, int acc_dv, int acc_dbias)
{
    uint64_t total_bh = batch * h_q;
    uint64_t total_bkv = batch * h_kv;
    if (total_bh == 0 || t_q == 0 || t_k == 0 || d == 0) return 0;

    // 1. Ensure LSE and D_row are populated cleanly on the active stream.
    int need_drow = (dq_opt || dk_opt || dbias_opt) ? 1 : 0;
    bool zero_dq_in_prep = (lse_valid && o_opt && need_drow)
        && allow_nondeterministic
        && (dq_opt != nullptr)
        && (dq_accum_f32_opt != nullptr)
        && (Elem<T>::IS_BF16 || Elem<T>::IS_F16);
    if (lse_valid && o_opt && need_drow) {
        dim3 gprep(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
        sdpa_masked_bwd_prep_kernel<T><<<gprep, 128, 0, ctx->stream>>>(
            h_q, t_q, static_cast<int>(d), o_opt, so, do_in, sdo, d_row_f32,
            zero_dq_in_prep ? dq_accum_f32_opt : nullptr, total_bh);
        int st = rt(cudaGetLastError());
        if (st != 0) return st;
    } else if (!lse_valid || (need_drow && !o_opt)) {
        dim3 gre(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
        sdpa_masked_recompute_lse_drow_kernel<T><<<gre, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
            q, sq, k, sk, v_opt, sv, do_in, sdo,
            lse_f32, d_row_f32, lse_valid ? 0 : 1, need_drow, total_bh);
        int st = rt(cudaGetLastError());
        if (st != 0) return st;
    }

    int mode = mask_mode_of(mask.kind);
    bool want_dbias = (dbias_opt != nullptr && mode == MODE_BIAS);
    bool direct_dbias = want_dbias
                     && (mask.ctrl_opt == nullptr)
                     && (static_cast<uint64_t>(mask.mask_batch) == batch)
                     && (static_cast<uint64_t>(mask.mask_heads) == h_q)
                     && (mask.bias_dtype == 0);
    bool fused_dbias_ok = !want_dbias || direct_dbias || (dbias_accum_f32_opt != nullptr);
    bool need_v = (dq_opt != nullptr) || (dk_opt != nullptr) || want_dbias;

    // 1b. Fast zero-atomic compile-time-D FP32 FlashAttention-2 backward (0-spill LDS.128, D in {32,64,96,128}).
    if constexpr (!Elem<T>::IS_BF16 && !Elem<T>::IS_F16) {
        bool f32_fast_shape = (d == 32 || d == 64 || d == 96 || d == 128)
            && sq.sd == 1 && sk.sd == 1 && (!need_v || (v_opt != nullptr && sv.sd == 1)) && sdo.sd == 1
            && (!dq_opt || sdq.sd == 1)
            && (!dk_opt || sdk.sd == 1)
            && (!dv_opt || sdv.sd == 1);
        if (f32_fast_shape) {
            int max_optin = 48 * 1024;
            cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, ctx->device);
            const float *v_eff = v_opt ? v_opt : k;
            FaMaskedSdpaStrides sv_eff = v_opt ? sv : sk;

            bool fast_dbias_in_dq = false;
            bool dbias_direct_atomic_f32 = false;
            float *db_target = nullptr;
            if (want_dbias) {
                if (direct_dbias) {
                    db_target = reinterpret_cast<float *>(dbias_opt);
                    fast_dbias_in_dq = true;
                } else if (allow_nondeterministic && mask.bias_dtype == 0) {
                    if (!acc_dbias) {
                        uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                        int st = rt(cudaMemsetAsync(dbias_opt, 0, db_n * sizeof(float), ctx->stream));
                        if (st != 0) return st;
                    }
                    db_target = reinterpret_cast<float *>(dbias_opt);
                    fast_dbias_in_dq = true;
                    dbias_direct_atomic_f32 = true;
                } else if (allow_nondeterministic && dbias_accum_f32_opt != nullptr) {
                    uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                    int st = rt(cudaMemsetAsync(dbias_accum_f32_opt, 0, db_n * sizeof(float), ctx->stream));
                    if (st != 0) return st;
                    db_target = dbias_accum_f32_opt;
                    fast_dbias_in_dq = true;
                }
            }

            bool ran_dq = false, ran_dkdv = false;
            int st = 0;
            if (mode == MODE_RANGE) {
                st = dispatch_f32_bwd_fast_mode<MODE_RANGE>(
                    ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, max_optin,
                    q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                    dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                    acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
            } else if (mode == MODE_BOOL) {
                st = dispatch_f32_bwd_fast_mode<MODE_BOOL>(
                    ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, max_optin,
                    q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                    dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                    acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
            } else {
                st = dispatch_f32_bwd_fast_mode<MODE_BIAS>(
                    ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, max_optin,
                    q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                    dq_opt, sdq, dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                    acc_dq, acc_dk, acc_dv, acc_dbias, ran_dq, ran_dkdv);
            }
            if (st != 0) return st;

            if (ran_dq) {
                if (fast_dbias_in_dq && !direct_dbias && !dbias_direct_atomic_f32) {
                    uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                    if (mask.bias_dtype == 1) {
                        st = launch_f32_to_contig<__nv_bfloat16>(
                            ctx, db_n, dbias_accum_f32_opt, reinterpret_cast<__nv_bfloat16 *>(dbias_opt), acc_dbias);
                    } else {
                        st = launch_f32_to_contig<__half>(
                            ctx, db_n, dbias_accum_f32_opt, reinterpret_cast<__half *>(dbias_opt), acc_dbias);
                    }
                    if (st != 0) return st;
                }
                dq_opt = nullptr;
                if (fast_dbias_in_dq) want_dbias = false;
            }
            if (ran_dkdv) {
                dk_opt = nullptr;
                dv_opt = nullptr;
            }
            if (!dq_opt && !dk_opt && !dv_opt && !want_dbias) {
                return 0;
            }
        }
    }

    // 2. Fast single-pass fused 5-matmul backward when allowed and aligned.
    if (allow_nondeterministic && fused_dbias_ok && (!need_v || v_opt != nullptr)) {
        const T *v_eff = v_opt ? v_opt : k;
        FaMaskedSdpaStrides sv_eff = v_opt ? sv : sk;
        bool use_dq = (dq_opt != nullptr);
        if (!use_dq || dq_accum_f32_opt != nullptr) {
            bool launched_fused = false;
            int max_optin = 48 * 1024;
            cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, ctx->device);

            if constexpr (Elem<T>::IS_BF16 || Elem<T>::IS_F16) {
                bool tc_arch_ok = Elem<T>::IS_BF16
                    ? (ctx->cc_major >= 8)
                    : ((ctx->cc_major >= 8) || (ctx->cc_major == 7 && ctx->cc_minor >= 5 && (d == 32 || d == 64)));
                bool tc_shape_ok = (d == 32 || d == 64 || d == 80 || d == 96 || d == 128)
                    && sq.sd == 1 && sk.sd == 1 && sv_eff.sd == 1 && sdo.sd == 1
                    && (!dk_opt || (sdk.sd == 1 && sdk.st % 8 == 0 && reinterpret_cast<uintptr_t>(dk_opt) % 16 == 0))
                    && (!dv_opt || (sdv.sd == 1 && sdv.st % 8 == 0 && reinterpret_cast<uintptr_t>(dv_opt) % 16 == 0))
                    && (sq.st % 8 == 0) && (sk.st % 8 == 0) && (sv_eff.st % 8 == 0) && (sdo.st % 8 == 0)
                    && (reinterpret_cast<uintptr_t>(q) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(k) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(v_eff) % 16 == 0)
                    && (reinterpret_cast<uintptr_t>(do_in) % 16 == 0);
                if (tc_arch_ok && tc_shape_ok) {
                    if (use_dq && !zero_dq_in_prep) {
                        int st = rt(cudaMemsetAsync(dq_accum_f32_opt, 0, total_bh * t_q * d * sizeof(float), ctx->stream));
                        if (st != 0) return st;
                    }
                    float *db_target = nullptr;
                    if (want_dbias) {
                        if (direct_dbias) {
                            db_target = reinterpret_cast<float *>(dbias_opt);
                        } else {
                            uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                            int st = rt(cudaMemsetAsync(dbias_accum_f32_opt, 0, db_n * sizeof(float), ctx->stream));
                            if (st != 0) return st;
                            db_target = dbias_accum_f32_opt;
                        }
                    }
                    const uint8_t *tile_state_arg = nullptr;
                    if (mode == MODE_BOOL && bool_tile_state_opt != nullptr) {
                        if (bool_tile_state_valid != 0) {
                            tile_state_arg = bool_tile_state_opt;
                        } else {
                            uint64_t q_tiles = (t_q + 63ULL) / 64ULL;
                            uint64_t mask_planes = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads);
                            if (q_tiles <= 65535ULL && mask_planes <= 65535ULL) {
                                dim3 gsum(static_cast<unsigned>(q_tiles), static_cast<unsigned>(mask_planes), 1);
                                sdpa_masked_bool_tile_summary_kernel<<<gsum, 256, 0, ctx->stream>>>(
                                    t_q, t_k, mask, bool_tile_state_opt);
                                int st = rt(cudaGetLastError());
                                if (st != 0) return st;
                                tile_state_arg = bool_tile_state_opt;
                            }
                        }
                    }
                    int st = 0;
                    if (mode == MODE_RANGE) {
                        st = dispatch_tc_bwd_fused_mode<T, MODE_RANGE>(
                            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, nullptr);
                    } else if (mode == MODE_BOOL) {
                        st = dispatch_tc_bwd_fused_mode<T, MODE_BOOL>(
                            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, tile_state_arg);
                    } else {
                        st = dispatch_tc_bwd_fused_mode<T, MODE_BIAS>(
                            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, nullptr);
                    }
                    if (st != 0) return st;
                    launched_fused = true;
                }
            } else {
                // FP32 register-tiled fused 5-matmul backward
                size_t smem = f32_bwd_smem_bytes(static_cast<int>(d), mode);
                bool f32_ok = (d <= 128) && (smem <= static_cast<size_t>(max_optin))
                    && sq.sd == 1 && sk.sd == 1 && sv_eff.sd == 1 && sdo.sd == 1
                    && (!dk_opt || sdk.sd == 1) && (!dv_opt || sdv.sd == 1);
                if (f32_ok) {
                    if (use_dq) {
                        int st = rt(cudaMemsetAsync(dq_accum_f32_opt, 0, total_bh * t_q * d * sizeof(float), ctx->stream));
                        if (st != 0) return st;
                    }
                    float *db_target = nullptr;
                    if (want_dbias) {
                        if (direct_dbias) {
                            db_target = reinterpret_cast<float *>(dbias_opt);
                        } else {
                            uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                            int st = rt(cudaMemsetAsync(dbias_accum_f32_opt, 0, db_n * sizeof(float), ctx->stream));
                            if (st != 0) return st;
                            db_target = dbias_accum_f32_opt;
                        }
                    }
                    uint64_t k_tiles = (t_k + 31ULL) / 32ULL;
                    dim3 grid = make_bh_grid(total_bkv, k_tiles);
                    if (mode == MODE_RANGE) {
                        sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_RANGE><<<grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, total_bkv);
                    } else if (mode == MODE_BOOL) {
                        sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_BOOL><<<grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, total_bkv);
                    } else {
                        sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_BIAS><<<grid, 128, smem, ctx->stream>>>(
                            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                            q, sq, k, sk, v_eff, sv_eff, do_in, sdo, lse_f32, d_row_f32,
                            use_dq ? dq_accum_f32_opt : nullptr,
                            dk_opt, sdk, dv_opt, sdv, db_target, direct_dbias ? 1 : 0,
                            acc_dk, acc_dv, acc_dbias, total_bkv);
                    }
                    int st = rt(cudaGetLastError());
                    if (st != 0) return st;
                    launched_fused = true;
                }
            }

            if (launched_fused) {
                if (use_dq) {
                    uint64_t n = total_bh * t_q * d;
                    bool dq_contig = (sdq.sd == 1)
                        && (sdq.st == static_cast<int64_t>(d))
                        && (sdq.sh == static_cast<int64_t>(t_q * d))
                        && (batch <= 1 || sdq.sb == static_cast<int64_t>(h_q * t_q * d));
                    int st = 0;
                    if (dq_contig) {
                        st = launch_f32_to_contig<T>(ctx, n, dq_accum_f32_opt, dq_opt, acc_dq);
                    } else {
                        unsigned blks = static_cast<unsigned>((n + 255ULL) / 256ULL);
                        sdpa_masked_f32_to_strided_kernel<T><<<blks, 256, 0, ctx->stream>>>(
                            h_q, t_q, d, dq_accum_f32_opt, dq_opt, sdq, acc_dq, n);
                        st = rt(cudaGetLastError());
                    }
                    if (st != 0) return st;
                }
                if (want_dbias && !direct_dbias) {
                    uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
                    int st = 0;
                    if (mask.bias_dtype == 0) {
                        st = launch_f32_to_contig<float>(
                            ctx, db_n, dbias_accum_f32_opt, reinterpret_cast<float *>(dbias_opt), acc_dbias);
                    } else if (mask.bias_dtype == 1) {
                        st = launch_f32_to_contig<__nv_bfloat16>(
                            ctx, db_n, dbias_accum_f32_opt, reinterpret_cast<__nv_bfloat16 *>(dbias_opt), acc_dbias);
                    } else {
                        st = launch_f32_to_contig<__half>(
                            ctx, db_n, dbias_accum_f32_opt, reinterpret_cast<__half *>(dbias_opt), acc_dbias);
                    }
                    if (st != 0) return st;
                }
                return 0;
            }
        }
    }

    // 3. Deterministic zero-atomic / general fallback path (handles all D, strides, SM75, strict determinism)
    if (dq_opt) {
        dim3 gdq(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
        sdpa_masked_det_bwd_dq_kernel<T><<<gdq, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
            q, sq, k, sk, v_opt, sv, do_in, sdo, lse_f32, d_row_f32, dq_opt, sdq, acc_dq, total_bh);
        int st = rt(cudaGetLastError());
        if (st != 0) return st;
    }
    if (dk_opt || dv_opt) {
        dim3 gkv(static_cast<unsigned>((t_k + 3ULL) / 4ULL), static_cast<unsigned>(total_bkv), 1);
        sdpa_masked_det_bwd_dkdv_kernel<T><<<gkv, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
            q, sq, k, sk, v_opt, sv, do_in, sdo, lse_f32, d_row_f32,
            dk_opt, sdk, dv_opt, sdv, acc_dk, acc_dv, total_bkv);
        int st = rt(cudaGetLastError());
        if (st != 0) return st;
    }
    if (want_dbias) {
        uint64_t db_n = static_cast<uint64_t>(mask.mask_batch) * static_cast<uint64_t>(mask.mask_heads) * t_q * t_k;
        unsigned blks = static_cast<unsigned>((db_n + 3ULL) / 4ULL);
        if (mask.bias_dtype == 0) {
            sdpa_masked_det_bwd_dbias_kernel<T, float><<<blks, 128, 0, ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                q, sq, k, sk, v_opt, sv, do_in, sdo, lse_f32, d_row_f32,
                reinterpret_cast<float *>(dbias_opt), acc_dbias);
        } else if (mask.bias_dtype == 1) {
            sdpa_masked_det_bwd_dbias_kernel<T, __nv_bfloat16><<<blks, 128, 0, ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                q, sq, k, sk, v_opt, sv, do_in, sdo, lse_f32, d_row_f32,
                reinterpret_cast<__nv_bfloat16 *>(dbias_opt), acc_dbias);
        } else {
            sdpa_masked_det_bwd_dbias_kernel<T, __half><<<blks, 128, 0, ctx->stream>>>(
                batch, h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
                q, sq, k, sk, v_opt, sv, do_in, sdo, lse_f32, d_row_f32,
                reinterpret_cast<__half *>(dbias_opt), acc_dbias);
        }
        int st = rt(cudaGetLastError());
        if (st != 0) return st;
    }
    return 0;
}

} // namespace

extern "C" int fa_cuda_sdpa_masked_prepare(Context *ctx) {
    if (!ctx) return 1;
    int st = activate(ctx);
    if (st != 0) return st;

    int max_optin = 48 * 1024;
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, ctx->device);
    cudaGetLastError();

    if (ctx->cc_major >= 8) {
        prepare_tc_all_d<__nv_bfloat16, MODE_RANGE>(ctx->cc_major, max_optin);
        prepare_tc_all_d<__nv_bfloat16, MODE_BOOL>(ctx->cc_major, max_optin);
        prepare_tc_all_d<__nv_bfloat16, MODE_BIAS>(ctx->cc_major, max_optin);
    }
    if (ctx->cc_major > 7 || (ctx->cc_major == 7 && ctx->cc_minor >= 5)) {
        prepare_tc_all_d<__half, MODE_RANGE>(ctx->cc_major, max_optin);
        prepare_tc_all_d<__half, MODE_BOOL>(ctx->cc_major, max_optin);
        prepare_tc_all_d<__half, MODE_BIAS>(ctx->cc_major, max_optin);
    }
    try_optin_smem(sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_RANGE>, f32_bwd_smem_bytes(128, MODE_RANGE), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_BOOL>, f32_bwd_smem_bytes(128, MODE_BOOL), max_optin);
    try_optin_smem(sdpa_masked_f32_bwd_fused_32x32_kernel<MODE_BIAS>, f32_bwd_smem_bytes(128, MODE_BIAS), max_optin);
    prepare_f32_fast_all_d<MODE_RANGE>(max_optin);
    prepare_f32_fast_all_d<MODE_BOOL>(max_optin);
    prepare_f32_fast_all_d<MODE_BIAS>(max_optin);
    return 0;
}

extern "C" int fa_cuda_sdpa_masked_fwd(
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
    uint8_t *bool_tile_state_out_opt)
{
    if (!ctx) return 1;
    int st = activate(ctx);
    if (st != 0) return st;
    if (batch == 0 || h_q == 0 || h_kv == 0 || t_q == 0 || d == 0) return 0;

    if (dtype == 1) {
        return dispatch_half_fwd<__nv_bfloat16>(
            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask,
            reinterpret_cast<const __nv_bfloat16 *>(q), sq,
            reinterpret_cast<const __nv_bfloat16 *>(k), sk,
            reinterpret_cast<const __nv_bfloat16 *>(v), sv,
            reinterpret_cast<__nv_bfloat16 *>(out), so, lse_f32_opt, bool_tile_state_out_opt);
    }
    if (dtype == 2) {
        return dispatch_half_fwd<__half>(
            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask,
            reinterpret_cast<const __half *>(q), sq,
            reinterpret_cast<const __half *>(k), sk,
            reinterpret_cast<const __half *>(v), sv,
            reinterpret_cast<__half *>(out), so, lse_f32_opt, bool_tile_state_out_opt);
    }
    (void)bool_tile_state_out_opt;

    // FP32 forward
    uint64_t total_bh = batch * h_q;
    int mode = mask_mode_of(mask.kind);
    if ((d == 32 || d == 64 || d == 96 || d == 128) && sq.sd == 1 && sk.sd == 1 && sv.sd == 1 && so.sd == 1) {
        const float *qf = reinterpret_cast<const float *>(q);
        const float *kf = reinterpret_cast<const float *>(k);
        const float *vf = reinterpret_cast<const float *>(v);
        float *of = reinterpret_cast<float *>(out);
        if (mode == MODE_RANGE) return dispatch_f32_fwd_fast_mode<MODE_RANGE>(ctx, h_q, h_kv, t_q, t_k, d, scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
        if (mode == MODE_BOOL)  return dispatch_f32_fwd_fast_mode<MODE_BOOL>(ctx, h_q, h_kv, t_q, t_k, d, scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
        return dispatch_f32_fwd_fast_mode<MODE_BIAS>(ctx, h_q, h_kv, t_q, t_k, d, scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
    }
    if (d <= 128 && sq.sd == 1 && sk.sd == 1 && sv.sd == 1 && so.sd == 1) {
        size_t smem = f32_fwd_smem_bytes(static_cast<int>(d), mode);
        uint64_t q_tiles = (t_q + 31ULL) / 32ULL;
        dim3 grid = make_bh_grid(total_bh, q_tiles);
        const float *qf = reinterpret_cast<const float *>(q);
        const float *kf = reinterpret_cast<const float *>(k);
        const float *vf = reinterpret_cast<const float *>(v);
        float *of = reinterpret_cast<float *>(out);
        if (lse_f32_opt) {
            if (mode == MODE_RANGE) sdpa_masked_f32_fwd_32x32_kernel<MODE_RANGE, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
            else if (mode == MODE_BOOL) sdpa_masked_f32_fwd_32x32_kernel<MODE_BOOL, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
            else sdpa_masked_f32_fwd_32x32_kernel<MODE_BIAS, true><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, lse_f32_opt, total_bh);
        } else {
            if (mode == MODE_RANGE) sdpa_masked_f32_fwd_32x32_kernel<MODE_RANGE, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, nullptr, total_bh);
            else if (mode == MODE_BOOL) sdpa_masked_f32_fwd_32x32_kernel<MODE_BOOL, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, nullptr, total_bh);
            else sdpa_masked_f32_fwd_32x32_kernel<MODE_BIAS, false><<<grid, 128, smem, ctx->stream>>>(h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask, qf, sq, kf, sk, vf, sv, of, so, nullptr, total_bh);
        }
        return rt(cudaGetLastError());
    }

    dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
    if (lse_f32_opt) {
        sdpa_masked_general_fwd_kernel<float, true><<<grid, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
            reinterpret_cast<const float *>(q), sq,
            reinterpret_cast<const float *>(k), sk,
            reinterpret_cast<const float *>(v), sv,
            reinterpret_cast<float *>(out), so, lse_f32_opt, total_bh);
    } else {
        sdpa_masked_general_fwd_kernel<float, false><<<grid, 128, 0, ctx->stream>>>(
            h_q, h_kv, t_q, t_k, static_cast<int>(d), scale, mask,
            reinterpret_cast<const float *>(q), sq,
            reinterpret_cast<const float *>(k), sk,
            reinterpret_cast<const float *>(v), sv,
            reinterpret_cast<float *>(out), so, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_masked_bwd_prep(
    Context *ctx,
    int32_t dtype,
    uint64_t batch,
    uint64_t h_q,
    uint64_t t_q,
    uint64_t d,
    const void *o, FaMaskedSdpaStrides so,
    const void *do_in, FaMaskedSdpaStrides sdo,
    float *d_row_f32)
{
    if (!ctx) return 1;
    int st = activate(ctx);
    if (st != 0) return st;
    uint64_t total_bh = batch * h_q;
    if (total_bh == 0 || t_q == 0 || d == 0) return 0;
    dim3 grid(static_cast<unsigned>((t_q + 3ULL) / 4ULL), static_cast<unsigned>(total_bh), 1);
    if (dtype == 1) {
        sdpa_masked_bwd_prep_kernel<__nv_bfloat16><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, static_cast<int>(d),
            reinterpret_cast<const __nv_bfloat16 *>(o), so,
            reinterpret_cast<const __nv_bfloat16 *>(do_in), sdo, d_row_f32, nullptr, total_bh);
    } else if (dtype == 2) {
        sdpa_masked_bwd_prep_kernel<__half><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, static_cast<int>(d),
            reinterpret_cast<const __half *>(o), so,
            reinterpret_cast<const __half *>(do_in), sdo, d_row_f32, nullptr, total_bh);
    } else {
        sdpa_masked_bwd_prep_kernel<float><<<grid, 128, 0, ctx->stream>>>(
            h_q, t_q, static_cast<int>(d),
            reinterpret_cast<const float *>(o), so,
            reinterpret_cast<const float *>(do_in), sdo, d_row_f32, nullptr, total_bh);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_sdpa_masked_bwd(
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
    int accumulate_dbias)
{
    (void)dk_accum_f32_opt;
    (void)dv_accum_f32_opt;
    if (!ctx) return 1;
    int st = activate(ctx);
    if (st != 0) return st;

    if (dtype == 1) {
        return dispatch_bwd_typed<__nv_bfloat16>(
            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, allow_nondeterministic,
            reinterpret_cast<const __nv_bfloat16 *>(q), sq,
            reinterpret_cast<const __nv_bfloat16 *>(k), sk,
            reinterpret_cast<const __nv_bfloat16 *>(v_opt), sv,
            reinterpret_cast<const __nv_bfloat16 *>(o_opt), so,
            reinterpret_cast<const __nv_bfloat16 *>(do_in), sdo,
            lse_f32, lse_valid, d_row_f32, dq_accum_f32_opt, dbias_accum_f32_opt, bool_tile_state_opt, bool_tile_state_valid,
            reinterpret_cast<__nv_bfloat16 *>(dq_opt), sdq,
            reinterpret_cast<__nv_bfloat16 *>(dk_opt), sdk,
            reinterpret_cast<__nv_bfloat16 *>(dv_opt), sdv,
            dbias_opt, accumulate_dq, accumulate_dk, accumulate_dv, accumulate_dbias);
    }
    if (dtype == 2) {
        return dispatch_bwd_typed<__half>(
            ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, allow_nondeterministic,
            reinterpret_cast<const __half *>(q), sq,
            reinterpret_cast<const __half *>(k), sk,
            reinterpret_cast<const __half *>(v_opt), sv,
            reinterpret_cast<const __half *>(o_opt), so,
            reinterpret_cast<const __half *>(do_in), sdo,
            lse_f32, lse_valid, d_row_f32, dq_accum_f32_opt, dbias_accum_f32_opt, bool_tile_state_opt, bool_tile_state_valid,
            reinterpret_cast<__half *>(dq_opt), sdq,
            reinterpret_cast<__half *>(dk_opt), sdk,
            reinterpret_cast<__half *>(dv_opt), sdv,
            dbias_opt, accumulate_dq, accumulate_dk, accumulate_dv, accumulate_dbias);
    }
    return dispatch_bwd_typed<float>(
        ctx, batch, h_q, h_kv, t_q, t_k, d, scale, mask, allow_nondeterministic,
        reinterpret_cast<const float *>(q), sq,
        reinterpret_cast<const float *>(k), sk,
        reinterpret_cast<const float *>(v_opt), sv,
        reinterpret_cast<const float *>(o_opt), so,
        reinterpret_cast<const float *>(do_in), sdo,
        lse_f32, lse_valid, d_row_f32, dq_accum_f32_opt, dbias_accum_f32_opt, bool_tile_state_opt, bool_tile_state_valid,
        reinterpret_cast<float *>(dq_opt), sdq,
        reinterpret_cast<float *>(dk_opt), sdk,
        reinterpret_cast<float *>(dv_opt), sdv,
        dbias_opt, accumulate_dq, accumulate_dk, accumulate_dv, accumulate_dbias);
}
