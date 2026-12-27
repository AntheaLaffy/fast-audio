#include "cublaslt.h"
#include "cuda_backend.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>
#include <vector>

namespace {

static int lt_status(cublasStatus_t s) {
    return s == CUBLAS_STATUS_SUCCESS ? 0 : 2000 + static_cast<int>(s);
}

static cudaDataType_t to_cuda_type(int32_t dt) {
    switch (dt) {
        case FA_LT_DTYPE_F32:
        case FA_LT_DTYPE_TF32:
            return CUDA_R_32F;
        case FA_LT_DTYPE_BF16:
            return CUDA_R_16BF;
        case FA_LT_DTYPE_F16:
            return CUDA_R_16F;
        default:
            return CUDA_R_32F;
    }
}

__device__ __forceinline__ float apply_act_f32(float x, int epilogue) {
    switch (epilogue) {
        case FA_LT_EPILOGUE_RELU:
        case FA_LT_EPILOGUE_RELU_BIAS:
            return x > 0.0f ? x : 0.0f;
        case FA_LT_EPILOGUE_GELU:
        case FA_LT_EPILOGUE_GELU_BIAS: {
            // Exact tanh-approximate GELU matching CUBLASLT_EPILOGUE_GELU and PyTorch F.gelu(..., approximate="tanh").
            constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
            float inner = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanhf(inner));
        }
        case FA_LT_EPILOGUE_SILU:
        case FA_LT_EPILOGUE_SILU_BIAS:
            return x / (1.0f + expf(-x));
        default:
            return x;
    }
}

__host__ __device__ __forceinline__ bool epilogue_has_bias(int epilogue) {
    return epilogue == FA_LT_EPILOGUE_BIAS ||
           epilogue == FA_LT_EPILOGUE_RELU_BIAS ||
           epilogue == FA_LT_EPILOGUE_GELU_BIAS ||
           epilogue == FA_LT_EPILOGUE_SILU_BIAS;
}

template <int DT>
__device__ __forceinline__ float load_scalar_t(const void *base, int64_t idx) {
    if constexpr (DT == FA_LT_DTYPE_F32) {
        return reinterpret_cast<const float *>(base)[idx];
    } else if constexpr (DT == FA_LT_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(base)[idx]);
    } else {
        return __half2float(reinterpret_cast<const __half *>(base)[idx]);
    }
}

template <int DT>
__device__ __forceinline__ void store_scalar_t(void *base, int64_t idx, float v) {
    if constexpr (DT == FA_LT_DTYPE_F32) {
        reinterpret_cast<float *>(base)[idx] = v;
    } else if constexpr (DT == FA_LT_DTYPE_BF16) {
        reinterpret_cast<__nv_bfloat16 *>(base)[idx] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<__half *>(base)[idx] = __float2half_rn(v);
    }
}

template <int DT>
__device__ __forceinline__ void unpack_x8(uint4 p, float out[8]) {
    if constexpr (DT == FA_LT_DTYPE_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 *q = reinterpret_cast<const __nv_bfloat162 *>(&p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
#else
        const __nv_bfloat16 *q = reinterpret_cast<const __nv_bfloat16 *>(&p);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(q[i]);
#endif
    } else {
        const __half2 *q = reinterpret_cast<const __half2 *>(&p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(q[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
    }
}

template <int DT>
__device__ __forceinline__ uint4 pack_x8(const float in[8]) {
    uint4 res;
    if constexpr (DT == FA_LT_DTYPE_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 *q = reinterpret_cast<__nv_bfloat162 *>(&res);
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
#else
        __nv_bfloat16 *q = reinterpret_cast<__nv_bfloat16 *>(&res);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = __float2bfloat16_rn(in[i]);
#endif
    } else {
        __half2 *q = reinterpret_cast<__half2 *>(&res);
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = __floats2half2_rn(in[2 * i], in[2 * i + 1]);
    }
    return res;
}

template <int DT>
__device__ __forceinline__ float2 unpack_x2(uint32_t raw) {
    if constexpr (DT == FA_LT_DTYPE_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
#else
        const __nv_bfloat16 *q = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        return make_float2(__bfloat162float(q[0]), __bfloat162float(q[1]));
#endif
    } else {
        return __half22float2(*reinterpret_cast<const __half2 *>(&raw));
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// High-Bandwidth Warp-Reduced GEMV for M = 1..8, trans_b = 1 (Y[M,N] = X[M,K] @ W[N,K]^T)
// 4 warps/block (128 threads), 1 warp per output column n, 128-bit uint4 x2 unrolled loads.
// Reads W[n, :] ONCE and reuses W registers across all M rows -> >= 80-90% HBM bandwidth!
// ============================================================================
template <int DT, int M_STATIC>
__global__ void gemv_nt_warp_vec8_kernel(
    int m_dyn,
    int n,
    int k,
    const void *__restrict__ a_ptr,
    const void *__restrict__ b_ptr,
    const void *__restrict__ bias_ptr,
    void *__restrict__ c_ptr,
    int epilogue,
    float alpha,
    float beta)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (col >= n) return;

    const int m = (M_STATIC > 0) ? M_STATIC : m_dyn;
    constexpr int MAX_M = (M_STATIC > 0) ? M_STATIC : 8;
    float acc[MAX_M];
    #pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    const int k8 = k >> 3;
    const uint4 *w_row = reinterpret_cast<const uint4 *>(
        reinterpret_cast<const uint16_t *>(b_ptr) + static_cast<int64_t>(col) * k);
    const uint16_t *a_u16 = reinterpret_cast<const uint16_t *>(a_ptr);

    // 2x unrolled main loop (64 threads * 8 elems = 512 elems = 1024B per warp pair step)
    int j = lane;
    for (; j + 32 < k8; j += 64) {
        uint4 wv0 = __ldg(&w_row[j]);
        uint4 wv1 = __ldg(&w_row[j + 32]);
        float wf0[8], wf1[8];
        unpack_x8<DT>(wv0, wf0);
        unpack_x8<DT>(wv1, wf1);
        if constexpr (M_STATIC > 0) {
            #pragma unroll
            for (int r = 0; r < M_STATIC; ++r) {
                const uint4 *a_row = reinterpret_cast<const uint4 *>(a_u16 + static_cast<int64_t>(r) * k);
                float af0[8], af1[8];
                unpack_x8<DT>(__ldg(&a_row[j]), af0);
                unpack_x8<DT>(__ldg(&a_row[j + 32]), af1);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    acc[r] = fmaf(af0[t], wf0[t], acc[r]);
                    acc[r] = fmaf(af1[t], wf1[t], acc[r]);
                }
            }
        } else {
            for (int r = 0; r < m; ++r) {
                const uint4 *a_row = reinterpret_cast<const uint4 *>(a_u16 + static_cast<int64_t>(r) * k);
                float af0[8], af1[8];
                unpack_x8<DT>(__ldg(&a_row[j]), af0);
                unpack_x8<DT>(__ldg(&a_row[j + 32]), af1);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    acc[r] = fmaf(af0[t], wf0[t], acc[r]);
                    acc[r] = fmaf(af1[t], wf1[t], acc[r]);
                }
            }
        }
    }
    for (; j < k8; j += 32) {
        float wf[8];
        unpack_x8<DT>(__ldg(&w_row[j]), wf);
        if constexpr (M_STATIC > 0) {
            #pragma unroll
            for (int r = 0; r < M_STATIC; ++r) {
                const uint4 *a_row = reinterpret_cast<const uint4 *>(a_u16 + static_cast<int64_t>(r) * k);
                float af[8];
                unpack_x8<DT>(__ldg(&a_row[j]), af);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc[r] = fmaf(af[t], wf[t], acc[r]);
            }
        } else {
            for (int r = 0; r < m; ++r) {
                const uint4 *a_row = reinterpret_cast<const uint4 *>(a_u16 + static_cast<int64_t>(r) * k);
                float af[8];
                unpack_x8<DT>(__ldg(&a_row[j]), af);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc[r] = fmaf(af[t], wf[t], acc[r]);
            }
        }
    }

    const float b_val = (bias_ptr && epilogue_has_bias(epilogue))
        ? load_scalar_t<DT>(bias_ptr, col) : 0.0f;

    if constexpr (M_STATIC > 0) {
        #pragma unroll
        for (int r = 0; r < M_STATIC; ++r) {
            float sum = warp_sum_f32(acc[r]);
            if (lane == 0) {
                const int64_t out_idx = static_cast<int64_t>(r) * n + col;
                float val = alpha * sum;
                if (beta != 0.0f) val += beta * load_scalar_t<DT>(c_ptr, out_idx);
                val += b_val;
                val = apply_act_f32(val, epilogue);
                store_scalar_t<DT>(c_ptr, out_idx, val);
            }
        }
    } else {
        for (int r = 0; r < m; ++r) {
            float sum = warp_sum_f32(acc[r]);
            if (lane == 0) {
                const int64_t out_idx = static_cast<int64_t>(r) * n + col;
                float val = alpha * sum;
                if (beta != 0.0f) val += beta * load_scalar_t<DT>(c_ptr, out_idx);
                val += b_val;
                val = apply_act_f32(val, epilogue);
                store_scalar_t<DT>(c_ptr, out_idx, val);
            }
        }
    }
}

template <int DT>
__device__ __forceinline__ void mma_m16n8k16_t(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (DT == FA_LT_DTYPE_BF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    }
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// ============================================================================
// Zero-SMEM Tensor Core Split-K Warp-GEMV for sm_80+, M = 2..8, K % 32 == 0, N >= 128, aligned16
// Flipped MMA: A_mma(16x16) = 16 output rows of W, B_mma(8x16) = M<=8 rows of X (zero-padded).
// K-permutation coalesced trick: each lane (g=lane>>2, t=lane&3) issues 3 coalesced 128-bit uint4
// loads -> 2x mma.sync.aligned.m16n8k16 (32 K-elems with 0 F2F, 0 ldmatrix, 0 SMEM for W/X).
// ============================================================================
template <int DT>
__global__ void __launch_bounds__(256) gemv_nt_mma_kernel(
    int m,
    int n,
    int k,
    const void *__restrict__ a_ptr,
    const void *__restrict__ b_ptr,
    const void *__restrict__ bias_ptr,
    void *__restrict__ c_ptr,
    int epilogue,
    float alpha,
    float beta)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NUM_WARPS = 8;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = static_cast<int>(blockIdx.x) * 16;

    const int total_k_chunks = k >> 5; // k / 32
    const int k8 = k >> 3;             // k / 8 (uint4 stride per row)
    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(b_ptr);
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(a_ptr);

    const bool valid0 = (col0 + g) < n;
    const bool valid1 = (col0 + g + 8) < n;
    const bool valid_x = g < m;
    const uint4 *w_row0 = valid0 ? (w_u4 + static_cast<int64_t>(col0 + g) * k8) : nullptr;
    const uint4 *w_row1 = valid1 ? (w_u4 + static_cast<int64_t>(col0 + g + 8) * k8) : nullptr;
    const uint4 *x_row  = valid_x ? (x_u4 + static_cast<int64_t>(g) * k8) : nullptr;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    int kc = warp_id;
    for (; kc + NUM_WARPS < total_k_chunks; kc += 2 * NUM_WARPS) {
        const int off0 = (kc << 2) + t;
        const int off1 = ((kc + NUM_WARPS) << 2) + t;
        uint4 w0a = valid0  ? __ldg(w_row0 + off0) : zero4;
        uint4 w1a = valid1  ? __ldg(w_row1 + off0) : zero4;
        uint4 x0a = valid_x ? __ldg(x_row  + off0) : zero4;
        uint4 w0b = valid0  ? __ldg(w_row0 + off1) : zero4;
        uint4 w1b = valid1  ? __ldg(w_row1 + off1) : zero4;
        uint4 x0b = valid_x ? __ldg(x_row  + off1) : zero4;

        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0a.x, w1a.x, w0a.y, w1a.y, x0a.x, x0a.y, c0, c1, c2, c3);
        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0a.z, w1a.z, w0a.w, w1a.w, x0a.z, x0a.w, c0, c1, c2, c3);
        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0b.x, w1b.x, w0b.y, w1b.y, x0b.x, x0b.y, c0, c1, c2, c3);
        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0b.z, w1b.z, w0b.w, w1b.w, x0b.z, x0b.w, c0, c1, c2, c3);
    }
    if (kc < total_k_chunks) {
        const int off0 = (kc << 2) + t;
        uint4 w0a = valid0  ? __ldg(w_row0 + off0) : zero4;
        uint4 w1a = valid1  ? __ldg(w_row1 + off0) : zero4;
        uint4 x0a = valid_x ? __ldg(x_row  + off0) : zero4;

        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0a.x, w1a.x, w0a.y, w1a.y, x0a.x, x0a.y, c0, c1, c2, c3);
        mma_m16n8k16_t<DT>(c0, c1, c2, c3, w0a.z, w1a.z, w0a.w, w1a.w, x0a.z, x0a.w, c0, c1, c2, c3);
    }

    __shared__ float smem[NUM_WARPS][8][16]; // 4 KiB FP32 partials [warp][m][col_i]
    smem[warp_id][2 * t][g]         = c0;
    smem[warp_id][2 * t + 1][g]     = c1;
    smem[warp_id][2 * t][g + 8]     = c2;
    smem[warp_id][2 * t + 1][g + 8] = c3;
    __syncthreads();

    // Up to 8 rows x 16 cols = 128 threads reduce across 8 warps (0 bank conflicts) & write coalesced rows.
    const int tid = static_cast<int>(threadIdx.x);
    const int r = tid >> 4;
    const int ci = tid & 15;
    if (r < m) {
        const int col = col0 + ci;
        if (col < n) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                total += smem[w][r][ci];
            }
            const int64_t out_idx = static_cast<int64_t>(r) * n + col;
            float val = alpha * total;
            if (beta != 0.0f) val += beta * load_scalar_t<DT>(c_ptr, out_idx);
            if (bias_ptr && epilogue_has_bias(epilogue)) val += load_scalar_t<DT>(bias_ptr, col);
            val = apply_act_f32(val, epilogue);
            store_scalar_t<DT>(c_ptr, out_idx, val);
        }
    }
#else
    (void)m; (void)n; (void)k; (void)a_ptr; (void)b_ptr;
    (void)bias_ptr; (void)c_ptr; (void)epilogue; (void)alpha; (void)beta;
#endif
}

__global__ void fill_tune_u32_kernel(uint32_t *dst, size_t n_u32, uint32_t pattern) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < n_u32; i += stride) {
        dst[i] = pattern;
    }
}

// Block-per-column GEMV for small N (< 128) or arbitrary unaligned K.
template <int DT>
__global__ void gemv_nt_block_general_kernel(
    int m,
    int n,
    int k,
    const void *__restrict__ a_ptr,
    const void *__restrict__ b_ptr,
    const void *__restrict__ bias_ptr,
    void *__restrict__ c_ptr,
    int epilogue,
    float alpha,
    float beta)
{
    const int col = static_cast<int>(blockIdx.x);
    if (col >= n) return;
    __shared__ float smem[8][8]; // [warp][m]
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int64_t b_base = static_cast<int64_t>(col) * k;
    for (int j = static_cast<int>(threadIdx.x); j < k; j += static_cast<int>(blockDim.x)) {
        float wv = load_scalar_t<DT>(b_ptr, b_base + j);
        for (int r = 0; r < m; ++r) {
            float av = load_scalar_t<DT>(a_ptr, static_cast<int64_t>(r) * k + j);
            acc[r] = fmaf(av, wv, acc[r]);
        }
    }
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int num_warps = static_cast<int>(blockDim.x >> 5);
    for (int r = 0; r < m; ++r) {
        float ws = warp_sum_f32(acc[r]);
        if (lane == 0) smem[warp][r] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane < m) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; ++w) total += smem[w][lane];
        const int64_t out_idx = static_cast<int64_t>(lane) * n + col;
        float val = alpha * total;
        if (beta != 0.0f) val += beta * load_scalar_t<DT>(c_ptr, out_idx);
        if (bias_ptr && epilogue_has_bias(epilogue)) val += load_scalar_t<DT>(bias_ptr, col);
        val = apply_act_f32(val, epilogue);
        store_scalar_t<DT>(c_ptr, out_idx, val);
    }
}

// ============================================================================
// Coalesced Split-K Block GEMV for M = 1..8, trans_b = 0 (Y[M,N] = X[M,K] @ W[K,N])
// dim3(16, 16): tx=0..15 handles 2 contiguous cols (32 cols/block, 64B coalesced), ty splits K.
// ============================================================================
template <int DT>
__global__ void gemv_nn_tile_kernel(
    int m,
    int n,
    int k,
    const void *__restrict__ a_ptr,
    const void *__restrict__ b_ptr,
    const void *__restrict__ bias_ptr,
    void *__restrict__ c_ptr,
    int epilogue,
    float alpha,
    float beta)
{
    const int tx = static_cast<int>(threadIdx.x); // 0..15
    const int ty = static_cast<int>(threadIdx.y); // 0..15
    const int col0 = static_cast<int>(blockIdx.x) * 32 + tx * 2;
    const int col1 = col0 + 1;
    const bool valid0 = col0 < n;
    const bool valid1 = col1 < n;
    const bool aligned_pair = valid1 && ((n & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 3u) == 0u);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int p = ty; p < k; p += 16) {
        float w0 = 0.0f, w1 = 0.0f;
        if (aligned_pair) {
            const uint32_t raw = reinterpret_cast<const uint32_t *>(b_ptr)[(static_cast<int64_t>(p) * n + col0) >> 1];
            float2 wf = unpack_x2<DT>(raw);
            w0 = wf.x;
            w1 = wf.y;
        } else {
            if (valid0) w0 = load_scalar_t<DT>(b_ptr, static_cast<int64_t>(p) * n + col0);
            if (valid1) w1 = load_scalar_t<DT>(b_ptr, static_cast<int64_t>(p) * n + col1);
        }
        for (int r = 0; r < m; ++r) {
            float av = load_scalar_t<DT>(a_ptr, static_cast<int64_t>(r) * k + p);
            acc0[r] = fmaf(av, w0, acc0[r]);
            acc1[r] = fmaf(av, w1, acc1[r]);
        }
    }

    __shared__ float smem[16][32];
    for (int r = 0; r < m; ++r) {
        smem[ty][tx * 2] = acc0[r];
        smem[ty][tx * 2 + 1] = acc1[r];
        __syncthreads();
        if (ty == 0) {
            if (valid0) {
                float s0 = 0.0f;
                #pragma unroll
                for (int t = 0; t < 16; ++t) s0 += smem[t][tx * 2];
                const int64_t idx0 = static_cast<int64_t>(r) * n + col0;
                float v0 = alpha * s0;
                if (beta != 0.0f) v0 += beta * load_scalar_t<DT>(c_ptr, idx0);
                if (bias_ptr && epilogue_has_bias(epilogue)) v0 += load_scalar_t<DT>(bias_ptr, col0);
                v0 = apply_act_f32(v0, epilogue);
                store_scalar_t<DT>(c_ptr, idx0, v0);
            }
            if (valid1) {
                float s1 = 0.0f;
                #pragma unroll
                for (int t = 0; t < 16; ++t) s1 += smem[t][tx * 2 + 1];
                const int64_t idx1 = static_cast<int64_t>(r) * n + col1;
                float v1 = alpha * s1;
                if (beta != 0.0f) v1 += beta * load_scalar_t<DT>(c_ptr, idx1);
                if (bias_ptr && epilogue_has_bias(epilogue)) v1 += load_scalar_t<DT>(bias_ptr, col1);
                v1 = apply_act_f32(v1, epilogue);
                store_scalar_t<DT>(c_ptr, idx1, v1);
            }
        }
        __syncthreads(); // Prevents WAR hazard on smem before next r iteration!
    }
}

// ============================================================================
// Post-GEMM vectorized epilogue kernels (for SiLU/SiLU+Bias on M > 8, or fallback epilogues)
// ============================================================================
template <int DT, bool APPLY_BIAS>
__global__ void __launch_bounds__(256) post_epilogue_silu_vec8_kernel(
    uint64_t outer,
    uint32_t n8,
    void *__restrict__ c_ptr,
    const void *__restrict__ bias_ptr)
{
    const uint32_t c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c8 >= n8) return;

    uint4 *p8 = reinterpret_cast<uint4 *>(c_ptr);
    float bf[8];
    if constexpr (APPLY_BIAS) {
        const uint4 *b8 = reinterpret_cast<const uint4 *>(bias_ptr);
        unpack_x8<DT>(__ldg(&b8[c8]), bf);
    } else {
        (void)bias_ptr;
        (void)bf;
    }

    const uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const uint64_t r_stride = static_cast<uint64_t>(gridDim.y) * blockDim.y;
    for (uint64_t r = r0; r < outer; r += r_stride) {
        const uint64_t idx = r * static_cast<uint64_t>(n8) + static_cast<uint64_t>(c8);
        float vals[8];
        unpack_x8<DT>(p8[idx], vals);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = vals[i];
            if constexpr (APPLY_BIAS) x += bf[i];
            vals[i] = __fdividef(x, 1.0f + __expf(-x));
        }
        p8[idx] = pack_x8<DT>(vals);
    }
}

template <int DT>
__global__ void post_epilogue_kernel(
    int batch_count,
    int m,
    int n,
    int ldc,
    int64_t stride_c,
    void *__restrict__ c_ptr,
    const void *__restrict__ bias_ptr,
    int apply_bias,
    int epilogue)
{
    const uint64_t mn = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    const uint64_t total = static_cast<uint64_t>(batch_count) * mn;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    // Fast contiguous 128-bit vectorized path for pure SiLU when n % 8 != 0 (batch_count==1, ldc==n).
    if constexpr (DT != FA_LT_DTYPE_F32) {
        if (!apply_bias && batch_count == 1 && ldc == n && epilogue == FA_LT_EPILOGUE_SILU &&
            ((reinterpret_cast<uintptr_t>(c_ptr) & 15u) == 0u) && total >= 8) {
            const uint64_t n8 = total >> 3;
            uint4 *p8 = reinterpret_cast<uint4 *>(c_ptr);
            for (uint64_t v = tid; v < n8; v += stride) {
                float vals[8];
                unpack_x8<DT>(p8[v], vals);
                #pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = __fdividef(vals[i], 1.0f + __expf(-vals[i]));
                p8[v] = pack_x8<DT>(vals);
            }
            const uint64_t tail = n8 << 3;
            for (uint64_t i = tail + tid; i < total; i += stride) {
                float v = load_scalar_t<DT>(c_ptr, static_cast<int64_t>(i));
                store_scalar_t<DT>(c_ptr, static_cast<int64_t>(i), __fdividef(v, 1.0f + __expf(-v)));
            }
            return;
        }
    }

    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t b = idx / mn;
        const uint64_t rem = idx - b * mn;
        const uint64_t r = rem / static_cast<uint64_t>(n);
        const uint64_t col = rem - r * static_cast<uint64_t>(n);
        const int64_t off = static_cast<int64_t>(b) * stride_c +
                            static_cast<int64_t>(r) * ldc +
                            static_cast<int64_t>(col);
        float v = load_scalar_t<DT>(c_ptr, off);
        if (apply_bias && bias_ptr) v += load_scalar_t<DT>(bias_ptr, static_cast<int64_t>(col));
        v = apply_act_f32(v, epilogue);
        store_scalar_t<DT>(c_ptr, off, v);
    }
}

template <int DT>
__global__ void zero_strided_kernel(
    int batch_count,
    int m,
    int n,
    int ldc,
    int64_t stride_c,
    void *__restrict__ c_ptr,
    const void *__restrict__ bias_ptr,
    int epilogue)
{
    const uint64_t mn = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    const uint64_t total = static_cast<uint64_t>(batch_count) * mn;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = tid; idx < total; idx += stride) {
        const uint64_t b = idx / mn;
        const uint64_t rem = idx - b * mn;
        const uint64_t r = rem / static_cast<uint64_t>(n);
        const uint64_t col = rem - r * static_cast<uint64_t>(n);
        const int64_t off = static_cast<int64_t>(b) * stride_c +
                            static_cast<int64_t>(r) * ldc +
                            static_cast<int64_t>(col);
        float v = (bias_ptr && epilogue_has_bias(epilogue))
            ? load_scalar_t<DT>(bias_ptr, static_cast<int64_t>(col)) : 0.0f;
        v = apply_act_f32(v, epilogue);
        store_scalar_t<DT>(c_ptr, off, v);
    }
}

struct CublasLtPlan {
    Context *ctx;
    CublasLtSpec spec;
    int32_t route = FA_LT_ROUTE_EMPTY;
    bool has_algo = false;
    bool has_algo_beta1 = false;
    bool beta1_checked = false;
    bool fused_epilogue = false;
    bool post_apply_bias = false;
    int32_t post_epilogue = FA_LT_EPILOGUE_NONE;
    cublasLtEpilogue_t selected_lt_epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    bool selected_bias_dtype = false;
    size_t ws_limit = 0;
    size_t workspace_bytes = 0;
    size_t workspace_bytes_beta1 = 0;
    const void *last_bias_ptr = nullptr;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr; // First Lt operand (row-major B -> col-major B^T)
    cublasLtMatrixLayout_t layout_a = nullptr; // Second Lt operand (row-major A -> col-major A^T)
    cublasLtMatrixLayout_t layout_c = nullptr; // Output C/D (row-major C -> col-major C^T)
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulAlgo_t algo_beta1{};

    CublasLtPlan(Context *c, CublasLtSpec s) : ctx(c), spec(s) {}
    ~CublasLtPlan() {
        if (layout_c) cublasLtMatrixLayoutDestroy(layout_c);
        if (layout_a) cublasLtMatrixLayoutDestroy(layout_a);
        if (layout_b) cublasLtMatrixLayoutDestroy(layout_b);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
};

static uint32_t tune_fill_pattern_u32(int32_t dt) {
    // Tiny strictly-normal positive values (~0.004) with non-zero mantissa bits:
    // immune to FP16 overflow even for K <= 65536 and beta=1.0 across 64 candidates x 11 calls.
    return (dt == FA_LT_DTYPE_F16) ? 0x1C1C1C1Cu : 0x3B853B85u;
}

static bool try_select_lt_algo(
    CublasLtPlan *p,
    cublasLtEpilogue_t lt_epilogue,
    bool set_bias_dtype,
    size_t ws_limit,
    bool beta_one,
    cublasLtMatmulAlgo_t *algo_out,
    size_t *ws_out)
{
    const auto &s = p->spec;
    const uint64_t macs =
        static_cast<uint64_t>(s.batch_count) * static_cast<uint64_t>(s.m) *
        static_cast<uint64_t>(s.n) * static_cast<uint64_t>(s.k);
    const bool strides_ok =
        (s.batch_count == 1) || (s.stride_a >= 0 && s.stride_b >= 0 && s.stride_c >= 0);
    const bool tune_eligible = !s.require_deterministic &&
                               macs >= (1ULL << 25) &&
                               s.batch_count >= 1 &&
                               strides_ok &&
                               (!beta_one || (!set_bias_dtype && lt_epilogue == CUBLASLT_EPILOGUE_DEFAULT));

    const int64_t key_stride_a = (s.batch_count > 1) ? s.stride_a : 0;
    const int64_t key_stride_b = (s.batch_count > 1) ? s.stride_b : 0;
    const int64_t key_stride_c = (s.batch_count > 1) ? s.stride_c : 0;

    using TuneKey = std::tuple<
        int, int, int, int, int,
        int, int, int, int, int, int,
        int, int64_t, int64_t, int64_t,
        int, int, int>;
    struct TuneVal {
        cublasLtMatmulAlgo_t algo;
        size_t workspace_bytes;
    };
    static std::mutex tune_mu;
    static std::map<TuneKey, TuneVal> tune_cache;
    const TuneKey key{
        p->ctx->device, s.dtype, s.out_dtype, s.trans_a, s.trans_b,
        s.m, s.n, s.k, s.lda, s.ldb, s.ldc,
        s.batch_count, key_stride_a, key_stride_b, key_stride_c,
        static_cast<int>(lt_epilogue), set_bias_dtype ? 1 : 0, beta_one ? 1 : 0};

    // Fast path for lazy beta=1.0 tuning: pure-CPU cache lookup first (100% CUDA-Graph capture safe).
    if (beta_one && tune_eligible) {
        std::lock_guard<std::mutex> lock(tune_mu);
        auto it = tune_cache.find(key);
        if (it != tune_cache.end() && it->second.workspace_bytes <= ws_limit) {
            *algo_out = it->second.algo;
            *ws_out = it->second.workspace_bytes;
            return true;
        }
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(p->ctx->stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);
    if (beta_one && is_capturing) return false;

    if (!beta_one) {
        cublasStatus_t st = cublasLtMatmulDescSetAttribute(
            p->op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &lt_epilogue, sizeof(lt_epilogue));
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        if (set_bias_dtype) {
            cudaDataType_t bias_dt = to_cuda_type(s.out_dtype);
            st = cublasLtMatmulDescSetAttribute(
                p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
            if (st != CUBLAS_STATUS_SUCCESS) return false;
        }
        // Pure-CPU cache hit after setting op_desc attributes (100% CUDA-Graph capture safe).
        if (tune_eligible) {
            std::lock_guard<std::mutex> lock(tune_mu);
            auto it = tune_cache.find(key);
            if (it != tune_cache.end() && it->second.workspace_bytes <= ws_limit) {
                *algo_out = it->second.algo;
                *ws_out = it->second.workspace_bytes;
                return true;
            }
        }
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    cublasStatus_t st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_limit, sizeof(ws_limit));
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        return false;
    }

    constexpr int MAX_ALGOS = 64;
    cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        p->ctx->blas_lt,
        p->op_desc,
        p->layout_b,
        p->layout_a,
        p->layout_c,
        p->layout_c,
        pref,
        MAX_ALGOS,
        results,
        &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return false;

    std::vector<int> valid_indices;
    valid_indices.reserve(static_cast<size_t>(returned));
    for (int i = 0; i < returned; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (results[i].workspaceSize > ws_limit) continue;
        if (s.require_deterministic) {
            int32_t splitk = 1;
            size_t written = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                    &splitk, sizeof(splitk), &written) == CUBLAS_STATUS_SUCCESS && splitk > 1) {
                continue;
            }
            int32_t reduction_scheme = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &results[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                    &reduction_scheme, sizeof(reduction_scheme), &written) == CUBLAS_STATUS_SUCCESS &&
                reduction_scheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
                continue;
            }
        }
        valid_indices.push_back(i);
    }
    if (valid_indices.empty()) return false;

    int best_idx = valid_indices[0];
    // Process-cached micro-autotuner across top heuristic candidates for compute-bound GEMMs/BMMs.
    if (tune_eligible && valid_indices.size() > 1 && !is_capturing) {
        {
            std::lock_guard<std::mutex> lock(tune_mu);
            auto it = tune_cache.find(key);
            if (it != tune_cache.end() && it->second.workspace_bytes <= ws_limit) {
                *algo_out = it->second.algo;
                *ws_out = it->second.workspace_bytes;
                return true;
            }
        }
        constexpr size_t MAX_TUNE_BYTES = 128ULL << 20;
        const auto checked_span_bytes =
            [](int batch_count, int64_t stride, size_t plane, size_t elem_sz, size_t max_bytes, size_t &out) -> bool {
            const size_t max_elems = max_bytes / elem_sz;
            if (plane > max_elems) return false;
            size_t elems = plane;
            if (batch_count > 1 && stride > 0) {
                const size_t bc_m1 = static_cast<size_t>(batch_count - 1);
                const size_t st_u = static_cast<size_t>(stride);
                if (st_u > (max_elems - plane) / bc_m1) return false;
                elems += bc_m1 * st_u;
            }
            out = elems * elem_sz;
            return true;
        };
        const size_t ab_sz = (s.dtype == FA_LT_DTYPE_BF16 || s.dtype == FA_LT_DTYPE_F16) ? 2u : 4u;
        const size_t cd_sz = (s.out_dtype == FA_LT_DTYPE_BF16 || s.out_dtype == FA_LT_DTYPE_F16) ? 2u : 4u;
        const size_t plane_a = static_cast<size_t>(s.trans_a ? s.k : s.m) * static_cast<size_t>(s.lda);
        const size_t plane_b = static_cast<size_t>(s.trans_b ? s.n : s.k) * static_cast<size_t>(s.ldb);
        const size_t plane_c = static_cast<size_t>(s.m) * static_cast<size_t>(s.ldc);
        size_t bytes_a = 0, bytes_b = 0, bytes_c = 0;
        const size_t bytes_bias = set_bias_dtype ? static_cast<size_t>(s.n) * cd_sz : 0u;
        const bool spans_ok =
            checked_span_bytes(s.batch_count, s.stride_a, plane_a, ab_sz, MAX_TUNE_BYTES, bytes_a) &&
            checked_span_bytes(s.batch_count, s.stride_b, plane_b, ab_sz, MAX_TUNE_BYTES, bytes_b) &&
            checked_span_bytes(s.batch_count, s.stride_c, plane_c, cd_sz, MAX_TUNE_BYTES, bytes_c) &&
            bytes_bias <= MAX_TUNE_BYTES;

        const size_t align256 = 256u;
        const size_t off_b = (bytes_a + align256 - 1) & ~(align256 - 1);
        const size_t off_c = (off_b + bytes_b + align256 - 1) & ~(align256 - 1);
        const size_t off_bias = (off_c + bytes_c + align256 - 1) & ~(align256 - 1);
        const size_t total_bytes = (off_bias + bytes_bias + align256 - 1) & ~(align256 - 1);
        void *tmp_buf = nullptr;
        if (spans_ok && total_bytes <= MAX_TUNE_BYTES && cudaMalloc(&tmp_buf, total_bytes) == cudaSuccess) {
            void *ta_mut = tmp_buf;
            void *tb_mut = static_cast<char *>(tmp_buf) + off_b;
            void *tc = static_cast<char *>(tmp_buf) + off_c;
            const void *tbias = set_bias_dtype ? (static_cast<const char *>(tmp_buf) + off_bias) : nullptr;
            const uint32_t ab_pat = tune_fill_pattern_u32(s.dtype);
            const uint32_t c_pat = tune_fill_pattern_u32(s.out_dtype);
            const size_t ab_u32 = off_c >> 2;
            const size_t c_u32 = (total_bytes - off_c) >> 2;
            if (ab_u32 > 0) {
                const unsigned blk = static_cast<unsigned>(std::min<size_t>((ab_u32 + 255u) / 256u, 65535u));
                fill_tune_u32_kernel<<<blk, 256, 0, p->ctx->stream>>>(
                    reinterpret_cast<uint32_t *>(ta_mut), ab_u32, ab_pat);
            }
            if (c_u32 > 0) {
                const unsigned blk = static_cast<unsigned>(std::min<size_t>((c_u32 + 255u) / 256u, 65535u));
                fill_tune_u32_kernel<<<blk, 256, 0, p->ctx->stream>>>(
                    reinterpret_cast<uint32_t *>(tc), c_u32, c_pat);
            }
            bool bias_ok = true;
            if (set_bias_dtype) {
                // Temporarily bind dummy bias slice; p->last_bias_ptr stays nullptr so the
                // first live fa_cuda_lt_matmul_run always binds the real bias_opt.
                bias_ok = (cublasLtMatmulDescSetAttribute(
                    p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &tbias, sizeof(tbias)) == CUBLAS_STATUS_SUCCESS);
            }
            const void *ta = ta_mut;
            const void *tb = tb_mut;
            bool tuned = false;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            if (bias_ok && cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                const float alpha = 1.0f;
                const float beta = beta_one ? 1.0f : 0.0f;
                const int reps = 16;
                float best_ms = 1e30f;
                const size_t max_try = std::min<size_t>(valid_indices.size(), static_cast<size_t>(MAX_ALGOS));
                // Wake GPU out of idle P-state once per process so candidate 0 isn't timed during clock ramp.
                static std::atomic<bool> clock_warmed{false};
                if (!clock_warmed.exchange(true, std::memory_order_relaxed)) {
                    const int widx = valid_indices[0];
                    void *wws = results[widx].workspaceSize ? p->ctx->blas_workspace : nullptr;
                    for (int w = 0; w < 32; ++w) {
                        if (cublasLtMatmul(
                                p->ctx->blas_lt, p->op_desc, &alpha,
                                tb, p->layout_b, ta, p->layout_a, &beta,
                                tc, p->layout_c, tc, p->layout_c,
                                &results[widx].algo, wws, results[widx].workspaceSize,
                                p->ctx->stream) != CUBLAS_STATUS_SUCCESS) {
                            break;
                        }
                    }
                    cudaStreamSynchronize(p->ctx->stream);
                }
                for (size_t ci = 0; ci < max_try; ++ci) {
                    const int idx = valid_indices[ci];
                    void *ws = results[idx].workspaceSize ? p->ctx->blas_workspace : nullptr;
                    bool ok_warm = true;
                    for (int w = 0; w < 3; ++w) {
                        if (cublasLtMatmul(
                                p->ctx->blas_lt, p->op_desc, &alpha,
                                tb, p->layout_b, ta, p->layout_a, &beta,
                                tc, p->layout_c, tc, p->layout_c,
                                &results[idx].algo, ws, results[idx].workspaceSize,
                                p->ctx->stream) != CUBLAS_STATUS_SUCCESS) {
                            ok_warm = false;
                            break;
                        }
                    }
                    if (!ok_warm) continue;
                    cudaEventRecord(ev0, p->ctx->stream);
                    bool ok_run = true;
                    for (int rep = 0; rep < reps; ++rep) {
                        if (cublasLtMatmul(
                                p->ctx->blas_lt, p->op_desc, &alpha,
                                tb, p->layout_b, ta, p->layout_a, &beta,
                                tc, p->layout_c, tc, p->layout_c,
                                &results[idx].algo, ws, results[idx].workspaceSize,
                                p->ctx->stream) != CUBLAS_STATUS_SUCCESS) {
                            ok_run = false;
                            break;
                        }
                    }
                    cudaEventRecord(ev1, p->ctx->stream);
                    if (!ok_run || cudaEventSynchronize(ev1) != cudaSuccess) continue;
                    float ms = 1e30f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = idx;
                        tuned = true;
                    }
                }
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            cudaStreamSynchronize(p->ctx->stream);
            cudaFree(tmp_buf);
            if (tuned) {
                std::lock_guard<std::mutex> lock(tune_mu);
                tune_cache[key] = TuneVal{results[best_idx].algo, results[best_idx].workspaceSize};
            }
        }
    }

    *algo_out = results[best_idx].algo;
    *ws_out = results[best_idx].workspaceSize;
    return true;
}

template <int DT>
static int launch_gemv_nt(
    const CublasLtPlan *p,
    const void *a,
    const void *b,
    const void *bias,
    void *c,
    float alpha,
    float beta)
{
    const auto &s = p->spec;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
        ((s.k & 7) == 0);
    if (aligned16 && s.n >= 128) {
        if (p->ctx->cc_major >= 8 && s.m >= 2 && s.m <= 8 && ((s.k & 31) == 0)) {
            const unsigned blocks = static_cast<unsigned>((s.n + 15) / 16);
            gemv_nt_mma_kernel<DT><<<blocks, 256, 0, p->ctx->stream>>>(
                s.m, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
            return rt(cudaGetLastError());
        }
        const unsigned blocks = static_cast<unsigned>((s.n + 3) / 4);
        if (s.m == 1) {
            gemv_nt_warp_vec8_kernel<DT, 1><<<blocks, 128, 0, p->ctx->stream>>>(
                1, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
        } else if (s.m == 2) {
            gemv_nt_warp_vec8_kernel<DT, 2><<<blocks, 128, 0, p->ctx->stream>>>(
                2, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
        } else if (s.m == 4) {
            gemv_nt_warp_vec8_kernel<DT, 4><<<blocks, 128, 0, p->ctx->stream>>>(
                4, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
        } else {
            gemv_nt_warp_vec8_kernel<DT, 0><<<blocks, 128, 0, p->ctx->stream>>>(
                s.m, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
        }
    } else {
        const unsigned blocks = static_cast<unsigned>(s.n);
        gemv_nt_block_general_kernel<DT><<<blocks, 256, 0, p->ctx->stream>>>(
            s.m, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
    }
    return rt(cudaGetLastError());
}

template <int DT>
static int launch_gemv_nn(
    const CublasLtPlan *p,
    const void *a,
    const void *b,
    const void *bias,
    void *c,
    float alpha,
    float beta)
{
    const auto &s = p->spec;
    const unsigned blocks = static_cast<unsigned>((s.n + 31) / 32);
    gemv_nn_tile_kernel<DT><<<blocks, dim3(16, 16), 0, p->ctx->stream>>>(
        s.m, s.n, s.k, a, b, bias, c, s.epilogue, alpha, beta);
    return rt(cudaGetLastError());
}

static int launch_post_epilogue(const CublasLtPlan *p, void *c, const void *bias) {
    if (p->post_epilogue == FA_LT_EPILOGUE_NONE && !p->post_apply_bias) return 0;
    const auto &s = p->spec;
    const bool is_silu_ep =
        (p->post_epilogue == FA_LT_EPILOGUE_SILU || p->post_epilogue == FA_LT_EPILOGUE_SILU_BIAS);
    const bool contiguous_rows =
        (s.ldc == s.n) &&
        (s.batch_count == 1 || s.stride_c == static_cast<int64_t>(s.m) * static_cast<int64_t>(s.n));
    const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(c) & 15u) == 0u);
    const bool bias_aligned16 = !p->post_apply_bias ||
        (bias != nullptr && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u));

    if (s.out_dtype != FA_LT_DTYPE_F32 && is_silu_ep && contiguous_rows &&
        s.n > 0 && ((s.n & 7) == 0) && c_aligned16 && bias_aligned16) {
        const uint32_t n8 = static_cast<uint32_t>(s.n >> 3);
        const uint64_t outer = static_cast<uint64_t>(s.batch_count) * static_cast<uint64_t>(s.m);
        dim3 block, grid;
        if (n8 <= 256u) {
            const unsigned bx = n8;
            const unsigned by = std::max(1u, 256u / n8);
            block = dim3(bx, by);
            grid = dim3(
                1u,
                static_cast<unsigned>(std::min<uint64_t>((outer + by - 1ULL) / by, 65535ULL)));
        } else {
            block = dim3(256u, 1u);
            grid = dim3(
                static_cast<unsigned>((n8 + 255u) / 256u),
                static_cast<unsigned>(std::min<uint64_t>(outer, 65535ULL)));
        }
        if (s.out_dtype == FA_LT_DTYPE_BF16) {
            if (p->post_apply_bias) {
                post_epilogue_silu_vec8_kernel<FA_LT_DTYPE_BF16, true><<<grid, block, 0, p->ctx->stream>>>(
                    outer, n8, c, bias);
            } else {
                post_epilogue_silu_vec8_kernel<FA_LT_DTYPE_BF16, false><<<grid, block, 0, p->ctx->stream>>>(
                    outer, n8, c, nullptr);
            }
        } else {
            if (p->post_apply_bias) {
                post_epilogue_silu_vec8_kernel<FA_LT_DTYPE_F16, true><<<grid, block, 0, p->ctx->stream>>>(
                    outer, n8, c, bias);
            } else {
                post_epilogue_silu_vec8_kernel<FA_LT_DTYPE_F16, false><<<grid, block, 0, p->ctx->stream>>>(
                    outer, n8, c, nullptr);
            }
        }
        return rt(cudaGetLastError());
    }

    const uint64_t total = static_cast<uint64_t>(s.batch_count) * s.m * s.n;
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
    if (s.out_dtype == FA_LT_DTYPE_F32) {
        post_epilogue_kernel<FA_LT_DTYPE_F32><<<blocks, 256, 0, p->ctx->stream>>>(
            s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias, p->post_apply_bias ? 1 : 0, p->post_epilogue);
    } else if (s.out_dtype == FA_LT_DTYPE_BF16) {
        post_epilogue_kernel<FA_LT_DTYPE_BF16><<<blocks, 256, 0, p->ctx->stream>>>(
            s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias, p->post_apply_bias ? 1 : 0, p->post_epilogue);
    } else {
        post_epilogue_kernel<FA_LT_DTYPE_F16><<<blocks, 256, 0, p->ctx->stream>>>(
            s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias, p->post_apply_bias ? 1 : 0, p->post_epilogue);
    }
    return rt(cudaGetLastError());
}

} // namespace

#define TRY_LT(expr) do { const int code = (expr); if (code) return code; } while (0)

extern "C" int fa_cuda_lt_matmul_create(
    Context *ctx,
    CublasLtSpec s,
    int32_t *route_out,
    size_t *workspace_out,
    int32_t *fused_epilogue_out,
    void **plan_out)
{
    if (!ctx || !route_out || !workspace_out || !fused_epilogue_out || !plan_out) {
        return rt(cudaErrorInvalidValue);
    }
    if (s.dtype < 0 || s.dtype > 3 || s.out_dtype < 0 || s.out_dtype > 2 ||
        s.epilogue < 0 || s.epilogue > 7 ||
        (s.trans_a != 0 && s.trans_a != 1) ||
        (s.trans_b != 0 && s.trans_b != 1) ||
        (s.require_deterministic != 0 && s.require_deterministic != 1) ||
        s.reserved != 0 ||
        s.m < 0 || s.n < 0 || s.k < 0 || s.batch_count < 0) {
        return rt(cudaErrorInvalidValue);
    }
    if ((s.dtype == FA_LT_DTYPE_BF16 || s.dtype == FA_LT_DTYPE_TF32) && ctx->cc_major < 8) {
        return rt(cudaErrorNotSupported);
    }
    if (s.dtype == FA_LT_DTYPE_F16 && ctx->cc_major < 7) {
        return rt(cudaErrorNotSupported);
    }
    if ((s.dtype == FA_LT_DTYPE_F32 || s.dtype == FA_LT_DTYPE_TF32) && s.out_dtype != FA_LT_DTYPE_F32) {
        return rt(cudaErrorInvalidValue);
    }
    if (s.dtype == FA_LT_DTYPE_BF16 && s.out_dtype != FA_LT_DTYPE_BF16 && s.out_dtype != FA_LT_DTYPE_F32) {
        return rt(cudaErrorInvalidValue);
    }
    if (s.dtype == FA_LT_DTYPE_F16 && s.out_dtype != FA_LT_DTYPE_F16 && s.out_dtype != FA_LT_DTYPE_F32) {
        return rt(cudaErrorInvalidValue);
    }

    TRY_LT(activate(ctx));
    auto p = std::unique_ptr<CublasLtPlan>(new (std::nothrow) CublasLtPlan(ctx, s));
    if (!p) return 1002;

    if (s.batch_count == 0 || s.m == 0 || s.n == 0) {
        p->route = FA_LT_ROUTE_EMPTY;
        *route_out = p->route;
        *workspace_out = 0;
        *fused_epilogue_out = 1;
        *plan_out = p.release();
        return 0;
    }
    if (s.k == 0) {
        p->route = FA_LT_ROUTE_ZERO;
        *route_out = p->route;
        *workspace_out = 0;
        *fused_epilogue_out = 1;
        *plan_out = p.release();
        return 0;
    }

    // Validate row-major leading dimensions.
    const int min_lda = s.trans_a ? s.m : s.k;
    const int min_ldb = s.trans_b ? s.k : s.n;
    if (s.lda < min_lda || s.ldb < min_ldb || s.ldc < s.n) {
        return rt(cudaErrorInvalidValue);
    }

    // Dedicated high-bandwidth warp-reduced GEMV fast path for M = 1..8 (BF16/FP16 inference & low-batch).
    const bool is_low_prec = (s.dtype == FA_LT_DTYPE_BF16 || s.dtype == FA_LT_DTYPE_F16);
    const bool dense_gemv = is_low_prec &&
                            s.out_dtype == s.dtype &&
                            s.batch_count == 1 &&
                            s.m >= 1 && s.m <= 8 &&
                            s.trans_a == 0 &&
                            s.lda == s.k &&
                            s.ldc == s.n;
    if (dense_gemv && s.trans_b == 1 && s.ldb == s.k) {
        p->route = FA_LT_ROUTE_GEMV_NT;
        p->fused_epilogue = true;
        *route_out = p->route;
        *workspace_out = 0;
        *fused_epilogue_out = 1;
        *plan_out = p.release();
        return 0;
    }
    if (dense_gemv && s.trans_b == 0 && s.ldb == s.n && s.n >= 32) {
        p->route = FA_LT_ROUTE_GEMV_NN;
        p->fused_epilogue = true;
        *route_out = p->route;
        *workspace_out = 0;
        *fused_epilogue_out = 1;
        *plan_out = p.release();
        return 0;
    }

    // Standard cublasLt heuristic-cached Tensor Core path.
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    if (s.dtype == FA_LT_DTYPE_F32) {
        compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
    } else if (s.dtype == FA_LT_DTYPE_TF32) {
        compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    } else {
        compute_type = CUBLAS_COMPUTE_32F;
    }
    TRY_LT(lt_status(cublasLtMatmulDescCreate(&p->op_desc, compute_type, CUDA_R_32F)));

    const cublasOperation_t op_b = s.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = s.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    TRY_LT(lt_status(cublasLtMatmulDescSetAttribute(
        p->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b))));
    TRY_LT(lt_status(cublasLtMatmulDescSetAttribute(
        p->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a))));

    const cudaDataType_t ab_dt = to_cuda_type(s.dtype);
    const cudaDataType_t cd_dt = to_cuda_type(s.out_dtype);

    // Col-major layouts: B_col is [N, K] (or [K, N] if trans_b), A_col is [K, M] (or [M, K] if trans_a), C_col is [N, M].
    const uint64_t b_rows = static_cast<uint64_t>(s.trans_b ? s.k : s.n);
    const uint64_t b_cols = static_cast<uint64_t>(s.trans_b ? s.n : s.k);
    const uint64_t a_rows = static_cast<uint64_t>(s.trans_a ? s.m : s.k);
    const uint64_t a_cols = static_cast<uint64_t>(s.trans_a ? s.k : s.m);
    TRY_LT(lt_status(cublasLtMatrixLayoutCreate(&p->layout_b, ab_dt, b_rows, b_cols, s.ldb)));
    TRY_LT(lt_status(cublasLtMatrixLayoutCreate(&p->layout_a, ab_dt, a_rows, a_cols, s.lda)));
    TRY_LT(lt_status(cublasLtMatrixLayoutCreate(&p->layout_c, cd_dt, static_cast<uint64_t>(s.n), static_cast<uint64_t>(s.m), s.ldc)));

    if (s.batch_count > 1) {
        const int32_t bc = s.batch_count;
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc))));
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc))));
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc))));
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s.stride_b, sizeof(s.stride_b))));
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s.stride_a, sizeof(s.stride_a))));
        TRY_LT(lt_status(cublasLtMatrixLayoutSetAttribute(p->layout_c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s.stride_c, sizeof(s.stride_c))));
    }

    const size_t ws_limit = std::min(s.workspace_limit, FA_CUDA_BLAS_WORKSPACE_BYTES);
    p->ws_limit = ws_limit;

    // Map desired epilogue to native cublasLt epilogue where supported.
    cublasLtEpilogue_t native_ep = CUBLASLT_EPILOGUE_DEFAULT;
    bool wants_bias_attr = false;
    bool silu_post = false;
    switch (s.epilogue) {
        case FA_LT_EPILOGUE_NONE:      native_ep = CUBLASLT_EPILOGUE_DEFAULT; break;
        case FA_LT_EPILOGUE_BIAS:      native_ep = CUBLASLT_EPILOGUE_BIAS; wants_bias_attr = true; break;
        case FA_LT_EPILOGUE_RELU:      native_ep = CUBLASLT_EPILOGUE_RELU; break;
        case FA_LT_EPILOGUE_RELU_BIAS: native_ep = CUBLASLT_EPILOGUE_RELU_BIAS; wants_bias_attr = true; break;
        case FA_LT_EPILOGUE_GELU:      native_ep = CUBLASLT_EPILOGUE_GELU; break;
        case FA_LT_EPILOGUE_GELU_BIAS: native_ep = CUBLASLT_EPILOGUE_GELU_BIAS; wants_bias_attr = true; break;
        case FA_LT_EPILOGUE_SILU:      native_ep = CUBLASLT_EPILOGUE_DEFAULT; silu_post = true; break;
        case FA_LT_EPILOGUE_SILU_BIAS: native_ep = CUBLASLT_EPILOGUE_DEFAULT; wants_bias_attr = false; silu_post = true; break;
        default: return rt(cudaErrorInvalidValue);
    }

    bool selected = try_select_lt_algo(
        p.get(), native_ep, wants_bias_attr, ws_limit, false, &p->algo, &p->workspace_bytes);
    if (selected) {
        p->has_algo = true;
        p->selected_lt_epilogue = native_ep;
        p->selected_bias_dtype = wants_bias_attr;
        p->fused_epilogue = !silu_post && (s.epilogue != FA_LT_EPILOGUE_NONE);
        if (silu_post) {
            // Apply bias (if any) + SiLU in one vectorized post-epilogue pass so cublasLt
            // can select its fastest CUBLASLT_EPILOGUE_DEFAULT GEMM algorithm.
            p->post_apply_bias = (s.epilogue == FA_LT_EPILOGUE_SILU_BIAS);
            p->post_epilogue = s.epilogue;
        }
    } else if (native_ep != CUBLASLT_EPILOGUE_DEFAULT) {
        // Fallback: select default cublasLt algo and apply epilogue in coalesced post kernel.
        selected = try_select_lt_algo(
            p.get(), CUBLASLT_EPILOGUE_DEFAULT, false, ws_limit, false, &p->algo, &p->workspace_bytes);
        if (!selected) {
            return rt(cudaErrorNotSupported);
        }
        p->has_algo = true;
        p->selected_lt_epilogue = CUBLASLT_EPILOGUE_DEFAULT;
        p->selected_bias_dtype = false;
        p->fused_epilogue = false;
        p->post_apply_bias = epilogue_has_bias(s.epilogue);
        p->post_epilogue = s.epilogue;
    } else {
        return rt(cudaErrorNotSupported);
    }

    p->route = FA_LT_ROUTE_CUBLASLT;
    *route_out = p->route;
    *workspace_out = p->workspace_bytes;
    *fused_epilogue_out = p->fused_epilogue ? 1 : 0;
    *plan_out = p.release();
    return 0;
}

extern "C" int fa_cuda_lt_matmul_run(
    void *plan_ptr,
    const void *a,
    const void *b,
    const void *bias_opt,
    void *c,
    float alpha,
    float beta)
{
    auto *p = reinterpret_cast<CublasLtPlan *>(plan_ptr);
    if (!p) return rt(cudaErrorInvalidValue);
    const auto &s = p->spec;
    if (p->route == FA_LT_ROUTE_EMPTY) return 0;

    if (epilogue_has_bias(s.epilogue) && !bias_opt) {
        return rt(cudaErrorInvalidValue);
    }
    if (!c) return rt(cudaErrorInvalidValue);

    TRY_LT(activate(p->ctx));

    if (p->route == FA_LT_ROUTE_ZERO) {
        if (beta != 0.0f && s.epilogue == FA_LT_EPILOGUE_NONE) return 0;
        const uint64_t total = static_cast<uint64_t>(s.batch_count) * s.m * s.n;
        const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
        if (s.out_dtype == FA_LT_DTYPE_F32) {
            zero_strided_kernel<FA_LT_DTYPE_F32><<<blocks, 256, 0, p->ctx->stream>>>(
                s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias_opt, s.epilogue);
        } else if (s.out_dtype == FA_LT_DTYPE_BF16) {
            zero_strided_kernel<FA_LT_DTYPE_BF16><<<blocks, 256, 0, p->ctx->stream>>>(
                s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias_opt, s.epilogue);
        } else {
            zero_strided_kernel<FA_LT_DTYPE_F16><<<blocks, 256, 0, p->ctx->stream>>>(
                s.batch_count, s.m, s.n, s.ldc, s.stride_c, c, bias_opt, s.epilogue);
        }
        return rt(cudaGetLastError());
    }

    if (!a || !b) return rt(cudaErrorInvalidValue);

    if (p->route == FA_LT_ROUTE_GEMV_NT) {
        if (s.dtype == FA_LT_DTYPE_BF16) {
            return launch_gemv_nt<FA_LT_DTYPE_BF16>(p, a, b, bias_opt, c, alpha, beta);
        }
        return launch_gemv_nt<FA_LT_DTYPE_F16>(p, a, b, bias_opt, c, alpha, beta);
    }

    if (p->route == FA_LT_ROUTE_GEMV_NN) {
        if (s.dtype == FA_LT_DTYPE_BF16) {
            return launch_gemv_nn<FA_LT_DTYPE_BF16>(p, a, b, bias_opt, c, alpha, beta);
        }
        return launch_gemv_nn<FA_LT_DTYPE_F16>(p, a, b, bias_opt, c, alpha, beta);
    }

    // Standard cublasLt heuristic-cached path.
    if (epilogue_has_bias(s.epilogue) && !p->post_apply_bias && bias_opt != p->last_bias_ptr) {
        TRY_LT(lt_status(cublasLtMatmulDescSetAttribute(
            p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_opt, sizeof(bias_opt))));
        p->last_bias_ptr = bias_opt;
    }

    const bool use_beta1 = (beta != 0.0f);
    if (use_beta1 && !p->beta1_checked && p->has_algo &&
        !s.require_deterministic &&
        (s.batch_count == 1 || (s.stride_a >= 0 && s.stride_b >= 0 && s.stride_c >= 0)) &&
        !p->selected_bias_dtype && p->selected_lt_epilogue == CUBLASLT_EPILOGUE_DEFAULT)
    {
        const uint64_t macs =
            static_cast<uint64_t>(s.batch_count) * static_cast<uint64_t>(s.m) *
            static_cast<uint64_t>(s.n) * static_cast<uint64_t>(s.k);
        if (macs >= (1ULL << 25)) {
            if (try_select_lt_algo(
                    p, p->selected_lt_epilogue, false, p->ws_limit, true,
                    &p->algo_beta1, &p->workspace_bytes_beta1)) {
                p->has_algo_beta1 = true;
            }
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (p->has_algo_beta1 ||
            (cudaStreamIsCapturing(p->ctx->stream, &cap) == cudaSuccess &&
             cap == cudaStreamCaptureStatusNone)) {
            p->beta1_checked = true;
        }
    }
    const cublasLtMatmulAlgo_t *run_algo =
        (use_beta1 && p->has_algo_beta1) ? &p->algo_beta1 : (p->has_algo ? &p->algo : nullptr);
    const size_t run_ws =
        (use_beta1 && p->has_algo_beta1) ? p->workspace_bytes_beta1 : p->workspace_bytes;

    TRY_LT(lt_status(cublasLtMatmul(
        p->ctx->blas_lt,
        p->op_desc,
        &alpha,
        b, p->layout_b,
        a, p->layout_a,
        &beta,
        c, p->layout_c,
        c, p->layout_c,
        run_algo,
        run_ws ? p->ctx->blas_workspace : nullptr,
        run_ws,
        p->ctx->stream)));

    return launch_post_epilogue(p, c, bias_opt);
}

extern "C" void fa_cuda_lt_matmul_destroy(void *plan_ptr) {
    delete reinterpret_cast<CublasLtPlan *>(plan_ptr);
}
