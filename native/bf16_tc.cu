#include "bf16_tc.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

static int blas_status(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS ? 0 : 2000 + (int)s; }

__host__ __device__ __forceinline__ uint64_t umin64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, off);
        v = (isnan(v) || isnan(o)) ? NAN : fmaxf(v, o);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_f32(float v) {
    __shared__ float smem[8];
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        t = warp_reduce_sum_f32(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double block_reduce_sum_f64(double v) {
    __shared__ double smem[8];
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f64(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0;
        t = warp_reduce_sum_f64(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    double out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max_f32(float v) {
    __shared__ float smem[8];
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    v = warp_reduce_max_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : -INFINITY;
        t = warp_reduce_max_f32(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// Shared 16-bit half-precision traits for BF16 (__nv_bfloat16) and FP16 (__half).
template <typename T>
struct HalfTraits;

template <>
struct HalfTraits<__nv_bfloat16> {
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static void unpack8(uint4 p, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&p.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&p.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&p.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&p.w));
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
#else
        const __nv_bfloat16 *b = reinterpret_cast<const __nv_bfloat16 *>(&p);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = __bfloat162float(b[k]);
#endif
    }
    __device__ __forceinline__ static uint4 pack8(const float in[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
        return make_uint4(
            *reinterpret_cast<const uint32_t *>(&b0),
            *reinterpret_cast<const uint32_t *>(&b1),
            *reinterpret_cast<const uint32_t *>(&b2),
            *reinterpret_cast<const uint32_t *>(&b3));
#else
        uint4 res;
        __nv_bfloat16 *b = reinterpret_cast<__nv_bfloat16 *>(&res);
        #pragma unroll
        for (int k = 0; k < 8; ++k) b[k] = __float2bfloat16_rn(in[k]);
        return res;
#endif
    }
};

template <>
struct HalfTraits<__half> {
    __device__ __forceinline__ static float to_f32(__half v) {
        return __half2float(v);
    }
    __device__ __forceinline__ static __half from_f32(float v) {
        return __float2half_rn(v);
    }
    __device__ __forceinline__ static void unpack8(uint4 p, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&p.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&p.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&p.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&p.w));
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
#else
        const __half *h = reinterpret_cast<const __half *>(&p);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = __half2float(h[k]);
#endif
    }
    __device__ __forceinline__ static uint4 pack8(const float in[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        __half2 h0 = __floats2half2_rn(in[0], in[1]);
        __half2 h1 = __floats2half2_rn(in[2], in[3]);
        __half2 h2 = __floats2half2_rn(in[4], in[5]);
        __half2 h3 = __floats2half2_rn(in[6], in[7]);
        return make_uint4(
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1),
            *reinterpret_cast<const uint32_t *>(&h2),
            *reinterpret_cast<const uint32_t *>(&h3));
#else
        uint4 res;
        __half *h = reinterpret_cast<__half *>(&res);
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(in[k]);
        return res;
#endif
    }
};

__device__ __forceinline__ void unpack_bf16x8(uint4 p, float out[8]) {
    HalfTraits<__nv_bfloat16>::unpack8(p, out);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    return HalfTraits<__nv_bfloat16>::pack8(in);
}

__device__ __forceinline__ uint4 philox4x32_10_dev(uint4 ctr, uint2 key) {
    constexpr uint64_t M0 = 0xD2511F53ULL;
    constexpr uint64_t M1 = 0xCD9E8D57ULL;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = M0 * static_cast<uint64_t>(ctr.x);
        uint64_t p1 = M1 * static_cast<uint64_t>(ctr.z);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_unit_f32_dev(uint32_t word) {
    return static_cast<float>(word >> 8) * (1.0f / 16777216.0f);
}

// --- Vectorized Half RmsNorm (and fused Residual + RmsNorm) ---

// 0-SMEM, 0-barrier warp-per-row RmsNorm forward for cols <= 1024 (4 warps = 4 rows per 128-thread block).
template<typename T, bool FUSED_RESIDUAL, int ITERS>
__global__ void rmsnorm_fwd_warp_vec8_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ a,
    const T *__restrict__ b,
    const T *__restrict__ weight,
    T *__restrict__ residual_out,
    T *__restrict__ y,
    float *__restrict__ inv_rms_out)
{
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t r = static_cast<uint64_t>(blockIdx.x) * 4ULL + warp;
    if (r >= rows) return;

    const uint64_t cols8 = cols >> 3;
    const uint4 *a8 = reinterpret_cast<const uint4 *>(a + r * cols);
    const uint4 *b8 = FUSED_RESIDUAL ? reinterpret_cast<const uint4 *>(b + r * cols) : nullptr;
    const uint4 *w8 = weight ? reinterpret_cast<const uint4 *>(weight) : nullptr;
    uint4 *res8 = FUSED_RESIDUAL ? reinterpret_cast<uint4 *>(residual_out + r * cols) : nullptr;
    uint4 *y8 = reinterpret_cast<uint4 *>(y + r * cols);

    uint4 x_raw[ITERS];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint64_t j = static_cast<uint64_t>(it) * 32ULL + lane;
        if (j < cols8) {
            uint4 xr = a8[j];
            float x_reg[8];
            HalfTraits<T>::unpack8(xr, x_reg);
            if constexpr (FUSED_RESIDUAL) {
                float b_reg[8];
                HalfTraits<T>::unpack8(b8[j], b_reg);
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] += b_reg[k];
                xr = HalfTraits<T>::pack8(x_reg);
                res8[j] = xr;
                HalfTraits<T>::unpack8(xr, x_reg);
            }
            x_raw[it] = xr;
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += x_reg[k] * x_reg[k];
        }
    }

    const float total_sq = warp_allreduce_sum_f32(sum_sq);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    if (inv_rms_out && lane == 0u) inv_rms_out[r] = inv_rms;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint64_t j = static_cast<uint64_t>(it) * 32ULL + lane;
        if (j < cols8) {
            float x_reg[8];
            HalfTraits<T>::unpack8(x_raw[it], x_reg);
            if (w8) {
                float w_reg[8];
                HalfTraits<T>::unpack8(__ldg(&w8[j]), w_reg);
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] = x_reg[k] * inv_rms * w_reg[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] *= inv_rms;
            }
            y8[j] = HalfTraits<T>::pack8(x_reg);
        }
    }
}

template<typename T, bool FUSED_RESIDUAL>
__global__ void rmsnorm_fwd_vec8_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ a,
    const T *__restrict__ b,
    const T *__restrict__ weight,
    T *__restrict__ residual_out,
    T *__restrict__ y,
    float *__restrict__ inv_rms_out)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    uint64_t cols8 = cols >> 3;
    const uint4 *a8 = reinterpret_cast<const uint4 *>(a + r * cols);
    const uint4 *b8 = FUSED_RESIDUAL ? reinterpret_cast<const uint4 *>(b + r * cols) : nullptr;
    const uint4 *w8 = weight ? reinterpret_cast<const uint4 *>(weight) : nullptr;
    uint4 *res8 = FUSED_RESIDUAL ? reinterpret_cast<uint4 *>(residual_out + r * cols) : nullptr;
    uint4 *y8 = reinterpret_cast<uint4 *>(y + r * cols);

    // Single-pass register cache when cols8 <= blockDim.x (covers cols <= 2048 at 256 threads!).
    if (cols8 <= blockDim.x) {
        float x_reg[8];
        float sum_sq = 0.0f;
        if (threadIdx.x < cols8) {
            HalfTraits<T>::unpack8(a8[threadIdx.x], x_reg);
            if constexpr (FUSED_RESIDUAL) {
                float b_reg[8];
                HalfTraits<T>::unpack8(b8[threadIdx.x], b_reg);
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] += b_reg[k];
                uint4 packed = HalfTraits<T>::pack8(x_reg);
                res8[threadIdx.x] = packed;
                HalfTraits<T>::unpack8(packed, x_reg);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq += x_reg[k] * x_reg[k];
        }
        float total_sq = block_reduce_sum_f32(sum_sq);
        float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
        if (inv_rms_out && threadIdx.x == 0) inv_rms_out[r] = inv_rms;
        if (threadIdx.x < cols8) {
            if (w8) {
                float w_reg[8];
                HalfTraits<T>::unpack8(w8[threadIdx.x], w_reg);
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] = x_reg[k] * inv_rms * w_reg[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) x_reg[k] *= inv_rms;
            }
            y8[threadIdx.x] = HalfTraits<T>::pack8(x_reg);
        }
        return;
    }

    // General multi-iteration cols8 > blockDim.x
    float sum_sq = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        float x_reg[8];
        HalfTraits<T>::unpack8(a8[j], x_reg);
        if constexpr (FUSED_RESIDUAL) {
            float b_reg[8];
            HalfTraits<T>::unpack8(b8[j], b_reg);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x_reg[k] += b_reg[k];
            uint4 packed = HalfTraits<T>::pack8(x_reg);
            res8[j] = packed;
            HalfTraits<T>::unpack8(packed, x_reg);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_sq += x_reg[k] * x_reg[k];
    }
    float total_sq = block_reduce_sum_f32(sum_sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    if (inv_rms_out && threadIdx.x == 0) inv_rms_out[r] = inv_rms;

    const uint4 *src8 = FUSED_RESIDUAL ? res8 : a8;
    for (uint64_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        float x_reg[8];
        HalfTraits<T>::unpack8(src8[j], x_reg);
        if (w8) {
            float w_reg[8];
            HalfTraits<T>::unpack8(w8[j], w_reg);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x_reg[k] = x_reg[k] * inv_rms * w_reg[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) x_reg[k] *= inv_rms;
        }
        y8[j] = HalfTraits<T>::pack8(x_reg);
    }
}

template<typename T, bool FUSED_RESIDUAL>
__global__ void rmsnorm_fwd_scalar_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ a,
    const T *__restrict__ b,
    const T *__restrict__ weight,
    T *__restrict__ residual_out,
    T *__restrict__ y,
    float *__restrict__ inv_rms_out)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *ar = a + r * cols;
    const T *br = FUSED_RESIDUAL ? (b + r * cols) : nullptr;
    T *rr = FUSED_RESIDUAL ? (residual_out + r * cols) : nullptr;
    T *yr = y + r * cols;

    float sum_sq = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = HalfTraits<T>::to_f32(ar[j]);
        if constexpr (FUSED_RESIDUAL) {
            T s = HalfTraits<T>::from_f32(v + HalfTraits<T>::to_f32(br[j]));
            rr[j] = s;
            v = HalfTraits<T>::to_f32(s);
        }
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum_f32(sum_sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    if (inv_rms_out && threadIdx.x == 0) inv_rms_out[r] = inv_rms;

    const T *sr = FUSED_RESIDUAL ? rr : ar;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = HalfTraits<T>::to_f32(sr[j]) * inv_rms;
        if (weight) v *= HalfTraits<T>::to_f32(weight[j]);
        yr[j] = HalfTraits<T>::from_f32(v);
    }
}

// 0-SMEM, 0-barrier warp-per-row RmsNorm backward dX for cols <= 1024 (4 warps = 4 rows per 128-thread block).
template<typename T, int ITERS>
__global__ void rmsnorm_bwd_dx_warp_vec8_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ x,
    const T *__restrict__ weight,
    const float *__restrict__ inv_rms_in,
    const T *__restrict__ dy,
    T *__restrict__ dx,
    int accumulate_dx)
{
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t r = static_cast<uint64_t>(blockIdx.x) * 4ULL + warp;
    if (r >= rows) return;

    const uint64_t cols8 = cols >> 3;
    const uint4 *x8 = reinterpret_cast<const uint4 *>(x + r * cols);
    const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy + r * cols);
    const uint4 *w8 = weight ? reinterpret_cast<const uint4 *>(weight) : nullptr;
    uint4 *dx8 = reinterpret_cast<uint4 *>(dx + r * cols);

    uint4 x_raw[ITERS];
    uint4 dy_raw[ITERS];
    float sum_sq = 0.0f;
    float dot = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint64_t j = static_cast<uint64_t>(it) * 32ULL + lane;
        if (j < cols8) {
            const uint4 xr = x8[j];
            const uint4 dyr = dy8[j];
            x_raw[it] = xr;
            dy_raw[it] = dyr;
            float xv[8], dyv[8];
            HalfTraits<T>::unpack8(xr, xv);
            HalfTraits<T>::unpack8(dyr, dyv);
            if (w8) {
                float wv[8];
                HalfTraits<T>::unpack8(__ldg(&w8[j]), wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot += (dyv[k] * wv[k]) * xv[k];
                    if (!inv_rms_in) sum_sq += xv[k] * xv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot += dyv[k] * xv[k];
                    if (!inv_rms_in) sum_sq += xv[k] * xv[k];
                }
            }
        }
    }

    const float inv_rms = inv_rms_in
        ? __ldg(&inv_rms_in[r])
        : rsqrtf(warp_allreduce_sum_f32(sum_sq) / static_cast<float>(cols) + eps);
    const float total_dot = warp_allreduce_sum_f32(dot);
    const float coeff = total_dot * (inv_rms * inv_rms) / static_cast<float>(cols);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint64_t j = static_cast<uint64_t>(it) * 32ULL + lane;
        if (j < cols8) {
            float xv[8], dyv[8], outv[8];
            HalfTraits<T>::unpack8(x_raw[it], xv);
            HalfTraits<T>::unpack8(dy_raw[it], dyv);
            if (w8) {
                float wv[8];
                HalfTraits<T>::unpack8(__ldg(&w8[j]), wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) dyv[k] *= wv[k];
            }
            if (accumulate_dx) {
                float prev[8];
                HalfTraits<T>::unpack8(dx8[j], prev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    outv[k] = prev[k] + inv_rms * (dyv[k] - xv[k] * coeff);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    outv[k] = inv_rms * (dyv[k] - xv[k] * coeff);
                }
            }
            dx8[j] = HalfTraits<T>::pack8(outv);
        }
    }
}

template<typename T>
__global__ void rmsnorm_bwd_dx_vec8_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ x,
    const T *__restrict__ weight,
    const float *__restrict__ inv_rms_in,
    const T *__restrict__ dy,
    T *__restrict__ dx,
    int accumulate_dx)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    uint64_t cols8 = cols >> 3;
    const uint4 *x8 = reinterpret_cast<const uint4 *>(x + r * cols);
    const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy + r * cols);
    const uint4 *w8 = weight ? reinterpret_cast<const uint4 *>(weight) : nullptr;
    uint4 *dx8 = reinterpret_cast<uint4 *>(dx + r * cols);

    if (cols8 <= blockDim.x) {
        float xv[8], dyv[8], wv[8];
        float sum_sq = 0.0f;
        float dot = 0.0f;
        if (threadIdx.x < cols8) {
            HalfTraits<T>::unpack8(x8[threadIdx.x], xv);
            HalfTraits<T>::unpack8(dy8[threadIdx.x], dyv);
            if (w8) {
                HalfTraits<T>::unpack8(w8[threadIdx.x], wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dyv[k] *= wv[k];
                    dot += dyv[k] * xv[k];
                    if (!inv_rms_in) sum_sq += xv[k] * xv[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot += dyv[k] * xv[k];
                    if (!inv_rms_in) sum_sq += xv[k] * xv[k];
                }
            }
        }
        float inv_rms = inv_rms_in ? inv_rms_in[r]
            : rsqrtf(block_reduce_sum_f32(sum_sq) / static_cast<float>(cols) + eps);
        float total_dot = block_reduce_sum_f32(dot);
        float coeff = total_dot * (inv_rms * inv_rms) / static_cast<float>(cols);
        if (threadIdx.x < cols8) {
            float outv[8];
            if (accumulate_dx) {
                float prev[8];
                HalfTraits<T>::unpack8(dx8[threadIdx.x], prev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    outv[k] = prev[k] + inv_rms * (dyv[k] - xv[k] * coeff);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    outv[k] = inv_rms * (dyv[k] - xv[k] * coeff);
                }
            }
            dx8[threadIdx.x] = HalfTraits<T>::pack8(outv);
        }
        return;
    }

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        float xv[8], dyv[8];
        HalfTraits<T>::unpack8(x8[j], xv);
        HalfTraits<T>::unpack8(dy8[j], dyv);
        if (w8) {
            float wv[8];
            HalfTraits<T>::unpack8(w8[j], wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot += (dyv[k] * wv[k]) * xv[k];
                if (!inv_rms_in) sum_sq += xv[k] * xv[k];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot += dyv[k] * xv[k];
                if (!inv_rms_in) sum_sq += xv[k] * xv[k];
            }
        }
    }
    float inv_rms = inv_rms_in ? inv_rms_in[r]
        : rsqrtf(block_reduce_sum_f32(sum_sq) / static_cast<float>(cols) + eps);
    float total_dot = block_reduce_sum_f32(dot);
    float coeff = total_dot * (inv_rms * inv_rms) / static_cast<float>(cols);
    for (uint64_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        float xv[8], dyv[8], outv[8];
        HalfTraits<T>::unpack8(x8[j], xv);
        HalfTraits<T>::unpack8(dy8[j], dyv);
        if (w8) {
            float wv[8];
            HalfTraits<T>::unpack8(w8[j], wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) dyv[k] *= wv[k];
        }
        if (accumulate_dx) {
            float prev[8];
            HalfTraits<T>::unpack8(dx8[j], prev);
            #pragma unroll
            for (int k = 0; k < 8; ++k) outv[k] = prev[k] + inv_rms * (dyv[k] - xv[k] * coeff);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) outv[k] = inv_rms * (dyv[k] - xv[k] * coeff);
        }
        dx8[j] = HalfTraits<T>::pack8(outv);
    }
}

template<typename T>
__global__ void rmsnorm_bwd_dx_scalar_kernel(
    uint64_t rows,
    uint64_t cols,
    float eps,
    const T *__restrict__ x,
    const T *__restrict__ weight,
    const float *__restrict__ inv_rms_in,
    const T *__restrict__ dy,
    T *__restrict__ dx,
    int accumulate_dx)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * cols;
    const T *dyr = dy + r * cols;
    T *dxr = dx + r * cols;

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float xv = HalfTraits<T>::to_f32(xr[j]);
        float g = HalfTraits<T>::to_f32(dyr[j]) * (weight ? HalfTraits<T>::to_f32(weight[j]) : 1.0f);
        dot += g * xv;
        if (!inv_rms_in) sum_sq += xv * xv;
    }
    float inv_rms = inv_rms_in ? inv_rms_in[r]
        : rsqrtf(block_reduce_sum_f32(sum_sq) / static_cast<float>(cols) + eps);
    float total_dot = block_reduce_sum_f32(dot);
    float coeff = total_dot * (inv_rms * inv_rms) / static_cast<float>(cols);
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float xv = HalfTraits<T>::to_f32(xr[j]);
        float g = HalfTraits<T>::to_f32(dyr[j]) * (weight ? HalfTraits<T>::to_f32(weight[j]) : 1.0f);
        float d = inv_rms * (g - xv * coeff);
        if (accumulate_dx) d += HalfTraits<T>::to_f32(dxr[j]);
        dxr[j] = HalfTraits<T>::from_f32(d);
    }
}

// Deterministic zero-atomic 2-stage reduction for RmsNorm dWeight (FP32 master grad).
template<typename T>
__global__ void rmsnorm_bwd_dw_partial_kernel(
    uint64_t rows,
    uint64_t cols,
    const T *__restrict__ x,
    const float *__restrict__ inv_rms,
    const T *__restrict__ dy,
    float *__restrict__ partials)
{
    uint64_t chunk = blockIdx.y;
    uint64_t chunks = gridDim.y;
    uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    uint64_t r_begin = (rows * chunk) / chunks;
    uint64_t r_end = (rows * (chunk + 1)) / chunks;
    float acc = 0.0f;
    for (uint64_t r = r_begin; r < r_end; ++r) {
        float xv = HalfTraits<T>::to_f32(x[r * cols + col]);
        float dyv = HalfTraits<T>::to_f32(dy[r * cols + col]);
        acc += dyv * xv * inv_rms[r];
    }
    partials[chunk * cols + col] = acc;
}

__global__ void rmsnorm_bwd_dw_finalize_kernel(
    uint64_t chunks,
    uint64_t cols,
    const float *__restrict__ partials,
    float *__restrict__ dweight,
    int accumulate_dw)
{
    uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = accumulate_dw ? dweight[col] : 0.0f;
    for (uint64_t c = 0; c < chunks; ++c) {
        acc += partials[c * cols + col];
    }
    dweight[col] = acc;
}

// --- Vectorized Half LayerNorm ---

template<typename T>
__global__ void layernorm_fwd_kernel(
    uint64_t rows, uint64_t cols, float eps,
    const T *__restrict__ x,
    T *__restrict__ y)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * cols;
    T *yr = y + r * cols;
    float s = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) s += HalfTraits<T>::to_f32(xr[j]);
    float mean = block_reduce_sum_f32(s) / static_cast<float>(cols);
    float v = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float d = HalfTraits<T>::to_f32(xr[j]) - mean;
        v += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_f32(v) / static_cast<float>(cols) + eps);
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        yr[j] = HalfTraits<T>::from_f32((HalfTraits<T>::to_f32(xr[j]) - mean) * inv_std);
    }
}

template<typename T>
__global__ void layernorm_bwd_kernel(
    uint64_t rows, uint64_t cols, float eps,
    const T *__restrict__ x,
    const T *__restrict__ dy,
    T *__restrict__ dx,
    int accumulate)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * cols;
    const T *dyr = dy + r * cols;
    T *dxr = dx + r * cols;
    float s = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) s += HalfTraits<T>::to_f32(xr[j]);
    float mean = block_reduce_sum_f32(s) / static_cast<float>(cols);
    float v = 0.0f, sum_dy = 0.0f, sum_dy_x = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float d = HalfTraits<T>::to_f32(xr[j]) - mean;
        float g = HalfTraits<T>::to_f32(dyr[j]);
        v += d * d;
        sum_dy += g;
        sum_dy_x += g * d;
    }
    float inv_std = rsqrtf(block_reduce_sum_f32(v) / static_cast<float>(cols) + eps);
    float mean_dy = block_reduce_sum_f32(sum_dy) / static_cast<float>(cols);
    float dot = block_reduce_sum_f32(sum_dy_x) * (inv_std * inv_std) / static_cast<float>(cols);
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float d = HalfTraits<T>::to_f32(xr[j]) - mean;
        float g = HalfTraits<T>::to_f32(dyr[j]);
        float out = inv_std * (g - mean_dy - d * dot);
        if (accumulate) out += HalfTraits<T>::to_f32(dxr[j]);
        dxr[j] = HalfTraits<T>::from_f32(out);
    }
}

// --- Vectorized Half Softmax ---

template<typename T>
__global__ void softmax_fwd_kernel(
    uint64_t rows, uint64_t cols,
    const T *__restrict__ x,
    T *__restrict__ y)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *xr = x + r * cols;
    T *yr = y + r * cols;
    float m = -INFINITY;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = HalfTraits<T>::to_f32(xr[j]);
        m = (isnan(m) || isnan(v)) ? NAN : fmaxf(m, v);
    }
    m = block_reduce_max_f32(m);
    float s = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        s += expf(HalfTraits<T>::to_f32(xr[j]) - m);
    }
    float inv_s = 1.0f / block_reduce_sum_f32(s);
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        yr[j] = HalfTraits<T>::from_f32(expf(HalfTraits<T>::to_f32(xr[j]) - m) * inv_s);
    }
}

template<typename T>
__global__ void softmax_bwd_kernel(
    uint64_t rows, uint64_t cols,
    const T *__restrict__ y,
    const T *__restrict__ dy,
    T *__restrict__ dx,
    int accumulate)
{
    uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const T *yr = y + r * cols;
    const T *dyr = dy + r * cols;
    T *dxr = dx + r * cols;
    float dot = 0.0f;
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        dot += HalfTraits<T>::to_f32(yr[j]) * HalfTraits<T>::to_f32(dyr[j]);
    }
    dot = block_reduce_sum_f32(dot);
    for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float yv = HalfTraits<T>::to_f32(yr[j]);
        float g = yv * (HalfTraits<T>::to_f32(dyr[j]) - dot);
        if (accumulate) g += HalfTraits<T>::to_f32(dxr[j]);
        dxr[j] = HalfTraits<T>::from_f32(g);
    }
}

// --- Vectorized BF16 SwiGLU (fused [rows, 2*hidden] -> [rows, hidden]) ---

__global__ void bf16_swiglu_fwd_vec8_kernel(
    uint64_t rows, uint64_t hidden,
    const __nv_bfloat16 *__restrict__ gate_up,
    __nv_bfloat16 *__restrict__ out)
{
    uint64_t h8 = hidden >> 3;
    uint64_t total8 = rows * h8;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint4 *gu8 = reinterpret_cast<const uint4 *>(gate_up);
    uint4 *o8 = reinterpret_cast<uint4 *>(out);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total8; idx += stride) {
        uint64_t r = idx / h8;
        uint64_t c = idx - r * h8;
        float g[8], u[8], y[8];
        unpack_bf16x8(gu8[r * (2 * h8) + c], g);
        unpack_bf16x8(gu8[r * (2 * h8) + h8 + c], u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = 1.0f / (1.0f + expf(-g[k]));
            y[k] = (g[k] * sig) * u[k];
        }
        o8[idx] = pack_bf16x8(y);
    }
}

__global__ void bf16_swiglu_fwd_scalar_kernel(
    uint64_t rows, uint64_t hidden,
    const __nv_bfloat16 *__restrict__ gate_up,
    __nv_bfloat16 *__restrict__ out)
{
    uint64_t total = rows * hidden;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t r = idx / hidden;
        uint64_t c = idx - r * hidden;
        float g = __bfloat162float(gate_up[r * (2 * hidden) + c]);
        float u = __bfloat162float(gate_up[r * (2 * hidden) + hidden + c]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn((g * sig) * u);
    }
}

__global__ void bf16_swiglu_bwd_vec8_kernel(
    uint64_t rows, uint64_t hidden,
    const __nv_bfloat16 *__restrict__ gate_up,
    const __nv_bfloat16 *__restrict__ dout,
    __nv_bfloat16 *__restrict__ dgate_up)
{
    uint64_t h8 = hidden >> 3;
    uint64_t total8 = rows * h8;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint4 *gu8 = reinterpret_cast<const uint4 *>(gate_up);
    const uint4 *do8 = reinterpret_cast<const uint4 *>(dout);
    uint4 *dgu8 = reinterpret_cast<uint4 *>(dgate_up);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total8; idx += stride) {
        uint64_t r = idx / h8;
        uint64_t c = idx - r * h8;
        float g[8], u[8], dy[8], dg[8], du[8];
        unpack_bf16x8(gu8[r * (2 * h8) + c], g);
        unpack_bf16x8(gu8[r * (2 * h8) + h8 + c], u);
        unpack_bf16x8(do8[idx], dy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = 1.0f / (1.0f + expf(-g[k]));
            float silu = g[k] * sig;
            float dsilu = sig * (1.0f + g[k] * (1.0f - sig));
            dg[k] = dy[k] * u[k] * dsilu;
            du[k] = dy[k] * silu;
        }
        dgu8[r * (2 * h8) + c] = pack_bf16x8(dg);
        dgu8[r * (2 * h8) + h8 + c] = pack_bf16x8(du);
    }
}

__global__ void bf16_swiglu_bwd_scalar_kernel(
    uint64_t rows, uint64_t hidden,
    const __nv_bfloat16 *__restrict__ gate_up,
    const __nv_bfloat16 *__restrict__ dout,
    __nv_bfloat16 *__restrict__ dgate_up)
{
    uint64_t total = rows * hidden;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t r = idx / hidden;
        uint64_t c = idx - r * hidden;
        float g = __bfloat162float(gate_up[r * (2 * hidden) + c]);
        float u = __bfloat162float(gate_up[r * (2 * hidden) + hidden + c]);
        float dy = __bfloat162float(dout[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dgate_up[r * (2 * hidden) + c] = __float2bfloat16_rn(dy * u * dsilu);
        dgate_up[r * (2 * hidden) + hidden + c] = __float2bfloat16_rn(dy * silu);
    }
}

// --- Vectorized BF16 Residual Add ---

__global__ void bf16_add_kernel(
    uint64_t n,
    const __nv_bfloat16 *__restrict__ a,
    const __nv_bfloat16 *__restrict__ b,
    __nv_bfloat16 *__restrict__ out)
{
    uint64_t n8 = n >> 3;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    if (((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL)) {
        const uint4 *a8 = reinterpret_cast<const uint4 *>(a);
        const uint4 *b8 = reinterpret_cast<const uint4 *>(b);
        uint4 *o8 = reinterpret_cast<uint4 *>(out);
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n8; i += stride) {
            float av[8], bv[8], cv[8];
            unpack_bf16x8(a8[i], av);
            unpack_bf16x8(b8[i], bv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) cv[k] = av[k] + bv[k];
            o8[i] = pack_bf16x8(cv);
        }
        uint64_t tail = n8 << 3;
        for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
        }
        return;
    }
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// --- Vectorized BF16 RoPE (arbitrary 4D stride_b, stride_h, stride_t with stride_d == 1; in-place safe) ---

__global__ void bf16_rope_kernel(
    uint64_t batch, uint64_t heads, uint64_t seq_len, uint64_t head_dim, uint64_t rotary_dim,
    int64_t in_sb, int64_t in_sh, int64_t in_st,
    int64_t out_sb, int64_t out_sh, int64_t out_st,
    const float *__restrict__ cos_tbl,
    const float *__restrict__ sin_tbl,
    const __nv_bfloat16 *__restrict__ inp,
    __nv_bfloat16 *__restrict__ out,
    int inverse,
    int accumulate)
{
    uint64_t half = rotary_dim >> 1;
    uint64_t pass = head_dim - rotary_dim;
    uint64_t work = half + pass;
    uint64_t rows = batch * heads * seq_len;
    uint64_t total = rows * work;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t row = idx / work;
        uint64_t col = idx - row * work;
        uint64_t t = row % seq_len;
        uint64_t tmp = row / seq_len;
        uint64_t h = tmp % heads;
        uint64_t b = tmp / heads;
        const __nv_bfloat16 *x_row = inp + static_cast<int64_t>(b) * in_sb
                                         + static_cast<int64_t>(h) * in_sh
                                         + static_cast<int64_t>(t) * in_st;
        __nv_bfloat16 *y_row = out + static_cast<int64_t>(b) * out_sb
                                   + static_cast<int64_t>(h) * out_sh
                                   + static_cast<int64_t>(t) * out_st;
        if (col < half) {
            float a = __bfloat162float(x_row[col]);
            float bb = __bfloat162float(x_row[col + half]);
            float c = cos_tbl[t * half + col];
            float s = sin_tbl[t * half + col];
            float y0 = inverse ? (a * c + bb * s) : (a * c - bb * s);
            float y1 = inverse ? (-a * s + bb * c) : (a * s + bb * c);
            if (accumulate) {
                y0 += __bfloat162float(y_row[col]);
                y1 += __bfloat162float(y_row[col + half]);
            }
            y_row[col] = __float2bfloat16_rn(y0);
            y_row[col + half] = __float2bfloat16_rn(y1);
        } else {
            uint64_t d = rotary_dim + (col - half);
            float v = __bfloat162float(x_row[d]);
            if (accumulate) v += __bfloat162float(y_row[d]);
            y_row[d] = __float2bfloat16_rn(v);
        }
    }
}

// --- BF16 Embedding Fwd + Deterministic Zero-Atomic FP32 Master Grad Bwd ---

__global__ void bf16_embedding_fwd_kernel(
    uint64_t vocab, uint64_t dim, uint64_t num_idx,
    const __nv_bfloat16 *__restrict__ table,
    const int64_t *__restrict__ indices,
    __nv_bfloat16 *__restrict__ out)
{
    bool vec8 = ((dim & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(table) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL);
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    if (vec8) {
        uint64_t dim8 = dim >> 3;
        uint64_t total8 = num_idx * dim8;
        const uint4 *t8 = reinterpret_cast<const uint4 *>(table);
        uint4 *o8 = reinterpret_cast<uint4 *>(out);
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total8; i += stride) {
            uint64_t pos = i / dim8;
            uint64_t d8 = i - pos * dim8;
            int64_t tok = indices[pos];
            o8[i] = (tok >= 0 && static_cast<uint64_t>(tok) < vocab)
                ? t8[static_cast<uint64_t>(tok) * dim8 + d8]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    uint64_t total = num_idx * dim;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        uint64_t pos = i / dim;
        uint64_t d = i - pos * dim;
        int64_t tok = indices[pos];
        out[i] = (tok >= 0 && static_cast<uint64_t>(tok) < vocab)
            ? table[static_cast<uint64_t>(tok) * dim + d]
            : __float2bfloat16_rn(0.0f);
    }
}

constexpr int BF16_EMB_ROWS = 4;
constexpr int BF16_EMB_TILE = 256;

__global__ void bf16_embedding_bwd_f32_det_kernel(
    uint64_t vocab, uint64_t dim, uint64_t num_idx,
    int64_t padding_idx, int has_pad,
    const int64_t *__restrict__ indices,
    const __nv_bfloat16 *__restrict__ upstream,
    float *__restrict__ grad_table,
    int accumulate)
{
    __shared__ int64_t s_idx[BF16_EMB_TILE];
    __shared__ uint32_t s_hits[BF16_EMB_ROWS][BF16_EMB_TILE];
    __shared__ int s_cnt[BF16_EMB_ROWS];

    uint64_t base_row = static_cast<uint64_t>(blockIdx.x) * BF16_EMB_ROWS;
    if (base_row >= vocab) return;
    int n_rows = static_cast<int>(umin64(BF16_EMB_ROWS, vocab - base_row));

    if (!accumulate) {
        for (int r = 0; r < n_rows; ++r) {
            float *dst = grad_table + (base_row + r) * dim;
            for (uint64_t d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = 0.0f;
        }
    }

    for (uint64_t tile = 0; tile < num_idx; tile += BF16_EMB_TILE) {
        int tlen = static_cast<int>(umin64(BF16_EMB_TILE, num_idx - tile));
        if (threadIdx.x < tlen) s_idx[threadIdx.x] = indices[tile + threadIdx.x];
        __syncthreads();

        if (threadIdx.x < BF16_EMB_ROWS) {
            int r = threadIdx.x;
            int cnt = 0;
            if (r < n_rows) {
                int64_t target = static_cast<int64_t>(base_row + r);
                if (!has_pad || target != padding_idx) {
                    for (int k = 0; k < tlen; ++k) {
                        if (s_idx[k] == target) s_hits[r][cnt++] = static_cast<uint32_t>(tile + k);
                    }
                }
            }
            s_cnt[r] = cnt;
        }
        __syncthreads();

        for (int r = 0; r < n_rows; ++r) {
            int cnt = s_cnt[r];
            if (cnt == 0) continue;
            float *dst = grad_table + (base_row + r) * dim;
            for (uint64_t d = threadIdx.x; d < dim; d += blockDim.x) {
                float acc = dst[d];
                for (int h = 0; h < cnt; ++h) {
                    acc += __bfloat162float(upstream[static_cast<uint64_t>(s_hits[r][h]) * dim + d]);
                }
                dst[d] = acc;
            }
        }
        __syncthreads();
    }
}

__global__ void bf16_embedding_bwd_f32_atomic_kernel(
    uint64_t vocab, uint64_t dim, uint64_t num_idx,
    int64_t padding_idx, int has_pad,
    const int64_t *__restrict__ indices,
    const __nv_bfloat16 *__restrict__ upstream,
    float *__restrict__ grad_table)
{
    uint64_t total = num_idx * dim;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        uint64_t pos = i / dim;
        uint64_t d = i - pos * dim;
        int64_t tok = indices[pos];
        if (tok >= 0 && static_cast<uint64_t>(tok) < vocab && (!has_pad || tok != padding_idx)) {
            atomicAdd(&grad_table[static_cast<uint64_t>(tok) * dim + d], __bfloat162float(upstream[i]));
        }
    }
}

// --- Vectorized BF16 CrossEntropy (Fwd, Bwd, and Fused Single-Pass Fwd+Bwd) ---

__global__ void bf16_ce_count_valid_kernel(
    uint64_t num_rows, uint64_t vocab,
    int64_t ignore_index, int has_ignore,
    const int64_t *__restrict__ targets,
    int32_t *__restrict__ active_out)
{
    __shared__ int32_t s_cnt[8];
    int32_t cnt = 0;
    for (uint64_t i = threadIdx.x; i < num_rows; i += blockDim.x) {
        int64_t t = targets[i];
        if ((!has_ignore || t != ignore_index) && t >= 0 && static_cast<uint64_t>(t) < vocab) cnt += 1;
    }
    cnt = warp_reduce_sum_i32(cnt);
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    if (lane == 0) s_cnt[warp] = cnt;
    __syncthreads();
    if (warp == 0) {
        int32_t c = (lane < (blockDim.x >> 5)) ? s_cnt[lane] : 0;
        c = warp_reduce_sum_i32(c);
        if (lane == 0) active_out[0] = c;
    }
}

__global__ void bf16_ce_reduce_loss_kernel(
    uint64_t num_rows,
    const float *__restrict__ row_losses,
    const int32_t *__restrict__ row_valid,
    float *__restrict__ out_scalar)
{
    __shared__ double s_loss[8];
    __shared__ int32_t s_cnt[8];
    double acc = 0.0;
    int32_t cnt = 0;
    for (uint64_t i = threadIdx.x; i < num_rows; i += blockDim.x) {
        acc += static_cast<double>(row_losses[i]);
        cnt += row_valid[i];
    }
    acc = warp_reduce_sum_f64(acc);
    cnt = warp_reduce_sum_i32(cnt);
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    if (lane == 0) { s_loss[warp] = acc; s_cnt[warp] = cnt; }
    __syncthreads();
    if (warp == 0) {
        double l = (lane < (blockDim.x >> 5)) ? s_loss[lane] : 0.0;
        int32_t c = (lane < (blockDim.x >> 5)) ? s_cnt[lane] : 0;
        l = warp_reduce_sum_f64(l);
        c = warp_reduce_sum_i32(c);
        if (lane == 0) out_scalar[0] = (c > 0) ? static_cast<float>(l / static_cast<double>(c)) : 0.0f;
    }
}

template<bool WRITE_LOSS, bool WRITE_GRAD>
__global__ void bf16_ce_rows_kernel(
    uint64_t num_rows,
    uint64_t vocab,
    int64_t ignore_index,
    int has_ignore,
    float label_smoothing,
    float upstream_scalar,
    const __nv_bfloat16 *__restrict__ logits,
    const int64_t *__restrict__ targets,
    const int32_t *__restrict__ active_ptr,
    float *__restrict__ row_losses,
    int32_t *__restrict__ row_valid,
    __nv_bfloat16 *__restrict__ grad_logits,
    int accumulate)
{
    uint64_t r = blockIdx.x;
    if (r >= num_rows) return;
    int64_t tok = targets[r];
    bool ignored = (has_ignore && tok == ignore_index) || tok < 0 || static_cast<uint64_t>(tok) >= vocab;
    int32_t active = WRITE_GRAD ? active_ptr[0] : 1;
    if (ignored || (WRITE_GRAD && active <= 0)) {
        if constexpr (WRITE_LOSS) {
            if (threadIdx.x == 0) { row_losses[r] = 0.0f; row_valid[r] = 0; }
        }
        if constexpr (WRITE_GRAD) {
            if (!accumulate) {
                __nv_bfloat16 *dst = grad_logits + r * vocab;
                for (uint64_t j = threadIdx.x; j < vocab; j += blockDim.x) {
                    dst[j] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        return;
    }

    const __nv_bfloat16 *row = logits + r * vocab;
    bool vec8 = ((vocab & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0ULL) &&
                (!WRITE_GRAD || ((reinterpret_cast<uintptr_t>(grad_logits + r * vocab) & 15ULL) == 0ULL));

    // Online 1-pass (max, sum_exp) in FP32!
    float local_m = -INFINITY;
    float local_d = 0.0f;
    double local_sum_x = 0.0;
    const bool smooth_loss = WRITE_LOSS && label_smoothing > 0.0f;
    if (vec8) {
        const uint4 *row8 = reinterpret_cast<const uint4 *>(row);
        uint64_t v8 = vocab >> 3;
        for (uint64_t j = threadIdx.x; j < v8; j += blockDim.x) {
            float vals[8];
            unpack_bf16x8(row8[j], vals);
            float tile_m = vals[0];
            #pragma unroll
            for (int k = 1; k < 8; ++k) tile_m = fmaxf(tile_m, vals[k]);
            float new_m = fmaxf(local_m, tile_m);
            local_d = (local_m == -INFINITY) ? 0.0f : local_d * expf(local_m - new_m);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_d += expf(vals[k] - new_m);
                if (smooth_loss) local_sum_x += vals[k];
            }
            local_m = new_m;
        }
    } else {
        for (uint64_t j = threadIdx.x; j < vocab; j += blockDim.x) {
            float v = __bfloat162float(row[j]);
            float new_m = fmaxf(local_m, v);
            local_d = (local_m == -INFINITY) ? 1.0f : (local_d * expf(local_m - new_m) + expf(v - new_m));
            local_m = new_m;
            if (smooth_loss) local_sum_x += v;
        }
    }

    float m = block_reduce_max_f32(local_m);
    float d_scaled = (local_m == -INFINITY) ? 0.0f : local_d * expf(local_m - m);
    float sum_exp = block_reduce_sum_f32(d_scaled);
    double sum_x = smooth_loss ? block_reduce_sum_f64(local_sum_x) : 0.0;

    if constexpr (WRITE_LOSS) {
        if (threadIdx.x == 0) {
            float log_se = logf(sum_exp);
            const float target = __bfloat162float(row[static_cast<uint64_t>(tok)]);
            float loss = log_se + (m - target);
            if (smooth_loss) {
                const double target_gap = static_cast<double>(m) - target;
                const double mean_gap = static_cast<double>(m) - sum_x / static_cast<double>(vocab);
                const double eps = label_smoothing;
                loss = static_cast<float>(log_se + (1.0 - eps) * target_gap + eps * mean_gap);
            }
            row_losses[r] = loss;
            row_valid[r] = 1;
        }
    }

    if constexpr (WRITE_GRAD) {
        float inv_z = 1.0f / sum_exp;
        float scale = upstream_scalar / static_cast<float>(active);
        float smooth_off = label_smoothing / static_cast<float>(vocab);
        float target_w = 1.0f - label_smoothing;
        uint64_t t_col = static_cast<uint64_t>(tok);
        __nv_bfloat16 *dst = grad_logits + r * vocab;

        if (vec8) {
            const uint4 *row8 = reinterpret_cast<const uint4 *>(row);
            uint4 *dst8 = reinterpret_cast<uint4 *>(dst);
            uint64_t v8 = vocab >> 3;
            for (uint64_t j = threadIdx.x; j < v8; j += blockDim.x) {
                float vals[8], g[8];
                unpack_bf16x8(row8[j], vals);
                uint64_t base = j << 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float prob = expf(vals[k] - m) * inv_z;
                    g[k] = (prob - smooth_off - ((base + k) == t_col ? target_w : 0.0f)) * scale;
                }
                if (accumulate) {
                    float prev[8];
                    unpack_bf16x8(dst8[j], prev);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) g[k] += prev[k];
                }
                dst8[j] = pack_bf16x8(g);
            }
        } else {
            for (uint64_t j = threadIdx.x; j < vocab; j += blockDim.x) {
                float prob = expf(__bfloat162float(row[j]) - m) * inv_z;
                float g = (prob - smooth_off - (j == t_col ? target_w : 0.0f)) * scale;
                if (accumulate) g += __bfloat162float(dst[j]);
                dst[j] = __float2bfloat16_rn(g);
            }
        }
    }
}

// --- BF16 Philox4x32-10 Dropout ---

__global__ void bf16_dropout_kernel(
    uint64_t n, float p, float inv_keep, uint2 key,
    uint32_t step_lo, uint32_t step_hi,
    const __nv_bfloat16 *__restrict__ inp,
    __nv_bfloat16 *__restrict__ out,
    int accumulate)
{
    uint64_t n_blocks = (n + 3ULL) >> 2;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < n_blocks; blk += stride) {
        uint64_t base = blk << 2;
        if (p == 0.0f) {
            for (uint64_t k = 0; k < 4 && base + k < n; ++k) {
                float v = __bfloat162float(inp[base + k]);
                if (accumulate) v += __bfloat162float(out[base + k]);
                out[base + k] = __float2bfloat16_rn(v);
            }
            continue;
        }
        uint4 ctr = make_uint4(static_cast<uint32_t>(blk), static_cast<uint32_t>(blk >> 32), step_lo, step_hi);
        uint4 r = philox4x32_10_dev(ctr, key);
        uint32_t words[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (base + k < n) {
                float v = (u32_to_unit_f32_dev(words[k]) >= p)
                    ? (__bfloat162float(inp[base + k]) * inv_keep)
                    : 0.0f;
                if (accumulate) v += __bfloat162float(out[base + k]);
                out[base + k] = __float2bfloat16_rn(v);
            }
        }
    }
}

// --- Fused FP32 Master-Weight + BF16 Mirror AdamW ---

__global__ void bf16_master_adamw_param_kernel(
    uint64_t n,
    float *__restrict__ param_f32,
    __nv_bfloat16 *__restrict__ param_bf16,
    const float *__restrict__ grad_f32,
    float *__restrict__ m_f32,
    float *__restrict__ v_f32,
    const AdamwDeviceCtrl *__restrict__ ctrl,
    const uint32_t *__restrict__ found_inf_opt,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int use_grad_scale)
{
    if (found_inf_opt && *found_inf_opt != 0u) return;

    __shared__ float scalars[4];
    if (threadIdx.x == 0) {
        const float lr = ctrl->lr;
        const double t = static_cast<double>(ctrl->step);
        const double bc1 = 1.0 - pow(static_cast<double>(beta1), t);
        const double bc2 = 1.0 - pow(static_cast<double>(beta2), t);
        scalars[0] = use_grad_scale ? ctrl->grad_scale : 1.0f;
        scalars[1] = static_cast<float>(1.0 - static_cast<double>(lr) * static_cast<double>(weight_decay));
        scalars[2] = static_cast<float>(static_cast<double>(lr) / bc1);
        scalars[3] = static_cast<float>(1.0 / sqrt(bc2));
    }
    __syncthreads();

    const float scale = scalars[0];
    const float decay = scalars[1];
    const float step_size = scalars[2];
    const float inv_sqrt_bc2 = scalars[3];
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    bool vec4 = ((reinterpret_cast<uintptr_t>(param_f32) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(param_bf16) & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(grad_f32) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(m_f32) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(v_f32) & 15ULL) == 0ULL);
    if (vec4) {
        uint64_t n4 = n >> 2;
        float4 *pf4 = reinterpret_cast<float4 *>(param_f32);
        uint2 *pb2 = reinterpret_cast<uint2 *>(param_bf16);
        const float4 *g4 = reinterpret_cast<const float4 *>(grad_f32);
        float4 *m4 = reinterpret_cast<float4 *>(m_f32);
        float4 *v4 = reinterpret_cast<float4 *>(v_f32);
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n4; i += stride) {
            float4 p = pf4[i];
            float4 gv = g4[i];
            float4 mv = m4[i];
            float4 vv = v4[i];
            auto upd = [&](float &pi, float gi, float &mi, float &vi) {
                float g = gi * scale;
                mi = beta1 * mi + one_minus_b1 * g;
                vi = beta2 * vi + one_minus_b2 * (g * g);
                float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
                pi = pi * decay - step_size * (mi / denom);
            };
            upd(p.x, gv.x, mv.x, vv.x);
            upd(p.y, gv.y, mv.y, vv.y);
            upd(p.z, gv.z, mv.z, vv.z);
            upd(p.w, gv.w, mv.w, vv.w);
            pf4[i] = p;
            m4[i] = mv;
            v4[i] = vv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162 lo = __floats2bfloat162_rn(p.x, p.y);
            __nv_bfloat162 hi = __floats2bfloat162_rn(p.z, p.w);
            pb2[i] = make_uint2(
                *reinterpret_cast<const uint32_t *>(&lo),
                *reinterpret_cast<const uint32_t *>(&hi));
#else
            __nv_bfloat16 arr[4] = {
                __float2bfloat16_rn(p.x), __float2bfloat16_rn(p.y),
                __float2bfloat16_rn(p.z), __float2bfloat16_rn(p.w)};
            pb2[i] = *reinterpret_cast<const uint2 *>(arr);
#endif
        }
        uint64_t tail = n4 << 2;
        for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += stride) {
            float g = grad_f32[i] * scale;
            float mi = beta1 * m_f32[i] + one_minus_b1 * g;
            float vi = beta2 * v_f32[i] + one_minus_b2 * (g * g);
            float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
            float pi = param_f32[i] * decay - step_size * (mi / denom);
            m_f32[i] = mi;
            v_f32[i] = vi;
            param_f32[i] = pi;
            param_bf16[i] = __float2bfloat16_rn(pi);
        }
        return;
    }

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float g = grad_f32[i] * scale;
        float mi = beta1 * m_f32[i] + one_minus_b1 * g;
        float vi = beta2 * v_f32[i] + one_minus_b2 * (g * g);
        float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
        float pi = param_f32[i] * decay - step_size * (mi / denom);
        m_f32[i] = mi;
        v_f32[i] = vi;
        param_f32[i] = pi;
        param_bf16[i] = __float2bfloat16_rn(pi);
    }
}

// --- Device-side zero-host-sync GradScaler ---

struct GradScalerDev {
    float scale;
    float inv_scale;
    float growth_factor;
    float backoff_factor;
    int32_t growth_interval;
    int32_t growth_tracker;
    uint32_t found_inf;
    uint32_t _pad;
    uint64_t overflow_count;
};

__global__ void grad_scaler_reset_kernel(GradScalerDev *s) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s->found_inf = 0u;
        s->inv_scale = 1.0f / s->scale;
    }
}

__global__ void grad_scaler_prepare_step_kernel(GradScalerDev *s, float *seed_f32_out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s->found_inf = 0u;
        float sc = s->scale;
        s->inv_scale = 1.0f / sc;
        if (seed_f32_out) *seed_f32_out = sc;
    }
}

__global__ void grad_scaler_set_state_kernel(
    GradScalerDev *s, float scale, float inv_scale, int32_t growth_tracker, uint64_t overflow_count)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s->scale = scale;
        s->inv_scale = inv_scale;
        s->growth_tracker = growth_tracker;
        s->found_inf = 0u;
        s->overflow_count = overflow_count;
    }
}

__global__ void grad_scaler_unscale_check_kernel(GradScalerDev *s, uint64_t n, float *grad) {
    float inv_scale = 1.0f / s->scale;
    uint32_t bad = 0u;
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float g = grad[i] * inv_scale;
        grad[i] = g;
        if (!isfinite(g)) bad = 1u;
    }
    if (__any_sync(0xffffffffu, bad != 0u)) {
        if ((threadIdx.x & 31u) == 0u) atomicOr(&s->found_inf, 1u);
    }
}

__global__ void grad_scaler_update_kernel(GradScalerDev *s) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (s->found_inf != 0u) {
            s->scale = fmaxf(s->scale * s->backoff_factor, 1e-12f);
            s->inv_scale = 1.0f / s->scale;
            s->growth_tracker = 0;
            s->overflow_count += 1ULL;
        } else {
            s->growth_tracker += 1;
            if (s->growth_tracker >= s->growth_interval) {
                s->scale = fminf(s->scale * s->growth_factor, 3.402823466e38f);
                s->inv_scale = 1.0f / s->scale;
                s->growth_tracker = 0;
            }
        }
    }
}

// --- Templated Launchers for RmsNorm, LayerNorm, Softmax ---

template <typename T, bool FUSED_RESIDUAL>
int launch_rmsnorm_fwd_impl(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *a, const uint16_t *b, const uint16_t *weight_opt,
    uint16_t *residual_out, uint16_t *y, float *inv_rms_opt)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!a || !y || (FUSED_RESIDUAL && (!b || !residual_out))) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    bool vec8 = ((cols & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                (!FUSED_RESIDUAL || (((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
                                     ((reinterpret_cast<uintptr_t>(residual_out) & 15ULL) == 0ULL))) &&
                (!weight_opt || ((reinterpret_cast<uintptr_t>(weight_opt) & 15ULL) == 0ULL));
    if (vec8 && cols <= 1024ULL) {
        const unsigned grid = static_cast<unsigned>((rows + 3ULL) >> 2);
        const T *ap = reinterpret_cast<const T *>(a);
        const T *bp = reinterpret_cast<const T *>(b);
        const T *wp = reinterpret_cast<const T *>(weight_opt);
        T *rp = reinterpret_cast<T *>(residual_out);
        T *yp = reinterpret_cast<T *>(y);
        if (cols <= 256ULL) {
            rmsnorm_fwd_warp_vec8_kernel<T, FUSED_RESIDUAL, 1><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, ap, bp, wp, rp, yp, inv_rms_opt);
        } else if (cols <= 512ULL) {
            rmsnorm_fwd_warp_vec8_kernel<T, FUSED_RESIDUAL, 2><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, ap, bp, wp, rp, yp, inv_rms_opt);
        } else if (cols <= 768ULL) {
            rmsnorm_fwd_warp_vec8_kernel<T, FUSED_RESIDUAL, 3><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, ap, bp, wp, rp, yp, inv_rms_opt);
        } else {
            rmsnorm_fwd_warp_vec8_kernel<T, FUSED_RESIDUAL, 4><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, ap, bp, wp, rp, yp, inv_rms_opt);
        }
    } else if (vec8) {
        rmsnorm_fwd_vec8_kernel<T, FUSED_RESIDUAL><<<static_cast<unsigned>(rows), 256u, 0, ctx->stream>>>(
            rows, cols, eps,
            reinterpret_cast<const T *>(a),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(weight_opt),
            reinterpret_cast<T *>(residual_out),
            reinterpret_cast<T *>(y), inv_rms_opt);
    } else {
        rmsnorm_fwd_scalar_kernel<T, FUSED_RESIDUAL><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
            rows, cols, eps,
            reinterpret_cast<const T *>(a),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(weight_opt),
            reinterpret_cast<T *>(residual_out),
            reinterpret_cast<T *>(y), inv_rms_opt);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, uint16_t *y, float *inv_rms_opt)
{
    return launch_rmsnorm_fwd_impl<T, false>(
        ctx, rows, cols, eps, x, nullptr, weight_opt, nullptr, y, inv_rms_opt);
}

template <typename T>
int launch_residual_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *a, const uint16_t *b, const uint16_t *weight_opt,
    uint16_t *residual_out, uint16_t *y, float *inv_rms_opt)
{
    return launch_rmsnorm_fwd_impl<T, true>(
        ctx, rows, cols, eps, a, b, weight_opt, residual_out, y, inv_rms_opt);
}

template <typename T>
int launch_rmsnorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, const float *inv_rms_opt,
    const uint16_t *dy, uint16_t *dx, float *dweight_opt,
    float *dweight_partials_scratch, int accumulate_dx, int accumulate_dw)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!x || !dy || !dx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    bool vec8 = ((cols & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(dx) & 15ULL) == 0ULL) &&
                (!weight_opt || ((reinterpret_cast<uintptr_t>(weight_opt) & 15ULL) == 0ULL));
    if (vec8 && cols <= 1024ULL) {
        const unsigned grid = static_cast<unsigned>((rows + 3ULL) >> 2);
        const T *xp = reinterpret_cast<const T *>(x);
        const T *wp = reinterpret_cast<const T *>(weight_opt);
        const T *dyp = reinterpret_cast<const T *>(dy);
        T *dxp = reinterpret_cast<T *>(dx);
        if (cols <= 256ULL) {
            rmsnorm_bwd_dx_warp_vec8_kernel<T, 1><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, xp, wp, inv_rms_opt, dyp, dxp, accumulate_dx);
        } else if (cols <= 512ULL) {
            rmsnorm_bwd_dx_warp_vec8_kernel<T, 2><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, xp, wp, inv_rms_opt, dyp, dxp, accumulate_dx);
        } else if (cols <= 768ULL) {
            rmsnorm_bwd_dx_warp_vec8_kernel<T, 3><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, xp, wp, inv_rms_opt, dyp, dxp, accumulate_dx);
        } else {
            rmsnorm_bwd_dx_warp_vec8_kernel<T, 4><<<grid, 128, 0, ctx->stream>>>(
                rows, cols, eps, xp, wp, inv_rms_opt, dyp, dxp, accumulate_dx);
        }
    } else if (vec8) {
        rmsnorm_bwd_dx_vec8_kernel<T><<<static_cast<unsigned>(rows), 256u, 0, ctx->stream>>>(
            rows, cols, eps,
            reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(weight_opt),
            inv_rms_opt,
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx),
            accumulate_dx);
    } else {
        rmsnorm_bwd_dx_scalar_kernel<T><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
            rows, cols, eps,
            reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(weight_opt),
            inv_rms_opt,
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx),
            accumulate_dx);
    }
    code = rt(cudaGetLastError());
    if (code) return code;

    if (dweight_opt) {
        if (!inv_rms_opt || !dweight_partials_scratch) return rt(cudaErrorInvalidValue);
        unsigned chunks = static_cast<unsigned>(umin64(rows, 64ULL));
        dim3 grid_p(static_cast<unsigned>((cols + 127ULL) / 128ULL), chunks);
        rmsnorm_bwd_dw_partial_kernel<T><<<grid_p, 128, 0, ctx->stream>>>(
            rows, cols,
            reinterpret_cast<const T *>(x), inv_rms_opt,
            reinterpret_cast<const T *>(dy),
            dweight_partials_scratch);
        code = rt(cudaGetLastError());
        if (code) return code;
        unsigned grid_f = static_cast<unsigned>((cols + 127ULL) / 128ULL);
        rmsnorm_bwd_dw_finalize_kernel<<<grid_f, 128, 0, ctx->stream>>>(
            chunks, cols, dweight_partials_scratch, dweight_opt, accumulate_dw);
        code = rt(cudaGetLastError());
    }
    return code;
}

template <typename T>
int launch_layernorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps, const uint16_t *x, uint16_t *y)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!x || !y) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    layernorm_fwd_kernel<T><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
        rows, cols, eps, reinterpret_cast<const T *>(x), reinterpret_cast<T *>(y));
    return rt(cudaGetLastError());
}

template <typename T>
int launch_layernorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!x || !dy || !dx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    layernorm_bwd_kernel<T><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
        rows, cols, eps, reinterpret_cast<const T *>(x),
        reinterpret_cast<const T *>(dy), reinterpret_cast<T *>(dx), accumulate);
    return rt(cudaGetLastError());
}

template <typename T>
int launch_softmax_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, const uint16_t *x, uint16_t *y)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!x || !y) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    softmax_fwd_kernel<T><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
        rows, cols, reinterpret_cast<const T *>(x), reinterpret_cast<T *>(y));
    return rt(cudaGetLastError());
}

template <typename T>
int launch_softmax_bwd(
    Context *ctx, uint64_t rows, uint64_t cols,
    const uint16_t *y, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    if (!ctx || cols == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!y || !dy || !dx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    softmax_bwd_kernel<T><<<static_cast<unsigned>(rows), 256, 0, ctx->stream>>>(
        rows, cols, reinterpret_cast<const T *>(y),
        reinterpret_cast<const T *>(dy), reinterpret_cast<T *>(dx), accumulate);
    return rt(cudaGetLastError());
}

} // namespace

// --- Extern C Implementations ---

extern "C" int fa_cuda_bf16_gemm(
    Context *ctx, int trans_a, int trans_b, int m, int n, int k,
    const uint16_t *a, int lda, const uint16_t *b, int ldb,
    void *c, int ldc, int c_is_f32, float alpha, float beta)
{
    if (!ctx || m < 0 || n < 0 || k < 0) return rt(cudaErrorInvalidValue);
    if (m == 0 || n == 0) return 0;
    if (!a || !b || !c) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cudaDataType_t c_type = c_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    return blas_status(cublasGemmEx(
        ctx->blas_tc, op_b, op_a, n, m, k,
        &alpha, b, CUDA_R_16BF, ldb,
        a, CUDA_R_16BF, lda,
        &beta, c, c_type, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

extern "C" int fa_cuda_bf16_bmm_strided(
    Context *ctx, int trans_a, int trans_b, int batch, int m, int n, int k,
    const uint16_t *a, int lda, int64_t stride_a,
    const uint16_t *b, int ldb, int64_t stride_b,
    void *c, int ldc, int64_t stride_c,
    int c_is_f32, float alpha, float beta)
{
    if (!ctx || batch < 0 || m < 0 || n < 0 || k < 0) return rt(cudaErrorInvalidValue);
    if (batch == 0 || m == 0 || n == 0) return 0;
    if (!a || !b || !c) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cudaDataType_t c_type = c_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    return blas_status(cublasGemmStridedBatchedEx(
        ctx->blas_tc, op_b, op_a, n, m, k,
        &alpha, b, CUDA_R_16BF, ldb, static_cast<long long>(stride_b),
        a, CUDA_R_16BF, lda, static_cast<long long>(stride_a),
        &beta, c, c_type, ldc, static_cast<long long>(stride_c),
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

extern "C" int fa_cuda_tf32_gemm(
    Context *ctx, int trans_a, int trans_b, int m, int n, int k,
    const float *a, int lda, const float *b, int ldb,
    float *c, int ldc, float alpha, float beta)
{
    if (!ctx || m < 0 || n < 0 || k < 0) return rt(cudaErrorInvalidValue);
    if (m == 0 || n == 0) return 0;
    if (!a || !b || !c) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    return blas_status(cublasGemmEx(
        ctx->blas_tc, op_b, op_a, n, m, k,
        &alpha, b, CUDA_R_32F, ldb,
        a, CUDA_R_32F, lda,
        &beta, c, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

extern "C" int fa_cuda_bf16_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, uint16_t *y, float *inv_rms_opt)
{
    return launch_rmsnorm_fwd<__nv_bfloat16>(ctx, rows, cols, eps, x, weight_opt, y, inv_rms_opt);
}

extern "C" int fa_cuda_f16_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, uint16_t *y, float *inv_rms_opt)
{
    return launch_rmsnorm_fwd<__half>(ctx, rows, cols, eps, x, weight_opt, y, inv_rms_opt);
}

extern "C" int fa_cuda_bf16_residual_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *a, const uint16_t *b, const uint16_t *weight_opt,
    uint16_t *residual_out, uint16_t *y, float *inv_rms_opt)
{
    return launch_residual_rmsnorm_fwd<__nv_bfloat16>(
        ctx, rows, cols, eps, a, b, weight_opt, residual_out, y, inv_rms_opt);
}

extern "C" int fa_cuda_f16_residual_rmsnorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *a, const uint16_t *b, const uint16_t *weight_opt,
    uint16_t *residual_out, uint16_t *y, float *inv_rms_opt)
{
    return launch_residual_rmsnorm_fwd<__half>(
        ctx, rows, cols, eps, a, b, weight_opt, residual_out, y, inv_rms_opt);
}

extern "C" int fa_cuda_bf16_rmsnorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, const float *inv_rms_opt,
    const uint16_t *dy, uint16_t *dx, float *dweight_opt,
    float *dweight_partials_scratch, int accumulate_dx, int accumulate_dw)
{
    return launch_rmsnorm_bwd<__nv_bfloat16>(
        ctx, rows, cols, eps, x, weight_opt, inv_rms_opt, dy, dx,
        dweight_opt, dweight_partials_scratch, accumulate_dx, accumulate_dw);
}

extern "C" int fa_cuda_f16_rmsnorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *weight_opt, const float *inv_rms_opt,
    const uint16_t *dy, uint16_t *dx, float *dweight_opt,
    float *dweight_partials_scratch, int accumulate_dx, int accumulate_dw)
{
    return launch_rmsnorm_bwd<__half>(
        ctx, rows, cols, eps, x, weight_opt, inv_rms_opt, dy, dx,
        dweight_opt, dweight_partials_scratch, accumulate_dx, accumulate_dw);
}

extern "C" int fa_cuda_bf16_layernorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps, const uint16_t *x, uint16_t *y)
{
    return launch_layernorm_fwd<__nv_bfloat16>(ctx, rows, cols, eps, x, y);
}

extern "C" int fa_cuda_f16_layernorm_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps, const uint16_t *x, uint16_t *y)
{
    return launch_layernorm_fwd<__half>(ctx, rows, cols, eps, x, y);
}

extern "C" int fa_cuda_bf16_layernorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_layernorm_bwd<__nv_bfloat16>(ctx, rows, cols, eps, x, dy, dx, accumulate);
}

extern "C" int fa_cuda_f16_layernorm_bwd(
    Context *ctx, uint64_t rows, uint64_t cols, float eps,
    const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_layernorm_bwd<__half>(ctx, rows, cols, eps, x, dy, dx, accumulate);
}

extern "C" int fa_cuda_bf16_softmax_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, const uint16_t *x, uint16_t *y)
{
    return launch_softmax_fwd<__nv_bfloat16>(ctx, rows, cols, x, y);
}

extern "C" int fa_cuda_f16_softmax_fwd(
    Context *ctx, uint64_t rows, uint64_t cols, const uint16_t *x, uint16_t *y)
{
    return launch_softmax_fwd<__half>(ctx, rows, cols, x, y);
}

extern "C" int fa_cuda_bf16_softmax_bwd(
    Context *ctx, uint64_t rows, uint64_t cols,
    const uint16_t *y, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_softmax_bwd<__nv_bfloat16>(ctx, rows, cols, y, dy, dx, accumulate);
}

extern "C" int fa_cuda_f16_softmax_bwd(
    Context *ctx, uint64_t rows, uint64_t cols,
    const uint16_t *y, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_softmax_bwd<__half>(ctx, rows, cols, y, dy, dx, accumulate);
}

extern "C" int fa_cuda_bf16_swiglu_fwd(
    Context *ctx, uint64_t rows, uint64_t hidden, const uint16_t *gate_up, uint16_t *out)
{
    if (!ctx || hidden == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!gate_up || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    bool vec8 = ((hidden & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(gate_up) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL);
    if (vec8) {
        uint64_t total8 = rows * (hidden >> 3);
        unsigned g = static_cast<unsigned>(umin64((total8 + 255ULL) / 256ULL, 65535ULL));
        bf16_swiglu_fwd_vec8_kernel<<<g, 256, 0, ctx->stream>>>(
            rows, hidden, reinterpret_cast<const __nv_bfloat16 *>(gate_up),
            reinterpret_cast<__nv_bfloat16 *>(out));
    } else {
        uint64_t total = rows * hidden;
        unsigned g = static_cast<unsigned>(umin64((total + 255ULL) / 256ULL, 65535ULL));
        bf16_swiglu_fwd_scalar_kernel<<<g, 256, 0, ctx->stream>>>(
            rows, hidden, reinterpret_cast<const __nv_bfloat16 *>(gate_up),
            reinterpret_cast<__nv_bfloat16 *>(out));
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_swiglu_bwd(
    Context *ctx, uint64_t rows, uint64_t hidden,
    const uint16_t *gate_up, const uint16_t *dout, uint16_t *dgate_up)
{
    if (!ctx || hidden == 0) return rt(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!gate_up || !dout || !dgate_up) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    bool vec8 = ((hidden & 7ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(gate_up) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(dout) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(dgate_up) & 15ULL) == 0ULL);
    if (vec8) {
        uint64_t total8 = rows * (hidden >> 3);
        unsigned g = static_cast<unsigned>(umin64((total8 + 255ULL) / 256ULL, 65535ULL));
        bf16_swiglu_bwd_vec8_kernel<<<g, 256, 0, ctx->stream>>>(
            rows, hidden, reinterpret_cast<const __nv_bfloat16 *>(gate_up),
            reinterpret_cast<const __nv_bfloat16 *>(dout),
            reinterpret_cast<__nv_bfloat16 *>(dgate_up));
    } else {
        uint64_t total = rows * hidden;
        unsigned g = static_cast<unsigned>(umin64((total + 255ULL) / 256ULL, 65535ULL));
        bf16_swiglu_bwd_scalar_kernel<<<g, 256, 0, ctx->stream>>>(
            rows, hidden, reinterpret_cast<const __nv_bfloat16 *>(gate_up),
            reinterpret_cast<const __nv_bfloat16 *>(dout),
            reinterpret_cast<__nv_bfloat16 *>(dgate_up));
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_add(
    Context *ctx, uint64_t n, const uint16_t *a, const uint16_t *b, uint16_t *out)
{
    if (!ctx) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!a || !b || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t work = (n + 7ULL) >> 3;
    unsigned g = static_cast<unsigned>(umin64((work + 255ULL) / 256ULL, 65535ULL));
    bf16_add_kernel<<<g, 256, 0, ctx->stream>>>(
        n, reinterpret_cast<const __nv_bfloat16 *>(a),
        reinterpret_cast<const __nv_bfloat16 *>(b),
        reinterpret_cast<__nv_bfloat16 *>(out));
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_rope_run(
    Context *ctx,
    uint64_t batch, uint64_t heads, uint64_t seq_len, uint64_t head_dim, uint64_t rotary_dim,
    int64_t in_sb, int64_t in_sh, int64_t in_st,
    int64_t out_sb, int64_t out_sh, int64_t out_st,
    const float *cos_dev, const float *sin_dev,
    const uint16_t *inp, uint16_t *out, int inverse, int accumulate)
{
    if (!ctx || head_dim == 0 || rotary_dim == 0 || (rotary_dim & 1ULL) || rotary_dim > head_dim) {
        return rt(cudaErrorInvalidValue);
    }
    uint64_t rows = batch * heads * seq_len;
    if (rows == 0) return 0;
    if (!cos_dev || !sin_dev || !inp || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t work = (rotary_dim >> 1) + (head_dim - rotary_dim);
    uint64_t total = rows * work;
    unsigned g = static_cast<unsigned>(umin64((total + 255ULL) / 256ULL, 65535ULL));
    bf16_rope_kernel<<<g, 256, 0, ctx->stream>>>(
        batch, heads, seq_len, head_dim, rotary_dim,
        in_sb, in_sh, in_st, out_sb, out_sh, out_st,
        cos_dev, sin_dev,
        reinterpret_cast<const __nv_bfloat16 *>(inp),
        reinterpret_cast<__nv_bfloat16 *>(out),
        inverse, accumulate);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_embedding_fwd(
    Context *ctx, uint64_t vocab_size, uint64_t embed_dim, uint64_t num_indices,
    const uint16_t *table_bf16, const int64_t *indices, uint16_t *out_bf16)
{
    if (!ctx || vocab_size == 0 || embed_dim == 0) return rt(cudaErrorInvalidValue);
    if (num_indices == 0) return 0;
    if (!table_bf16 || !indices || !out_bf16) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t work = ((embed_dim & 7ULL) == 0ULL) ? (num_indices * (embed_dim >> 3)) : (num_indices * embed_dim);
    unsigned g = static_cast<unsigned>(umin64((work + 255ULL) / 256ULL, 65535ULL));
    bf16_embedding_fwd_kernel<<<g, 256, 0, ctx->stream>>>(
        vocab_size, embed_dim, num_indices,
        reinterpret_cast<const __nv_bfloat16 *>(table_bf16),
        indices, reinterpret_cast<__nv_bfloat16 *>(out_bf16));
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_embedding_bwd_f32(
    Context *ctx, uint64_t vocab_size, uint64_t embed_dim, uint64_t num_indices,
    int64_t padding_idx, int has_padding_idx,
    const int64_t *indices, const uint16_t *upstream_bf16, float *grad_table_f32, int accumulate)
{
    if (!ctx || vocab_size == 0 || embed_dim == 0 || !grad_table_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (num_indices == 0) {
        if (!accumulate) {
            return rt(cudaMemsetAsync(
                grad_table_f32, 0, static_cast<size_t>(vocab_size * embed_dim) * sizeof(float), ctx->stream));
        }
        return 0;
    }
    if (!indices || !upstream_bf16) return rt(cudaErrorInvalidValue);
    if (vocab_size <= 32768ULL && vocab_size * num_indices <= 134217728ULL) {
        unsigned g = static_cast<unsigned>((vocab_size + BF16_EMB_ROWS - 1) / BF16_EMB_ROWS);
        bf16_embedding_bwd_f32_det_kernel<<<g, 256, 0, ctx->stream>>>(
            vocab_size, embed_dim, num_indices, padding_idx, has_padding_idx,
            indices, reinterpret_cast<const __nv_bfloat16 *>(upstream_bf16),
            grad_table_f32, accumulate);
        return rt(cudaGetLastError());
    }
    if (!accumulate) {
        code = rt(cudaMemsetAsync(
            grad_table_f32, 0, static_cast<size_t>(vocab_size * embed_dim) * sizeof(float), ctx->stream));
        if (code) return code;
    }
    uint64_t total = num_indices * embed_dim;
    unsigned g = static_cast<unsigned>(umin64((total + 255ULL) / 256ULL, 65535ULL));
    bf16_embedding_bwd_f32_atomic_kernel<<<g, 256, 0, ctx->stream>>>(
        vocab_size, embed_dim, num_indices, padding_idx, has_padding_idx,
        indices, reinterpret_cast<const __nv_bfloat16 *>(upstream_bf16), grad_table_f32);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_cross_entropy_fwd(
    Context *ctx, uint64_t num_rows, uint64_t vocab_size,
    int64_t ignore_index, int has_ignore_index, float label_smoothing,
    const uint16_t *logits_bf16, const int64_t *targets,
    float *row_losses_scratch, int32_t *row_valid_scratch, float *out_scalar_f32)
{
    if (!ctx || vocab_size == 0 || !out_scalar_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (num_rows == 0) return rt(cudaMemsetAsync(out_scalar_f32, 0, sizeof(float), ctx->stream));
    if (!logits_bf16 || !targets || !row_losses_scratch || !row_valid_scratch) return rt(cudaErrorInvalidValue);
    bf16_ce_rows_kernel<true, false><<<static_cast<unsigned>(num_rows), 256, 0, ctx->stream>>>(
        num_rows, vocab_size, ignore_index, has_ignore_index, label_smoothing, 1.0f,
        reinterpret_cast<const __nv_bfloat16 *>(logits_bf16), targets, nullptr,
        row_losses_scratch, row_valid_scratch, nullptr, 0);
    code = rt(cudaGetLastError());
    if (code) return code;
    bf16_ce_reduce_loss_kernel<<<1, 256, 0, ctx->stream>>>(
        num_rows, row_losses_scratch, row_valid_scratch, out_scalar_f32);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_cross_entropy_bwd(
    Context *ctx, uint64_t num_rows, uint64_t vocab_size,
    int64_t ignore_index, int has_ignore_index, float label_smoothing, float upstream_scalar,
    const uint16_t *logits_bf16, const int64_t *targets,
    int32_t *active_count_scratch, uint16_t *grad_logits_bf16, int accumulate)
{
    if (!ctx || vocab_size == 0) return rt(cudaErrorInvalidValue);
    if (num_rows == 0) return 0;
    if (!logits_bf16 || !targets || !active_count_scratch || !grad_logits_bf16) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    bf16_ce_count_valid_kernel<<<1, 256, 0, ctx->stream>>>(
        num_rows, vocab_size, ignore_index, has_ignore_index, targets, active_count_scratch);
    code = rt(cudaGetLastError());
    if (code) return code;
    bf16_ce_rows_kernel<false, true><<<static_cast<unsigned>(num_rows), 256, 0, ctx->stream>>>(
        num_rows, vocab_size, ignore_index, has_ignore_index, label_smoothing, upstream_scalar,
        reinterpret_cast<const __nv_bfloat16 *>(logits_bf16), targets, active_count_scratch,
        nullptr, nullptr, reinterpret_cast<__nv_bfloat16 *>(grad_logits_bf16), accumulate);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_cross_entropy_fwd_bwd(
    Context *ctx, uint64_t num_rows, uint64_t vocab_size,
    int64_t ignore_index, int has_ignore_index, float label_smoothing, float upstream_scalar,
    const uint16_t *logits_bf16, const int64_t *targets,
    int32_t *active_count_scratch, float *row_losses_scratch, int32_t *row_valid_scratch,
    float *out_scalar_f32, uint16_t *grad_logits_bf16)
{
    if (!ctx || vocab_size == 0 || !out_scalar_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (num_rows == 0) return rt(cudaMemsetAsync(out_scalar_f32, 0, sizeof(float), ctx->stream));
    if (!logits_bf16 || !targets || !active_count_scratch || !row_losses_scratch ||
        !row_valid_scratch || !grad_logits_bf16) {
        return rt(cudaErrorInvalidValue);
    }
    bf16_ce_count_valid_kernel<<<1, 256, 0, ctx->stream>>>(
        num_rows, vocab_size, ignore_index, has_ignore_index, targets, active_count_scratch);
    code = rt(cudaGetLastError());
    if (code) return code;
    bf16_ce_rows_kernel<true, true><<<static_cast<unsigned>(num_rows), 256, 0, ctx->stream>>>(
        num_rows, vocab_size, ignore_index, has_ignore_index, label_smoothing, upstream_scalar,
        reinterpret_cast<const __nv_bfloat16 *>(logits_bf16), targets, active_count_scratch,
        row_losses_scratch, row_valid_scratch,
        reinterpret_cast<__nv_bfloat16 *>(grad_logits_bf16), 0);
    code = rt(cudaGetLastError());
    if (code) return code;
    bf16_ce_reduce_loss_kernel<<<1, 256, 0, ctx->stream>>>(
        num_rows, row_losses_scratch, row_valid_scratch, out_scalar_f32);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_dropout_fwd(
    Context *ctx, uint64_t n, float p, uint64_t seed, uint64_t step,
    const uint16_t *input, uint16_t *output)
{
    if (!ctx || !std::isfinite(p) || p < 0.0f || p >= 1.0f) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!input || !output) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t n_blocks = (n + 3ULL) >> 2;
    unsigned g = static_cast<unsigned>(umin64((n_blocks + 255ULL) / 256ULL, 65535ULL));
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    bf16_dropout_kernel<<<g, 256, 0, ctx->stream>>>(
        n, p, 1.0f / (1.0f - p), key,
        static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32),
        reinterpret_cast<const __nv_bfloat16 *>(input),
        reinterpret_cast<__nv_bfloat16 *>(output), 0);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_dropout_bwd(
    Context *ctx, uint64_t n, float p, uint64_t seed, uint64_t step,
    const uint16_t *upstream, uint16_t *output, int accumulate)
{
    if (!ctx || !std::isfinite(p) || p < 0.0f || p >= 1.0f) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!upstream || !output) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t n_blocks = (n + 3ULL) >> 2;
    unsigned g = static_cast<unsigned>(umin64((n_blocks + 255ULL) / 256ULL, 65535ULL));
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    bf16_dropout_kernel<<<g, 256, 0, ctx->stream>>>(
        n, p, 1.0f / (1.0f - p), key,
        static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32),
        reinterpret_cast<const __nv_bfloat16 *>(upstream),
        reinterpret_cast<__nv_bfloat16 *>(output), accumulate);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_bf16_adamw_param(
    Context *ctx, uint64_t n,
    float *param_f32, uint16_t *param_bf16, const float *grad_f32,
    float *m_f32, float *v_f32, void *ctrl, const uint32_t *found_inf_opt,
    float beta1, float beta2, float eps, float weight_decay, int use_grad_scale)
{
    if (!ctx || !ctrl) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!param_f32 || !param_bf16 || !grad_f32 || !m_f32 || !v_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t work = (n + 3ULL) >> 2;
    unsigned g = static_cast<unsigned>(umin64((work + 255ULL) / 256ULL, 65535ULL));
    bf16_master_adamw_param_kernel<<<g, 256, 0, ctx->stream>>>(
        n, param_f32, reinterpret_cast<__nv_bfloat16 *>(param_bf16), grad_f32,
        m_f32, v_f32, static_cast<const AdamwDeviceCtrl *>(ctrl), found_inf_opt,
        beta1, beta2, eps, weight_decay, use_grad_scale);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_grad_scaler_create(
    Context *ctx, float init_scale, float growth_factor, float backoff_factor,
    int growth_interval, void **out_scaler)
{
    if (!ctx || !out_scaler || !std::isfinite(init_scale) || init_scale <= 0.0f ||
        !std::isfinite(growth_factor) || growth_factor <= 1.0f ||
        !std::isfinite(backoff_factor) || backoff_factor <= 0.0f || backoff_factor >= 1.0f ||
        growth_interval <= 0) {
        return rt(cudaErrorInvalidValue);
    }
    *out_scaler = nullptr;
    int code = activate(ctx);
    if (code) return code;
    void *dev = nullptr;
    code = rt(cudaMalloc(&dev, sizeof(GradScalerDev)));
    if (code) return code;
    GradScalerDev init{
        init_scale,
        1.0f / init_scale,
        growth_factor,
        backoff_factor,
        growth_interval,
        0,
        0u,
        0u,
        0ULL
    };
    code = rt(cudaMemcpyAsync(dev, &init, sizeof(GradScalerDev), cudaMemcpyHostToDevice, ctx->stream));
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    if (code) { cudaFree(dev); return code; }
    *out_scaler = dev;
    return 0;
}

extern "C" void fa_cuda_grad_scaler_destroy(Context *ctx, void *scaler) {
    if (!ctx || !scaler) return;
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(scaler);
}

extern "C" int fa_cuda_grad_scaler_reset(Context *ctx, void *scaler) {
    if (!ctx || !scaler) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    grad_scaler_reset_kernel<<<1, 1, 0, ctx->stream>>>(static_cast<GradScalerDev *>(scaler));
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_grad_scaler_prepare_step(Context *ctx, void *scaler, float *seed_f32_out) {
    if (!ctx || !scaler) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    grad_scaler_prepare_step_kernel<<<1, 1, 0, ctx->stream>>>(
        static_cast<GradScalerDev *>(scaler), seed_f32_out);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_grad_scaler_ptrs(
    void *scaler, uint32_t **out_found_inf_ptr, const float **out_inv_scale_ptr)
{
    if (!scaler) return rt(cudaErrorInvalidValue);
    auto *s = static_cast<GradScalerDev *>(scaler);
    if (out_found_inf_ptr) *out_found_inf_ptr = &s->found_inf;
    if (out_inv_scale_ptr) *out_inv_scale_ptr = &s->inv_scale;
    return 0;
}

extern "C" int fa_cuda_grad_scaler_unscale_check(Context *ctx, void *scaler, uint64_t n, float *grad_f32) {
    if (!ctx || !scaler) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!grad_f32) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    unsigned g = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
    grad_scaler_unscale_check_kernel<<<g, 256, 0, ctx->stream>>>(
        static_cast<GradScalerDev *>(scaler), n, grad_f32);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_grad_scaler_update(Context *ctx, void *scaler) {
    if (!ctx || !scaler) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    grad_scaler_update_kernel<<<1, 1, 0, ctx->stream>>>(static_cast<GradScalerDev *>(scaler));
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_grad_scaler_read_state(
    Context *ctx, void *scaler, float *out_scale, uint32_t *out_found_inf)
{
    if (!ctx || !scaler || !out_scale || !out_found_inf) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    GradScalerDev host{};
    code = rt(cudaMemcpyAsync(&host, scaler, sizeof(GradScalerDev), cudaMemcpyDeviceToHost, ctx->stream));
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    if (code) return code;
    *out_scale = host.scale;
    *out_found_inf = host.found_inf;
    return 0;
}

extern "C" int fa_cuda_grad_scaler_read_state_full(
    Context *ctx,
    void *scaler,
    float *out_scale,
    int32_t *out_growth_tracker,
    uint32_t *out_found_inf,
    uint64_t *out_overflow_count)
{
    if (!ctx || !scaler) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    GradScalerDev host{};
    code = rt(cudaMemcpyAsync(&host, scaler, sizeof(GradScalerDev), cudaMemcpyDeviceToHost, ctx->stream));
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    if (code) return code;
    if (out_scale) *out_scale = host.scale;
    if (out_growth_tracker) *out_growth_tracker = host.growth_tracker;
    if (out_found_inf) *out_found_inf = host.found_inf;
    if (out_overflow_count) *out_overflow_count = host.overflow_count;
    return 0;
}

extern "C" int fa_cuda_grad_scaler_set_state(
    Context *ctx,
    void *scaler,
    float scale,
    int32_t growth_tracker,
    uint64_t overflow_count)
{
    if (!ctx || !scaler || !std::isfinite(scale) || scale <= 0.0f || growth_tracker < 0) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    grad_scaler_set_state_kernel<<<1, 1, 0, ctx->stream>>>(
        static_cast<GradScalerDev *>(scaler),
        scale,
        1.0f / scale,
        growth_tracker,
        overflow_count);
    return rt(cudaGetLastError());
}

extern "C" const uint32_t *fa_cuda_grad_scaler_found_inf_ptr(void *scaler) {
    if (!scaler) return nullptr;
    return &static_cast<const GradScalerDev *>(scaler)->found_inf;
}

namespace {

__device__ __forceinline__ float pw_neg_f32(float x) {
    return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
}

__device__ __forceinline__ float pw_abs_f32(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
}

__device__ __forceinline__ float pw_sig_f32(float x) {
    float e = __expf(-fabsf(x));
    float num = (x >= 0.0f) ? 1.0f : e;
    return __fdividef(num, 1.0f + e);
}

template <bool STREAM_LOAD>
__device__ __forceinline__ uint4 pw_load_u4(const uint4 *p) {
    if constexpr (STREAM_LOAD) {
        return __ldcs(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float pw_unary_fwd(int op, float x) {
    switch (op) {
        case 0: return pw_neg_f32(x);
        case 1: return pw_abs_f32(x);
        case 2: return x * x;
        case 3: return 1.0f / x;
        case 4: return sqrtf(x);
        case 5: return expf(x);
        case 6: return logf(x);
        case 7: return (x < 0.0f) ? 0.0f : x;
        case 8: return pw_sig_f32(x);
        case 9: return tanhf(x);
        case 10: return (x == -__int_as_float(0x7f800000)) ? -0.0f : (x * pw_sig_f32(x));
        case 11: {
            float m = (x > 0.0f) ? x : 0.0f;
            return m + log1pf(expf(-pw_abs_f32(x)));
        }
        default: return x;
    }
}

__device__ __forceinline__ float pw_unary_bwd(int op, float x, float d) {
    switch (op) {
        case 0: return pw_neg_f32(d);
        case 1:
            if (isnan(x)) return __uint_as_float(0x7fc00000u);
            if (x > 0.0f) return d;
            if (x < 0.0f) return pw_neg_f32(d);
            return 0.0f;
        case 2: return (2.0f * x) * d;
        case 3: return pw_neg_f32((d / x) / x);
        case 4: {
            float y = sqrtf(x);
            return d / (2.0f * y);
        }
        case 5: return expf(x) * d;
        case 6: return d / x;
        case 7:
            if (isnan(x)) return __uint_as_float(0x7fc00000u);
            return (x > 0.0f) ? d : 0.0f;
        case 8: {
            float y = pw_sig_f32(x);
            return (y * (1.0f - y)) * d;
        }
        case 9: {
            float y = tanhf(x);
            return ((1.0f - y) * (1.0f + y)) * d;
        }
        case 10: {
            if (x == __int_as_float(0x7f800000)) return d;
            if (x == -__int_as_float(0x7f800000)) return -0.0f * d;
            float s = pw_sig_f32(x);
            return (s + x * (s * (1.0f - s))) * d;
        }
        case 11: return pw_sig_f32(x) * d;
        default: return 0.0f;
    }
}

__device__ __forceinline__ float pw_binary_fwd(int op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a / b;
        default: return a;
    }
}

__device__ __forceinline__ float pw_binary_bwd(int op, int operand, float a, float b, float d) {
    if (operand == 0) {
        switch (op) {
            case 0:
            case 1: return d;
            case 2: return d * b;
            case 3: return d / b;
            default: return 0.0f;
        }
    }
    switch (op) {
        case 0: return d;
        case 1: return pw_neg_f32(d);
        case 2: return d * a;
        case 3: return pw_neg_f32((d / b) * (a / b));
        default: return 0.0f;
    }
}

template<typename T, int OP>
__global__ void unary_fwd_vec8_kernel(
    uint64_t n, const T *__restrict__ x, T *__restrict__ y)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    uint4 *yv = reinterpret_cast<uint4 *>(y);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float f[8];
        HalfTraits<T>::unpack8(__ldg(&xv[i8]), f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) f[k] = pw_unary_fwd(OP, f[k]);
        yv[i8] = HalfTraits<T>::pack8(f);
    }
    const uint64_t tail_base = n8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        y[i] = HalfTraits<T>::from_f32(pw_unary_fwd(OP, HalfTraits<T>::to_f32(x[i])));
    }
}

template<typename T>
__global__ void unary_fwd_scalar_kernel(
    int op, uint64_t n, const T *x, T *y)
{
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        y[i] = HalfTraits<T>::from_f32(pw_unary_fwd(op, HalfTraits<T>::to_f32(x[i])));
    }
}

template<typename T, int OP, bool ACC>
__global__ void unary_bwd_vec8_kernel(
    uint64_t n, const T *x, const T *dy, T *dx)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = x ? reinterpret_cast<const uint4 *>(x) : nullptr;
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float xf[8] = {0.0f};
        float dyf[8];
        if constexpr (OP != 0) {
            if (xv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                HalfTraits<T>::unpack8(__ldcs(&xv[i8]), xf);
#else
                HalfTraits<T>::unpack8(xv[i8], xf);
#endif
            }
        }
        HalfTraits<T>::unpack8(dyv[i8], dyf);
        float out[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_unary_bwd(OP, xf[k], dyf[k]);
        if constexpr (ACC) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[i8], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = cur[k] + out[k];
        }
        dxv[i8] = HalfTraits<T>::pack8(out);
    }
    const uint64_t tail_base = n8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float xv_s = (OP != 0 && x) ? HalfTraits<T>::to_f32(x[i]) : 0.0f;
        float g = pw_unary_bwd(OP, xv_s, HalfTraits<T>::to_f32(dy[i]));
        if constexpr (ACC) g = HalfTraits<T>::to_f32(dx[i]) + g;
        dx[i] = HalfTraits<T>::from_f32(g);
    }
}

template<typename T>
__global__ void unary_bwd_scalar_kernel(
    int op, uint64_t n, const T *x, const T *dy,
    T *dx, int accumulate)
{
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float xv_s = x ? HalfTraits<T>::to_f32(x[i]) : 0.0f;
        float g = pw_unary_bwd(op, xv_s, HalfTraits<T>::to_f32(dy[i]));
        if (accumulate) g = HalfTraits<T>::to_f32(dx[i]) + g;
        dx[i] = HalfTraits<T>::from_f32(g);
    }
}

template<typename T>
__global__ void binary_fwd_vec8_kernel(
    int op, uint64_t n, uint64_t b_inner8,
    const T *a, const T *b, T *out)
{
    uint64_t n8 = n >> 3;
    const uint4 *av = reinterpret_cast<const uint4 *>(a);
    const uint4 *bv = reinterpret_cast<const uint4 *>(b);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        uint64_t bi8 = b_inner8 ? (i8 % b_inner8) : i8;
        float af[8], bf[8], rf[8];
        HalfTraits<T>::unpack8(av[i8], af);
        HalfTraits<T>::unpack8(bv[bi8], bf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) rf[k] = pw_binary_fwd(op, af[k], bf[k]);
        ov[i8] = HalfTraits<T>::pack8(rf);
    }
    uint64_t tail_base = n8 << 3;
    uint64_t b_inner = b_inner8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        uint64_t bi = b_inner ? (i % b_inner) : i;
        out[i] = HalfTraits<T>::from_f32(pw_binary_fwd(op, HalfTraits<T>::to_f32(a[i]), HalfTraits<T>::to_f32(b[bi])));
    }
}

template<typename T>
__global__ void binary_fwd_chan_vec8_kernel(
    int op, uint64_t n, uint64_t b_len, uint64_t inner_stride8,
    const T *a, const T *b, T *out)
{
    uint64_t n8 = n >> 3;
    const uint4 *av = reinterpret_cast<const uint4 *>(a);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        uint64_t bi = (i8 / inner_stride8) % b_len;
        float bval = HalfTraits<T>::to_f32(b[bi]);
        float af[8], rf[8];
        HalfTraits<T>::unpack8(av[i8], af);
        #pragma unroll
        for (int k = 0; k < 8; ++k) rf[k] = pw_binary_fwd(op, af[k], bval);
        ov[i8] = HalfTraits<T>::pack8(rf);
    }
}

template<typename T>
__global__ void binary_fwd_scalar_kernel(
    int op, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const T *a, const T *b, T *out)
{
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        uint64_t bi = b_len ? ((i / b_inner_stride) % b_len) : i;
        out[i] = HalfTraits<T>::from_f32(pw_binary_fwd(op, HalfTraits<T>::to_f32(a[i]), HalfTraits<T>::to_f32(b[bi])));
    }
}

template<typename T>
__global__ void binary_bwd_vec8_kernel(
    int op, int operand, uint64_t n, uint64_t b_inner8,
    const T *a, const T *b, const T *dy,
    T *dx, int accumulate)
{
    uint64_t n8 = n >> 3;
    const uint4 *av = a ? reinterpret_cast<const uint4 *>(a) : nullptr;
    const uint4 *bv = b ? reinterpret_cast<const uint4 *>(b) : nullptr;
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float af[8] = {0.0f}, bf[8] = {0.0f}, dyf[8], out[8];
        if (av) HalfTraits<T>::unpack8(av[i8], af);
        if (bv) {
            uint64_t bi8 = b_inner8 ? (i8 % b_inner8) : i8;
            HalfTraits<T>::unpack8(bv[bi8], bf);
        }
        HalfTraits<T>::unpack8(dyv[i8], dyf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_binary_bwd(op, operand, af[k], bf[k], dyf[k]);
        if (accumulate) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[i8], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = cur[k] + out[k];
        }
        dxv[i8] = HalfTraits<T>::pack8(out);
    }
    uint64_t tail_base = n8 << 3;
    uint64_t b_inner = b_inner8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float av_s = a ? HalfTraits<T>::to_f32(a[i]) : 0.0f;
        float bv_s = b ? HalfTraits<T>::to_f32(b[b_inner ? (i % b_inner) : i]) : 0.0f;
        float g = pw_binary_bwd(op, operand, av_s, bv_s, HalfTraits<T>::to_f32(dy[i]));
        if (accumulate) g = HalfTraits<T>::to_f32(dx[i]) + g;
        dx[i] = HalfTraits<T>::from_f32(g);
    }
}

template<typename T>
__global__ void binary_bwd_chan_vec8_kernel(
    int op, uint64_t n, uint64_t b_len, uint64_t inner_stride8,
    const T *b, const T *dy, T *dx, int accumulate)
{
    uint64_t n8 = n >> 3;
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float bval = b ? HalfTraits<T>::to_f32(b[(i8 / inner_stride8) % b_len]) : 0.0f;
        float dyf[8], out[8];
        HalfTraits<T>::unpack8(dyv[i8], dyf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_binary_bwd(op, 0, 0.0f, bval, dyf[k]);
        if (accumulate) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[i8], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = cur[k] + out[k];
        }
        dxv[i8] = HalfTraits<T>::pack8(out);
    }
}

template<typename T>
__global__ void binary_bwd_scalar_kernel(
    int op, int operand, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const T *a, const T *b, const T *dy,
    T *dx, int accumulate)
{
    uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float av_s = a ? HalfTraits<T>::to_f32(a[i]) : 0.0f;
        float bv_s = b ? HalfTraits<T>::to_f32(b[b_len ? ((i / b_inner_stride) % b_len) : i]) : 0.0f;
        float g = pw_binary_bwd(op, operand, av_s, bv_s, HalfTraits<T>::to_f32(dy[i]));
        if (accumulate) g = HalfTraits<T>::to_f32(dx[i]) + g;
        dx[i] = HalfTraits<T>::from_f32(g);
    }
}

// Fast 128-bit NLC ([outer, b_len] with b_len % 8 == 0) column reduction for AddBiasBwd.
// Block is (16, 16) = 16 uint4 columns (128 channels) x 16 row stripes; zero atomics, zero inner div/mod.
template<typename T>
__global__ void add_bias_bwd_nlc_vec8_kernel(
    uint64_t outer, uint64_t b_len,
    const T *__restrict__ dy,
    float *__restrict__ partials,
    T *__restrict__ db,
    int direct_out, int accumulate)
{
    __shared__ float smem[16][128];
    const uint64_t b_len8 = b_len >> 3;
    const uint64_t c8 = static_cast<uint64_t>(blockIdx.x) * 16ULL + threadIdx.x;
    const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy);

    const uint64_t r_begin = (outer * static_cast<uint64_t>(blockIdx.y)) / static_cast<uint64_t>(gridDim.y);
    const uint64_t r_end = (outer * (static_cast<uint64_t>(blockIdx.y) + 1ULL)) / static_cast<uint64_t>(gridDim.y);

    if (c8 < b_len8) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t r = r_begin + threadIdx.y; r < r_end; r += 16ULL) {
            float v[8];
            HalfTraits<T>::unpack8(dy8[r * b_len8 + c8], v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += v[k];
        }
        const unsigned base_c = threadIdx.x << 3;
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem[threadIdx.y][base_c + k] = acc[k];
    }
    __syncthreads();

    const unsigned ch_local = (threadIdx.y << 4) + threadIdx.x;
    if (ch_local < 128u) {
        const uint64_t ch = (static_cast<uint64_t>(blockIdx.x) << 7) + ch_local;
        if (ch < b_len) {
            float sum = 0.0f;
            #pragma unroll
            for (int ry = 0; ry < 16; ++ry) sum += smem[ry][ch_local];
            if (direct_out) {
                if (accumulate) sum += HalfTraits<T>::to_f32(db[ch]);
                db[ch] = HalfTraits<T>::from_f32(sum);
            } else {
                partials[static_cast<uint64_t>(blockIdx.y) * b_len + ch] = sum;
            }
        }
    }
}

template<typename T>
__global__ void nlc_bias_bwd_finalize_kernel(
    uint64_t splits, uint64_t b_len,
    const float *__restrict__ partials,
    T *__restrict__ db, int accumulate)
{
    const uint64_t ch = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= b_len) return;
    float sum = 0.0f;
    for (uint64_t s = 0; s < splits; ++s) {
        sum += partials[s * b_len + ch];
    }
    if (accumulate) sum += HalfTraits<T>::to_f32(db[ch]);
    db[ch] = HalfTraits<T>::from_f32(sum);
}

// Coalesced 2D-tiled reduction for [outer, b_len] -> [b_len] (inner_stride == 1).
template<typename T>
__global__ void add_bias_bwd_2d_kernel(
    uint64_t outer, uint64_t b_len, const T *__restrict__ dy,
    T *__restrict__ db, int accumulate)
{
    __shared__ float smem[8][33];
    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * 32ULL + threadIdx.x;
    float acc = 0.0f;
    if (col < b_len) {
        for (uint64_t r = threadIdx.y; r < outer; r += 8ULL) {
            acc += HalfTraits<T>::to_f32(dy[r * b_len + col]);
        }
    }
    smem[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && col < b_len) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += smem[k][threadIdx.x];
        if (accumulate) sum += HalfTraits<T>::to_f32(db[col]);
        db[col] = HalfTraits<T>::from_f32(sum);
    }
}

// Channel-axis reduction for [outer, b_len, inner_stride] -> [b_len] (1 block per channel).
template<typename T>
__global__ void add_bias_bwd_chan_kernel(
    uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const T *__restrict__ dy, T *__restrict__ db, int accumulate)
{
    const uint64_t c = blockIdx.x;
    if (c >= b_len) return;
    float acc = 0.0f;
    const bool vec8 = ((inner_stride & 7ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL);
    if (vec8) {
        const uint64_t inner8 = inner_stride >> 3;
        const uint64_t total8 = outer * inner8;
        const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy);
        for (uint64_t t = threadIdx.x; t < total8; t += blockDim.x) {
            uint64_t o = t / inner8;
            uint64_t j = t - o * inner8;
            float v[8];
            HalfTraits<T>::unpack8(dy8[(o * b_len + c) * inner8 + j], v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc += v[k];
        }
    } else {
        const uint64_t total = outer * inner_stride;
        for (uint64_t t = threadIdx.x; t < total; t += blockDim.x) {
            uint64_t o = t / inner_stride;
            uint64_t j = t - o * inner_stride;
            acc += HalfTraits<T>::to_f32(dy[(o * b_len + c) * inner_stride + j]);
        }
    }
    float total_sum = block_reduce_sum_f32(acc);
    if (threadIdx.x == 0) {
        if (accumulate) total_sum += HalfTraits<T>::to_f32(db[c]);
        db[c] = HalfTraits<T>::from_f32(total_sum);
    }
}

// Vectorized split-pointer SwiGLU: out = silu(g) * u.
template<typename T>
__global__ void swiglu_split_fwd_vec8_kernel(
    uint64_t n, const T *__restrict__ g, const T *__restrict__ u,
    T *__restrict__ out)
{
    const uint64_t n8 = n >> 3;
    const uint4 *gv = reinterpret_cast<const uint4 *>(g);
    const uint4 *uv = reinterpret_cast<const uint4 *>(u);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float gf[8], uf[8], rf[8];
        HalfTraits<T>::unpack8(gv[i8], gf);
        HalfTraits<T>::unpack8(uv[i8], uf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            rf[k] = pw_unary_fwd(10, gf[k]) * uf[k];
        }
        ov[i8] = HalfTraits<T>::pack8(rf);
    }
    for (uint64_t i = (n8 << 3) + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        out[i] = HalfTraits<T>::from_f32(pw_unary_fwd(10, HalfTraits<T>::to_f32(g[i])) * HalfTraits<T>::to_f32(u[i]));
    }
}

template<typename T>
__global__ void swiglu_split_fwd_scalar_kernel(
    uint64_t n, const T *__restrict__ g, const T *__restrict__ u,
    T *__restrict__ out)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        out[i] = HalfTraits<T>::from_f32(pw_unary_fwd(10, HalfTraits<T>::to_f32(g[i])) * HalfTraits<T>::to_f32(u[i]));
    }
}

// 1-shot 2-element vectorized SwiGLU backward (32-bit packed half2 loads/stores, low register pressure,
// matches full-GPU occupancy for L2-resident and HBM-bound hidden tensors).
template<typename T, bool STREAM_GU>
__global__ void swiglu_split_bwd_vec2_1shot_kernel(
    uint32_t n2,
    const uint32_t *__restrict__ g2,
    const uint32_t *__restrict__ u2,
    const uint32_t *dm2,
    uint32_t *dg2,
    uint32_t *du2)
{
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n2) return;
    uint32_t gr, ur;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STREAM_GU) {
        gr = __ldcs(&g2[i]);
        ur = __ldcs(&u2[i]);
    } else {
        gr = __ldg(&g2[i]);
        ur = __ldg(&u2[i]);
    }
#else
    gr = __ldg(&g2[i]);
    ur = __ldg(&u2[i]);
#endif
    const uint32_t dmr = dm2[i];
    float2 gf, uf, dmf;
    if constexpr (sizeof(T) == 2) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gr));
            uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&ur));
            dmf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dmr));
#else
            const __nv_bfloat16 *gp = reinterpret_cast<const __nv_bfloat16 *>(&gr);
            const __nv_bfloat16 *up = reinterpret_cast<const __nv_bfloat16 *>(&ur);
            const __nv_bfloat16 *dp = reinterpret_cast<const __nv_bfloat16 *>(&dmr);
            gf = make_float2(__bfloat162float(gp[0]), __bfloat162float(gp[1]));
            uf = make_float2(__bfloat162float(up[0]), __bfloat162float(up[1]));
            dmf = make_float2(__bfloat162float(dp[0]), __bfloat162float(dp[1]));
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
            gf = __half22float2(*reinterpret_cast<const __half2 *>(&gr));
            uf = __half22float2(*reinterpret_cast<const __half2 *>(&ur));
            dmf = __half22float2(*reinterpret_cast<const __half2 *>(&dmr));
#else
            const __half *gp = reinterpret_cast<const __half *>(&gr);
            const __half *up = reinterpret_cast<const __half *>(&ur);
            const __half *dp = reinterpret_cast<const __half *>(&dmr);
            gf = make_float2(__half2float(gp[0]), __half2float(gp[1]));
            uf = make_float2(__half2float(up[0]), __half2float(up[1]));
            dmf = make_float2(__half2float(dp[0]), __half2float(dp[1]));
#endif
        }
    }
    const float inf = __int_as_float(0x7f800000);
    const float s0 = pw_sig_f32(gf.x);
    const float sg0 = (gf.x == -inf) ? -0.0f : (gf.x * s0);
    const float dsg0 = (gf.x == inf) ? 1.0f : ((gf.x == -inf) ? -0.0f : (s0 + gf.x * (s0 * (1.0f - s0))));
    const float dg0 = (dmf.x * uf.x) * dsg0;
    const float du0 = dmf.x * sg0;

    const float s1 = pw_sig_f32(gf.y);
    const float sg1 = (gf.y == -inf) ? -0.0f : (gf.y * s1);
    const float dsg1 = (gf.y == inf) ? 1.0f : ((gf.y == -inf) ? -0.0f : (s1 + gf.y * (s1 * (1.0f - s1))));
    const float dg1 = (dmf.y * uf.y) * dsg1;
    const float du1 = dmf.y * sg1;

    uint32_t dg_out, du_out;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 bg = __floats2bfloat162_rn(dg0, dg1);
        __nv_bfloat162 bu = __floats2bfloat162_rn(du0, du1);
        dg_out = *reinterpret_cast<const uint32_t *>(&bg);
        du_out = *reinterpret_cast<const uint32_t *>(&bu);
#else
        __nv_bfloat16 *gp = reinterpret_cast<__nv_bfloat16 *>(&dg_out);
        __nv_bfloat16 *up = reinterpret_cast<__nv_bfloat16 *>(&du_out);
        gp[0] = __float2bfloat16_rn(dg0); gp[1] = __float2bfloat16_rn(dg1);
        up[0] = __float2bfloat16_rn(du0); up[1] = __float2bfloat16_rn(du1);
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        __half2 hg = __floats2half2_rn(dg0, dg1);
        __half2 hu = __floats2half2_rn(du0, du1);
        dg_out = *reinterpret_cast<const uint32_t *>(&hg);
        du_out = *reinterpret_cast<const uint32_t *>(&hu);
#else
        __half *gp = reinterpret_cast<__half *>(&dg_out);
        __half *up = reinterpret_cast<__half *>(&du_out);
        gp[0] = __float2half_rn(dg0); gp[1] = __float2half_rn(dg1);
        up[0] = __float2half_rn(du0); up[1] = __float2half_rn(du1);
#endif
    }
    dg2[i] = dg_out;
    du2[i] = du_out;
}

template<typename T, bool STREAM_LOADS>
__global__ void swiglu_split_bwd_vec8_kernel(
    uint64_t n, const T *__restrict__ g, const T *__restrict__ u,
    const T *dm, T *dg,
    T *du, int acc_g, int acc_u)
{
    const uint64_t n8 = n >> 3;
    const uint4 *gv = reinterpret_cast<const uint4 *>(g);
    const uint4 *uv = reinterpret_cast<const uint4 *>(u);
    const uint4 *dmv = reinterpret_cast<const uint4 *>(dm);
    uint4 *dgv = dg ? reinterpret_cast<uint4 *>(dg) : nullptr;
    uint4 *duv = du ? reinterpret_cast<uint4 *>(du) : nullptr;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float gf[8], uf[8], dmf[8];
        HalfTraits<T>::unpack8(pw_load_u4<STREAM_LOADS>(&gv[i8]), gf);
        HalfTraits<T>::unpack8(pw_load_u4<STREAM_LOADS>(&uv[i8]), uf);
        HalfTraits<T>::unpack8(pw_load_u4<STREAM_LOADS>(&dmv[i8]), dmf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = gf[k];
            const float s = pw_sig_f32(x);
            const float sg = (x == -__int_as_float(0x7f800000)) ? -0.0f : (x * s);
            const float dsg = (x == __int_as_float(0x7f800000))
                ? 1.0f
                : ((x == -__int_as_float(0x7f800000)) ? -0.0f : (s + x * (s * (1.0f - s))));
            gf[k] = (dmf[k] * uf[k]) * dsg;
            uf[k] = dmf[k] * sg;
        }
        if (dgv) {
            if (acc_g) {
                float cur[8];
                HalfTraits<T>::unpack8(dgv[i8], cur);
                #pragma unroll
                for (int k = 0; k < 8; ++k) gf[k] += cur[k];
            }
            dgv[i8] = HalfTraits<T>::pack8(gf);
        }
        if (duv) {
            if (acc_u) {
                float cur[8];
                HalfTraits<T>::unpack8(duv[i8], cur);
                #pragma unroll
                for (int k = 0; k < 8; ++k) uf[k] += cur[k];
            }
            duv[i8] = HalfTraits<T>::pack8(uf);
        }
    }
    for (uint64_t i = (n8 << 3) + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float x = HalfTraits<T>::to_f32(g[i]);
        float uv_s = HalfTraits<T>::to_f32(u[i]);
        float dm_s = HalfTraits<T>::to_f32(dm[i]);
        float sg = pw_unary_fwd(10, x);
        if (dg) {
            float vg = pw_unary_bwd(10, x, dm_s * uv_s);
            if (acc_g) vg += HalfTraits<T>::to_f32(dg[i]);
            dg[i] = HalfTraits<T>::from_f32(vg);
        }
        if (du) {
            float vu = dm_s * sg;
            if (acc_u) vu += HalfTraits<T>::to_f32(du[i]);
            du[i] = HalfTraits<T>::from_f32(vu);
        }
    }
}

template<typename T>
__global__ void swiglu_split_bwd_scalar_kernel(
    uint64_t n, const T *__restrict__ g, const T *__restrict__ u,
    const T *dm, T *dg,
    T *du, int acc_g, int acc_u)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float x = HalfTraits<T>::to_f32(g[i]);
        float uv_s = HalfTraits<T>::to_f32(u[i]);
        float dm_s = HalfTraits<T>::to_f32(dm[i]);
        float sg = pw_unary_fwd(10, x);
        if (dg) {
            float vg = pw_unary_bwd(10, x, dm_s * uv_s);
            if (acc_g) vg += HalfTraits<T>::to_f32(dg[i]);
            dg[i] = HalfTraits<T>::from_f32(vg);
        }
        if (du) {
            float vu = dm_s * sg;
            if (acc_u) vu += HalfTraits<T>::to_f32(du[i]);
            du[i] = HalfTraits<T>::from_f32(vu);
        }
    }
}

// Fast 128-bit NLC ([outer, b_len] with b_inner_stride == 1, b_len % 8 == 0) BiasAdd + SiLU kernels.
// Zero 64-bit integer divisions/modulos; b[c8] loaded once per thread via __ldg.
template<typename T>
__global__ void bias_silu_fwd_nlc_vec8_kernel(
    uint64_t outer, uint64_t b_len8,
    const T *x, const T *__restrict__ b, T *out)
{
    const uint64_t c8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c8 >= b_len8) return;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const uint4 *bv = reinterpret_cast<const uint4 *>(b);
    uint4 *ov = reinterpret_cast<uint4 *>(out);

    float bf[8];
    HalfTraits<T>::unpack8(__ldg(&bv[c8]), bf);

    const uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const uint64_t r_stride = static_cast<uint64_t>(gridDim.y) * blockDim.y;
    for (uint64_t r = r0; r < outer; r += r_stride) {
        const uint64_t idx = r * b_len8 + c8;
        float xf[8], rf[8];
        HalfTraits<T>::unpack8(xv[idx], xf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) rf[k] = pw_unary_fwd(10, xf[k] + bf[k]);
        ov[idx] = HalfTraits<T>::pack8(rf);
    }
}

template<typename T>
__global__ void bias_silu_bwd_dx_nlc_vec8_kernel(
    uint64_t outer, uint64_t b_len8,
    const T *x, const T *__restrict__ b,
    const T *dy, T *dx, int accumulate)
{
    const uint64_t c8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c8 >= b_len8) return;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const uint4 *bv = reinterpret_cast<const uint4 *>(b);
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);

    float bf[8];
    HalfTraits<T>::unpack8(__ldg(&bv[c8]), bf);

    const uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const uint64_t r_stride = static_cast<uint64_t>(gridDim.y) * blockDim.y;
    for (uint64_t r = r0; r < outer; r += r_stride) {
        const uint64_t idx = r * b_len8 + c8;
        float xf[8], dyf[8], out[8];
        HalfTraits<T>::unpack8(xv[idx], xf);
        HalfTraits<T>::unpack8(dyv[idx], dyf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_unary_bwd(10, xf[k] + bf[k], dyf[k]);
        if (accumulate) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[idx], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] += cur[k];
        }
        dxv[idx] = HalfTraits<T>::pack8(out);
    }
}

template<typename T>
__global__ void bias_silu_bwd_db_nlc_vec8_kernel(
    uint64_t outer, uint64_t b_len,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy,
    float *__restrict__ partials,
    T *__restrict__ db,
    int direct_out, int accumulate)
{
    __shared__ float smem[16][128];
    const uint64_t b_len8 = b_len >> 3;
    const uint64_t c8 = static_cast<uint64_t>(blockIdx.x) * 16ULL + threadIdx.x;
    const uint4 *x8 = reinterpret_cast<const uint4 *>(x);
    const uint4 *b8 = reinterpret_cast<const uint4 *>(b);
    const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy);

    const uint64_t r_begin = (outer * static_cast<uint64_t>(blockIdx.y)) / static_cast<uint64_t>(gridDim.y);
    const uint64_t r_end = (outer * (static_cast<uint64_t>(blockIdx.y) + 1ULL)) / static_cast<uint64_t>(gridDim.y);

    if (c8 < b_len8) {
        float bf[8];
        HalfTraits<T>::unpack8(__ldg(&b8[c8]), bf);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t r = r_begin + threadIdx.y; r < r_end; r += 16ULL) {
            const uint64_t idx = r * b_len8 + c8;
            float xv[8], dyv[8];
            HalfTraits<T>::unpack8(x8[idx], xv);
            HalfTraits<T>::unpack8(dy8[idx], dyv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += pw_unary_bwd(10, xv[k] + bf[k], dyv[k]);
        }
        const unsigned base_c = threadIdx.x << 3;
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem[threadIdx.y][base_c + k] = acc[k];
    }
    __syncthreads();

    const unsigned ch_local = (threadIdx.y << 4) + threadIdx.x;
    if (ch_local < 128u) {
        const uint64_t ch = (static_cast<uint64_t>(blockIdx.x) << 7) + ch_local;
        if (ch < b_len) {
            float sum = 0.0f;
            #pragma unroll
            for (int ry = 0; ry < 16; ++ry) sum += smem[ry][ch_local];
            if (direct_out) {
                if (accumulate) sum += HalfTraits<T>::to_f32(db[ch]);
                db[ch] = HalfTraits<T>::from_f32(sum);
            } else {
                partials[static_cast<uint64_t>(blockIdx.y) * b_len + ch] = sum;
            }
        }
    }
}

// Vectorized fused BiasAdd + SiLU forward & backward.
template<typename T>
__global__ void bias_silu_fwd_trail_vec8_kernel(
    uint64_t n, uint64_t b_len8,
    const T *__restrict__ x, const T *__restrict__ b,
    T *__restrict__ out)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const uint4 *bv = reinterpret_cast<const uint4 *>(b);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        uint64_t bi8 = b_len8 ? (i8 % b_len8) : i8;
        float xf[8], bf[8], rf[8];
        HalfTraits<T>::unpack8(xv[i8], xf);
        HalfTraits<T>::unpack8(bv[bi8], bf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) rf[k] = pw_unary_fwd(10, xf[k] + bf[k]);
        ov[i8] = HalfTraits<T>::pack8(rf);
    }
}

template<typename T>
__global__ void bias_silu_fwd_chan_vec8_kernel(
    uint64_t n, uint64_t b_len, uint64_t inner_stride8,
    const T *__restrict__ x, const T *__restrict__ b,
    T *__restrict__ out)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float bval = HalfTraits<T>::to_f32(b[(i8 / inner_stride8) % b_len]);
        float xf[8], rf[8];
        HalfTraits<T>::unpack8(xv[i8], xf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) rf[k] = pw_unary_fwd(10, xf[k] + bval);
        ov[i8] = HalfTraits<T>::pack8(rf);
    }
}

template<typename T>
__global__ void bias_silu_fwd_scalar_kernel(
    uint64_t n, uint64_t b_len, uint64_t inner_stride,
    const T *__restrict__ x, const T *__restrict__ b,
    T *__restrict__ out)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        uint64_t bi = b_len ? ((i / inner_stride) % b_len) : i;
        out[i] = HalfTraits<T>::from_f32(pw_unary_fwd(10, HalfTraits<T>::to_f32(x[i]) + HalfTraits<T>::to_f32(b[bi])));
    }
}

template<typename T>
__global__ void bias_silu_bwd_dx_trail_vec8_kernel(
    uint64_t n, uint64_t b_len8,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy, T *__restrict__ dx, int accumulate)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const uint4 *bv = reinterpret_cast<const uint4 *>(b);
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        uint64_t bi8 = b_len8 ? (i8 % b_len8) : i8;
        float xf[8], bf[8], dyf[8], out[8];
        HalfTraits<T>::unpack8(xv[i8], xf);
        HalfTraits<T>::unpack8(bv[bi8], bf);
        HalfTraits<T>::unpack8(dyv[i8], dyf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_unary_bwd(10, xf[k] + bf[k], dyf[k]);
        if (accumulate) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[i8], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] += cur[k];
        }
        dxv[i8] = HalfTraits<T>::pack8(out);
    }
}

template<typename T>
__global__ void bias_silu_bwd_dx_chan_vec8_kernel(
    uint64_t n, uint64_t b_len, uint64_t inner_stride8,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy, T *__restrict__ dx, int accumulate)
{
    const uint64_t n8 = n >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const uint4 *dyv = reinterpret_cast<const uint4 *>(dy);
    uint4 *dxv = reinterpret_cast<uint4 *>(dx);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float bval = HalfTraits<T>::to_f32(b[(i8 / inner_stride8) % b_len]);
        float xf[8], dyf[8], out[8];
        HalfTraits<T>::unpack8(xv[i8], xf);
        HalfTraits<T>::unpack8(dyv[i8], dyf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = pw_unary_bwd(10, xf[k] + bval, dyf[k]);
        if (accumulate) {
            float cur[8];
            HalfTraits<T>::unpack8(dxv[i8], cur);
            #pragma unroll
            for (int k = 0; k < 8; ++k) out[k] += cur[k];
        }
        dxv[i8] = HalfTraits<T>::pack8(out);
    }
}

template<typename T>
__global__ void bias_silu_bwd_dx_scalar_kernel(
    uint64_t n, uint64_t b_len, uint64_t inner_stride,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy, T *__restrict__ dx, int accumulate)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        uint64_t bi = b_len ? ((i / inner_stride) % b_len) : i;
        float g = pw_unary_bwd(10, HalfTraits<T>::to_f32(x[i]) + HalfTraits<T>::to_f32(b[bi]), HalfTraits<T>::to_f32(dy[i]));
        if (accumulate) g += HalfTraits<T>::to_f32(dx[i]);
        dx[i] = HalfTraits<T>::from_f32(g);
    }
}

template<typename T>
__global__ void bias_silu_bwd_db_2d_kernel(
    uint64_t outer, uint64_t b_len,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy, T *__restrict__ db, int accumulate)
{
    __shared__ float smem[8][33];
    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * 32ULL + threadIdx.x;
    float acc = 0.0f;
    if (col < b_len) {
        float bval = HalfTraits<T>::to_f32(b[col]);
        for (uint64_t r = threadIdx.y; r < outer; r += 8ULL) {
            uint64_t idx = r * b_len + col;
            acc += pw_unary_bwd(10, HalfTraits<T>::to_f32(x[idx]) + bval, HalfTraits<T>::to_f32(dy[idx]));
        }
    }
    smem[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && col < b_len) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += smem[k][threadIdx.x];
        if (accumulate) sum += HalfTraits<T>::to_f32(db[col]);
        db[col] = HalfTraits<T>::from_f32(sum);
    }
}

template<typename T>
__global__ void bias_silu_bwd_db_chan_kernel(
    uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const T *__restrict__ x, const T *__restrict__ b,
    const T *__restrict__ dy, T *__restrict__ db, int accumulate)
{
    const uint64_t c = blockIdx.x;
    if (c >= b_len) return;
    float bval = HalfTraits<T>::to_f32(b[c]);
    float acc = 0.0f;
    const bool vec8 = ((inner_stride & 7ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL);
    if (vec8) {
        const uint64_t inner8 = inner_stride >> 3;
        const uint64_t total8 = outer * inner8;
        const uint4 *x8 = reinterpret_cast<const uint4 *>(x);
        const uint4 *dy8 = reinterpret_cast<const uint4 *>(dy);
        for (uint64_t t = threadIdx.x; t < total8; t += blockDim.x) {
            uint64_t o = t / inner8;
            uint64_t j = t - o * inner8;
            uint64_t idx = (o * b_len + c) * inner8 + j;
            float xv[8], dyv[8];
            HalfTraits<T>::unpack8(x8[idx], xv);
            HalfTraits<T>::unpack8(dy8[idx], dyv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc += pw_unary_bwd(10, xv[k] + bval, dyv[k]);
        }
    } else {
        const uint64_t total = outer * inner_stride;
        for (uint64_t t = threadIdx.x; t < total; t += blockDim.x) {
            uint64_t o = t / inner_stride;
            uint64_t j = t - o * inner_stride;
            uint64_t idx = (o * b_len + c) * inner_stride + j;
            acc += pw_unary_bwd(10, HalfTraits<T>::to_f32(x[idx]) + bval, HalfTraits<T>::to_f32(dy[idx]));
        }
    }
    float total_sum = block_reduce_sum_f32(acc);
    if (threadIdx.x == 0) {
        if (accumulate) total_sum += HalfTraits<T>::to_f32(db[c]);
        db[c] = HalfTraits<T>::from_f32(total_sum);
    }
}

static inline bool is_aligned_16(const void *p) {
    return !p || ((reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL);
}

template <typename T>
int launch_unary_fwd(Context *ctx, int op, uint64_t n, const uint16_t *x, uint16_t *y) {
    if (!ctx || op < 0 || op > 11) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!x || !y) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (n >= 16 && is_aligned_16(x) && is_aligned_16(y)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        const T *xp = reinterpret_cast<const T *>(x);
        T *yp = reinterpret_cast<T *>(y);
        switch (op) {
            case 0: unary_fwd_vec8_kernel<T, 0><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 1: unary_fwd_vec8_kernel<T, 1><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 2: unary_fwd_vec8_kernel<T, 2><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 3: unary_fwd_vec8_kernel<T, 3><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 4: unary_fwd_vec8_kernel<T, 4><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 5: unary_fwd_vec8_kernel<T, 5><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 6: unary_fwd_vec8_kernel<T, 6><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 7: unary_fwd_vec8_kernel<T, 7><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 8: unary_fwd_vec8_kernel<T, 8><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 9: unary_fwd_vec8_kernel<T, 9><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            case 10: unary_fwd_vec8_kernel<T, 10><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
            default: unary_fwd_vec8_kernel<T, 11><<<g, 256, 0, ctx->stream>>>(n, xp, yp); break;
        }
    } else {
        unsigned g = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        unary_fwd_scalar_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, reinterpret_cast<const T *>(x), reinterpret_cast<T *>(y));
    }
    return rt(cudaGetLastError());
}

template <typename T, bool ACC>
static void dispatch_unary_bwd_vec8(
    cudaStream_t stream, unsigned g, int op, uint64_t n, const T *xp, const T *dyp, T *dxp) {
    switch (op) {
        case 0: unary_bwd_vec8_kernel<T, 0, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 1: unary_bwd_vec8_kernel<T, 1, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 2: unary_bwd_vec8_kernel<T, 2, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 3: unary_bwd_vec8_kernel<T, 3, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 4: unary_bwd_vec8_kernel<T, 4, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 5: unary_bwd_vec8_kernel<T, 5, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 6: unary_bwd_vec8_kernel<T, 6, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 7: unary_bwd_vec8_kernel<T, 7, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 8: unary_bwd_vec8_kernel<T, 8, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 9: unary_bwd_vec8_kernel<T, 9, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        case 10: unary_bwd_vec8_kernel<T, 10, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
        default: unary_bwd_vec8_kernel<T, 11, ACC><<<g, 256, 0, stream>>>(n, xp, dyp, dxp); break;
    }
}

template <typename T>
int launch_unary_bwd(
    Context *ctx, int op, uint64_t n, const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    if (!ctx || op < 0 || op > 11) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!dy || !dx || (op != 0 && !x)) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (n >= 16 && is_aligned_16(x) && is_aligned_16(dy) && is_aligned_16(dx)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        const T *xp = reinterpret_cast<const T *>(x);
        const T *dyp = reinterpret_cast<const T *>(dy);
        T *dxp = reinterpret_cast<T *>(dx);
        if (accumulate) {
            dispatch_unary_bwd_vec8<T, true>(ctx->stream, g, op, n, xp, dyp, dxp);
        } else {
            dispatch_unary_bwd_vec8<T, false>(ctx->stream, g, op, n, xp, dyp, dxp);
        }
    } else {
        unsigned g = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        unary_bwd_scalar_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(dy), reinterpret_cast<T *>(dx), accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_binary_fwd(
    Context *ctx, int op, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, uint16_t *out)
{
    if (!ctx || op < 0 || op > 3 || (b_len > 0 && b_inner_stride == 0)) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!a || !b || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if ((b_len == 0 || b_inner_stride == 1) && n >= 16 && (b_len & 7ULL) == 0ULL &&
        is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        binary_fwd_vec8_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, b_len >> 3, reinterpret_cast<const T *>(a),
            reinterpret_cast<const T *>(b), reinterpret_cast<T *>(out));
    } else if (b_len > 0 && b_inner_stride >= 8 && (b_inner_stride & 7ULL) == 0ULL &&
               (n & 7ULL) == 0ULL && is_aligned_16(a) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        binary_fwd_chan_vec8_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, b_len, b_inner_stride >> 3, reinterpret_cast<const T *>(a),
            reinterpret_cast<const T *>(b), reinterpret_cast<T *>(out));
    } else {
        unsigned g = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        binary_fwd_scalar_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, b_len, b_inner_stride ? b_inner_stride : 1ULL,
            reinterpret_cast<const T *>(a),
            reinterpret_cast<const T *>(b), reinterpret_cast<T *>(out));
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_binary_bwd(
    Context *ctx, int op, int operand, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    if (!ctx || op < 0 || op > 3 || (operand != 0 && operand != 1) ||
        (b_len > 0 && b_inner_stride == 0)) {
        return rt(cudaErrorInvalidValue);
    }
    if (operand == 1 && b_len != 0ULL) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!dy || !dx) return rt(cudaErrorInvalidValue);
    if ((operand == 0 && (op == 2 || op == 3) && !b) ||
        (operand == 1 && ((op == 2 && !a) || (op == 3 && (!a || !b))))) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    const uint16_t *a_use = (operand == 1 && (op == 2 || op == 3)) ? a : nullptr;
    const uint16_t *b_use = ((operand == 0 && (op == 2 || op == 3)) || (operand == 1 && op == 3)) ? b : nullptr;
    if ((b_len == 0 || b_inner_stride == 1) && n >= 16 && (b_len & 7ULL) == 0ULL &&
        is_aligned_16(a_use) && is_aligned_16(b_use) && is_aligned_16(dy) && is_aligned_16(dx)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        binary_bwd_vec8_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, operand, n, b_len >> 3,
            reinterpret_cast<const T *>(a_use),
            reinterpret_cast<const T *>(b_use),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    } else if (operand == 0 && b_len > 0 && b_inner_stride >= 8 && (b_inner_stride & 7ULL) == 0ULL &&
               (n & 7ULL) == 0ULL && is_aligned_16(dy) && is_aligned_16(dx)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned g = static_cast<unsigned>(n8 ? n8 : 1ULL);
        binary_bwd_chan_vec8_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, n, b_len, b_inner_stride >> 3,
            reinterpret_cast<const T *>(b_use),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    } else {
        unsigned g = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        binary_bwd_scalar_kernel<T><<<g, 256, 0, ctx->stream>>>(
            op, operand, n, b_len, b_inner_stride ? b_inner_stride : 1ULL,
            reinterpret_cast<const T *>(a_use),
            reinterpret_cast<const T *>(b_use),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_add_bias_bwd(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *dy, uint16_t *db, int accumulate)
{
    if (!ctx || !b_len || !inner_stride) return rt(cudaErrorInvalidValue);
    if (outer == 0) return 0;
    if (!dy || !db) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (inner_stride == 1 && (b_len & 7ULL) == 0ULL && is_aligned_16(dy)) {
        const uint64_t b_len8 = b_len >> 3;
        const uint64_t gx = (b_len8 + 15ULL) >> 4;
        const uint64_t scratch_cap = ctx->reduce_scratch
            ? (static_cast<uint64_t>(FA_CUDA_REDUCE_SCRATCH_GROUPS) * 256ULL) : 0ULL;
        const uint64_t max_splits = scratch_cap / b_len;
        const uint64_t target_blocks = std::max<uint64_t>(
            ctx->sm_count > 0 ? static_cast<uint64_t>(ctx->sm_count) * 2ULL : 128ULL, 64ULL);
        const uint64_t want_splits = (gx >= target_blocks) ? 1ULL : ((target_blocks + gx - 1ULL) / gx);
        const uint64_t desired_splits = (outer >= 64ULL) ? (outer >> 5) : 1ULL;
        uint64_t split_y = std::min<uint64_t>(
            std::min<uint64_t>(max_splits, want_splits),
            std::min<uint64_t>(desired_splits, 65535ULL));
        if (split_y < 1ULL) split_y = 1ULL;
        const int direct = (split_y == 1ULL) ? 1 : 0;
        dim3 block(16u, 16u);
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(split_y));
        add_bias_bwd_nlc_vec8_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len, reinterpret_cast<const T *>(dy),
            ctx->reduce_scratch, reinterpret_cast<T *>(db), direct, accumulate);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return rt(err);
        if (!direct) {
            unsigned fgrid = static_cast<unsigned>((b_len + 255ULL) / 256ULL);
            nlc_bias_bwd_finalize_kernel<T><<<fgrid, 256, 0, ctx->stream>>>(
                split_y, b_len, ctx->reduce_scratch, reinterpret_cast<T *>(db), accumulate);
            return rt(cudaGetLastError());
        }
        return 0;
    }
    if (inner_stride == 1) {
        dim3 block(32, 8);
        unsigned grid = static_cast<unsigned>((b_len + 31ULL) / 32ULL);
        add_bias_bwd_2d_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len, reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(db), accumulate);
    } else {
        unsigned grid = static_cast<unsigned>(b_len);
        add_bias_bwd_chan_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            outer, b_len, inner_stride, reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(db), accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_swiglu_split_fwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u, uint16_t *out)
{
    if (!ctx) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!g || !u || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (n >= 16 && is_aligned_16(g) && is_aligned_16(u) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        swiglu_split_fwd_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const T *>(g),
            reinterpret_cast<const T *>(u),
            reinterpret_cast<T *>(out));
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        swiglu_split_fwd_scalar_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const T *>(g),
            reinterpret_cast<const T *>(u),
            reinterpret_cast<T *>(out));
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_swiglu_split_bwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u,
    const uint16_t *dm, uint16_t *dg_opt, uint16_t *du_opt, int acc_g, int acc_u)
{
    if (!ctx) return rt(cudaErrorInvalidValue);
    if (n == 0 || (!dg_opt && !du_opt)) return 0;
    if (!g || !u || !dm) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (dg_opt && du_opt && !acc_g && !acc_u && (n & 1ULL) == 0ULL &&
        ((reinterpret_cast<uintptr_t>(g) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(u) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(dm) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(dg_opt) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(du_opt) & 3ULL) == 0ULL)) {
        const uint64_t n2 = n >> 1;
        const uint64_t blocks2 = (n2 + 255ULL) / 256ULL;
        if (blocks2 <= 65535ULL) {
            const bool stream_gu = (n >= (2ULL << 20)) ||
                                   (ctx->l2_bytes > 0 && (n * 8ULL) > ctx->l2_bytes);
            if (stream_gu) {
                swiglu_split_bwd_vec2_1shot_kernel<T, true><<<static_cast<unsigned>(blocks2), 256, 0, ctx->stream>>>(
                    static_cast<uint32_t>(n2),
                    reinterpret_cast<const uint32_t *>(g),
                    reinterpret_cast<const uint32_t *>(u),
                    reinterpret_cast<const uint32_t *>(dm),
                    reinterpret_cast<uint32_t *>(dg_opt),
                    reinterpret_cast<uint32_t *>(du_opt));
            } else {
                swiglu_split_bwd_vec2_1shot_kernel<T, false><<<static_cast<unsigned>(blocks2), 256, 0, ctx->stream>>>(
                    static_cast<uint32_t>(n2),
                    reinterpret_cast<const uint32_t *>(g),
                    reinterpret_cast<const uint32_t *>(u),
                    reinterpret_cast<const uint32_t *>(dm),
                    reinterpret_cast<uint32_t *>(dg_opt),
                    reinterpret_cast<uint32_t *>(du_opt));
            }
            return rt(cudaGetLastError());
        }
    }
    if (n >= 16 && is_aligned_16(g) && is_aligned_16(u) && is_aligned_16(dm) &&
        is_aligned_16(dg_opt) && is_aligned_16(du_opt)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        const bool stream_loads = (n >= (2ULL << 20)) ||
                                  (ctx->l2_bytes > 0 && (n * 10ULL) > ctx->l2_bytes);
        if (stream_loads) {
            swiglu_split_bwd_vec8_kernel<T, true><<<grid, 256, 0, ctx->stream>>>(
                n, reinterpret_cast<const T *>(g),
                reinterpret_cast<const T *>(u),
                reinterpret_cast<const T *>(dm),
                reinterpret_cast<T *>(dg_opt),
                reinterpret_cast<T *>(du_opt), acc_g, acc_u);
        } else {
            swiglu_split_bwd_vec8_kernel<T, false><<<grid, 256, 0, ctx->stream>>>(
                n, reinterpret_cast<const T *>(g),
                reinterpret_cast<const T *>(u),
                reinterpret_cast<const T *>(dm),
                reinterpret_cast<T *>(dg_opt),
                reinterpret_cast<T *>(du_opt), acc_g, acc_u);
        }
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        swiglu_split_bwd_scalar_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const T *>(g),
            reinterpret_cast<const T *>(u),
            reinterpret_cast<const T *>(dm),
            reinterpret_cast<T *>(dg_opt),
            reinterpret_cast<T *>(du_opt), acc_g, acc_u);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_bias_silu_fwd(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, uint16_t *out)
{
    if (!ctx || (b_len > 0 && b_inner_stride == 0)) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!x || !b || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (b_len > 0 && b_inner_stride == 1 && (b_len & 7ULL) == 0ULL && (n % b_len) == 0ULL &&
        is_aligned_16(x) && is_aligned_16(b) && is_aligned_16(out)) {
        const uint64_t b_len8 = b_len >> 3;
        const uint64_t outer = n / b_len;
        dim3 block, grid;
        if (b_len8 <= 256ULL) {
            const unsigned bx = static_cast<unsigned>(b_len8);
            const unsigned by = static_cast<unsigned>(std::max<uint64_t>(1ULL, 256ULL / b_len8));
            block = dim3(bx, by);
            grid = dim3(1u, static_cast<unsigned>(umin64((outer + by - 1ULL) / by, 65535ULL)));
        } else {
            block = dim3(256u, 1u);
            grid = dim3(
                static_cast<unsigned>((b_len8 + 255ULL) / 256ULL),
                static_cast<unsigned>(umin64(outer, 65535ULL)));
        }
        bias_silu_fwd_nlc_vec8_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len8, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b), reinterpret_cast<T *>(out));
    } else if ((b_len == 0 || b_inner_stride == 1) && (n & 7ULL) == 0ULL && (b_len & 7ULL) == 0ULL &&
               is_aligned_16(x) && is_aligned_16(b) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        bias_silu_fwd_trail_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len >> 3, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<T *>(out));
    } else if (b_len > 0 && b_inner_stride >= 8 && (b_inner_stride & 7ULL) == 0ULL &&
               (n & 7ULL) == 0ULL && is_aligned_16(x) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        bias_silu_fwd_chan_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len, b_inner_stride >> 3, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<T *>(out));
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        bias_silu_fwd_scalar_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len, b_inner_stride ? b_inner_stride : 1ULL,
            reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<T *>(out));
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_bias_silu_bwd_dx(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    if (!ctx || (b_len > 0 && b_inner_stride == 0)) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!x || !b || !dy || !dx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (b_len > 0 && b_inner_stride == 1 && (b_len & 7ULL) == 0ULL && (n % b_len) == 0ULL &&
        is_aligned_16(x) && is_aligned_16(b) && is_aligned_16(dy) && is_aligned_16(dx)) {
        const uint64_t b_len8 = b_len >> 3;
        const uint64_t outer = n / b_len;
        dim3 block, grid;
        if (b_len8 <= 256ULL) {
            const unsigned bx = static_cast<unsigned>(b_len8);
            const unsigned by = static_cast<unsigned>(std::max<uint64_t>(1ULL, 256ULL / b_len8));
            block = dim3(bx, by);
            grid = dim3(1u, static_cast<unsigned>(umin64((outer + by - 1ULL) / by, 65535ULL)));
        } else {
            block = dim3(256u, 1u);
            grid = dim3(
                static_cast<unsigned>((b_len8 + 255ULL) / 256ULL),
                static_cast<unsigned>(umin64(outer, 65535ULL)));
        }
        bias_silu_bwd_dx_nlc_vec8_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len8, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    } else if ((b_len == 0 || b_inner_stride == 1) && (n & 7ULL) == 0ULL && (b_len & 7ULL) == 0ULL &&
               is_aligned_16(x) && is_aligned_16(b) && is_aligned_16(dy) && is_aligned_16(dx)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        bias_silu_bwd_dx_trail_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len >> 3, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    } else if (b_len > 0 && b_inner_stride >= 8 && (b_inner_stride & 7ULL) == 0ULL &&
               (n & 7ULL) == 0ULL && is_aligned_16(x) && is_aligned_16(dy) && is_aligned_16(dx)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        bias_silu_bwd_dx_chan_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len, b_inner_stride >> 3, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        bias_silu_bwd_dx_scalar_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, b_len, b_inner_stride ? b_inner_stride : 1ULL,
            reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(dx), accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename T>
int launch_bias_silu_bwd_db(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *db, int accumulate)
{
    if (!ctx || !b_len || !inner_stride) return rt(cudaErrorInvalidValue);
    if (outer == 0) return 0;
    if (!x || !b || !dy || !db) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (inner_stride == 1 && (b_len & 7ULL) == 0ULL &&
        is_aligned_16(x) && is_aligned_16(b) && is_aligned_16(dy)) {
        const uint64_t b_len8 = b_len >> 3;
        const uint64_t gx = (b_len8 + 15ULL) >> 4;
        const uint64_t scratch_cap = ctx->reduce_scratch
            ? (static_cast<uint64_t>(FA_CUDA_REDUCE_SCRATCH_GROUPS) * 256ULL) : 0ULL;
        const uint64_t max_splits = scratch_cap / b_len;
        const uint64_t target_blocks = std::max<uint64_t>(
            ctx->sm_count > 0 ? static_cast<uint64_t>(ctx->sm_count) * 2ULL : 128ULL, 64ULL);
        const uint64_t want_splits = (gx >= target_blocks) ? 1ULL : ((target_blocks + gx - 1ULL) / gx);
        const uint64_t desired_splits = (outer >= 64ULL) ? (outer >> 5) : 1ULL;
        uint64_t split_y = std::min<uint64_t>(
            std::min<uint64_t>(max_splits, want_splits),
            std::min<uint64_t>(desired_splits, 65535ULL));
        if (split_y < 1ULL) split_y = 1ULL;
        const int direct = (split_y == 1ULL) ? 1 : 0;
        dim3 block(16u, 16u);
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(split_y));
        bias_silu_bwd_db_nlc_vec8_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(dy),
            ctx->reduce_scratch, reinterpret_cast<T *>(db), direct, accumulate);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return rt(err);
        if (!direct) {
            unsigned fgrid = static_cast<unsigned>((b_len + 255ULL) / 256ULL);
            nlc_bias_bwd_finalize_kernel<T><<<fgrid, 256, 0, ctx->stream>>>(
                split_y, b_len, ctx->reduce_scratch, reinterpret_cast<T *>(db), accumulate);
            return rt(cudaGetLastError());
        }
        return 0;
    }
    if (inner_stride == 1) {
        dim3 block(32, 8);
        unsigned grid = static_cast<unsigned>((b_len + 31ULL) / 32ULL);
        bias_silu_bwd_db_2d_kernel<T><<<grid, block, 0, ctx->stream>>>(
            outer, b_len, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(db), accumulate);
    } else {
        unsigned grid = static_cast<unsigned>(b_len);
        bias_silu_bwd_db_chan_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            outer, b_len, inner_stride, reinterpret_cast<const T *>(x),
            reinterpret_cast<const T *>(b),
            reinterpret_cast<const T *>(dy),
            reinterpret_cast<T *>(db), accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename T, bool HAS_SUB>
__global__ void half_square_reduce_fwd_vec8_kernel(
    uint64_t n,
    int mean,
    const T *__restrict__ a,
    const T *__restrict__ b,
    float *__restrict__ partials,
    float *__restrict__ out_scalar,
    int direct_out)
{
    const uint64_t n8 = n >> 3;
    const uint4 *a8 = reinterpret_cast<const uint4 *>(a);
    const uint4 *b8 = HAS_SUB ? reinterpret_cast<const uint4 *>(b) : nullptr;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    float acc = 0.0f;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n8; j += stride) {
        float va[8];
        HalfTraits<T>::unpack8(a8[j], va);
        if constexpr (HAS_SUB) {
            float vb[8];
            HalfTraits<T>::unpack8(b8[j], vb);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(va[k] - vb[k]));
                float sq = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(d * d));
                acc = __fadd_rn(acc, sq);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float sq = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(va[k] * va[k]));
                acc = __fadd_rn(acc, sq);
            }
        }
    }
    const uint64_t tail_base = n8 << 3;
    if (blockIdx.x == 0) {
        for (uint64_t i = tail_base + threadIdx.x; i < n; i += blockDim.x) {
            float v = HalfTraits<T>::to_f32(a[i]);
            if constexpr (HAS_SUB) {
                v = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v - HalfTraits<T>::to_f32(b[i])));
            }
            float sq = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v * v));
            acc = __fadd_rn(acc, sq);
        }
    }
    float total = block_reduce_sum_f32(acc);
    if (threadIdx.x == 0) {
        if (direct_out) {
            out_scalar[0] = (mean && n > 1) ? __fdiv_rn(total, static_cast<float>(n)) : total;
        } else {
            partials[blockIdx.x] = total;
        }
    }
}

template <typename T, bool HAS_SUB>
__global__ void half_square_reduce_fwd_scalar_kernel(
    uint64_t n,
    int mean,
    const T *__restrict__ a,
    const T *__restrict__ b,
    float *__restrict__ partials,
    float *__restrict__ out_scalar,
    int direct_out)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    float acc = 0.0f;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float v = HalfTraits<T>::to_f32(a[i]);
        if constexpr (HAS_SUB) {
            v = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v - HalfTraits<T>::to_f32(b[i])));
        }
        float sq = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v * v));
        acc = __fadd_rn(acc, sq);
    }
    float total = block_reduce_sum_f32(acc);
    if (threadIdx.x == 0) {
        if (direct_out) {
            out_scalar[0] = (mean && n > 1) ? __fdiv_rn(total, static_cast<float>(n)) : total;
        } else {
            partials[blockIdx.x] = total;
        }
    }
}

__global__ void half_square_reduce_finalize_kernel(
    uint32_t count,
    uint64_t n,
    int mean,
    const float *__restrict__ partials,
    float *__restrict__ out_scalar)
{
    if (n == 0) {
        if (threadIdx.x == 0) {
            out_scalar[0] = mean ? __uint_as_float(0x7fc00000u) : 0.0f;
        }
        return;
    }
    float acc = (threadIdx.x < count) ? partials[threadIdx.x] : 0.0f;
    float total = block_reduce_sum_f32(acc);
    if (threadIdx.x == 0) {
        out_scalar[0] = (mean && n > 1) ? __fdiv_rn(total, static_cast<float>(n)) : total;
    }
}

template <typename T, bool HAS_SUB>
__global__ void half_square_reduce_bwd_vec8_kernel(
    uint64_t n,
    int mean,
    const T *__restrict__ a,
    const T *__restrict__ b,
    const float *__restrict__ dy_scalar,
    T *__restrict__ da,
    T *__restrict__ db,
    int acc_a,
    int acc_b)
{
    const float dy_raw = dy_scalar[0];
    const float scale = (mean && n > 1) ? __fdiv_rn(dy_raw, static_cast<float>(n)) : dy_raw;
    const float dy_h = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(scale));
    const uint64_t n8 = n >> 3;
    const uint4 *a8 = reinterpret_cast<const uint4 *>(a);
    const uint4 *b8 = HAS_SUB ? reinterpret_cast<const uint4 *>(b) : nullptr;
    uint4 *da8 = da ? reinterpret_cast<uint4 *>(da) : nullptr;
    uint4 *db8 = db ? reinterpret_cast<uint4 *>(db) : nullptr;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n8; j += stride) {
        float va[8], g[8];
        HalfTraits<T>::unpack8(a8[j], va);
        if constexpr (HAS_SUB) {
            float vb[8];
            HalfTraits<T>::unpack8(b8[j], vb);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(va[k] - vb[k]));
                g[k] = (2.0f * d) * dy_h;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                g[k] = (2.0f * va[k]) * dy_h;
            }
        }
        if (da8) {
            float out_a[8];
            if (acc_a) {
                float prev[8];
                HalfTraits<T>::unpack8(da8[j], prev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) out_a[k] = prev[k] + g[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) out_a[k] = g[k];
            }
            da8[j] = HalfTraits<T>::pack8(out_a);
        }
        if (db8) {
            float out_b[8];
            if (acc_b) {
                float prev[8];
                HalfTraits<T>::unpack8(db8[j], prev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) out_b[k] = prev[k] - g[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) out_b[k] = -g[k];
            }
            db8[j] = HalfTraits<T>::pack8(out_b);
        }
    }
    const uint64_t tail_base = n8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float v = HalfTraits<T>::to_f32(a[i]);
        if constexpr (HAS_SUB) {
            v = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v - HalfTraits<T>::to_f32(b[i])));
        }
        float g = (2.0f * v) * dy_h;
        if (da) {
            da[i] = HalfTraits<T>::from_f32(acc_a ? (HalfTraits<T>::to_f32(da[i]) + g) : g);
        }
        if (db) {
            db[i] = HalfTraits<T>::from_f32(acc_b ? (HalfTraits<T>::to_f32(db[i]) - g) : -g);
        }
    }
}

template <typename T, bool HAS_SUB>
__global__ void half_square_reduce_bwd_scalar_kernel(
    uint64_t n,
    int mean,
    const T *__restrict__ a,
    const T *__restrict__ b,
    const float *__restrict__ dy_scalar,
    T *__restrict__ da,
    T *__restrict__ db,
    int acc_a,
    int acc_b)
{
    const float dy_raw = dy_scalar[0];
    const float scale = (mean && n > 1) ? __fdiv_rn(dy_raw, static_cast<float>(n)) : dy_raw;
    const float dy_h = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(scale));
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float v = HalfTraits<T>::to_f32(a[i]);
        if constexpr (HAS_SUB) {
            v = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(v - HalfTraits<T>::to_f32(b[i])));
        }
        float g = (2.0f * v) * dy_h;
        if (da) {
            da[i] = HalfTraits<T>::from_f32(acc_a ? (HalfTraits<T>::to_f32(da[i]) + g) : g);
        }
        if (db) {
            db[i] = HalfTraits<T>::from_f32(acc_b ? (HalfTraits<T>::to_f32(db[i]) - g) : -g);
        }
    }
}

template <typename T>
int launch_square_reduce_fwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    float *out_scalar)
{
    if (!ctx || !out_scalar || (n && !a)) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (n == 0) {
        half_square_reduce_finalize_kernel<<<1, 64, 0, ctx->stream>>>(0, 0, mean, nullptr, out_scalar);
        return rt(cudaGetLastError());
    }
    const bool vec8 = (n >= 8) && is_aligned_16(a) && (!b_opt || is_aligned_16(b_opt));
    const uint64_t work = vec8 ? (n >> 3) : n;
    const uint32_t max_blocks = ctx->reduce_scratch ? 256u : 1u;
    const uint32_t grid = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>((work + 255ULL) / 256ULL, 1ULL), max_blocks));
    const int direct = (grid == 1u) ? 1 : 0;
    if (vec8) {
        if (b_opt) {
            half_square_reduce_fwd_vec8_kernel<T, true><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), reinterpret_cast<const T *>(b_opt),
                ctx->reduce_scratch, out_scalar, direct);
        } else {
            half_square_reduce_fwd_vec8_kernel<T, false><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), nullptr,
                ctx->reduce_scratch, out_scalar, direct);
        }
    } else {
        if (b_opt) {
            half_square_reduce_fwd_scalar_kernel<T, true><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), reinterpret_cast<const T *>(b_opt),
                ctx->reduce_scratch, out_scalar, direct);
        } else {
            half_square_reduce_fwd_scalar_kernel<T, false><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), nullptr,
                ctx->reduce_scratch, out_scalar, direct);
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return rt(err);
    if (!direct) {
        half_square_reduce_finalize_kernel<<<1, 256, 0, ctx->stream>>>(
            grid, n, mean, ctx->reduce_scratch, out_scalar);
        return rt(cudaGetLastError());
    }
    return 0;
}

template <typename T>
int launch_square_reduce_bwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    const float *dy_scalar, uint16_t *da_opt, uint16_t *db_opt, int acc_a, int acc_b)
{
    if (!ctx || !dy_scalar || (n && !a)) return rt(cudaErrorInvalidValue);
    if (n == 0 || (!da_opt && !db_opt)) return 0;
    int code = activate(ctx);
    if (code) return code;
    const bool vec8 = (n >= 8) && is_aligned_16(a) && (!b_opt || is_aligned_16(b_opt)) &&
                      (!da_opt || is_aligned_16(da_opt)) && (!db_opt || is_aligned_16(db_opt));
    if (vec8) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        if (b_opt) {
            half_square_reduce_bwd_vec8_kernel<T, true><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), reinterpret_cast<const T *>(b_opt),
                dy_scalar, reinterpret_cast<T *>(da_opt), reinterpret_cast<T *>(db_opt),
                acc_a, acc_b);
        } else {
            half_square_reduce_bwd_vec8_kernel<T, false><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), nullptr,
                dy_scalar, reinterpret_cast<T *>(da_opt), reinterpret_cast<T *>(db_opt),
                acc_a, acc_b);
        }
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        if (b_opt) {
            half_square_reduce_bwd_scalar_kernel<T, true><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), reinterpret_cast<const T *>(b_opt),
                dy_scalar, reinterpret_cast<T *>(da_opt), reinterpret_cast<T *>(db_opt),
                acc_a, acc_b);
        } else {
            half_square_reduce_bwd_scalar_kernel<T, false><<<grid, 256, 0, ctx->stream>>>(
                n, mean, reinterpret_cast<const T *>(a), nullptr,
                dy_scalar, reinterpret_cast<T *>(da_opt), reinterpret_cast<T *>(db_opt),
                acc_a, acc_b);
        }
    }
    return rt(cudaGetLastError());
}

// Bit-exact Straight-Through Estimator pass: out[i] = half(ze[i] + half(zq[i] - ze[i])).
template <typename T>
__global__ void ste_pass_fwd_vec8_kernel(
    uint64_t n,
    const T *ze,
    const T *zq,
    T *out)
{
    const uint64_t n8 = n >> 3;
    const uint4 *zev = reinterpret_cast<const uint4 *>(ze);
    const uint4 *zqv = reinterpret_cast<const uint4 *>(zq);
    uint4 *ov = reinterpret_cast<uint4 *>(out);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i8 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i8 < n8; i8 += stride)
    {
        float zef[8], zqf[8], df[8];
        HalfTraits<T>::unpack8(zev[i8], zef);
        HalfTraits<T>::unpack8(zqv[i8], zqf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) df[k] = zqf[k] - zef[k];
        HalfTraits<T>::unpack8(HalfTraits<T>::pack8(df), df);
        #pragma unroll
        for (int k = 0; k < 8; ++k) df[k] = zef[k] + df[k];
        ov[i8] = HalfTraits<T>::pack8(df);
    }
    const uint64_t tail_base = n8 << 3;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float ze_f = HalfTraits<T>::to_f32(ze[i]);
        float zq_f = HalfTraits<T>::to_f32(zq[i]);
        float diff_f = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(zq_f - ze_f));
        out[i] = HalfTraits<T>::from_f32(ze_f + diff_f);
    }
}

template <typename T>
__global__ void ste_pass_fwd_scalar_kernel(
    uint64_t n,
    const T *ze,
    const T *zq,
    T *out)
{
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride)
    {
        float ze_f = HalfTraits<T>::to_f32(ze[i]);
        float zq_f = HalfTraits<T>::to_f32(zq[i]);
        float diff_f = HalfTraits<T>::to_f32(HalfTraits<T>::from_f32(zq_f - ze_f));
        out[i] = HalfTraits<T>::from_f32(ze_f + diff_f);
    }
}

template <typename T>
int launch_ste_pass_fwd(
    Context *ctx, uint64_t n, const uint16_t *ze, const uint16_t *zq, uint16_t *out)
{
    if (!ctx) return rt(cudaErrorInvalidValue);
    if (n == 0) return 0;
    if (!ze || !zq || !out) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    if (n >= 8 && is_aligned_16(ze) && is_aligned_16(zq) && is_aligned_16(out)) {
        uint64_t n8 = umin64(((n >> 3) + 255ULL) / 256ULL, 65535ULL);
        unsigned grid = static_cast<unsigned>(n8 ? n8 : 1ULL);
        ste_pass_fwd_vec8_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const T *>(ze),
            reinterpret_cast<const T *>(zq),
            reinterpret_cast<T *>(out));
    } else {
        unsigned grid = static_cast<unsigned>(umin64((n + 255ULL) / 256ULL, 65535ULL));
        ste_pass_fwd_scalar_kernel<T><<<grid, 256, 0, ctx->stream>>>(
            n, reinterpret_cast<const T *>(ze),
            reinterpret_cast<const T *>(zq),
            reinterpret_cast<T *>(out));
    }
    return rt(cudaGetLastError());
}

} // namespace

extern "C" int fa_cuda_bf16_unary_fwd(
    Context *ctx, int op, uint64_t n, const uint16_t *x, uint16_t *y)
{
    return launch_unary_fwd<__nv_bfloat16>(ctx, op, n, x, y);
}

extern "C" int fa_cuda_f16_unary_fwd(
    Context *ctx, int op, uint64_t n, const uint16_t *x, uint16_t *y)
{
    return launch_unary_fwd<__half>(ctx, op, n, x, y);
}

extern "C" int fa_cuda_bf16_unary_bwd(
    Context *ctx, int op, uint64_t n, const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_unary_bwd<__nv_bfloat16>(ctx, op, n, x, dy, dx, accumulate);
}

extern "C" int fa_cuda_f16_unary_bwd(
    Context *ctx, int op, uint64_t n, const uint16_t *x, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_unary_bwd<__half>(ctx, op, n, x, dy, dx, accumulate);
}

extern "C" int fa_cuda_bf16_binary_fwd(
    Context *ctx, int op, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, uint16_t *out)
{
    return launch_binary_fwd<__nv_bfloat16>(ctx, op, n, b_len, b_inner_stride, a, b, out);
}

extern "C" int fa_cuda_f16_binary_fwd(
    Context *ctx, int op, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, uint16_t *out)
{
    return launch_binary_fwd<__half>(ctx, op, n, b_len, b_inner_stride, a, b, out);
}

extern "C" int fa_cuda_bf16_binary_bwd(
    Context *ctx, int op, int operand, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_binary_bwd<__nv_bfloat16>(ctx, op, operand, n, b_len, b_inner_stride, a, b, dy, dx, accumulate);
}

extern "C" int fa_cuda_f16_binary_bwd(
    Context *ctx, int op, int operand, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *a, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_binary_bwd<__half>(ctx, op, operand, n, b_len, b_inner_stride, a, b, dy, dx, accumulate);
}

extern "C" int fa_cuda_bf16_add_bias_bwd(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *dy, uint16_t *db, int accumulate)
{
    return launch_add_bias_bwd<__nv_bfloat16>(ctx, outer, b_len, inner_stride, dy, db, accumulate);
}

extern "C" int fa_cuda_f16_add_bias_bwd(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *dy, uint16_t *db, int accumulate)
{
    return launch_add_bias_bwd<__half>(ctx, outer, b_len, inner_stride, dy, db, accumulate);
}

extern "C" int fa_cuda_bf16_swiglu_split_fwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u, uint16_t *out)
{
    return launch_swiglu_split_fwd<__nv_bfloat16>(ctx, n, g, u, out);
}

extern "C" int fa_cuda_f16_swiglu_split_fwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u, uint16_t *out)
{
    return launch_swiglu_split_fwd<__half>(ctx, n, g, u, out);
}

extern "C" int fa_cuda_bf16_swiglu_split_bwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u,
    const uint16_t *dm, uint16_t *dg_opt, uint16_t *du_opt, int acc_g, int acc_u)
{
    return launch_swiglu_split_bwd<__nv_bfloat16>(ctx, n, g, u, dm, dg_opt, du_opt, acc_g, acc_u);
}

extern "C" int fa_cuda_f16_swiglu_split_bwd(
    Context *ctx, uint64_t n, const uint16_t *g, const uint16_t *u,
    const uint16_t *dm, uint16_t *dg_opt, uint16_t *du_opt, int acc_g, int acc_u)
{
    return launch_swiglu_split_bwd<__half>(ctx, n, g, u, dm, dg_opt, du_opt, acc_g, acc_u);
}

extern "C" int fa_cuda_bf16_bias_silu_fwd(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, uint16_t *out)
{
    return launch_bias_silu_fwd<__nv_bfloat16>(ctx, n, b_len, b_inner_stride, x, b, out);
}

extern "C" int fa_cuda_f16_bias_silu_fwd(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, uint16_t *out)
{
    return launch_bias_silu_fwd<__half>(ctx, n, b_len, b_inner_stride, x, b, out);
}

extern "C" int fa_cuda_bf16_bias_silu_bwd_dx(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_bias_silu_bwd_dx<__nv_bfloat16>(ctx, n, b_len, b_inner_stride, x, b, dy, dx, accumulate);
}

extern "C" int fa_cuda_f16_bias_silu_bwd_dx(
    Context *ctx, uint64_t n, uint64_t b_len, uint64_t b_inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *dx, int accumulate)
{
    return launch_bias_silu_bwd_dx<__half>(ctx, n, b_len, b_inner_stride, x, b, dy, dx, accumulate);
}

extern "C" int fa_cuda_bf16_bias_silu_bwd_db(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *db, int accumulate)
{
    return launch_bias_silu_bwd_db<__nv_bfloat16>(ctx, outer, b_len, inner_stride, x, b, dy, db, accumulate);
}

extern "C" int fa_cuda_f16_bias_silu_bwd_db(
    Context *ctx, uint64_t outer, uint64_t b_len, uint64_t inner_stride,
    const uint16_t *x, const uint16_t *b, const uint16_t *dy, uint16_t *db, int accumulate)
{
    return launch_bias_silu_bwd_db<__half>(ctx, outer, b_len, inner_stride, x, b, dy, db, accumulate);
}

extern "C" int fa_cuda_bf16_square_reduce_fwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    float *out_scalar_f32)
{
    return launch_square_reduce_fwd<__nv_bfloat16>(ctx, n, mean, a, b_opt, out_scalar_f32);
}

extern "C" int fa_cuda_f16_square_reduce_fwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    float *out_scalar_f32)
{
    return launch_square_reduce_fwd<__half>(ctx, n, mean, a, b_opt, out_scalar_f32);
}

extern "C" int fa_cuda_bf16_square_reduce_bwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    const float *dy_scalar_f32, uint16_t *da_opt, uint16_t *db_opt, int acc_a, int acc_b)
{
    return launch_square_reduce_bwd<__nv_bfloat16>(
        ctx, n, mean, a, b_opt, dy_scalar_f32, da_opt, db_opt, acc_a, acc_b);
}

extern "C" int fa_cuda_f16_square_reduce_bwd(
    Context *ctx, uint64_t n, int mean, const uint16_t *a, const uint16_t *b_opt,
    const float *dy_scalar_f32, uint16_t *da_opt, uint16_t *db_opt, int acc_a, int acc_b)
{
    return launch_square_reduce_bwd<__half>(
        ctx, n, mean, a, b_opt, dy_scalar_f32, da_opt, db_opt, acc_a, acc_b);
}

extern "C" int fa_cuda_bf16_ste_pass_fwd(
    Context *ctx, uint64_t n, const uint16_t *ze, const uint16_t *zq, uint16_t *out)
{
    return launch_ste_pass_fwd<__nv_bfloat16>(ctx, n, ze, zq, out);
}

extern "C" int fa_cuda_f16_ste_pass_fwd(
    Context *ctx, uint64_t n, const uint16_t *ze, const uint16_t *zq, uint16_t *out)
{
    return launch_ste_pass_fwd<__half>(ctx, n, ze, zq, out);
}
