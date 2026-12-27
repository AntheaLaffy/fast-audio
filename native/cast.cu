#include "cast.h"
#include "cuda_backend.h"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <memory>
#include <new>
#include <stdint.h>

namespace {

struct CastPlan {
    Context *ctx;
    CastDims dims;
    int32_t src_dtype;
    int32_t dst_dtype;
    uint64_t *metadata = nullptr;
    bool inner_vec8 = false;
    uint64_t inner_dim8 = 0;
    CastPlan(Context *c, CastDims d, int32_t s, int32_t dst)
        : ctx(c), dims(d), src_dtype(s), dst_dtype(dst) {}
    ~CastPlan() {
        cudaSetDevice(ctx->device);
        cudaStreamSynchronize(ctx->stream);
        if (metadata) cudaFree(metadata);
    }
};

__device__ __forceinline__ float load_elem(const void *base, int64_t idx, int dt) {
    if (dt == FA_DTYPE_F32) {
        return reinterpret_cast<const float *>(base)[idx];
    } else if (dt == FA_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(base)[idx]);
    } else {
        return __half2float(reinterpret_cast<const __half *>(base)[idx]);
    }
}

__device__ __forceinline__ void store_elem(void *base, int64_t idx, float v, int dt) {
    if (dt == FA_DTYPE_F32) {
        reinterpret_cast<float *>(base)[idx] = v;
    } else if (dt == FA_DTYPE_BF16) {
        reinterpret_cast<__nv_bfloat16 *>(base)[idx] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<__half *>(base)[idx] = __float2half_rn(v);
    }
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(p[k]);
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
    }
#else
    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[k] = __bfloat162float(p[k]);
#endif
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 *p = reinterpret_cast<__nv_bfloat162 *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = __floats2bfloat162_rn(in[2 * k], in[2 * k + 1]);
    }
#else
    __nv_bfloat16 *p = reinterpret_cast<__nv_bfloat16 *>(&res);
    #pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = __float2bfloat16_rn(in[k]);
#endif
    return res;
}

__device__ __forceinline__ void unpack_f16x8(uint4 v, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    const __half2 *p = reinterpret_cast<const __half2 *>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(p[k]);
        out[2 * k] = f.x;
        out[2 * k + 1] = f.y;
    }
#else
    const __half *p = reinterpret_cast<const __half *>(&v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[k] = __half2float(p[k]);
#endif
}

__device__ __forceinline__ uint4 pack_f16x8(const float in[8]) {
    uint4 res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    __half2 *p = reinterpret_cast<__half2 *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = __floats2half2_rn(in[2 * k], in[2 * k + 1]);
    }
#else
    __half *p = reinterpret_cast<__half *>(&res);
    #pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = __float2half_rn(in[k]);
#endif
    return res;
}

template <int DT>
__device__ __forceinline__ void load_vec8(const void *__restrict__ base, uint64_t vec_idx, float out[8]) {
    if constexpr (DT == FA_DTYPE_F32) {
        const float4 *p = reinterpret_cast<const float4 *>(base);
        float4 lo = p[vec_idx * 2];
        float4 hi = p[vec_idx * 2 + 1];
        out[0] = lo.x; out[1] = lo.y; out[2] = lo.z; out[3] = lo.w;
        out[4] = hi.x; out[5] = hi.y; out[6] = hi.z; out[7] = hi.w;
    } else if constexpr (DT == FA_DTYPE_BF16) {
        const uint4 *p = reinterpret_cast<const uint4 *>(base);
        unpack_bf16x8(p[vec_idx], out);
    } else {
        const uint4 *p = reinterpret_cast<const uint4 *>(base);
        unpack_f16x8(p[vec_idx], out);
    }
}

template <int DT>
__device__ __forceinline__ void store_vec8(void *__restrict__ base, uint64_t vec_idx, const float in[8]) {
    if constexpr (DT == FA_DTYPE_F32) {
        float4 *p = reinterpret_cast<float4 *>(base);
        p[vec_idx * 2] = make_float4(in[0], in[1], in[2], in[3]);
        p[vec_idx * 2 + 1] = make_float4(in[4], in[5], in[6], in[7]);
    } else if constexpr (DT == FA_DTYPE_BF16) {
        uint4 *p = reinterpret_cast<uint4 *>(base);
        p[vec_idx] = pack_bf16x8(in);
    } else {
        uint4 *p = reinterpret_cast<uint4 *>(base);
        p[vec_idx] = pack_f16x8(in);
    }
}

__device__ __forceinline__ void unpack_bf16x4(uint2 v, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
#else
    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = __bfloat162float(p[k]);
#endif
}

__device__ __forceinline__ uint2 pack_bf16x4(const float in[4]) {
    uint2 res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 *p = reinterpret_cast<__nv_bfloat162 *>(&res);
    p[0] = __floats2bfloat162_rn(in[0], in[1]);
    p[1] = __floats2bfloat162_rn(in[2], in[3]);
#else
    __nv_bfloat16 *p = reinterpret_cast<__nv_bfloat16 *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = __float2bfloat16_rn(in[k]);
#endif
    return res;
}

__device__ __forceinline__ void unpack_f16x4(uint2 v, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    const __half2 *p = reinterpret_cast<const __half2 *>(&v);
    float2 f0 = __half22float2(p[0]);
    float2 f1 = __half22float2(p[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
#else
    const __half *p = reinterpret_cast<const __half *>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = __half2float(p[k]);
#endif
}

__device__ __forceinline__ uint2 pack_f16x4(const float in[4]) {
    uint2 res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    __half2 *p = reinterpret_cast<__half2 *>(&res);
    p[0] = __floats2half2_rn(in[0], in[1]);
    p[1] = __floats2half2_rn(in[2], in[3]);
#else
    __half *p = reinterpret_cast<__half *>(&res);
    #pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = __float2half_rn(in[k]);
#endif
    return res;
}

template <int DT>
__device__ __forceinline__ void load_vec4(const void *__restrict__ base, uint64_t vec_idx, float out[4]) {
    if constexpr (DT == FA_DTYPE_F32) {
        float4 v = reinterpret_cast<const float4 *>(base)[vec_idx];
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else if constexpr (DT == FA_DTYPE_BF16) {
        unpack_bf16x4(reinterpret_cast<const uint2 *>(base)[vec_idx], out);
    } else {
        unpack_f16x4(reinterpret_cast<const uint2 *>(base)[vec_idx], out);
    }
}

template <int DT>
__device__ __forceinline__ void store_vec4(void *__restrict__ base, uint64_t vec_idx, const float in[4]) {
    if constexpr (DT == FA_DTYPE_F32) {
        reinterpret_cast<float4 *>(base)[vec_idx] = make_float4(in[0], in[1], in[2], in[3]);
    } else if constexpr (DT == FA_DTYPE_BF16) {
        reinterpret_cast<uint2 *>(base)[vec_idx] = pack_bf16x4(in);
    } else {
        reinterpret_cast<uint2 *>(base)[vec_idx] = pack_f16x4(in);
    }
}

template <int DT>
__device__ __forceinline__ void load_vec4_stream(const void *__restrict__ base, uint64_t vec_idx, float out[4]) {
    if constexpr (DT == FA_DTYPE_F32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float4 v = __ldcs(&reinterpret_cast<const float4 *>(base)[vec_idx]);
#else
        float4 v = reinterpret_cast<const float4 *>(base)[vec_idx];
#endif
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else {
        load_vec4<DT>(base, vec_idx, out);
    }
}

template <int SRC_DT, int DST_DT, bool ACC>
__global__ void cast_contig_vec4_1shot_kernel(
    uint32_t n_vec,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const uint32_t v = blockIdx.x * 256u + threadIdx.x;
    if (v < n_vec) {
        float vals[4];
        load_vec4<SRC_DT>(src, v, vals);
        if constexpr (ACC) {
            float prev[4];
            load_vec4<DST_DT>(dst, v, prev);
            #pragma unroll
            for (int k = 0; k < 4; ++k) vals[k] = prev[k] + vals[k];
        }
        store_vec4<DST_DT>(dst, v, vals);
    }
}

// 100%-coalesced 4-element vectorized contiguous cast (float4=16B / uint2=8B per thread, zero stride-2 splits).
template <int SRC_DT, int DST_DT, bool ACC>
__global__ void cast_contig_vec4_kernel(
    uint64_t n,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t n_vec = n >> 2;

    for (uint64_t v = tid; v < n_vec; v += stride) {
        float vals[4];
        load_vec4<SRC_DT>(src, v, vals);
        if constexpr (ACC) {
            float prev[4];
            load_vec4<DST_DT>(dst, v, prev);
            #pragma unroll
            for (int k = 0; k < 4; ++k) vals[k] = prev[k] + vals[k];
        }
        store_vec4<DST_DT>(dst, v, vals);
    }
    const uint64_t tail_base = n_vec << 2;
    for (uint64_t i = tail_base + tid; i < n; i += stride) {
        float val = load_elem(src, static_cast<int64_t>(i), SRC_DT);
        if constexpr (ACC) {
            val = load_elem(dst, static_cast<int64_t>(i), DST_DT) + val;
        }
        store_elem(dst, static_cast<int64_t>(i), val, DST_DT);
    }
}

// 128-bit vectorized contiguous cast for 16-bit <-> 16-bit pairs (8 elements = 16B uint4 per thread).
template <int SRC_DT, int DST_DT, bool ACC>
__global__ void cast_contig_vec8_kernel(
    uint64_t n,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t n_vec = n >> 3;

    for (uint64_t v = tid; v < n_vec; v += stride) {
        float vals[8];
        load_vec8<SRC_DT>(src, v, vals);
        if constexpr (ACC) {
            float prev[8];
            load_vec8<DST_DT>(dst, v, prev);
            #pragma unroll
            for (int k = 0; k < 8; ++k) vals[k] = prev[k] + vals[k];
        }
        store_vec8<DST_DT>(dst, v, vals);
    }
    const uint64_t tail_base = n_vec << 3;
    for (uint64_t i = tail_base + tid; i < n; i += stride) {
        float val = load_elem(src, static_cast<int64_t>(i), SRC_DT);
        if constexpr (ACC) {
            val = load_elem(dst, static_cast<int64_t>(i), DST_DT) + val;
        }
        store_elem(dst, static_cast<int64_t>(i), val, DST_DT);
    }
}

// Unaligned contiguous fallback.
template <int SRC_DT, int DST_DT, bool ACC>
__global__ void cast_contig_scalar_kernel(
    uint64_t n,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        float val = load_elem(src, static_cast<int64_t>(i), SRC_DT);
        if constexpr (ACC) {
            val = load_elem(dst, static_cast<int64_t>(i), DST_DT) + val;
        }
        store_elem(dst, static_cast<int64_t>(i), val, DST_DT);
    }
}

// 128-bit vectorized inner-contiguous strided 16-bit copy/accumulate (e.g. [B, H, T, D] <-> [B, T, H, D]).
template <int DT, bool ACC>
__global__ void cast_strided_16b_inner_vec8_kernel(
    CastDims d,
    uint64_t inner_dim8,
    const uint64_t *__restrict__ metadata,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const auto sx = reinterpret_cast<const int64_t *>(metadata + d.rank);
    const auto sy = reinterpret_cast<const int64_t *>(metadata + 2 * d.rank);
    const uint4 *src8 = reinterpret_cast<const uint4 *>(src);
    uint4 *dst8 = reinterpret_cast<uint4 *>(dst);
    const uint64_t total8 = d.len >> 3;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const int64_t x0 = d.source_offset >> 3;
    const int64_t y0 = d.destination_offset >> 3;

    for (uint64_t i = tid; i < total8; i += stride) {
        const uint64_t inner = i % inner_dim8;
        uint64_t remaining = i / inner_dim8;
        int64_t x8 = x0 + static_cast<int64_t>(inner);
        int64_t y8 = y0 + static_cast<int64_t>(inner);
        for (int32_t axis = d.rank - 2; axis > 0; --axis) {
            const auto coord = static_cast<int64_t>(remaining % metadata[axis]);
            remaining /= metadata[axis];
            x8 += coord * (sx[axis] >> 3);
            y8 += coord * (sy[axis] >> 3);
        }
        x8 += static_cast<int64_t>(remaining) * (sx[0] >> 3);
        y8 += static_cast<int64_t>(remaining) * (sy[0] >> 3);
        if constexpr (!ACC) {
            dst8[y8] = src8[x8];
        } else {
            float sv[8], dv[8];
            if constexpr (DT == FA_DTYPE_BF16) {
                unpack_bf16x8(src8[x8], sv);
                unpack_bf16x8(dst8[y8], dv);
            } else {
                unpack_f16x8(src8[x8], sv);
                unpack_f16x8(dst8[y8], dv);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) dv[k] += sv[k];
            if constexpr (DT == FA_DTYPE_BF16) {
                dst8[y8] = pack_bf16x8(dv);
            } else {
                dst8[y8] = pack_f16x8(dv);
            }
        }
    }
}

// General arbitrary-rank signed-stride cast (CUDA Graph capture safe).
template <int SRC_DT, int DST_DT, bool ACC>
__global__ void cast_strided_kernel(
    CastDims d,
    const uint64_t *__restrict__ metadata,
    const void *__restrict__ src,
    void *__restrict__ dst)
{
    const auto sx = reinterpret_cast<const int64_t *>(metadata + d.rank);
    const auto sy = reinterpret_cast<const int64_t *>(metadata + 2 * d.rank);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;

    for (uint64_t i = tid; i < d.len; i += stride) {
        uint64_t remaining = i;
        int64_t x = d.source_offset;
        int64_t y = d.destination_offset;
        for (int32_t axis = d.rank - 1; axis > 0; --axis) {
            const auto coord = static_cast<int64_t>(remaining % metadata[axis]);
            remaining /= metadata[axis];
            x += coord * sx[axis];
            y += coord * sy[axis];
        }
        if (d.rank) {
            x += static_cast<int64_t>(remaining) * sx[0];
            y += static_cast<int64_t>(remaining) * sy[0];
        }
        float val = load_elem(src, x, SRC_DT);
        if constexpr (ACC) {
            val = load_elem(dst, y, DST_DT) + val;
        }
        store_elem(dst, y, val, DST_DT);
    }
}

inline size_t dtype_bytes(int32_t dt) {
    return (dt == FA_DTYPE_F32) ? 4 : 2;
}

template <int SRC_DT, int DST_DT, bool ACC>
int launch_cast_typed(const CastPlan *p, const void *src, void *dst) {
    const auto d = p->dims;
    cudaStream_t stream = p->ctx->stream;
    if (d.contiguous) {
        const size_t sb = dtype_bytes(SRC_DT);
        const size_t db = dtype_bytes(DST_DT);
        const auto *src_p = reinterpret_cast<const uint8_t *>(src) + d.source_offset * static_cast<int64_t>(sb);
        auto *dst_p = reinterpret_cast<uint8_t *>(dst) + d.destination_offset * static_cast<int64_t>(db);
        if constexpr (SRC_DT == DST_DT && !ACC) {
            return rt(cudaMemcpyAsync(dst_p, src_p, static_cast<size_t>(d.len) * sb, cudaMemcpyDeviceToDevice, stream));
        }
        if constexpr (SRC_DT != FA_DTYPE_F32 && DST_DT != FA_DTYPE_F32) {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(src_p) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u);
            if (aligned16 && d.len >= 8) {
                const uint64_t n_vec = d.len >> 3;
                const unsigned blocks = static_cast<unsigned>(std::min((n_vec + 255) / 256, uint64_t{65535}));
                cast_contig_vec8_kernel<SRC_DT, DST_DT, ACC><<<blocks, 256, 0, stream>>>(d.len, src_p, dst_p);
            } else {
                const unsigned blocks = static_cast<unsigned>(std::min((d.len + 255) / 256, uint64_t{65535}));
                cast_contig_scalar_kernel<SRC_DT, DST_DT, ACC><<<blocks, 256, 0, stream>>>(d.len, src_p, dst_p);
            }
        } else {
            const uintptr_t src_mask = (SRC_DT == FA_DTYPE_F32) ? 15u : 7u;
            const uintptr_t dst_mask = (DST_DT == FA_DTYPE_F32) ? 15u : 7u;
            const bool aligned = ((reinterpret_cast<uintptr_t>(src_p) & src_mask) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(dst_p) & dst_mask) == 0u);
            if (aligned && d.len >= 4) {
                const uint64_t n_vec = d.len >> 2;
                const uint64_t full_blocks = (n_vec + 255) / 256;
                if ((d.len & 3ULL) == 0ULL && full_blocks <= 65535ULL) {
                    cast_contig_vec4_1shot_kernel<SRC_DT, DST_DT, ACC><<<static_cast<unsigned>(full_blocks), 256, 0, stream>>>(
                        static_cast<uint32_t>(n_vec), src_p, dst_p);
                } else {
                    const unsigned blocks = static_cast<unsigned>(std::min(full_blocks, uint64_t{65535}));
                    cast_contig_vec4_kernel<SRC_DT, DST_DT, ACC><<<blocks, 256, 0, stream>>>(d.len, src_p, dst_p);
                }
            } else {
                const unsigned blocks = static_cast<unsigned>(std::min((d.len + 255) / 256, uint64_t{65535}));
                cast_contig_scalar_kernel<SRC_DT, DST_DT, ACC><<<blocks, 256, 0, stream>>>(d.len, src_p, dst_p);
            }
        }
        return rt(cudaGetLastError());
    }
    if constexpr ((SRC_DT == FA_DTYPE_BF16 && DST_DT == FA_DTYPE_BF16) ||
                  (SRC_DT == FA_DTYPE_F16 && DST_DT == FA_DTYPE_F16)) {
        if (p->inner_vec8 &&
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            const uint64_t total8 = d.len >> 3;
            const unsigned blocks = static_cast<unsigned>(std::min((total8 + 255) / 256, uint64_t{65535}));
            cast_strided_16b_inner_vec8_kernel<SRC_DT, ACC><<<blocks, 256, 0, stream>>>(
                d, p->inner_dim8, p->metadata, src, dst);
            return rt(cudaGetLastError());
        }
    }
    const unsigned blocks = static_cast<unsigned>(std::min((d.len + 255) / 256, uint64_t{65535}));
    cast_strided_kernel<SRC_DT, DST_DT, ACC><<<blocks, 256, 0, stream>>>(d, p->metadata, src, dst);
    return rt(cudaGetLastError());
}

template <int SRC_DT, int DST_DT>
int dispatch_acc(const CastPlan *p, const void *src, void *dst, int32_t acc) {
    if (acc) return launch_cast_typed<SRC_DT, DST_DT, true>(p, src, dst);
    return launch_cast_typed<SRC_DT, DST_DT, false>(p, src, dst);
}

template <int DT>
__global__ void typed_sgd_vec4_kernel(
    uint64_t n,
    void *__restrict__ param,
    const void *__restrict__ grad,
    float rate)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t n_vec = n >> 2;

    for (uint64_t v = tid; v < n_vec; v += stride) {
        float pv[4], gv[4];
        load_vec4<DT>(param, v, pv);
        load_vec4<DT>(grad, v, gv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) pv[k] -= rate * gv[k];
        store_vec4<DT>(param, v, pv);
    }
    const uint64_t tail_base = n_vec << 2;
    for (uint64_t i = tail_base + tid; i < n; i += stride) {
        float p = load_elem(param, static_cast<int64_t>(i), DT);
        float g = load_elem(grad, static_cast<int64_t>(i), DT);
        store_elem(param, static_cast<int64_t>(i), p - rate * g, DT);
    }
}

template <int DT>
__global__ void typed_sgd_vec8_kernel(
    uint64_t n,
    void *__restrict__ param,
    const void *__restrict__ grad,
    float rate)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t n_vec = n >> 3;

    for (uint64_t v = tid; v < n_vec; v += stride) {
        float pv[8], gv[8];
        load_vec8<DT>(param, v, pv);
        load_vec8<DT>(grad, v, gv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) pv[k] -= rate * gv[k];
        store_vec8<DT>(param, v, pv);
    }
    const uint64_t tail_base = n_vec << 3;
    for (uint64_t i = tail_base + tid; i < n; i += stride) {
        float p = load_elem(param, static_cast<int64_t>(i), DT);
        float g = load_elem(grad, static_cast<int64_t>(i), DT);
        store_elem(param, static_cast<int64_t>(i), p - rate * g, DT);
    }
}

template <int DT>
__global__ void typed_sgd_scalar_kernel(
    uint64_t n,
    void *__restrict__ param,
    const void *__restrict__ grad,
    float rate)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        float p = load_elem(param, static_cast<int64_t>(i), DT);
        float g = load_elem(grad, static_cast<int64_t>(i), DT);
        store_elem(param, static_cast<int64_t>(i), p - rate * g, DT);
    }
}

inline bool valid_dtype(int32_t dt) {
    return dt == FA_DTYPE_F32 || dt == FA_DTYPE_BF16 || dt == FA_DTYPE_F16;
}

} // namespace

#define TRY_CAST(expr) do { const int code = (expr); if (code) return code; } while (0)

extern "C" int fa_cuda_cast_create(
    Context *ctx,
    CastDims d,
    int32_t src_dtype,
    int32_t dst_dtype,
    const uint64_t *dims,
    const int64_t *sx,
    const int64_t *sy,
    size_t *workspace,
    void **out)
{
    if (!valid_dtype(src_dtype) || !valid_dtype(dst_dtype) ||
        d.rank < 0 || d.rank > 63 ||
        (d.contiguous != 0 && d.contiguous != 1) ||
        (!d.contiguous && d.len && d.rank == 0)) {
        return rt(cudaErrorInvalidValue);
    }
    TRY_CAST(activate(ctx));
    auto p = std::unique_ptr<CastPlan>(new (std::nothrow) CastPlan(ctx, d, src_dtype, dst_dtype));
    if (!p) return 1002;
    *workspace = 0;
    if (d.len && !d.contiguous) {
        const size_t bytes = static_cast<size_t>(d.rank) * sizeof(uint64_t);
        TRY_CAST(rt(cudaMalloc(&p->metadata, 3 * bytes)));
        TRY_CAST(rt(cudaMemcpyAsync(p->metadata, dims, bytes, cudaMemcpyHostToDevice, ctx->stream)));
        TRY_CAST(rt(cudaMemcpyAsync(p->metadata + d.rank, sx, bytes, cudaMemcpyHostToDevice, ctx->stream)));
        TRY_CAST(rt(cudaMemcpyAsync(p->metadata + 2 * d.rank, sy, bytes, cudaMemcpyHostToDevice, ctx->stream)));
        TRY_CAST(rt(cudaStreamSynchronize(ctx->stream)));
        *workspace = 3 * bytes;
        if (((src_dtype == FA_DTYPE_BF16 && dst_dtype == FA_DTYPE_BF16) ||
             (src_dtype == FA_DTYPE_F16 && dst_dtype == FA_DTYPE_F16)) &&
            d.rank >= 2 &&
            sx[d.rank - 1] == 1 && sy[d.rank - 1] == 1 &&
            dims[d.rank - 1] >= 8 && (dims[d.rank - 1] & 7ULL) == 0ULL &&
            (d.source_offset & 7LL) == 0LL && (d.destination_offset & 7LL) == 0LL) {
            bool outer_aligned = true;
            for (int32_t axis = 0; axis < d.rank - 1; ++axis) {
                if ((sx[axis] & 7LL) != 0LL || (sy[axis] & 7LL) != 0LL) {
                    outer_aligned = false;
                    break;
                }
            }
            if (outer_aligned) {
                p->inner_vec8 = true;
                p->inner_dim8 = dims[d.rank - 1] >> 3;
            }
        }
    }
    *out = p.release();
    return 0;
}

extern "C" int fa_cuda_cast_run(const void *plan_ptr, const void *src, void *dst, int32_t accumulate) {
    const auto *p = reinterpret_cast<const CastPlan *>(plan_ptr);
    if (!p->dims.len) return 0;
    TRY_CAST(activate(p->ctx));
    const int pair = p->src_dtype * 3 + p->dst_dtype;
    switch (pair) {
        case 0: return dispatch_acc<FA_DTYPE_F32,  FA_DTYPE_F32 >(p, src, dst, accumulate);
        case 1: return dispatch_acc<FA_DTYPE_F32,  FA_DTYPE_BF16>(p, src, dst, accumulate);
        case 2: return dispatch_acc<FA_DTYPE_F32,  FA_DTYPE_F16 >(p, src, dst, accumulate);
        case 3: return dispatch_acc<FA_DTYPE_BF16, FA_DTYPE_F32 >(p, src, dst, accumulate);
        case 4: return dispatch_acc<FA_DTYPE_BF16, FA_DTYPE_BF16>(p, src, dst, accumulate);
        case 5: return dispatch_acc<FA_DTYPE_BF16, FA_DTYPE_F16 >(p, src, dst, accumulate);
        case 6: return dispatch_acc<FA_DTYPE_F16,  FA_DTYPE_F32 >(p, src, dst, accumulate);
        case 7: return dispatch_acc<FA_DTYPE_F16,  FA_DTYPE_BF16>(p, src, dst, accumulate);
        case 8: return dispatch_acc<FA_DTYPE_F16,  FA_DTYPE_F16 >(p, src, dst, accumulate);
        default: return rt(cudaErrorInvalidValue);
    }
}

extern "C" void fa_cuda_cast_destroy(void *plan_ptr) {
    delete reinterpret_cast<CastPlan *>(plan_ptr);
}

extern "C" int fa_cuda_typed_clear(Context *ctx, int32_t dtype, uint64_t n, void *dst) {
    if (!valid_dtype(dtype)) return rt(cudaErrorInvalidValue);
    if (!n) return 0;
    TRY_CAST(activate(ctx));
    return rt(cudaMemsetAsync(dst, 0, static_cast<size_t>(n) * dtype_bytes(dtype), ctx->stream));
}

extern "C" int fa_cuda_typed_sgd(
    Context *ctx,
    int32_t dtype,
    uint64_t n,
    void *param,
    const void *grad,
    float rate)
{
    if (!valid_dtype(dtype)) return rt(cudaErrorInvalidValue);
    if (!n) return 0;
    TRY_CAST(activate(ctx));
    if (dtype == FA_DTYPE_F32) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(param) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(grad) & 15u) == 0u) &&
                               (n >= 4);
        if (aligned16) {
            const uint64_t n_vec = n >> 2;
            const unsigned blocks = static_cast<unsigned>(std::min((n_vec + 255) / 256, uint64_t{65535}));
            typed_sgd_vec4_kernel<FA_DTYPE_F32><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        } else {
            const unsigned blocks = static_cast<unsigned>(std::min((n + 255) / 256, uint64_t{65535}));
            typed_sgd_scalar_kernel<FA_DTYPE_F32><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        }
        return rt(cudaGetLastError());
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(param) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(grad) & 15u) == 0u) &&
                           (n >= 8);
    if (aligned16) {
        const uint64_t n_vec = n >> 3;
        const unsigned blocks = static_cast<unsigned>(std::min((n_vec + 255) / 256, uint64_t{65535}));
        if (dtype == FA_DTYPE_BF16) {
            typed_sgd_vec8_kernel<FA_DTYPE_BF16><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        } else {
            typed_sgd_vec8_kernel<FA_DTYPE_F16><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        }
    } else {
        const unsigned blocks = static_cast<unsigned>(std::min((n + 255) / 256, uint64_t{65535}));
        if (dtype == FA_DTYPE_BF16) {
            typed_sgd_scalar_kernel<FA_DTYPE_BF16><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        } else {
            typed_sgd_scalar_kernel<FA_DTYPE_F16><<<blocks, 256, 0, ctx->stream>>>(n, param, grad, rate);
        }
    }
    return rt(cudaGetLastError());
}

namespace {

constexpr int FA_SGD_BATCH_MAX = 8;

struct FaTypedSgdBatchArgs {
    void *params[FA_SGD_BATCH_MAX];
    const void *grads[FA_SGD_BATCH_MAX];
    uint64_t lens[FA_SGD_BATCH_MAX];
    uint64_t block_offsets[FA_SGD_BATCH_MAX + 1];
    int count;
};

template <int DT>
__global__ void typed_sgd_batch_vec_kernel(FaTypedSgdBatchArgs args, float rate) {
    const uint64_t blk = blockIdx.x;
    int t = 0;
    while (t + 1 < args.count && blk >= args.block_offsets[t + 1]) ++t;
    const uint64_t local_blk = blk - args.block_offsets[t];
    const uint64_t n = args.lens[t];
    void *param = args.params[t];
    const void *grad = args.grads[t];
    const uint64_t blocks_for_t = args.block_offsets[t + 1] - args.block_offsets[t];
    const uint64_t stride = blocks_for_t * static_cast<uint64_t>(blockDim.x);
    const uint64_t tid = local_blk * static_cast<uint64_t>(blockDim.x) + threadIdx.x;

    if constexpr (DT == FA_DTYPE_F32) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(param) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(grad) & 15u) == 0u) &&
                               (n >= 4);
        if (aligned16) {
            const uint64_t n_vec = n >> 2;
            for (uint64_t v = tid; v < n_vec; v += stride) {
                float p[4], g[4];
                load_vec4<FA_DTYPE_F32>(param, v, p);
                load_vec4_stream<FA_DTYPE_F32>(grad, v, g);
                #pragma unroll
                for (int k = 0; k < 4; ++k) p[k] = __fsub_rn(p[k], __fmul_rn(rate, g[k]));
                store_vec4<FA_DTYPE_F32>(param, v, p);
            }
            const uint64_t tail_base = n_vec << 2;
            for (uint64_t i = tail_base + tid; i < n; i += stride) {
                float p = load_elem(param, static_cast<int64_t>(i), FA_DTYPE_F32);
                float g = load_elem(grad, static_cast<int64_t>(i), FA_DTYPE_F32);
                store_elem(param, static_cast<int64_t>(i), __fsub_rn(p, __fmul_rn(rate, g)), FA_DTYPE_F32);
            }
            return;
        }
    } else {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(param) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(grad) & 15u) == 0u) &&
                               (n >= 8);
        if (aligned16) {
            const uint64_t n_vec = n >> 3;
            for (uint64_t v = tid; v < n_vec; v += stride) {
                float p[8], g[8];
                load_vec8<DT>(param, v, p);
                load_vec8<DT>(grad, v, g);
                #pragma unroll
                for (int k = 0; k < 8; ++k) p[k] = __fsub_rn(p[k], __fmul_rn(rate, g[k]));
                store_vec8<DT>(param, v, p);
            }
            const uint64_t tail_base = n_vec << 3;
            for (uint64_t i = tail_base + tid; i < n; i += stride) {
                float p = load_elem(param, static_cast<int64_t>(i), DT);
                float g = load_elem(grad, static_cast<int64_t>(i), DT);
                store_elem(param, static_cast<int64_t>(i), __fsub_rn(p, __fmul_rn(rate, g)), DT);
            }
            return;
        }
    }
    for (uint64_t i = tid; i < n; i += stride) {
        float p = load_elem(param, static_cast<int64_t>(i), DT);
        float g = load_elem(grad, static_cast<int64_t>(i), DT);
        store_elem(param, static_cast<int64_t>(i), __fsub_rn(p, __fmul_rn(rate, g)), DT);
    }
}

} // namespace

extern "C" int fa_cuda_typed_sgd_batch(
    Context *ctx,
    int32_t dtype,
    int32_t count,
    void *const *params,
    const void *const *grads,
    const uint64_t *lens,
    float rate)
{
    if (!valid_dtype(dtype) || count < 0 || count > FA_SGD_BATCH_MAX) {
        return rt(cudaErrorInvalidValue);
    }
    if (count == 0) return 0;
    TRY_CAST(activate(ctx));
    FaTypedSgdBatchArgs args{};
    const uint64_t vshift = (dtype == FA_DTYPE_F32) ? 2ULL : 3ULL;
    uint64_t total_blocks = 0;
    int active = 0;
    for (int i = 0; i < count; ++i) {
        if (lens[i] == 0) continue;
        args.params[active] = params[i];
        args.grads[active] = grads[i];
        args.lens[active] = lens[i];
        args.block_offsets[active] = total_blocks;
        const uint64_t work = std::max<uint64_t>(lens[i] >> vshift, 1ULL);
        const uint64_t blks = std::min<uint64_t>((work + 255ULL) / 256ULL, 4096ULL);
        total_blocks += blks;
        ++active;
    }
    if (active == 0) return 0;
    args.count = active;
    args.block_offsets[active] = total_blocks;
    if (dtype == FA_DTYPE_F32) {
        typed_sgd_batch_vec_kernel<FA_DTYPE_F32><<<static_cast<unsigned>(total_blocks), 256, 0, ctx->stream>>>(args, rate);
    } else if (dtype == FA_DTYPE_BF16) {
        typed_sgd_batch_vec_kernel<FA_DTYPE_BF16><<<static_cast<unsigned>(total_blocks), 256, 0, ctx->stream>>>(args, rate);
    } else {
        typed_sgd_batch_vec_kernel<FA_DTYPE_F16><<<static_cast<unsigned>(total_blocks), 256, 0, ctx->stream>>>(args, rate);
    }
    return rt(cudaGetLastError());
}
