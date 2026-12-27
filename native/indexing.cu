#include "indexing.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <new>
#include <type_traits>

namespace {

// ---------------------------------------------------------------------------
// Conversion & Vector Packing Helpers
// ---------------------------------------------------------------------------

template <typename ValT>
__device__ __forceinline__ float val_to_f32(ValT v);

template <>
__device__ __forceinline__ float val_to_f32<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ float val_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float val_to_f32<__half>(__half v) {
    return __half2float(v);
}

template <typename ValT>
__device__ __forceinline__ ValT f32_to_val(float v);

template <>
__device__ __forceinline__ float f32_to_val<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_val<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half f32_to_val<__half>(float v) {
    return __float2half(v);
}

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx(const IdxT *ptr, uint64_t i);

template <>
__device__ __forceinline__ int64_t load_idx<int64_t>(const int64_t *ptr, uint64_t i) {
    return ptr[i];
}
template <>
__device__ __forceinline__ int64_t load_idx<uint32_t>(const uint32_t *ptr, uint64_t i) {
    return static_cast<int64_t>(ptr[i]);
}

template <typename ValT, typename VecT, int VLEN>
__device__ __forceinline__ void vec_to_f32(VecT v, float out[VLEN]);

template <typename ValT, typename VecT, int VLEN>
__device__ __forceinline__ VecT f32_to_vec(const float in[VLEN]);

// Scalar VLEN = 1
template <>
__device__ __forceinline__ void vec_to_f32<float, float, 1>(float v, float out[1]) {
    out[0] = v;
}
template <>
__device__ __forceinline__ float f32_to_vec<float, float, 1>(const float in[1]) {
    return in[0];
}
template <>
__device__ __forceinline__ void vec_to_f32<__nv_bfloat16, __nv_bfloat16, 1>(
    __nv_bfloat16 v, float out[1]) {
    out[0] = __bfloat162float(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_vec<__nv_bfloat16, __nv_bfloat16, 1>(
    const float in[1]) {
    return __float2bfloat16(in[0]);
}
template <>
__device__ __forceinline__ void vec_to_f32<__half, __half, 1>(__half v, float out[1]) {
    out[0] = __half2float(v);
}
template <>
__device__ __forceinline__ __half f32_to_vec<__half, __half, 1>(const float in[1]) {
    return __float2half(in[0]);
}

// 64-bit float2 (VLEN = 2)
template <>
__device__ __forceinline__ void vec_to_f32<float, float2, 2>(float2 v, float out[2]) {
    out[0] = v.x;
    out[1] = v.y;
}
template <>
__device__ __forceinline__ float2 f32_to_vec<float, float2, 2>(const float in[2]) {
    return make_float2(in[0], in[1]);
}

// 64-bit uint2 -> 4 x __nv_bfloat16 (VLEN = 4)
template <>
__device__ __forceinline__ void vec_to_f32<__nv_bfloat16, uint2, 4>(uint2 v, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.y));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
#else
    union {
        uint2 u;
        __nv_bfloat16 h[4];
    } p;
    p.u = v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __bfloat162float(p.h[i]);
    }
#endif
}
template <>
__device__ __forceinline__ uint2 f32_to_vec<__nv_bfloat16, uint2, 4>(const float in[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
    return make_uint2(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1));
#else
    union {
        uint2 u;
        __nv_bfloat16 h[4];
    } p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p.h[i] = __float2bfloat16(in[i]);
    }
    return p.u;
#endif
}

// 64-bit uint2 -> 4 x __half (VLEN = 4)
template <>
__device__ __forceinline__ void vec_to_f32<__half, uint2, 4>(uint2 v, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&v.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&v.y));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
#else
    union {
        uint2 u;
        __half h[4];
    } p;
    p.u = v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __half2float(p.h[i]);
    }
#endif
}
template <>
__device__ __forceinline__ uint2 f32_to_vec<__half, uint2, 4>(const float in[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    __half2 h0 = __floats2half2_rn(in[0], in[1]);
    __half2 h1 = __floats2half2_rn(in[2], in[3]);
    return make_uint2(
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1));
#else
    union {
        uint2 u;
        __half h[4];
    } p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p.h[i] = __float2half(in[i]);
    }
    return p.u;
#endif
}

// 128-bit float4 (VLEN = 4)
template <>
__device__ __forceinline__ void vec_to_f32<float, float4, 4>(float4 v, float out[4]) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}
template <>
__device__ __forceinline__ float4 f32_to_vec<float, float4, 4>(const float in[4]) {
    return make_float4(in[0], in[1], in[2], in[3]);
}

// 128-bit uint4 -> 8 x __nv_bfloat16 (VLEN = 8)
template <>
__device__ __forceinline__ void vec_to_f32<__nv_bfloat16, uint4, 8>(uint4 v, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
#else
    union {
        uint4 u;
        __nv_bfloat16 h[8];
    } p;
    p.u = v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __bfloat162float(p.h[i]);
    }
#endif
}
template <>
__device__ __forceinline__ uint4 f32_to_vec<__nv_bfloat16, uint4, 8>(const float in[8]) {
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
    union {
        uint4 u;
        __nv_bfloat16 h[8];
    } p;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p.h[i] = __float2bfloat16(in[i]);
    }
    return p.u;
#endif
}

// 128-bit uint4 -> 8 x __half (VLEN = 8)
template <>
__device__ __forceinline__ void vec_to_f32<__half, uint4, 8>(uint4 v, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&v.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&v.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&v.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&v.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
#else
    union {
        uint4 u;
        __half h[8];
    } p;
    p.u = v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __half2float(p.h[i]);
    }
#endif
}
template <>
__device__ __forceinline__ uint4 f32_to_vec<__half, uint4, 8>(const float in[8]) {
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
    union {
        uint4 u;
        __half h[8];
    } p;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p.h[i] = __float2half(in[i]);
    }
    return p.u;
#endif
}

struct FaFloatAdd {
    __device__ __forceinline__ float operator()(const float &a, const float &b) const {
        return a + b;
    }
};

static inline size_t align_up(size_t offset, size_t alignment) {
    return (offset + alignment - 1) & ~(alignment - 1);
}

static inline int key_end_bit(uint64_t max_key) {
    int bits = 0;
    uint64_t v = max_key;
    while (v > 0) {
        bits++;
        v >>= 1;
    }
    if (bits < 1) bits = 1;
    if (bits > 32) bits = 32;
    return bits;
}

static inline size_t val_elem_bytes(int val_dtype) {
    return val_dtype == FA_IDX_VAL_F32 ? sizeof(float) : sizeof(uint16_t);
}

static inline uint32_t embed_bwd_split_n_chunks(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t row_bytes,
    uint64_t inner) {
    if (outer != 1ULL || axis_dim == 0 || axis_dim > 2048ULL ||
        num_indices < 2048ULL || (row_bytes != 256ULL && row_bytes != 512ULL)) {
        return 1u;
    }
    uint32_t s = (num_indices >= 4096ULL) ? 8u : 4u;
    constexpr uint64_t MAX_PARTIAL_BYTES = 8ULL << 20;
    while (s > 1u &&
           static_cast<uint64_t>(s) * axis_dim * inner * sizeof(float) > MAX_PARTIAL_BYTES) {
        s >>= 1;
    }
    return s;
}

__host__ __device__ __forceinline__ bool is_aligned_8(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0;
}

__host__ __device__ __forceinline__ bool is_aligned_16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

// ---------------------------------------------------------------------------
// 1. IndexSelect / Embedding Forward Kernels (Zero-Division Vectorized)
// ---------------------------------------------------------------------------

template <typename VecT, typename IdxT, int LANES>
__global__ void index_select_fwd_subwarp_kernel(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const VecT *__restrict__ src,
    const IdxT *__restrict__ indices,
    VecT *__restrict__ dst) {
    constexpr uint32_t ROWS_PER_BLOCK = 256 / LANES;
    uint32_t local_row = threadIdx.x / LANES;
    uint32_t lane = threadIdx.x & (LANES - 1);
    uint64_t total_rows = outer * num_indices;
    uint64_t row_id = (uint64_t)blockIdx.x * ROWS_PER_BLOCK + local_row;
    uint64_t stride_rows = (uint64_t)gridDim.x * ROWS_PER_BLOCK;

    for (; row_id < total_rows; row_id += stride_rows) {
        uint64_t o = (outer == 1) ? 0 : (row_id / num_indices);
        uint64_t ki = (outer == 1) ? row_id : (row_id - o * num_indices);
        int64_t tok = load_idx(indices, ki);
        if (lane < inner_vec && (uint64_t)tok < axis_dim) {
            uint64_t src_off = (o * axis_dim + (uint64_t)tok) * inner_vec + lane;
            uint64_t dst_off = row_id * inner_vec + lane;
            dst[dst_off] = src[src_off];
        }
    }
}

template <typename VecT, typename IdxT>
__global__ void index_select_fwd_wide_kernel(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const VecT *__restrict__ src,
    const IdxT *__restrict__ indices,
    VecT *__restrict__ dst) {
    uint64_t total_rows = outer * num_indices;
    for (uint64_t row_id = blockIdx.x; row_id < total_rows; row_id += gridDim.x) {
        uint64_t o = (outer == 1) ? 0 : (row_id / num_indices);
        uint64_t ki = (outer == 1) ? row_id : (row_id - o * num_indices);
        int64_t tok = load_idx(indices, ki);
        if ((uint64_t)tok >= axis_dim) continue;
        const VecT *srow = src + (o * axis_dim + (uint64_t)tok) * inner_vec;
        VecT *drow = dst + row_id * inner_vec;
        for (uint64_t col = threadIdx.x; col < inner_vec; col += blockDim.x) {
            drow[col] = srow[col];
        }
    }
}

template <typename ValT, typename IdxT>
__global__ void index_select_fwd_inner1_kernel(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    const ValT *__restrict__ src,
    const IdxT *__restrict__ indices,
    ValT *__restrict__ dst) {
    uint64_t total = outer * num_indices;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        uint64_t o = (outer == 1) ? 0 : (idx / num_indices);
        uint64_t ki = (outer == 1) ? idx : (idx - o * num_indices);
        int64_t tok = load_idx(indices, ki);
        if ((uint64_t)tok < axis_dim) {
            dst[idx] = src[o * axis_dim + (uint64_t)tok];
        }
    }
}

template <typename VecT, typename IdxT>
static int launch_index_select_fwd_vec(
    cudaStream_t stream,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const VecT *src,
    const IdxT *indices,
    VecT *dst) {
    uint64_t total_rows = outer * num_indices;
    if (inner_vec <= 8) {
        constexpr uint32_t LANES = 8;
        constexpr uint32_t RPB = 256 / LANES;
        uint32_t blocks = (uint32_t)std::min<uint64_t>((total_rows + RPB - 1) / RPB, 65535ULL);
        index_select_fwd_subwarp_kernel<VecT, IdxT, LANES><<<blocks, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, src, indices, dst);
    } else if (inner_vec <= 16) {
        constexpr uint32_t LANES = 16;
        constexpr uint32_t RPB = 256 / LANES;
        uint32_t blocks = (uint32_t)std::min<uint64_t>((total_rows + RPB - 1) / RPB, 65535ULL);
        index_select_fwd_subwarp_kernel<VecT, IdxT, LANES><<<blocks, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, src, indices, dst);
    } else if (inner_vec <= 32) {
        constexpr uint32_t LANES = 32;
        constexpr uint32_t RPB = 256 / LANES;
        uint32_t blocks = (uint32_t)std::min<uint64_t>((total_rows + RPB - 1) / RPB, 65535ULL);
        index_select_fwd_subwarp_kernel<VecT, IdxT, LANES><<<blocks, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, src, indices, dst);
    } else {
        uint32_t threads = inner_vec <= 64 ? 64u : (inner_vec <= 128 ? 128u : 256u);
        uint32_t blocks = (uint32_t)std::min<uint64_t>(total_rows, 65535ULL);
        index_select_fwd_wide_kernel<VecT, IdxT><<<blocks, threads, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, src, indices, dst);
    }
    return rt(cudaGetLastError());
}

template <typename ValT, typename IdxT>
static int dispatch_index_select_fwd(
    cudaStream_t stream,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner,
    const void *src_raw,
    const void *idx_raw,
    void *dst_raw) {
    const ValT *src = static_cast<const ValT *>(src_raw);
    const IdxT *indices = static_cast<const IdxT *>(idx_raw);
    ValT *dst = static_cast<ValT *>(dst_raw);
    if (inner == 1) {
        uint64_t total = outer * num_indices;
        uint32_t blocks = (uint32_t)std::min<uint64_t>((total + 255) / 256, 65535ULL);
        index_select_fwd_inner1_kernel<ValT, IdxT><<<blocks, 256, 0, stream>>>(
            outer, axis_dim, num_indices, src, indices, dst);
        return rt(cudaGetLastError());
    }
    if constexpr (sizeof(ValT) == 4) {
        if ((inner & 3ULL) == 0 && is_aligned_16(src_raw) && is_aligned_16(dst_raw)) {
            return launch_index_select_fwd_vec<float4, IdxT>(
                stream,
                outer,
                axis_dim,
                num_indices,
                inner >> 2,
                reinterpret_cast<const float4 *>(src_raw),
                indices,
                reinterpret_cast<float4 *>(dst_raw));
        }
    } else {
        if ((inner & 7ULL) == 0 && is_aligned_16(src_raw) && is_aligned_16(dst_raw)) {
            return launch_index_select_fwd_vec<uint4, IdxT>(
                stream,
                outer,
                axis_dim,
                num_indices,
                inner >> 3,
                reinterpret_cast<const uint4 *>(src_raw),
                indices,
                reinterpret_cast<uint4 *>(dst_raw));
        }
    }
    return launch_index_select_fwd_vec<ValT, IdxT>(
        stream, outer, axis_dim, num_indices, inner, src, indices, dst);
}

// ---------------------------------------------------------------------------
// 2. Zero-Atomic Deterministic Embedding / IndexSelect Backward (CUB Pipeline)
// ---------------------------------------------------------------------------

template <typename IdxT>
__global__ void prepare_row_keys_kernel(
    uint32_t num_indices,
    uint64_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    uint32_t *__restrict__ keys_in,
    uint32_t *__restrict__ vals_in) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < num_indices; pos += stride) {
        int64_t tok = load_idx(indices, pos);
        uint32_t key = static_cast<uint32_t>(axis_dim); // sentinel for padding or OOB
        if ((uint64_t)tok < axis_dim && (!has_padding_idx || tok != padding_idx)) {
            key = static_cast<uint32_t>(tok);
        }
        keys_in[pos] = key;
        vals_in[pos] = pos;
    }
}

// Exact ascending warp-level bitonic sort for <= 32 uint32_t positions in registers.
__device__ __forceinline__ uint32_t warp_bitonic_merge_32(uint32_t val, unsigned lane) {
    #pragma unroll
    for (unsigned j = 16u; j > 0u; j >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, val, j);
        const bool upper = (lane & j) != 0u;
        val = upper ? (val > other ? val : other) : (val < other ? val : other);
    }
    return val;
}

__device__ __forceinline__ uint32_t warp_bitonic_sort_32(uint32_t val, unsigned lane) {
    #pragma unroll
    for (unsigned k = 2u; k <= 32u; k <<= 1) {
        const bool asc = (lane & k) == 0u;
        #pragma unroll
        for (unsigned j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, val, j);
            const bool upper = (lane & j) != 0u;
            const bool take_max = (asc == upper);
            val = take_max ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    return val;
}

// Register-only 64-element warp bitonic sort (0 SMEM, 0 bank conflicts).
__device__ __forceinline__ void warp_bitonic_sort_64(
    uint32_t &v0, uint32_t &v1, unsigned lane) {
    v0 = warp_bitonic_sort_32(v0, lane);
    const uint32_t s1 = warp_bitonic_sort_32(v1, lane);
    const uint32_t d1 = __shfl_sync(0xffffffffu, s1, 31u - lane);
    const uint32_t lo = v0 < d1 ? v0 : d1;
    const uint32_t hi = v0 > d1 ? v0 : d1;
    v0 = warp_bitonic_merge_32(lo, lane);
    v1 = warp_bitonic_merge_32(hi, lane);
}

// Register-only 128-element warp bitonic sort (4 regs/lane, 0 SMEM, 0 bank conflicts).
__device__ __forceinline__ void warp_bitonic_sort_128(
    uint32_t &v0, uint32_t &v1, uint32_t &v2, uint32_t &v3, unsigned lane) {
    warp_bitonic_sort_64(v0, v1, lane);
    warp_bitonic_sort_64(v2, v3, lane);
    const uint32_t d0 = __shfl_sync(0xffffffffu, v3, 31u - lane);
    const uint32_t d1 = __shfl_sync(0xffffffffu, v2, 31u - lane);
    const uint32_t a0 = v0 < d0 ? v0 : d0;
    const uint32_t b0 = v0 > d0 ? v0 : d0;
    const uint32_t a1 = v1 < d1 ? v1 : d1;
    const uint32_t b1 = v1 > d1 ? v1 : d1;
    const uint32_t lo0 = a0 < a1 ? a0 : a1;
    const uint32_t lo1 = a0 > a1 ? a0 : a1;
    const uint32_t hi0 = b0 < b1 ? b0 : b1;
    const uint32_t hi1 = b0 > b1 ? b0 : b1;
    v0 = warp_bitonic_merge_32(lo0, lane);
    v1 = warp_bitonic_merge_32(lo1, lane);
    v2 = warp_bitonic_merge_32(hi0, lane);
    v3 = warp_bitonic_merge_32(hi1, lane);
}

// In-place warp-parallel Batcher odd-even mergesort for arbitrary count > 32.
// Every compare-exchange is strictly ascending, so virtual indices >= count never move or write.
__device__ __forceinline__ void warp_oddeven_sort_inplace(
    uint32_t *arr, uint32_t count, unsigned lane) {
    uint32_t p2 = 64u;
    while (p2 < count) p2 <<= 1;
    const uint32_t half_p2 = p2 >> 1;
    for (uint32_t p = 1u; p < p2; p <<= 1) {
        const uint32_t mask_2p = ~((p << 1) - 1u);
        for (uint32_t k = p; k >= 1u; k >>= 1) {
            const uint32_t j_start = (k == p) ? 0u : k;
            const uint32_t k_mask = k - 1u;
            for (uint32_t t = lane; t < half_p2; t += 32u) {
                const uint32_t a_idx = j_start + ((t & ~k_mask) << 1) + (t & k_mask);
                const uint32_t b_idx = a_idx + k;
                if (b_idx < count && ((a_idx & mask_2p) == (b_idx & mask_2p))) {
                    const uint32_t a = arr[a_idx];
                    const uint32_t b = arr[b_idx];
                    if (a > b) {
                        arr[a_idx] = b;
                        arr[b_idx] = a;
                    }
                }
            }
            __syncwarp();
        }
    }
}

// Single-launch fused SMEM warp-aggregated count + exclusive scan + scatter for V <= 2048,
// N <= 16384. Replaces 3 separate prefix kernels and eliminates all global atomics and second
// global reads of `indices`.
template <typename IdxT, int IPT>
__launch_bounds__(1024, 1)
__global__ void smem_count_scan_scatter_dense_kernel(
    uint32_t n,
    uint32_t rows,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    uint32_t *__restrict__ starts,
    uint32_t *__restrict__ vals_out) {
    __shared__ uint32_t s_cnt[2048];
    __shared__ uint32_t s_warp[32];

    const uint32_t tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < rows) s_cnt[tid] = 0u;
    if (tid + 1024u < rows) s_cnt[tid + 1024u] = 0u;
    __syncthreads();

    uint32_t cached_row[IPT];
    #pragma unroll
    for (int k = 0; k < IPT; ++k) {
        const uint32_t pos = tid + static_cast<uint32_t>(k) * 1024u;
        uint32_t r = UINT32_MAX;
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if ((uint64_t)tok < (uint64_t)rows && (!has_padding_idx || tok != padding_idx)) {
                r = static_cast<uint32_t>(tok);
            }
        }
        cached_row[k] = r;
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, r != UINT32_MAX);
        if (r != UINT32_MAX) {
            const uint32_t peers = __match_any_sync(valid_mask, r);
            const int leader = __ffs(peers) - 1;
            if (static_cast<int>(lane) == leader) {
                atomicAdd(&s_cnt[r], static_cast<uint32_t>(__popc(peers)));
            }
        }
    }
    __syncthreads();

    const uint32_t i0 = tid << 1;
    const uint32_t i1 = i0 + 1u;
    const uint32_t c0 = (i0 < rows) ? s_cnt[i0] : 0u;
    const uint32_t c1 = (i1 < rows) ? s_cnt[i1] : 0u;
    const uint32_t pair = c0 + c1;
    uint32_t w = pair;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, w, off);
        if (lane >= static_cast<unsigned>(off)) w += up;
    }
    if (lane == 31u) s_warp[warp] = w;
    __syncthreads();

    if (warp == 0u) {
        uint32_t ws = s_warp[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= static_cast<unsigned>(off)) ws += up;
        }
        s_warp[lane] = ws;
    }
    __syncthreads();

    const uint32_t warp_base = (warp > 0u) ? s_warp[warp - 1u] : 0u;
    const uint32_t excl_pair = warp_base + (w - pair);
    if (i0 < rows) {
        s_cnt[i0] = excl_pair;
        starts[i0] = excl_pair;
    }
    if (i1 < rows) {
        s_cnt[i1] = excl_pair + c0;
        starts[i1] = excl_pair + c0;
    }
    if (tid == 1023u) {
        starts[rows] = s_warp[31];
    }
    __syncthreads();

    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll
    for (int k = 0; k < IPT; ++k) {
        const uint32_t r = cached_row[k];
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, r != UINT32_MAX);
        if (r != UINT32_MAX) {
            const uint32_t peers = __match_any_sync(valid_mask, r);
            const int leader = __ffs(peers) - 1;
            const uint32_t rank_in_peers = static_cast<uint32_t>(__popc(peers & lt_mask));
            uint32_t base_dst = 0u;
            if (static_cast<int>(lane) == leader) {
                base_dst = atomicAdd(&s_cnt[r], static_cast<uint32_t>(__popc(peers)));
            }
            base_dst = __shfl_sync(peers, base_dst, leader);
            vals_out[base_dst + rank_in_peers] = tid + static_cast<uint32_t>(k) * 1024u;
        }
    }
}

// Pass 1 of dense-row bucket scatter: read indices once, warp-aggregate counts per row.
template <typename IdxT>
__global__ void count_rows_dense_kernel(
    uint32_t n,
    uint32_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    uint32_t *__restrict__ row_counts) {
    const uint32_t stride = gridDim.x * blockDim.x;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint32_t n_aligned = (n + 31u) & ~31u;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n_aligned; pos += stride) {
        uint32_t r = UINT32_MAX;
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if ((uint64_t)tok < (uint64_t)axis_dim && (!has_padding_idx || tok != padding_idx)) {
                r = static_cast<uint32_t>(tok);
            }
        }
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, r != UINT32_MAX);
        if (r != UINT32_MAX) {
            const uint32_t peers = __match_any_sync(valid_mask, r);
            const int leader = __ffs(peers) - 1;
            if (lane == leader) {
                atomicAdd(&row_counts[r], static_cast<uint32_t>(__popc(peers)));
            }
        }
    }
}

// Pass 2: single-block vectorized exclusive prefix sum over row_counts[0..axis_dim),
// writing only starts[0..axis_dim] (2.5x less traffic than writing ends/write_cursor/zeros;
// scatter_pos_dense_kernel decrements row_counts cleanly back to 0 via atomicSub).
template <int BLOCK_THREADS, int VEC4_PER_THREAD, bool COMPACT_ACTIVE>
__launch_bounds__(BLOCK_THREADS, 1)
__global__ void scan_rows_dense_vec4_kernel(
    uint32_t axis_dim,
    const uint32_t *__restrict__ row_counts,
    uint32_t *__restrict__ starts,
    uint32_t *__restrict__ active_rows,
    uint32_t *__restrict__ d_num_active) {
    using BlockScanT = cub::BlockScan<uint32_t, BLOCK_THREADS>;
    __shared__ typename BlockScanT::TempStorage scan_temp;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t IPT = VEC4_PER_THREAD * 4;
    const uint32_t v4 = axis_dim >> 2;
    const uint4 *rc4 = reinterpret_cast<const uint4 *>(row_counts);
    uint4 *st4 = reinterpret_cast<uint4 *>(starts);

    uint32_t c[IPT];
    uint32_t sum = 0u;
    uint32_t nz = 0u;
    const uint32_t base4 = tid * VEC4_PER_THREAD;
    #pragma unroll
    for (int k = 0; k < VEC4_PER_THREAD; ++k) {
        const uint32_t idx4 = base4 + k;
        uint4 v = (idx4 < v4) ? rc4[idx4] : make_uint4(0u, 0u, 0u, 0u);
        c[k * 4 + 0] = v.x;
        c[k * 4 + 1] = v.y;
        c[k * 4 + 2] = v.z;
        c[k * 4 + 3] = v.w;
        sum += v.x + v.y + v.z + v.w;
        if constexpr (COMPACT_ACTIVE) {
            nz += (v.x != 0u) + (v.y != 0u) + (v.z != 0u) + (v.w != 0u);
        }
    }

    uint32_t running = 0u;
    uint32_t total_valid = 0u;
    BlockScanT(scan_temp).ExclusiveSum(sum, running, total_valid);
    if (tid == 0u) starts[axis_dim] = total_valid;

    uint32_t active_off = 0u;
    if constexpr (COMPACT_ACTIVE) {
        __syncthreads();
        uint32_t total_active = 0u;
        BlockScanT(scan_temp).ExclusiveSum(nz, active_off, total_active);
        if (tid == 0u) *d_num_active = total_active;
    }

    #pragma unroll
    for (int k = 0; k < VEC4_PER_THREAD; ++k) {
        const uint32_t idx4 = base4 + k;
        if (idx4 < v4) {
            const uint32_t c0 = c[k * 4 + 0], c1 = c[k * 4 + 1];
            const uint32_t c2 = c[k * 4 + 2], c3 = c[k * 4 + 3];
            const uint32_t s0 = running;
            const uint32_t s1 = s0 + c0;
            const uint32_t s2 = s1 + c1;
            const uint32_t s3 = s2 + c2;
            running = s3 + c3;
            st4[idx4] = make_uint4(s0, s1, s2, s3);
            if constexpr (COMPACT_ACTIVE) {
                const uint32_t rbase = idx4 << 2;
                if (c0) active_rows[active_off++] = rbase;
                if (c1) active_rows[active_off++] = rbase + 1u;
                if (c2) active_rows[active_off++] = rbase + 2u;
                if (c3) active_rows[active_off++] = rbase + 3u;
            }
        }
    }
}

template <bool COMPACT_ACTIVE>
__global__ void scan_rows_dense_general_kernel(
    uint32_t axis_dim,
    const uint32_t *__restrict__ row_counts,
    uint32_t *__restrict__ starts,
    uint32_t *__restrict__ active_rows,
    uint32_t *__restrict__ d_num_active) {
    using BlockScanT = cub::BlockScan<uint32_t, 512>;
    __shared__ typename BlockScanT::TempStorage scan_temp;
    const uint32_t tid = threadIdx.x;
    uint32_t running_base = 0u;
    uint32_t active_base = 0u;
    for (uint32_t base = 0u; base < axis_dim; base += 512u) {
        const uint32_t r = base + tid;
        const uint32_t c = (r < axis_dim) ? row_counts[r] : 0u;
        uint32_t local_off = 0u;
        uint32_t chunk_total = 0u;
        BlockScanT(scan_temp).ExclusiveSum(c, local_off, chunk_total);
        if (r < axis_dim) {
            starts[r] = running_base + local_off;
        }
        running_base += chunk_total;
        __syncthreads();
        if constexpr (COMPACT_ACTIVE) {
            uint32_t a_off = 0u;
            uint32_t a_chunk = 0u;
            BlockScanT(scan_temp).ExclusiveSum(c ? 1u : 0u, a_off, a_chunk);
            if (r < axis_dim && c) active_rows[active_base + a_off] = r;
            active_base += a_chunk;
            __syncthreads();
        }
    }
    if (tid == 0u) {
        starts[axis_dim] = running_base;
        if constexpr (COMPACT_ACTIVE) *d_num_active = active_base;
    }
}

// Pass 3: scatter each valid position into its row's disjoint slice of vals_out while
// decrementing row_counts cleanly back to 0 via warp-aggregated atomicSub.
template <typename IdxT>
__global__ void scatter_pos_dense_kernel(
    uint32_t n,
    uint32_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    const uint32_t *__restrict__ starts,
    uint32_t *__restrict__ row_counts,
    uint32_t *__restrict__ vals_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    const unsigned lane = threadIdx.x & 31u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    const uint32_t n_aligned = (n + 31u) & ~31u;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n_aligned; pos += stride) {
        uint32_t r = UINT32_MAX;
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if ((uint64_t)tok < (uint64_t)axis_dim && (!has_padding_idx || tok != padding_idx)) {
                r = static_cast<uint32_t>(tok);
            }
        }
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, r != UINT32_MAX);
        if (r != UINT32_MAX) {
            const uint32_t peers = __match_any_sync(valid_mask, r);
            const int leader = __ffs(peers) - 1;
            const uint32_t rank_in_peers = static_cast<uint32_t>(__popc(peers & lt_mask));
            uint32_t rem = 0u;
            if (static_cast<int>(lane) == leader) {
                rem = atomicSub(&row_counts[r], static_cast<uint32_t>(__popc(peers)));
            }
            rem = __shfl_sync(peers, rem, leader);
            vals_out[__ldg(&starts[r]) + rem - 1u - rank_in_peers] = pos;
        }
    }
}

template <typename VecT>
__device__ __forceinline__ void store_vec(VecT *dst, VecT val, int stream_dst) {
    if (stream_dst) {
        __stcs(dst, val);
    } else {
        *dst = val;
    }
}

// Pass 4: zero-SMEM 1-warp-per-row dense reducer (outer == 1, full 64 KiB L1 cache).
// Reads adjacent starts[row..row+1] from a single cache line, uses register-only warp bitonic
// sorts for count <= 128, and in-place Batcher odd-even mergesort fallback for count > 128.
template <typename ValT, typename VecT, int VLEN, int COLS_PER_LANE>
__global__ void index_rows_dense_warp_sorted_kernel(
    uint32_t rows,
    uint32_t width,
    const uint32_t *__restrict__ active_rows,
    const uint32_t *__restrict__ d_num_active,
    const uint32_t *__restrict__ starts,
    uint32_t *__restrict__ positions,
    const VecT *__restrict__ src,
    VecT *__restrict__ dst,
    int accumulate,
    int zero_empty,
    int stream_dst) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const uint32_t group_stride = gridDim.x;
    const uint32_t full_stride = group_stride * 4u;
    const uint32_t total = active_rows ? *d_num_active : rows;

    // Cyclic warp-striped mapping: consecutive hot rows (0..63) spread across distinct blocks/SMs
    // instead of clumping 4-per-block on the first 16 SMs.
    for (uint32_t base = blockIdx.x; base < total; base += full_stride) {
        const uint32_t work = base + warp * group_stride;
        if (work >= total) break;
        const uint32_t row = active_rows ? __ldg(&active_rows[work]) : work;
        const uint32_t start = __ldg(&starts[row]);
        const uint32_t end = __ldg(&starts[row + 1u]);
        const uint32_t count = end - start;
        if (count == 0u) {
            if (zero_empty) {
                VecT *dst_row = dst + static_cast<uint64_t>(row) * width;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j < width) store_vec(&dst_row[j], VecT{}, stream_dst);
                }
            }
            continue;
        }
        VecT *dst_row = dst + static_cast<uint64_t>(row) * width;
        if (count == 1u) {
            const uint32_t p0 = __ldg(&positions[start]);
            const VecT *src_row = src + static_cast<uint64_t>(p0) * width;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                const uint32_t j = lane + c * 32u;
                if (j >= width) continue;
                if (!accumulate) {
                    store_vec(&dst_row[j], __ldg(&src_row[j]), stream_dst);
                } else {
                    float a[VLEN], b[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], a);
                    vec_to_f32<ValT, VecT, VLEN>(__ldg(&src_row[j]), b);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) a[e] += b[e];
                    dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(a);
                }
            }
            continue;
        }
        if (count == 2u) {
            uint32_t p0 = __ldg(&positions[start]);
            uint32_t p1 = __ldg(&positions[start + 1u]);
            if (p0 > p1) { uint32_t tmp = p0; p0 = p1; p1 = tmp; }
            const VecT *s0 = src + static_cast<uint64_t>(p0) * width;
            const VecT *s1 = src + static_cast<uint64_t>(p1) * width;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                const uint32_t j = lane + c * 32u;
                if (j >= width) continue;
                float v0[VLEN], v1[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(__ldg(&s0[j]), v0);
                vec_to_f32<ValT, VecT, VLEN>(__ldg(&s1[j]), v1);
                if (accumulate) {
                    float d[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], d);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) d[e] = (d[e] + v0[e]) + v1[e];
                    dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(d);
                } else {
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) v0[e] = (0.0f + v0[e]) + v1[e];
                    store_vec(&dst_row[j], f32_to_vec<ValT, VecT, VLEN>(v0), stream_dst);
                }
            }
            continue;
        }

        float sum[COLS_PER_LANE][VLEN];
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const uint32_t j = lane + c * 32u;
            if (accumulate && j < width) {
                vec_to_f32<ValT, VecT, VLEN>(dst_row[j], sum[c]);
            } else {
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[c][e] = 0.0f;
            }
        }

        if (count <= 128u) {
            uint32_t r0 = (lane < count) ? __ldg(&positions[start + lane]) : UINT32_MAX;
            uint32_t r1 = UINT32_MAX, r2 = UINT32_MAX, r3 = UINT32_MAX;
            if (count <= 32u) {
                r0 = warp_bitonic_sort_32(r0, lane);
            } else if (count <= 64u) {
                r1 = (lane + 32u < count) ? __ldg(&positions[start + lane + 32u]) : UINT32_MAX;
                warp_bitonic_sort_64(r0, r1, lane);
            } else {
                r1 = __ldg(&positions[start + lane + 32u]);
                r2 = (lane + 64u < count) ? __ldg(&positions[start + lane + 64u]) : UINT32_MAX;
                r3 = (lane + 96u < count) ? __ldg(&positions[start + lane + 96u]) : UINT32_MAX;
                warp_bitonic_sort_128(r0, r1, r2, r3, lane);
            }
            const uint32_t n_segs = (count + 31u) >> 5;
            for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                const uint32_t r_cur = (seg == 0u) ? r0
                    : ((seg == 1u) ? r1 : ((seg == 2u) ? r2 : r3));
                const uint32_t rem = count - (seg << 5);
                const uint32_t seg_len = rem < 32u ? rem : 32u;
                uint32_t i = 0u;
                for (; i + 1u < seg_len; i += 2u) {
                    const uint32_t p0 = __shfl_sync(0xffffffffu, r_cur, i);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, r_cur, i + 1u);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        if (j >= width) continue;
                        const VecT x0 = __ldg(&src[static_cast<uint64_t>(p0) * width + j]);
                        const VecT x1 = __ldg(&src[static_cast<uint64_t>(p1) * width + j]);
                        float v0[VLEN], v1[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(x0, v0);
                        vec_to_f32<ValT, VecT, VLEN>(x1, v1);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] = (sum[c][e] + v0[e]) + v1[e];
                    }
                }
                if (i < seg_len) {
                    const uint32_t p0 = __shfl_sync(0xffffffffu, r_cur, i);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        if (j >= width) continue;
                        float v0[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(
                            __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] += v0[e];
                    }
                }
            }
        } else {
            warp_oddeven_sort_inplace(positions + start, count, lane);
            uint32_t idx = 0u;
            for (; idx + 1u < count; idx += 2u) {
                const uint32_t p0 = positions[start + idx];
                const uint32_t p1 = positions[start + idx + 1u];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    const VecT x0 = __ldg(&src[static_cast<uint64_t>(p0) * width + j]);
                    const VecT x1 = __ldg(&src[static_cast<uint64_t>(p1) * width + j]);
                    float v0[VLEN], v1[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(x0, v0);
                    vec_to_f32<ValT, VecT, VLEN>(x1, v1);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] = (sum[c][e] + v0[e]) + v1[e];
                }
            }
            if (idx < count) {
                const uint32_t p0 = positions[start + idx];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    float v0[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v0[e];
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const uint32_t j = lane + c * 32u;
            if (j < width) store_vec(&dst_row[j], f32_to_vec<ValT, VecT, VLEN>(sum[c]), stream_dst);
        }
    }
}

// Single-kernel register-only modulo-striped EmbeddingBackward for outer == 1,
// 1 <= V <= 2048, row_bytes in {256, 512}.
// Zero FP atomics, zero sorting, zero scratch, 548 B SMEM (s_entry[256] + s_warp[9]),
// exact ascending token order for arbitrary N.
template <typename ValT, typename VecT, int VLEN, typename IdxT, int LANES>
__launch_bounds__(256, 4)
__global__ void embed_bwd_row_striped_kernel(
    uint32_t n,
    uint32_t rows,
    uint32_t g_mask,
    uint32_t log2_g,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    const VecT *__restrict__ src,
    VecT *__restrict__ dst,
    int accumulate) {
    __shared__ uint16_t s_entry[256];
    __shared__ uint32_t s_warp[9];

    const uint32_t tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    const uint32_t group = (LANES == 16) ? (tid >> 4) : (tid >> 5);
    const uint32_t col = tid & (static_cast<uint32_t>(LANES) - 1u);
    const uint32_t bid = blockIdx.x;
    const uint32_t my_row = (group << log2_g) | bid;
    const bool active_row = (my_row < rows);

    float sum[VLEN];
    #pragma unroll
    for (int e = 0; e < VLEN; ++e) sum[e] = 0.0f;
    bool touched = false;
    if (accumulate && active_row &&
        (!has_padding_idx || static_cast<int64_t>(my_row) != padding_idx)) {
        vec_to_f32<ValT, VecT, VLEN>(dst[static_cast<uint64_t>(my_row) * LANES + col], sum);
    }

    for (uint32_t tile_base = 0u; tile_base < n; tile_base += 256u) {
        const uint32_t pos = tile_base + tid;
        uint32_t r_grp = 0u;
        bool hit = false;
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if (static_cast<uint64_t>(tok) < static_cast<uint64_t>(rows) &&
                (!has_padding_idx || tok != padding_idx)) {
                const uint32_t r32 = static_cast<uint32_t>(tok);
                if ((r32 & g_mask) == bid) {
                    hit = true;
                    r_grp = r32 >> log2_g;
                }
            }
        }

        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        const uint32_t warp_cnt = static_cast<uint32_t>(__popc(mask));
        const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & lt_mask));
        if (lane == 0u) s_warp[warp] = warp_cnt;
        __syncthreads();

        if (warp == 0u) {
            const uint32_t c = (lane < 8u) ? s_warp[lane] : 0u;
            uint32_t excl = c;
            #pragma unroll
            for (unsigned off = 1u; off < 8u; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, excl, off);
                if (lane >= off) excl += up;
            }
            if (lane < 8u) s_warp[lane] = excl - c;
            if (lane == 7u) s_warp[8] = excl;
        }
        __syncthreads();

        const uint32_t total_hits = s_warp[8];
        if (total_hits == 0u) continue;

        if (hit) {
            s_entry[s_warp[warp] + lane_off] = static_cast<uint16_t>((tid << 4) | r_grp);
        }
        __syncthreads();

        for (uint32_t m = 0u; m < total_hits; ++m) {
            const uint32_t entry = s_entry[m];
            if ((entry & 15u) == group) {
                const uint32_t tok_pos = tile_base + (entry >> 4);
                const VecT x = __ldg(&src[static_cast<uint64_t>(tok_pos) * LANES + col]);
                float v[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(x, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
                touched = true;
            }
        }
    }

    if (active_row) {
        if (!accumulate) {
            dst[static_cast<uint64_t>(my_row) * LANES + col] =
                touched ? f32_to_vec<ValT, VecT, VLEN>(sum) : VecT{};
        } else if (touched) {
            dst[static_cast<uint64_t>(my_row) * LANES + col] =
                f32_to_vec<ValT, VecT, VLEN>(sum);
        }
    }
}

template <typename IdxT>
static int launch_embed_bwd_row_striped(
    cudaStream_t stream,
    int val_dtype,
    uint32_t n,
    uint32_t rows,
    uint64_t row_bytes,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *indices,
    const void *upstream,
    void *grad_dst,
    int accumulate) {
    const uint32_t groups = (row_bytes == 256ULL) ? 16u : 8u;
    const uint32_t min_g = (rows + groups - 1u) / groups;
    uint32_t g = 1u;
    uint32_t log2_g = 0u;
    while (g < min_g) {
        g <<= 1;
        ++log2_g;
    }
    const uint32_t g_mask = g - 1u;
    if (row_bytes == 256ULL) {
        if (val_dtype == FA_IDX_VAL_F32) {
            embed_bwd_row_striped_kernel<float, float4, 4, IdxT, 16><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst), accumulate);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            embed_bwd_row_striped_kernel<__nv_bfloat16, uint4, 8, IdxT, 16><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst), accumulate);
        } else {
            embed_bwd_row_striped_kernel<__half, uint4, 8, IdxT, 16><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst), accumulate);
        }
    } else {
        if (val_dtype == FA_IDX_VAL_F32) {
            embed_bwd_row_striped_kernel<float, float4, 4, IdxT, 32><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst), accumulate);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            embed_bwd_row_striped_kernel<__nv_bfloat16, uint4, 8, IdxT, 32><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst), accumulate);
        } else {
            embed_bwd_row_striped_kernel<__half, uint4, 8, IdxT, 32><<<g, 256, 0, stream>>>(
                n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst), accumulate);
        }
    }
    return rt(cudaGetLastError());
}

// 2-Stage Deterministic Split-N Row-Striped EmbeddingBackward for outer == 1,
// 1 <= V <= 2048, N >= 2048, row_bytes in {256, 512}.
// Stage 1 splits N across S = gridDim.y chunks so colliding hot rows run in parallel across SMs;
// every (s, my_row, col) partial is written unconditionally (no memset needed).
template <typename ValT, typename VecT, int VLEN, typename IdxT, int LANES>
__launch_bounds__(256, 4)
__global__ void embed_bwd_split_n_stage1_kernel(
    uint32_t n,
    uint32_t rows,
    uint32_t g_mask,
    uint32_t log2_g,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    const VecT *__restrict__ src,
    float *__restrict__ partials) {
    __shared__ uint16_t s_entry[256];
    __shared__ uint32_t s_warp[9];

    const uint32_t tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    const uint32_t group = (LANES == 16) ? (tid >> 4) : (tid >> 5);
    const uint32_t col = tid & (static_cast<uint32_t>(LANES) - 1u);
    const uint32_t bid = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t split_s = gridDim.y;
    const uint32_t my_row = (group << log2_g) | bid;
    const bool active_row = (my_row < rows);

    const uint32_t total_tiles = (n + 255u) >> 8;
    const uint32_t tiles_per_chunk = (total_tiles + split_s - 1u) / split_s;
    const uint32_t tile_begin = s * tiles_per_chunk;
    const uint32_t raw_end = tile_begin + tiles_per_chunk;
    const uint32_t tile_end = (raw_end < total_tiles) ? raw_end : total_tiles;

    float sum[VLEN];
    #pragma unroll
    for (int e = 0; e < VLEN; ++e) sum[e] = 0.0f;

    for (uint32_t t = tile_begin; t < tile_end; ++t) {
        const uint32_t tile_base = t << 8;
        const uint32_t pos = tile_base + tid;
        uint32_t r_grp = 0u;
        bool hit = false;
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if (static_cast<uint64_t>(tok) < static_cast<uint64_t>(rows) &&
                (!has_padding_idx || tok != padding_idx)) {
                const uint32_t r32 = static_cast<uint32_t>(tok);
                if ((r32 & g_mask) == bid) {
                    hit = true;
                    r_grp = r32 >> log2_g;
                }
            }
        }

        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        const uint32_t warp_cnt = static_cast<uint32_t>(__popc(mask));
        const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & lt_mask));
        if (lane == 0u) s_warp[warp] = warp_cnt;
        __syncthreads();

        if (warp == 0u) {
            const uint32_t c = (lane < 8u) ? s_warp[lane] : 0u;
            uint32_t excl = c;
            #pragma unroll
            for (unsigned off = 1u; off < 8u; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, excl, off);
                if (lane >= off) excl += up;
            }
            if (lane < 8u) s_warp[lane] = excl - c;
            if (lane == 7u) s_warp[8] = excl;
        }
        __syncthreads();

        const uint32_t total_hits = s_warp[8];
        if (total_hits == 0u) continue;

        if (hit) {
            s_entry[s_warp[warp] + lane_off] = static_cast<uint16_t>((tid << 4) | r_grp);
        }
        __syncthreads();

        for (uint32_t m = 0u; m < total_hits; ++m) {
            const uint32_t entry = s_entry[m];
            if ((entry & 15u) == group) {
                const uint32_t tok_pos = tile_base + (entry >> 4);
                const VecT x = __ldg(&src[static_cast<uint64_t>(tok_pos) * LANES + col]);
                float v[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(x, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
            }
        }
    }

    if (active_row) {
        constexpr uint32_t F4_PER_VEC = static_cast<uint32_t>(VLEN / 4);
        constexpr uint64_t ROW_F4 = static_cast<uint64_t>(LANES) * F4_PER_VEC;
        float4 *partials4 = reinterpret_cast<float4 *>(partials);
        const uint64_t p_off =
            (static_cast<uint64_t>(s) * rows + my_row) * ROW_F4 +
            static_cast<uint64_t>(col) * F4_PER_VEC;
        partials4[p_off] = make_float4(sum[0], sum[1], sum[2], sum[3]);
        if constexpr (VLEN == 8) {
            partials4[p_off + 1u] = make_float4(sum[4], sum[5], sum[6], sum[7]);
        }
    }
}

// Stage 2 deterministically reduces Stage 1 partials in strict ascending chunk order 0..split_s-1.
template <typename ValT, typename VecT, int VLEN, int LANES>
__launch_bounds__(128)
__global__ void embed_bwd_split_n_reduce_kernel(
    uint32_t rows,
    uint32_t split_s,
    int64_t padding_idx,
    int has_padding_idx,
    const float *__restrict__ partials,
    VecT *__restrict__ dst,
    int accumulate) {
    const uint32_t gid = blockIdx.x * 128u + threadIdx.x;
    const uint32_t total_vecs = rows * static_cast<uint32_t>(LANES);
    if (gid >= total_vecs) return;

    constexpr uint32_t LANES_SHIFT = (LANES == 16) ? 4u : 5u;
    const uint32_t row = gid >> LANES_SHIFT;
    const uint32_t col = gid & (static_cast<uint32_t>(LANES) - 1u);

    if (has_padding_idx && static_cast<int64_t>(row) == padding_idx) {
        if (!accumulate) {
            dst[gid] = VecT{};
        }
        return;
    }

    float total[VLEN];
    if (accumulate) {
        vec_to_f32<ValT, VecT, VLEN>(dst[gid], total);
    } else {
        #pragma unroll
        for (int e = 0; e < VLEN; ++e) total[e] = 0.0f;
    }

    constexpr uint32_t F4_PER_VEC = static_cast<uint32_t>(VLEN / 4);
    constexpr uint64_t ROW_F4 = static_cast<uint64_t>(LANES) * F4_PER_VEC;
    const float4 *partials4 = reinterpret_cast<const float4 *>(partials);
    const uint64_t chunk_stride_f4 = static_cast<uint64_t>(rows) * ROW_F4;
    uint64_t p_off =
        static_cast<uint64_t>(row) * ROW_F4 + static_cast<uint64_t>(col) * F4_PER_VEC;

    for (uint32_t s = 0u; s < split_s; ++s) {
        const float4 a = __ldg(&partials4[p_off]);
        total[0] += a.x;
        total[1] += a.y;
        total[2] += a.z;
        total[3] += a.w;
        if constexpr (VLEN == 8) {
            const float4 b = __ldg(&partials4[p_off + 1u]);
            total[4] += b.x;
            total[5] += b.y;
            total[6] += b.z;
            total[7] += b.w;
        }
        p_off += chunk_stride_f4;
    }

    dst[gid] = f32_to_vec<ValT, VecT, VLEN>(total);
}

template <typename ValT, typename VecT, int VLEN, typename IdxT, int LANES>
static int launch_embed_bwd_split_n_typed(
    cudaStream_t stream,
    uint32_t n,
    uint32_t rows,
    uint32_t g,
    uint32_t g_mask,
    uint32_t log2_g,
    uint32_t split_s,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *indices,
    const void *upstream,
    float *partials,
    void *grad_dst,
    int accumulate) {
    dim3 s1_grid(g, split_s, 1u);
    embed_bwd_split_n_stage1_kernel<ValT, VecT, VLEN, IdxT, LANES><<<s1_grid, 256, 0, stream>>>(
        n, rows, g_mask, log2_g, padding_idx, has_padding_idx, indices,
        static_cast<const VecT *>(upstream), partials);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return rt(err);

    const uint32_t total_vecs = rows * static_cast<uint32_t>(LANES);
    const uint32_t s2_blocks = (total_vecs + 127u) / 128u;
    embed_bwd_split_n_reduce_kernel<ValT, VecT, VLEN, LANES><<<s2_blocks, 128, 0, stream>>>(
        rows, split_s, padding_idx, has_padding_idx, partials,
        static_cast<VecT *>(grad_dst), accumulate);
    return rt(cudaGetLastError());
}

template <typename IdxT>
static int launch_embed_bwd_row_striped_split_n(
    cudaStream_t stream,
    int val_dtype,
    uint32_t n,
    uint32_t rows,
    uint64_t row_bytes,
    uint32_t split_s,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *indices,
    const void *upstream,
    float *partials,
    void *grad_dst,
    int accumulate) {
    const uint32_t groups = (row_bytes == 256ULL) ? 16u : 8u;
    const uint32_t min_g = (rows + groups - 1u) / groups;
    uint32_t g = 1u;
    uint32_t log2_g = 0u;
    while (g < min_g) {
        g <<= 1;
        ++log2_g;
    }
    const uint32_t g_mask = g - 1u;
    if (row_bytes == 256ULL) {
        if (val_dtype == FA_IDX_VAL_F32) {
            return launch_embed_bwd_split_n_typed<float, float4, 4, IdxT, 16>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            return launch_embed_bwd_split_n_typed<__nv_bfloat16, uint4, 8, IdxT, 16>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        } else {
            return launch_embed_bwd_split_n_typed<__half, uint4, 8, IdxT, 16>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        }
    } else {
        if (val_dtype == FA_IDX_VAL_F32) {
            return launch_embed_bwd_split_n_typed<float, float4, 4, IdxT, 32>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            return launch_embed_bwd_split_n_typed<__nv_bfloat16, uint4, 8, IdxT, 32>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        } else {
            return launch_embed_bwd_split_n_typed<__half, uint4, 8, IdxT, 32>(
                stream, n, rows, g, g_mask, log2_g, split_s, padding_idx, has_padding_idx,
                indices, upstream, partials, grad_dst, accumulate);
        }
    }
}

// 2-kernel atomicExch linked-list EmbeddingBackward for outer == 1, 2048 < V <= 65536,
// row_bytes in {256, 512, 1024}.
// Kernel 1: reads `indices` once across all SMs, builds per-row linked lists in `head`/`next`,
// and resets `*d_overflow = 0`. `head[0..V)` is guaranteed all-zero on entry and reset to 0 by
// Kernel 2 on exit. Zero FP atomics.
template <typename IdxT>
__global__ void build_row_chains_kernel(
    uint32_t n,
    uint32_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    uint32_t *__restrict__ head,
    uint32_t *__restrict__ next,
    uint32_t *__restrict__ d_overflow) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *d_overflow = 0u;
    }
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < n; pos += stride) {
        const int64_t tok = load_idx(indices, pos);
        if (static_cast<uint64_t>(tok) < static_cast<uint64_t>(axis_dim) &&
            (!has_padding_idx || tok != padding_idx)) {
            const uint32_t r = static_cast<uint32_t>(tok);
            const uint32_t prev = atomicExch(&head[r], pos + 1u);
            next[pos] = prev;
        }
    }
}

// Kernel 2: 0-SMEM cyclic warp-striped reducer over all V rows.
// Lane 0 reads and resets `head[row] = 0u`; count == 1 copies directly; count == 2 swaps;
// 3 <= count <= 128 sorts in registers with warp_bitonic_sort_32/64/128; count > 128 spills
// chain into overflow_buf via atomicAdd(d_overflow, count) and sorts with warp_oddeven_sort_inplace.
template <typename ValT, typename VecT, int VLEN, int COLS_PER_LANE>
__launch_bounds__(128)
__global__ void reduce_row_chains_kernel(
    uint32_t rows,
    uint32_t *__restrict__ head,
    const uint32_t *__restrict__ next,
    uint32_t *__restrict__ overflow_buf,
    uint32_t *__restrict__ d_overflow,
    const VecT *__restrict__ src,
    VecT *__restrict__ dst,
    int accumulate,
    int stream_dst) {
    constexpr uint32_t WIDTH = static_cast<uint32_t>(COLS_PER_LANE) * 32u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const uint32_t group_stride = gridDim.x;
    const uint32_t full_stride = group_stride * 4u;

    for (uint32_t base = blockIdx.x; base < rows; base += full_stride) {
        const uint32_t row = base + warp * group_stride;
        if (row >= rows) break;

        uint32_t cur = 0u;
        if (lane == 0u) {
            cur = head[row];
            if (cur != 0u) head[row] = 0u;
        }
        cur = __shfl_sync(0xffffffffu, cur, 0);

        VecT *dst_row = dst + static_cast<uint64_t>(row) * WIDTH;
        if (cur == 0u) {
            if (!accumulate) {
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    store_vec(&dst_row[lane + c * 32u], VecT{}, stream_dst);
                }
            }
            continue;
        }

        const uint32_t p0 = cur - 1u;
        const uint32_t cur1 = __ldg(&next[p0]);
        if (cur1 == 0u) {
            const VecT *src_row = src + static_cast<uint64_t>(p0) * WIDTH;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                const uint32_t j = lane + c * 32u;
                if (!accumulate) {
                    store_vec(&dst_row[j], __ldg(&src_row[j]), stream_dst);
                } else {
                    float a[VLEN], b[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], a);
                    vec_to_f32<ValT, VecT, VLEN>(__ldg(&src_row[j]), b);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) a[e] += b[e];
                    dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(a);
                }
            }
            continue;
        }

        const uint32_t p1_raw = cur1 - 1u;
        const uint32_t cur2 = __ldg(&next[p1_raw]);
        if (cur2 == 0u) {
            uint32_t a0 = p0, a1 = p1_raw;
            if (a0 > a1) {
                uint32_t tmp = a0;
                a0 = a1;
                a1 = tmp;
            }
            const VecT *s0 = src + static_cast<uint64_t>(a0) * WIDTH;
            const VecT *s1 = src + static_cast<uint64_t>(a1) * WIDTH;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                const uint32_t j = lane + c * 32u;
                float v0[VLEN], v1[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(__ldg(&s0[j]), v0);
                vec_to_f32<ValT, VecT, VLEN>(__ldg(&s1[j]), v1);
                if (accumulate) {
                    float d[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], d);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) d[e] = (d[e] + v0[e]) + v1[e];
                    dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(d);
                } else {
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) v0[e] = (0.0f + v0[e]) + v1[e];
                    store_vec(&dst_row[j], f32_to_vec<ValT, VecT, VLEN>(v0), stream_dst);
                }
            }
            continue;
        }

        uint32_t r0 = (lane == 0u) ? p0 : ((lane == 1u) ? p1_raw : UINT32_MAX);
        uint32_t r1 = UINT32_MAX;
        uint32_t r2 = UINT32_MAX;
        uint32_t r3 = UINT32_MAX;
        uint32_t count = 2u;
        uint32_t walk = cur2;
        while (walk != 0u && count < 128u) {
            const uint32_t p = walk - 1u;
            if (count < 32u) {
                if (lane == count) r0 = p;
            } else if (count < 64u) {
                if (lane == (count - 32u)) r1 = p;
            } else if (count < 96u) {
                if (lane == (count - 64u)) r2 = p;
            } else {
                if (lane == (count - 96u)) r3 = p;
            }
            ++count;
            walk = __ldg(&next[p]);
        }

        float sum[COLS_PER_LANE][VLEN];
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const uint32_t j = lane + c * 32u;
            if (accumulate) {
                vec_to_f32<ValT, VecT, VLEN>(dst_row[j], sum[c]);
            } else {
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[c][e] = 0.0f;
            }
        }

        if (walk == 0u) {
            if (count <= 32u) {
                r0 = warp_bitonic_sort_32(r0, lane);
            } else if (count <= 64u) {
                warp_bitonic_sort_64(r0, r1, lane);
            } else {
                warp_bitonic_sort_128(r0, r1, r2, r3, lane);
            }
            const uint32_t n_segs = (count + 31u) >> 5;
            for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                const uint32_t r_cur = (seg == 0u) ? r0
                    : ((seg == 1u) ? r1 : ((seg == 2u) ? r2 : r3));
                const uint32_t rem = count - (seg << 5);
                const uint32_t seg_len = rem < 32u ? rem : 32u;
                uint32_t i = 0u;
                for (; i + 1u < seg_len; i += 2u) {
                    const uint32_t s_p0 = __shfl_sync(0xffffffffu, r_cur, i);
                    const uint32_t s_p1 = __shfl_sync(0xffffffffu, r_cur, i + 1u);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        const VecT x0 = __ldg(&src[static_cast<uint64_t>(s_p0) * WIDTH + j]);
                        const VecT x1 = __ldg(&src[static_cast<uint64_t>(s_p1) * WIDTH + j]);
                        float v[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(x0, v);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                        vec_to_f32<ValT, VecT, VLEN>(x1, v);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                    }
                }
                if (i < seg_len) {
                    const uint32_t s_p0 = __shfl_sync(0xffffffffu, r_cur, i);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        float v[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(
                            __ldg(&src[static_cast<uint64_t>(s_p0) * WIDTH + j]), v);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                    }
                }
            }
        } else {
            const uint32_t tail_start = walk;
            while (walk != 0u) {
                ++count;
                walk = __ldg(&next[walk - 1u]);
            }
            uint32_t off = 0u;
            if (lane == 0u) {
                off = atomicAdd(d_overflow, count);
            }
            off = __shfl_sync(0xffffffffu, off, 0);
            overflow_buf[off + lane] = r0;
            overflow_buf[off + 32u + lane] = r1;
            overflow_buf[off + 64u + lane] = r2;
            overflow_buf[off + 96u + lane] = r3;
            if (lane == 0u) {
                uint32_t w = tail_start;
                uint32_t idx = 128u;
                while (w != 0u) {
                    const uint32_t p = w - 1u;
                    overflow_buf[off + idx] = p;
                    ++idx;
                    w = __ldg(&next[p]);
                }
            }
            __syncwarp();
            warp_oddeven_sort_inplace(overflow_buf + off, count, lane);
            uint32_t idx = 0u;
            for (; idx + 1u < count; idx += 2u) {
                const uint32_t s_p0 = overflow_buf[off + idx];
                const uint32_t s_p1 = overflow_buf[off + idx + 1u];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    const VecT x0 = __ldg(&src[static_cast<uint64_t>(s_p0) * WIDTH + j]);
                    const VecT x1 = __ldg(&src[static_cast<uint64_t>(s_p1) * WIDTH + j]);
                    float v[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(x0, v);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                    vec_to_f32<ValT, VecT, VLEN>(x1, v);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                }
            }
            if (idx < count) {
                const uint32_t s_p0 = overflow_buf[off + idx];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    float v[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(s_p0) * WIDTH + j]), v);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v[e];
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            store_vec(&dst_row[lane + c * 32u], f32_to_vec<ValT, VecT, VLEN>(sum[c]), stream_dst);
        }
    }
}

static int launch_reduce_row_chains(
    cudaStream_t stream,
    int val_dtype,
    uint32_t rows,
    uint64_t row_bytes,
    uint32_t *head,
    const uint32_t *next,
    uint32_t *overflow_buf,
    uint32_t *d_overflow,
    const void *upstream,
    void *grad_dst,
    int accumulate,
    int stream_dst) {
    const uint32_t row_blocks = static_cast<uint32_t>(
        std::min<uint64_t>((static_cast<uint64_t>(rows) + 3ULL) / 4ULL, 65535ULL));
    if (row_bytes == 256ULL) {
        if (val_dtype == FA_IDX_VAL_F32) {
            reduce_row_chains_kernel<float, float2, 2, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const float2 *>(upstream), static_cast<float2 *>(grad_dst),
                accumulate, stream_dst);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            reduce_row_chains_kernel<__nv_bfloat16, uint2, 4, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint2 *>(upstream), static_cast<uint2 *>(grad_dst),
                accumulate, stream_dst);
        } else {
            reduce_row_chains_kernel<__half, uint2, 4, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint2 *>(upstream), static_cast<uint2 *>(grad_dst),
                accumulate, stream_dst);
        }
    } else if (row_bytes == 512ULL) {
        if (val_dtype == FA_IDX_VAL_F32) {
            reduce_row_chains_kernel<float, float4, 4, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst),
                accumulate, stream_dst);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            reduce_row_chains_kernel<__nv_bfloat16, uint4, 8, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                accumulate, stream_dst);
        } else {
            reduce_row_chains_kernel<__half, uint4, 8, 1><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                accumulate, stream_dst);
        }
    } else {
        if (val_dtype == FA_IDX_VAL_F32) {
            reduce_row_chains_kernel<float, float4, 4, 2><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst),
                accumulate, stream_dst);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            reduce_row_chains_kernel<__nv_bfloat16, uint4, 8, 2><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                accumulate, stream_dst);
        } else {
            reduce_row_chains_kernel<__half, uint4, 8, 2><<<row_blocks, 128, 0, stream>>>(
                rows, head, next, overflow_buf, d_overflow,
                static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                accumulate, stream_dst);
        }
    }
    return rt(cudaGetLastError());
}

// Single-kernel __ballot_sync small-K IndexSelectBackward for outer > 1, dense_rows,
// 1 <= n <= 512, inner >= 64 (128-bit aligned).
// Loads indices[0..n) once per block into s_idx[512] (2 KiB SMEM); each warp collects its
// row's exact ascending hit positions into s_pos[4][512] (4 KiB SMEM; total 6 KiB SMEM),
// then streams across `outer` with 128-bit LDG/store_vec. Zero sorting, zero scratch, zero FP atomics.
template <typename ValT, typename VecT, int VLEN, typename IdxT>
__launch_bounds__(128)
__global__ void index_select_bwd_ballot_kernel(
    uint64_t outer,
    uint32_t rows,
    uint32_t n,
    uint32_t width,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *__restrict__ indices,
    const VecT *__restrict__ src,
    VecT *__restrict__ dst,
    int accumulate,
    int stream_dst) {
    __shared__ uint32_t s_idx[512];
    __shared__ uint16_t s_pos[4][512];

    const uint32_t tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    for (uint32_t i = tid; i < n; i += 128u) {
        const int64_t tok = load_idx(indices, i);
        uint32_t r = UINT32_MAX;
        if (static_cast<uint64_t>(tok) < static_cast<uint64_t>(rows) &&
            (!has_padding_idx || tok != padding_idx)) {
            r = static_cast<uint32_t>(tok);
        }
        s_idx[i] = r;
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const uint32_t lt_mask = (1u << lane) - 1u;
    uint16_t *my_pos = s_pos[warp];
    uint32_t count = 0u;
    for (uint32_t base = 0u; base < n; base += 32u) {
        const uint32_t p = base + lane;
        const bool match = (p < n) && (s_idx[p] == row);
        const uint32_t m = __ballot_sync(0xffffffffu, match);
        if (m != 0u) {
            if (match) {
                my_pos[count + static_cast<uint32_t>(__popc(m & lt_mask))] =
                    static_cast<uint16_t>(p);
            }
            count += static_cast<uint32_t>(__popc(m));
        }
    }
    __syncwarp();

    const uint64_t src_outer_stride = static_cast<uint64_t>(n) * width;
    const uint64_t dst_outer_stride = static_cast<uint64_t>(rows) * width;
    const uint64_t dst_row_off = static_cast<uint64_t>(row) * width;

    if (count == 0u) {
        if (!accumulate) {
            for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
                VecT *dst_row = dst + o * dst_outer_stride + dst_row_off;
                for (uint32_t j = lane; j < width; j += 32u) {
                    store_vec(&dst_row[j], VecT{}, stream_dst);
                }
            }
        }
        return;
    }

    if (count == 1u) {
        const uint64_t src_row_off = static_cast<uint64_t>(my_pos[0]) * width;
        for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
            const VecT *src_row = src + o * src_outer_stride + src_row_off;
            VecT *dst_row = dst + o * dst_outer_stride + dst_row_off;
            for (uint32_t j = lane; j < width; j += 32u) {
                if (!accumulate) {
                    store_vec(&dst_row[j], __ldg(&src_row[j]), stream_dst);
                } else {
                    float a[VLEN], b[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], a);
                    vec_to_f32<ValT, VecT, VLEN>(__ldg(&src_row[j]), b);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) a[e] += b[e];
                    dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(a);
                }
            }
        }
        return;
    }

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const VecT *src_base = src + o * src_outer_stride;
        VecT *dst_row = dst + o * dst_outer_stride + dst_row_off;
        for (uint32_t j = lane; j < width; j += 32u) {
            float sum[VLEN];
            if (accumulate) {
                vec_to_f32<ValT, VecT, VLEN>(dst_row[j], sum);
            } else {
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] = 0.0f;
            }
            uint32_t k = 0u;
            for (; k + 3u < count; k += 4u) {
                const uint64_t p0 = my_pos[k];
                const uint64_t p1 = my_pos[k + 1u];
                const uint64_t p2 = my_pos[k + 2u];
                const uint64_t p3 = my_pos[k + 3u];
                const VecT x0 = __ldg(&src_base[p0 * width + j]);
                const VecT x1 = __ldg(&src_base[p1 * width + j]);
                const VecT x2 = __ldg(&src_base[p2 * width + j]);
                const VecT x3 = __ldg(&src_base[p3 * width + j]);
                float v[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(x0, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
                vec_to_f32<ValT, VecT, VLEN>(x1, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
                vec_to_f32<ValT, VecT, VLEN>(x2, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
                vec_to_f32<ValT, VecT, VLEN>(x3, v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
            }
            for (; k < count; ++k) {
                const uint64_t p0 = my_pos[k];
                float v[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(__ldg(&src_base[p0 * width + j]), v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
            }
            store_vec(&dst_row[j], f32_to_vec<ValT, VecT, VLEN>(sum), stream_dst);
        }
    }
}

template <typename IdxT>
static int launch_index_select_bwd_ballot(
    cudaStream_t stream,
    int val_dtype,
    uint64_t outer,
    uint32_t rows,
    uint32_t n,
    uint32_t width,
    int64_t padding_idx,
    int has_padding_idx,
    const IdxT *indices,
    const void *upstream,
    void *grad_dst,
    int accumulate,
    int stream_dst) {
    const uint32_t gx = (rows + 3u) / 4u;
    const uint32_t gy = static_cast<uint32_t>(std::min<uint64_t>(outer, 8ULL));
    dim3 grid(gx ? gx : 1u, gy, 1u);
    if (val_dtype == FA_IDX_VAL_F32) {
        index_select_bwd_ballot_kernel<float, float4, 4, IdxT><<<grid, 128, 0, stream>>>(
            outer, rows, n, width, padding_idx, has_padding_idx, indices,
            static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst),
            accumulate, stream_dst);
    } else if (val_dtype == FA_IDX_VAL_BF16) {
        index_select_bwd_ballot_kernel<__nv_bfloat16, uint4, 8, IdxT><<<grid, 128, 0, stream>>>(
            outer, rows, n, width, padding_idx, has_padding_idx, indices,
            static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
            accumulate, stream_dst);
    } else {
        index_select_bwd_ballot_kernel<__half, uint4, 8, IdxT><<<grid, 128, 0, stream>>>(
            outer, rows, n, width, padding_idx, has_padding_idx, indices,
            static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
            accumulate, stream_dst);
    }
    return rt(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 2b. 4-Warp Block-Split Sorted Reducer (outer == 1, V <= 2048, row_bytes == 1024).
// Pairs with the ultra-fast 3-kernel atomicSub dense prefix (count + scan + scatter):
// cold rows (count <= 32) run on warp 0 with register-only warp_bitonic_sort_32 (0 syncs);
// hot rows (32 < count <= 512) sort in 2 KiB SMEM via cub::BlockRadixSort and split
// deterministically across all 4 warps/block (and count > 512 splits after in-place sort).
// ---------------------------------------------------------------------------
template <typename ValT, typename VecT, int VLEN, int COLS_PER_LANE>
__global__ void index_rows_block_split_sorted_kernel(
    uint32_t rows,
    uint32_t width,
    uint32_t n_indices,
    int pos_end_bit,
    const uint32_t *__restrict__ starts,
    uint32_t *__restrict__ positions,
    const VecT *__restrict__ src,
    VecT *__restrict__ dst,
    int accumulate,
    int zero_empty) {
    constexpr unsigned W_WARPS = 4u;
    constexpr uint32_t ROW_FLOATS = COLS_PER_LANE * 32u * VLEN;
    using BlockSort512 = cub::BlockRadixSort<uint32_t, 128, 4>;
    __shared__ union {
        typename BlockSort512::TempStorage sort;
        float part[W_WARPS][ROW_FLOATS];
    } smem;
    __shared__ uint32_t s_pos[512];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint32_t start = __ldg(&starts[row]);
        const uint32_t end = __ldg(&starts[row + 1u]);
        const uint32_t count = end - start;
        if (count == 0u) {
            if (zero_empty && warp == 0u) {
                VecT *dst_row = dst + static_cast<uint64_t>(row) * width;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j < width) dst_row[j] = VecT{};
                }
            }
            continue;
        }
        VecT *dst_row = dst + static_cast<uint64_t>(row) * width;
        if (count == 1u) {
            if (warp == 0u) {
                const uint32_t p0 = __ldg(&positions[start]);
                const VecT *s0 = src + static_cast<uint64_t>(p0) * width;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    if (!accumulate) {
                        dst_row[j] = __ldg(&s0[j]);
                    } else {
                        float a[VLEN], b[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(dst_row[j], a);
                        vec_to_f32<ValT, VecT, VLEN>(__ldg(&s0[j]), b);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) a[e] += b[e];
                        dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(a);
                    }
                }
            }
            continue;
        }
        if (count <= 32u) {
            if (warp == 0u) {
                float sum[COLS_PER_LANE][VLEN];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (accumulate && j < width) {
                        vec_to_f32<ValT, VecT, VLEN>(dst_row[j], sum[c]);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] = 0.0f;
                    }
                }
                uint32_t r0 = (lane < count) ? __ldg(&positions[start + lane]) : UINT32_MAX;
                r0 = warp_bitonic_sort_32(r0, lane);
                uint32_t i = 0u;
                for (; i + 1u < count; i += 2u) {
                    const uint32_t p0 = __shfl_sync(0xffffffffu, r0, i);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, r0, i + 1u);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        if (j >= width) continue;
                        float v0[VLEN], v1[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(
                            __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                        vec_to_f32<ValT, VecT, VLEN>(
                            __ldg(&src[static_cast<uint64_t>(p1) * width + j]), v1);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] = (sum[c][e] + v0[e]) + v1[e];
                    }
                }
                if (i < count) {
                    const uint32_t p0 = __shfl_sync(0xffffffffu, r0, i);
                    #pragma unroll
                    for (int c = 0; c < COLS_PER_LANE; ++c) {
                        const uint32_t j = lane + c * 32u;
                        if (j >= width) continue;
                        float v0[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(
                            __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                        #pragma unroll
                        for (int e = 0; e < VLEN; ++e) sum[c][e] += v0[e];
                    }
                }
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j < width) dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(sum[c]);
                }
            }
            continue;
        }

        const uint32_t chunk = (count + W_WARPS - 1u) / W_WARPS;
        const uint32_t c_begin = warp * chunk;
        const uint32_t c_end = (c_begin + chunk < count) ? (c_begin + chunk) : count;
        float sum[COLS_PER_LANE][VLEN];
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            #pragma unroll
            for (int e = 0; e < VLEN; ++e) sum[c][e] = 0.0f;
        }

        if (count <= 512u) {
            uint32_t keys[4];
            const uint32_t base4 = tid * 4u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t idx = base4 + k;
                keys[k] = (idx < count) ? __ldg(&positions[start + idx]) : n_indices;
            }
            BlockSort512(smem.sort).Sort(keys, 0, pos_end_bit);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_pos[base4 + k] = keys[k];
            }
            __syncthreads();

            uint32_t i = c_begin;
            for (; i + 1u < c_end; i += 2u) {
                const uint32_t p0 = s_pos[i];
                const uint32_t p1 = s_pos[i + 1u];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    float v0[VLEN], v1[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p1) * width + j]), v1);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] = (sum[c][e] + v0[e]) + v1[e];
                }
            }
            if (i < c_end) {
                const uint32_t p0 = s_pos[i];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    float v0[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v0[e];
                }
            }
        } else {
            if (warp == 0u) {
                warp_oddeven_sort_inplace(positions + start, count, lane);
            }
            __syncthreads();
            uint32_t i = c_begin;
            for (; i + 1u < c_end; i += 2u) {
                const uint32_t p0 = positions[start + i];
                const uint32_t p1 = positions[start + i + 1u];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    float v0[VLEN], v1[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p1) * width + j]), v1);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] = (sum[c][e] + v0[e]) + v1[e];
                }
            }
            if (i < c_end) {
                const uint32_t p0 = positions[start + i];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    const uint32_t j = lane + c * 32u;
                    if (j >= width) continue;
                    float v0[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(
                        __ldg(&src[static_cast<uint64_t>(p0) * width + j]), v0);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[c][e] += v0[e];
                }
            }
        }

        // Wait until all warps finish reading smem.sort before writing smem.part (union safety).
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            const uint32_t base_f = (c * 32u + lane) * VLEN;
            #pragma unroll
            for (int e = 0; e < VLEN; ++e) smem.part[warp][base_f + e] = sum[c][e];
        }
        __syncthreads();
        if (warp == 0u) {
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                const uint32_t j = lane + c * 32u;
                if (j >= width) continue;
                float total[VLEN];
                if (accumulate) {
                    vec_to_f32<ValT, VecT, VLEN>(dst_row[j], total);
                } else {
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) total[e] = 0.0f;
                }
                const uint32_t base_f = (c * 32u + lane) * VLEN;
                #pragma unroll
                for (unsigned w = 0u; w < W_WARPS; ++w) {
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) total[e] += smem.part[w][base_f + e];
                }
                dst_row[j] = f32_to_vec<ValT, VecT, VLEN>(total);
            }
        }
        __syncthreads();
    }
}

// Single-block stable zero-atomic sort + direct dense range or RLE builder for N <= 8192.
// Replaces prepare_row_keys + CUB DeviceRadixSort + memset/index_row_ranges/RLE/Scan
// with ONE single kernel launch and zero atomics while preserving ascending pos order.
template <typename IdxT, int BLOCK_THREADS, int IPT, bool DENSE_RANGES>
__launch_bounds__(BLOCK_THREADS, 1)
__global__ void block_sort_row_indices_kernel(
    uint32_t n,
    uint32_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    int end_bit,
    const IdxT *__restrict__ indices,
    uint32_t *__restrict__ vals_out,
    uint32_t *__restrict__ unique_keys,
    uint32_t *__restrict__ run_offsets,
    uint32_t *__restrict__ run_counts,
    uint32_t *__restrict__ d_num_runs) {
    using BlockSortT = cub::BlockRadixSort<uint32_t, BLOCK_THREADS, IPT, uint32_t, 5>;
    using BlockScanT = cub::BlockScan<uint32_t, BLOCK_THREADS>;
    __shared__ union {
        typename BlockSortT::TempStorage sort;
        typename BlockScanT::TempStorage scan;
        struct {
            uint32_t first_key[BLOCK_THREADS];
            uint32_t last_key[BLOCK_THREADS];
            uint32_t valid_end;
        } meta;
    } temp;

    const uint32_t tid = threadIdx.x;
    if constexpr (DENSE_RANGES) {
        // Zero `ends` (stored in run_counts) inline, eliminating a separate cudaMemsetAsync.
        for (uint32_t i = tid; i < axis_dim; i += BLOCK_THREADS) {
            run_counts[i] = 0u;
        }
    }

    uint32_t keys[IPT];
    uint32_t vals[IPT];
    const uint32_t base = tid * IPT;
    #pragma unroll
    for (int i = 0; i < IPT; ++i) {
        const uint32_t pos = base + i;
        uint32_t key = axis_dim; // sentinel >= axis_dim (fits in end_bit = key_end_bit(axis_dim))
        if (pos < n) {
            const int64_t tok = load_idx(indices, pos);
            if ((uint64_t)tok < (uint64_t)axis_dim && (!has_padding_idx || tok != padding_idx)) {
                key = static_cast<uint32_t>(tok);
            }
        }
        keys[i] = key;
        vals[i] = pos;
    }

    BlockSortT(temp.sort).Sort(keys, vals, 0, end_bit);
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < IPT; ++i) {
        const uint32_t idx = base + i;
        if (idx < n) vals_out[idx] = vals[i];
    }

    temp.meta.first_key[tid] = keys[0];
    temp.meta.last_key[tid] = keys[IPT - 1];
    if constexpr (!DENSE_RANGES) {
        if (tid == 0) temp.meta.valid_end = 0u;
    }
    __syncthreads();

    const uint32_t prev_key = (tid == 0) ? UINT32_MAX : temp.meta.last_key[tid - 1];
    const uint32_t next_key = (tid + 1 < BLOCK_THREADS) ? temp.meta.first_key[tid + 1] : UINT32_MAX;

    if constexpr (DENSE_RANGES) {
        #pragma unroll
        for (int i = 0; i < IPT; ++i) {
            const uint32_t idx = base + i;
            if (idx >= n) break;
            const uint32_t k = keys[i];
            if (k >= axis_dim) break;
            const uint32_t pk = (i == 0) ? prev_key : keys[i - 1];
            const uint32_t nk = (idx + 1 == n) ? UINT32_MAX : ((i + 1 < IPT) ? keys[i + 1] : next_key);
            if (k != pk) run_offsets[k] = idx;
            if (k != nk) run_counts[k] = idx + 1;
        }
    } else {
        uint32_t local_starts = 0u;
        uint32_t found_valid_end = 0u;
        #pragma unroll
        for (int i = 0; i < IPT; ++i) {
            const uint32_t idx = base + i;
            if (idx >= n) break;
            const uint32_t k = keys[i];
            if (k >= axis_dim) break;
            const uint32_t pk = (i == 0) ? prev_key : keys[i - 1];
            const uint32_t nk = (idx + 1 == n) ? UINT32_MAX : ((i + 1 < IPT) ? keys[i + 1] : next_key);
            if (k != pk) ++local_starts;
            if (nk >= axis_dim) found_valid_end = idx + 1;
        }
        __syncthreads();
        uint32_t run_base = 0u;
        uint32_t total_runs = 0u;
        BlockScanT(temp.scan).ExclusiveSum(local_starts, run_base, total_runs);
        __syncthreads();
        if (found_valid_end) temp.meta.valid_end = found_valid_end;
        if (tid == 0) *d_num_runs = total_runs;

        uint32_t cursor = run_base;
        #pragma unroll
        for (int i = 0; i < IPT; ++i) {
            const uint32_t idx = base + i;
            if (idx >= n) break;
            const uint32_t k = keys[i];
            if (k >= axis_dim) break;
            const uint32_t pk = (i == 0) ? prev_key : keys[i - 1];
            if (k != pk) {
                unique_keys[cursor] = k;
                run_offsets[cursor] = idx;
                ++cursor;
            }
        }
        __syncthreads();
        const uint32_t valid_end = temp.meta.valid_end;
        for (uint32_t r = tid; r < total_runs; r += BLOCK_THREADS) {
            const uint32_t end_off = (r + 1 < total_runs) ? run_offsets[r + 1] : valid_end;
            run_counts[r] = end_off - run_offsets[r];
        }
    }
}

template <typename IdxT, bool DENSE_RANGES>
static int launch_block_sort_row_indices(
    cudaStream_t stream,
    uint32_t n,
    uint32_t axis_dim,
    int64_t padding_idx,
    int has_padding_idx,
    int end_bit,
    const void *indices,
    uint32_t *vals_out,
    uint32_t *unique_keys,
    uint32_t *run_offsets,
    uint32_t *run_counts,
    uint32_t *d_num_runs) {
    const IdxT *idx_ptr = static_cast<const IdxT *>(indices);
    if (n <= 512u) {
        block_sort_row_indices_kernel<IdxT, 128, 4, DENSE_RANGES><<<1, 128, 0, stream>>>(
            n, axis_dim, padding_idx, has_padding_idx, end_bit, idx_ptr,
            vals_out, unique_keys, run_offsets, run_counts, d_num_runs);
    } else if (n <= 4096u) {
        block_sort_row_indices_kernel<IdxT, 256, 16, DENSE_RANGES><<<1, 256, 0, stream>>>(
            n, axis_dim, padding_idx, has_padding_idx, end_bit, idx_ptr,
            vals_out, unique_keys, run_offsets, run_counts, d_num_runs);
    } else {
        block_sort_row_indices_kernel<IdxT, 512, 16, DENSE_RANGES><<<1, 512, 0, stream>>>(
            n, axis_dim, padding_idx, has_padding_idx, end_bit, idx_ptr,
            vals_out, unique_keys, run_offsets, run_counts, d_num_runs);
    }
    return rt(cudaGetLastError());
}

// The sorted keys have exactly one start and end per row. Zero end marks
// an absent row. This avoids run-length encoding, prefix scan and a separate
// full destination clear when a direct row table fits in O(num_indices).
__global__ void index_row_ranges(unsigned n, unsigned rows, const unsigned *keys,
                                 unsigned *starts, unsigned *ends) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned row = keys[i];
        if (row >= rows) continue;
        if (i == 0 || keys[i - 1] != row) starts[row] = i;
        if (i + 1 == n || keys[i + 1] != row) ends[row] = i + 1;
    }
}

template <typename ValT, typename VecT, int VLEN, int LANES>
__global__ void index_rows_dense(uint64_t outer, unsigned rows, unsigned n, unsigned width,
                                  const unsigned *__restrict__ starts,
                                  const unsigned *__restrict__ ends,
                                  const unsigned *__restrict__ positions,
                                  const VecT *__restrict__ src, VecT *__restrict__ dst,
                                  int accumulate) {
    constexpr unsigned GROUPS_PER_BLOCK = 128 / LANES;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned local_g = threadIdx.x / LANES;
    const unsigned tiles = (width + (LANES - 1)) / LANES;
    const uint64_t row_tiles = static_cast<uint64_t>(rows) * tiles;

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const VecT *batch_base = src + o * static_cast<uint64_t>(n) * width;
        VecT *dst_base = dst + o * static_cast<uint64_t>(rows) * width;
        for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * GROUPS_PER_BLOCK + local_g;
             t < row_tiles; t += static_cast<uint64_t>(gridDim.x) * GROUPS_PER_BLOCK) {
            unsigned row, j;
            if (tiles == 1u) {
                row = static_cast<unsigned>(t);
                j = lane;
            } else if (tiles == 2u) {
                row = static_cast<unsigned>(t >> 1);
                j = (static_cast<unsigned>(t & 1ULL) * LANES) + lane;
            } else {
                row = static_cast<unsigned>(t / tiles);
                j = static_cast<unsigned>(t - static_cast<uint64_t>(row) * tiles) * LANES + lane;
            }
            if (j >= width) continue;
            const unsigned end = __ldg(&ends[row]);
            const uint64_t d = static_cast<uint64_t>(row) * width + j;
            if (!end) {
                if (!accumulate) dst_base[d] = VecT{};
                continue;
            }
            const VecT *batch = batch_base + j;
            unsigned p = __ldg(&starts[row]);
            if (!accumulate && p + 1u == end) {
                dst_base[d] = batch[static_cast<uint64_t>(__ldg(&positions[p])) * width];
                continue;
            }
            float sum[VLEN] = {};
            if (accumulate) vec_to_f32<ValT, VecT, VLEN>(dst_base[d], sum);
            for (; p + 3u < end; p += 4u) {
                VecT chunk[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    chunk[u] = batch[static_cast<uint64_t>(__ldg(&positions[p + u])) * width];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float v[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(chunk[u], v);
                    #pragma unroll
                    for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
                }
            }
            for (; p < end; ++p) {
                float v[VLEN];
                vec_to_f32<ValT, VecT, VLEN>(
                    batch[static_cast<uint64_t>(__ldg(&positions[p])) * width], v);
                #pragma unroll
                for (int e = 0; e < VLEN; ++e) sum[e] += v[e];
            }
            dst_base[d] = f32_to_vec<ValT, VecT, VLEN>(sum);
        }
    }
}

template <typename ValT, typename VecT, int VLEN>
static int launch_index_rows_dense(
    cudaStream_t stream,
    uint64_t outer,
    unsigned rows,
    unsigned n,
    unsigned width,
    const unsigned *starts,
    const unsigned *ends,
    const unsigned *positions,
    const VecT *src,
    VecT *dst,
    int accumulate) {
    const unsigned gy = static_cast<unsigned>(std::min<uint64_t>(outer, 65535ULL));
    if (width <= 16u) {
        const unsigned gx = static_cast<unsigned>(std::min<uint64_t>((rows + 7ULL) / 8ULL, 65535ULL));
        dim3 grid(gx ? gx : 1u, gy, 1u);
        index_rows_dense<ValT, VecT, VLEN, 16><<<grid, 128, 0, stream>>>(
            outer, rows, n, width, starts, ends, positions, src, dst, accumulate);
    } else {
        const uint64_t row_tiles = static_cast<uint64_t>(rows) * ((width + 31u) / 32u);
        const unsigned gx = static_cast<unsigned>(std::min<uint64_t>((row_tiles + 3ULL) / 4ULL, 65535ULL));
        dim3 grid(gx ? gx : 1u, gy, 1u);
        index_rows_dense<ValT, VecT, VLEN, 32><<<grid, 128, 0, stream>>>(
            outer, rows, n, width, starts, ends, positions, src, dst, accumulate);
    }
    return rt(cudaGetLastError());
}

template <typename ValT, typename VecT, int VLEN, int LANES, int WORKERS>
__global__ void segmented_row_sum_vec_kernel(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const uint32_t *__restrict__ unique_keys,
    const uint32_t *__restrict__ run_counts,
    const uint32_t *__restrict__ run_offsets,
    const uint32_t *__restrict__ d_num_runs,
    const uint32_t *__restrict__ vals_out,
    const VecT *__restrict__ upstream,
    VecT *__restrict__ grad_dst,
    int accumulate) {
    uint32_t num_runs = *d_num_runs;
    uint32_t lane = threadIdx.x & (LANES - 1);
    uint32_t worker = threadIdx.x / LANES;
    __shared__ float smem[WORKERS * LANES * VLEN];

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const VecT *up_batch = upstream + o * num_indices * inner_vec;
        VecT *dst_batch = grad_dst + o * axis_dim * inner_vec;

        for (uint32_t r = blockIdx.x; r < num_runs; r += gridDim.x) {
            uint32_t row = unique_keys[r];
            if ((uint64_t)row >= axis_dim) continue;
            uint32_t start = run_offsets[r];
            uint32_t count = run_counts[r];
            if (count == 0) continue;

            if (count == 1) {
                if (worker == 0 && lane < inner_vec) {
                    uint32_t pos = vals_out[start];
                    VecT v = up_batch[(uint64_t)pos * inner_vec + lane];
                    uint64_t dst_idx = (uint64_t)row * inner_vec + lane;
                    if (accumulate) {
                        float a[VLEN], b[VLEN];
                        vec_to_f32<ValT, VecT, VLEN>(dst_batch[dst_idx], a);
                        vec_to_f32<ValT, VecT, VLEN>(v, b);
#pragma unroll
                        for (int e = 0; e < VLEN; ++e) a[e] += b[e];
                        dst_batch[dst_idx] = f32_to_vec<ValT, VecT, VLEN>(a);
                    } else {
                        dst_batch[dst_idx] = v;
                    }
                }
                continue;
            }

            float acc[VLEN];
#pragma unroll
            for (int e = 0; e < VLEN; ++e) acc[e] = 0.0f;

            if (lane < inner_vec) {
                for (uint32_t t = worker; t < count; t += WORKERS) {
                    uint32_t pos = vals_out[start + t];
                    VecT v = up_batch[(uint64_t)pos * inner_vec + lane];
                    float tmp[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(v, tmp);
#pragma unroll
                    for (int e = 0; e < VLEN; ++e) acc[e] += tmp[e];
                }
            }

            if constexpr (WORKERS > 1) {
                uint32_t sb = (worker * LANES + lane) * VLEN;
#pragma unroll
                for (int e = 0; e < VLEN; ++e) smem[sb + e] = acc[e];
                __syncthreads();
                if (worker == 0 && lane < inner_vec) {
                    uint32_t active_w = count < (uint32_t)WORKERS ? count : (uint32_t)WORKERS;
                    uint64_t dst_idx = (uint64_t)row * inner_vec + lane;
                    float total[VLEN];
                    if (accumulate) {
                        vec_to_f32<ValT, VecT, VLEN>(dst_batch[dst_idx], total);
                    } else {
#pragma unroll
                        for (int e = 0; e < VLEN; ++e) total[e] = 0.0f;
                    }
                    for (uint32_t u = 0; u < active_w; ++u) {
                        uint32_t rb = (u * LANES + lane) * VLEN;
#pragma unroll
                        for (int e = 0; e < VLEN; ++e) total[e] += smem[rb + e];
                    }
                    dst_batch[dst_idx] = f32_to_vec<ValT, VecT, VLEN>(total);
                }
                __syncthreads();
            } else if (lane < inner_vec) {
                uint64_t dst_idx = (uint64_t)row * inner_vec + lane;
                if (accumulate) {
                    float prev[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(dst_batch[dst_idx], prev);
#pragma unroll
                    for (int e = 0; e < VLEN; ++e) acc[e] += prev[e];
                }
                dst_batch[dst_idx] = f32_to_vec<ValT, VecT, VLEN>(acc);
            }
        }
    }
}

template <typename ValT, typename VecT, int VLEN>
__global__ void segmented_row_sum_wide_kernel(
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const uint32_t *__restrict__ unique_keys,
    const uint32_t *__restrict__ run_counts,
    const uint32_t *__restrict__ run_offsets,
    const uint32_t *__restrict__ d_num_runs,
    const uint32_t *__restrict__ vals_out,
    const VecT *__restrict__ upstream,
    VecT *__restrict__ grad_dst,
    int accumulate) {
    uint32_t num_runs = *d_num_runs;
    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const VecT *up_batch = upstream + o * num_indices * inner_vec;
        VecT *dst_batch = grad_dst + o * axis_dim * inner_vec;

        for (uint32_t r = blockIdx.x; r < num_runs; r += gridDim.x) {
            uint32_t row = unique_keys[r];
            if ((uint64_t)row >= axis_dim) continue;
            uint32_t start = run_offsets[r];
            uint32_t count = run_counts[r];
            if (count == 0) continue;

            for (uint64_t col = threadIdx.x; col < inner_vec; col += blockDim.x) {
                uint64_t dst_idx = (uint64_t)row * inner_vec + col;
                if (count == 1 && !accumulate) {
                    uint32_t pos = vals_out[start];
                    dst_batch[dst_idx] = up_batch[(uint64_t)pos * inner_vec + col];
                    continue;
                }
                float acc[VLEN];
                if (accumulate) {
                    vec_to_f32<ValT, VecT, VLEN>(dst_batch[dst_idx], acc);
                } else {
#pragma unroll
                    for (int e = 0; e < VLEN; ++e) acc[e] = 0.0f;
                }
                for (uint32_t t = 0; t < count; ++t) {
                    uint32_t pos = vals_out[start + t];
                    float tmp[VLEN];
                    vec_to_f32<ValT, VecT, VLEN>(up_batch[(uint64_t)pos * inner_vec + col], tmp);
#pragma unroll
                    for (int e = 0; e < VLEN; ++e) acc[e] += tmp[e];
                }
                dst_batch[dst_idx] = f32_to_vec<ValT, VecT, VLEN>(acc);
            }
        }
    }
}

template <typename ValT, typename VecT, int VLEN>
static int launch_segmented_row_sum_vec(
    cudaStream_t stream,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner_vec,
    const uint32_t *unique_keys,
    const uint32_t *run_counts,
    const uint32_t *run_offsets,
    const uint32_t *d_num_runs,
    const uint32_t *vals_out,
    const VecT *upstream,
    VecT *grad_dst,
    int accumulate) {
    uint32_t gx = (uint32_t)std::min<uint64_t>(std::min<uint64_t>(num_indices, axis_dim), 65535ULL);
    if (gx == 0) gx = 1;
    uint32_t gy = (uint32_t)std::min<uint64_t>(outer, 65535ULL);
    dim3 grid(gx, gy, 1);

    if (inner_vec <= 8) {
        segmented_row_sum_vec_kernel<ValT, VecT, VLEN, 8, 16><<<grid, 128, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, unique_keys, run_counts, run_offsets,
            d_num_runs, vals_out, upstream, grad_dst, accumulate);
    } else if (inner_vec <= 16) {
        segmented_row_sum_vec_kernel<ValT, VecT, VLEN, 16, 16><<<grid, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, unique_keys, run_counts, run_offsets,
            d_num_runs, vals_out, upstream, grad_dst, accumulate);
    } else if (inner_vec <= 32) {
        segmented_row_sum_vec_kernel<ValT, VecT, VLEN, 32, 8><<<grid, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, unique_keys, run_counts, run_offsets,
            d_num_runs, vals_out, upstream, grad_dst, accumulate);
    } else if (inner_vec <= 64) {
        segmented_row_sum_vec_kernel<ValT, VecT, VLEN, 64, 4><<<grid, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, unique_keys, run_counts, run_offsets,
            d_num_runs, vals_out, upstream, grad_dst, accumulate);
    } else {
        segmented_row_sum_wide_kernel<ValT, VecT, VLEN><<<grid, 256, 0, stream>>>(
            outer, axis_dim, num_indices, inner_vec, unique_keys, run_counts, run_offsets,
            d_num_runs, vals_out, upstream, grad_dst, accumulate);
    }
    return rt(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 3. Gather Forward / ScatterAdd Backward Kernels (Zero Workspace)
// ---------------------------------------------------------------------------

template <typename ValT, typename IdxT>
__global__ void gather_matched_inner1_kernel(
    uint64_t outer,
    uint64_t in_axis_dim,
    uint64_t idx_axis_dim,
    const ValT *__restrict__ input,
    const IdxT *__restrict__ indices,
    ValT *__restrict__ out,
    int accumulate) {
    uint64_t total = outer * idx_axis_dim;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        uint64_t o = (idx_axis_dim == 1) ? idx : (idx / idx_axis_dim);
        int64_t tok = load_idx(indices, idx);
        if ((uint64_t)tok < in_axis_dim) {
            ValT v = input[o * in_axis_dim + (uint64_t)tok];
            if (accumulate) {
                out[idx] = f32_to_val<ValT>(val_to_f32(out[idx]) + val_to_f32(v));
            } else {
                out[idx] = v;
            }
        }
    }
}

template <typename ValT, typename IdxT>
__global__ void gather_matched_u32_kernel(
    uint32_t in_axis_dim,
    uint32_t idx_axis_dim,
    uint32_t inner,
    uint32_t total,
    const ValT *__restrict__ input,
    const IdxT *__restrict__ indices,
    ValT *__restrict__ out,
    int accumulate) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        uint32_t tmp = idx / inner;
        uint32_t i = idx - tmp * inner;
        uint32_t o = (idx_axis_dim == 1) ? tmp : (tmp / idx_axis_dim);
        int64_t tok = load_idx(indices, idx);
        if ((uint64_t)tok < (uint64_t)in_axis_dim) {
            uint64_t src_off = ((uint64_t)o * in_axis_dim + (uint64_t)tok) * inner + i;
            ValT v = input[src_off];
            if (accumulate) {
                out[idx] = f32_to_val<ValT>(val_to_f32(out[idx]) + val_to_f32(v));
            } else {
                out[idx] = v;
            }
        }
    }
}

template <typename ValT, typename IdxT>
__global__ void gather_matched_u64_kernel(
    uint64_t in_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    uint64_t total,
    const ValT *__restrict__ input,
    const IdxT *__restrict__ indices,
    ValT *__restrict__ out,
    int accumulate) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        uint64_t tmp = idx / inner;
        uint64_t i = idx - tmp * inner;
        uint64_t o = (idx_axis_dim == 1) ? tmp : (tmp / idx_axis_dim);
        int64_t tok = load_idx(indices, idx);
        if ((uint64_t)tok < in_axis_dim) {
            uint64_t src_off = (o * in_axis_dim + (uint64_t)tok) * inner + i;
            ValT v = input[src_off];
            if (accumulate) {
                out[idx] = f32_to_val<ValT>(val_to_f32(out[idx]) + val_to_f32(v));
            } else {
                out[idx] = v;
            }
        }
    }
}

template <typename ValT, typename IdxT>
__global__ void gather_general_kernel(
    uint64_t total,
    uint64_t in_axis_dim,
    FaRankMeta meta,
    const ValT *__restrict__ input,
    const IdxT *__restrict__ indices,
    ValT *__restrict__ out,
    int accumulate) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; flat < total;
         flat += stride) {
        int64_t tok = load_idx(indices, flat);
        if ((uint64_t)tok >= in_axis_dim) continue;
        uint64_t rem = flat;
        uint64_t src_off = (uint64_t)tok * meta.target_strides[meta.axis];
        for (int j = meta.rank - 1; j >= 0; --j) {
            uint64_t d = meta.idx_dims[j];
            uint64_t coord = rem % d;
            rem /= d;
            if (j != meta.axis) {
                src_off += coord * meta.target_strides[j];
            }
        }
        ValT v = input[src_off];
        if (accumulate) {
            out[flat] = f32_to_val<ValT>(val_to_f32(out[flat]) + val_to_f32(v));
        } else {
            out[flat] = v;
        }
    }
}

template <typename ValT, typename IdxT>
static int dispatch_gather_fwd(
    cudaStream_t stream,
    int matched_other_dims,
    uint64_t outer,
    uint64_t in_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    uint64_t total,
    const FaRankMeta *meta_opt,
    const void *in_raw,
    const void *idx_raw,
    void *out_raw,
    int accumulate) {
    const ValT *input = static_cast<const ValT *>(in_raw);
    const IdxT *indices = static_cast<const IdxT *>(idx_raw);
    ValT *out = static_cast<ValT *>(out_raw);
    uint32_t blocks = (uint32_t)std::min<uint64_t>((total + 255) / 256, 65535ULL);
    if (matched_other_dims) {
        if (inner == 1) {
            gather_matched_inner1_kernel<ValT, IdxT><<<blocks, 256, 0, stream>>>(
                outer, in_axis_dim, idx_axis_dim, input, indices, out, accumulate);
        } else if (total <= UINT32_MAX && inner <= UINT32_MAX && in_axis_dim <= UINT32_MAX &&
                   idx_axis_dim <= UINT32_MAX) {
            gather_matched_u32_kernel<ValT, IdxT><<<blocks, 256, 0, stream>>>(
                (uint32_t)in_axis_dim,
                (uint32_t)idx_axis_dim,
                (uint32_t)inner,
                (uint32_t)total,
                input,
                indices,
                out,
                accumulate);
        } else {
            gather_matched_u64_kernel<ValT, IdxT><<<blocks, 256, 0, stream>>>(
                in_axis_dim, idx_axis_dim, inner, total, input, indices, out, accumulate);
        }
    } else {
        gather_general_kernel<ValT, IdxT><<<blocks, 256, 0, stream>>>(
            total, in_axis_dim, *meta_opt, input, indices, out, accumulate);
    }
    return rt(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 4. Deterministic Zero-Atomic ScatterAdd (Regime A Fiber & Regime B CUB)
// ---------------------------------------------------------------------------

// Regime A: 1 thread per unique (o, i) fiber, ascending k order, 0 atomics, 0 workspace.
template <typename ValT, typename IdxT>
__global__ void scatter_add_fiber_kernel(
    uint64_t outer,
    uint64_t out_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    const IdxT *__restrict__ indices,
    const ValT *__restrict__ src,
    ValT *__restrict__ out) {
    uint64_t total_fibers = outer * inner;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t fiber = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; fiber < total_fibers;
         fiber += stride) {
        uint64_t o = (inner == 1) ? fiber : (fiber / inner);
        uint64_t i = (inner == 1) ? 0 : (fiber - o * inner);
        uint64_t s_base = o * idx_axis_dim * inner + i;
        uint64_t d_base = o * out_axis_dim * inner + i;
        for (uint64_t k = 0; k < idx_axis_dim; ++k) {
            uint64_t p = s_base + k * inner;
            int64_t tok = load_idx(indices, p);
            if ((uint64_t)tok < out_axis_dim) {
                uint64_t dst_off = d_base + (uint64_t)tok * inner;
                if constexpr (sizeof(ValT) == 4) {
                    out[dst_off] += src[p];
                } else {
                    out[dst_off] =
                        f32_to_val<ValT>(val_to_f32(out[dst_off]) + val_to_f32(src[p]));
                }
            }
        }
    }
}

// Each group of lanes with the same destination contributes once in lane order.
// The shared row belongs to this warp alone.
__device__ __forceinline__ void warp_scatter(float *row, unsigned key, float value,
                                              unsigned width) {
    unsigned peers = __match_any_sync(0xffffffffu, key);
    if (key >= width) return;
    if ((peers & (peers - 1u)) == 0u) {
        row[key] += value;
        return;
    }
    unsigned lane = threadIdx.x & 31u;
    unsigned first = __ffs(peers) - 1u;
    float sum = (lane == first) ? row[key] : 0.0f;
    for (unsigned remaining = peers; remaining; remaining &= remaining - 1u) {
        float v = __shfl_sync(peers, value, __ffs(remaining) - 1u);
        if (lane == first) sum += v;
    }
    if (lane == first) row[key] = sum;
}

template <typename ValT, typename IdxT, unsigned WARPS, unsigned MAX_W>
__launch_bounds__(static_cast<int>(WARPS * 32u))
__global__ void scatter_short_rows(uint64_t outer, unsigned width, unsigned k,
                                   const IdxT *__restrict__ indices, const ValT *__restrict__ src,
                                   const ValT *base, ValT *out) {
    alignas(16) __shared__ float rows[WARPS][MAX_W];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    float *row = rows[warp];
    const bool aligned16 = is_aligned_16(out) && (!base || is_aligned_16(base));
    const bool vec16 = (sizeof(ValT) == 2 ? ((width & 7u) == 0u) : ((width & 3u) == 0u)) && aligned16;
    [[maybe_unused]] const bool vec8 = (sizeof(ValT) == 2) && !vec16 && ((width & 3u) == 0u) &&
        is_aligned_8(out) && (!base || is_aligned_8(base));

    for (uint64_t o = static_cast<uint64_t>(blockIdx.x) * WARPS + warp; o < outer;
         o += static_cast<uint64_t>(gridDim.x) * WARPS) {
        const uint64_t dst = o * width;
        if constexpr (sizeof(ValT) == 2) {
            if (vec16) {
                const unsigned width8 = width >> 3;
                if (base) {
                    const uint4 *base8 = reinterpret_cast<const uint4 *>(base + dst);
                    float4 *row4 = reinterpret_cast<float4 *>(row);
                    for (unsigned j = lane; j < width8; j += 32u) {
                        float v[8];
                        vec_to_f32<ValT, uint4, 8>(base8[j], v);
                        row4[j * 2u] = make_float4(v[0], v[1], v[2], v[3]);
                        row4[j * 2u + 1u] = make_float4(v[4], v[5], v[6], v[7]);
                    }
                } else {
                    float4 *row4 = reinterpret_cast<float4 *>(row);
                    const unsigned width_f4 = width >> 2;
                    for (unsigned j = lane; j < width_f4; j += 32u) {
                        row4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            } else if (vec8) {
                const unsigned width4 = width >> 2;
                const uint2 *base4 = base ? reinterpret_cast<const uint2 *>(base + dst) : nullptr;
                float4 *row4 = reinterpret_cast<float4 *>(row);
                for (unsigned j = lane; j < width4; j += 32u) {
                    if (base4) {
                        float v[4];
                        vec_to_f32<ValT, uint2, 4>(base4[j], v);
                        row4[j] = make_float4(v[0], v[1], v[2], v[3]);
                    } else {
                        row4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            } else {
                for (unsigned j = lane; j < width; j += 32u)
                    row[j] = base ? val_to_f32(base[dst + j]) : 0.0f;
            }
        } else {
            if (vec16) {
                const unsigned width4 = width >> 2;
                float4 *row4 = reinterpret_cast<float4 *>(row);
                if (base) {
                    const float4 *base4 = reinterpret_cast<const float4 *>(base + dst);
                    for (unsigned j = lane; j < width4; j += 32u) row4[j] = base4[j];
                } else {
                    for (unsigned j = lane; j < width4; j += 32u) {
                        row4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            } else {
                for (unsigned j = lane; j < width; j += 32u)
                    row[j] = base ? val_to_f32(base[dst + j]) : 0.0f;
            }
        }
        const uint64_t p = o * k + lane;
        const uint64_t tok = lane < k ? static_cast<uint64_t>(load_idx(indices, p)) : width;
        const float value = lane < k ? val_to_f32(src[p]) : 0.0f;
        __syncwarp();
        warp_scatter(row, tok < width ? static_cast<unsigned>(tok) : width, value, width);
        __syncwarp();
        if constexpr (sizeof(ValT) == 2) {
            if (vec16) {
                const unsigned width8 = width >> 3;
                uint4 *out8 = reinterpret_cast<uint4 *>(out + dst);
                const float4 *row4 = reinterpret_cast<const float4 *>(row);
                for (unsigned j = lane; j < width8; j += 32u) {
                    const float4 a = row4[j * 2u];
                    const float4 b = row4[j * 2u + 1u];
                    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    out8[j] = f32_to_vec<ValT, uint4, 8>(v);
                }
            } else if (vec8) {
                const unsigned width4 = width >> 2;
                uint2 *out4 = reinterpret_cast<uint2 *>(out + dst);
                const float4 *row4 = reinterpret_cast<const float4 *>(row);
                for (unsigned j = lane; j < width4; j += 32u) {
                    const float4 a = row4[j];
                    const float v[4] = {a.x, a.y, a.z, a.w};
                    out4[j] = f32_to_vec<ValT, uint2, 4>(v);
                }
            } else {
                for (unsigned j = lane; j < width; j += 32u)
                    out[dst + j] = f32_to_val<ValT>(row[j]);
            }
        } else {
            if (vec16) {
                const unsigned width4 = width >> 2;
                float4 *out4 = reinterpret_cast<float4 *>(out + dst);
                const float4 *row4 = reinterpret_cast<const float4 *>(row);
                for (unsigned j = lane; j < width4; j += 32u) out4[j] = row4[j];
            } else {
                for (unsigned j = lane; j < width; j += 32u)
                    out[dst + j] = f32_to_val<ValT>(row[j]);
            }
        }
        __syncwarp();
    }
}

// One block owns 32 adjacent fibers. The scatter is local to shared memory,
// leaving just one contiguous store per output, including untouched elements.
template <typename IdxT>
__launch_bounds__(128)
__global__ void scatter_fiber_tile(uint64_t tiles, unsigned width, unsigned k, unsigned inner,
                                   const IdxT *__restrict__ indices, const float *__restrict__ src,
                                   const float *base, float *out) {
    extern __shared__ float tile[];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const uint32_t inner_tiles = inner >> 5;
    for (uint64_t t = blockIdx.x; t < tiles; t += gridDim.x) {
        uint64_t o;
        if (inner_tiles == 1u) {
            o = t;
        } else if (inner_tiles == 2u) {
            o = t >> 1;
        } else {
            o = (tiles <= UINT32_MAX)
                ? static_cast<uint64_t>(static_cast<uint32_t>(t) / inner_tiles)
                : (t / inner_tiles);
        }
        const uint64_t i = (t - o * inner_tiles) * 32ULL + lane;
        const uint64_t dst = o * static_cast<uint64_t>(width) * inner + i;
        for (unsigned j = warp; j < width; j += 4u)
            tile[j * 32u + lane] = base ? base[dst + static_cast<uint64_t>(j) * inner] : 0.0f;
        __syncthreads();
        if (warp == 0u) {
            const uint64_t base_p = o * static_cast<uint64_t>(k) * inner + i;
            unsigned j = 0u;
            for (; j + 3u < k; j += 4u) {
                const uint64_t p0 = base_p + static_cast<uint64_t>(j) * inner;
                const uint64_t p1 = p0 + inner;
                const uint64_t p2 = p1 + inner;
                const uint64_t p3 = p2 + inner;
                const uint64_t k0 = static_cast<uint64_t>(load_idx(indices, p0));
                const uint64_t k1 = static_cast<uint64_t>(load_idx(indices, p1));
                const uint64_t k2 = static_cast<uint64_t>(load_idx(indices, p2));
                const uint64_t k3 = static_cast<uint64_t>(load_idx(indices, p3));
                const float v0 = __ldg(&src[p0]);
                const float v1 = __ldg(&src[p1]);
                const float v2 = __ldg(&src[p2]);
                const float v3 = __ldg(&src[p3]);
                if (k0 < width) tile[static_cast<unsigned>(k0) * 32u + lane] += v0;
                if (k1 < width) tile[static_cast<unsigned>(k1) * 32u + lane] += v1;
                if (k2 < width) tile[static_cast<unsigned>(k2) * 32u + lane] += v2;
                if (k3 < width) tile[static_cast<unsigned>(k3) * 32u + lane] += v3;
            }
            for (; j < k; ++j) {
                const uint64_t p = base_p + static_cast<uint64_t>(j) * inner;
                const uint64_t key = static_cast<uint64_t>(load_idx(indices, p));
                const float v = __ldg(&src[p]);
                if (key < width) tile[static_cast<unsigned>(key) * 32u + lane] += v;
            }
        }
        __syncthreads();
        for (unsigned j = warp; j < width; j += 4u)
            out[dst + static_cast<uint64_t>(j) * inner] = tile[j * 32u + lane];
        __syncthreads();
    }
}

// 8-warp-per-block (256 threads, 32 KiB SMEM for bins=1024 -> 512 warps in 1 wave on T4/L4,
// only 4 iterations/warp) warp-privatized histogram with collision-free fast-path warp_scatter.
template <typename IdxT>
__global__ void scatter_histograms(unsigned n, unsigned bins, const IdxT *__restrict__ indices,
                                   const float *__restrict__ src, float *__restrict__ partials) {
    extern __shared__ float local[];
    const unsigned tid = threadIdx.x;
    if ((bins & 3u) == 0u) {
        float4 *local4 = reinterpret_cast<float4 *>(local);
        const unsigned vecs = bins << 1; // 8 * bins / 4
        for (unsigned j = tid; j < vecs; j += 256u) local4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (unsigned j = tid; j < 8u * bins; j += 256u) local[j] = 0.0f;
    }
    __syncthreads();
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    float *row = local + warp * bins;
    const unsigned per_chunk = (((n + gridDim.x - 1u) / gridDim.x) + 31u) & ~31u;
    const unsigned c_start = blockIdx.x * per_chunk;
    const unsigned c_end = (c_start + per_chunk < n) ? (c_start + per_chunk) : n;
    for (unsigned start = c_start + (tid & ~31u); start < c_end; start += 256u) {
        const unsigned p = start + lane;
        const uint64_t key = p < c_end ? static_cast<uint64_t>(load_idx(indices, p)) : bins;
        warp_scatter(row, key < bins ? static_cast<unsigned>(key) : bins,
                     p < c_end ? src[p] : 0.0f, bins);
        __syncwarp();
    }
    __syncthreads();
    float *dst = partials + static_cast<size_t>(blockIdx.x) * bins;
    if ((bins & 3u) == 0u && is_aligned_16(dst)) {
        const unsigned b4 = bins >> 2;
        float4 *dst4 = reinterpret_cast<float4 *>(dst);
        for (unsigned j = tid; j < b4; j += 256u) {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
            #pragma unroll 1
            for (unsigned w = 0u; w < 8u; ++w) {
                const float4 v = reinterpret_cast<const float4 *>(local + w * bins)[j];
                sx += v.x;
                sy += v.y;
                sz += v.z;
                sw += v.w;
            }
            dst4[j] = make_float4(sx, sy, sz, sw);
        }
    } else {
        for (unsigned j = tid; j < bins; j += 256u) {
            float total = 0.0f;
            #pragma unroll 1
            for (unsigned w = 0u; w < 8u; ++w) total += local[w * bins + j];
            dst[j] = total;
        }
    }
}

__global__ void scatter_histogram_finish(unsigned bins, unsigned chunks, const float *partials,
                                         const float *base, float *out) {
    const unsigned j = blockIdx.x * 32u + (threadIdx.x & 31u);
    const unsigned warp = threadIdx.x >> 5;
    __shared__ float sums[8][32];
    float sum = 0.0f;
    if (j < bins) {
        for (unsigned t = warp; t < chunks; t += 8u) sum += partials[t * bins + j];
    }
    sums[warp][threadIdx.x & 31u] = sum;
    __syncthreads();
    if (warp == 0u && j < bins) {
        float total = base ? base[j] : 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[w][threadIdx.x];
        out[j] = total;
    }
}

// Regime B Step 1: Compute (dst_flat, val_f32) pairs for CUB SortPairs + ReduceByKey.
template <typename ValT, typename IdxT>
__global__ void prepare_scatter_matched_kernel(
    uint32_t src_len,
    uint64_t out_axis_dim,
    uint64_t idx_axis_dim,
    uint64_t inner,
    uint32_t out_len,
    const IdxT *__restrict__ indices,
    const ValT *__restrict__ src,
    uint32_t *__restrict__ keys_in,
    float *__restrict__ fvals_in) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t flat = blockIdx.x * blockDim.x + threadIdx.x; flat < src_len; flat += stride) {
        uint64_t tmp = (inner == 1) ? (uint64_t)flat : ((uint64_t)flat / inner);
        uint64_t i = (inner == 1) ? 0 : ((uint64_t)flat - tmp * inner);
        uint64_t o = (idx_axis_dim == 1) ? tmp : (tmp / idx_axis_dim);
        int64_t tok = load_idx(indices, flat);
        if ((uint64_t)tok < out_axis_dim) {
            uint64_t dst = (o * out_axis_dim + (uint64_t)tok) * inner + i;
            keys_in[flat] = static_cast<uint32_t>(dst);
            fvals_in[flat] = val_to_f32(src[flat]);
        } else {
            keys_in[flat] = out_len; // sentinel
            fvals_in[flat] = 0.0f;
        }
    }
}

template <typename ValT, typename IdxT>
__global__ void prepare_scatter_general_kernel(
    uint32_t src_len,
    uint64_t out_axis_dim,
    uint32_t out_len,
    FaRankMeta meta,
    const IdxT *__restrict__ indices,
    const ValT *__restrict__ src,
    uint32_t *__restrict__ keys_in,
    float *__restrict__ fvals_in) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t flat = blockIdx.x * blockDim.x + threadIdx.x; flat < src_len; flat += stride) {
        int64_t tok = load_idx(indices, flat);
        if ((uint64_t)tok >= out_axis_dim) {
            keys_in[flat] = out_len;
            fvals_in[flat] = 0.0f;
            continue;
        }
        uint64_t rem = flat;
        uint64_t dst = (uint64_t)tok * meta.target_strides[meta.axis];
        for (int j = meta.rank - 1; j >= 0; --j) {
            uint64_t d = meta.idx_dims[j];
            uint64_t coord = rem % d;
            rem /= d;
            if (j != meta.axis) {
                dst += coord * meta.target_strides[j];
            }
        }
        keys_in[flat] = static_cast<uint32_t>(dst);
        fvals_in[flat] = val_to_f32(src[flat]);
    }
}

// Regime B Step 4: Write strictly unique reduced destination elements (0 atomics).
template <typename ValT>
__global__ void scatter_write_unique_kernel(
    uint32_t out_len,
    const uint32_t *__restrict__ unique_keys,
    const float *__restrict__ reduced_vals,
    const uint32_t *__restrict__ d_num_runs,
    ValT *__restrict__ out,
    int add_onto_out) {
    uint32_t num_unique = *d_num_runs;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < num_unique; r += stride) {
        uint32_t dst = unique_keys[r];
        if (dst < out_len) {
            float v = reduced_vals[r];
            if (add_onto_out) {
                out[dst] = f32_to_val<ValT>(val_to_f32(out[dst]) + v);
            } else {
                out[dst] = f32_to_val<ValT>(v);
            }
        }
    }
}

static std::atomic<uint64_t> g_fiber_carveout_devices{0};

} // namespace

// ---------------------------------------------------------------------------
// Scratch Lifecycle
// ---------------------------------------------------------------------------

struct FaIndexScratch {
    int device;
    void *base_ptr;
    size_t total_bytes;
    int kind; // 0 = embed/index_select bwd, 1 = scatter Regime B
    uint32_t capacity;
    int end_bit;

    uint32_t *keys_in;
    uint32_t *keys_out;
    uint32_t *vals_in;
    uint32_t *vals_out;
    uint32_t *unique_keys;
    uint32_t *run_counts;
    uint32_t *run_offsets;
    uint32_t *chain_head;
    float *split_n_partials;
    uint32_t split_n_chunks;
    float *fvals_in;
    float *fvals_out;
    float *reduced_vals;
    uint32_t *d_num_runs;
    void *cub_temp;
    size_t cub_temp_bytes;
};

extern "C" {

int fa_cuda_index_scratch_create_embed_bwd(
    Context *ctx,
    uint64_t outer,
    uint64_t num_indices,
    uint64_t axis_dim,
    uint64_t inner,
    int val_dtype,
    size_t *workspace_bytes_out,
    FaIndexScratch **out) {
    int status = activate(ctx);
    if (status != 0) return status;
    if (num_indices == 0) {
        FaIndexScratch *s = new (std::nothrow) FaIndexScratch{};
        if (!s) return 1002;
        s->device = ctx->device;
        s->kind = 0;
        *workspace_bytes_out = 0;
        *out = s;
        return 0;
    }
    if (num_indices > INT32_MAX || axis_dim >= UINT32_MAX) return 1001;

    int n = static_cast<int>(num_indices);
    int end_bit = key_end_bit(axis_dim);
    size_t sort_temp = 0;
    size_t rle_temp = 0;
    size_t scan_temp = 0;
    cudaError_t err = cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort_temp,
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        n,
        0,
        end_bit,
        ctx->stream);
    if (err != cudaSuccess) return rt(err);
    err = cub::DeviceRunLengthEncode::Encode(
        nullptr,
        rle_temp,
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        n,
        ctx->stream);
    if (err != cudaSuccess) return rt(err);
    err = cub::DeviceScan::ExclusiveSum(
        nullptr,
        scan_temp,
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        n,
        ctx->stream);
    if (err != cudaSuccess) return rt(err);

    size_t cub_bytes = std::max({sort_temp, rle_temp, scan_temp, size_t(16)});
    size_t arr_bytes = align_up(num_indices * sizeof(uint32_t), 256);
    size_t range_bytes = axis_dim <= 2 * num_indices
        ? std::max(arr_bytes, align_up((axis_dim + 1) * sizeof(uint32_t), 256)) : arr_bytes;
    size_t head_bytes = (axis_dim > 2048ULL && axis_dim <= 65536ULL)
        ? align_up(axis_dim * sizeof(uint32_t), 256) : 0;
    const uint64_t row_bytes = inner * val_elem_bytes(val_dtype);
    const uint32_t split_s =
        embed_bwd_split_n_chunks(outer, axis_dim, num_indices, row_bytes, inner);
    size_t split_n_bytes = (split_s > 1u)
        ? align_up(static_cast<size_t>(split_s) * axis_dim * inner * sizeof(float), 256) : 0;

    size_t off = 0;
    size_t off_keys_in = off; off += range_bytes;
    size_t off_keys_out = off; off += range_bytes;
    size_t off_vals_in = off; off += arr_bytes;
    size_t off_vals_out = off; off += arr_bytes;
    size_t off_unique = off; off += arr_bytes;
    size_t off_counts = off; off += range_bytes;
    size_t off_offsets = off; off += range_bytes;
    size_t off_chain_head = off; off += head_bytes;
    size_t off_split_n = off; off += split_n_bytes;
    size_t off_num_runs = off; off += 256;
    size_t off_cub = off; off += align_up(cub_bytes, 256);

    void *raw = nullptr;
    err = cudaMalloc(&raw, off);
    if (err != cudaSuccess) return rt(err);
    err = cudaMemsetAsync(raw, 0, off, ctx->stream);
    if (err != cudaSuccess) {
        cudaFree(raw);
        return rt(err);
    }

    FaIndexScratch *s = new (std::nothrow) FaIndexScratch{};
    if (!s) {
        cudaFree(raw);
        return 1002;
    }
    char *base = static_cast<char *>(raw);
    s->device = ctx->device;
    s->base_ptr = raw;
    s->total_bytes = off;
    s->kind = 0;
    s->capacity = static_cast<uint32_t>(num_indices);
    s->end_bit = end_bit;
    s->keys_in = reinterpret_cast<uint32_t *>(base + off_keys_in);
    s->keys_out = reinterpret_cast<uint32_t *>(base + off_keys_out);
    s->vals_in = reinterpret_cast<uint32_t *>(base + off_vals_in);
    s->vals_out = reinterpret_cast<uint32_t *>(base + off_vals_out);
    s->unique_keys = reinterpret_cast<uint32_t *>(base + off_unique);
    s->run_counts = reinterpret_cast<uint32_t *>(base + off_counts);
    s->run_offsets = reinterpret_cast<uint32_t *>(base + off_offsets);
    s->chain_head = head_bytes > 0 ? reinterpret_cast<uint32_t *>(base + off_chain_head) : nullptr;
    s->split_n_partials = split_n_bytes > 0
        ? reinterpret_cast<float *>(base + off_split_n) : nullptr;
    s->split_n_chunks = split_s;
    s->d_num_runs = reinterpret_cast<uint32_t *>(base + off_num_runs);
    s->cub_temp = base + off_cub;
    s->cub_temp_bytes = cub_bytes;

    *workspace_bytes_out = off;
    *out = s;
    return 0;
}

int fa_cuda_index_scratch_create_scatter(
    Context *ctx,
    uint64_t num_elements,
    uint64_t out_len,
    size_t *workspace_bytes_out,
    FaIndexScratch **out) {
    int status = activate(ctx);
    if (status != 0) return status;
    if (num_elements == 0 || out_len == 0) {
        FaIndexScratch *s = new (std::nothrow) FaIndexScratch{};
        if (!s) return 1002;
        s->device = ctx->device;
        s->kind = 1;
        *workspace_bytes_out = 0;
        *out = s;
        return 0;
    }
    if (num_elements > INT32_MAX || out_len >= UINT32_MAX) return 1001;

    // Prefer 64 KiB SMEM carveout on Turing+ so 32 KiB 8-warp scatter_histograms runs 2 blocks/SM.
    cudaFuncSetAttribute(
        scatter_histograms<int64_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        scatter_histograms<uint32_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();

    int m = static_cast<int>(num_elements);
    int end_bit = key_end_bit(out_len);
    size_t sort_temp = 0;
    size_t rbk_temp = 0;
    cudaError_t err = cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort_temp,
        static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<const float *>(nullptr),
        static_cast<float *>(nullptr),
        m,
        0,
        end_bit,
        ctx->stream);
    if (err != cudaSuccess) return rt(err);
    err = cub::DeviceReduce::ReduceByKey(
        nullptr,
        rbk_temp,
        static_cast<uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        static_cast<float *>(nullptr),
        static_cast<float *>(nullptr),
        static_cast<uint32_t *>(nullptr),
        FaFloatAdd{},
        m,
        ctx->stream);
    if (err != cudaSuccess) return rt(err);

    size_t cub_bytes = std::max({sort_temp, rbk_temp, size_t(16)});
    size_t arr_bytes = align_up(num_elements * sizeof(uint32_t), 256);

    size_t off = 0;
    size_t off_keys_in = off; off += arr_bytes;
    size_t off_keys_out = off; off += arr_bytes;
    size_t off_fvals_in = off; off += arr_bytes;
    size_t off_fvals_out = off; off += arr_bytes;
    size_t off_unique = off; off += arr_bytes;
    size_t off_reduced = off; off += arr_bytes;
    size_t off_num_runs = off; off += 256;
    size_t off_cub = off; off += align_up(cub_bytes, 256);

    void *raw = nullptr;
    err = cudaMalloc(&raw, off);
    if (err != cudaSuccess) return rt(err);
    err = cudaMemsetAsync(raw, 0, off, ctx->stream);
    if (err != cudaSuccess) {
        cudaFree(raw);
        return rt(err);
    }

    FaIndexScratch *s = new (std::nothrow) FaIndexScratch{};
    if (!s) {
        cudaFree(raw);
        return 1002;
    }
    char *base = static_cast<char *>(raw);
    s->device = ctx->device;
    s->base_ptr = raw;
    s->total_bytes = off;
    s->kind = 1;
    s->capacity = static_cast<uint32_t>(num_elements);
    s->end_bit = end_bit;
    s->keys_in = reinterpret_cast<uint32_t *>(base + off_keys_in);
    s->keys_out = reinterpret_cast<uint32_t *>(base + off_keys_out);
    s->fvals_in = reinterpret_cast<float *>(base + off_fvals_in);
    s->fvals_out = reinterpret_cast<float *>(base + off_fvals_out);
    s->unique_keys = reinterpret_cast<uint32_t *>(base + off_unique);
    s->reduced_vals = reinterpret_cast<float *>(base + off_reduced);
    s->d_num_runs = reinterpret_cast<uint32_t *>(base + off_num_runs);
    s->cub_temp = base + off_cub;
    s->cub_temp_bytes = cub_bytes;

    *workspace_bytes_out = off;
    *out = s;
    return 0;
}

void fa_cuda_index_scratch_destroy(FaIndexScratch *scratch) {
    if (!scratch) return;
    cudaSetDevice(scratch->device);
    if (scratch->base_ptr) {
        cudaFree(scratch->base_ptr);
    }
    delete scratch;
}

int fa_cuda_scatter_fiber_prepare(Context *ctx) {
    int status = activate(ctx);
    if (status != 0) return status;
    const int dev = ctx->device;
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
        if ((g_fiber_carveout_devices.load(std::memory_order_relaxed) & bit) != 0ULL) {
            return 0;
        }
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx->stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return 0;
    }
    cudaFuncSetAttribute(
        scatter_fiber_tile<int64_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        scatter_fiber_tile<uint32_t>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();
    if (dev >= 0 && dev < 64) {
        g_fiber_carveout_devices.fetch_or(
            1ULL << static_cast<unsigned>(dev), std::memory_order_relaxed);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Public C Entry Points
// ---------------------------------------------------------------------------

int fa_cuda_embedding_fwd_typed(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t vocab_size,
    uint64_t embed_dim,
    uint64_t num_indices,
    const void *table,
    const void *indices,
    void *out) {
    return fa_cuda_index_select_fwd_typed(
        ctx, val_dtype, idx_dtype, 1, vocab_size, num_indices, embed_dim, table, indices, out);
}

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
    void *out) {
    int status = activate(ctx);
    if (status != 0) return status;
    if (outer == 0 || num_indices == 0 || inner == 0) return 0;

    if (val_dtype == FA_IDX_VAL_F32) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_index_select_fwd<float, int64_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out)
            : dispatch_index_select_fwd<float, uint32_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out);
    }
    if (val_dtype == FA_IDX_VAL_BF16) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_index_select_fwd<__nv_bfloat16, int64_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out)
            : dispatch_index_select_fwd<__nv_bfloat16, uint32_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out);
    }
    if (val_dtype == FA_IDX_VAL_F16) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_index_select_fwd<__half, int64_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out)
            : dispatch_index_select_fwd<__half, uint32_t>(
                  ctx->stream, outer, axis_dim, num_indices, inner, input, indices, out);
    }
    return 1001;
}

static int run_row_scatter_bwd_impl(
    Context *ctx,
    int val_dtype,
    int idx_dtype,
    uint64_t outer,
    uint64_t axis_dim,
    uint64_t num_indices,
    uint64_t inner,
    int64_t padding_idx,
    int has_padding_idx,
    FaIndexScratch *scratch,
    const void *indices,
    const void *upstream,
    void *grad_dst,
    int accumulate) {
    int status = activate(ctx);
    if (status != 0) return status;

    uint64_t dst_elems = outer * axis_dim * inner;
    const unsigned vec_len = val_dtype == FA_IDX_VAL_F32 ? 4u : 8u;
    const uint64_t row_bytes = inner * val_elem_bytes(val_dtype);
    const bool aligned16 = is_aligned_16(upstream) && is_aligned_16(grad_dst);
    const bool dense_rows = axis_dim > 0 && axis_dim <= 2 * num_indices &&
        inner >= 64 && inner <= UINT32_MAX && inner % vec_len == 0 && aligned16;

    const bool use_row_striped = outer == 1ULL && axis_dim > 0 && axis_dim <= 2048ULL &&
        num_indices > 0 && (row_bytes == 256ULL || row_bytes == 512ULL) && aligned16;
    const bool use_linked_list = outer == 1ULL && axis_dim > 2048ULL && axis_dim <= 65536ULL &&
        num_indices > 0 && (row_bytes == 256ULL || row_bytes == 512ULL || row_bytes == 1024ULL) &&
        aligned16;
    const bool use_ballot_small_k = outer > 1ULL && dense_rows && num_indices <= 512ULL;

    const bool handles_zero_inline = use_row_striped || use_linked_list || dense_rows;
    if (!handles_zero_inline && !accumulate && dst_elems > 0) {
        cudaError_t zerr = cudaMemsetAsync(
            grad_dst, 0, dst_elems * val_elem_bytes(val_dtype), ctx->stream);
        if (zerr != cudaSuccess) return rt(zerr);
    }
    if (outer == 0 || num_indices == 0 || inner == 0 || axis_dim == 0) return 0;

    uint32_t n = static_cast<uint32_t>(num_indices);
    if (use_row_striped) {
        const uint32_t v32 = static_cast<uint32_t>(axis_dim);
        if (scratch && scratch->split_n_partials && scratch->split_n_chunks > 1u && n >= 2048u) {
            return idx_dtype == FA_IDX_I64
                ? launch_embed_bwd_row_striped_split_n<int64_t>(
                      ctx->stream, val_dtype, n, v32, row_bytes, scratch->split_n_chunks,
                      padding_idx, has_padding_idx,
                      static_cast<const int64_t *>(indices), upstream,
                      scratch->split_n_partials, grad_dst, accumulate)
                : launch_embed_bwd_row_striped_split_n<uint32_t>(
                      ctx->stream, val_dtype, n, v32, row_bytes, scratch->split_n_chunks,
                      padding_idx, has_padding_idx,
                      static_cast<const uint32_t *>(indices), upstream,
                      scratch->split_n_partials, grad_dst, accumulate);
        }
        return idx_dtype == FA_IDX_I64
            ? launch_embed_bwd_row_striped<int64_t>(
                  ctx->stream, val_dtype, n, v32, row_bytes, padding_idx, has_padding_idx,
                  static_cast<const int64_t *>(indices), upstream, grad_dst, accumulate)
            : launch_embed_bwd_row_striped<uint32_t>(
                  ctx->stream, val_dtype, n, v32, row_bytes, padding_idx, has_padding_idx,
                  static_cast<const uint32_t *>(indices), upstream, grad_dst, accumulate);
    }

    if (use_linked_list) {
        const uint32_t v32 = static_cast<uint32_t>(axis_dim);
        const uint32_t tok_blocks = static_cast<uint32_t>(
            std::min<uint64_t>((num_indices + 127ULL) / 128ULL, 65535ULL));
        if (idx_dtype == FA_IDX_I64) {
            build_row_chains_kernel<int64_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                n, v32, padding_idx, has_padding_idx,
                static_cast<const int64_t *>(indices), scratch->chain_head,
                scratch->vals_in, scratch->d_num_runs);
        } else {
            build_row_chains_kernel<uint32_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                n, v32, padding_idx, has_padding_idx,
                static_cast<const uint32_t *>(indices), scratch->chain_head,
                scratch->vals_in, scratch->d_num_runs);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return rt(err);

        const uint64_t dst_bytes = dst_elems * val_elem_bytes(val_dtype);
        const size_t l2_thresh = ctx->l2_bytes > 0 ? (ctx->l2_bytes * 3ULL / 4ULL) : (4ULL << 20);
        const int stream_dst = (!accumulate && dst_bytes >= l2_thresh) ? 1 : 0;
        return launch_reduce_row_chains(
            ctx->stream, val_dtype, v32, row_bytes, scratch->chain_head, scratch->vals_in,
            scratch->keys_out, scratch->d_num_runs, upstream, grad_dst, accumulate, stream_dst);
    }

    if (use_ballot_small_k) {
        const uint32_t v32 = static_cast<uint32_t>(axis_dim);
        const uint32_t width = static_cast<uint32_t>(inner / vec_len);
        const uint64_t dst_bytes = dst_elems * val_elem_bytes(val_dtype);
        const size_t l2_thresh = ctx->l2_bytes > 0 ? (ctx->l2_bytes * 3ULL / 4ULL) : (4ULL << 20);
        const int stream_dst = (!accumulate && dst_bytes >= l2_thresh) ? 1 : 0;
        return idx_dtype == FA_IDX_I64
            ? launch_index_select_bwd_ballot<int64_t>(
                  ctx->stream, val_dtype, outer, v32, n, width, padding_idx, has_padding_idx,
                  static_cast<const int64_t *>(indices), upstream, grad_dst, accumulate, stream_dst)
            : launch_index_select_bwd_ballot<uint32_t>(
                  ctx->stream, val_dtype, outer, v32, n, width, padding_idx, has_padding_idx,
                  static_cast<const uint32_t *>(indices), upstream, grad_dst, accumulate, stream_dst);
    }

    const bool use_warp_bucket_sort = outer == 1 && dense_rows && axis_dim <= 2048u &&
        row_bytes == 1024ULL;
    if (use_warp_bucket_sort) {
        const uint32_t v32 = static_cast<uint32_t>(axis_dim);
        // When !accumulate, write every output row once inside the reducer (zeroing empty rows
        // inline via zero_empty=1) to eliminate cudaMemsetAsync and avoid double-writing active
        // rows. When accumulate != 0 (no memset), compact active rows to skip empty rows cleanly.
        const bool compact_active = (accumulate != 0) && (axis_dim > num_indices);
        const uint64_t dst_bytes = dst_elems * val_elem_bytes(val_dtype);
        const size_t l2_thresh = ctx->l2_bytes > 0 ? (ctx->l2_bytes * 3ULL / 4ULL) : (4ULL << 20);
        const int stream_dst = (!accumulate && dst_bytes >= l2_thresh) ? 1 : 0;

        cudaError_t err = cudaSuccess;
        if (v32 <= 2048u && n <= 16384u && !compact_active) {
            if (n <= 8192u) {
                if (idx_dtype == FA_IDX_I64) {
                    smem_count_scan_scatter_dense_kernel<int64_t, 8><<<1, 1024, 0, ctx->stream>>>(
                        n, v32, padding_idx, has_padding_idx,
                        static_cast<const int64_t *>(indices),
                        scratch->run_offsets, scratch->vals_out);
                } else {
                    smem_count_scan_scatter_dense_kernel<uint32_t, 8><<<1, 1024, 0, ctx->stream>>>(
                        n, v32, padding_idx, has_padding_idx,
                        static_cast<const uint32_t *>(indices),
                        scratch->run_offsets, scratch->vals_out);
                }
            } else {
                if (idx_dtype == FA_IDX_I64) {
                    smem_count_scan_scatter_dense_kernel<int64_t, 16><<<1, 1024, 0, ctx->stream>>>(
                        n, v32, padding_idx, has_padding_idx,
                        static_cast<const int64_t *>(indices),
                        scratch->run_offsets, scratch->vals_out);
                } else {
                    smem_count_scan_scatter_dense_kernel<uint32_t, 16><<<1, 1024, 0, ctx->stream>>>(
                        n, v32, padding_idx, has_padding_idx,
                        static_cast<const uint32_t *>(indices),
                        scratch->run_offsets, scratch->vals_out);
                }
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);
        } else {
            const uint32_t tok_blocks = static_cast<uint32_t>(
                std::min<uint64_t>((num_indices + 127ULL) / 128ULL, 65535ULL));
            if (idx_dtype == FA_IDX_I64) {
                count_rows_dense_kernel<int64_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                    n, v32, padding_idx, has_padding_idx,
                    static_cast<const int64_t *>(indices), scratch->keys_in);
            } else {
                count_rows_dense_kernel<uint32_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                    n, v32, padding_idx, has_padding_idx,
                    static_cast<const uint32_t *>(indices), scratch->keys_in);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);

            if (compact_active) {
                if ((v32 & 3u) == 0u && v32 <= 2048u) {
                    scan_rows_dense_vec4_kernel<256, 2, true><<<1, 256, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets,
                        scratch->unique_keys, scratch->d_num_runs);
                } else if ((v32 & 3u) == 0u && v32 <= 16384u) {
                    scan_rows_dense_vec4_kernel<512, 8, true><<<1, 512, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets,
                        scratch->unique_keys, scratch->d_num_runs);
                } else {
                    scan_rows_dense_general_kernel<true><<<1, 512, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets,
                        scratch->unique_keys, scratch->d_num_runs);
                }
            } else {
                if ((v32 & 3u) == 0u && v32 <= 2048u) {
                    scan_rows_dense_vec4_kernel<256, 2, false><<<1, 256, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets, nullptr, nullptr);
                } else if ((v32 & 3u) == 0u && v32 <= 16384u) {
                    scan_rows_dense_vec4_kernel<512, 8, false><<<1, 512, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets, nullptr, nullptr);
                } else {
                    scan_rows_dense_general_kernel<false><<<1, 512, 0, ctx->stream>>>(
                        v32, scratch->keys_in, scratch->run_offsets, nullptr, nullptr);
                }
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);

            if (idx_dtype == FA_IDX_I64) {
                scatter_pos_dense_kernel<int64_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                    n, v32, padding_idx, has_padding_idx,
                    static_cast<const int64_t *>(indices), scratch->run_offsets,
                    scratch->keys_in, scratch->vals_out);
            } else {
                scatter_pos_dense_kernel<uint32_t><<<tok_blocks, 128, 0, ctx->stream>>>(
                    n, v32, padding_idx, has_padding_idx,
                    static_cast<const uint32_t *>(indices), scratch->run_offsets,
                    scratch->keys_in, scratch->vals_out);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);
        }

        const int zero_empty = (!accumulate && !compact_active) ? 1 : 0;
        if (!compact_active) {
            const int pos_end_bit = key_end_bit(n);
            if (val_dtype == FA_IDX_VAL_F32) {
                index_rows_block_split_sorted_kernel<float, float4, 4, 2>
                    <<<v32, 128, 0, ctx->stream>>>(
                        v32, 64u, n, pos_end_bit, scratch->run_offsets, scratch->vals_out,
                        static_cast<const float4 *>(upstream),
                        static_cast<float4 *>(grad_dst), accumulate, zero_empty);
            } else if (val_dtype == FA_IDX_VAL_BF16) {
                index_rows_block_split_sorted_kernel<__nv_bfloat16, uint4, 8, 2>
                    <<<v32, 128, 0, ctx->stream>>>(
                        v32, 64u, n, pos_end_bit, scratch->run_offsets, scratch->vals_out,
                        static_cast<const uint4 *>(upstream),
                        static_cast<uint4 *>(grad_dst), accumulate, zero_empty);
            } else {
                index_rows_block_split_sorted_kernel<__half, uint4, 8, 2>
                    <<<v32, 128, 0, ctx->stream>>>(
                        v32, 64u, n, pos_end_bit, scratch->run_offsets, scratch->vals_out,
                        static_cast<const uint4 *>(upstream),
                        static_cast<uint4 *>(grad_dst), accumulate, zero_empty);
            }
            return rt(cudaGetLastError());
        }

        const uint32_t *active_ptr = scratch->unique_keys;
        const uint32_t *num_active_ptr = scratch->d_num_runs;
        const uint32_t row_blocks = static_cast<uint32_t>(
            std::min<uint64_t>((num_indices + 3ULL) / 4ULL, 65535ULL));
        if (val_dtype == FA_IDX_VAL_F32) {
            index_rows_dense_warp_sorted_kernel<float, float4, 4, 2><<<row_blocks, 128, 0, ctx->stream>>>(
                v32, 64u, active_ptr, num_active_ptr, scratch->run_offsets,
                scratch->vals_out, static_cast<const float4 *>(upstream),
                static_cast<float4 *>(grad_dst), accumulate, zero_empty, stream_dst);
        } else if (val_dtype == FA_IDX_VAL_BF16) {
            index_rows_dense_warp_sorted_kernel<__nv_bfloat16, uint4, 8, 2><<<row_blocks, 128, 0, ctx->stream>>>(
                v32, 64u, active_ptr, num_active_ptr, scratch->run_offsets,
                scratch->vals_out, static_cast<const uint4 *>(upstream),
                static_cast<uint4 *>(grad_dst), accumulate, zero_empty, stream_dst);
        } else {
            index_rows_dense_warp_sorted_kernel<__half, uint4, 8, 2><<<row_blocks, 128, 0, ctx->stream>>>(
                v32, 64u, active_ptr, num_active_ptr, scratch->run_offsets,
                scratch->vals_out, static_cast<const uint4 *>(upstream),
                static_cast<uint4 *>(grad_dst), accumulate, zero_empty, stream_dst);
        }
        return rt(cudaGetLastError());
    }

    const bool use_block_sort = (n <= 8192u && axis_dim < UINT32_MAX);
    if (use_block_sort) {
        if (dense_rows) {
            status = idx_dtype == FA_IDX_I64
                ? launch_block_sort_row_indices<int64_t, true>(
                      ctx->stream, n, static_cast<uint32_t>(axis_dim), padding_idx,
                      has_padding_idx, scratch->end_bit, indices,
                      scratch->vals_out, scratch->unique_keys, scratch->run_offsets,
                      scratch->run_counts, scratch->d_num_runs)
                : launch_block_sort_row_indices<uint32_t, true>(
                      ctx->stream, n, static_cast<uint32_t>(axis_dim), padding_idx,
                      has_padding_idx, scratch->end_bit, indices,
                      scratch->vals_out, scratch->unique_keys, scratch->run_offsets,
                      scratch->run_counts, scratch->d_num_runs);
            if (status != 0) return status;
            const unsigned width = static_cast<unsigned>(inner / vec_len);
            if (val_dtype == FA_IDX_VAL_F32) {
                return launch_index_rows_dense<float, float4, 4>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst),
                    accumulate);
            } else if (val_dtype == FA_IDX_VAL_BF16) {
                return launch_index_rows_dense<__nv_bfloat16, uint4, 8>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                    accumulate);
            } else {
                return launch_index_rows_dense<__half, uint4, 8>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                    accumulate);
            }
        }
        status = idx_dtype == FA_IDX_I64
            ? launch_block_sort_row_indices<int64_t, false>(
                  ctx->stream, n, static_cast<uint32_t>(axis_dim), padding_idx,
                  has_padding_idx, scratch->end_bit, indices,
                  scratch->vals_out, scratch->unique_keys, scratch->run_offsets,
                  scratch->run_counts, scratch->d_num_runs)
            : launch_block_sort_row_indices<uint32_t, false>(
                  ctx->stream, n, static_cast<uint32_t>(axis_dim), padding_idx,
                  has_padding_idx, scratch->end_bit, indices,
                  scratch->vals_out, scratch->unique_keys, scratch->run_offsets,
                  scratch->run_counts, scratch->d_num_runs);
        if (status != 0) return status;
    } else {
        uint32_t prep_blocks = (uint32_t)std::min<uint64_t>((num_indices + 255) / 256, 65535ULL);
        if (idx_dtype == FA_IDX_I64) {
            prepare_row_keys_kernel<int64_t><<<prep_blocks, 256, 0, ctx->stream>>>(
                n, axis_dim, padding_idx, has_padding_idx,
                static_cast<const int64_t *>(indices), scratch->keys_in, scratch->vals_in);
        } else {
            prepare_row_keys_kernel<uint32_t><<<prep_blocks, 256, 0, ctx->stream>>>(
                n, axis_dim, padding_idx, has_padding_idx,
                static_cast<const uint32_t *>(indices), scratch->keys_in, scratch->vals_in);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return rt(err);

        size_t temp_bytes = scratch->cub_temp_bytes;
        err = cub::DeviceRadixSort::SortPairs(
            scratch->cub_temp, temp_bytes,
            scratch->keys_in, scratch->keys_out,
            scratch->vals_in, scratch->vals_out,
            static_cast<int>(n), 0, scratch->end_bit, ctx->stream);
        if (err != cudaSuccess) return rt(err);

        if (dense_rows) {
            err = cudaMemsetAsync(scratch->run_counts, 0, axis_dim * sizeof(uint32_t), ctx->stream);
            if (err != cudaSuccess) return rt(err);
            index_row_ranges<<<prep_blocks, 256, 0, ctx->stream>>>(
                n, axis_dim, scratch->keys_out, scratch->run_offsets, scratch->run_counts);
            err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);
            const unsigned width = static_cast<unsigned>(inner / vec_len);
            if (val_dtype == FA_IDX_VAL_F32) {
                return launch_index_rows_dense<float, float4, 4>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const float4 *>(upstream), static_cast<float4 *>(grad_dst),
                    accumulate);
            } else if (val_dtype == FA_IDX_VAL_BF16) {
                return launch_index_rows_dense<__nv_bfloat16, uint4, 8>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                    accumulate);
            } else {
                return launch_index_rows_dense<__half, uint4, 8>(
                    ctx->stream, outer, static_cast<unsigned>(axis_dim), n, width,
                    scratch->run_offsets, scratch->run_counts, scratch->vals_out,
                    static_cast<const uint4 *>(upstream), static_cast<uint4 *>(grad_dst),
                    accumulate);
            }
        }

        temp_bytes = scratch->cub_temp_bytes;
        err = cub::DeviceRunLengthEncode::Encode(
            scratch->cub_temp, temp_bytes,
            scratch->keys_out, scratch->unique_keys, scratch->run_counts, scratch->d_num_runs,
            static_cast<int>(n), ctx->stream);
        if (err != cudaSuccess) return rt(err);

        temp_bytes = scratch->cub_temp_bytes;
        err = cub::DeviceScan::ExclusiveSum(
            scratch->cub_temp, temp_bytes,
            scratch->run_counts, scratch->run_offsets,
            static_cast<int>(n), ctx->stream);
        if (err != cudaSuccess) return rt(err);
    }

    if (val_dtype == FA_IDX_VAL_F32) {
        if ((inner & 3ULL) == 0 && is_aligned_16(upstream) && is_aligned_16(grad_dst)) {
            return launch_segmented_row_sum_vec<float, float4, 4>(
                ctx->stream, outer, axis_dim, num_indices, inner >> 2,
                scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
                scratch->d_num_runs, scratch->vals_out,
                reinterpret_cast<const float4 *>(upstream),
                reinterpret_cast<float4 *>(grad_dst), accumulate);
        }
        return launch_segmented_row_sum_vec<float, float, 1>(
            ctx->stream, outer, axis_dim, num_indices, inner,
            scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
            scratch->d_num_runs, scratch->vals_out,
            static_cast<const float *>(upstream),
            static_cast<float *>(grad_dst), accumulate);
    }
    if (val_dtype == FA_IDX_VAL_BF16) {
        if ((inner & 7ULL) == 0 && is_aligned_16(upstream) && is_aligned_16(grad_dst)) {
            return launch_segmented_row_sum_vec<__nv_bfloat16, uint4, 8>(
                ctx->stream, outer, axis_dim, num_indices, inner >> 3,
                scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
                scratch->d_num_runs, scratch->vals_out,
                reinterpret_cast<const uint4 *>(upstream),
                reinterpret_cast<uint4 *>(grad_dst), accumulate);
        }
        return launch_segmented_row_sum_vec<__nv_bfloat16, __nv_bfloat16, 1>(
            ctx->stream, outer, axis_dim, num_indices, inner,
            scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
            scratch->d_num_runs, scratch->vals_out,
            static_cast<const __nv_bfloat16 *>(upstream),
            static_cast<__nv_bfloat16 *>(grad_dst), accumulate);
    }
    if (val_dtype == FA_IDX_VAL_F16) {
        if ((inner & 7ULL) == 0 && is_aligned_16(upstream) && is_aligned_16(grad_dst)) {
            return launch_segmented_row_sum_vec<__half, uint4, 8>(
                ctx->stream, outer, axis_dim, num_indices, inner >> 3,
                scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
                scratch->d_num_runs, scratch->vals_out,
                reinterpret_cast<const uint4 *>(upstream),
                reinterpret_cast<uint4 *>(grad_dst), accumulate);
        }
        return launch_segmented_row_sum_vec<__half, __half, 1>(
            ctx->stream, outer, axis_dim, num_indices, inner,
            scratch->unique_keys, scratch->run_counts, scratch->run_offsets,
            scratch->d_num_runs, scratch->vals_out,
            static_cast<const __half *>(upstream),
            static_cast<__half *>(grad_dst), accumulate);
    }
    return 1001;
}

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
    int accumulate) {
    return run_row_scatter_bwd_impl(
        ctx, val_dtype, idx_dtype, 1, vocab_size, num_indices, embed_dim,
        padding_idx, has_padding_idx, scratch, indices, upstream, grad_table, accumulate);
}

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
    int accumulate) {
    return run_row_scatter_bwd_impl(
        ctx, val_dtype, idx_dtype, outer, axis_dim, num_indices, inner,
        0, 0, scratch, indices, upstream, grad_input, accumulate);
}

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
    int accumulate) {
    int status = activate(ctx);
    if (status != 0) return status;
    if (total == 0) return 0;

    if (val_dtype == FA_IDX_VAL_F32) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_gather_fwd<float, int64_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate)
            : dispatch_gather_fwd<float, uint32_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate);
    }
    if (val_dtype == FA_IDX_VAL_BF16) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_gather_fwd<__nv_bfloat16, int64_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate)
            : dispatch_gather_fwd<__nv_bfloat16, uint32_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate);
    }
    if (val_dtype == FA_IDX_VAL_F16) {
        return idx_dtype == FA_IDX_I64
            ? dispatch_gather_fwd<__half, int64_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate)
            : dispatch_gather_fwd<__half, uint32_t>(
                  ctx->stream, matched_other_dims, outer, in_axis_dim, idx_axis_dim,
                  inner, total, meta_opt, input, indices, out, accumulate);
    }
    return 1001;
}

} // extern "C"

template <typename ValT, typename IdxT>
static int run_scatter_add_typed(
    Context *ctx,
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
    const void *indices_raw,
    const void *src_raw,
    void *out_raw,
    int accumulate) {
    if (out_len == 0) return 0;

    const IdxT *indices = static_cast<const IdxT *>(indices_raw);
    const ValT *src = static_cast<const ValT *>(src_raw);
    ValT *out = static_cast<ValT *>(out_raw);
    const ValT *initial = base_opt ? static_cast<const ValT *>(base_opt) : (accumulate ? out : nullptr);
    if (matched_other_dims && src_len && inner == 1 && out_axis_dim <= 256 && idx_axis_dim <= 32) {
        if (out_axis_dim <= 128) {
            unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((outer + 7ULL) / 8ULL, 65535ULL));
            scatter_short_rows<ValT, IdxT, 8, 128><<<blocks, 256, 0, ctx->stream>>>(
                outer, static_cast<unsigned>(out_axis_dim), static_cast<unsigned>(idx_axis_dim),
                indices, src, initial, out);
        } else {
            unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((outer + 3ULL) / 4ULL, 65535ULL));
            scatter_short_rows<ValT, IdxT, 4, 256><<<blocks, 128, 0, ctx->stream>>>(
                outer, static_cast<unsigned>(out_axis_dim), static_cast<unsigned>(idx_axis_dim),
                indices, src, initial, out);
        }
        return rt(cudaGetLastError());
    }
    if constexpr (std::is_same_v<ValT, float>) {
        if (use_fiber_regime && src_len && inner % 32 == 0 && inner <= UINT32_MAX / 128 &&
            out_axis_dim <= 128 && idx_axis_dim <= 32) {
            const uint64_t tiles = outer * inner / 32;
            unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(tiles, 65535ULL));
            scatter_fiber_tile<<<blocks, 128, 32 * out_axis_dim * sizeof(float), ctx->stream>>>(
                tiles, static_cast<unsigned>(out_axis_dim), static_cast<unsigned>(idx_axis_dim),
                static_cast<unsigned>(inner), indices, src, initial, out);
            return rt(cudaGetLastError());
        }
        if (matched_other_dims && !use_fiber_regime && outer == 1 && inner == 1 &&
            out_len <= 1024 && src_len >= 4096 && src_len >= out_len * 4) {
            const uint64_t max_chunks = (ctx->sm_count >= 48 && ctx->sm_count < 64)
                ? static_cast<uint64_t>(ctx->sm_count) : 64ULL;
            unsigned chunks = static_cast<unsigned>(
                std::min<uint64_t>(max_chunks, src_len / std::max<uint64_t>(512, out_len)));
            scatter_histograms<<<chunks, 256, 8 * out_len * sizeof(float), ctx->stream>>>(
                static_cast<unsigned>(src_len), static_cast<unsigned>(out_len),
                indices, src, scratch_opt->fvals_in);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return rt(err);
            scatter_histogram_finish<<<(out_len + 31) / 32, 256, 0, ctx->stream>>>(
                static_cast<unsigned>(out_len), chunks, scratch_opt->fvals_in, initial, out);
            return rt(cudaGetLastError());
        }
    }

    size_t out_bytes = out_len * sizeof(ValT);
    if (base_opt != nullptr) {
        if (base_opt != out_raw) {
            cudaError_t cerr = cudaMemcpyAsync(
                out_raw, base_opt, out_bytes, cudaMemcpyDeviceToDevice, ctx->stream);
            if (cerr != cudaSuccess) return rt(cerr);
        }
    } else if (!accumulate) {
        cudaError_t zerr = cudaMemsetAsync(out_raw, 0, out_bytes, ctx->stream);
        if (zerr != cudaSuccess) return rt(zerr);
    }
    if (src_len == 0) return 0;

    if (use_fiber_regime) {
        uint64_t total_fibers = outer * inner;
        uint32_t blocks = (uint32_t)std::min<uint64_t>((total_fibers + 255) / 256, 65535ULL);
        scatter_add_fiber_kernel<ValT, IdxT><<<blocks, 256, 0, ctx->stream>>>(
            outer, out_axis_dim, idx_axis_dim, inner, indices, src, out);
        return rt(cudaGetLastError());
    }

    uint32_t m = static_cast<uint32_t>(src_len);
    uint32_t out_n = static_cast<uint32_t>(out_len);
    uint32_t blocks = (uint32_t)std::min<uint64_t>((src_len + 255) / 256, 65535ULL);

    if (matched_other_dims) {
        prepare_scatter_matched_kernel<ValT, IdxT><<<blocks, 256, 0, ctx->stream>>>(
            m, out_axis_dim, idx_axis_dim, inner, out_n, indices, src,
            scratch_opt->keys_in, scratch_opt->fvals_in);
    } else {
        prepare_scatter_general_kernel<ValT, IdxT><<<blocks, 256, 0, ctx->stream>>>(
            m, out_axis_dim, out_n, *meta_opt, indices, src,
            scratch_opt->keys_in, scratch_opt->fvals_in);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return rt(err);

    size_t temp_bytes = scratch_opt->cub_temp_bytes;
    err = cub::DeviceRadixSort::SortPairs(
        scratch_opt->cub_temp, temp_bytes,
        scratch_opt->keys_in, scratch_opt->keys_out,
        scratch_opt->fvals_in, scratch_opt->fvals_out,
        static_cast<int>(m), 0, scratch_opt->end_bit, ctx->stream);
    if (err != cudaSuccess) return rt(err);

    temp_bytes = scratch_opt->cub_temp_bytes;
    err = cub::DeviceReduce::ReduceByKey(
        scratch_opt->cub_temp, temp_bytes,
        scratch_opt->keys_out, scratch_opt->unique_keys,
        scratch_opt->fvals_out, scratch_opt->reduced_vals,
        scratch_opt->d_num_runs, FaFloatAdd{},
        static_cast<int>(m), ctx->stream);
    if (err != cudaSuccess) return rt(err);

    uint32_t w_cap = static_cast<uint32_t>(std::min<uint64_t>(src_len, out_len));
    uint32_t w_blocks = (uint32_t)std::min<uint64_t>((w_cap + 255ULL) / 256ULL, 65535ULL);
    if (w_blocks == 0) w_blocks = 1;
    int add_onto_out = (base_opt != nullptr || accumulate != 0) ? 1 : 0;
    scatter_write_unique_kernel<ValT><<<w_blocks, 256, 0, ctx->stream>>>(
        out_n, scratch_opt->unique_keys, scratch_opt->reduced_vals, scratch_opt->d_num_runs,
        out, add_onto_out);
    return rt(cudaGetLastError());
}

extern "C" {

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
    int accumulate) {
    int status = activate(ctx);
    if (status != 0) return status;

    if (val_dtype == FA_IDX_VAL_F32) {
        return idx_dtype == FA_IDX_I64
            ? run_scatter_add_typed<float, int64_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate)
            : run_scatter_add_typed<float, uint32_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate);
    }
    if (val_dtype == FA_IDX_VAL_BF16) {
        return idx_dtype == FA_IDX_I64
            ? run_scatter_add_typed<__nv_bfloat16, int64_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate)
            : run_scatter_add_typed<__nv_bfloat16, uint32_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate);
    }
    if (val_dtype == FA_IDX_VAL_F16) {
        return idx_dtype == FA_IDX_I64
            ? run_scatter_add_typed<__half, int64_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate)
            : run_scatter_add_typed<__half, uint32_t>(
                  ctx, matched_other_dims, use_fiber_regime, outer, out_axis_dim, idx_axis_dim,
                  inner, src_len, out_len, meta_opt, scratch_opt, base_opt, indices, src, out,
                  accumulate);
    }
    return 1001;
}

} // extern "C"
