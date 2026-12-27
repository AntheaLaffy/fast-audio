#include "cuda_backend.h"
#include "complex.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>

struct FaComplexMeta {
    Context *ctx;
    int32_t rank;
    uint64_t *storage;
    uint32_t channels = 0;
    uint32_t row_pairs = 0;
};

struct FaComplexBwdMeta {
    Context *ctx;
    int32_t kept_rank;
    int32_t red_rank;
    uint64_t kept_len;
    uint64_t red_len;
    uint64_t *storage;
};

namespace {

static int alloc_meta(Context *ctx, size_t bytes, uint64_t **storage) {
    if (!ctx || !storage) return rt(cudaErrorInvalidValue);
    *storage = nullptr;
    if (!bytes) return 0;
    int code = activate(ctx);
    if (code) return code;
    code = rt(cudaMalloc(storage, bytes));
    if (code) return code;
    // Optional stride arrays are represented by zero strides. Clear the whole descriptor
    // before copying the required fields so callers cannot expose uninitialized metadata.
    code = rt(cudaMemsetAsync(*storage, 0, bytes, ctx->stream));
    if (code) {
        cudaFree(*storage);
        *storage = nullptr;
    }
    return code;
}

static int copy_meta(Context *ctx, uint64_t *dst, size_t offset, const void *src, size_t bytes) {
    if (!bytes) return 0;
    if (!dst || !src) return rt(cudaErrorInvalidValue);
    return rt(cudaMemcpyAsync(reinterpret_cast<unsigned char *>(dst) + offset, src, bytes,
                              cudaMemcpyHostToDevice, ctx->stream));
}

static uint64_t product(const uint64_t *dims, int32_t rank) {
    uint64_t out = 1;
    for (int32_t axis = 0; axis < rank; ++axis) out *= dims[axis];
    return out;
}

static bool valid_rank(int32_t rank) { return rank >= 0 && rank <= 63; }

static bool is_aligned_16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static int finish_meta(Context *ctx) {
    return rt(cudaStreamSynchronize(ctx->stream));
}

static void destroy_meta(FaComplexMeta *meta) {
    if (!meta) return;
    cudaSetDevice(meta->ctx->device);
    cudaStreamSynchronize(meta->ctx->stream);
    if (meta->storage) cudaFree(meta->storage);
    delete meta;
}

static void destroy_bwd_meta(FaComplexBwdMeta *meta) {
    if (!meta) return;
    cudaSetDevice(meta->ctx->device);
    cudaStreamSynchronize(meta->ctx->stream);
    if (meta->storage) cudaFree(meta->storage);
    delete meta;
}

__device__ __forceinline__ int64_t offset_for_flat(uint64_t flat, int32_t rank,
                                                   const uint64_t *dims,
                                                   const int64_t *strides,
                                                   int64_t base) {
    int64_t offset = base;
    if (rank <= 0) return offset;
    if (flat <= 0xffffffffULL) {
        uint32_t rem = static_cast<uint32_t>(flat);
        for (int32_t axis = rank - 1; axis > 0; --axis) {
            const uint32_t dim = static_cast<uint32_t>(dims[axis]);
            const uint32_t coordinate = dim ? rem % dim : 0u;
            rem = dim ? rem / dim : 0u;
            offset += static_cast<int64_t>(coordinate) * strides[axis];
        }
        return offset + static_cast<int64_t>(rem) * strides[0];
    }
    for (int32_t axis = rank - 1; axis > 0; --axis) {
        const uint64_t dim = dims[axis];
        const uint64_t coordinate = dim ? flat % dim : 0;
        flat = dim ? flat / dim : 0;
        offset += static_cast<int64_t>(coordinate) * strides[axis];
    }
    return offset + static_cast<int64_t>(flat) * strides[0];
}

__device__ __forceinline__ void offsets2_for_flat(uint64_t flat, int32_t rank,
                                                  const uint64_t *dims,
                                                  const int64_t *s0, int64_t b0,
                                                  const int64_t *s1, int64_t b1,
                                                  int64_t &o0, int64_t &o1) {
    o0 = b0;
    o1 = b1;
    if (rank <= 0) return;
    if (flat <= 0xffffffffULL) {
        uint32_t rem = static_cast<uint32_t>(flat);
        for (int32_t axis = rank - 1; axis > 0; --axis) {
            const uint32_t dim = static_cast<uint32_t>(dims[axis]);
            const uint32_t c = dim ? rem % dim : 0u;
            rem = dim ? rem / dim : 0u;
            o0 += static_cast<int64_t>(c) * s0[axis];
            o1 += static_cast<int64_t>(c) * s1[axis];
        }
        o0 += static_cast<int64_t>(rem) * s0[0];
        o1 += static_cast<int64_t>(rem) * s1[0];
        return;
    }
    for (int32_t axis = rank - 1; axis > 0; --axis) {
        const uint64_t dim = dims[axis];
        const uint64_t c = dim ? flat % dim : 0;
        flat = dim ? flat / dim : 0;
        o0 += static_cast<int64_t>(c) * s0[axis];
        o1 += static_cast<int64_t>(c) * s1[axis];
    }
    o0 += static_cast<int64_t>(flat) * s0[0];
    o1 += static_cast<int64_t>(flat) * s1[0];
}

__device__ __forceinline__ void offsets3_for_flat(uint64_t flat, int32_t rank,
                                                  const uint64_t *dims,
                                                  const int64_t *s0, int64_t b0,
                                                  const int64_t *s1, int64_t b1,
                                                  const int64_t *s2, int64_t b2,
                                                  int64_t &o0, int64_t &o1, int64_t &o2) {
    o0 = b0;
    o1 = b1;
    o2 = b2;
    if (rank <= 0) return;
    if (flat <= 0xffffffffULL) {
        uint32_t rem = static_cast<uint32_t>(flat);
        for (int32_t axis = rank - 1; axis > 0; --axis) {
            const uint32_t dim = static_cast<uint32_t>(dims[axis]);
            const uint32_t c = dim ? rem % dim : 0u;
            rem = dim ? rem / dim : 0u;
            if (s0) o0 += static_cast<int64_t>(c) * s0[axis];
            if (s1) o1 += static_cast<int64_t>(c) * s1[axis];
            if (s2) o2 += static_cast<int64_t>(c) * s2[axis];
        }
        if (s0) o0 += static_cast<int64_t>(rem) * s0[0];
        if (s1) o1 += static_cast<int64_t>(rem) * s1[0];
        if (s2) o2 += static_cast<int64_t>(rem) * s2[0];
        return;
    }
    for (int32_t axis = rank - 1; axis > 0; --axis) {
        const uint64_t dim = dims[axis];
        const uint64_t c = dim ? flat % dim : 0;
        flat = dim ? flat / dim : 0;
        if (s0) o0 += static_cast<int64_t>(c) * s0[axis];
        if (s1) o1 += static_cast<int64_t>(c) * s1[axis];
        if (s2) o2 += static_cast<int64_t>(c) * s2[axis];
    }
    if (s0) o0 += static_cast<int64_t>(flat) * s0[0];
    if (s1) o1 += static_cast<int64_t>(flat) * s1[0];
    if (s2) o2 += static_cast<int64_t>(flat) * s2[0];
}

__device__ __forceinline__ float flip_sign(float x) {
    return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
}

__device__ __forceinline__ float2 complex_conj2(float2 z) {
    return make_float2(z.x, flip_sign(z.y));
}

__device__ __forceinline__ float2 complex_conj_mul2(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, a.y * b.y), fmaf(a.y, b.x, -(a.x * b.y)));
}

template <int OP>
__device__ __forceinline__ float2 complex_apply_binary2(float2 a, float2 b) {
    if constexpr (OP == FA_COMPLEX_BIN_ADD) {
        return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
    } else if constexpr (OP == FA_COMPLEX_BIN_SUB) {
        return make_float2(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y));
    } else {
        return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
    }
}

template <int OP, int OPERAND>
__device__ __forceinline__ float2 complex_backward_value2(float2 a, float2 b, float2 dy) {
    if constexpr (OP == FA_COMPLEX_BIN_ADD) {
        return dy;
    } else if constexpr (OP == FA_COMPLEX_BIN_SUB) {
        if constexpr (OPERAND == 0) {
            return dy;
        } else {
            return make_float2(flip_sign(dy.x), flip_sign(dy.y));
        }
    } else if constexpr (OPERAND == 0) {
        return complex_conj_mul2(dy, b);
    } else {
        return complex_conj_mul2(dy, a);
    }
}

__device__ __forceinline__ float magnitude(float re, float im, float eps) {
    const float square = fmaf(re, re, fmaf(im, im, eps * eps));
    if (square >= FLT_MIN && isfinite(square)) return sqrtf(square);
    const float ax = fabsf(re);
    const float ay = fabsf(im);
    const float ae = fabsf(eps);
    const float m = fmaxf(fmaxf(ax, ay), ae);
    if (m == 0.0f) return 0.0f;
    if (!isfinite(m)) {
        if (isinf(ax) || isinf(ay) || isinf(ae)) return INFINITY;
        return re + im + eps;
    }
    const float sr = re / m;
    const float si = im / m;
    const float se = eps / m;
    return m * sqrtf(fmaf(sr, sr, fmaf(si, si, se * se)));
}

__device__ __forceinline__ float2 magnitude_grad(float2 z, float dy, float eps) {
    const float y = magnitude(z.x, z.y, eps);
    if (y == 0.0f) return make_float2(0.0f, 0.0f);
    if (y >= FLT_MIN) {
        const float s = __fdiv_rn(dy, y);
        return make_float2(z.x * s, z.y * s);
    }
    return make_float2((z.x / y) * dy, (z.y / y) * dy);
}

// -----------------------------------------------------------------------------
// 1. Conjugate kernels (128-bit float4, 64-bit float2, and strided)
// -----------------------------------------------------------------------------

template <bool ACCUMULATE>
__global__ void complex_conj_dense_vec4(uint64_t n_vec, uint64_t n,
                                        const float *__restrict__ src,
                                        float *__restrict__ dst) {
    const float4 *src4 = reinterpret_cast<const float4 *>(src);
    float4 *dst4 = reinterpret_cast<float4 *>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        float4 v = src4[i];
        v.y = flip_sign(v.y);
        v.w = flip_sign(v.w);
        if constexpr (ACCUMULATE) {
            float4 d = dst4[i];
            d.x = __fadd_rn(d.x, v.x);
            d.y = __fadd_rn(d.y, v.y);
            d.z = __fadd_rn(d.z, v.z);
            d.w = __fadd_rn(d.w, v.w);
            dst4[i] = d;
        } else {
            dst4[i] = v;
        }
    }
    if ((n & 1ULL) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float2 *src2 = reinterpret_cast<const float2 *>(src);
        float2 *dst2 = reinterpret_cast<float2 *>(dst);
        const float2 v = complex_conj2(src2[n - 1]);
        if constexpr (ACCUMULATE) {
            const float2 d = dst2[n - 1];
            dst2[n - 1] = make_float2(__fadd_rn(d.x, v.x), __fadd_rn(d.y, v.y));
        } else {
            dst2[n - 1] = v;
        }
    }
}

template <bool ACCUMULATE>
__global__ void complex_conj_dense_vec2(uint64_t n, const float *__restrict__ src,
                                        float *__restrict__ dst) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    float2 *dst2 = reinterpret_cast<float2 *>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float2 v = complex_conj2(src2[i]);
        if constexpr (ACCUMULATE) {
            const float2 d = dst2[i];
            dst2[i] = make_float2(__fadd_rn(d.x, v.x), __fadd_rn(d.y, v.y));
        } else {
            dst2[i] = v;
        }
    }
}

__global__ void complex_conj_strided(uint64_t n, int32_t rank, const uint64_t *dims,
                                     int64_t off_src, const int64_t *src_stride,
                                     int64_t off_dst, const int64_t *dst_stride,
                                     const float *src, float *dst, int accumulate) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    float2 *dst2 = reinterpret_cast<float2 *>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        int64_t si, di;
        offsets2_for_flat(i, rank, dims, src_stride, off_src, dst_stride, off_dst, si, di);
        const float2 v = complex_conj2(src2[si]);
        if (accumulate) {
            const float2 d = dst2[di];
            dst2[di] = make_float2(__fadd_rn(d.x, v.x), __fadd_rn(d.y, v.y));
        } else {
            dst2[di] = v;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Binary forward kernels (128-bit float4, 64-bit float2, and strided)
// -----------------------------------------------------------------------------

template <bool STREAM_IO>
__device__ __forceinline__ void store_f4(float4 *p, float4 v) {
    if constexpr (STREAM_IO) {
        __stcs(p, v);
    } else {
        *p = v;
    }
}

template <int OP, bool STREAM_IO>
__global__ void __launch_bounds__(256)
complex_binary_dense_vec4(uint64_t n_vec, uint64_t n,
                          const float *__restrict__ a,
                          const float *__restrict__ b,
                          float *__restrict__ out) {
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    float4 *out4 = reinterpret_cast<float4 *>(out);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        const float2 r0 = complex_apply_binary2<OP>(make_float2(va.x, va.y), make_float2(vb.x, vb.y));
        const float2 r1 = complex_apply_binary2<OP>(make_float2(va.z, va.w), make_float2(vb.z, vb.w));
        store_f4<STREAM_IO>(&out4[i], make_float4(r0.x, r0.y, r1.x, r1.y));
    }
    if ((n & 1ULL) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float2 *a2 = reinterpret_cast<const float2 *>(a);
        const float2 *b2 = reinterpret_cast<const float2 *>(b);
        float2 *out2 = reinterpret_cast<float2 *>(out);
        out2[n - 1] = complex_apply_binary2<OP>(a2[n - 1], b2[n - 1]);
    }
}

template <int OP>
__global__ void complex_binary_dense_vec2(uint64_t n,
                                          const float *__restrict__ a,
                                          const float *__restrict__ b,
                                          float *__restrict__ out) {
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    const float2 *b2 = reinterpret_cast<const float2 *>(b);
    float2 *out2 = reinterpret_cast<float2 *>(out);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        out2[i] = complex_apply_binary2<OP>(a2[i], b2[i]);
    }
}

template <int OP, bool STREAM_IO>
__global__ void __launch_bounds__(128)
complex_binary_rows(uint64_t outer, uint32_t channels, uint32_t pairs,
                    const float4 *__restrict__ a, const float2 *__restrict__ b,
                    float4 *__restrict__ out) {
    const uint32_t bdim = blockDim.x;
    for (uint32_t ch = blockIdx.x; ch < channels; ch += gridDim.x) {
        const float2 scalar = __ldg(&b[ch]);
        for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
            const uint64_t row_off = (o * channels + ch) * pairs;
            const float4 *__restrict__ a_row = a + row_off;
            float4 *__restrict__ o_row = out + row_off;
            uint32_t j = threadIdx.x;
            for (; j + bdim < pairs; j += bdim * 2u) {
                const float4 v0 = __ldg(&a_row[j]);
                const float4 v1 = __ldg(&a_row[j + bdim]);
                const float2 lo0 = complex_apply_binary2<OP>(make_float2(v0.x, v0.y), scalar);
                const float2 hi0 = complex_apply_binary2<OP>(make_float2(v0.z, v0.w), scalar);
                store_f4<STREAM_IO>(&o_row[j], make_float4(lo0.x, lo0.y, hi0.x, hi0.y));
                const float2 lo1 = complex_apply_binary2<OP>(make_float2(v1.x, v1.y), scalar);
                const float2 hi1 = complex_apply_binary2<OP>(make_float2(v1.z, v1.w), scalar);
                store_f4<STREAM_IO>(&o_row[j + bdim], make_float4(lo1.x, lo1.y, hi1.x, hi1.y));
            }
            if (j < pairs) {
                const float4 v = __ldg(&a_row[j]);
                const float2 lo = complex_apply_binary2<OP>(make_float2(v.x, v.y), scalar);
                const float2 hi = complex_apply_binary2<OP>(make_float2(v.z, v.w), scalar);
                store_f4<STREAM_IO>(&o_row[j], make_float4(lo.x, lo.y, hi.x, hi.y));
            }
        }
    }
}

template <int OP>
__global__ void complex_binary_strided(uint64_t n, int32_t rank, const uint64_t *dims,
                                       int64_t off_a, const int64_t *a_stride, int64_t off_b,
                                       const int64_t *b_stride, int64_t off_out,
                                       const int64_t *out_stride, const float *a, const float *b,
                                       float *out) {
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    const float2 *b2 = reinterpret_cast<const float2 *>(b);
    float2 *out2 = reinterpret_cast<float2 *>(out);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        int64_t ai, bi, oi;
        offsets3_for_flat(i, rank, dims, a_stride, off_a, b_stride, off_b, out_stride, off_out,
                          ai, bi, oi);
        out2[oi] = complex_apply_binary2<OP>(a2[ai], b2[bi]);
    }
}

// -----------------------------------------------------------------------------
// 3. Binary backward kernels (128-bit float4, 64-bit float2, strided & block-reduce)
// -----------------------------------------------------------------------------

template <int OP, int OPERAND, bool ACCUMULATE>
__global__ void complex_binary_bwd_dense_vec4(uint64_t n_vec, uint64_t n,
                                              const float *__restrict__ a,
                                              const float *__restrict__ b,
                                              const float *__restrict__ dy,
                                              float *__restrict__ dx) {
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    const float4 *dy4 = reinterpret_cast<const float4 *>(dy);
    float4 *dx4 = reinterpret_cast<float4 *>(dx);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float4 vy = dy4[i];
        float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (OP == FA_COMPLEX_BIN_MUL && OPERAND == 0) vb = b4[i];
        if constexpr (OP == FA_COMPLEX_BIN_MUL && OPERAND == 1) va = a4[i];
        const float2 g0 = complex_backward_value2<OP, OPERAND>(
            make_float2(va.x, va.y), make_float2(vb.x, vb.y), make_float2(vy.x, vy.y));
        const float2 g1 = complex_backward_value2<OP, OPERAND>(
            make_float2(va.z, va.w), make_float2(vb.z, vb.w), make_float2(vy.z, vy.w));
        if constexpr (ACCUMULATE) {
            float4 d = dx4[i];
            d.x = __fadd_rn(d.x, g0.x);
            d.y = __fadd_rn(d.y, g0.y);
            d.z = __fadd_rn(d.z, g1.x);
            d.w = __fadd_rn(d.w, g1.y);
            dx4[i] = d;
        } else {
            dx4[i] = make_float4(g0.x, g0.y, g1.x, g1.y);
        }
    }
    if ((n & 1ULL) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float2 *a2 = reinterpret_cast<const float2 *>(a);
        const float2 *b2 = reinterpret_cast<const float2 *>(b);
        const float2 *dy2 = reinterpret_cast<const float2 *>(dy);
        float2 *dx2 = reinterpret_cast<float2 *>(dx);
        const float2 va = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 1) ? a2[n - 1] : make_float2(0.0f, 0.0f);
        const float2 vb = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 0) ? b2[n - 1] : make_float2(0.0f, 0.0f);
        const float2 g = complex_backward_value2<OP, OPERAND>(va, vb, dy2[n - 1]);
        if constexpr (ACCUMULATE) {
            const float2 d = dx2[n - 1];
            dx2[n - 1] = make_float2(__fadd_rn(d.x, g.x), __fadd_rn(d.y, g.y));
        } else {
            dx2[n - 1] = g;
        }
    }
}

template <int OP, int OPERAND, bool ACCUMULATE>
__global__ void complex_binary_bwd_dense_vec2(uint64_t n,
                                              const float *__restrict__ a,
                                              const float *__restrict__ b,
                                              const float *__restrict__ dy,
                                              float *__restrict__ dx) {
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    const float2 *b2 = reinterpret_cast<const float2 *>(b);
    const float2 *dy2 = reinterpret_cast<const float2 *>(dy);
    float2 *dx2 = reinterpret_cast<float2 *>(dx);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float2 va = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 1) ? a2[i] : make_float2(0.0f, 0.0f);
        const float2 vb = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 0) ? b2[i] : make_float2(0.0f, 0.0f);
        const float2 g = complex_backward_value2<OP, OPERAND>(va, vb, dy2[i]);
        if constexpr (ACCUMULATE) {
            const float2 d = dx2[i];
            dx2[i] = make_float2(__fadd_rn(d.x, g.x), __fadd_rn(d.y, g.y));
        } else {
            dx2[i] = g;
        }
    }
}

template <int OP, int OPERAND>
__global__ void complex_binary_bwd_broadcast(uint64_t kept_len, uint64_t red_len,
                                             int32_t kept_rank, const uint64_t *kept_dims,
                                             const int64_t *kept_sa, const int64_t *kept_sb,
                                             const int64_t *kept_sdy, const int64_t *kept_sdx,
                                             int32_t red_rank, const uint64_t *red_dims,
                                             const int64_t *red_sa, const int64_t *red_sb,
                                             const int64_t *red_sdy, int64_t off_a, int64_t off_b,
                                             int64_t off_dy, int64_t off_dx, const float *a,
                                             const float *b, const float *dy, float *dx,
                                             int accumulate) {
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    const float2 *b2 = reinterpret_cast<const float2 *>(b);
    const float2 *dy2 = reinterpret_cast<const float2 *>(dy);
    float2 *dx2 = reinterpret_cast<float2 *>(dx);
    for (uint64_t kept = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         kept < kept_len; kept += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const int64_t base_a = kept_sa ? offset_for_flat(kept, kept_rank, kept_dims, kept_sa, off_a) : off_a;
        const int64_t base_b = kept_sb ? offset_for_flat(kept, kept_rank, kept_dims, kept_sb, off_b) : off_b;
        const int64_t base_dy = kept_sdy ? offset_for_flat(kept, kept_rank, kept_dims, kept_sdy, off_dy) : off_dy;
        const int64_t out_i = kept_sdx ? offset_for_flat(kept, kept_rank, kept_dims, kept_sdx, off_dx) : off_dx;
        float sum_re = 0.0f, sum_im = 0.0f;
        for (uint64_t red = 0; red < red_len; ++red) {
            int64_t ai, bi, yi;
            offsets3_for_flat(red, red_rank, red_dims, red_sa, base_a, red_sb, base_b,
                              red_sdy, base_dy, ai, bi, yi);
            const float2 va = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 1) ? a2[ai] : make_float2(0.0f, 0.0f);
            const float2 vb = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 0) ? b2[bi] : make_float2(0.0f, 0.0f);
            const float2 g = complex_backward_value2<OP, OPERAND>(va, vb, dy2[yi]);
            sum_re = __fadd_rn(sum_re, g.x);
            sum_im = __fadd_rn(sum_im, g.y);
        }
        if (accumulate) {
            const float2 d = dx2[out_i];
            dx2[out_i] = make_float2(__fadd_rn(d.x, sum_re), __fadd_rn(d.y, sum_im));
        } else {
            dx2[out_i] = make_float2(sum_re, sum_im);
        }
    }
}

template <int OP, int OPERAND>
__global__ void complex_binary_bwd_broadcast_block(uint64_t kept_len, uint64_t red_len,
                                                   int32_t kept_rank, const uint64_t *kept_dims,
                                                   const int64_t *kept_sa, const int64_t *kept_sb,
                                                   const int64_t *kept_sdy, const int64_t *kept_sdx,
                                                   int32_t red_rank, const uint64_t *red_dims,
                                                   const int64_t *red_sa, const int64_t *red_sb,
                                                   const int64_t *red_sdy, int64_t off_a, int64_t off_b,
                                                   int64_t off_dy, int64_t off_dx, const float *a,
                                                   const float *b, const float *dy, float *dx,
                                                   int accumulate) {
    const uint64_t kept = static_cast<uint64_t>(blockIdx.x);
    if (kept >= kept_len) return;
    const float2 *a2 = reinterpret_cast<const float2 *>(a);
    const float2 *b2 = reinterpret_cast<const float2 *>(b);
    const float2 *dy2 = reinterpret_cast<const float2 *>(dy);
    float2 *dx2 = reinterpret_cast<float2 *>(dx);
    const int64_t base_a = kept_sa ? offset_for_flat(kept, kept_rank, kept_dims, kept_sa, off_a) : off_a;
    const int64_t base_b = kept_sb ? offset_for_flat(kept, kept_rank, kept_dims, kept_sb, off_b) : off_b;
    const int64_t base_dy = kept_sdy ? offset_for_flat(kept, kept_rank, kept_dims, kept_sdy, off_dy) : off_dy;
    const int64_t out_i = kept_sdx ? offset_for_flat(kept, kept_rank, kept_dims, kept_sdx, off_dx) : off_dx;
    float sum_re = 0.0f, sum_im = 0.0f;
    for (uint64_t red = threadIdx.x; red < red_len; red += blockDim.x) {
        int64_t ai, bi, yi;
        offsets3_for_flat(red, red_rank, red_dims, red_sa, base_a, red_sb, base_b,
                          red_sdy, base_dy, ai, bi, yi);
        const float2 va = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 1) ? a2[ai] : make_float2(0.0f, 0.0f);
        const float2 vb = (OP == FA_COMPLEX_BIN_MUL && OPERAND == 0) ? b2[bi] : make_float2(0.0f, 0.0f);
        const float2 g = complex_backward_value2<OP, OPERAND>(va, vb, dy2[yi]);
        sum_re = __fadd_rn(sum_re, g.x);
        sum_im = __fadd_rn(sum_im, g.y);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_re = __fadd_rn(sum_re, __shfl_down_sync(0xffffffffu, sum_re, offset));
        sum_im = __fadd_rn(sum_im, __shfl_down_sync(0xffffffffu, sum_im, offset));
    }
    __shared__ float smem_re[4];
    __shared__ float smem_im[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem_re[warp] = sum_re;
        smem_im[warp] = sum_im;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total_re = smem_re[0];
        float total_im = smem_im[0];
        for (int w = 1; w < 4; ++w) {
            total_re = __fadd_rn(total_re, smem_re[w]);
            total_im = __fadd_rn(total_im, smem_im[w]);
        }
        if (accumulate) {
            const float2 d = dx2[out_i];
            dx2[out_i] = make_float2(__fadd_rn(d.x, total_re), __fadd_rn(d.y, total_im));
        } else {
            dx2[out_i] = make_float2(total_re, total_im);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Magnitude forward & backward kernels (4-wide 128-bit, 64-bit, and strided)
// -----------------------------------------------------------------------------

__global__ void complex_abs_dense_vec4(uint64_t n_vec4, uint64_t n, float eps,
                                       const float *__restrict__ src,
                                       float *__restrict__ dst) {
    const float4 *src4 = reinterpret_cast<const float4 *>(src);
    float4 *dst4 = reinterpret_cast<float4 *>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec4; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float4 v0 = src4[2 * i];
        const float4 v1 = src4[2 * i + 1];
        dst4[i] = make_float4(
            magnitude(v0.x, v0.y, eps),
            magnitude(v0.z, v0.w, eps),
            magnitude(v1.x, v1.y, eps),
            magnitude(v1.z, v1.w, eps));
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3ULL)) {
        const uint64_t idx = (n & ~3ULL) + threadIdx.x;
        const float2 z = reinterpret_cast<const float2 *>(src)[idx];
        dst[idx] = magnitude(z.x, z.y, eps);
    }
}

__global__ void complex_abs_dense_vec2(uint64_t n, float eps,
                                       const float *__restrict__ src,
                                       float *__restrict__ dst) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float2 z = src2[i];
        dst[i] = magnitude(z.x, z.y, eps);
    }
}

__global__ void complex_abs_strided(uint64_t n, int32_t rank, const uint64_t *dims,
                                    int64_t off_src, const int64_t *src_stride, int64_t off_dst,
                                    const int64_t *dst_stride, float eps, const float *src,
                                    float *dst) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        int64_t si, di;
        offsets2_for_flat(i, rank, dims, src_stride, off_src, dst_stride, off_dst, si, di);
        const float2 z = src2[si];
        dst[di] = magnitude(z.x, z.y, eps);
    }
}

template <bool ACCUMULATE>
__global__ void complex_abs_bwd_dense_vec4(uint64_t n_vec4, uint64_t n, float eps,
                                           const float *__restrict__ src,
                                           const float *__restrict__ dy,
                                           float *__restrict__ dx) {
    const float4 *src4 = reinterpret_cast<const float4 *>(src);
    const float4 *dy4 = reinterpret_cast<const float4 *>(dy);
    float4 *dx4 = reinterpret_cast<float4 *>(dx);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec4; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float4 s0 = src4[2 * i];
        const float4 s1 = src4[2 * i + 1];
        const float4 uy = dy4[i];
        const float2 g0 = magnitude_grad(make_float2(s0.x, s0.y), uy.x, eps);
        const float2 g1 = magnitude_grad(make_float2(s0.z, s0.w), uy.y, eps);
        const float2 g2 = magnitude_grad(make_float2(s1.x, s1.y), uy.z, eps);
        const float2 g3 = magnitude_grad(make_float2(s1.z, s1.w), uy.w, eps);
        if constexpr (ACCUMULATE) {
            float4 d0 = dx4[2 * i];
            float4 d1 = dx4[2 * i + 1];
            d0.x = __fadd_rn(d0.x, g0.x);
            d0.y = __fadd_rn(d0.y, g0.y);
            d0.z = __fadd_rn(d0.z, g1.x);
            d0.w = __fadd_rn(d0.w, g1.y);
            d1.x = __fadd_rn(d1.x, g2.x);
            d1.y = __fadd_rn(d1.y, g2.y);
            d1.z = __fadd_rn(d1.z, g3.x);
            d1.w = __fadd_rn(d1.w, g3.y);
            dx4[2 * i] = d0;
            dx4[2 * i + 1] = d1;
        } else {
            dx4[2 * i] = make_float4(g0.x, g0.y, g1.x, g1.y);
            dx4[2 * i + 1] = make_float4(g2.x, g2.y, g3.x, g3.y);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < (n & 3ULL)) {
        const uint64_t idx = (n & ~3ULL) + threadIdx.x;
        const float2 z = reinterpret_cast<const float2 *>(src)[idx];
        const float2 g = magnitude_grad(z, dy[idx], eps);
        float2 *dx2 = reinterpret_cast<float2 *>(dx);
        if constexpr (ACCUMULATE) {
            const float2 d = dx2[idx];
            dx2[idx] = make_float2(__fadd_rn(d.x, g.x), __fadd_rn(d.y, g.y));
        } else {
            dx2[idx] = g;
        }
    }
}

template <bool ACCUMULATE>
__global__ void complex_abs_bwd_dense_vec2(uint64_t n, float eps,
                                           const float *__restrict__ src,
                                           const float *__restrict__ dy,
                                           float *__restrict__ dx) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    float2 *dx2 = reinterpret_cast<float2 *>(dx);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const float2 g = magnitude_grad(src2[i], dy[i], eps);
        if constexpr (ACCUMULATE) {
            const float2 d = dx2[i];
            dx2[i] = make_float2(__fadd_rn(d.x, g.x), __fadd_rn(d.y, g.y));
        } else {
            dx2[i] = g;
        }
    }
}

__global__ void complex_abs_bwd_strided(uint64_t n, int32_t rank, const uint64_t *dims,
                                        int64_t off_src, const int64_t *src_stride,
                                        int64_t off_dy, const int64_t *dy_stride, int64_t off_dx,
                                        const int64_t *dx_stride, float eps, const float *src,
                                        const float *dy, float *dx, int accumulate) {
    const float2 *src2 = reinterpret_cast<const float2 *>(src);
    float2 *dx2 = reinterpret_cast<float2 *>(dx);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        int64_t si, yi, xi;
        offsets3_for_flat(i, rank, dims, src_stride, off_src, dy_stride, off_dy, dx_stride, off_dx,
                          si, yi, xi);
        const float2 g = magnitude_grad(src2[si], dy[yi], eps);
        if (accumulate) {
            const float2 d = dx2[xi];
            dx2[xi] = make_float2(__fadd_rn(d.x, g.x), __fadd_rn(d.y, g.y));
        } else {
            dx2[xi] = g;
        }
    }
}

static unsigned blocks(uint64_t n) {
    return static_cast<unsigned>(std::min<uint64_t>(std::max<uint64_t>((n + 255) / 256, 1), 65535));
}

static int validate_common(Context *ctx, uint64_t n, const void *src, const void *dst) {
    if (!ctx || (n && (!src || !dst))) return rt(cudaErrorInvalidValue);
    return n ? activate(ctx) : 0;
}

template <int OP, int OPERAND>
static void launch_binary_bwd_dense(Context *ctx, uint64_t n, const float *a, const float *b,
                                    const float *dy, float *dx, int accumulate) {
    const bool aligned = is_aligned_16(dy) && is_aligned_16(dx) &&
                         (OP != FA_COMPLEX_BIN_MUL || (OPERAND == 0 ? is_aligned_16(b) : is_aligned_16(a)));
    if (n >= 2 && aligned) {
        const uint64_t nv = n >> 1;
        if (accumulate) {
            complex_binary_bwd_dense_vec4<OP, OPERAND, true><<<blocks(nv), 256, 0, ctx->stream>>>(nv, n, a, b, dy, dx);
        } else {
            complex_binary_bwd_dense_vec4<OP, OPERAND, false><<<blocks(nv), 256, 0, ctx->stream>>>(nv, n, a, b, dy, dx);
        }
    } else if (accumulate) {
        complex_binary_bwd_dense_vec2<OP, OPERAND, true><<<blocks(n), 256, 0, ctx->stream>>>(n, a, b, dy, dx);
    } else {
        complex_binary_bwd_dense_vec2<OP, OPERAND, false><<<blocks(n), 256, 0, ctx->stream>>>(n, a, b, dy, dx);
    }
}

template <int OP, int OPERAND>
static void launch_binary_bwd_bcast(Context *ctx, const FaComplexBwdMeta *meta,
                                    const uint64_t *kept_dims, const int64_t *kept_sa,
                                    const int64_t *kept_sb, const int64_t *kept_sdy,
                                    const int64_t *kept_sdx, const uint64_t *red_dims,
                                    const int64_t *red_sa, const int64_t *red_sb,
                                    const int64_t *red_sdy, int64_t off_a, int64_t off_b,
                                    int64_t off_dy, int64_t off_dx, const float *a,
                                    const float *b, const float *dy, float *dx, int accumulate) {
    if (meta->red_len >= 64 && meta->kept_len <= 16384) {
        complex_binary_bwd_broadcast_block<OP, OPERAND>
            <<<static_cast<unsigned>(meta->kept_len), 128, 0, ctx->stream>>>(
                meta->kept_len, meta->red_len, meta->kept_rank, kept_dims, kept_sa, kept_sb,
                kept_sdy, kept_sdx, meta->red_rank, red_dims, red_sa, red_sb, red_sdy,
                off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
    } else {
        complex_binary_bwd_broadcast<OP, OPERAND><<<blocks(meta->kept_len), 256, 0, ctx->stream>>>(
            meta->kept_len, meta->red_len, meta->kept_rank, kept_dims, kept_sa, kept_sb,
            kept_sdy, kept_sdx, meta->red_rank, red_dims, red_sa, red_sb, red_sdy,
            off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
    }
}

} // namespace

extern "C" int fa_cuda_complex_meta_create(Context *ctx, int32_t rank, const uint64_t *dims_host,
                                             const int64_t *s0_host, const int64_t *s1_host_opt,
                                             const int64_t *s2_host_opt, size_t *workspace_bytes_out,
                                             FaComplexMeta **out) {
    if (!ctx || !valid_rank(rank) || (rank && (!dims_host || !s0_host || (!s1_host_opt && !s2_host_opt))) ||
        !workspace_bytes_out || !out) return rt(cudaErrorInvalidValue);
    *out = nullptr;
    auto meta = std::unique_ptr<FaComplexMeta>(new (std::nothrow) FaComplexMeta{ctx, rank, nullptr});
    if (!meta) return 1002;
    // Dense [batch, channels, time] with one shared complex coefficient per channel.
    if (rank == 3 && s1_host_opt && s2_host_opt && dims_host[1] && dims_host[1] <= UINT32_MAX &&
        dims_host[2] >= 64 && dims_host[2] <= UINT32_MAX && dims_host[2] % 2 == 0 &&
        s0_host[2] == 1 && s0_host[1] == static_cast<int64_t>(dims_host[2]) &&
        s0_host[0] == static_cast<int64_t>(dims_host[1] * dims_host[2]) &&
        std::equal(s0_host, s0_host + 3, s2_host_opt) &&
        s1_host_opt[0] == 0 && s1_host_opt[1] == 1 && s1_host_opt[2] == 0) {
        meta->channels = static_cast<uint32_t>(dims_host[1]);
        meta->row_pairs = static_cast<uint32_t>(dims_host[2] / 2);
    }
    const size_t bytes = static_cast<size_t>(rank) * sizeof(uint64_t) * 4;
    int code = alloc_meta(ctx, bytes, &meta->storage);
    if (code) return code;
    code = copy_meta(ctx, meta->storage, 0, dims_host, static_cast<size_t>(rank) * sizeof(uint64_t));
    if (!code) code = copy_meta(ctx, meta->storage, static_cast<size_t>(rank) * sizeof(uint64_t), s0_host,
                                static_cast<size_t>(rank) * sizeof(int64_t));
    if (!code && s1_host_opt) code = copy_meta(ctx, meta->storage, static_cast<size_t>(rank) * sizeof(uint64_t) * 2,
                                               s1_host_opt, static_cast<size_t>(rank) * sizeof(int64_t));
    if (!code && s2_host_opt) code = copy_meta(ctx, meta->storage, static_cast<size_t>(rank) * sizeof(uint64_t) * 3,
                                               s2_host_opt, static_cast<size_t>(rank) * sizeof(int64_t));
    if (!code) code = finish_meta(ctx);
    if (code) {
        if (meta->storage) cudaFree(meta->storage);
        return code;
    }
    *workspace_bytes_out = bytes;
    *out = meta.release();
    return 0;
}

extern "C" void fa_cuda_complex_meta_destroy(FaComplexMeta *meta) { destroy_meta(meta); }
extern "C" const uint64_t *fa_cuda_complex_meta_dims_dev(const FaComplexMeta *meta) {
    return meta && meta->rank ? meta->storage : nullptr;
}
extern "C" const int64_t *fa_cuda_complex_meta_stride_dev(const FaComplexMeta *meta, int32_t slot) {
    if (!meta || slot < 0 || slot >= 3 || !meta->rank || !meta->storage) return nullptr;
    return reinterpret_cast<const int64_t *>(meta->storage + static_cast<size_t>(slot + 1) * meta->rank);
}

extern "C" int fa_cuda_complex_bwd_meta_create(
    Context *ctx, int32_t kept_rank, const uint64_t *kept_dims_host, const int64_t *kept_sa_host_opt,
    const int64_t *kept_sb_host_opt, const int64_t *kept_sdy_host, const int64_t *kept_sdx_host,
    int32_t red_rank, const uint64_t *red_dims_host, const int64_t *red_sa_host_opt,
    const int64_t *red_sb_host_opt, const int64_t *red_sdy_host, size_t *workspace_bytes_out,
    FaComplexBwdMeta **out) {
    if (!ctx || !valid_rank(kept_rank) || !valid_rank(red_rank) || !workspace_bytes_out || !out ||
        (kept_rank && (!kept_dims_host || !kept_sdy_host || !kept_sdx_host)) ||
        (red_rank && (!red_dims_host || !red_sdy_host))) return rt(cudaErrorInvalidValue);
    *out = nullptr;
    const size_t k = static_cast<size_t>(kept_rank), r = static_cast<size_t>(red_rank);
    const size_t bytes = (k + 4 * k + r + 3 * r) * sizeof(uint64_t);
    auto meta = std::unique_ptr<FaComplexBwdMeta>(new (std::nothrow) FaComplexBwdMeta{
        ctx, kept_rank, red_rank, kept_rank ? product(kept_dims_host, kept_rank) : 1,
        red_rank ? product(red_dims_host, red_rank) : 1, nullptr});
    if (!meta) return 1002;
    int code = alloc_meta(ctx, bytes, &meta->storage);
    const size_t k_dims = 0, k_sa = k * sizeof(uint64_t), k_sb = 2 * k * sizeof(uint64_t);
    const size_t k_sdy = 3 * k * sizeof(uint64_t), k_sdx = 4 * k * sizeof(uint64_t);
    const size_t r_dims = 5 * k * sizeof(uint64_t), r_sa = r_dims + r * sizeof(uint64_t);
    const size_t r_sb = r_dims + 2 * r * sizeof(uint64_t), r_sdy = r_dims + 3 * r * sizeof(uint64_t);
    if (!code) code = copy_meta(ctx, meta->storage, k_dims, kept_dims_host, k * sizeof(uint64_t));
    if (!code && kept_sa_host_opt) code = copy_meta(ctx, meta->storage, k_sa, kept_sa_host_opt, k * sizeof(int64_t));
    if (!code && kept_sb_host_opt) code = copy_meta(ctx, meta->storage, k_sb, kept_sb_host_opt, k * sizeof(int64_t));
    if (!code) code = copy_meta(ctx, meta->storage, k_sdy, kept_sdy_host, k * sizeof(int64_t));
    if (!code) code = copy_meta(ctx, meta->storage, k_sdx, kept_sdx_host, k * sizeof(int64_t));
    if (!code) code = copy_meta(ctx, meta->storage, r_dims, red_dims_host, r * sizeof(uint64_t));
    if (!code && red_sa_host_opt) code = copy_meta(ctx, meta->storage, r_sa, red_sa_host_opt, r * sizeof(int64_t));
    if (!code && red_sb_host_opt) code = copy_meta(ctx, meta->storage, r_sb, red_sb_host_opt, r * sizeof(int64_t));
    if (!code && red_sdy_host) code = copy_meta(ctx, meta->storage, r_sdy, red_sdy_host, r * sizeof(int64_t));
    if (!code) code = finish_meta(ctx);
    if (code) {
        if (meta->storage) cudaFree(meta->storage);
        return code;
    }
    *workspace_bytes_out = bytes;
    *out = meta.release();
    return 0;
}

extern "C" void fa_cuda_complex_bwd_meta_destroy(FaComplexBwdMeta *meta) { destroy_bwd_meta(meta); }

extern "C" int fa_cuda_complex_conj_fwd(Context *ctx, uint64_t n, const float *src, float *dst) {
    int code = validate_common(ctx, n, src, dst);
    if (code || !n) return code;
    if (n >= 2 && is_aligned_16(src) && is_aligned_16(dst)) {
        const uint64_t nv = n >> 1;
        complex_conj_dense_vec4<false><<<blocks(nv), 256, 0, ctx->stream>>>(nv, n, src, dst);
    } else {
        complex_conj_dense_vec2<false><<<blocks(n), 256, 0, ctx->stream>>>(n, src, dst);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_conj_bwd(Context *ctx, uint64_t n, const float *dy, float *dx, int accumulate) {
    int code = validate_common(ctx, n, dy, dx);
    if (code || !n) return code;
    if (n >= 2 && is_aligned_16(dy) && is_aligned_16(dx)) {
        const uint64_t nv = n >> 1;
        if (accumulate) {
            complex_conj_dense_vec4<true><<<blocks(nv), 256, 0, ctx->stream>>>(nv, n, dy, dx);
        } else {
            complex_conj_dense_vec4<false><<<blocks(nv), 256, 0, ctx->stream>>>(nv, n, dy, dx);
        }
    } else if (accumulate) {
        complex_conj_dense_vec2<true><<<blocks(n), 256, 0, ctx->stream>>>(n, dy, dx);
    } else {
        complex_conj_dense_vec2<false><<<blocks(n), 256, 0, ctx->stream>>>(n, dy, dx);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_conj_strided(Context *ctx, uint64_t n, int rank, const uint64_t *dims_dev,
                                              int64_t off_src, const int64_t *stride_src_dev,
                                              int64_t off_dst, const int64_t *stride_dst_dev,
                                              const float *src, float *dst, int accumulate) {
    int code = validate_common(ctx, n, src, dst);
    if (code || !n || !valid_rank(rank) || (rank && (!dims_dev || !stride_src_dev || !stride_dst_dev))) return code ? code : rt(cudaErrorInvalidValue);
    complex_conj_strided<<<blocks(n), 256, 0, ctx->stream>>>(n, rank, dims_dev, off_src, stride_src_dev,
                                                             off_dst, stride_dst_dev, src, dst, accumulate);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_conj_strided_meta(Context *ctx, uint64_t n, const FaComplexMeta *meta,
                                                   int64_t off_src, int64_t off_dst, const float *src,
                                                   float *dst, int accumulate) {
    if (!meta) return rt(cudaErrorInvalidValue);
    return fa_cuda_complex_conj_strided(ctx, n, meta->rank, fa_cuda_complex_meta_dims_dev(meta), off_src,
                                        fa_cuda_complex_meta_stride_dev(meta, 0), off_dst,
                                        fa_cuda_complex_meta_stride_dev(meta, 1), src, dst, accumulate);
}

extern "C" int fa_cuda_complex_binary_fwd(Context *ctx, int op, uint64_t n, const float *a,
                                            const float *b, float *out) {
    if (op < FA_COMPLEX_BIN_ADD || op > FA_COMPLEX_BIN_MUL) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, a, out);
    if (code || !n || !b) return code ? code : rt(cudaErrorInvalidValue);
    const bool aligned = n >= 2 && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out);
    if (aligned) {
        const uint64_t nv = n >> 1;
        const bool stream_io = ctx->l2_bytes > 0 && (n * 24ULL > ctx->l2_bytes);
        const unsigned grid_n = blocks(nv);
        if (stream_io) {
            switch (op) {
                case FA_COMPLEX_BIN_ADD:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_ADD, true><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
                case FA_COMPLEX_BIN_SUB:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_SUB, true><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
                default:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_MUL, true><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
            }
        } else {
            switch (op) {
                case FA_COMPLEX_BIN_ADD:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_ADD, false><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
                case FA_COMPLEX_BIN_SUB:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_SUB, false><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
                default:
                    complex_binary_dense_vec4<FA_COMPLEX_BIN_MUL, false><<<grid_n, 256, 0, ctx->stream>>>(nv, n, a, b, out);
                    break;
            }
        }
    } else {
        switch (op) {
            case FA_COMPLEX_BIN_ADD:
                complex_binary_dense_vec2<FA_COMPLEX_BIN_ADD><<<blocks(n), 256, 0, ctx->stream>>>(n, a, b, out);
                break;
            case FA_COMPLEX_BIN_SUB:
                complex_binary_dense_vec2<FA_COMPLEX_BIN_SUB><<<blocks(n), 256, 0, ctx->stream>>>(n, a, b, out);
                break;
            default:
                complex_binary_dense_vec2<FA_COMPLEX_BIN_MUL><<<blocks(n), 256, 0, ctx->stream>>>(n, a, b, out);
                break;
        }
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_binary_strided_fwd(Context *ctx, int op, uint64_t n,
                                                    const FaComplexMeta *meta, int64_t off_a,
                                                    int64_t off_b, int64_t off_out, const float *a,
                                                    const float *b, float *out) {
    if (op < FA_COMPLEX_BIN_ADD || op > FA_COMPLEX_BIN_MUL || !meta) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, a, out);
    if (code || !n || !b) return code ? code : rt(cudaErrorInvalidValue);
    if (meta->channels && is_aligned_16(a + 2 * off_a) && is_aligned_16(out + 2 * off_out)) {
        const uint64_t rows = n / (2ULL * meta->row_pairs);
        const uint64_t outer = rows / meta->channels;
        const bool stream_io = ctx->l2_bytes > 0 && (n * 16ULL > ctx->l2_bytes);
        const dim3 grid(
            std::min<uint32_t>(meta->channels, 65535u),
            static_cast<unsigned>(std::min<uint64_t>(outer, 65535ULL)),
            1u);
        const unsigned threads = meta->row_pairs >= 128u ? 128u : meta->row_pairs;
        const auto *va = reinterpret_cast<const float4 *>(a + 2 * off_a);
        const auto *vb = reinterpret_cast<const float2 *>(b + 2 * off_b);
        auto *vo = reinterpret_cast<float4 *>(out + 2 * off_out);
        if (stream_io) {
            switch (op) {
                case FA_COMPLEX_BIN_ADD:
                    complex_binary_rows<FA_COMPLEX_BIN_ADD, true><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
                    break;
                case FA_COMPLEX_BIN_SUB:
                    complex_binary_rows<FA_COMPLEX_BIN_SUB, true><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
                    break;
                default:
                    complex_binary_rows<FA_COMPLEX_BIN_MUL, true><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
            }
        } else {
            switch (op) {
                case FA_COMPLEX_BIN_ADD:
                    complex_binary_rows<FA_COMPLEX_BIN_ADD, false><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
                    break;
                case FA_COMPLEX_BIN_SUB:
                    complex_binary_rows<FA_COMPLEX_BIN_SUB, false><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
                    break;
                default:
                    complex_binary_rows<FA_COMPLEX_BIN_MUL, false><<<grid, threads, 0, ctx->stream>>>(
                        outer, meta->channels, meta->row_pairs, va, vb, vo);
            }
        }
        return rt(cudaGetLastError());
    }
    const auto *dims = fa_cuda_complex_meta_dims_dev(meta);
    const auto *sa = fa_cuda_complex_meta_stride_dev(meta, 0);
    const auto *sb = fa_cuda_complex_meta_stride_dev(meta, 1);
    const auto *so = fa_cuda_complex_meta_stride_dev(meta, 2);
    switch (op) {
        case FA_COMPLEX_BIN_ADD:
            complex_binary_strided<FA_COMPLEX_BIN_ADD><<<blocks(n), 256, 0, ctx->stream>>>(
                n, meta->rank, dims, off_a, sa, off_b, sb, off_out, so, a, b, out);
            break;
        case FA_COMPLEX_BIN_SUB:
            complex_binary_strided<FA_COMPLEX_BIN_SUB><<<blocks(n), 256, 0, ctx->stream>>>(
                n, meta->rank, dims, off_a, sa, off_b, sb, off_out, so, a, b, out);
            break;
        default:
            complex_binary_strided<FA_COMPLEX_BIN_MUL><<<blocks(n), 256, 0, ctx->stream>>>(
                n, meta->rank, dims, off_a, sa, off_b, sb, off_out, so, a, b, out);
            break;
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_binary_bwd(Context *ctx, int op, int operand, uint64_t n,
                                            const float *a, const float *b, const float *dy,
                                            float *dx, int accumulate) {
    if (op < FA_COMPLEX_BIN_ADD || op > FA_COMPLEX_BIN_MUL || operand < 0 || operand > 1) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, dy, dx);
    if (code || !n) return code;
    if (op == FA_COMPLEX_BIN_MUL && !(operand == 0 ? b : a)) return rt(cudaErrorInvalidValue);
    if (op == FA_COMPLEX_BIN_ADD) {
        launch_binary_bwd_dense<FA_COMPLEX_BIN_ADD, 0>(ctx, n, a, b, dy, dx, accumulate);
    } else if (op == FA_COMPLEX_BIN_SUB) {
        if (operand == 0) {
            launch_binary_bwd_dense<FA_COMPLEX_BIN_SUB, 0>(ctx, n, a, b, dy, dx, accumulate);
        } else {
            launch_binary_bwd_dense<FA_COMPLEX_BIN_SUB, 1>(ctx, n, a, b, dy, dx, accumulate);
        }
    } else if (operand == 0) {
        launch_binary_bwd_dense<FA_COMPLEX_BIN_MUL, 0>(ctx, n, a, b, dy, dx, accumulate);
    } else {
        launch_binary_bwd_dense<FA_COMPLEX_BIN_MUL, 1>(ctx, n, a, b, dy, dx, accumulate);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_binary_bwd_broadcast(Context *ctx, int op, int operand,
                                                      const FaComplexBwdMeta *meta, int64_t off_a,
                                                      int64_t off_b, int64_t off_dy, int64_t off_dx,
                                                      const float *a, const float *b, const float *dy,
                                                      float *dx, int accumulate) {
    if (op < FA_COMPLEX_BIN_ADD || op > FA_COMPLEX_BIN_MUL || operand < 0 || operand > 1 || !meta) return rt(cudaErrorInvalidValue);
    if (!ctx || !dx) return rt(cudaErrorInvalidValue);
    if (meta->red_len && (!dy || (op == FA_COMPLEX_BIN_MUL && !(operand == 0 ? b : a))))
        return rt(cudaErrorInvalidValue);
    if (!meta->kept_len || (!meta->red_len && accumulate)) return 0;
    int code = activate(ctx);
    if (code) return code;
    const size_t k = static_cast<size_t>(meta->kept_rank), r = static_cast<size_t>(meta->red_rank);
    const auto *base = meta->storage;
    const auto *kept_dims = base;
    const auto *kept_sa = k ? reinterpret_cast<const int64_t *>(base + k) : nullptr;
    const auto *kept_sb = k ? reinterpret_cast<const int64_t *>(base + 2 * k) : nullptr;
    const auto *kept_sdy = k ? reinterpret_cast<const int64_t *>(base + 3 * k) : nullptr;
    const auto *kept_sdx = k ? reinterpret_cast<const int64_t *>(base + 4 * k) : nullptr;
    const auto *red_dims = r ? base + 5 * k : nullptr;
    const auto *red_sa = r ? reinterpret_cast<const int64_t *>(base + 5 * k + r) : nullptr;
    const auto *red_sb = r ? reinterpret_cast<const int64_t *>(base + 5 * k + 2 * r) : nullptr;
    const auto *red_sdy = r ? reinterpret_cast<const int64_t *>(base + 5 * k + 3 * r) : nullptr;
    if (op == FA_COMPLEX_BIN_ADD) {
        launch_binary_bwd_bcast<FA_COMPLEX_BIN_ADD, 0>(
            ctx, meta, kept_dims, kept_sa, kept_sb, kept_sdy, kept_sdx, red_dims, red_sa,
            red_sb, red_sdy, off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
    } else if (op == FA_COMPLEX_BIN_SUB) {
        if (operand == 0) {
            launch_binary_bwd_bcast<FA_COMPLEX_BIN_SUB, 0>(
                ctx, meta, kept_dims, kept_sa, kept_sb, kept_sdy, kept_sdx, red_dims, red_sa,
                red_sb, red_sdy, off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
        } else {
            launch_binary_bwd_bcast<FA_COMPLEX_BIN_SUB, 1>(
                ctx, meta, kept_dims, kept_sa, kept_sb, kept_sdy, kept_sdx, red_dims, red_sa,
                red_sb, red_sdy, off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
        }
    } else if (operand == 0) {
        launch_binary_bwd_bcast<FA_COMPLEX_BIN_MUL, 0>(
            ctx, meta, kept_dims, kept_sa, kept_sb, kept_sdy, kept_sdx, red_dims, red_sa,
            red_sb, red_sdy, off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
    } else {
        launch_binary_bwd_bcast<FA_COMPLEX_BIN_MUL, 1>(
            ctx, meta, kept_dims, kept_sa, kept_sb, kept_sdy, kept_sdx, red_dims, red_sa,
            red_sb, red_sdy, off_a, off_b, off_dy, off_dx, a, b, dy, dx, accumulate);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_abs_fwd(Context *ctx, uint64_t n, float eps, const float *src,
                                        float *dst) {
    if (!(eps >= 0.0f) || !std::isfinite(eps)) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, src, dst);
    if (code || !n) return code;
    if (n >= 4 && is_aligned_16(src) && is_aligned_16(dst)) {
        const uint64_t nv4 = n >> 2;
        complex_abs_dense_vec4<<<blocks(nv4), 256, 0, ctx->stream>>>(nv4, n, eps, src, dst);
    } else {
        complex_abs_dense_vec2<<<blocks(n), 256, 0, ctx->stream>>>(n, eps, src, dst);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_abs_strided_fwd(Context *ctx, uint64_t n, float eps,
                                                 const FaComplexMeta *meta, int64_t off_src,
                                                 int64_t off_dst, const float *src, float *dst) {
    if (!(eps >= 0.0f) || !std::isfinite(eps) || !meta) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, src, dst);
    if (code || !n) return code;
    complex_abs_strided<<<blocks(n), 256, 0, ctx->stream>>>(n, meta->rank,
                                                             fa_cuda_complex_meta_dims_dev(meta), off_src,
                                                             fa_cuda_complex_meta_stride_dev(meta, 0), off_dst,
                                                             fa_cuda_complex_meta_stride_dev(meta, 1), eps, src, dst);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_abs_bwd(Context *ctx, uint64_t n, float eps, const float *src,
                                        const float *dy, float *dx, int accumulate) {
    if (!(eps >= 0.0f) || !std::isfinite(eps)) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, src, dx);
    if (code || !n || !dy) return code ? code : rt(cudaErrorInvalidValue);
    if (n >= 4 && is_aligned_16(src) && is_aligned_16(dy) && is_aligned_16(dx)) {
        const uint64_t nv4 = n >> 2;
        if (accumulate) {
            complex_abs_bwd_dense_vec4<true><<<blocks(nv4), 256, 0, ctx->stream>>>(nv4, n, eps, src, dy, dx);
        } else {
            complex_abs_bwd_dense_vec4<false><<<blocks(nv4), 256, 0, ctx->stream>>>(nv4, n, eps, src, dy, dx);
        }
    } else if (accumulate) {
        complex_abs_bwd_dense_vec2<true><<<blocks(n), 256, 0, ctx->stream>>>(n, eps, src, dy, dx);
    } else {
        complex_abs_bwd_dense_vec2<false><<<blocks(n), 256, 0, ctx->stream>>>(n, eps, src, dy, dx);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_complex_abs_strided_bwd(Context *ctx, uint64_t n, float eps,
                                                 const FaComplexMeta *meta, int64_t off_src,
                                                 int64_t off_dy, int64_t off_dx, const float *src,
                                                 const float *dy, float *dx, int accumulate) {
    if (!(eps >= 0.0f) || !std::isfinite(eps) || !meta) return rt(cudaErrorInvalidValue);
    int code = validate_common(ctx, n, src, dx);
    if (code || !n || !dy) return code ? code : rt(cudaErrorInvalidValue);
    complex_abs_bwd_strided<<<blocks(n), 256, 0, ctx->stream>>>(n, meta->rank,
                                                                 fa_cuda_complex_meta_dims_dev(meta), off_src,
                                                                 fa_cuda_complex_meta_stride_dev(meta, 0), off_dy,
                                                                 fa_cuda_complex_meta_stride_dev(meta, 1), off_dx,
                                                                 fa_cuda_complex_meta_stride_dev(meta, 2), eps, src, dy, dx, accumulate);
    return rt(cudaGetLastError());
}
