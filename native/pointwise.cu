#include "cuda_backend.h"
#include "pointwise.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>

namespace {
static inline FastDiv32 make_fast_div32(uint32_t d) {
    FastDiv32 fd{};
    fd.d = d;
    if (d <= 1u) {
        fd.mul = 0u;
        fd.shift1 = 0u;
        fd.shift2 = 0u;
        return fd;
    }
    if ((d & (d - 1u)) == 0u) {
        uint8_t l = 0u;
        uint32_t v = d;
        while (v > 1u) { v >>= 1u; ++l; }
        fd.mul = 0u;
        fd.shift1 = 0u;
        fd.shift2 = l;
        return fd;
    }
    uint32_t l = 0u;
    uint32_t v = d - 1u;
    while (v > 0u) { v >>= 1u; ++l; }
    const uint64_t two_l = 1ULL << l;
    const uint64_t m = ((two_l - d) << 32) / d + 1ULL;
    fd.mul = static_cast<uint32_t>(m);
    fd.shift1 = 1u;
    fd.shift2 = static_cast<uint8_t>(l - 1u);
    return fd;
}

__device__ __forceinline__ uint32_t fast_divmod32(uint32_t n, FastDiv32 fd, uint32_t &rem) {
    const uint32_t t = __umulhi(n, fd.mul);
    const uint32_t q = (((n - t) >> fd.shift1) + t) >> fd.shift2;
    rem = n - q * fd.d;
    return q;
}

struct PointwisePlan {
    Context *ctx;
    PointwiseDims dims;
    PointwiseAxis *axes = nullptr;
    InlineAxes4 inline_axes{};
    PointwiseAxis cr_a0{};
    PointwiseAxis cr_a1{};
    PointwiseAxis transpose_outer{};
    int32_t transpose_mode = 0;
    bool flat_unit_out = false;
    bool is_transpose_2d = false;
    bool is_contig_rows = false;
    bool use_inline4 = false;
    PointwisePlan(Context *c, PointwiseDims d) : ctx(c), dims(d) {}
    ~PointwisePlan() {
        cudaSetDevice(ctx->device);
        cudaStreamSynchronize(ctx->stream);
        if (axes) cudaFree(axes);
    }
};

__device__ __forceinline__ float logistic(float x) {
    const float e = expf(-fabsf(x));
    const float num = (x >= 0.0f) ? 1.0f : e;
    return __fdiv_rn(num, __fadd_rn(1.0f, e));
}

template<int OP> __device__ __forceinline__ float unary(float x) {
    if constexpr (OP == 0) return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
    else if constexpr (OP == 1) return __uint_as_float(__float_as_uint(x) & 0x7fffffffu);
    else if constexpr (OP == 2) return __fmul_rn(x, x);
    else if constexpr (OP == 3) return __fdiv_rn(1.0f, x);
    else if constexpr (OP == 4) return sqrtf(x);
    else if constexpr (OP == 5) return expf(x);
    else if constexpr (OP == 6) return logf(x);
    else if constexpr (OP == 7) return x < 0.0f ? 0.0f : x;
    else if constexpr (OP == 8) return logistic(x);
    else if constexpr (OP == 9) return tanhf(x);
    else if constexpr (OP == 10) return x == -INFINITY ? -0.0f : __fmul_rn(x, logistic(x));
    else return __fadd_rn(fmaxf(x, 0.0f), log1pf(expf(-fabsf(x))));
}

template<int OP> __device__ __forceinline__ float binary(float x, float y) {
    if constexpr (OP == 0) return __fadd_rn(x, y);
    else if constexpr (OP == 1) return __fsub_rn(x, y);
    else if constexpr (OP == 2) return __fmul_rn(x, y);
    else return __fdiv_rn(x, y);
}

template<bool STREAM>
__device__ __forceinline__ float4 load_f4(const float4 *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STREAM) {
        return __ldcs(p);
    } else {
        return __ldg(p);
    }
#else
    return __ldg(p);
#endif
}

template<bool STREAM_OUT>
__device__ __forceinline__ void store_f4(float4 *p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STREAM_OUT) {
        __stcs(p, v);
    } else {
        *p = v;
    }
#else
    *p = v;
#endif
}

// Fast 1-shot path for L2-resident 16-byte-aligned dense contiguous tensors (no grid-stride loop,
// 64-bit vector loads/stores maximize occupancy and avoid wave tails on high-SM-count GPUs).
template<int OP, bool BINARY>
__global__ void pointwise_dense_vec2_1shot(
    const float2 *__restrict__ x2,
    const float2 *__restrict__ y2,
    float2 *__restrict__ z2,
    uint32_t vec2_n) {
    (void)y2;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < vec2_n) {
        const float2 av = __ldg(&x2[i]);
        if constexpr (!BINARY) {
            const float2 rv = {unary<OP>(av.x), unary<OP>(av.y)};
            z2[i] = rv;
        } else {
            const float2 bv = __ldg(&y2[i]);
            const float2 rv = {binary<OP>(av.x, bv.x), binary<OP>(av.y, bv.y)};
            z2[i] = rv;
        }
    }
}

// Fast path for 16-byte aligned, length-multiple-of-4 dense contiguous tensors (0 branches, 32-bit indexing).
template<int OP, bool BINARY, bool STREAM>
__global__ void pointwise_dense_vec4(
    const float4 *__restrict__ x4,
    const float4 *__restrict__ y4,
    float4 *__restrict__ z4,
    uint32_t vec4_n) {
    (void)y4;
    const uint32_t bdim = blockDim.x;
    const uint32_t stride2 = bdim * 2u * gridDim.x;
    uint32_t i0 = blockIdx.x * (bdim * 2u) + threadIdx.x;
    for (; i0 + bdim < vec4_n; i0 += stride2) {
        const uint32_t i1 = i0 + bdim;
        const float4 av0 = load_f4<STREAM>(&x4[i0]);
        const float4 av1 = load_f4<STREAM>(&x4[i1]);
        if constexpr (!BINARY) {
            const float4 rv0 = {
                unary<OP>(av0.x), unary<OP>(av0.y), unary<OP>(av0.z), unary<OP>(av0.w)
            };
            store_f4<STREAM>(&z4[i0], rv0);
            const float4 rv1 = {
                unary<OP>(av1.x), unary<OP>(av1.y), unary<OP>(av1.z), unary<OP>(av1.w)
            };
            store_f4<STREAM>(&z4[i1], rv1);
        } else {
            const float4 bv0 = load_f4<STREAM>(&y4[i0]);
            const float4 bv1 = load_f4<STREAM>(&y4[i1]);
            const float4 rv0 = {
                binary<OP>(av0.x, bv0.x), binary<OP>(av0.y, bv0.y),
                binary<OP>(av0.z, bv0.z), binary<OP>(av0.w, bv0.w)
            };
            store_f4<STREAM>(&z4[i0], rv0);
            const float4 rv1 = {
                binary<OP>(av1.x, bv1.x), binary<OP>(av1.y, bv1.y),
                binary<OP>(av1.z, bv1.z), binary<OP>(av1.w, bv1.w)
            };
            store_f4<STREAM>(&z4[i1], rv1);
        }
    }
    if (i0 < vec4_n) {
        const float4 av = load_f4<STREAM>(&x4[i0]);
        if constexpr (!BINARY) {
            const float4 rv = {
                unary<OP>(av.x), unary<OP>(av.y), unary<OP>(av.z), unary<OP>(av.w)
            };
            store_f4<STREAM>(&z4[i0], rv);
        } else {
            const float4 bv = load_f4<STREAM>(&y4[i0]);
            const float4 rv = {
                binary<OP>(av.x, bv.x), binary<OP>(av.y, bv.y),
                binary<OP>(av.z, bv.z), binary<OP>(av.w, bv.w)
            };
            store_f4<STREAM>(&z4[i0], rv);
        }
    }
}

template<int OP, bool BINARY, bool STREAM_OUT>
__global__ void pointwise_flat_vec4(
    const float *x0,
    const float *y0,
    float *__restrict__ z0,
    uint64_t len,
    uint32_t head,
    uint64_t vec4_n,
    int32_t s0,
    int32_t s1) {
    (void)y0;
    (void)s1;
    const uint64_t bdim = blockDim.x;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * bdim + threadIdx.x;
    const uint64_t stride = bdim * gridDim.x;
    const uint64_t tail_start = static_cast<uint64_t>(head) + (vec4_n << 2);

    const float a_const = (s0 == 0) ? __ldg(x0) : 0.0f;
    const float b_const = (BINARY && s1 == 0) ? __ldg(y0) : 0.0f;

    if (tid < head) {
        const float a = (s0 == 0) ? a_const : x0[tid];
        if constexpr (BINARY) {
            const float b = (s1 == 0) ? b_const : y0[tid];
            z0[tid] = binary<OP>(a, b);
        } else {
            z0[tid] = unary<OP>(a);
        }
    }

    const float4 *x4 = (s0 == 1) ? reinterpret_cast<const float4 *>(x0 + head) : nullptr;
    const float4 *y4 = (BINARY && s1 == 1) ? reinterpret_cast<const float4 *>(y0 + head) : nullptr;
    float4 *__restrict__ z4 = reinterpret_cast<float4 *>(z0 + head);

    if constexpr (!BINARY) {
        if (s0 == 1) {
            const uint64_t base = static_cast<uint64_t>(blockIdx.x) * (bdim * 2ULL);
            const uint64_t stride2 = bdim * 2ULL * gridDim.x;
            uint64_t i0 = base + threadIdx.x;
            for (; i0 + bdim < vec4_n; i0 += stride2) {
                const uint64_t i1 = i0 + bdim;
                const float4 av0 = __ldg(&x4[i0]);
                const float4 av1 = __ldg(&x4[i1]);
                float4 rv0;
                rv0.x = unary<OP>(av0.x);
                rv0.y = unary<OP>(av0.y);
                rv0.z = unary<OP>(av0.z);
                rv0.w = unary<OP>(av0.w);
                store_f4<STREAM_OUT>(&z4[i0], rv0);
                float4 rv1;
                rv1.x = unary<OP>(av1.x);
                rv1.y = unary<OP>(av1.y);
                rv1.z = unary<OP>(av1.z);
                rv1.w = unary<OP>(av1.w);
                store_f4<STREAM_OUT>(&z4[i1], rv1);
            }
            if (i0 < vec4_n) {
                const float4 av = __ldg(&x4[i0]);
                float4 rv;
                rv.x = unary<OP>(av.x);
                rv.y = unary<OP>(av.y);
                rv.z = unary<OP>(av.z);
                rv.w = unary<OP>(av.w);
                store_f4<STREAM_OUT>(&z4[i0], rv);
            }
        } else {
            const float r = unary<OP>(a_const);
            const float4 rv = make_float4(r, r, r, r);
            for (uint64_t i = tid; i < vec4_n; i += stride) {
                store_f4<STREAM_OUT>(&z4[i], rv);
            }
        }
    } else {
        if (s0 == 1 && s1 == 1) {
            const uint64_t base = static_cast<uint64_t>(blockIdx.x) * (bdim * 2ULL);
            const uint64_t stride2 = bdim * 2ULL * gridDim.x;
            uint64_t i0 = base + threadIdx.x;
            for (; i0 + bdim < vec4_n; i0 += stride2) {
                const uint64_t i1 = i0 + bdim;
                const float4 av0 = __ldg(&x4[i0]);
                const float4 bv0 = __ldg(&y4[i0]);
                const float4 av1 = __ldg(&x4[i1]);
                const float4 bv1 = __ldg(&y4[i1]);
                float4 rv0;
                rv0.x = binary<OP>(av0.x, bv0.x);
                rv0.y = binary<OP>(av0.y, bv0.y);
                rv0.z = binary<OP>(av0.z, bv0.z);
                rv0.w = binary<OP>(av0.w, bv0.w);
                store_f4<STREAM_OUT>(&z4[i0], rv0);
                float4 rv1;
                rv1.x = binary<OP>(av1.x, bv1.x);
                rv1.y = binary<OP>(av1.y, bv1.y);
                rv1.z = binary<OP>(av1.z, bv1.z);
                rv1.w = binary<OP>(av1.w, bv1.w);
                store_f4<STREAM_OUT>(&z4[i1], rv1);
            }
            if (i0 < vec4_n) {
                const float4 av = __ldg(&x4[i0]);
                const float4 bv = __ldg(&y4[i0]);
                float4 rv;
                rv.x = binary<OP>(av.x, bv.x);
                rv.y = binary<OP>(av.y, bv.y);
                rv.z = binary<OP>(av.z, bv.z);
                rv.w = binary<OP>(av.w, bv.w);
                store_f4<STREAM_OUT>(&z4[i0], rv);
            }
        } else if (s0 == 0 && s1 == 1) {
            for (uint64_t i = tid; i < vec4_n; i += stride) {
                const float4 bv = __ldg(&y4[i]);
                float4 rv;
                rv.x = binary<OP>(a_const, bv.x);
                rv.y = binary<OP>(a_const, bv.y);
                rv.z = binary<OP>(a_const, bv.z);
                rv.w = binary<OP>(a_const, bv.w);
                store_f4<STREAM_OUT>(&z4[i], rv);
            }
        } else if (s0 == 1 && s1 == 0) {
            for (uint64_t i = tid; i < vec4_n; i += stride) {
                const float4 av = __ldg(&x4[i]);
                float4 rv;
                rv.x = binary<OP>(av.x, b_const);
                rv.y = binary<OP>(av.y, b_const);
                rv.z = binary<OP>(av.z, b_const);
                rv.w = binary<OP>(av.w, b_const);
                store_f4<STREAM_OUT>(&z4[i], rv);
            }
        } else {
            const float r = binary<OP>(a_const, b_const);
            const float4 rv = make_float4(r, r, r, r);
            for (uint64_t i = tid; i < vec4_n; i += stride) {
                store_f4<STREAM_OUT>(&z4[i], rv);
            }
        }
    }

    if (tid < len - tail_start) {
        const uint64_t idx = tail_start + tid;
        const float a = (s0 == 0) ? a_const : x0[idx];
        if constexpr (BINARY) {
            const float b = (s1 == 0) ? b_const : y0[idx];
            z0[idx] = binary<OP>(a, b);
        } else {
            z0[idx] = unary<OP>(a);
        }
    }
}

template<int OP, bool BINARY>
__global__ void pointwise_flat(
    PointwiseDims d,
    const float *left,
    const float *right,
    float *__restrict__ out) {
    (void)right;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (uint64_t i = start; i < d.len; i += stride) {
        const int64_t ii = static_cast<int64_t>(i);
        const int64_t x = d.offsets[0] + ii * d.strides[0];
        const int64_t z = d.offsets[2] + ii * d.strides[2];
        if constexpr (BINARY) {
            const int64_t y = d.offsets[1] + ii * d.strides[1];
            out[z] = binary<OP>(left[x], right[y]);
        } else {
            out[z] = unary<OP>(left[x]);
        }
    }
}

template<int OP, bool BINARY>
__global__ void pointwise_transpose_2d(
    PointwiseDims d,
    PointwiseAxis outer,
    const float *left,
    const float *right,
    float *__restrict__ out,
    int32_t mode) {
    __shared__ float tile[32][33];
    const uint64_t rows = outer.dim;
    const uint64_t cols = d.inner;
    const int64_t dst_sr = outer.strides[2];
    const int64_t a_sr = outer.strides[0];
    const int64_t a_sc = d.strides[0];
    const int64_t b_sr = outer.strides[1];
    const int64_t b_sc = d.strides[1];
    (void)right;
    (void)mode;
    (void)a_sr;
    (void)b_sr;
    (void)b_sc;

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t tile_c = static_cast<uint64_t>(blockIdx.x) * 32ULL;
    const uint64_t tile_r = static_cast<uint64_t>(blockIdx.y) * 32ULL;

    const uint64_t r_in = tile_r + tx;
    if (r_in < rows) {
        const int64_t r_i = static_cast<int64_t>(r_in);
        if constexpr (!BINARY) {
            const int64_t base_a = d.offsets[0] + r_i;
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t c_in = tile_c + ty + j;
                if (c_in < cols) {
                    tile[tx][ty + j] = unary<OP>(left[base_a + static_cast<int64_t>(c_in) * a_sc]);
                }
            }
        } else if (mode == 0) {
            const int64_t base_a = d.offsets[0] + r_i;
            const int64_t base_b = d.offsets[1] + r_i;
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t c_in = tile_c + ty + j;
                if (c_in < cols) {
                    const int64_t ci = static_cast<int64_t>(c_in);
                    tile[tx][ty + j] = binary<OP>(left[base_a + ci * a_sc], right[base_b + ci * b_sc]);
                }
            }
        } else if (mode == 1) {
            const int64_t base_a = d.offsets[0] + r_i;
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t c_in = tile_c + ty + j;
                if (c_in < cols) {
                    tile[tx][ty + j] = left[base_a + static_cast<int64_t>(c_in) * a_sc];
                }
            }
        } else {
            const int64_t base_b = d.offsets[1] + r_i;
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t c_in = tile_c + ty + j;
                if (c_in < cols) {
                    tile[tx][ty + j] = right[base_b + static_cast<int64_t>(c_in) * b_sc];
                }
            }
        }
    }
    __syncthreads();

    const uint64_t c_out = tile_c + tx;
    if (c_out < cols) {
        const int64_t c_i = static_cast<int64_t>(c_out);
        if constexpr (!BINARY) {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t r_out = tile_r + ty + j;
                if (r_out < rows) {
                    out[d.offsets[2] + static_cast<int64_t>(r_out) * dst_sr + c_i] = tile[ty + j][tx];
                }
            }
        } else if (mode == 0) {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t r_out = tile_r + ty + j;
                if (r_out < rows) {
                    out[d.offsets[2] + static_cast<int64_t>(r_out) * dst_sr + c_i] = tile[ty + j][tx];
                }
            }
        } else if (mode == 1) {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t r_out = tile_r + ty + j;
                if (r_out < rows) {
                    const int64_t ri = static_cast<int64_t>(r_out);
                    const float bv = (b_sc == 1)
                        ? right[d.offsets[1] + ri * b_sr + c_i]
                        : __ldg(right + d.offsets[1] + ri * b_sr);
                    out[d.offsets[2] + ri * dst_sr + c_i] = binary<OP>(tile[ty + j][tx], bv);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const uint64_t r_out = tile_r + ty + j;
                if (r_out < rows) {
                    const int64_t ri = static_cast<int64_t>(r_out);
                    const float av = (a_sc == 1)
                        ? left[d.offsets[0] + ri * a_sr + c_i]
                        : __ldg(left + d.offsets[0] + ri * a_sr);
                    out[d.offsets[2] + ri * dst_sr + c_i] = binary<OP>(av, tile[ty + j][tx]);
                }
            }
        }
    }
}

template<int OP, bool BINARY>
__global__ void pointwise_contig_rows(
    PointwiseDims d,
    PointwiseAxis a0,
    PointwiseAxis a1,
    const float *left,
    const float *right,
    float *__restrict__ out) {
    (void)right;
    const uint64_t inner = d.inner;
    const uint64_t col_start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t col_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const int32_t s0 = static_cast<int32_t>(d.strides[0]);
    const int32_t s1 = static_cast<int32_t>(d.strides[1]);
    (void)s1;

    for (uint64_t r0 = blockIdx.z; r0 < a0.dim; r0 += gridDim.z) {
        const int64_t r0i = static_cast<int64_t>(r0);
        const int64_t x0_base = d.offsets[0] + r0i * a0.strides[0];
        const int64_t y0_base = BINARY ? (d.offsets[1] + r0i * a0.strides[1]) : 0;
        const int64_t z0_base = d.offsets[2] + r0i * a0.strides[2];
        for (uint64_t r1 = blockIdx.y; r1 < a1.dim; r1 += gridDim.y) {
            const int64_t r1i = static_cast<int64_t>(r1);
            const float *rx = left + (x0_base + r1i * a1.strides[0]);
            const float *ry = BINARY ? (right + (y0_base + r1i * a1.strides[1])) : nullptr;
            float *rz = out + (z0_base + r1i * a1.strides[2]);

            const float a_const = (s0 == 0) ? __ldg(rx) : 0.0f;
            const float b_const = (BINARY && s1 == 0) ? __ldg(ry) : 0.0f;

            const uintptr_t zp = reinterpret_cast<uintptr_t>(rz);
            const uint32_t head = static_cast<uint32_t>((4u - ((zp & 15u) >> 2)) & 3u);
            const bool aligned =
                (inner >= static_cast<uint64_t>(head) + 4ULL) &&
                ((zp & 3u) == 0u) &&
                (s0 == 0 || ((reinterpret_cast<uintptr_t>(rx + head) & 15u) == 0u)) &&
                (!BINARY || s1 == 0 || ((reinterpret_cast<uintptr_t>(ry + head) & 15u) == 0u));

            if (aligned) {
                const uint64_t vec4_n = (inner - head) >> 2;
                const uint64_t tail_start = static_cast<uint64_t>(head) + (vec4_n << 2);
                if (col_start < head) {
                    const float a = (s0 == 0) ? a_const : rx[col_start];
                    if constexpr (BINARY) {
                        const float b = (s1 == 0) ? b_const : ry[col_start];
                        rz[col_start] = binary<OP>(a, b);
                    } else {
                        rz[col_start] = unary<OP>(a);
                    }
                }
                const float4 *x4 = (s0 == 1) ? reinterpret_cast<const float4 *>(rx + head) : nullptr;
                const float4 *y4 = (BINARY && s1 == 1) ? reinterpret_cast<const float4 *>(ry + head) : nullptr;
                float4 *z4 = reinterpret_cast<float4 *>(rz + head);
                if constexpr (!BINARY) {
                    if (s0 == 1) {
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            const float4 av = x4[i];
                            float4 rv;
                            rv.x = unary<OP>(av.x);
                            rv.y = unary<OP>(av.y);
                            rv.z = unary<OP>(av.z);
                            rv.w = unary<OP>(av.w);
                            z4[i] = rv;
                        }
                    } else {
                        const float r = unary<OP>(a_const);
                        const float4 rv = make_float4(r, r, r, r);
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            z4[i] = rv;
                        }
                    }
                } else {
                    if (s0 == 1 && s1 == 1) {
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            const float4 av = x4[i];
                            const float4 bv = y4[i];
                            float4 rv;
                            rv.x = binary<OP>(av.x, bv.x);
                            rv.y = binary<OP>(av.y, bv.y);
                            rv.z = binary<OP>(av.z, bv.z);
                            rv.w = binary<OP>(av.w, bv.w);
                            z4[i] = rv;
                        }
                    } else if (s0 == 0 && s1 == 1) {
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            const float4 bv = y4[i];
                            float4 rv;
                            rv.x = binary<OP>(a_const, bv.x);
                            rv.y = binary<OP>(a_const, bv.y);
                            rv.z = binary<OP>(a_const, bv.z);
                            rv.w = binary<OP>(a_const, bv.w);
                            z4[i] = rv;
                        }
                    } else if (s0 == 1 && s1 == 0) {
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            const float4 av = x4[i];
                            float4 rv;
                            rv.x = binary<OP>(av.x, b_const);
                            rv.y = binary<OP>(av.y, b_const);
                            rv.z = binary<OP>(av.z, b_const);
                            rv.w = binary<OP>(av.w, b_const);
                            z4[i] = rv;
                        }
                    } else {
                        const float r = binary<OP>(a_const, b_const);
                        const float4 rv = make_float4(r, r, r, r);
                        for (uint64_t i = col_start; i < vec4_n; i += col_stride) {
                            z4[i] = rv;
                        }
                    }
                }
                if (col_start < inner - tail_start) {
                    const uint64_t idx = tail_start + col_start;
                    const float a = (s0 == 0) ? a_const : rx[idx];
                    if constexpr (BINARY) {
                        const float b = (s1 == 0) ? b_const : ry[idx];
                        rz[idx] = binary<OP>(a, b);
                    } else {
                        rz[idx] = unary<OP>(a);
                    }
                }
            } else {
                for (uint64_t c = col_start; c < inner; c += col_stride) {
                    const float a = (s0 == 0) ? a_const : rx[c];
                    if constexpr (BINARY) {
                        const float b = (s1 == 0) ? b_const : ry[c];
                        rz[c] = binary<OP>(a, b);
                    } else {
                        rz[c] = unary<OP>(a);
                    }
                }
            }
        }
    }
}

template<int OP, bool BINARY>
__global__ void pointwise_inline4(
    PointwiseDims d,
    InlineAxes4 ia,
    const float *left,
    const float *right,
    float *__restrict__ out) {
    (void)right;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (uint64_t i = start; i < d.len; i += stride) {
        const uint32_t ii = static_cast<uint32_t>(i);
        uint32_t col;
        uint32_t row = fast_divmod32(ii, ia.inner_div, col);
        const int64_t coli = static_cast<int64_t>(col);
        int64_t x = d.offsets[0] + coli * d.strides[0];
        int64_t y = BINARY ? (d.offsets[1] + coli * d.strides[1]) : 0;
        int64_t z = d.offsets[2] + coli * d.strides[2];
        if (d.rank == 4) {
            uint32_t c;
            row = fast_divmod32(row, ia.axes[3].div, c);
            const int64_t ci = static_cast<int64_t>(c);
            x += ci * ia.axes[3].strides[0];
            if constexpr (BINARY) y += ci * ia.axes[3].strides[1];
            z += ci * ia.axes[3].strides[2];
        }
        if (d.rank >= 3) {
            uint32_t c;
            row = fast_divmod32(row, ia.axes[2].div, c);
            const int64_t ci = static_cast<int64_t>(c);
            x += ci * ia.axes[2].strides[0];
            if constexpr (BINARY) y += ci * ia.axes[2].strides[1];
            z += ci * ia.axes[2].strides[2];
        }
        if (d.rank >= 2) {
            uint32_t c;
            row = fast_divmod32(row, ia.axes[1].div, c);
            const int64_t ci = static_cast<int64_t>(c);
            x += ci * ia.axes[1].strides[0];
            if constexpr (BINARY) y += ci * ia.axes[1].strides[1];
            z += ci * ia.axes[1].strides[2];
        }
        const int64_t c0 = static_cast<int64_t>(row);
        x += c0 * ia.axes[0].strides[0];
        if constexpr (BINARY) y += c0 * ia.axes[0].strides[1];
        z += c0 * ia.axes[0].strides[2];
        if constexpr (BINARY) out[z] = binary<OP>(left[x], right[y]);
        else out[z] = unary<OP>(left[x]);
    }
}

template<int OP, bool BINARY>
__global__ void pointwise_general(
    PointwiseDims d,
    const PointwiseAxis *axes,
    const float *left,
    const float *right,
    float *__restrict__ out) {
    (void)right;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (uint64_t i = start; i < d.len; i += stride) {
        int64_t x = d.offsets[0], y = d.offsets[1], z = d.offsets[2];
        const auto column = static_cast<int64_t>(i % d.inner);
        auto row = i / d.inner;
        x += column * d.strides[0];
        if constexpr (BINARY) y += column * d.strides[1];
        z += column * d.strides[2];
        for (int axis = d.rank - 1; axis >= 0; --axis) {
            const auto coordinate = static_cast<int64_t>(row % axes[axis].dim);
            row /= axes[axis].dim;
            x += coordinate * axes[axis].strides[0];
            if constexpr (BINARY) y += coordinate * axes[axis].strides[1];
            z += coordinate * axes[axis].strides[2];
        }
        if constexpr (BINARY) out[z] = binary<OP>(left[x], right[y]);
        else out[z] = unary<OP>(left[x]);
    }
}

template<int OP, bool BINARY>
void launch(const PointwisePlan *p, const float *x, const float *y, float *out) {
    const PointwiseDims &d = p->dims;
    cudaStream_t stream = p->ctx->stream;
    if (!d.rank) {
        if (p->flat_unit_out) {
            const float *x0 = x + d.offsets[0];
            const float *y0 = BINARY ? (y + d.offsets[1]) : nullptr;
            float *z0 = out + d.offsets[2];
            const uintptr_t zp = reinterpret_cast<uintptr_t>(z0);
            const uint32_t head = static_cast<uint32_t>((4u - ((zp & 15u) >> 2)) & 3u);
            const int32_t s0 = static_cast<int32_t>(d.strides[0]);
            const int32_t s1 = static_cast<int32_t>(d.strides[1]);
            const bool aligned =
                (d.len >= static_cast<uint64_t>(head) + 4ULL) &&
                ((zp & 3u) == 0u) &&
                (s0 == 0 || ((reinterpret_cast<uintptr_t>(x0 + head) & 15u) == 0u)) &&
                (!BINARY || s1 == 0 || ((reinterpret_cast<uintptr_t>(y0 + head) & 15u) == 0u));
            if (aligned) {
                const uint64_t vec4_n = (d.len - head) >> 2;
                const bool use_unroll2 = (!BINARY && s0 == 1) || (BINARY && s0 == 1 && s1 == 1);
                const uint64_t work_n = use_unroll2 ? ((vec4_n + 1ULL) >> 1) : vec4_n;
                const size_t l2_thresh = p->ctx->l2_bytes > 0
                    ? (p->ctx->l2_bytes * 3ULL / 4ULL) : (4ULL << 20);
                const bool stream_out = (d.len * sizeof(float)) >= l2_thresh;
                const bool dense_exact =
                    use_unroll2 && head == 0u && ((d.len & 3ULL) == 0ULL) && vec4_n <= 0x7fffffffULL;
                if (dense_exact) {
                    const uint64_t sm_cap = (p->ctx->sm_count > 0)
                        ? (static_cast<uint64_t>(p->ctx->sm_count) * 10ULL) : 65535ULL;
                    const uint64_t full_blocks = (work_n + 255ULL) / 256ULL;
                    const auto grid = static_cast<unsigned>(
                        std::max<uint64_t>(1ULL, std::min<uint64_t>(full_blocks, std::min<uint64_t>(sm_cap, 65535ULL))));
                    const float4 *x4 = reinterpret_cast<const float4 *>(x0);
                    const float4 *y4 = BINARY ? reinterpret_cast<const float4 *>(y0) : nullptr;
                    float4 *z4 = reinterpret_cast<float4 *>(z0);
                    if (stream_out) {
                        pointwise_dense_vec4<OP, BINARY, true><<<grid, 256, 0, stream>>>(
                            x4, y4, z4, static_cast<uint32_t>(vec4_n));
                    } else {
                        const uint64_t vec2_n = vec4_n << 1;
                        const uint64_t blocks2 = (vec2_n + 255ULL) / 256ULL;
                        if (blocks2 <= 65535ULL) {
                            const float2 *x2 = reinterpret_cast<const float2 *>(x0);
                            const float2 *y2 = BINARY ? reinterpret_cast<const float2 *>(y0) : nullptr;
                            float2 *z2 = reinterpret_cast<float2 *>(z0);
                            pointwise_dense_vec2_1shot<OP, BINARY><<<static_cast<unsigned>(blocks2), 256, 0, stream>>>(
                                x2, y2, z2, static_cast<uint32_t>(vec2_n));
                        } else {
                            pointwise_dense_vec4<OP, BINARY, false><<<grid, 256, 0, stream>>>(
                                x4, y4, z4, static_cast<uint32_t>(vec4_n));
                        }
                    }
                    return;
                }
                const auto grid = static_cast<unsigned>(
                    std::max<uint64_t>(1ULL, std::min<uint64_t>((work_n + 255ULL) / 256ULL, 65535ULL)));
                if (stream_out) {
                    pointwise_flat_vec4<OP, BINARY, true><<<grid, 256, 0, stream>>>(
                        x0, y0, z0, d.len, head, vec4_n, s0, s1);
                } else {
                    pointwise_flat_vec4<OP, BINARY, false><<<grid, 256, 0, stream>>>(
                        x0, y0, z0, d.len, head, vec4_n, s0, s1);
                }
                return;
            }
        }
        const auto grid = static_cast<unsigned>(std::min<uint64_t>((d.len + 255ULL) / 256ULL, 65535ULL));
        pointwise_flat<OP, BINARY><<<grid, 256, 0, stream>>>(d, x, y, out);
        return;
    }
    if (p->is_transpose_2d) {
        const auto tx = static_cast<unsigned>((d.inner + 31ULL) / 32ULL);
        const auto ty = static_cast<unsigned>((p->transpose_outer.dim + 31ULL) / 32ULL);
        pointwise_transpose_2d<OP, BINARY><<<dim3(tx, ty), dim3(32, 8), 0, stream>>>(
            d, p->transpose_outer, x, y, out, p->transpose_mode);
        return;
    }
    if (p->is_contig_rows) {
        const uint64_t q = d.inner >> 2;
        const unsigned bx = (q <= 32ULL) ? 32u : ((q <= 64ULL) ? 64u : ((q <= 128ULL) ? 128u : 256u));
        const auto gx = static_cast<unsigned>(
            std::max<uint64_t>(1ULL, std::min<uint64_t>((q + bx - 1ULL) / bx, 65535ULL)));
        const auto gy = static_cast<unsigned>(std::min<uint64_t>(p->cr_a1.dim, 65535ULL));
        const auto gz = static_cast<unsigned>(std::min<uint64_t>(p->cr_a0.dim, 65535ULL));
        pointwise_contig_rows<OP, BINARY><<<dim3(gx, gy, gz), bx, 0, stream>>>(
            d, p->cr_a0, p->cr_a1, x, y, out);
        return;
    }
    const auto grid = static_cast<unsigned>(std::min<uint64_t>((d.len + 255ULL) / 256ULL, 65535ULL));
    if (p->use_inline4) {
        pointwise_inline4<OP, BINARY><<<grid, 256, 0, stream>>>(d, p->inline_axes, x, y, out);
    } else {
        pointwise_general<OP, BINARY><<<grid, 256, 0, stream>>>(d, p->axes, x, y, out);
    }
}
}
#define TRY_POINTWISE(call) do { int status = (call); if (status) return status; } while (0)
extern "C" int fa_cuda_pointwise_create(Context *ctx, PointwiseDims d, const PointwiseAxis *axes,
    size_t *workspace, void **out) {
    if (!ctx || !workspace || !out || d.rank < 0 || d.rank > 63 ||
        (d.len && (!d.inner || d.len % d.inner)) ||
        (d.arity != 1 && d.arity != 2) || d.operation < 0 ||
        d.operation >= (d.arity == 1 ? 12 : 4) || (d.rank && !axes)) return rt(cudaErrorInvalidValue);
    TRY_POINTWISE(activate(ctx));
    auto p = std::unique_ptr<PointwisePlan>(new(std::nothrow) PointwisePlan(ctx, d));
    if (!p) return 1002;
    const size_t bytes = d.rank * sizeof(PointwiseAxis);
    if (bytes) {
        TRY_POINTWISE(rt(cudaMalloc(&p->axes, bytes)));
        TRY_POINTWISE(rt(cudaMemcpyAsync(p->axes, axes, bytes, cudaMemcpyHostToDevice, ctx->stream)));
        TRY_POINTWISE(rt(cudaStreamSynchronize(ctx->stream)));
    }
    if (d.len > 0) {
        const bool binary = (d.arity == 2);
        const bool unit_out = (d.strides[2] == 1);
        const bool s0_dense = (d.strides[0] == 0 || d.strides[0] == 1);
        const bool s1_dense = (!binary || d.strides[1] == 0 || d.strides[1] == 1);
        if (d.rank == 0) {
            p->flat_unit_out = unit_out && s0_dense && s1_dense;
        } else {
            if (d.rank == 1 && unit_out) {
                const int64_t a_sr = axes[0].strides[0];
                const int64_t a_sc = d.strides[0];
                const int64_t b_sr = axes[0].strides[1];
                const int64_t b_sc = d.strides[1];
                const bool a_trans = (a_sr == 1 && a_sc != 0 && a_sc != 1);
                const bool b_trans = binary && (b_sr == 1 && b_sc != 0 && b_sc != 1);
                const bool a_ok = a_trans || a_sc == 0 || a_sc == 1;
                const bool b_ok = !binary || b_trans || b_sc == 0 || b_sc == 1;
                const uint64_t tx = (d.inner + 31ULL) / 32ULL;
                const uint64_t ty = (axes[0].dim + 31ULL) / 32ULL;
                if ((a_trans || b_trans) && a_ok && b_ok && tx <= 65535ULL && ty <= 65535ULL) {
                    p->is_transpose_2d = true;
                    p->transpose_outer = axes[0];
                    p->transpose_mode = !binary ? 0 : ((a_trans && b_trans) ? 0 : (a_trans ? 1 : 2));
                }
            }
            if (!p->is_transpose_2d && (d.rank == 1 || d.rank == 2) && unit_out && s0_dense && s1_dense) {
                p->is_contig_rows = true;
                if (d.rank == 1) {
                    p->cr_a0 = PointwiseAxis{1ULL, {0, 0, 0}};
                    p->cr_a1 = axes[0];
                } else {
                    p->cr_a0 = axes[0];
                    p->cr_a1 = axes[1];
                }
            }
            if (d.rank <= 4 && d.len <= 0xffffffffULL) {
                p->use_inline4 = true;
                p->inline_axes.inner_div = make_fast_div32(static_cast<uint32_t>(d.inner));
                for (int k = 0; k < d.rank; ++k) {
                    p->inline_axes.axes[k].div = make_fast_div32(static_cast<uint32_t>(axes[k].dim));
                    p->inline_axes.axes[k].strides[0] = axes[k].strides[0];
                    p->inline_axes.axes[k].strides[1] = axes[k].strides[1];
                    p->inline_axes.axes[k].strides[2] = axes[k].strides[2];
                }
            }
        }
    }
    *workspace = bytes;
    *out = p.release();
    return 0;
}
extern "C" int fa_cuda_pointwise_run(const PointwisePlan *p, const float *x, const float *y, float *out) {
    if (!p || (!x && p->dims.len) || (!out && p->dims.len) || (p->dims.arity == 2 && !y && p->dims.len))
        return rt(cudaErrorInvalidValue);
    if (!p->dims.len) return 0;
    TRY_POINTWISE(activate(p->ctx));
    if (p->dims.arity == 1) {
        switch (p->dims.operation) {
            case 0: launch<0,false>(p,x,y,out); break;
            case 1: launch<1,false>(p,x,y,out); break;
            case 2: launch<2,false>(p,x,y,out); break;
            case 3: launch<3,false>(p,x,y,out); break;
            case 4: launch<4,false>(p,x,y,out); break;
            case 5: launch<5,false>(p,x,y,out); break;
            case 6: launch<6,false>(p,x,y,out); break;
            case 7: launch<7,false>(p,x,y,out); break;
            case 8: launch<8,false>(p,x,y,out); break;
            case 9: launch<9,false>(p,x,y,out); break;
            case 10: launch<10,false>(p,x,y,out); break;
            case 11: launch<11,false>(p,x,y,out); break;
        }
    } else {
        switch (p->dims.operation) {
            case 0: launch<0,true>(p,x,y,out); break;
            case 1: launch<1,true>(p,x,y,out); break;
            case 2: launch<2,true>(p,x,y,out); break;
            case 3: launch<3,true>(p,x,y,out); break;
        }
    }
    return rt(cudaGetLastError());
}
extern "C" void fa_cuda_pointwise_destroy(PointwisePlan *p) { delete p; }
