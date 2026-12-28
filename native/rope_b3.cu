#include "rope_b3.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

__host__ __device__ __forceinline__ uint64_t umin64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

template<typename T>
struct RopeElem;

template<>
struct RopeElem<float> {
    static __device__ __forceinline__ float load(const float *p) { return *p; }
    static __device__ __forceinline__ void store(float *p, float v) { *p = v; }
    static __device__ __forceinline__ float zero() { return 0.0f; }
};

template<>
struct RopeElem<__nv_bfloat16> {
    static __device__ __forceinline__ float load(const __nv_bfloat16 *p) {
        return __bfloat162float(*p);
    }
    static __device__ __forceinline__ void store(__nv_bfloat16 *p, float v) {
        *p = __float2bfloat16_rn(v);
    }
    static __device__ __forceinline__ uint32_t pack2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&p);
#else
        __nv_bfloat16 arr[2] = {__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
        return *reinterpret_cast<const uint32_t *>(arr);
#endif
    }
    static __device__ __forceinline__ float2 unpack2(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u));
#else
        const __nv_bfloat16 *arr = reinterpret_cast<const __nv_bfloat16 *>(&u);
        return make_float2(__bfloat162float(arr[0]), __bfloat162float(arr[1]));
#endif
    }
    static __device__ __forceinline__ __nv_bfloat16 zero() {
        uint16_t z = 0u;
        return *reinterpret_cast<const __nv_bfloat16 *>(&z);
    }
};

template<>
struct RopeElem<__half> {
    static __device__ __forceinline__ float load(const __half *p) {
        return __half2float(*p);
    }
    static __device__ __forceinline__ void store(__half *p, float v) {
        *p = __float2half_rn(v);
    }
    static __device__ __forceinline__ uint32_t pack2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        __half2 p = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&p);
#else
        __half arr[2] = {__float2half_rn(a), __float2half_rn(b)};
        return *reinterpret_cast<const uint32_t *>(arr);
#endif
    }
    static __device__ __forceinline__ float2 unpack2(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        return __half22float2(*reinterpret_cast<const __half2 *>(&u));
#else
        const __half *arr = reinterpret_cast<const __half *>(&u);
        return make_float2(__half2float(arr[0]), __half2float(arr[1]));
#endif
    }
    static __device__ __forceinline__ __half zero() {
        uint16_t z = 0u;
        return *reinterpret_cast<const __half *>(&z);
    }
};

__device__ __forceinline__ int64_t read_cu_valid(const void *cu_ptr, int cu_is_i64, int idx, int seq_len) {
    if (cu_is_i64) {
        int64_t v = reinterpret_cast<const int64_t *>(cu_ptr)[idx];
        return (v < 0 || v > seq_len) ? -1 : v;
    } else {
        uint32_t v = reinterpret_cast<const uint32_t *>(cu_ptr)[idx];
        return (v == 0xFFFFFFFFu || static_cast<int64_t>(v) > seq_len) ? -1 : static_cast<int64_t>(v);
    }
}

// Resolves token `t` to its local segment position (returns -1 if `t` is a sentinel-masked padded lane).
__device__ __forceinline__ int64_t resolve_local_pos(
    int t,
    int seq_len,
    int max_segments,
    const void *cu_ptr,
    int cu_is_i64,
    const FaStepControlBlock *ctrl_opt)
{
    if (!cu_ptr || max_segments <= 0) {
        if (ctrl_opt && ctrl_opt->active_tokens > 0 && t >= ctrl_opt->active_tokens) {
            return -1;
        }
        return static_cast<int64_t>(t);
    }
    int lim_segs = max_segments;
    if (ctrl_opt && ctrl_opt->num_segments > 0 && ctrl_opt->num_segments < lim_segs) {
        lim_segs = ctrl_opt->num_segments;
    }
    int active_segs = 0;
    int64_t prev = 0;
    for (int s = 0; s < lim_segs; ++s) {
        int64_t end = read_cu_valid(cu_ptr, cu_is_i64, s + 1, seq_len);
        if (end < 0 || end < prev) break;
        prev = end;
        active_segs = s + 1;
    }
    int active_tokens = static_cast<int>(prev);
    if (ctrl_opt && ctrl_opt->active_tokens > 0 && ctrl_opt->active_tokens < active_tokens) {
        active_tokens = ctrl_opt->active_tokens;
    }
    if (t >= active_tokens || active_segs == 0) {
        return -1;
    }
    int lo = 0, hi = active_segs;
    while (lo + 1 < hi) {
        int mid = lo + ((hi - lo) >> 1);
        int64_t v = read_cu_valid(cu_ptr, cu_is_i64, mid, seq_len);
        if (v < 0) v = active_tokens;
        if (v <= t) lo = mid;
        else hi = mid;
    }
    int64_t s0 = read_cu_valid(cu_ptr, cu_is_i64, lo, seq_len);
    int64_t s1 = read_cu_valid(cu_ptr, cu_is_i64, lo + 1, seq_len);
    if (s0 < 0) s0 = active_tokens;
    if (s1 < 0 || s1 > active_tokens) s1 = active_tokens;
    if (t < s0 || t >= s1) return -1;
    return static_cast<int64_t>(t) - s0;
}

__device__ __forceinline__ int64_t resolve_pos_offset(
    int32_t base_offset,
    const void *pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *ctrl_opt)
{
    int64_t off = static_cast<int64_t>(base_offset);
    if (pos_offset_opt) {
        off += off_is_i64
            ? *reinterpret_cast<const int64_t *>(pos_offset_opt)
            : static_cast<int64_t>(*reinterpret_cast<const uint32_t *>(pos_offset_opt));
    }
    if (ctrl_opt) {
        off += static_cast<int64_t>(ctrl_opt->pos_offset);
    }
    return off;
}

__device__ __forceinline__ void eval_cs_pair(
    int64_t local_t,
    int64_t eff_off,
    int j,
    int half,
    float mscale,
    bool use_dyn,
    const float *cos_tbl,
    const float *sin_tbl,
    const double *inv_freq_f64,
    float &c,
    float &s)
{
    if (!use_dyn) {
        size_t idx = static_cast<size_t>(local_t) * static_cast<size_t>(half) + static_cast<size_t>(j);
        c = cos_tbl[idx];
        s = sin_tbl[idx];
    } else {
        double angle = static_cast<double>(local_t + eff_off) * inv_freq_f64[j];
        float sf, cf;
        sincosf(static_cast<float>(angle), &sf, &cf);
        c = cf * mscale;
        s = sf * mscale;
    }
}

__device__ __forceinline__ void store_u4(uint4 *dst, uint4 v, bool stream_out) {
    if (stream_out) {
        __stcs(dst, v);
    } else {
        *dst = v;
    }
}

__device__ __forceinline__ void store_f4(float4 *dst, float4 v, bool stream_out) {
    if (stream_out) {
        __stcs(dst, v);
    } else {
        *dst = v;
    }
}

// ============================================================================
// Fast 128-bit Vectorized Kernel for BF16 / FP16 (8 elements per uint4)
// ============================================================================
template<typename ElemT, bool INTERLEAVED, bool INVERSE, bool ACCUMULATE, bool USE_DYN>
__global__ void rope_vec_half_kernel(
    NativeTypedRopeDims g,
    const float *__restrict__ cos_tbl,
    const float *__restrict__ sin_tbl,
    const double *__restrict__ inv_freq_f64,
    const ElemT *__restrict__ inp,
    const void *__restrict__ cu_ptr,
    int cu_is_i64,
    const void *__restrict__ pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *__restrict__ ctrl_opt,
    ElemT *__restrict__ out,
    bool stream_out)
{
    const uint64_t d0 = g.dims[0], d1 = g.dims[1], d2 = g.dims[2], d3 = g.dims[3];
    const int seq_len = static_cast<int>((g.seq_axis == 2) ? d2 : d1);
    const int half = g.rotary_dim >> 1;
    const uint64_t half8 = static_cast<uint64_t>(half >> 3);
    const uint64_t rdim8 = static_cast<uint64_t>(g.rotary_dim >> 3);
    const uint64_t d3_8 = d3 >> 3;
    const uint64_t work_per_row = INTERLEAVED ? d3_8 : (half8 + (d3_8 - rdim8));
    const uint64_t rows = d0 * d1 * d2;
    const uint64_t total = rows * work_per_row;
    const int64_t eff_off = USE_DYN ? resolve_pos_offset(g.pos_offset_base, pos_offset_opt, off_is_i64, ctrl_opt) : 0;

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t row = idx / work_per_row;
        uint64_t col = idx - row * work_per_row;
        uint64_t i2 = row % d2;
        uint64_t tmp = row / d2;
        uint64_t i1 = tmp % d1;
        uint64_t i0 = tmp / d1;
        int t = static_cast<int>((g.seq_axis == 2) ? i2 : i1);

        int64_t in_base = g.in_offset + static_cast<int64_t>(i0) * g.in_strides[0]
                        + static_cast<int64_t>(i1) * g.in_strides[1]
                        + static_cast<int64_t>(i2) * g.in_strides[2];
        int64_t out_base = g.out_offset + static_cast<int64_t>(i0) * g.out_strides[0]
                         + static_cast<int64_t>(i1) * g.out_strides[1]
                         + static_cast<int64_t>(i2) * g.out_strides[2];

        const uint4 *x_u4 = reinterpret_cast<const uint4 *>(inp + in_base);
        uint4 *y_u4 = reinterpret_cast<uint4 *>(out + out_base);

        int64_t local_t = resolve_local_pos(t, seq_len, g.max_segments, cu_ptr, cu_is_i64, ctrl_opt);
        if (local_t < 0) {
            if constexpr (!ACCUMULATE) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (INTERLEAVED) {
                    store_u4(y_u4 + col, z, stream_out);
                } else if (col < half8) {
                    store_u4(y_u4 + col, z, stream_out);
                    store_u4(y_u4 + col + half8, z, stream_out);
                } else {
                    uint64_t dst_c = rdim8 + (col - half8);
                    store_u4(y_u4 + dst_c, z, stream_out);
                }
            }
            continue;
        }

        if constexpr (INTERLEAVED) {
            if (col < rdim8) {
                uint4 xv = x_u4[col];
                uint32_t words[4] = {xv.x, xv.y, xv.z, xv.w};
                uint32_t out_w[4];
                int j_base = static_cast<int>(col << 2);
                uint32_t prev_w[4];
                if constexpr (ACCUMULATE) {
                    uint4 pv = y_u4[col];
                    prev_w[0] = pv.x; prev_w[1] = pv.y; prev_w[2] = pv.z; prev_w[3] = pv.w;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xy = RopeElem<ElemT>::unpack2(words[k]);
                    float c, s;
                    eval_cs_pair(local_t, eff_off, j_base + k, half, g.mscale, USE_DYN,
                                 cos_tbl, sin_tbl, inv_freq_f64, c, s);
                    float r0 = INVERSE ? (xy.x * c + xy.y * s) : (xy.x * c - xy.y * s);
                    float r1 = INVERSE ? (-xy.x * s + xy.y * c) : (xy.x * s + xy.y * c);
                    if constexpr (ACCUMULATE) {
                        float2 pr = RopeElem<ElemT>::unpack2(prev_w[k]);
                        r0 += pr.x;
                        r1 += pr.y;
                    }
                    out_w[k] = RopeElem<ElemT>::pack2(r0, r1);
                }
                store_u4(y_u4 + col, make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]), stream_out);
            } else {
                uint4 xv = x_u4[col];
                if constexpr (ACCUMULATE) {
                    uint4 pv = y_u4[col];
                    float2 a0 = RopeElem<ElemT>::unpack2(xv.x), b0 = RopeElem<ElemT>::unpack2(pv.x);
                    float2 a1 = RopeElem<ElemT>::unpack2(xv.y), b1 = RopeElem<ElemT>::unpack2(pv.y);
                    float2 a2 = RopeElem<ElemT>::unpack2(xv.z), b2 = RopeElem<ElemT>::unpack2(pv.z);
                    float2 a3 = RopeElem<ElemT>::unpack2(xv.w), b3 = RopeElem<ElemT>::unpack2(pv.w);
                    xv = make_uint4(
                        RopeElem<ElemT>::pack2(a0.x + b0.x, a0.y + b0.y),
                        RopeElem<ElemT>::pack2(a1.x + b1.x, a1.y + b1.y),
                        RopeElem<ElemT>::pack2(a2.x + b2.x, a2.y + b2.y),
                        RopeElem<ElemT>::pack2(a3.x + b3.x, a3.y + b3.y));
                }
                store_u4(y_u4 + col, xv, stream_out);
            }
        } else {
            if (col < half8) {
                uint4 x0v = x_u4[col];
                uint4 x1v = x_u4[col + half8];
                uint32_t w0[4] = {x0v.x, x0v.y, x0v.z, x0v.w};
                uint32_t w1[4] = {x1v.x, x1v.y, x1v.z, x1v.w};
                uint32_t o0[4], o1[4];
                uint32_t p0[4], p1[4];
                if constexpr (ACCUMULATE) {
                    uint4 pv0 = y_u4[col];
                    uint4 pv1 = y_u4[col + half8];
                    p0[0] = pv0.x; p0[1] = pv0.y; p0[2] = pv0.z; p0[3] = pv0.w;
                    p1[0] = pv1.x; p1[1] = pv1.y; p1[2] = pv1.z; p1[3] = pv1.w;
                }
                int j_base = static_cast<int>(col << 3);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 a = RopeElem<ElemT>::unpack2(w0[k]);
                    float2 b = RopeElem<ElemT>::unpack2(w1[k]);
                    float c0, s0, c1, s1;
                    eval_cs_pair(local_t, eff_off, j_base + 2 * k, half, g.mscale, USE_DYN,
                                 cos_tbl, sin_tbl, inv_freq_f64, c0, s0);
                    eval_cs_pair(local_t, eff_off, j_base + 2 * k + 1, half, g.mscale, USE_DYN,
                                 cos_tbl, sin_tbl, inv_freq_f64, c1, s1);
                    float r0x = INVERSE ? (a.x * c0 + b.x * s0) : (a.x * c0 - b.x * s0);
                    float r0y = INVERSE ? (a.y * c1 + b.y * s1) : (a.y * c1 - b.y * s1);
                    float r1x = INVERSE ? (-a.x * s0 + b.x * c0) : (a.x * s0 + b.x * c0);
                    float r1y = INVERSE ? (-a.y * s1 + b.y * c1) : (a.y * s1 + b.y * c1);
                    if constexpr (ACCUMULATE) {
                        float2 pr0 = RopeElem<ElemT>::unpack2(p0[k]);
                        float2 pr1 = RopeElem<ElemT>::unpack2(p1[k]);
                        r0x += pr0.x; r0y += pr0.y;
                        r1x += pr1.x; r1y += pr1.y;
                    }
                    o0[k] = RopeElem<ElemT>::pack2(r0x, r0y);
                    o1[k] = RopeElem<ElemT>::pack2(r1x, r1y);
                }
                store_u4(y_u4 + col, make_uint4(o0[0], o0[1], o0[2], o0[3]), stream_out);
                store_u4(y_u4 + col + half8, make_uint4(o1[0], o1[1], o1[2], o1[3]), stream_out);
            } else {
                uint64_t dst_c = rdim8 + (col - half8);
                uint4 xv = x_u4[dst_c];
                if constexpr (ACCUMULATE) {
                    uint4 pv = y_u4[dst_c];
                    float2 a0 = RopeElem<ElemT>::unpack2(xv.x), b0 = RopeElem<ElemT>::unpack2(pv.x);
                    float2 a1 = RopeElem<ElemT>::unpack2(xv.y), b1 = RopeElem<ElemT>::unpack2(pv.y);
                    float2 a2 = RopeElem<ElemT>::unpack2(xv.z), b2 = RopeElem<ElemT>::unpack2(pv.z);
                    float2 a3 = RopeElem<ElemT>::unpack2(xv.w), b3 = RopeElem<ElemT>::unpack2(pv.w);
                    xv = make_uint4(
                        RopeElem<ElemT>::pack2(a0.x + b0.x, a0.y + b0.y),
                        RopeElem<ElemT>::pack2(a1.x + b1.x, a1.y + b1.y),
                        RopeElem<ElemT>::pack2(a2.x + b2.x, a2.y + b2.y),
                        RopeElem<ElemT>::pack2(a3.x + b3.x, a3.y + b3.y));
                }
                store_u4(y_u4 + dst_c, xv, stream_out);
            }
        }
    }
}

// ============================================================================
// Fast 128-bit Vectorized Kernel for FP32 (4 floats per float4)
// ============================================================================
template<bool INTERLEAVED, bool INVERSE, bool ACCUMULATE, bool USE_DYN>
__global__ void rope_vec_f32_kernel(
    NativeTypedRopeDims g,
    const float *__restrict__ cos_tbl,
    const float *__restrict__ sin_tbl,
    const double *__restrict__ inv_freq_f64,
    const float *__restrict__ inp,
    const void *__restrict__ cu_ptr,
    int cu_is_i64,
    const void *__restrict__ pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *__restrict__ ctrl_opt,
    float *__restrict__ out,
    bool stream_out)
{
    const uint64_t d0 = g.dims[0], d1 = g.dims[1], d2 = g.dims[2], d3 = g.dims[3];
    const int seq_len = static_cast<int>((g.seq_axis == 2) ? d2 : d1);
    const int half = g.rotary_dim >> 1;
    const uint64_t half4 = static_cast<uint64_t>(half >> 2);
    const uint64_t rdim4 = static_cast<uint64_t>(g.rotary_dim >> 2);
    const uint64_t d3_4 = d3 >> 2;
    const uint64_t work_per_row = INTERLEAVED ? d3_4 : (half4 + (d3_4 - rdim4));
    const uint64_t rows = d0 * d1 * d2;
    const uint64_t total = rows * work_per_row;
    const int64_t eff_off = USE_DYN ? resolve_pos_offset(g.pos_offset_base, pos_offset_opt, off_is_i64, ctrl_opt) : 0;

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t row = idx / work_per_row;
        uint64_t col = idx - row * work_per_row;
        uint64_t i2 = row % d2;
        uint64_t tmp = row / d2;
        uint64_t i1 = tmp % d1;
        uint64_t i0 = tmp / d1;
        int t = static_cast<int>((g.seq_axis == 2) ? i2 : i1);

        int64_t in_base = g.in_offset + static_cast<int64_t>(i0) * g.in_strides[0]
                        + static_cast<int64_t>(i1) * g.in_strides[1]
                        + static_cast<int64_t>(i2) * g.in_strides[2];
        int64_t out_base = g.out_offset + static_cast<int64_t>(i0) * g.out_strides[0]
                         + static_cast<int64_t>(i1) * g.out_strides[1]
                         + static_cast<int64_t>(i2) * g.out_strides[2];

        const float4 *x_f4 = reinterpret_cast<const float4 *>(inp + in_base);
        float4 *y_f4 = reinterpret_cast<float4 *>(out + out_base);

        int64_t local_t = resolve_local_pos(t, seq_len, g.max_segments, cu_ptr, cu_is_i64, ctrl_opt);
        if (local_t < 0) {
            if constexpr (!ACCUMULATE) {
                float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (INTERLEAVED) {
                    store_f4(y_f4 + col, z, stream_out);
                } else if (col < half4) {
                    store_f4(y_f4 + col, z, stream_out);
                    store_f4(y_f4 + col + half4, z, stream_out);
                } else {
                    store_f4(y_f4 + rdim4 + (col - half4), z, stream_out);
                }
            }
            continue;
        }

        if constexpr (INTERLEAVED) {
            if (col < rdim4) {
                float4 xv = x_f4[col];
                int j = static_cast<int>(col << 1);
                float c0, s0, c1, s1;
                eval_cs_pair(local_t, eff_off, j, half, g.mscale, USE_DYN, cos_tbl, sin_tbl, inv_freq_f64, c0, s0);
                eval_cs_pair(local_t, eff_off, j + 1, half, g.mscale, USE_DYN, cos_tbl, sin_tbl, inv_freq_f64, c1, s1);
                float4 rv = make_float4(
                    INVERSE ? (xv.x * c0 + xv.y * s0) : (xv.x * c0 - xv.y * s0),
                    INVERSE ? (-xv.x * s0 + xv.y * c0) : (xv.x * s0 + xv.y * c0),
                    INVERSE ? (xv.z * c1 + xv.w * s1) : (xv.z * c1 - xv.w * s1),
                    INVERSE ? (-xv.z * s1 + xv.w * c1) : (xv.z * s1 + xv.w * c1));
                if constexpr (ACCUMULATE) {
                    float4 pv = y_f4[col];
                    rv.x += pv.x; rv.y += pv.y; rv.z += pv.z; rv.w += pv.w;
                }
                store_f4(y_f4 + col, rv, stream_out);
            } else {
                float4 xv = x_f4[col];
                if constexpr (ACCUMULATE) {
                    float4 pv = y_f4[col];
                    xv.x += pv.x; xv.y += pv.y; xv.z += pv.z; xv.w += pv.w;
                }
                store_f4(y_f4 + col, xv, stream_out);
            }
        } else {
            if (col < half4) {
                float4 x0 = x_f4[col];
                float4 x1 = x_f4[col + half4];
                int j = static_cast<int>(col << 2);
                float c0, s0, c1, s1, c2, s2, c3, s3;
                if constexpr (!USE_DYN) {
                    size_t cs_off = static_cast<size_t>(local_t) * static_cast<size_t>(half) + static_cast<size_t>(j);
                    float4 cv = *reinterpret_cast<const float4 *>(cos_tbl + cs_off);
                    float4 sv = *reinterpret_cast<const float4 *>(sin_tbl + cs_off);
                    c0 = cv.x; c1 = cv.y; c2 = cv.z; c3 = cv.w;
                    s0 = sv.x; s1 = sv.y; s2 = sv.z; s3 = sv.w;
                } else {
                    eval_cs_pair(local_t, eff_off, j + 0, half, g.mscale, true, cos_tbl, sin_tbl, inv_freq_f64, c0, s0);
                    eval_cs_pair(local_t, eff_off, j + 1, half, g.mscale, true, cos_tbl, sin_tbl, inv_freq_f64, c1, s1);
                    eval_cs_pair(local_t, eff_off, j + 2, half, g.mscale, true, cos_tbl, sin_tbl, inv_freq_f64, c2, s2);
                    eval_cs_pair(local_t, eff_off, j + 3, half, g.mscale, true, cos_tbl, sin_tbl, inv_freq_f64, c3, s3);
                }
                float4 r0 = make_float4(
                    INVERSE ? (x0.x * c0 + x1.x * s0) : (x0.x * c0 - x1.x * s0),
                    INVERSE ? (x0.y * c1 + x1.y * s1) : (x0.y * c1 - x1.y * s1),
                    INVERSE ? (x0.z * c2 + x1.z * s2) : (x0.z * c2 - x1.z * s2),
                    INVERSE ? (x0.w * c3 + x1.w * s3) : (x0.w * c3 - x1.w * s3));
                float4 r1 = make_float4(
                    INVERSE ? (-x0.x * s0 + x1.x * c0) : (x0.x * s0 + x1.x * c0),
                    INVERSE ? (-x0.y * s1 + x1.y * c1) : (x0.y * s1 + x1.y * c1),
                    INVERSE ? (-x0.z * s2 + x1.z * c2) : (x0.z * s2 + x1.z * c2),
                    INVERSE ? (-x0.w * s3 + x1.w * c3) : (x0.w * s3 + x1.w * c3));
                if constexpr (ACCUMULATE) {
                    float4 p0 = y_f4[col];
                    float4 p1 = y_f4[col + half4];
                    r0.x += p0.x; r0.y += p0.y; r0.z += p0.z; r0.w += p0.w;
                    r1.x += p1.x; r1.y += p1.y; r1.z += p1.z; r1.w += p1.w;
                }
                store_f4(y_f4 + col, r0, stream_out);
                store_f4(y_f4 + col + half4, r1, stream_out);
            } else {
                uint64_t dst_c = rdim4 + (col - half4);
                float4 xv = x_f4[dst_c];
                if constexpr (ACCUMULATE) {
                    float4 pv = y_f4[dst_c];
                    xv.x += pv.x; xv.y += pv.y; xv.z += pv.z; xv.w += pv.w;
                }
                store_f4(y_f4 + dst_c, xv, stream_out);
            }
        }
    }
}

// ============================================================================
// General Signed-Stride / Arbitrary-rotary_dim Fallback Kernel
// ============================================================================
template<typename ElemT>
__global__ void rope_general_kernel(
    NativeTypedRopeDims g,
    const float *__restrict__ cos_tbl,
    const float *__restrict__ sin_tbl,
    const double *__restrict__ inv_freq_f64,
    const ElemT *__restrict__ inp,
    const void *__restrict__ cu_ptr,
    int cu_is_i64,
    const void *__restrict__ pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *__restrict__ ctrl_opt,
    ElemT *__restrict__ out,
    int inverse,
    int accumulate)
{
    const uint64_t d0 = g.dims[0], d1 = g.dims[1], d2 = g.dims[2], d3 = g.dims[3];
    const int seq_len = static_cast<int>((g.seq_axis == 2) ? d2 : d1);
    const int half = g.rotary_dim >> 1;
    const uint64_t pass = d3 - static_cast<uint64_t>(g.rotary_dim);
    const uint64_t work_per_row = static_cast<uint64_t>(half) + pass;
    const uint64_t rows = d0 * d1 * d2;
    const uint64_t total = rows * work_per_row;
    const bool use_dyn = (pos_offset_opt != nullptr) || (ctrl_opt != nullptr);
    const int64_t eff_off = use_dyn ? resolve_pos_offset(g.pos_offset_base, pos_offset_opt, off_is_i64, ctrl_opt) : 0;

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        uint64_t row = idx / work_per_row;
        uint64_t col = idx - row * work_per_row;
        uint64_t i2 = row % d2;
        uint64_t tmp = row / d2;
        uint64_t i1 = tmp % d1;
        uint64_t i0 = tmp / d1;
        int t = static_cast<int>((g.seq_axis == 2) ? i2 : i1);

        int64_t in_base = g.in_offset + static_cast<int64_t>(i0) * g.in_strides[0]
                        + static_cast<int64_t>(i1) * g.in_strides[1]
                        + static_cast<int64_t>(i2) * g.in_strides[2];
        int64_t out_base = g.out_offset + static_cast<int64_t>(i0) * g.out_strides[0]
                         + static_cast<int64_t>(i1) * g.out_strides[1]
                         + static_cast<int64_t>(i2) * g.out_strides[2];

        int64_t local_t = resolve_local_pos(t, seq_len, g.max_segments, cu_ptr, cu_is_i64, ctrl_opt);
        if (col < static_cast<uint64_t>(half)) {
            int j = static_cast<int>(col);
            int64_t j0 = (g.layout == 1) ? static_cast<int64_t>(2 * j) : static_cast<int64_t>(j);
            int64_t j1 = (g.layout == 1) ? static_cast<int64_t>(2 * j + 1) : static_cast<int64_t>(j + half);
            int64_t ox0 = out_base + j0 * g.out_strides[3];
            int64_t ox1 = out_base + j1 * g.out_strides[3];
            if (local_t < 0) {
                if (!accumulate) {
                    out[ox0] = RopeElem<ElemT>::zero();
                    out[ox1] = RopeElem<ElemT>::zero();
                }
                continue;
            }
            float a = RopeElem<ElemT>::load(inp + in_base + j0 * g.in_strides[3]);
            float b = RopeElem<ElemT>::load(inp + in_base + j1 * g.in_strides[3]);
            float c, s;
            eval_cs_pair(local_t, eff_off, j, half, g.mscale, use_dyn, cos_tbl, sin_tbl, inv_freq_f64, c, s);
            float r0 = inverse ? (a * c + b * s) : (a * c - b * s);
            float r1 = inverse ? (-a * s + b * c) : (a * s + b * c);
            if (accumulate) {
                r0 += RopeElem<ElemT>::load(out + ox0);
                r1 += RopeElem<ElemT>::load(out + ox1);
            }
            RopeElem<ElemT>::store(out + ox0, r0);
            RopeElem<ElemT>::store(out + ox1, r1);
        } else {
            int64_t d = static_cast<int64_t>(g.rotary_dim) + static_cast<int64_t>(col - static_cast<uint64_t>(half));
            int64_t ox = out_base + d * g.out_strides[3];
            if (local_t < 0) {
                if (!accumulate) out[ox] = RopeElem<ElemT>::zero();
                continue;
            }
            float v = RopeElem<ElemT>::load(inp + in_base + d * g.in_strides[3]);
            if (accumulate) v += RopeElem<ElemT>::load(out + ox);
            RopeElem<ElemT>::store(out + ox, v);
        }
    }
}

struct TypedRopePlanDev {
    Context *ctx;
    NativeTypedRopeDims dims;
    float *cos_dev;
    float *sin_dev;
    double *inv_freq_dev;
    size_t workspace;
};

template<typename ElemT>
int dispatch_vec_half(
    const TypedRopePlanDev *p,
    const ElemT *inp,
    const void *cu_opt,
    int cu_is_i64,
    const void *off_opt,
    int off_is_i64,
    const FaStepControlBlock *ctrl_opt,
    ElemT *out,
    int inverse,
    int accumulate,
    bool use_dyn,
    bool stream_out)
{
    const auto &g = p->dims;
    const uint64_t rows = g.dims[0] * g.dims[1] * g.dims[2];
    const uint64_t d3_8 = g.dims[3] >> 3;
    const uint64_t half8 = static_cast<uint64_t>(g.rotary_dim >> 4);
    const uint64_t rdim8 = static_cast<uint64_t>(g.rotary_dim >> 3);
    const uint64_t wpr = (g.layout == 1) ? d3_8 : (half8 + (d3_8 - rdim8));
    const unsigned grid = static_cast<unsigned>(umin64((rows * wpr + 255ULL) / 256ULL, 65535ULL));

    int key = ((g.layout == 1) ? 8 : 0) | (inverse ? 4 : 0) | (accumulate ? 2 : 0) | (use_dyn ? 1 : 0);
    #define LAUNCH_H(INT, INV, ACC, DYN) \
        rope_vec_half_kernel<ElemT, INT, INV, ACC, DYN><<<grid, 256, 0, p->ctx->stream>>>( \
            g, p->cos_dev, p->sin_dev, p->inv_freq_dev, inp, cu_opt, cu_is_i64, \
            off_opt, off_is_i64, ctrl_opt, out, stream_out)
    switch (key) {
        case 0:  LAUNCH_H(false, false, false, false); break;
        case 1:  LAUNCH_H(false, false, false, true);  break;
        case 2:  LAUNCH_H(false, false, true,  false); break;
        case 3:  LAUNCH_H(false, false, true,  true);  break;
        case 4:  LAUNCH_H(false, true,  false, false); break;
        case 5:  LAUNCH_H(false, true,  false, true);  break;
        case 6:  LAUNCH_H(false, true,  true,  false); break;
        case 7:  LAUNCH_H(false, true,  true,  true);  break;
        case 8:  LAUNCH_H(true,  false, false, false); break;
        case 9:  LAUNCH_H(true,  false, false, true);  break;
        case 10: LAUNCH_H(true,  false, true,  false); break;
        case 11: LAUNCH_H(true,  false, true,  true);  break;
        case 12: LAUNCH_H(true,  true,  false, false); break;
        case 13: LAUNCH_H(true,  true,  false, true);  break;
        case 14: LAUNCH_H(true,  true,  true,  false); break;
        default: LAUNCH_H(true,  true,  true,  true);  break;
    }
    #undef LAUNCH_H
    return rt(cudaGetLastError());
}

int dispatch_vec_f32(
    const TypedRopePlanDev *p,
    const float *inp,
    const void *cu_opt,
    int cu_is_i64,
    const void *off_opt,
    int off_is_i64,
    const FaStepControlBlock *ctrl_opt,
    float *out,
    int inverse,
    int accumulate,
    bool use_dyn,
    bool stream_out)
{
    const auto &g = p->dims;
    const uint64_t rows = g.dims[0] * g.dims[1] * g.dims[2];
    const uint64_t d3_4 = g.dims[3] >> 2;
    const uint64_t half4 = static_cast<uint64_t>(g.rotary_dim >> 3);
    const uint64_t rdim4 = static_cast<uint64_t>(g.rotary_dim >> 2);
    const uint64_t wpr = (g.layout == 1) ? d3_4 : (half4 + (d3_4 - rdim4));
    const unsigned grid = static_cast<unsigned>(umin64((rows * wpr + 255ULL) / 256ULL, 65535ULL));

    int key = ((g.layout == 1) ? 8 : 0) | (inverse ? 4 : 0) | (accumulate ? 2 : 0) | (use_dyn ? 1 : 0);
    #define LAUNCH_F(INT, INV, ACC, DYN) \
        rope_vec_f32_kernel<INT, INV, ACC, DYN><<<grid, 256, 0, p->ctx->stream>>>( \
            g, p->cos_dev, p->sin_dev, p->inv_freq_dev, inp, cu_opt, cu_is_i64, \
            off_opt, off_is_i64, ctrl_opt, out, stream_out)
    switch (key) {
        case 0:  LAUNCH_F(false, false, false, false); break;
        case 1:  LAUNCH_F(false, false, false, true);  break;
        case 2:  LAUNCH_F(false, false, true,  false); break;
        case 3:  LAUNCH_F(false, false, true,  true);  break;
        case 4:  LAUNCH_F(false, true,  false, false); break;
        case 5:  LAUNCH_F(false, true,  false, true);  break;
        case 6:  LAUNCH_F(false, true,  true,  false); break;
        case 7:  LAUNCH_F(false, true,  true,  true);  break;
        case 8:  LAUNCH_F(true,  false, false, false); break;
        case 9:  LAUNCH_F(true,  false, false, true);  break;
        case 10: LAUNCH_F(true,  false, true,  false); break;
        case 11: LAUNCH_F(true,  false, true,  true);  break;
        case 12: LAUNCH_F(true,  true,  false, false); break;
        case 13: LAUNCH_F(true,  true,  false, true);  break;
        case 14: LAUNCH_F(true,  true,  true,  false); break;
        default: LAUNCH_F(true,  true,  true,  true);  break;
    }
    #undef LAUNCH_F
    return rt(cudaGetLastError());
}

} // namespace

extern "C" int fa_cuda_typed_rope_create(
    Context *ctx,
    NativeTypedRopeDims dims,
    const float *cos_host,
    const float *sin_host,
    const double *inv_freq_host,
    size_t *workspace,
    size_t *shared,
    void **out)
{
    if (!ctx || !workspace || !shared || !out || dims.dtype < 0 || dims.dtype > 2 ||
        dims.layout < 0 || dims.layout > 1) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    uint64_t seq_len = (dims.seq_axis == 2) ? dims.dims[2] : dims.dims[1];
    uint64_t half = static_cast<uint64_t>(dims.rotary_dim >> 1);
    size_t tbl_bytes = static_cast<size_t>(seq_len * half) * sizeof(float);
    size_t freq_bytes = static_cast<size_t>(half) * sizeof(double);

    auto *plan = static_cast<TypedRopePlanDev *>(std::calloc(1, sizeof(TypedRopePlanDev)));
    if (!plan) return 1002;
    plan->ctx = ctx;
    plan->dims = dims;
    plan->workspace = tbl_bytes * 2 + freq_bytes;

    if (tbl_bytes > 0) {
        code = rt(cudaMalloc(&plan->cos_dev, tbl_bytes));
        if (!code) code = rt(cudaMalloc(&plan->sin_dev, tbl_bytes));
        if (!code) code = rt(cudaMemcpyAsync(plan->cos_dev, cos_host, tbl_bytes, cudaMemcpyHostToDevice, ctx->stream));
        if (!code) code = rt(cudaMemcpyAsync(plan->sin_dev, sin_host, tbl_bytes, cudaMemcpyHostToDevice, ctx->stream));
    }
    if (!code && freq_bytes > 0) {
        code = rt(cudaMalloc(&plan->inv_freq_dev, freq_bytes));
        if (!code) code = rt(cudaMemcpyAsync(plan->inv_freq_dev, inv_freq_host, freq_bytes, cudaMemcpyHostToDevice, ctx->stream));
    }
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    if (code) {
        if (plan->cos_dev) cudaFree(plan->cos_dev);
        if (plan->sin_dev) cudaFree(plan->sin_dev);
        if (plan->inv_freq_dev) cudaFree(plan->inv_freq_dev);
        std::free(plan);
        return code;
    }
    *workspace = plan->workspace;
    *shared = 0;
    *out = plan;
    return 0;
}

extern "C" int fa_cuda_typed_rope_run(
    void *plan_ptr,
    const void *input,
    const void *cu_seqlens_opt,
    int cu_is_i64,
    const void *pos_offset_opt,
    int off_is_i64,
    const FaStepControlBlock *ctrl_opt,
    void *output,
    int inverse,
    int accumulate)
{
    if (!plan_ptr) return rt(cudaErrorInvalidValue);
    auto *p = static_cast<TypedRopePlanDev *>(plan_ptr);
    const auto &g = p->dims;
    uint64_t rows = g.dims[0] * g.dims[1] * g.dims[2];
    if (rows == 0 || g.dims[3] == 0) return 0;
    if (!input || !output) return rt(cudaErrorInvalidValue);
    int code = activate(p->ctx);
    if (code) return code;

    const bool use_dyn = (pos_offset_opt != nullptr) || (ctrl_opt != nullptr);
    const size_t elem_bytes = (g.dtype == 0) ? 4 : 2;
    const size_t total_bytes = static_cast<size_t>(rows * g.dims[3]) * elem_bytes;
    const bool stream_out = !accumulate && p->ctx->l2_bytes > 0 && total_bytes >= (p->ctx->l2_bytes >> 1);
    const bool ptr16 = ((reinterpret_cast<uintptr_t>(input) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(output) & 15ULL) == 0ULL);

    if (g.dtype == 0) {
        const bool vec_ok = g.inner_contig && ptr16 &&
                            ((g.rotary_dim & 7) == 0) && ((g.dims[3] & 3ULL) == 0ULL) &&
                            ((g.in_offset & 3LL) == 0LL) && ((g.out_offset & 3LL) == 0LL) &&
                            ((g.in_strides[0] & 3LL) == 0LL) && ((g.in_strides[1] & 3LL) == 0LL) && ((g.in_strides[2] & 3LL) == 0LL) &&
                            ((g.out_strides[0] & 3LL) == 0LL) && ((g.out_strides[1] & 3LL) == 0LL) && ((g.out_strides[2] & 3LL) == 0LL);
        if (vec_ok) {
            return dispatch_vec_f32(
                p, static_cast<const float *>(input), cu_seqlens_opt, cu_is_i64,
                pos_offset_opt, off_is_i64, ctrl_opt, static_cast<float *>(output),
                inverse, accumulate, use_dyn, stream_out);
        }
        uint64_t wpr = static_cast<uint64_t>(g.rotary_dim >> 1) + (g.dims[3] - static_cast<uint64_t>(g.rotary_dim));
        unsigned grid = static_cast<unsigned>(umin64((rows * wpr + 255ULL) / 256ULL, 65535ULL));
        rope_general_kernel<float><<<grid, 256, 0, p->ctx->stream>>>(
            g, p->cos_dev, p->sin_dev, p->inv_freq_dev, static_cast<const float *>(input),
            cu_seqlens_opt, cu_is_i64, pos_offset_opt, off_is_i64, ctrl_opt,
            static_cast<float *>(output), inverse, accumulate);
        return rt(cudaGetLastError());
    }

    const bool vec_ok = g.inner_contig && ptr16 &&
                        ((g.rotary_dim & 15) == 0) && ((g.dims[3] & 7ULL) == 0ULL) &&
                        ((g.in_offset & 7LL) == 0LL) && ((g.out_offset & 7LL) == 0LL) &&
                        ((g.in_strides[0] & 7LL) == 0LL) && ((g.in_strides[1] & 7LL) == 0LL) && ((g.in_strides[2] & 7LL) == 0LL) &&
                        ((g.out_strides[0] & 7LL) == 0LL) && ((g.out_strides[1] & 7LL) == 0LL) && ((g.out_strides[2] & 7LL) == 0LL);
    if (g.dtype == 1) {
        if (vec_ok) {
            return dispatch_vec_half<__nv_bfloat16>(
                p, static_cast<const __nv_bfloat16 *>(input), cu_seqlens_opt, cu_is_i64,
                pos_offset_opt, off_is_i64, ctrl_opt, static_cast<__nv_bfloat16 *>(output),
                inverse, accumulate, use_dyn, stream_out);
        }
        uint64_t wpr = static_cast<uint64_t>(g.rotary_dim >> 1) + (g.dims[3] - static_cast<uint64_t>(g.rotary_dim));
        unsigned grid = static_cast<unsigned>(umin64((rows * wpr + 255ULL) / 256ULL, 65535ULL));
        rope_general_kernel<__nv_bfloat16><<<grid, 256, 0, p->ctx->stream>>>(
            g, p->cos_dev, p->sin_dev, p->inv_freq_dev, static_cast<const __nv_bfloat16 *>(input),
            cu_seqlens_opt, cu_is_i64, pos_offset_opt, off_is_i64, ctrl_opt,
            static_cast<__nv_bfloat16 *>(output), inverse, accumulate);
        return rt(cudaGetLastError());
    }
    if (vec_ok) {
        return dispatch_vec_half<__half>(
            p, static_cast<const __half *>(input), cu_seqlens_opt, cu_is_i64,
            pos_offset_opt, off_is_i64, ctrl_opt, static_cast<__half *>(output),
            inverse, accumulate, use_dyn, stream_out);
    }
    uint64_t wpr = static_cast<uint64_t>(g.rotary_dim >> 1) + (g.dims[3] - static_cast<uint64_t>(g.rotary_dim));
    unsigned grid = static_cast<unsigned>(umin64((rows * wpr + 255ULL) / 256ULL, 65535ULL));
    rope_general_kernel<__half><<<grid, 256, 0, p->ctx->stream>>>(
        g, p->cos_dev, p->sin_dev, p->inv_freq_dev, static_cast<const __half *>(input),
        cu_seqlens_opt, cu_is_i64, pos_offset_opt, off_is_i64, ctrl_opt,
        static_cast<__half *>(output), inverse, accumulate);
    return rt(cudaGetLastError());
}

extern "C" void fa_cuda_typed_rope_destroy(void *plan_ptr) {
    if (!plan_ptr) return;
    auto *p = static_cast<TypedRopePlanDev *>(plan_ptr);
    cudaSetDevice(p->ctx->device);
    cudaStreamSynchronize(p->ctx->stream);
    if (p->cos_dev) cudaFree(p->cos_dev);
    if (p->sin_dev) cudaFree(p->sin_dev);
    if (p->inv_freq_dev) cudaFree(p->inv_freq_dev);
    std::free(p);
}
