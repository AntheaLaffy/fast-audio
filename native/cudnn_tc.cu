#include "cuda_backend.h"
#include "cudnn_plan.h"
#include "cudnn_tc.h"
#include <cudnn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <tuple>
#include <vector>

static_assert(CUDNN_NUMERICAL_NOTE_TYPE_COUNT <= 64, "Numerical note mask is too small");

namespace {

struct Failure { int status; };
void cd(cudnnStatus_t status) { if (status != CUDNN_STATUS_SUCCESS) throw Failure{4000 + (int)status}; }
void cu(int status) { if (status) throw Failure{status}; }

void destroy_shared_cudnn(void *ptr) {
    if (ptr) cudnnDestroy(reinterpret_cast<cudnnHandle_t>(ptr));
}

cudnnHandle_t get_or_create_cudnn(Context *ctx) {
    if (!ctx->cudnn_handle) {
        cudnnHandle_t h = nullptr;
        cd(cudnnCreate(&h));
        cudnnStatus_t st = cudnnSetStream(h, ctx->stream);
        if (st != CUDNN_STATUS_SUCCESS) {
            cudnnDestroy(h);
            cd(st);
        }
        ctx->cudnn_handle = h;
        ctx->cudnn_destroy_fn = destroy_shared_cudnn;
    }
    return reinterpret_cast<cudnnHandle_t>(ctx->cudnn_handle);
}

struct Descriptor {
    cudnnBackendDescriptor_t ptr = nullptr;
    explicit Descriptor(cudnnBackendDescriptorType_t type) { cd(cudnnBackendCreateDescriptor(type, &ptr)); }
    Descriptor() = default;
    Descriptor(const Descriptor &) = delete;
    Descriptor &operator=(const Descriptor &) = delete;
    Descriptor(Descriptor &&other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
    Descriptor &operator=(Descriptor &&other) noexcept {
        if (ptr) cudnnBackendDestroyDescriptor(ptr);
        ptr = other.ptr; other.ptr = nullptr; return *this;
    }
    ~Descriptor() { if (ptr) cudnnBackendDestroyDescriptor(ptr); }
};

void set_attr(cudnnBackendDescriptor_t d, cudnnBackendAttributeName_t name,
              cudnnBackendAttributeType_t type, int64_t count, const void *values) {
    cd(cudnnBackendSetAttribute(d, name, type, count, values));
}
template<class T>
void set_one(cudnnBackendDescriptor_t d, cudnnBackendAttributeName_t name,
             cudnnBackendAttributeType_t type, const T &value) {
    set_attr(d, name, type, 1, &value);
}
void set_desc(cudnnBackendDescriptor_t d, cudnnBackendAttributeName_t name, cudnnBackendDescriptor_t value) {
    set_one(d, name, CUDNN_TYPE_BACKEND_DESCRIPTOR, value);
}
void finalize_desc(cudnnBackendDescriptor_t d) { cd(cudnnBackendFinalize(d)); }

cudnnDataType_t to_cudnn_dtype(int32_t dt) {
    switch (dt) {
        case FA_CONV_TC_DTYPE_BF16: return CUDNN_DATA_BFLOAT16;
        case FA_CONV_TC_DTYPE_F16:  return CUDNN_DATA_HALF;
        default:                    return CUDNN_DATA_FLOAT;
    }
}

size_t conv_dtype_bytes(int32_t dt) {
    return (dt == FA_CONV_TC_DTYPE_F32) ? 4 : 2;
}

__host__ __device__ __forceinline__ bool conv_ep_has_bias(int32_t ep) {
    return ep == FA_CONV_TC_EP_BIAS || ep == FA_CONV_TC_EP_RELU_BIAS ||
           ep == FA_CONV_TC_EP_SILU_BIAS || ep == FA_CONV_TC_EP_GELU_BIAS;
}

std::array<int64_t, 4> make_strides(std::array<int64_t, 4> dims, int32_t layout) {
    if (layout == FA_CONV_TC_LAYOUT_NHWC) {
        // Logical [N, C, H, W] laid out physically as [N, H, W, C].
        return {dims[2] * dims[3] * dims[1], 1, dims[3] * dims[1], dims[1]};
    }
    // Standard NCHW.
    return {dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1};
}

template <int DT>
__device__ __forceinline__ float load_elem(const void *base, uint64_t idx) {
    if constexpr (DT == FA_CONV_TC_DTYPE_F32) {
        return reinterpret_cast<const float *>(base)[idx];
    } else if constexpr (DT == FA_CONV_TC_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(base)[idx]);
    } else {
        return __half2float(reinterpret_cast<const __half *>(base)[idx]);
    }
}

template <int DT>
__device__ __forceinline__ void store_elem(void *base, uint64_t idx, float v) {
    if constexpr (DT == FA_CONV_TC_DTYPE_F32) {
        reinterpret_cast<float *>(base)[idx] = v;
    } else if constexpr (DT == FA_CONV_TC_DTYPE_BF16) {
        reinterpret_cast<__nv_bfloat16 *>(base)[idx] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<__half *>(base)[idx] = __float2half_rn(v);
    }
}

__device__ __forceinline__ float apply_conv_act(float x, int32_t ep) {
    switch (ep) {
        case FA_CONV_TC_EP_RELU:
        case FA_CONV_TC_EP_RELU_BIAS:
            return x > 0.0f ? x : 0.0f;
        case FA_CONV_TC_EP_SILU:
        case FA_CONV_TC_EP_SILU_BIAS:
            return x / (1.0f + expf(-x));
        case FA_CONV_TC_EP_GELU:
        case FA_CONV_TC_EP_GELU_BIAS: {
            constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
            float inner = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanhf(inner));
        }
        default:
            return x;
    }
}

template <int DT>
__global__ void conv_tc_post_epilogue_kernel(
    uint64_t total,
    uint64_t c_out,
    uint64_t hw,
    int32_t layout,
    int32_t epilogue,
    void *__restrict__ out,
    const void *__restrict__ bias)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = tid; i < total; i += stride) {
        const uint64_t ch = (layout == FA_CONV_TC_LAYOUT_NHWC) ? (i % c_out) : ((i / hw) % c_out);
        float v = load_elem<DT>(out, i);
        if (bias && conv_ep_has_bias(epilogue)) v += load_elem<DT>(bias, ch);
        v = apply_conv_act(v, epilogue);
        store_elem<DT>(out, i, v);
    }
}

template <int DT>
__global__ void conv_tc_add_inplace_kernel(uint64_t n, void *__restrict__ dst, const void *__restrict__ src) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        float v = load_elem<DT>(dst, i) + load_elem<DT>(src, i);
        store_elem<DT>(dst, i, v);
    }
}

__global__ void conv_tc_fill_u32_pattern_kernel(
    uint64_t n_words,
    uint32_t *__restrict__ dst,
    uint32_t w0,
    uint32_t w1)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = tid; i < n_words; i += stride) {
        dst[i] = (i & 1ULL) ? w1 : w0;
    }
}

void fill_tune_pattern(void *ptr, size_t bytes, int32_t dtype, cudaStream_t stream) {
    if (!ptr || bytes == 0) return;
    const uint64_t n_words = (static_cast<uint64_t>(bytes) + 3ULL) >> 2;
    // Tiny, normal, non-uniform non-zero values (~2^-9 .. 2^-7) safe against FP16 overflow even for beta=1.
    uint32_t w0 = 0x3c000000u; // +2^-7 in FP32
    uint32_t w1 = 0xbb800000u; // -2^-8 in FP32
    if (dtype == FA_CONV_TC_DTYPE_BF16) {
        w0 = (0xbb80u << 16) | 0x3c00u; // (+2^-7, -2^-8)
        w1 = (0x3b00u << 16) | 0x3bc0u; // (+3*2^-9, +2^-9)
    } else if (dtype == FA_CONV_TC_DTYPE_F16) {
        w0 = (0x9c00u << 16) | 0x2000u; // (+2^-7, -2^-8)
        w1 = (0x1800u << 16) | 0x1e00u; // (+3*2^-9, +2^-9)
    }
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((n_words + 255ULL) / 256ULL, 65535ULL));
    conv_tc_fill_u32_pattern_kernel<<<blocks, 256, 0, stream>>>(
        n_words, reinterpret_cast<uint32_t *>(ptr), w0, w1);
}

struct KnobPair {
    int64_t type;
    int64_t val;
    bool operator==(const KnobPair &o) const { return type == o.type && val == o.val; }
    bool operator<(const KnobPair &o) const {
        return type != o.type ? type < o.type : val < o.val;
    }
};

struct TuneResult {
    int heur_mode = -1;
    int64_t engine_id = -1;
    int64_t knob_count = 0;
    int64_t raw_knob_count = 0;
    KnobPair knobs[16]{};
    int cand_index = -1;
};

bool same_engine_knobs(
    int64_t e1, int64_t c1, int64_t r1, const KnobPair k1[16],
    int64_t e2, int64_t c2, int64_t r2, const KnobPair k2[16])
{
    if (e1 != e2 || c1 != c2 || r1 != r2) return false;
    for (int64_t i = 0; i < c1; ++i) {
        if (!(k1[i] == k2[i])) return false;
    }
    return true;
}

void extract_config_knobs(
    cudnnBackendDescriptor_t cfg,
    int64_t &out_count,
    int64_t &out_raw_count,
    KnobPair out_knobs[16])
{
    out_count = 0;
    out_raw_count = 0;
    int64_t raw_knobs = 0;
    cudnnStatus_t ks = cudnnBackendGetAttribute(
        cfg, CUDNN_ATTR_ENGINECFG_KNOB_CHOICES,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &raw_knobs, nullptr);
    if (ks != CUDNN_STATUS_SUCCESS || raw_knobs <= 0) return;

    out_raw_count = raw_knobs;
    const int64_t fetch = std::min<int64_t>(raw_knobs, 32);
    std::vector<Descriptor> knob_holders;
    std::vector<cudnnBackendDescriptor_t> knob_ptrs;
    knob_holders.reserve(static_cast<size_t>(fetch));
    knob_ptrs.reserve(static_cast<size_t>(fetch));
    for (int64_t k = 0; k < fetch; ++k) {
        knob_holders.emplace_back(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR);
        knob_ptrs.push_back(knob_holders.back().ptr);
    }
    int64_t got = 0;
    ks = cudnnBackendGetAttribute(
        cfg, CUDNN_ATTR_ENGINECFG_KNOB_CHOICES,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, fetch, &got, knob_ptrs.data());
    if (ks != CUDNN_STATUS_SUCCESS || got <= 0) return;
    got = std::min<int64_t>(got, fetch);

    std::array<KnobPair, 32> tmp{};
    int64_t collected = 0;
    for (int64_t k = 0; k < got; ++k) {
        cudnnBackendKnobType_t ktype{};
        int64_t kval = 0;
        int64_t cnt_t = 0, cnt_v = 0;
        cudnnStatus_t st_t = cudnnBackendGetAttribute(
            knob_ptrs[k], CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE,
            CUDNN_TYPE_KNOB_TYPE, 1, &cnt_t, &ktype);
        cudnnStatus_t st_v = cudnnBackendGetAttribute(
            knob_ptrs[k], CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE,
            CUDNN_TYPE_INT64, 1, &cnt_v, &kval);
        if (st_t == CUDNN_STATUS_SUCCESS && st_v == CUDNN_STATUS_SUCCESS &&
            cnt_t == 1 && cnt_v == 1) {
            tmp[static_cast<size_t>(collected++)] = KnobPair{static_cast<int64_t>(ktype), kval};
        }
    }
    std::sort(tmp.begin(), tmp.begin() + collected);
    out_count = std::min<int64_t>(collected, 16);
    for (int64_t k = 0; k < out_count; ++k) out_knobs[k] = tmp[static_cast<size_t>(k)];
}

bool check_engine_notes(
    cudnnBackendDescriptor_t engine,
    const CudnnTcConvSpec &s,
    uint64_t &mask_out)
{
    int64_t actual = 0;
    std::array<cudnnBackendNumericalNote_t, CUDNN_NUMERICAL_NOTE_TYPE_COUNT> notes;
    cd(cudnnBackendGetAttribute(
        engine, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
        CUDNN_TYPE_NUMERICAL_NOTE, notes.size(), &actual, notes.data()));
    if (actual < 0 || actual > static_cast<int64_t>(notes.size())) {
        throw Failure{4000 + (int)CUDNN_STATUS_INTERNAL_ERROR};
    }
    bool ok = true;
    uint64_t mask = 0;
    for (int64_t j = 0; j < actual; ++j) {
        if (notes[j] < 0 || notes[j] >= CUDNN_NUMERICAL_NOTE_TYPE_COUNT) {
            throw Failure{4000 + (int)CUDNN_STATUS_INTERNAL_ERROR};
        }
        mask |= uint64_t{1} << notes[j];
        // Strict FP32 rejects Tensor Core / down-convert; TF32/BF16/FP16 allow Tensor Core.
        if (s.dtype == FA_CONV_TC_DTYPE_F32 && !s.use_tf32) {
            if (notes[j] == CUDNN_NUMERICAL_NOTE_TENSOR_CORE ||
                notes[j] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS ||
                notes[j] == CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION) {
                ok = false;
            }
        }
        if (s.require_deterministic && notes[j] == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC) {
            ok = false;
        }
    }
    mask_out = mask;
    return ok;
}

struct TcGraph {
    std::vector<Descriptor> nodes;
    cudnnBackendDescriptor_t plan = nullptr;
    size_t workspace = 0;
    int64_t engine_id = -1;
    uint64_t numerical_notes = 0;
    bool fused = false;
    bool beta_one = false;

    ~TcGraph() { while (!nodes.empty()) nodes.pop_back(); }

    cudnnBackendDescriptor_t make(cudnnBackendDescriptorType_t type) {
        nodes.emplace_back(type);
        return nodes.back().ptr;
    }

    cudnnBackendDescriptor_t tensor(
        int64_t uid,
        std::array<int64_t, 4> dims,
        std::array<int64_t, 4> strides,
        cudnnDataType_t dt,
        bool virt = false)
    {
        auto t = make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        const int64_t alignment = 16;
        set_one(t, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, dt);
        set_attr(t, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims.data());
        set_attr(t, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides.data());
        set_one(t, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, uid);
        set_one(t, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, alignment);
        set_one(t, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, virt);
        finalize_desc(t);
        return t;
    }

    cudnnBackendDescriptor_t pointwise(
        cudnnPointwiseMode_t mode,
        cudnnBackendDescriptor_t x,
        cudnnBackendDescriptor_t y,
        cudnnBackendDescriptor_t b = nullptr)
    {
        auto d = make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
        const auto fp32 = CUDNN_DATA_FLOAT;
        set_one(d, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, mode);
        set_one(d, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, fp32);
        finalize_desc(d);
        auto op = make(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
        set_desc(op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, d);
        set_desc(op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, x);
        set_desc(op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, y);
        if (b) set_desc(op, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, b);
        finalize_desc(op);
        return op;
    }
};

std::unique_ptr<TcGraph> build_tc_graph(
    Context *ctx,
    cudnnHandle_t handle,
    const CudnnTcConvSpec &s,
    bool fuse_epilogue,
    bool beta_one)
{
    auto g = std::make_unique<TcGraph>();
    g->fused = fuse_epilogue && (s.epilogue != FA_CONV_TC_EP_NONE);
    g->beta_one = beta_one;

    const cudnnDataType_t io_dt = to_cudnn_dtype(s.dtype);
    const cudnnDataType_t comp_dt = CUDNN_DATA_FLOAT;

    const std::array<int64_t, 4> x_dims{s.n, s.c_in, s.h_in, s.w_in};
    const std::array<int64_t, 4> w_dims{s.c_out, s.c_in / s.groups, s.kh, s.kw};
    const std::array<int64_t, 4> y_dims{s.n, s.c_out, s.h_out, s.w_out};

    const auto x_strides = make_strides(x_dims, s.io_layout);
    const auto w_strides = make_strides(w_dims, s.weight_layout);
    const auto y_strides = make_strides(y_dims, s.io_layout);

    // Output dims/strides for the active op_kind.
    const bool has_ep = g->fused && (s.op_kind == FA_CONV_TC_OP_FWD || s.op_kind == FA_CONV_TC_OP_BWD_DATA);
    const auto out_dims = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? x_dims
                        : (s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? w_dims : y_dims;
    const auto out_strides = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? x_strides
                           : (s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? w_strides : y_strides;

    // Unambiguous UIDs:
    // Forward:    in1=X(1),   in2=W(2), out=Y(4),  bias(3)
    // BwdData:    in1=dY(1),  in2=W(2), out=dX(4), bias(3)
    // BwdFilter:  in1=X(1),   in2=dY(2), out=dW(4)
    cudnnBackendDescriptor_t in1 = nullptr, in2 = nullptr, final_out = nullptr, conv_out = nullptr;
    if (s.op_kind == FA_CONV_TC_OP_FWD) {
        in1 = g->tensor(1, x_dims, x_strides, io_dt);
        in2 = g->tensor(2, w_dims, w_strides, io_dt);
        final_out = g->tensor(4, y_dims, y_strides, io_dt);
        conv_out = has_ep ? g->tensor(10, y_dims, y_strides, comp_dt, true) : final_out;
    } else if (s.op_kind == FA_CONV_TC_OP_BWD_DATA) {
        in1 = g->tensor(1, y_dims, y_strides, io_dt);
        in2 = g->tensor(2, w_dims, w_strides, io_dt);
        final_out = g->tensor(4, x_dims, x_strides, io_dt);
        conv_out = has_ep ? g->tensor(10, x_dims, x_strides, comp_dt, true) : final_out;
    } else {
        in1 = g->tensor(1, x_dims, x_strides, io_dt);
        in2 = g->tensor(2, y_dims, y_strides, io_dt);
        final_out = g->tensor(4, w_dims, w_strides, io_dt);
        conv_out = final_out;
    }

    auto conv = g->make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    const auto mode = CUDNN_CROSS_CORRELATION;
    const int64_t spatial = 2;
    const std::array<int64_t, 2> strides{s.sh, s.sw};
    const std::array<int64_t, 2> dilations{s.dh, s.dw};
    const std::array<int64_t, 2> pads{s.ph, s.pw};
    set_one(conv, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, comp_dt);
    set_one(conv, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, mode);
    set_one(conv, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, spatial);
    set_attr(conv, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, 2, strides.data());
    set_attr(conv, CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, 2, dilations.data());
    set_attr(conv, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, 2, pads.data());
    set_attr(conv, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, 2, pads.data());
    finalize_desc(conv);

    const float alpha = 1.0f;
    const float beta = beta_one ? 1.0f : 0.0f;
    cudnnBackendDescriptor_t op = nullptr;
    if (s.op_kind == FA_CONV_TC_OP_FWD) {
        op = g->make(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, conv);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, in1);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, in2);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, conv_out);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, alpha);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, beta);
    } else if (s.op_kind == FA_CONV_TC_OP_BWD_DATA) {
        op = g->make(CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC, conv);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY, in1);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W, in2);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX, conv_out);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, CUDNN_TYPE_FLOAT, alpha);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA, CUDNN_TYPE_FLOAT, beta);
    } else {
        op = g->make(CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC, conv);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X, in1);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY, in2);
        set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW, conv_out);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, CUDNN_TYPE_FLOAT, alpha);
        set_one(op, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA, CUDNN_TYPE_FLOAT, beta);
    }
    finalize_desc(op);

    std::vector<cudnnBackendDescriptor_t> ops{op};
    if (has_ep) {
        cudnnBackendDescriptor_t cur = conv_out;
        const bool has_b = conv_ep_has_bias(s.epilogue);
        const bool has_act = s.epilogue != FA_CONV_TC_EP_BIAS;
        if (has_b) {
            const std::array<int64_t, 4> b_dims{1, out_dims[1], 1, 1};
            const std::array<int64_t, 4> b_strides{out_dims[1], 1, 1, 1};
            auto b_desc = g->tensor(3, b_dims, b_strides, io_dt);
            auto next = has_act ? g->tensor(11, out_dims, out_strides, comp_dt, true) : final_out;
            ops.push_back(g->pointwise(CUDNN_POINTWISE_ADD, cur, next, b_desc));
            cur = next;
        }
        if (has_act) {
            cudnnPointwiseMode_t act_mode = CUDNN_POINTWISE_RELU_FWD;
            if (s.epilogue == FA_CONV_TC_EP_SILU || s.epilogue == FA_CONV_TC_EP_SILU_BIAS) {
                act_mode = CUDNN_POINTWISE_SWISH_FWD;
            } else if (s.epilogue == FA_CONV_TC_EP_GELU || s.epilogue == FA_CONV_TC_EP_GELU_BIAS) {
                act_mode = CUDNN_POINTWISE_GELU_APPROX_TANH_FWD;
            }
            ops.push_back(g->pointwise(act_mode, cur, final_out));
        }
    }

    auto graph = g->make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set_one(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle);
    set_attr(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, ops.size(), ops.data());
    finalize_desc(graph);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(ctx->stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);
    const uint64_t out_elems = static_cast<uint64_t>(s.n) * s.c_out * s.h_out * s.w_out;
    const uint64_t in_elems = static_cast<uint64_t>(s.n) * s.c_in * s.h_in * s.w_in;
    const bool tune_eligible = !s.require_deterministic && (out_elems >= 65536ULL || in_elems >= 65536ULL);
    const bool has_bias_binding = has_ep && conv_ep_has_bias(s.epilogue);

    using ConvTuneKey = std::tuple<
        int, int, int, int, int, int, int, int,
        int64_t, int64_t, int64_t, int64_t,
        int64_t, int64_t, int64_t, int64_t,
        int64_t, int64_t, int64_t, int64_t,
        int64_t, int64_t, int64_t, int64_t>;
    static std::mutex conv_tune_mu;
    static std::map<ConvTuneKey, TuneResult> conv_tune_cache;
    const ConvTuneKey key{
        ctx->device, s.op_kind, s.dtype, s.use_tf32, s.io_layout, s.weight_layout,
        (g->fused ? s.epilogue : 0), (beta_one ? 1 : 0),
        s.n, s.c_in, s.h_in, s.w_in,
        s.c_out, s.h_out, s.w_out, s.kh, s.kw, s.groups,
        s.sh, s.sw, s.ph, s.pw, s.dh, s.dw};

    bool has_cached = false;
    TuneResult cached{};
    if (tune_eligible) {
        std::lock_guard<std::mutex> lock(conv_tune_mu);
        auto it = conv_tune_cache.find(key);
        if (it != conv_tune_cache.end()) {
            cached = it->second;
            has_cached = true;
        }
    }

    struct Cand {
        Descriptor cfg_desc;
        Descriptor eng_desc;
        Descriptor plan_desc;
        int heur_mode = -1;
        int cand_index = -1;
        int64_t engine_id = -1;
        int64_t knob_count = 0;
        int64_t raw_knob_count = 0;
        KnobPair knobs[16]{};
        size_t workspace = 0;
        uint64_t notes = 0;
    };

    auto commit_cand = [&](Cand &c) -> std::unique_ptr<TcGraph> {
        g->engine_id = c.engine_id;
        g->workspace = c.workspace;
        g->plan = c.plan_desc.ptr;
        g->numerical_notes = c.notes;
        g->nodes.push_back(std::move(c.cfg_desc));
        g->nodes.push_back(std::move(c.eng_desc));
        g->nodes.push_back(std::move(c.plan_desc));
        return std::move(g);
    };

    // Fast path: exact cached (heur_mode, cand_index, engine_id, knobs) or (engine_id, knobs) lookup
    // avoids finalizing up to 19 unused execution plans on cache hits.
    if (has_cached) {
        auto try_cached_in_mode = [&](cudnnBackendHeurMode_t heur_mode, bool require_index) -> bool {
            Descriptor heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
            set_desc(heur.ptr, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
            set_one(heur.ptr, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, heur_mode);
            if (cudnnBackendFinalize(heur.ptr) != CUDNN_STATUS_SUCCESS) return false;

            int64_t count = 0;
            cd(cudnnBackendGetAttribute(heur.ptr, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr));
            count = std::min(count, int64_t{64});
            if (count <= 0) return false;
            std::vector<Descriptor> cfg_holders;
            std::vector<cudnnBackendDescriptor_t> cfg_ptrs;
            cfg_holders.reserve(static_cast<size_t>(count));
            cfg_ptrs.reserve(static_cast<size_t>(count));
            for (int64_t i = 0; i < count; ++i) {
                cfg_holders.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
                cfg_ptrs.push_back(cfg_holders.back().ptr);
            }
            int64_t returned = 0;
            cd(cudnnBackendGetAttribute(heur.ptr, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &returned, cfg_ptrs.data()));
            returned = std::min(returned, static_cast<int64_t>(cfg_ptrs.size()));

            for (int64_t i = 0; i < returned; ++i) {
                if (require_index && static_cast<int>(i) != cached.cand_index) continue;
                Descriptor eng(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
                int64_t actual = 0;
                cd(cudnnBackendGetAttribute(cfg_ptrs[static_cast<size_t>(i)], CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &actual, &eng.ptr));

                int64_t eng_id = -1;
                cd(cudnnBackendGetAttribute(eng.ptr, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &actual, &eng_id));
                if (eng_id != cached.engine_id) continue;

                int64_t kcnt = 0, rkcnt = 0;
                KnobPair kbuf[16]{};
                extract_config_knobs(cfg_ptrs[static_cast<size_t>(i)], kcnt, rkcnt, kbuf);
                if (!same_engine_knobs(eng_id, kcnt, rkcnt, kbuf,
                                       cached.engine_id, cached.knob_count, cached.raw_knob_count, cached.knobs)) {
                    continue;
                }

                uint64_t mask = 0;
                if (!check_engine_notes(eng.ptr, s, mask)) continue;

                Descriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
                set_one(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle);
                set_desc(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, cfg_ptrs[static_cast<size_t>(i)]);
                if (cudnnBackendFinalize(plan.ptr) != CUDNN_STATUS_SUCCESS) continue;

                int64_t bytes = 0;
                cd(cudnnBackendGetAttribute(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &actual, &bytes));
                if (bytes < 0 || static_cast<uint64_t>(bytes) > s.workspace_limit) continue;

                g->engine_id = eng_id;
                g->workspace = static_cast<size_t>(bytes);
                g->plan = plan.ptr;
                g->numerical_notes = mask;
                g->nodes.push_back(std::move(heur));
                g->nodes.push_back(std::move(cfg_holders[static_cast<size_t>(i)]));
                g->nodes.push_back(std::move(eng));
                g->nodes.push_back(std::move(plan));
                return true;
            }
            return false;
        };

        const cudnnBackendHeurMode_t pref =
            (cached.heur_mode == static_cast<int>(CUDNN_HEUR_MODE_A)) ? CUDNN_HEUR_MODE_A : CUDNN_HEUR_MODE_B;
        const cudnnBackendHeurMode_t alt =
            (pref == CUDNN_HEUR_MODE_A) ? CUDNN_HEUR_MODE_B : CUDNN_HEUR_MODE_A;
        if (try_cached_in_mode(pref, true) ||
            (cached.raw_knob_count > 0 &&
             (try_cached_in_mode(pref, false) || try_cached_in_mode(alt, false)))) {
            return g;
        }
    }

    const bool want_tune = tune_eligible && !is_capturing;
    const size_t max_cands = want_tune ? 32u : 1u;
    std::vector<Cand> cands;
    cands.reserve(max_cands);

    auto collect_mode = [&](cudnnBackendHeurMode_t heur_mode, size_t limit) {
        if (cands.size() >= limit) return;
        auto heur = g->make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        set_desc(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
        set_one(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, heur_mode);
        if (cudnnBackendFinalize(heur) != CUDNN_STATUS_SUCCESS) return;

        int64_t count = 0;
        cd(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr));
        count = std::min(count, int64_t{64});
        if (count <= 0) return;

        std::vector<Descriptor> cfg_holders;
        std::vector<cudnnBackendDescriptor_t> cfg_ptrs;
        cfg_holders.reserve(static_cast<size_t>(count));
        cfg_ptrs.reserve(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            cfg_holders.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
            cfg_ptrs.push_back(cfg_holders.back().ptr);
        }
        int64_t returned = 0;
        cd(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &returned, cfg_ptrs.data()));
        returned = std::min(returned, static_cast<int64_t>(cfg_ptrs.size()));

        for (int64_t i = 0; i < returned && cands.size() < limit; ++i) {
            Descriptor eng(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
            int64_t actual = 0;
            cd(cudnnBackendGetAttribute(cfg_ptrs[static_cast<size_t>(i)], CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &actual, &eng.ptr));

            uint64_t mask = 0;
            if (!check_engine_notes(eng.ptr, s, mask)) continue;

            int64_t eng_id = -1;
            cd(cudnnBackendGetAttribute(eng.ptr, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &actual, &eng_id));

            int64_t kcnt = 0, rkcnt = 0;
            KnobPair kbuf[16]{};
            extract_config_knobs(cfg_ptrs[static_cast<size_t>(i)], kcnt, rkcnt, kbuf);

            // Deduplicate only across different heuristic modes when explicit knob signatures match.
            // Within a single mode, or across modes when raw_knob_count==0 (opaque cuDNN v9 engine
            // variants), keep candidates distinct because Mode A and Mode B can order variants differently.
            bool dup = false;
            if (rkcnt > 0 && rkcnt <= 16) {
                for (const auto &prev : cands) {
                    if (prev.heur_mode == static_cast<int>(heur_mode)) continue;
                    if (same_engine_knobs(prev.engine_id, prev.knob_count, prev.raw_knob_count, prev.knobs,
                                          eng_id, kcnt, rkcnt, kbuf)) {
                        dup = true;
                        break;
                    }
                }
            }
            if (dup) continue;

            Descriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            set_one(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle);
            set_desc(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, cfg_ptrs[static_cast<size_t>(i)]);
            if (cudnnBackendFinalize(plan.ptr) != CUDNN_STATUS_SUCCESS) continue;

            int64_t bytes = 0;
            cd(cudnnBackendGetAttribute(plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &actual, &bytes));
            if (bytes < 0 || static_cast<uint64_t>(bytes) > s.workspace_limit) continue;

            Cand c;
            c.cfg_desc = std::move(cfg_holders[static_cast<size_t>(i)]);
            c.eng_desc = std::move(eng);
            c.plan_desc = std::move(plan);
            c.heur_mode = static_cast<int>(heur_mode);
            c.cand_index = static_cast<int>(i);
            c.engine_id = eng_id;
            c.knob_count = kcnt;
            c.raw_knob_count = rkcnt;
            for (int64_t k = 0; k < kcnt; ++k) c.knobs[k] = kbuf[k];
            c.workspace = static_cast<size_t>(bytes);
            c.notes = mask;
            cands.push_back(std::move(c));
        }
    };

    if (want_tune) {
        // Collect candidates from BOTH Mode B (up to 24) and Mode A (up to 32 total) so Mode B's
        // deep opaque engine variants (e.g., index 19) and Mode A's distinct configs are both timed.
        collect_mode(CUDNN_HEUR_MODE_B, 24u);
        collect_mode(CUDNN_HEUR_MODE_A, max_cands);
        if (cands.empty()) {
            collect_mode(CUDNN_HEUR_MODE_FALLBACK, max_cands);
        }
    } else {
        collect_mode(CUDNN_HEUR_MODE_B, 1u);
        if (cands.empty()) collect_mode(CUDNN_HEUR_MODE_A, 1u);
        if (cands.empty()) collect_mode(CUDNN_HEUR_MODE_FALLBACK, 1u);
    }
    if (cands.empty()) throw Failure{FA_CUDNN_NO_CONV_PLAN};

    size_t best_ci = 0;
    if (want_tune && cands.size() > 1) {
        const size_t elem_sz = conv_dtype_bytes(s.dtype);
        const size_t bx = static_cast<size_t>(s.n) * s.c_in * s.h_in * s.w_in * elem_sz;
        const size_t bw = static_cast<size_t>(s.c_out) * (s.c_in / s.groups) * s.kh * s.kw * elem_sz;
        const size_t by = static_cast<size_t>(s.n) * s.c_out * s.h_out * s.w_out * elem_sz;
        const size_t bb = has_bias_binding ? (static_cast<size_t>(out_dims[1]) * elem_sz) : 0u;
        size_t max_ws = 0;
        for (const auto &c : cands) max_ws = std::max(max_ws, c.workspace);

        const size_t align256 = 256u;
        const size_t off_w = (bx + align256 - 1) & ~(align256 - 1);
        const size_t off_y = (off_w + bw + align256 - 1) & ~(align256 - 1);
        const size_t off_b = (off_y + by + align256 - 1) & ~(align256 - 1);
        const size_t off_ws = (off_b + bb + align256 - 1) & ~(align256 - 1);
        const size_t total_bytes = off_ws + max_ws;

        void *tmp_buf = nullptr;
        if (total_bytes <= (256ULL << 20) && cudaMalloc(&tmp_buf, total_bytes) == cudaSuccess) {
            cudaMemsetAsync(tmp_buf, 0, total_bytes, ctx->stream);
            void *px = tmp_buf;
            void *pw = static_cast<char *>(tmp_buf) + off_w;
            void *py = static_cast<char *>(tmp_buf) + off_y;
            void *pb = has_bias_binding ? (static_cast<char *>(tmp_buf) + off_b) : nullptr;
            void *pws = max_ws ? (static_cast<char *>(tmp_buf) + off_ws) : nullptr;

            void *p_in1 = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? py : px;
            void *p_in2 = (s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? py : pw;
            void *p_out = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? px
                        : ((s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? pw : py);
            const size_t in1_bytes = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? by : bx;
            const size_t in2_bytes = (s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? by : bw;
            const size_t out_bytes = (s.op_kind == FA_CONV_TC_OP_BWD_DATA) ? bx
                                   : ((s.op_kind == FA_CONV_TC_OP_BWD_FILTER) ? bw : by);

            // Populate inputs (and optional bias) with tiny non-zero pattern; never touch user buffers.
            fill_tune_pattern(p_in1, in1_bytes, s.dtype, ctx->stream);
            fill_tune_pattern(p_in2, in2_bytes, s.dtype, ctx->stream);
            if (has_bias_binding) fill_tune_pattern(pb, bb, s.dtype, ctx->stream);

            void *ptrs[4] = {p_in1, p_in2, p_out, pb};
            const int64_t uids[4] = {1, 2, 4, 3};
            const int num_ptrs = has_bias_binding ? 4 : 3;

            constexpr int WARMUP_REPS = 5;
            constexpr int NUM_BATCHES = 5;
            constexpr int REPS_PER_BATCH = 4; // 20 timed launches total; median of 5 batches.
            cudaEvent_t ev[NUM_BATCHES + 1]{};
            bool events_ok = true;
            for (int e = 0; e <= NUM_BATCHES; ++e) {
                if (cudaEventCreate(&ev[e]) != cudaSuccess) {
                    events_ok = false;
                    break;
                }
            }

            bool any_timed = false;
            bool gpu_primed = false;
            if (events_ok) {
                float best_ms = 1e30f;
                for (size_t ci = 0; ci < cands.size(); ++ci) {
                    Descriptor vp(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
                    set_attr(vp.ptr, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, num_ptrs, ptrs);
                    set_attr(vp.ptr, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, num_ptrs, uids);
                    if (cands[ci].workspace) {
                        set_one(vp.ptr, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, pws);
                    }
                    if (cudnnBackendFinalize(vp.ptr) != CUDNN_STATUS_SUCCESS) continue;

                    if (beta_one && out_bytes > 0) {
                        cudaMemsetAsync(p_out, 0, out_bytes, ctx->stream);
                    }

                    // Wake GPU clocks fully to P0 (>= 25 ms active compute) on the first runnable candidate
                    // so early candidates (e.g., index 0..5) are never penalized by idle P8/P2 clocks.
                    bool ok_run = true;
                    if (!gpu_primed) {
                        float primed_ms = 0.0f;
                        for (int chunk = 0; chunk < 16 && primed_ms < 25.0f && ok_run; ++chunk) {
                            cudaEventRecord(ev[0], ctx->stream);
                            for (int w = 0; w < 8; ++w) {
                                if (cudnnBackendExecute(handle, cands[ci].plan_desc.ptr, vp.ptr) != CUDNN_STATUS_SUCCESS) {
                                    ok_run = false;
                                    break;
                                }
                            }
                            if (!ok_run) break;
                            cudaEventRecord(ev[1], ctx->stream);
                            if (cudaEventSynchronize(ev[1]) != cudaSuccess) { ok_run = false; break; }
                            float dt_ms = 0.0f;
                            if (cudaEventElapsedTime(&dt_ms, ev[0], ev[1]) == cudaSuccess) primed_ms += dt_ms;
                        }
                    } else {
                        for (int w = 0; w < WARMUP_REPS; ++w) {
                            if (cudnnBackendExecute(handle, cands[ci].plan_desc.ptr, vp.ptr) != CUDNN_STATUS_SUCCESS) {
                                ok_run = false;
                                break;
                            }
                        }
                    }
                    if (!ok_run) continue;
                    gpu_primed = true;

                    if (beta_one && out_bytes > 0) {
                        cudaMemsetAsync(p_out, 0, out_bytes, ctx->stream);
                    }

                    cudaEventRecord(ev[0], ctx->stream);
                    for (int b = 0; b < NUM_BATCHES && ok_run; ++b) {
                        for (int r = 0; r < REPS_PER_BATCH; ++r) {
                            if (cudnnBackendExecute(handle, cands[ci].plan_desc.ptr, vp.ptr) != CUDNN_STATUS_SUCCESS) {
                                ok_run = false;
                                break;
                            }
                        }
                        if (ok_run) cudaEventRecord(ev[b + 1], ctx->stream);
                    }
                    if (!ok_run || cudaEventSynchronize(ev[NUM_BATCHES]) != cudaSuccess) continue;

                    float batch_ms[NUM_BATCHES];
                    bool timing_ok = true;
                    for (int b = 0; b < NUM_BATCHES; ++b) {
                        if (cudaEventElapsedTime(&batch_ms[b], ev[b], ev[b + 1]) != cudaSuccess) {
                            timing_ok = false;
                            break;
                        }
                    }
                    if (!timing_ok) continue;

                    std::sort(batch_ms, batch_ms + NUM_BATCHES);
                    const float med_ms = batch_ms[NUM_BATCHES / 2];
                    if (med_ms < best_ms) {
                        best_ms = med_ms;
                        best_ci = ci;
                        any_timed = true;
                    }
                }
            }
            for (int e = 0; e <= NUM_BATCHES; ++e) {
                if (ev[e]) cudaEventDestroy(ev[e]);
            }
            cudaStreamSynchronize(ctx->stream);
            cudaFree(tmp_buf);

            if (any_timed) {
                TuneResult tr{};
                tr.heur_mode = cands[best_ci].heur_mode;
                tr.engine_id = cands[best_ci].engine_id;
                tr.knob_count = cands[best_ci].knob_count;
                tr.raw_knob_count = cands[best_ci].raw_knob_count;
                for (int64_t k = 0; k < tr.knob_count; ++k) tr.knobs[k] = cands[best_ci].knobs[k];
                tr.cand_index = cands[best_ci].cand_index;
                std::lock_guard<std::mutex> lock(conv_tune_mu);
                conv_tune_cache[key] = tr;
            }
        }
    }

    return commit_cand(cands[best_ci]);
}

struct CudnnTcConvPlan {
    Context *ctx;
    CudnnTcConvSpec spec;
    cudnnHandle_t handle = nullptr; // Borrowed from ctx->cudnn_handle
    std::unique_ptr<TcGraph> graph;
    std::unique_ptr<TcGraph> graph_acc; // Optional beta=1.0 graph for GradientMode::Accumulate
    bool acc_uses_scratch = false;
    void *workspace = nullptr;
    size_t workspace_alloc = 0;
    void *acc_scratch = nullptr;
    size_t acc_scratch_bytes = 0;
    Descriptor variant;
    std::array<void *, 4> bindings{};
    Descriptor variant_acc;
    std::array<void *, 4> bindings_acc{};
    std::string implementation;

    CudnnTcConvPlan(Context *c, CudnnTcConvSpec s) : ctx(c), spec(s) {}
    ~CudnnTcConvPlan() {
        cudaSetDevice(ctx->device);
        cudaStreamSynchronize(ctx->stream);
        variant = Descriptor();
        variant_acc = Descriptor();
        if (workspace) cudaFree(workspace);
        if (acc_scratch) cudaFree(acc_scratch);
        graph.reset();
        graph_acc.reset();
    }
};

uint64_t output_elem_count(const CudnnTcConvSpec &s) {
    if (s.op_kind == FA_CONV_TC_OP_BWD_DATA) {
        return static_cast<uint64_t>(s.n) * s.c_in * s.h_in * s.w_in;
    }
    if (s.op_kind == FA_CONV_TC_OP_BWD_FILTER) {
        return static_cast<uint64_t>(s.c_out) * (s.c_in / s.groups) * s.kh * s.kw;
    }
    return static_cast<uint64_t>(s.n) * s.c_out * s.h_out * s.w_out;
}

void ensure_acc_ready(CudnnTcConvPlan *p) {
    if (p->graph_acc || p->acc_uses_scratch) return;
    try {
        auto g = build_tc_graph(p->ctx, p->handle, p->spec, false, true);
        if (g->workspace > p->workspace_alloc) {
            void *new_ws = nullptr;
            cu(rt(cudaMalloc(&new_ws, g->workspace)));
            if (p->workspace) {
                cu(rt(cudaStreamSynchronize(p->ctx->stream)));
                cudaFree(p->workspace);
            }
            p->workspace = new_ws;
            p->workspace_alloc = g->workspace;
        }
        p->graph_acc = std::move(g);
    } catch (const Failure &e) {
        if (e.status != FA_CUDNN_NO_CONV_PLAN && e.status != 4000 + (int)CUDNN_STATUS_NOT_SUPPORTED) throw;
        const size_t bytes = static_cast<size_t>(output_elem_count(p->spec)) * conv_dtype_bytes(p->spec.dtype);
        if (bytes) cu(rt(cudaMalloc(&p->acc_scratch, bytes)));
        p->acc_scratch_bytes = bytes;
        p->acc_uses_scratch = true;
    }
}

void run_variant(
    cudnnHandle_t handle,
    TcGraph *g,
    void *workspace,
    Descriptor &cached_variant,
    std::array<void *, 4> &cached_bindings,
    bool has_bias_binding,
    const std::array<void *, 4> &pointers)
{
    if (!cached_variant.ptr || pointers != cached_bindings) {
        Descriptor v(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        const int count = has_bias_binding ? 4 : 3;
        const int64_t uids[]{1, 2, 4, 3};
        set_attr(v.ptr, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, count, pointers.data());
        set_attr(v.ptr, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, count, uids);
        set_one(v.ptr, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace);
        finalize_desc(v.ptr);
        cached_variant = std::move(v);
        cached_bindings = pointers;
    }
    cd(cudnnBackendExecute(handle, g->plan, cached_variant.ptr));
}

} // namespace

extern "C" int fa_cudnn_tc_conv_create(
    Context *ctx,
    CudnnTcConvSpec s,
    void **out) noexcept
{
    try {
        if (!ctx || !out) return rt(cudaErrorInvalidValue);
        if (s.dtype < 0 || s.dtype > 2 || s.op_kind < 0 || s.op_kind > 2 ||
            s.io_layout < 0 || s.io_layout > 1 || s.weight_layout < 0 || s.weight_layout > 1 ||
            s.epilogue < 0 || s.epilogue > 7 ||
            (s.use_tf32 != 0 && s.use_tf32 != 1) ||
            (s.require_deterministic != 0 && s.require_deterministic != 1) ||
            s.reserved != 0 ||
            s.n <= 0 || s.c_in <= 0 || s.h_in <= 0 || s.w_in <= 0 ||
            s.c_out <= 0 || s.h_out <= 0 || s.w_out <= 0 ||
            s.kh <= 0 || s.kw <= 0 || s.groups <= 0 ||
            (s.c_in % s.groups) != 0 || (s.c_out % s.groups) != 0 ||
            s.sh <= 0 || s.sw <= 0 || s.ph < 0 || s.pw < 0 || s.dh <= 0 || s.dw <= 0) {
            return rt(cudaErrorInvalidValue);
        }
        if ((s.dtype == FA_CONV_TC_DTYPE_BF16 || (s.dtype == FA_CONV_TC_DTYPE_F32 && s.use_tf32)) && ctx->cc_major < 8) {
            return rt(cudaErrorNotSupported);
        }
        if (s.dtype == FA_CONV_TC_DTYPE_F16 && ctx->cc_major < 7) {
            return rt(cudaErrorNotSupported);
        }
        if (s.op_kind == FA_CONV_TC_OP_BWD_FILTER && s.epilogue != FA_CONV_TC_EP_NONE) {
            return rt(cudaErrorInvalidValue);
        }

        cu(activate(ctx));
        auto p = std::make_unique<CudnnTcConvPlan>(ctx, s);
        p->handle = get_or_create_cudnn(ctx);

        const bool want_fuse = s.epilogue != FA_CONV_TC_EP_NONE;
        if (want_fuse) {
            try {
                p->graph = build_tc_graph(ctx, p->handle, s, true, false);
            } catch (const Failure &e) {
                if (e.status != FA_CUDNN_NO_CONV_PLAN && e.status != 4000 + (int)CUDNN_STATUS_NOT_SUPPORTED) throw;
                p->graph = build_tc_graph(ctx, p->handle, s, false, false);
            }
        } else {
            p->graph = build_tc_graph(ctx, p->handle, s, false, false);
        }

        if (p->graph->workspace) {
            cu(rt(cudaMalloc(&p->workspace, p->graph->workspace)));
            p->workspace_alloc = p->graph->workspace;
        }

        const char *dt_name = (s.dtype == FA_CONV_TC_DTYPE_BF16) ? "bf16"
                            : (s.dtype == FA_CONV_TC_DTYPE_F16) ? "f16"
                            : (s.use_tf32 ? "tf32" : "f32");
        const char *lay_name = (s.io_layout == FA_CONV_TC_LAYOUT_NHWC) ? "nhwc" : "nchw";
        p->implementation = std::string("cuDNN ") + std::to_string(cudnnGetVersion()) +
            " tc-graph(" + dt_name + "," + lay_name + ") engine=" + std::to_string(p->graph->engine_id) +
            (p->graph->fused ? " fused" : (want_fuse ? " + CUDA epilogue" : "")) +
            ((p->graph->numerical_notes & (uint64_t{1} << CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC))
                ? " nondeterministic" : " deterministic");
        *out = p.release();
        return 0;
    } catch (const Failure &e) {
        return e.status == 4000 + (int)CUDNN_STATUS_NOT_SUPPORTED ? FA_CUDNN_NO_CONV_PLAN : e.status;
    } catch (const std::bad_alloc &) {
        return 1002;
    } catch (...) {
        return 4000 + (int)CUDNN_STATUS_INTERNAL_ERROR;
    }
}

extern "C" int fa_cudnn_tc_conv_run(
    void *plan_ptr,
    const void *in1,
    const void *in2,
    const void *bias_opt,
    void *out,
    int32_t accumulate) noexcept
{
    try {
        auto *p = reinterpret_cast<CudnnTcConvPlan *>(plan_ptr);
        if (!p || !in1 || !in2 || !out || (accumulate != 0 && accumulate != 1)) {
            return rt(cudaErrorInvalidValue);
        }
        if (conv_ep_has_bias(p->spec.epilogue) && !bias_opt) {
            return rt(cudaErrorInvalidValue);
        }
        if (accumulate && p->spec.epilogue != FA_CONV_TC_EP_NONE) {
            return rt(cudaErrorInvalidValue);
        }

        cu(activate(p->ctx));
        if (accumulate) {
            ensure_acc_ready(p);
            if (p->graph_acc) {
                const std::array<void *, 4> ptrs{const_cast<void *>(in1), const_cast<void *>(in2), out, nullptr};
                run_variant(p->handle, p->graph_acc.get(), p->workspace, p->variant_acc, p->bindings_acc, false, ptrs);
                return 0;
            }
            // Fallback: run beta=0 into acc_scratch and accumulate into out.
            const std::array<void *, 4> ptrs{const_cast<void *>(in1), const_cast<void *>(in2), p->acc_scratch, nullptr};
            run_variant(p->handle, p->graph.get(), p->workspace, p->variant_acc, p->bindings_acc, false, ptrs);
            const uint64_t total = output_elem_count(p->spec);
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
            if (p->spec.dtype == FA_CONV_TC_DTYPE_F32) {
                conv_tc_add_inplace_kernel<FA_CONV_TC_DTYPE_F32><<<blocks, 256, 0, p->ctx->stream>>>(total, out, p->acc_scratch);
            } else if (p->spec.dtype == FA_CONV_TC_DTYPE_BF16) {
                conv_tc_add_inplace_kernel<FA_CONV_TC_DTYPE_BF16><<<blocks, 256, 0, p->ctx->stream>>>(total, out, p->acc_scratch);
            } else {
                conv_tc_add_inplace_kernel<FA_CONV_TC_DTYPE_F16><<<blocks, 256, 0, p->ctx->stream>>>(total, out, p->acc_scratch);
            }
            return rt(cudaGetLastError());
        }

        const bool has_bias_binding = p->graph->fused && conv_ep_has_bias(p->spec.epilogue);
        const std::array<void *, 4> ptrs{
            const_cast<void *>(in1),
            const_cast<void *>(in2),
            out,
            const_cast<void *>(bias_opt),
        };
        run_variant(p->handle, p->graph.get(), p->workspace, p->variant, p->bindings, has_bias_binding, ptrs);

        if (p->spec.epilogue != FA_CONV_TC_EP_NONE && !p->graph->fused) {
            const uint64_t c_out = (p->spec.op_kind == FA_CONV_TC_OP_BWD_DATA)
                ? static_cast<uint64_t>(p->spec.c_in) : static_cast<uint64_t>(p->spec.c_out);
            const uint64_t hw = (p->spec.op_kind == FA_CONV_TC_OP_BWD_DATA)
                ? static_cast<uint64_t>(p->spec.h_in) * p->spec.w_in
                : static_cast<uint64_t>(p->spec.h_out) * p->spec.w_out;
            const uint64_t total = static_cast<uint64_t>(p->spec.n) * c_out * hw;
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((total + 255ULL) / 256ULL, 65535ULL));
            if (p->spec.dtype == FA_CONV_TC_DTYPE_F32) {
                conv_tc_post_epilogue_kernel<FA_CONV_TC_DTYPE_F32><<<blocks, 256, 0, p->ctx->stream>>>(
                    total, c_out, hw, p->spec.io_layout, p->spec.epilogue, out, bias_opt);
            } else if (p->spec.dtype == FA_CONV_TC_DTYPE_BF16) {
                conv_tc_post_epilogue_kernel<FA_CONV_TC_DTYPE_BF16><<<blocks, 256, 0, p->ctx->stream>>>(
                    total, c_out, hw, p->spec.io_layout, p->spec.epilogue, out, bias_opt);
            } else {
                conv_tc_post_epilogue_kernel<FA_CONV_TC_DTYPE_F16><<<blocks, 256, 0, p->ctx->stream>>>(
                    total, c_out, hw, p->spec.io_layout, p->spec.epilogue, out, bias_opt);
            }
            return rt(cudaGetLastError());
        }
        return 0;
    } catch (const Failure &e) {
        return e.status;
    } catch (const std::bad_alloc &) {
        return 1002;
    } catch (...) {
        return 4000 + (int)CUDNN_STATUS_INTERNAL_ERROR;
    }
}

extern "C" void fa_cudnn_tc_conv_info(void *plan_ptr, CudnnConvInfo *info, const char **implementation) noexcept {
    auto *p = reinterpret_cast<CudnnTcConvPlan *>(plan_ptr);
    *info = {
        p->workspace_alloc + p->acc_scratch_bytes,
        p->graph->engine_id,
        p->graph->numerical_notes,
        (p->graph->numerical_notes & (uint64_t{1} << CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC)) == 0,
        p->graph->fused ? 1 : 0,
    };
    *implementation = p->implementation.c_str();
}

extern "C" void fa_cudnn_tc_conv_destroy(void *plan_ptr) noexcept {
    delete reinterpret_cast<CudnnTcConvPlan *>(plan_ptr);
}
