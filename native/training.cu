#include "cuda_backend.h"
#include "bf16_tc.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

static_assert(sizeof(float)==4,"FP32 parameter update ABI mismatch");
namespace {
__global__ void sgd(uint64_t n,float *parameter,const float *gradient,float rate) {
    for (uint64_t i=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;
         i+=static_cast<uint64_t>(blockDim.x)*gridDim.x)
        parameter[i]=__fsub_rn(parameter[i],__fmul_rn(rate,gradient[i]));
}
}
extern "C" int fa_cuda_tape_clear(Context *ctx,uint64_t n,float *out) {
    if (!ctx || n>std::numeric_limits<size_t>::max()/sizeof(float) || (n && !out)) return rt(cudaErrorInvalidValue);
    if (!n) return 0;
    int code=activate(ctx);if (code) return code;
    return rt(cudaMemsetAsync(out,0,static_cast<size_t>(n)*sizeof(float),ctx->stream));
}
extern "C" int fa_cuda_tape_sgd(Context *ctx,uint64_t n,float *out,const float *gradient,float rate) {
    if (!ctx || !std::isfinite(rate) || rate<0.0f || n>std::numeric_limits<size_t>::max()/sizeof(float) ||
        (n && (!out || !gradient || out==gradient))) return rt(cudaErrorInvalidValue);
    if (!n) return 0;
    int code=activate(ctx);if (code) return code;
    const unsigned grid=static_cast<unsigned>(std::min<uint64_t>((n+255)/256,65535));
    sgd<<<grid,256,0,ctx->stream>>>(n,out,gradient,rate);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_capture_begin(Context *ctx) {
    if (!ctx) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    return rt(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeRelaxed));
}

extern "C" int fa_cuda_capture_end(Context *ctx, void **exec_out) {
    if (!ctx || !exec_out) return rt(cudaErrorInvalidValue);
    *exec_out = nullptr;
    int code = activate(ctx);
    if (code) return code;
    cudaGraph_t graph = nullptr;
    code = rt(cudaStreamEndCapture(ctx->stream, &graph));
    if (code) {
        if (graph) cudaGraphDestroy(graph);
        return code;
    }
    cudaGraphExec_t exec = nullptr;
    code = rt(cudaGraphInstantiate(&exec, graph, 0));
    cudaGraphDestroy(graph);
    if (code) {
        if (exec) cudaGraphExecDestroy(exec);
        return code;
    }
    *exec_out = exec;
    return 0;
}

extern "C" void fa_cuda_capture_abort(Context *ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device);
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(ctx->stream, &graph) == cudaSuccess && graph) {
        cudaGraphDestroy(graph);
    }
}

extern "C" int fa_cuda_graph_launch(Context *ctx, void *exec) {
    if (!ctx || !exec) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    return rt(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), ctx->stream));
}

extern "C" void fa_cuda_graph_destroy(Context *ctx, void *exec) {
    if (!ctx || !exec) return;
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}

namespace {

__device__ __forceinline__ double* ctrl_partials(AdamwDeviceCtrl *ctrl) {
    return reinterpret_cast<double*>(reinterpret_cast<char*>(ctrl) + sizeof(AdamwDeviceCtrl));
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void adamw_set_lr_kernel(AdamwDeviceCtrl *ctrl, float lr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->lr = lr;
    }
}

__global__ void adamw_set_step_kernel(AdamwDeviceCtrl *ctrl, uint64_t step) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->step = step;
    }
}

__global__ void adamw_bump_step_kernel(AdamwDeviceCtrl *ctrl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->step += 1ULL;
    }
}

__global__ void adamw_grad_norm_partial_kernel(
    uint64_t n,
    const float *grad,
    AdamwDeviceCtrl *ctrl,
    uint64_t partials_offset
) {
    __shared__ double smem[8];
    double acc = 0.0;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double g = static_cast<double>(grad[i]);
        acc += g * g;
    }
    acc = warp_reduce_sum_f64(acc);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        double total = (lane < 8) ? smem[lane] : 0.0;
        total = warp_reduce_sum_f64(total);
        if (lane == 0) {
            ctrl_partials(ctrl)[partials_offset + blockIdx.x] = total;
        }
    }
}

__global__ void adamw_grad_norm_finalize_kernel(
    AdamwDeviceCtrl *ctrl,
    uint64_t total_partials,
    float max_grad_norm
) {
    __shared__ double smem[8];
    const double *partials = ctrl_partials(ctrl);
    double acc = 0.0;
    for (uint64_t i = threadIdx.x; i < total_partials; i += blockDim.x) {
        acc += partials[i];
    }
    acc = warp_reduce_sum_f64(acc);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        double total = (lane < 8) ? smem[lane] : 0.0;
        total = warp_reduce_sum_f64(total);
        if (lane == 0) {
            const double norm = sqrt(total);
            const double clip = static_cast<double>(max_grad_norm) / (norm + 1e-6);
            ctrl->grad_scale = (clip < 1.0) ? static_cast<float>(clip) : 1.0f;
        }
    }
}

__global__ void adamw_param_kernel(
    uint64_t n,
    float *param,
    const float *grad,
    float *m,
    float *v,
    const AdamwDeviceCtrl *ctrl,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int use_grad_scale
) {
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
    const float decay_factor = scalars[1];
    const float step_size = scalars[2];
    const float inv_sqrt_bc2 = scalars[3];
    const float one_minus_b1 = __fsub_rn(1.0f, beta1);
    const float one_minus_b2 = __fsub_rn(1.0f, beta2);

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g = __fmul_rn(grad[i], scale);
        const float p_decayed = __fmul_rn(param[i], decay_factor);
        const float mi = __fadd_rn(__fmul_rn(beta1, m[i]), __fmul_rn(one_minus_b1, g));
        const float vi = __fadd_rn(__fmul_rn(beta2, v[i]), __fmul_rn(one_minus_b2, __fmul_rn(g, g)));
        const float denom = __fadd_rn(__fmul_rn(sqrtf(vi), inv_sqrt_bc2), eps);
        const float step = __fmul_rn(step_size, __fdiv_rn(mi, denom));
        m[i] = mi;
        v[i] = vi;
        param[i] = __fsub_rn(p_decayed, step);
    }
}

} // namespace

extern "C" int fa_cuda_adamw_state_create(
    Context *ctx,
    uint64_t total_partials,
    float initial_lr,
    void **out_ctrl
) {
    if (!ctx || !out_ctrl || !std::isfinite(initial_lr) || initial_lr < 0.0f) {
        return rt(cudaErrorInvalidValue);
    }
    *out_ctrl = nullptr;
    int code = activate(ctx);
    if (code) return code;
    const uint64_t slots = std::max<uint64_t>(total_partials, 1);
    if (slots > (std::numeric_limits<size_t>::max() - sizeof(AdamwDeviceCtrl)) / sizeof(double)) {
        return rt(cudaErrorInvalidValue);
    }
    const size_t bytes = sizeof(AdamwDeviceCtrl) + static_cast<size_t>(slots) * sizeof(double);
    void *dev = nullptr;
    code = rt(cudaMalloc(&dev, bytes));
    if (code) return code;
    AdamwDeviceCtrl init_hdr{0ULL, initial_lr, 1.0f, 1.0f, initial_lr, 1.0f, 0.0f};
    code = rt(cudaMemcpyAsync(dev, &init_hdr, sizeof(AdamwDeviceCtrl), cudaMemcpyHostToDevice, ctx->stream));
    if (!code) {
        code = rt(cudaStreamSynchronize(ctx->stream));
    }
    if (code) {
        cudaFree(dev);
        return code;
    }
    *out_ctrl = dev;
    return 0;
}

extern "C" void fa_cuda_adamw_state_destroy(Context *ctx, void *ctrl) {
    if (!ctx || !ctrl) return;
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(ctrl);
}

extern "C" int fa_cuda_adamw_set_lr(Context *ctx, void *ctrl, float lr) {
    if (!ctx || !ctrl || !std::isfinite(lr) || lr < 0.0f) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    adamw_set_lr_kernel<<<1, 1, 0, ctx->stream>>>(static_cast<AdamwDeviceCtrl*>(ctrl), lr);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_set_step(Context *ctx, void *ctrl, uint64_t step) {
    if (!ctx || !ctrl) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    adamw_set_step_kernel<<<1, 1, 0, ctx->stream>>>(static_cast<AdamwDeviceCtrl*>(ctrl), step);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_bump_step(Context *ctx, void *ctrl) {
    if (!ctx || !ctrl) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    adamw_bump_step_kernel<<<1, 1, 0, ctx->stream>>>(static_cast<AdamwDeviceCtrl*>(ctrl));
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_grad_norm_partial(
    Context *ctx,
    uint64_t n,
    const float *grad,
    void *ctrl,
    uint64_t partials_offset,
    uint32_t grid
) {
    if (!ctx || !ctrl || (n && !grad) || grid == 0) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    adamw_grad_norm_partial_kernel<<<grid, 256, 0, ctx->stream>>>(
        n,
        grad,
        static_cast<AdamwDeviceCtrl*>(ctrl),
        partials_offset
    );
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_grad_norm_finalize(
    Context *ctx,
    void *ctrl,
    uint64_t total_partials,
    float max_grad_norm
) {
    if (!ctx || !ctrl || !std::isfinite(max_grad_norm) || max_grad_norm <= 0.0f) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    adamw_grad_norm_finalize_kernel<<<1, 256, 0, ctx->stream>>>(
        static_cast<AdamwDeviceCtrl*>(ctrl),
        total_partials,
        max_grad_norm
    );
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_param(
    Context *ctx,
    uint64_t n,
    float *param,
    const float *grad,
    float *m,
    float *v,
    void *ctrl,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int use_grad_scale
) {
    if (!ctx || !ctrl || (n && (!param || !grad || !m || !v || param == grad))) {
        return rt(cudaErrorInvalidValue);
    }
    if (!n) return 0;
    int code = activate(ctx);
    if (code) return code;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 65535));
    adamw_param_kernel<<<grid, 256, 0, ctx->stream>>>(
        n,
        param,
        grad,
        m,
        v,
        static_cast<const AdamwDeviceCtrl*>(ctrl),
        beta1,
        beta2,
        eps,
        weight_decay,
        use_grad_scale
    );
    return rt(cudaGetLastError());
}

namespace {

static constexpr int FA_ADAMW_DTYPE_F32 = 0;
static constexpr int FA_ADAMW_DTYPE_BF16 = 1;
static constexpr int FA_ADAMW_DTYPE_F16 = 2;

static inline bool valid_adamw_dtype(int dt) {
    return dt == FA_ADAMW_DTYPE_F32 || dt == FA_ADAMW_DTYPE_BF16 || dt == FA_ADAMW_DTYPE_F16;
}

__device__ __forceinline__ float load_typed_f32(const void *ptr, int dt, uint64_t i) {
    if (dt == FA_ADAMW_DTYPE_F32) {
        return reinterpret_cast<const float *>(ptr)[i];
    } else if (dt == FA_ADAMW_DTYPE_BF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(ptr)[i]);
    } else {
        return __half2float(reinterpret_cast<const __half *>(ptr)[i]);
    }
}

__device__ __forceinline__ void store_typed_f32(void *ptr, int dt, uint64_t i, float v) {
    if (dt == FA_ADAMW_DTYPE_F32) {
        reinterpret_cast<float *>(ptr)[i] = v;
    } else if (dt == FA_ADAMW_DTYPE_BF16) {
        reinterpret_cast<__nv_bfloat16 *>(ptr)[i] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<__half *>(ptr)[i] = __float2half_rn(v);
    }
}

__device__ __forceinline__ void load_bf16x8_f32(uint4 v, float out[8]) {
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

__device__ __forceinline__ void load_f16x8_f32(uint4 v, float out[8]) {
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

__device__ __forceinline__ void load_bf16x4_f32(uint2 v, float out[4]) {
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

__device__ __forceinline__ uint2 pack_bf16x4_f32(const float in[4]) {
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

__device__ __forceinline__ void load_f16x4_f32(uint2 v, float out[4]) {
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

__device__ __forceinline__ uint2 pack_f16x4_f32(const float in[4]) {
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

__global__ void adamw_init_master_kernel(int mirror_dtype, uint64_t n, const void *mirror_param, float *master_f32) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        master_f32[i] = load_typed_f32(mirror_param, mirror_dtype, i);
    }
}

__global__ void adamw_sync_mirror_kernel(int mirror_dtype, uint64_t n, const float *master_f32, void *mirror_param) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        store_typed_f32(mirror_param, mirror_dtype, i, master_f32[i]);
    }
}

__global__ void adamw_grad_norm_partial_typed_kernel(
    int grad_dtype,
    uint64_t n,
    const void *grad,
    AdamwDeviceCtrl *ctrl,
    uint64_t partials_offset
) {
    __shared__ double smem[8];
    double acc = 0.0;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double g = static_cast<double>(load_typed_f32(grad, grad_dtype, i));
        acc += g * g;
    }
    acc = warp_reduce_sum_f64(acc);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double total = (lane < 8) ? smem[lane] : 0.0;
        total = warp_reduce_sum_f64(total);
        if (lane == 0) ctrl_partials(ctrl)[partials_offset + blockIdx.x] = total;
    }
}

__device__ __forceinline__ float adamw_elem_update(
    float p_cur,
    float g_raw,
    float &mi_io,
    float &vi_io,
    float scale,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float one_minus_b1,
    float one_minus_b2,
    float eps
) {
    const float g = __fmul_rn(g_raw, scale);
    const float p_decayed = __fmul_rn(p_cur, decay_factor);
    const float mi = __fadd_rn(__fmul_rn(beta1, mi_io), __fmul_rn(one_minus_b1, g));
    const float vi = __fadd_rn(__fmul_rn(beta2, vi_io), __fmul_rn(one_minus_b2, __fmul_rn(g, g)));
    const float denom = __fadd_rn(__fmul_rn(sqrtf(vi), inv_sqrt_bc2), eps);
    const float step = __fmul_rn(step_size, __fdiv_rn(mi, denom));
    mi_io = mi;
    vi_io = vi;
    return __fsub_rn(p_decayed, step);
}

__global__ void adamw_master_param_kernel(
    int mirror_dtype,
    int grad_dtype,
    uint64_t n,
    float *master_f32,
    void *mirror_param,
    const void *grad,
    float *m_f32,
    float *v_f32,
    const AdamwDeviceCtrl *ctrl,
    uint32_t *found_inf_opt,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int use_grad_scale
) {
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
    const float decay_factor = scalars[1];
    const float step_size = scalars[2];
    const float inv_sqrt_bc2 = scalars[3];
    const float one_minus_b1 = __fsub_rn(1.0f, beta1);
    const float one_minus_b2 = __fsub_rn(1.0f, beta2);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g_raw = load_typed_f32(grad, grad_dtype, i);
        if (found_inf_opt && !isfinite(g_raw)) {
            atomicExch(found_inf_opt, 1u);
            continue;
        }
        const float p_cur = master_f32 ? master_f32[i] : load_typed_f32(mirror_param, mirror_dtype, i);
        float mi = m_f32[i], vi = v_f32[i];
        const float p_new = adamw_elem_update(
            p_cur, g_raw, mi, vi, scale, decay_factor, step_size, inv_sqrt_bc2,
            beta1, beta2, one_minus_b1, one_minus_b2, eps);
        m_f32[i] = mi;
        v_f32[i] = vi;
        if (master_f32) master_f32[i] = p_new;
        if (mirror_param && static_cast<const void *>(mirror_param) != static_cast<const void *>(master_f32)) {
            store_typed_f32(mirror_param, mirror_dtype, i, p_new);
        }
    }
}

__device__ __forceinline__ void accum_unscaled_grad(
    float gv,
    float inv_s,
    int compute_norm,
    float &acc_f32,
    bool &thread_bad
) {
    const float u = gv * inv_s;
    if (!isfinite(u)) thread_bad = true;
    if (compute_norm) acc_f32 = fmaf(u, u, acc_f32);
}

__global__ void adamw_grad_norm_multi_typed_kernel(
    uint32_t num_params,
    const FaAdamwParamDesc *__restrict__ descs,
    AdamwDeviceCtrl *ctrl,
    uint32_t *found_inf_opt,
    const float *inv_scale_opt,
    int compute_norm
) {
    const float inv_s = inv_scale_opt ? (*inv_scale_opt) : 1.0f;
    const uint32_t blk = blockIdx.x;
    uint32_t lo = 0, hi = num_params;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (descs[mid].norm_block_offset <= blk) lo = mid;
        else hi = mid;
    }
    const FaAdamwParamDesc d = descs[lo];
    const uint32_t local_blk = blk - d.norm_block_offset;
    if (local_blk >= d.norm_blocks) return;

    __shared__ double smem[8];
    bool thread_bad = false;
    float acc_f32 = 0.0f;
    const uint64_t n = d.n;
    const int dt = d.grad_dtype;

    if (dt == FA_ADAMW_DTYPE_BF16 && ((reinterpret_cast<uintptr_t>(d.grad) & 15ULL) == 0ULL)) {
        const uint64_t n8 = n >> 3;
        const uint4 *g8 = reinterpret_cast<const uint4 *>(d.grad);
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.norm_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n8; i += stride) {
            float gv[8];
            load_bf16x8_f32(g8[i], gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) accum_unscaled_grad(gv[k], inv_s, compute_norm, acc_f32, thread_bad);
        }
        if (local_blk == 0) {
            for (uint64_t i = (n8 << 3) + threadIdx.x; i < n; i += blockDim.x) {
                accum_unscaled_grad(load_typed_f32(d.grad, dt, i), inv_s, compute_norm, acc_f32, thread_bad);
            }
        }
    } else if (dt == FA_ADAMW_DTYPE_F16 && ((reinterpret_cast<uintptr_t>(d.grad) & 15ULL) == 0ULL)) {
        const uint64_t n8 = n >> 3;
        const uint4 *g8 = reinterpret_cast<const uint4 *>(d.grad);
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.norm_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n8; i += stride) {
            float gv[8];
            load_f16x8_f32(g8[i], gv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) accum_unscaled_grad(gv[k], inv_s, compute_norm, acc_f32, thread_bad);
        }
        if (local_blk == 0) {
            for (uint64_t i = (n8 << 3) + threadIdx.x; i < n; i += blockDim.x) {
                accum_unscaled_grad(load_typed_f32(d.grad, dt, i), inv_s, compute_norm, acc_f32, thread_bad);
            }
        }
    } else if (dt == FA_ADAMW_DTYPE_F32 && ((reinterpret_cast<uintptr_t>(d.grad) & 15ULL) == 0ULL)) {
        const uint64_t n4 = n >> 2;
        const float4 *g4 = reinterpret_cast<const float4 *>(d.grad);
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.norm_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float4 v = g4[i];
            accum_unscaled_grad(v.x, inv_s, compute_norm, acc_f32, thread_bad);
            accum_unscaled_grad(v.y, inv_s, compute_norm, acc_f32, thread_bad);
            accum_unscaled_grad(v.z, inv_s, compute_norm, acc_f32, thread_bad);
            accum_unscaled_grad(v.w, inv_s, compute_norm, acc_f32, thread_bad);
        }
        if (local_blk == 0) {
            for (uint64_t i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) {
                accum_unscaled_grad(load_typed_f32(d.grad, dt, i), inv_s, compute_norm, acc_f32, thread_bad);
            }
        }
    } else {
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.norm_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n; i += stride) {
            accum_unscaled_grad(load_typed_f32(d.grad, dt, i), inv_s, compute_norm, acc_f32, thread_bad);
        }
    }

    if (found_inf_opt) {
        if (__any_sync(0xffffffffu, thread_bad) && ((threadIdx.x & 31u) == 0u)) {
            atomicOr(found_inf_opt, 1u);
        }
    }
    if (!compute_norm) return;

    double acc = warp_reduce_sum_f64(static_cast<double>(acc_f32));
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double total = (lane < 8) ? smem[lane] : 0.0;
        total = warp_reduce_sum_f64(total);
        if (lane == 0) ctrl_partials(ctrl)[blk] = total;
    }
}

__global__ void adamw_finalize_and_prepare_kernel(
    AdamwDeviceCtrl *ctrl,
    uint64_t total_partials,
    float max_grad_norm,
    int use_grad_norm,
    const uint32_t *found_inf_opt,
    const float *inv_scale_opt,
    float beta1,
    float beta2,
    float weight_decay
) {
    if (found_inf_opt && *found_inf_opt != 0u) {
        if (threadIdx.x == 0) {
            ctrl->grad_scale = 0.0f;
        }
        return;
    }
    __shared__ double s_clip;
    if (threadIdx.x == 0) s_clip = 1.0;
    if (use_grad_norm) {
        __shared__ double smem[8];
        const double *partials = ctrl_partials(ctrl);
        double acc = 0.0;
        for (uint64_t i = threadIdx.x; i < total_partials; i += blockDim.x) {
            acc += partials[i];
        }
        acc = warp_reduce_sum_f64(acc);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            double total = (lane < 8) ? smem[lane] : 0.0;
            total = warp_reduce_sum_f64(total);
            if (lane == 0) {
                const double norm = sqrt(total);
                const double clip = static_cast<double>(max_grad_norm) / (norm + 1e-6);
                s_clip = (clip < 1.0) ? clip : 1.0;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float inv_s = inv_scale_opt ? (*inv_scale_opt) : 1.0f;
        ctrl->grad_scale = inv_s * static_cast<float>(s_clip);
        const uint64_t next_step = ctrl->step + 1ULL;
        ctrl->step = next_step;
        const float lr = ctrl->lr;
        const double t = static_cast<double>(next_step);
        const double bc1 = 1.0 - pow(static_cast<double>(beta1), t);
        const double bc2 = 1.0 - pow(static_cast<double>(beta2), t);
        ctrl->decay_factor = static_cast<float>(1.0 - static_cast<double>(lr) * static_cast<double>(weight_decay));
        ctrl->step_size = static_cast<float>(static_cast<double>(lr) / bc1);
        ctrl->inv_sqrt_bc2 = static_cast<float>(1.0 / sqrt(bc2));
    }
}

template <bool STREAM>
__device__ __forceinline__ float4 adamw_load_f4(const float4 *p) {
    if constexpr (STREAM) return __ldcs(p);
    else return *p;
}

template <bool STREAM>
__device__ __forceinline__ void adamw_store_f4(float4 *p, float4 v) {
    if constexpr (STREAM) __stcs(p, v);
    else *p = v;
}

template <bool STREAM>
__device__ __forceinline__ uint2 adamw_load_u2(const uint2 *p) {
    if constexpr (STREAM) return __ldcs(p);
    else return *p;
}

template <bool STREAM>
__device__ __forceinline__ float adamw_load_f32(const float *p) {
    if constexpr (STREAM) return __ldcs(p);
    else return *p;
}

template <bool STREAM>
__device__ __forceinline__ void adamw_store_f32(float *p, float v) {
    if constexpr (STREAM) __stcs(p, v);
    else *p = v;
}

template <bool STREAM_STATE>
__global__ void adamw_master_multi_param_kernel(
    uint32_t num_params,
    const FaAdamwParamDesc *__restrict__ descs,
    const AdamwDeviceCtrl *__restrict__ ctrl,
    uint32_t *found_inf_opt,
    float beta1,
    float beta2,
    float eps,
    int use_grad_scale
) {
    if (found_inf_opt && *found_inf_opt != 0u) return;

    const uint32_t blk = blockIdx.x;
    uint32_t lo = 0, hi = num_params;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (descs[mid].upd_block_offset <= blk) lo = mid;
        else hi = mid;
    }
    const FaAdamwParamDesc d = descs[lo];
    const uint32_t local_blk = blk - d.upd_block_offset;
    if (local_blk >= d.upd_blocks) return;

    const float scale = use_grad_scale ? ctrl->grad_scale : 1.0f;
    const float decay_factor = ctrl->decay_factor;
    const float step_size = ctrl->step_size;
    const float inv_sqrt_bc2 = ctrl->inv_sqrt_bc2;
    const float one_minus_b1 = __fsub_rn(1.0f, beta1);
    const float one_minus_b2 = __fsub_rn(1.0f, beta2);

    const uint64_t n = d.n;
    const int mdt = d.mirror_dtype;
    const int gdt = d.grad_dtype;
    float *master = d.master_f32;
    void *mirror = d.mirror_param;
    const void *grad = d.grad;
    float *m_ptr = d.m_f32;
    float *v_ptr = d.v_f32;

    const bool can_vec4 =
        (mdt == gdt) &&
        ((reinterpret_cast<uintptr_t>(m_ptr) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(v_ptr) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(mirror) & 7ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(grad) & 7ULL) == 0ULL) &&
        (!master || ((reinterpret_cast<uintptr_t>(master) & 15ULL) == 0ULL));

    if (can_vec4 && (mdt == FA_ADAMW_DTYPE_BF16 || mdt == FA_ADAMW_DTYPE_F16) && master) {
        const uint64_t n4 = n >> 2;
        float4 *master4 = reinterpret_cast<float4 *>(master);
        float4 *m4 = reinterpret_cast<float4 *>(m_ptr);
        float4 *v4 = reinterpret_cast<float4 *>(v_ptr);
        const uint2 *g4 = reinterpret_cast<const uint2 *>(grad);
        uint2 *mir4 = reinterpret_cast<uint2 *>(mirror);
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.upd_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float gv[4];
            const uint2 g_raw = adamw_load_u2<STREAM_STATE>(&g4[i]);
            if (mdt == FA_ADAMW_DTYPE_BF16) load_bf16x4_f32(g_raw, gv);
            else load_f16x4_f32(g_raw, gv);
            float4 pv = adamw_load_f4<STREAM_STATE>(&master4[i]);
            float4 mv = adamw_load_f4<STREAM_STATE>(&m4[i]);
            float4 vv = adamw_load_f4<STREAM_STATE>(&v4[i]);
            float out_p[4];
            out_p[0] = adamw_elem_update(pv.x, gv[0], mv.x, vv.x, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            out_p[1] = adamw_elem_update(pv.y, gv[1], mv.y, vv.y, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            out_p[2] = adamw_elem_update(pv.z, gv[2], mv.z, vv.z, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            out_p[3] = adamw_elem_update(pv.w, gv[3], mv.w, vv.w, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            adamw_store_f4<STREAM_STATE>(&m4[i], mv);
            adamw_store_f4<STREAM_STATE>(&v4[i], vv);
            adamw_store_f4<STREAM_STATE>(&master4[i], make_float4(out_p[0], out_p[1], out_p[2], out_p[3]));
            // Normal cached store keeps updated BF16/F16 weights resident in L2 for the next step's Tensor Core GEMMs.
            mir4[i] = (mdt == FA_ADAMW_DTYPE_BF16) ? pack_bf16x4_f32(out_p) : pack_f16x4_f32(out_p);
        }
        if (local_blk == 0) {
            for (uint64_t i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) {
                float gv = load_typed_f32(grad, gdt, i);
                float mi = adamw_load_f32<STREAM_STATE>(&m_ptr[i]);
                float vi = adamw_load_f32<STREAM_STATE>(&v_ptr[i]);
                float p_new = adamw_elem_update(
                    adamw_load_f32<STREAM_STATE>(&master[i]), gv, mi, vi,
                    scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
                adamw_store_f32<STREAM_STATE>(&m_ptr[i], mi);
                adamw_store_f32<STREAM_STATE>(&v_ptr[i], vi);
                adamw_store_f32<STREAM_STATE>(&master[i], p_new);
                store_typed_f32(mirror, mdt, i, p_new);
            }
        }
        return;
    }

    if (can_vec4 && mdt == FA_ADAMW_DTYPE_F32 &&
        ((reinterpret_cast<uintptr_t>(mirror) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(grad) & 15ULL) == 0ULL)) {
        const uint64_t n4 = n >> 2;
        float4 *p4 = reinterpret_cast<float4 *>(mirror);
        const float4 *g4 = reinterpret_cast<const float4 *>(grad);
        float4 *m4 = reinterpret_cast<float4 *>(m_ptr);
        float4 *v4 = reinterpret_cast<float4 *>(v_ptr);
        const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.upd_blocks;
        for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float4 pv = p4[i];
            float4 gv = adamw_load_f4<STREAM_STATE>(&g4[i]);
            float4 mv = adamw_load_f4<STREAM_STATE>(&m4[i]);
            float4 vv = adamw_load_f4<STREAM_STATE>(&v4[i]);
            pv.x = adamw_elem_update(pv.x, gv.x, mv.x, vv.x, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            pv.y = adamw_elem_update(pv.y, gv.y, mv.y, vv.y, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            pv.z = adamw_elem_update(pv.z, gv.z, mv.z, vv.z, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            pv.w = adamw_elem_update(pv.w, gv.w, mv.w, vv.w, scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
            adamw_store_f4<STREAM_STATE>(&m4[i], mv);
            adamw_store_f4<STREAM_STATE>(&v4[i], vv);
            p4[i] = pv;
        }
        if (local_blk == 0) {
            for (uint64_t i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) {
                float gv = adamw_load_f32<STREAM_STATE>(&reinterpret_cast<const float *>(grad)[i]);
                float mi = adamw_load_f32<STREAM_STATE>(&m_ptr[i]);
                float vi = adamw_load_f32<STREAM_STATE>(&v_ptr[i]);
                float p_new = adamw_elem_update(
                    reinterpret_cast<float *>(mirror)[i], gv, mi, vi,
                    scale, decay_factor, step_size, inv_sqrt_bc2, beta1, beta2, one_minus_b1, one_minus_b2, eps);
                adamw_store_f32<STREAM_STATE>(&m_ptr[i], mi);
                adamw_store_f32<STREAM_STATE>(&v_ptr[i], vi);
                reinterpret_cast<float *>(mirror)[i] = p_new;
            }
        }
        return;
    }

    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * d.upd_blocks;
    for (uint64_t i = static_cast<uint64_t>(local_blk) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g_raw = (gdt == FA_ADAMW_DTYPE_F32)
            ? adamw_load_f32<STREAM_STATE>(&reinterpret_cast<const float *>(grad)[i])
            : load_typed_f32(grad, gdt, i);
        if (found_inf_opt && !isfinite(g_raw)) {
            atomicExch(found_inf_opt, 1u);
            continue;
        }
        const float p_cur = master
            ? adamw_load_f32<STREAM_STATE>(&master[i])
            : load_typed_f32(mirror, mdt, i);
        float mi = adamw_load_f32<STREAM_STATE>(&m_ptr[i]);
        float vi = adamw_load_f32<STREAM_STATE>(&v_ptr[i]);
        const float p_new = adamw_elem_update(
            p_cur, g_raw, mi, vi, scale, decay_factor, step_size, inv_sqrt_bc2,
            beta1, beta2, one_minus_b1, one_minus_b2, eps);
        adamw_store_f32<STREAM_STATE>(&m_ptr[i], mi);
        adamw_store_f32<STREAM_STATE>(&v_ptr[i], vi);
        if (master) adamw_store_f32<STREAM_STATE>(&master[i], p_new);
        if (mirror && static_cast<const void *>(mirror) != static_cast<const void *>(master)) {
            store_typed_f32(mirror, mdt, i, p_new);
        }
    }
}

} // namespace

extern "C" int fa_cuda_adamw_init_master(
    Context *ctx, int mirror_dtype, uint64_t n, const void *mirror_param, float *master_f32
) {
    if (!ctx || !valid_adamw_dtype(mirror_dtype) || (n && (!mirror_param || !master_f32))) {
        return rt(cudaErrorInvalidValue);
    }
    if (!n) return 0;
    int code = activate(ctx);
    if (code) return code;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 65535));
    adamw_init_master_kernel<<<grid, 256, 0, ctx->stream>>>(mirror_dtype, n, mirror_param, master_f32);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_sync_mirror(
    Context *ctx, int mirror_dtype, uint64_t n, const float *master_f32, void *mirror_param
) {
    if (!ctx || !valid_adamw_dtype(mirror_dtype) || (n && (!master_f32 || !mirror_param))) {
        return rt(cudaErrorInvalidValue);
    }
    if (!n) return 0;
    int code = activate(ctx);
    if (code) return code;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 65535));
    adamw_sync_mirror_kernel<<<grid, 256, 0, ctx->stream>>>(mirror_dtype, n, master_f32, mirror_param);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_grad_norm_partial_typed(
    Context *ctx, int grad_dtype, uint64_t n, const void *grad, void *ctrl, uint64_t partials_offset, uint32_t grid
) {
    if (!ctx || !ctrl || !valid_adamw_dtype(grad_dtype) || (n && !grad) || grid == 0) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    adamw_grad_norm_partial_typed_kernel<<<grid, 256, 0, ctx->stream>>>(
        grad_dtype, n, grad, static_cast<AdamwDeviceCtrl *>(ctrl), partials_offset);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_master_param(
    Context *ctx, int mirror_dtype, int grad_dtype, uint64_t n, float *master_f32, void *mirror_param,
    const void *grad, float *m_f32, float *v_f32, void *ctrl, uint32_t *found_inf_opt,
    float beta1, float beta2, float eps, float weight_decay, int use_grad_scale
) {
    if (!ctx || !ctrl || !valid_adamw_dtype(mirror_dtype) || !valid_adamw_dtype(grad_dtype)) {
        return rt(cudaErrorInvalidValue);
    }
    if (n && (!mirror_param || !grad || !m_f32 || !v_f32 ||
              static_cast<const void *>(mirror_param) == grad ||
              (master_f32 && static_cast<const void *>(master_f32) == grad))) {
        return rt(cudaErrorInvalidValue);
    }
    if (!n) return 0;
    int code = activate(ctx);
    if (code) return code;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 65535));
    adamw_master_param_kernel<<<grid, 256, 0, ctx->stream>>>(
        mirror_dtype, grad_dtype, n, master_f32, mirror_param, grad, m_f32, v_f32,
        static_cast<const AdamwDeviceCtrl *>(ctrl), found_inf_opt, beta1, beta2, eps, weight_decay, use_grad_scale);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_descs_create(Context *ctx, uint32_t capacity, void **out_descs) {
    if (!ctx || !out_descs) return rt(cudaErrorInvalidValue);
    *out_descs = nullptr;
    int code = activate(ctx);
    if (code) return code;
    const size_t count = std::max<uint32_t>(capacity, 1u);
    void *dev = nullptr;
    code = rt(cudaMalloc(&dev, count * sizeof(FaAdamwParamDesc)));
    if (code) return code;
    *out_descs = dev;
    return 0;
}

extern "C" void fa_cuda_adamw_descs_destroy(Context *ctx, void *descs) {
    if (!ctx || !descs) return;
    cudaSetDevice(ctx->device);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(descs);
}

extern "C" int fa_cuda_adamw_descs_upload(
    Context *ctx, uint32_t count, const FaAdamwParamDesc *host_descs, void *dev_descs
) {
    if (!ctx || !dev_descs || (count && !host_descs)) return rt(cudaErrorInvalidValue);
    if (!count) return 0;
    int code = activate(ctx);
    if (code) return code;
    code = rt(cudaMemcpyAsync(
        dev_descs, host_descs, static_cast<size_t>(count) * sizeof(FaAdamwParamDesc),
        cudaMemcpyHostToDevice, ctx->stream));
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    return code;
}

extern "C" int fa_cuda_adamw_grad_norm_multi_typed(
    Context *ctx, uint32_t num_params, const void *dev_descs, uint32_t total_blocks,
    void *ctrl, uint32_t *found_inf_opt, const float *inv_scale_opt, int compute_norm
) {
    if (!ctx || !ctrl || (num_params && !dev_descs)) return rt(cudaErrorInvalidValue);
    if (!num_params || !total_blocks) return 0;
    int code = activate(ctx);
    if (code) return code;
    adamw_grad_norm_multi_typed_kernel<<<total_blocks, 256, 0, ctx->stream>>>(
        num_params, static_cast<const FaAdamwParamDesc *>(dev_descs),
        static_cast<AdamwDeviceCtrl *>(ctrl), found_inf_opt, inv_scale_opt, compute_norm);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_finalize_and_prepare(
    Context *ctx, void *ctrl, uint64_t total_partials, float max_grad_norm, int use_grad_norm,
    const uint32_t *found_inf_opt, const float *inv_scale_opt,
    float beta1, float beta2, float weight_decay
) {
    if (!ctx || !ctrl) return rt(cudaErrorInvalidValue);
    if (use_grad_norm && (!std::isfinite(max_grad_norm) || max_grad_norm <= 0.0f)) {
        return rt(cudaErrorInvalidValue);
    }
    int code = activate(ctx);
    if (code) return code;
    adamw_finalize_and_prepare_kernel<<<1, 256, 0, ctx->stream>>>(
        static_cast<AdamwDeviceCtrl *>(ctrl), total_partials, max_grad_norm, use_grad_norm,
        found_inf_opt, inv_scale_opt, beta1, beta2, weight_decay);
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_master_multi_param(
    Context *ctx, uint32_t num_params, const void *dev_descs, uint32_t total_blocks, void *ctrl,
    uint32_t *found_inf_opt, float beta1, float beta2, float eps, int use_grad_scale
) {
    if (!ctx || !ctrl || (num_params && !dev_descs)) return rt(cudaErrorInvalidValue);
    if (!num_params || !total_blocks) return 0;
    int code = activate(ctx);
    if (code) return code;
    const uint64_t excess_blocks = (total_blocks > num_params)
        ? static_cast<uint64_t>(total_blocks - num_params) : 0ULL;
    // Each non-tail block covers >= 1024 elements (~14 bytes of master+m+v+grad per element).
    const uint64_t est_state_bytes = excess_blocks * 1024ULL * 14ULL;
    // Optimizer state (master+m+v) is touched once per step; stream it whenever it exceeds 1/4 L2
    // so activations and weights stay hot in L2 across forward/backward.
    const size_t l2_thresh = ctx->l2_bytes > 0 ? (ctx->l2_bytes / 4ULL) : (4ULL << 20);
    if (est_state_bytes > l2_thresh) {
        adamw_master_multi_param_kernel<true><<<total_blocks, 256, 0, ctx->stream>>>(
            num_params, static_cast<const FaAdamwParamDesc *>(dev_descs),
            static_cast<const AdamwDeviceCtrl *>(ctrl), found_inf_opt, beta1, beta2, eps, use_grad_scale);
    } else {
        adamw_master_multi_param_kernel<false><<<total_blocks, 256, 0, ctx->stream>>>(
            num_params, static_cast<const FaAdamwParamDesc *>(dev_descs),
            static_cast<const AdamwDeviceCtrl *>(ctrl), found_inf_opt, beta1, beta2, eps, use_grad_scale);
    }
    return rt(cudaGetLastError());
}

extern "C" int fa_cuda_adamw_read_step(Context *ctx, void *ctrl, uint64_t *out_step) {
    if (!ctx || !ctrl || !out_step) return rt(cudaErrorInvalidValue);
    int code = activate(ctx);
    if (code) return code;
    uint64_t host_step = 0ULL;
    code = rt(cudaMemcpyAsync(
        &host_step,
        &static_cast<const AdamwDeviceCtrl *>(ctrl)->step,
        sizeof(uint64_t),
        cudaMemcpyDeviceToHost,
        ctx->stream));
    if (!code) code = rt(cudaStreamSynchronize(ctx->stream));
    if (code) return code;
    *out_step = host_step;
    return 0;
}
