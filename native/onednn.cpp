#include "conv.h"
#include "conv2d.h"
#include <oneapi/dnnl/dnnl.hpp>
#include <omp.h>
#include <cstring>
#include <memory>
#include <new>

#if DNNL_CPU_THREADING_RUNTIME != DNNL_RUNTIME_OMP
#error "This adapter requires an OpenMP oneDNN CPU build"
#endif

using namespace dnnl;

// OpenMP ICVs belong to the calling task. Restore them so a plan does not
// change the caller's thread policy or the neighboring oneMKL operation.
struct Threads {
    int previous, dynamic;
    explicit Threads(int n) : previous(omp_get_max_threads()), dynamic(omp_get_dynamic()) {
        omp_set_dynamic(0);
        omp_set_num_threads(n);
    }
    ~Threads() { omp_set_num_threads(previous); omp_set_dynamic(dynamic); }
};

struct ConvPlan {
    int threads;
    engine cpu;
    stream queue;
    primitive_desc_base pd;
    primitive conv;
    memory user_src, user_dst, src, dst, weights, bias, scratch;
    reorder input_reorder, output_reorder;
    bool reorder_input = false, reorder_output = false, has_bias = false;
    size_t workspace_bytes = 0;
    size_t parameter_bytes = 0;
    const char *implementation = nullptr;
    explicit ConvPlan(int n) : threads(n), cpu(engine::kind::cpu, 0), queue(cpu) {}
};

static void execute(const primitive &op, const stream &queue, int count, const dnnl_exec_arg_t *args) {
    error::wrap_c_api(dnnl_primitive_execute(op.get(), queue.get(), count, args), "execute primitive");
}

static int create_conv(const memory::dims &xdims, const memory::dims &ydims,
                       const memory::dims &wdims, memory::format_tag data_format,
                       memory::format_tag weights_format, const memory::dims &strides,
                       const memory::dims &dilations, const memory::dims &pad_l,
                       const memory::dims &pad_r, bool transposed, const float *weights,
                       const float *bias, int relu, int threads, void **out) noexcept {
    try {
        Threads policy(threads);
        auto p = std::make_unique<ConvPlan>(threads);
        const auto fp32 = memory::data_type::f32;
        const auto any = memory::format_tag::any;
        const auto plain_src = memory::desc(xdims, fp32, data_format);
        const auto plain_dst = memory::desc(ydims, fp32, data_format);
        const auto plain_weights = memory::desc(wdims, fp32, weights_format);
        const auto bias_desc = bias ? memory::desc({ydims[1]}, fp32, memory::format_tag::x) : memory::desc();
        primitive_attr attr;
        attr.set_scratchpad_mode(scratchpad_mode::user);
        attr.set_fpmath_mode(fpmath_mode::strict);
        if (relu) {
            post_ops ops;
            ops.append_eltwise(algorithm::eltwise_relu, 0.0f, 0.0f);
            attr.set_post_ops(ops);
        }
        const auto src_any = memory::desc(xdims, fp32, any);
        const auto dst_any = memory::desc(ydims, fp32, any);
        const auto weights_any = memory::desc(wdims, fp32, any);
        if (transposed) {
            auto pd = deconvolution_forward::primitive_desc(p->cpu,prop_kind::forward_inference,
                algorithm::deconvolution_direct,src_any,weights_any,bias_desc,dst_any,
                strides,dilations,pad_l,pad_r,attr);
            p->pd = pd; p->conv = deconvolution_forward(pd);
        } else {
            auto pd = convolution_forward::primitive_desc(p->cpu,prop_kind::forward_inference,
                algorithm::convolution_direct,src_any,weights_any,bias_desc,dst_any,
                strides,dilations,pad_l,pad_r,attr);
            p->pd = pd; p->conv = convolution_forward(pd);
        }
        p->user_src = memory(plain_src, p->cpu, DNNL_MEMORY_NONE);
        p->user_dst = memory(plain_dst, p->cpu, DNNL_MEMORY_NONE);
        p->reorder_input = p->pd.src_desc() != plain_src;
        p->reorder_output = p->pd.dst_desc() != plain_dst;
        p->src = p->reorder_input ? memory(p->pd.src_desc(), p->cpu) : p->user_src;
        p->dst = p->reorder_output ? memory(p->pd.dst_desc(), p->cpu) : p->user_dst;
        if (p->reorder_input) {
            p->input_reorder = reorder(p->user_src, p->src);
            p->workspace_bytes += p->pd.src_desc().get_size();
        }
        if (p->reorder_output) {
            p->output_reorder = reorder(p->dst, p->user_dst);
            p->workspace_bytes += p->pd.dst_desc().get_size();
        }
        p->scratch = memory(p->pd.scratchpad_desc(), p->cpu);
        p->workspace_bytes += p->pd.scratchpad_desc().get_size();
        p->weights = memory(p->pd.weights_desc(), p->cpu);
        auto source_weights = memory(plain_weights, p->cpu, const_cast<float *>(weights));
        auto pack = reorder(source_weights, p->weights);
        const dnnl_exec_arg_t pack_args[] = {{DNNL_ARG_FROM, source_weights.get()}, {DNNL_ARG_TO, p->weights.get()}};
        execute(pack, p->queue, 2, pack_args);
        p->has_bias = bias != nullptr;
        if (bias) {
            p->bias = memory(bias_desc, p->cpu);
            std::memcpy(p->bias.get_data_handle(), bias, (size_t)ydims[1]*sizeof(float));
        }
        p->queue.wait();
        p->parameter_bytes = p->pd.weights_desc().get_size() + (bias ? p->pd.weights_desc(1).get_size() : 0);
        p->implementation = p->pd.impl_info_str();
        *out = p.release();
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" int fa_onednn_conv_run(ConvPlan *p, const float *input, float *output) noexcept {
    try {
        Threads policy(p->threads);
        p->user_src.set_data_handle(const_cast<float *>(input));
        p->user_dst.set_data_handle(output);
        if (p->reorder_input) {
            const dnnl_exec_arg_t args[] = {{DNNL_ARG_FROM, p->user_src.get()}, {DNNL_ARG_TO, p->src.get()}};
            execute(p->input_reorder, p->queue, 2, args);
        }
        const dnnl_exec_arg_t args[] = {{DNNL_ARG_SRC, p->src.get()}, {DNNL_ARG_WEIGHTS, p->weights.get()},
            {DNNL_ARG_DST, p->dst.get()}, {DNNL_ARG_SCRATCHPAD, p->scratch.get()}, {DNNL_ARG_BIAS, p->bias.get(true)}};
        execute(p->conv, p->queue, p->has_bias ? 5 : 4, args);
        if (p->reorder_output) {
            const dnnl_exec_arg_t args[] = {{DNNL_ARG_FROM, p->dst.get()}, {DNNL_ARG_TO, p->user_dst.get()}};
            execute(p->output_reorder, p->queue, 2, args);
        }
        p->queue.wait();
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}
extern "C" void fa_onednn_conv_info(ConvPlan *p, size_t *workspace, size_t *weights, const char **impl) noexcept {
    *workspace = p->workspace_bytes;
    *weights = p->parameter_bytes;
    *impl = p->implementation;
}
extern "C" void fa_onednn_conv_destroy(ConvPlan *p) noexcept { delete p; }

extern "C" int fa_onednn_conv_create(ConvDims s, const float *weights, const float *bias,
                                      int relu, int threads, void **out) noexcept {
    try {
    const memory::dims wdims = s.groups==1 ? memory::dims{s.out_channels,s.in_channels,s.kernel}
        : memory::dims{s.groups,s.out_channels/s.groups,s.in_channels/s.groups,s.kernel};
    return create_conv({s.batch,s.in_channels,s.input_len},{s.batch,s.out_channels,s.output_len},
        wdims,memory::format_tag::ncw,s.groups==1 ? memory::format_tag::oiw : memory::format_tag::goiw,
        {s.stride},{s.dilation-1},{s.padding},{s.padding},false,weights,bias,relu,threads,out);
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}
extern "C" int fa_onednn_conv2d_create(Conv2dDims s, const float *weights, const float *bias,
                                        int relu, int threads, void **out) noexcept {
    try {
    const memory::dims wdims = s.groups==1 ? memory::dims{s.out_channels,s.in_channels,s.kh,s.kw}
        : memory::dims{s.groups,s.out_channels/s.groups,s.in_channels/s.groups,s.kh,s.kw};
    const auto format = s.transposed ? (s.groups==1 ? memory::format_tag::iohw : memory::format_tag::giohw)
        : (s.groups==1 ? memory::format_tag::oihw : memory::format_tag::goihw);
    return create_conv({s.batch,s.in_channels,s.ih,s.iw},{s.batch,s.out_channels,s.oh,s.ow},
        wdims,memory::format_tag::nchw,format,{s.sh,s.sw},{s.dh-1,s.dw-1},
        {s.ph,s.pw},{s.ph-s.oph,s.pw-s.opw},s.transposed!=0,weights,bias,relu,threads,out);
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

// ---------- A5: CPU ISA / BF16 query, Matmul/Bmm (F32/BF16), Trainable BF16 Conv ----------

extern "C" int fa_onednn_bf16_support() noexcept {
    const unsigned int isa = static_cast<unsigned int>(dnnl_get_effective_cpu_isa());
    const unsigned int amx = static_cast<unsigned int>(dnnl_cpu_isa_avx512_core_amx);
    const unsigned int avx512_bf16 = static_cast<unsigned int>(dnnl_cpu_isa_avx512_core_bf16);
    const unsigned int avx2_vnni_2 = static_cast<unsigned int>(dnnl_cpu_isa_avx2_vnni_2);
    const unsigned int avx512 = static_cast<unsigned int>(dnnl_cpu_isa_avx512_core);
    if ((isa & amx) == amx) return 4;
    if ((isa & avx512_bf16) == avx512_bf16) return 3;
    if ((isa & avx2_vnni_2) == avx2_vnni_2) return 2;
    if ((isa & avx512) == avx512) return 1;
    return 0;
}

extern "C" const char *fa_onednn_cpu_isa_name() noexcept {
    const dnnl_cpu_isa_t raw = dnnl_get_effective_cpu_isa();
    const unsigned int isa = static_cast<unsigned int>(raw);
    if ((isa & 0x22fffu) == 0x22fffu) return "avx10_2_512_amx_2";
    if ((isa & 0x201ffu) == 0x201ffu) return "avx10_2_512";
    switch (raw) {
        case dnnl_cpu_isa_avx512_core_amx_fp16: return "avx512_core_amx_fp16";
        case dnnl_cpu_isa_avx512_core_amx: return "avx512_core_amx";
        case dnnl_cpu_isa_avx512_core_fp16: return "avx512_core_fp16";
        case dnnl_cpu_isa_avx512_core_bf16: return "avx512_core_bf16";
        case dnnl_cpu_isa_avx512_core_vnni: return "avx512_core_vnni";
        case dnnl_cpu_isa_avx512_core: return "avx512_core";
        case dnnl_cpu_isa_avx2_vnni_2: return "avx2_vnni_2";
        case dnnl_cpu_isa_avx2_vnni: return "avx2_vnni";
        case dnnl_cpu_isa_avx2: return "avx2";
        case dnnl_cpu_isa_avx: return "avx";
        case dnnl_cpu_isa_sse41: return "sse41";
        case dnnl_cpu_isa_default: return "default";
        default: return "unknown";
    }
}

struct FaOnednnMatmulDesc {
    int64_t batch, m, n, k;
    int64_t sa_b, sa_m, sa_k;
    int64_t sb_b, sb_k, sb_n;
    int64_t sc_b, sc_m, sc_n;
    int32_t a_dtype, b_dtype, c_dtype;
    int32_t accumulate;
    int32_t threads;
};
static_assert(sizeof(FaOnednnMatmulDesc) == 128, "FaOnednnMatmulDesc ABI mismatch");

struct MatmulPlan {
    int threads;
    engine cpu;
    stream queue;
    primitive prim;
    memory src, weights, dst, scratch;
    size_t workspace_bytes = 0;
    const char *implementation = nullptr;
    explicit MatmulPlan(int n) : threads(n), cpu(engine::kind::cpu, 0), queue(cpu) {}
};

static bool to_onednn_dt(int32_t code, memory::data_type &out) noexcept {
    if (code == 0) {
        out = memory::data_type::f32;
        return true;
    }
    if (code == 1) {
        out = memory::data_type::bf16;
        return true;
    }
    return false;
}

static int64_t unit_axis_safe_stride(int64_t d1, int64_t s1, int64_t d2, int64_t s2) noexcept {
    int64_t bound = 1;
    if (d1 > 0 && s1 > 0) {
        int64_t p = d1 * s1;
        if (p > bound) bound = p;
    }
    if (d2 > 0 && s2 > 0) {
        int64_t p = d2 * s2;
        if (p > bound) bound = p;
    }
    return bound;
}

static bool normalize_matrix_md(int64_t batch, int64_t d0, int64_t d1,
                                int64_t sb, int64_t s0, int64_t s1,
                                bool allow_bcast_batch, memory::data_type dt,
                                memory::desc &out_md) noexcept {
    if (d0 <= 0 || d1 <= 0 || sb < 0 || s0 < 0 || s1 < 0) return false;
    if ((d0 > 1 && s0 == 0) || (d1 > 1 && s1 == 0)) return false;
    if (s0 == 0 && s1 == 0) {
        s0 = 1;
        s1 = 1;
    } else if (s0 == 0) {
        s0 = d1 * s1;
    } else if (s1 == 0) {
        s1 = d0 * s0;
    }
    if (batch == 1) {
        out_md = memory::desc({d0, d1}, dt, {s0, s1});
        return true;
    }
    int64_t eff_b = batch;
    if (sb == 0) {
        if (!allow_bcast_batch) return false;
        eff_b = 1;
        sb = unit_axis_safe_stride(d0, s0, d1, s1);
    }
    out_md = memory::desc({eff_b, d0, d1}, dt, {sb, s0, s1});
    return true;
}

extern "C" int fa_onednn_matmul_create(const FaOnednnMatmulDesc *desc, void **out) noexcept {
    try {
        if (!desc || !out || desc->threads <= 0 || desc->batch <= 0 ||
            desc->m <= 0 || desc->n <= 0 || desc->k <= 0) {
            return dnnl_invalid_arguments;
        }
        *out = nullptr;
        memory::data_type dt_a, dt_b, dt_c;
        if (!to_onednn_dt(desc->a_dtype, dt_a) || !to_onednn_dt(desc->b_dtype, dt_b) ||
            !to_onednn_dt(desc->c_dtype, dt_c)) {
            return dnnl_invalid_arguments;
        }
        memory::desc md_a, md_b, md_c;
        if (!normalize_matrix_md(desc->batch, desc->m, desc->k, desc->sa_b, desc->sa_m, desc->sa_k, true, dt_a, md_a) ||
            !normalize_matrix_md(desc->batch, desc->k, desc->n, desc->sb_b, desc->sb_k, desc->sb_n, true, dt_b, md_b) ||
            !normalize_matrix_md(desc->batch, desc->m, desc->n, desc->sc_b, desc->sc_m, desc->sc_n, false, dt_c, md_c)) {
            return dnnl_invalid_arguments;
        }
        Threads policy(desc->threads);
        auto p = std::make_unique<MatmulPlan>(desc->threads);
        primitive_attr attr;
        attr.set_scratchpad_mode(scratchpad_mode::user);
        attr.set_fpmath_mode(fpmath_mode::strict);
        if (desc->accumulate != 0) {
            post_ops ops;
            ops.append_sum(1.0f);
            attr.set_post_ops(ops);
        }
        auto pd = matmul::primitive_desc(p->cpu, md_a, md_b, md_c, attr);
        p->prim = matmul(pd);
        p->src = memory(md_a, p->cpu, DNNL_MEMORY_NONE);
        p->weights = memory(md_b, p->cpu, DNNL_MEMORY_NONE);
        p->dst = memory(md_c, p->cpu, DNNL_MEMORY_NONE);
        p->scratch = memory(pd.scratchpad_desc(), p->cpu);
        p->workspace_bytes = pd.scratchpad_desc().get_size();
        p->implementation = pd.impl_info_str();
        *out = p.release();
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" int fa_onednn_matmul_run(MatmulPlan *p, const void *a, const void *b, void *c) noexcept {
    try {
        if (!p || !a || !b || !c) return dnnl_invalid_arguments;
        Threads policy(p->threads);
        p->src.set_data_handle(const_cast<void *>(a));
        p->weights.set_data_handle(const_cast<void *>(b));
        p->dst.set_data_handle(c);
        const dnnl_exec_arg_t args[] = {
            {DNNL_ARG_SRC, p->src.get()},
            {DNNL_ARG_WEIGHTS, p->weights.get()},
            {DNNL_ARG_DST, p->dst.get()},
            {DNNL_ARG_SCRATCHPAD, p->scratch.get()},
        };
        execute(p->prim, p->queue, 4, args);
        p->queue.wait();
        p->src.set_data_handle(DNNL_MEMORY_NONE);
        p->weights.set_data_handle(DNNL_MEMORY_NONE);
        p->dst.set_data_handle(DNNL_MEMORY_NONE);
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" void fa_onednn_matmul_info(MatmulPlan *p, size_t *workspace, const char **impl) noexcept {
    *workspace = p->workspace_bytes;
    *impl = p->implementation;
}

extern "C" void fa_onednn_matmul_destroy(MatmulPlan *p) noexcept { delete p; }

struct TrainConvPlan {
    int threads;
    int arg0, arg1, arg_out;
    bool reorder_in0 = false, reorder_in1 = false, reorder_out = false, has_bias = false;
    engine cpu;
    stream queue;
    primitive prim;
    reorder r_in0, r_in1, r_out;
    memory user_in0, user_in1, user_out, in0, in1, out_mem, bias, scratch;
    size_t workspace_bytes = 0;
    const char *implementation = nullptr;
    explicit TrainConvPlan(int n) : threads(n), cpu(engine::kind::cpu, 0), queue(cpu) {}
};

static int create_bf16_train_conv(
    const memory::dims &xdims, const memory::dims &ydims, const memory::dims &wdims,
    memory::format_tag data_format, memory::format_tag weights_format,
    const memory::dims &strides, const memory::dims &dilations,
    const memory::dims &pad_l, const memory::dims &pad_r,
    bool transposed, int kind, bool has_bias, int threads, void **out
) noexcept {
    try {
        if (threads <= 0 || !out || kind < 0 || kind > 2) return dnnl_invalid_arguments;
        if (has_bias && kind != 0) return dnnl_invalid_arguments;
        *out = nullptr;
        Threads policy(threads);
        auto p = std::make_unique<TrainConvPlan>(threads);
        const auto bf16 = memory::data_type::bf16;
        const auto any = memory::format_tag::any;
        const auto plain_src = memory::desc(xdims, bf16, data_format);
        const auto plain_dst = memory::desc(ydims, bf16, data_format);
        const auto plain_weights = memory::desc(wdims, bf16, weights_format);
        const auto bias_md = has_bias ? memory::desc({ydims[1]}, bf16, memory::format_tag::x) : memory::desc();
        const auto src_any = memory::desc(xdims, bf16, any);
        const auto dst_any = memory::desc(ydims, bf16, any);
        const auto weights_any = memory::desc(wdims, bf16, any);

        primitive_attr attr;
        attr.set_scratchpad_mode(scratchpad_mode::user);
        attr.set_fpmath_mode(fpmath_mode::strict);

        primitive_desc_base pd;
        memory::desc md_in0_plain, md_in1_plain, md_out_plain;
        memory::desc md_in0_target, md_in1_target, md_out_target;

        if (transposed) {
            auto fwd_pd = deconvolution_forward::primitive_desc(
                p->cpu, kind == 0 ? prop_kind::forward_inference : prop_kind::forward_training,
                algorithm::deconvolution_direct, src_any, weights_any, bias_md, dst_any,
                strides, dilations, pad_l, pad_r, attr);
            if (kind == 0) {
                pd = fwd_pd;
                p->prim = deconvolution_forward(fwd_pd);
                p->arg0 = DNNL_ARG_SRC;
                p->arg1 = DNNL_ARG_WEIGHTS;
                p->arg_out = DNNL_ARG_DST;
                md_in0_plain = plain_src;
                md_in1_plain = plain_weights;
                md_out_plain = plain_dst;
                md_in0_target = fwd_pd.src_desc();
                md_in1_target = fwd_pd.weights_desc();
                md_out_target = fwd_pd.dst_desc();
            } else if (kind == 1) {
                auto bwd_pd = deconvolution_backward_data::primitive_desc(
                    p->cpu, algorithm::deconvolution_direct, src_any, weights_any, dst_any,
                    strides, dilations, pad_l, pad_r, fwd_pd, attr);
                pd = bwd_pd;
                p->prim = deconvolution_backward_data(bwd_pd);
                p->arg0 = DNNL_ARG_DIFF_DST;
                p->arg1 = DNNL_ARG_WEIGHTS;
                p->arg_out = DNNL_ARG_DIFF_SRC;
                md_in0_plain = plain_dst;
                md_in1_plain = plain_weights;
                md_out_plain = plain_src;
                md_in0_target = bwd_pd.diff_dst_desc();
                md_in1_target = bwd_pd.weights_desc();
                md_out_target = bwd_pd.diff_src_desc();
            } else {
                auto bwd_pd = deconvolution_backward_weights::primitive_desc(
                    p->cpu, algorithm::deconvolution_direct, src_any, weights_any, dst_any,
                    strides, dilations, pad_l, pad_r, fwd_pd, attr);
                pd = bwd_pd;
                p->prim = deconvolution_backward_weights(bwd_pd);
                p->arg0 = DNNL_ARG_SRC;
                p->arg1 = DNNL_ARG_DIFF_DST;
                p->arg_out = DNNL_ARG_DIFF_WEIGHTS;
                md_in0_plain = plain_src;
                md_in1_plain = plain_dst;
                md_out_plain = plain_weights;
                md_in0_target = bwd_pd.src_desc();
                md_in1_target = bwd_pd.diff_dst_desc();
                md_out_target = bwd_pd.diff_weights_desc();
            }
        } else {
            auto fwd_pd = convolution_forward::primitive_desc(
                p->cpu, kind == 0 ? prop_kind::forward_inference : prop_kind::forward_training,
                algorithm::convolution_direct, src_any, weights_any, bias_md, dst_any,
                strides, dilations, pad_l, pad_r, attr);
            if (kind == 0) {
                pd = fwd_pd;
                p->prim = convolution_forward(fwd_pd);
                p->arg0 = DNNL_ARG_SRC;
                p->arg1 = DNNL_ARG_WEIGHTS;
                p->arg_out = DNNL_ARG_DST;
                md_in0_plain = plain_src;
                md_in1_plain = plain_weights;
                md_out_plain = plain_dst;
                md_in0_target = fwd_pd.src_desc();
                md_in1_target = fwd_pd.weights_desc();
                md_out_target = fwd_pd.dst_desc();
            } else if (kind == 1) {
                auto bwd_pd = convolution_backward_data::primitive_desc(
                    p->cpu, algorithm::convolution_direct, src_any, weights_any, dst_any,
                    strides, dilations, pad_l, pad_r, fwd_pd, attr);
                pd = bwd_pd;
                p->prim = convolution_backward_data(bwd_pd);
                p->arg0 = DNNL_ARG_DIFF_DST;
                p->arg1 = DNNL_ARG_WEIGHTS;
                p->arg_out = DNNL_ARG_DIFF_SRC;
                md_in0_plain = plain_dst;
                md_in1_plain = plain_weights;
                md_out_plain = plain_src;
                md_in0_target = bwd_pd.diff_dst_desc();
                md_in1_target = bwd_pd.weights_desc();
                md_out_target = bwd_pd.diff_src_desc();
            } else {
                auto bwd_pd = convolution_backward_weights::primitive_desc(
                    p->cpu, algorithm::convolution_direct, src_any, weights_any, dst_any,
                    strides, dilations, pad_l, pad_r, fwd_pd, attr);
                pd = bwd_pd;
                p->prim = convolution_backward_weights(bwd_pd);
                p->arg0 = DNNL_ARG_SRC;
                p->arg1 = DNNL_ARG_DIFF_DST;
                p->arg_out = DNNL_ARG_DIFF_WEIGHTS;
                md_in0_plain = plain_src;
                md_in1_plain = plain_dst;
                md_out_plain = plain_weights;
                md_in0_target = bwd_pd.src_desc();
                md_in1_target = bwd_pd.diff_dst_desc();
                md_out_target = bwd_pd.diff_weights_desc();
            }
        }

        p->user_in0 = memory(md_in0_plain, p->cpu, DNNL_MEMORY_NONE);
        p->user_in1 = memory(md_in1_plain, p->cpu, DNNL_MEMORY_NONE);
        p->user_out = memory(md_out_plain, p->cpu, DNNL_MEMORY_NONE);
        p->reorder_in0 = md_in0_target != md_in0_plain;
        p->reorder_in1 = md_in1_target != md_in1_plain;
        p->reorder_out = md_out_target != md_out_plain;
        p->in0 = p->reorder_in0 ? memory(md_in0_target, p->cpu) : p->user_in0;
        p->in1 = p->reorder_in1 ? memory(md_in1_target, p->cpu) : p->user_in1;
        p->out_mem = p->reorder_out ? memory(md_out_target, p->cpu) : p->user_out;
        if (p->reorder_in0) {
            p->r_in0 = reorder(p->user_in0, p->in0);
            p->workspace_bytes += md_in0_target.get_size();
        }
        if (p->reorder_in1) {
            p->r_in1 = reorder(p->user_in1, p->in1);
            p->workspace_bytes += md_in1_target.get_size();
        }
        if (p->reorder_out) {
            p->r_out = reorder(p->out_mem, p->user_out);
            p->workspace_bytes += md_out_target.get_size();
        }
        p->has_bias = has_bias;
        if (has_bias) {
            p->bias = memory(bias_md, p->cpu, DNNL_MEMORY_NONE);
        }
        p->scratch = memory(pd.scratchpad_desc(), p->cpu);
        p->workspace_bytes += pd.scratchpad_desc().get_size();
        p->implementation = pd.impl_info_str();
        *out = p.release();
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" int fa_onednn_bf16_conv1d_create(
    ConvDims s, int transposed, int output_padding, int kind, int has_bias, int threads, void **out
) noexcept {
    try {
        const memory::dims wdims = s.groups == 1
            ? memory::dims{s.out_channels, s.in_channels, s.kernel}
            : memory::dims{s.groups, s.out_channels / s.groups, s.in_channels / s.groups, s.kernel};
        const auto wfmt = transposed
            ? (s.groups == 1 ? memory::format_tag::bac : memory::format_tag::acbd)
            : (s.groups == 1 ? memory::format_tag::oiw : memory::format_tag::goiw);
        const int pad_r = transposed ? (s.padding - output_padding) : s.padding;
        return create_bf16_train_conv(
            {s.batch, s.in_channels, s.input_len},
            {s.batch, s.out_channels, s.output_len},
            wdims, memory::format_tag::ncw, wfmt,
            {s.stride}, {s.dilation - 1}, {s.padding}, {pad_r},
            transposed != 0, kind, has_bias != 0, threads, out);
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" int fa_onednn_bf16_conv2d_create(
    Conv2dDims s, int kind, int has_bias, int threads, void **out
) noexcept {
    try {
        const memory::dims wdims = s.groups == 1
            ? memory::dims{s.out_channels, s.in_channels, s.kh, s.kw}
            : memory::dims{s.groups, s.out_channels / s.groups, s.in_channels / s.groups, s.kh, s.kw};
        const auto wfmt = s.transposed
            ? (s.groups == 1 ? memory::format_tag::iohw : memory::format_tag::giohw)
            : (s.groups == 1 ? memory::format_tag::oihw : memory::format_tag::goihw);
        return create_bf16_train_conv(
            {s.batch, s.in_channels, s.ih, s.iw},
            {s.batch, s.out_channels, s.oh, s.ow},
            wdims, memory::format_tag::nchw, wfmt,
            {s.sh, s.sw}, {s.dh - 1, s.dw - 1}, {s.ph, s.pw}, {s.ph - s.oph, s.pw - s.opw},
            s.transposed != 0, kind, has_bias != 0, threads, out);
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" int fa_onednn_bf16_conv_run(
    TrainConvPlan *p, const uint16_t *a, const uint16_t *b, const uint16_t *bias, uint16_t *out
) noexcept {
    try {
        if (!p || !a || !b || !out || (p->has_bias && !bias)) return dnnl_invalid_arguments;
        Threads policy(p->threads);
        p->user_in0.set_data_handle(const_cast<uint16_t *>(a));
        p->user_in1.set_data_handle(const_cast<uint16_t *>(b));
        p->user_out.set_data_handle(out);
        if (p->reorder_in0) {
            const dnnl_exec_arg_t args[] = {{DNNL_ARG_FROM, p->user_in0.get()}, {DNNL_ARG_TO, p->in0.get()}};
            execute(p->r_in0, p->queue, 2, args);
        }
        if (p->reorder_in1) {
            const dnnl_exec_arg_t args[] = {{DNNL_ARG_FROM, p->user_in1.get()}, {DNNL_ARG_TO, p->in1.get()}};
            execute(p->r_in1, p->queue, 2, args);
        }
        if (p->has_bias) {
            p->bias.set_data_handle(const_cast<uint16_t *>(bias));
        }
        const dnnl_exec_arg_t args[] = {
            {p->arg0, p->in0.get()},
            {p->arg1, p->in1.get()},
            {p->arg_out, p->out_mem.get()},
            {DNNL_ARG_SCRATCHPAD, p->scratch.get()},
            {DNNL_ARG_BIAS, p->bias.get(true)},
        };
        execute(p->prim, p->queue, p->has_bias ? 5 : 4, args);
        if (p->reorder_out) {
            const dnnl_exec_arg_t rargs[] = {{DNNL_ARG_FROM, p->out_mem.get()}, {DNNL_ARG_TO, p->user_out.get()}};
            execute(p->r_out, p->queue, 2, rargs);
        }
        p->queue.wait();
        p->user_in0.set_data_handle(DNNL_MEMORY_NONE);
        p->user_in1.set_data_handle(DNNL_MEMORY_NONE);
        p->user_out.set_data_handle(DNNL_MEMORY_NONE);
        if (p->has_bias) p->bias.set_data_handle(DNNL_MEMORY_NONE);
        return dnnl_success;
    } catch (const error &e) { return e.status; }
      catch (const std::bad_alloc &) { return dnnl_out_of_memory; }
      catch (...) { return dnnl_runtime_error; }
}

extern "C" void fa_onednn_bf16_conv_info(TrainConvPlan *p, size_t *workspace, const char **impl) noexcept {
    *workspace = p->workspace_bytes;
    *impl = p->implementation;
}

extern "C" void fa_onednn_bf16_conv_destroy(TrainConvPlan *p) noexcept { delete p; }
