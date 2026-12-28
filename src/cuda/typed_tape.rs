//! Real, mixed-precision and Complex64 CUDA execution over the shared autograd `Core`,
//! with native BF16/FP16 Tensor Core `Matmul`/`Bmm`/`Conv`/`Sdpa` and vectorized BF16/FP16
//! `Norm`/`Unary`/`Binary`/`SwiGLU`/`BiasSiLU`, 128-bit vectorized `Cast`, preallocated
//! zero-hot-allocation FP32 conversion scratch for remaining ops, zero-sync `GradScaler`,
//! and single-launch CUDA Graph capture/replay.

#[cfg(feature = "cudnn")]
use super::cudnn_tc::{
    ConvEpilogue, ConvGraphOp, ConvLayout, CudnnTcConvDesc, CudnnTcConvPlan, detect_conv_layout,
};
#[cfg(feature = "cudnn")]
use super::tape::{
    fa_cuda_nvrtc_available, fa_cuda_nvrtc_compile, fa_cuda_nvrtc_destroy, fa_cuda_nvrtc_launch,
};
use super::{
    Bf16SdpaStrides, CublasLtDesc, CublasLtMatmulPlan, Cuda, DeviceTensor, DeviceTypedTensor,
    DeviceTypedView, DeviceTypedViewMut, MatmulEpilogue,
    cast::dtype_code,
    mixed::{
        allow_nondeterministic_sdpa, fa_cuda_sdpa_bf16_bwd_dkdv, fa_cuda_sdpa_bf16_bwd_dq,
        fa_cuda_sdpa_bf16_bwd_fused, fa_cuda_sdpa_bf16_bwd_prep, fa_cuda_sdpa_bf16_copy_or_acc,
        fa_cuda_sdpa_bf16_fwd, fa_cuda_sdpa_bf16_prepare, fa_cuda_sdpa_f16_bwd_dkdv,
        fa_cuda_sdpa_f16_bwd_dq, fa_cuda_sdpa_f16_bwd_fused, fa_cuda_sdpa_f16_bwd_prep,
        fa_cuda_sdpa_f16_copy_or_acc, fa_cuda_sdpa_f16_fwd, fa_cuda_sdpa_f16_prepare,
    },
    sdpa_masked::{
        DeviceMaskInput, NativeMaskedSdpaStrides, build_mask_desc, fa_cuda_sdpa_masked_bwd,
        fa_cuda_sdpa_masked_fwd, fa_cuda_sdpa_masked_prepare, offset_const_ptr, offset_mut_ptr,
        sdpa_dtype_code,
    },
    tape::{Backward as F32Backward, CudaFusedPlan, Forward as F32Forward, Gpu},
};
#[cfg(feature = "cudnn")]
use crate::autograd::Kind;
use crate::autograd::{
    Binding, Operation, PrepareOptions, Program, Seed, Value,
    backend::{
        Backend, GRAPH_RES_BLAS_WORKSPACE, GRAPH_RES_REDUCE_SCRATCH, GRAPH_RES_SERIAL, PlanMemory,
        Read, Write,
    },
    engine::{Core, PeepholeEdge, PeepholeRewrite},
};
use crate::{
    Bf16Tensor, BinaryOp, BinaryOperand, CastSpec, ComplexBinaryOp, DType, F16Tensor, GradientMode,
    Layout, NormKind, PrecisionPolicy, Result, RopeLayout, SdpaMask, SdpaSpec, Shape, Shared,
    StorageId, Tensor, UnaryOp,
    bmm::{build_backward_desc as bmm_backward_desc, build_forward_desc as bmm_forward_desc},
    cuda::{self, check, nonnull},
    error::invalid,
    f32_to_bf16, f32_to_f16,
    matmul::{BackwardGeometry as MatmulBackwardGeo, ForwardGeometry as MatmulForwardGeo},
    sdpa::SdpaView4,
};
#[cfg(feature = "cudnn")]
use std::ffi::CString;
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    ptr::NonNull,
    rc::Rc,
    sync::Arc,
};

unsafe extern "C" {
    fn fa_cuda_typed_clear(ctx: *mut c_void, dtype: i32, n: u64, dst: *mut c_void) -> i32;
    fn fa_cuda_typed_sgd(
        ctx: *mut c_void,
        dtype: i32,
        n: u64,
        param: *mut c_void,
        grad: *const c_void,
        rate: f32,
    ) -> i32;
    fn fa_cuda_typed_sgd_batch(
        ctx: *mut c_void,
        dtype: i32,
        count: i32,
        params: *const *mut c_void,
        grads: *const *const c_void,
        lens: *const u64,
        rate: f32,
    ) -> i32;
    fn fa_cuda_bf16_rmsnorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        weight_opt: *const u16,
        y: *mut u16,
        inv_rms_opt: *mut f32,
    ) -> i32;
    fn fa_cuda_bf16_residual_rmsnorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        a: *const u16,
        b: *const u16,
        weight_opt: *const u16,
        residual_out: *mut u16,
        y: *mut u16,
        inv_rms_opt: *mut f32,
    ) -> i32;
    fn fa_cuda_bf16_ste_pass_fwd(
        ctx: *mut c_void,
        n: u64,
        ze: *const u16,
        zq: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_bf16_rmsnorm_bwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        weight_opt: *const u16,
        inv_rms_opt: *const f32,
        dy: *const u16,
        dx: *mut u16,
        dweight_opt: *mut f32,
        dweight_partials_scratch: *mut f32,
        accumulate_dx: i32,
        accumulate_dw: i32,
    ) -> i32;
    fn fa_cuda_bf16_layernorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        y: *mut u16,
    ) -> i32;
    fn fa_cuda_bf16_layernorm_bwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_unary_fwd(ctx: *mut c_void, op: i32, n: u64, x: *const u16, y: *mut u16)
    -> i32;
    fn fa_cuda_bf16_unary_bwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        x: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_binary_fwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        a: *const u16,
        b: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_bf16_binary_bwd(
        ctx: *mut c_void,
        op: i32,
        operand: i32,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        a: *const u16,
        b: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_add_bias_bwd(
        ctx: *mut c_void,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
        dy: *const u16,
        db: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_swiglu_split_fwd(
        ctx: *mut c_void,
        n: u64,
        g: *const u16,
        u: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_bf16_swiglu_split_bwd(
        ctx: *mut c_void,
        n: u64,
        g: *const u16,
        u: *const u16,
        dm: *const u16,
        dg_opt: *mut u16,
        du_opt: *mut u16,
        acc_g: i32,
        acc_u: i32,
    ) -> i32;
    fn fa_cuda_bf16_bias_silu_fwd(
        ctx: *mut c_void,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        x: *const u16,
        b: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_bf16_bias_silu_bwd_dx(
        ctx: *mut c_void,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        x: *const u16,
        b: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_bias_silu_bwd_db(
        ctx: *mut c_void,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
        x: *const u16,
        b: *const u16,
        dy: *const u16,
        db: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_rmsnorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        weight_opt: *const u16,
        y: *mut u16,
        inv_rms_opt: *mut f32,
    ) -> i32;
    fn fa_cuda_f16_residual_rmsnorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        a: *const u16,
        b: *const u16,
        weight_opt: *const u16,
        residual_out: *mut u16,
        y: *mut u16,
        inv_rms_opt: *mut f32,
    ) -> i32;
    fn fa_cuda_f16_ste_pass_fwd(
        ctx: *mut c_void,
        n: u64,
        ze: *const u16,
        zq: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_f16_rmsnorm_bwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        weight_opt: *const u16,
        inv_rms_opt: *const f32,
        dy: *const u16,
        dx: *mut u16,
        dweight_opt: *mut f32,
        dweight_partials_scratch: *mut f32,
        accumulate_dx: i32,
        accumulate_dw: i32,
    ) -> i32;
    fn fa_cuda_f16_layernorm_fwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        y: *mut u16,
    ) -> i32;
    fn fa_cuda_f16_layernorm_bwd(
        ctx: *mut c_void,
        rows: u64,
        cols: u64,
        eps: f32,
        x: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_unary_fwd(ctx: *mut c_void, op: i32, n: u64, x: *const u16, y: *mut u16) -> i32;
    fn fa_cuda_f16_unary_bwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        x: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_binary_fwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        a: *const u16,
        b: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_f16_binary_bwd(
        ctx: *mut c_void,
        op: i32,
        operand: i32,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        a: *const u16,
        b: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_add_bias_bwd(
        ctx: *mut c_void,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
        dy: *const u16,
        db: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_swiglu_split_fwd(
        ctx: *mut c_void,
        n: u64,
        g: *const u16,
        u: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_f16_swiglu_split_bwd(
        ctx: *mut c_void,
        n: u64,
        g: *const u16,
        u: *const u16,
        dm: *const u16,
        dg_opt: *mut u16,
        du_opt: *mut u16,
        acc_g: i32,
        acc_u: i32,
    ) -> i32;
    fn fa_cuda_f16_bias_silu_fwd(
        ctx: *mut c_void,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        x: *const u16,
        b: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_cuda_f16_bias_silu_bwd_dx(
        ctx: *mut c_void,
        n: u64,
        b_len: u64,
        b_inner_stride: u64,
        x: *const u16,
        b: *const u16,
        dy: *const u16,
        dx: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_f16_bias_silu_bwd_db(
        ctx: *mut c_void,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
        x: *const u16,
        b: *const u16,
        dy: *const u16,
        db: *mut u16,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_bf16_square_reduce_fwd(
        ctx: *mut c_void,
        n: u64,
        mean: i32,
        a: *const u16,
        b_opt: *const u16,
        out_scalar_f32: *mut f32,
    ) -> i32;
    fn fa_cuda_f16_square_reduce_fwd(
        ctx: *mut c_void,
        n: u64,
        mean: i32,
        a: *const u16,
        b_opt: *const u16,
        out_scalar_f32: *mut f32,
    ) -> i32;
    fn fa_cuda_bf16_square_reduce_bwd(
        ctx: *mut c_void,
        n: u64,
        mean: i32,
        a: *const u16,
        b_opt: *const u16,
        dy_scalar_f32: *const f32,
        da_opt: *mut u16,
        db_opt: *mut u16,
        acc_a: i32,
        acc_b: i32,
    ) -> i32;
    fn fa_cuda_f16_square_reduce_bwd(
        ctx: *mut c_void,
        n: u64,
        mean: i32,
        a: *const u16,
        b_opt: *const u16,
        dy_scalar_f32: *const f32,
        da_opt: *mut u16,
        db_opt: *mut u16,
        acc_a: i32,
        acc_b: i32,
    ) -> i32;
    fn fa_cuda_capture_begin(ctx: *mut c_void) -> i32;
    fn fa_cuda_capture_end(ctx: *mut c_void, exec_out: *mut *mut c_void) -> i32;
    fn fa_cuda_capture_abort(ctx: *mut c_void);
    fn fa_cuda_graph_launch(ctx: *mut c_void, exec: *mut c_void) -> i32;
    fn fa_cuda_graph_fork_init(ctx: *mut c_void) -> i32;
    fn fa_cuda_set_stream_slot(ctx: *mut c_void, slot: i32) -> i32;
    fn fa_cuda_graph_record_event(ctx: *mut c_void, slot: i32, ev: i32) -> i32;
    fn fa_cuda_graph_wait_event(ctx: *mut c_void, slot: i32, ev: i32) -> i32;
    fn fa_cuda_graph_destroy(ctx: *mut c_void, exec: *mut c_void);
}

#[inline]
fn is_half_dtype(dt: DType) -> bool {
    matches!(dt, DType::Bf16 | DType::F16)
}

#[inline]
fn half_read(cuda: &Cuda, t: &DeviceTypedTensor, expected: DType) -> Result<*const u16> {
    cuda.owns_typed(t)?;
    if t.dtype() != expected {
        return Err(invalid(format!(
            "expected {expected:?} device tensor, found {:?}",
            t.dtype()
        )));
    }
    match t {
        DeviceTypedTensor::Bf16(x) => Ok(x.read()),
        DeviceTypedTensor::F16(x) => Ok(x.read()),
        _ => Err(invalid(
            "expected half-precision (Bf16 or F16) device tensor",
        )),
    }
}

#[inline]
fn half_write(cuda: &Cuda, t: &mut DeviceTypedTensor, expected: DType) -> Result<*mut u16> {
    cuda.owns_typed(t)?;
    if t.dtype() != expected {
        return Err(invalid(format!(
            "expected {expected:?} device tensor, found {:?}",
            t.dtype()
        )));
    }
    match t {
        DeviceTypedTensor::Bf16(x) => Ok(x.write()),
        DeviceTypedTensor::F16(x) => Ok(x.write()),
        _ => Err(invalid(
            "expected half-precision (Bf16 or F16) device tensor",
        )),
    }
}

unsafe fn half_copy_or_acc(
    cuda: &Cuda,
    dtype: DType,
    n: u64,
    src: *const u16,
    dst: *mut u16,
    accumulate: i32,
) -> Result<()> {
    match dtype {
        // SAFETY: caller guarantees session ownership and valid [n] BF16 device pointers.
        DType::Bf16 => check(unsafe {
            fa_cuda_sdpa_bf16_copy_or_acc(cuda.session.ptr(), n, src, dst, accumulate)
        }),
        // SAFETY: caller guarantees session ownership and valid [n] F16 device pointers.
        DType::F16 => check(unsafe {
            fa_cuda_sdpa_f16_copy_or_acc(cuda.session.ptr(), n, src, dst, accumulate)
        }),
        _ => Err(invalid("half_copy_or_acc requires Bf16 or F16")),
    }
}

#[derive(Clone, Copy)]
struct StagedSdpaTarget {
    ptr: *mut u16,
    strides: Bf16SdpaStrides,
    acc: i32,
}

pub(crate) struct HalfSdpaTapeState {
    spec: SdpaSpec,
    dtype: DType,
    lse: Option<DeviceTensor>,
    d_row: Option<DeviceTensor>,
    o_ptr: Option<*const u16>,
    dq_accum: Option<DeviceTensor>,
    dk_cache: Option<DeviceTypedTensor>,
    dv_cache: Option<DeviceTypedTensor>,
    prep_operand: Option<usize>,
    dq_accum_owner: Option<usize>,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
    allow_fused: bool,
    direct_targets: bool,
    direct_launch_operand: Option<usize>,
    staged: [Option<StagedSdpaTarget>; 3],
}

impl HalfSdpaTapeState {
    fn new(spec: SdpaSpec, dtype: DType, allow_fused: bool) -> Self {
        Self {
            spec,
            dtype,
            lse: None,
            d_row: None,
            o_ptr: None,
            dq_accum: None,
            dk_cache: None,
            dv_cache: None,
            prep_operand: None,
            dq_accum_owner: None,
            has_dq: false,
            has_dk: false,
            has_dv: false,
            allow_fused,
            direct_targets: false,
            direct_launch_operand: None,
            staged: [None; 3],
        }
    }

    fn use_fused(&self) -> bool {
        self.allow_fused && self.has_dq && (self.has_dk || self.has_dv) && self.dq_accum.is_some()
    }
}

pub(crate) struct HalfRmsNormState {
    rows: u64,
    cols: u64,
    inv_rms: Option<DeviceTensor>,
}

pub(crate) struct MaskedSdpaTapeState {
    spec: SdpaSpec,
    dtype: DType,
    lse: Option<DeviceTensor>,
    d_row: Option<DeviceTensor>,
    o_ptr: Option<*const c_void>,
    ov: SdpaView4,
    dq_accum: Option<DeviceTensor>,
    dbias_accum: Option<DeviceTensor>,
    dk_cache: Option<DeviceTypedTensor>,
    dv_cache: Option<DeviceTypedTensor>,
    dbias_cache: Option<DeviceTypedTensor>,
    launch_operand: Option<usize>,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
    has_dbias: bool,
    allow_nondet: bool,
}

impl MaskedSdpaTapeState {
    fn new(spec: SdpaSpec, dtype: DType, ov: SdpaView4, allow_nondet: bool) -> Self {
        Self {
            spec,
            dtype,
            lse: None,
            d_row: None,
            o_ptr: None,
            ov,
            dq_accum: None,
            dbias_accum: None,
            dk_cache: None,
            dv_cache: None,
            dbias_cache: None,
            launch_operand: None,
            has_dq: false,
            has_dk: false,
            has_dv: false,
            has_dbias: false,
            allow_nondet,
        }
    }
}

#[cfg(feature = "cudnn")]
struct NvrtcHalfTranspose {
    cuda: Cuda,
    handle: NonNull<c_void>,
    batch: u32,
    rows: u32,
    cols: u32,
    tiles_m: u32,
    tiles_n: u32,
    total_tiles: u32,
    grid: u32,
}

#[cfg(feature = "cudnn")]
impl Drop for NvrtcHalfTranspose {
    fn drop(&mut self) {
        let _ = &self.cuda;
        // SAFETY: sole owner of NVRTC module handle on retained live CUDA session.
        unsafe { fa_cuda_nvrtc_destroy(self.handle.as_ptr()) }
    }
}

#[cfg(feature = "cudnn")]
#[allow(clippy::large_enum_variant)]
enum HalfTransposePlan {
    Tiled(NvrtcHalfTranspose),
    Cast {
        plan: cuda::CastBackward,
        src_layout: Layout,
        dst_layout: Layout,
    },
}

#[cfg(feature = "cudnn")]
impl HalfTransposePlan {
    fn new(cuda: &Cuda, dtype: DType, batch: usize, rows: usize, cols: usize) -> Result<Self> {
        let tiles_m = rows.div_ceil(32);
        let tiles_n = cols.div_ceil(32);
        let total_tiles = batch
            .checked_mul(tiles_m)
            .and_then(|x| x.checked_mul(tiles_n));
        // SAFETY: side-effect-free runtime probe.
        let has_nvrtc = unsafe { fa_cuda_nvrtc_available() } != 0;
        if has_nvrtc
            && batch <= u32::MAX as usize
            && rows <= u32::MAX as usize
            && cols <= u32::MAX as usize
            && total_tiles.is_some_and(|t| t <= u32::MAX as usize)
        {
            let total_tiles = total_tiles.unwrap() as u32;
            let (to_f32, from_f32) = match dtype {
                DType::Bf16 => (
                    "return __uint_as_float(((unsigned int)(bits)) << 16);",
                    r#"#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short out; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(val)); return out;
#else
    unsigned int b = __float_as_uint(val);
    if ((b & 0x7f800000u) == 0x7f800000u) return (b & 0x007fffffu) ? (unsigned short)((b >> 16) | 0x0040u) : (unsigned short)(b >> 16);
    return (unsigned short)((b + 0x00007fffu + ((b >> 16) & 1u)) >> 16);
#endif"#,
                ),
                DType::F16 => (
                    "float out; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(out) : \"h\"(bits)); return out;",
                    "unsigned short out; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(out) : \"f\"(val)); return out;",
                ),
                _ => return Err(invalid("HalfTransposePlan requires Bf16 or F16")),
            };
            let source = format!(
                r#"
__device__ __forceinline__ float fa_tr_to_f32(unsigned short bits) {{
{to_f32}
}}
__device__ __forceinline__ unsigned short fa_tr_from_f32(float val) {{
{from_f32}
}}
extern "C" __global__ void fa_half_transpose_ow(
    const unsigned short *__restrict__ src,
    unsigned short *__restrict__ dst,
    unsigned int rows,
    unsigned int cols,
    unsigned int tiles_m,
    unsigned int tiles_n,
    unsigned int total_tiles)
{{
    __shared__ unsigned short tile[32][33];
    const unsigned int tx = threadIdx.x & 31u;
    const unsigned int ty = threadIdx.x >> 5;
    const unsigned int tiles_per_batch = tiles_m * tiles_n;
    const unsigned long long plane = (unsigned long long)rows * (unsigned long long)cols;
    for (unsigned int tid = blockIdx.x; tid < total_tiles; tid += gridDim.x) {{
        const unsigned int b = tid / tiles_per_batch;
        const unsigned int rem = tid - b * tiles_per_batch;
        const unsigned int tm = rem / tiles_n;
        const unsigned int tn = rem - tm * tiles_n;
        const unsigned int r0 = tm << 5;
        const unsigned int c0 = tn << 5;
        const unsigned long long base = (unsigned long long)b * plane;
        #pragma unroll
        for (unsigned int k = 0; k < 32u; k += 8u) {{
            const unsigned int r = r0 + ty + k;
            const unsigned int c = c0 + tx;
            if (r < rows && c < cols) {{
                tile[ty + k][tx] = src[base + (unsigned long long)r * cols + c];
            }}
        }}
        __syncthreads();
        #pragma unroll
        for (unsigned int k = 0; k < 32u; k += 8u) {{
            const unsigned int c = c0 + ty + k;
            const unsigned int r = r0 + tx;
            if (c < cols && r < rows) {{
                dst[base + (unsigned long long)c * rows + r] = tile[tx][ty + k];
            }}
        }}
        __syncthreads();
    }}
}}
extern "C" __global__ void fa_half_transpose_acc(
    const unsigned short *__restrict__ src,
    unsigned short *__restrict__ dst,
    unsigned int rows,
    unsigned int cols,
    unsigned int tiles_m,
    unsigned int tiles_n,
    unsigned int total_tiles)
{{
    __shared__ unsigned short tile[32][33];
    const unsigned int tx = threadIdx.x & 31u;
    const unsigned int ty = threadIdx.x >> 5;
    const unsigned int tiles_per_batch = tiles_m * tiles_n;
    const unsigned long long plane = (unsigned long long)rows * (unsigned long long)cols;
    for (unsigned int tid = blockIdx.x; tid < total_tiles; tid += gridDim.x) {{
        const unsigned int b = tid / tiles_per_batch;
        const unsigned int rem = tid - b * tiles_per_batch;
        const unsigned int tm = rem / tiles_n;
        const unsigned int tn = rem - tm * tiles_n;
        const unsigned int r0 = tm << 5;
        const unsigned int c0 = tn << 5;
        const unsigned long long base = (unsigned long long)b * plane;
        #pragma unroll
        for (unsigned int k = 0; k < 32u; k += 8u) {{
            const unsigned int r = r0 + ty + k;
            const unsigned int c = c0 + tx;
            if (r < rows && c < cols) {{
                tile[ty + k][tx] = src[base + (unsigned long long)r * cols + c];
            }}
        }}
        __syncthreads();
        #pragma unroll
        for (unsigned int k = 0; k < 32u; k += 8u) {{
            const unsigned int c = c0 + ty + k;
            const unsigned int r = r0 + tx;
            if (c < cols && r < rows) {{
                const unsigned long long out_idx = base + (unsigned long long)c * rows + r;
                float v = fa_tr_to_f32(dst[out_idx]) + fa_tr_to_f32(tile[tx][ty + k]);
                dst[out_idx] = fa_tr_from_f32(v);
            }}
        }}
        __syncthreads();
    }}
}}
"#
            );
            let src_c = CString::new(source).map_err(|_| invalid("transpose source NUL"))?;
            let ow_c = CString::new("fa_half_transpose_ow").unwrap();
            let acc_c = CString::new("fa_half_transpose_acc").unwrap();
            let mut raw_handle = std::ptr::null_mut();
            let mut scratch_ptr = std::ptr::null_mut();
            // SAFETY: live CUDA context and NUL-terminated strings; native caches PTX and returns module handle.
            let code = unsafe {
                fa_cuda_nvrtc_compile(
                    cuda.session.ptr(),
                    src_c.as_ptr(),
                    ow_c.as_ptr(),
                    acc_c.as_ptr(),
                    0,
                    &mut raw_handle,
                    &mut scratch_ptr,
                )
            };
            if code == 0 {
                let handle = nonnull(raw_handle)?;
                return Ok(Self::Tiled(NvrtcHalfTranspose {
                    cuda: cuda.clone(),
                    handle,
                    batch: batch as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    tiles_m: tiles_m as u32,
                    tiles_n: tiles_n as u32,
                    total_tiles,
                    grid: total_tiles.clamp(1, 65535),
                }));
            }
        }
        let src_layout = Layout::from_strides(
            [batch, cols, rows],
            [(rows * cols) as isize, 1, cols as isize],
            0,
        )?;
        let dst_layout = Layout::contiguous([batch, cols, rows])?;
        let plan =
            cuda::CastBackward::new(cuda, CastSpec::new(dtype, dtype)?, &src_layout, &dst_layout)?;
        Ok(Self::Cast {
            plan,
            src_layout,
            dst_layout,
        })
    }

    fn run(
        &self,
        src: &DeviceTypedTensor,
        dst: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        match self {
            Self::Tiled(t) => {
                if t.total_tiles == 0 || t.batch == 0 || t.rows == 0 || t.cols == 0 {
                    return Ok(());
                }
                let mut src_ptr = src.raw_read().cast_mut();
                let mut dst_ptr = dst.raw_write();
                let mut rows = t.rows;
                let mut cols = t.cols;
                let mut tiles_m = t.tiles_m;
                let mut tiles_n = t.tiles_n;
                let mut total_tiles = t.total_tiles;
                let mut params: [*mut c_void; 7] = [
                    (&mut src_ptr as *mut *mut c_void).cast(),
                    (&mut dst_ptr as *mut *mut c_void).cast(),
                    (&mut rows as *mut u32).cast(),
                    (&mut cols as *mut u32).cast(),
                    (&mut tiles_m as *mut u32).cast(),
                    (&mut tiles_n as *mut u32).cast(),
                    (&mut total_tiles as *mut u32).cast(),
                ];
                let is_acc = i32::from(mode == GradientMode::Accumulate);
                // SAFETY: validated distinct non-overlapping half device buffers matching [B, rows, cols] <-> [B, cols, rows].
                check(unsafe {
                    fa_cuda_nvrtc_launch(
                        t.handle.as_ptr(),
                        t.grid,
                        256,
                        0,
                        params.as_mut_ptr(),
                        is_acc,
                    )
                })
            }
            Self::Cast {
                plan,
                src_layout,
                dst_layout,
            } => {
                let sv = src.view(src_layout)?;
                let mut dv = dst.view_mut(dst_layout)?;
                plan.run(&sv, &mut dv, mode)
            }
        }
    }

    fn workspace_bytes(&self) -> usize {
        match self {
            Self::Tiled(_) => 0,
            Self::Cast { plan, .. } => plan.workspace_bytes(),
        }
    }
}

#[cfg(feature = "cudnn")]
pub(crate) struct ConvNlcAux {
    w_nlc: DeviceTypedTensor,
    w_to_nlc: HalfTransposePlan,
    x_nlc: Option<DeviceTypedTensor>,
    x_to_nlc: Option<HalfTransposePlan>,
    y_nlc: Option<DeviceTypedTensor>,
    y_to_ncl: Option<HalfTransposePlan>,
    dy_nlc: Option<DeviceTypedTensor>,
    dy_to_nlc: Option<HalfTransposePlan>,
    dy_convert_operand: Option<usize>,
    dx_nlc: Option<DeviceTypedTensor>,
    dx_to_ncl: Option<HalfTransposePlan>,
    dw_nlc: Option<DeviceTypedTensor>,
    dw_to_ncl: Option<HalfTransposePlan>,
    bwd_mem_owner: Option<usize>,
}

#[cfg(feature = "cudnn")]
impl ConvNlcAux {
    fn fwd_workspace_bytes(&self) -> usize {
        self.w_nlc
            .byte_len()
            .saturating_add(self.w_to_nlc.workspace_bytes())
            .saturating_add(self.x_nlc.as_ref().map_or(0, DeviceTypedTensor::byte_len))
            .saturating_add(
                self.x_to_nlc
                    .as_ref()
                    .map_or(0, HalfTransposePlan::workspace_bytes),
            )
            .saturating_add(self.y_nlc.as_ref().map_or(0, DeviceTypedTensor::byte_len))
            .saturating_add(
                self.y_to_ncl
                    .as_ref()
                    .map_or(0, HalfTransposePlan::workspace_bytes),
            )
    }

    fn bwd_workspace_bytes(&self) -> usize {
        self.dy_nlc
            .as_ref()
            .map_or(0, DeviceTypedTensor::byte_len)
            .saturating_add(
                self.dy_to_nlc
                    .as_ref()
                    .map_or(0, HalfTransposePlan::workspace_bytes),
            )
            .saturating_add(self.dx_nlc.as_ref().map_or(0, DeviceTypedTensor::byte_len))
            .saturating_add(
                self.dx_to_ncl
                    .as_ref()
                    .map_or(0, HalfTransposePlan::workspace_bytes),
            )
            .saturating_add(self.dw_nlc.as_ref().map_or(0, DeviceTypedTensor::byte_len))
            .saturating_add(
                self.dw_to_ncl
                    .as_ref()
                    .map_or(0, HalfTransposePlan::workspace_bytes),
            )
    }
}

pub(crate) struct TypedGpu {
    pub(crate) gpu: Gpu,
    last_half_sdpa: RefCell<Option<Rc<RefCell<HalfSdpaTapeState>>>>,
    last_masked_sdpa: RefCell<Option<Rc<RefCell<MaskedSdpaTapeState>>>>,
    last_half_rmsnorm: RefCell<Option<Rc<RefCell<HalfRmsNormState>>>>,
    graph_fork_active: Rc<Cell<bool>>,
}

impl TypedGpu {
    fn new(gpu: Gpu) -> Self {
        Self {
            gpu,
            last_half_sdpa: RefCell::new(None),
            last_masked_sdpa: RefCell::new(None),
            last_half_rmsnorm: RefCell::new(None),
            graph_fork_active: Rc::new(Cell::new(false)),
        }
    }
}

fn sdpa_view_strides(v: &SdpaView4) -> Bf16SdpaStrides {
    Bf16SdpaStrides {
        sb: v.strides[0] as i64,
        sh: v.strides[1] as i64,
        st: v.strides[2] as i64,
        sd: v.strides[3] as i64,
    }
}

pub(crate) struct PromotedForward {
    inner: F32Forward,
    input_casts: [Option<cuda::CastPlan>; 4],
    input_bufs: [Option<DeviceTensor>; 4],
    input_layouts: [Option<Layout>; 4],
    out_buf: DeviceTensor,
    out_layout: Layout,
    out_cast: cuda::CastPlan,
}

pub(crate) struct LtGemmOp {
    cuda: Cuda,
    plan: CublasLtMatmulPlan,
    desc: CublasLtDesc,
    origins: [isize; 3],
    swapped: bool,
    dtype: DType,
    out_dtype: DType,
}

pub(crate) enum TypedForward {
    DirectF32(F32Forward),
    Cast(Box<cuda::CastPlan>),
    ComplexConj(Box<cuda::ComplexConjPlan>),
    ComplexBinary(Box<cuda::ComplexBinaryPlan>),
    ComplexAbs(Box<cuda::ComplexAbsPlan>),
    Embedding(Box<cuda::TypedEmbeddingPlan>),
    IndexSelect(Box<cuda::IndexSelectPlan>),
    Gather(Box<cuda::GatherPlan>),
    ScatterAdd(Box<cuda::ScatterAddPlan>),
    LtGemm(Box<LtGemmOp>),
    #[cfg(feature = "cudnn")]
    CudnnTcConv {
        cuda: Cuda,
        plan: Box<CudnnTcConvPlan>,
        dtype: DType,
        nlc: Option<Rc<RefCell<ConvNlcAux>>>,
    },
    HalfNorm {
        cuda: Cuda,
        dtype: DType,
        kind: NormKind,
        rows: u64,
        cols: u64,
        eps: f32,
        inv_rms_state: Option<Rc<RefCell<HalfRmsNormState>>>,
    },
    HalfResidualRmsNorm {
        cuda: Cuda,
        dtype: DType,
        rows: u64,
        cols: u64,
        eps: f32,
        residual_owner: Shared<DeviceTypedTensor>,
        inv_rms_state: Option<Rc<RefCell<HalfRmsNormState>>>,
    },
    HalfStePass {
        cuda: Cuda,
        dtype: DType,
        len: u64,
    },
    HalfUnary {
        cuda: Cuda,
        dtype: DType,
        op: UnaryOp,
        len: u64,
    },
    NoOp,
    HalfBinary {
        cuda: Cuda,
        dtype: DType,
        op: BinaryOp,
        len: u64,
        b_len: u64,
        b_inner_stride: u64,
    },
    HalfSwiGlu {
        cuda: Cuda,
        dtype: DType,
        len: u64,
    },
    HalfBiasSilu {
        cuda: Cuda,
        dtype: DType,
        len: u64,
        b_len: u64,
        b_inner_stride: u64,
    },
    HalfSubSquarePending {
        dtype: DType,
        len: u64,
    },
    HalfSquareF32Pending {
        dtype: DType,
        len: u64,
        has_sub: bool,
    },
    HalfSquareReduce {
        cuda: Cuda,
        dtype: DType,
        len: u64,
        mean: bool,
        has_sub: bool,
    },
    HalfSdpa {
        cuda: Cuda,
        state: Rc<RefCell<HalfSdpaTapeState>>,
        qv: SdpaView4,
        kv: SdpaView4,
        vv: SdpaView4,
        ov: SdpaView4,
    },
    TypedRope(Box<cuda::TypedRopePlan>),
    MaskedSdpa {
        cuda: Cuda,
        state: Rc<RefCell<MaskedSdpaTapeState>>,
        qv: SdpaView4,
        kv: SdpaView4,
        vv: SdpaView4,
        ov: SdpaView4,
    },
    Promoted(Box<PromotedForward>),
}

pub(crate) struct PromotedBackward {
    inner: F32Backward,
    deps: [bool; 4],
    input_casts: [Option<cuda::CastPlan>; 4],
    input_bufs: [Option<DeviceTensor>; 4],
    input_layouts: [Option<Layout>; 4],
    upstream_cast: cuda::CastPlan,
    upstream_buf: DeviceTensor,
    upstream_layout: Layout,
    out_buf: DeviceTensor,
    out_layout: Layout,
    out_cast: cuda::CastBackward,
}

pub(crate) enum TypedBackward {
    DirectF32(F32Backward),
    Cast(Box<cuda::CastBackward>),
    ComplexConj(Box<cuda::ComplexConjBackward>),
    ComplexBinary {
        plan: Box<cuda::ComplexBinaryBackward>,
        op: ComplexBinaryOp,
        dense: bool,
    },
    ComplexAbs(Box<cuda::ComplexAbsBackward>),
    Embedding(Box<cuda::TypedEmbeddingBackward>),
    IndexSelect(Box<cuda::IndexSelectBackward>),
    Gather(Box<cuda::GatherBackward>),
    ScatterAdd(Box<cuda::ScatterAddBackward>),
    LtGemm {
        op: Box<LtGemmOp>,
        operand: usize,
    },
    #[cfg(feature = "cudnn")]
    CudnnTcConv {
        cuda: Cuda,
        plan: Box<CudnnTcConvPlan>,
        operand: usize,
        transposed: bool,
        dtype: DType,
        nlc: Option<Rc<RefCell<ConvNlcAux>>>,
    },
    HalfNorm {
        cuda: Cuda,
        dtype: DType,
        kind: NormKind,
        rows: u64,
        cols: u64,
        eps: f32,
        x_slot: usize,
        inv_rms_state: Option<Rc<RefCell<HalfRmsNormState>>>,
    },
    HalfUnary {
        cuda: Cuda,
        dtype: DType,
        op: UnaryOp,
        len: u64,
    },
    HalfBinary {
        cuda: Cuda,
        dtype: DType,
        op: BinaryOp,
        operand: usize,
        len: u64,
        b_len: u64,
        b_inner_stride: u64,
    },
    HalfAddBiasBwd {
        cuda: Cuda,
        dtype: DType,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
    },
    HalfSwiGluBwd {
        cuda: Cuda,
        dtype: DType,
        operand: usize,
        len: u64,
    },
    HalfBiasSiluBwd {
        cuda: Cuda,
        dtype: DType,
        operand: usize,
        len: u64,
        outer: u64,
        b_len: u64,
        inner_stride: u64,
    },
    HalfSquareF32PendingBwd {
        operand: usize,
    },
    HalfSquareReduceBwd {
        cuda: Cuda,
        dtype: DType,
        len: u64,
        mean: bool,
        has_sub: bool,
        operand: usize,
    },
    HalfSdpa {
        cuda: Cuda,
        state: Rc<RefCell<HalfSdpaTapeState>>,
        operand: usize,
        qv: SdpaView4,
        kv: SdpaView4,
        vv: SdpaView4,
        dyv: SdpaView4,
        outv: SdpaView4,
    },
    TypedRope {
        plan: Box<cuda::TypedRopeBackward>,
        has_pos_offset: bool,
    },
    MaskedSdpa {
        cuda: Cuda,
        state: Rc<RefCell<MaskedSdpaTapeState>>,
        operand: usize,
        qv: SdpaView4,
        kv: SdpaView4,
        vv: SdpaView4,
        dyv: SdpaView4,
        outv: Option<SdpaView4>,
        cache_layout: Option<Layout>,
        cache_copy: Option<Box<cuda::CastBackward>>,
    },
    Promoted(Box<PromotedBackward>),
}

pub(crate) struct PromotedProjection {
    inner: cuda::ViewBackward,
    upstream_cast: cuda::CastPlan,
    upstream_buf: DeviceTensor,
    upstream_layout: Layout,
    out_buf: DeviceTensor,
    out_layout: Layout,
    out_cast: cuda::CastBackward,
}

pub(crate) enum TypedProjection {
    DirectF32(Box<cuda::ViewBackward>),
    Complex64(Box<cuda::ViewBackward>),
    DirectHalfCopy {
        cuda: Cuda,
        dtype: DType,
        len: u64,
    },
    DirectHalfViewCopy {
        plan: Box<cuda::CastBackward>,
        view: Layout,
    },
    Promoted(Box<PromotedProjection>),
}

fn is_dense_zero_offset(l: &Layout) -> bool {
    l.offset() == 0 && l.is_contiguous()
}

fn lt_dtype_supported(cuda: &Cuda, dt: DType) -> Option<bool> {
    match dt {
        DType::Bf16 if cuda.supports_bf16_tensor_cores() => Some(false),
        DType::F16 if cuda.supports_fp16_tensor_cores() => Some(false),
        DType::F32
            if cuda.precision_policy() == PrecisionPolicy::Tf32
                && cuda.supports_bf16_tensor_cores() =>
        {
            Some(true)
        }
        _ => None,
    }
}

fn single_axis_broadcast_geometry(a: &Layout, b: &Layout, out: &Layout) -> Option<(u64, u64)> {
    if !is_dense_zero_offset(a) || !is_dense_zero_offset(b) || !is_dense_zero_offset(out) {
        return None;
    }
    if out.shape() != a.shape() {
        return None;
    }
    if b.shape() == a.shape() {
        return Some((0, 1));
    }
    let b_len = b.shape().len() as u64;
    if b_len == 0 {
        return None;
    }
    if b_len == 1 {
        return Some((1, 1));
    }
    let ad = a.shape().dims();
    let bd = b.shape().dims();
    if bd.len() > ad.len() {
        return None;
    }
    let pad = ad.len() - bd.len();
    let b_pad = |k: usize| if k < pad { 1 } else { bd[k - pad] };
    let mut first = None;
    let mut last = 0usize;
    for (k, &ak) in ad.iter().enumerate() {
        let bk = b_pad(k);
        if bk != 1 && bk != ak {
            return None;
        }
        if bk > 1 {
            if first.is_none() {
                first = Some(k);
            }
            last = k;
        }
    }
    let first = first?;
    for (k, &ak) in ad.iter().enumerate().take(last + 1).skip(first) {
        if b_pad(k) != ak {
            return None;
        }
    }
    let inner_stride = ad[last + 1..].iter().product::<usize>() as u64;
    if inner_stride == 0 {
        return None;
    }
    Some((b_len, inner_stride))
}

#[cfg(feature = "cudnn")]
#[allow(clippy::too_many_arguments)]
fn try_build_cudnn_tc_conv(
    cuda: &Cuda,
    op: &Operation,
    op_kind: ConvGraphOp,
    x_layout: &Layout,
    w_layout: &Layout,
    y_layout: &Layout,
    dtype: DType,
    use_tf32: bool,
) -> Option<(CudnnTcConvPlan, bool)> {
    let lx = detect_conv_layout(x_layout)?;
    let ly = detect_conv_layout(y_layout)?;
    let lw = detect_conv_layout(w_layout)?;
    if lx != ly {
        return None;
    }
    let policy = cuda.convolution_policy();
    let (desc, transposed) = match op {
        Operation::Conv1d(spec) => (
            CudnnTcConvDesc::from_conv1d(
                *spec,
                dtype,
                use_tf32,
                op_kind,
                lx,
                lw,
                ConvEpilogue::None,
                policy,
            )
            .ok()?,
            false,
        ),
        Operation::Conv2d(spec) => (
            CudnnTcConvDesc::from_conv2d(
                *spec,
                dtype,
                use_tf32,
                op_kind,
                lx,
                lw,
                ConvEpilogue::None,
                policy,
            )
            .ok()?,
            false,
        ),
        Operation::ConvTranspose1d(spec) => (
            CudnnTcConvDesc::from_conv_transpose1d(
                *spec,
                dtype,
                use_tf32,
                op_kind,
                lx,
                lw,
                ConvEpilogue::None,
                policy,
            )
            .ok()?,
            true,
        ),
        Operation::ConvTranspose2d(spec) => (
            CudnnTcConvDesc::from_conv2d(
                *spec,
                dtype,
                use_tf32,
                op_kind,
                lx,
                lw,
                ConvEpilogue::None,
                policy,
            )
            .ok()?,
            true,
        ),
        _ => return None,
    };
    let plan = CudnnTcConvPlan::new(cuda, desc).ok()?;
    Some((plan, transposed))
}

fn try_build_lt_from_matmul_geo(
    cuda: &Cuda,
    g: &crate::matmul::Geometry,
    dtype: DType,
    use_tf32: bool,
) -> Option<LtGemmOp> {
    if g.empty() {
        let desc = CublasLtDesc::dense_2d(dtype, 0, 0, 0, false, false);
        let plan = CublasLtMatmulPlan::new(cuda, desc).ok()?;
        return Some(LtGemmOp {
            cuda: cuda.clone(),
            plan,
            desc,
            origins: [0, 0, 0],
            swapped: false,
            dtype,
            out_dtype: dtype,
        });
    }
    let blas = g.blas?;
    let [m, n, k] = g.dimensions();
    let desc = CublasLtDesc {
        input_dtype: dtype,
        output_dtype: dtype,
        use_tf32,
        epilogue: MatmulEpilogue::None,
        trans_a: blas.transposes[0] != 0,
        trans_b: blas.transposes[1] != 0,
        m,
        n,
        k,
        lda: blas.leading[0] as usize,
        ldb: blas.leading[1] as usize,
        ldc: blas.leading[2] as usize,
        batch_count: 1,
        stride_a: 0,
        stride_b: 0,
        stride_c: 0,
        require_deterministic: false,
        workspace_limit: 32 * 1024 * 1024,
    };
    let plan = CublasLtMatmulPlan::new(cuda, desc).ok()?;
    Some(LtGemmOp {
        cuda: cuda.clone(),
        plan,
        desc,
        origins: [
            g.matrices[0].origin,
            g.matrices[1].origin,
            g.matrices[2].origin,
        ],
        swapped: g.swapped,
        dtype,
        out_dtype: dtype,
    })
}

fn try_build_lt_from_bmm_desc(
    cuda: &Cuda,
    d: &crate::bmm::BmmKernelDesc,
    dtype: DType,
    use_tf32: bool,
) -> Option<LtGemmOp> {
    if d.out_batches == 0 || d.m == 0 || d.n == 0 {
        let desc = CublasLtDesc::dense_2d(dtype, 0, 0, 0, false, false);
        let plan = CublasLtMatmulPlan::new(cuda, desc).ok()?;
        return Some(LtGemmOp {
            cuda: cuda.clone(),
            plan,
            desc,
            origins: [0, 0, 0],
            swapped: false,
            dtype,
            out_dtype: dtype,
        });
    }
    let blas = d.blas?;
    if !blas.collapsed_2d && !blas.strided_batched {
        return None;
    }
    let desc = CublasLtDesc {
        input_dtype: dtype,
        output_dtype: dtype,
        use_tf32,
        epilogue: MatmulEpilogue::None,
        trans_a: blas.ta != 0,
        trans_b: blas.tb != 0,
        m: blas.m as usize,
        n: blas.n as usize,
        k: blas.k as usize,
        lda: blas.lda as usize,
        ldb: blas.ldb as usize,
        ldc: blas.ldc as usize,
        batch_count: if blas.collapsed_2d {
            1
        } else {
            blas.batch_count as usize
        },
        stride_a: if blas.collapsed_2d {
            0
        } else {
            blas.batch_stride_a
        },
        stride_b: if blas.collapsed_2d {
            0
        } else {
            blas.batch_stride_b
        },
        stride_c: if blas.collapsed_2d {
            0
        } else {
            blas.batch_stride_c
        },
        require_deterministic: false,
        workspace_limit: 32 * 1024 * 1024,
    };
    let plan = CublasLtMatmulPlan::new(cuda, desc).ok()?;
    let origins = if blas.swapped {
        [d.origins[1], d.origins[0], d.origins[2]]
    } else {
        d.origins
    };
    Some(LtGemmOp {
        cuda: cuda.clone(),
        plan,
        desc,
        origins,
        swapped: blas.swapped,
        dtype,
        out_dtype: dtype,
    })
}

impl LtGemmOp {
    fn execute(
        &self,
        a: &DeviceTypedTensor,
        b: &DeviceTypedTensor,
        out: &mut DeviceTypedTensor,
        beta: f32,
    ) -> Result<()> {
        self.cuda.owns_typed(a)?;
        self.cuda.owns_typed(b)?;
        self.cuda.owns_typed(out)?;
        if a.dtype() != self.dtype || b.dtype() != self.dtype || out.dtype() != self.out_dtype {
            return Err(invalid("LtGemmOp runtime dtypes differ from prepared plan"));
        }
        let elem_bytes = self.dtype.byte_size() as isize;
        let out_elem_bytes = self.out_dtype.byte_size() as isize;
        let (raw_a, raw_b) = if self.swapped {
            (b.raw_read(), a.raw_read())
        } else {
            (a.raw_read(), b.raw_read())
        };
        let ptr_a = if raw_a.is_null() {
            raw_a
        } else {
            // SAFETY: origins validated within initialized tensor storage at plan preparation.
            unsafe {
                raw_a
                    .cast::<u8>()
                    .offset(self.origins[0] * elem_bytes)
                    .cast()
            }
        };
        let ptr_b = if raw_b.is_null() {
            raw_b
        } else {
            // SAFETY: origins validated within initialized tensor storage at plan preparation.
            unsafe {
                raw_b
                    .cast::<u8>()
                    .offset(self.origins[1] * elem_bytes)
                    .cast()
            }
        };
        let raw_c = out.raw_write();
        let ptr_c = if raw_c.is_null() {
            raw_c
        } else {
            // SAFETY: origin validated within exclusive mutable output storage at plan preparation.
            unsafe {
                raw_c
                    .cast::<u8>()
                    .offset(self.origins[2] * out_elem_bytes)
                    .cast()
            }
        };
        // SAFETY: validated session ownership, dtypes, origins, and non-overlapping output buffer.
        unsafe {
            self.plan
                .run_raw(ptr_a, ptr_b, std::ptr::null(), ptr_c, 1.0, beta)
        }
    }
}

fn f32_read<'a>(
    entry: Option<Read<'a, DeviceTypedTensor>>,
) -> Result<Option<Read<'a, DeviceTensor>>> {
    match entry {
        None => Ok(None),
        Some((t, l)) => Ok(Some((t.as_f32()?, l))),
    }
}

fn add_mem(mut a: PlanMemory, b: PlanMemory) -> PlanMemory {
    a.workspace = a.workspace.saturating_add(b.workspace);
    a.metadata = a.metadata.saturating_add(b.metadata);
    a.indices = a.indices.saturating_add(b.indices);
    a.shared = a.shared.max(b.shared);
    a
}

// Clearing and real-step SGD process the two FP32 components independently.
fn gradient_storage(t: &DeviceTypedTensor) -> Result<(i32, u64)> {
    let n = t.shape().len() as u64;
    if t.dtype() == DType::Complex64 {
        Ok((dtype_code(DType::F32)?, 2 * n))
    } else {
        Ok((dtype_code(t.dtype())?, n))
    }
}

impl Backend for TypedGpu {
    type Tensor = DeviceTypedTensor;
    type Forward = TypedForward;
    type Backward = TypedBackward;
    type Projection = TypedProjection;

    fn check(&self, tensor: &DeviceTypedTensor) -> Result<()> {
        self.gpu.0.owns_typed(tensor)
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<DeviceTypedTensor> {
        self.gpu.0.zeros_typed(dtype, shape.dims())
    }

    fn scalar(&self, value: f32, dtype: DType) -> Result<DeviceTypedTensor> {
        match dtype {
            DType::F32 => Ok(DeviceTypedTensor::F32(
                self.gpu.0.upload(&Tensor::from_vec([], vec![value])?)?,
            )),
            DType::Bf16 => {
                Ok(DeviceTypedTensor::Bf16(self.gpu.0.upload_bf16(
                    &Bf16Tensor::from_bits([], vec![f32_to_bf16(value)])?,
                )?))
            }
            DType::F16 => {
                Ok(DeviceTypedTensor::F16(self.gpu.0.upload_f16(
                    &F16Tensor::from_bits([], vec![f32_to_f16(value)])?,
                )?))
            }
            _ => Err(invalid("CUDA scalar requires a floating-point dtype")),
        }
    }

    fn clear(&self, tensor: &mut DeviceTypedTensor) -> Result<()> {
        self.gpu.0.owns_typed(tensor)?;
        let (dt, n) = gradient_storage(tensor)?;
        if n == 0 {
            return Ok(());
        }
        // SAFETY: live session and exclusive device buffer validated; byte extent matches n * dtype_bytes.
        check(unsafe { fa_cuda_typed_clear(self.gpu.0.session.ptr(), dt, n, tensor.raw_write()) })
    }

    fn update(
        &self,
        parameter: &mut DeviceTypedTensor,
        gradient: &DeviceTypedTensor,
        rate: f32,
    ) -> Result<()> {
        self.gpu.0.owns_typed(parameter)?;
        self.gpu.0.owns_typed(gradient)?;
        if parameter.shape() != gradient.shape() {
            return Err(invalid("parameter and gradient shapes differ"));
        }
        if parameter.dtype() != gradient.dtype() {
            return Err(invalid("parameter and gradient dtypes differ"));
        }
        let (dt, n) = gradient_storage(parameter)?;
        if n == 0 {
            return Ok(());
        }
        // SAFETY: validated equal shapes/dtypes, live session, exclusive parameter & distinct gradient.
        check(unsafe {
            fa_cuda_typed_sgd(
                self.gpu.0.session.ptr(),
                dt,
                n,
                parameter.raw_write(),
                gradient.raw_read(),
                rate,
            )
        })
    }

    fn supports_batched_update(&self) -> bool {
        true
    }

    fn update_batch(
        &self,
        parameters: &mut [&mut DeviceTypedTensor],
        gradients: &[&DeviceTypedTensor],
        rate: f32,
    ) -> Result<()> {
        if parameters.len() <= 1 {
            for (p, g) in parameters.iter_mut().zip(gradients) {
                self.update(p, g, rate)?;
            }
            return Ok(());
        }
        let mut i = 0usize;
        while i < parameters.len() {
            self.gpu.0.owns_typed(parameters[i])?;
            self.gpu.0.owns_typed(gradients[i])?;
            if parameters[i].shape() != gradients[i].shape() {
                return Err(invalid("parameter and gradient shapes differ"));
            }
            if parameters[i].dtype() != gradients[i].dtype() {
                return Err(invalid("parameter and gradient dtypes differ"));
            }
            let (dt, n0) = gradient_storage(parameters[i])?;
            let mut p_ptrs = [std::ptr::null_mut::<c_void>(); 8];
            let mut g_ptrs = [std::ptr::null::<c_void>(); 8];
            let mut lens = [0u64; 8];
            let mut count = 0usize;
            if n0 > 0 {
                p_ptrs[0] = parameters[i].raw_write();
                g_ptrs[0] = gradients[i].raw_read();
                lens[0] = n0;
                count = 1;
            }
            i += 1;
            while i < parameters.len() && count < 8 {
                let (next_dt, next_n) = gradient_storage(parameters[i])?;
                if next_dt != dt {
                    break;
                }
                self.gpu.0.owns_typed(parameters[i])?;
                self.gpu.0.owns_typed(gradients[i])?;
                if parameters[i].shape() != gradients[i].shape() {
                    return Err(invalid("parameter and gradient shapes differ"));
                }
                if parameters[i].dtype() != gradients[i].dtype() {
                    return Err(invalid("parameter and gradient dtypes differ"));
                }
                if next_n > 0 {
                    p_ptrs[count] = parameters[i].raw_write();
                    g_ptrs[count] = gradients[i].raw_read();
                    lens[count] = next_n;
                    count += 1;
                }
                i += 1;
            }
            if count == 1 {
                // SAFETY: validated single-tensor parameter/gradient pair on live session.
                check(unsafe {
                    fa_cuda_typed_sgd(
                        self.gpu.0.session.ptr(),
                        dt,
                        lens[0],
                        p_ptrs[0],
                        g_ptrs[0],
                        rate,
                    )
                })?;
            } else if count > 1 {
                // SAFETY: validated same-dtype distinct parameter/gradient pairs on live session.
                check(unsafe {
                    fa_cuda_typed_sgd_batch(
                        self.gpu.0.session.ptr(),
                        dt,
                        count as i32,
                        p_ptrs.as_ptr(),
                        g_ptrs.as_ptr(),
                        lens.as_ptr(),
                        rate,
                    )
                })?;
            }
        }
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.gpu.0.synchronize()
    }

    fn forward_plan(
        &self,
        op: &Operation,
        inputs: [Option<(&Layout, DType)>; 4],
        output: (&Layout, DType),
    ) -> Result<TypedForward> {
        *self.last_half_sdpa.borrow_mut() = None;
        *self.last_half_rmsnorm.borrow_mut() = None;
        let cuda = &self.gpu.0;
        match op {
            Operation::ComplexConj => {
                return Ok(TypedForward::ComplexConj(Box::new(
                    cuda::ComplexConjPlan::new(cuda, inputs[0].unwrap().0, output.0)?,
                )));
            }
            Operation::ComplexBinary(op) => {
                return Ok(TypedForward::ComplexBinary(Box::new(
                    cuda::ComplexBinaryPlan::new(
                        cuda,
                        *op,
                        inputs[0].unwrap().0,
                        inputs[1].unwrap().0,
                        output.0,
                    )?,
                )));
            }
            Operation::ComplexAbs { eps } => {
                return Ok(TypedForward::ComplexAbs(Box::new(
                    cuda::ComplexAbsPlan::new(cuda, inputs[0].unwrap().0, output.0, *eps)?,
                )));
            }
            Operation::Embedding(spec) => {
                let (t_l, t_dt) = inputs[0].ok_or_else(|| invalid("embedding table missing"))?;
                let (i_l, i_dt) = inputs[1].ok_or_else(|| invalid("embedding indices missing"))?;
                if !is_dense_zero_offset(t_l)
                    || !is_dense_zero_offset(i_l)
                    || !is_dense_zero_offset(output.0)
                {
                    return Err(invalid("CUDA embedding requires contiguous tensors"));
                }
                if t_dt != output.1 {
                    return Err(invalid("CUDA embedding table/output dtype mismatch"));
                }
                return Ok(TypedForward::Embedding(Box::new(
                    cuda::TypedEmbeddingPlan::new(cuda, spec.clone(), output.1, i_dt)?,
                )));
            }
            Operation::IndexSelect(spec) => {
                let (x_l, x_dt) = inputs[0].ok_or_else(|| invalid("index_select input missing"))?;
                let (i_l, i_dt) =
                    inputs[1].ok_or_else(|| invalid("index_select indices missing"))?;
                if !is_dense_zero_offset(x_l)
                    || !is_dense_zero_offset(i_l)
                    || !is_dense_zero_offset(output.0)
                {
                    return Err(invalid("CUDA index_select requires contiguous tensors"));
                }
                if x_dt != output.1 {
                    return Err(invalid("CUDA index_select input/output dtype mismatch"));
                }
                return Ok(TypedForward::IndexSelect(Box::new(
                    cuda::IndexSelectPlan::new(cuda, spec.clone(), output.1, i_dt)?,
                )));
            }
            Operation::Gather(spec) => {
                let (x_l, x_dt) = inputs[0].ok_or_else(|| invalid("gather input missing"))?;
                let (i_l, i_dt) = inputs[1].ok_or_else(|| invalid("gather indices missing"))?;
                if !is_dense_zero_offset(x_l)
                    || !is_dense_zero_offset(i_l)
                    || !is_dense_zero_offset(output.0)
                {
                    return Err(invalid("CUDA gather requires contiguous tensors"));
                }
                if x_dt != output.1 {
                    return Err(invalid("CUDA gather input/output dtype mismatch"));
                }
                return Ok(TypedForward::Gather(Box::new(cuda::GatherPlan::new(
                    cuda,
                    spec.clone(),
                    output.1,
                    i_dt,
                )?)));
            }
            Operation::ScatterAdd(spec) => {
                let (s_l, s_dt) = inputs[0].ok_or_else(|| invalid("scatter_add src missing"))?;
                let (i_l, i_dt) =
                    inputs[1].ok_or_else(|| invalid("scatter_add indices missing"))?;
                if !is_dense_zero_offset(s_l)
                    || !is_dense_zero_offset(i_l)
                    || !is_dense_zero_offset(output.0)
                {
                    return Err(invalid("CUDA scatter_add requires contiguous tensors"));
                }
                if let Some((b_l, b_dt)) = inputs[2] {
                    if !is_dense_zero_offset(b_l) || b_dt != output.1 {
                        return Err(invalid("CUDA scatter_add base layout or dtype mismatch"));
                    }
                }
                if s_dt != output.1 {
                    return Err(invalid("CUDA scatter_add src/output dtype mismatch"));
                }
                return Ok(TypedForward::ScatterAdd(Box::new(
                    cuda::ScatterAddPlan::new(cuda, spec.clone(), output.1, i_dt)?,
                )));
            }
            _ => {}
        }
        if let Operation::Cast(spec) = op {
            let a = inputs[0].unwrap().0;
            return Ok(TypedForward::Cast(Box::new(cuda::CastPlan::new(
                cuda, *spec, a, output.0,
            )?)));
        }
        let all_f32 =
            output.1 == DType::F32 && inputs.iter().flatten().all(|&(_, dt)| dt == DType::F32);

        // Native cublasLt Tensor Core / Warp GEMV Matmul fast path (BF16 sm_80+, FP16 sm_70+, TF32 sm_80+).
        if matches!(op, Operation::Matmul) {
            let (la, da) = inputs[0].unwrap();
            let (lb, db) = inputs[1].unwrap();
            if da == output.1 && db == output.1 {
                if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                    if let Ok(geo) = MatmulForwardGeo::new(la, lb, output.0) {
                        if let Some(lt) =
                            try_build_lt_from_matmul_geo(cuda, &geo.core, output.1, use_tf32)
                        {
                            return Ok(TypedForward::LtGemm(Box::new(lt)));
                        }
                    }
                }
            }
        }

        // Native cublasLt Tensor Core Batched Matmul fast path (Collapsed2d & CublasStridedBatched).
        if let Operation::Bmm(spec) = op {
            let (la, da) = inputs[0].unwrap();
            let (lb, db) = inputs[1].unwrap();
            if da == output.1 && db == output.1 {
                if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                    if let Ok(desc) = bmm_forward_desc(spec, la, lb, output.0) {
                        if let Some(lt) =
                            try_build_lt_from_bmm_desc(cuda, &desc, output.1, use_tf32)
                        {
                            return Ok(TypedForward::LtGemm(Box::new(lt)));
                        }
                    }
                }
            }
        }

        // Native cuDNN v9 Tensor Core Conv1d/2d & Transpose forward fast path (BF16/FP16/TF32, NCHW & NHWC).
        #[cfg(feature = "cudnn")]
        if matches!(
            op,
            Operation::Conv1d(_)
                | Operation::Conv2d(_)
                | Operation::ConvTranspose1d(_)
                | Operation::ConvTranspose2d(_)
        ) {
            let (lx, dx) = inputs[0].unwrap();
            let (lw, dw) = inputs[1].unwrap();
            if dx == output.1 && dw == output.1 {
                if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                    if let Some((plan, _)) = try_build_cudnn_tc_conv(
                        cuda,
                        op,
                        ConvGraphOp::Forward,
                        lx,
                        lw,
                        output.0,
                        output.1,
                        use_tf32,
                    ) {
                        return Ok(TypedForward::CudnnTcConv {
                            cuda: cuda.clone(),
                            plan: Box::new(plan),
                            dtype: output.1,
                            nlc: None,
                        });
                    }
                }
            }
        }

        if let Operation::Rope(spec) = op {
            let dtype = output.1;
            if matches!(dtype, DType::F32 | DType::Bf16 | DType::F16)
                && inputs[0].is_some_and(|(_, dt)| dt == dtype)
                && (dtype != DType::F32
                    || inputs[1].is_some()
                    || inputs[2].is_some()
                    || spec.layout() != RopeLayout::HalfSplit)
            {
                return Ok(TypedForward::TypedRope(Box::new(cuda::TypedRopePlan::new(
                    cuda,
                    dtype,
                    spec,
                    inputs[0].unwrap().0,
                    output.0,
                )?)));
            }
        }

        if let Operation::Sdpa(spec) = op {
            if !spec.is_standard_mask() {
                let dtype = output.1;
                let _ = sdpa_dtype_code(dtype)?;
                if inputs[0].is_some_and(|(_, dt)| dt == dtype)
                    && inputs[1].is_some_and(|(_, dt)| dt == dtype)
                    && inputs[2].is_some_and(|(_, dt)| dt == dtype)
                {
                    let qs = spec.query_shape();
                    let kvs = spec.kv_shape();
                    let qv = SdpaView4::new(inputs[0].unwrap().0, &qs, false)?;
                    let kv = SdpaView4::new(inputs[1].unwrap().0, &kvs, false)?;
                    let vv = SdpaView4::new(inputs[2].unwrap().0, &kvs, false)?;
                    let ov = SdpaView4::new(output.0, &qs, true)?;
                    // SAFETY: retained live CUDA session; configures opt-in SMEM outside capture.
                    check(unsafe { fa_cuda_sdpa_masked_prepare(cuda.session.ptr()) })?;
                    let state = Rc::new(RefCell::new(MaskedSdpaTapeState::new(
                        *spec,
                        dtype,
                        ov,
                        allow_nondeterministic_sdpa(cuda),
                    )));
                    *self.last_masked_sdpa.borrow_mut() = Some(Rc::clone(&state));
                    return Ok(TypedForward::MaskedSdpa {
                        cuda: cuda.clone(),
                        state,
                        qv,
                        kv,
                        vv,
                        ov,
                    });
                }
            }
        }

        if all_f32 {
            return Ok(TypedForward::DirectF32(
                self.gpu.forward_plan(op, inputs, output)?,
            ));
        }

        // Native BF16/FP16 Tensor Core FlashAttention-2 forward fast path (supports strided Q/K/V views).
        if let Operation::Sdpa(spec) = op {
            let dtype = output.1;
            if is_half_dtype(dtype)
                && is_dense_zero_offset(output.0)
                && inputs.iter().flatten().all(|&(_, dt)| dt == dtype)
            {
                let qs = spec.query_shape();
                let kvs = spec.kv_shape();
                let qv = SdpaView4::new(inputs[0].unwrap().0, &qs, false)?;
                let kv = SdpaView4::new(inputs[1].unwrap().0, &kvs, false)?;
                let vv = SdpaView4::new(inputs[2].unwrap().0, &kvs, false)?;
                let ov = SdpaView4::new(output.0, &qs, true)?;
                if matches!(spec.head_dim(), 32 | 64 | 80 | 96 | 128 | 256) && !qs.is_empty() {
                    // SAFETY: retained live CUDA session.
                    check(unsafe {
                        match dtype {
                            DType::Bf16 => fa_cuda_sdpa_bf16_prepare(cuda.session.ptr()),
                            DType::F16 => fa_cuda_sdpa_f16_prepare(cuda.session.ptr()),
                            _ => unreachable!(),
                        }
                    })?;
                }
                let allow_fused = cuda.compute_capability().is_ok_and(|(maj, _)| maj >= 8)
                    && allow_nondeterministic_sdpa(cuda)
                    && matches!(spec.head_dim(), 64 | 96 | 128 | 256)
                    && !qs.is_empty()
                    && !kvs.is_empty();
                let state = Rc::new(RefCell::new(HalfSdpaTapeState::new(
                    *spec,
                    dtype,
                    allow_fused,
                )));
                *self.last_half_sdpa.borrow_mut() = Some(Rc::clone(&state));
                return Ok(TypedForward::HalfSdpa {
                    cuda: cuda.clone(),
                    state,
                    qv,
                    kv,
                    vv,
                    ov,
                });
            }
        }

        // Native 128-bit vectorized BF16/FP16 LayerNorm / RmsNorm fast path.
        if let Operation::Norm(spec) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) {
                let (la, da) = inputs[0].unwrap();
                if da == dtype && is_dense_zero_offset(la) && is_dense_zero_offset(output.0) {
                    let rows = spec.groups() as u64;
                    let cols = spec.inner_len() as u64;
                    let inv_rms_state = if spec.kind() == NormKind::RmsNorm {
                        let st = Rc::new(RefCell::new(HalfRmsNormState {
                            rows,
                            cols,
                            inv_rms: None,
                        }));
                        *self.last_half_rmsnorm.borrow_mut() = Some(Rc::clone(&st));
                        Some(st)
                    } else {
                        None
                    };
                    return Ok(TypedForward::HalfNorm {
                        cuda: cuda.clone(),
                        dtype,
                        kind: spec.kind(),
                        rows,
                        cols,
                        eps: spec.eps(),
                        inv_rms_state,
                    });
                }
            }
        }

        // Native 128-bit vectorized BF16/FP16 Unary forward fast path.
        if let Operation::Unary(uop) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) {
                if let Some((la, da)) = inputs[0] {
                    if da == dtype && is_dense_zero_offset(la) && is_dense_zero_offset(output.0) {
                        return Ok(TypedForward::HalfUnary {
                            cuda: cuda.clone(),
                            dtype,
                            op: *uop,
                            len: output.0.shape().len() as u64,
                        });
                    }
                }
            }
        }

        // Native 128-bit vectorized BF16/FP16 Binary forward fast path (dense, trailing [C], and channel [1,C,1] broadcast).
        if let Operation::Binary(bop) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) {
                if let (Some((la, da)), Some((lb, db))) = (inputs[0], inputs[1]) {
                    if da == dtype && db == dtype {
                        if let Some((b_len, b_inner_stride)) =
                            single_axis_broadcast_geometry(la, lb, output.0)
                        {
                            return Ok(TypedForward::HalfBinary {
                                cuda: cuda.clone(),
                                dtype,
                                op: *bop,
                                len: output.0.shape().len() as u64,
                                b_len,
                                b_inner_stride,
                            });
                        }
                    }
                }
            }
        }

        // Preallocated FP32 conversion scratch route (0 hot allocs, CUDA Graph capture safe).
        let mut input_casts: [Option<cuda::CastPlan>; 4] = [None, None, None, None];
        let mut input_bufs: [Option<DeviceTensor>; 4] = [None, None, None, None];
        let mut input_layouts: [Option<Layout>; 4] = [None, None, None, None];
        for k in 0..4 {
            if let Some((layout, dt)) = inputs[k] {
                let contig = Layout::contiguous(layout.shape().dims())?;
                let spec = CastSpec::new(dt, DType::F32)?;
                input_casts[k] = Some(cuda::CastPlan::new(cuda, spec, layout, &contig)?);
                input_bufs[k] = Some(cuda.zeros(layout.shape().dims())?);
                input_layouts[k] = Some(contig);
            }
        }
        let out_layout = Layout::contiguous(output.0.shape().dims())?;
        let out_buf = cuda.zeros(output.0.shape().dims())?;
        let out_cast = cuda::CastPlan::new(
            cuda,
            CastSpec::new(DType::F32, output.1)?,
            &out_layout,
            output.0,
        )?;
        let f32_inputs = [
            input_layouts[0].as_ref().map(|l| (l, DType::F32)),
            input_layouts[1].as_ref().map(|l| (l, DType::F32)),
            input_layouts[2].as_ref().map(|l| (l, DType::F32)),
            input_layouts[3].as_ref().map(|l| (l, DType::F32)),
        ];
        let inner = self
            .gpu
            .forward_plan(op, f32_inputs, (&out_layout, DType::F32))?;
        Ok(TypedForward::Promoted(Box::new(PromotedForward {
            inner,
            input_casts,
            input_bufs,
            input_layouts,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn backward_plan(
        &self,
        op: &Operation,
        operand: usize,
        inputs: [Option<(&Layout, DType)>; 4],
        upstream: (&Layout, DType),
        output: (&Layout, DType),
    ) -> Result<TypedBackward> {
        let cuda = &self.gpu.0;
        match op {
            Operation::ComplexConj => {
                return Ok(TypedBackward::ComplexConj(Box::new(
                    cuda::ComplexConjBackward::new(cuda, upstream.0, output.0)?,
                )));
            }
            Operation::ComplexBinary(op) => {
                let dense = output.0.shape() == upstream.0.shape()
                    && is_dense_zero_offset(upstream.0)
                    && is_dense_zero_offset(output.0);
                return Ok(TypedBackward::ComplexBinary {
                    plan: Box::new(cuda::ComplexBinaryBackward::new(
                        cuda,
                        *op,
                        operand,
                        inputs[0].unwrap().0,
                        inputs[1].unwrap().0,
                        upstream.0,
                        output.0,
                    )?),
                    op: *op,
                    dense,
                });
            }
            Operation::ComplexAbs { eps } => {
                return Ok(TypedBackward::ComplexAbs(Box::new(
                    cuda::ComplexAbsBackward::new(
                        cuda,
                        inputs[0].unwrap().0,
                        upstream.0,
                        output.0,
                        *eps,
                    )?,
                )));
            }
            Operation::Embedding(spec) => {
                if operand != 0 {
                    return Err(invalid(
                        "CUDA embedding only differentiates with respect to table",
                    ));
                }
                let (_, i_dt) = inputs[1].ok_or_else(|| invalid("embedding indices missing"))?;
                if !is_dense_zero_offset(upstream.0) || !is_dense_zero_offset(output.0) {
                    return Err(invalid(
                        "CUDA embedding backward requires contiguous tensors",
                    ));
                }
                return Ok(TypedBackward::Embedding(Box::new(
                    cuda::TypedEmbeddingBackward::new(cuda, spec.clone(), output.1, i_dt)?,
                )));
            }
            Operation::IndexSelect(spec) => {
                if operand != 0 {
                    return Err(invalid(
                        "CUDA index_select only differentiates with respect to input",
                    ));
                }
                let (_, i_dt) = inputs[1].ok_or_else(|| invalid("index_select indices missing"))?;
                if !is_dense_zero_offset(upstream.0) || !is_dense_zero_offset(output.0) {
                    return Err(invalid(
                        "CUDA index_select backward requires contiguous tensors",
                    ));
                }
                return Ok(TypedBackward::IndexSelect(Box::new(
                    cuda::IndexSelectBackward::new(cuda, spec.clone(), output.1, i_dt)?,
                )));
            }
            Operation::Gather(spec) => {
                if operand != 0 {
                    return Err(invalid(
                        "CUDA gather only differentiates with respect to input",
                    ));
                }
                let (_, i_dt) = inputs[1].ok_or_else(|| invalid("gather indices missing"))?;
                if !is_dense_zero_offset(upstream.0) || !is_dense_zero_offset(output.0) {
                    return Err(invalid("CUDA gather backward requires contiguous tensors"));
                }
                return Ok(TypedBackward::Gather(Box::new(cuda::GatherBackward::new(
                    cuda,
                    spec.clone(),
                    output.1,
                    i_dt,
                )?)));
            }
            Operation::ScatterAdd(spec) => {
                if operand == 0 {
                    let (_, i_dt) =
                        inputs[1].ok_or_else(|| invalid("scatter_add indices missing"))?;
                    if !is_dense_zero_offset(upstream.0) || !is_dense_zero_offset(output.0) {
                        return Err(invalid(
                            "CUDA scatter_add backward requires contiguous tensors",
                        ));
                    }
                    return Ok(TypedBackward::ScatterAdd(Box::new(
                        cuda::ScatterAddBackward::new(cuda, spec.clone(), output.1, i_dt)?,
                    )));
                }
                if operand == 2 {
                    return Ok(TypedBackward::Cast(Box::new(cuda::CastBackward::new(
                        cuda,
                        CastSpec::new(output.1, upstream.1)?,
                        upstream.0,
                        output.0,
                    )?)));
                }
                return Err(invalid("CUDA scatter_add indices are not differentiable"));
            }
            _ => {}
        }
        if let Operation::Cast(spec) = op {
            return Ok(TypedBackward::Cast(Box::new(cuda::CastBackward::new(
                cuda, *spec, upstream.0, output.0,
            )?)));
        }
        let all_f32 = upstream.1 == DType::F32
            && output.1 == DType::F32
            && inputs.iter().flatten().all(|&(_, dt)| dt == DType::F32);

        // Native cublasLt Tensor Core / Warp GEMV Matmul backward fast path.
        if matches!(op, Operation::Matmul) && upstream.1 == output.1 {
            let (la, da) = inputs[0].unwrap();
            let (lb, db) = inputs[1].unwrap();
            if da == output.1 && db == output.1 {
                if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                    let bin_op = if operand == 0 {
                        BinaryOperand::Left
                    } else {
                        BinaryOperand::Right
                    };
                    if let Ok(geo) = MatmulBackwardGeo::new(bin_op, la, lb, upstream.0, output.0) {
                        if let Some(lt) =
                            try_build_lt_from_matmul_geo(cuda, &geo.core, output.1, use_tf32)
                        {
                            return Ok(TypedBackward::LtGemm {
                                op: Box::new(lt),
                                operand,
                            });
                        }
                    }
                }
            }
        }

        // Native cublasLt Tensor Core Batched Matmul backward fast path.
        if let Operation::Bmm(spec) = op {
            if upstream.1 == output.1 {
                let (la, da) = inputs[0].unwrap();
                let (lb, db) = inputs[1].unwrap();
                if da == output.1 && db == output.1 {
                    if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                        let bin_op = if operand == 0 {
                            BinaryOperand::Left
                        } else {
                            BinaryOperand::Right
                        };
                        if let Ok(desc) =
                            bmm_backward_desc(spec, bin_op, la, lb, upstream.0, output.0)
                        {
                            if let Some(lt) =
                                try_build_lt_from_bmm_desc(cuda, &desc, output.1, use_tf32)
                            {
                                return Ok(TypedBackward::LtGemm {
                                    op: Box::new(lt),
                                    operand,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Native cuDNN v9 Tensor Core Conv1d/2d & Transpose backward fast path (dX / dW).
        #[cfg(feature = "cudnn")]
        if matches!(
            op,
            Operation::Conv1d(_)
                | Operation::Conv2d(_)
                | Operation::ConvTranspose1d(_)
                | Operation::ConvTranspose2d(_)
        ) && upstream.1 == output.1
        {
            let (lx, dx) = inputs[0].unwrap();
            let (lw, dw) = inputs[1].unwrap();
            if dx == output.1 && dw == output.1 {
                if let Some(use_tf32) = lt_dtype_supported(cuda, output.1) {
                    let op_kind = if operand == 0 {
                        ConvGraphOp::BackwardData
                    } else {
                        ConvGraphOp::BackwardFilter
                    };
                    if let Some((plan, transposed)) = try_build_cudnn_tc_conv(
                        cuda, op, op_kind, lx, lw, upstream.0, output.1, use_tf32,
                    ) {
                        return Ok(TypedBackward::CudnnTcConv {
                            cuda: cuda.clone(),
                            plan: Box::new(plan),
                            operand,
                            transposed,
                            dtype: output.1,
                            nlc: None,
                        });
                    }
                }
            }
        }

        if let Operation::Rope(spec) = op {
            let dtype = output.1;
            if matches!(dtype, DType::F32 | DType::Bf16 | DType::F16)
                && upstream.1 == dtype
                && (dtype != DType::F32
                    || inputs[1].is_some()
                    || inputs[2].is_some()
                    || spec.layout() != RopeLayout::HalfSplit)
            {
                return Ok(TypedBackward::TypedRope {
                    plan: Box::new(cuda::TypedRopeBackward::new(
                        cuda, dtype, spec, upstream.0, output.0,
                    )?),
                    has_pos_offset: inputs[2].is_some(),
                });
            }
        }

        if let Operation::Sdpa(spec) = op {
            if !spec.is_standard_mask() {
                let dtype = upstream.1;
                if matches!(dtype, DType::F32 | DType::Bf16 | DType::F16)
                    && inputs[0].is_some_and(|(_, dt)| dt == dtype)
                    && inputs[1].is_some_and(|(_, dt)| dt == dtype)
                    && inputs[2].is_some_and(|(_, dt)| dt == dtype)
                {
                    if let Some(state) = self.last_masked_sdpa.borrow().clone() {
                        let matches_state = {
                            let st = state.borrow();
                            st.spec == *spec && st.dtype == dtype
                        };
                        if matches_state {
                            let qs = spec.query_shape();
                            let kvs = spec.kv_shape();
                            let qv = SdpaView4::new(inputs[0].unwrap().0, &qs, false)?;
                            let kv = SdpaView4::new(inputs[1].unwrap().0, &kvs, false)?;
                            let vv = SdpaView4::new(inputs[2].unwrap().0, &kvs, false)?;
                            let dyv = SdpaView4::new(upstream.0, &qs, false)?;
                            let outv = match operand {
                                0 => Some(SdpaView4::new(output.0, &qs, true)?),
                                1 | 2 => Some(SdpaView4::new(output.0, &kvs, true)?),
                                3 => {
                                    if !output.0.is_contiguous() || output.0.offset() != 0 {
                                        return Err(invalid(
                                            "CUDA MaskedSdpa dBias output must be contiguous",
                                        ));
                                    }
                                    None
                                }
                                _ => {
                                    return Err(invalid("invalid SDPA backward operand index"));
                                }
                            };
                            let mut cache_layout = None;
                            let mut cache_copy = None;
                            {
                                let mut st = state.borrow_mut();
                                if st.launch_operand.is_none() {
                                    st.launch_operand = Some(operand);
                                    if !qs.is_empty() {
                                        let bh = spec.batch() * spec.num_heads();
                                        st.lse = Some(cuda.zeros([bh, spec.seq_q()])?);
                                        st.d_row = Some(cuda.zeros([bh, spec.seq_q()])?);
                                    }
                                }
                                let is_launcher = st.launch_operand == Some(operand);
                                match operand {
                                    0 => {
                                        st.has_dq = true;
                                        if st.allow_nondet
                                            && !qs.is_empty()
                                            && st.dq_accum.is_none()
                                        {
                                            st.dq_accum = Some(cuda.zeros(qs.dims())?);
                                        }
                                    }
                                    1 => {
                                        st.has_dk = true;
                                        if !is_launcher && !kvs.is_empty() {
                                            st.dk_cache =
                                                Some(cuda.zeros_typed(dtype, kvs.dims())?);
                                            let cl = Layout::contiguous(kvs.dims())?;
                                            let cp = cuda::CastBackward::new(
                                                cuda,
                                                CastSpec::new(dtype, dtype)?,
                                                &cl,
                                                output.0,
                                            )?;
                                            cache_layout = Some(cl);
                                            cache_copy = Some(Box::new(cp));
                                        }
                                    }
                                    2 => {
                                        st.has_dv = true;
                                        if !is_launcher && !kvs.is_empty() {
                                            st.dv_cache =
                                                Some(cuda.zeros_typed(dtype, kvs.dims())?);
                                            let cl = Layout::contiguous(kvs.dims())?;
                                            let cp = cuda::CastBackward::new(
                                                cuda,
                                                CastSpec::new(dtype, dtype)?,
                                                &cl,
                                                output.0,
                                            )?;
                                            cache_layout = Some(cl);
                                            cache_copy = Some(Box::new(cp));
                                        }
                                    }
                                    3 => {
                                        st.has_dbias = true;
                                        let SdpaMask::AdditiveBias {
                                            mask_batch,
                                            mask_heads,
                                            bias_dtype,
                                        } = spec.mask()
                                        else {
                                            return Err(invalid(
                                                "dBias backward requires AdditiveBias mask",
                                            ));
                                        };
                                        if output.1 != bias_dtype {
                                            return Err(invalid(
                                                "CUDA MaskedSdpa dBias dtype mismatch",
                                            ));
                                        }
                                        if st.allow_nondet && st.dbias_accum.is_none() {
                                            st.dbias_accum = Some(cuda.zeros([
                                                mask_batch,
                                                mask_heads,
                                                spec.seq_q(),
                                                spec.seq_k(),
                                            ])?);
                                        }
                                        if !is_launcher {
                                            let dims = output.0.shape().dims();
                                            st.dbias_cache =
                                                Some(cuda.zeros_typed(bias_dtype, dims)?);
                                            let cl = Layout::contiguous(dims)?;
                                            let cp = cuda::CastBackward::new(
                                                cuda,
                                                CastSpec::new(bias_dtype, bias_dtype)?,
                                                &cl,
                                                output.0,
                                            )?;
                                            cache_layout = Some(cl);
                                            cache_copy = Some(Box::new(cp));
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                            }
                            return Ok(TypedBackward::MaskedSdpa {
                                cuda: cuda.clone(),
                                state,
                                operand,
                                qv,
                                kv,
                                vv,
                                dyv,
                                outv,
                                cache_layout,
                                cache_copy,
                            });
                        }
                    }
                }
            }
        }

        if all_f32 {
            return Ok(TypedBackward::DirectF32(
                self.gpu
                    .backward_plan(op, operand, inputs, upstream, output)?,
            ));
        }

        // Native BF16/FP16 Tensor Core FlashAttention-2 backward fast path (supports strided output views).
        if let Operation::Sdpa(spec) = op {
            let dtype = output.1;
            if is_half_dtype(dtype)
                && upstream.1 == dtype
                && output.0.is_non_overlapping()
                && inputs.iter().flatten().all(|&(_, dt)| dt == dtype)
            {
                if let Some(state) = self.last_half_sdpa.borrow().clone() {
                    let match_state = {
                        let st = state.borrow();
                        st.spec == *spec && st.dtype == dtype
                    };
                    if match_state {
                        let qs = spec.query_shape();
                        let kvs = spec.kv_shape();
                        let qv = SdpaView4::new(inputs[0].unwrap().0, &qs, false)?;
                        let kv = SdpaView4::new(inputs[1].unwrap().0, &kvs, false)?;
                        let vv = SdpaView4::new(inputs[2].unwrap().0, &kvs, false)?;
                        let dyv = SdpaView4::new(upstream.0, &qs, false)?;
                        let target_shape = if operand == 0 { &qs } else { &kvs };
                        let outv = SdpaView4::new(output.0, target_shape, true)?;
                        {
                            let mut st = state.borrow_mut();
                            if st.lse.is_none() && !qs.is_empty() {
                                let bh = spec.batch() * spec.num_heads();
                                st.lse = Some(cuda.zeros([bh, spec.seq_q()])?);
                                st.d_row = Some(cuda.zeros([bh, spec.seq_q()])?);
                                st.prep_operand = Some(operand);
                            }
                            if operand == 0 {
                                st.has_dq = true;
                            }
                            if operand == 1 {
                                st.has_dk = true;
                                if st.allow_fused && st.has_dq && !kvs.is_empty() {
                                    if st.dq_accum.is_none() {
                                        st.dq_accum = Some(cuda.zeros(qs.dims())?);
                                        st.dq_accum_owner = Some(operand);
                                    }
                                    if st.dk_cache.is_none() {
                                        st.dk_cache = Some(cuda.zeros_typed(dtype, kvs.dims())?);
                                    }
                                }
                            }
                            if operand == 2 {
                                st.has_dv = true;
                                if st.allow_fused && st.has_dq && !kvs.is_empty() {
                                    if st.dq_accum.is_none() {
                                        st.dq_accum = Some(cuda.zeros(qs.dims())?);
                                        st.dq_accum_owner = Some(operand);
                                    }
                                    if st.dv_cache.is_none() {
                                        st.dv_cache = Some(cuda.zeros_typed(dtype, kvs.dims())?);
                                    }
                                } else if st.has_dk && st.dv_cache.is_none() && !kvs.is_empty() {
                                    st.dv_cache = Some(cuda.zeros_typed(dtype, kvs.dims())?);
                                }
                            }
                        }
                        return Ok(TypedBackward::HalfSdpa {
                            cuda: cuda.clone(),
                            state,
                            operand,
                            qv,
                            kv,
                            vv,
                            dyv,
                            outv,
                        });
                    }
                }
            }
        }

        // Native 128-bit vectorized BF16/FP16 LayerNorm / RmsNorm backward fast path.
        if let Operation::Norm(spec) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) && upstream.1 == dtype {
                let (la, da) = inputs[0].unwrap();
                if da == dtype
                    && is_dense_zero_offset(la)
                    && is_dense_zero_offset(upstream.0)
                    && is_dense_zero_offset(output.0)
                {
                    let rows = spec.groups() as u64;
                    let cols = spec.inner_len() as u64;
                    let inv_rms_state = if spec.kind() == NormKind::RmsNorm {
                        if let Some(st) = self.last_half_rmsnorm.borrow().clone() {
                            let mut borrow = st.borrow_mut();
                            if borrow.rows == rows && borrow.cols == cols {
                                if borrow.inv_rms.is_none() && rows > 0 && cols > 0 {
                                    borrow.inv_rms = Some(cuda.zeros([rows as usize])?);
                                }
                                drop(borrow);
                                Some(st)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    return Ok(TypedBackward::HalfNorm {
                        cuda: cuda.clone(),
                        dtype,
                        kind: spec.kind(),
                        rows,
                        cols,
                        eps: spec.eps(),
                        x_slot: 0,
                        inv_rms_state,
                    });
                }
            }
        }

        // Native 128-bit vectorized BF16/FP16 Unary backward fast path.
        if let Operation::Unary(uop) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) && upstream.1 == dtype {
                if let Some((la, da)) = inputs[0] {
                    if da == dtype
                        && is_dense_zero_offset(la)
                        && is_dense_zero_offset(upstream.0)
                        && is_dense_zero_offset(output.0)
                    {
                        return Ok(TypedBackward::HalfUnary {
                            cuda: cuda.clone(),
                            dtype,
                            op: *uop,
                            len: output.0.shape().len() as u64,
                        });
                    }
                }
            }
        }

        // Native 128-bit vectorized BF16/FP16 Binary backward fast path (including broadcast-bias Add reduction).
        if let Operation::Binary(bop) = op {
            let dtype = output.1;
            if is_half_dtype(dtype) && upstream.1 == dtype {
                if let (Some((la, da)), Some((lb, db))) = (inputs[0], inputs[1]) {
                    if da == dtype
                        && db == dtype
                        && is_dense_zero_offset(upstream.0)
                        && upstream.0.shape() == la.shape()
                    {
                        if let Some((b_len, b_inner_stride)) =
                            single_axis_broadcast_geometry(la, lb, upstream.0)
                        {
                            if is_dense_zero_offset(output.0)
                                && ((operand == 0 && output.0.shape() == la.shape())
                                    || (operand == 1
                                        && b_len == 0
                                        && output.0.shape() == lb.shape()))
                            {
                                return Ok(TypedBackward::HalfBinary {
                                    cuda: cuda.clone(),
                                    dtype,
                                    op: *bop,
                                    operand,
                                    len: output.0.shape().len() as u64,
                                    b_len,
                                    b_inner_stride,
                                });
                            }
                            if *bop == BinaryOp::Add
                                && operand == 1
                                && b_len > 0
                                && is_dense_zero_offset(output.0)
                                && output.0.shape() == lb.shape()
                            {
                                let denom = b_len.saturating_mul(b_inner_stride);
                                if let Some(outer) =
                                    (upstream.0.shape().len() as u64).checked_div(denom)
                                {
                                    return Ok(TypedBackward::HalfAddBiasBwd {
                                        cuda: cuda.clone(),
                                        dtype,
                                        outer,
                                        b_len,
                                        inner_stride: b_inner_stride,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Preallocated FP32 conversion scratch route.
        let mut input_layouts: [Option<Layout>; 4] = [None, None, None, None];
        for k in 0..4 {
            if let Some((layout, _)) = inputs[k] {
                input_layouts[k] = Some(Layout::contiguous(layout.shape().dims())?);
            }
        }
        let upstream_layout = Layout::contiguous(upstream.0.shape().dims())?;
        let out_layout = Layout::contiguous(output.0.shape().dims())?;
        let f32_inputs = [
            input_layouts[0].as_ref().map(|l| (l, DType::F32)),
            input_layouts[1].as_ref().map(|l| (l, DType::F32)),
            input_layouts[2].as_ref().map(|l| (l, DType::F32)),
            input_layouts[3].as_ref().map(|l| (l, DType::F32)),
        ];
        let inner = self.gpu.backward_plan(
            op,
            operand,
            f32_inputs,
            (&upstream_layout, DType::F32),
            (&out_layout, DType::F32),
        )?;
        let deps = Gpu::dependencies(&inner);
        let mut input_casts: [Option<cuda::CastPlan>; 4] = [None, None, None, None];
        let mut input_bufs: [Option<DeviceTensor>; 4] = [None, None, None, None];
        for k in 0..4 {
            if deps[k] {
                if let Some((layout, dt)) = inputs[k] {
                    let contig = input_layouts[k].as_ref().unwrap();
                    let spec = CastSpec::new(dt, DType::F32)?;
                    input_casts[k] = Some(cuda::CastPlan::new(cuda, spec, layout, contig)?);
                    input_bufs[k] = Some(cuda.zeros(layout.shape().dims())?);
                }
            } else {
                input_layouts[k] = None;
            }
        }
        let upstream_cast = cuda::CastPlan::new(
            cuda,
            CastSpec::new(upstream.1, DType::F32)?,
            upstream.0,
            &upstream_layout,
        )?;
        let upstream_buf = cuda.zeros(upstream.0.shape().dims())?;
        let out_buf = cuda.zeros(output.0.shape().dims())?;
        let out_cast = cuda::CastBackward::new(
            cuda,
            CastSpec::new(output.1, DType::F32)?,
            &out_layout,
            output.0,
        )?;
        Ok(TypedBackward::Promoted(Box::new(PromotedBackward {
            inner,
            deps,
            input_casts,
            input_bufs,
            input_layouts,
            upstream_cast,
            upstream_buf,
            upstream_layout,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn dependencies(plan: &TypedBackward) -> [bool; 4] {
        match plan {
            TypedBackward::DirectF32(p) => Gpu::dependencies(p),
            TypedBackward::ComplexConj(_) => [false; 4],
            TypedBackward::ComplexBinary { plan: p, .. } => [
                p.input_required() && p.operand() == 1,
                p.input_required() && p.operand() == 0,
                false,
                false,
            ],
            TypedBackward::ComplexAbs(_) => [true, false, false, false],
            TypedBackward::Embedding(_)
            | TypedBackward::IndexSelect(_)
            | TypedBackward::Gather(_)
            | TypedBackward::ScatterAdd(_) => [false, true, false, false],
            TypedBackward::Cast(p) => [p.input_required(), false, false, false],
            TypedBackward::LtGemm { operand, .. } => {
                if *operand == 0 {
                    [false, true, false, false]
                } else {
                    [true, false, false, false]
                }
            }
            #[cfg(feature = "cudnn")]
            TypedBackward::CudnnTcConv { operand, .. } => {
                if *operand == 0 {
                    [false, true, false, false]
                } else {
                    [true, false, false, false]
                }
            }
            TypedBackward::HalfNorm { x_slot, .. } => [*x_slot == 0, false, *x_slot == 2, false],
            TypedBackward::HalfUnary { op, .. } => [*op != UnaryOp::Neg, false, false, false],
            TypedBackward::HalfBinary { op, operand, .. } => {
                if *operand == 0 {
                    [
                        false,
                        matches!(op, BinaryOp::Mul | BinaryOp::Div),
                        false,
                        false,
                    ]
                } else {
                    [
                        matches!(op, BinaryOp::Mul | BinaryOp::Div),
                        *op == BinaryOp::Div,
                        false,
                        false,
                    ]
                }
            }
            TypedBackward::HalfAddBiasBwd { .. } => [false, false, false, false],
            TypedBackward::HalfSwiGluBwd { .. } | TypedBackward::HalfBiasSiluBwd { .. } => {
                [true, true, false, false]
            }
            TypedBackward::HalfSquareF32PendingBwd { .. } => [true, true, false, false],
            TypedBackward::HalfSquareReduceBwd { has_sub, .. } => [true, *has_sub, false, false],
            TypedBackward::HalfSdpa { state, operand, .. } => {
                let st = state.borrow();
                if st.direct_targets {
                    if st.direct_launch_operand == Some(*operand) {
                        if !st.has_dq && !st.has_dk && st.has_dv {
                            [true, true, false, false]
                        } else {
                            [true, true, true, false]
                        }
                    } else {
                        [false, false, false, false]
                    }
                } else {
                    match *operand {
                        0 => [true, true, true, false],
                        1 => {
                            if st.use_fused() {
                                [false, false, false, false]
                            } else {
                                [true, true, true, false]
                            }
                        }
                        _ => {
                            if st.use_fused() || st.has_dk {
                                [false, false, false, false]
                            } else {
                                [true, true, false, false]
                            }
                        }
                    }
                }
            }
            TypedBackward::TypedRope {
                plan,
                has_pos_offset,
            } => [
                false,
                plan.spec().max_segments().is_some(),
                *has_pos_offset || plan.spec().has_dynamic_pos_offset(),
                false,
            ],
            TypedBackward::MaskedSdpa { state, operand, .. } => {
                let st = state.borrow();
                if st.launch_operand == Some(*operand) {
                    let need_v = st.has_dq
                        || st.has_dk
                        || st.has_dbias
                        || matches!(st.spec.mask(), SdpaMask::AdditiveBias { .. });
                    [true, true, need_v, st.spec.requires_mask_input()]
                } else {
                    [false, false, false, false]
                }
            }
            TypedBackward::Promoted(p) => p.deps,
        }
    }

    fn forward_memory(plan: &TypedForward) -> PlanMemory {
        match plan {
            TypedForward::DirectF32(p) => Gpu::forward_memory(p),
            TypedForward::ComplexConj(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::ComplexBinary(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::ComplexAbs(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::Embedding(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::IndexSelect(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::Gather(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::ScatterAdd(p) => PlanMemory {
                shared: p.static_shared_bytes(),
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedForward::Cast(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::LtGemm(op) => PlanMemory {
                metadata: op.plan.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            #[cfg(feature = "cudnn")]
            TypedForward::CudnnTcConv { plan, nlc, .. } => PlanMemory {
                workspace: plan
                    .workspace_bytes()
                    .saturating_add(nlc.as_ref().map_or(0, |a| a.borrow().fwd_workspace_bytes())),
                metadata: plan.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::NoOp
            | TypedForward::HalfNorm { .. }
            | TypedForward::HalfResidualRmsNorm { .. }
            | TypedForward::HalfStePass { .. }
            | TypedForward::HalfUnary { .. }
            | TypedForward::HalfBinary { .. }
            | TypedForward::HalfSwiGlu { .. }
            | TypedForward::HalfBiasSilu { .. }
            | TypedForward::HalfSubSquarePending { .. }
            | TypedForward::HalfSquareF32Pending { .. }
            | TypedForward::HalfSquareReduce { .. } => PlanMemory {
                metadata: size_of::<TypedForward>(),
                ..PlanMemory::default()
            },
            TypedForward::HalfSdpa { .. } | TypedForward::MaskedSdpa { .. } => PlanMemory {
                metadata: size_of::<TypedForward>(),
                ..PlanMemory::default()
            },
            TypedForward::TypedRope(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                shared: p.shared_memory_bytes_per_block(),
                ..PlanMemory::default()
            },
            TypedForward::Promoted(p) => {
                let mut scratch =
                    p.out_buf.shape().len() * size_of::<f32>() + p.out_cast.workspace_bytes();
                for b in p.input_bufs.iter().flatten() {
                    scratch = scratch.saturating_add(b.shape().len() * size_of::<f32>());
                }
                for c in p.input_casts.iter().flatten() {
                    scratch = scratch.saturating_add(c.workspace_bytes());
                }
                add_mem(
                    Gpu::forward_memory(&p.inner),
                    PlanMemory {
                        workspace: scratch,
                        metadata: size_of::<PromotedForward>(),
                        ..PlanMemory::default()
                    },
                )
            }
        }
    }

    fn backward_memory(plan: &TypedBackward) -> PlanMemory {
        match plan {
            TypedBackward::DirectF32(p) => Gpu::backward_memory(p),
            TypedBackward::ComplexConj(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::ComplexBinary { plan: p, .. } => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::ComplexAbs(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::Embedding(p) => PlanMemory {
                shared: p.static_shared_bytes(),
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::IndexSelect(p) => PlanMemory {
                shared: p.static_shared_bytes(),
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::Gather(p) => PlanMemory {
                shared: p.static_shared_bytes(),
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::ScatterAdd(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of_val(&**p),
                ..PlanMemory::default()
            },
            TypedBackward::Cast(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedBackward::LtGemm { op, .. } => PlanMemory {
                metadata: op.plan.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            #[cfg(feature = "cudnn")]
            TypedBackward::CudnnTcConv {
                plan, operand, nlc, ..
            } => PlanMemory {
                workspace: plan
                    .workspace_bytes()
                    .saturating_add(nlc.as_ref().map_or(0, |a| {
                        let aux = a.borrow();
                        if aux.bwd_mem_owner == Some(*operand) {
                            aux.bwd_workspace_bytes()
                        } else {
                            0
                        }
                    })),
                metadata: plan.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedBackward::HalfNorm { inv_rms_state, .. } => PlanMemory {
                workspace: inv_rms_state.as_ref().map_or(0, |s| {
                    s.borrow()
                        .inv_rms
                        .as_ref()
                        .map_or(0, |t| t.shape().len() * size_of::<f32>())
                }),
                metadata: size_of::<TypedBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::HalfUnary { .. }
            | TypedBackward::HalfBinary { .. }
            | TypedBackward::HalfAddBiasBwd { .. }
            | TypedBackward::HalfSwiGluBwd { .. }
            | TypedBackward::HalfBiasSiluBwd { .. }
            | TypedBackward::HalfSquareF32PendingBwd { .. }
            | TypedBackward::HalfSquareReduceBwd { .. } => PlanMemory {
                metadata: size_of::<TypedBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::HalfSdpa { state, operand, .. } => {
                let st = state.borrow();
                let mut workspace = 0usize;
                if st.prep_operand == Some(*operand) {
                    workspace = workspace
                        .saturating_add(
                            st.lse
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        )
                        .saturating_add(
                            st.d_row
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        );
                }
                if st.dq_accum_owner == Some(*operand) {
                    workspace = workspace.saturating_add(
                        st.dq_accum
                            .as_ref()
                            .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                    );
                }
                if *operand == 1 {
                    workspace = workspace.saturating_add(
                        st.dk_cache.as_ref().map_or(0, DeviceTypedTensor::byte_len),
                    );
                }
                if *operand == 2 {
                    workspace = workspace.saturating_add(
                        st.dv_cache.as_ref().map_or(0, DeviceTypedTensor::byte_len),
                    );
                }
                PlanMemory {
                    workspace,
                    metadata: size_of::<TypedBackward>()
                        + if st.prep_operand == Some(*operand) {
                            size_of::<HalfSdpaTapeState>()
                        } else {
                            0
                        },
                    ..PlanMemory::default()
                }
            }
            TypedBackward::TypedRope { plan, .. } => PlanMemory {
                workspace: plan.workspace_bytes(),
                metadata: plan.host_metadata_bytes(),
                shared: plan.shared_memory_bytes_per_block(),
                ..PlanMemory::default()
            },
            TypedBackward::MaskedSdpa { state, operand, .. } => {
                let st = state.borrow();
                let mut workspace = 0usize;
                if st.launch_operand == Some(*operand) {
                    workspace = workspace
                        .saturating_add(
                            st.lse
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        )
                        .saturating_add(
                            st.d_row
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        )
                        .saturating_add(
                            st.dq_accum
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        )
                        .saturating_add(
                            st.dbias_accum
                                .as_ref()
                                .map_or(0, |t| t.shape().len() * size_of::<f32>()),
                        );
                }
                if *operand == 1 {
                    workspace = workspace.saturating_add(
                        st.dk_cache.as_ref().map_or(0, DeviceTypedTensor::byte_len),
                    );
                }
                if *operand == 2 {
                    workspace = workspace.saturating_add(
                        st.dv_cache.as_ref().map_or(0, DeviceTypedTensor::byte_len),
                    );
                }
                if *operand == 3 {
                    workspace = workspace.saturating_add(
                        st.dbias_cache
                            .as_ref()
                            .map_or(0, DeviceTypedTensor::byte_len),
                    );
                }
                PlanMemory {
                    workspace,
                    metadata: size_of::<TypedBackward>()
                        + if st.launch_operand == Some(*operand) {
                            size_of::<MaskedSdpaTapeState>()
                        } else {
                            0
                        },
                    ..PlanMemory::default()
                }
            }
            TypedBackward::Promoted(p) => {
                let mut scratch = (p.upstream_buf.shape().len() + p.out_buf.shape().len())
                    * size_of::<f32>()
                    + p.upstream_cast.workspace_bytes()
                    + p.out_cast.workspace_bytes();
                for b in p.input_bufs.iter().flatten() {
                    scratch = scratch.saturating_add(b.shape().len() * size_of::<f32>());
                }
                for c in p.input_casts.iter().flatten() {
                    scratch = scratch.saturating_add(c.workspace_bytes());
                }
                add_mem(
                    Gpu::backward_memory(&p.inner),
                    PlanMemory {
                        workspace: scratch,
                        metadata: size_of::<PromotedBackward>(),
                        ..PlanMemory::default()
                    },
                )
            }
        }
    }

    fn project_memory(plan: &TypedProjection) -> PlanMemory {
        match plan {
            TypedProjection::DirectF32(p) | TypedProjection::Complex64(p) => Gpu::project_memory(p),
            TypedProjection::DirectHalfCopy { .. } => PlanMemory {
                metadata: size_of::<TypedProjection>(),
                ..PlanMemory::default()
            },
            TypedProjection::DirectHalfViewCopy { plan, .. } => PlanMemory {
                workspace: plan.workspace_bytes(),
                metadata: plan.host_metadata_bytes() + size_of::<Layout>(),
                ..PlanMemory::default()
            },
            TypedProjection::Promoted(p) => add_mem(
                Gpu::project_memory(&p.inner),
                PlanMemory {
                    workspace: (p.upstream_buf.shape().len() + p.out_buf.shape().len())
                        * size_of::<f32>()
                        + p.upstream_cast.workspace_bytes()
                        + p.out_cast.workspace_bytes(),
                    metadata: size_of::<PromotedProjection>(),
                    ..PlanMemory::default()
                },
            ),
        }
    }

    fn project_plan(
        &self,
        base: &Shape,
        view: &Layout,
        upstream: &Layout,
        dtype: DType,
        limit: usize,
    ) -> Result<TypedProjection> {
        let cuda = &self.gpu.0;
        if dtype == DType::Complex64 {
            let mut dims = base.dims().to_vec();
            dims.push(2);
            return Ok(TypedProjection::Complex64(Box::new(
                cuda::ViewBackward::new(cuda, dims, &view.as_real()?, &upstream.as_real()?, limit)?,
            )));
        }
        if dtype == DType::F32 {
            return Ok(TypedProjection::DirectF32(Box::new(
                self.gpu
                    .project_plan(base, view, upstream, DType::F32, limit)?,
            )));
        }
        if is_half_dtype(dtype)
            && is_dense_zero_offset(view)
            && is_dense_zero_offset(upstream)
            && view.shape().len() == base.len()
            && upstream.shape().len() == base.len()
        {
            return Ok(TypedProjection::DirectHalfCopy {
                cuda: cuda.clone(),
                dtype,
                len: base.len() as u64,
            });
        }
        if is_half_dtype(dtype)
            && view.is_non_overlapping()
            && view.shape().len() == base.len()
            && view.shape() == upstream.shape()
        {
            let spec = CastSpec::new(dtype, dtype)?;
            if let Ok(plan) = cuda::CastBackward::new(cuda, spec, upstream, view) {
                return Ok(TypedProjection::DirectHalfViewCopy {
                    plan: Box::new(plan),
                    view: view.clone(),
                });
            }
        }
        let upstream_layout = Layout::contiguous(upstream.shape().dims())?;
        let out_layout = Layout::contiguous(base.dims())?;
        let inner = self
            .gpu
            .project_plan(base, view, &upstream_layout, DType::F32, limit)?;
        let upstream_cast = cuda::CastPlan::new(
            cuda,
            CastSpec::new(dtype, DType::F32)?,
            upstream,
            &upstream_layout,
        )?;
        let upstream_buf = cuda.zeros(upstream.shape().dims())?;
        let out_buf = cuda.zeros(base.dims())?;
        let out_cast = cuda::CastBackward::new(
            cuda,
            CastSpec::new(dtype, DType::F32)?,
            &out_layout,
            &out_layout,
        )?;
        Ok(TypedProjection::Promoted(Box::new(PromotedProjection {
            inner,
            upstream_cast,
            upstream_buf,
            upstream_layout,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn forward(
        &self,
        plan: &mut TypedForward,
        inputs: [Option<Read<'_, DeviceTypedTensor>>; 4],
        output: Write<'_, DeviceTypedTensor>,
    ) -> Result<()> {
        match plan {
            TypedForward::ComplexConj(p) => p.run(
                inputs[0].unwrap().0.as_complex64()?,
                output.0.as_complex64_mut()?,
            ),
            TypedForward::ComplexBinary(p) => p.run(
                inputs[0].unwrap().0.as_complex64()?,
                inputs[1].unwrap().0.as_complex64()?,
                output.0.as_complex64_mut()?,
            ),
            TypedForward::ComplexAbs(p) => {
                p.run(inputs[0].unwrap().0.as_complex64()?, output.0.as_f32_mut()?)
            }
            TypedForward::Embedding(p) => {
                p.run(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0)
            }
            TypedForward::IndexSelect(p) => {
                p.run(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0)
            }
            TypedForward::Gather(p) => p.run(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0),
            TypedForward::ScatterAdd(p) => p.run(
                inputs[2].map(|(t, _)| t),
                inputs[1].unwrap().0,
                inputs[0].unwrap().0,
                output.0,
                GradientMode::Overwrite,
            ),
            TypedForward::DirectF32(p) => {
                let f32_in = [
                    f32_read(inputs[0])?,
                    f32_read(inputs[1])?,
                    f32_read(inputs[2])?,
                    f32_read(inputs[3])?,
                ];
                let out_f32 = output.0.as_f32_mut()?;
                self.gpu.forward(p, f32_in, (out_f32, output.1))
            }
            TypedForward::Cast(p) => {
                let (src_t, src_l) = inputs[0].unwrap();
                let src_v = src_t.view(src_l)?;
                let mut dst_v = output.0.view_mut(output.1)?;
                p.run(&src_v, &mut dst_v)
            }
            TypedForward::LtGemm(op) => {
                let a = inputs[0].unwrap().0;
                let b = inputs[1].unwrap().0;
                op.execute(a, b, output.0, 0.0)
            }
            #[cfg(feature = "cudnn")]
            TypedForward::CudnnTcConv {
                cuda,
                plan,
                dtype,
                nlc,
            } => {
                let x = inputs[0].unwrap().0;
                let w = inputs[1].unwrap().0;
                cuda.owns_typed(x)?;
                cuda.owns_typed(w)?;
                cuda.owns_typed(output.0)?;
                if x.dtype() != *dtype || w.dtype() != *dtype || output.0.dtype() != *dtype {
                    return Err(invalid("CudnnTcConv forward runtime dtype mismatch"));
                }
                if let Some(aux_rc) = nlc {
                    let mut aux = aux_rc.borrow_mut();
                    let ConvNlcAux {
                        w_nlc,
                        w_to_nlc,
                        x_nlc,
                        x_to_nlc,
                        y_nlc,
                        y_to_ncl,
                        ..
                    } = &mut *aux;
                    let x_ptr = if let (Some(x_buf), Some(tr)) = (x_nlc.as_mut(), x_to_nlc.as_ref())
                    {
                        tr.run(x, x_buf, GradientMode::Overwrite)?;
                        x_buf.raw_read()
                    } else {
                        x.raw_read()
                    };
                    w_to_nlc.run(w, w_nlc, GradientMode::Overwrite)?;
                    let w_ptr = w_nlc.raw_read();
                    if let (Some(y_buf), Some(tr)) = (y_nlc.as_mut(), y_to_ncl.as_ref()) {
                        // SAFETY: session ownership, dtypes, and NHWC scratch buffers validated.
                        unsafe {
                            plan.run_raw(
                                x_ptr,
                                w_ptr,
                                std::ptr::null(),
                                y_buf.raw_write(),
                                GradientMode::Overwrite,
                            )?;
                        }
                        tr.run(y_buf, output.0, GradientMode::Overwrite)
                    } else {
                        // SAFETY: session ownership, dtypes, and internal NLC output buffer validated.
                        unsafe {
                            plan.run_raw(
                                x_ptr,
                                w_ptr,
                                std::ptr::null(),
                                output.0.raw_write(),
                                GradientMode::Overwrite,
                            )
                        }
                    }
                } else {
                    // SAFETY: session ownership, dtypes, and validated layouts match prepared plan.
                    unsafe {
                        plan.run_raw(
                            x.raw_read(),
                            w.raw_read(),
                            std::ptr::null(),
                            output.0.raw_write(),
                            GradientMode::Overwrite,
                        )
                    }
                }
            }
            TypedForward::HalfNorm {
                cuda,
                dtype,
                kind,
                rows,
                cols,
                eps,
                inv_rms_state,
            } => {
                if *rows == 0 || *cols == 0 {
                    return Ok(());
                }
                let x = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let y = half_write(cuda, output.0, *dtype)?;
                let mut inv_guard = inv_rms_state.as_ref().map(|s| s.borrow_mut());
                let inv_rms_ptr = inv_guard
                    .as_mut()
                    .and_then(|st| st.inv_rms.as_mut().map(DeviceTensor::write))
                    .unwrap_or(std::ptr::null_mut());
                match (*kind, *dtype) {
                    (NormKind::LayerNorm, DType::Bf16) => {
                        // SAFETY: validated contiguous BF16 [rows, cols] buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_layernorm_fwd(cuda.session.ptr(), *rows, *cols, *eps, x, y)
                        })
                    }
                    (NormKind::LayerNorm, DType::F16) => {
                        // SAFETY: validated contiguous F16 [rows, cols] buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_layernorm_fwd(cuda.session.ptr(), *rows, *cols, *eps, x, y)
                        })
                    }
                    (NormKind::RmsNorm, DType::Bf16) => {
                        // SAFETY: validated contiguous BF16 [rows, cols] buffers and optional [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_bf16_rmsnorm_fwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                std::ptr::null(),
                                y,
                                inv_rms_ptr,
                            )
                        })
                    }
                    (NormKind::RmsNorm, DType::F16) => {
                        // SAFETY: validated contiguous F16 [rows, cols] buffers and optional [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_f16_rmsnorm_fwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                std::ptr::null(),
                                y,
                                inv_rms_ptr,
                            )
                        })
                    }
                    _ => Err(invalid("HalfNorm requires Bf16 or F16")),
                }
            }
            TypedForward::HalfResidualRmsNorm {
                cuda,
                dtype,
                rows,
                cols,
                eps,
                residual_owner,
                inv_rms_state,
            } => {
                if *rows == 0 || *cols == 0 {
                    return Ok(());
                }
                let a = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let b = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let y = half_write(cuda, output.0, *dtype)?;
                let mut res_guard = residual_owner.write()?;
                let res_out = half_write(cuda, &mut res_guard, *dtype)?;
                let mut inv_guard = inv_rms_state.as_ref().map(|s| s.borrow_mut());
                let inv_rms_ptr = inv_guard
                    .as_mut()
                    .and_then(|st| st.inv_rms.as_mut().map(DeviceTensor::write))
                    .unwrap_or(std::ptr::null_mut());
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated distinct contiguous BF16 [rows, cols] buffers and optional [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_bf16_residual_rmsnorm_fwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                a,
                                b,
                                std::ptr::null(),
                                res_out,
                                y,
                                inv_rms_ptr,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated distinct contiguous F16 [rows, cols] buffers and optional [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_f16_residual_rmsnorm_fwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                a,
                                b,
                                std::ptr::null(),
                                res_out,
                                y,
                                inv_rms_ptr,
                            )
                        })
                    }
                    _ => Err(invalid("HalfResidualRmsNorm requires Bf16 or F16")),
                }
            }
            TypedForward::HalfStePass { cuda, dtype, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let ze = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let zq = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let out = half_write(cuda, output.0, *dtype)?;
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated equal-length dense BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_ste_pass_fwd(cuda.session.ptr(), *len, ze, zq, out)
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated equal-length dense F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_ste_pass_fwd(cuda.session.ptr(), *len, ze, zq, out)
                        })
                    }
                    _ => Err(invalid("HalfStePass requires Bf16 or F16")),
                }
            }
            TypedForward::HalfUnary {
                cuda,
                dtype,
                op,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let x = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let y = half_write(cuda, output.0, *dtype)?;
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated dense BF16 buffers of length `len` on retained session.
                        check(unsafe {
                            fa_cuda_bf16_unary_fwd(cuda.session.ptr(), *op as i32, *len, x, y)
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated dense F16 buffers of length `len` on retained session.
                        check(unsafe {
                            fa_cuda_f16_unary_fwd(cuda.session.ptr(), *op as i32, *len, x, y)
                        })
                    }
                    _ => Err(invalid("HalfUnary requires Bf16 or F16")),
                }
            }
            TypedForward::NoOp => Ok(()),
            TypedForward::HalfBinary {
                cuda,
                dtype,
                op,
                len,
                b_len,
                b_inner_stride,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let a = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let b = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let out = half_write(cuda, output.0, *dtype)?;
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated dense/single-axis-broadcast BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_binary_fwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *len,
                                *b_len,
                                *b_inner_stride,
                                a,
                                b,
                                out,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated dense/single-axis-broadcast F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_binary_fwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *len,
                                *b_len,
                                *b_inner_stride,
                                a,
                                b,
                                out,
                            )
                        })
                    }
                    _ => Err(invalid("HalfBinary requires Bf16 or F16")),
                }
            }
            TypedForward::HalfSwiGlu { cuda, dtype, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let g = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let u = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let out = half_write(cuda, output.0, *dtype)?;
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated equal-length dense BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_swiglu_split_fwd(cuda.session.ptr(), *len, g, u, out)
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated equal-length dense F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_swiglu_split_fwd(cuda.session.ptr(), *len, g, u, out)
                        })
                    }
                    _ => Err(invalid("HalfSwiGlu requires Bf16 or F16")),
                }
            }
            TypedForward::HalfBiasSilu {
                cuda,
                dtype,
                len,
                b_len,
                b_inner_stride,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let x = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let b = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let out = half_write(cuda, output.0, *dtype)?;
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated single-axis broadcast BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_bias_silu_fwd(
                                cuda.session.ptr(),
                                *len,
                                *b_len,
                                *b_inner_stride,
                                x,
                                b,
                                out,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated single-axis broadcast F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_bias_silu_fwd(
                                cuda.session.ptr(),
                                *len,
                                *b_len,
                                *b_inner_stride,
                                x,
                                b,
                                out,
                            )
                        })
                    }
                    _ => Err(invalid("HalfBiasSilu requires Bf16 or F16")),
                }
            }
            TypedForward::HalfSubSquarePending { .. }
            | TypedForward::HalfSquareF32Pending { .. } => {
                Err(invalid("unlowered HalfSquareF32Pending step"))
            }
            TypedForward::HalfSquareReduce {
                cuda,
                dtype,
                len,
                mean,
                has_sub,
            } => {
                let a = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let b_ptr = if *has_sub {
                    half_read(cuda, inputs[1].unwrap().0, *dtype)?
                } else {
                    std::ptr::null()
                };
                let out_f32 = output.0.as_f32_mut()?;
                cuda.owns(out_f32)?;
                let mean_flag = i32::from(*mean);
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated contiguous BF16 inputs and scalar F32 output on live session.
                        check(unsafe {
                            fa_cuda_bf16_square_reduce_fwd(
                                cuda.session.ptr(),
                                *len,
                                mean_flag,
                                a,
                                b_ptr,
                                out_f32.write(),
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated contiguous F16 inputs and scalar F32 output on live session.
                        check(unsafe {
                            fa_cuda_f16_square_reduce_fwd(
                                cuda.session.ptr(),
                                *len,
                                mean_flag,
                                a,
                                b_ptr,
                                out_f32.write(),
                            )
                        })
                    }
                    _ => Err(invalid("HalfSquareReduce requires Bf16 or F16")),
                }
            }
            TypedForward::HalfSdpa {
                cuda,
                state,
                qv,
                kv,
                vv,
                ov,
            } => {
                let (spec, dtype) = {
                    let st = state.borrow();
                    (st.spec, st.dtype)
                };
                let q = half_read(cuda, inputs[0].unwrap().0, dtype)?;
                let k = half_read(cuda, inputs[1].unwrap().0, dtype)?;
                let v = half_read(cuda, inputs[2].unwrap().0, dtype)?;
                let o = half_write(cuda, output.0, dtype)?;
                if spec.query_shape().is_empty() {
                    return Ok(());
                }
                let mut st = state.borrow_mut();
                let lse_ptr = st
                    .lse
                    .as_mut()
                    .map_or(std::ptr::null_mut(), DeviceTensor::write);
                match dtype {
                    DType::Bf16 => {
                        // SAFETY: session ownership, BF16 dtypes, SdpaView4 offsets/strides, and exclusive output validated.
                        check(unsafe {
                            fa_cuda_sdpa_bf16_fwd(
                                cuda.session.ptr(),
                                spec.batch() as u64,
                                spec.num_heads() as u64,
                                spec.num_kv_heads() as u64,
                                spec.seq_q() as u64,
                                spec.seq_k() as u64,
                                spec.head_dim() as u64,
                                spec.scale(),
                                i32::from(spec.is_causal()),
                                q.offset(qv.offset),
                                sdpa_view_strides(qv),
                                k.offset(kv.offset),
                                sdpa_view_strides(kv),
                                v.offset(vv.offset),
                                sdpa_view_strides(vv),
                                o.offset(ov.offset),
                                sdpa_view_strides(ov),
                                lse_ptr,
                            )
                        })?;
                    }
                    DType::F16 => {
                        // SAFETY: session ownership, F16 dtypes, SdpaView4 offsets/strides, and exclusive output validated.
                        check(unsafe {
                            fa_cuda_sdpa_f16_fwd(
                                cuda.session.ptr(),
                                spec.batch() as u64,
                                spec.num_heads() as u64,
                                spec.num_kv_heads() as u64,
                                spec.seq_q() as u64,
                                spec.seq_k() as u64,
                                spec.head_dim() as u64,
                                spec.scale(),
                                i32::from(spec.is_causal()),
                                q.offset(qv.offset),
                                sdpa_view_strides(qv),
                                k.offset(kv.offset),
                                sdpa_view_strides(kv),
                                v.offset(vv.offset),
                                sdpa_view_strides(vv),
                                o.offset(ov.offset),
                                sdpa_view_strides(ov),
                                lse_ptr,
                            )
                        })?;
                    }
                    _ => return Err(invalid("HalfSdpa requires Bf16 or F16")),
                }
                // SAFETY: `prepare.rs` pins differentiable SDPA output `O` through backward so
                // this device pointer remains valid and unmodified until the next `forward()`.
                st.o_ptr = Some(unsafe { o.offset(ov.offset).cast_const() });
                Ok(())
            }
            TypedForward::TypedRope(p) => {
                let (x_t, x_l) = inputs[0].unwrap();
                let x_v = x_t.view(x_l)?;
                let mut y_v = output.0.view_mut(output.1)?;
                p.run(
                    &x_v,
                    inputs[1].map(|(t, _)| t),
                    inputs[2].map(|(t, _)| t),
                    &mut y_v,
                )
            }
            TypedForward::MaskedSdpa {
                cuda,
                state,
                qv,
                kv,
                vv,
                ov,
            } => {
                let (spec, dtype) = {
                    let st = state.borrow();
                    (st.spec, st.dtype)
                };
                let qt = inputs[0].unwrap().0;
                let kt = inputs[1].unwrap().0;
                let vt = inputs[2].unwrap().0;
                cuda.owns_typed(qt)?;
                cuda.owns_typed(kt)?;
                cuda.owns_typed(vt)?;
                cuda.owns_typed(output.0)?;
                if spec.query_shape().is_empty() {
                    return Ok(());
                }
                let mask_desc = build_mask_desc(
                    cuda,
                    spec,
                    inputs[3].map(|(t, _)| DeviceMaskInput::Typed(t)),
                    None,
                )?;
                let dt_code = sdpa_dtype_code(dtype)?;
                let mut st = state.borrow_mut();
                let lse_ptr = st
                    .lse
                    .as_mut()
                    .map_or(std::ptr::null_mut(), DeviceTensor::write);
                let out_ptr = output.0.raw_write();
                // SAFETY: validated session ownership, dtypes, SdpaView4 offsets/strides, and exclusive output.
                check(unsafe {
                    fa_cuda_sdpa_masked_fwd(
                        cuda.session.ptr(),
                        dt_code,
                        spec.batch() as u64,
                        spec.num_heads() as u64,
                        spec.num_kv_heads() as u64,
                        spec.seq_q() as u64,
                        spec.seq_k() as u64,
                        spec.head_dim() as u64,
                        spec.scale(),
                        mask_desc,
                        offset_const_ptr(qt.raw_read(), qv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*qv),
                        offset_const_ptr(kt.raw_read(), kv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*kv),
                        offset_const_ptr(vt.raw_read(), vv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*vv),
                        offset_mut_ptr(out_ptr, ov.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*ov),
                        lse_ptr,
                        std::ptr::null_mut(),
                    )
                })?;
                // SAFETY: `prepare.rs` pins differentiable SDPA output `O` through backward.
                st.o_ptr =
                    Some(unsafe { offset_const_ptr(out_ptr.cast_const(), ov.offset, dtype) });
                Ok(())
            }
            TypedForward::Promoted(p) => {
                for k in 0..4 {
                    if let (Some((t, l)), Some(cast), Some(buf), Some(cl)) = (
                        inputs[k],
                        p.input_casts[k].as_ref(),
                        p.input_bufs[k].as_mut(),
                        p.input_layouts[k].as_ref(),
                    ) {
                        let src_v = t.view(l)?;
                        let mut dst_v = DeviceTypedViewMut::F32(buf.view_mut(cl)?);
                        cast.run(&src_v, &mut dst_v)?;
                    }
                }
                let f32_in = [
                    p.input_bufs[0].as_ref().zip(p.input_layouts[0].as_ref()),
                    p.input_bufs[1].as_ref().zip(p.input_layouts[1].as_ref()),
                    p.input_bufs[2].as_ref().zip(p.input_layouts[2].as_ref()),
                    p.input_bufs[3].as_ref().zip(p.input_layouts[3].as_ref()),
                ];
                self.gpu
                    .forward(&mut p.inner, f32_in, (&mut p.out_buf, &p.out_layout))?;
                let src_v = DeviceTypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.0.view_mut(output.1)?;
                p.out_cast.run(&src_v, &mut dst_v)
            }
        }
    }

    fn backward(
        &self,
        plan: &mut TypedBackward,
        inputs: [Option<Read<'_, DeviceTypedTensor>>; 4],
        upstream: Read<'_, DeviceTypedTensor>,
        output: Write<'_, DeviceTypedTensor>,
        mode: GradientMode,
    ) -> Result<()> {
        match plan {
            TypedBackward::ComplexConj(p) => p.run(
                upstream.0.as_complex64()?,
                output.0.as_complex64_mut()?,
                mode,
            ),
            TypedBackward::ComplexBinary { plan: p, .. } => p.run_operand(
                inputs[0].map(|(t, _)| t.as_complex64()).transpose()?,
                inputs[1].map(|(t, _)| t.as_complex64()).transpose()?,
                upstream.0.as_complex64()?,
                output.0.as_complex64_mut()?,
                mode,
            ),
            TypedBackward::ComplexAbs(p) => p.run(
                inputs[0].unwrap().0.as_complex64()?,
                upstream.0.as_f32()?,
                output.0.as_complex64_mut()?,
                mode,
            ),
            TypedBackward::Embedding(p) => p.run(inputs[1].unwrap().0, upstream.0, output.0, mode),
            TypedBackward::IndexSelect(p) => {
                p.run(inputs[1].unwrap().0, upstream.0, output.0, mode)
            }
            TypedBackward::Gather(p) => p.run(inputs[1].unwrap().0, upstream.0, output.0, mode),
            TypedBackward::ScatterAdd(p) => p.run(inputs[1].unwrap().0, upstream.0, output.0, mode),
            TypedBackward::DirectF32(p) => {
                let f32_in = [
                    f32_read(inputs[0])?,
                    f32_read(inputs[1])?,
                    f32_read(inputs[2])?,
                    f32_read(inputs[3])?,
                ];
                let up_f32 = upstream.0.as_f32()?;
                let out_f32 = output.0.as_f32_mut()?;
                self.gpu
                    .backward(p, f32_in, (up_f32, upstream.1), (out_f32, output.1), mode)
            }
            TypedBackward::Cast(p) => {
                let up_v = upstream.0.view(upstream.1)?;
                let mut dst_v = output.0.view_mut(output.1)?;
                p.run(&up_v, &mut dst_v, mode)
            }
            TypedBackward::LtGemm { op, operand } => {
                let beta = if mode == GradientMode::Accumulate {
                    1.0
                } else {
                    0.0
                };
                if *operand == 0 {
                    // dA = dY @ B^T
                    let b = inputs[1].unwrap().0;
                    op.execute(upstream.0, b, output.0, beta)
                } else {
                    // dB = A^T @ dY
                    let a = inputs[0].unwrap().0;
                    op.execute(a, upstream.0, output.0, beta)
                }
            }
            #[cfg(feature = "cudnn")]
            TypedBackward::CudnnTcConv {
                cuda,
                plan,
                operand,
                transposed,
                dtype,
                nlc,
            } => {
                cuda.owns_typed(upstream.0)?;
                cuda.owns_typed(output.0)?;
                if upstream.0.dtype() != *dtype || output.0.dtype() != *dtype {
                    return Err(invalid("CudnnTcConv backward runtime dtype mismatch"));
                }
                if let Some(aux_rc) = nlc {
                    let mut aux = aux_rc.borrow_mut();
                    let ConvNlcAux {
                        w_nlc,
                        x_nlc,
                        dy_nlc,
                        dy_to_nlc,
                        dy_convert_operand,
                        dx_nlc,
                        dx_to_ncl,
                        dw_nlc,
                        dw_to_ncl,
                        ..
                    } = &mut *aux;
                    let dy_ptr = if let Some(dy_buf) = dy_nlc.as_mut() {
                        if *dy_convert_operand == Some(*operand) {
                            dy_to_nlc.as_ref().unwrap().run(
                                upstream.0,
                                dy_buf,
                                GradientMode::Overwrite,
                            )?;
                        }
                        dy_buf.raw_read()
                    } else {
                        upstream.0.raw_read()
                    };
                    if *operand == 0 {
                        let w = inputs[1].unwrap().0;
                        cuda.owns_typed(w)?;
                        if w.dtype() != *dtype {
                            return Err(invalid("CudnnTcConv dX weight dtype mismatch"));
                        }
                        let w_ptr = w_nlc.raw_read();
                        if let (Some(dx_buf), Some(tr)) = (dx_nlc.as_mut(), dx_to_ncl.as_ref()) {
                            // SAFETY: validated NHWC scratch buffers and session ownership.
                            unsafe {
                                plan.run_raw(
                                    dy_ptr,
                                    w_ptr,
                                    std::ptr::null(),
                                    dx_buf.raw_write(),
                                    GradientMode::Overwrite,
                                )?;
                            }
                            tr.run(dx_buf, output.0, mode)
                        } else {
                            // SAFETY: validated internal NLC dX buffer and session ownership.
                            unsafe {
                                plan.run_raw(
                                    dy_ptr,
                                    w_ptr,
                                    std::ptr::null(),
                                    output.0.raw_write(),
                                    mode,
                                )
                            }
                        }
                    } else {
                        let x = inputs[0].unwrap().0;
                        cuda.owns_typed(x)?;
                        if x.dtype() != *dtype {
                            return Err(invalid("CudnnTcConv dW input dtype mismatch"));
                        }
                        let x_ptr = x_nlc
                            .as_ref()
                            .map_or_else(|| x.raw_read(), DeviceTypedTensor::raw_read);
                        let dw_buf = dw_nlc.as_mut().unwrap();
                        let tr = dw_to_ncl.as_ref().unwrap();
                        // SAFETY: validated NHWC scratch buffers and session ownership.
                        unsafe {
                            plan.run_raw(
                                x_ptr,
                                dy_ptr,
                                std::ptr::null(),
                                dw_buf.raw_write(),
                                GradientMode::Overwrite,
                            )?;
                        }
                        tr.run(dw_buf, output.0, mode)
                    }
                } else {
                    let (in1, in2) = if *operand == 0 {
                        let w = inputs[1].unwrap().0;
                        cuda.owns_typed(w)?;
                        if w.dtype() != *dtype {
                            return Err(invalid("CudnnTcConv dX weight dtype mismatch"));
                        }
                        (upstream.0.raw_read(), w.raw_read())
                    } else {
                        let x = inputs[0].unwrap().0;
                        cuda.owns_typed(x)?;
                        if x.dtype() != *dtype {
                            return Err(invalid("CudnnTcConv dW input dtype mismatch"));
                        }
                        if *transposed {
                            // ConvTranspose dW: dual_X = dY (upstream), dual_Y = X (inputs[0]).
                            (upstream.0.raw_read(), x.raw_read())
                        } else {
                            (x.raw_read(), upstream.0.raw_read())
                        }
                    };
                    // SAFETY: session ownership, dtypes, and validated layouts match prepared plan.
                    unsafe { plan.run_raw(in1, in2, std::ptr::null(), output.0.raw_write(), mode) }
                }
            }
            TypedBackward::HalfNorm {
                cuda,
                dtype,
                kind,
                rows,
                cols,
                eps,
                x_slot,
                inv_rms_state,
            } => {
                if *rows == 0 || *cols == 0 {
                    return Ok(());
                }
                let x = half_read(cuda, inputs[*x_slot].unwrap().0, *dtype)?;
                let dy = half_read(cuda, upstream.0, *dtype)?;
                let dx = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                let inv_guard = inv_rms_state.as_ref().map(|s| s.borrow());
                let inv_rms_ptr = inv_guard
                    .as_ref()
                    .and_then(|st| st.inv_rms.as_ref().map(DeviceTensor::read))
                    .unwrap_or(std::ptr::null());
                match (*kind, *dtype) {
                    (NormKind::LayerNorm, DType::Bf16) => {
                        // SAFETY: validated contiguous BF16 [rows, cols] buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_layernorm_bwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    (NormKind::LayerNorm, DType::F16) => {
                        // SAFETY: validated contiguous F16 [rows, cols] buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_layernorm_bwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    (NormKind::RmsNorm, DType::Bf16) => {
                        // SAFETY: validated contiguous BF16 [rows, cols] buffers and optional saved [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_bf16_rmsnorm_bwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                std::ptr::null(),
                                inv_rms_ptr,
                                dy,
                                dx,
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                acc,
                                0,
                            )
                        })
                    }
                    (NormKind::RmsNorm, DType::F16) => {
                        // SAFETY: validated contiguous F16 [rows, cols] buffers and optional saved [rows] inv_rms on retained session.
                        check(unsafe {
                            fa_cuda_f16_rmsnorm_bwd(
                                cuda.session.ptr(),
                                *rows,
                                *cols,
                                *eps,
                                x,
                                std::ptr::null(),
                                inv_rms_ptr,
                                dy,
                                dx,
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                acc,
                                0,
                            )
                        })
                    }
                    _ => Err(invalid("HalfNorm requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfUnary {
                cuda,
                dtype,
                op,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let x_ptr = if *op != UnaryOp::Neg {
                    half_read(cuda, inputs[0].unwrap().0, *dtype)?
                } else {
                    std::ptr::null()
                };
                let dy = half_read(cuda, upstream.0, *dtype)?;
                let dx = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated dense BF16 buffers; `x_ptr` valid whenever `op != Neg`.
                        check(unsafe {
                            fa_cuda_bf16_unary_bwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *len,
                                x_ptr,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated dense F16 buffers; `x_ptr` valid whenever `op != Neg`.
                        check(unsafe {
                            fa_cuda_f16_unary_bwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *len,
                                x_ptr,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    _ => Err(invalid("HalfUnary requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfBinary {
                cuda,
                dtype,
                op,
                operand,
                len,
                b_len,
                b_inner_stride,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let a_ptr = if *operand == 1 && matches!(op, BinaryOp::Mul | BinaryOp::Div) {
                    half_read(cuda, inputs[0].unwrap().0, *dtype)?
                } else {
                    std::ptr::null()
                };
                let b_ptr = if (*operand == 0 && matches!(op, BinaryOp::Mul | BinaryOp::Div))
                    || (*operand == 1 && *op == BinaryOp::Div)
                {
                    half_read(cuda, inputs[1].unwrap().0, *dtype)?
                } else {
                    std::ptr::null()
                };
                let dy = half_read(cuda, upstream.0, *dtype)?;
                let dx = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated dense/single-axis-broadcast BF16 buffers & required operand ptrs.
                        check(unsafe {
                            fa_cuda_bf16_binary_bwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *operand as i32,
                                *len,
                                *b_len,
                                *b_inner_stride,
                                a_ptr,
                                b_ptr,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated dense/single-axis-broadcast F16 buffers & required operand ptrs.
                        check(unsafe {
                            fa_cuda_f16_binary_bwd(
                                cuda.session.ptr(),
                                *op as i32,
                                *operand as i32,
                                *len,
                                *b_len,
                                *b_inner_stride,
                                a_ptr,
                                b_ptr,
                                dy,
                                dx,
                                acc,
                            )
                        })
                    }
                    _ => Err(invalid("HalfBinary requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfAddBiasBwd {
                cuda,
                dtype,
                outer,
                b_len,
                inner_stride,
            } => {
                if *b_len == 0 {
                    return Ok(());
                }
                if *outer == 0 {
                    if mode == GradientMode::Overwrite {
                        self.clear(output.0)?;
                    }
                    return Ok(());
                }
                let dy = half_read(cuda, upstream.0, *dtype)?;
                let db = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated [outer, b_len, inner_stride] dy and [b_len] db on retained session.
                        check(unsafe {
                            fa_cuda_bf16_add_bias_bwd(
                                cuda.session.ptr(),
                                *outer,
                                *b_len,
                                *inner_stride,
                                dy,
                                db,
                                acc,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated [outer, b_len, inner_stride] dy and [b_len] db on retained session.
                        check(unsafe {
                            fa_cuda_f16_add_bias_bwd(
                                cuda.session.ptr(),
                                *outer,
                                *b_len,
                                *inner_stride,
                                dy,
                                db,
                                acc,
                            )
                        })
                    }
                    _ => Err(invalid("HalfAddBiasBwd requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfSwiGluBwd {
                cuda,
                dtype,
                operand,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let g = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let u = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                let dm = half_read(cuda, upstream.0, *dtype)?;
                let out = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                let (dg_ptr, du_ptr, acc_g, acc_u) = if *operand == 0 {
                    (out, std::ptr::null_mut(), acc, 0)
                } else {
                    (std::ptr::null_mut(), out, 0, acc)
                };
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated equal-length dense BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_swiglu_split_bwd(
                                cuda.session.ptr(),
                                *len,
                                g,
                                u,
                                dm,
                                dg_ptr,
                                du_ptr,
                                acc_g,
                                acc_u,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated equal-length dense F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_swiglu_split_bwd(
                                cuda.session.ptr(),
                                *len,
                                g,
                                u,
                                dm,
                                dg_ptr,
                                du_ptr,
                                acc_g,
                                acc_u,
                            )
                        })
                    }
                    _ => Err(invalid("HalfSwiGluBwd requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfBiasSiluBwd {
                cuda,
                dtype,
                operand,
                len,
                outer,
                b_len,
                inner_stride,
            } => {
                if *operand == 0 {
                    if *len == 0 {
                        return Ok(());
                    }
                    let x = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                    let b = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                    let dy = half_read(cuda, upstream.0, *dtype)?;
                    let dx = half_write(cuda, output.0, *dtype)?;
                    let acc = i32::from(mode == GradientMode::Accumulate);
                    match *dtype {
                        DType::Bf16 => {
                            // SAFETY: validated single-axis broadcast BF16 buffers on retained session.
                            check(unsafe {
                                fa_cuda_bf16_bias_silu_bwd_dx(
                                    cuda.session.ptr(),
                                    *len,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    dx,
                                    acc,
                                )
                            })
                        }
                        DType::F16 => {
                            // SAFETY: validated single-axis broadcast F16 buffers on retained session.
                            check(unsafe {
                                fa_cuda_f16_bias_silu_bwd_dx(
                                    cuda.session.ptr(),
                                    *len,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    dx,
                                    acc,
                                )
                            })
                        }
                        _ => Err(invalid("HalfBiasSiluBwd requires Bf16 or F16")),
                    }
                } else {
                    if *b_len == 0 {
                        return Ok(());
                    }
                    if *outer == 0 {
                        if mode == GradientMode::Overwrite {
                            self.clear(output.0)?;
                        }
                        return Ok(());
                    }
                    let x = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                    let b = half_read(cuda, inputs[1].unwrap().0, *dtype)?;
                    let dy = half_read(cuda, upstream.0, *dtype)?;
                    let db = half_write(cuda, output.0, *dtype)?;
                    let acc = i32::from(mode == GradientMode::Accumulate);
                    match *dtype {
                        DType::Bf16 => {
                            // SAFETY: validated [outer, b_len, inner_stride] x/dy and [b_len] b/db on retained session.
                            check(unsafe {
                                fa_cuda_bf16_bias_silu_bwd_db(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    db,
                                    acc,
                                )
                            })
                        }
                        DType::F16 => {
                            // SAFETY: validated [outer, b_len, inner_stride] x/dy and [b_len] b/db on retained session.
                            check(unsafe {
                                fa_cuda_f16_bias_silu_bwd_db(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    db,
                                    acc,
                                )
                            })
                        }
                        _ => Err(invalid("HalfBiasSiluBwd requires Bf16 or F16")),
                    }
                }
            }
            TypedBackward::HalfSquareF32PendingBwd { .. } => {
                Err(invalid("unlowered HalfSquareF32PendingBwd step"))
            }
            TypedBackward::HalfSquareReduceBwd {
                cuda,
                dtype,
                len,
                mean,
                has_sub,
                operand,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let a = half_read(cuda, inputs[0].unwrap().0, *dtype)?;
                let b_ptr = if *has_sub {
                    half_read(cuda, inputs[1].unwrap().0, *dtype)?
                } else {
                    std::ptr::null()
                };
                let dy = upstream.0.as_f32()?;
                cuda.owns(dy)?;
                let dx = half_write(cuda, output.0, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                let mean_flag = i32::from(*mean);
                let (da, db, acc_a, acc_b) = if *operand == 0 {
                    (dx, std::ptr::null_mut(), acc, 0)
                } else {
                    (std::ptr::null_mut(), dx, 0, acc)
                };
                match *dtype {
                    DType::Bf16 => {
                        // SAFETY: validated contiguous BF16 inputs/grad and scalar F32 dy on live session.
                        check(unsafe {
                            fa_cuda_bf16_square_reduce_bwd(
                                cuda.session.ptr(),
                                *len,
                                mean_flag,
                                a,
                                b_ptr,
                                dy.read(),
                                da,
                                db,
                                acc_a,
                                acc_b,
                            )
                        })
                    }
                    DType::F16 => {
                        // SAFETY: validated contiguous F16 inputs/grad and scalar F32 dy on live session.
                        check(unsafe {
                            fa_cuda_f16_square_reduce_bwd(
                                cuda.session.ptr(),
                                *len,
                                mean_flag,
                                a,
                                b_ptr,
                                dy.read(),
                                da,
                                db,
                                acc_a,
                                acc_b,
                            )
                        })
                    }
                    _ => Err(invalid("HalfSquareReduceBwd requires Bf16 or F16")),
                }
            }
            TypedBackward::HalfSdpa {
                cuda,
                state,
                operand,
                qv,
                kv,
                vv,
                dyv,
                outv,
            } => {
                let mut st = state.borrow_mut();
                let spec = st.spec;
                let dtype = st.dtype;
                let dy = half_read(cuda, upstream.0, dtype)?;
                let out = half_write(cuda, output.0, dtype)?;
                if spec.query_shape().is_empty() || spec.kv_shape().is_empty() {
                    return Ok(());
                }
                let batch = spec.batch() as u64;
                let h_q = spec.num_heads() as u64;
                let h_kv = spec.num_kv_heads() as u64;
                let t_q = spec.seq_q() as u64;
                let t_k = spec.seq_k() as u64;
                let d = spec.head_dim() as u64;
                let acc = i32::from(mode == GradientMode::Accumulate);
                let use_fused = st.use_fused();
                let so_dense = Bf16SdpaStrides::bhtd(h_q as usize, t_q as usize, d as usize);

                if st.direct_targets {
                    // SAFETY: outv.offset is validated within output's device allocation.
                    let target_ptr = unsafe { out.offset(outv.offset) };
                    st.staged[*operand] = Some(StagedSdpaTarget {
                        ptr: target_ptr,
                        strides: sdpa_view_strides(outv),
                        acc,
                    });
                    if st.direct_launch_operand != Some(*operand) {
                        return Ok(());
                    }
                    let [sq_t, sk_t, sv_t] = st.staged;
                    st.staged = [None; 3];
                    let o_ptr = st.o_ptr.ok_or_else(|| {
                        invalid("missing forward O pointer for half SDPA backward")
                    })?;
                    let skv_unused = Bf16SdpaStrides::bhtd(h_kv as usize, t_k as usize, d as usize);
                    let q = half_read(cuda, inputs[0].unwrap().0, dtype)?;
                    let k = half_read(cuda, inputs[1].unwrap().0, dtype)?;
                    let (dk_ptr, sdk, acc_k) = sk_t
                        .map_or((std::ptr::null_mut(), skv_unused, 0), |t| {
                            (t.ptr, t.strides, t.acc)
                        });
                    let (dv_ptr, sdv, acc_v) = sv_t
                        .map_or((std::ptr::null_mut(), skv_unused, 0), |t| {
                            (t.ptr, t.strides, t.acc)
                        });
                    if use_fused {
                        let v = half_read(cuda, inputs[2].unwrap().0, dtype)?;
                        let tq = sq_t.ok_or_else(|| {
                            invalid("missing staged dQ target for fused half SDPA backward")
                        })?;
                        let HalfSdpaTapeState {
                            lse,
                            d_row,
                            dq_accum,
                            ..
                        } = &mut *st;
                        let lse_ptr = lse
                            .as_ref()
                            .ok_or_else(|| {
                                invalid("missing LSE buffer for fused half SDPA backward")
                            })?
                            .read();
                        let d_row_ptr = d_row
                            .as_mut()
                            .ok_or_else(|| {
                                invalid("missing D_row buffer for fused half SDPA backward")
                            })?
                            .write();
                        let dq_accum_ptr = dq_accum
                            .as_mut()
                            .ok_or_else(|| {
                                invalid("missing dQ_accum buffer for fused half SDPA backward")
                            })?
                            .write();
                        return match dtype {
                            DType::Bf16 => {
                                // SAFETY: validated session ownership, distinct direct dQ/dK/dV buffers,
                                // pinned forward O, LSE/D_row/dQ_accum, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_bf16_bwd_fused(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v.offset(vv.offset),
                                        sdpa_view_strides(vv),
                                        o_ptr,
                                        so_dense,
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ptr,
                                        dq_accum_ptr,
                                        tq.ptr,
                                        tq.strides,
                                        dk_ptr,
                                        sdk,
                                        dv_ptr,
                                        sdv,
                                        tq.acc,
                                        acc_k,
                                        acc_v,
                                    )
                                })
                            }
                            DType::F16 => {
                                // SAFETY: validated session ownership, distinct direct dQ/dK/dV buffers,
                                // pinned forward O, LSE/D_row/dQ_accum, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_f16_bwd_fused(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v.offset(vv.offset),
                                        sdpa_view_strides(vv),
                                        o_ptr,
                                        so_dense,
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ptr,
                                        dq_accum_ptr,
                                        tq.ptr,
                                        tq.strides,
                                        dk_ptr,
                                        sdk,
                                        dv_ptr,
                                        sdv,
                                        tq.acc,
                                        acc_k,
                                        acc_v,
                                    )
                                })
                            }
                            _ => Err(invalid("HalfSdpa requires Bf16 or F16")),
                        };
                    }
                    let d_row_ptr = st
                        .d_row
                        .as_mut()
                        .ok_or_else(|| invalid("missing D_row buffer for half SDPA backward"))?
                        .write();
                    match dtype {
                        DType::Bf16 => {
                            // SAFETY: validated pinned forward O, dyv strides/offset, and d_row buffer.
                            check(unsafe {
                                fa_cuda_sdpa_bf16_bwd_prep(
                                    cuda.session.ptr(),
                                    batch,
                                    h_q,
                                    t_q,
                                    d,
                                    o_ptr,
                                    so_dense,
                                    dy.offset(dyv.offset),
                                    sdpa_view_strides(dyv),
                                    d_row_ptr,
                                )
                            })?;
                        }
                        DType::F16 => {
                            // SAFETY: validated pinned forward O, dyv strides/offset, and d_row buffer.
                            check(unsafe {
                                fa_cuda_sdpa_f16_bwd_prep(
                                    cuda.session.ptr(),
                                    batch,
                                    h_q,
                                    t_q,
                                    d,
                                    o_ptr,
                                    so_dense,
                                    dy.offset(dyv.offset),
                                    sdpa_view_strides(dyv),
                                    d_row_ptr,
                                )
                            })?;
                        }
                        _ => return Err(invalid("HalfSdpa requires Bf16 or F16")),
                    }
                    let lse_ptr = st
                        .lse
                        .as_ref()
                        .ok_or_else(|| invalid("missing LSE buffer for half SDPA backward"))?
                        .read();
                    let d_row_ro = st.d_row.as_ref().unwrap().read();
                    if let Some(tq) = sq_t {
                        let v = half_read(cuda, inputs[2].unwrap().0, dtype)?;
                        match dtype {
                            DType::Bf16 => {
                                // SAFETY: validated direct dQ buffer, inputs, LSE/D_row, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_bf16_bwd_dq(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v.offset(vv.offset),
                                        sdpa_view_strides(vv),
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ro,
                                        tq.ptr,
                                        tq.strides,
                                        tq.acc,
                                    )
                                })?;
                            }
                            DType::F16 => {
                                // SAFETY: validated direct dQ buffer, inputs, LSE/D_row, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_f16_bwd_dq(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v.offset(vv.offset),
                                        sdpa_view_strides(vv),
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ro,
                                        tq.ptr,
                                        tq.strides,
                                        tq.acc,
                                    )
                                })?;
                            }
                            _ => return Err(invalid("HalfSdpa requires Bf16 or F16")),
                        }
                    }
                    if sk_t.is_some() || sv_t.is_some() {
                        let v_ptr = if sk_t.is_some() {
                            // SAFETY: vv.offset validated within V storage.
                            unsafe {
                                half_read(cuda, inputs[2].unwrap().0, dtype)?.offset(vv.offset)
                            }
                        } else {
                            std::ptr::null()
                        };
                        match dtype {
                            DType::Bf16 => {
                                // SAFETY: validated direct distinct dK/dV buffers, inputs, LSE/D_row, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_bf16_bwd_dkdv(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v_ptr,
                                        sdpa_view_strides(vv),
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ro,
                                        dk_ptr,
                                        sdk,
                                        dv_ptr,
                                        sdv,
                                        acc_k,
                                        acc_v,
                                    )
                                })?;
                            }
                            DType::F16 => {
                                // SAFETY: validated direct distinct dK/dV buffers, inputs, LSE/D_row, and SdpaView4 strides.
                                check(unsafe {
                                    fa_cuda_sdpa_f16_bwd_dkdv(
                                        cuda.session.ptr(),
                                        batch,
                                        h_q,
                                        h_kv,
                                        t_q,
                                        t_k,
                                        d,
                                        spec.scale(),
                                        i32::from(spec.is_causal()),
                                        q.offset(qv.offset),
                                        sdpa_view_strides(qv),
                                        k.offset(kv.offset),
                                        sdpa_view_strides(kv),
                                        v_ptr,
                                        sdpa_view_strides(vv),
                                        dy.offset(dyv.offset),
                                        sdpa_view_strides(dyv),
                                        lse_ptr,
                                        d_row_ro,
                                        dk_ptr,
                                        sdk,
                                        dv_ptr,
                                        sdv,
                                        acc_k,
                                        acc_v,
                                    )
                                })?;
                            }
                            _ => return Err(invalid("HalfSdpa requires Bf16 or F16")),
                        }
                    }
                    return Ok(());
                }

                if st.prep_operand == Some(*operand) && !use_fused {
                    let o_ptr = st.o_ptr.ok_or_else(|| {
                        invalid("missing forward O pointer for half SDPA backward")
                    })?;
                    let d_row_ptr = st
                        .d_row
                        .as_mut()
                        .ok_or_else(|| invalid("missing D_row buffer for half SDPA backward"))?
                        .write();
                    match dtype {
                        DType::Bf16 => {
                            // SAFETY: session ownership, BF16 dtypes, pinned forward O, validated dyv strides/offset, and d_row buffer.
                            check(unsafe {
                                fa_cuda_sdpa_bf16_bwd_prep(
                                    cuda.session.ptr(),
                                    batch,
                                    h_q,
                                    t_q,
                                    d,
                                    o_ptr,
                                    so_dense,
                                    dy.offset(dyv.offset),
                                    sdpa_view_strides(dyv),
                                    d_row_ptr,
                                )
                            })?;
                        }
                        DType::F16 => {
                            // SAFETY: session ownership, F16 dtypes, pinned forward O, validated dyv strides/offset, and d_row buffer.
                            check(unsafe {
                                fa_cuda_sdpa_f16_bwd_prep(
                                    cuda.session.ptr(),
                                    batch,
                                    h_q,
                                    t_q,
                                    d,
                                    o_ptr,
                                    so_dense,
                                    dy.offset(dyv.offset),
                                    sdpa_view_strides(dyv),
                                    d_row_ptr,
                                )
                            })?;
                        }
                        _ => return Err(invalid("HalfSdpa requires Bf16 or F16")),
                    }
                }

                match *operand {
                    0 => {
                        let q = half_read(cuda, inputs[0].unwrap().0, dtype)?;
                        let k = half_read(cuda, inputs[1].unwrap().0, dtype)?;
                        let v = half_read(cuda, inputs[2].unwrap().0, dtype)?;
                        if use_fused {
                            let skv_dense =
                                Bf16SdpaStrides::bhtd(h_kv as usize, t_k as usize, d as usize);
                            let o_ptr = st.o_ptr.ok_or_else(|| {
                                invalid("missing forward O pointer for fused half SDPA backward")
                            })?;
                            let HalfSdpaTapeState {
                                lse,
                                d_row,
                                dq_accum,
                                dk_cache,
                                dv_cache,
                                ..
                            } = &mut *st;
                            let lse_ptr = lse
                                .as_ref()
                                .ok_or_else(|| {
                                    invalid("missing LSE buffer for fused half SDPA backward")
                                })?
                                .read();
                            let d_row_ptr = d_row
                                .as_mut()
                                .ok_or_else(|| {
                                    invalid("missing D_row buffer for fused half SDPA backward")
                                })?
                                .write();
                            let dq_accum_ptr = dq_accum
                                .as_mut()
                                .ok_or_else(|| {
                                    invalid("missing dQ_accum buffer for fused half SDPA backward")
                                })?
                                .write();
                            let dk_ptr = match dk_cache.as_mut() {
                                Some(t) => half_write(cuda, t, dtype)?,
                                None => std::ptr::null_mut(),
                            };
                            let dv_ptr = match dv_cache.as_mut() {
                                Some(t) => half_write(cuda, t, dtype)?,
                                None => std::ptr::null_mut(),
                            };
                            match dtype {
                                DType::Bf16 => {
                                    // SAFETY: validated session ownership, BF16 dtypes, SdpaView4 spans, saved O/LSE, scratch buffers, and exclusive dQ.
                                    check(unsafe {
                                        fa_cuda_sdpa_bf16_bwd_fused(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            o_ptr,
                                            so_dense,
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            dq_accum_ptr,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            dk_ptr,
                                            skv_dense,
                                            dv_ptr,
                                            skv_dense,
                                            acc,
                                            0,
                                            0,
                                        )
                                    })
                                }
                                DType::F16 => {
                                    // SAFETY: validated session ownership, F16 dtypes, SdpaView4 spans, saved O/LSE, scratch buffers, and exclusive dQ.
                                    check(unsafe {
                                        fa_cuda_sdpa_f16_bwd_fused(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            o_ptr,
                                            so_dense,
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            dq_accum_ptr,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            dk_ptr,
                                            skv_dense,
                                            dv_ptr,
                                            skv_dense,
                                            acc,
                                            0,
                                            0,
                                        )
                                    })
                                }
                                _ => Err(invalid("HalfSdpa requires Bf16 or F16")),
                            }
                        } else {
                            let lse = st
                                .lse
                                .as_ref()
                                .ok_or_else(|| invalid("missing LSE buffer for half SDPA dQ"))?
                                .read();
                            let d_row = st
                                .d_row
                                .as_ref()
                                .ok_or_else(|| invalid("missing D_row buffer for half SDPA dQ"))?
                                .read();
                            match dtype {
                                DType::Bf16 => {
                                    // SAFETY: validated session ownership, BF16 dtypes, SdpaView4 spans, LSE/D_row, and exclusive dQ.
                                    check(unsafe {
                                        fa_cuda_sdpa_bf16_bwd_dq(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse,
                                            d_row,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            acc,
                                        )
                                    })
                                }
                                DType::F16 => {
                                    // SAFETY: validated session ownership, F16 dtypes, SdpaView4 spans, LSE/D_row, and exclusive dQ.
                                    check(unsafe {
                                        fa_cuda_sdpa_f16_bwd_dq(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse,
                                            d_row,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            acc,
                                        )
                                    })
                                }
                                _ => Err(invalid("HalfSdpa requires Bf16 or F16")),
                            }
                        }
                    }
                    1 => {
                        if use_fused {
                            let dk_cache = st.dk_cache.as_ref().ok_or_else(|| {
                                invalid("missing dk_cache for fused half SDPA dK handoff")
                            })?;
                            let dk_src = half_read(cuda, dk_cache, dtype)?;
                            let n = spec.kv_shape().len() as u64;
                            // SAFETY: dk_cache and dense zero-offset output share exact kv_shape length.
                            unsafe {
                                half_copy_or_acc(
                                    cuda,
                                    dtype,
                                    n,
                                    dk_src,
                                    out.offset(outv.offset),
                                    acc,
                                )
                            }
                        } else {
                            let q = half_read(cuda, inputs[0].unwrap().0, dtype)?;
                            let k = half_read(cuda, inputs[1].unwrap().0, dtype)?;
                            let v = half_read(cuda, inputs[2].unwrap().0, dtype)?;
                            let lse_ptr = st
                                .lse
                                .as_ref()
                                .ok_or_else(|| invalid("missing LSE buffer for half SDPA dK"))?
                                .read();
                            let d_row_ptr = st
                                .d_row
                                .as_ref()
                                .ok_or_else(|| invalid("missing D_row buffer for half SDPA dK"))?
                                .read();
                            let dv_ptr = match st.dv_cache.as_mut() {
                                Some(t) => half_write(cuda, t, dtype)?,
                                None => std::ptr::null_mut(),
                            };
                            let skv_dense =
                                Bf16SdpaStrides::bhtd(h_kv as usize, t_k as usize, d as usize);
                            match dtype {
                                DType::Bf16 => {
                                    // SAFETY: validated session ownership, BF16 dtypes, SdpaView4 spans, LSE/D_row, dK and optional dv_cache.
                                    check(unsafe {
                                        fa_cuda_sdpa_bf16_bwd_dkdv(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            dv_ptr,
                                            skv_dense,
                                            acc,
                                            0,
                                        )
                                    })
                                }
                                DType::F16 => {
                                    // SAFETY: validated session ownership, F16 dtypes, SdpaView4 spans, LSE/D_row, dK and optional dv_cache.
                                    check(unsafe {
                                        fa_cuda_sdpa_f16_bwd_dkdv(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            v.offset(vv.offset),
                                            sdpa_view_strides(vv),
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            dv_ptr,
                                            skv_dense,
                                            acc,
                                            0,
                                        )
                                    })
                                }
                                _ => Err(invalid("HalfSdpa requires Bf16 or F16")),
                            }
                        }
                    }
                    _ => {
                        if use_fused || st.has_dk {
                            let dv_cache = st.dv_cache.as_ref().ok_or_else(|| {
                                invalid("missing dv_cache for half SDPA dV handoff")
                            })?;
                            let dv_src = half_read(cuda, dv_cache, dtype)?;
                            let n = spec.kv_shape().len() as u64;
                            // SAFETY: dv_cache and dense zero-offset output share exact kv_shape length.
                            unsafe {
                                half_copy_or_acc(
                                    cuda,
                                    dtype,
                                    n,
                                    dv_src,
                                    out.offset(outv.offset),
                                    acc,
                                )
                            }
                        } else {
                            let q = half_read(cuda, inputs[0].unwrap().0, dtype)?;
                            let k = half_read(cuda, inputs[1].unwrap().0, dtype)?;
                            let lse_ptr = st
                                .lse
                                .as_ref()
                                .ok_or_else(|| invalid("missing LSE buffer for half SDPA dV"))?
                                .read();
                            let d_row_ptr = st
                                .d_row
                                .as_ref()
                                .ok_or_else(|| invalid("missing D_row buffer for half SDPA dV"))?
                                .read();
                            let skv_unused =
                                Bf16SdpaStrides::bhtd(h_kv as usize, t_k as usize, d as usize);
                            match dtype {
                                DType::Bf16 => {
                                    // SAFETY: dV-only mode does not read V or write dK (both passed as null).
                                    check(unsafe {
                                        fa_cuda_sdpa_bf16_bwd_dkdv(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            std::ptr::null(),
                                            skv_unused,
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            std::ptr::null_mut(),
                                            skv_unused,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            0,
                                            acc,
                                        )
                                    })
                                }
                                DType::F16 => {
                                    // SAFETY: dV-only mode does not read V or write dK (both passed as null).
                                    check(unsafe {
                                        fa_cuda_sdpa_f16_bwd_dkdv(
                                            cuda.session.ptr(),
                                            batch,
                                            h_q,
                                            h_kv,
                                            t_q,
                                            t_k,
                                            d,
                                            spec.scale(),
                                            i32::from(spec.is_causal()),
                                            q.offset(qv.offset),
                                            sdpa_view_strides(qv),
                                            k.offset(kv.offset),
                                            sdpa_view_strides(kv),
                                            std::ptr::null(),
                                            skv_unused,
                                            dy.offset(dyv.offset),
                                            sdpa_view_strides(dyv),
                                            lse_ptr,
                                            d_row_ptr,
                                            std::ptr::null_mut(),
                                            skv_unused,
                                            out.offset(outv.offset),
                                            sdpa_view_strides(outv),
                                            0,
                                            acc,
                                        )
                                    })
                                }
                                _ => Err(invalid("HalfSdpa requires Bf16 or F16")),
                            }
                        }
                    }
                }
            }
            TypedBackward::TypedRope { plan, .. } => {
                let dy_v = upstream.0.view(upstream.1)?;
                let mut dx_v = output.0.view_mut(output.1)?;
                plan.run(
                    &dy_v,
                    inputs[1].map(|(t, _)| t),
                    inputs[2].map(|(t, _)| t),
                    &mut dx_v,
                    mode,
                )
            }
            TypedBackward::MaskedSdpa {
                cuda,
                state,
                operand,
                qv,
                kv,
                vv,
                dyv,
                outv,
                cache_layout,
                cache_copy,
            } => {
                let (spec, dtype, is_launcher) = {
                    let st = state.borrow();
                    (st.spec, st.dtype, st.launch_operand == Some(*operand))
                };
                if spec.query_shape().is_empty() {
                    return Ok(());
                }
                if !is_launcher {
                    let st = state.borrow();
                    let cache = match *operand {
                        1 => st.dk_cache.as_ref(),
                        2 => st.dv_cache.as_ref(),
                        3 => st.dbias_cache.as_ref(),
                        _ => None,
                    }
                    .ok_or_else(|| invalid("missing cached masked SDPA backward gradient"))?;
                    let cl = cache_layout
                        .as_ref()
                        .ok_or_else(|| invalid("missing cached masked SDPA layout"))?;
                    let cp = cache_copy
                        .as_ref()
                        .ok_or_else(|| invalid("missing cached masked SDPA copy plan"))?;
                    let src_v = cache.view(cl)?;
                    let mut dst_v = output.0.view_mut(output.1)?;
                    return cp.run(&src_v, &mut dst_v, mode);
                }

                let qt = inputs[0].unwrap().0;
                let kt = inputs[1].unwrap().0;
                cuda.owns_typed(qt)?;
                cuda.owns_typed(kt)?;
                cuda.owns_typed(upstream.0)?;
                cuda.owns_typed(output.0)?;
                let (v_ptr, sv) = if let Some((vt, _)) = inputs[2] {
                    cuda.owns_typed(vt)?;
                    (
                        // SAFETY: validated view offset lies within device tensor vt.
                        unsafe { offset_const_ptr(vt.raw_read(), vv.offset, dtype) },
                        NativeMaskedSdpaStrides::from_view(*vv),
                    )
                } else {
                    (std::ptr::null(), NativeMaskedSdpaStrides::zero())
                };
                let mask_desc = build_mask_desc(
                    cuda,
                    spec,
                    inputs[3].map(|(t, _)| DeviceMaskInput::Typed(t)),
                    None,
                )?;
                let dt_code = sdpa_dtype_code(dtype)?;
                let acc_self = i32::from(mode == GradientMode::Accumulate);
                let kv_dense = {
                    let d = spec.head_dim() as i64;
                    let tk = spec.seq_k() as i64;
                    let hkv = spec.num_kv_heads() as i64;
                    NativeMaskedSdpaStrides {
                        sb: hkv * tk * d,
                        sh: tk * d,
                        st: d,
                        sd: 1,
                    }
                };
                let mut st = state.borrow_mut();
                let o_ptr = st.o_ptr.unwrap_or(std::ptr::null());
                let so = NativeMaskedSdpaStrides::from_view(st.ov);
                let allow_nondet = i32::from(st.allow_nondet);
                let has_dk = st.has_dk;
                let has_dv = st.has_dv;
                let has_dbias = st.has_dbias;
                let MaskedSdpaTapeState {
                    lse,
                    d_row,
                    dq_accum,
                    dbias_accum,
                    dk_cache,
                    dv_cache,
                    dbias_cache,
                    ..
                } = &mut *st;
                let lse_ptr = lse
                    .as_mut()
                    .ok_or_else(|| invalid("missing LSE buffer for masked SDPA backward"))?
                    .write();
                let d_row_ptr = d_row
                    .as_mut()
                    .ok_or_else(|| invalid("missing D_row buffer for masked SDPA backward"))?
                    .write();
                let dq_accum_ptr = dq_accum
                    .as_mut()
                    .map_or(std::ptr::null_mut(), DeviceTensor::write);
                let dbias_accum_ptr = dbias_accum
                    .as_mut()
                    .map_or(std::ptr::null_mut(), DeviceTensor::write);

                let (dq_ptr, sdq, acc_dq) = if *operand == 0 {
                    let ov = outv.unwrap();
                    (
                        // SAFETY: validated view offset lies within device tensor output.
                        unsafe { offset_mut_ptr(output.0.raw_write(), ov.offset, dtype) },
                        NativeMaskedSdpaStrides::from_view(ov),
                        acc_self,
                    )
                } else {
                    (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero(), 0)
                };
                let (dk_ptr, sdk, acc_dk) = if *operand == 1 {
                    let ov = outv.unwrap();
                    (
                        // SAFETY: validated view offset lies within device tensor output.
                        unsafe { offset_mut_ptr(output.0.raw_write(), ov.offset, dtype) },
                        NativeMaskedSdpaStrides::from_view(ov),
                        acc_self,
                    )
                } else if has_dk {
                    (dk_cache.as_mut().unwrap().raw_write(), kv_dense, 0)
                } else {
                    (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero(), 0)
                };
                let (dv_ptr, sdv, acc_dv) = if *operand == 2 {
                    let ov = outv.unwrap();
                    (
                        // SAFETY: validated view offset lies within device tensor output.
                        unsafe { offset_mut_ptr(output.0.raw_write(), ov.offset, dtype) },
                        NativeMaskedSdpaStrides::from_view(ov),
                        acc_self,
                    )
                } else if has_dv {
                    (dv_cache.as_mut().unwrap().raw_write(), kv_dense, 0)
                } else {
                    (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero(), 0)
                };
                let (dbias_ptr, acc_dbias) = if *operand == 3 {
                    (output.0.raw_write(), acc_self)
                } else if has_dbias {
                    (dbias_cache.as_mut().unwrap().raw_write(), 0)
                } else {
                    (std::ptr::null_mut(), 0)
                };

                // SAFETY: validated session ownership, dtypes, distinct output/cache buffers, pinned O, and preallocated scratch.
                check(unsafe {
                    fa_cuda_sdpa_masked_bwd(
                        cuda.session.ptr(),
                        dt_code,
                        spec.batch() as u64,
                        spec.num_heads() as u64,
                        spec.num_kv_heads() as u64,
                        spec.seq_q() as u64,
                        spec.seq_k() as u64,
                        spec.head_dim() as u64,
                        spec.scale(),
                        mask_desc,
                        allow_nondet,
                        offset_const_ptr(qt.raw_read(), qv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*qv),
                        offset_const_ptr(kt.raw_read(), kv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*kv),
                        v_ptr,
                        sv,
                        o_ptr,
                        so,
                        offset_const_ptr(upstream.0.raw_read(), dyv.offset, dtype),
                        NativeMaskedSdpaStrides::from_view(*dyv),
                        lse_ptr,
                        1,
                        d_row_ptr,
                        dq_accum_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        dbias_accum_ptr,
                        std::ptr::null_mut(),
                        0,
                        dq_ptr,
                        sdq,
                        dk_ptr,
                        sdk,
                        dv_ptr,
                        sdv,
                        dbias_ptr,
                        acc_dq,
                        acc_dk,
                        acc_dv,
                        acc_dbias,
                    )
                })
            }
            TypedBackward::Promoted(p) => {
                for k in 0..4 {
                    if let (Some((t, l)), Some(cast), Some(buf), Some(cl)) = (
                        inputs[k],
                        p.input_casts[k].as_ref(),
                        p.input_bufs[k].as_mut(),
                        p.input_layouts[k].as_ref(),
                    ) {
                        let src_v = t.view(l)?;
                        let mut dst_v = DeviceTypedViewMut::F32(buf.view_mut(cl)?);
                        cast.run(&src_v, &mut dst_v)?;
                    }
                }
                {
                    let up_v = upstream.0.view(upstream.1)?;
                    let mut dst_v =
                        DeviceTypedViewMut::F32(p.upstream_buf.view_mut(&p.upstream_layout)?);
                    p.upstream_cast.run(&up_v, &mut dst_v)?;
                }
                let f32_in = [
                    p.input_bufs[0].as_ref().zip(p.input_layouts[0].as_ref()),
                    p.input_bufs[1].as_ref().zip(p.input_layouts[1].as_ref()),
                    p.input_bufs[2].as_ref().zip(p.input_layouts[2].as_ref()),
                    p.input_bufs[3].as_ref().zip(p.input_layouts[3].as_ref()),
                ];
                self.gpu.backward(
                    &mut p.inner,
                    f32_in,
                    (&p.upstream_buf, &p.upstream_layout),
                    (&mut p.out_buf, &p.out_layout),
                    GradientMode::Overwrite,
                )?;
                let up_f32 = DeviceTypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.0.view_mut(output.1)?;
                p.out_cast.run(&up_f32, &mut dst_v, mode)
            }
        }
    }

    fn backward_inplace(
        &self,
        plan: &mut TypedBackward,
        inputs: [Option<(&DeviceTypedTensor, &Layout)>; 4],
        grad: (&mut DeviceTypedTensor, &Layout),
    ) -> Result<bool> {
        let TypedBackward::HalfUnary {
            cuda,
            dtype,
            op,
            len,
        } = plan
        else {
            return Ok(false);
        };
        if *len == 0 {
            return Ok(true);
        }
        let x_ptr = if *op != UnaryOp::Neg {
            half_read(cuda, inputs[0].unwrap().0, *dtype)?
        } else {
            std::ptr::null()
        };
        let ptr = half_write(cuda, grad.0, *dtype)?;
        match *dtype {
            DType::Bf16 => {
                // SAFETY: validated dense BF16 buffer; unary_bwd reads dy[i] before writing dx[i].
                check(unsafe {
                    fa_cuda_bf16_unary_bwd(cuda.session.ptr(), *op as i32, *len, x_ptr, ptr, ptr, 0)
                })?;
                Ok(true)
            }
            DType::F16 => {
                // SAFETY: validated dense F16 buffer; unary_bwd reads dy[i] before writing dx[i].
                check(unsafe {
                    fa_cuda_f16_unary_bwd(cuda.session.ptr(), *op as i32, *len, x_ptr, ptr, ptr, 0)
                })?;
                Ok(true)
            }
            _ => Err(invalid("HalfUnary requires Bf16 or F16")),
        }
    }

    fn can_backward_pair_inplace0(&self, plan0: &TypedBackward, plan1: &TypedBackward) -> bool {
        matches!(
            (plan0, plan1),
            (
                TypedBackward::HalfSwiGluBwd {
                    dtype: dt0,
                    operand: op0,
                    len: l0,
                    ..
                },
                TypedBackward::HalfSwiGluBwd {
                    dtype: dt1,
                    operand: op1,
                    len: l1,
                    ..
                }
            ) if *dt0 == *dt1 && *op0 != *op1 && *l0 == *l1
        )
    }

    fn backward_pair_inplace0(
        &self,
        plan0: &mut TypedBackward,
        plan1: &mut TypedBackward,
        inputs: [Option<Read<'_, DeviceTypedTensor>>; 4],
        grad0: Write<'_, DeviceTypedTensor>,
        out1: (Write<'_, DeviceTypedTensor>, GradientMode),
    ) -> Result<bool> {
        let (
            TypedBackward::HalfSwiGluBwd {
                cuda,
                dtype: dt0,
                operand: op0,
                len,
            },
            TypedBackward::HalfSwiGluBwd {
                dtype: dt1,
                operand: op1,
                len: len1,
                ..
            },
        ) = (plan0, plan1)
        else {
            return Ok(false);
        };
        if *dt0 != *dt1 || *op0 == *op1 || *len != *len1 {
            return Ok(false);
        }
        if *len == 0 {
            return Ok(true);
        }
        let g = half_read(cuda, inputs[0].unwrap().0, *dt0)?;
        let u = half_read(cuda, inputs[1].unwrap().0, *dt0)?;
        let ptr0 = half_write(cuda, grad0.0, *dt0)?;
        let ptr1 = half_write(cuda, out1.0.0, *dt0)?;
        let acc1 = i32::from(out1.1 == GradientMode::Accumulate);
        let (dg, acc_g, du, acc_u) = if *op0 == 0 {
            (ptr0, 0, ptr1, acc1)
        } else {
            (ptr1, acc1, ptr0, 0)
        };
        match *dt0 {
            DType::Bf16 => {
                // SAFETY: validated dense BF16 buffers; swiglu_split_bwd reads dm[i] before writing dg[i]/du[i].
                check(unsafe {
                    fa_cuda_bf16_swiglu_split_bwd(
                        cuda.session.ptr(),
                        *len,
                        g,
                        u,
                        ptr0,
                        dg,
                        du,
                        acc_g,
                        acc_u,
                    )
                })?;
                Ok(true)
            }
            DType::F16 => {
                // SAFETY: validated dense F16 buffers; swiglu_split_bwd reads dm[i] before writing dg[i]/du[i].
                check(unsafe {
                    fa_cuda_f16_swiglu_split_bwd(
                        cuda.session.ptr(),
                        *len,
                        g,
                        u,
                        ptr0,
                        dg,
                        du,
                        acc_g,
                        acc_u,
                    )
                })?;
                Ok(true)
            }
            _ => Err(invalid("HalfSwiGluBwd requires Bf16 or F16")),
        }
    }

    fn can_backward_pair(&self, plan0: &TypedBackward, plan1: &TypedBackward) -> bool {
        matches!(
            (plan0, plan1),
            (
                TypedBackward::HalfSwiGluBwd {
                    dtype: dt0,
                    operand: op0,
                    len: l0,
                    ..
                },
                TypedBackward::HalfSwiGluBwd {
                    dtype: dt1,
                    operand: op1,
                    len: l1,
                    ..
                }
            ) if *dt0 == *dt1 && *op0 != *op1 && *l0 == *l1
        ) || matches!(
            (plan0, plan1),
            (
                TypedBackward::HalfBiasSiluBwd {
                    dtype: dt0,
                    operand: op0,
                    len: l0,
                    outer: o0,
                    b_len: b0,
                    inner_stride: s0,
                    ..
                },
                TypedBackward::HalfBiasSiluBwd {
                    dtype: dt1,
                    operand: op1,
                    len: l1,
                    outer: o1,
                    b_len: b1,
                    inner_stride: s1,
                    ..
                }
            ) if *dt0 == *dt1
                && *op0 != *op1
                && *l0 == *l1
                && *o0 == *o1
                && *b0 == *b1
                && *s0 == *s1
        )
    }

    fn graph_capture_active(&self) -> bool {
        self.graph_fork_active.get()
    }

    fn tensor_addr(&self, tensor: &DeviceTypedTensor) -> usize {
        tensor.raw_read() as usize
    }

    fn forward_resources(&self, plan: &TypedForward) -> u8 {
        match plan {
            TypedForward::LtGemm(op) => {
                if op.plan.workspace_bytes() > 0 {
                    GRAPH_RES_BLAS_WORKSPACE
                } else {
                    0
                }
            }
            TypedForward::NoOp
            | TypedForward::Cast(_)
            | TypedForward::ComplexConj(_)
            | TypedForward::ComplexBinary(_)
            | TypedForward::ComplexAbs(_)
            | TypedForward::Embedding(_)
            | TypedForward::IndexSelect(_)
            | TypedForward::Gather(_)
            | TypedForward::ScatterAdd(_)
            | TypedForward::HalfNorm { .. }
            | TypedForward::HalfResidualRmsNorm { .. }
            | TypedForward::HalfStePass { .. }
            | TypedForward::HalfUnary { .. }
            | TypedForward::HalfBinary { .. }
            | TypedForward::HalfSwiGlu { .. }
            | TypedForward::HalfBiasSilu { .. }
            | TypedForward::TypedRope(_)
            | TypedForward::MaskedSdpa { .. } => 0,
            TypedForward::HalfSquareReduce { .. } => GRAPH_RES_REDUCE_SCRATCH,
            _ => GRAPH_RES_SERIAL,
        }
    }

    fn backward_resources(&self, plan: &TypedBackward) -> u8 {
        match plan {
            TypedBackward::LtGemm { op, .. } => {
                if op.plan.workspace_bytes() > 0 {
                    GRAPH_RES_BLAS_WORKSPACE
                } else {
                    0
                }
            }
            TypedBackward::Cast(_)
            | TypedBackward::ComplexConj(_)
            | TypedBackward::ComplexBinary { .. }
            | TypedBackward::ComplexAbs(_)
            | TypedBackward::Embedding(_)
            | TypedBackward::IndexSelect(_)
            | TypedBackward::Gather(_)
            | TypedBackward::ScatterAdd(_)
            | TypedBackward::HalfNorm { .. }
            | TypedBackward::HalfUnary { .. }
            | TypedBackward::HalfBinary { .. }
            | TypedBackward::HalfSwiGluBwd { .. }
            | TypedBackward::HalfSquareReduceBwd { .. }
            | TypedBackward::TypedRope { .. } => 0,
            TypedBackward::HalfAddBiasBwd { inner_stride, .. } => {
                if *inner_stride == 1 {
                    GRAPH_RES_REDUCE_SCRATCH
                } else {
                    0
                }
            }
            TypedBackward::HalfBiasSiluBwd {
                operand,
                inner_stride,
                ..
            } => {
                if *operand == 1 && *inner_stride == 1 {
                    GRAPH_RES_REDUCE_SCRATCH
                } else {
                    0
                }
            }
            _ => GRAPH_RES_SERIAL,
        }
    }

    fn set_stream_slot(&self, slot: u8) -> Result<()> {
        let ctx = self.gpu.0.session.ptr();
        // SAFETY: live session; slot is validated in 0..=2 by native adapter.
        check(unsafe { fa_cuda_set_stream_slot(ctx, i32::from(slot)) })
    }

    fn record_graph_event(&self, slot: u8, event: u8) -> Result<()> {
        let ctx = self.gpu.0.session.ptr();
        // SAFETY: live session with initialized event pool during graph capture.
        check(unsafe { fa_cuda_graph_record_event(ctx, i32::from(slot), i32::from(event)) })
    }

    fn wait_graph_event(&self, slot: u8, event: u8) -> Result<()> {
        let ctx = self.gpu.0.session.ptr();
        // SAFETY: live session with initialized event pool during graph capture.
        check(unsafe { fa_cuda_graph_wait_event(ctx, i32::from(slot), i32::from(event)) })
    }

    fn backward_pair(
        &self,
        plan0: &mut TypedBackward,
        plan1: &mut TypedBackward,
        inputs: [Option<Read<'_, DeviceTypedTensor>>; 4],
        upstream: Read<'_, DeviceTypedTensor>,
        out0: (Write<'_, DeviceTypedTensor>, GradientMode),
        out1: (Write<'_, DeviceTypedTensor>, GradientMode),
    ) -> Result<bool> {
        match (plan0, plan1) {
            (
                TypedBackward::HalfSwiGluBwd {
                    cuda,
                    dtype: dt0,
                    operand: op0,
                    len,
                },
                TypedBackward::HalfSwiGluBwd {
                    dtype: dt1,
                    operand: op1,
                    len: len1,
                    ..
                },
            ) if *dt0 == *dt1 && *op0 != *op1 && *len == *len1 => {
                if *len == 0 {
                    return Ok(true);
                }
                let g = half_read(cuda, inputs[0].unwrap().0, *dt0)?;
                let u = half_read(cuda, inputs[1].unwrap().0, *dt0)?;
                let dm = half_read(cuda, upstream.0, *dt0)?;
                let (dg, acc_g, du, acc_u) = if *op0 == 0 {
                    (
                        half_write(cuda, out0.0.0, *dt0)?,
                        i32::from(out0.1 == GradientMode::Accumulate),
                        half_write(cuda, out1.0.0, *dt0)?,
                        i32::from(out1.1 == GradientMode::Accumulate),
                    )
                } else {
                    (
                        half_write(cuda, out1.0.0, *dt0)?,
                        i32::from(out1.1 == GradientMode::Accumulate),
                        half_write(cuda, out0.0.0, *dt0)?,
                        i32::from(out0.1 == GradientMode::Accumulate),
                    )
                };
                match *dt0 {
                    DType::Bf16 => {
                        // SAFETY: validated distinct dense BF16 buffers of length `len` on retained session.
                        check(unsafe {
                            fa_cuda_bf16_swiglu_split_bwd(
                                cuda.session.ptr(),
                                *len,
                                g,
                                u,
                                dm,
                                dg,
                                du,
                                acc_g,
                                acc_u,
                            )
                        })?;
                    }
                    DType::F16 => {
                        // SAFETY: validated distinct dense F16 buffers of length `len` on retained session.
                        check(unsafe {
                            fa_cuda_f16_swiglu_split_bwd(
                                cuda.session.ptr(),
                                *len,
                                g,
                                u,
                                dm,
                                dg,
                                du,
                                acc_g,
                                acc_u,
                            )
                        })?;
                    }
                    _ => return Err(invalid("HalfSwiGluBwd requires Bf16 or F16")),
                }
                Ok(true)
            }
            (
                TypedBackward::HalfBiasSiluBwd {
                    cuda,
                    dtype: dt0,
                    operand: op0,
                    len,
                    outer,
                    b_len,
                    inner_stride,
                },
                TypedBackward::HalfBiasSiluBwd {
                    dtype: dt1,
                    operand: op1,
                    len: len1,
                    outer: outer1,
                    b_len: b_len1,
                    inner_stride: is1,
                    ..
                },
            ) if *dt0 == *dt1
                && *op0 != *op1
                && *len == *len1
                && *outer == *outer1
                && *b_len == *b_len1
                && *inner_stride == *is1 =>
            {
                let (dx_t, dx_mode, db_t, db_mode) = if *op0 == 0 {
                    (out0.0.0, out0.1, out1.0.0, out1.1)
                } else {
                    (out1.0.0, out1.1, out0.0.0, out0.1)
                };
                if *b_len == 0 {
                    return Ok(true);
                }
                if *outer == 0 {
                    if db_mode == GradientMode::Overwrite {
                        self.clear(db_t)?;
                    }
                    return Ok(true);
                }
                let x = half_read(cuda, inputs[0].unwrap().0, *dt0)?;
                let b = half_read(cuda, inputs[1].unwrap().0, *dt0)?;
                let dy = half_read(cuda, upstream.0, *dt0)?;
                let dx = half_write(cuda, dx_t, *dt0)?;
                let db = half_write(cuda, db_t, *dt0)?;
                let acc_x = i32::from(dx_mode == GradientMode::Accumulate);
                let acc_b = i32::from(db_mode == GradientMode::Accumulate);
                match *dt0 {
                    DType::Bf16 => {
                        // SAFETY: validated single-axis broadcast BF16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_bf16_bias_silu_bwd_dx(
                                cuda.session.ptr(),
                                *len,
                                *b_len,
                                *inner_stride,
                                x,
                                b,
                                dy,
                                dx,
                                acc_x,
                            )
                        })?;
                        if dx_mode == GradientMode::Overwrite {
                            // `dx` holds exact `dy * silu'(x + b)` hot in L2; reduce it directly without recomputing silu'.
                            // SAFETY: `dx` was just written on the same FIFO stream with exact `[outer, b_len, inner_stride]` shape.
                            check(unsafe {
                                fa_cuda_bf16_add_bias_bwd(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    dx.cast_const(),
                                    db,
                                    acc_b,
                                )
                            })?;
                        } else {
                            // SAFETY: `dx` accumulated with prior gradients, so recompute `dy * silu'(x + b)` for `db`.
                            check(unsafe {
                                fa_cuda_bf16_bias_silu_bwd_db(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    db,
                                    acc_b,
                                )
                            })?;
                        }
                    }
                    DType::F16 => {
                        // SAFETY: validated single-axis broadcast F16 buffers on retained session.
                        check(unsafe {
                            fa_cuda_f16_bias_silu_bwd_dx(
                                cuda.session.ptr(),
                                *len,
                                *b_len,
                                *inner_stride,
                                x,
                                b,
                                dy,
                                dx,
                                acc_x,
                            )
                        })?;
                        if dx_mode == GradientMode::Overwrite {
                            // `dx` holds exact `dy * silu'(x + b)` hot in L2; reduce it directly without recomputing silu'.
                            // SAFETY: `dx` was just written on the same FIFO stream with exact `[outer, b_len, inner_stride]` shape.
                            check(unsafe {
                                fa_cuda_f16_add_bias_bwd(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    dx.cast_const(),
                                    db,
                                    acc_b,
                                )
                            })?;
                        } else {
                            // SAFETY: `dx` accumulated with prior gradients, so recompute `dy * silu'(x + b)` for `db`.
                            check(unsafe {
                                fa_cuda_f16_bias_silu_bwd_db(
                                    cuda.session.ptr(),
                                    *outer,
                                    *b_len,
                                    *inner_stride,
                                    x,
                                    b,
                                    dy,
                                    db,
                                    acc_b,
                                )
                            })?;
                        }
                    }
                    _ => return Err(invalid("HalfBiasSiluBwd requires Bf16 or F16")),
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn project(
        &self,
        plan: &mut TypedProjection,
        upstream: Read<'_, DeviceTypedTensor>,
        output: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        match plan {
            TypedProjection::Complex64(p) => {
                p.run_complex(upstream.0.as_complex64()?, output.as_complex64_mut()?, mode)
            }
            TypedProjection::DirectF32(p) => {
                let up_f32 = upstream.0.as_f32()?;
                let out_f32 = output.as_f32_mut()?;
                self.gpu.project(p, (up_f32, upstream.1), out_f32, mode)
            }
            TypedProjection::DirectHalfCopy { cuda, dtype, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let up = half_read(cuda, upstream.0, *dtype)?;
                let dst = half_write(cuda, output, *dtype)?;
                let acc = i32::from(mode == GradientMode::Accumulate);
                // SAFETY: session ownership, dtypes, and equal contiguous lengths validated at prepare time.
                unsafe { half_copy_or_acc(cuda, *dtype, *len, up, dst, acc) }
            }
            TypedProjection::DirectHalfViewCopy { plan, view } => {
                let up_v = upstream.0.view(upstream.1)?;
                let mut dst_v = output.view_mut(view)?;
                plan.run(&up_v, &mut dst_v, mode)
            }
            TypedProjection::Promoted(p) => {
                {
                    let up_v = upstream.0.view(upstream.1)?;
                    let mut dst_v =
                        DeviceTypedViewMut::F32(p.upstream_buf.view_mut(&p.upstream_layout)?);
                    p.upstream_cast.run(&up_v, &mut dst_v)?;
                }
                self.gpu.project(
                    &mut p.inner,
                    (&p.upstream_buf, &p.upstream_layout),
                    &mut p.out_buf,
                    GradientMode::Overwrite,
                )?;
                let up_f32 = DeviceTypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.view_mut(&p.out_layout)?;
                p.out_cast.run(&up_f32, &mut dst_v, mode)
            }
        }
    }
}

struct CapturedTypedGraph {
    cuda: Cuda,
    exec: NonNull<c_void>,
    leaves: Vec<(usize, StorageId, *const c_void, DType, bool)>,
    updated_roots: Vec<usize>,
    seeds: Vec<(Value, *const c_void, DType, Layout)>,
    rate_bits: u32,
}

impl Drop for CapturedTypedGraph {
    fn drop(&mut self) {
        // SAFETY: sole owner of exec; retains live CUDA session; native synchronizes before destroy.
        unsafe { fa_cuda_graph_destroy(self.cuda.session.ptr(), self.exec.as_ptr()) }
    }
}

struct TypedCaptureGuard {
    ctx: *mut c_void,
    fork_flag: Rc<Cell<bool>>,
    active: bool,
}
impl Drop for TypedCaptureGuard {
    fn drop(&mut self) {
        self.fork_flag.set(false);
        // SAFETY: live session; restores main stream before any capture abort/end.
        unsafe {
            let _ = fa_cuda_set_stream_slot(self.ctx, 0);
            if self.active {
                fa_cuda_capture_abort(self.ctx);
            }
        }
    }
}

struct CapturedTypedAdamWGraph {
    cuda: Cuda,
    exec: NonNull<c_void>,
    leaves: Vec<(usize, StorageId, *const c_void, DType, bool)>,
    updated_leaves: Vec<Value>,
    seeds: Vec<(Value, *const c_void, DType, Layout)>,
    ctrl_ptr: *mut c_void,
    moment_ptrs: Vec<(*const f32, *const f32)>,
    master_ptrs: Vec<Option<*const f32>>,
    non_lr_fp: (u32, u32, u32, u32, Option<u32>),
}

impl Drop for CapturedTypedAdamWGraph {
    fn drop(&mut self) {
        // SAFETY: sole owner of exec; retains live CUDA session; native synchronizes before destroy.
        unsafe { fa_cuda_graph_destroy(self.cuda.session.ptr(), self.exec.as_ptr()) }
    }
}

struct CapturedTypedScaledAdamWGraph {
    cuda: Cuda,
    exec: NonNull<c_void>,
    leaves: Vec<(usize, StorageId, *const c_void, DType, bool)>,
    updated_leaves: Vec<Value>,
    root_value: Value,
    root_layout: Layout,
    scaled_seed_ptr: *const c_void,
    scaler_ptr: *mut c_void,
    ctrl_ptr: *mut c_void,
    moment_ptrs: Vec<(*const f32, *const f32)>,
    master_ptrs: Vec<Option<*const f32>>,
    non_lr_fp: (u32, u32, u32, u32, Option<u32>),
}

impl Drop for CapturedTypedScaledAdamWGraph {
    fn drop(&mut self) {
        // SAFETY: sole owner of exec; retains live CUDA session; native synchronizes before destroy.
        unsafe { fa_cuda_graph_destroy(self.cuda.session.ptr(), self.exec.as_ptr()) }
    }
}

/// Prepared mixed-precision CUDA training tape (`F32` / `Bf16` / `F16`) with explicit `Cast`
/// boundaries, native BF16/FP16 Tensor Core fast paths, zero hot-path allocations, zero-sync
/// `GradScaler` integration, and CUDA Graph capture.
pub struct TypedTape {
    core: Core<TypedGpu>,
    elided_outputs: Vec<usize>,
    capture_warmed: bool,
    captured: Option<CapturedTypedGraph>,
    adamw_capture_warmed: bool,
    captured_adamw: Option<CapturedTypedAdamWGraph>,
    scaled_seed: Option<DeviceTypedTensor>,
    scaled_adamw_capture_warmed: bool,
    captured_scaled_adamw: Option<CapturedTypedScaledAdamWGraph>,
    fused: Option<CudaFusedPlan>,
    fused_checked: bool,
}

fn fuse_residual_rmsnorm(core: &mut Core<TypedGpu>, limit: usize) -> Result<()> {
    let parts = core.internals_mut();
    let values = &parts.program.0.values;
    let cuda = &parts.backend.gpu.0;
    let n_steps = parts.steps.len();
    if n_steps < 2 {
        return Ok(());
    }
    let end = limit.min(n_steps - 1);
    for idx in 0..end {
        let h = parts.steps[idx].output;
        let n = parts.steps[idx + 1].output;
        let (a, b, dtype, rows, cols, eps, inv_rms_state) =
            match (&parts.steps[idx].forward, &parts.steps[idx + 1].forward) {
                (
                    TypedForward::HalfBinary {
                        dtype: dt0,
                        op: BinaryOp::Add,
                        len,
                        b_len: 0,
                        ..
                    },
                    TypedForward::HalfNorm {
                        dtype: dt1,
                        kind: NormKind::RmsNorm,
                        rows,
                        cols,
                        eps,
                        inv_rms_state,
                        ..
                    },
                ) if *dt0 == *dt1
                    && *len == rows.saturating_mul(*cols)
                    && parts.steps[idx + 1].inputs == [Some(h), None, None, None]
                    && parts.steps[idx].extra_output.is_none()
                    && parts.steps[idx + 1].extra_output.is_none() =>
                {
                    let (Some(a), Some(b)) =
                        (parts.steps[idx].inputs[0], parts.steps[idx].inputs[1])
                    else {
                        continue;
                    };
                    (a, b, *dt0, *rows, *cols, *eps, inv_rms_state.clone())
                }
                _ => continue,
            };
        if parts.steps[idx + 1].edges.len() > 1 {
            continue;
        }
        if let Some(e) = parts.steps[idx + 1].edges.first() {
            if e.scratch.is_some()
                || !e.contributes
                || !matches!(
                    e.plan,
                    TypedBackward::HalfNorm {
                        kind: NormKind::RmsNorm,
                        ..
                    }
                )
            {
                continue;
            }
        }
        let a_root = values[a].root;
        let b_root = values[b].root;
        if a_root == h || b_root == h || a_root == n || b_root == n || h == n {
            continue;
        }
        let (Some(a_owner), Some(b_owner), Some(h_owner), Some(n_owner)) = (
            parts.owners[a_root].as_ref(),
            parts.owners[b_root].as_ref(),
            parts.owners[h].as_ref(),
            parts.owners[n].as_ref(),
        ) else {
            continue;
        };
        if h_owner.shares_storage(a_owner)
            || h_owner.shares_storage(b_owner)
            || h_owner.shares_storage(n_owner)
        {
            continue;
        }
        if n_owner.shares_storage(a_owner) || n_owner.shares_storage(b_owner) {
            let n_def = &values[n];
            let fresh = Shared::new(parts.backend.zeros(n_def.layout.shape(), n_def.dtype)?)?;
            parts.owners[n] = Some(fresh);
            parts.resources.activation_bytes = parts
                .resources
                .activation_bytes
                .saturating_add(n_def.layout.shape().len() * n_def.dtype.byte_size());
        }
        let residual_owner = parts.owners[h].as_ref().unwrap().clone();
        parts.steps[idx].inputs = [None, None, None, None];
        parts.steps[idx].forward = TypedForward::NoOp;
        parts.steps[idx].dependencies = [false; 4];
        parts.steps[idx].saved = [None, None, None, None];

        let has_bwd = !parts.steps[idx + 1].edges.is_empty();
        parts.steps[idx + 1].inputs = [Some(a), Some(b), None, None];
        parts.steps[idx + 1].extra_output = Some(h);
        parts.steps[idx + 1].save_extra = has_bwd;
        parts.steps[idx + 1].dependencies = [false; 4];
        parts.steps[idx + 1].saved = [None, None, None, None];
        parts.steps[idx + 1].forward = TypedForward::HalfResidualRmsNorm {
            cuda: cuda.clone(),
            dtype,
            rows,
            cols,
            eps,
            residual_owner,
            inv_rms_state,
        };
        if let Some(edge) = parts.steps[idx + 1].edges.first_mut() {
            if let TypedBackward::HalfNorm { x_slot, .. } = &mut edge.plan {
                *x_slot = 2;
                edge.dependencies = [false, false, true, false];
            }
        }
    }
    Ok(())
}

fn fuse_ste_pass(core: &mut Core<TypedGpu>, limit: usize, elided: &mut Vec<usize>) -> Result<()> {
    let parts = core.internals_mut();
    let values = &parts.program.0.values;
    let cuda = &parts.backend.gpu.0;
    let n_steps = parts.steps.len();
    if n_steps < 2 {
        return Ok(());
    }
    let end = limit.min(n_steps - 1);
    for idx in 0..end {
        let diff = parts.steps[idx].output;
        let z_ste = parts.steps[idx + 1].output;
        let (dtype, len, zq, ze) = match (&parts.steps[idx].forward, &parts.steps[idx + 1].forward)
        {
            (
                TypedForward::HalfBinary {
                    dtype: dt0,
                    op: BinaryOp::Sub,
                    len: len0,
                    b_len: 0,
                    ..
                },
                TypedForward::HalfBinary {
                    dtype: dt1,
                    op: BinaryOp::Add,
                    len: len1,
                    b_len: 0,
                    ..
                },
            ) if *dt0 == *dt1
                && *len0 == *len1
                && parts.steps[idx].gradient.is_none()
                && parts.steps[idx].edges.is_empty()
                && parts.steps[idx].extra_output.is_none()
                && parts.steps[idx + 1].extra_output.is_none() =>
            {
                let (Some(zq), Some(ze)) = (parts.steps[idx].inputs[0], parts.steps[idx].inputs[1])
                else {
                    continue;
                };
                (*dt0, *len0, zq, ze)
            }
            _ => continue,
        };
        if !is_dense_zero_offset(&values[zq].layout) || !is_dense_zero_offset(&values[ze].layout) {
            continue;
        }
        let (Some(in0), Some(in1)) = (
            parts.steps[idx + 1].inputs[0],
            parts.steps[idx + 1].inputs[1],
        ) else {
            continue;
        };
        let ze_root = values[ze].root;
        let (ze_in, diff_in, ze_op) = if values[in0].root == ze_root
            && values[in1].root == diff
            && !values[in1].requires_grad
            && is_dense_zero_offset(&values[in0].layout)
            && is_dense_zero_offset(&values[in1].layout)
        {
            (in0, in1, 0usize)
        } else if values[in1].root == ze_root
            && values[in0].root == diff
            && !values[in0].requires_grad
            && is_dense_zero_offset(&values[in1].layout)
            && is_dense_zero_offset(&values[in0].layout)
        {
            (in1, in0, 1usize)
        } else {
            continue;
        };
        if parts
            .program
            .roots()
            .iter()
            .any(|r| values[r.index].root == diff)
        {
            continue;
        }
        let used_elsewhere = parts.steps.iter().enumerate().any(|(k, st)| {
            k != idx + 1 && st.inputs.iter().flatten().any(|&v| values[v].root == diff)
        });
        if used_elsewhere || values[ze_in].root == diff || values[zq].root == diff {
            continue;
        }
        let _ = diff_in;
        if parts.steps[idx + 1].edges.len() > 1 {
            continue;
        }
        if let Some(e) = parts.steps[idx + 1].edges.first() {
            if e.scratch.is_some()
                || !e.contributes
                || !matches!(
                    e.plan,
                    TypedBackward::HalfBinary {
                        op: BinaryOp::Add,
                        operand,
                        b_len: 0,
                        ..
                    } if operand == ze_op
                )
            {
                continue;
            }
        }
        let diff_def = &values[diff];
        let diff_bytes = diff_def.layout.shape().len() * diff_def.dtype.byte_size();
        let diff_owner = parts.owners[diff].as_ref().unwrap().clone();
        let diff_unique = !parts.owners.iter().enumerate().any(|(other, o)| {
            other != diff && o.as_ref().is_some_and(|o| o.shares_storage(&diff_owner))
        });
        let zq_root = values[zq].root;
        let ze_in_root = values[ze_in].root;
        let out_shares_in = parts.owners[z_ste].as_ref().is_some_and(|o| {
            parts.owners[zq_root]
                .as_ref()
                .is_some_and(|a| o.shares_storage(a))
                || parts.owners[ze_in_root]
                    .as_ref()
                    .is_some_and(|b| o.shares_storage(b))
        });
        let mut diff_recycled = false;
        if out_shares_in {
            let out_def = &values[z_ste];
            if diff_unique
                && diff_def.layout.shape() == out_def.layout.shape()
                && diff_def.dtype == out_def.dtype
            {
                parts.owners[z_ste] = Some(diff_owner);
                diff_recycled = true;
            } else {
                parts.owners[z_ste] = Some(Shared::new(
                    parts.backend.zeros(out_def.layout.shape(), out_def.dtype)?,
                )?);
                parts.resources.activation_bytes = parts
                    .resources
                    .activation_bytes
                    .saturating_add(out_def.layout.shape().len() * out_def.dtype.byte_size());
            }
        }
        parts.owners[diff] = None;
        if diff_unique && !diff_recycled {
            parts.resources.activation_bytes -= diff_bytes;
        }
        parts.steps[idx].inputs = [None, None, None, None];
        parts.steps[idx].forward = TypedForward::NoOp;
        parts.steps[idx].dependencies = [false; 4];
        parts.steps[idx].saved = [None, None, None, None];

        parts.steps[idx + 1].inputs = [Some(ze_in), Some(zq), None, None];
        parts.steps[idx + 1].forward = TypedForward::HalfStePass {
            cuda: cuda.clone(),
            dtype,
            len,
        };
        parts.steps[idx + 1].dependencies = [false; 4];
        parts.steps[idx + 1].saved = [None, None, None, None];
        if let Some(edge) = parts.steps[idx + 1].edges.first_mut() {
            if let TypedBackward::HalfBinary { operand, .. } = &mut edge.plan {
                *operand = 0;
            }
        }
        elided.push(diff);
    }
    Ok(())
}

#[cfg(feature = "cudnn")]
fn propagate_conv1d_nlc(core: &mut Core<TypedGpu>, limit: usize) -> Result<()> {
    let parts = core.internals_mut();
    let values = &parts.program.0.values;
    let cuda = &parts.backend.gpu.0;
    let n_steps = parts.steps.len();
    if n_steps == 0 {
        return Ok(());
    }
    let end = limit.min(n_steps - 1);

    #[derive(Clone, Copy)]
    enum NlcKind {
        Conv(crate::Conv1dSpec, DType),
        Interior,
    }
    let mut step_kind: Vec<Option<NlcKind>> = vec![None; n_steps];
    let mut val_producer: Vec<Option<usize>> = vec![None; values.len()];
    for (idx, step) in parts.steps.iter().enumerate() {
        val_producer[step.output] = Some(idx);
    }
    let mut is_root_or_aliased = vec![false; values.len()];
    for r in parts.program.roots() {
        is_root_or_aliased[values[r.index].root] = true;
    }
    for (i, def) in values.iter().enumerate() {
        if i != def.root {
            is_root_or_aliased[def.root] = true;
        }
    }

    // Pass 1: discover candidate Conv1d and interior elementwise/bias steps inside `0..=end`.
    for idx in 0..=end {
        let step = &parts.steps[idx];
        let out_v = step.output;
        let out_dims = values[out_v].layout.shape().dims();
        if out_dims.len() != 3 || !is_dense_zero_offset(&values[out_v].layout) {
            continue;
        }
        let (c_dim, l_dim) = (out_dims[1] as u64, out_dims[2] as u64);
        match &step.forward {
            TypedForward::CudnnTcConv {
                dtype, nlc: None, ..
            } if is_half_dtype(*dtype) => {
                if let Kind::Compute {
                    operation: Operation::Conv1d(spec),
                    ..
                } = values[out_v].kind
                {
                    let (Some(x_v), Some(w_v)) = (step.inputs[0], step.inputs[1]) else {
                        continue;
                    };
                    if spec.batch == 0
                        || spec.in_channels == 0
                        || spec.out_channels == 0
                        || spec.input_len == 0
                        || spec.output_len().unwrap_or(0) == 0
                        || !is_dense_zero_offset(&values[x_v].layout)
                        || !is_dense_zero_offset(&values[w_v].layout)
                    {
                        continue;
                    }
                    let edges_ok = step.edges.iter().all(|e| {
                        e.scratch.is_none()
                            && e.contributes
                            && matches!(
                                e.plan,
                                TypedBackward::CudnnTcConv {
                                    transposed: false,
                                    nlc: None,
                                    ..
                                }
                            )
                    });
                    if edges_ok {
                        step_kind[idx] = Some(NlcKind::Conv(spec, *dtype));
                    }
                }
            }
            TypedForward::HalfBiasSilu {
                dtype,
                b_len,
                b_inner_stride,
                ..
            } if is_half_dtype(*dtype) && *b_len == c_dim && *b_inner_stride == l_dim => {
                let (Some(x_v), Some(b_v)) = (step.inputs[0], step.inputs[1]) else {
                    continue;
                };
                if val_producer[x_v].is_some_and(|p| step_kind[p].is_some())
                    && val_producer[b_v].is_none_or(|p| step_kind[p].is_none())
                    && step.edges.iter().all(|e| {
                        e.scratch.is_none()
                            && e.contributes
                            && matches!(e.plan, TypedBackward::HalfBiasSiluBwd { .. })
                    })
                {
                    step_kind[idx] = Some(NlcKind::Interior);
                }
            }
            TypedForward::HalfUnary { dtype, .. } if is_half_dtype(*dtype) => {
                if let Some(x_v) = step.inputs[0] {
                    if val_producer[x_v].is_some_and(|p| step_kind[p].is_some())
                        && step.edges.iter().all(|e| {
                            e.scratch.is_none()
                                && e.contributes
                                && matches!(e.plan, TypedBackward::HalfUnary { .. })
                        })
                    {
                        step_kind[idx] = Some(NlcKind::Interior);
                    }
                }
            }
            TypedForward::HalfBinary {
                dtype,
                b_len,
                b_inner_stride,
                ..
            } if is_half_dtype(*dtype) => {
                let (Some(a_v), Some(b_v)) = (step.inputs[0], step.inputs[1]) else {
                    continue;
                };
                let a_nlc = val_producer[a_v].is_some_and(|p| step_kind[p].is_some());
                let b_nlc = val_producer[b_v].is_some_and(|p| step_kind[p].is_some());
                let valid = if *b_len == 0 {
                    a_nlc && b_nlc
                } else {
                    a_nlc && !b_nlc && *b_len == c_dim && *b_inner_stride == l_dim
                };
                if valid
                    && step.edges.iter().all(|e| {
                        e.scratch.is_none()
                            && e.contributes
                            && matches!(
                                e.plan,
                                TypedBackward::HalfBinary { .. }
                                    | TypedBackward::HalfAddBiasBwd { .. }
                            )
                    })
                {
                    step_kind[idx] = Some(NlcKind::Interior);
                }
            }
            _ => {}
        }
    }

    // Pass 2: fixed-point pruning so every pure-NLC value is consumed exclusively by NLC steps
    // on NLC-accepting input slots, and every chain exit is a `Conv1d` step.
    let accepts_nlc_slot = |kind: NlcKind, fwd: &TypedForward, slot: usize| -> bool {
        match kind {
            NlcKind::Conv(_, _) => slot == 0,
            NlcKind::Interior => match fwd {
                TypedForward::HalfBinary { b_len: 0, .. } => slot == 0 || slot == 1,
                _ => slot == 0,
            },
        }
    };
    let mut pure_nlc_step = vec![false; n_steps];
    loop {
        let mut changed = false;
        for idx in 0..=end {
            let Some(kind) = step_kind[idx] else {
                pure_nlc_step[idx] = false;
                continue;
            };
            let v = parts.steps[idx].output;
            let mut has_consumer = false;
            let mut all_consumers_nlc = !is_root_or_aliased[v];
            if all_consumers_nlc {
                for (c_idx, c_step) in parts.steps.iter().enumerate() {
                    for (slot, inp) in c_step.inputs.iter().enumerate() {
                        if *inp == Some(v) {
                            has_consumer = true;
                            let ok = step_kind[c_idx]
                                .is_some_and(|ck| accepts_nlc_slot(ck, &c_step.forward, slot));
                            if !ok {
                                all_consumers_nlc = false;
                            }
                        }
                    }
                }
            }
            pure_nlc_step[idx] = has_consumer && all_consumers_nlc;
            if matches!(kind, NlcKind::Interior) {
                let inputs_ok = match &parts.steps[idx].forward {
                    TypedForward::HalfBinary { b_len: 0, .. } => {
                        parts.steps[idx].inputs[0]
                            .and_then(|u| val_producer[u])
                            .is_some_and(|p| pure_nlc_step[p])
                            && parts.steps[idx].inputs[1]
                                .and_then(|u| val_producer[u])
                                .is_some_and(|p| pure_nlc_step[p])
                    }
                    _ => parts.steps[idx].inputs[0]
                        .and_then(|u| val_producer[u])
                        .is_some_and(|p| pure_nlc_step[p]),
                };
                if !pure_nlc_step[idx] || !inputs_ok {
                    step_kind[idx] = None;
                    pure_nlc_step[idx] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Keep only Conv1d steps that participate in at least one internal pure-NLC boundary.
    let mut active_conv = vec![false; n_steps];
    for idx in 0..=end {
        if matches!(step_kind[idx], Some(NlcKind::Conv(_, _))) {
            let input_is_nlc = parts.steps[idx].inputs[0]
                .and_then(|u| val_producer[u])
                .is_some_and(|p| pure_nlc_step[p]);
            let output_is_nlc = pure_nlc_step[idx];
            if input_is_nlc || output_is_nlc {
                active_conv[idx] = true;
            }
        }
    }
    if !active_conv.iter().any(|&a| a) {
        return Ok(());
    }

    // Pass 3 (fallible): build all NHWC cuDNN plans and transpose aux states before mutating steps.
    struct BuiltConvNlc {
        step_idx: usize,
        fwd_plan: CudnnTcConvPlan,
        bwd_plans: Vec<(usize, CudnnTcConvPlan)>,
        aux: Rc<RefCell<ConvNlcAux>>,
    }
    let mut built = Vec::new();
    let policy = cuda.convolution_policy();
    for idx in 0..=end {
        if !active_conv[idx] {
            continue;
        }
        let Some(NlcKind::Conv(spec, dtype)) = step_kind[idx] else {
            continue;
        };
        let input_is_nlc = parts.steps[idx].inputs[0]
            .and_then(|u| val_producer[u])
            .is_some_and(|p| pure_nlc_step[p]);
        let output_is_nlc = pure_nlc_step[idx];
        let out_len = spec.output_len()?;
        let ic_per_group = spec.in_channels / spec.groups;

        let Ok(fwd_desc) = CudnnTcConvDesc::from_conv1d(
            spec,
            dtype,
            false,
            ConvGraphOp::Forward,
            ConvLayout::Nhwc,
            ConvLayout::Nhwc,
            ConvEpilogue::None,
            policy,
        ) else {
            return Ok(());
        };
        let Ok(fwd_plan) = CudnnTcConvPlan::new(cuda, fwd_desc) else {
            return Ok(());
        };

        let mut bwd_plans = Vec::with_capacity(parts.steps[idx].edges.len());
        let mut has_dx = false;
        let mut has_dw = false;
        let mut first_bwd_op = None;
        for (e_idx, edge) in parts.steps[idx].edges.iter().enumerate() {
            let TypedBackward::CudnnTcConv { operand, .. } = edge.plan else {
                return Ok(());
            };
            if first_bwd_op.is_none() {
                first_bwd_op = Some(operand);
            }
            let op_kind = if operand == 0 {
                has_dx = true;
                ConvGraphOp::BackwardData
            } else {
                has_dw = true;
                ConvGraphOp::BackwardFilter
            };
            let Ok(b_desc) = CudnnTcConvDesc::from_conv1d(
                spec,
                dtype,
                false,
                op_kind,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                policy,
            ) else {
                return Ok(());
            };
            let Ok(b_plan) = CudnnTcConvPlan::new(cuda, b_desc) else {
                return Ok(());
            };
            bwd_plans.push((e_idx, b_plan));
        }

        let w_nlc = cuda.zeros_typed(dtype, [spec.out_channels, spec.kernel, ic_per_group])?;
        let w_to_nlc =
            HalfTransposePlan::new(cuda, dtype, spec.out_channels, ic_per_group, spec.kernel)?;
        let (x_nlc, x_to_nlc) = if !input_is_nlc {
            (
                Some(cuda.zeros_typed(dtype, [spec.batch, spec.input_len, spec.in_channels])?),
                Some(HalfTransposePlan::new(
                    cuda,
                    dtype,
                    spec.batch,
                    spec.in_channels,
                    spec.input_len,
                )?),
            )
        } else {
            (None, None)
        };
        let (y_nlc, y_to_ncl) = if !output_is_nlc {
            (
                Some(cuda.zeros_typed(dtype, [spec.batch, out_len, spec.out_channels])?),
                Some(HalfTransposePlan::new(
                    cuda,
                    dtype,
                    spec.batch,
                    out_len,
                    spec.out_channels,
                )?),
            )
        } else {
            (None, None)
        };
        let (dy_nlc, dy_to_nlc, dy_convert_operand) = if !output_is_nlc && first_bwd_op.is_some() {
            (
                Some(cuda.zeros_typed(dtype, [spec.batch, out_len, spec.out_channels])?),
                Some(HalfTransposePlan::new(
                    cuda,
                    dtype,
                    spec.batch,
                    spec.out_channels,
                    out_len,
                )?),
                first_bwd_op,
            )
        } else {
            (None, None, None)
        };
        let (dx_nlc, dx_to_ncl) = if !input_is_nlc && has_dx {
            (
                Some(cuda.zeros_typed(dtype, [spec.batch, spec.input_len, spec.in_channels])?),
                Some(HalfTransposePlan::new(
                    cuda,
                    dtype,
                    spec.batch,
                    spec.input_len,
                    spec.in_channels,
                )?),
            )
        } else {
            (None, None)
        };
        let (dw_nlc, dw_to_ncl) = if has_dw {
            (
                Some(cuda.zeros_typed(dtype, [spec.out_channels, spec.kernel, ic_per_group])?),
                Some(HalfTransposePlan::new(
                    cuda,
                    dtype,
                    spec.out_channels,
                    spec.kernel,
                    ic_per_group,
                )?),
            )
        } else {
            (None, None)
        };
        let aux = Rc::new(RefCell::new(ConvNlcAux {
            w_nlc,
            w_to_nlc,
            x_nlc,
            x_to_nlc,
            y_nlc,
            y_to_ncl,
            dy_nlc,
            dy_to_nlc,
            dy_convert_operand,
            dx_nlc,
            dx_to_ncl,
            dw_nlc,
            dw_to_ncl,
            bwd_mem_owner: first_bwd_op,
        }));
        built.push(BuiltConvNlc {
            step_idx: idx,
            fwd_plan,
            bwd_plans,
            aux,
        });
    }

    // Pass 4 (infallible): commit all NHWC conv plans and rewrite interior bias strides to NLC (1).
    for item in built {
        let step = &mut parts.steps[item.step_idx];
        if let TypedForward::CudnnTcConv { plan, nlc, .. } = &mut step.forward {
            **plan = item.fwd_plan;
            *nlc = Some(Rc::clone(&item.aux));
        }
        for (e_idx, b_plan) in item.bwd_plans {
            if let TypedBackward::CudnnTcConv { plan, nlc, .. } = &mut step.edges[e_idx].plan {
                **plan = b_plan;
                *nlc = Some(Rc::clone(&item.aux));
            }
        }
    }
    for idx in 0..=end {
        if !matches!(step_kind[idx], Some(NlcKind::Interior)) {
            continue;
        }
        let step = &mut parts.steps[idx];
        match &mut step.forward {
            TypedForward::HalfBiasSilu { b_inner_stride, .. } => {
                *b_inner_stride = 1;
                for edge in &mut step.edges {
                    if let TypedBackward::HalfBiasSiluBwd {
                        len,
                        outer,
                        b_len,
                        inner_stride,
                        ..
                    } = &mut edge.plan
                    {
                        *inner_stride = 1;
                        *outer = *len / *b_len;
                    }
                }
            }
            TypedForward::HalfBinary {
                len,
                b_len,
                b_inner_stride,
                ..
            } if *b_len > 0 => {
                let total = *len;
                let channels = *b_len;
                *b_inner_stride = 1;
                for edge in &mut step.edges {
                    match &mut edge.plan {
                        TypedBackward::HalfBinary {
                            b_inner_stride: bis,
                            ..
                        } => *bis = 1,
                        TypedBackward::HalfAddBiasBwd {
                            outer,
                            inner_stride,
                            ..
                        } => {
                            *inner_stride = 1;
                            *outer = total / channels;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn fuse_lt_gemm_f32_out(
    core: &mut Core<TypedGpu>,
    nvrtc_barrier: Option<usize>,
    protected_slots: &[usize],
) -> Result<()> {
    let parts = core.internals_mut();
    let n_steps = parts.steps.len();
    if n_steps < 2 {
        return Ok(());
    }
    let n_grads = parts.gradients.len();
    let mut writers = vec![0usize; n_grads];
    for slot in parts.roots.iter().filter_map(|r| r.gradient) {
        writers[slot] += 1;
    }
    for edge in parts.steps.iter().flat_map(|s| &s.edges) {
        writers[edge.target] += 1;
    }
    let limit = nvrtc_barrier
        .map(|b| b.min(n_steps - 1))
        .unwrap_or(n_steps - 1);
    let mut blocked = vec![false; n_grads];
    for &s in protected_slots {
        if s < n_grads {
            blocked[s] = true;
        }
    }
    if nvrtc_barrier.is_some() {
        for slot in parts.roots.iter().filter_map(|r| r.gradient) {
            blocked[slot] = true;
        }
        for step in &parts.steps[limit + 1..] {
            if let Some(s) = step.gradient {
                blocked[s] = true;
            }
            for edge in &step.edges {
                blocked[edge.target] = true;
            }
        }
    }
    let mut consumer_step: Vec<Option<usize>> = vec![None; n_grads];
    for (idx, step) in parts.steps.iter().enumerate() {
        if let Some(g) = step.gradient {
            consumer_step[g] = Some(idx);
        }
    }
    let values = &parts.program.0.values;
    let mut elided_cast_steps: Vec<(usize, usize)> = Vec::new();
    for step_idx in 0..=limit {
        for e_idx in 0..parts.steps[step_idx].edges.len() {
            let (mid_slot, src_dtype, desc) = {
                let e = &parts.steps[step_idx].edges[e_idx];
                if !e.contributes
                    || e.scratch.is_some()
                    || e.layout.offset() != 0
                    || !e.layout.is_contiguous()
                {
                    continue;
                }
                let TypedBackward::LtGemm { op, .. } = &e.plan else {
                    continue;
                };
                if !is_half_dtype(op.dtype) || op.out_dtype != op.dtype {
                    continue;
                }
                (e.target, op.dtype, op.desc)
            };
            if parts.gradients[mid_slot].leaf || writers[mid_slot] != 1 || blocked[mid_slot] {
                continue;
            }
            let Some(cast_idx) = consumer_step[mid_slot] else {
                continue;
            };
            if cast_idx > limit || cast_idx == step_idx || parts.steps[cast_idx].edges.len() != 1 {
                continue;
            }
            let ce = &parts.steps[cast_idx].edges[0];
            let f32_target = ce.target;
            if !ce.contributes
                || ce.scratch.is_some()
                || ce.layout.offset() != 0
                || !ce.layout.is_contiguous()
                || blocked[f32_target]
            {
                continue;
            }
            let TypedBackward::Cast(cast_bwd) = &ce.plan else {
                continue;
            };
            if cast_bwd.spec().src() != DType::F32
                || cast_bwd.spec().dst() != src_dtype
                || cast_bwd.workspace_bytes() != 0
            {
                continue;
            }
            let dst_def = &values[parts.gradients[f32_target].owner_root];
            if dst_def.dtype != DType::F32 || dst_def.layout.shape() != ce.layout.shape() {
                continue;
            }
            let mut f32_desc = desc;
            f32_desc.output_dtype = DType::F32;
            let Ok(f32_plan) = CublasLtMatmulPlan::new(&parts.backend.gpu.0, f32_desc) else {
                continue;
            };
            let edge = &mut parts.steps[step_idx].edges[e_idx];
            if let TypedBackward::LtGemm { op, .. } = &mut edge.plan {
                op.plan = f32_plan;
                op.desc = f32_desc;
                op.out_dtype = DType::F32;
            }
            edge.target = f32_target;
            elided_cast_steps.push((cast_idx, mid_slot));
        }
    }
    for (cast_idx, mid_slot) in elided_cast_steps {
        parts.steps[cast_idx].edges.clear();
        parts.steps[cast_idx].gradient = None;
        let grad = &mut parts.gradients[mid_slot];
        grad.dead = true;
        let def = &values[grad.owner_root];
        parts.resources.gradient_bytes -= def.layout.shape().len() * def.dtype.byte_size();
        grad.data = parts.backend.zeros(&Shape::new([0])?, def.dtype)?;
    }
    Ok(())
}

fn optimize_half_sdpa_direct(core: &mut Core<TypedGpu>) {
    let parts = core.internals_mut();
    for step in parts.steps.iter_mut() {
        let TypedForward::HalfSdpa { state, .. } = &step.forward else {
            continue;
        };
        if step.edges.is_empty() {
            continue;
        }
        let all_direct = step.edges.iter().all(|e| {
            e.scratch.is_none() && e.contributes && matches!(e.plan, TypedBackward::HalfSdpa { .. })
        });
        if !all_direct {
            continue;
        }
        let mut distinct = true;
        for i in 0..step.edges.len() {
            for j in (i + 1)..step.edges.len() {
                if step.edges[i].target == step.edges[j].target {
                    distinct = false;
                }
            }
        }
        if !distinct {
            continue;
        }
        let mut launch_op = None;
        for e in &step.edges {
            if let TypedBackward::HalfSdpa { operand, .. } = e.plan {
                launch_op = Some(operand);
            }
        }
        let Some(launch_op) = launch_op else {
            continue;
        };
        let launch_deps = {
            let mut st = state.borrow_mut();
            st.direct_targets = true;
            st.direct_launch_operand = Some(launch_op);
            st.dk_cache = None;
            st.dv_cache = None;
            if !st.has_dq && !st.has_dk && st.has_dv {
                [true, true, false, false]
            } else {
                [true, true, true, false]
            }
        };
        for e in &mut step.edges {
            if let TypedBackward::HalfSdpa { operand, .. } = e.plan {
                e.dependencies = if operand == launch_op {
                    launch_deps
                } else {
                    [false, false, false, false]
                };
            }
        }
    }
}

fn fuse_mid_graph_patterns(core: &mut Core<TypedGpu>) -> Result<Vec<usize>> {
    let nvrtc_info = core.analyze_mixed_fusion(&vec![false; core.gradient_count()]);
    let nvrtc_barrier = nvrtc_info.as_ref().and_then(|p| p.barrier_step);
    let mut nvrtc_protected = Vec::new();
    if let Some(ref p) = nvrtc_info {
        nvrtc_protected.extend_from_slice(&p.preinitialized_grad_slots);
        for ext in &p.region.exts {
            if let Some(s) = ext.grad_slot {
                if !nvrtc_protected.contains(&s) {
                    nvrtc_protected.push(s);
                }
            }
        }
    }
    let mut elided = Vec::new();
    let n_steps = core.step_count();
    let limit = nvrtc_barrier
        .map(|b| b.min(n_steps.saturating_sub(1)))
        .unwrap_or_else(|| n_steps.saturating_sub(1));
    for i in 0..n_steps.saturating_sub(1) {
        if nvrtc_barrier == Some(i) {
            continue;
        }
        let can_chain_1 = nvrtc_barrier != Some(i + 1) && core.can_peephole_chain(i + 1);
        let can_chain_2 =
            can_chain_1 && nvrtc_barrier != Some(i + 2) && core.can_peephole_chain(i + 2);
        let next2_is_cast_f32 = can_chain_2
            && matches!(
                core.step_forward(i + 2),
                Some(TypedForward::Cast(cast))
                    if is_half_dtype(cast.spec().src()) && cast.spec().dst() == DType::F32
            );
        let next3_is_scalar_reduce = can_chain_2
            && matches!(
                core.step_forward(i + 3),
                Some(TypedForward::DirectF32(F32Forward::Reduce(red)))
                    if matches!(red.spec().operation(), crate::ReduceOp::Mean | crate::ReduceOp::Sum)
                        && red.spec().output_shape().len() == 1
                        && !red.spec().input_shape().is_empty()
            );
        let next_is_scalar_reduce = can_chain_1
            && matches!(
                core.step_forward(i + 2),
                Some(TypedForward::DirectF32(F32Forward::Reduce(red)))
                    if matches!(red.spec().operation(), crate::ReduceOp::Mean | crate::ReduceOp::Sum)
                        && red.spec().output_shape().len() == 1
                        && !red.spec().input_shape().is_empty()
            );
        let fused_mid = core.try_peephole_fuse(i, |_values, backend, s0, s1| {
            let cuda = &backend.gpu.0;
            // Pattern 0a/0b/0c: BF16/FP16 `[Sub ->] Square -> Cast(F32) -> Reduce(Mean|Sum, scalar)`.
            if s1.inputs[0] == Some(s0.output) && s1.inputs[1].is_none() && s1.inputs[2].is_none() {
                if let (
                    TypedForward::HalfBinary {
                        dtype: dtype0,
                        op: BinaryOp::Sub,
                        len: len0,
                        b_len: 0,
                        ..
                    },
                    TypedForward::HalfUnary {
                        dtype: dtype1,
                        op: UnaryOp::Square,
                        len: len1,
                        ..
                    },
                ) = (s0.forward, s1.forward)
                {
                    if *dtype0 == *dtype1
                        && *len0 == *len1
                        && next2_is_cast_f32
                        && next3_is_scalar_reduce
                    {
                        let mut edges = Vec::with_capacity(s0.edges.len());
                        for e in s0.edges {
                            match e.plan {
                                TypedBackward::HalfBinary {
                                    op: BinaryOp::Sub,
                                    operand,
                                    ..
                                } => edges.push(PeepholeEdge {
                                    plan: TypedBackward::HalfSquareF32PendingBwd {
                                        operand: *operand,
                                    },
                                    target: e.target,
                                    layout: Arc::clone(e.layout),
                                }),
                                _ => return Ok(None),
                            }
                        }
                        return Ok(Some(PeepholeRewrite {
                            inputs: s0.inputs,
                            elided_forward: TypedForward::NoOp,
                            fused_forward: TypedForward::HalfSubSquarePending {
                                dtype: *dtype0,
                                len: *len0,
                            },
                            edges,
                        }));
                    }
                }
                if let (
                    TypedForward::HalfSubSquarePending { dtype, len },
                    TypedForward::Cast(cast),
                ) = (s0.forward, s1.forward)
                {
                    if next_is_scalar_reduce
                        && cast.spec().src() == *dtype
                        && cast.spec().dst() == DType::F32
                    {
                        let mut edges = Vec::with_capacity(s0.edges.len());
                        for e in s0.edges {
                            match e.plan {
                                TypedBackward::HalfSquareF32PendingBwd { operand } => {
                                    edges.push(PeepholeEdge {
                                        plan: TypedBackward::HalfSquareF32PendingBwd {
                                            operand: *operand,
                                        },
                                        target: e.target,
                                        layout: Arc::clone(e.layout),
                                    })
                                }
                                _ => return Ok(None),
                            }
                        }
                        return Ok(Some(PeepholeRewrite {
                            inputs: s0.inputs,
                            elided_forward: TypedForward::NoOp,
                            fused_forward: TypedForward::HalfSquareF32Pending {
                                dtype: *dtype,
                                len: *len,
                                has_sub: true,
                            },
                            edges,
                        }));
                    }
                }
                if let (
                    TypedForward::HalfUnary {
                        dtype,
                        op: UnaryOp::Square,
                        len,
                        ..
                    },
                    TypedForward::Cast(cast),
                ) = (s0.forward, s1.forward)
                {
                    if next_is_scalar_reduce
                        && cast.spec().src() == *dtype
                        && cast.spec().dst() == DType::F32
                    {
                        let edges = match s0.edges {
                            [e] if matches!(
                                e.plan,
                                TypedBackward::HalfUnary {
                                    op: UnaryOp::Square,
                                    ..
                                }
                            ) =>
                            {
                                vec![PeepholeEdge {
                                    plan: TypedBackward::HalfSquareF32PendingBwd { operand: 0 },
                                    target: e.target,
                                    layout: Arc::clone(e.layout),
                                }]
                            }
                            [] => vec![],
                            _ => return Ok(None),
                        };
                        return Ok(Some(PeepholeRewrite {
                            inputs: s0.inputs,
                            elided_forward: TypedForward::NoOp,
                            fused_forward: TypedForward::HalfSquareF32Pending {
                                dtype: *dtype,
                                len: *len,
                                has_sub: false,
                            },
                            edges,
                        }));
                    }
                }
                if let (
                    TypedForward::HalfSquareF32Pending {
                        dtype,
                        len,
                        has_sub,
                    },
                    TypedForward::DirectF32(F32Forward::Reduce(red)),
                ) = (s0.forward, s1.forward)
                {
                    if matches!(
                        red.spec().operation(),
                        crate::ReduceOp::Mean | crate::ReduceOp::Sum
                    ) && red.spec().output_shape().len() == 1
                        && !red.spec().input_shape().is_empty()
                    {
                        let mean = red.spec().operation() == crate::ReduceOp::Mean;
                        let mut edges = Vec::with_capacity(s0.edges.len());
                        for e in s0.edges {
                            match e.plan {
                                TypedBackward::HalfSquareF32PendingBwd { operand } => {
                                    edges.push(PeepholeEdge {
                                        plan: TypedBackward::HalfSquareReduceBwd {
                                            cuda: cuda.clone(),
                                            dtype: *dtype,
                                            len: *len,
                                            mean,
                                            has_sub: *has_sub,
                                            operand: *operand,
                                        },
                                        target: e.target,
                                        layout: Arc::clone(e.layout),
                                    })
                                }
                                _ => return Ok(None),
                            }
                        }
                        return Ok(Some(PeepholeRewrite {
                            inputs: s0.inputs,
                            elided_forward: TypedForward::NoOp,
                            fused_forward: TypedForward::HalfSquareReduce {
                                cuda: cuda.clone(),
                                dtype: *dtype,
                                len: *len,
                                mean,
                                has_sub: *has_sub,
                            },
                            edges,
                        }));
                    }
                }
            }
            // Pattern 1: dense BF16/FP16 split SwiGLU: `sg = Silu(g); m = Mul(sg, u)` (or `Mul(u, sg)`).
            if let (
                TypedForward::HalfUnary {
                    dtype: dtype0,
                    op: UnaryOp::Silu,
                    len: len0,
                    ..
                },
                TypedForward::HalfBinary {
                    dtype: dtype1,
                    op: BinaryOp::Mul,
                    len: len1,
                    b_len: 0,
                    ..
                },
            ) = (s0.forward, s1.forward)
            {
                if *dtype0 == *dtype1 && *len0 == *len1 {
                    let dtype = *dtype0;
                    let g = match s0.inputs[0] {
                        Some(v) => v,
                        None => return Ok(None),
                    };
                    let (u, u_operand) = if s1.inputs[0] == Some(s0.output) {
                        match s1.inputs[1] {
                            Some(v) => (v, 1usize),
                            None => return Ok(None),
                        }
                    } else if s1.inputs[1] == Some(s0.output) {
                        match s1.inputs[0] {
                            Some(v) => (v, 0usize),
                            None => return Ok(None),
                        }
                    } else {
                        return Ok(None);
                    };
                    if s0.edges.len() > 1 {
                        return Ok(None);
                    }
                    let mut new_edges = Vec::with_capacity(2);
                    if let Some(eg) = s0.edges.first() {
                        new_edges.push(PeepholeEdge {
                            plan: TypedBackward::HalfSwiGluBwd {
                                cuda: cuda.clone(),
                                dtype,
                                operand: 0,
                                len: *len0,
                            },
                            target: eg.target,
                            layout: Arc::clone(eg.layout),
                        });
                    }
                    for e in s1.edges {
                        match e.plan {
                            TypedBackward::HalfBinary {
                                dtype: edge_dt,
                                op: BinaryOp::Mul,
                                operand,
                                ..
                            } if *edge_dt == dtype => {
                                if *operand == u_operand {
                                    new_edges.push(PeepholeEdge {
                                        plan: TypedBackward::HalfSwiGluBwd {
                                            cuda: cuda.clone(),
                                            dtype,
                                            operand: 1,
                                            len: *len0,
                                        },
                                        target: e.target,
                                        layout: Arc::clone(e.layout),
                                    });
                                }
                            }
                            _ => return Ok(None),
                        }
                    }
                    return Ok(Some(PeepholeRewrite {
                        inputs: [Some(g), Some(u), None, None],
                        elided_forward: TypedForward::NoOp,
                        fused_forward: TypedForward::HalfSwiGlu {
                            cuda: cuda.clone(),
                            dtype,
                            len: *len0,
                        },
                        edges: new_edges,
                    }));
                }
            }

            // Pattern 2: BF16/FP16 single-axis broadcast BiasAdd + SiLU: `h = Add(x, b); a = Silu(h)`.
            if let (
                TypedForward::HalfBinary {
                    dtype: dtype0,
                    op: BinaryOp::Add,
                    len: len0,
                    b_len,
                    b_inner_stride,
                    ..
                },
                TypedForward::HalfUnary {
                    dtype: dtype1,
                    op: UnaryOp::Silu,
                    len: len1,
                    ..
                },
            ) = (s0.forward, s1.forward)
            {
                if *dtype0 == *dtype1
                    && *b_len > 0
                    && *len0 == *len1
                    && s1.inputs[0] == Some(s0.output)
                    && s1.inputs[1].is_none()
                    && s1.inputs[2].is_none()
                {
                    let dtype = *dtype0;
                    let (Some(x), Some(b)) = (s0.inputs[0], s0.inputs[1]) else {
                        return Ok(None);
                    };
                    let denom = b_len.saturating_mul(*b_inner_stride);
                    if denom == 0 {
                        return Ok(None);
                    }
                    let outer = *len0 / denom;
                    let mut new_edges = Vec::with_capacity(s0.edges.len());
                    for e in s0.edges {
                        match e.plan {
                            TypedBackward::HalfBinary {
                                dtype: edge_dt,
                                op: BinaryOp::Add,
                                operand: 0,
                                ..
                            } if *edge_dt == dtype => new_edges.push(PeepholeEdge {
                                plan: TypedBackward::HalfBiasSiluBwd {
                                    cuda: cuda.clone(),
                                    dtype,
                                    operand: 0,
                                    len: *len0,
                                    outer,
                                    b_len: *b_len,
                                    inner_stride: *b_inner_stride,
                                },
                                target: e.target,
                                layout: Arc::clone(e.layout),
                            }),
                            TypedBackward::HalfAddBiasBwd { dtype: edge_dt, .. }
                                if *edge_dt == dtype =>
                            {
                                new_edges.push(PeepholeEdge {
                                    plan: TypedBackward::HalfBiasSiluBwd {
                                        cuda: cuda.clone(),
                                        dtype,
                                        operand: 1,
                                        len: *len0,
                                        outer,
                                        b_len: *b_len,
                                        inner_stride: *b_inner_stride,
                                    },
                                    target: e.target,
                                    layout: Arc::clone(e.layout),
                                })
                            }
                            _ => return Ok(None),
                        }
                    }
                    return Ok(Some(PeepholeRewrite {
                        inputs: [Some(x), Some(b), None, None],
                        elided_forward: TypedForward::NoOp,
                        fused_forward: TypedForward::HalfBiasSilu {
                            cuda: cuda.clone(),
                            dtype,
                            len: *len0,
                            b_len: *b_len,
                            b_inner_stride: *b_inner_stride,
                        },
                        edges: new_edges,
                    }));
                }
            }

            Ok(None)
        })?;
        if let Some(v_mid) = fused_mid {
            elided.push(v_mid);
        }
    }
    if n_steps > 0 {
        fuse_residual_rmsnorm(core, limit)?;
        fuse_ste_pass(core, limit, &mut elided)?;
        #[cfg(feature = "cudnn")]
        propagate_conv1d_nlc(core, limit)?;
        fuse_lt_gemm_f32_out(core, nvrtc_barrier, &nvrtc_protected)?;
    }
    if nvrtc_info.is_none() {
        // Detach CSE: elide duplicate dense HalfBinary writes into the same pooled buffer.
        core.elide_duplicate_forward_steps(
            |fwd, roots| match fwd {
                TypedForward::HalfBinary {
                    dtype,
                    op,
                    b_len: 0,
                    ..
                } => Some((*dtype, *op, roots)),
                _ => None,
            },
            || TypedForward::NoOp,
        );
    }
    // Static identity gradient slot aliasing (non-leaf & single-writer leaf targets, strictly
    // before any NVRTC barrier so fused-tail/barrier slots remain intact).
    core.alias_static_identity_gradients(nvrtc_barrier, &nvrtc_protected, |plan| match plan {
        TypedBackward::HalfBinary {
            op: BinaryOp::Add,
            b_len: 0,
            ..
        }
        | TypedBackward::HalfBinary {
            op: BinaryOp::Sub,
            operand: 0,
            b_len: 0,
            ..
        } => true,
        TypedBackward::Cast(p) => p.spec().src() == p.spec().dst() && p.workspace_bytes() == 0,
        TypedBackward::ComplexBinary {
            op: ComplexBinaryOp::Add,
            dense: true,
            ..
        } => true,
        TypedBackward::ComplexBinary {
            plan: p,
            op: ComplexBinaryOp::Sub,
            dense: true,
        } => p.operand() == 0,
        TypedBackward::DirectF32(F32Backward::Binary(p)) => {
            (p.operation() == BinaryOp::Add
                || (p.operation() == BinaryOp::Sub && p.operand() == BinaryOperand::Left))
                && p.upstream_layout().is_contiguous()
                && p.destination_layout().is_contiguous()
                && p.upstream_layout().shape() == p.destination_layout().shape()
        }
        _ => false,
    })?;
    core.alias_static_inplace_gradients(
        nvrtc_barrier,
        &nvrtc_protected,
        |plan| matches!(plan, TypedBackward::HalfUnary { .. }),
        |p0, p1| {
            matches!(
                (p0, p1),
                (
                    TypedBackward::HalfSwiGluBwd {
                        dtype: dt0,
                        operand: op0,
                        len: l0,
                        ..
                    },
                    TypedBackward::HalfSwiGluBwd {
                        dtype: dt1,
                        operand: op1,
                        len: l1,
                        ..
                    }
                ) if *dt0 == *dt1 && *op0 != *op1 && *l0 == *l1
            )
        },
    )?;
    optimize_half_sdpa_direct(core);
    Ok(elided)
}

impl TypedTape {
    pub fn new(
        cuda: &Cuda,
        program: &Program,
        bindings: &[Binding<DeviceTypedTensor>],
    ) -> Result<Self> {
        Self::with_options(cuda, program, bindings, PrepareOptions::default())
    }

    pub fn with_options(
        cuda: &Cuda,
        program: &Program,
        bindings: &[Binding<DeviceTypedTensor>],
        options: PrepareOptions<'_>,
    ) -> Result<Self> {
        let mut core = Core::prepare(TypedGpu::new(Gpu(cuda.clone())), program, bindings, options)?;
        let elided_outputs = fuse_mid_graph_patterns(&mut core)?;
        core.refresh_plan_memory()?;
        Ok(Self {
            core,
            elided_outputs,
            capture_warmed: false,
            captured: None,
            adamw_capture_warmed: false,
            captured_adamw: None,
            scaled_seed: None,
            scaled_adamw_capture_warmed: false,
            captured_scaled_adamw: None,
            fused: None,
            fused_checked: false,
        })
    }

    crate::autograd::tape_methods!(DeviceTypedTensor);

    /// Discard any cached CUDA Graph executable after waiting for pending stream work.
    pub fn invalidate_capture(&mut self) {
        self.captured = None;
        self.captured_adamw = None;
        self.captured_scaled_adamw = None;
    }

    /// Reports whether a captured CUDA Graph executable is currently active.
    pub fn has_captured_graph(&self) -> bool {
        self.captured.is_some()
            || self.captured_adamw.is_some()
            || self.captured_scaled_adamw.is_some()
    }

    /// Reports whether an NVRTC fused whole-step/tail kernel plan is currently active.
    pub fn has_fused_plan(&self) -> bool {
        self.fused.is_some()
    }

    fn ensure_fused_plan(&mut self, leaves: &[Value]) -> Result<()> {
        let selected_matches = {
            let sel = self.core.select_updated_slots(leaves)?;
            self.fused
                .as_ref()
                .is_some_and(|f| f.plan.updated_slots.as_slice() == sel)
        };
        if selected_matches || (self.fused_checked && self.fused.is_none()) {
            return Ok(());
        }
        let sel = self.core.select_updated_slots(leaves)?.to_vec();
        self.fused = None;
        self.fused_checked = true;
        let Some(plan) = self.core.analyze_mixed_fusion(&sel) else {
            return Ok(());
        };
        if plan
            .region
            .exts
            .iter()
            .any(|ext| self.elided_outputs.contains(&ext.owner_root))
        {
            return Ok(());
        }
        let mut updated_in_region = vec![false; sel.len()];
        for ext in &plan.region.exts {
            if ext.update_sgd {
                if let Some(slot) = ext.grad_slot {
                    updated_in_region[slot] = true;
                }
            }
        }
        self.fused =
            CudaFusedPlan::try_compile(&self.core.backend().gpu.0, plan, updated_in_region)?;
        Ok(())
    }

    fn run_fused_region(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        rate: f32,
        sgd_leaves: Option<&[Value]>,
    ) -> Result<bool> {
        let Some(barrier_step) = self.fused.as_ref().map(|f| f.plan.barrier_step) else {
            return Ok(false);
        };
        if let Some(last_step) = barrier_step {
            self.core.forward_up_to(last_step)?;
        } else if sgd_leaves.is_none() {
            self.core.record_leaf_versions()?;
        }
        let fused = self.fused.as_ref().unwrap();
        let region = &fused.plan.region;
        self.core.preflight_region(region)?;
        let seed = &seeds[region.seed_root_pos];
        if seed.tensor.dtype() != region.seed_dtype {
            return Err(invalid("fused mixed-precision seed dtype mismatch"));
        }
        let mut ext_ptrs = [std::ptr::null_mut::<c_void>(); 16];
        for (i, ext) in region.exts.iter().enumerate() {
            if ext.update_sgd {
                let mut w = self.core.value_owner(ext.owner_root).write()?;
                if w.dtype() != ext.dtype {
                    return Err(invalid(
                        "fused mixed-precision external input dtype mismatch",
                    ));
                }
                ext_ptrs[i] = w.raw_write();
            } else {
                let r = self.core.value_owner(ext.owner_root).read()?;
                if r.dtype() != ext.dtype {
                    return Err(invalid(
                        "fused mixed-precision external input dtype mismatch",
                    ));
                }
                ext_ptrs[i] = r.raw_read().cast_mut();
            }
        }
        let mut grad_ptrs = [std::ptr::null_mut::<c_void>(); 16];
        let mut n_grads = 0usize;
        for ext in &region.exts {
            if let Some(slot) = ext.grad_slot {
                let grad = self.core.gradient_mut(slot);
                if grad.dtype() != ext.dtype {
                    return Err(invalid("fused mixed-precision gradient dtype mismatch"));
                }
                grad_ptrs[n_grads] = grad.raw_write();
                n_grads += 1;
            }
        }
        let seed_ptr = seed.tensor.raw_read().cast_mut();
        // SAFETY: all input/gradient/parameter/seed/scratch pointers are validated for this
        // live CUDA session and match the compiled mixed-precision NVRTC signature.
        unsafe {
            fused.launch(
                &ext_ptrs[..region.exts.len()],
                &grad_ptrs[..n_grads],
                seed_ptr,
                rate,
            )?;
        }
        if let Some(last_step) = barrier_step {
            let fused = self.fused.as_ref().unwrap();
            self.core
                .backward_from(last_step, &fused.plan.preinitialized_grad_slots)?;
            if let Some(leaves) = sgd_leaves {
                self.core.select_updated_slots(leaves)?;
                self.core
                    .sgd_selected_except(rate, &fused.updated_in_region)?;
            } else {
                self.core.mark_gradients_ready();
            }
        } else if sgd_leaves.is_some() {
            self.core.mark_captured_step_done(true);
        } else {
            self.core.mark_gradients_ready();
        }
        Ok(true)
    }

    fn execute_step_body(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        leaves: &[Value],
        rate: f32,
    ) -> Result<()> {
        if self.run_fused_region(seeds, rate, Some(leaves))? {
            return Ok(());
        }
        self.core.forward()?;
        self.core.backward(seeds, GradientMode::Overwrite)?;
        self.core.sgd(leaves, rate)
    }

    /// Execute forward + Overwrite backward + SGD (with NVRTC fusion when eligible) without capture.
    pub fn step(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        leaves: &[Value],
        rate: f32,
    ) -> Result<()> {
        if !rate.is_finite() || rate < 0.0 {
            return Err(invalid("SGD rate must be finite and nonnegative"));
        }
        self.core.validate_seeds_for_capture(seeds)?;
        self.ensure_fused_plan(leaves)?;
        self.execute_step_body(seeds, leaves, rate)
    }

    /// Scalar-root shorthand for `step`.
    pub fn step_scalar(&mut self, leaves: &[Value], rate: f32) -> Result<()> {
        let (value, one, layout) = self.core.scalar_seed_info()?;
        self.step(&[Seed::new(value, &*one, &layout)], leaves, rate)
    }

    /// Execute forward + Overwrite backward + SGD with automatic CUDA Graph capture/replay.
    /// First call warms uncaptured; second captures the stream into a CUDA Graph and launches;
    /// subsequent matching calls replay with a single launch and full pointer/dtype/lease checks.
    pub fn step_captured(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        leaves: &[Value],
        rate: f32,
    ) -> Result<()> {
        if !rate.is_finite() || rate < 0.0 {
            return Err(invalid("SGD rate must be finite and nonnegative"));
        }
        if let Some(cap) = self.captured.as_ref() {
            let mut reusable = cap.rate_bits == rate.to_bits()
                && cap.seeds.len() == seeds.len()
                && self
                    .core
                    .matches_updated_leaves(leaves, &cap.updated_roots)?;
            if reusable {
                for (seed, (sv, sp, sdt, sl)) in seeds.iter().zip(&cap.seeds) {
                    if seed.value != *sv || seed.layout != sl || seed.tensor.dtype() != *sdt {
                        reusable = false;
                        break;
                    }
                    self.core.backend().gpu.0.owns_typed(seed.tensor)?;
                    sl.validate_storage(seed.tensor.shape().len())?;
                    if seed.tensor.raw_read() != *sp {
                        reusable = false;
                        break;
                    }
                }
            }
            if reusable {
                for &(root, id, ptr, dt, updated) in &cap.leaves {
                    let owner = self.core.leaf_owner(root);
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    {
                        let read = owner.read()?;
                        self.core.backend().gpu.0.owns_typed(&read)?;
                        if read.shape() != expected_shape {
                            return Err(invalid("bound training storage shape changed"));
                        }
                        if read.dtype() != dt {
                            return Err(invalid("bound training storage dtype changed"));
                        }
                        if read.version().storage_id() != id || read.raw_read() != ptr {
                            reusable = false;
                            break;
                        }
                    }
                    if updated {
                        owner.check_writable()?;
                    }
                }
            }
            if reusable {
                let mut changed = false;
                for &(root, _id, ptr, dt, updated) in &cap.leaves {
                    if !updated {
                        continue;
                    }
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    let write = self.core.leaf_owner(root).write()?;
                    if write.shape() != expected_shape
                        || write.dtype() != dt
                        || write.raw_read() != ptr
                    {
                        changed = true;
                        break;
                    }
                }
                if changed {
                    self.captured = None;
                    self.core.mark_captured_step_done(false);
                    return Err(invalid(
                        "training leaf storage changed concurrently during captured replay",
                    ));
                }
                let ctx = self.core.backend().gpu.0.session.ptr();
                let exec = cap.exec.as_ptr();
                // SAFETY: all bound leaf/seed pointers, shapes, dtypes, sessions, and exclusive
                // parameter write leases were verified; internal tape storage is owned by self.
                let status = check(unsafe { fa_cuda_graph_launch(ctx, exec) });
                self.core.mark_captured_step_done(status.is_ok());
                return status;
            }
            self.captured = None;
        }
        self.core.validate_seeds_for_capture(seeds)?;
        self.ensure_fused_plan(leaves)?;
        if !self.capture_warmed {
            self.execute_step_body(seeds, leaves, rate)?;
            self.capture_warmed = true;
            return Ok(());
        }
        let leaf_flags = self.core.capture_leaf_roots(leaves)?;
        let mut leaf_records = Vec::with_capacity(leaf_flags.len());
        let mut updated_roots = Vec::new();
        for (root, updated) in leaf_flags {
            let read = self.core.leaf_owner(root).read()?;
            self.core.backend().gpu.0.owns_typed(&read)?;
            leaf_records.push((
                root,
                read.version().storage_id(),
                read.raw_read(),
                read.dtype(),
                updated,
            ));
            if updated {
                updated_roots.push(root);
            }
        }
        let seed_records = seeds
            .iter()
            .map(|s| {
                (
                    s.value,
                    s.tensor.raw_read(),
                    s.tensor.dtype(),
                    s.layout.clone(),
                )
            })
            .collect();
        self.core.synchronize()?;
        let ctx = self.core.backend().gpu.0.session.ptr();
        // SAFETY: lazily initializes aux streams and event pool before capture on idle session.
        check(unsafe { fa_cuda_graph_fork_init(ctx) })?;
        // SAFETY: live session on idle stream; TypedCaptureGuard aborts capture on error/unwind.
        check(unsafe { fa_cuda_capture_begin(ctx) })?;
        let fork_flag = Rc::clone(&self.core.backend().graph_fork_active);
        fork_flag.set(true);
        let mut guard = TypedCaptureGuard {
            ctx,
            fork_flag,
            active: true,
        };
        let record_res = self.execute_step_body(seeds, leaves, rate);
        if record_res.is_err() {
            drop(guard);
            self.core.mark_captured_step_done(false);
            return record_res;
        }
        guard.active = false;
        drop(guard);
        let mut raw_exec = std::ptr::null_mut();
        // SAFETY: matching end-capture on the same stream; native instantiates and owns exec.
        let end_res = check(unsafe { fa_cuda_capture_end(ctx, &mut raw_exec) });
        if end_res.is_err() {
            self.core.mark_captured_step_done(false);
            return end_res;
        }
        let exec = nonnull(raw_exec)?;
        // SAFETY: freshly instantiated CUDA Graph executable on the same live stream.
        let launch_res = check(unsafe { fa_cuda_graph_launch(ctx, exec.as_ptr()) });
        self.captured = Some(CapturedTypedGraph {
            cuda: self.core.backend().gpu.0.clone(),
            exec,
            leaves: leaf_records,
            updated_roots,
            seeds: seed_records,
            rate_bits: rate.to_bits(),
        });
        if launch_res.is_err() {
            self.core.mark_captured_step_done(false);
        }
        launch_res
    }

    /// Scalar-root shorthand for `step_captured`.
    pub fn step_scalar_captured(&mut self, leaves: &[Value], rate: f32) -> Result<()> {
        let (value, one, layout) = self.core.scalar_seed_info()?;
        self.step_captured(&[Seed::new(value, &*one, &layout)], leaves, rate)
    }

    fn execute_forward_backward(&mut self, seeds: &[Seed<'_, DeviceTypedTensor>]) -> Result<()> {
        self.ensure_fused_plan(&[])?;
        if self.run_fused_region(seeds, 0.0, None)? {
            return Ok(());
        }
        self.core.forward()?;
        self.core.backward(seeds, GradientMode::Overwrite)
    }

    fn ensure_adamw_prepared(&self, optimizer: &mut cuda::AdamW) -> Result<()> {
        let leaves = optimizer.leaves().to_vec();
        let mut guards = Vec::with_capacity(leaves.len());
        let mut grad_slots = Vec::with_capacity(leaves.len());
        for &leaf in &leaves {
            let slot = self.core.leaf_gradient(leaf)?.ok_or_else(|| {
                invalid("AdamW leaf is unused or not a gradient leaf of this tape")
            })?;
            let root = self.core.program().0.values[leaf.index].root;
            guards.push(self.core.leaf_owner(root).read()?);
            grad_slots.push(slot);
        }
        let param_refs: Vec<&DeviceTypedTensor> = guards.iter().map(|g| &**g).collect();
        if !optimizer.masters_initialized() {
            optimizer.ensure_masters_initialized_typed(&param_refs)?;
        }
        let grad_refs: Vec<&DeviceTypedTensor> = grad_slots
            .iter()
            .map(|&slot| self.core.gradient_ref(slot))
            .collect();
        optimizer.ensure_descs_prepared_typed(&param_refs, &grad_refs)
    }

    fn apply_adamw_inner(&mut self, optimizer: &mut cuda::AdamW, bump_host: bool) -> Result<()> {
        if !optimizer.same_session(&self.core.backend().gpu.0) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        let leaves = optimizer.leaves().to_vec();
        self.core.apply_optimizer_update(&leaves, |params, grads| {
            optimizer.enqueue_apply_typed_slices(params, grads, bump_host)
        })
    }

    /// Apply one `cuda::AdamW` step using currently valid gradients on this mixed-precision tape.
    /// Supports multi-microbatch gradient accumulation (`forward + backward(Accumulate)`).
    pub fn apply_adamw(&mut self, optimizer: &mut cuda::AdamW) -> Result<()> {
        self.apply_adamw_inner(optimizer, true)
    }

    /// Execute forward + Overwrite backward + mixed-precision `cuda::AdamW`.
    pub fn step_adamw(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        optimizer: &mut cuda::AdamW,
    ) -> Result<()> {
        if !optimizer.same_session(&self.core.backend().gpu.0) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        self.core.validate_seeds_for_capture(seeds)?;
        self.execute_forward_backward(seeds)?;
        self.apply_adamw_inner(optimizer, true)
    }

    /// Scalar-root shorthand for `step_adamw`.
    pub fn step_scalar_adamw(&mut self, optimizer: &mut cuda::AdamW) -> Result<()> {
        let (value, one, layout) = self.core.scalar_seed_info()?;
        self.step_adamw(&[Seed::new(value, &*one, &layout)], optimizer)
    }

    /// Execute forward + backward + deterministic global L2 grad clipping + mixed-precision
    /// `cuda::AdamW` + on-device `d_step++` captured into ONE single CUDA Graph. Dynamic
    /// `optimizer.set_lr(...)` schedules replay the existing graph with zero re-captures and zero
    /// device-to-host syncs.
    pub fn step_adamw_captured(
        &mut self,
        seeds: &[Seed<'_, DeviceTypedTensor>],
        optimizer: &mut cuda::AdamW,
    ) -> Result<()> {
        if !optimizer.same_session(&self.core.backend().gpu.0) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        if let Some(cap) = self.captured_adamw.as_ref() {
            let mut reusable = cap.ctrl_ptr == optimizer.ctrl_ptr()
                && cap.non_lr_fp == optimizer.config().non_lr_fingerprint()
                && optimizer.masters_initialized()
                && cap.updated_leaves.as_slice() == optimizer.leaves()
                && optimizer.matches_moment_ptrs(&cap.moment_ptrs)
                && optimizer.matches_master_ptrs(&cap.master_ptrs)
                && cap.seeds.len() == seeds.len();
            if reusable {
                for (seed, (sv, sp, dt, sl)) in seeds.iter().zip(&cap.seeds) {
                    if seed.value != *sv || seed.tensor.dtype() != *dt || seed.layout != sl {
                        reusable = false;
                        break;
                    }
                    self.core.backend().gpu.0.owns_typed(seed.tensor)?;
                    sl.validate_storage(seed.tensor.shape().len())?;
                    if seed.tensor.raw_read() != *sp {
                        reusable = false;
                        break;
                    }
                }
            }
            if reusable {
                for &(root, id, ptr, dt, updated) in &cap.leaves {
                    let owner = self.core.leaf_owner(root);
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    {
                        let read = owner.read()?;
                        self.core.backend().gpu.0.owns_typed(&read)?;
                        if read.shape() != expected_shape {
                            return Err(invalid("bound training storage shape changed"));
                        }
                        if read.version().storage_id() != id
                            || read.raw_read() != ptr
                            || read.dtype() != dt
                        {
                            reusable = false;
                            break;
                        }
                    }
                    if updated {
                        owner.check_writable()?;
                    }
                }
            }
            if reusable {
                let mut changed = false;
                for &(root, _id, ptr, dt, updated) in &cap.leaves {
                    if !updated {
                        continue;
                    }
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    let write = self.core.leaf_owner(root).write()?;
                    if write.shape() != expected_shape
                        || write.dtype() != dt
                        || write.raw_read() != ptr
                    {
                        changed = true;
                        break;
                    }
                }
                if changed {
                    self.captured_adamw = None;
                    self.core.mark_captured_step_done(false);
                    return Err(invalid(
                        "training leaf storage changed concurrently during captured AdamW replay",
                    ));
                }
                let ctx = self.core.backend().gpu.0.session.ptr();
                let exec = cap.exec.as_ptr();
                // SAFETY: all leaf/seed/moment/master/control pointers, shapes, dtypes, sessions,
                // and exclusive parameter write leases were verified above.
                let status = check(unsafe { fa_cuda_graph_launch(ctx, exec) });
                if status.is_ok() {
                    optimizer.bump_host_step()?;
                }
                self.core.mark_captured_step_done(status.is_ok());
                return status;
            }
            self.captured_adamw = None;
        }

        self.core.validate_seeds_for_capture(seeds)?;
        if !self.adamw_capture_warmed {
            self.execute_forward_backward(seeds)?;
            self.apply_adamw_inner(optimizer, true)?;
            self.adamw_capture_warmed = true;
            return Ok(());
        }

        // Pre-compile any NVRTC fusion plan, materialize FP32 master weights, and upload
        // multi-tensor AdamW descriptors outside CUDA Graph capture so replays perform 0 H2D copies.
        self.ensure_fused_plan(&[])?;
        self.ensure_adamw_prepared(optimizer)?;

        let updated_leaves = optimizer.leaves().to_vec();
        let leaf_flags = self.core.capture_leaf_roots(&updated_leaves)?;
        let mut leaf_records = Vec::with_capacity(leaf_flags.len());
        for (root, updated) in leaf_flags {
            let read = self.core.leaf_owner(root).read()?;
            self.core.backend().gpu.0.owns_typed(&read)?;
            leaf_records.push((
                root,
                read.version().storage_id(),
                read.raw_read(),
                read.dtype(),
                updated,
            ));
        }
        let seed_records = seeds
            .iter()
            .map(|s| {
                (
                    s.value,
                    s.tensor.raw_read(),
                    s.tensor.dtype(),
                    s.layout.clone(),
                )
            })
            .collect();
        let ctrl_ptr = optimizer.ctrl_ptr();
        let moment_ptrs = optimizer.moment_ptrs();
        let master_ptrs = optimizer.master_ptrs();
        let non_lr_fp = optimizer.config().non_lr_fingerprint();

        self.core.synchronize()?;
        let ctx = self.core.backend().gpu.0.session.ptr();
        // SAFETY: lazily initializes aux streams and event pool before capture on idle session.
        check(unsafe { fa_cuda_graph_fork_init(ctx) })?;
        // SAFETY: live session on idle stream; TypedCaptureGuard aborts capture on error/unwind.
        check(unsafe { fa_cuda_capture_begin(ctx) })?;
        let fork_flag = Rc::clone(&self.core.backend().graph_fork_active);
        fork_flag.set(true);
        let mut guard = TypedCaptureGuard {
            ctx,
            fork_flag,
            active: true,
        };
        let record_res = self
            .execute_forward_backward(seeds)
            .and_then(|()| self.apply_adamw_inner(optimizer, false));
        if record_res.is_err() {
            drop(guard);
            self.core.mark_captured_step_done(false);
            return record_res;
        }
        guard.active = false;
        drop(guard);
        let mut raw_exec = std::ptr::null_mut();
        // SAFETY: matching end-capture on the same stream; native instantiates and owns exec.
        let end_res = check(unsafe { fa_cuda_capture_end(ctx, &mut raw_exec) });
        if end_res.is_err() {
            self.core.mark_captured_step_done(false);
            return end_res;
        }
        let exec = nonnull(raw_exec)?;
        // SAFETY: freshly instantiated CUDA Graph executable on the same live stream.
        let launch_res = check(unsafe { fa_cuda_graph_launch(ctx, exec.as_ptr()) });
        self.captured_adamw = Some(CapturedTypedAdamWGraph {
            cuda: self.core.backend().gpu.0.clone(),
            exec,
            leaves: leaf_records,
            updated_leaves,
            seeds: seed_records,
            ctrl_ptr,
            moment_ptrs,
            master_ptrs,
            non_lr_fp,
        });
        if launch_res.is_ok() {
            optimizer.bump_host_step()?;
        } else {
            self.core.mark_captured_step_done(false);
        }
        launch_res
    }

    /// Scalar-root shorthand for `step_adamw_captured`.
    pub fn step_scalar_adamw_captured(&mut self, optimizer: &mut cuda::AdamW) -> Result<()> {
        let (value, one, layout) = self.core.scalar_seed_info()?;
        self.step_adamw_captured(&[Seed::new(value, &*one, &layout)], optimizer)
    }

    fn validate_scaled_scalar_root(&self) -> Result<(Value, Arc<Layout>)> {
        let (value, _one, layout) = self.core.scalar_seed_info()?;
        if self.core.program().dtype(value)? != DType::F32 {
            return Err(invalid(
                "step_scalar_adamw_scaled requires an F32 scalar loss root (init_scale=65536 overflows FP16)",
            ));
        }
        Ok((value, layout))
    }

    fn ensure_scaled_seed(&mut self) -> Result<()> {
        if self.scaled_seed.is_none() {
            let empty_dims: [usize; 0] = [];
            self.scaled_seed = Some(
                self.core
                    .backend()
                    .gpu
                    .0
                    .zeros_typed(DType::F32, empty_dims)?,
            );
        }
        Ok(())
    }

    fn execute_scaled_forward_backward_with_seed(
        &mut self,
        value: Value,
        layout: &Layout,
        scaler: &cuda::GradScaler,
        seed: &mut DeviceTypedTensor,
    ) -> Result<()> {
        let seed_ptr = seed.as_f32_mut()?.write();
        scaler.prepare_step_seed(seed_ptr)?;
        let seeds = [Seed::new(value, &*seed, layout)];
        self.core.validate_seeds_for_capture(&seeds)?;
        self.execute_forward_backward(&seeds)
    }

    fn execute_scaled_forward_backward(
        &mut self,
        value: Value,
        layout: &Layout,
        scaler: &cuda::GradScaler,
    ) -> Result<()> {
        self.ensure_scaled_seed()?;
        let mut seed = self.scaled_seed.take().unwrap();
        let res = self.execute_scaled_forward_backward_with_seed(value, layout, scaler, &mut seed);
        self.scaled_seed = Some(seed);
        res
    }

    fn apply_adamw_scaled_inner(
        &mut self,
        optimizer: &mut cuda::AdamW,
        scaler: &mut cuda::GradScaler,
    ) -> Result<()> {
        let cuda = &self.core.backend().gpu.0;
        if !optimizer.same_session(cuda) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        if !scaler.same_session(cuda) {
            return Err(invalid(
                "CUDA GradScaler belongs to a different CUDA session",
            ));
        }
        let (found_inf, inv_scale) = scaler.ptrs()?;
        let leaves = optimizer.leaves().to_vec();
        self.core.apply_optimizer_update(&leaves, |params, grads| {
            optimizer
                .enqueue_apply_typed_slices_scaled(params, grads, found_inf, inv_scale, false)?;
            scaler.update()
        })
    }

    /// Apply one scaled mixed-precision `cuda::AdamW` step + device-side `scaler.update()` using
    /// currently valid gradients on this tape (zero host syncs). Call `optimizer.sync_step_count()`
    /// to read the exact committed step count after potential overflow skips.
    pub fn apply_adamw_scaled(
        &mut self,
        optimizer: &mut cuda::AdamW,
        scaler: &mut cuda::GradScaler,
    ) -> Result<()> {
        self.apply_adamw_scaled_inner(optimizer, scaler)
    }

    /// Execute `scaler.prepare_step_seed` + forward + scaled backward + mixed-precision
    /// `cuda::AdamW` + `scaler.update()` with zero host syncs. Requires an `F32` scalar loss root
    /// so initial loss scale values (e.g. `65536.0`) never overflow FP16.
    pub fn step_scalar_adamw_scaled(
        &mut self,
        optimizer: &mut cuda::AdamW,
        scaler: &mut cuda::GradScaler,
    ) -> Result<()> {
        let cuda = &self.core.backend().gpu.0;
        if !optimizer.same_session(cuda) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        if !scaler.same_session(cuda) {
            return Err(invalid(
                "CUDA GradScaler belongs to a different CUDA session",
            ));
        }
        let (value, layout) = self.validate_scaled_scalar_root()?;
        self.execute_scaled_forward_backward(value, &layout, scaler)?;
        self.apply_adamw_scaled_inner(optimizer, scaler)
    }

    /// Execute `prepare_step_seed` + forward + scaled backward + inf/NaN check + deterministic
    /// global L2 grad clipping + mixed-precision `cuda::AdamW` + device-side `scaler.update()`
    /// captured into ONE single CUDA Graph with ZERO host syncs per step. Dynamic
    /// `optimizer.set_lr(...)` and dynamic loss-scale backoff/growth replay the existing graph
    /// with zero re-captures. Call `optimizer.sync_step_count()` to synchronize the exact
    /// committed step count.
    pub fn step_scalar_adamw_scaled_captured(
        &mut self,
        optimizer: &mut cuda::AdamW,
        scaler: &mut cuda::GradScaler,
    ) -> Result<()> {
        let cuda = &self.core.backend().gpu.0;
        if !optimizer.same_session(cuda) {
            return Err(invalid("CUDA AdamW belongs to a different CUDA session"));
        }
        if !scaler.same_session(cuda) {
            return Err(invalid(
                "CUDA GradScaler belongs to a different CUDA session",
            ));
        }
        let (value, layout) = self.validate_scaled_scalar_root()?;

        if let Some(cap) = self.captured_scaled_adamw.as_ref() {
            let mut reusable = cap.scaler_ptr == scaler.as_ptr()
                && cap.ctrl_ptr == optimizer.ctrl_ptr()
                && cap.non_lr_fp == optimizer.config().non_lr_fingerprint()
                && optimizer.masters_initialized()
                && cap.updated_leaves.as_slice() == optimizer.leaves()
                && optimizer.matches_moment_ptrs(&cap.moment_ptrs)
                && optimizer.matches_master_ptrs(&cap.master_ptrs)
                && cap.root_value == value
                && cap.root_layout == *layout
                && self.scaled_seed.as_ref().is_some_and(|s| {
                    s.dtype() == DType::F32 && s.raw_read() == cap.scaled_seed_ptr
                });
            if reusable {
                for &(root, id, ptr, dt, updated) in &cap.leaves {
                    let owner = self.core.leaf_owner(root);
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    {
                        let read = owner.read()?;
                        self.core.backend().gpu.0.owns_typed(&read)?;
                        if read.shape() != expected_shape {
                            return Err(invalid("bound training storage shape changed"));
                        }
                        if read.version().storage_id() != id
                            || read.raw_read() != ptr
                            || read.dtype() != dt
                        {
                            reusable = false;
                            break;
                        }
                    }
                    if updated {
                        owner.check_writable()?;
                    }
                }
            }
            if reusable {
                let mut changed = false;
                for &(root, _id, ptr, dt, updated) in &cap.leaves {
                    if !updated {
                        continue;
                    }
                    let expected_shape = self.core.program().0.values[root].layout.shape();
                    let write = self.core.leaf_owner(root).write()?;
                    if write.shape() != expected_shape
                        || write.dtype() != dt
                        || write.raw_read() != ptr
                    {
                        changed = true;
                        break;
                    }
                }
                if changed {
                    self.captured_scaled_adamw = None;
                    self.core.mark_captured_step_done(false);
                    return Err(invalid(
                        "training leaf storage changed concurrently during captured scaled AdamW replay",
                    ));
                }
                let ctx = self.core.backend().gpu.0.session.ptr();
                let exec = cap.exec.as_ptr();
                // SAFETY: all leaf/seed/scaler/moment/master/control pointers, shapes, dtypes,
                // sessions, and exclusive parameter write leases were verified above.
                let status = check(unsafe { fa_cuda_graph_launch(ctx, exec) });
                self.core.mark_captured_step_done(status.is_ok());
                return status;
            }
            self.captured_scaled_adamw = None;
        }

        if !self.scaled_adamw_capture_warmed {
            self.step_scalar_adamw_scaled(optimizer, scaler)?;
            self.scaled_adamw_capture_warmed = true;
            return Ok(());
        }

        // Pre-allocate persistent scaled seed, compile any NVRTC fusion plan, materialize FP32
        // master weights, and upload multi-tensor AdamW descriptors outside CUDA Graph capture
        // so replays perform 0 allocations and 0 H2D copies.
        self.ensure_scaled_seed()?;
        self.ensure_fused_plan(&[])?;
        self.ensure_adamw_prepared(optimizer)?;

        let updated_leaves = optimizer.leaves().to_vec();
        let leaf_flags = self.core.capture_leaf_roots(&updated_leaves)?;
        let mut leaf_records = Vec::with_capacity(leaf_flags.len());
        for (root, updated) in leaf_flags {
            let read = self.core.leaf_owner(root).read()?;
            self.core.backend().gpu.0.owns_typed(&read)?;
            leaf_records.push((
                root,
                read.version().storage_id(),
                read.raw_read(),
                read.dtype(),
                updated,
            ));
        }
        let scaled_seed_ptr = self.scaled_seed.as_ref().unwrap().raw_read();
        let scaler_ptr = scaler.as_ptr();
        let ctrl_ptr = optimizer.ctrl_ptr();
        let moment_ptrs = optimizer.moment_ptrs();
        let master_ptrs = optimizer.master_ptrs();
        let non_lr_fp = optimizer.config().non_lr_fingerprint();

        self.core.synchronize()?;
        let ctx = self.core.backend().gpu.0.session.ptr();
        // SAFETY: lazily initializes aux streams and event pool before capture on idle session.
        check(unsafe { fa_cuda_graph_fork_init(ctx) })?;
        // SAFETY: live session on idle stream; TypedCaptureGuard aborts capture on error/unwind.
        check(unsafe { fa_cuda_capture_begin(ctx) })?;
        let fork_flag = Rc::clone(&self.core.backend().graph_fork_active);
        fork_flag.set(true);
        let mut guard = TypedCaptureGuard {
            ctx,
            fork_flag,
            active: true,
        };
        let record_res = self
            .execute_scaled_forward_backward(value, &layout, scaler)
            .and_then(|()| self.apply_adamw_scaled_inner(optimizer, scaler));
        if record_res.is_err() {
            drop(guard);
            self.core.mark_captured_step_done(false);
            return record_res;
        }
        guard.active = false;
        drop(guard);
        let mut raw_exec = std::ptr::null_mut();
        // SAFETY: matching end-capture on the same stream; native instantiates and owns exec.
        let end_res = check(unsafe { fa_cuda_capture_end(ctx, &mut raw_exec) });
        if end_res.is_err() {
            self.core.mark_captured_step_done(false);
            return end_res;
        }
        let exec = nonnull(raw_exec)?;
        // SAFETY: freshly instantiated CUDA Graph executable on the same live stream.
        let launch_res = check(unsafe { fa_cuda_graph_launch(ctx, exec.as_ptr()) });
        self.captured_scaled_adamw = Some(CapturedTypedScaledAdamWGraph {
            cuda: self.core.backend().gpu.0.clone(),
            exec,
            leaves: leaf_records,
            updated_leaves,
            root_value: value,
            root_layout: (*layout).clone(),
            scaled_seed_ptr,
            scaler_ptr,
            ctrl_ptr,
            moment_ptrs,
            master_ptrs,
            non_lr_fp,
        });
        self.core.mark_captured_step_done(launch_res.is_ok());
        launch_res
    }
}
