//! Prepared CUDA masked, block-sparse, and sequence-packed FlashAttention-2 (`F32`/`Bf16`/`F16`).

use super::{
    Cuda, DeviceStepControlBlock, DeviceTensor, DeviceTypedTensor, DeviceTypedView,
    DeviceTypedViewMut, check, mixed::allow_nondeterministic_sdpa,
};
use crate::{
    DType, GradientMode, Layout, Result, SdpaMask, SdpaOperand, SdpaSpec, Shape, StepControlBlock,
    error::invalid, sdpa::SdpaView4,
};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NativeMaskedSdpaStrides {
    pub(crate) sb: i64,
    pub(crate) sh: i64,
    pub(crate) st: i64,
    pub(crate) sd: i64,
}

const _: () = assert!(size_of::<NativeMaskedSdpaStrides>() == 32);

impl NativeMaskedSdpaStrides {
    #[inline]
    pub(crate) fn from_view(v: SdpaView4) -> Self {
        Self {
            sb: v.strides[0] as i64,
            sh: v.strides[1] as i64,
            st: v.strides[2] as i64,
            sd: v.strides[3] as i64,
        }
    }
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            sb: 0,
            sh: 0,
            st: 0,
            sd: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NativeSdpaMaskDesc {
    pub(crate) kind: i32,
    pub(crate) is_causal: i32,
    pub(crate) window_left: i32,
    pub(crate) window_right: i32,
    pub(crate) chunk_size: i32,
    pub(crate) left_chunks: i32,
    pub(crate) max_segments: i32,
    pub(crate) cu_seqlens_i64: i32,
    pub(crate) mask_batch: i32,
    pub(crate) mask_heads: i32,
    pub(crate) bias_dtype: i32,
    pub(crate) reserved: i32,
    pub(crate) mask_ptr: *const c_void,
    pub(crate) ctrl_opt: *const StepControlBlock,
}

const _: () = assert!(size_of::<NativeSdpaMaskDesc>() == 64);

unsafe extern "C" {
    pub(crate) fn fa_cuda_sdpa_masked_prepare(ctx: *mut c_void) -> i32;
    pub(crate) fn fa_cuda_sdpa_masked_fwd(
        ctx: *mut c_void,
        dtype: i32,
        batch: u64,
        h_q: u64,
        h_kv: u64,
        t_q: u64,
        t_k: u64,
        d: u64,
        scale: f32,
        mask: NativeSdpaMaskDesc,
        q: *const c_void,
        sq: NativeMaskedSdpaStrides,
        k: *const c_void,
        sk: NativeMaskedSdpaStrides,
        v: *const c_void,
        sv: NativeMaskedSdpaStrides,
        out: *mut c_void,
        so: NativeMaskedSdpaStrides,
        lse_f32_opt: *mut f32,
        bool_tile_state_out_opt: *mut u8,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fa_cuda_sdpa_masked_bwd(
        ctx: *mut c_void,
        dtype: i32,
        batch: u64,
        h_q: u64,
        h_kv: u64,
        t_q: u64,
        t_k: u64,
        d: u64,
        scale: f32,
        mask: NativeSdpaMaskDesc,
        allow_nondeterministic: i32,
        q: *const c_void,
        sq: NativeMaskedSdpaStrides,
        k: *const c_void,
        sk: NativeMaskedSdpaStrides,
        v_opt: *const c_void,
        sv: NativeMaskedSdpaStrides,
        o_opt: *const c_void,
        so: NativeMaskedSdpaStrides,
        do_in: *const c_void,
        sdo: NativeMaskedSdpaStrides,
        lse_f32: *mut f32,
        lse_valid: i32,
        d_row_f32: *mut f32,
        dq_accum_f32_opt: *mut f32,
        dk_accum_f32_opt: *mut f32,
        dv_accum_f32_opt: *mut f32,
        dbias_accum_f32_opt: *mut f32,
        bool_tile_state_opt: *mut u8,
        bool_tile_state_valid: i32,
        dq_opt: *mut c_void,
        sdq: NativeMaskedSdpaStrides,
        dk_opt: *mut c_void,
        sdk: NativeMaskedSdpaStrides,
        dv_opt: *mut c_void,
        sdv: NativeMaskedSdpaStrides,
        dbias_opt: *mut c_void,
        accumulate_dq: i32,
        accumulate_dk: i32,
        accumulate_dv: i32,
        accumulate_dbias: i32,
    ) -> i32;
}

#[inline]
pub(crate) fn sdpa_dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(invalid("CUDA MaskedSdpa requires F32, Bf16, or F16")),
    }
}

#[inline]
pub(crate) fn elem_size_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        DType::Bf16 | DType::F16 => 2,
        _ => 0,
    }
}

#[inline]
pub(crate) unsafe fn offset_const_ptr(
    base: *const c_void,
    offset_elems: isize,
    dtype: DType,
) -> *const c_void {
    if base.is_null() {
        base
    } else {
        // SAFETY: caller verified view offset lies within the device allocation.
        unsafe {
            base.cast::<u8>()
                .offset(offset_elems * elem_size_bytes(dtype) as isize)
                .cast()
        }
    }
}

#[inline]
pub(crate) unsafe fn offset_mut_ptr(
    base: *mut c_void,
    offset_elems: isize,
    dtype: DType,
) -> *mut c_void {
    if base.is_null() {
        base
    } else {
        // SAFETY: caller verified view offset lies within the device allocation.
        unsafe {
            base.cast::<u8>()
                .offset(offset_elems * elem_size_bytes(dtype) as isize)
                .cast()
        }
    }
}

fn validate_mask_shape(
    shape: &Shape,
    mask_batch: usize,
    mask_heads: usize,
    sq: usize,
    sk: usize,
) -> Result<()> {
    let d = shape.dims();
    let ok = (d.len() == 2 && mask_batch == 1 && mask_heads == 1 && d[0] == sq && d[1] == sk)
        || (d.len() == 4 && d[0] == mask_batch && d[1] == mask_heads && d[2] == sq && d[3] == sk);
    if !ok {
        return Err(invalid(
            "CUDA SDPA mask/bias shape differs from SdpaMask spec",
        ));
    }
    Ok(())
}

/// Borrowed mask/bias/cu_seqlens payload for CUDA masked SDPA execution.
#[derive(Clone, Copy)]
pub(crate) enum DeviceMaskInput<'a> {
    Typed(&'a DeviceTypedTensor),
    F32(&'a DeviceTensor),
}

pub(crate) fn build_mask_desc(
    cuda: &Cuda,
    spec: SdpaSpec,
    mask_or_cu: Option<DeviceMaskInput<'_>>,
    ctrl: Option<&DeviceStepControlBlock>,
) -> Result<NativeSdpaMaskDesc> {
    let ctrl_ptr = if let Some(c) = ctrl {
        cuda.owns_step_ctrl(c)?;
        c.device_ptr()
    } else {
        std::ptr::null()
    };
    let mut desc = NativeSdpaMaskDesc {
        kind: 0,
        is_causal: 0,
        window_left: -1,
        window_right: -1,
        chunk_size: 0,
        left_chunks: 0,
        max_segments: 0,
        cu_seqlens_i64: 0,
        mask_batch: 1,
        mask_heads: 1,
        bias_dtype: 0,
        reserved: 0,
        mask_ptr: std::ptr::null(),
        ctrl_opt: ctrl_ptr,
    };
    match spec.mask() {
        SdpaMask::None => {
            desc.kind = 0;
        }
        SdpaMask::Causal => {
            desc.kind = 1;
            desc.is_causal = 1;
        }
        SdpaMask::SlidingWindow { left, right } => {
            desc.kind = 2;
            desc.window_left = left as i32;
            desc.window_right = right.map_or(-1, |r| r as i32);
        }
        SdpaMask::StreamingChunk {
            chunk_size,
            left_chunks,
            causal_in_chunk,
        } => {
            desc.kind = 3;
            desc.chunk_size = chunk_size as i32;
            desc.left_chunks = left_chunks as i32;
            desc.is_causal = i32::from(causal_in_chunk);
        }
        SdpaMask::PackedCuSeqlens {
            max_segments,
            is_causal,
            window_left,
        } => {
            let Some(DeviceMaskInput::Typed(t)) = mask_or_cu else {
                return Err(invalid(
                    "CUDA PackedCuSeqlens requires a U32/I64 cu_seqlens device tensor",
                ));
            };
            cuda.owns_typed(t)?;
            if t.shape().dims() != [max_segments + 1] {
                return Err(invalid(
                    "CUDA cu_seqlens shape must equal [max_segments + 1]",
                ));
            }
            desc.kind = 4;
            desc.max_segments = max_segments as i32;
            desc.is_causal = i32::from(is_causal);
            desc.window_left = window_left.map_or(-1, |w| w as i32);
            match t {
                DeviceTypedTensor::U32(u) => {
                    desc.cu_seqlens_i64 = 0;
                    desc.mask_ptr = u.read().cast();
                }
                DeviceTypedTensor::I64(i) => {
                    desc.cu_seqlens_i64 = 1;
                    desc.mask_ptr = i.read().cast();
                }
                _ => {
                    return Err(invalid(
                        "CUDA PackedCuSeqlens requires DType::U32 or DType::I64 cu_seqlens",
                    ));
                }
            }
        }
        SdpaMask::BoolMask {
            mask_batch,
            mask_heads,
        } => {
            let Some(DeviceMaskInput::Typed(t)) = mask_or_cu else {
                return Err(invalid(
                    "CUDA BoolMask requires a DType::Bool device tensor",
                ));
            };
            cuda.owns_typed(t)?;
            validate_mask_shape(
                t.shape(),
                mask_batch,
                mask_heads,
                spec.seq_q(),
                spec.seq_k(),
            )?;
            let DeviceTypedTensor::Bool(bt) = t else {
                return Err(invalid("CUDA BoolMask requires DType::Bool input"));
            };
            desc.kind = 5;
            desc.mask_batch = mask_batch as i32;
            desc.mask_heads = mask_heads as i32;
            desc.mask_ptr = bt.read().cast();
        }
        SdpaMask::AdditiveBias {
            mask_batch,
            mask_heads,
            bias_dtype,
        } => {
            desc.kind = 6;
            desc.mask_batch = mask_batch as i32;
            desc.mask_heads = mask_heads as i32;
            desc.bias_dtype = sdpa_dtype_code(bias_dtype)?;
            match mask_or_cu {
                Some(DeviceMaskInput::F32(t)) => {
                    cuda.owns(t)?;
                    if bias_dtype != DType::F32 {
                        return Err(invalid(
                            "CUDA AdditiveBias dtype differs from SdpaMask spec",
                        ));
                    }
                    validate_mask_shape(
                        t.shape(),
                        mask_batch,
                        mask_heads,
                        spec.seq_q(),
                        spec.seq_k(),
                    )?;
                    desc.mask_ptr = t.read().cast();
                }
                Some(DeviceMaskInput::Typed(t)) => {
                    cuda.owns_typed(t)?;
                    if t.dtype() != bias_dtype {
                        return Err(invalid(
                            "CUDA AdditiveBias dtype differs from SdpaMask spec",
                        ));
                    }
                    validate_mask_shape(
                        t.shape(),
                        mask_batch,
                        mask_heads,
                        spec.seq_q(),
                        spec.seq_k(),
                    )?;
                    desc.mask_ptr = t.raw_read();
                }
                None => {
                    return Err(invalid("CUDA AdditiveBias requires a bias device tensor"));
                }
            }
        }
    }
    Ok(desc)
}

/// Prepared CUDA masked, block-sparse, and sequence-packed FlashAttention-2 forward plan
/// (`F32`, `Bf16`, `F16`). Pre-configures opt-in dynamic shared memory at creation so
/// execution is 100% CUDA Graph capture-safe with zero hot allocations.
pub struct MaskedSdpaPlan {
    cuda: Cuda,
    spec: SdpaSpec,
    dtype: DType,
    q_layout: Layout,
    k_layout: Layout,
    v_layout: Layout,
    o_layout: Layout,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    ov: SdpaView4,
}

impl MaskedSdpaPlan {
    pub fn new(
        cuda: &Cuda,
        dtype: DType,
        spec: SdpaSpec,
        query: &Layout,
        key: &Layout,
        value: &Layout,
        output: &Layout,
    ) -> Result<Self> {
        let _ = sdpa_dtype_code(dtype)?;
        let qs = spec.query_shape();
        let kvs = spec.kv_shape();
        let qv = SdpaView4::new(query, &qs, false)?;
        let kv = SdpaView4::new(key, &kvs, false)?;
        let vv = SdpaView4::new(value, &kvs, false)?;
        let ov = SdpaView4::new(output, &qs, true)?;
        // SAFETY: live session; pre-configures opt-in SMEM outside CUDA Graph capture.
        check(unsafe { fa_cuda_sdpa_masked_prepare(cuda.session.ptr()) })?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            dtype,
            q_layout: query.clone(),
            k_layout: key.clone(),
            v_layout: value.clone(),
            o_layout: output.clone(),
            qv,
            kv,
            vv,
            ov,
        })
    }

    pub fn spec(&self) -> SdpaSpec {
        self.spec
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }
    pub fn shared_memory_bytes_per_block(&self) -> usize {
        0
    }

    pub fn run(
        &self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: &DeviceTypedView<'_>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        output: &mut DeviceTypedViewMut<'_>,
    ) -> Result<()> {
        self.run_inner(
            query,
            key,
            value,
            mask_or_cu.map(DeviceMaskInput::Typed),
            None,
            output,
            None,
            None,
        )
    }

    pub fn run_with_ctrl(
        &self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: &DeviceTypedView<'_>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        ctrl: Option<&DeviceStepControlBlock>,
        output: &mut DeviceTypedViewMut<'_>,
    ) -> Result<()> {
        self.run_inner(
            query,
            key,
            value,
            mask_or_cu.map(DeviceMaskInput::Typed),
            ctrl,
            output,
            None,
            None,
        )
    }

    /// Runs forward while saving `[B * H, T_q]` FP32 log-sum-exp for backward reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn run_saving_lse(
        &self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: &DeviceTypedView<'_>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        ctrl: Option<&DeviceStepControlBlock>,
        output: &mut DeviceTypedViewMut<'_>,
        lse_out: &mut DeviceTensor,
    ) -> Result<()> {
        self.run_saving_lse_with_tile_state(
            query, key, value, mask_or_cu, ctrl, output, lse_out, None,
        )
    }

    /// Runs forward while saving FP32 log-sum-exp and optional 64x64 boolean tile summary for
    /// immediate paired backward reuse on the same stream.
    #[allow(clippy::too_many_arguments)]
    pub fn run_saving_lse_with_tile_state(
        &self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: &DeviceTypedView<'_>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        ctrl: Option<&DeviceStepControlBlock>,
        output: &mut DeviceTypedViewMut<'_>,
        lse_out: &mut DeviceTensor,
        bool_tile_state_out: Option<&mut DeviceTensor>,
    ) -> Result<()> {
        self.cuda.owns(lse_out)?;
        lse_out
            .shape()
            .expect(&[self.spec.batch() * self.spec.num_heads(), self.spec.seq_q()])?;
        let ts_ptr = if let Some(ts) = bool_tile_state_out {
            self.cuda.owns(ts)?;
            Some(ts.write().cast::<u8>())
        } else {
            None
        };
        self.run_inner(
            query,
            key,
            value,
            mask_or_cu.map(DeviceMaskInput::Typed),
            ctrl,
            output,
            Some(lse_out.write()),
            ts_ptr,
        )
    }

    pub(crate) fn run_f32_tape(
        &self,
        query: &super::DeviceView<'_>,
        key: &super::DeviceView<'_>,
        value: &super::DeviceView<'_>,
        bias: Option<&DeviceTensor>,
        output: &mut super::DeviceViewMut<'_>,
    ) -> Result<()> {
        if output.layout() != &self.o_layout {
            return Err(invalid(
                "CUDA MaskedSdpaPlan layouts differ from prepared plan",
            ));
        }
        let mut out_v = DeviceTypedViewMut::F32(output.tensor.view_mut(&self.o_layout)?);
        self.run_inner(
            &DeviceTypedView::F32(*query),
            &DeviceTypedView::F32(*key),
            &DeviceTypedView::F32(*value),
            bias.map(DeviceMaskInput::F32),
            None,
            &mut out_v,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: &DeviceTypedView<'_>,
        mask_or_cu: Option<DeviceMaskInput<'_>>,
        ctrl: Option<&DeviceStepControlBlock>,
        output: &mut DeviceTypedViewMut<'_>,
        lse_ptr: Option<*mut f32>,
        bool_tile_state_out_ptr: Option<*mut u8>,
    ) -> Result<()> {
        query.check_owner(&self.cuda)?;
        key.check_owner(&self.cuda)?;
        value.check_owner(&self.cuda)?;
        output.check_owner(&self.cuda)?;
        if query.dtype() != self.dtype
            || key.dtype() != self.dtype
            || value.dtype() != self.dtype
            || output.dtype() != self.dtype
        {
            return Err(invalid("CUDA MaskedSdpaPlan dtype mismatch"));
        }
        if query.layout() != &self.q_layout
            || key.layout() != &self.k_layout
            || value.layout() != &self.v_layout
            || output.layout() != &self.o_layout
        {
            return Err(invalid(
                "CUDA MaskedSdpaPlan layouts differ from prepared plan",
            ));
        }
        let mask_desc = build_mask_desc(&self.cuda, self.spec, mask_or_cu, ctrl)?;
        let dt_code = sdpa_dtype_code(self.dtype)?;
        // SAFETY: validated ownership, dtypes, shapes, layouts, offsets, and exclusive output.
        check(unsafe {
            fa_cuda_sdpa_masked_fwd(
                self.cuda.session.ptr(),
                dt_code,
                self.spec.batch() as u64,
                self.spec.num_heads() as u64,
                self.spec.num_kv_heads() as u64,
                self.spec.seq_q() as u64,
                self.spec.seq_k() as u64,
                self.spec.head_dim() as u64,
                self.spec.scale(),
                mask_desc,
                offset_const_ptr(query.raw_read(), self.qv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.qv),
                offset_const_ptr(key.raw_read(), self.kv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.kv),
                offset_const_ptr(value.raw_read(), self.vv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.vv),
                offset_mut_ptr(output.raw_write(), self.ov.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.ov),
                lse_ptr.unwrap_or(std::ptr::null_mut()),
                bool_tile_state_out_ptr.unwrap_or(std::ptr::null_mut()),
            )
        })
    }
}

/// Prepared CUDA masked, block-sparse, and sequence-packed SDPA backward plan (`dQ`, `dK`,
/// `dV`, and optional differentiable `dBias`). Preallocates all FP32 reduction scratch at
/// creation for zero hot allocations and full CUDA Graph capture safety.
pub struct MaskedSdpaBackward {
    cuda: Cuda,
    spec: SdpaSpec,
    dtype: DType,
    operand: Option<SdpaOperand>,
    q_layout: Layout,
    k_layout: Layout,
    v_layout: Layout,
    dy_layout: Layout,
    out_layout: Option<Layout>,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    dyv: SdpaView4,
    outv: Option<SdpaView4>,
    lse_scratch: DeviceTensor,
    d_row_scratch: DeviceTensor,
    dq_accum: Option<DeviceTensor>,
    dbias_accum: Option<DeviceTensor>,
    bool_tile_state: Option<DeviceTensor>,
    allow_nondet: bool,
}

impl MaskedSdpaBackward {
    /// Creates a combined backward plan capable of computing any subset of `(dQ, dK, dV, dBias)`
    /// in one fused pass via `run_all`.
    pub fn new_all(
        cuda: &Cuda,
        dtype: DType,
        spec: SdpaSpec,
        query: &Layout,
        key: &Layout,
        value: &Layout,
        upstream: &Layout,
    ) -> Result<Self> {
        let _ = sdpa_dtype_code(dtype)?;
        let qs = spec.query_shape();
        let kvs = spec.kv_shape();
        let qv = SdpaView4::new(query, &qs, false)?;
        let kv = SdpaView4::new(key, &kvs, false)?;
        let vv = SdpaView4::new(value, &kvs, false)?;
        let dyv = SdpaView4::new(upstream, &qs, false)?;
        // SAFETY: live session; pre-configures opt-in SMEM outside capture.
        check(unsafe { fa_cuda_sdpa_masked_prepare(cuda.session.ptr()) })?;
        let bh = spec.batch() * spec.num_heads();
        let lse_scratch = cuda.zeros([bh, spec.seq_q()])?;
        let d_row_scratch = cuda.zeros([bh, spec.seq_q()])?;
        let allow_nondet = allow_nondeterministic_sdpa(cuda);
        let dq_accum = if allow_nondet && !qs.is_empty() {
            Some(cuda.zeros(qs.dims())?)
        } else {
            None
        };
        let dbias_accum = match spec.mask() {
            SdpaMask::AdditiveBias {
                mask_batch,
                mask_heads,
                ..
            } if allow_nondet => {
                Some(cuda.zeros([mask_batch, mask_heads, spec.seq_q(), spec.seq_k()])?)
            }
            _ => None,
        };
        let bool_tile_state = match spec.mask() {
            SdpaMask::BoolMask {
                mask_batch,
                mask_heads,
            } if allow_nondet && dtype != DType::F32 => {
                let n_bytes =
                    mask_batch * mask_heads * spec.seq_q().div_ceil(64) * spec.seq_k().div_ceil(64);
                Some(cuda.zeros([n_bytes.div_ceil(4).max(1)])?)
            }
            _ => None,
        };
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            dtype,
            operand: None,
            q_layout: query.clone(),
            k_layout: key.clone(),
            v_layout: value.clone(),
            dy_layout: upstream.clone(),
            out_layout: None,
            qv,
            kv,
            vv,
            dyv,
            outv: None,
            lse_scratch,
            d_row_scratch,
            dq_accum,
            dbias_accum,
            bool_tile_state,
            allow_nondet,
        })
    }

    /// Creates a single-operand VJP backward plan (`Query`, `Key`, `Value`, or `Bias`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cuda: &Cuda,
        dtype: DType,
        operand: SdpaOperand,
        spec: SdpaSpec,
        query: &Layout,
        key: &Layout,
        value: &Layout,
        upstream: &Layout,
        output: &Layout,
    ) -> Result<Self> {
        let mut plan = Self::new_all(cuda, dtype, spec, query, key, value, upstream)?;
        let outv = match operand {
            SdpaOperand::Query => Some(SdpaView4::new(output, &spec.query_shape(), true)?),
            SdpaOperand::Key | SdpaOperand::Value => {
                Some(SdpaView4::new(output, &spec.kv_shape(), true)?)
            }
            SdpaOperand::Bias => {
                let SdpaMask::AdditiveBias {
                    mask_batch,
                    mask_heads,
                    ..
                } = spec.mask()
                else {
                    return Err(invalid(
                        "SdpaOperand::Bias backward requires SdpaMask::AdditiveBias",
                    ));
                };
                if !output.is_contiguous() || output.offset() != 0 {
                    return Err(invalid("CUDA dBias output layout must be contiguous"));
                }
                validate_mask_shape(
                    output.shape(),
                    mask_batch,
                    mask_heads,
                    spec.seq_q(),
                    spec.seq_k(),
                )?;
                None
            }
        };
        plan.operand = Some(operand);
        plan.out_layout = Some(output.clone());
        plan.outv = outv;
        Ok(plan)
    }

    pub fn spec(&self) -> SdpaSpec {
        self.spec
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn operand(&self) -> Option<SdpaOperand> {
        self.operand
    }
    pub fn input_dependencies(&self) -> [bool; 4] {
        let need_aux = self.spec.requires_mask_input();
        match self.operand {
            Some(SdpaOperand::Value) => [true, true, false, need_aux],
            _ => [true, true, true, need_aux],
        }
    }
    pub fn workspace_bytes(&self) -> usize {
        (self.lse_scratch.shape().len()
            + self.d_row_scratch.shape().len()
            + self.dq_accum.as_ref().map_or(0, |t| t.shape().len())
            + self.dbias_accum.as_ref().map_or(0, |t| t.shape().len())
            + self.bool_tile_state.as_ref().map_or(0, |t| t.shape().len()))
            * 4
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }
    pub fn shared_memory_bytes_per_block(&self) -> usize {
        0
    }
    pub fn has_bool_tile_state(&self) -> bool {
        self.bool_tile_state.is_some()
    }
    pub fn bool_tile_state_mut(&mut self) -> Option<&mut DeviceTensor> {
        self.bool_tile_state.as_mut()
    }

    /// Computes any subset of `(dQ, dK, dV, dBias)` in a single fused pass.
    #[allow(clippy::too_many_arguments)]
    pub fn run_all(
        &mut self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: Option<&DeviceTypedView<'_>>,
        forward_output: Option<&DeviceTypedView<'_>>,
        saved_lse: Option<&DeviceTensor>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        ctrl: Option<&DeviceStepControlBlock>,
        upstream: &DeviceTypedView<'_>,
        grad_q: Option<&mut DeviceTypedViewMut<'_>>,
        grad_k: Option<&mut DeviceTypedViewMut<'_>>,
        grad_v: Option<&mut DeviceTypedViewMut<'_>>,
        grad_bias: Option<&mut DeviceTypedTensor>,
        mode_q: GradientMode,
        mode_k: GradientMode,
        mode_v: GradientMode,
        mode_bias: GradientMode,
    ) -> Result<()> {
        self.run_all_with_tile_state(
            query,
            key,
            value,
            forward_output,
            saved_lse,
            mask_or_cu,
            ctrl,
            upstream,
            grad_q,
            grad_k,
            grad_v,
            grad_bias,
            mode_q,
            mode_k,
            mode_v,
            mode_bias,
            false,
        )
    }

    /// Computes any subset of `(dQ, dK, dV, dBias)` in a single fused pass, optionally reusing
    /// the 64x64 boolean tile summary populated by a paired forward call on the same stream.
    #[allow(clippy::too_many_arguments)]
    pub fn run_all_with_tile_state(
        &mut self,
        query: &DeviceTypedView<'_>,
        key: &DeviceTypedView<'_>,
        value: Option<&DeviceTypedView<'_>>,
        forward_output: Option<&DeviceTypedView<'_>>,
        saved_lse: Option<&DeviceTensor>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        ctrl: Option<&DeviceStepControlBlock>,
        upstream: &DeviceTypedView<'_>,
        mut grad_q: Option<&mut DeviceTypedViewMut<'_>>,
        mut grad_k: Option<&mut DeviceTypedViewMut<'_>>,
        mut grad_v: Option<&mut DeviceTypedViewMut<'_>>,
        mut grad_bias: Option<&mut DeviceTypedTensor>,
        mode_q: GradientMode,
        mode_k: GradientMode,
        mode_v: GradientMode,
        mode_bias: GradientMode,
        bool_tile_state_valid: bool,
    ) -> Result<()> {
        query.check_owner(&self.cuda)?;
        key.check_owner(&self.cuda)?;
        upstream.check_owner(&self.cuda)?;
        if query.dtype() != self.dtype
            || key.dtype() != self.dtype
            || upstream.dtype() != self.dtype
        {
            return Err(invalid("CUDA MaskedSdpaBackward dtype mismatch"));
        }
        if query.layout() != &self.q_layout
            || key.layout() != &self.k_layout
            || upstream.layout() != &self.dy_layout
        {
            return Err(invalid(
                "CUDA MaskedSdpaBackward layouts differ from prepared plan",
            ));
        }

        let (v_ptr, sv) = if let Some(v) = value {
            v.check_owner(&self.cuda)?;
            if v.dtype() != self.dtype || v.layout() != &self.v_layout {
                return Err(invalid("CUDA MaskedSdpaBackward value mismatch"));
            }
            // SAFETY: validated view offset.
            (
                unsafe { offset_const_ptr(v.raw_read(), self.vv.offset, self.dtype) },
                NativeMaskedSdpaStrides::from_view(self.vv),
            )
        } else {
            (std::ptr::null(), NativeMaskedSdpaStrides::zero())
        };

        let (o_ptr, so) = if let Some(o) = forward_output {
            o.check_owner(&self.cuda)?;
            if o.dtype() != self.dtype {
                return Err(invalid(
                    "CUDA MaskedSdpaBackward forward output dtype mismatch",
                ));
            }
            let ov = SdpaView4::new(o.layout(), &self.spec.query_shape(), false)?;
            // SAFETY: validated view offset.
            (
                unsafe { offset_const_ptr(o.raw_read(), ov.offset, self.dtype) },
                NativeMaskedSdpaStrides::from_view(ov),
            )
        } else {
            (std::ptr::null(), NativeMaskedSdpaStrides::zero())
        };

        let (dq_ptr, sdq) = if let Some(ref mut dq) = grad_q {
            dq.check_owner(&self.cuda)?;
            if dq.dtype() != self.dtype {
                return Err(invalid("CUDA MaskedSdpaBackward dQ dtype mismatch"));
            }
            let dv = SdpaView4::new(dq.layout(), &self.spec.query_shape(), true)?;
            // SAFETY: validated view offset.
            (
                unsafe { offset_mut_ptr(dq.raw_write(), dv.offset, self.dtype) },
                NativeMaskedSdpaStrides::from_view(dv),
            )
        } else {
            (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero())
        };

        let (dk_ptr, sdk) = if let Some(ref mut dk) = grad_k {
            dk.check_owner(&self.cuda)?;
            if dk.dtype() != self.dtype {
                return Err(invalid("CUDA MaskedSdpaBackward dK dtype mismatch"));
            }
            let dv = SdpaView4::new(dk.layout(), &self.spec.kv_shape(), true)?;
            // SAFETY: validated view offset.
            (
                unsafe { offset_mut_ptr(dk.raw_write(), dv.offset, self.dtype) },
                NativeMaskedSdpaStrides::from_view(dv),
            )
        } else {
            (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero())
        };

        let (dv_ptr, sdv) = if let Some(ref mut dv_out) = grad_v {
            dv_out.check_owner(&self.cuda)?;
            if dv_out.dtype() != self.dtype {
                return Err(invalid("CUDA MaskedSdpaBackward dV dtype mismatch"));
            }
            let dv = SdpaView4::new(dv_out.layout(), &self.spec.kv_shape(), true)?;
            // SAFETY: validated view offset.
            (
                unsafe { offset_mut_ptr(dv_out.raw_write(), dv.offset, self.dtype) },
                NativeMaskedSdpaStrides::from_view(dv),
            )
        } else {
            (std::ptr::null_mut(), NativeMaskedSdpaStrides::zero())
        };

        let dbias_ptr = if let Some(ref mut db) = grad_bias {
            self.cuda.owns_typed(db)?;
            let SdpaMask::AdditiveBias {
                mask_batch,
                mask_heads,
                bias_dtype,
            } = self.spec.mask()
            else {
                return Err(invalid("dBias requires SdpaMask::AdditiveBias"));
            };
            if db.dtype() != bias_dtype {
                return Err(invalid("CUDA dBias dtype differs from SdpaMask bias_dtype"));
            }
            validate_mask_shape(
                db.shape(),
                mask_batch,
                mask_heads,
                self.spec.seq_q(),
                self.spec.seq_k(),
            )?;
            db.raw_write()
        } else {
            std::ptr::null_mut()
        };

        let mask_desc = build_mask_desc(
            &self.cuda,
            self.spec,
            mask_or_cu.map(DeviceMaskInput::Typed),
            ctrl,
        )?;
        let dt_code = sdpa_dtype_code(self.dtype)?;
        let (lse_ptr, lse_valid) = if let Some(lse) = saved_lse {
            self.cuda.owns(lse)?;
            lse.shape()
                .expect(&[self.spec.batch() * self.spec.num_heads(), self.spec.seq_q()])?;
            // Native only reads lse when lse_valid == 1.
            (lse.read().cast_mut(), 1)
        } else {
            (self.lse_scratch.write(), 0)
        };
        let dq_accum_ptr = self
            .dq_accum
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write());
        let dbias_accum_ptr = self
            .dbias_accum
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write());
        let bool_tile_state_ptr = self
            .bool_tile_state
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write().cast::<u8>());

        // SAFETY: validated ownership, dtypes, shapes, layouts, exclusive outputs, and preallocated scratch.
        check(unsafe {
            fa_cuda_sdpa_masked_bwd(
                self.cuda.session.ptr(),
                dt_code,
                self.spec.batch() as u64,
                self.spec.num_heads() as u64,
                self.spec.num_kv_heads() as u64,
                self.spec.seq_q() as u64,
                self.spec.seq_k() as u64,
                self.spec.head_dim() as u64,
                self.spec.scale(),
                mask_desc,
                i32::from(self.allow_nondet),
                offset_const_ptr(query.raw_read(), self.qv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.qv),
                offset_const_ptr(key.raw_read(), self.kv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.kv),
                v_ptr,
                sv,
                o_ptr,
                so,
                offset_const_ptr(upstream.raw_read(), self.dyv.offset, self.dtype),
                NativeMaskedSdpaStrides::from_view(self.dyv),
                lse_ptr,
                lse_valid,
                self.d_row_scratch.write(),
                dq_accum_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dbias_accum_ptr,
                bool_tile_state_ptr,
                i32::from(bool_tile_state_valid && !bool_tile_state_ptr.is_null()),
                dq_ptr,
                sdq,
                dk_ptr,
                sdk,
                dv_ptr,
                sdv,
                dbias_ptr,
                i32::from(mode_q == GradientMode::Accumulate),
                i32::from(mode_k == GradientMode::Accumulate),
                i32::from(mode_v == GradientMode::Accumulate),
                i32::from(mode_bias == GradientMode::Accumulate),
            )
        })
    }

    /// Computes the single operand VJP configured via `MaskedSdpaBackward::new`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        query: Option<&DeviceTypedView<'_>>,
        key: Option<&DeviceTypedView<'_>>,
        value: Option<&DeviceTypedView<'_>>,
        mask_or_cu: Option<&DeviceTypedTensor>,
        upstream: &DeviceTypedView<'_>,
        output: &mut DeviceTypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        let Some(op) = self.operand else {
            return Err(invalid(
                "single-operand run requires MaskedSdpaBackward::new (use run_all for new_all)",
            ));
        };
        let q = query.ok_or_else(|| invalid("CUDA MaskedSdpaBackward requires query"))?;
        let k = key.ok_or_else(|| invalid("CUDA MaskedSdpaBackward requires key"))?;
        let out_l = self.out_layout.as_ref().unwrap();
        if output.layout() != out_l {
            return Err(invalid(
                "CUDA MaskedSdpaBackward output layout differs from prepared plan",
            ));
        }
        match op {
            SdpaOperand::Query => self.run_all(
                q,
                k,
                value,
                None,
                None,
                mask_or_cu,
                None,
                upstream,
                Some(output),
                None,
                None,
                None,
                mode,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
            ),
            SdpaOperand::Key => self.run_all(
                q,
                k,
                value,
                None,
                None,
                mask_or_cu,
                None,
                upstream,
                None,
                Some(output),
                None,
                None,
                GradientMode::Overwrite,
                mode,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
            ),
            SdpaOperand::Value => self.run_all(
                q,
                k,
                value,
                None,
                None,
                mask_or_cu,
                None,
                upstream,
                None,
                None,
                Some(output),
                None,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                mode,
                GradientMode::Overwrite,
            ),
            SdpaOperand::Bias => {
                // Contiguous zero-offset bias output: pass raw write pointer directly.
                output.check_owner(&self.cuda)?;
                q.check_owner(&self.cuda)?;
                k.check_owner(&self.cuda)?;
                upstream.check_owner(&self.cuda)?;
                let (v_ptr, sv) = if let Some(v) = value {
                    v.check_owner(&self.cuda)?;
                    (
                        // SAFETY: validated view offset lies within device tensor v.
                        unsafe { offset_const_ptr(v.raw_read(), self.vv.offset, self.dtype) },
                        NativeMaskedSdpaStrides::from_view(self.vv),
                    )
                } else {
                    return Err(invalid("CUDA MaskedSdpaBackward dBias requires value"));
                };
                let mask_desc = build_mask_desc(
                    &self.cuda,
                    self.spec,
                    mask_or_cu.map(DeviceMaskInput::Typed),
                    None,
                )?;
                let dt_code = sdpa_dtype_code(self.dtype)?;
                let dbias_accum_ptr = self
                    .dbias_accum
                    .as_mut()
                    .map_or(std::ptr::null_mut(), |t| t.write());
                // SAFETY: validated session ownership, dtypes, views, mask descriptor, and scratch buffers.
                check(unsafe {
                    fa_cuda_sdpa_masked_bwd(
                        self.cuda.session.ptr(),
                        dt_code,
                        self.spec.batch() as u64,
                        self.spec.num_heads() as u64,
                        self.spec.num_kv_heads() as u64,
                        self.spec.seq_q() as u64,
                        self.spec.seq_k() as u64,
                        self.spec.head_dim() as u64,
                        self.spec.scale(),
                        mask_desc,
                        i32::from(self.allow_nondet),
                        offset_const_ptr(q.raw_read(), self.qv.offset, self.dtype),
                        NativeMaskedSdpaStrides::from_view(self.qv),
                        offset_const_ptr(k.raw_read(), self.kv.offset, self.dtype),
                        NativeMaskedSdpaStrides::from_view(self.kv),
                        v_ptr,
                        sv,
                        std::ptr::null(),
                        NativeMaskedSdpaStrides::zero(),
                        offset_const_ptr(upstream.raw_read(), self.dyv.offset, self.dtype),
                        NativeMaskedSdpaStrides::from_view(self.dyv),
                        self.lse_scratch.write(),
                        0,
                        self.d_row_scratch.write(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        dbias_accum_ptr,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                        NativeMaskedSdpaStrides::zero(),
                        std::ptr::null_mut(),
                        NativeMaskedSdpaStrides::zero(),
                        std::ptr::null_mut(),
                        NativeMaskedSdpaStrides::zero(),
                        output.raw_write(),
                        0,
                        0,
                        0,
                        i32::from(mode == GradientMode::Accumulate),
                    )
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_f32_tape(
        &mut self,
        query: Option<&super::DeviceView<'_>>,
        key: Option<&super::DeviceView<'_>>,
        value: Option<&super::DeviceView<'_>>,
        bias: Option<&DeviceTensor>,
        upstream: &super::DeviceView<'_>,
        output: &mut super::DeviceViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        let Some(op) = self.operand else {
            return Err(invalid("run_f32_tape requires single-operand plan"));
        };
        let q = query.ok_or_else(|| invalid("CUDA MaskedSdpaBackward requires query"))?;
        let k = key.ok_or_else(|| invalid("CUDA MaskedSdpaBackward requires key"))?;
        self.cuda.owns(q.tensor)?;
        self.cuda.owns(k.tensor)?;
        self.cuda.owns(upstream.tensor)?;
        self.cuda.owns(output.tensor)?;
        let (v_ptr, sv) = if let Some(v) = value {
            self.cuda.owns(v.tensor)?;
            (
                // SAFETY: validated view offset lies within device tensor v.
                unsafe { offset_const_ptr(v.tensor.read().cast(), self.vv.offset, DType::F32) },
                NativeMaskedSdpaStrides::from_view(self.vv),
            )
        } else {
            (std::ptr::null(), NativeMaskedSdpaStrides::zero())
        };
        let mask_desc =
            build_mask_desc(&self.cuda, self.spec, bias.map(DeviceMaskInput::F32), None)?;
        let out_ptr_off = self.outv.map_or(output.tensor.write().cast(), |ov| {
            // SAFETY: validated view offset lies within device tensor output.
            unsafe { offset_mut_ptr(output.tensor.write().cast(), ov.offset, DType::F32) }
        });
        let out_strides = self.outv.map_or(
            NativeMaskedSdpaStrides::zero(),
            NativeMaskedSdpaStrides::from_view,
        );
        let (dq_ptr, sdq, dk_ptr, sdk, dv_ptr, sdv, dbias_ptr) = match op {
            SdpaOperand::Query => (
                out_ptr_off,
                out_strides,
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
            ),
            SdpaOperand::Key => (
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                out_ptr_off,
                out_strides,
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
            ),
            SdpaOperand::Value => (
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                out_ptr_off,
                out_strides,
                std::ptr::null_mut(),
            ),
            SdpaOperand::Bias => (
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                std::ptr::null_mut(),
                NativeMaskedSdpaStrides::zero(),
                output.tensor.write().cast(),
            ),
        };
        let acc = i32::from(mode == GradientMode::Accumulate);
        let dq_accum_ptr = self
            .dq_accum
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write());
        let dbias_accum_ptr = self
            .dbias_accum
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write());
        let bool_tile_state_ptr = self
            .bool_tile_state
            .as_mut()
            .map_or(std::ptr::null_mut(), |t| t.write().cast::<u8>());
        // SAFETY: validated F32 pointers, strides, mask descriptor, and preallocated scratch.
        check(unsafe {
            fa_cuda_sdpa_masked_bwd(
                self.cuda.session.ptr(),
                0,
                self.spec.batch() as u64,
                self.spec.num_heads() as u64,
                self.spec.num_kv_heads() as u64,
                self.spec.seq_q() as u64,
                self.spec.seq_k() as u64,
                self.spec.head_dim() as u64,
                self.spec.scale(),
                mask_desc,
                i32::from(self.allow_nondet),
                offset_const_ptr(q.tensor.read().cast(), self.qv.offset, DType::F32),
                NativeMaskedSdpaStrides::from_view(self.qv),
                offset_const_ptr(k.tensor.read().cast(), self.kv.offset, DType::F32),
                NativeMaskedSdpaStrides::from_view(self.kv),
                v_ptr,
                sv,
                std::ptr::null(),
                NativeMaskedSdpaStrides::zero(),
                offset_const_ptr(upstream.tensor.read().cast(), self.dyv.offset, DType::F32),
                NativeMaskedSdpaStrides::from_view(self.dyv),
                self.lse_scratch.write(),
                0,
                self.d_row_scratch.write(),
                dq_accum_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dbias_accum_ptr,
                bool_tile_state_ptr,
                0,
                dq_ptr,
                sdq,
                dk_ptr,
                sdk,
                dv_ptr,
                sdv,
                dbias_ptr,
                if op == SdpaOperand::Query { acc } else { 0 },
                if op == SdpaOperand::Key { acc } else { 0 },
                if op == SdpaOperand::Value { acc } else { 0 },
                if op == SdpaOperand::Bias { acc } else { 0 },
            )
        })
    }
}
