//! Prepared CUDA Complex64 operators and local VJPs.
//!
//! Plans bind interleaved FP32 pairs without staging data or casting. Contiguous layouts
//! execute zero-workspace 128-bit vectorized dense kernels; general signed-stride and
//! broadcast plans prepare immutable device descriptors with deterministic zero-atomic
//! backward reductions.

use super::{Cuda, DeviceComplex64Tensor, DeviceTensor, check, nonnull};
use crate::{
    ComplexBinaryOp, DType, GradientMode, Layout, Result, error::invalid, pointwise::broadcast_dims,
};
use std::{ffi::c_void, ptr::NonNull};

unsafe extern "C" {
    fn fa_cuda_complex_meta_create(
        ctx: *mut c_void,
        rank: i32,
        dims_host: *const u64,
        s0_host: *const i64,
        s1_host_opt: *const i64,
        s2_host_opt: *const i64,
        workspace_bytes_out: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_complex_meta_destroy(meta: *mut c_void);
    fn fa_cuda_complex_bwd_meta_create(
        ctx: *mut c_void,
        kept_rank: i32,
        kept_dims_host: *const u64,
        kept_sa_host_opt: *const i64,
        kept_sb_host_opt: *const i64,
        kept_sdy_host: *const i64,
        kept_sdx_host: *const i64,
        red_rank: i32,
        red_dims_host: *const u64,
        red_sa_host_opt: *const i64,
        red_sb_host_opt: *const i64,
        red_sdy_host: *const i64,
        workspace_bytes_out: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_complex_bwd_meta_destroy(meta: *mut c_void);
    fn fa_cuda_complex_conj_fwd(ctx: *mut c_void, n: u64, src: *const f32, dst: *mut f32) -> i32;
    fn fa_cuda_complex_conj_bwd(
        ctx: *mut c_void,
        n: u64,
        dy: *const f32,
        dx: *mut f32,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_complex_conj_strided_meta(
        ctx: *mut c_void,
        n: u64,
        meta: *const c_void,
        off_src: i64,
        off_dst: i64,
        src: *const f32,
        dst: *mut f32,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_complex_binary_fwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        a: *const f32,
        b: *const f32,
        out: *mut f32,
    ) -> i32;
    fn fa_cuda_complex_binary_strided_fwd(
        ctx: *mut c_void,
        op: i32,
        n: u64,
        meta: *const c_void,
        off_a: i64,
        off_b: i64,
        off_out: i64,
        a: *const f32,
        b: *const f32,
        out: *mut f32,
    ) -> i32;
    fn fa_cuda_complex_binary_bwd(
        ctx: *mut c_void,
        op: i32,
        operand: i32,
        n: u64,
        a_opt: *const f32,
        b_opt: *const f32,
        dy: *const f32,
        dx: *mut f32,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_complex_binary_bwd_broadcast(
        ctx: *mut c_void,
        op: i32,
        operand: i32,
        meta: *const c_void,
        off_a: i64,
        off_b: i64,
        off_dy: i64,
        off_dx: i64,
        a: *const f32,
        b: *const f32,
        dy: *const f32,
        dx: *mut f32,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_complex_abs_fwd(
        ctx: *mut c_void,
        n: u64,
        eps: f32,
        src: *const f32,
        dst: *mut f32,
    ) -> i32;
    fn fa_cuda_complex_abs_strided_fwd(
        ctx: *mut c_void,
        n: u64,
        eps: f32,
        meta: *const c_void,
        off_src: i64,
        off_dst: i64,
        src: *const f32,
        dst: *mut f32,
    ) -> i32;
    fn fa_cuda_complex_abs_bwd(
        ctx: *mut c_void,
        n: u64,
        eps: f32,
        src: *const f32,
        dy: *const f32,
        dx: *mut f32,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_complex_abs_strided_bwd(
        ctx: *mut c_void,
        n: u64,
        eps: f32,
        meta: *const c_void,
        off_src: i64,
        off_dy: i64,
        off_dx: i64,
        src: *const f32,
        dy: *const f32,
        dx: *mut f32,
        accumulate: i32,
    ) -> i32;
}

fn i64_strides(layout: &Layout) -> Vec<i64> {
    layout
        .strides()
        .iter()
        .map(|&stride| stride as i64)
        .collect()
}

fn u64_dims(layout: &Layout) -> Vec<u64> {
    layout
        .shape()
        .dims()
        .iter()
        .map(|&dim| dim as u64)
        .collect()
}

#[inline]
unsafe fn offset_complex_read(tensor: &DeviceComplex64Tensor, layout: &Layout) -> *const f32 {
    // SAFETY: layout.validate_storage checked offset + len <= tensor.shape().len() (2 floats/elem).
    unsafe { tensor.read().cast::<f32>().add(layout.offset() * 2) }
}

#[inline]
unsafe fn offset_complex_write(tensor: &mut DeviceComplex64Tensor, layout: &Layout) -> *mut f32 {
    // SAFETY: layout.validate_storage checked offset + len <= tensor.shape().len() (2 floats/elem).
    unsafe { tensor.write().cast::<f32>().add(layout.offset() * 2) }
}

#[inline]
unsafe fn offset_f32_read(tensor: &DeviceTensor, layout: &Layout) -> *const f32 {
    // SAFETY: layout.validate_storage checked offset + len <= tensor.shape().len().
    unsafe { tensor.read().add(layout.offset()) }
}

#[inline]
unsafe fn offset_f32_write(tensor: &mut DeviceTensor, layout: &Layout) -> *mut f32 {
    // SAFETY: layout.validate_storage checked offset + len <= tensor.shape().len().
    unsafe { tensor.write().add(layout.offset()) }
}

struct ComplexMeta {
    _cuda: Cuda,
    ptr: NonNull<c_void>,
    workspace_bytes: usize,
}

impl ComplexMeta {
    fn new(cuda: &Cuda, layouts: &[&Layout]) -> Result<Self> {
        let first = layouts
            .first()
            .ok_or_else(|| invalid("complex metadata requires a layout"))?;
        let rank = first.shape().dims().len();
        if layouts
            .iter()
            .any(|layout| layout.shape().dims().len() != rank)
        {
            return Err(invalid("complex metadata layouts must have matching ranks"));
        }
        let dims = u64_dims(first);
        let strides: Vec<Vec<i64>> = layouts.iter().map(|layout| i64_strides(layout)).collect();
        let mut ptr = std::ptr::null_mut();
        let mut workspace_bytes = 0;
        // SAFETY: metadata slices remain borrowed until the native call synchronizes its H2D copies.
        check(unsafe {
            fa_cuda_complex_meta_create(
                cuda.session.ptr(),
                rank as i32,
                dims.as_ptr(),
                strides[0].as_ptr(),
                strides.get(1).map_or(std::ptr::null(), Vec::as_ptr),
                strides.get(2).map_or(std::ptr::null(), Vec::as_ptr),
                &mut workspace_bytes,
                &mut ptr,
            )
        })?;
        Ok(Self {
            _cuda: cuda.clone(),
            ptr: nonnull(ptr)?,
            workspace_bytes,
        })
    }

    fn ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
}

impl Drop for ComplexMeta {
    fn drop(&mut self) {
        // SAFETY: one owner, and the metadata retains the CUDA session used for destruction.
        unsafe { fa_cuda_complex_meta_destroy(self.ptr()) }
    }
}

struct ComplexBwdMeta {
    _cuda: Cuda,
    ptr: NonNull<c_void>,
    workspace_bytes: usize,
}

impl ComplexBwdMeta {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cuda: &Cuda,
        kept_dims: &[u64],
        kept_sa: &[i64],
        kept_sb: &[i64],
        kept_sdy: &[i64],
        kept_sdx: &[i64],
        red_dims: &[u64],
        red_sa: &[i64],
        red_sb: &[i64],
        red_sdy: &[i64],
    ) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        let mut workspace_bytes = 0;
        // SAFETY: native synchronizes all metadata copies before this call returns.
        check(unsafe {
            fa_cuda_complex_bwd_meta_create(
                cuda.session.ptr(),
                kept_dims.len() as i32,
                kept_dims.as_ptr(),
                kept_sa.as_ptr(),
                kept_sb.as_ptr(),
                kept_sdy.as_ptr(),
                kept_sdx.as_ptr(),
                red_dims.len() as i32,
                red_dims.as_ptr(),
                red_sa.as_ptr(),
                red_sb.as_ptr(),
                red_sdy.as_ptr(),
                &mut workspace_bytes,
                &mut ptr,
            )
        })?;
        Ok(Self {
            _cuda: cuda.clone(),
            ptr: nonnull(ptr)?,
            workspace_bytes,
        })
    }

    fn ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
}

impl Drop for ComplexBwdMeta {
    fn drop(&mut self) {
        // SAFETY: one owner, and the metadata retains the CUDA session used for destruction.
        unsafe { fa_cuda_complex_bwd_meta_destroy(self.ptr()) }
    }
}

/// Prepared CUDA Complex64 conjugation.
pub struct ComplexConjPlan {
    cuda: Cuda,
    source: Layout,
    destination: Layout,
    meta: Option<ComplexMeta>,
}

impl ComplexConjPlan {
    pub fn new(cuda: &Cuda, source: &Layout, destination: &Layout) -> Result<Self> {
        if source.shape() != destination.shape() {
            return Err(invalid("complex conjugate shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex conjugate destination must be proved non-overlapping".into(),
            ));
        }
        let meta = if source.is_contiguous() && destination.is_contiguous() {
            None
        } else {
            Some(ComplexMeta::new(cuda, &[source, destination])?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            source: source.clone(),
            destination: destination.clone(),
            meta,
        })
    }

    pub fn input_required(&self) -> bool {
        false
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta.as_ref().map_or(0, ComplexMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        source: &DeviceComplex64Tensor,
        destination: &mut DeviceComplex64Tensor,
    ) -> Result<()> {
        self.cuda.owns_complex64(source)?;
        self.cuda.owns_complex64(destination)?;
        self.source.validate_storage(source.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        // SAFETY: session, layouts, and exclusive destination were checked above.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_conj_fwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    offset_complex_read(source, &self.source),
                    offset_complex_write(destination, &self.destination),
                ),
                Some(meta) => fa_cuda_complex_conj_strided_meta(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    meta.ptr(),
                    self.source.offset() as i64,
                    self.destination.offset() as i64,
                    source.read().cast(),
                    destination.write().cast(),
                    0,
                ),
            }
        })
    }
}

/// Local CUDA VJP for complex conjugation.
pub struct ComplexConjBackward {
    cuda: Cuda,
    upstream: Layout,
    destination: Layout,
    meta: Option<ComplexMeta>,
}

impl ComplexConjBackward {
    pub fn new(cuda: &Cuda, upstream: &Layout, destination: &Layout) -> Result<Self> {
        if upstream.shape() != destination.shape() {
            return Err(invalid("complex conjugate gradient shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex conjugate gradient destination must be proved non-overlapping".into(),
            ));
        }
        let meta = if upstream.is_contiguous() && destination.is_contiguous() {
            None
        } else {
            Some(ComplexMeta::new(cuda, &[upstream, destination])?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            upstream: upstream.clone(),
            destination: destination.clone(),
            meta,
        })
    }
    pub fn input_required(&self) -> bool {
        false
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta.as_ref().map_or(0, ComplexMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        upstream: &DeviceComplex64Tensor,
        destination: &mut DeviceComplex64Tensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_complex64(upstream)?;
        self.cuda.owns_complex64(destination)?;
        self.upstream.validate_storage(upstream.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        let accumulate = i32::from(mode == GradientMode::Accumulate);
        // SAFETY: validated ownership/layout and exclusive output.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_conj_bwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    offset_complex_read(upstream, &self.upstream),
                    offset_complex_write(destination, &self.destination),
                    accumulate,
                ),
                Some(meta) => fa_cuda_complex_conj_strided_meta(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    meta.ptr(),
                    self.upstream.offset() as i64,
                    self.destination.offset() as i64,
                    upstream.read().cast(),
                    destination.write().cast(),
                    accumulate,
                ),
            }
        })
    }
}

/// Prepared broadcasted CUDA Complex64 binary arithmetic.
pub struct ComplexBinaryPlan {
    cuda: Cuda,
    operation: ComplexBinaryOp,
    left: Layout,
    right: Layout,
    destination: Layout,
    meta: Option<ComplexMeta>,
}

impl ComplexBinaryPlan {
    pub fn new(
        cuda: &Cuda,
        operation: ComplexBinaryOp,
        left: &Layout,
        right: &Layout,
        destination: &Layout,
    ) -> Result<Self> {
        let common = broadcast_dims(&[left, right])?;
        if destination.shape().dims() != common.as_slice() {
            return Err(invalid(
                "complex binary destination must have the broadcast shape",
            ));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex binary destination must be proved non-overlapping".into(),
            ));
        }
        let dense = left.shape() == destination.shape()
            && right.shape() == destination.shape()
            && left.is_contiguous()
            && right.is_contiguous()
            && destination.is_contiguous();
        let meta = if dense {
            None
        } else {
            let left_expanded = left.broadcast_to(&common)?;
            let right_expanded = right.broadcast_to(&common)?;
            Some(ComplexMeta::new(
                cuda,
                &[&left_expanded, &right_expanded, destination],
            )?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            operation,
            left: left.clone(),
            right: right.clone(),
            destination: destination.clone(),
            meta,
        })
    }
    pub fn operation(&self) -> ComplexBinaryOp {
        self.operation
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta.as_ref().map_or(0, ComplexMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        left: &DeviceComplex64Tensor,
        right: &DeviceComplex64Tensor,
        destination: &mut DeviceComplex64Tensor,
    ) -> Result<()> {
        self.cuda.owns_complex64(left)?;
        self.cuda.owns_complex64(right)?;
        self.cuda.owns_complex64(destination)?;
        self.left.validate_storage(left.shape().len())?;
        self.right.validate_storage(right.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        // SAFETY: validated sessions, layouts, and exclusive output.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_binary_fwd(
                    self.cuda.session.ptr(),
                    self.operation as i32,
                    self.destination.shape().len() as u64,
                    offset_complex_read(left, &self.left),
                    offset_complex_read(right, &self.right),
                    offset_complex_write(destination, &self.destination),
                ),
                Some(meta) => fa_cuda_complex_binary_strided_fwd(
                    self.cuda.session.ptr(),
                    self.operation as i32,
                    self.destination.shape().len() as u64,
                    meta.ptr(),
                    self.left.offset() as i64,
                    self.right.offset() as i64,
                    self.destination.offset() as i64,
                    left.read().cast(),
                    right.read().cast(),
                    destination.write().cast(),
                ),
            }
        })
    }
}

/// Local CUDA VJP for one operand of a broadcasted complex binary operation.
pub struct ComplexBinaryBackward {
    cuda: Cuda,
    operation: ComplexBinaryOp,
    operand: usize,
    left: Layout,
    right: Layout,
    upstream: Layout,
    destination: Layout,
    meta: Option<ComplexBwdMeta>,
}

impl ComplexBinaryBackward {
    pub fn new(
        cuda: &Cuda,
        operation: ComplexBinaryOp,
        operand: usize,
        left: &Layout,
        right: &Layout,
        upstream: &Layout,
        destination: &Layout,
    ) -> Result<Self> {
        if operand > 1 {
            return Err(invalid("complex binary backward operand must be 0 or 1"));
        }
        let common = broadcast_dims(&[left, right])?;
        if upstream.shape().dims() != common.as_slice() {
            return Err(invalid(
                "complex binary upstream shape differs from broadcast shape",
            ));
        }
        let target = if operand == 0 { left } else { right };
        if destination.shape() != target.shape() {
            return Err(invalid(
                "complex binary gradient shape differs from operand",
            ));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex binary gradient destination must be proved non-overlapping".into(),
            ));
        }
        let other = if operand == 0 { right } else { left };
        let dense = destination.shape() == upstream.shape()
            && upstream.is_contiguous()
            && destination.is_contiguous()
            && (operation != ComplexBinaryOp::Mul
                || (other.shape() == upstream.shape() && other.is_contiguous()));
        let meta = if dense {
            None
        } else {
            let left_expanded = left.broadcast_to(&common)?;
            let right_expanded = right.broadcast_to(&common)?;
            let upstream_expanded = upstream.clone();
            let target_rank = target.shape().dims().len();
            let prefix = common.len() - target_rank;
            let mut kept_dims = Vec::new();
            let mut red_dims = Vec::new();
            let mut kept_sa = Vec::new();
            let mut kept_sb = Vec::new();
            let mut kept_sdy = Vec::new();
            let mut kept_sdx = Vec::new();
            let mut red_sa = Vec::new();
            let mut red_sb = Vec::new();
            let mut red_sdy = Vec::new();
            for (axis, &dim) in common.iter().enumerate() {
                let target_dim = if axis < prefix {
                    1
                } else {
                    target.shape().dims()[axis - prefix]
                };
                let reduced = axis < prefix || (target_dim == 1 && dim != 1);
                if reduced {
                    red_dims.push(dim as u64);
                    red_sa.push(left_expanded.strides()[axis] as i64);
                    red_sb.push(right_expanded.strides()[axis] as i64);
                    red_sdy.push(upstream_expanded.strides()[axis] as i64);
                } else {
                    kept_dims.push(dim as u64);
                    kept_sa.push(left_expanded.strides()[axis] as i64);
                    kept_sb.push(right_expanded.strides()[axis] as i64);
                    kept_sdy.push(upstream_expanded.strides()[axis] as i64);
                    let target_axis = axis - prefix;
                    kept_sdx.push(destination.strides()[target_axis] as i64);
                }
            }
            Some(ComplexBwdMeta::new(
                cuda, &kept_dims, &kept_sa, &kept_sb, &kept_sdy, &kept_sdx, &red_dims, &red_sa,
                &red_sb, &red_sdy,
            )?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            operation,
            operand,
            left: left.clone(),
            right: right.clone(),
            upstream: upstream.clone(),
            destination: destination.clone(),
            meta,
        })
    }
    pub fn input_required(&self) -> bool {
        self.operation == ComplexBinaryOp::Mul
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta
            .as_ref()
            .map_or(0, ComplexBwdMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        left: &DeviceComplex64Tensor,
        right: &DeviceComplex64Tensor,
        upstream: &DeviceComplex64Tensor,
        destination: &mut DeviceComplex64Tensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.run_operand(Some(left), Some(right), upstream, destination, mode)
    }

    pub fn operand(&self) -> usize {
        self.operand
    }

    /// Only multiplication requires an input, the operand opposite the gradient target.
    pub fn run_operand(
        &self,
        left: Option<&DeviceComplex64Tensor>,
        right: Option<&DeviceComplex64Tensor>,
        upstream: &DeviceComplex64Tensor,
        destination: &mut DeviceComplex64Tensor,
        mode: GradientMode,
    ) -> Result<()> {
        if let Some(t) = left {
            self.cuda.owns_complex64(t)?;
            self.left.validate_storage(t.shape().len())?;
        }
        if let Some(t) = right {
            self.cuda.owns_complex64(t)?;
            self.right.validate_storage(t.shape().len())?;
        }
        if self.input_required() && (if self.operand == 0 { right } else { left }).is_none() {
            return Err(invalid(
                "complex multiply gradient requires the opposite operand",
            ));
        }
        self.cuda.owns_complex64(upstream)?;
        self.cuda.owns_complex64(destination)?;
        self.upstream.validate_storage(upstream.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        let accumulate = i32::from(mode == GradientMode::Accumulate);
        // SAFETY: validated sessions/layouts and an exclusive output.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_binary_bwd(
                    self.cuda.session.ptr(),
                    self.operation as i32,
                    self.operand as i32,
                    self.destination.shape().len() as u64,
                    left.map_or(std::ptr::null(), |t| offset_complex_read(t, &self.left)),
                    right.map_or(std::ptr::null(), |t| offset_complex_read(t, &self.right)),
                    offset_complex_read(upstream, &self.upstream),
                    offset_complex_write(destination, &self.destination),
                    accumulate,
                ),
                Some(meta) => fa_cuda_complex_binary_bwd_broadcast(
                    self.cuda.session.ptr(),
                    self.operation as i32,
                    self.operand as i32,
                    meta.ptr(),
                    self.left.offset() as i64,
                    self.right.offset() as i64,
                    self.upstream.offset() as i64,
                    self.destination.offset() as i64,
                    left.map_or(std::ptr::null(), |t| t.read().cast()),
                    right.map_or(std::ptr::null(), |t| t.read().cast()),
                    upstream.read().cast(),
                    destination.write().cast(),
                    accumulate,
                ),
            }
        })
    }
}

/// Prepared epsilon-stabilized CUDA Complex64 magnitude.
pub struct ComplexAbsPlan {
    cuda: Cuda,
    source: Layout,
    destination: Layout,
    eps: f32,
    meta: Option<ComplexMeta>,
}

impl ComplexAbsPlan {
    pub fn new(cuda: &Cuda, source: &Layout, destination: &Layout, eps: f32) -> Result<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "complex magnitude epsilon must be finite and nonnegative",
            ));
        }
        if source.shape() != destination.shape() {
            return Err(invalid("complex magnitude shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex magnitude destination must be proved non-overlapping".into(),
            ));
        }
        let meta = if source.is_contiguous() && destination.is_contiguous() {
            None
        } else {
            Some(ComplexMeta::new(cuda, &[source, destination])?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            source: source.clone(),
            destination: destination.clone(),
            eps,
            meta,
        })
    }
    pub fn epsilon(&self) -> f32 {
        self.eps
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta.as_ref().map_or(0, ComplexMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        source: &DeviceComplex64Tensor,
        destination: &mut DeviceTensor,
    ) -> Result<()> {
        self.cuda.owns_complex64(source)?;
        self.cuda.owns(destination)?;
        self.source.validate_storage(source.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        // SAFETY: validated ownership/layout and exclusive output.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_abs_fwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    self.eps,
                    offset_complex_read(source, &self.source),
                    offset_f32_write(destination, &self.destination),
                ),
                Some(meta) => fa_cuda_complex_abs_strided_fwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    self.eps,
                    meta.ptr(),
                    self.source.offset() as i64,
                    self.destination.offset() as i64,
                    source.read().cast(),
                    destination.write(),
                ),
            }
        })
    }
}

/// Local CUDA VJP for epsilon-stabilized complex magnitude.
pub struct ComplexAbsBackward {
    cuda: Cuda,
    source: Layout,
    upstream: Layout,
    destination: Layout,
    eps: f32,
    meta: Option<ComplexMeta>,
}

impl ComplexAbsBackward {
    pub fn new(
        cuda: &Cuda,
        source: &Layout,
        upstream: &Layout,
        destination: &Layout,
        eps: f32,
    ) -> Result<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "complex magnitude epsilon must be finite and nonnegative",
            ));
        }
        if source.shape() != upstream.shape() || source.shape() != destination.shape() {
            return Err(invalid("complex magnitude gradient shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "complex magnitude gradient destination must be proved non-overlapping".into(),
            ));
        }
        let meta =
            if source.is_contiguous() && upstream.is_contiguous() && destination.is_contiguous() {
                None
            } else {
                Some(ComplexMeta::new(cuda, &[source, upstream, destination])?)
            };
        Ok(Self {
            cuda: cuda.clone(),
            source: source.clone(),
            upstream: upstream.clone(),
            destination: destination.clone(),
            eps,
            meta,
        })
    }
    pub fn input_required(&self) -> bool {
        true
    }
    pub fn workspace_bytes(&self) -> usize {
        self.meta.as_ref().map_or(0, ComplexMeta::workspace_bytes)
    }
    pub fn run(
        &self,
        source: &DeviceComplex64Tensor,
        upstream: &DeviceTensor,
        destination: &mut DeviceComplex64Tensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_complex64(source)?;
        self.cuda.owns(upstream)?;
        self.cuda.owns_complex64(destination)?;
        self.source.validate_storage(source.shape().len())?;
        self.upstream.validate_storage(upstream.shape().len())?;
        self.destination
            .validate_storage(destination.shape().len())?;
        if self.destination.shape().is_empty() {
            return Ok(());
        }
        let accumulate = i32::from(mode == GradientMode::Accumulate);
        // SAFETY: validated ownership/layout and exclusive output.
        check(unsafe {
            match &self.meta {
                None => fa_cuda_complex_abs_bwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    self.eps,
                    offset_complex_read(source, &self.source),
                    offset_f32_read(upstream, &self.upstream),
                    offset_complex_write(destination, &self.destination),
                    accumulate,
                ),
                Some(meta) => fa_cuda_complex_abs_strided_bwd(
                    self.cuda.session.ptr(),
                    self.destination.shape().len() as u64,
                    self.eps,
                    meta.ptr(),
                    self.source.offset() as i64,
                    self.upstream.offset() as i64,
                    self.destination.offset() as i64,
                    source.read().cast(),
                    upstream.read(),
                    destination.write().cast(),
                    accumulate,
                ),
            }
        })
    }
}

const _: () = assert!(std::mem::size_of::<ComplexBinaryOp>() == 4);
const _: () = assert!(DType::Complex64.byte_size() == 8);
