//! Prepared Intel CPU oneDNN primitives: inference `Conv1d`/`Conv2d` (FP32) plus
//! runtime ISA / BF16 query, reusable BF16/F32 `Matmul`/`Bmm`, and trainable BF16 `Conv1d`/`Conv2d`.
use crate::{
    Activation, Bf16Tensor, Conv1dSpec, ConvTranspose1dSpec, DType, Layout, Result, Tensor,
    TypedView, TypedViewMut,
    error::{int, invalid, native},
    spec::ConvDims,
};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::NonNull,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaOnednnMatmulDesc {
    pub batch: i64,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub sa_b: i64,
    pub sa_m: i64,
    pub sa_k: i64,
    pub sb_b: i64,
    pub sb_k: i64,
    pub sb_n: i64,
    pub sc_b: i64,
    pub sc_m: i64,
    pub sc_n: i64,
    pub a_dtype: i32,
    pub b_dtype: i32,
    pub c_dtype: i32,
    pub accumulate: i32,
    pub threads: i32,
}

unsafe extern "C" {
    fn fa_onednn_bf16_support() -> i32;
    fn fa_onednn_cpu_isa_name() -> *const c_char;
    fn fa_onednn_matmul_create(desc: *const FaOnednnMatmulDesc, out: *mut *mut c_void) -> i32;
    fn fa_onednn_matmul_run(
        plan: *mut c_void,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    ) -> i32;
    fn fa_onednn_matmul_info(
        plan: *mut c_void,
        workspace: *mut usize,
        implementation: *mut *const c_char,
    );
    fn fa_onednn_matmul_destroy(plan: *mut c_void);
    fn fa_onednn_bf16_conv1d_create(
        dims: ConvDims,
        transposed: i32,
        output_padding: i32,
        kind: i32,
        has_bias: i32,
        threads: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_onednn_bf16_conv2d_create(
        dims: crate::conv2d::Conv2dDims,
        kind: i32,
        has_bias: i32,
        threads: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_onednn_bf16_conv_run(
        plan: *mut c_void,
        a: *const u16,
        b: *const u16,
        bias: *const u16,
        out: *mut u16,
    ) -> i32;
    fn fa_onednn_bf16_conv_info(
        plan: *mut c_void,
        workspace: *mut usize,
        implementation: *mut *const c_char,
    );
    fn fa_onednn_bf16_conv_destroy(plan: *mut c_void);
    fn fa_onednn_conv2d_create(
        dims: crate::conv2d::Conv2dDims,
        weights: *const f32,
        bias: *const f32,
        relu: i32,
        threads: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_onednn_conv_create(
        dims: ConvDims,
        weights: *const f32,
        bias: *const f32,
        relu: i32,
        threads: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_onednn_conv_run(plan: *mut c_void, input: *const f32, output: *mut f32) -> i32;
    fn fa_onednn_conv_info(
        plan: *mut c_void,
        workspace: *mut usize,
        weights: *mut usize,
        implementation: *mut *const c_char,
    );
    fn fa_onednn_conv_destroy(plan: *mut c_void);
}

/// Immutable NCHW forward/transposed 2D inference convolution with vendor packing.
pub struct Conv2d {
    ptr: NonNull<c_void>,
    spec: crate::Conv2dSpec,
    output: [usize; 4],
    workspace: usize,
    parameters: usize,
    implementation: String,
    padded: Option<Tensor>,
}
impl Conv2d {
    pub fn new(
        spec: crate::Conv2dSpec,
        weights: &Tensor,
        bias: Option<&Tensor>,
        activation: Activation,
        threads: u16,
    ) -> Result<Self> {
        spec.check_weights(weights, bias)?;
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        let mut dims = spec.native_dims()?;
        let mut padded = None;
        if spec.transposed
            && spec
                .output_padding
                .iter()
                .zip(spec.stride)
                .any(|(&p, s)| p >= s)
        {
            // Vendor deconvolution requires output padding below stride. Extend the
            // source with zeros so larger dilation-valid output padding has the same sum.
            let h = spec.input[0]
                .checked_add(spec.output_padding[0] / spec.stride[0])
                .ok_or_else(|| invalid("extended transpose input overflows"))?;
            let w = spec.input[1]
                .checked_add(spec.output_padding[1] / spec.stride[1])
                .ok_or_else(|| invalid("extended transpose input overflows"))?;
            dims.ih = int(h)?;
            dims.iw = int(w)?;
            dims.oph = (spec.output_padding[0] % spec.stride[0]) as i32;
            dims.opw = (spec.output_padding[1] % spec.stride[1]) as i32;
            padded = Some(Tensor::zeros([spec.batch, spec.in_channels, h, w])?);
        }
        let mut ptr = std::ptr::null_mut();
        native(
            "oneDNN",
            // SAFETY: exact parameter shapes, nonzero threads and geometry are checked;
            // native packing is synchronous and no C++ exception crosses this boundary.
            unsafe {
                fa_onednn_conv2d_create(
                    dims,
                    weights.data().as_ptr(),
                    bias.map_or(std::ptr::null(), |b| b.data().as_ptr()),
                    i32::from(activation == Activation::Relu),
                    threads.into(),
                    &mut ptr,
                )
            }
            .into(),
        )?;
        let ptr = NonNull::new(ptr).ok_or_else(|| invalid("oneDNN returned a null plan"))?;
        let (mut workspace, mut parameters, mut name) = (0, 0, std::ptr::null());
        // SAFETY: one successful, live plan and writable metadata pointers; name stays plan-owned.
        unsafe { fa_onednn_conv_info(ptr.as_ptr(), &mut workspace, &mut parameters, &mut name) };
        // SAFETY: native returns a valid NUL-terminated implementation name.
        let implementation = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            ptr,
            spec,
            output: spec.output_shape()?,
            workspace,
            parameters,
            implementation,
            padded,
        })
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace + self.padded.as_ref().map_or(0, |p| p.shape().len() * 4)
    }
    pub fn parameter_bytes(&self) -> usize {
        self.parameters
    }
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    pub fn run(&mut self, x: &Tensor, out: &mut Tensor) -> Result<()> {
        x.shape().expect(&self.spec.input_shape())?;
        out.shape().expect(&self.output)?;
        let input = if let Some(padded) = &mut self.padded {
            let width = padded.shape().dims()[3];
            let height = padded.shape().dims()[2];
            padded.data_mut().fill(0.0);
            for image in 0..self.spec.batch * self.spec.in_channels {
                for row in 0..self.spec.input[0] {
                    padded.data_mut()[(image * height + row) * width..][..self.spec.input[1]]
                        .copy_from_slice(
                            &x.data()[(image * self.spec.input[0] + row) * self.spec.input[1]..]
                                [..self.spec.input[1]],
                        );
                }
            }
            padded.data().as_ptr()
        } else {
            x.data().as_ptr()
        };
        // SAFETY: exact NCHW buffers and exclusive output; native completes CPU execution before return.
        native(
            "oneDNN",
            unsafe { fa_onednn_conv_run(self.ptr.as_ptr(), input, out.data_mut().as_mut_ptr()) }
                .into(),
        )
    }
}
impl Drop for Conv2d {
    fn drop(&mut self) {
        // SAFETY: this plan has one owner and all CPU operations completed before return.
        unsafe { fa_onednn_conv_destroy(self.ptr.as_ptr()) }
    }
}

/// Immutable parameter snapshot. Updates to source weights require constructing a new plan.
/// Input/output remain NCL; any vendor layout reorders are included in `run`.
pub struct Conv1d {
    ptr: NonNull<c_void>,
    spec: Conv1dSpec,
    output_len: usize,
    workspace_bytes: usize,
    parameter_bytes: usize,
    implementation: String,
}
impl Conv1d {
    pub fn new(
        spec: Conv1dSpec,
        weights: &Tensor,
        bias: Option<&Tensor>,
        activation: Activation,
        threads: u16,
    ) -> Result<Self> {
        let dims = spec.native_dims()?;
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        weights.shape().expect(&spec.weight_shape())?;
        if let Some(bias) = bias {
            bias.shape().expect(&[spec.out_channels])?;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: validated geometry and exact parameter shapes; native copies/reorders
        // parameters synchronously and catches every exception at the C ABI boundary.
        let status = unsafe {
            fa_onednn_conv_create(
                dims,
                weights.data().as_ptr(),
                bias.map_or(std::ptr::null(), |b| b.data().as_ptr()),
                i32::from(activation == Activation::Relu),
                int(threads.into())?,
                &mut ptr,
            )
        };
        native("oneDNN", status.into())?;
        let ptr = NonNull::new(ptr).ok_or_else(|| invalid("oneDNN returned a null plan"))?;
        let (mut workspace_bytes, mut parameter_bytes, mut implementation) =
            (0, 0, std::ptr::null());
        // SAFETY: live, exclusively owned plan and valid output pointers. The returned
        // implementation string is retained by the native primitive descriptor.
        unsafe {
            fa_onednn_conv_info(
                ptr.as_ptr(),
                &mut workspace_bytes,
                &mut parameter_bytes,
                &mut implementation,
            )
        };
        // SAFETY: oneDNN's implementation query returns a NUL-terminated string.
        let implementation = unsafe { CStr::from_ptr(implementation) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            ptr,
            spec,
            output_len: dims.output_len as usize,
            workspace_bytes,
            parameter_bytes,
            implementation,
        })
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    pub fn parameter_bytes(&self) -> usize {
        self.parameter_bytes
    }
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    pub fn run(&mut self, x: &Tensor, out: &mut Tensor) -> Result<()> {
        x.shape().expect(&self.spec.input_shape())?;
        out.shape()
            .expect(&[self.spec.batch, self.spec.out_channels, self.output_len])?;
        // SAFETY: exact buffer shapes match the prepared plan; output is exclusive and
        // the native CPU stream completes before borrowed buffers can expire.
        let status = unsafe {
            fa_onednn_conv_run(
                self.ptr.as_ptr(),
                x.data().as_ptr(),
                out.data_mut().as_mut_ptr(),
            )
        };
        native("oneDNN", status.into())
    }
}
impl Drop for Conv1d {
    fn drop(&mut self) {
        // SAFETY: one successful native allocation has exactly one Rust owner.
        unsafe { fa_onednn_conv_destroy(self.ptr.as_ptr()) }
    }
}

const DNNL_UNIMPLEMENTED: i32 = 3;

/// Effective CPU BF16 acceleration tier reported by oneDNN (`dnnl_get_effective_cpu_isa`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bf16Support {
    None = 0,
    Avx512Emulated = 1,
    Avx2Vnni2 = 2,
    Avx512Bf16 = 3,
    AmxBf16 = 4,
}

/// Query effective CPU BF16 hardware/ISA support tier at runtime.
pub fn bf16_support() -> Bf16Support {
    // SAFETY: pure C query with no mutable global state or preconditions.
    match unsafe { fa_onednn_bf16_support() } {
        4 => Bf16Support::AmxBf16,
        3 => Bf16Support::Avx512Bf16,
        2 => Bf16Support::Avx2Vnni2,
        1 => Bf16Support::Avx512Emulated,
        _ => Bf16Support::None,
    }
}

/// Query effective oneDNN CPU ISA name (respecting `ONEDNN_MAX_CPU_ISA`).
pub fn effective_cpu_isa() -> &'static str {
    // SAFETY: native returns a pointer to a static NUL-terminated ASCII literal.
    let ptr = unsafe { fa_onednn_cpu_isa_name() };
    if ptr.is_null() {
        return "unknown";
    }
    // SAFETY: static lifetime NUL-terminated UTF-8 literal.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("unknown")
}

fn onednn_dtype_code(dt: DType) -> Result<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        _ => Err(invalid("oneDNN matmul supports F32 and Bf16 only")),
    }
}

fn collapse_contiguous_batch(dims: &[usize], strides: &[isize]) -> Option<(i64, i64)> {
    if dims.is_empty() {
        return Some((1, 0));
    }
    let mut batch: i64 = 1;
    for &d in dims {
        batch = batch.checked_mul(i64::try_from(d).ok()?)?;
    }
    if batch == 1 {
        let last = strides[dims.len() - 1];
        return (last >= 0).then_some((1, last as i64));
    }
    if dims.len() == 1 {
        let s = strides[0];
        return (s > 0).then_some((batch, s as i64));
    }
    let inner_stride = strides[dims.len() - 1];
    if inner_stride <= 0 {
        return None;
    }
    let mut expected = inner_stride;
    for axis in (0..dims.len() - 1).rev() {
        let d = dims[axis + 1] as isize;
        expected = expected.checked_mul(d)?;
        if dims[axis] > 1 && strides[axis] != expected {
            return None;
        }
    }
    Some((batch, inner_stride as i64))
}

impl FaOnednnMatmulDesc {
    /// Build a matrix multiplication descriptor for `2D` or broadcast/contiguous-batch `>= 3D`
    /// layouts, returning `Ok(None)` if strides cannot be represented directly in oneDNN.
    #[allow(clippy::too_many_arguments)]
    pub fn for_layouts(
        a: &Layout,
        b: &Layout,
        c: &Layout,
        a_dtype: DType,
        b_dtype: DType,
        c_dtype: DType,
        accumulate: bool,
        threads: u16,
    ) -> Result<Option<Self>> {
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        let rank = c.shape().dims().len();
        if rank < 2 || a.shape().dims().len() != rank || b.shape().dims().len() != rank {
            return Ok(None);
        }
        let ad = a.shape().dims();
        let bd = b.shape().dims();
        let cd = c.shape().dims();
        let (m, k) = (ad[rank - 2], ad[rank - 1]);
        let (bk, n) = (bd[rank - 2], bd[rank - 1]);
        if k != bk || cd[rank - 2] != m || cd[rank - 1] != n {
            return Err(invalid("matmul layout dimensions do not match"));
        }
        if m == 0 || n == 0 || k == 0 || cd.contains(&0) {
            return Ok(None);
        }
        let Some((batch, sc_b)) =
            collapse_contiguous_batch(&cd[..rank - 2], &c.strides()[..rank - 2])
        else {
            return Ok(None);
        };
        let Some((ab, sa_b_raw)) =
            collapse_contiguous_batch(&ad[..rank - 2], &a.strides()[..rank - 2])
        else {
            return Ok(None);
        };
        let Some((bb, sb_b_raw)) =
            collapse_contiguous_batch(&bd[..rank - 2], &b.strides()[..rank - 2])
        else {
            return Ok(None);
        };
        if (ab != batch && ab != 1) || (bb != batch && bb != 1) {
            return Ok(None);
        }
        let astr = a.strides();
        let bstr = b.strides();
        let cstr = c.strides();
        let sa_m = astr[rank - 2] as i64;
        let sa_k = astr[rank - 1] as i64;
        let sb_k = bstr[rank - 2] as i64;
        let sb_n = bstr[rank - 1] as i64;
        let sc_m = cstr[rank - 2] as i64;
        let sc_n = cstr[rank - 1] as i64;
        if [sa_m, sa_k, sb_k, sb_n, sc_m, sc_n].iter().any(|&s| s < 0)
            || (m > 1 && (sa_m == 0 || sc_m == 0))
            || (k > 1 && (sa_k == 0 || sb_k == 0))
            || (n > 1 && (sb_n == 0 || sc_n == 0))
        {
            return Ok(None);
        }
        if (batch > 1 && !c.is_contiguous() && sc_b == 0) || !layout_distinct_output(cd, cstr) {
            // Keep output distinctness guaranteed before handing off to oneDNN.
            return Ok(None);
        }
        let sa_b = if ab == 1 && batch > 1 { 0 } else { sa_b_raw };
        let sb_b = if bb == 1 && batch > 1 { 0 } else { sb_b_raw };
        Ok(Some(Self {
            batch,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            sa_b,
            sa_m,
            sa_k,
            sb_b,
            sb_k,
            sb_n,
            sc_b,
            sc_m,
            sc_n,
            a_dtype: onednn_dtype_code(a_dtype)?,
            b_dtype: onednn_dtype_code(b_dtype)?,
            c_dtype: onednn_dtype_code(c_dtype)?,
            accumulate: i32::from(accumulate),
            threads: i32::from(threads),
        }))
    }
}

fn layout_distinct_output(dims: &[usize], strides: &[isize]) -> bool {
    if strides.iter().any(|&s| s < 0) {
        return false;
    }
    // Single-axis and contiguous tensors are trivially non-overlapping; sort positive non-unit
    // dimensions by stride to confirm strictly disjoint addresses.
    let mut pairs: Vec<(usize, usize)> = dims
        .iter()
        .zip(strides)
        .filter(|&(d, _)| *d > 1)
        .map(|(&d, &s)| (s as usize, d))
        .collect();
    pairs.sort_unstable();
    let mut extent = 1usize;
    for (stride, dim) in pairs {
        if stride < extent {
            return false;
        }
        extent = match stride.checked_mul(dim) {
            Some(v) => v,
            None => return false,
        };
    }
    true
}

/// Reusable oneDNN `Matmul` / `Bmm` execution plan supporting `Bf16` and `F32` operands with
/// optional post-op accumulation (`C = A @ B + C`).
pub struct Bf16Matmul {
    ptr: NonNull<c_void>,
    desc: FaOnednnMatmulDesc,
    workspace_bytes: usize,
    implementation: String,
}

impl Bf16Matmul {
    pub fn try_new(desc: &FaOnednnMatmulDesc) -> Result<Option<Self>> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: descriptor is plain-old-data with validated lifetime across synchronous call.
        let status = unsafe { fa_onednn_matmul_create(desc, &mut ptr) };
        if status == DNNL_UNIMPLEMENTED {
            return Ok(None);
        }
        native("oneDNN", status.into())?;
        let ptr = NonNull::new(ptr).ok_or_else(|| invalid("oneDNN returned a null matmul plan"))?;
        let (mut workspace_bytes, mut impl_ptr) = (0usize, std::ptr::null());
        // SAFETY: live exclusively owned plan and valid output metadata pointers.
        unsafe { fa_onednn_matmul_info(ptr.as_ptr(), &mut workspace_bytes, &mut impl_ptr) };
        let implementation = if impl_ptr.is_null() {
            String::new()
        } else {
            // SAFETY: native retains static/descriptor-owned NUL-terminated string.
            unsafe { CStr::from_ptr(impl_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Some(Self {
            ptr,
            desc: *desc,
            workspace_bytes,
            implementation,
        }))
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn implementation(&self) -> &str {
        &self.implementation
    }

    /// Execute prepared matmul over typed views whose geometry, dtypes, and strides match `desc`.
    pub fn run_views(
        &mut self,
        a: &TypedView<'_>,
        b: &TypedView<'_>,
        c: &mut TypedViewMut<'_>,
    ) -> Result<()> {
        let runtime_desc = FaOnednnMatmulDesc::for_layouts(
            a.layout(),
            b.layout(),
            c.layout(),
            a.dtype(),
            b.dtype(),
            c.dtype(),
            self.desc.accumulate != 0,
            u16::try_from(self.desc.threads).map_err(|_| invalid("invalid thread count"))?,
        )?
        .ok_or_else(|| invalid("matmul view geometry differs from prepared oneDNN plan"))?;
        if runtime_desc != self.desc {
            return Err(invalid(
                "matmul view shapes/strides/dtypes differ from prepared oneDNN plan",
            ));
        }
        let a_ptr = match a {
            TypedView::F32(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `TensorView`.
                unsafe { v.data.as_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            TypedView::Bf16(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `Bf16View`.
                unsafe { v.data.as_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            _ => return Err(invalid("oneDNN matmul requires F32 or Bf16")),
        };
        let b_ptr = match b {
            TypedView::F32(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `TensorView`.
                unsafe { v.data.as_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            TypedView::Bf16(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `Bf16View`.
                unsafe { v.data.as_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            _ => return Err(invalid("oneDNN matmul requires F32 or Bf16")),
        };
        let c_ptr = match c {
            TypedViewMut::F32(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `TensorViewMut`.
                unsafe { v.data.as_mut_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            TypedViewMut::Bf16(v) => {
                // SAFETY: `v.layout()` was validated against `v.data` when constructing `Bf16ViewMut`.
                unsafe { v.data.as_mut_ptr().add(v.layout.offset()) }.cast::<c_void>()
            }
            _ => return Err(invalid("oneDNN matmul requires F32 or Bf16")),
        };
        // SAFETY: exclusive `c_ptr`, non-overlapping `a_ptr`/`b_ptr`, matching prepared plan & offsets.
        let status = unsafe { fa_onednn_matmul_run(self.ptr.as_ptr(), a_ptr, b_ptr, c_ptr) };
        native("oneDNN", status.into())
    }

    /// Convenience contiguous BF16 execution for 2D/3D `Bf16Tensor` inputs and output.
    pub fn run_bf16(&mut self, a: &Bf16Tensor, b: &Bf16Tensor, c: &mut Bf16Tensor) -> Result<()> {
        let la = Layout::contiguous(a.shape().dims())?;
        let lb = Layout::contiguous(b.shape().dims())?;
        let lc = Layout::contiguous(c.shape().dims())?;
        let va = TypedView::Bf16(a.view(&la)?);
        let vb = TypedView::Bf16(b.view(&lb)?);
        let mut vc = TypedViewMut::Bf16(c.view_mut(&lc)?);
        self.run_views(&va, &vb, &mut vc)
    }
}

impl Drop for Bf16Matmul {
    fn drop(&mut self) {
        // SAFETY: one successful native allocation has exactly one Rust owner.
        unsafe { fa_onednn_matmul_destroy(self.ptr.as_ptr()) }
    }
}

/// Propagation kind for trainable BF16 oneDNN convolutions.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainConvKind {
    Forward = 0,
    BackwardData = 1,
    BackwardWeights = 2,
}

fn train_conv_shapes_1d(
    input_shape: [usize; 3],
    weight_shape: [usize; 3],
    output_shape: [usize; 3],
    out_channels: usize,
    kind: TrainConvKind,
    has_bias: bool,
) -> ([usize; 3], [usize; 3], [usize; 3], Option<usize>) {
    match kind {
        TrainConvKind::Forward => (
            input_shape,
            weight_shape,
            output_shape,
            has_bias.then_some(out_channels),
        ),
        TrainConvKind::BackwardData => (output_shape, weight_shape, input_shape, None),
        TrainConvKind::BackwardWeights => (input_shape, output_shape, weight_shape, None),
    }
}

fn train_conv_shapes_2d(
    input_shape: [usize; 4],
    weight_shape: [usize; 4],
    output_shape: [usize; 4],
    out_channels: usize,
    kind: TrainConvKind,
    has_bias: bool,
) -> ([usize; 4], [usize; 4], [usize; 4], Option<usize>) {
    match kind {
        TrainConvKind::Forward => (
            input_shape,
            weight_shape,
            output_shape,
            has_bias.then_some(out_channels),
        ),
        TrainConvKind::BackwardData => (output_shape, weight_shape, input_shape, None),
        TrainConvKind::BackwardWeights => (input_shape, output_shape, weight_shape, None),
    }
}

/// Reusable trainable BF16 1D convolution / transposed convolution plan (overwrite semantics).
pub struct Bf16Conv1d {
    ptr: NonNull<c_void>,
    a_shape: [usize; 3],
    b_shape: [usize; 3],
    out_shape: [usize; 3],
    bias_len: Option<usize>,
    workspace_bytes: usize,
    implementation: String,
}

impl Bf16Conv1d {
    pub fn try_new_conv(
        spec: &Conv1dSpec,
        kind: TrainConvKind,
        has_bias: bool,
        threads: u16,
    ) -> Result<Option<Self>> {
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        if has_bias && kind != TrainConvKind::Forward {
            return Err(invalid("bias is only valid on forward convolution plans"));
        }
        let dims = spec.native_dims()?;
        let output_shape = [spec.batch, spec.out_channels, dims.output_len as usize];
        let (a_shape, b_shape, out_shape, bias_len) = train_conv_shapes_1d(
            spec.input_shape(),
            spec.weight_shape(),
            output_shape,
            spec.out_channels,
            kind,
            has_bias,
        );
        Self::from_raw_dims(
            dims, false, 0, kind, has_bias, threads, a_shape, b_shape, out_shape, bias_len,
        )
    }

    pub fn try_new_transposed(
        spec: &ConvTranspose1dSpec,
        kind: TrainConvKind,
        has_bias: bool,
        threads: u16,
    ) -> Result<Option<Self>> {
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        if has_bias && kind != TrainConvKind::Forward {
            return Err(invalid(
                "bias is only valid on forward transposed convolution plans",
            ));
        }
        let output_len = spec.output_len()?;
        if spec.output_padding >= spec.stride {
            return Ok(None);
        }
        let dims = ConvDims {
            batch: int(spec.batch)?,
            in_channels: int(spec.in_channels)?,
            out_channels: int(spec.out_channels)?,
            input_len: int(spec.input_len)?,
            kernel: int(spec.kernel)?,
            stride: int(spec.stride)?,
            padding: int(spec.padding)?,
            dilation: int(spec.dilation)?,
            groups: int(spec.groups)?,
            output_len: int(output_len)?,
        };
        let output_shape = [spec.batch, spec.out_channels, output_len];
        let (a_shape, b_shape, out_shape, bias_len) = train_conv_shapes_1d(
            spec.input_shape(),
            spec.weight_shape(),
            output_shape,
            spec.out_channels,
            kind,
            has_bias,
        );
        Self::from_raw_dims(
            dims,
            true,
            int(spec.output_padding)?,
            kind,
            has_bias,
            threads,
            a_shape,
            b_shape,
            out_shape,
            bias_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_raw_dims(
        dims: ConvDims,
        transposed: bool,
        output_padding: i32,
        kind: TrainConvKind,
        has_bias: bool,
        threads: u16,
        a_shape: [usize; 3],
        b_shape: [usize; 3],
        out_shape: [usize; 3],
        bias_len: Option<usize>,
    ) -> Result<Option<Self>> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: validated geometry, nonzero thread count, and enum discriminant values.
        let status = unsafe {
            fa_onednn_bf16_conv1d_create(
                dims,
                i32::from(transposed),
                output_padding,
                kind as i32,
                i32::from(has_bias),
                i32::from(threads),
                &mut ptr,
            )
        };
        if status == DNNL_UNIMPLEMENTED {
            return Ok(None);
        }
        native("oneDNN", status.into())?;
        let ptr =
            NonNull::new(ptr).ok_or_else(|| invalid("oneDNN returned a null bf16 conv1d plan"))?;
        let (mut workspace_bytes, mut impl_ptr) = (0usize, std::ptr::null());
        // SAFETY: live exclusively owned plan and valid output pointers.
        unsafe { fa_onednn_bf16_conv_info(ptr.as_ptr(), &mut workspace_bytes, &mut impl_ptr) };
        let implementation = if impl_ptr.is_null() {
            String::new()
        } else {
            // SAFETY: static/descriptor-owned NUL-terminated UTF-8 string.
            unsafe { CStr::from_ptr(impl_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Some(Self {
            ptr,
            a_shape,
            b_shape,
            out_shape,
            bias_len,
            workspace_bytes,
            implementation,
        }))
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn implementation(&self) -> &str {
        &self.implementation
    }

    pub fn run(
        &mut self,
        a: &Bf16Tensor,
        b: &Bf16Tensor,
        bias: Option<&Bf16Tensor>,
        out: &mut Bf16Tensor,
    ) -> Result<()> {
        a.shape().expect(&self.a_shape)?;
        b.shape().expect(&self.b_shape)?;
        out.shape().expect(&self.out_shape)?;
        let bias_ptr = match (self.bias_len, bias) {
            (Some(len), Some(t)) => {
                t.shape().expect(&[len])?;
                t.bits().as_ptr()
            }
            (None, None) => std::ptr::null(),
            _ => {
                return Err(invalid(
                    "bf16 conv1d bias presence differs from prepared plan",
                ));
            }
        };
        // SAFETY: exact contiguous BF16 tensor shapes validated; exclusive output buffer; synchronous run.
        let status = unsafe {
            fa_onednn_bf16_conv_run(
                self.ptr.as_ptr(),
                a.bits().as_ptr(),
                b.bits().as_ptr(),
                bias_ptr,
                out.bits_mut().as_mut_ptr(),
            )
        };
        native("oneDNN", status.into())
    }
}

impl Drop for Bf16Conv1d {
    fn drop(&mut self) {
        // SAFETY: one successful native allocation has exactly one Rust owner.
        unsafe { fa_onednn_bf16_conv_destroy(self.ptr.as_ptr()) }
    }
}

/// Reusable trainable BF16 2D convolution / transposed convolution plan (overwrite semantics).
pub struct Bf16Conv2d {
    ptr: NonNull<c_void>,
    a_shape: [usize; 4],
    b_shape: [usize; 4],
    out_shape: [usize; 4],
    bias_len: Option<usize>,
    workspace_bytes: usize,
    implementation: String,
}

impl Bf16Conv2d {
    pub fn try_new(
        spec: &crate::Conv2dSpec,
        kind: TrainConvKind,
        has_bias: bool,
        threads: u16,
    ) -> Result<Option<Self>> {
        if threads == 0 {
            return Err(invalid("thread count must be positive"));
        }
        if has_bias && kind != TrainConvKind::Forward {
            return Err(invalid(
                "bias is only valid on forward 2D convolution plans",
            ));
        }
        if spec.transposed
            && spec
                .output_padding
                .iter()
                .zip(spec.stride)
                .any(|(&p, s)| p >= s)
        {
            return Ok(None);
        }
        let dims = spec.native_dims()?;
        let output_shape = spec.output_shape()?;
        let (a_shape, b_shape, out_shape, bias_len) = train_conv_shapes_2d(
            spec.input_shape(),
            spec.weight_shape(),
            output_shape,
            spec.out_channels,
            kind,
            has_bias,
        );
        let mut ptr = std::ptr::null_mut();
        // SAFETY: validated geometry, nonzero thread count, and enum discriminant values.
        let status = unsafe {
            fa_onednn_bf16_conv2d_create(
                dims,
                kind as i32,
                i32::from(has_bias),
                i32::from(threads),
                &mut ptr,
            )
        };
        if status == DNNL_UNIMPLEMENTED {
            return Ok(None);
        }
        native("oneDNN", status.into())?;
        let ptr =
            NonNull::new(ptr).ok_or_else(|| invalid("oneDNN returned a null bf16 conv2d plan"))?;
        let (mut workspace_bytes, mut impl_ptr) = (0usize, std::ptr::null());
        // SAFETY: live exclusively owned plan and valid output pointers.
        unsafe { fa_onednn_bf16_conv_info(ptr.as_ptr(), &mut workspace_bytes, &mut impl_ptr) };
        let implementation = if impl_ptr.is_null() {
            String::new()
        } else {
            // SAFETY: static/descriptor-owned NUL-terminated UTF-8 string.
            unsafe { CStr::from_ptr(impl_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Some(Self {
            ptr,
            a_shape,
            b_shape,
            out_shape,
            bias_len,
            workspace_bytes,
            implementation,
        }))
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn implementation(&self) -> &str {
        &self.implementation
    }

    pub fn run(
        &mut self,
        a: &Bf16Tensor,
        b: &Bf16Tensor,
        bias: Option<&Bf16Tensor>,
        out: &mut Bf16Tensor,
    ) -> Result<()> {
        a.shape().expect(&self.a_shape)?;
        b.shape().expect(&self.b_shape)?;
        out.shape().expect(&self.out_shape)?;
        let bias_ptr = match (self.bias_len, bias) {
            (Some(len), Some(t)) => {
                t.shape().expect(&[len])?;
                t.bits().as_ptr()
            }
            (None, None) => std::ptr::null(),
            _ => {
                return Err(invalid(
                    "bf16 conv2d bias presence differs from prepared plan",
                ));
            }
        };
        // SAFETY: exact contiguous BF16 tensor shapes validated; exclusive output buffer; synchronous run.
        let status = unsafe {
            fa_onednn_bf16_conv_run(
                self.ptr.as_ptr(),
                a.bits().as_ptr(),
                b.bits().as_ptr(),
                bias_ptr,
                out.bits_mut().as_mut_ptr(),
            )
        };
        native("oneDNN", status.into())
    }
}

impl Drop for Bf16Conv2d {
    fn drop(&mut self) {
        // SAFETY: one successful native allocation has exactly one Rust owner.
        unsafe { fa_onednn_bf16_conv_destroy(self.ptr.as_ptr()) }
    }
}
