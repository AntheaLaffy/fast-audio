//! Prepared cuDNN v9 Backend Graph Tensor Core `Conv1d`/`Conv2d` and `ConvTranspose1d`/`ConvTranspose2d`
//! plans supporting `BF16` (`sm_80+`), `FP16` (`sm_70+`), and `TF32` (`sm_80+`) across forward, `dX`, and `dW`,
//! both `NCHW`/`NCL` and Channels-Last `NHWC`/`NLC` layouts, fused inference Bias+Activation epilogues,
//! determinism filtering, and bounded workspaces.

use super::{ConvolutionPolicy, Cuda, CudnnConvolutionInfo, DeviceTypedTensor, check, nonnull};
use crate::{
    Conv1dSpec, Conv2dSpec, ConvTranspose1dSpec, DType, Error, GradientMode, Layout,
    PrecisionPolicy, Result,
    error::{int, invalid},
};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::NonNull,
};

/// Physical memory layout of convolution activations or weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ConvLayout {
    /// Contiguous `[N, C, H, W]` / `[N, C, L]` (weights `[K, C/G, Kh, Kw]`).
    #[default]
    Nchw = 0,
    /// Channels-last `[N, H, W, C]` / `[N, L, C]` (weights `[K, Kh, Kw, C/G]`), optimal for Tensor Cores.
    Nhwc = 1,
}

/// Fused pointwise epilogue for inference forward / transposed-forward convolutions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ConvEpilogue {
    #[default]
    None = 0,
    Bias = 1,
    Relu = 2,
    ReluBias = 3,
    Silu = 4,
    SiluBias = 5,
    Gelu = 6,
    GeluBias = 7,
}

impl ConvEpilogue {
    pub const fn has_bias(self) -> bool {
        matches!(
            self,
            Self::Bias | Self::ReluBias | Self::SiluBias | Self::GeluBias
        )
    }
}

/// Underlying cuDNN convolution graph operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ConvGraphOp {
    /// Standard convolution forward (`X, W -> Y`) or ConvTranspose `dX` (`dY, W -> dX`).
    Forward = 0,
    /// Standard convolution `dX` (`dY, W -> dX`) or ConvTranspose forward (`X, W -> Y`).
    BackwardData = 1,
    /// Standard convolution `dW` (`X, dY -> dW`) or ConvTranspose `dW` (`dY, X -> dW`).
    BackwardFilter = 2,
}

/// Complete descriptor for a prepared [`CudnnTcConvPlan`].
#[derive(Clone, Copy, Debug)]
pub struct CudnnTcConvDesc {
    pub dtype: DType,
    pub use_tf32: bool,
    pub op_kind: ConvGraphOp,
    pub io_layout: ConvLayout,
    pub weight_layout: ConvLayout,
    pub epilogue: ConvEpilogue,
    pub n: usize,
    pub c_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub c_out: usize,
    pub h_out: usize,
    pub w_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub groups: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
    pub dh: usize,
    pub dw: usize,
    pub policy: ConvolutionPolicy,
    pub workspace_limit: usize,
}

/// Default bounded workspace limit for Tensor Core cuDNN graphs (64 MiB).
pub const CUDNN_TC_DEFAULT_WORKSPACE_LIMIT: usize = 64 * 1024 * 1024;

impl CudnnTcConvDesc {
    #[allow(clippy::too_many_arguments)]
    pub fn from_conv1d(
        spec: Conv1dSpec,
        dtype: DType,
        use_tf32: bool,
        op_kind: ConvGraphOp,
        io_layout: ConvLayout,
        weight_layout: ConvLayout,
        epilogue: ConvEpilogue,
        policy: ConvolutionPolicy,
    ) -> Result<Self> {
        let out_len = spec.output_len()?;
        Ok(Self {
            dtype,
            use_tf32,
            op_kind,
            io_layout,
            weight_layout,
            epilogue,
            n: spec.batch,
            c_in: spec.in_channels,
            h_in: 1,
            w_in: spec.input_len,
            c_out: spec.out_channels,
            h_out: 1,
            w_out: out_len,
            kh: 1,
            kw: spec.kernel,
            groups: spec.groups,
            sh: 1,
            sw: spec.stride,
            ph: 0,
            pw: spec.padding,
            dh: 1,
            dw: spec.dilation,
            policy,
            workspace_limit: CUDNN_TC_DEFAULT_WORKSPACE_LIMIT,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_conv2d(
        spec: Conv2dSpec,
        dtype: DType,
        use_tf32: bool,
        op_kind: ConvGraphOp,
        io_layout: ConvLayout,
        weight_layout: ConvLayout,
        epilogue: ConvEpilogue,
        policy: ConvolutionPolicy,
    ) -> Result<Self> {
        let [_, _, oh, ow] = spec.output_shape()?;
        if spec.transposed {
            // Mathematical duality: dual_X = Y_tr [N, C_tr_out, H_out, W_out],
            // dual_W = W_tr [C_tr_in, C_tr_out/G, Kh, Kw], dual_Y = X_tr [N, C_tr_in, H_in, W_in].
            let dual_op = match op_kind {
                ConvGraphOp::Forward => ConvGraphOp::BackwardData,
                ConvGraphOp::BackwardData => ConvGraphOp::Forward,
                ConvGraphOp::BackwardFilter => ConvGraphOp::BackwardFilter,
            };
            Ok(Self {
                dtype,
                use_tf32,
                op_kind: dual_op,
                io_layout,
                weight_layout,
                epilogue,
                n: spec.batch,
                c_in: spec.out_channels,
                h_in: oh,
                w_in: ow,
                c_out: spec.in_channels,
                h_out: spec.input[0],
                w_out: spec.input[1],
                kh: spec.kernel[0],
                kw: spec.kernel[1],
                groups: spec.groups,
                sh: spec.stride[0],
                sw: spec.stride[1],
                ph: spec.padding[0],
                pw: spec.padding[1],
                dh: spec.dilation[0],
                dw: spec.dilation[1],
                policy,
                workspace_limit: CUDNN_TC_DEFAULT_WORKSPACE_LIMIT,
            })
        } else {
            Ok(Self {
                dtype,
                use_tf32,
                op_kind,
                io_layout,
                weight_layout,
                epilogue,
                n: spec.batch,
                c_in: spec.in_channels,
                h_in: spec.input[0],
                w_in: spec.input[1],
                c_out: spec.out_channels,
                h_out: oh,
                w_out: ow,
                kh: spec.kernel[0],
                kw: spec.kernel[1],
                groups: spec.groups,
                sh: spec.stride[0],
                sw: spec.stride[1],
                ph: spec.padding[0],
                pw: spec.padding[1],
                dh: spec.dilation[0],
                dw: spec.dilation[1],
                policy,
                workspace_limit: CUDNN_TC_DEFAULT_WORKSPACE_LIMIT,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_conv_transpose1d(
        spec: ConvTranspose1dSpec,
        dtype: DType,
        use_tf32: bool,
        op_kind: ConvGraphOp,
        io_layout: ConvLayout,
        weight_layout: ConvLayout,
        epilogue: ConvEpilogue,
        policy: ConvolutionPolicy,
    ) -> Result<Self> {
        let out_len = spec.output_len()?;
        let dual_op = match op_kind {
            ConvGraphOp::Forward => ConvGraphOp::BackwardData,
            ConvGraphOp::BackwardData => ConvGraphOp::Forward,
            ConvGraphOp::BackwardFilter => ConvGraphOp::BackwardFilter,
        };
        Ok(Self {
            dtype,
            use_tf32,
            op_kind: dual_op,
            io_layout,
            weight_layout,
            epilogue,
            n: spec.batch,
            c_in: spec.out_channels,
            h_in: 1,
            w_in: out_len,
            c_out: spec.in_channels,
            h_out: 1,
            w_out: spec.input_len,
            kh: 1,
            kw: spec.kernel,
            groups: spec.groups,
            sh: 1,
            sw: spec.stride,
            ph: 0,
            pw: spec.padding,
            dh: 1,
            dw: spec.dilation,
            policy,
            workspace_limit: CUDNN_TC_DEFAULT_WORKSPACE_LIMIT,
        })
    }
}

/// Detect whether a rank-3 `[N, C, L]` or rank-4 `[N, C, H, W]` layout is contiguous `NCHW`/`NCL`
/// or channels-last `NHWC`/`NLC` (zero offset).
pub(crate) fn detect_conv_layout(layout: &Layout) -> Option<ConvLayout> {
    if layout.offset() != 0 {
        return None;
    }
    if layout.is_contiguous() {
        return Some(ConvLayout::Nchw);
    }
    let dims = layout.shape().dims();
    let strides = layout.strides();
    match dims.len() {
        3 => {
            // Logical [N, C, L] stored physically as [N, L, C] => strides [L*C, 1, C] (up to dim==1).
            let (n, c, l) = (dims[0], dims[1], dims[2]);
            let ok_c = c <= 1 || strides[1] == 1;
            let ok_l = l <= 1 || strides[2] == c as isize;
            let ok_n = n <= 1 || strides[0] == (l * c) as isize;
            if ok_c && ok_l && ok_n {
                Some(ConvLayout::Nhwc)
            } else {
                None
            }
        }
        4 => {
            // Logical [N, C, H, W] stored physically as [N, H, W, C] => strides [H*W*C, 1, W*C, C].
            let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
            let ok_c = c <= 1 || strides[1] == 1;
            let ok_w = w <= 1 || strides[3] == c as isize;
            let ok_h = h <= 1 || strides[2] == (w * c) as isize;
            let ok_n = n <= 1 || strides[0] == (h * w * c) as isize;
            if ok_c && ok_w && ok_h && ok_n {
                Some(ConvLayout::Nhwc)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeTcConvSpec {
    dtype: i32,
    use_tf32: i32,
    op_kind: i32,
    io_layout: i32,
    weight_layout: i32,
    epilogue: i32,
    n: i32,
    c_in: i32,
    h_in: i32,
    w_in: i32,
    c_out: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    groups: i32,
    sh: i32,
    sw: i32,
    ph: i32,
    pw: i32,
    dh: i32,
    dw: i32,
    require_deterministic: i32,
    reserved: i32,
    workspace_limit: usize,
}

const _: () = assert!(std::mem::size_of::<NativeTcConvSpec>() == 104);
const _: () = assert!(std::mem::offset_of!(NativeTcConvSpec, workspace_limit) == 96);

#[repr(C)]
#[derive(Default)]
struct NativeConvInfo {
    workspace_bytes: usize,
    engine_index: i64,
    numerical_notes: u64,
    deterministic: i32,
    fused_epilogue: i32,
}

unsafe extern "C" {
    fn fa_cudnn_tc_conv_create(
        ctx: *mut c_void,
        spec: NativeTcConvSpec,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cudnn_tc_conv_run(
        plan: *mut c_void,
        in1: *const c_void,
        in2: *const c_void,
        bias_opt: *const c_void,
        out: *mut c_void,
        accumulate: i32,
    ) -> i32;
    fn fa_cudnn_tc_conv_info(
        plan: *mut c_void,
        info: *mut NativeConvInfo,
        implementation: *mut *const c_char,
    );
    fn fa_cudnn_tc_conv_destroy(plan: *mut c_void);
}

fn conv_dtype_code(dt: DType) -> Result<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(invalid(
            "CudnnTcConvPlan supports F32/TF32, Bf16, and F16 dtypes",
        )),
    }
}

/// Prepared cuDNN v9 Backend Graph Tensor Core convolution plan (forward, `dX`, or `dW`).
pub struct CudnnTcConvPlan {
    cuda: Cuda,
    desc: CudnnTcConvDesc,
    ptr: NonNull<c_void>,
    info: CudnnConvolutionInfo,
    implementation: String,
}

impl CudnnTcConvPlan {
    pub fn new(cuda: &Cuda, desc: CudnnTcConvDesc) -> Result<Self> {
        if desc.use_tf32 && cuda.precision_policy() == PrecisionPolicy::StrictFp32 {
            return Err(invalid(
                "TF32 cuDNN convolution plan requires PrecisionPolicy::Tf32, Bf16Mixed, or Fp16Mixed",
            ));
        }
        let native = NativeTcConvSpec {
            dtype: conv_dtype_code(desc.dtype)?,
            use_tf32: i32::from(desc.use_tf32),
            op_kind: desc.op_kind as i32,
            io_layout: desc.io_layout as i32,
            weight_layout: desc.weight_layout as i32,
            epilogue: desc.epilogue as i32,
            n: int(desc.n)?,
            c_in: int(desc.c_in)?,
            h_in: int(desc.h_in)?,
            w_in: int(desc.w_in)?,
            c_out: int(desc.c_out)?,
            h_out: int(desc.h_out)?,
            w_out: int(desc.w_out)?,
            kh: int(desc.kh)?,
            kw: int(desc.kw)?,
            groups: int(desc.groups)?,
            sh: int(desc.sh)?,
            sw: int(desc.sw)?,
            ph: int(desc.ph)?,
            pw: int(desc.pw)?,
            dh: int(desc.dh)?,
            dw: int(desc.dw)?,
            require_deterministic: desc.policy.native(),
            reserved: 0,
            workspace_limit: desc.workspace_limit,
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: asserted 104-byte ABI and live CUDA session; native validates all dims & policies.
        let status = unsafe { fa_cudnn_tc_conv_create(cuda.session.ptr(), native, &mut raw) };
        if status == -1 {
            return Err(Error::Unsupported(format!(
                "no cuDNN v9 Tensor Core convolution plan satisfies {} with workspace <= {} bytes",
                desc.policy.name(),
                desc.workspace_limit
            )));
        }
        check(status)?;
        let ptr = nonnull(raw)?;
        let mut ni = NativeConvInfo::default();
        let mut impl_ptr = std::ptr::null();
        // SAFETY: live native plan owns NUL-terminated implementation description.
        unsafe { fa_cudnn_tc_conv_info(ptr.as_ptr(), &mut ni, &mut impl_ptr) };
        // SAFETY: native plan populated `impl_ptr` with a valid static/plan-owned NUL-terminated C string.
        let implementation = unsafe { CStr::from_ptr(impl_ptr) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            cuda: cuda.clone(),
            desc,
            ptr,
            info: CudnnConvolutionInfo {
                workspace_bytes: ni.workspace_bytes,
                engine_index: ni.engine_index,
                numerical_notes: ni.numerical_notes,
                deterministic: ni.deterministic != 0,
                fused_epilogue: ni.fused_epilogue != 0,
            },
            implementation,
        })
    }

    pub fn desc(&self) -> CudnnTcConvDesc {
        self.desc
    }
    pub fn info(&self) -> CudnnConvolutionInfo {
        self.info
    }
    pub fn workspace_bytes(&self) -> usize {
        self.info.workspace_bytes
    }
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    fn expected_lens(&self) -> (usize, usize, usize, usize) {
        let d = self.desc;
        let x_len = d.n * d.c_in * d.h_in * d.w_in;
        let w_len = d.c_out * (d.c_in / d.groups) * d.kh * d.kw;
        let y_len = d.n * d.c_out * d.h_out * d.w_out;
        match d.op_kind {
            ConvGraphOp::Forward => (x_len, w_len, y_len, d.c_out),
            ConvGraphOp::BackwardData => (y_len, w_len, x_len, d.c_in),
            ConvGraphOp::BackwardFilter => (x_len, y_len, w_len, 0),
        }
    }

    /// Execute with validated raw device pointers.
    ///
    /// # Safety
    /// Callers must ensure `in1`, `in2`, optional `bias`, and `out` belong to `self.cuda`, match
    /// the prepared dtype, layout, and element counts, and `out` does not alias inputs.
    pub(crate) unsafe fn run_raw(
        &self,
        in1: *const c_void,
        in2: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        mode: GradientMode,
    ) -> Result<()> {
        // SAFETY: caller upholds pointer, dtype, extent, and ownership invariants.
        check(unsafe {
            fa_cudnn_tc_conv_run(
                self.ptr.as_ptr(),
                in1,
                in2,
                bias,
                out,
                i32::from(mode == GradientMode::Accumulate),
            )
        })
    }

    /// Execute on owned [`DeviceTypedTensor`] buffers with optional bias and gradient mode.
    pub fn run_typed(
        &self,
        in1: &DeviceTypedTensor,
        in2: &DeviceTypedTensor,
        bias: Option<&DeviceTypedTensor>,
        out: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_typed(in1)?;
        self.cuda.owns_typed(in2)?;
        self.cuda.owns_typed(out)?;
        if in1.dtype() != self.desc.dtype
            || in2.dtype() != self.desc.dtype
            || out.dtype() != self.desc.dtype
        {
            return Err(invalid(
                "CudnnTcConvPlan runtime tensor dtypes differ from prepared plan",
            ));
        }
        let (e1, e2, eout, ebias) = self.expected_lens();
        if in1.shape().len() != e1 || in2.shape().len() != e2 || out.shape().len() != eout {
            return Err(invalid(format!(
                "CudnnTcConvPlan element count mismatch: got ({}, {}, {}), expected ({e1}, {e2}, {eout})",
                in1.shape().len(),
                in2.shape().len(),
                out.shape().len()
            )));
        }
        let bias_ptr = match (self.desc.epilogue.has_bias(), bias) {
            (true, Some(b)) => {
                self.cuda.owns_typed(b)?;
                if b.dtype() != self.desc.dtype || b.shape().len() != ebias {
                    return Err(invalid(
                        "CudnnTcConvPlan bias dtype or channel length mismatch",
                    ));
                }
                b.raw_read()
            }
            (true, None) => return Err(invalid("CudnnTcConvPlan epilogue requires a bias tensor")),
            (false, Some(_)) => {
                return Err(invalid(
                    "CudnnTcConvPlan received a bias tensor for a non-bias epilogue",
                ));
            }
            (false, None) => std::ptr::null(),
        };
        // SAFETY: ownership, dtypes, lengths, and bias presence verified above.
        unsafe {
            self.run_raw(
                in1.raw_read(),
                in2.raw_read(),
                bias_ptr,
                out.raw_write(),
                mode,
            )
        }
    }
}

impl Drop for CudnnTcConvPlan {
    fn drop(&mut self) {
        // SAFETY: sole plan owner retaining live CUDA session; native syncs before destroying.
        unsafe { fa_cudnn_tc_conv_destroy(self.ptr.as_ptr()) }
    }
}
