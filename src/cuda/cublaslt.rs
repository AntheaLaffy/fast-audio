//! Prepared `cublasLt` heuristic-cached Tensor Core `Matmul`/`Bmm`, fused epilogues,
//! and dedicated warp-reduced `M = 1..8` low-batch BF16/FP16 `GEMV`.
//!
//! - Supports `BF16` (`sm_80+`), `FP16` (`sm_70+`), `TF32` (`sm_80+`), and strict `F32` (`CUBLAS_COMPUTE_32F_PEDANTIC`).
//! - Caches `cublasLtMatmulAlgo_t` heuristics once at plan creation with bounded workspace and determinism filtering.
//! - Fuses `Bias`, `ReLU`, `GELU` (tanh approximation matching `F.gelu(..., approximate="tanh")`), and `SiLU`.
//! - Automatically routes low-batch `M = 1..8` BF16/FP16 dense projections to 128-bit coalesced warp-reduced GEMV.
//! - Zero hot-path allocations and 100% CUDA Graph capture safe.

use super::{Cuda, DeviceTypedTensor, check, nonnull};
use crate::{
    DType, PrecisionPolicy, Result,
    error::{int, invalid},
};
use std::{ffi::c_void, ptr::NonNull};

/// Fused epilogue applied to the output of [`CublasLtMatmulPlan`].
///
/// `Gelu` and `GeluBias` use the tanh approximation (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`),
/// matching `CUBLASLT_EPILOGUE_GELU` and PyTorch `F.gelu(x, approximate="tanh")`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MatmulEpilogue {
    #[default]
    None = 0,
    Bias = 1,
    Relu = 2,
    ReluBias = 3,
    Gelu = 4,
    GeluBias = 5,
    Silu = 6,
    SiluBias = 7,
}

impl MatmulEpilogue {
    pub const fn has_bias(self) -> bool {
        matches!(
            self,
            Self::Bias | Self::ReluBias | Self::GeluBias | Self::SiluBias
        )
    }
}

/// Execution route chosen at plan preparation time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CublasLtRoute {
    Empty = 0,
    Zero = 1,
    CublasLtHeuristic = 2,
    WarpGemvNt = 3,
    WarpGemvNn = 4,
}

impl CublasLtRoute {
    fn from_code(code: i32) -> Result<Self> {
        match code {
            0 => Ok(Self::Empty),
            1 => Ok(Self::Zero),
            2 => Ok(Self::CublasLtHeuristic),
            3 => Ok(Self::WarpGemvNt),
            4 => Ok(Self::WarpGemvNn),
            _ => Err(invalid(
                "unexpected cublasLt route code from native adapter",
            )),
        }
    }
}

/// Descriptor for creating a prepared [`CublasLtMatmulPlan`].
#[derive(Clone, Copy, Debug)]
pub struct CublasLtDesc {
    pub input_dtype: DType,
    pub output_dtype: DType,
    /// When `input_dtype == DType::F32` and `use_tf32 == true`, uses `CUBLAS_COMPUTE_32F_FAST_TF32` (`sm_80+`).
    /// Strict-FP32 sessions (`PrecisionPolicy::StrictFp32`) reject `use_tf32 == true`.
    pub use_tf32: bool,
    pub epilogue: MatmulEpilogue,
    pub trans_a: bool,
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub batch_count: usize,
    pub stride_a: i64,
    pub stride_b: i64,
    pub stride_c: i64,
    pub require_deterministic: bool,
    pub workspace_limit: usize,
}

impl CublasLtDesc {
    /// Dense 2D `Y[m, n] = A[m, k] @ B[k, n]` (or `A @ B^T` when `trans_b == true`).
    pub fn dense_2d(
        dtype: DType,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Self {
        Self {
            input_dtype: dtype,
            output_dtype: dtype,
            use_tf32: false,
            epilogue: MatmulEpilogue::None,
            trans_a,
            trans_b,
            m,
            n,
            k,
            lda: if trans_a { m } else { k },
            ldb: if trans_b { k } else { n },
            ldc: n,
            batch_count: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            require_deterministic: false,
            workspace_limit: 32 * 1024 * 1024,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeCublasLtSpec {
    dtype: i32,
    out_dtype: i32,
    epilogue: i32,
    trans_a: i32,
    trans_b: i32,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
    batch_count: i32,
    require_deterministic: i32,
    reserved: i32,
    stride_a: i64,
    stride_b: i64,
    stride_c: i64,
    workspace_limit: usize,
}

const _: () = assert!(std::mem::size_of::<NativeCublasLtSpec>() == 88);
const _: () = assert!(std::mem::offset_of!(NativeCublasLtSpec, stride_a) == 56);
const _: () = assert!(std::mem::offset_of!(NativeCublasLtSpec, workspace_limit) == 80);

unsafe extern "C" {
    fn fa_cuda_lt_matmul_create(
        ctx: *mut c_void,
        spec: NativeCublasLtSpec,
        route_out: *mut i32,
        workspace_out: *mut usize,
        fused_epilogue_out: *mut i32,
        plan_out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_lt_matmul_run(
        plan: *mut c_void,
        a: *const c_void,
        b: *const c_void,
        bias_opt: *const c_void,
        c: *mut c_void,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn fa_cuda_lt_matmul_destroy(plan: *mut c_void);
}

fn lt_input_code(dt: DType, use_tf32: bool) -> Result<i32> {
    match (dt, use_tf32) {
        (DType::F32, false) => Ok(0),
        (DType::Bf16, false) => Ok(1),
        (DType::F16, false) => Ok(2),
        (DType::F32, true) => Ok(3),
        _ => Err(invalid(
            "CublasLtMatmulPlan supports F32, TF32 (with F32 storage), Bf16, and F16",
        )),
    }
}

fn lt_output_code(dt: DType) -> Result<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(invalid(
            "CublasLtMatmulPlan output dtype must be F32, Bf16, or F16",
        )),
    }
}

/// Prepared `cublasLt` heuristic-cached Tensor Core `Matmul`/`Bmm` and low-batch `GEMV` plan.
pub struct CublasLtMatmulPlan {
    cuda: Cuda,
    desc: CublasLtDesc,
    ptr: NonNull<c_void>,
    route: CublasLtRoute,
    workspace_bytes: usize,
    fused_epilogue: bool,
}

impl CublasLtMatmulPlan {
    pub fn new(cuda: &Cuda, desc: CublasLtDesc) -> Result<Self> {
        if desc.use_tf32 && cuda.precision_policy() == PrecisionPolicy::StrictFp32 {
            return Err(invalid(
                "TF32 cublasLt plan requires PrecisionPolicy::Tf32, Bf16Mixed, or Fp16Mixed",
            ));
        }
        let dtype_code = lt_input_code(desc.input_dtype, desc.use_tf32)?;
        let out_code = lt_output_code(desc.output_dtype)?;
        let native = NativeCublasLtSpec {
            dtype: dtype_code,
            out_dtype: out_code,
            epilogue: desc.epilogue as i32,
            trans_a: i32::from(desc.trans_a),
            trans_b: i32::from(desc.trans_b),
            m: int(desc.m)?,
            n: int(desc.n)?,
            k: int(desc.k)?,
            lda: int(desc.lda)?,
            ldb: int(desc.ldb)?,
            ldc: int(desc.ldc)?,
            batch_count: int(desc.batch_count)?,
            require_deterministic: i32::from(desc.require_deterministic),
            reserved: 0,
            stride_a: desc.stride_a,
            stride_b: desc.stride_b,
            stride_c: desc.stride_c,
            workspace_limit: desc.workspace_limit,
        };
        let mut route_code = 0;
        let mut workspace_bytes = 0;
        let mut fused_ep = 0;
        let mut raw = std::ptr::null_mut();
        // SAFETY: asserted ABI layout and live CUDA session; native validates geometry & selects heuristic.
        check(unsafe {
            fa_cuda_lt_matmul_create(
                cuda.session.ptr(),
                native,
                &mut route_code,
                &mut workspace_bytes,
                &mut fused_ep,
                &mut raw,
            )
        })?;
        Ok(Self {
            cuda: cuda.clone(),
            desc,
            ptr: nonnull(raw)?,
            route: CublasLtRoute::from_code(route_code)?,
            workspace_bytes,
            fused_epilogue: fused_ep != 0,
        })
    }

    pub fn desc(&self) -> CublasLtDesc {
        self.desc
    }
    pub fn route(&self) -> CublasLtRoute {
        self.route
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    pub fn has_fused_epilogue(&self) -> bool {
        self.fused_epilogue
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    /// Execute with raw validated device pointers (used by `TypedTape` with pre-validated layouts).
    ///
    /// # Safety
    /// Callers must guarantee `a`, `b`, optional `bias`, and `c` belong to `self.cuda`, match the
    /// prepared dtypes, leading dimensions, batch counts/strides, and non-overlapping output extents.
    pub(crate) unsafe fn run_raw(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        // SAFETY: caller upholds pointer, dtype, extent, and stream-ownership invariants.
        check(unsafe { fa_cuda_lt_matmul_run(self.ptr.as_ptr(), a, b, bias, c, alpha, beta) })
    }

    /// Execute dense/batched matmul on owned [`DeviceTypedTensor`] buffers with optional `bias`
    /// (`[n]` in `output_dtype`) and scalar `alpha`/`beta`.
    pub fn run_typed(
        &self,
        a: &DeviceTypedTensor,
        b: &DeviceTypedTensor,
        bias: Option<&DeviceTypedTensor>,
        c: &mut DeviceTypedTensor,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.cuda.owns_typed(a)?;
        self.cuda.owns_typed(b)?;
        self.cuda.owns_typed(c)?;
        if a.dtype() != self.desc.input_dtype
            || b.dtype() != self.desc.input_dtype
            || c.dtype() != self.desc.output_dtype
        {
            return Err(invalid(
                "CublasLtMatmulPlan runtime tensor dtypes differ from prepared plan",
            ));
        }
        let bias_ptr = match (self.desc.epilogue.has_bias(), bias) {
            (true, Some(bt)) => {
                self.cuda.owns_typed(bt)?;
                if bt.dtype() != self.desc.output_dtype {
                    return Err(invalid(
                        "CublasLtMatmulPlan bias dtype must match output dtype",
                    ));
                }
                if bt.shape().len() != self.desc.n {
                    return Err(invalid("CublasLtMatmulPlan bias length must equal N"));
                }
                bt.raw_read()
            }
            (true, None) => {
                return Err(invalid(
                    "CublasLtMatmulPlan epilogue requires a bias tensor",
                ));
            }
            (false, Some(_)) => {
                return Err(invalid(
                    "CublasLtMatmulPlan received a bias tensor for a non-bias epilogue",
                ));
            }
            (false, None) => std::ptr::null(),
        };

        // Check minimum element counts for contiguous / strided-batched buffers.
        let a_rows = if self.desc.trans_a {
            self.desc.k
        } else {
            self.desc.m
        };
        let a_cols = if self.desc.trans_a {
            self.desc.m
        } else {
            self.desc.k
        };
        let b_rows = if self.desc.trans_b {
            self.desc.n
        } else {
            self.desc.k
        };
        let b_cols = if self.desc.trans_b {
            self.desc.k
        } else {
            self.desc.n
        };
        let check_span = |len: usize,
                          rows: usize,
                          cols: usize,
                          ld: usize,
                          stride: i64,
                          name: &str|
         -> Result<()> {
            if self.desc.batch_count == 0 || rows == 0 || cols == 0 {
                return Ok(());
            }
            let mat_span = (rows - 1)
                .checked_mul(ld)
                .and_then(|v| v.checked_add(cols))
                .ok_or_else(|| invalid("CublasLt matrix span overflow"))?;
            let batch_off = if self.desc.batch_count > 1 && stride > 0 {
                (self.desc.batch_count - 1)
                    .checked_mul(stride as usize)
                    .ok_or_else(|| invalid("CublasLt batch stride overflow"))?
            } else {
                0
            };
            let need = batch_off
                .checked_add(mat_span)
                .ok_or_else(|| invalid("CublasLt total span overflow"))?;
            if len < need {
                return Err(invalid(format!(
                    "CublasLtMatmulPlan {name} buffer too small: have {len}, need {need}"
                )));
            }
            Ok(())
        };
        check_span(
            a.shape().len(),
            a_rows,
            a_cols,
            self.desc.lda,
            self.desc.stride_a,
            "A",
        )?;
        check_span(
            b.shape().len(),
            b_rows,
            b_cols,
            self.desc.ldb,
            self.desc.stride_b,
            "B",
        )?;
        check_span(
            c.shape().len(),
            self.desc.m,
            self.desc.n,
            self.desc.ldc,
            self.desc.stride_c,
            "C",
        )?;

        // SAFETY: ownership, dtypes, bias presence, and element extents are verified above.
        unsafe {
            self.run_raw(
                a.raw_read(),
                b.raw_read(),
                bias_ptr,
                c.raw_write(),
                alpha,
                beta,
            )
        }
    }
}

impl Drop for CublasLtMatmulPlan {
    fn drop(&mut self) {
        // SAFETY: sole plan owner retaining live CUDA session.
        unsafe { fa_cuda_lt_matmul_destroy(self.ptr.as_ptr()) }
    }
}
