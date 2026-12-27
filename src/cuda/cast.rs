//! Prepared CUDA explicit floating-point `Cast` forward and payload-free local VJP.
//!
//! Backed by 128-bit vectorized (`float4`/`uint4`) contiguous kernels and metadata-prepared
//! arbitrary signed-stride kernels in `native/cast.cu`. Zero hot allocations and CUDA Graph safe.

use super::{Cuda, DeviceTypedView, DeviceTypedViewMut, check, nonnull};
use crate::{
    CastSpec, DType, GradientMode, Layout, Result, copy::MappingSpec, error::int, error::invalid,
};
use std::{ffi::c_void, ptr::NonNull};

#[repr(C)]
struct NativeCast {
    len: u64,
    source_offset: i64,
    destination_offset: i64,
    rank: i32,
    contiguous: i32,
}
const _: () = assert!(std::mem::size_of::<NativeCast>() == 32);
const _: () = assert!(std::mem::offset_of!(NativeCast, rank) == 24);

unsafe extern "C" {
    fn fa_cuda_cast_create(
        ctx: *mut c_void,
        geometry: NativeCast,
        src_dtype: i32,
        dst_dtype: i32,
        dims: *const u64,
        sx: *const i64,
        sy: *const i64,
        workspace: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_cast_run(
        plan: *mut c_void,
        src: *const c_void,
        dst: *mut c_void,
        accumulate: i32,
    ) -> i32;
    fn fa_cuda_cast_destroy(plan: *mut c_void);
}

pub(super) fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(invalid(
            "CUDA cast requires a floating-point dtype (F32, Bf16, F16)",
        )),
    }
}

struct RawCastPlan {
    cuda: Cuda,
    spec: MappingSpec,
    src_dtype: DType,
    dst_dtype: DType,
    ptr: NonNull<c_void>,
    workspace: usize,
}

impl RawCastPlan {
    fn new(
        cuda: &Cuda,
        src_dtype: DType,
        dst_dtype: DType,
        source: &Layout,
        destination: &Layout,
    ) -> Result<Self> {
        let src_code = dtype_code(src_dtype)?;
        let dst_code = dtype_code(dst_dtype)?;
        let spec = MappingSpec::for_copy(source, destination)?;
        let geometry = NativeCast {
            len: spec.len as u64,
            source_offset: source.offset() as i64,
            destination_offset: destination.offset() as i64,
            rank: int(spec.dims.len())?,
            contiguous: i32::from(spec.contiguous),
        };
        let dims: Vec<_> = spec.dims.iter().map(|&x| x as u64).collect();
        let sx: Vec<_> = spec.source_strides.iter().map(|&x| x as i64).collect();
        let sy: Vec<_> = spec.destination_strides.iter().map(|&x| x as i64).collect();
        let mut ptr = std::ptr::null_mut();
        let mut workspace = 0;
        // SAFETY: source/destination spans and destination injectivity are verified by MappingSpec;
        // native copies and synchronizes device metadata before host slices drop.
        check(unsafe {
            fa_cuda_cast_create(
                cuda.session.ptr(),
                geometry,
                src_code,
                dst_code,
                dims.as_ptr(),
                sx.as_ptr(),
                sy.as_ptr(),
                &mut workspace,
                &mut ptr,
            )
        })?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            src_dtype,
            dst_dtype,
            ptr: nonnull(ptr)?,
            workspace,
        })
    }

    fn run(
        &self,
        source: &DeviceTypedView<'_>,
        destination: &mut DeviceTypedViewMut<'_>,
        accumulate: bool,
    ) -> Result<()> {
        source.check_owner(&self.cuda)?;
        destination.check_owner(&self.cuda)?;
        if source.dtype() != self.src_dtype || destination.dtype() != self.dst_dtype {
            return Err(invalid(
                "CUDA cast runtime dtypes differ from prepared plan",
            ));
        }
        self.spec.validate(source.layout(), destination.layout())?;
        if self.spec.len == 0 {
            return Ok(());
        }
        // SAFETY: validated views belong to the retained session and cover prepared spans;
        // exclusive mutable output allocation cannot alias shared input allocation.
        check(unsafe {
            fa_cuda_cast_run(
                self.ptr.as_ptr(),
                source.raw_read(),
                destination.raw_write(),
                i32::from(accumulate),
            )
        })
    }
}

impl Drop for RawCastPlan {
    fn drop(&mut self) {
        // SAFETY: sole owner retaining live CUDA session; native synchronizes before cudaFree.
        unsafe { fa_cuda_cast_destroy(self.ptr.as_ptr()) }
    }
}

/// Prepared CUDA explicit floating-point `Cast` forward plan (128-bit vectorized contiguous + strided).
pub struct CastPlan {
    cast: CastSpec,
    raw: RawCastPlan,
}

impl CastPlan {
    pub fn new(cuda: &Cuda, spec: CastSpec, input: &Layout, output: &Layout) -> Result<Self> {
        let raw = RawCastPlan::new(cuda, spec.src(), spec.dst(), input, output)?;
        Ok(Self { cast: spec, raw })
    }
    pub fn spec(&self) -> CastSpec {
        self.cast
    }
    pub fn workspace_bytes(&self) -> usize {
        self.raw.workspace
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }
    pub fn run(
        &self,
        input: &DeviceTypedView<'_>,
        output: &mut DeviceTypedViewMut<'_>,
    ) -> Result<()> {
        self.raw.run(input, output, false)
    }
}

/// Prepared CUDA explicit `Cast` local VJP (`input_required() == false`, zero saved activations).
pub struct CastBackward {
    cast: CastSpec,
    raw: RawCastPlan,
}

impl CastBackward {
    pub fn new(cuda: &Cuda, spec: CastSpec, upstream: &Layout, output: &Layout) -> Result<Self> {
        let raw = RawCastPlan::new(cuda, spec.dst(), spec.src(), upstream, output)?;
        Ok(Self { cast: spec, raw })
    }
    pub fn spec(&self) -> CastSpec {
        self.cast
    }
    pub fn input_required(&self) -> bool {
        false
    }
    pub fn workspace_bytes(&self) -> usize {
        self.raw.workspace
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }
    pub fn run(
        &self,
        upstream: &DeviceTypedView<'_>,
        output: &mut DeviceTypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        self.raw
            .run(upstream, output, mode == GradientMode::Accumulate)
    }
}
