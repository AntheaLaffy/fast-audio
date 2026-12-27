use super::{
    Cuda, DeviceBf16Tensor, DeviceBoolView, DeviceBoolViewMut, DeviceComplex64View,
    DeviceComplex64ViewMut, DeviceF16Tensor, DeviceTensor, DeviceTypedTensor, DeviceU32View,
    DeviceU32ViewMut, check, nonnull,
};
use crate::{DType, Error, Layout, Result, copy::MappingSpec, error::int};
use std::{ffi::c_void, ptr::NonNull};

/// Borrowed device storage; the prepared layout never exposes a host reference.
#[derive(Clone, Copy)]
pub struct DeviceView<'a> {
    pub(super) tensor: &'a DeviceTensor,
    layout: &'a Layout,
}
impl DeviceView<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
}
/// Exclusive device view with an injective layout and the original session lifetime.
pub struct DeviceViewMut<'a> {
    pub(super) tensor: &'a mut DeviceTensor,
    layout: &'a Layout,
}
impl DeviceViewMut<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn as_view(&self) -> DeviceView<'_> {
        DeviceView {
            tensor: self.tensor,
            layout: self.layout,
        }
    }
}
impl DeviceTensor {
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<DeviceView<'a>> {
        layout.validate_storage(self.shape.len())?;
        Ok(DeviceView {
            tensor: self,
            layout,
        })
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<DeviceViewMut<'a>> {
        layout.validate_storage(self.shape.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable device views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(DeviceViewMut {
            tensor: self,
            layout,
        })
    }
}

/// Borrowed strided `bfloat16` CUDA device view.
#[derive(Clone, Copy)]
pub struct DeviceBf16View<'a> {
    pub(super) tensor: &'a DeviceBf16Tensor,
    layout: &'a Layout,
}
impl DeviceBf16View<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
}

/// Exclusive non-overlapping `bfloat16` CUDA device view.
pub struct DeviceBf16ViewMut<'a> {
    pub(super) tensor: &'a mut DeviceBf16Tensor,
    layout: &'a Layout,
}
impl DeviceBf16ViewMut<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn as_view(&self) -> DeviceBf16View<'_> {
        DeviceBf16View {
            tensor: self.tensor,
            layout: self.layout,
        }
    }
}
impl DeviceBf16Tensor {
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<DeviceBf16View<'a>> {
        layout.validate_storage(self.shape().len())?;
        Ok(DeviceBf16View {
            tensor: self,
            layout,
        })
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<DeviceBf16ViewMut<'a>> {
        layout.validate_storage(self.shape().len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable BF16 device views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(DeviceBf16ViewMut {
            tensor: self,
            layout,
        })
    }
}

/// Borrowed strided `float16` CUDA device view.
#[derive(Clone, Copy)]
pub struct DeviceF16View<'a> {
    pub(super) tensor: &'a DeviceF16Tensor,
    layout: &'a Layout,
}
impl DeviceF16View<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
}

/// Exclusive non-overlapping `float16` CUDA device view.
pub struct DeviceF16ViewMut<'a> {
    pub(super) tensor: &'a mut DeviceF16Tensor,
    layout: &'a Layout,
}
impl DeviceF16ViewMut<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn as_view(&self) -> DeviceF16View<'_> {
        DeviceF16View {
            tensor: self.tensor,
            layout: self.layout,
        }
    }
}
impl DeviceF16Tensor {
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<DeviceF16View<'a>> {
        layout.validate_storage(self.shape().len())?;
        Ok(DeviceF16View {
            tensor: self,
            layout,
        })
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<DeviceF16ViewMut<'a>> {
        layout.validate_storage(self.shape().len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable F16 device views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(DeviceF16ViewMut {
            tensor: self,
            layout,
        })
    }
}

/// Unified borrowed typed CUDA device view.
#[derive(Clone, Copy)]
pub enum DeviceTypedView<'a> {
    F32(DeviceView<'a>),
    Bf16(DeviceBf16View<'a>),
    F16(DeviceF16View<'a>),
    U32(DeviceU32View<'a>),
    Bool(DeviceBoolView<'a>),
    Complex64(DeviceComplex64View<'a>),
}
impl DeviceTypedView<'_> {
    #[inline]
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::F16(_) => DType::F16,
            Self::U32(_) => DType::U32,
            Self::Bool(_) => DType::Bool,
            Self::Complex64(_) => DType::Complex64,
        }
    }
    #[inline]
    pub fn layout(&self) -> &Layout {
        match self {
            Self::F32(v) => v.layout(),
            Self::Bf16(v) => v.layout(),
            Self::F16(v) => v.layout(),
            Self::U32(v) => v.layout(),
            Self::Bool(v) => v.layout(),
            Self::Complex64(v) => v.layout(),
        }
    }
    pub(super) fn check_owner(&self, cuda: &Cuda) -> Result<()> {
        match self {
            Self::F32(v) => cuda.owns(v.tensor),
            Self::Bf16(v) => cuda.owns_bf16(v.tensor),
            Self::F16(v) => cuda.owns_f16(v.tensor),
            Self::U32(v) => cuda.owns_u32(v.tensor),
            Self::Bool(v) => cuda.owns_bool(v.tensor),
            Self::Complex64(v) => cuda.owns_complex64(v.tensor),
        }
    }
    pub(super) fn raw_read(&self) -> *const c_void {
        match self {
            Self::F32(v) => v.tensor.read().cast(),
            Self::Bf16(v) => v.tensor.read().cast(),
            Self::F16(v) => v.tensor.read().cast(),
            Self::U32(v) => v.tensor.read().cast(),
            Self::Bool(v) => v.tensor.read().cast(),
            Self::Complex64(v) => v.tensor.read().cast(),
        }
    }
}

/// Unified exclusive non-overlapping typed CUDA device view.
pub enum DeviceTypedViewMut<'a> {
    F32(DeviceViewMut<'a>),
    Bf16(DeviceBf16ViewMut<'a>),
    F16(DeviceF16ViewMut<'a>),
    U32(DeviceU32ViewMut<'a>),
    Bool(DeviceBoolViewMut<'a>),
    Complex64(DeviceComplex64ViewMut<'a>),
}
impl DeviceTypedViewMut<'_> {
    #[inline]
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::F16(_) => DType::F16,
            Self::U32(_) => DType::U32,
            Self::Bool(_) => DType::Bool,
            Self::Complex64(_) => DType::Complex64,
        }
    }
    #[inline]
    pub fn layout(&self) -> &Layout {
        match self {
            Self::F32(v) => v.layout(),
            Self::Bf16(v) => v.layout(),
            Self::F16(v) => v.layout(),
            Self::U32(v) => v.layout(),
            Self::Bool(v) => v.layout(),
            Self::Complex64(v) => v.layout(),
        }
    }
    pub fn as_view(&self) -> DeviceTypedView<'_> {
        match self {
            Self::F32(v) => DeviceTypedView::F32(v.as_view()),
            Self::Bf16(v) => DeviceTypedView::Bf16(v.as_view()),
            Self::F16(v) => DeviceTypedView::F16(v.as_view()),
            Self::U32(v) => DeviceTypedView::U32(v.as_view()),
            Self::Bool(v) => DeviceTypedView::Bool(v.as_view()),
            Self::Complex64(v) => DeviceTypedView::Complex64(v.as_view()),
        }
    }
    pub(super) fn check_owner(&self, cuda: &Cuda) -> Result<()> {
        match self {
            Self::F32(v) => cuda.owns(v.tensor),
            Self::Bf16(v) => cuda.owns_bf16(v.tensor),
            Self::F16(v) => cuda.owns_f16(v.tensor),
            Self::U32(v) => cuda.owns_u32(v.tensor),
            Self::Bool(v) => cuda.owns_bool(v.tensor),
            Self::Complex64(v) => cuda.owns_complex64(v.tensor),
        }
    }
    pub(super) fn raw_write(&mut self) -> *mut c_void {
        match self {
            Self::F32(v) => v.tensor.write().cast(),
            Self::Bf16(v) => v.tensor.write().cast(),
            Self::F16(v) => v.tensor.write().cast(),
            Self::U32(v) => v.tensor.write().cast(),
            Self::Bool(v) => v.tensor.write().cast(),
            Self::Complex64(v) => v.tensor.write().cast(),
        }
    }
}

impl DeviceTypedTensor {
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<DeviceTypedView<'a>> {
        match self {
            Self::F32(t) => Ok(DeviceTypedView::F32(t.view(layout)?)),
            Self::Bf16(t) => Ok(DeviceTypedView::Bf16(t.view(layout)?)),
            Self::F16(t) => Ok(DeviceTypedView::F16(t.view(layout)?)),
            Self::I64(_) => Err(crate::error::invalid(
                "I64 views use DeviceIndexTensor directly",
            )),
            Self::U32(t) => Ok(DeviceTypedView::U32(t.view(layout)?)),
            Self::Bool(t) => Ok(DeviceTypedView::Bool(t.view(layout)?)),
            Self::Complex64(t) => Ok(DeviceTypedView::Complex64(t.view(layout)?)),
        }
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<DeviceTypedViewMut<'a>> {
        match self {
            Self::F32(t) => Ok(DeviceTypedViewMut::F32(t.view_mut(layout)?)),
            Self::Bf16(t) => Ok(DeviceTypedViewMut::Bf16(t.view_mut(layout)?)),
            Self::F16(t) => Ok(DeviceTypedViewMut::F16(t.view_mut(layout)?)),
            Self::I64(_) => Err(crate::error::invalid(
                "I64 views use DeviceIndexTensor directly",
            )),
            Self::U32(t) => Ok(DeviceTypedViewMut::U32(t.view_mut(layout)?)),
            Self::Bool(t) => Ok(DeviceTypedViewMut::Bool(t.view_mut(layout)?)),
            Self::Complex64(t) => Ok(DeviceTypedViewMut::Complex64(t.view_mut(layout)?)),
        }
    }
}
#[repr(C)]
struct NativeCopy {
    len: u64,
    source_offset: i64,
    destination_offset: i64,
    rank: i32,
    contiguous: i32,
}
const _: () = assert!(std::mem::size_of::<NativeCopy>() == 32);
const _: () = assert!(std::mem::offset_of!(NativeCopy, rank) == 24);
unsafe extern "C" {
    fn fa_cuda_tensor_copy_create(
        ctx: *mut c_void,
        geometry: NativeCopy,
        dims: *const u64,
        sx: *const i64,
        sy: *const i64,
        workspace: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_tensor_copy_run(plan: *mut c_void, source: *const f32, destination: *mut f32)
    -> i32;
    fn fa_cuda_tensor_copy_destroy(plan: *mut c_void);
}

/// Prepared same-stream layout copy; only metadata is uploaded during preparation.
pub struct CopyPlan {
    cuda: Cuda,
    spec: MappingSpec,
    ptr: NonNull<c_void>,
    workspace: usize,
}
impl CopyPlan {
    pub fn new(cuda: &Cuda, source: &Layout, destination: &Layout) -> Result<Self> {
        let spec = MappingSpec::for_copy(source, destination)?;
        let geometry = NativeCopy {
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
        // SAFETY: both complete spans were checked and destination injectivity was proved.
        // Geometry has the asserted C layout; native copies and synchronizes host metadata
        // before these vectors can expire, and retains the session through this owner.
        check(unsafe {
            fa_cuda_tensor_copy_create(
                cuda.session.ptr(),
                geometry,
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
            ptr: nonnull(ptr)?,
            workspace,
        })
    }
    pub fn source_layout(&self) -> &Layout {
        &self.spec.source
    }
    pub fn destination_layout(&self) -> &Layout {
        &self.spec.destination
    }
    /// Device descriptor arrays; no payload staging or per-call scratch is allocated.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace
    }
    pub fn run(&self, source: &DeviceView<'_>, destination: &mut DeviceViewMut<'_>) -> Result<()> {
        self.cuda.owns(source.tensor)?;
        self.cuda.owns(destination.tensor)?;
        self.spec.validate(source.layout, destination.layout)?;
        if self.spec.len == 0 {
            return Ok(());
        }
        // SAFETY: bound views cover the prepared spans and share the retained session.
        // The exclusive output allocation cannot alias the shared input. One stream
        // orders data/descriptor uses; native destroys metadata only after completion.
        check(unsafe {
            fa_cuda_tensor_copy_run(
                self.ptr.as_ptr(),
                source.tensor.read(),
                destination.tensor.write(),
            )
        })
    }
}
impl Drop for CopyPlan {
    fn drop(&mut self) {
        // SAFETY: one native owner retains its context; destruction waits for pending uses.
        unsafe { fa_cuda_tensor_copy_destroy(self.ptr.as_ptr()) }
    }
}
