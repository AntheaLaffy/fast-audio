//! CUDA storage for non-floating auxiliary and complex tensors.

use super::{Cuda, Session, check, nonnull};
use crate::{
    BoolTensor, Complex64, Complex64Tensor, DType, Layout, Result, StepControlBlock, U32Tensor,
    error::invalid,
};
use std::{ffi::c_void, mem::size_of, ptr::NonNull, rc::Rc};

unsafe extern "C" {
    fn fa_cuda_step_ctrl_create(
        ctx: *mut c_void,
        dev_out: *mut *mut c_void,
        pinned_out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_step_ctrl_update(
        ctx: *mut c_void,
        dev: *mut c_void,
        pinned_host: *mut c_void,
        src: *const StepControlBlock,
    ) -> i32;
    fn fa_cuda_step_ctrl_read(
        ctx: *mut c_void,
        dev: *const c_void,
        dst: *mut StepControlBlock,
    ) -> i32;
    fn fa_cuda_step_ctrl_destroy(ctx: *mut c_void, dev: *mut c_void, pinned_host: *mut c_void);
}

/// Device-resident unified 64-byte `StepControlBlock` with pinned host staging for
/// zero-sync async updates between captured CUDA Graph replays.
pub struct DeviceStepControlBlock {
    session: Rc<Session>,
    dev_ptr: NonNull<c_void>,
    pinned_ptr: NonNull<c_void>,
}

impl DeviceStepControlBlock {
    /// Asynchronously updates the device control block on the session's active stream.
    /// Safe to invoke between replays of a captured CUDA Graph without recapture.
    pub fn update(&mut self, ctrl: &StepControlBlock) -> Result<()> {
        // SAFETY: live session and valid owned 64B device + pinned staging allocations.
        check(unsafe {
            fa_cuda_step_ctrl_update(
                self.session.ptr(),
                self.dev_ptr.as_ptr(),
                self.pinned_ptr.as_ptr(),
                ctrl as *const StepControlBlock,
            )
        })
    }

    /// Synchronously reads back the current device control block contents to the host.
    pub fn read(&self) -> Result<StepControlBlock> {
        let mut out = StepControlBlock::new();
        // SAFETY: live session and valid owned 64B device allocation.
        check(unsafe {
            fa_cuda_step_ctrl_read(
                self.session.ptr(),
                self.dev_ptr.as_ptr(),
                &mut out as *mut StepControlBlock,
            )
        })?;
        Ok(out)
    }

    pub(crate) fn device_ptr(&self) -> *const StepControlBlock {
        self.dev_ptr.as_ptr().cast()
    }
}

impl Drop for DeviceStepControlBlock {
    fn drop(&mut self) {
        // SAFETY: sole owner retaining live CUDA session; native syncs before free.
        unsafe {
            fa_cuda_step_ctrl_destroy(
                self.session.ptr(),
                self.dev_ptr.as_ptr(),
                self.pinned_ptr.as_ptr(),
            );
        }
    }
}

impl Cuda {
    /// Allocates a zero-initialized 64-byte device `StepControlBlock` with pinned staging.
    pub fn step_control_block(&self) -> Result<DeviceStepControlBlock> {
        let mut dev = std::ptr::null_mut();
        let mut pinned = std::ptr::null_mut();
        // SAFETY: live session; native allocates and zeroes 64B device + pinned staging.
        check(unsafe { fa_cuda_step_ctrl_create(self.session.ptr(), &mut dev, &mut pinned) })?;
        Ok(DeviceStepControlBlock {
            session: self.session.clone(),
            dev_ptr: nonnull(dev)?,
            pinned_ptr: nonnull(pinned)?,
        })
    }

    /// Allocates and initializes a device `StepControlBlock` from a host snapshot.
    pub fn upload_step_control_block(
        &self,
        ctrl: &StepControlBlock,
    ) -> Result<DeviceStepControlBlock> {
        let mut dev = self.step_control_block()?;
        dev.update(ctrl)?;
        Ok(dev)
    }

    pub(crate) fn owns_step_ctrl(&self, ctrl: &DeviceStepControlBlock) -> Result<()> {
        if Rc::ptr_eq(&self.session, &ctrl.session) {
            Ok(())
        } else {
            Err(invalid(
                "DeviceStepControlBlock belongs to another CUDA session",
            ))
        }
    }
}

macro_rules! define_aux_tensor {
    (
        $name:ident,
        $view:ident,
        $view_mut:ident,
        $host:ty,
        $dtype:expr,
        $read_ty:ty,
        $host_slice:ident,
        $host_slice_mut:ident,
        $zeros:ident,
        $upload:ident,
        $copy_from_host:ident,
        $download:ident,
        $owns:ident
    ) => {
        /// Owned contiguous CUDA storage for one explicit non-floating dtype.
        pub struct $name {
            pub(super) session: Rc<Session>,
            pub(super) shape: crate::Shape,
            pub(super) ptr: Option<NonNull<c_void>>,
        }

        impl $name {
            pub fn shape(&self) -> &crate::Shape {
                &self.shape
            }
            pub fn dtype(&self) -> DType {
                $dtype
            }
            pub fn byte_len(&self) -> usize {
                self.shape.len() * size_of::<$read_ty>()
            }
            pub(crate) fn read(&self) -> *const $read_ty {
                self.ptr.map_or(std::ptr::null(), |p| p.as_ptr().cast())
            }
            pub(crate) fn write(&mut self) -> *mut $read_ty {
                self.ptr.map_or(std::ptr::null_mut(), |p| p.as_ptr().cast())
            }
            pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<$view<'a>> {
                layout.validate_storage(self.shape.len())?;
                Ok($view {
                    tensor: self,
                    layout,
                })
            }
            pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<$view_mut<'a>> {
                layout.validate_storage(self.shape.len())?;
                if !layout.is_non_overlapping() {
                    return Err(crate::Error::Unsupported(
                        "mutable auxiliary device views require a proved non-overlapping layout"
                            .into(),
                    ));
                }
                Ok($view_mut {
                    tensor: self,
                    layout,
                })
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                if let Some(ptr) = self.ptr {
                    // SAFETY: the allocation has one owner and retains its CUDA session.
                    unsafe { super::fa_cuda_free(self.session.ptr(), ptr.as_ptr()) }
                }
            }
        }

        impl Cuda {
            pub fn $zeros(&self, dims: impl AsRef<[usize]>) -> Result<$name> {
                let shape = crate::Shape::new(dims)?;
                let ptr = if shape.is_empty() {
                    None
                } else {
                    let mut raw = std::ptr::null_mut();
                    // SAFETY: positive shape length and live session are checked by the wrapper.
                    check(unsafe {
                        super::fa_cuda_alloc(
                            self.session.ptr(),
                            shape.len() * size_of::<$read_ty>(),
                            &mut raw,
                        )
                    })?;
                    Some(nonnull(raw)?)
                };
                Ok($name {
                    session: self.session.clone(),
                    shape,
                    ptr,
                })
            }

            pub fn $upload(&self, tensor: &$host) -> Result<$name> {
                let mut out = self.$zeros(tensor.shape().dims())?;
                self.$copy_from_host(tensor, &mut out)?;
                Ok(out)
            }

            pub fn $copy_from_host(&self, src: &$host, dst: &mut $name) -> Result<()> {
                self.$owns(dst)?;
                dst.shape.expect(src.shape().dims())?;
                if dst.shape.is_empty() {
                    return Ok(());
                }
                // SAFETY: equal shapes imply equal initialized byte ranges. The native wrapper
                // synchronizes before the borrowed host slice can end.
                check(unsafe {
                    super::fa_cuda_copy(
                        self.session.ptr(),
                        dst.write().cast(),
                        src.$host_slice().as_ptr().cast(),
                        dst.byte_len(),
                        1,
                    )
                })
            }

            pub fn $download(&self, tensor: &$name) -> Result<$host> {
                self.$owns(tensor)?;
                let mut out = <$host>::zeros(tensor.shape.dims())?;
                if tensor.shape.is_empty() {
                    return Ok(out);
                }
                // SAFETY: initialized host storage has the exact device byte size. Copy is
                // synchronized by the native wrapper.
                check(unsafe {
                    super::fa_cuda_copy(
                        self.session.ptr(),
                        out.$host_slice_mut().as_mut_ptr().cast(),
                        tensor.read().cast(),
                        tensor.byte_len(),
                        0,
                    )
                })?;
                Ok(out)
            }

            pub(crate) fn $owns(&self, tensor: &$name) -> Result<()> {
                if Rc::ptr_eq(&self.session, &tensor.session) {
                    Ok(())
                } else {
                    Err(invalid(concat!(
                        stringify!($name),
                        " belongs to another CUDA session"
                    )))
                }
            }
        }

        /// Read-only strided view over one auxiliary CUDA allocation.
        #[derive(Clone, Copy)]
        pub struct $view<'a> {
            pub(super) tensor: &'a $name,
            pub(super) layout: &'a Layout,
        }
        impl $view<'_> {
            pub fn layout(&self) -> &Layout {
                self.layout
            }
            pub fn dtype(&self) -> DType {
                $dtype
            }
        }

        /// Exclusive non-overlapping strided view over one auxiliary CUDA allocation.
        pub struct $view_mut<'a> {
            pub(super) tensor: &'a mut $name,
            pub(super) layout: &'a Layout,
        }
        impl $view_mut<'_> {
            pub fn layout(&self) -> &Layout {
                self.layout
            }
            pub fn dtype(&self) -> DType {
                $dtype
            }
            pub fn as_view(&self) -> $view<'_> {
                $view {
                    tensor: self.tensor,
                    layout: self.layout,
                }
            }
        }
    };
}

/// Owned contiguous `u32` CUDA allocation with host-tracked max bound for O(1) zero-sync
/// index validation inside CUDA Graphs.
pub struct DeviceU32Tensor {
    pub(super) session: Rc<Session>,
    pub(super) shape: crate::Shape,
    pub(super) ptr: Option<NonNull<c_void>>,
    max_val: Option<u32>,
}

impl DeviceU32Tensor {
    pub fn shape(&self) -> &crate::Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
    pub fn byte_len(&self) -> usize {
        self.shape.len() * size_of::<u32>()
    }
    pub(crate) fn read(&self) -> *const u32 {
        self.ptr.map_or(std::ptr::null(), |p| p.as_ptr().cast())
    }
    pub(crate) fn write(&mut self) -> *mut u32 {
        self.ptr.map_or(std::ptr::null_mut(), |p| p.as_ptr().cast())
    }
    pub(crate) fn validate_range(&self, limit: usize) -> Result<()> {
        if let Some(max_v) = self.max_val {
            if (max_v as usize) >= limit {
                return Err(invalid(format!(
                    "CUDA u32 index {max_v} out of range [0, {limit})"
                )));
            }
        }
        Ok(())
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<DeviceU32View<'a>> {
        layout.validate_storage(self.shape.len())?;
        Ok(DeviceU32View {
            tensor: self,
            layout,
        })
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<DeviceU32ViewMut<'a>> {
        layout.validate_storage(self.shape.len())?;
        if !layout.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "mutable auxiliary device views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(DeviceU32ViewMut {
            tensor: self,
            layout,
        })
    }
}

impl Drop for DeviceU32Tensor {
    fn drop(&mut self) {
        if let Some(ptr) = self.ptr {
            // SAFETY: the allocation has one owner and retains its CUDA session.
            unsafe { super::fa_cuda_free(self.session.ptr(), ptr.as_ptr()) }
        }
    }
}

impl Cuda {
    pub fn zeros_u32(&self, dims: impl AsRef<[usize]>) -> Result<DeviceU32Tensor> {
        let shape = crate::Shape::new(dims)?;
        let ptr = if shape.is_empty() {
            None
        } else {
            let mut raw = std::ptr::null_mut();
            // SAFETY: positive shape length and live session are checked by the wrapper.
            check(unsafe {
                super::fa_cuda_alloc(self.session.ptr(), shape.len() * size_of::<u32>(), &mut raw)
            })?;
            Some(nonnull(raw)?)
        };
        Ok(DeviceU32Tensor {
            session: self.session.clone(),
            max_val: if shape.is_empty() { None } else { Some(0) },
            shape,
            ptr,
        })
    }

    pub fn upload_u32(&self, tensor: &U32Tensor) -> Result<DeviceU32Tensor> {
        let mut out = self.zeros_u32(tensor.shape().dims())?;
        self.copy_u32_from_host(tensor, &mut out)?;
        Ok(out)
    }

    pub fn copy_u32_from_host(&self, src: &U32Tensor, dst: &mut DeviceU32Tensor) -> Result<()> {
        self.owns_u32(dst)?;
        dst.shape.expect(src.shape().dims())?;
        dst.max_val = src.data().iter().copied().max();
        if dst.shape.is_empty() {
            return Ok(());
        }
        // SAFETY: equal shapes imply equal initialized byte ranges. The native wrapper
        // synchronizes before the borrowed host slice can end.
        check(unsafe {
            super::fa_cuda_copy(
                self.session.ptr(),
                dst.write().cast(),
                src.data().as_ptr().cast(),
                dst.byte_len(),
                1,
            )
        })
    }

    pub fn download_u32(&self, tensor: &DeviceU32Tensor) -> Result<U32Tensor> {
        self.owns_u32(tensor)?;
        let mut out = U32Tensor::zeros(tensor.shape.dims())?;
        if tensor.shape.is_empty() {
            return Ok(out);
        }
        // SAFETY: initialized host storage has the exact device byte size. Copy is
        // synchronized by the native wrapper.
        check(unsafe {
            super::fa_cuda_copy(
                self.session.ptr(),
                out.data_mut().as_mut_ptr().cast(),
                tensor.read().cast(),
                tensor.byte_len(),
                0,
            )
        })?;
        Ok(out)
    }

    pub(crate) fn owns_u32(&self, tensor: &DeviceU32Tensor) -> Result<()> {
        if Rc::ptr_eq(&self.session, &tensor.session) {
            Ok(())
        } else {
            Err(invalid("DeviceU32Tensor belongs to another CUDA session"))
        }
    }
}

/// Read-only strided view over one u32 CUDA allocation.
#[derive(Clone, Copy)]
pub struct DeviceU32View<'a> {
    pub(super) tensor: &'a DeviceU32Tensor,
    pub(super) layout: &'a Layout,
}
impl DeviceU32View<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
}

/// Exclusive non-overlapping strided view over one u32 CUDA allocation.
pub struct DeviceU32ViewMut<'a> {
    pub(super) tensor: &'a mut DeviceU32Tensor,
    pub(super) layout: &'a Layout,
}
impl DeviceU32ViewMut<'_> {
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
    pub fn as_view(&self) -> DeviceU32View<'_> {
        DeviceU32View {
            tensor: self.tensor,
            layout: self.layout,
        }
    }
}

define_aux_tensor!(
    DeviceBoolTensor,
    DeviceBoolView,
    DeviceBoolViewMut,
    BoolTensor,
    DType::Bool,
    u8,
    data,
    data_mut,
    zeros_bool,
    upload_bool,
    copy_bool_from_host,
    download_bool,
    owns_bool
);
define_aux_tensor!(
    DeviceComplex64Tensor,
    DeviceComplex64View,
    DeviceComplex64ViewMut,
    Complex64Tensor,
    DType::Complex64,
    Complex64,
    data,
    data_mut,
    zeros_complex64,
    upload_complex64,
    copy_complex64_from_host,
    download_complex64,
    owns_complex64
);

impl super::DeviceTensor {
    /// Transfer ownership of a dense [..., 2] FP32 allocation without copying device data.
    pub fn into_complex64(mut self) -> Result<DeviceComplex64Tensor> {
        let Some((&2, dims)) = self.shape.dims().split_last() else {
            return Err(invalid("complex storage requires a trailing pair axis"));
        };
        Ok(DeviceComplex64Tensor {
            session: self.session.clone(),
            shape: crate::Shape::new(dims)?,
            ptr: self.ptr.take(),
        })
    }
}

impl DeviceComplex64Tensor {
    /// Transfer ownership to an FP32 tensor with a final [real, imaginary] axis.
    pub fn into_real(mut self) -> Result<super::DeviceTensor> {
        let mut dims = self.shape.dims().to_vec();
        dims.push(2);
        Ok(super::DeviceTensor {
            session: self.session.clone(),
            shape: crate::Shape::new(dims)?,
            ptr: self.ptr.take(),
        })
    }
}
