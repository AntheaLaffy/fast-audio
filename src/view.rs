use crate::{
    Bf16Tensor, BoolTensor, Complex64, DType, Error, F16Tensor, Layout, LayoutOffsets, Result,
    Tensor, TypedTensor, U32Tensor, bf16_to_f32, f16_to_f32,
};
use std::{iter::FusedIterator, marker::PhantomData};

/// Read-only borrowed FP32 storage with separately prepared logical geometry.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub(crate) data: &'a [f32],
    pub(crate) layout: &'a Layout,
}
impl<'a> TensorView<'a> {
    pub fn from_slice(data: &'a [f32], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a f32> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [f32]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> Elements<'a> {
        Elements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    /// Explicitly materialize logical element order into independent dense storage.
    pub fn to_tensor(&self) -> Result<Tensor> {
        let mut output = Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.data_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed view. Overlapping or unproved layouts cannot bind mutably.
///
/// ```compile_fail
/// use fast_audio::{Layout, Tensor};
/// let layout = Layout::contiguous([4]).unwrap();
/// let mut tensor = Tensor::zeros([4]).unwrap();
/// let view = tensor.view(&layout).unwrap();
/// tensor.data_mut()[0] = 1.0;
/// assert_eq!(view.get(&[0]), Some(&0.0));
/// ```
/// ```compile_fail
/// use fast_audio::{Layout, Tensor};
/// let layout = Layout::contiguous([4]).unwrap();
/// let mut tensor = Tensor::zeros([4]).unwrap();
/// let mut view = tensor.view_mut(&layout).unwrap();
/// let borrowed = view.as_view();
/// *view.get_mut(&[0]).unwrap() = 1.0;
/// assert_eq!(borrowed.get(&[0]), Some(&0.0));
/// ```
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    pub(crate) data: &'a mut [f32],
    pub(crate) layout: &'a Layout,
}
impl<'a> TensorViewMut<'a> {
    pub fn from_slice(data: &'a mut [f32], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut f32> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [f32]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> ElementsMut<'_> {
        ElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
}
pub struct Elements<'a> {
    data: &'a [f32],
    offsets: LayoutOffsets<'a>,
}
impl<'a> Iterator for Elements<'a> {
    type Item = &'a f32;
    fn next(&mut self) -> Option<Self::Item> {
        self.offsets.next().map(|i| &self.data[i])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}
impl DoubleEndedIterator for Elements<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.offsets.next_back().map(|i| &self.data[i])
    }
}
impl ExactSizeIterator for Elements<'_> {}
impl FusedIterator for Elements<'_> {}

pub struct ElementsMut<'a> {
    base: *mut f32,
    offsets: LayoutOffsets<'a>,
    storage: PhantomData<&'a mut f32>,
}
impl<'a> Iterator for ElementsMut<'a> {
    type Item = &'a mut f32;
    fn next(&mut self) -> Option<Self::Item> {
        self.offsets.next().map(|index| {
            // SAFETY: binding proved bounds and injectivity over an exclusive slice.
            // Front/back cursors yield each logical element at most once.
            unsafe { &mut *self.base.add(index) }
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}
impl DoubleEndedIterator for ElementsMut<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.offsets.next_back().map(|index| {
            // SAFETY: same unique-address and exclusive-borrow proof as forward iteration;
            // the shared front/back cursor range cannot return an earlier element again.
            unsafe { &mut *self.base.add(index) }
        })
    }
}
impl ExactSizeIterator for ElementsMut<'_> {}
impl FusedIterator for ElementsMut<'_> {}

/// Read-only borrowed `bfloat16` (`u16` bit storage) view with prepared signed-stride geometry.
#[derive(Clone, Copy, Debug)]
pub struct Bf16View<'a> {
    pub(crate) data: &'a [u16],
    pub(crate) layout: &'a Layout,
}
impl<'a> Bf16View<'a> {
    pub fn from_slice(data: &'a [u16], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Bf16
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a u16> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [u16]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> BitsElements<'a> {
        BitsElements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    pub fn to_tensor(&self) -> Result<Bf16Tensor> {
        let mut output = Bf16Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.bits_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.bits_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
    pub fn to_f32_tensor(&self) -> Result<Tensor> {
        let mut output = Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            for (out, &bits) in output.data_mut().iter_mut().zip(source) {
                *out = bf16_to_f32(bits);
            }
        } else {
            for (out, &bits) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = bf16_to_f32(bits);
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed `bfloat16` view; requires a proved non-overlapping layout.
#[derive(Debug)]
pub struct Bf16ViewMut<'a> {
    pub(crate) data: &'a mut [u16],
    pub(crate) layout: &'a Layout,
}
impl<'a> Bf16ViewMut<'a> {
    pub fn from_slice(data: &'a mut [u16], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Bf16
    }
    pub fn as_view(&self) -> Bf16View<'_> {
        Bf16View {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut u16> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [u16]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> BitsElementsMut<'_> {
        BitsElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
}

/// Read-only borrowed IEEE `float16` (`u16` bit storage) view with prepared signed-stride geometry.
#[derive(Clone, Copy, Debug)]
pub struct F16View<'a> {
    pub(crate) data: &'a [u16],
    pub(crate) layout: &'a Layout,
}
impl<'a> F16View<'a> {
    pub fn from_slice(data: &'a [u16], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::F16
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a u16> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [u16]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> BitsElements<'a> {
        BitsElements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    pub fn to_tensor(&self) -> Result<F16Tensor> {
        let mut output = F16Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.bits_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.bits_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
    pub fn to_f32_tensor(&self) -> Result<Tensor> {
        let mut output = Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            for (out, &bits) in output.data_mut().iter_mut().zip(source) {
                *out = f16_to_f32(bits);
            }
        } else {
            for (out, &bits) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = f16_to_f32(bits);
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed IEEE `float16` view; requires a proved non-overlapping layout.
#[derive(Debug)]
pub struct F16ViewMut<'a> {
    pub(crate) data: &'a mut [u16],
    pub(crate) layout: &'a Layout,
}
impl<'a> F16ViewMut<'a> {
    pub fn from_slice(data: &'a mut [u16], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::F16
    }
    pub fn as_view(&self) -> F16View<'_> {
        F16View {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut u16> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [u16]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> BitsElementsMut<'_> {
        BitsElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
}

/// Read-only borrowed `u32` view with prepared signed-stride geometry.
#[derive(Clone, Copy, Debug)]
pub struct U32View<'a> {
    pub(crate) data: &'a [u32],
    pub(crate) layout: &'a Layout,
}
impl<'a> U32View<'a> {
    pub fn from_slice(data: &'a [u32], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a u32> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [u32]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> U32Elements<'a> {
        U32Elements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    pub fn to_tensor(&self) -> Result<U32Tensor> {
        let mut output = U32Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.data_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed `u32` view with a proved non-overlapping layout.
#[derive(Debug)]
pub struct U32ViewMut<'a> {
    pub(crate) data: &'a mut [u32],
    pub(crate) layout: &'a Layout,
}
impl<'a> U32ViewMut<'a> {
    pub fn from_slice(data: &'a mut [u32], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
    pub fn as_view(&self) -> U32View<'_> {
        U32View {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut u32> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [u32]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> U32ElementsMut<'_> {
        U32ElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
}

/// Read-only borrowed boolean view with prepared signed-stride geometry.
#[derive(Clone, Copy, Debug)]
pub struct BoolView<'a> {
    pub(crate) data: &'a [bool],
    pub(crate) layout: &'a Layout,
}
impl<'a> BoolView<'a> {
    pub fn from_slice(data: &'a [bool], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Bool
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a bool> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [bool]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> BoolElements<'a> {
        BoolElements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    pub fn to_tensor(&self) -> Result<BoolTensor> {
        let mut output = BoolTensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.data_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed boolean view with a proved non-overlapping layout.
#[derive(Debug)]
pub struct BoolViewMut<'a> {
    pub(crate) data: &'a mut [bool],
    pub(crate) layout: &'a Layout,
}
impl<'a> BoolViewMut<'a> {
    pub fn from_slice(data: &'a mut [bool], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Bool
    }
    pub fn as_view(&self) -> BoolView<'_> {
        BoolView {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut bool> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [bool]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> BoolElementsMut<'_> {
        BoolElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
}

/// Read-only borrowed complex64 view with strides measured in complex elements.
#[derive(Clone, Copy, Debug)]
pub struct Complex64View<'a> {
    pub(crate) data: &'a [Complex64],
    pub(crate) layout: &'a Layout,
}
impl<'a> Complex64View<'a> {
    pub fn from_slice(data: &'a [Complex64], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Complex64
    }
    pub fn get(&self, coordinates: &[usize]) -> Option<&'a Complex64> {
        self.layout.index(coordinates).map(|i| &self.data[i])
    }
    pub fn as_slice(&self) -> Option<&'a [Complex64]> {
        self.layout
            .is_contiguous()
            .then(|| &self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter(&self) -> Complex64Elements<'a> {
        Complex64Elements {
            data: self.data,
            offsets: self.layout.offsets(),
        }
    }
    pub fn as_real(&self) -> Result<Complex64RealView<'a>> {
        Complex64RealView::from_complex_slice(self.data, self.layout)
    }
    pub fn to_tensor(&self) -> Result<crate::Complex64Tensor> {
        let mut output = crate::Complex64Tensor::zeros(self.layout.shape().dims())?;
        if let Some(source) = self.as_slice() {
            output.data_mut().copy_from_slice(source);
        } else {
            for (out, value) in output.data_mut().iter_mut().zip(self.iter()) {
                *out = *value;
            }
        }
        Ok(output)
    }
}

/// Exclusive borrowed complex64 view with a proved non-overlapping layout.
#[derive(Debug)]
pub struct Complex64ViewMut<'a> {
    pub(crate) data: &'a mut [Complex64],
    pub(crate) layout: &'a Layout,
}
impl<'a> Complex64ViewMut<'a> {
    pub fn from_slice(data: &'a mut [Complex64], layout: &'a Layout) -> Result<Self> {
        layout.validate_storage(data.len())?;
        if !layout.is_non_overlapping() {
            return Err(Error::Unsupported(
                "mutable views require a proved non-overlapping layout".into(),
            ));
        }
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
    pub fn dtype(&self) -> DType {
        DType::Complex64
    }
    pub fn as_view(&self) -> Complex64View<'_> {
        Complex64View {
            data: self.data,
            layout: self.layout,
        }
    }
    pub fn get_mut(&mut self, coordinates: &[usize]) -> Option<&mut Complex64> {
        self.layout.index(coordinates).map(|i| &mut self.data[i])
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [Complex64]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
    pub fn iter_mut(&mut self) -> Complex64ElementsMut<'_> {
        Complex64ElementsMut {
            base: self.data.as_mut_ptr(),
            offsets: self.layout.offsets(),
            storage: PhantomData,
        }
    }
    pub fn as_real_mut(&mut self) -> Result<Complex64RealViewMut<'_>> {
        Complex64RealViewMut::from_complex_slice(self.data, self.layout)
    }
}

const _: () = {
    assert!(size_of::<Complex64>() == 2 * size_of::<f32>());
    assert!(align_of::<Complex64>() == align_of::<f32>());
};

impl Tensor {
    /// Bind complete FP32 pairs as complex values. The layout uses complex element units.
    /// Use `Layout::as_complex` to convert a strided FP32 pair layout before binding.
    pub fn view_as_complex<'a>(&'a self, layout: &'a Layout) -> Result<Complex64View<'a>> {
        let data = self.data();
        // SAFETY: repr(C) and the layout assertions guarantee adjacent f32 fields
        // and identical alignment. Restrict the borrow to complete initialized pairs.
        let pairs = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / 2) };
        Complex64View::from_slice(pairs, layout)
    }

    /// Bind complete FP32 pairs with exclusive access, using complex element strides.
    pub fn view_as_complex_mut<'a>(
        &'a mut self,
        layout: &'a Layout,
    ) -> Result<Complex64ViewMut<'a>> {
        let data = self.data_mut();
        // SAFETY: same representation as above, with an exclusive borrow of storage.
        let pairs =
            unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), data.len() / 2) };
        Complex64ViewMut::from_slice(pairs, layout)
    }
}

/// Zero-copy FP32 view of complex storage with a trailing real/imaginary axis.
#[derive(Clone, Debug)]
pub struct Complex64RealView<'a> {
    data: &'a [f32],
    layout: Layout,
}
impl<'a> Complex64RealView<'a> {
    pub(crate) fn from_complex_slice(data: &'a [Complex64], layout: &Layout) -> Result<Self> {
        let layout = layout.as_real()?;
        // SAFETY: repr(C) pairs are exactly two adjacent, initialized f32s.
        let data = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 2) };
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            data: self.data,
            layout: &self.layout,
        }
    }
    pub fn as_slice(&self) -> Option<&[f32]> {
        self.as_view().as_slice()
    }
    pub fn to_tensor(&self) -> Result<Tensor> {
        self.as_view().to_tensor()
    }
}

/// Exclusive zero-copy FP32 view of complex storage.
#[derive(Debug)]
pub struct Complex64RealViewMut<'a> {
    data: &'a mut [f32],
    layout: Layout,
}
impl<'a> Complex64RealViewMut<'a> {
    pub(crate) fn from_complex_slice(data: &'a mut [Complex64], layout: &Layout) -> Result<Self> {
        let layout = layout.as_real()?;
        // SAFETY: repr(C) pairs are adjacent f32s. The original exclusive
        // non-overlapping borrow gives each component a unique location.
        let data =
            unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), data.len() * 2) };
        Ok(Self { data, layout })
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn as_view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: self.data,
            layout: &self.layout,
        }
    }
    pub fn as_slice_mut(&mut self) -> Option<&mut [f32]> {
        self.layout
            .is_contiguous()
            .then(|| &mut self.data[self.layout.offset()..][..self.layout.shape().len()])
    }
}

macro_rules! define_elements {
    ($name:ident, $mut_name:ident, $ty:ty) => {
        pub struct $name<'a> {
            data: &'a [$ty],
            offsets: LayoutOffsets<'a>,
        }
        impl<'a> Iterator for $name<'a> {
            type Item = &'a $ty;
            fn next(&mut self) -> Option<Self::Item> {
                self.offsets.next().map(|i| &self.data[i])
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.offsets.size_hint()
            }
        }
        impl DoubleEndedIterator for $name<'_> {
            fn next_back(&mut self) -> Option<Self::Item> {
                self.offsets.next_back().map(|i| &self.data[i])
            }
        }
        impl ExactSizeIterator for $name<'_> {}
        impl FusedIterator for $name<'_> {}
        pub struct $mut_name<'a> {
            base: *mut $ty,
            offsets: LayoutOffsets<'a>,
            storage: PhantomData<&'a mut $ty>,
        }
        impl<'a> Iterator for $mut_name<'a> {
            type Item = &'a mut $ty;
            fn next(&mut self) -> Option<Self::Item> {
                self.offsets.next().map(|index| {
                    // SAFETY: the prepared layout proves bounds and injectivity. The
                    // front/back cursors yield each address at most once.
                    unsafe { &mut *self.base.add(index) }
                })
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.offsets.size_hint()
            }
        }
        impl DoubleEndedIterator for $mut_name<'_> {
            fn next_back(&mut self) -> Option<Self::Item> {
                self.offsets.next_back().map(|index| {
                    // SAFETY: the prepared layout proves bounds and injectivity. The
                    // front/back cursors yield each address at most once.
                    unsafe { &mut *self.base.add(index) }
                })
            }
        }
        impl ExactSizeIterator for $mut_name<'_> {}
        impl FusedIterator for $mut_name<'_> {}
    };
}
define_elements!(U32Elements, U32ElementsMut, u32);
define_elements!(BoolElements, BoolElementsMut, bool);
define_elements!(Complex64Elements, Complex64ElementsMut, Complex64);

/// Logical iterator over 16-bit floating-point storage bits (`Bf16` / `F16`).
pub struct BitsElements<'a> {
    data: &'a [u16],
    offsets: LayoutOffsets<'a>,
}
impl<'a> Iterator for BitsElements<'a> {
    type Item = &'a u16;
    fn next(&mut self) -> Option<Self::Item> {
        self.offsets.next().map(|i| &self.data[i])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}
impl DoubleEndedIterator for BitsElements<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.offsets.next_back().map(|i| &self.data[i])
    }
}
impl ExactSizeIterator for BitsElements<'_> {}
impl FusedIterator for BitsElements<'_> {}

/// Exclusive logical iterator over 16-bit floating-point storage bits (`Bf16` / `F16`).
pub struct BitsElementsMut<'a> {
    base: *mut u16,
    offsets: LayoutOffsets<'a>,
    storage: PhantomData<&'a mut u16>,
}
impl<'a> Iterator for BitsElementsMut<'a> {
    type Item = &'a mut u16;
    fn next(&mut self) -> Option<Self::Item> {
        self.offsets.next().map(|index| {
            // SAFETY: binding proved bounds and injectivity over an exclusive slice.
            // Front/back cursors yield each logical element at most once.
            unsafe { &mut *self.base.add(index) }
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}
impl DoubleEndedIterator for BitsElementsMut<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.offsets.next_back().map(|index| {
            // SAFETY: same unique-address and exclusive-borrow proof as forward iteration;
            // the shared front/back cursor range cannot return an earlier element again.
            unsafe { &mut *self.base.add(index) }
        })
    }
}
impl ExactSizeIterator for BitsElementsMut<'_> {}
impl FusedIterator for BitsElementsMut<'_> {}

/// Read-only borrowed explicitly typed host view.
#[derive(Clone, Copy, Debug)]
pub enum TypedView<'a> {
    F32(TensorView<'a>),
    Bf16(Bf16View<'a>),
    F16(F16View<'a>),
    U32(U32View<'a>),
    Bool(BoolView<'a>),
    Complex64(Complex64View<'a>),
}
impl<'a> TypedView<'a> {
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
    pub fn to_typed_tensor(&self) -> Result<TypedTensor> {
        match self {
            Self::F32(v) => Ok(TypedTensor::F32(v.to_tensor()?)),
            Self::Bf16(v) => Ok(TypedTensor::Bf16(v.to_tensor()?)),
            Self::F16(v) => Ok(TypedTensor::F16(v.to_tensor()?)),
            Self::U32(v) => Ok(TypedTensor::U32(v.to_tensor()?)),
            Self::Bool(v) => Ok(TypedTensor::Bool(v.to_tensor()?)),
            Self::Complex64(v) => Ok(TypedTensor::Complex64(v.to_tensor()?)),
        }
    }
    pub fn to_f32_tensor(&self) -> Result<Tensor> {
        match self {
            Self::F32(v) => v.to_tensor(),
            Self::Bf16(v) => v.to_f32_tensor(),
            Self::F16(v) => v.to_f32_tensor(),
            _ => Err(crate::error::invalid(
                "typed auxiliary and complex views have no implicit F32 view",
            )),
        }
    }
}

/// Exclusive borrowed explicitly typed host view.
#[derive(Debug)]
pub enum TypedViewMut<'a> {
    F32(TensorViewMut<'a>),
    Bf16(Bf16ViewMut<'a>),
    F16(F16ViewMut<'a>),
    U32(U32ViewMut<'a>),
    Bool(BoolViewMut<'a>),
    Complex64(Complex64ViewMut<'a>),
}
impl<'a> TypedViewMut<'a> {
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
    pub fn as_view(&self) -> TypedView<'_> {
        match self {
            Self::F32(v) => TypedView::F32(v.as_view()),
            Self::Bf16(v) => TypedView::Bf16(v.as_view()),
            Self::F16(v) => TypedView::F16(v.as_view()),
            Self::U32(v) => TypedView::U32(v.as_view()),
            Self::Bool(v) => TypedView::Bool(v.as_view()),
            Self::Complex64(v) => TypedView::Complex64(v.as_view()),
        }
    }
}
