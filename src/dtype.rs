//! Explicit storage data types, IEEE-754 round-to-nearest-even FP16/BF16 conversions,
//! execution precision policies, and typed host tensors (`Bf16Tensor`, `F16Tensor`,
//! `TypedTensor`, `IndexTensor`).

use crate::{
    Bf16View, Bf16ViewMut, BoolView, BoolViewMut, Complex64View, Complex64ViewMut, Error, F16View,
    F16ViewMut, Layout, Result, Shape, Tensor, TypedView, TypedViewMut, U32View, U32ViewMut,
    error::invalid,
};

/// Explicit element storage data type (no silent implicit precision conversions).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DType {
    #[default]
    F32 = 0,
    Bf16 = 1,
    F16 = 2,
    I64 = 3,
    U32 = 4,
    Bool = 5,
    Complex64 = 6,
}

impl DType {
    /// Element storage size in bytes.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::I64 => 8,
            Self::U32 => 4,
            Self::Bool => 1,
            Self::Complex64 => 8,
        }
    }

    /// Returns `true` for differentiable floating-point dtypes (`F32`, `Bf16`, `F16`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::Bf16 | Self::F16)
    }

    /// Returns `true` for non-differentiable integer and mask storage.
    #[inline]
    pub const fn is_auxiliary(self) -> bool {
        matches!(self, Self::I64 | Self::U32 | Self::Bool)
    }

    /// Returns `true` for complex FP32 storage.
    #[inline]
    pub const fn is_complex(self) -> bool {
        matches!(self, Self::Complex64)
    }
}

/// Explicit opt-in hardware execution precision policy.
///
/// Defaults to [`PrecisionPolicy::StrictFp32`] so all existing strict-FP32 paths remain
/// bit-for-bit unaffected unless a caller explicitly requests Tensor Core acceleration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum PrecisionPolicy {
    /// Strict IEEE-754 FP32 throughout (TF32 disabled, no implicit downcasts).
    #[default]
    StrictFp32 = 0,
    /// Opt-in TF32 Tensor Core math for FP32 GEMM/BMM/Conv (FP32 storage and accumulation).
    Tf32 = 1,
    /// Opt-in BF16 Tensor Core math with FP32 accumulation and FP32 master weights.
    Bf16Mixed = 2,
    /// Opt-in IEEE FP16 Tensor Core math with FP32 accumulation, master weights, and GradScaler.
    Fp16Mixed = 3,
}

/// Exact IEEE-754 round-to-nearest-even (`RNE`) conversion from `f32` to `bfloat16` (`u16` bits).
///
/// Matches CUDA `__float2bfloat16_rn` and PyTorch `tensor.to(torch.bfloat16)` across normal,
/// subnormal, zero, infinity, and quiet NaN values.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 {
        if frac != 0 {
            // Preserve quiet NaN payload and ensure the quiet bit is set.
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact lossless widening from `bfloat16` (`u16` bits) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact IEEE-754 round-to-nearest-even (`RNE`) conversion from `f32` to IEEE binary16 (`f16` bits).
///
/// Matches CUDA `__float2half_rn` and PyTorch `tensor.to(torch.float16)` across normal,
/// subnormal, overflow-to-infinity, signed-zero, and quiet NaN values.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        if frac != 0 {
            // Quiet NaN with preserved upper payload bits.
            let payload = (frac >> 13) as u16;
            return sign | 0x7e00 | payload;
        }
        return sign | 0x7c00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to signed infinity.
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        // Subnormal or underflow to signed zero.
        if unbiased < -25 {
            return sign;
        }
        let mant = 0x0080_0000u32 | frac;
        let shift = (-14 - unbiased) as u32 + 13; // in 14..=24
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = mant & mask;
        let mut out = mant >> shift;
        if rem > half || (rem == half && (out & 1) != 0) {
            out += 1;
        }
        return sign | (out as u16);
    }

    let f16_exp = (unbiased + 15) as u32;
    let rem = frac & 0x1fff;
    let mut f16_mant = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x0400 {
            // Mantissa carried into exponent.
            let next_exp = f16_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((f16_exp as u16) << 10) | (f16_mant as u16)
}

/// Exact lossless widening from IEEE binary16 (`f16` bits) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal f16 mantissa.
        let shift = frac.leading_zeros() - 21; // frac < 1024 -> leading_zeros in 22..=31 -> shift in 1..=10
        let mant = (frac << shift) & 0x03ff;
        let f32_exp = 127 - 14 - shift;
        return f32::from_bits(sign | (f32_exp << 23) | (mant << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (frac << 13));
    }
    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (frac << 13))
}

/// Owned, initialized, contiguous `bfloat16` host tensor (`u16` bit storage, 2 bytes/element).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bf16Tensor {
    shape: Shape,
    data: Vec<u16>,
}

impl Bf16Tensor {
    pub fn from_bits(dims: impl AsRef<[usize]>, data: Vec<u16>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("BF16 data length does not match shape"));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), 0);
        Ok(Self { shape, data })
    }

    /// Explicitly converts an FP32 [`Tensor`] to `bfloat16` using IEEE round-to-nearest-even.
    pub fn from_f32(tensor: &Tensor) -> Result<Self> {
        let shape = tensor.shape().clone();
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        for &v in tensor.data() {
            data.push(f32_to_bf16(v));
        }
        Ok(Self { shape, data })
    }

    /// Explicitly widens this `bfloat16` tensor to an FP32 [`Tensor`].
    pub fn to_f32(&self) -> Result<Tensor> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.data.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        for &b in &self.data {
            out.push(bf16_to_f32(b));
        }
        Tensor::from_vec(self.shape.dims(), out)
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::Bf16
    }
    pub fn bits(&self) -> &[u16] {
        &self.data
    }
    pub fn bits_mut(&mut self) -> &mut [u16] {
        &mut self.data
    }
    pub fn byte_len(&self) -> usize {
        std::mem::size_of_val(self.data.as_slice())
    }
    pub fn into_bits(self) -> Vec<u16> {
        self.data
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<Bf16View<'a>> {
        Bf16View::from_slice(&self.data, layout)
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<Bf16ViewMut<'a>> {
        Bf16ViewMut::from_slice(&mut self.data, layout)
    }
}

/// Owned, initialized, contiguous IEEE binary16 (`float16`) host tensor (`u16` bit storage, 2 bytes/element).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F16Tensor {
    shape: Shape,
    data: Vec<u16>,
}

impl F16Tensor {
    pub fn from_bits(dims: impl AsRef<[usize]>, data: Vec<u16>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("F16 data length does not match shape"));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), 0);
        Ok(Self { shape, data })
    }

    /// Explicitly converts an FP32 [`Tensor`] to `float16` using IEEE round-to-nearest-even.
    pub fn from_f32(tensor: &Tensor) -> Result<Self> {
        let shape = tensor.shape().clone();
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        for &v in tensor.data() {
            data.push(f32_to_f16(v));
        }
        Ok(Self { shape, data })
    }

    /// Explicitly widens this `float16` tensor to an FP32 [`Tensor`].
    pub fn to_f32(&self) -> Result<Tensor> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.data.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        for &b in &self.data {
            out.push(f16_to_f32(b));
        }
        Tensor::from_vec(self.shape.dims(), out)
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::F16
    }
    pub fn bits(&self) -> &[u16] {
        &self.data
    }
    pub fn bits_mut(&mut self) -> &mut [u16] {
        &mut self.data
    }
    pub fn byte_len(&self) -> usize {
        std::mem::size_of_val(self.data.as_slice())
    }
    pub fn into_bits(self) -> Vec<u16> {
        self.data
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<F16View<'a>> {
        F16View::from_slice(&self.data, layout)
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<F16ViewMut<'a>> {
        F16ViewMut::from_slice(&mut self.data, layout)
    }
}

/// Owned, initialized, contiguous unsigned 32-bit host tensor.
#[derive(Clone, Debug)]
pub struct U32Tensor {
    shape: Shape,
    data: Vec<u32>,
    max_val: Option<u32>,
}

impl PartialEq for U32Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.data == other.data
    }
}
impl Eq for U32Tensor {}

impl U32Tensor {
    pub fn from_vec(dims: impl AsRef<[usize]>, data: Vec<u32>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("U32 data length does not match shape"));
        }
        let max_val = data.iter().copied().max();
        Ok(Self {
            shape,
            data,
            max_val,
        })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), 0);
        let max_val = if data.is_empty() { None } else { Some(0) };
        Ok(Self {
            shape,
            data,
            max_val,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::U32
    }
    pub fn data(&self) -> &[u32] {
        &self.data
    }
    pub(crate) fn cached_max(&self) -> Option<u32> {
        self.max_val
    }
    pub fn data_mut(&mut self) -> &mut [u32] {
        self.max_val = None;
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<u32> {
        self.data
    }
    pub fn byte_len(&self) -> usize {
        self.data.len() * size_of::<u32>()
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<U32View<'a>> {
        U32View::from_slice(&self.data, layout)
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<U32ViewMut<'a>> {
        self.max_val = None;
        U32ViewMut::from_slice(&mut self.data, layout)
    }
}

/// Owned, initialized, contiguous boolean host tensor.
///
/// Booleans use one byte per element and never participate in implicit numeric casts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoolTensor {
    shape: Shape,
    data: Vec<bool>,
}

impl BoolTensor {
    pub fn from_vec(dims: impl AsRef<[usize]>, data: Vec<bool>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("Bool data length does not match shape"));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), false);
        Ok(Self { shape, data })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::Bool
    }
    pub fn data(&self) -> &[bool] {
        &self.data
    }
    pub fn data_mut(&mut self) -> &mut [bool] {
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<bool> {
        self.data
    }
    pub fn byte_len(&self) -> usize {
        self.data.len() * size_of::<bool>()
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<BoolView<'a>> {
        BoolView::from_slice(&self.data, layout)
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<BoolViewMut<'a>> {
        BoolViewMut::from_slice(&mut self.data, layout)
    }
}

/// One IEEE-754 complex64 value stored as an interleaved FP32 real/imaginary pair.
///
/// The type is named after the storage format used by PyTorch and NumPy. Its ABI is
/// deliberately stable so a contiguous slice can be viewed as `[f32]` without a copy.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f32,
    pub im: f32,
}

impl Complex64 {
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    pub fn abs_eps(self, eps: f32) -> f32 {
        let square = self
            .re
            .mul_add(self.re, self.im.mul_add(self.im, eps * eps));
        if square.is_normal() {
            return square.sqrt();
        }
        if self.re == 0. && self.im == 0. {
            return eps.abs();
        }
        // Avoid premature overflow and underflow when squaring extreme finite inputs.
        let (a, b, e) = (f64::from(self.re), f64::from(self.im), f64::from(eps));
        (a * a + b * b + e * e).sqrt() as f32
    }
}

/// Owned, initialized, contiguous complex64 host tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Complex64Tensor {
    shape: Shape,
    data: Vec<Complex64>,
}

impl Complex64Tensor {
    pub fn from_vec(dims: impl AsRef<[usize]>, data: Vec<Complex64>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("Complex64 data length does not match shape"));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), Complex64::default());
        Ok(Self { shape, data })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::Complex64
    }
    pub fn data(&self) -> &[Complex64] {
        &self.data
    }
    pub fn data_mut(&mut self) -> &mut [Complex64] {
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<Complex64> {
        self.data
    }
    pub fn byte_len(&self) -> usize {
        self.data.len() * size_of::<Complex64>()
    }
    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<Complex64View<'a>> {
        Complex64View::from_slice(&self.data, layout)
    }
    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<Complex64ViewMut<'a>> {
        Complex64ViewMut::from_slice(&mut self.data, layout)
    }

    /// Zero-copy view as an FP32 tensor with a trailing real/imaginary axis.
    pub fn as_real(&self) -> Result<crate::Complex64RealView<'_>> {
        let layout = Layout::contiguous(self.shape.dims())?;
        crate::Complex64RealView::from_complex_slice(&self.data, &layout)
    }

    /// Zero-copy exclusive view as an FP32 tensor with a trailing real/imaginary axis.
    pub fn as_real_mut(&mut self) -> Result<crate::Complex64RealViewMut<'_>> {
        let layout = Layout::contiguous(self.shape.dims())?;
        crate::Complex64RealViewMut::from_complex_slice(&mut self.data, &layout)
    }
}

/// Owned, initialized host storage for real, complex, index and mask values.
#[derive(Clone, Debug)]
pub enum TypedTensor {
    F32(Tensor),
    Bf16(Bf16Tensor),
    F16(F16Tensor),
    I64(IndexTensor),
    U32(U32Tensor),
    Bool(BoolTensor),
    Complex64(Complex64Tensor),
}

impl TypedTensor {
    pub fn zeros(dtype: DType, dims: impl AsRef<[usize]>) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32(Tensor::zeros(dims)?)),
            DType::Bf16 => Ok(Self::Bf16(Bf16Tensor::zeros(dims)?)),
            DType::F16 => Ok(Self::F16(F16Tensor::zeros(dims)?)),
            DType::I64 => Ok(Self::I64(IndexTensor::zeros(dims)?)),
            DType::U32 => Ok(Self::U32(U32Tensor::zeros(dims)?)),
            DType::Bool => Ok(Self::Bool(BoolTensor::zeros(dims)?)),
            DType::Complex64 => Ok(Self::Complex64(Complex64Tensor::zeros(dims)?)),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::Bf16(_) => DType::Bf16,
            Self::F16(_) => DType::F16,
            Self::I64(_) => DType::I64,
            Self::U32(_) => DType::U32,
            Self::Bool(_) => DType::Bool,
            Self::Complex64(_) => DType::Complex64,
        }
    }

    pub fn shape(&self) -> &Shape {
        match self {
            Self::F32(t) => t.shape(),
            Self::Bf16(t) => t.shape(),
            Self::F16(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::U32(t) => t.shape(),
            Self::Bool(t) => t.shape(),
            Self::Complex64(t) => t.shape(),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.shape().len() * self.dtype().byte_size()
    }

    pub fn as_f32(&self) -> Result<&Tensor> {
        match self {
            Self::F32(t) => Ok(t),
            other => Err(invalid(format!(
                "expected F32 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_f32_mut(&mut self) -> Result<&mut Tensor> {
        match self {
            Self::F32(t) => Ok(t),
            other => Err(invalid(format!(
                "expected F32 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_complex64(&self) -> Result<&Complex64Tensor> {
        match self {
            Self::Complex64(t) => Ok(t),
            other => Err(invalid(format!(
                "expected Complex64 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_complex64_mut(&mut self) -> Result<&mut Complex64Tensor> {
        match self {
            Self::Complex64(t) => Ok(t),
            other => Err(invalid(format!(
                "expected Complex64 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_bf16(&self) -> Result<&Bf16Tensor> {
        match self {
            Self::Bf16(t) => Ok(t),
            other => Err(invalid(format!(
                "expected Bf16 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_bf16_mut(&mut self) -> Result<&mut Bf16Tensor> {
        match self {
            Self::Bf16(t) => Ok(t),
            other => Err(invalid(format!(
                "expected Bf16 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_f16(&self) -> Result<&F16Tensor> {
        match self {
            Self::F16(t) => Ok(t),
            other => Err(invalid(format!(
                "expected F16 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn as_f16_mut(&mut self) -> Result<&mut F16Tensor> {
        match self {
            Self::F16(t) => Ok(t),
            other => Err(invalid(format!(
                "expected F16 tensor, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub fn to_f32(&self) -> Result<Tensor> {
        match self {
            Self::F32(t) => Ok(t.clone()),
            Self::Bf16(t) => t.to_f32(),
            Self::F16(t) => t.to_f32(),
            _ => Err(invalid(
                "typed auxiliary and complex tensors have no implicit F32 view",
            )),
        }
    }

    pub fn cast(&self, dst: DType) -> Result<Self> {
        if self.dtype() == dst {
            return Ok(self.clone());
        }
        let f32_val = self.to_f32()?;
        match dst {
            DType::F32 => Ok(Self::F32(f32_val)),
            DType::Bf16 => Ok(Self::Bf16(Bf16Tensor::from_f32(&f32_val)?)),
            DType::F16 => Ok(Self::F16(F16Tensor::from_f32(&f32_val)?)),
            _ => Err(invalid(
                "TypedTensor::cast can only target floating-point dtypes",
            )),
        }
    }

    pub fn view<'a>(&'a self, layout: &'a Layout) -> Result<TypedView<'a>> {
        match self {
            Self::F32(t) => Ok(TypedView::F32(t.view(layout)?)),
            Self::Bf16(t) => Ok(TypedView::Bf16(t.view(layout)?)),
            Self::F16(t) => Ok(TypedView::F16(t.view(layout)?)),
            Self::I64(_) => Err(invalid("I64 views use IndexTensor directly")),
            Self::U32(t) => Ok(TypedView::U32(t.view(layout)?)),
            Self::Bool(t) => Ok(TypedView::Bool(t.view(layout)?)),
            Self::Complex64(t) => Ok(TypedView::Complex64(t.view(layout)?)),
        }
    }

    pub fn view_mut<'a>(&'a mut self, layout: &'a Layout) -> Result<TypedViewMut<'a>> {
        match self {
            Self::F32(t) => Ok(TypedViewMut::F32(t.view_mut(layout)?)),
            Self::Bf16(t) => Ok(TypedViewMut::Bf16(t.view_mut(layout)?)),
            Self::F16(t) => Ok(TypedViewMut::F16(t.view_mut(layout)?)),
            Self::I64(_) => Err(invalid("I64 views use IndexTensor directly")),
            Self::U32(t) => Ok(TypedViewMut::U32(t.view_mut(layout)?)),
            Self::Bool(t) => Ok(TypedViewMut::Bool(t.view_mut(layout)?)),
            Self::Complex64(t) => Ok(TypedViewMut::Complex64(t.view_mut(layout)?)),
        }
    }
}

impl From<Tensor> for TypedTensor {
    fn from(value: Tensor) -> Self {
        Self::F32(value)
    }
}

impl From<Bf16Tensor> for TypedTensor {
    fn from(value: Bf16Tensor) -> Self {
        Self::Bf16(value)
    }
}

impl From<F16Tensor> for TypedTensor {
    fn from(value: F16Tensor) -> Self {
        Self::F16(value)
    }
}

impl From<IndexTensor> for TypedTensor {
    fn from(value: IndexTensor) -> Self {
        Self::I64(value)
    }
}

impl From<U32Tensor> for TypedTensor {
    fn from(value: U32Tensor) -> Self {
        Self::U32(value)
    }
}

impl From<BoolTensor> for TypedTensor {
    fn from(value: BoolTensor) -> Self {
        Self::Bool(value)
    }
}

impl From<Complex64Tensor> for TypedTensor {
    fn from(value: Complex64Tensor) -> Self {
        Self::Complex64(value)
    }
}

/// Owned, initialized, contiguous `i64` host index tensor for `Embedding`, `CrossEntropy`,
/// and `Gather`/`Scatter` primitives.
#[derive(Clone, Debug)]
pub struct IndexTensor {
    shape: Shape,
    data: Vec<i64>,
    bounds: Option<(i64, i64)>,
}

impl PartialEq for IndexTensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.data == other.data
    }
}
impl Eq for IndexTensor {}

impl IndexTensor {
    pub fn from_vec(dims: impl AsRef<[usize]>, data: Vec<i64>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.len() {
            return Err(invalid("index data length does not match shape"));
        }
        let bounds = if let Some(&first) = data.first() {
            let (mut lo, mut hi) = (first, first);
            for &v in &data[1..] {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            Some((lo, hi))
        } else {
            None
        };
        Ok(Self {
            shape,
            data,
            bounds,
        })
    }

    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.len())
            .map_err(|e| Error::Allocation(e.to_string()))?;
        data.resize(shape.len(), 0);
        let bounds = if data.is_empty() { None } else { Some((0, 0)) };
        Ok(Self {
            shape,
            data,
            bounds,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        DType::I64
    }
    pub fn data(&self) -> &[i64] {
        &self.data
    }
    pub(crate) fn cached_bounds(&self) -> Option<(i64, i64)> {
        self.bounds
    }
    pub fn data_mut(&mut self) -> &mut [i64] {
        self.bounds = None;
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<i64> {
        self.data
    }
}
