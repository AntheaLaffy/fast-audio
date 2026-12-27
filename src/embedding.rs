//! Prepared differentiable token `Embedding` lookup and zero-atomic deterministic backward on CPU.
//!
//! Supports `F32`, `Bf16`, and `F16` embedding tables indexed by `I64` (`IndexTensor`) or `U32`
//! (`U32Tensor`), with runtime AVX2+FMA row accumulation on x86_64 and FP32 accumulation for
//! half-precision duplicate-index collisions.

use crate::{
    DType, GradientMode, IndexTensor, Result, Shape, Tensor, TypedTensor, bf16_to_f32,
    error::invalid, f16_to_f32, f32_to_bf16, f32_to_f16,
};

/// Validated geometry for token `Embedding`: `table [vocab_size, embed_dim]` indexed by
/// `indices [..index_shape]` -> `output [..index_shape, embed_dim]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingSpec {
    vocab_size: usize,
    embed_dim: usize,
    index_shape: Shape,
    output_shape: Shape,
    padding_idx: Option<i64>,
}

impl EmbeddingSpec {
    pub fn new(
        vocab_size: usize,
        embed_dim: usize,
        index_shape: &Shape,
        padding_idx: Option<i64>,
    ) -> Result<Self> {
        if vocab_size == 0 || embed_dim == 0 {
            return Err(invalid(
                "embedding vocab_size and embed_dim must be positive",
            ));
        }
        if let Some(pad) = padding_idx {
            if pad < 0 || (pad as u64) >= vocab_size as u64 {
                return Err(invalid("embedding padding_idx out of [0, vocab_size)"));
            }
        }
        let mut out_dims = index_shape.dims().to_vec();
        out_dims.push(embed_dim);
        let output_shape = Shape::new(out_dims)?;
        Ok(Self {
            vocab_size,
            embed_dim,
            index_shape: index_shape.clone(),
            output_shape,
            padding_idx,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }
    pub fn index_shape(&self) -> &Shape {
        &self.index_shape
    }
    pub fn output_shape(&self) -> &Shape {
        &self.output_shape
    }
    pub fn table_shape(&self) -> Result<Shape> {
        Shape::new([self.vocab_size, self.embed_dim])
    }
    pub fn padding_idx(&self) -> Option<i64> {
        self.padding_idx
    }
    pub fn num_indices(&self) -> usize {
        self.index_shape.len()
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn add_bf16_row_to_f32_avx2(dst: &mut [f32], src_bits: &[u16]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src_bits.as_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 16 <= n {
            let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                16,
            ));
            let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 8).cast())),
                16,
            ));
            let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), s0);
            let d1 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 8)), s1);
            _mm256_storeu_ps(dp.add(i), d0);
            _mm256_storeu_ps(dp.add(i + 8), d1);
            i += 16;
        }
        while i + 8 <= n {
            let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                16,
            ));
            let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), s0);
            _mm256_storeu_ps(dp.add(i), d0);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += bf16_to_f32(*src_bits.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_row_to_f32_avx2(dst: &mut [f32], src_bits: &[u16]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src_bits.as_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 8 <= n {
            let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                16,
            ));
            _mm256_storeu_ps(dp.add(i), s0);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = bf16_to_f32(*src_bits.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn f32_row_to_bf16_avx2(dst_bits: &mut [u16], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst_bits.len();
    let dp = dst_bits.as_mut_ptr();
    let sp = src.as_ptr();
    let one = _mm256_set1_epi32(1);
    let bias_base = _mm256_set1_epi32(0x7fff);
    let qnan_bit = _mm256_set1_epi32(0x0040);
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 8 <= n {
            let v = _mm256_loadu_ps(sp.add(i));
            let u = _mm256_castps_si256(v);
            let shifted = _mm256_srli_epi32(u, 16);
            let lsb = _mm256_and_si256(shifted, one);
            let rounded =
                _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(bias_base, lsb)), 16);
            let nan_mask = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            let res32 = _mm256_blendv_epi8(rounded, _mm256_or_si256(shifted, qnan_bit), nan_mask);
            let packed = _mm256_packus_epi32(res32, res32);
            let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm_storeu_si128(dp.add(i).cast(), _mm256_castsi256_si128(ordered));
            i += 8;
        }
        while i < n {
            *dst_bits.get_unchecked_mut(i) = f32_to_bf16(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn add_f16_row_to_f32_avx2(dst: &mut [f32], src_bits: &[u16]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src_bits.as_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2+F16C availability.
    unsafe {
        while i + 8 <= n {
            let s0 = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i).cast()));
            let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), s0);
            _mm256_storeu_ps(dp.add(i), d0);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += f16_to_f32(*src_bits.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f16_row_to_f32_avx2(dst: &mut [f32], src_bits: &[u16]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src_bits.as_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2+F16C availability.
    unsafe {
        while i + 8 <= n {
            _mm256_storeu_ps(
                dp.add(i),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i).cast())),
            );
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = f16_to_f32(*src_bits.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f32_row_to_f16_avx2(dst_bits: &mut [u16], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst_bits.len();
    let dp = dst_bits.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2+F16C availability.
    unsafe {
        while i + 8 <= n {
            let h = _mm256_cvtps_ph(_mm256_loadu_ps(sp.add(i)), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(dp.add(i).cast(), h);
            i += 8;
        }
        while i < n {
            *dst_bits.get_unchecked_mut(i) = f32_to_f16(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx2_f16c() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn add_half_row_to_f32_with<const IS_BF16: bool>(
    dst: &mut [f32],
    src_bits: &[u16],
    simd: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if simd && dst.len() >= 8 {
        if IS_BF16 {
            // SAFETY: caller verified AVX2 and equal slice lengths.
            unsafe { add_bf16_row_to_f32_avx2(dst, src_bits) };
            return;
        }
        // SAFETY: caller verified AVX2+F16C and equal slice lengths.
        unsafe { add_f16_row_to_f32_avx2(dst, src_bits) };
        return;
    }
    let _ = simd;
    if IS_BF16 {
        for (d, &b) in dst.iter_mut().zip(src_bits) {
            *d += bf16_to_f32(b);
        }
    } else {
        for (d, &b) in dst.iter_mut().zip(src_bits) {
            *d += f16_to_f32(b);
        }
    }
}

#[inline(always)]
pub(crate) fn half_row_to_f32_with<const IS_BF16: bool>(
    dst: &mut [f32],
    src_bits: &[u16],
    simd: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if simd && dst.len() >= 8 {
        if IS_BF16 {
            // SAFETY: caller verified AVX2 and equal slice lengths.
            unsafe { bf16_row_to_f32_avx2(dst, src_bits) };
            return;
        }
        // SAFETY: caller verified AVX2+F16C and equal slice lengths.
        unsafe { f16_row_to_f32_avx2(dst, src_bits) };
        return;
    }
    let _ = simd;
    if IS_BF16 {
        for (d, &b) in dst.iter_mut().zip(src_bits) {
            *d = bf16_to_f32(b);
        }
    } else {
        for (d, &b) in dst.iter_mut().zip(src_bits) {
            *d = f16_to_f32(b);
        }
    }
}

#[inline(always)]
pub(crate) fn f32_row_to_half_with<const IS_BF16: bool>(
    dst_bits: &mut [u16],
    src: &[f32],
    simd: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if simd && dst_bits.len() >= 8 {
        if IS_BF16 {
            // SAFETY: caller verified AVX2 and equal slice lengths.
            unsafe { f32_row_to_bf16_avx2(dst_bits, src) };
            return;
        }
        // SAFETY: caller verified AVX2+F16C and equal slice lengths.
        unsafe { f32_row_to_f16_avx2(dst_bits, src) };
        return;
    }
    let _ = simd;
    if IS_BF16 {
        for (d, &v) in dst_bits.iter_mut().zip(src) {
            *d = f32_to_bf16(v);
        }
    } else {
        for (d, &v) in dst_bits.iter_mut().zip(src) {
            *d = f32_to_f16(v);
        }
    }
}

pub(crate) trait IdxElem: Copy {
    fn as_usize(self) -> usize;
}
impl IdxElem for i64 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}
impl IdxElem for u32 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

pub(crate) enum IndexSlice<'a> {
    I64(&'a [i64]),
    U32(&'a [u32]),
}

impl<'a> IndexSlice<'a> {
    pub(crate) fn from_typed_validated(
        tensor: &'a TypedTensor,
        expected: &Shape,
        limit: usize,
    ) -> Result<Self> {
        tensor.shape().expect(expected.dims())?;
        match tensor {
            TypedTensor::I64(t) => {
                if let Some((lo, hi)) = t.cached_bounds() {
                    if lo < 0 || limit == 0 || (hi as u64) >= limit as u64 {
                        return Err(invalid(format!("index out of range [0, {limit})")));
                    }
                    return Ok(Self::I64(t.data()));
                }
                let s = Self::I64(t.data());
                s.validate_range(limit)?;
                Ok(s)
            }
            TypedTensor::U32(t) => {
                if let Some(hi) = t.cached_max() {
                    if limit == 0 || (hi as u64) >= limit as u64 {
                        return Err(invalid(format!("index out of range [0, {limit})")));
                    }
                    return Ok(Self::U32(t.data()));
                }
                let s = Self::U32(t.data());
                s.validate_range(limit)?;
                Ok(s)
            }
            other => Err(invalid(format!(
                "index tensor must be I64 or U32, got {:?}",
                other.dtype()
            ))),
        }
    }

    pub(crate) fn validate_index_tensor(tensor: &IndexTensor, limit: usize) -> Result<()> {
        if let Some((lo, hi)) = tensor.cached_bounds() {
            if lo < 0 || limit == 0 || (hi as u64) >= limit as u64 {
                return Err(invalid(format!("index out of range [0, {limit})")));
            }
            return Ok(());
        }
        IndexSlice::I64(tensor.data()).validate_range(limit)
    }

    pub(crate) fn validate_range(&self, limit: usize) -> Result<()> {
        match *self {
            Self::I64(slice) => {
                if slice.is_empty() {
                    return Ok(());
                }
                if limit == 0 {
                    return Err(invalid("index out of range [0, 0)"));
                }
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if slice.len() >= 16
                    && limit <= i64::MAX as usize
                    && std::arch::is_x86_feature_detected!("avx2")
                {
                    // SAFETY: AVX2 detected and `limit >= 1`.
                    if unsafe { !validate_range_i64_avx2(slice, (limit - 1) as i64) } {
                        return Err(invalid(format!("index out of range [0, {limit})")));
                    }
                    return Ok(());
                }
                let lim = limit as u64;
                let mut bad = false;
                for &v in slice {
                    bad |= (v as u64) >= lim;
                }
                if bad {
                    return Err(invalid(format!("index out of range [0, {limit})")));
                }
            }
            Self::U32(slice) => {
                if slice.is_empty() {
                    return Ok(());
                }
                if limit == 0 {
                    return Err(invalid("index out of range [0, 0)"));
                }
                if limit > u32::MAX as usize {
                    return Ok(());
                }
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if slice.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 detected and `1 <= limit <= u32::MAX`.
                    if unsafe { !validate_range_u32_avx2(slice, (limit - 1) as u32) } {
                        return Err(invalid(format!("index out of range [0, {limit})")));
                    }
                    return Ok(());
                }
                let lim = limit as u64;
                let mut bad = false;
                for &v in slice {
                    bad |= (v as u64) >= lim;
                }
                if bad {
                    return Err(invalid(format!("index out of range [0, {limit})")));
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn validate_range_i64_avx2(slice: &[i64], max_valid: i64) -> bool {
    use std::arch::x86_64::*;
    let n = slice.len();
    let p = slice.as_ptr();
    let zero = _mm256_setzero_si256();
    let maxv = _mm256_set1_epi64x(max_valid);
    let mut acc = zero;
    let mut i = 0usize;
    // SAFETY: AVX2 detected; every vector load stays within `slice`.
    unsafe {
        while i + 8 <= n {
            let v0 = _mm256_loadu_si256(p.add(i).cast());
            let v1 = _mm256_loadu_si256(p.add(i + 4).cast());
            let b0 = _mm256_or_si256(_mm256_cmpgt_epi64(zero, v0), _mm256_cmpgt_epi64(v0, maxv));
            let b1 = _mm256_or_si256(_mm256_cmpgt_epi64(zero, v1), _mm256_cmpgt_epi64(v1, maxv));
            acc = _mm256_or_si256(acc, _mm256_or_si256(b0, b1));
            i += 8;
        }
        while i + 4 <= n {
            let v0 = _mm256_loadu_si256(p.add(i).cast());
            let b0 = _mm256_or_si256(_mm256_cmpgt_epi64(zero, v0), _mm256_cmpgt_epi64(v0, maxv));
            acc = _mm256_or_si256(acc, b0);
            i += 4;
        }
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
        while i < n {
            let v = *p.add(i);
            if v < 0 || v > max_valid {
                return false;
            }
            i += 1;
        }
    }
    true
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn validate_range_u32_avx2(slice: &[u32], max_valid: u32) -> bool {
    use std::arch::x86_64::*;
    let n = slice.len();
    let p = slice.as_ptr();
    let bias = _mm256_set1_epi32(i32::MIN);
    let max_b = _mm256_set1_epi32((max_valid ^ 0x8000_0000) as i32);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    // SAFETY: AVX2 detected; every vector load stays within `slice`.
    unsafe {
        while i + 16 <= n {
            let v0 = _mm256_xor_si256(_mm256_loadu_si256(p.add(i).cast()), bias);
            let v1 = _mm256_xor_si256(_mm256_loadu_si256(p.add(i + 8).cast()), bias);
            let b0 = _mm256_cmpgt_epi32(v0, max_b);
            let b1 = _mm256_cmpgt_epi32(v1, max_b);
            acc = _mm256_or_si256(acc, _mm256_or_si256(b0, b1));
            i += 16;
        }
        while i + 8 <= n {
            let v0 = _mm256_xor_si256(_mm256_loadu_si256(p.add(i).cast()), bias);
            acc = _mm256_or_si256(acc, _mm256_cmpgt_epi32(v0, max_b));
            i += 8;
        }
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
        while i < n {
            if *p.add(i) > max_valid {
                return false;
            }
            i += 1;
        }
    }
    true
}

/// Prepared CPU `Embedding` forward plan (zero hot allocations).
pub struct EmbeddingPlan {
    spec: EmbeddingSpec,
}

impl EmbeddingPlan {
    pub fn new(spec: EmbeddingSpec) -> Self {
        Self { spec }
    }

    pub fn spec(&self) -> &EmbeddingSpec {
        &self.spec
    }

    pub fn run(&self, table: &Tensor, indices: &IndexTensor, output: &mut Tensor) -> Result<()> {
        table
            .shape()
            .expect(&[self.spec.vocab_size, self.spec.embed_dim])?;
        indices.shape().expect(self.spec.index_shape.dims())?;
        output.shape().expect(self.spec.output_shape.dims())?;

        IndexSlice::validate_index_tensor(indices, self.spec.vocab_size)?;
        let d = self.spec.embed_dim;
        embed_fwd_rows(table.data(), indices.data(), output.data_mut(), d);
        Ok(())
    }

    /// Typed CPU `Embedding` forward (`F32`/`Bf16`/`F16` table + `I64`/`U32` indices, zero casts).
    pub fn run_typed(
        &self,
        table: &TypedTensor,
        indices: &TypedTensor,
        output: &mut TypedTensor,
    ) -> Result<()> {
        table
            .shape()
            .expect(&[self.spec.vocab_size, self.spec.embed_dim])?;
        output.shape().expect(self.spec.output_shape.dims())?;
        if table.dtype() != output.dtype() || !table.dtype().is_float() {
            return Err(invalid(
                "embedding table and output must share a floating-point dtype",
            ));
        }
        let idx = IndexSlice::from_typed_validated(
            indices,
            &self.spec.index_shape,
            self.spec.vocab_size,
        )?;
        let d = self.spec.embed_dim;
        match (table, output, idx) {
            (TypedTensor::F32(w), TypedTensor::F32(out), IndexSlice::I64(s)) => {
                embed_fwd_rows(w.data(), s, out.data_mut(), d);
            }
            (TypedTensor::F32(w), TypedTensor::F32(out), IndexSlice::U32(s)) => {
                embed_fwd_rows(w.data(), s, out.data_mut(), d);
            }
            (TypedTensor::Bf16(w), TypedTensor::Bf16(out), IndexSlice::I64(s)) => {
                embed_fwd_rows(w.bits(), s, out.bits_mut(), d);
            }
            (TypedTensor::Bf16(w), TypedTensor::Bf16(out), IndexSlice::U32(s)) => {
                embed_fwd_rows(w.bits(), s, out.bits_mut(), d);
            }
            (TypedTensor::F16(w), TypedTensor::F16(out), IndexSlice::I64(s)) => {
                embed_fwd_rows(w.bits(), s, out.bits_mut(), d);
            }
            (TypedTensor::F16(w), TypedTensor::F16(out), IndexSlice::U32(s)) => {
                embed_fwd_rows(w.bits(), s, out.bits_mut(), d);
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn l3_cache_bytes() -> Option<usize> {
    use std::{
        arch::x86_64::{__cpuid, __cpuid_count},
        sync::OnceLock,
    };
    static L3: OnceLock<Option<usize>> = OnceLock::new();
    *L3.get_or_init(|| {
        // SAFETY: CPUID is available on x86_64. Check each namespace's maximum
        // leaf before querying Intel or AMD deterministic cache parameters.
        #[allow(unused_unsafe)]
        unsafe {
            for (base, leaf) in [(0, 4), (0x8000_0000, 0x8000_001d)] {
                if __cpuid(base).eax < leaf {
                    continue;
                }
                for sub in 0..16 {
                    let r = __cpuid_count(leaf, sub);
                    if r.eax & 31 == 0 {
                        break;
                    }
                    if (r.eax >> 5) & 7 == 3 {
                        let line = (r.ebx & 0xfff) as usize + 1;
                        let partitions = ((r.ebx >> 12) & 0x3ff) as usize + 1;
                        let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
                        return Some(line * partitions * ways * (r.ecx as usize + 1));
                    }
                }
            }
        }
        None
    })
}

// Two streams compete for the last-level cache. Keep cached stores if the
// host does not expose a deterministic cache descriptor.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn stream_output(bytes: usize) -> bool {
    l3_cache_bytes().is_some_and(|size| bytes > size / 2)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn embed_fwd_rows_avx2<T: Copy, I: IdxElem>(
    table: &[T],
    indices: &[I],
    out: &mut [T],
    d: usize,
    do_prefetch: bool,
    use_nt: bool,
) {
    use std::arch::x86_64::*;
    let row_bytes = d * size_of::<T>();
    let src_base = table.as_ptr().cast::<u8>();
    let dst_base = out.as_mut_ptr().cast::<u8>();
    let n = indices.len();
    // SAFETY: caller validated shapes, `row < V`, non-overlapping slices, and AVX2 support.
    unsafe {
        if use_nt {
            // Fast 16-byte-aligned streaming path (covers glibc malloc/mmap Vec at +16B):
            // 100% non-temporal stores across row boundaries -> 0 RFO and 0 L2 table eviction.
            if (row_bytes & 31) == 0 && ((dst_base as usize) & 15) == 0 {
                let aligned32 = ((dst_base as usize) & 31) == 0;
                for pos in 0..n {
                    if do_prefetch && pos + 4 < n {
                        let ahead =
                            src_base.add(indices.get_unchecked(pos + 4).as_usize() * row_bytes);
                        for line in (0..row_bytes.min(512)).step_by(64) {
                            _mm_prefetch(ahead.add(line).cast(), _MM_HINT_T0);
                        }
                    }
                    let sp = src_base.add(indices.get_unchecked(pos).as_usize() * row_bytes);
                    let dp = dst_base.add(pos * row_bytes);
                    let mut i = 0usize;
                    let limit = if aligned32 {
                        row_bytes
                    } else {
                        let h0 = _mm_loadu_si128(sp.cast());
                        _mm_stream_si128(dp.cast(), h0);
                        i = 16;
                        row_bytes - 16
                    };
                    while i + 256 <= limit {
                        let v0 = _mm256_loadu_si256(sp.add(i).cast());
                        let v1 = _mm256_loadu_si256(sp.add(i + 32).cast());
                        let v2 = _mm256_loadu_si256(sp.add(i + 64).cast());
                        let v3 = _mm256_loadu_si256(sp.add(i + 96).cast());
                        let v4 = _mm256_loadu_si256(sp.add(i + 128).cast());
                        let v5 = _mm256_loadu_si256(sp.add(i + 160).cast());
                        let v6 = _mm256_loadu_si256(sp.add(i + 192).cast());
                        let v7 = _mm256_loadu_si256(sp.add(i + 224).cast());
                        _mm256_stream_si256(dp.add(i).cast(), v0);
                        _mm256_stream_si256(dp.add(i + 32).cast(), v1);
                        _mm256_stream_si256(dp.add(i + 64).cast(), v2);
                        _mm256_stream_si256(dp.add(i + 96).cast(), v3);
                        _mm256_stream_si256(dp.add(i + 128).cast(), v4);
                        _mm256_stream_si256(dp.add(i + 160).cast(), v5);
                        _mm256_stream_si256(dp.add(i + 192).cast(), v6);
                        _mm256_stream_si256(dp.add(i + 224).cast(), v7);
                        i += 256;
                    }
                    while i + 32 <= limit {
                        let v0 = _mm256_loadu_si256(sp.add(i).cast());
                        _mm256_stream_si256(dp.add(i).cast(), v0);
                        i += 32;
                    }
                    if !aligned32 {
                        let t0 = _mm_loadu_si128(sp.add(i).cast());
                        _mm_stream_si128(dp.add(i).cast(), t0);
                    }
                }
                return;
            }
            for pos in 0..n {
                if do_prefetch && pos + 4 < n {
                    let next_row = indices.get_unchecked(pos + 4).as_usize();
                    let ahead = src_base.add(next_row * row_bytes);
                    for line in (0..row_bytes).step_by(64) {
                        _mm_prefetch(ahead.add(line).cast(), _MM_HINT_T0);
                    }
                }
                let row = indices.get_unchecked(pos).as_usize();
                let sp = src_base.add(row * row_bytes);
                let dp = dst_base.add(pos * row_bytes);
                // Align to a 64-byte cache line boundary so cached head/tail writes NEVER touch
                // the same cache line as `_mm256_stream_si256` non-temporal stores.
                let head = (64 - ((dp as usize) & 63)) & 63;
                let mut i = 0usize;
                if head != 0 {
                    std::ptr::copy_nonoverlapping(sp, dp, head);
                    i = head;
                }
                while i + 256 <= row_bytes {
                    let v0 = _mm256_loadu_si256(sp.add(i).cast());
                    let v1 = _mm256_loadu_si256(sp.add(i + 32).cast());
                    let v2 = _mm256_loadu_si256(sp.add(i + 64).cast());
                    let v3 = _mm256_loadu_si256(sp.add(i + 96).cast());
                    let v4 = _mm256_loadu_si256(sp.add(i + 128).cast());
                    let v5 = _mm256_loadu_si256(sp.add(i + 160).cast());
                    let v6 = _mm256_loadu_si256(sp.add(i + 192).cast());
                    let v7 = _mm256_loadu_si256(sp.add(i + 224).cast());
                    _mm256_stream_si256(dp.add(i).cast(), v0);
                    _mm256_stream_si256(dp.add(i + 32).cast(), v1);
                    _mm256_stream_si256(dp.add(i + 64).cast(), v2);
                    _mm256_stream_si256(dp.add(i + 96).cast(), v3);
                    _mm256_stream_si256(dp.add(i + 128).cast(), v4);
                    _mm256_stream_si256(dp.add(i + 160).cast(), v5);
                    _mm256_stream_si256(dp.add(i + 192).cast(), v6);
                    _mm256_stream_si256(dp.add(i + 224).cast(), v7);
                    i += 256;
                }
                while i + 64 <= row_bytes {
                    let v0 = _mm256_loadu_si256(sp.add(i).cast());
                    let v1 = _mm256_loadu_si256(sp.add(i + 32).cast());
                    _mm256_stream_si256(dp.add(i).cast(), v0);
                    _mm256_stream_si256(dp.add(i + 32).cast(), v1);
                    i += 64;
                }
                if i < row_bytes {
                    std::ptr::copy_nonoverlapping(sp.add(i), dp.add(i), row_bytes - i);
                }
            }
            return;
        }
        if !do_prefetch && row_bytes == 256 && ((dst_base as usize) & 15) == 0 {
            // Fully unrolled 32-byte-aligned cached path for 256B rows (0 inner loop, 0 split stores).
            if ((dst_base as usize) & 31) == 0 {
                for pos in 0..n {
                    let sp = src_base.add(indices.get_unchecked(pos).as_usize() * 256);
                    let dp = dst_base.add(pos * 256);
                    let v0 = _mm256_loadu_si256(sp.cast());
                    let v1 = _mm256_loadu_si256(sp.add(32).cast());
                    _mm256_store_si256(dp.cast(), v0);
                    _mm256_store_si256(dp.add(32).cast(), v1);
                    let v2 = _mm256_loadu_si256(sp.add(64).cast());
                    let v3 = _mm256_loadu_si256(sp.add(96).cast());
                    _mm256_store_si256(dp.add(64).cast(), v2);
                    _mm256_store_si256(dp.add(96).cast(), v3);
                    let v4 = _mm256_loadu_si256(sp.add(128).cast());
                    let v5 = _mm256_loadu_si256(sp.add(160).cast());
                    _mm256_store_si256(dp.add(128).cast(), v4);
                    _mm256_store_si256(dp.add(160).cast(), v5);
                    let v6 = _mm256_loadu_si256(sp.add(192).cast());
                    let v7 = _mm256_loadu_si256(sp.add(224).cast());
                    _mm256_store_si256(dp.add(192).cast(), v6);
                    _mm256_store_si256(dp.add(224).cast(), v7);
                }
            } else {
                for pos in 0..n {
                    let sp = src_base.add(indices.get_unchecked(pos).as_usize() * 256);
                    let dp = dst_base.add(pos * 256);
                    let h0 = _mm_loadu_si128(sp.cast());
                    let v0 = _mm256_loadu_si256(sp.add(16).cast());
                    _mm_store_si128(dp.cast(), h0);
                    _mm256_store_si256(dp.add(16).cast(), v0);
                    let v1 = _mm256_loadu_si256(sp.add(48).cast());
                    let v2 = _mm256_loadu_si256(sp.add(80).cast());
                    _mm256_store_si256(dp.add(48).cast(), v1);
                    _mm256_store_si256(dp.add(80).cast(), v2);
                    let v3 = _mm256_loadu_si256(sp.add(112).cast());
                    let v4 = _mm256_loadu_si256(sp.add(144).cast());
                    _mm256_store_si256(dp.add(112).cast(), v3);
                    _mm256_store_si256(dp.add(144).cast(), v4);
                    let v5 = _mm256_loadu_si256(sp.add(176).cast());
                    let v6 = _mm256_loadu_si256(sp.add(208).cast());
                    let t0 = _mm_loadu_si128(sp.add(240).cast());
                    _mm256_store_si256(dp.add(176).cast(), v5);
                    _mm256_store_si256(dp.add(208).cast(), v6);
                    _mm_store_si128(dp.add(240).cast(), t0);
                }
            }
            return;
        }
        if (row_bytes & 31) == 0
            && (do_prefetch || row_bytes < 512)
            && (256..=1024).contains(&row_bytes)
        {
            for pos in 0..n {
                if do_prefetch && pos + 4 < n {
                    let ahead = src_base.add(indices.get_unchecked(pos + 4).as_usize() * row_bytes);
                    for line in (0..row_bytes).step_by(64) {
                        _mm_prefetch(ahead.add(line).cast(), _MM_HINT_T0);
                    }
                }
                let sp = src_base.add(indices.get_unchecked(pos).as_usize() * row_bytes);
                let dp = dst_base.add(pos * row_bytes);
                let mut i = 0usize;
                while i + 256 <= row_bytes {
                    let v0 = _mm256_loadu_si256(sp.add(i).cast());
                    let v1 = _mm256_loadu_si256(sp.add(i + 32).cast());
                    let v2 = _mm256_loadu_si256(sp.add(i + 64).cast());
                    let v3 = _mm256_loadu_si256(sp.add(i + 96).cast());
                    _mm256_storeu_si256(dp.add(i).cast(), v0);
                    _mm256_storeu_si256(dp.add(i + 32).cast(), v1);
                    _mm256_storeu_si256(dp.add(i + 64).cast(), v2);
                    _mm256_storeu_si256(dp.add(i + 96).cast(), v3);
                    let v4 = _mm256_loadu_si256(sp.add(i + 128).cast());
                    let v5 = _mm256_loadu_si256(sp.add(i + 160).cast());
                    let v6 = _mm256_loadu_si256(sp.add(i + 192).cast());
                    let v7 = _mm256_loadu_si256(sp.add(i + 224).cast());
                    _mm256_storeu_si256(dp.add(i + 128).cast(), v4);
                    _mm256_storeu_si256(dp.add(i + 160).cast(), v5);
                    _mm256_storeu_si256(dp.add(i + 192).cast(), v6);
                    _mm256_storeu_si256(dp.add(i + 224).cast(), v7);
                    i += 256;
                }
                while i + 64 <= row_bytes {
                    let v0 = _mm256_loadu_si256(sp.add(i).cast());
                    let v1 = _mm256_loadu_si256(sp.add(i + 32).cast());
                    _mm256_storeu_si256(dp.add(i).cast(), v0);
                    _mm256_storeu_si256(dp.add(i + 32).cast(), v1);
                    i += 64;
                }
                while i + 32 <= row_bytes {
                    let v0 = _mm256_loadu_si256(sp.add(i).cast());
                    _mm256_storeu_si256(dp.add(i).cast(), v0);
                    i += 32;
                }
            }
            return;
        }
        for (pos, tok) in indices.iter().enumerate() {
            if do_prefetch && pos + 4 < n {
                let next_row = indices.get_unchecked(pos + 4).as_usize();
                let ahead = src_base.add(next_row * row_bytes);
                // Let the hardware prefetcher follow the rest of a long contiguous row.
                for line in (0..row_bytes.min(512)).step_by(64) {
                    _mm_prefetch(ahead.add(line).cast(), _MM_HINT_T0);
                }
            }
            std::ptr::copy_nonoverlapping(
                src_base.add(tok.as_usize() * row_bytes),
                dst_base.add(pos * row_bytes),
                row_bytes,
            );
        }
    }
}

fn embed_fwd_rows<T: Copy, I: IdxElem>(table: &[T], indices: &[I], out: &mut [T], d: usize) {
    let row_bytes = d * size_of::<T>();
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if (32..=4096).contains(&row_bytes) && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and caller validated all bounds.
        unsafe {
            let out_bytes = std::mem::size_of_val(out);
            let tbl_bytes = std::mem::size_of_val(table);
            let nt = row_bytes >= 256 && stream_output(out_bytes);
            embed_fwd_rows_avx2(table, indices, out, d, tbl_bytes > 512 * 1024, nt);
            if nt {
                std::arch::x86_64::_mm_sfence();
            }
        }
        return;
    }
    let src_base = table.as_ptr().cast::<u8>();
    let dst_base = out.as_mut_ptr().cast::<u8>();
    for (pos, &tok) in indices.iter().enumerate() {
        let row = tok.as_usize();
        // SAFETY: caller validated shapes (`table.len() == V*d`, `out.len() == N*d`)
        // and `validate_range(V)` proved `row < V`; shared `table` cannot alias `&mut out`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_base.add(row * row_bytes),
                dst_base.add(pos * row_bytes),
                row_bytes,
            );
        }
    }
}

/// Prepared CPU `Embedding` local VJP (`dTable` scatter-add in fixed token order).
pub struct EmbeddingBackward {
    spec: EmbeddingSpec,
    // Preallocated FP32 accumulation buffer for half-precision tables (0 B for FP32).
    acc_f32: std::cell::RefCell<Vec<f32>>,
    touched: std::cell::RefCell<Vec<usize>>,
    seen: std::cell::RefCell<Vec<u8>>,
}

impl EmbeddingBackward {
    pub fn new(spec: EmbeddingSpec) -> Self {
        Self::new_typed(spec, DType::F32)
    }

    /// Reserve the scratch for the intended table precision before the first call.
    pub fn new_typed(spec: EmbeddingSpec, dtype: DType) -> Self {
        let half_links = if dtype != DType::F32 {
            Self::half_row_links(&spec)
        } else {
            0
        };
        let (acc_f32, seen, touched) = if dtype == DType::F32 {
            (
                Vec::new(),
                Vec::new(),
                Vec::with_capacity(Self::row_links(&spec)),
            )
        } else if half_links > 0 {
            (
                vec![0.0f32; spec.embed_dim],
                Vec::new(),
                Vec::with_capacity(half_links),
            )
        } else {
            (
                vec![0.0f32; spec.vocab_size * spec.embed_dim],
                vec![0u8; spec.vocab_size],
                Vec::with_capacity(spec.num_indices().min(spec.vocab_size)),
            )
        };
        Self {
            spec,
            acc_f32: std::cell::RefCell::new(acc_f32),
            touched: std::cell::RefCell::new(touched),
            seen: std::cell::RefCell::new(seen),
        }
    }

    pub fn spec(&self) -> &EmbeddingSpec {
        &self.spec
    }

    // Inverted row-list for half-precision tables: avoids allocating a V*D FP32 scratch table
    // and replaces random RMW scatter traffic with L1-hot per-row FP32 accumulation + sequential
    // writeback in exact ascending token order.
    fn half_row_links(spec: &EmbeddingSpec) -> usize {
        let n = spec.num_indices();
        if spec.embed_dim >= 8 && n >= 64 && spec.vocab_size <= n.saturating_mul(16) {
            spec.vocab_size + n
        } else {
            0
        }
    }

    // An inverted list is useful when zeroing the full table would evict
    // early rows before the scatter reaches them. Bound its cost for sparse lookups.
    fn row_links(spec: &EmbeddingSpec) -> usize {
        let n = spec.num_indices();
        if spec.embed_dim >= 64
            && spec.vocab_size > 262144 / spec.embed_dim
            && spec.vocab_size <= n.saturating_mul(8)
        {
            spec.vocab_size + n
        } else {
            0
        }
    }

    /// Retained CPU scratch, excluding the input and output tensors.
    pub fn host_scratch_bytes(&self) -> usize {
        self.acc_f32.borrow().capacity() * size_of::<f32>()
            + self.touched.borrow().capacity() * size_of::<usize>()
            + self.seen.borrow().capacity()
    }

    pub fn run(
        &self,
        indices: &IndexTensor,
        upstream: &Tensor,
        grad_table: &mut Tensor,
        mode: GradientMode,
    ) -> Result<()> {
        indices.shape().expect(self.spec.index_shape.dims())?;
        upstream.shape().expect(self.spec.output_shape.dims())?;
        grad_table
            .shape()
            .expect(&[self.spec.vocab_size, self.spec.embed_dim])?;

        IndexSlice::validate_index_tensor(indices, self.spec.vocab_size)?;
        self.run_f32(indices.data(), upstream.data(), grad_table.data_mut(), mode);
        Ok(())
    }

    /// Typed CPU `Embedding` backward (`F32`/`Bf16`/`F16` + `I64`/`U32` indices).
    /// Half-precision tables accumulate in FP32 per unique touched row to prevent duplicate drift.
    pub fn run_typed(
        &self,
        indices: &TypedTensor,
        upstream: &TypedTensor,
        grad_table: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        upstream.shape().expect(self.spec.output_shape.dims())?;
        grad_table
            .shape()
            .expect(&[self.spec.vocab_size, self.spec.embed_dim])?;
        if upstream.dtype() != grad_table.dtype() || !grad_table.dtype().is_float() {
            return Err(invalid(
                "embedding upstream and grad_table must share a floating-point dtype",
            ));
        }
        let idx = IndexSlice::from_typed_validated(
            indices,
            &self.spec.index_shape,
            self.spec.vocab_size,
        )?;
        let d = self.spec.embed_dim;
        let v = self.spec.vocab_size;
        let pad = self.spec.padding_idx.map(|p| p as usize);

        match (upstream, grad_table, idx) {
            (TypedTensor::F32(dy), TypedTensor::F32(gw), IndexSlice::I64(s)) => {
                self.run_f32(s, dy.data(), gw.data_mut(), mode);
            }
            (TypedTensor::F32(dy), TypedTensor::F32(gw), IndexSlice::U32(s)) => {
                self.run_f32(s, dy.data(), gw.data_mut(), mode);
            }
            (TypedTensor::Bf16(dy), TypedTensor::Bf16(gw), IndexSlice::I64(s)) => {
                self.run_half::<true, i64>(s, dy.bits(), gw.bits_mut(), v, d, pad, mode);
            }
            (TypedTensor::Bf16(dy), TypedTensor::Bf16(gw), IndexSlice::U32(s)) => {
                self.run_half::<true, u32>(s, dy.bits(), gw.bits_mut(), v, d, pad, mode);
            }
            (TypedTensor::F16(dy), TypedTensor::F16(gw), IndexSlice::I64(s)) => {
                self.run_half::<false, i64>(s, dy.bits(), gw.bits_mut(), v, d, pad, mode);
            }
            (TypedTensor::F16(dy), TypedTensor::F16(gw), IndexSlice::U32(s)) => {
                self.run_half::<false, u32>(s, dy.bits(), gw.bits_mut(), v, d, pad, mode);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn run_f32<I: IdxElem>(&self, indices: &[I], dy: &[f32], gw: &mut [f32], mode: GradientMode) {
        let d = self.spec.embed_dim;
        let pad = self.spec.padding_idx.map(|p| p as usize);
        let size = Self::row_links(&self.spec);
        if size == 0 || mode == GradientMode::Accumulate {
            return embed_bwd_f32_rows(indices, dy, gw, d, pad, mode);
        }

        // Prepend in reverse order so every row's additions stay in token order.
        let end = indices.len();
        let mut links = self.touched.borrow_mut();
        links.resize(size, end);
        let (head, next) = links.split_at_mut(self.spec.vocab_size);
        head.fill(end);
        for (pos, tok) in indices.iter().enumerate().rev() {
            let row = tok.as_usize();
            if Some(row) != pad {
                next[pos] = std::mem::replace(&mut head[row], pos);
            }
        }
        for (row, dst) in gw.chunks_exact_mut(d).enumerate() {
            let mut pos = head[row];
            if pos == end {
                dst.fill(0.0);
                continue;
            }
            let first = &dy[pos * d..(pos + 1) * d];
            for (x, y) in dst.iter_mut().zip(first) {
                *x = 0.0 + y;
            }
            pos = next[pos];
            while pos != end {
                let src = &dy[pos * d..(pos + 1) * d];
                for (x, y) in dst.iter_mut().zip(src) {
                    *x += y;
                }
                pos = next[pos];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_half<const IS_BF16: bool, I: IdxElem>(
        &self,
        indices: &[I],
        dy_bits: &[u16],
        gw_bits: &mut [u16],
        v: usize,
        d: usize,
        pad: Option<usize>,
        mode: GradientMode,
    ) {
        let link_size = Self::half_row_links(&self.spec);
        if link_size > 0 {
            let n = indices.len();
            let mut links = self.touched.borrow_mut();
            links.resize(link_size, n);
            let (head, next) = links.split_at_mut(v);
            head.fill(n);
            for (pos, tok) in indices.iter().enumerate().rev() {
                let row = tok.as_usize();
                if Some(row) != pad {
                    // SAFETY: caller validated `row < v` and `pos < n`.
                    unsafe {
                        let h = head.get_unchecked_mut(row);
                        *next.get_unchecked_mut(pos) = *h;
                        *h = pos;
                    }
                }
            }
            let mut row_acc = self.acc_f32.borrow_mut();
            if row_acc.len() < d {
                row_acc.resize(d, 0.0);
            }
            let acc_slice = &mut row_acc[..d];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if IS_BF16 && d >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected; `head.len() == v`, `next.len() == n`, shapes validated.
                unsafe {
                    embed_bwd_bf16_linked_avx2(
                        head,
                        next,
                        dy_bits,
                        gw_bits,
                        acc_slice,
                        d,
                        n,
                        mode == GradientMode::Accumulate,
                    );
                }
                return;
            }
            let simd = if IS_BF16 { has_avx2() } else { has_avx2_f16c() };
            let accumulate = mode == GradientMode::Accumulate;
            for row in 0..v {
                let mut pos = head[row];
                let dst_row = &mut gw_bits[row * d..(row + 1) * d];
                if pos == n {
                    if !accumulate {
                        dst_row.fill(0);
                    }
                    continue;
                }
                if accumulate {
                    half_row_to_f32_with::<IS_BF16>(acc_slice, dst_row, simd);
                } else {
                    half_row_to_f32_with::<IS_BF16>(
                        acc_slice,
                        &dy_bits[pos * d..(pos + 1) * d],
                        simd,
                    );
                    pos = next[pos];
                }
                while pos != n {
                    add_half_row_to_f32_with::<IS_BF16>(
                        acc_slice,
                        &dy_bits[pos * d..(pos + 1) * d],
                        simd,
                    );
                    pos = next[pos];
                }
                f32_row_to_half_with::<IS_BF16>(dst_row, acc_slice, simd);
            }
            return;
        }
        if mode == GradientMode::Overwrite {
            gw_bits.fill(0);
        }
        let mut acc = self.acc_f32.borrow_mut();
        let mut touched = self.touched.borrow_mut();
        let mut seen = self.seen.borrow_mut();
        if acc.len() != v * d {
            acc.resize(v * d, 0.0);
        }
        if seen.len() != v {
            seen.resize(v, 0);
        }
        touched.clear();
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if IS_BF16 && d >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected and caller validated shapes & `row < v`.
            unsafe {
                embed_bwd_bf16_rows_avx2(
                    indices,
                    dy_bits,
                    gw_bits,
                    &mut acc,
                    &mut seen,
                    &mut touched,
                    d,
                    pad,
                    mode == GradientMode::Accumulate,
                );
            }
            return;
        }
        let simd = if IS_BF16 { has_avx2() } else { has_avx2_f16c() };
        for (pos, &tok) in indices.iter().enumerate() {
            let row = tok.as_usize();
            if Some(row) == pad {
                continue;
            }
            let base = row * d;
            // SAFETY: caller validated `row < v`, `seen.len() == v`, `acc.len() == v*d`,
            // `gw_bits.len() == v*d`, `dy_bits.len() == indices.len()*d`.
            unsafe {
                let flag = seen.get_unchecked_mut(row);
                if *flag == 0 {
                    *flag = 1;
                    touched.push(row);
                    if mode == GradientMode::Accumulate {
                        half_row_to_f32_with::<IS_BF16>(
                            acc.get_unchecked_mut(base..base + d),
                            gw_bits.get_unchecked(base..base + d),
                            simd,
                        );
                    } else {
                        acc.get_unchecked_mut(base..base + d).fill(0.0);
                    }
                }
                let src_base = pos * d;
                add_half_row_to_f32_with::<IS_BF16>(
                    acc.get_unchecked_mut(base..base + d),
                    dy_bits.get_unchecked(src_base..src_base + d),
                    simd,
                );
            }
        }
        for &row in touched.iter() {
            let base = row * d;
            // SAFETY: every `row` in `touched` satisfied `row < v`.
            unsafe {
                *seen.get_unchecked_mut(row) = 0;
                f32_row_to_half_with::<IS_BF16>(
                    gw_bits.get_unchecked_mut(base..base + d),
                    acc.get_unchecked(base..base + d),
                    simd,
                );
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn embed_bwd_bf16_linked_avx2(
    head: &[usize],
    next: &[usize],
    dy_bits: &[u16],
    gw_bits: &mut [u16],
    acc: &mut [f32],
    d: usize,
    end: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let v = head.len();
    let dy_p = dy_bits.as_ptr();
    let gw_p = gw_bits.as_mut_ptr();
    let acc_p = acc.as_mut_ptr();
    let one = _mm256_set1_epi32(1);
    let bias_base = _mm256_set1_epi32(0x7fff);
    let qnan_bit = _mm256_set1_epi32(0x0040);

    // SAFETY: caller validated shapes, `head.len() == v`, `next.len() == end`, `acc.len() >= d`.
    unsafe {
        for row in 0..v {
            let mut pos = *head.get_unchecked(row);
            let dp = gw_p.add(row * d);
            if pos == end {
                if !accumulate {
                    std::ptr::write_bytes(dp, 0, d);
                }
                continue;
            }
            let first_next = *next.get_unchecked(pos);
            if !accumulate && first_next == end {
                // Single hit: direct copy into `gw_bits` with zero FP32 round-trip.
                std::ptr::copy_nonoverlapping(dy_p.add(pos * d), dp, d);
                continue;
            }
            // Seed L1-hot `acc[0..d]` from existing `gw_bits` (Accumulate) or first `dy` hit.
            let seed_p = if accumulate {
                dp as *const u16
            } else {
                dy_p.add(pos * d)
            };
            let mut i = 0usize;
            while i + 32 <= d {
                let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(seed_p.add(i).cast())),
                    16,
                ));
                let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(seed_p.add(i + 8).cast())),
                    16,
                ));
                let s2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(seed_p.add(i + 16).cast())),
                    16,
                ));
                let s3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(seed_p.add(i + 24).cast())),
                    16,
                ));
                _mm256_storeu_ps(acc_p.add(i), s0);
                _mm256_storeu_ps(acc_p.add(i + 8), s1);
                _mm256_storeu_ps(acc_p.add(i + 16), s2);
                _mm256_storeu_ps(acc_p.add(i + 24), s3);
                i += 32;
            }
            while i + 8 <= d {
                let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(seed_p.add(i).cast())),
                    16,
                ));
                _mm256_storeu_ps(acc_p.add(i), s0);
                i += 8;
            }
            while i < d {
                *acc_p.add(i) = bf16_to_f32(*seed_p.add(i));
                i += 1;
            }
            if !accumulate {
                pos = first_next;
            }
            while pos != end {
                let nxt = *next.get_unchecked(pos);
                if nxt != end {
                    let np = dy_p.add(nxt * d);
                    _mm_prefetch(np.cast(), _MM_HINT_T0);
                    if d > 32 {
                        _mm_prefetch(np.add(32).cast(), _MM_HINT_T0);
                    }
                    if d > 64 {
                        _mm_prefetch(np.add(64).cast(), _MM_HINT_T0);
                    }
                    if d > 96 {
                        _mm_prefetch(np.add(96).cast(), _MM_HINT_T0);
                    }
                }
                let sp = dy_p.add(pos * d);
                let mut i = 0usize;
                while i + 32 <= d {
                    let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                        16,
                    ));
                    let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 8).cast())),
                        16,
                    ));
                    let s2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 16).cast())),
                        16,
                    ));
                    let s3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 24).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(
                        acc_p.add(i),
                        _mm256_add_ps(_mm256_loadu_ps(acc_p.add(i)), s0),
                    );
                    _mm256_storeu_ps(
                        acc_p.add(i + 8),
                        _mm256_add_ps(_mm256_loadu_ps(acc_p.add(i + 8)), s1),
                    );
                    _mm256_storeu_ps(
                        acc_p.add(i + 16),
                        _mm256_add_ps(_mm256_loadu_ps(acc_p.add(i + 16)), s2),
                    );
                    _mm256_storeu_ps(
                        acc_p.add(i + 24),
                        _mm256_add_ps(_mm256_loadu_ps(acc_p.add(i + 24)), s3),
                    );
                    i += 32;
                }
                while i + 8 <= d {
                    let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(
                        acc_p.add(i),
                        _mm256_add_ps(_mm256_loadu_ps(acc_p.add(i)), s0),
                    );
                    i += 8;
                }
                while i < d {
                    *acc_p.add(i) += bf16_to_f32(*sp.add(i));
                    i += 1;
                }
                pos = nxt;
            }
            // Write back L1-hot FP32 accumulator once to BF16.
            let mut i = 0usize;
            while i + 16 <= d {
                let v0 = _mm256_loadu_ps(acc_p.add(i));
                let u0 = _mm256_castps_si256(v0);
                let sh0 = _mm256_srli_epi32(u0, 16);
                let rnd0 = _mm256_srli_epi32(
                    _mm256_add_epi32(u0, _mm256_add_epi32(bias_base, _mm256_and_si256(sh0, one))),
                    16,
                );
                let nan0 = _mm256_castps_si256(_mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
                let r0 = _mm256_blendv_epi8(rnd0, _mm256_or_si256(sh0, qnan_bit), nan0);

                let v1 = _mm256_loadu_ps(acc_p.add(i + 8));
                let u1 = _mm256_castps_si256(v1);
                let sh1 = _mm256_srli_epi32(u1, 16);
                let rnd1 = _mm256_srli_epi32(
                    _mm256_add_epi32(u1, _mm256_add_epi32(bias_base, _mm256_and_si256(sh1, one))),
                    16,
                );
                let nan1 = _mm256_castps_si256(_mm256_cmp_ps(v1, v1, _CMP_UNORD_Q));
                let r1 = _mm256_blendv_epi8(rnd1, _mm256_or_si256(sh1, qnan_bit), nan1);

                let packed = _mm256_packus_epi32(r0, r1);
                _mm256_storeu_si256(dp.add(i).cast(), _mm256_permute4x64_epi64(packed, 0xD8));
                i += 16;
            }
            while i + 8 <= d {
                let v = _mm256_loadu_ps(acc_p.add(i));
                let u = _mm256_castps_si256(v);
                let shifted = _mm256_srli_epi32(u, 16);
                let lsb = _mm256_and_si256(shifted, one);
                let rounded =
                    _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(bias_base, lsb)), 16);
                let nan_mask = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
                let res32 =
                    _mm256_blendv_epi8(rounded, _mm256_or_si256(shifted, qnan_bit), nan_mask);
                let packed = _mm256_packus_epi32(res32, res32);
                let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                _mm_storeu_si128(dp.add(i).cast(), _mm256_castsi256_si128(ordered));
                i += 8;
            }
            while i < d {
                *dp.add(i) = f32_to_bf16(*acc_p.add(i));
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn embed_bwd_bf16_rows_avx2<I: IdxElem>(
    indices: &[I],
    dy_bits: &[u16],
    gw_bits: &mut [u16],
    acc: &mut [f32],
    seen: &mut [u8],
    touched: &mut Vec<usize>,
    d: usize,
    pad: Option<usize>,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let n = indices.len();
    let acc_p = acc.as_mut_ptr();
    let dy_p = dy_bits.as_ptr();
    let gw_p = gw_bits.as_mut_ptr();
    let one = _mm256_set1_epi32(1);
    let bias_base = _mm256_set1_epi32(0x7fff);
    let qnan_bit = _mm256_set1_epi32(0x0040);

    // SAFETY: caller validated shapes, `row < V`, and AVX2 availability.
    unsafe {
        for pos in 0..n {
            if pos + 2 < n {
                let next_row = indices.get_unchecked(pos + 2).as_usize();
                _mm_prefetch(acc_p.add(next_row * d).cast(), _MM_HINT_T0);
            }
            let row = indices.get_unchecked(pos).as_usize();
            if Some(row) == pad {
                continue;
            }
            let base = row * d;
            let dp = acc_p.add(base);
            let sp = dy_p.add(pos * d);
            let flag = seen.get_unchecked_mut(row);
            if *flag == 0 {
                *flag = 1;
                touched.push(row);
                let mut i = 0usize;
                if accumulate {
                    let gp = gw_p.add(base);
                    while i + 8 <= d {
                        let g0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(gp.add(i).cast())),
                            16,
                        ));
                        let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                            16,
                        ));
                        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(g0, s0));
                        i += 8;
                    }
                    while i < d {
                        *dp.add(i) = bf16_to_f32(*gp.add(i)) + bf16_to_f32(*sp.add(i));
                        i += 1;
                    }
                } else {
                    while i + 16 <= d {
                        let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                            16,
                        ));
                        let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 8).cast())),
                            16,
                        ));
                        _mm256_storeu_ps(dp.add(i), s0);
                        _mm256_storeu_ps(dp.add(i + 8), s1);
                        i += 16;
                    }
                    while i + 8 <= d {
                        let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                            16,
                        ));
                        _mm256_storeu_ps(dp.add(i), s0);
                        i += 8;
                    }
                    while i < d {
                        *dp.add(i) = bf16_to_f32(*sp.add(i));
                        i += 1;
                    }
                }
            } else {
                let mut i = 0usize;
                while i + 16 <= d {
                    let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                        16,
                    ));
                    let s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 8).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), s0));
                    _mm256_storeu_ps(
                        dp.add(i + 8),
                        _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 8)), s1),
                    );
                    i += 16;
                }
                while i + 8 <= d {
                    let s0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), s0));
                    i += 8;
                }
                while i < d {
                    *dp.add(i) += bf16_to_f32(*sp.add(i));
                    i += 1;
                }
            }
        }
        for &row in touched.iter() {
            *seen.get_unchecked_mut(row) = 0;
            let base = row * d;
            let sp = acc_p.add(base);
            let dp = gw_p.add(base);
            let mut i = 0usize;
            while i + 16 <= d {
                let v0 = _mm256_loadu_ps(sp.add(i));
                let u0 = _mm256_castps_si256(v0);
                let sh0 = _mm256_srli_epi32(u0, 16);
                let rnd0 = _mm256_srli_epi32(
                    _mm256_add_epi32(u0, _mm256_add_epi32(bias_base, _mm256_and_si256(sh0, one))),
                    16,
                );
                let nan0 = _mm256_castps_si256(_mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
                let r0 = _mm256_blendv_epi8(rnd0, _mm256_or_si256(sh0, qnan_bit), nan0);

                let v1 = _mm256_loadu_ps(sp.add(i + 8));
                let u1 = _mm256_castps_si256(v1);
                let sh1 = _mm256_srli_epi32(u1, 16);
                let rnd1 = _mm256_srli_epi32(
                    _mm256_add_epi32(u1, _mm256_add_epi32(bias_base, _mm256_and_si256(sh1, one))),
                    16,
                );
                let nan1 = _mm256_castps_si256(_mm256_cmp_ps(v1, v1, _CMP_UNORD_Q));
                let r1 = _mm256_blendv_epi8(rnd1, _mm256_or_si256(sh1, qnan_bit), nan1);

                let packed = _mm256_packus_epi32(r0, r1);
                _mm256_storeu_si256(dp.add(i).cast(), _mm256_permute4x64_epi64(packed, 0xD8));
                i += 16;
            }
            while i + 8 <= d {
                let v = _mm256_loadu_ps(sp.add(i));
                let u = _mm256_castps_si256(v);
                let shifted = _mm256_srli_epi32(u, 16);
                let lsb = _mm256_and_si256(shifted, one);
                let rounded =
                    _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(bias_base, lsb)), 16);
                let nan_mask = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
                let res32 =
                    _mm256_blendv_epi8(rounded, _mm256_or_si256(shifted, qnan_bit), nan_mask);
                let packed = _mm256_packus_epi32(res32, res32);
                let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                _mm_storeu_si128(dp.add(i).cast(), _mm256_castsi256_si128(ordered));
                i += 8;
            }
            while i < d {
                *dp.add(i) = f32_to_bf16(*sp.add(i));
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn embed_bwd_f32_rows_avx2<I: IdxElem>(
    indices: &[I],
    dy: &[f32],
    gw: &mut [f32],
    d: usize,
    pad: Option<usize>,
) {
    use std::arch::x86_64::*;
    let n = indices.len();
    let gw_p = gw.as_mut_ptr();
    let dy_p = dy.as_ptr();
    // SAFETY: caller validated shapes, `row < V`, and AVX2 availability.
    unsafe {
        for pos in 0..n {
            if pos + 2 < n {
                let next_row = indices.get_unchecked(pos + 2).as_usize();
                _mm_prefetch(gw_p.add(next_row * d).cast(), _MM_HINT_T0);
            }
            let row = indices.get_unchecked(pos).as_usize();
            if Some(row) == pad {
                continue;
            }
            let dp = gw_p.add(row * d);
            let sp = dy_p.add(pos * d);
            let mut i = 0usize;
            while i + 16 <= d {
                let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i)));
                let d1 = _mm256_add_ps(
                    _mm256_loadu_ps(dp.add(i + 8)),
                    _mm256_loadu_ps(sp.add(i + 8)),
                );
                _mm256_storeu_ps(dp.add(i), d0);
                _mm256_storeu_ps(dp.add(i + 8), d1);
                i += 16;
            }
            while i + 8 <= d {
                let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(sp.add(i)));
                _mm256_storeu_ps(dp.add(i), d0);
                i += 8;
            }
            while i < d {
                *dp.add(i) += *sp.add(i);
                i += 1;
            }
        }
    }
}

pub(crate) fn embed_bwd_f32_rows<I: IdxElem>(
    indices: &[I],
    dy: &[f32],
    gw: &mut [f32],
    d: usize,
    pad: Option<usize>,
    mode: GradientMode,
) {
    if mode == GradientMode::Overwrite {
        gw.fill(0.0);
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if d >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and caller validated shapes & bounds.
        unsafe { embed_bwd_f32_rows_avx2(indices, dy, gw, d, pad) };
        return;
    }
    for (pos, &tok) in indices.iter().enumerate() {
        let row = tok.as_usize();
        if Some(row) == pad {
            continue;
        }
        let dst_off = row * d;
        let src_off = pos * d;
        // SAFETY: caller validated shapes and `validate_range(V)` proved `row < V`.
        unsafe {
            for j in 0..d {
                *gw.get_unchecked_mut(dst_off + j) += *dy.get_unchecked(src_off + j);
            }
        }
    }
}
