//! Prepared explicit floating-point `Cast` forward and payload-free local VJP on CPU.
//!
//! Supports all nine pairs of `{F32, Bf16, F16} × {F32, Bf16, F16}` across arbitrary signed-stride
//! layouts with runtime AVX2 contiguous `F32 <-> Bf16` fast paths and exact IEEE round-to-nearest-even.
//! Because `Cast` is linear in storage projection up to rounding, `CastBackward` requires no saved
//! forward activations (`input_required() == false`).

use crate::{
    DType, GradientMode, Layout, Result, TypedView, TypedViewMut, bf16_to_f32, error::invalid,
    f16_to_f32, f32_to_bf16, f32_to_f16,
};

/// Validated explicit cast specification between two floating-point [`DType`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CastSpec {
    src: DType,
    dst: DType,
}

impl CastSpec {
    pub fn new(src: DType, dst: DType) -> Result<Self> {
        if !src.is_float() || !dst.is_float() {
            return Err(invalid(
                "CastSpec requires floating-point dtypes (F32, Bf16, F16)",
            ));
        }
        Ok(Self { src, dst })
    }
    pub const fn src(self) -> DType {
        self.src
    }
    pub const fn dst(self) -> DType {
        self.dst
    }
}

#[inline]
pub(crate) fn cast_scalar_f32_to_u16(value: f32, dst: DType) -> u16 {
    match dst {
        DType::Bf16 => f32_to_bf16(value),
        DType::F16 => f32_to_f16(value),
        _ => unreachable!(),
    }
}

#[inline]
pub(crate) fn cast_scalar_u16_to_f32(bits: u16, src: DType) -> f32 {
    match src {
        DType::Bf16 => bf16_to_f32(bits),
        DType::F16 => f16_to_f32(bits),
        _ => unreachable!(),
    }
}

// Keep each BF16 pair in its original 32-bit lane throughout elementwise work.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn unpack_bf16_pairs(
    bits: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    (
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(bits)),
        _mm256_castsi256_ps(_mm256_and_si256(bits, _mm256_set1_epi32(-65536))),
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn bf16_rne_bits(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let bits = _mm256_castps_si256(v);
    let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let rounded = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb));
    let nan = _mm256_or_si256(bits, _mm256_set1_epi32(0x0040_0000));
    _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(rounded),
        _mm256_castsi256_ps(nan),
        _mm256_cmp_ps(v, v, _CMP_UNORD_Q),
    ))
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn pack_bf16_pairs(
    even: std::arch::x86_64::__m256,
    odd: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_blend_epi16::<0xaa>(
        _mm256_srli_epi32::<16>(bf16_rne_bits(even)),
        bf16_rne_bits(odd),
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn f32x8_to_bf16x8(vals: std::arch::x86_64::__m256) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let out32 = _mm256_srli_epi32::<16>(bf16_rne_bits(vals));
    let lo = _mm256_castsi256_si128(out32);
    let hi = _mm256_extracti128_si256::<1>(out32);
    _mm_packus_epi32(lo, hi)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn cast_f32_to_bf16_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let n8 = n & !7;
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i < n8 {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            let packed = f32x8_to_bf16x8(v);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = f32_to_bf16(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn cast_f32_to_bf16_accumulate_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let n8 = n & !7;
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i < n8 {
            let d16 = _mm_loadu_si128(dst.as_ptr().add(i).cast());
            let d32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(d16)));
            let s32 = _mm256_loadu_ps(src.as_ptr().add(i));
            let packed = f32x8_to_bf16x8(_mm256_add_ps(d32, s32));
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            let dv = dst.get_unchecked_mut(i);
            *dv = f32_to_bf16(bf16_to_f32(*dv) + *src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn cast_bf16_to_bf16_accumulate_avx2(src: &[u16], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let n8 = n & !7;
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i < n8 {
            let d16 = _mm_loadu_si128(dst.as_ptr().add(i).cast());
            let s16 = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let d32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(d16)));
            let s32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(s16)));
            let packed = f32x8_to_bf16x8(_mm256_add_ps(d32, s32));
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            let dv = dst.get_unchecked_mut(i);
            *dv = f32_to_bf16(bf16_to_f32(*dv) + bf16_to_f32(*src.get_unchecked(i)));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn cast_bf16_to_f32_avx2(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let n8 = n & !7;
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i < n8 {
            let v16 = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let v32 = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v16));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), v32);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = bf16_to_f32(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn cast_bf16_to_f32_accumulate_avx2(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let n8 = n & !7;
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i < n8 {
            let s16 = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let s32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(s16)));
            let d32 = _mm256_loadu_ps(dst.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(d32, s32));
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += bf16_to_f32(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_sgd_update_avx2(param: &mut [u16], grad: &[u16], rate: f32) {
    use std::arch::x86_64::*;
    debug_assert_eq!(param.len(), grad.len());
    let n = param.len();
    let r = _mm256_set1_ps(rate);
    let pp = param.as_mut_ptr();
    let gp = grad.as_ptr();
    // SAFETY: caller verified AVX2 support and equal slice lengths; loops stay strictly in bounds.
    unsafe {
        let mut i = 0;
        while i + 16 <= n {
            let (p0, p1) = unpack_bf16_pairs(_mm256_loadu_si256(pp.add(i).cast()));
            let (g0, g1) = unpack_bf16_pairs(_mm256_loadu_si256(gp.add(i).cast()));
            let n0 = _mm256_sub_ps(p0, _mm256_mul_ps(r, g0));
            let n1 = _mm256_sub_ps(p1, _mm256_mul_ps(r, g1));
            _mm256_storeu_si256(pp.add(i).cast(), pack_bf16_pairs(n0, n1));
            i += 16;
        }
        while i + 8 <= n {
            let p16 = _mm_loadu_si128(pp.add(i).cast());
            let g16 = _mm_loadu_si128(gp.add(i).cast());
            let p32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(p16)));
            let g32 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(g16)));
            let next = _mm256_sub_ps(p32, _mm256_mul_ps(r, g32));
            let packed = f32x8_to_bf16x8(next);
            _mm_storeu_si128(pp.add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            let pv = pp.add(i);
            *pv = f32_to_bf16(bf16_to_f32(*pv) - rate * bf16_to_f32(*gp.add(i)));
            i += 1;
        }
    }
}

/// Elementwise `dst[i] = bf16_rne(f32(dst[i]) + f32(src[i]))` using AVX2 when available.
pub(crate) fn cast_bf16_to_bf16_accumulate(src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 verified; equal contiguous slice lengths verified above.
        unsafe { cast_bf16_to_bf16_accumulate_avx2(src, dst) };
        return;
    }
    for (out, &bits) in dst.iter_mut().zip(src) {
        *out = f32_to_bf16(bf16_to_f32(*out) + bf16_to_f32(bits));
    }
}

/// Elementwise `dst[i] = f16_rne(f32(dst[i]) + f32(src[i]))`.
pub(crate) fn cast_f16_to_f16_accumulate(src: &[u16], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    for (out, &bits) in dst.iter_mut().zip(src) {
        *out = f32_to_f16(f16_to_f32(*out) + f16_to_f32(bits));
    }
}

/// In-place `param[i] = bf16_rne(f32(param[i]) - rate * f32(grad[i]))` using AVX2 when available.
pub(crate) fn bf16_sgd_update_cpu(param: &mut [u16], grad: &[u16], rate: f32) {
    assert_eq!(param.len(), grad.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if param.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 verified; equal contiguous slice lengths verified above.
        unsafe { bf16_sgd_update_avx2(param, grad, rate) };
        return;
    }
    for (pv, &gv) in param.iter_mut().zip(grad) {
        *pv = f32_to_bf16(bf16_to_f32(*pv) - rate * bf16_to_f32(gv));
    }
}

fn cast_contig_overwrite(src: &TypedView<'_>, dst: &mut TypedViewMut<'_>) {
    match (src, dst) {
        (TypedView::F32(s), TypedViewMut::F32(d)) => {
            d.as_slice_mut()
                .unwrap()
                .copy_from_slice(s.as_slice().unwrap());
        }
        (TypedView::Bf16(s), TypedViewMut::Bf16(d)) => {
            d.as_slice_mut()
                .unwrap()
                .copy_from_slice(s.as_slice().unwrap());
        }
        (TypedView::F16(s), TypedViewMut::F16(d)) => {
            d.as_slice_mut()
                .unwrap()
                .copy_from_slice(s.as_slice().unwrap());
        }
        (TypedView::F32(s), TypedViewMut::Bf16(d)) => {
            let xs = s.as_slice().unwrap();
            let ys = d.as_slice_mut().unwrap();
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if xs.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified; contiguous slices have identical shape length.
                unsafe { cast_f32_to_bf16_avx2(xs, ys) };
                return;
            }
            for (y, &x) in ys.iter_mut().zip(xs) {
                *y = f32_to_bf16(x);
            }
        }
        (TypedView::Bf16(s), TypedViewMut::F32(d)) => {
            let xs = s.as_slice().unwrap();
            let ys = d.as_slice_mut().unwrap();
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if xs.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified; contiguous slices have identical shape length.
                unsafe { cast_bf16_to_f32_avx2(xs, ys) };
                return;
            }
            for (y, &x) in ys.iter_mut().zip(xs) {
                *y = bf16_to_f32(x);
            }
        }
        (TypedView::F32(s), TypedViewMut::F16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_f16(x);
            }
        }
        (TypedView::F16(s), TypedViewMut::F32(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f16_to_f32(x);
            }
        }
        (TypedView::Bf16(s), TypedViewMut::F16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_f16(bf16_to_f32(x));
            }
        }
        (TypedView::F16(s), TypedViewMut::Bf16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_bf16(f16_to_f32(x));
            }
        }
        _ => unreachable!("explicit floating-point cast received auxiliary storage"),
    }
}

fn cast_contig_accumulate(src: &TypedView<'_>, dst: &mut TypedViewMut<'_>) {
    match (src, dst) {
        (TypedView::F32(s), TypedViewMut::F32(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y += x;
            }
        }
        (TypedView::F32(s), TypedViewMut::Bf16(d)) => {
            let xs = s.as_slice().unwrap();
            let ys = d.as_slice_mut().unwrap();
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if xs.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified; contiguous slices have identical shape length.
                unsafe { cast_f32_to_bf16_accumulate_avx2(xs, ys) };
                return;
            }
            for (y, &x) in ys.iter_mut().zip(xs) {
                *y = f32_to_bf16(bf16_to_f32(*y) + x);
            }
        }
        (TypedView::Bf16(s), TypedViewMut::Bf16(d)) => {
            cast_bf16_to_bf16_accumulate(s.as_slice().unwrap(), d.as_slice_mut().unwrap());
        }
        (TypedView::Bf16(s), TypedViewMut::F32(d)) => {
            let xs = s.as_slice().unwrap();
            let ys = d.as_slice_mut().unwrap();
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if xs.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified; contiguous slices have identical shape length.
                unsafe { cast_bf16_to_f32_accumulate_avx2(xs, ys) };
                return;
            }
            for (y, &x) in ys.iter_mut().zip(xs) {
                *y += bf16_to_f32(x);
            }
        }
        (TypedView::F32(s), TypedViewMut::F16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_f16(f16_to_f32(*y) + x);
            }
        }
        (TypedView::F16(s), TypedViewMut::F32(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y += f16_to_f32(x);
            }
        }
        (TypedView::F16(s), TypedViewMut::F16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_f16(f16_to_f32(*y) + f16_to_f32(x));
            }
        }
        (TypedView::Bf16(s), TypedViewMut::F16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_f16(f16_to_f32(*y) + bf16_to_f32(x));
            }
        }
        (TypedView::F16(s), TypedViewMut::Bf16(d)) => {
            for (y, &x) in d
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(s.as_slice().unwrap())
            {
                *y = f32_to_bf16(bf16_to_f32(*y) + f16_to_f32(x));
            }
        }
        _ => unreachable!("explicit floating-point accumulation received auxiliary storage"),
    }
}

fn run_cast_cpu(src: &TypedView<'_>, dst: &mut TypedViewMut<'_>, accumulate: bool) {
    let n = src.layout().shape().len();
    if n == 0 {
        return;
    }
    if src.layout().is_contiguous() && dst.layout().is_contiguous() {
        if accumulate {
            cast_contig_accumulate(src, dst);
        } else {
            cast_contig_overwrite(src, dst);
        }
        return;
    }
    let src_dtype = src.dtype();
    let dst_dtype = dst.dtype();
    match (src, dst) {
        (TypedView::F32(s), TypedViewMut::F32(d)) => {
            for (out, &v) in d.iter_mut().zip(s.iter()) {
                if accumulate {
                    *out += v;
                } else {
                    *out = v;
                }
            }
        }
        (TypedView::F32(s), TypedViewMut::Bf16(d)) => {
            for (out, &v) in d.iter_mut().zip(s.iter()) {
                let val = if accumulate { bf16_to_f32(*out) + v } else { v };
                *out = f32_to_bf16(val);
            }
        }
        (TypedView::F32(s), TypedViewMut::F16(d)) => {
            for (out, &v) in d.iter_mut().zip(s.iter()) {
                let val = if accumulate { f16_to_f32(*out) + v } else { v };
                *out = f32_to_f16(val);
            }
        }
        (TypedView::Bf16(s), TypedViewMut::F32(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                let v = bf16_to_f32(bits);
                if accumulate {
                    *out += v;
                } else {
                    *out = v;
                }
            }
        }
        (TypedView::F16(s), TypedViewMut::F32(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                let v = f16_to_f32(bits);
                if accumulate {
                    *out += v;
                } else {
                    *out = v;
                }
            }
        }
        (TypedView::Bf16(s), TypedViewMut::Bf16(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                if accumulate {
                    *out = f32_to_bf16(bf16_to_f32(*out) + bf16_to_f32(bits));
                } else {
                    *out = bits;
                }
            }
        }
        (TypedView::F16(s), TypedViewMut::F16(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                if accumulate {
                    *out = f32_to_f16(f16_to_f32(*out) + f16_to_f32(bits));
                } else {
                    *out = bits;
                }
            }
        }
        (TypedView::Bf16(s), TypedViewMut::F16(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                let v = cast_scalar_u16_to_f32(bits, src_dtype);
                let val = if accumulate {
                    cast_scalar_u16_to_f32(*out, dst_dtype) + v
                } else {
                    v
                };
                *out = cast_scalar_f32_to_u16(val, dst_dtype);
            }
        }
        (TypedView::F16(s), TypedViewMut::Bf16(d)) => {
            for (out, &bits) in d.iter_mut().zip(s.iter()) {
                let v = cast_scalar_u16_to_f32(bits, src_dtype);
                let val = if accumulate {
                    cast_scalar_u16_to_f32(*out, dst_dtype) + v
                } else {
                    v
                };
                *out = cast_scalar_f32_to_u16(val, dst_dtype);
            }
        }
        _ => unreachable!("explicit floating-point cast received auxiliary storage"),
    }
}

/// Prepared CPU explicit floating-point `Cast` forward plan (zero hot allocations).
pub struct CastPlan {
    spec: CastSpec,
    input_layout: Layout,
    output_layout: Layout,
}

impl CastPlan {
    pub fn new(spec: CastSpec, input: &Layout, output: &Layout) -> Result<Self> {
        if input.shape() != output.shape() {
            return Err(invalid("cast input and output shapes differ"));
        }
        if !output.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "cast output layout must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            spec,
            input_layout: input.clone(),
            output_layout: output.clone(),
        })
    }

    pub fn spec(&self) -> CastSpec {
        self.spec
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    pub fn run(&self, input: &TypedView<'_>, output: &mut TypedViewMut<'_>) -> Result<()> {
        if input.dtype() != self.spec.src() || output.dtype() != self.spec.dst() {
            return Err(invalid("cast runtime dtypes differ from prepared plan"));
        }
        if input.layout() != &self.input_layout || output.layout() != &self.output_layout {
            return Err(invalid("cast layouts differ from prepared plan"));
        }
        run_cast_cpu(input, output, false);
        Ok(())
    }
}

/// Prepared CPU explicit `Cast` local VJP (`input_required() == false`, zero saved activations).
///
/// Maps upstream gradient of `dst` dtype back to input gradient of `src` dtype using exact RNE
/// (accumulating in FP32 before rounding when `mode == GradientMode::Accumulate`).
pub struct CastBackward {
    spec: CastSpec,
    upstream_layout: Layout,
    output_layout: Layout,
}

impl CastBackward {
    pub fn new(spec: CastSpec, upstream: &Layout, output: &Layout) -> Result<Self> {
        if upstream.shape() != output.shape() {
            return Err(invalid("cast backward upstream and output shapes differ"));
        }
        if !output.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "cast backward output layout must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            spec,
            upstream_layout: upstream.clone(),
            output_layout: output.clone(),
        })
    }

    pub fn spec(&self) -> CastSpec {
        self.spec
    }
    pub fn input_required(&self) -> bool {
        false
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    pub fn run(
        &self,
        upstream: &TypedView<'_>,
        output: &mut TypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        if upstream.dtype() != self.spec.dst() || output.dtype() != self.spec.src() {
            return Err(invalid(
                "cast backward runtime dtypes differ from prepared plan",
            ));
        }
        if upstream.layout() != &self.upstream_layout || output.layout() != &self.output_layout {
            return Err(invalid("cast backward layouts differ from prepared plan"));
        }
        run_cast_cpu(upstream, output, mode == GradientMode::Accumulate);
        Ok(())
    }
}
