//! Prepared CPU plans for the small complex-valued primitives used by audio DSP.
//!
//! Complex tensors use the real Euclidean adjoint convention. For multiplication this
//! means `dA = dY * conj(B)` and `dB = dY * conj(A)`. Plans keep all layout metadata
//! immutable so execution accepts arbitrary signed strides without allocating, while
//! contiguous layouts dispatch to runtime AVX2+FMA fast paths on x86_64.

use crate::{
    Complex64, Complex64View, Complex64ViewMut, Error, GradientMode, Layout, Result, TensorView,
    TensorViewMut, error::invalid, pointwise::broadcast_dims,
};

/// Elementwise complex binary operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ComplexBinaryOp {
    Add,
    Sub,
    Mul,
}

impl ComplexBinaryOp {
    #[inline]
    fn apply(self, a: Complex64, b: Complex64) -> Complex64 {
        match self {
            Self::Add => Complex64::new(a.re + b.re, a.im + b.im),
            Self::Sub => Complex64::new(a.re - b.re, a.im - b.im),
            Self::Mul => Complex64::new(
                a.re.mul_add(b.re, -(a.im * b.im)),
                a.re.mul_add(b.im, a.im * b.re),
            ),
        }
    }
}

#[inline]
fn conj_mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.re.mul_add(b.re, a.im * b.im),
        a.im.mul_add(b.re, -(a.re * b.im)),
    )
}

fn require_same_layout(actual: &Layout, expected: &Layout, what: &str) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "{what} layout differs from the prepared plan"
        )))
    }
}

#[inline]
fn contiguous_slice<'a, T>(data: &'a [T], layout: &Layout) -> Option<&'a [T]> {
    layout
        .is_contiguous()
        .then(|| &data[layout.offset()..layout.offset() + layout.shape().len()])
}

#[inline]
fn contiguous_slice_mut<'a, T>(data: &'a mut [T], layout: &Layout) -> Option<&'a mut [T]> {
    layout
        .is_contiguous()
        .then(|| &mut data[layout.offset()..layout.offset() + layout.shape().len()])
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
const NT_STORE_COMPLEX_THRESHOLD: usize = 1024 * 1024; // 8 MiB Complex64 destination

#[cfg(all(target_arch = "x86_64", not(miri)))]
const NT_STORE_F32_THRESHOLD: usize = 2 * 1024 * 1024; // 8 MiB f32 destination

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn store_ps_maybe_nt<const NT: bool>(ptr: *mut f32, v: std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // SAFETY: when NT is true, caller aligned ptr to 32 bytes; in both cases 8 floats are in bounds.
    unsafe {
        if NT {
            _mm256_stream_ps(ptr, v);
        } else {
            _mm256_storeu_ps(ptr, v);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn conj_slice_avx2_overwrite<const NT: bool>(src: &[Complex64], dst: &mut [Complex64]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let sp = src.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let sign_im = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let mut i = 0;
    // SAFETY: src and dst have length n (2*n f32 values); all indices remain in bounds.
    unsafe {
        if NT || (n >= 32 && ((dp as usize) & 7) == 0) {
            while i < n && ((dp.add(i * 2) as usize) & 31) != 0 {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i)).conj();
                i += 1;
            }
        }
        while i + 8 <= n {
            let off = i * 2;
            let v0 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off)), sign_im);
            let v1 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off + 8)), sign_im);
            store_ps_maybe_nt::<NT>(dp.add(off), v0);
            store_ps_maybe_nt::<NT>(dp.add(off + 8), v1);
            i += 8;
        }
        while i + 4 <= n {
            let off = i * 2;
            let v0 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off)), sign_im);
            store_ps_maybe_nt::<NT>(dp.add(off), v0);
            i += 4;
        }
        if NT {
            _mm_sfence();
        }
        while i < n {
            *dst.get_unchecked_mut(i) = (*src.get_unchecked(i)).conj();
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn conj_slice_avx2(src: &[Complex64], dst: &mut [Complex64], accumulate: bool) {
    use std::arch::x86_64::*;
    if !accumulate {
        let dp_addr = dst.as_ptr() as usize;
        // SAFETY: AVX2+FMA active and slice lengths match; NT only when 8-byte aligned to reach 32B.
        unsafe {
            if dst.len() >= NT_STORE_COMPLEX_THRESHOLD && (dp_addr & 7) == 0 {
                conj_slice_avx2_overwrite::<true>(src, dst);
            } else {
                conj_slice_avx2_overwrite::<false>(src, dst);
            }
        }
        return;
    }
    let n = dst.len();
    let sp = src.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let sign_im = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let mut i = 0;
    // SAFETY: src and dst have length n (2*n f32 values); all indices remain in bounds.
    unsafe {
        while i + 8 <= n {
            let off = i * 2;
            let v0 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off)), sign_im);
            let v1 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off + 8)), sign_im);
            let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), v0);
            let d1 = _mm256_add_ps(_mm256_loadu_ps(dp.add(off + 8)), v1);
            _mm256_storeu_ps(dp.add(off), d0);
            _mm256_storeu_ps(dp.add(off + 8), d1);
            i += 8;
        }
        while i + 4 <= n {
            let off = i * 2;
            let v0 = _mm256_xor_ps(_mm256_loadu_ps(sp.add(off)), sign_im);
            let d0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), v0);
            _mm256_storeu_ps(dp.add(off), d0);
            i += 4;
        }
        while i < n {
            let s = (*src.get_unchecked(i)).conj();
            let d = dst.get_unchecked_mut(i);
            *d = Complex64::new(d.re + s.re, d.im + s.im);
            i += 1;
        }
    }
}

fn conj_slice(src: &[Complex64], dst: &mut [Complex64], accumulate: bool) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and src.len() == dst.len().
        unsafe { conj_slice_avx2(src, dst, accumulate) };
        return;
    }
    if accumulate {
        for (d, &s) in dst.iter_mut().zip(src) {
            let c = s.conj();
            *d = Complex64::new(d.re + c.re, d.im + c.im);
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s.conj();
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_slice_avx2_impl<const NT: bool>(
    op: ComplexBinaryOp,
    left: &[Complex64],
    right: &[Complex64],
    dst: &mut [Complex64],
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let ap = left.as_ptr().cast::<f32>();
    let bp = right.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0;
    // SAFETY: all slices have length n (2*n f32 values); indices stay strictly in bounds.
    unsafe {
        if NT || (n >= 32 && ((dp as usize) & 7) == 0) {
            while i < n && ((dp.add(i * 2) as usize) & 31) != 0 {
                *dst.get_unchecked_mut(i) =
                    op.apply(*left.get_unchecked(i), *right.get_unchecked(i));
                i += 1;
            }
        }
        match op {
            ComplexBinaryOp::Add => {
                while i + 8 <= n {
                    let off = i * 2;
                    let r0 =
                        _mm256_add_ps(_mm256_loadu_ps(ap.add(off)), _mm256_loadu_ps(bp.add(off)));
                    let r1 = _mm256_add_ps(
                        _mm256_loadu_ps(ap.add(off + 8)),
                        _mm256_loadu_ps(bp.add(off + 8)),
                    );
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    store_ps_maybe_nt::<NT>(dp.add(off + 8), r1);
                    i += 8;
                }
                while i + 4 <= n {
                    let off = i * 2;
                    let r0 =
                        _mm256_add_ps(_mm256_loadu_ps(ap.add(off)), _mm256_loadu_ps(bp.add(off)));
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    i += 4;
                }
            }
            ComplexBinaryOp::Sub => {
                while i + 8 <= n {
                    let off = i * 2;
                    let r0 =
                        _mm256_sub_ps(_mm256_loadu_ps(ap.add(off)), _mm256_loadu_ps(bp.add(off)));
                    let r1 = _mm256_sub_ps(
                        _mm256_loadu_ps(ap.add(off + 8)),
                        _mm256_loadu_ps(bp.add(off + 8)),
                    );
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    store_ps_maybe_nt::<NT>(dp.add(off + 8), r1);
                    i += 8;
                }
                while i + 4 <= n {
                    let off = i * 2;
                    let r0 =
                        _mm256_sub_ps(_mm256_loadu_ps(ap.add(off)), _mm256_loadu_ps(bp.add(off)));
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    i += 4;
                }
            }
            ComplexBinaryOp::Mul => {
                while i + 8 <= n {
                    let off = i * 2;
                    let a0 = _mm256_loadu_ps(ap.add(off));
                    let b0 = _mm256_loadu_ps(bp.add(off));
                    let a1 = _mm256_loadu_ps(ap.add(off + 8));
                    let b1 = _mm256_loadu_ps(bp.add(off + 8));
                    let r0 = _mm256_fmaddsub_ps(
                        _mm256_moveldup_ps(a0),
                        b0,
                        _mm256_mul_ps(_mm256_movehdup_ps(a0), _mm256_permute_ps::<0xB1>(b0)),
                    );
                    let r1 = _mm256_fmaddsub_ps(
                        _mm256_moveldup_ps(a1),
                        b1,
                        _mm256_mul_ps(_mm256_movehdup_ps(a1), _mm256_permute_ps::<0xB1>(b1)),
                    );
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    store_ps_maybe_nt::<NT>(dp.add(off + 8), r1);
                    i += 8;
                }
                while i + 4 <= n {
                    let off = i * 2;
                    let a0 = _mm256_loadu_ps(ap.add(off));
                    let b0 = _mm256_loadu_ps(bp.add(off));
                    let r0 = _mm256_fmaddsub_ps(
                        _mm256_moveldup_ps(a0),
                        b0,
                        _mm256_mul_ps(_mm256_movehdup_ps(a0), _mm256_permute_ps::<0xB1>(b0)),
                    );
                    store_ps_maybe_nt::<NT>(dp.add(off), r0);
                    i += 4;
                }
            }
        }
        if NT {
            _mm_sfence();
        }
        while i < n {
            *dst.get_unchecked_mut(i) = op.apply(*left.get_unchecked(i), *right.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_slice_avx2(
    op: ComplexBinaryOp,
    left: &[Complex64],
    right: &[Complex64],
    dst: &mut [Complex64],
) {
    let dp_addr = dst.as_ptr() as usize;
    // SAFETY: AVX2+FMA active and slice lengths match.
    unsafe {
        if dst.len() >= NT_STORE_COMPLEX_THRESHOLD && (dp_addr & 7) == 0 {
            binary_slice_avx2_impl::<true>(op, left, right, dst);
        } else {
            binary_slice_avx2_impl::<false>(op, left, right, dst);
        }
    }
}

fn binary_slice(
    op: ComplexBinaryOp,
    left: &[Complex64],
    right: &[Complex64],
    dst: &mut [Complex64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and all slices share equal length.
        unsafe { binary_slice_avx2(op, left, right, dst) };
        return;
    }
    for ((d, &a), &b) in dst.iter_mut().zip(left).zip(right) {
        *d = op.apply(a, b);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_slice_scalar_avx2(
    op: ComplexBinaryOp,
    vec: &[Complex64],
    scalar: Complex64,
    scalar_on_left: bool,
    dst: &mut [Complex64],
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vp = vec.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let s = _mm256_setr_ps(
        scalar.re, scalar.im, scalar.re, scalar.im, scalar.re, scalar.im, scalar.re, scalar.im,
    );
    let mut i = 0;
    // SAFETY: vec and dst both hold n complex elements (2*n f32 values).
    unsafe {
        match op {
            ComplexBinaryOp::Add => {
                while i + 4 <= n {
                    let off = i * 2;
                    _mm256_storeu_ps(dp.add(off), _mm256_add_ps(_mm256_loadu_ps(vp.add(off)), s));
                    i += 4;
                }
            }
            ComplexBinaryOp::Sub => {
                while i + 4 <= n {
                    let off = i * 2;
                    let v = _mm256_loadu_ps(vp.add(off));
                    let r = if scalar_on_left {
                        _mm256_sub_ps(s, v)
                    } else {
                        _mm256_sub_ps(v, s)
                    };
                    _mm256_storeu_ps(dp.add(off), r);
                    i += 4;
                }
            }
            ComplexBinaryOp::Mul => {
                let sr = _mm256_set1_ps(scalar.re);
                let si = _mm256_set1_ps(scalar.im);
                while i + 8 <= n {
                    let off = i * 2;
                    let v0 = _mm256_loadu_ps(vp.add(off));
                    let v1 = _mm256_loadu_ps(vp.add(off + 8));
                    let r0 = _mm256_fmaddsub_ps(
                        v0,
                        sr,
                        _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v0), si),
                    );
                    let r1 = _mm256_fmaddsub_ps(
                        v1,
                        sr,
                        _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v1), si),
                    );
                    _mm256_storeu_ps(dp.add(off), r0);
                    _mm256_storeu_ps(dp.add(off + 8), r1);
                    i += 8;
                }
                while i + 4 <= n {
                    let off = i * 2;
                    let v = _mm256_loadu_ps(vp.add(off));
                    let v_swap = _mm256_permute_ps::<0xB1>(v);
                    let r = _mm256_fmaddsub_ps(v, sr, _mm256_mul_ps(v_swap, si));
                    _mm256_storeu_ps(dp.add(off), r);
                    i += 4;
                }
            }
        }
        while i < n {
            let v = *vec.get_unchecked(i);
            *dst.get_unchecked_mut(i) = if scalar_on_left {
                op.apply(scalar, v)
            } else {
                op.apply(v, scalar)
            };
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_bcast_mul_right_rows_avx2(
    left: &[Complex64],
    right: &[Complex64],
    dst: &mut [Complex64],
    rows: usize,
    inner: usize,
    right_period: usize,
) {
    use std::arch::x86_64::*;
    let lp = left.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let mut r_idx = 0usize;
    // SAFETY: caller verified left.len() == dst.len() == rows * inner and right_period <= right.len().
    unsafe {
        for row in 0..rows {
            let scalar = *right.get_unchecked(r_idx);
            r_idx += 1;
            if r_idx == right_period {
                r_idx = 0;
            }
            let sr = _mm256_set1_ps(scalar.re);
            let si = _mm256_set1_ps(scalar.im);
            let row_off = row * inner * 2;
            let lp_row = lp.add(row_off);
            let dp_row = dp.add(row_off);
            let mut i = 0;
            if ((dp_row as usize) & 7) == 0 {
                if ((dp_row as usize) & 31) == 16 && inner >= 2 {
                    let v = _mm_loadu_ps(lp_row);
                    let sr128 = _mm256_castps256_ps128(sr);
                    let si128 = _mm256_castps256_ps128(si);
                    let r = _mm_fmaddsub_ps(v, sr128, _mm_mul_ps(_mm_permute_ps::<0xB1>(v), si128));
                    _mm_storeu_ps(dp_row, r);
                    i = 2;
                } else {
                    while i < inner && ((dp_row.add(i * 2) as usize) & 31) != 0 {
                        let idx = row * inner + i;
                        *dst.get_unchecked_mut(idx) =
                            ComplexBinaryOp::Mul.apply(*left.get_unchecked(idx), scalar);
                        i += 1;
                    }
                }
            }
            while i + 16 <= inner {
                let off = i * 2;
                let v0 = _mm256_loadu_ps(lp_row.add(off));
                let v1 = _mm256_loadu_ps(lp_row.add(off + 8));
                let v2 = _mm256_loadu_ps(lp_row.add(off + 16));
                let v3 = _mm256_loadu_ps(lp_row.add(off + 24));
                let r0 =
                    _mm256_fmaddsub_ps(v0, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v0), si));
                let r1 =
                    _mm256_fmaddsub_ps(v1, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v1), si));
                let r2 =
                    _mm256_fmaddsub_ps(v2, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v2), si));
                let r3 =
                    _mm256_fmaddsub_ps(v3, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v3), si));
                _mm256_storeu_ps(dp_row.add(off), r0);
                _mm256_storeu_ps(dp_row.add(off + 8), r1);
                _mm256_storeu_ps(dp_row.add(off + 16), r2);
                _mm256_storeu_ps(dp_row.add(off + 24), r3);
                i += 16;
            }
            while i + 8 <= inner {
                let off = i * 2;
                let v0 = _mm256_loadu_ps(lp_row.add(off));
                let v1 = _mm256_loadu_ps(lp_row.add(off + 8));
                let r0 =
                    _mm256_fmaddsub_ps(v0, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v0), si));
                let r1 =
                    _mm256_fmaddsub_ps(v1, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v1), si));
                _mm256_storeu_ps(dp_row.add(off), r0);
                _mm256_storeu_ps(dp_row.add(off + 8), r1);
                i += 8;
            }
            while i + 4 <= inner {
                let off = i * 2;
                let v0 = _mm256_loadu_ps(lp_row.add(off));
                let r0 =
                    _mm256_fmaddsub_ps(v0, sr, _mm256_mul_ps(_mm256_permute_ps::<0xB1>(v0), si));
                _mm256_storeu_ps(dp_row.add(off), r0);
                i += 4;
            }
            while i < inner {
                let idx = row * inner + i;
                *dst.get_unchecked_mut(idx) =
                    ComplexBinaryOp::Mul.apply(*left.get_unchecked(idx), scalar);
                i += 1;
            }
        }
    }
}

fn binary_slice_scalar(
    op: ComplexBinaryOp,
    vec: &[Complex64],
    scalar: Complex64,
    scalar_on_left: bool,
    dst: &mut [Complex64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and slice lengths match.
        unsafe { binary_slice_scalar_avx2(op, vec, scalar, scalar_on_left, dst) };
        return;
    }
    for (d, &v) in dst.iter_mut().zip(vec) {
        *d = if scalar_on_left {
            op.apply(scalar, v)
        } else {
            op.apply(v, scalar)
        };
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_bwd_reduce_row_avx2(
    op: ComplexBinaryOp,
    operand: usize,
    other: Option<&[Complex64]>,
    upstream: &[Complex64],
) -> Complex64 {
    use std::arch::x86_64::*;
    let n = upstream.len();
    let yp = upstream.as_ptr().cast::<f32>();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: upstream and optional other have length n (2*n f32 values).
    unsafe {
        match op {
            ComplexBinaryOp::Add => {
                while i + 4 <= n {
                    acc = _mm256_add_ps(acc, _mm256_loadu_ps(yp.add(i * 2)));
                    i += 4;
                }
            }
            ComplexBinaryOp::Sub if operand == 0 => {
                while i + 4 <= n {
                    acc = _mm256_add_ps(acc, _mm256_loadu_ps(yp.add(i * 2)));
                    i += 4;
                }
            }
            ComplexBinaryOp::Sub => {
                while i + 4 <= n {
                    acc = _mm256_sub_ps(acc, _mm256_loadu_ps(yp.add(i * 2)));
                    i += 4;
                }
            }
            ComplexBinaryOp::Mul => {
                let op_ptr = other.unwrap().as_ptr().cast::<f32>();
                while i + 4 <= n {
                    let off = i * 2;
                    let y = _mm256_loadu_ps(yp.add(off));
                    let o = _mm256_loadu_ps(op_ptr.add(off));
                    let prod = _mm256_fmsubadd_ps(
                        y,
                        _mm256_moveldup_ps(o),
                        _mm256_mul_ps(_mm256_permute_ps::<0xB1>(y), _mm256_movehdup_ps(o)),
                    );
                    acc = _mm256_add_ps(acc, prod);
                    i += 4;
                }
            }
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut re = (lanes[0] + lanes[2]) + (lanes[4] + lanes[6]);
        let mut im = (lanes[1] + lanes[3]) + (lanes[5] + lanes[7]);
        while i < n {
            let y = *upstream.get_unchecked(i);
            let v = match op {
                ComplexBinaryOp::Add => y,
                ComplexBinaryOp::Sub if operand == 0 => y,
                ComplexBinaryOp::Sub => Complex64::new(-y.re, -y.im),
                ComplexBinaryOp::Mul => conj_mul(y, *other.unwrap().get_unchecked(i)),
            };
            re += v.re;
            im += v.im;
            i += 1;
        }
        Complex64::new(re, im)
    }
}

fn binary_bwd_reduce_row(
    op: ComplexBinaryOp,
    operand: usize,
    other: Option<&[Complex64]>,
    upstream: &[Complex64],
) -> Complex64 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and slice lengths match.
        return unsafe { binary_bwd_reduce_row_avx2(op, operand, other, upstream) };
    }
    let mut sum = Complex64::default();
    for (idx, &dy) in upstream.iter().enumerate() {
        let v = match op {
            ComplexBinaryOp::Add => dy,
            ComplexBinaryOp::Sub if operand == 0 => dy,
            ComplexBinaryOp::Sub => Complex64::new(-dy.re, -dy.im),
            ComplexBinaryOp::Mul => conj_mul(dy, other.unwrap()[idx]),
        };
        sum = Complex64::new(sum.re + v.re, sum.im + v.im);
    }
    sum
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn binary_bwd_slice_avx2(
    op: ComplexBinaryOp,
    operand: usize,
    other: Option<&[Complex64]>,
    upstream: &[Complex64],
    dst: &mut [Complex64],
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let yp = upstream.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0;
    // SAFETY: upstream, dst, and optional other all have length n (2*n f32 values).
    unsafe {
        match op {
            ComplexBinaryOp::Add => {
                if accumulate {
                    while i + 4 <= n {
                        let off = i * 2;
                        let r = _mm256_add_ps(
                            _mm256_loadu_ps(dp.add(off)),
                            _mm256_loadu_ps(yp.add(off)),
                        );
                        _mm256_storeu_ps(dp.add(off), r);
                        i += 4;
                    }
                    while i < n {
                        let y = *upstream.get_unchecked(i);
                        let d = dst.get_unchecked_mut(i);
                        *d = Complex64::new(d.re + y.re, d.im + y.im);
                        i += 1;
                    }
                } else {
                    dst.copy_from_slice(upstream);
                }
            }
            ComplexBinaryOp::Sub if operand == 0 => {
                if accumulate {
                    while i + 4 <= n {
                        let off = i * 2;
                        let r = _mm256_add_ps(
                            _mm256_loadu_ps(dp.add(off)),
                            _mm256_loadu_ps(yp.add(off)),
                        );
                        _mm256_storeu_ps(dp.add(off), r);
                        i += 4;
                    }
                    while i < n {
                        let y = *upstream.get_unchecked(i);
                        let d = dst.get_unchecked_mut(i);
                        *d = Complex64::new(d.re + y.re, d.im + y.im);
                        i += 1;
                    }
                } else {
                    dst.copy_from_slice(upstream);
                }
            }
            ComplexBinaryOp::Sub => {
                let neg = _mm256_set1_ps(-0.0);
                if accumulate {
                    while i + 4 <= n {
                        let off = i * 2;
                        let r = _mm256_sub_ps(
                            _mm256_loadu_ps(dp.add(off)),
                            _mm256_loadu_ps(yp.add(off)),
                        );
                        _mm256_storeu_ps(dp.add(off), r);
                        i += 4;
                    }
                    while i < n {
                        let y = *upstream.get_unchecked(i);
                        let d = dst.get_unchecked_mut(i);
                        *d = Complex64::new(d.re - y.re, d.im - y.im);
                        i += 1;
                    }
                } else {
                    while i + 4 <= n {
                        let off = i * 2;
                        let r = _mm256_xor_ps(_mm256_loadu_ps(yp.add(off)), neg);
                        _mm256_storeu_ps(dp.add(off), r);
                        i += 4;
                    }
                    while i < n {
                        let y = *upstream.get_unchecked(i);
                        *dst.get_unchecked_mut(i) = Complex64::new(-y.re, -y.im);
                        i += 1;
                    }
                }
            }
            ComplexBinaryOp::Mul => {
                let other = other.unwrap();
                let op_ptr = other.as_ptr().cast::<f32>();
                if accumulate {
                    while i + 4 <= n {
                        let off = i * 2;
                        let y = _mm256_loadu_ps(yp.add(off));
                        let o = _mm256_loadu_ps(op_ptr.add(off));
                        let prod = _mm256_fmsubadd_ps(
                            y,
                            _mm256_moveldup_ps(o),
                            _mm256_mul_ps(_mm256_permute_ps::<0xB1>(y), _mm256_movehdup_ps(o)),
                        );
                        let sum = _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), prod);
                        _mm256_storeu_ps(dp.add(off), sum);
                        i += 4;
                    }
                    while i < n {
                        let v = conj_mul(*upstream.get_unchecked(i), *other.get_unchecked(i));
                        let d = dst.get_unchecked_mut(i);
                        *d = Complex64::new(d.re + v.re, d.im + v.im);
                        i += 1;
                    }
                } else {
                    let use_nt = n >= NT_STORE_COMPLEX_THRESHOLD && ((dp as usize) & 7) == 0;
                    if use_nt {
                        while i < n && ((dp.add(i * 2) as usize) & 31) != 0 {
                            *dst.get_unchecked_mut(i) =
                                conj_mul(*upstream.get_unchecked(i), *other.get_unchecked(i));
                            i += 1;
                        }
                        while i + 8 <= n {
                            let off = i * 2;
                            let y0 = _mm256_loadu_ps(yp.add(off));
                            let o0 = _mm256_loadu_ps(op_ptr.add(off));
                            let y1 = _mm256_loadu_ps(yp.add(off + 8));
                            let o1 = _mm256_loadu_ps(op_ptr.add(off + 8));
                            let p0 = _mm256_fmsubadd_ps(
                                y0,
                                _mm256_moveldup_ps(o0),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y0),
                                    _mm256_movehdup_ps(o0),
                                ),
                            );
                            let p1 = _mm256_fmsubadd_ps(
                                y1,
                                _mm256_moveldup_ps(o1),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y1),
                                    _mm256_movehdup_ps(o1),
                                ),
                            );
                            _mm256_stream_ps(dp.add(off), p0);
                            _mm256_stream_ps(dp.add(off + 8), p1);
                            i += 8;
                        }
                        while i + 4 <= n {
                            let off = i * 2;
                            let y0 = _mm256_loadu_ps(yp.add(off));
                            let o0 = _mm256_loadu_ps(op_ptr.add(off));
                            let p0 = _mm256_fmsubadd_ps(
                                y0,
                                _mm256_moveldup_ps(o0),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y0),
                                    _mm256_movehdup_ps(o0),
                                ),
                            );
                            _mm256_stream_ps(dp.add(off), p0);
                            i += 4;
                        }
                        _mm_sfence();
                    } else {
                        if n >= 32 && ((dp as usize) & 7) == 0 {
                            while i < n && ((dp.add(i * 2) as usize) & 31) != 0 {
                                *dst.get_unchecked_mut(i) =
                                    conj_mul(*upstream.get_unchecked(i), *other.get_unchecked(i));
                                i += 1;
                            }
                        }
                        while i + 8 <= n {
                            let off = i * 2;
                            let y0 = _mm256_loadu_ps(yp.add(off));
                            let o0 = _mm256_loadu_ps(op_ptr.add(off));
                            let y1 = _mm256_loadu_ps(yp.add(off + 8));
                            let o1 = _mm256_loadu_ps(op_ptr.add(off + 8));
                            let p0 = _mm256_fmsubadd_ps(
                                y0,
                                _mm256_moveldup_ps(o0),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y0),
                                    _mm256_movehdup_ps(o0),
                                ),
                            );
                            let p1 = _mm256_fmsubadd_ps(
                                y1,
                                _mm256_moveldup_ps(o1),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y1),
                                    _mm256_movehdup_ps(o1),
                                ),
                            );
                            _mm256_storeu_ps(dp.add(off), p0);
                            _mm256_storeu_ps(dp.add(off + 8), p1);
                            i += 8;
                        }
                        while i + 4 <= n {
                            let off = i * 2;
                            let y0 = _mm256_loadu_ps(yp.add(off));
                            let o0 = _mm256_loadu_ps(op_ptr.add(off));
                            let p0 = _mm256_fmsubadd_ps(
                                y0,
                                _mm256_moveldup_ps(o0),
                                _mm256_mul_ps(
                                    _mm256_permute_ps::<0xB1>(y0),
                                    _mm256_movehdup_ps(o0),
                                ),
                            );
                            _mm256_storeu_ps(dp.add(off), p0);
                            i += 4;
                        }
                    }
                    while i < n {
                        *dst.get_unchecked_mut(i) =
                            conj_mul(*upstream.get_unchecked(i), *other.get_unchecked(i));
                        i += 1;
                    }
                }
            }
        }
    }
}

fn binary_bwd_slice(
    op: ComplexBinaryOp,
    operand: usize,
    other: Option<&[Complex64]>,
    upstream: &[Complex64],
    dst: &mut [Complex64],
    accumulate: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and all slices have identical lengths.
        unsafe { binary_bwd_slice_avx2(op, operand, other, upstream, dst, accumulate) };
        return;
    }
    match op {
        ComplexBinaryOp::Add => {
            if accumulate {
                for (d, &y) in dst.iter_mut().zip(upstream) {
                    *d = Complex64::new(d.re + y.re, d.im + y.im);
                }
            } else {
                dst.copy_from_slice(upstream);
            }
        }
        ComplexBinaryOp::Sub if operand == 0 => {
            if accumulate {
                for (d, &y) in dst.iter_mut().zip(upstream) {
                    *d = Complex64::new(d.re + y.re, d.im + y.im);
                }
            } else {
                dst.copy_from_slice(upstream);
            }
        }
        ComplexBinaryOp::Sub => {
            if accumulate {
                for (d, &y) in dst.iter_mut().zip(upstream) {
                    *d = Complex64::new(d.re - y.re, d.im - y.im);
                }
            } else {
                for (d, &y) in dst.iter_mut().zip(upstream) {
                    *d = Complex64::new(-y.re, -y.im);
                }
            }
        }
        ComplexBinaryOp::Mul => {
            let other = other.unwrap();
            if accumulate {
                for ((d, &y), &o) in dst.iter_mut().zip(upstream).zip(other) {
                    let v = conj_mul(y, o);
                    *d = Complex64::new(d.re + v.re, d.im + v.im);
                }
            } else {
                for ((d, &y), &o) in dst.iter_mut().zip(upstream).zip(other) {
                    *d = conj_mul(y, o);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_slice_avx2_impl<const NT: bool>(src: &[Complex64], dst: &mut [f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let sp = src.as_ptr().cast::<f32>();
    let dp = dst.as_mut_ptr();
    let eps2 = _mm256_set1_ps(eps * eps);
    let flt_min = _mm256_set1_ps(f32::MIN_POSITIVE);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    // SAFETY: src has n complex elements (2*n f32s) and dst has n f32s.
    unsafe {
        if NT {
            while i < n && ((dp.add(i) as usize) & 31) != 0 {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i)).abs_eps(eps);
                i += 1;
            }
        }
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(sp.add(i * 2));
            let v1 = _mm256_loadu_ps(sp.add(i * 2 + 8));
            let re = _mm256_shuffle_ps::<0x88>(v0, v1);
            let im = _mm256_shuffle_ps::<0xDD>(v0, v1);
            let sq = _mm256_fmadd_ps(re, re, _mm256_fmadd_ps(im, im, eps2));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(sq, flt_min),
                _mm256_cmp_ps::<_CMP_LT_OQ>(sq, pos_inf),
            );
            if _mm256_movemask_ps(ok) == 0xff {
                let y = _mm256_sqrt_ps(sq);
                let ordered = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(y)));
                store_ps_maybe_nt::<NT>(dp.add(i), ordered);
            } else {
                for k in 0..8 {
                    *dst.get_unchecked_mut(i + k) = (*src.get_unchecked(i + k)).abs_eps(eps);
                }
            }
            i += 8;
        }
        if NT {
            _mm_sfence();
        }
        while i < n {
            *dst.get_unchecked_mut(i) = (*src.get_unchecked(i)).abs_eps(eps);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_slice_avx2(src: &[Complex64], dst: &mut [f32], eps: f32) {
    let dp_addr = dst.as_ptr() as usize;
    // SAFETY: AVX2+FMA active and slice lengths match.
    unsafe {
        if dst.len() >= NT_STORE_F32_THRESHOLD && (dp_addr & 3) == 0 {
            abs_slice_avx2_impl::<true>(src, dst, eps);
        } else {
            abs_slice_avx2_impl::<false>(src, dst, eps);
        }
    }
}

fn abs_slice(src: &[Complex64], dst: &mut [f32], eps: f32) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and src.len() == dst.len().
        unsafe { abs_slice_avx2(src, dst, eps) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.abs_eps(eps);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_bwd_slice_avx2_impl<const NT: bool>(
    src: &[Complex64],
    upstream: &[f32],
    dst: &mut [Complex64],
    eps: f32,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let sp = src.as_ptr().cast::<f32>();
    let yp = upstream.as_ptr();
    let dp = dst.as_mut_ptr().cast::<f32>();
    let eps2 = _mm256_set1_ps(eps * eps);
    let flt_min = _mm256_set1_ps(f32::MIN_POSITIVE);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    // SAFETY: src and dst have n complex elements (2*n f32s); upstream has n f32s.
    unsafe {
        if NT {
            while i < n && ((dp.add(i * 2) as usize) & 31) != 0 {
                let z = *src.get_unchecked(i);
                let y = z.abs_eps(eps);
                *dst.get_unchecked_mut(i) = if y == 0.0 {
                    Complex64::default()
                } else {
                    let dy = *upstream.get_unchecked(i);
                    Complex64::new((z.re / y) * dy, (z.im / y) * dy)
                };
                i += 1;
            }
        }
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(sp.add(i * 2));
            let v1 = _mm256_loadu_ps(sp.add(i * 2 + 8));
            let re = _mm256_shuffle_ps::<0x88>(v0, v1);
            let im = _mm256_shuffle_ps::<0xDD>(v0, v1);
            let sq = _mm256_fmadd_ps(re, re, _mm256_fmadd_ps(im, im, eps2));
            let ok = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(sq, flt_min),
                _mm256_cmp_ps::<_CMP_LT_OQ>(sq, pos_inf),
            );
            if _mm256_movemask_ps(ok) == 0xff {
                let y = _mm256_sqrt_ps(sq);
                let dy = _mm256_loadu_ps(yp.add(i));
                let dy_mixed =
                    _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(dy)));
                let scale = _mm256_div_ps(dy_mixed, y);
                let dre = _mm256_mul_ps(re, scale);
                let dim = _mm256_mul_ps(im, scale);
                let g0 = _mm256_unpacklo_ps(dre, dim);
                let g1 = _mm256_unpackhi_ps(dre, dim);
                if accumulate {
                    let o0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i * 2)), g0);
                    let o1 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i * 2 + 8)), g1);
                    _mm256_storeu_ps(dp.add(i * 2), o0);
                    _mm256_storeu_ps(dp.add(i * 2 + 8), o1);
                } else {
                    store_ps_maybe_nt::<NT>(dp.add(i * 2), g0);
                    store_ps_maybe_nt::<NT>(dp.add(i * 2 + 8), g1);
                }
            } else {
                for k in 0..8 {
                    let z = *src.get_unchecked(i + k);
                    let y = z.abs_eps(eps);
                    let value = if y == 0.0 {
                        Complex64::default()
                    } else {
                        let dy = *upstream.get_unchecked(i + k);
                        Complex64::new((z.re / y) * dy, (z.im / y) * dy)
                    };
                    let d = dst.get_unchecked_mut(i + k);
                    *d = if accumulate {
                        Complex64::new(d.re + value.re, d.im + value.im)
                    } else {
                        value
                    };
                }
            }
            i += 8;
        }
        if NT {
            _mm_sfence();
        }
        while i < n {
            let z = *src.get_unchecked(i);
            let y = z.abs_eps(eps);
            let value = if y == 0.0 {
                Complex64::default()
            } else {
                let dy = *upstream.get_unchecked(i);
                Complex64::new((z.re / y) * dy, (z.im / y) * dy)
            };
            let d = dst.get_unchecked_mut(i);
            *d = if accumulate {
                Complex64::new(d.re + value.re, d.im + value.im)
            } else {
                value
            };
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_bwd_slice_avx2(
    src: &[Complex64],
    upstream: &[f32],
    dst: &mut [Complex64],
    eps: f32,
    accumulate: bool,
) {
    let dp_addr = dst.as_ptr() as usize;
    // SAFETY: AVX2+FMA active and slice lengths match.
    unsafe {
        if !accumulate && dst.len() >= NT_STORE_COMPLEX_THRESHOLD && (dp_addr & 7) == 0 {
            abs_bwd_slice_avx2_impl::<true>(src, upstream, dst, eps, false);
        } else {
            abs_bwd_slice_avx2_impl::<false>(src, upstream, dst, eps, accumulate);
        }
    }
}

fn abs_bwd_slice(
    src: &[Complex64],
    upstream: &[f32],
    dst: &mut [Complex64],
    eps: f32,
    accumulate: bool,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked and all slice lengths match.
        unsafe { abs_bwd_slice_avx2(src, upstream, dst, eps, accumulate) };
        return;
    }
    for ((d, &z), &dy) in dst.iter_mut().zip(src).zip(upstream) {
        let y = z.abs_eps(eps);
        let value = if y == 0.0 {
            Complex64::default()
        } else {
            Complex64::new((z.re / y) * dy, (z.im / y) * dy)
        };
        *d = if accumulate {
            Complex64::new(d.re + value.re, d.im + value.im)
        } else {
            value
        };
    }
}

/// Prepared elementwise complex conjugation.
pub struct ComplexConjPlan {
    source: Layout,
    destination: Layout,
}

impl ComplexConjPlan {
    pub fn new(source: &Layout, destination: &Layout) -> Result<Self> {
        if source.shape() != destination.shape() {
            return Err(invalid("complex conjugate shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex conjugate destination must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            source: source.clone(),
            destination: destination.clone(),
        })
    }

    pub fn input_required(&self) -> bool {
        false
    }

    pub fn run(
        &self,
        source: &Complex64View<'_>,
        destination: &mut Complex64ViewMut<'_>,
    ) -> Result<()> {
        require_same_layout(source.layout(), &self.source, "complex conjugate input")?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex conjugate output",
        )?;
        if let (Some(src), Some(dst)) = (
            contiguous_slice(source.data, &self.source),
            contiguous_slice_mut(destination.data, &self.destination),
        ) {
            conj_slice(src, dst, false);
            return Ok(());
        }
        for flat in 0..self.destination.shape().len() {
            let si = self.source.linear_valid(flat);
            let di = self.destination.linear_valid(flat);
            destination.data[di] = source.data[si].conj();
        }
        Ok(())
    }
}

/// Local VJP for [`ComplexConjPlan`].
pub struct ComplexConjBackward {
    upstream: Layout,
    destination: Layout,
}

impl ComplexConjBackward {
    pub fn new(upstream: &Layout, destination: &Layout) -> Result<Self> {
        if upstream.shape() != destination.shape() {
            return Err(invalid("complex conjugate gradient shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex conjugate gradient destination must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            upstream: upstream.clone(),
            destination: destination.clone(),
        })
    }

    pub fn input_required(&self) -> bool {
        false
    }

    pub fn run(
        &self,
        upstream: &Complex64View<'_>,
        destination: &mut Complex64ViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        require_same_layout(
            upstream.layout(),
            &self.upstream,
            "complex conjugate upstream",
        )?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex conjugate gradient output",
        )?;
        let accumulate = mode == GradientMode::Accumulate;
        if let (Some(up), Some(dst)) = (
            contiguous_slice(upstream.data, &self.upstream),
            contiguous_slice_mut(destination.data, &self.destination),
        ) {
            conj_slice(up, dst, accumulate);
            return Ok(());
        }
        for flat in 0..self.destination.shape().len() {
            let ui = self.upstream.linear_valid(flat);
            let di = self.destination.linear_valid(flat);
            let value = upstream.data[ui].conj();
            destination.data[di] = if accumulate {
                let old = destination.data[di];
                Complex64::new(old.re + value.re, old.im + value.im)
            } else {
                value
            };
        }
        Ok(())
    }
}

/// Prepared broadcasted complex binary operation.
pub struct ComplexBinaryPlan {
    operation: ComplexBinaryOp,
    left: Layout,
    right: Layout,
    left_expanded: Layout,
    right_expanded: Layout,
    destination: Layout,
    dense: bool,
}

impl ComplexBinaryPlan {
    pub fn new(
        operation: ComplexBinaryOp,
        left: &Layout,
        right: &Layout,
        destination: &Layout,
    ) -> Result<Self> {
        let common = broadcast_dims(&[left, right])?;
        if destination.shape().dims() != common.as_slice() {
            return Err(invalid(
                "complex binary destination must have the broadcast shape",
            ));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex binary destination must be proved non-overlapping".into(),
            ));
        }
        let dense = left.shape() == destination.shape()
            && right.shape() == destination.shape()
            && left.is_contiguous()
            && right.is_contiguous()
            && destination.is_contiguous();
        Ok(Self {
            operation,
            left: left.clone(),
            right: right.clone(),
            left_expanded: left.broadcast_to(&common)?,
            right_expanded: right.broadcast_to(&common)?,
            destination: destination.clone(),
            dense,
        })
    }

    pub fn operation(&self) -> ComplexBinaryOp {
        self.operation
    }

    pub fn run(
        &self,
        left: &Complex64View<'_>,
        right: &Complex64View<'_>,
        destination: &mut Complex64ViewMut<'_>,
    ) -> Result<()> {
        require_same_layout(left.layout(), &self.left, "complex binary left input")?;
        require_same_layout(right.layout(), &self.right, "complex binary right input")?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex binary output",
        )?;
        if self.dense {
            let len = self.destination.shape().len();
            let a = &left.data[self.left.offset()..self.left.offset() + len];
            let b = &right.data[self.right.offset()..self.right.offset() + len];
            let out =
                &mut destination.data[self.destination.offset()..self.destination.offset() + len];
            binary_slice(self.operation, a, b, out);
            return Ok(());
        }
        let len = self.destination.shape().len();
        if len > 0 && self.destination.is_contiguous() {
            if let Some(&inner) = self.destination.shape().dims().last() {
                if inner >= 8 {
                    let ls = *self.left_expanded.strides().last().unwrap();
                    let rs = *self.right_expanded.strides().last().unwrap();
                    if (ls == 0 || ls == 1) && (rs == 0 || rs == 1) {
                        let rows = len / inner;
                        let dst_base = self.destination.offset();
                        let left_flat = self.left.shape() == self.destination.shape()
                            && self.left.is_contiguous();
                        let right_flat = self.right.shape() == self.destination.shape()
                            && self.right.is_contiguous();
                        let left_base = self.left.offset();
                        let right_base = self.right.offset();
                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                        if self.operation == ComplexBinaryOp::Mul
                            && ls == 1
                            && rs == 0
                            && left_flat
                            && self.right.is_contiguous()
                            && self.destination.shape().dims().len() == 3
                            && self.right.shape().dims()
                                == [1, self.destination.shape().dims()[1], 1]
                            && has_avx2_fma()
                        {
                            let period = self.destination.shape().dims()[1];
                            // SAFETY: AVX2+FMA checked and contiguous slice bounds match shapes.
                            unsafe {
                                binary_bcast_mul_right_rows_avx2(
                                    &left.data[left_base..left_base + len],
                                    &right.data[right_base..right_base + period],
                                    &mut destination.data[dst_base..dst_base + len],
                                    rows,
                                    inner,
                                    period,
                                );
                            }
                            return Ok(());
                        }
                        for row in 0..rows {
                            let base = row * inner;
                            let li = if left_flat {
                                left_base + base
                            } else {
                                self.left_expanded.linear_valid(base)
                            };
                            let ri = if right_flat {
                                right_base + base
                            } else {
                                self.right_expanded.linear_valid(base)
                            };
                            let dst_row =
                                &mut destination.data[dst_base + base..dst_base + base + inner];
                            match (ls, rs) {
                                (1, 1) => binary_slice(
                                    self.operation,
                                    &left.data[li..li + inner],
                                    &right.data[ri..ri + inner],
                                    dst_row,
                                ),
                                (1, 0) => binary_slice_scalar(
                                    self.operation,
                                    &left.data[li..li + inner],
                                    right.data[ri],
                                    false,
                                    dst_row,
                                ),
                                (0, 1) => binary_slice_scalar(
                                    self.operation,
                                    &right.data[ri..ri + inner],
                                    left.data[li],
                                    true,
                                    dst_row,
                                ),
                                _ => dst_row
                                    .fill(self.operation.apply(left.data[li], right.data[ri])),
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }
        for flat in 0..len {
            let li = self.left_expanded.linear_valid(flat);
            let ri = self.right_expanded.linear_valid(flat);
            let oi = self.destination.linear_valid(flat);
            destination.data[oi] = self.operation.apply(left.data[li], right.data[ri]);
        }
        Ok(())
    }
}

/// Local VJP for one operand of [`ComplexBinaryPlan`].
pub struct ComplexBinaryBackward {
    operation: ComplexBinaryOp,
    operand: usize,
    left: Layout,
    right: Layout,
    left_expanded: Layout,
    right_expanded: Layout,
    upstream: Layout,
    destination: Layout,
    common: Box<[usize]>,
    dense: bool,
}

impl ComplexBinaryBackward {
    pub fn new(
        operation: ComplexBinaryOp,
        operand: usize,
        left: &Layout,
        right: &Layout,
        upstream: &Layout,
        destination: &Layout,
    ) -> Result<Self> {
        if operand > 1 {
            return Err(invalid("complex binary backward operand must be 0 or 1"));
        }
        let common = broadcast_dims(&[left, right])?;
        if upstream.shape().dims() != common.as_slice() {
            return Err(invalid(
                "complex binary upstream shape differs from broadcast shape",
            ));
        }
        let target = if operand == 0 { left } else { right };
        if destination.shape() != target.shape() {
            return Err(invalid(
                "complex binary gradient shape differs from operand",
            ));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex binary gradient destination must be proved non-overlapping".into(),
            ));
        }
        let other = if operand == 0 { right } else { left };
        let dense = destination.shape() == upstream.shape()
            && upstream.is_contiguous()
            && destination.is_contiguous()
            && (operation != ComplexBinaryOp::Mul
                || (other.shape() == upstream.shape() && other.is_contiguous()));
        Ok(Self {
            operation,
            operand,
            left: left.clone(),
            right: right.clone(),
            left_expanded: left.broadcast_to(&common)?,
            right_expanded: right.broadcast_to(&common)?,
            upstream: upstream.clone(),
            destination: destination.clone(),
            common: common.into_boxed_slice(),
            dense,
        })
    }

    pub fn input_required(&self) -> bool {
        self.operation == ComplexBinaryOp::Mul
    }

    pub fn operand(&self) -> usize {
        self.operand
    }

    fn destination_index(&self, flat: usize) -> usize {
        let target = if self.operand == 0 {
            &self.left
        } else {
            &self.right
        };
        let rank = self.common.len();
        let target_rank = target.shape().dims().len();
        let prefix = rank - target_rank;
        let mut remainder = flat;
        let mut index = self.destination.offset() as isize;
        for axis in (0..rank).rev() {
            let coord = remainder % self.common[axis];
            remainder /= self.common[axis];
            if axis >= prefix {
                let target_axis = axis - prefix;
                if target.shape().dims()[target_axis] != 1 {
                    index += coord as isize * self.destination.strides()[target_axis];
                }
            }
        }
        index as usize
    }

    pub fn run(
        &self,
        left: &Complex64View<'_>,
        right: &Complex64View<'_>,
        upstream: &Complex64View<'_>,
        destination: &mut Complex64ViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        self.run_operand(Some(left), Some(right), upstream, destination, mode)
    }

    /// Executes a local VJP when the caller has retained only the operand required by
    /// multiplication. Add/subtract do not require either input payload.
    pub fn run_operand(
        &self,
        left: Option<&Complex64View<'_>>,
        right: Option<&Complex64View<'_>>,
        upstream: &Complex64View<'_>,
        destination: &mut Complex64ViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        if let Some(left) = left {
            require_same_layout(left.layout(), &self.left, "complex binary left input")?;
        }
        if let Some(right) = right {
            require_same_layout(right.layout(), &self.right, "complex binary right input")?;
        }
        require_same_layout(upstream.layout(), &self.upstream, "complex binary upstream")?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex binary gradient output",
        )?;
        let factor = match (self.operation, self.operand) {
            (ComplexBinaryOp::Mul, 0) => Some((
                right.ok_or_else(|| invalid("complex binary right dependency is missing"))?,
                &self.right_expanded,
            )),
            (ComplexBinaryOp::Mul, _) => Some((
                left.ok_or_else(|| invalid("complex binary left dependency is missing"))?,
                &self.left_expanded,
            )),
            _ => None,
        };
        if self.dense {
            let len = self.destination.shape().len();
            let up = &upstream.data[self.upstream.offset()..self.upstream.offset() + len];
            let dst =
                &mut destination.data[self.destination.offset()..self.destination.offset() + len];
            let other_slice = factor.map(|(view, _)| {
                let off = view.layout().offset();
                &view.data[off..off + len]
            });
            binary_bwd_slice(
                self.operation,
                self.operand,
                other_slice,
                up,
                dst,
                mode == GradientMode::Accumulate,
            );
            return Ok(());
        }
        if mode == GradientMode::Overwrite {
            for index in self.destination.offsets() {
                destination.data[index] = Complex64::default();
            }
        }
        let total = self.upstream.shape().len();
        if total > 0 && self.upstream.is_contiguous() {
            if let Some(&inner) = self.common.last() {
                if inner >= 8 {
                    let target = if self.operand == 0 {
                        &self.left
                    } else {
                        &self.right
                    };
                    let target_inner = target.shape().dims().last().copied().unwrap_or(1);
                    let other_inner_stride = factor.map(|(_, l)| *l.strides().last().unwrap());
                    let up_base = self.upstream.offset();
                    let rows = total / inner;
                    if target_inner == 1 && matches!(other_inner_stride, None | Some(1)) {
                        for row in 0..rows {
                            let base = row * inner;
                            let up_row = &upstream.data[up_base + base..up_base + base + inner];
                            let other_row = factor.map(|(other, layout)| {
                                let oi = layout.linear_valid(base);
                                &other.data[oi..oi + inner]
                            });
                            let sum = binary_bwd_reduce_row(
                                self.operation,
                                self.operand,
                                other_row,
                                up_row,
                            );
                            let di = self.destination_index(base);
                            let old = destination.data[di];
                            destination.data[di] = Complex64::new(old.re + sum.re, old.im + sum.im);
                        }
                        return Ok(());
                    }
                    if target.shape().dims() == self.common.as_ref()
                        && self.destination.strides().last() == Some(&1)
                        && matches!(other_inner_stride, Some(0))
                    {
                        let (other, layout) = factor.unwrap();
                        for row in 0..rows {
                            let base = row * inner;
                            let up_row = &upstream.data[up_base + base..up_base + base + inner];
                            let scalar = other.data[layout.linear_valid(base)].conj();
                            let di = self.destination_index(base);
                            let dst_row = &mut destination.data[di..di + inner];
                            if mode == GradientMode::Overwrite {
                                binary_slice_scalar(
                                    ComplexBinaryOp::Mul,
                                    up_row,
                                    scalar,
                                    false,
                                    dst_row,
                                );
                            } else {
                                for (d, &dy) in dst_row.iter_mut().zip(up_row) {
                                    let v = ComplexBinaryOp::Mul.apply(dy, scalar);
                                    *d = Complex64::new(d.re + v.re, d.im + v.im);
                                }
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }
        for flat in 0..total {
            let dy = upstream.data[self.upstream.linear_valid(flat)];
            let value = if let Some((other, layout)) = factor {
                conj_mul(dy, other.data[layout.linear_valid(flat)])
            } else if self.operation == ComplexBinaryOp::Sub && self.operand == 1 {
                Complex64::new(-dy.re, -dy.im)
            } else {
                dy
            };
            let di = self.destination_index(flat);
            let old = destination.data[di];
            destination.data[di] = Complex64::new(old.re + value.re, old.im + value.im);
        }
        Ok(())
    }
}

/// Prepared epsilon-stabilized complex magnitude.
pub struct ComplexAbsPlan {
    source: Layout,
    destination: Layout,
    eps: f32,
}

impl ComplexAbsPlan {
    pub fn new(source: &Layout, destination: &Layout, eps: f32) -> Result<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "complex magnitude epsilon must be finite and nonnegative",
            ));
        }
        if source.shape() != destination.shape() {
            return Err(invalid("complex magnitude shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex magnitude destination must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            source: source.clone(),
            destination: destination.clone(),
            eps,
        })
    }

    pub fn epsilon(&self) -> f32 {
        self.eps
    }

    pub fn run(
        &self,
        source: &Complex64View<'_>,
        destination: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        require_same_layout(source.layout(), &self.source, "complex magnitude input")?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex magnitude output",
        )?;
        if let (Some(src), Some(dst)) = (
            contiguous_slice(source.data, &self.source),
            contiguous_slice_mut(destination.data, &self.destination),
        ) {
            abs_slice(src, dst, self.eps);
            return Ok(());
        }
        for flat in 0..self.destination.shape().len() {
            let si = self.source.linear_valid(flat);
            let di = self.destination.linear_valid(flat);
            destination.data[di] = source.data[si].abs_eps(self.eps);
        }
        Ok(())
    }
}

/// Local VJP for [`ComplexAbsPlan`].
pub struct ComplexAbsBackward {
    source: Layout,
    upstream: Layout,
    destination: Layout,
    eps: f32,
}

impl ComplexAbsBackward {
    pub fn new(source: &Layout, upstream: &Layout, destination: &Layout, eps: f32) -> Result<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "complex magnitude epsilon must be finite and nonnegative",
            ));
        }
        if source.shape() != upstream.shape() || source.shape() != destination.shape() {
            return Err(invalid("complex magnitude gradient shapes differ"));
        }
        if !destination.is_non_overlapping() {
            return Err(Error::Unsupported(
                "complex magnitude gradient destination must be proved non-overlapping".into(),
            ));
        }
        Ok(Self {
            source: source.clone(),
            upstream: upstream.clone(),
            destination: destination.clone(),
            eps,
        })
    }

    pub fn input_required(&self) -> bool {
        true
    }

    pub fn run(
        &self,
        source: &Complex64View<'_>,
        upstream: &TensorView<'_>,
        destination: &mut Complex64ViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        require_same_layout(source.layout(), &self.source, "complex magnitude input")?;
        require_same_layout(
            upstream.layout(),
            &self.upstream,
            "complex magnitude upstream",
        )?;
        require_same_layout(
            destination.layout(),
            &self.destination,
            "complex magnitude gradient output",
        )?;
        let accumulate = mode == GradientMode::Accumulate;
        if let (Some(src), Some(up), Some(dst)) = (
            contiguous_slice(source.data, &self.source),
            contiguous_slice(upstream.data, &self.upstream),
            contiguous_slice_mut(destination.data, &self.destination),
        ) {
            abs_bwd_slice(src, up, dst, self.eps, accumulate);
            return Ok(());
        }
        for flat in 0..self.destination.shape().len() {
            let si = self.source.linear_valid(flat);
            let ui = self.upstream.linear_valid(flat);
            let di = self.destination.linear_valid(flat);
            let z = source.data[si];
            let y = z.abs_eps(self.eps);
            let value = if y == 0.0 {
                Complex64::default()
            } else {
                let dy = upstream.data[ui];
                Complex64::new((z.re / y) * dy, (z.im / y) * dy)
            };
            destination.data[di] = if accumulate {
                let old = destination.data[di];
                Complex64::new(old.re + value.re, old.im + value.im)
            } else {
                value
            };
        }
        Ok(())
    }
}
