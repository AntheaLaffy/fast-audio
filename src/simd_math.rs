//! Pure-Rust runtime-dispatched x86_64 AVX2+FMA SIMD math and pointwise kernels.
//!
//! All transcendental functions achieve <= 1-2 ULP across the finite normal FP32 domain
//! and fall back per-lane to exact scalar FP32 math for exceptional/out-of-range inputs
//! (`NaN`, `±inf`, subnormals, `x <= 0` for `log`, `|x| > 87` for `exp`).

use crate::{BinaryOp, UnaryOp};

#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::x86_64::*;

/// Cached runtime detection of x86_64 AVX2 + FMA support (always `false` on other targets/Miri).
#[inline]
pub(crate) fn avx2_available() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        use std::sync::OnceLock;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use super::*;

    #[inline(always)]
    fn scalar_unary<const OP: i32>(x: f32) -> f32 {
        match OP {
            0 => f32::from_bits(x.to_bits() ^ 0x8000_0000),
            1 => f32::from_bits(x.to_bits() & 0x7fff_ffff),
            2 => x * x,
            3 => x.recip(),
            4 => x.sqrt(),
            5 => x.exp(),
            6 => x.ln(),
            7 => {
                if x < 0.0 {
                    0.0
                } else {
                    x
                }
            }
            8 => crate::pointwise::sigmoid(x),
            9 => x.tanh(),
            10 => {
                if x == f32::NEG_INFINITY {
                    -0.0
                } else {
                    x * crate::pointwise::sigmoid(x)
                }
            }
            11 => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn scalar_binary<const OP: i32>(a: f32, b: f32) -> f32 {
        match OP {
            0 => a + b,
            1 => a - b,
            2 => a * b,
            3 => a / b,
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn scalar_unary_bwd<const OP: i32>(d: f32, x: f32) -> f32 {
        match OP {
            0 => f32::from_bits(d.to_bits() ^ 0x8000_0000),
            1 => {
                if x.is_nan() {
                    f32::from_bits(0x7fc0_0000)
                } else if x > 0.0 {
                    d
                } else if x < 0.0 {
                    f32::from_bits(d.to_bits() ^ 0x8000_0000)
                } else {
                    0.0
                }
            }
            2 => (2.0 * x) * d,
            3 => f32::from_bits(((d / x) / x).to_bits() ^ 0x8000_0000),
            4 => d / (2.0 * x.sqrt()),
            5 => x.exp() * d,
            6 => d / x,
            7 => {
                if x.is_nan() {
                    f32::from_bits(0x7fc0_0000)
                } else if x > 0.0 {
                    d
                } else {
                    0.0
                }
            }
            8 => {
                let q = (-x.abs()).exp();
                let t = 1.0 + q;
                ((q / t) / t) * d
            }
            9 => {
                let q = (-x.abs()).exp();
                let u = (2.0 * q) / (1.0 + q * q);
                (u * u) * d
            }
            10 => {
                let factor = if x == f32::INFINITY {
                    1.0
                } else if x == f32::NEG_INFINITY {
                    -0.0
                } else {
                    let q = (-x.abs()).exp();
                    let t = 1.0 + q;
                    let sig = if x >= 0.0 { 1.0 / t } else { q / t };
                    sig + x * ((q / t) / t)
                };
                factor * d
            }
            11 => crate::pointwise::sigmoid(x) * d,
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp256_fixup(x: __m256, res: __m256, ok_mask: i32) -> __m256 {
        let mut inp = [0.0f32; 8];
        let mut out = [0.0f32; 8];
        // SAFETY: stack arrays hold 8 initialized f32 values.
        unsafe {
            _mm256_storeu_ps(inp.as_mut_ptr(), x);
            _mm256_storeu_ps(out.as_mut_ptr(), res);
        }
        for k in 0..8 {
            if (ok_mask & (1 << k)) == 0 {
                out[k] = inp[k].exp();
            }
        }
        // SAFETY: `out` holds 8 initialized f32 values.
        unsafe { _mm256_loadu_ps(out.as_ptr()) }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn log256_fixup(x: __m256, res: __m256, ok_mask: i32) -> __m256 {
        let mut inp = [0.0f32; 8];
        let mut out = [0.0f32; 8];
        // SAFETY: stack arrays hold 8 initialized f32 values.
        unsafe {
            _mm256_storeu_ps(inp.as_mut_ptr(), x);
            _mm256_storeu_ps(out.as_mut_ptr(), res);
        }
        for k in 0..8 {
            if (ok_mask & (1 << k)) == 0 {
                out[k] = inp[k].ln();
            }
        }
        // SAFETY: `out` holds 8 initialized f32 values.
        unsafe { _mm256_loadu_ps(out.as_ptr()) }
    }

    /// 8-wide FP32 `exp(x)`: Cody-Waite range reduction + degree-6 minimax polynomial
    /// (<= 1 ULP on `[-87, 87]`), with per-lane scalar fallback for `|x| > 87` or `NaN`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn exp256_ps(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let abs_x = _mm256_andnot_ps(sign_mask, x);
        let ok = _mm256_cmp_ps::<_CMP_LE_OQ>(abs_x, _mm256_set1_ps(87.0));
        let ok_mask = _mm256_movemask_ps(ok);

        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, log2e),
        );
        let ln2_hi = _mm256_set1_ps(f32::from_bits(0x3f31_7200));
        let ln2_lo = _mm256_set1_ps(f32::from_bits(0x35bf_be8e));
        let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));

        let c6 = _mm256_set1_ps(f32::from_bits(0x3ab6_887e));
        let c5 = _mm256_set1_ps(f32::from_bits(0x3c09_05b1));
        let c4 = _mm256_set1_ps(f32::from_bits(0x3d2a_aa8d));
        let c3 = _mm256_set1_ps(f32::from_bits(0x3e2a_aa6f));
        let c2 = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);

        let r2 = _mm256_mul_ps(r, r);
        let p23 = _mm256_fmadd_ps(c3, r, c2);
        let p45 = _mm256_fmadd_ps(c5, r, c4);
        let p456 = _mm256_fmadd_ps(c6, r2, p45);
        let poly = _mm256_fmadd_ps(p456, r2, p23);
        let p = _mm256_fmadd_ps(poly, r2, _mm256_add_ps(r, one));

        let ni = _mm256_cvtps_epi32(n);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
            23,
        ));
        let res = _mm256_mul_ps(p, pow2);
        if ok_mask != 0xff {
            // SAFETY: AVX2+FMA active in this target_feature function.
            return unsafe { exp256_fixup(x, res, ok_mask) };
        }
        res
    }

    /// 8-wide FP32 `ln(x)`: exact `[sqrt(0.5), sqrt(2))` mantissa reduction + degree-9 odd
    /// minimax polynomial in `(m - 1) / (m + 1)` (<= 2 ULP on finite normal positive inputs),
    /// with per-lane scalar fallback for `x <= 0`, subnormals, `±inf`, or `NaN`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn log256_ps(x: __m256) -> __m256 {
        let min_pos = _mm256_set1_ps(f32::MIN_POSITIVE);
        let pos_inf = _mm256_set1_ps(f32::INFINITY);
        let ok = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(x, min_pos),
            _mm256_cmp_ps::<_CMP_LT_OQ>(x, pos_inf),
        );
        let ok_mask = _mm256_movemask_ps(ok);

        let sqrt_half_bits = _mm256_set1_epi32(0x3f35_04f3);
        let xi = _mm256_castps_si256(x);
        let tmp = _mm256_sub_epi32(xi, sqrt_half_bits);
        let e = _mm256_srai_epi32::<23>(tmp);
        let m_bits = _mm256_add_epi32(
            _mm256_and_si256(tmp, _mm256_set1_epi32(0x007f_ffff)),
            sqrt_half_bits,
        );
        let m = _mm256_castsi256_ps(m_bits);

        let one = _mm256_set1_ps(1.0);
        let f = _mm256_sub_ps(m, one);
        let f2 = _mm256_mul_ps(f, f);

        // Degree-9 minimax polynomial for ln(1 + f) = f + f^2 * P(f) on [sqrt(0.5)-1, sqrt(2)-1]
        // (max abs error 2.87e-8, <= 2 ULP, zero vdivps!). Evaluated with Estrin's scheme for ILP.
        let c2 = _mm256_set1_ps(f32::from_bits(0xbeff_fffe));
        let c3 = _mm256_set1_ps(f32::from_bits(0x3eaa_abe3));
        let c4 = _mm256_set1_ps(f32::from_bits(0xbe80_0203));
        let c5 = _mm256_set1_ps(f32::from_bits(0x3e4c_4e04));
        let c6 = _mm256_set1_ps(f32::from_bits(0xbe29_aed5));
        let c7 = _mm256_set1_ps(f32::from_bits(0x3e19_c1ab));
        let c8 = _mm256_set1_ps(f32::from_bits(0xbe12_d121));
        let c9 = _mm256_set1_ps(f32::from_bits(0x3dae_6887));

        let f4 = _mm256_mul_ps(f2, f2);
        let p01 = _mm256_fmadd_ps(c3, f, c2);
        let p23 = _mm256_fmadd_ps(c5, f, c4);
        let p45 = _mm256_fmadd_ps(c7, f, c6);
        let p67 = _mm256_fmadd_ps(c9, f, c8);
        let q0 = _mm256_fmadd_ps(p23, f2, p01);
        let q1 = _mm256_fmadd_ps(p67, f2, p45);
        let p = _mm256_fmadd_ps(q1, f4, q0);
        let ln_m = _mm256_fmadd_ps(f2, p, f);

        let ef = _mm256_cvtepi32_ps(e);
        let ln2_hi = _mm256_set1_ps(f32::from_bits(0x3f31_7200));
        let ln2_lo = _mm256_set1_ps(f32::from_bits(0x35bf_be8e));
        let res = _mm256_fmadd_ps(ef, ln2_hi, _mm256_fmadd_ps(ef, ln2_lo, ln_m));
        if ok_mask != 0xff {
            // SAFETY: AVX2+FMA active in this target_feature function.
            return unsafe { log256_fixup(x, res, ok_mask) };
        }
        res
    }

    /// 8-wide FP32 `log1p(u)` accurate to <= 1 ULP for `u in [0, 1]` (including subnormals).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn log1p_unit_256(u: __m256) -> __m256 {
        let two = _mm256_set1_ps(2.0);
        let v = _mm256_div_ps(u, _mm256_add_ps(two, u));
        let v2 = _mm256_mul_ps(v, v);

        let c9 = _mm256_set1_ps(f32::from_bits(0x3e89_7acc));
        let c7 = _mm256_set1_ps(f32::from_bits(0x3e90_924d));
        let c5 = _mm256_set1_ps(f32::from_bits(0x3ecc_d6b6));
        let c3 = _mm256_set1_ps(f32::from_bits(0x3f2a_aaa6));

        let mut p = _mm256_fmadd_ps(c9, v2, c7);
        p = _mm256_fmadd_ps(p, v2, c5);
        p = _mm256_fmadd_ps(p, v2, c3);
        let neg_u = _mm256_xor_ps(u, _mm256_set1_ps(-0.0));
        _mm256_fmadd_ps(v, _mm256_fmadd_ps(v2, p, neg_u), u)
    }

    /// 8-wide branchless stable FP32 `sigmoid(x)` preserving `NaN`, `±inf`, and subnormal tails.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn sigmoid256_ps(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let neg_abs = _mm256_or_ps(x, sign_mask);
        // SAFETY: AVX2+FMA active.
        let e = unsafe { exp256_ps(neg_abs) };
        let non_neg = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
        let num = _mm256_blendv_ps(e, one, non_neg);
        _mm256_div_ps(num, _mm256_add_ps(one, e))
    }

    /// 8-wide FP32 `silu(x) = x * sigmoid(x)` with `-inf -> -0.0` exact limiting behavior.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn silu256_ps(x: __m256) -> __m256 {
        // SAFETY: AVX2+FMA active.
        let s = unsafe { sigmoid256_ps(x) };
        let res = _mm256_mul_ps(x, s);
        let is_neg_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, _mm256_set1_ps(f32::NEG_INFINITY));
        _mm256_blendv_ps(res, _mm256_set1_ps(-0.0), is_neg_inf)
    }

    /// 8-wide FP32 `silu` backward using a single `exp256_ps` and single division,
    /// matching scalar `pointwise_backward` on `+inf`, `-inf`, and `NaN`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn silu_bwd_256_ps(x: __m256, dy: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let neg_abs = _mm256_or_ps(x, sign_mask);
        // SAFETY: AVX2+FMA active.
        let q = unsafe { exp256_ps(neg_abs) };
        let inv_t = _mm256_div_ps(one, _mm256_add_ps(one, q));
        let non_neg = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
        let s = _mm256_mul_ps(_mm256_blendv_ps(q, one, non_neg), inv_t);
        let ds = _mm256_mul_ps(_mm256_mul_ps(q, inv_t), inv_t);
        let mut factor = _mm256_fmadd_ps(x, ds, s);
        let is_pos_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, _mm256_set1_ps(f32::INFINITY));
        let is_neg_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, _mm256_set1_ps(f32::NEG_INFINITY));
        factor = _mm256_blendv_ps(factor, one, is_pos_inf);
        factor = _mm256_blendv_ps(factor, sign_mask, is_neg_inf);
        _mm256_mul_ps(factor, dy)
    }

    /// 8-wide branchless FP32 `tanh(x)` (<= 1 ULP across all FP32 values, exact on `±0`, `±inf`, `NaN`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn tanh256_ps(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let abs_x = _mm256_andnot_ps(sign_mask, x);
        let sign = _mm256_and_ps(sign_mask, x);
        let one = _mm256_set1_ps(1.0);

        // Clamp magnitude to 9.1 so `exp256_ps` stays strictly in its fast path.
        let clamped = _mm256_min_ps(abs_x, _mm256_set1_ps(9.1));
        // SAFETY: AVX2+FMA active.
        let e = unsafe { exp256_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0), clamped)) };
        let mid = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

        // Odd degree-13 minimax polynomial for `|x| < 0.55` to avoid cancellation near zero.
        let x2 = _mm256_mul_ps(abs_x, abs_x);
        let c13 = _mm256_set1_ps(f32::from_bits(0x3b25_91ce));
        let c11 = _mm256_set1_ps(f32::from_bits(0xbc0b_b209));
        let c9 = _mm256_set1_ps(f32::from_bits(0x3cb2_bc9b));
        let c7 = _mm256_set1_ps(f32::from_bits(0xbd5d_0a17));
        let c5 = _mm256_set1_ps(f32::from_bits(0x3e08_8882));
        let c3 = _mm256_set1_ps(f32::from_bits(0xbeaa_aaab));
        let mut p = _mm256_fmadd_ps(c13, x2, c11);
        p = _mm256_fmadd_ps(p, x2, c9);
        p = _mm256_fmadd_ps(p, x2, c7);
        p = _mm256_fmadd_ps(p, x2, c5);
        p = _mm256_fmadd_ps(p, x2, c3);
        let small = _mm256_fmadd_ps(_mm256_mul_ps(abs_x, x2), p, abs_x);

        let is_large = _mm256_cmp_ps::<_CMP_GE_OQ>(abs_x, _mm256_set1_ps(9.1));
        let is_small = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_x, _mm256_set1_ps(0.55));
        let mag = _mm256_blendv_ps(_mm256_blendv_ps(mid, one, is_large), small, is_small);
        let signed = _mm256_or_ps(mag, sign);
        let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
        _mm256_blendv_ps(signed, x, is_nan)
    }

    /// 8-wide stable FP32 `softplus(x) = max(x, 0) + log1p(exp(-|x|))`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn softplus256_ps(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let zero = _mm256_setzero_ps();
        let large_pos = _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_set1_ps(20.0));
        let neg_abs = _mm256_or_ps(x, sign_mask);
        // Avoid slow-path exp for `x >= 20.0` (including `+inf`), where `softplus(x) == x`.
        let safe_neg_abs = _mm256_blendv_ps(neg_abs, _mm256_set1_ps(-20.0), large_pos);
        // SAFETY: AVX2+FMA active.
        let u = unsafe { exp256_ps(safe_neg_abs) };
        // SAFETY: AVX2+FMA active; `u` lies in `[0, 1]` for all finite/infinite inputs.
        let l1p = unsafe { log1p_unit_256(u) };
        let res = _mm256_add_ps(_mm256_max_ps(x, zero), l1p);
        _mm256_blendv_ps(res, x, large_pos)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unary_vec<const OP: i32>(x: __m256) -> __m256 {
        match OP {
            0 => _mm256_xor_ps(x, _mm256_set1_ps(-0.0)),
            1 => _mm256_andnot_ps(_mm256_set1_ps(-0.0), x),
            2 => _mm256_mul_ps(x, x),
            3 => _mm256_div_ps(_mm256_set1_ps(1.0), x),
            4 => _mm256_sqrt_ps(x),
            // SAFETY: AVX2+FMA active in this target_feature function.
            5 => unsafe { exp256_ps(x) },
            // SAFETY: AVX2+FMA active in this target_feature function.
            6 => unsafe { log256_ps(x) },
            7 => {
                let zero = _mm256_setzero_ps();
                _mm256_blendv_ps(x, zero, _mm256_cmp_ps::<_CMP_LT_OQ>(x, zero))
            }
            // SAFETY: AVX2+FMA active in this target_feature function.
            8 => unsafe { sigmoid256_ps(x) },
            // SAFETY: AVX2+FMA active in this target_feature function.
            9 => unsafe { tanh256_ps(x) },
            // SAFETY: AVX2+FMA active in this target_feature function.
            10 => unsafe { silu256_ps(x) },
            // SAFETY: AVX2+FMA active in this target_feature function.
            11 => unsafe { softplus256_ps(x) },
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn binary_vec<const OP: i32>(a: __m256, b: __m256) -> __m256 {
        match OP {
            0 => _mm256_add_ps(a, b),
            1 => _mm256_sub_ps(a, b),
            2 => _mm256_mul_ps(a, b),
            3 => _mm256_div_ps(a, b),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unary_bwd_vec<const OP: i32>(d: __m256, x: __m256) -> __m256 {
        match OP {
            0 => _mm256_xor_ps(d, _mm256_set1_ps(-0.0)),
            1 => {
                let zero = _mm256_setzero_ps();
                let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(x, zero);
                let neg = _mm256_cmp_ps::<_CMP_LT_OQ>(x, zero);
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
                let neg_d = _mm256_xor_ps(d, _mm256_set1_ps(-0.0));
                let mut r = _mm256_blendv_ps(zero, d, pos);
                r = _mm256_blendv_ps(r, neg_d, neg);
                _mm256_blendv_ps(r, _mm256_set1_ps(f32::from_bits(0x7fc0_0000)), is_nan)
            }
            2 => _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0), x), d),
            3 => {
                let r = _mm256_div_ps(_mm256_div_ps(d, x), x);
                _mm256_xor_ps(r, _mm256_set1_ps(-0.0))
            }
            4 => _mm256_div_ps(d, _mm256_mul_ps(_mm256_set1_ps(2.0), _mm256_sqrt_ps(x))),
            // SAFETY: AVX2+FMA active.
            5 => _mm256_mul_ps(unsafe { exp256_ps(x) }, d),
            6 => _mm256_div_ps(d, x),
            7 => {
                let zero = _mm256_setzero_ps();
                let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(x, zero);
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
                let r = _mm256_blendv_ps(zero, d, pos);
                _mm256_blendv_ps(r, _mm256_set1_ps(f32::from_bits(0x7fc0_0000)), is_nan)
            }
            8 => {
                let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
                // SAFETY: AVX2+FMA active.
                let q = unsafe { exp256_ps(neg_abs) };
                let t = _mm256_add_ps(_mm256_set1_ps(1.0), q);
                let ds = _mm256_div_ps(_mm256_div_ps(q, t), t);
                _mm256_mul_ps(ds, d)
            }
            9 => {
                let neg_abs = _mm256_or_ps(x, _mm256_set1_ps(-0.0));
                // SAFETY: AVX2+FMA active.
                let q = unsafe { exp256_ps(neg_abs) };
                let one = _mm256_set1_ps(1.0);
                let u = _mm256_div_ps(_mm256_add_ps(q, q), _mm256_fmadd_ps(q, q, one));
                _mm256_mul_ps(_mm256_mul_ps(u, u), d)
            }
            // SAFETY: AVX2+FMA active.
            10 => unsafe { silu_bwd_256_ps(x, d) },
            // SAFETY: AVX2+FMA active.
            11 => _mm256_mul_ps(unsafe { sigmoid256_ps(x) }, d),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn transpose8x8_ps(r: &mut [__m256; 8]) {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        r[0] = _mm256_permute2f128_ps::<0x20>(s0, s4);
        r[1] = _mm256_permute2f128_ps::<0x20>(s1, s5);
        r[2] = _mm256_permute2f128_ps::<0x20>(s2, s6);
        r[3] = _mm256_permute2f128_ps::<0x20>(s3, s7);
        r[4] = _mm256_permute2f128_ps::<0x31>(s0, s4);
        r[5] = _mm256_permute2f128_ps::<0x31>(s1, s5);
        r[6] = _mm256_permute2f128_ps::<0x31>(s2, s6);
        r[7] = _mm256_permute2f128_ps::<0x31>(s3, s7);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn unary_contiguous_impl<const OP: i32>(src: &[f32], dst: &mut [f32]) {
        let n = dst.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        // SAFETY: caller ensures `src.len() == dst.len() == n`; all offsets stay `< n`.
        unsafe {
            if n >= 64
                && ((dp as usize) & 3) == 0
                && crate::embedding::stream_output(std::mem::size_of_val(dst))
            {
                while i < n && ((dp.add(i) as usize) & 31) != 0 {
                    *dp.add(i) = scalar_unary::<OP>(*sp.add(i));
                    i += 1;
                }
                while i + 16 <= n {
                    let v0 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i)));
                    let v1 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i + 8)));
                    _mm256_stream_ps(dp.add(i), v0);
                    _mm256_stream_ps(dp.add(i + 8), v1);
                    i += 16;
                }
                while i + 8 <= n {
                    let v0 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i)));
                    _mm256_stream_ps(dp.add(i), v0);
                    i += 8;
                }
                _mm_sfence();
                while i < n {
                    *dp.add(i) = scalar_unary::<OP>(*sp.add(i));
                    i += 1;
                }
                return;
            }
            while i + 16 <= n {
                let v0 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i)));
                let v1 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i + 8)));
                _mm256_storeu_ps(dp.add(i), v0);
                _mm256_storeu_ps(dp.add(i + 8), v1);
                i += 16;
            }
            while i + 8 <= n {
                let v0 = unary_vec::<OP>(_mm256_loadu_ps(sp.add(i)));
                _mm256_storeu_ps(dp.add(i), v0);
                i += 8;
            }
            while i < n {
                *dp.add(i) = scalar_unary::<OP>(*sp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn binary_contiguous_impl<
        const OP: i32,
        const A_BCAST: bool,
        const B_BCAST: bool,
    >(
        left: &[f32],
        right: &[f32],
        dst: &mut [f32],
    ) {
        let n = dst.len();
        let ap = left.as_ptr();
        let bp = right.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0;
        // SAFETY: caller ensures dense operands have length `n` and broadcast operands have length >= 1.
        unsafe {
            match (A_BCAST, B_BCAST) {
                (false, false) => {
                    if n >= 64
                        && ((dp as usize) & 3) == 0
                        && crate::embedding::stream_output(std::mem::size_of_val(dst))
                    {
                        while i < n && ((dp.add(i) as usize) & 31) != 0 {
                            *dp.add(i) = scalar_binary::<OP>(*ap.add(i), *bp.add(i));
                            i += 1;
                        }
                        while i + 16 <= n {
                            let r0 = binary_vec::<OP>(
                                _mm256_loadu_ps(ap.add(i)),
                                _mm256_loadu_ps(bp.add(i)),
                            );
                            let r1 = binary_vec::<OP>(
                                _mm256_loadu_ps(ap.add(i + 8)),
                                _mm256_loadu_ps(bp.add(i + 8)),
                            );
                            _mm256_stream_ps(dp.add(i), r0);
                            _mm256_stream_ps(dp.add(i + 8), r1);
                            i += 16;
                        }
                        while i + 8 <= n {
                            let r0 = binary_vec::<OP>(
                                _mm256_loadu_ps(ap.add(i)),
                                _mm256_loadu_ps(bp.add(i)),
                            );
                            _mm256_stream_ps(dp.add(i), r0);
                            i += 8;
                        }
                        _mm_sfence();
                        while i < n {
                            *dp.add(i) = scalar_binary::<OP>(*ap.add(i), *bp.add(i));
                            i += 1;
                        }
                        return;
                    }
                    while i + 32 <= n {
                        let r0 = binary_vec::<OP>(
                            _mm256_loadu_ps(ap.add(i)),
                            _mm256_loadu_ps(bp.add(i)),
                        );
                        let r1 = binary_vec::<OP>(
                            _mm256_loadu_ps(ap.add(i + 8)),
                            _mm256_loadu_ps(bp.add(i + 8)),
                        );
                        let r2 = binary_vec::<OP>(
                            _mm256_loadu_ps(ap.add(i + 16)),
                            _mm256_loadu_ps(bp.add(i + 16)),
                        );
                        let r3 = binary_vec::<OP>(
                            _mm256_loadu_ps(ap.add(i + 24)),
                            _mm256_loadu_ps(bp.add(i + 24)),
                        );
                        _mm256_storeu_ps(dp.add(i), r0);
                        _mm256_storeu_ps(dp.add(i + 8), r1);
                        _mm256_storeu_ps(dp.add(i + 16), r2);
                        _mm256_storeu_ps(dp.add(i + 24), r3);
                        i += 32;
                    }
                    while i + 8 <= n {
                        let r0 = binary_vec::<OP>(
                            _mm256_loadu_ps(ap.add(i)),
                            _mm256_loadu_ps(bp.add(i)),
                        );
                        _mm256_storeu_ps(dp.add(i), r0);
                        i += 8;
                    }
                    while i < n {
                        *dp.add(i) = scalar_binary::<OP>(*ap.add(i), *bp.add(i));
                        i += 1;
                    }
                }
                (true, false) => {
                    let a_val = *ap;
                    let va = _mm256_set1_ps(a_val);
                    while i + 32 <= n {
                        let r0 = binary_vec::<OP>(va, _mm256_loadu_ps(bp.add(i)));
                        let r1 = binary_vec::<OP>(va, _mm256_loadu_ps(bp.add(i + 8)));
                        let r2 = binary_vec::<OP>(va, _mm256_loadu_ps(bp.add(i + 16)));
                        let r3 = binary_vec::<OP>(va, _mm256_loadu_ps(bp.add(i + 24)));
                        _mm256_storeu_ps(dp.add(i), r0);
                        _mm256_storeu_ps(dp.add(i + 8), r1);
                        _mm256_storeu_ps(dp.add(i + 16), r2);
                        _mm256_storeu_ps(dp.add(i + 24), r3);
                        i += 32;
                    }
                    while i + 8 <= n {
                        let r0 = binary_vec::<OP>(va, _mm256_loadu_ps(bp.add(i)));
                        _mm256_storeu_ps(dp.add(i), r0);
                        i += 8;
                    }
                    while i < n {
                        *dp.add(i) = scalar_binary::<OP>(a_val, *bp.add(i));
                        i += 1;
                    }
                }
                (false, true) => {
                    let b_val = *bp;
                    let vb = _mm256_set1_ps(b_val);
                    while i + 32 <= n {
                        let r0 = binary_vec::<OP>(_mm256_loadu_ps(ap.add(i)), vb);
                        let r1 = binary_vec::<OP>(_mm256_loadu_ps(ap.add(i + 8)), vb);
                        let r2 = binary_vec::<OP>(_mm256_loadu_ps(ap.add(i + 16)), vb);
                        let r3 = binary_vec::<OP>(_mm256_loadu_ps(ap.add(i + 24)), vb);
                        _mm256_storeu_ps(dp.add(i), r0);
                        _mm256_storeu_ps(dp.add(i + 8), r1);
                        _mm256_storeu_ps(dp.add(i + 16), r2);
                        _mm256_storeu_ps(dp.add(i + 24), r3);
                        i += 32;
                    }
                    while i + 8 <= n {
                        let r0 = binary_vec::<OP>(_mm256_loadu_ps(ap.add(i)), vb);
                        _mm256_storeu_ps(dp.add(i), r0);
                        i += 8;
                    }
                    while i < n {
                        *dp.add(i) = scalar_binary::<OP>(*ap.add(i), b_val);
                        i += 1;
                    }
                }
                (true, true) => {
                    dst.fill(scalar_binary::<OP>(*ap, *bp));
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn unary_bwd_contiguous_impl<const OP: i32, const ACC: bool>(
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
    ) {
        let n = dx.len();
        let xp = x.as_ptr();
        let dyp = dy.as_ptr();
        let dxp = dx.as_mut_ptr();
        let mut i = 0;
        // SAFETY: caller ensures `dy.len() == dx.len() == n`, and when `OP != 0`, `x.len() == n`.
        unsafe {
            while i + 8 <= n {
                let d0 = _mm256_loadu_ps(dyp.add(i));
                let x0 = if OP == 0 {
                    _mm256_setzero_ps()
                } else {
                    _mm256_loadu_ps(xp.add(i))
                };
                let c0 = unary_bwd_vec::<OP>(d0, x0);
                let out = if ACC {
                    _mm256_add_ps(_mm256_loadu_ps(dxp.add(i)), c0)
                } else {
                    c0
                };
                _mm256_storeu_ps(dxp.add(i), out);
                i += 8;
            }
            while i < n {
                let xv = if OP == 0 { 0.0 } else { *xp.add(i) };
                let c = scalar_unary_bwd::<OP>(*dyp.add(i), xv);
                if ACC {
                    *dxp.add(i) += c;
                } else {
                    *dxp.add(i) = c;
                }
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn unary_transpose_2d_impl<const OP: i32>(
        src: *const f32,
        dst: *mut f32,
        rows: usize,
        cols: usize,
        src_col_stride: isize,
        dst_row_stride: isize,
    ) {
        let r_end = rows & !7;
        let c_end = cols & !7;
        const BLK: usize = 32;
        // SAFETY: caller verified all coordinates `(r, c)` in `0..rows x 0..cols` map into
        // readable `src` (`c * src_col_stride + r`) and injective writable `dst` (`r * dst_row_stride + c`).
        unsafe {
            let mut r_blk = 0;
            while r_blk < r_end {
                let r_lim = (r_blk + BLK).min(r_end);
                let mut c_blk = 0;
                while c_blk < c_end {
                    let c_lim = (c_blk + BLK).min(c_end);
                    let mut r0 = r_blk;
                    while r0 < r_lim {
                        let mut c0 = c_blk;
                        while c0 < c_lim {
                            let mut v = [_mm256_setzero_ps(); 8];
                            for (k, slot) in v.iter_mut().enumerate() {
                                let p =
                                    src.offset((c0 + k) as isize * src_col_stride + r0 as isize);
                                *slot = unary_vec::<OP>(_mm256_loadu_ps(p));
                            }
                            transpose8x8_ps(&mut v);
                            for (k, &row_v) in v.iter().enumerate() {
                                let p =
                                    dst.offset((r0 + k) as isize * dst_row_stride + c0 as isize);
                                _mm256_storeu_ps(p, row_v);
                            }
                            c0 += 8;
                        }
                        r0 += 8;
                    }
                    c_blk += BLK;
                }
                r_blk += BLK;
            }
            for r in 0..r_end {
                for c in c_end..cols {
                    let val = *src.offset(c as isize * src_col_stride + r as isize);
                    *dst.offset(r as isize * dst_row_stride + c as isize) = scalar_unary::<OP>(val);
                }
            }
            for r in r_end..rows {
                for c in 0..cols {
                    let val = *src.offset(c as isize * src_col_stride + r as isize);
                    *dst.offset(r as isize * dst_row_stride + c as isize) = scalar_unary::<OP>(val);
                }
            }
        }
    }

    /// 2D cache-blocked 8x8 AVX2 transpose kernel for binary ops where `dst` has unit stride
    /// along `cols` (`dst_row_stride` along `rows`), and each input is one of:
    /// - transposed (`sr == 1`, arbitrary `sc`),
    /// - contiguous along `cols` (`sc == 1`, arbitrary `sr`), or
    /// - broadcast along `cols` (`sc == 0`, arbitrary `sr`).
    ///
    /// At least one input must be transposed.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn binary_transpose_2d_impl<const OP: i32>(
        left: *const f32,
        right: *const f32,
        dst: *mut f32,
        rows: usize,
        cols: usize,
        a_sr: isize,
        a_sc: isize,
        b_sr: isize,
        b_sc: isize,
        dst_row_stride: isize,
    ) {
        let a_trans = a_sr == 1 && a_sc != 0 && a_sc != 1;
        let b_trans = b_sr == 1 && b_sc != 0 && b_sc != 1;
        let r_end = rows & !7;
        let c_end = cols & !7;
        const BLK: usize = 32;
        // SAFETY: caller verified all coordinates `(r, c)` in `0..rows x 0..cols` stay in
        // bounds of `left`, `right`, and injective `dst`.
        unsafe {
            let mut r_blk = 0;
            while r_blk < r_end {
                let r_lim = (r_blk + BLK).min(r_end);
                let mut c_blk = 0;
                while c_blk < c_end {
                    let c_lim = (c_blk + BLK).min(c_end);
                    let mut r0 = r_blk;
                    while r0 < r_lim {
                        let mut c0 = c_blk;
                        while c0 < c_lim {
                            let mut out_v = [_mm256_setzero_ps(); 8];
                            if a_trans && b_trans {
                                for (k, slot) in out_v.iter_mut().enumerate() {
                                    let pa = left.offset((c0 + k) as isize * a_sc + r0 as isize);
                                    let pb = right.offset((c0 + k) as isize * b_sc + r0 as isize);
                                    *slot =
                                        binary_vec::<OP>(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb));
                                }
                                transpose8x8_ps(&mut out_v);
                            } else if a_trans {
                                for (k, slot) in out_v.iter_mut().enumerate() {
                                    let pa = left.offset((c0 + k) as isize * a_sc + r0 as isize);
                                    *slot = _mm256_loadu_ps(pa);
                                }
                                transpose8x8_ps(&mut out_v);
                                if b_sc == 1 {
                                    for (k, slot) in out_v.iter_mut().enumerate() {
                                        let pb =
                                            right.offset((r0 + k) as isize * b_sr + c0 as isize);
                                        *slot = binary_vec::<OP>(*slot, _mm256_loadu_ps(pb));
                                    }
                                } else {
                                    for (k, slot) in out_v.iter_mut().enumerate() {
                                        let vb =
                                            _mm256_set1_ps(*right.offset((r0 + k) as isize * b_sr));
                                        *slot = binary_vec::<OP>(*slot, vb);
                                    }
                                }
                            } else {
                                for (k, slot) in out_v.iter_mut().enumerate() {
                                    let pb = right.offset((c0 + k) as isize * b_sc + r0 as isize);
                                    *slot = _mm256_loadu_ps(pb);
                                }
                                transpose8x8_ps(&mut out_v);
                                if a_sc == 1 {
                                    for (k, slot) in out_v.iter_mut().enumerate() {
                                        let pa =
                                            left.offset((r0 + k) as isize * a_sr + c0 as isize);
                                        *slot = binary_vec::<OP>(_mm256_loadu_ps(pa), *slot);
                                    }
                                } else {
                                    for (k, slot) in out_v.iter_mut().enumerate() {
                                        let va =
                                            _mm256_set1_ps(*left.offset((r0 + k) as isize * a_sr));
                                        *slot = binary_vec::<OP>(va, *slot);
                                    }
                                }
                            }
                            for (k, &row_v) in out_v.iter().enumerate() {
                                let pd =
                                    dst.offset((r0 + k) as isize * dst_row_stride + c0 as isize);
                                _mm256_storeu_ps(pd, row_v);
                            }
                            c0 += 8;
                        }
                        r0 += 8;
                    }
                    c_blk += BLK;
                }
                r_blk += BLK;
            }
            for r in 0..r_end {
                for c in c_end..cols {
                    let a = *left.offset(r as isize * a_sr + c as isize * a_sc);
                    let b = *right.offset(r as isize * b_sr + c as isize * b_sc);
                    *dst.offset(r as isize * dst_row_stride + c as isize) =
                        scalar_binary::<OP>(a, b);
                }
            }
            for r in r_end..rows {
                for c in 0..cols {
                    let a = *left.offset(r as isize * a_sr + c as isize * a_sc);
                    let b = *right.offset(r as isize * b_sr + c as isize * b_sc);
                    *dst.offset(r as isize * dst_row_stride + c as isize) =
                        scalar_binary::<OP>(a, b);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn pack_strided_tile(
        src: *const f32,
        stride: isize,
        col: usize,
        chunk: usize,
        len: usize,
        buf: &mut [f32; 64],
    ) {
        // SAFETY: caller ensures `col + chunk <= len` and every offset `(col + k) * stride` is valid.
        unsafe {
            if stride == 2 {
                let mut k = 0;
                while k + 8 <= chunk && col + k + 8 < len {
                    let base = src.offset((col + k) as isize * 2);
                    let v0 = _mm256_loadu_ps(base);
                    let v1 = _mm256_loadu_ps(base.add(8));
                    let packed = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0x88>(v0, v1),
                    )));
                    _mm256_storeu_ps(buf.as_mut_ptr().add(k), packed);
                    k += 8;
                }
                while k < chunk {
                    *buf.get_unchecked_mut(k) = *src.offset((col + k) as isize * 2);
                    k += 1;
                }
            } else {
                for k in 0..chunk {
                    *buf.get_unchecked_mut(k) = *src.offset((col + k) as isize * stride);
                }
            }
        }
    }

    /// Pack-compute-scatter `[f32; 64]` stack-tile AVX2 kernel for strided unary rows.
    /// Never writes any sentinel hole between strided destination elements.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn unary_strided_tile_impl<const OP: i32>(
        src: *const f32,
        dst: *mut f32,
        len: usize,
        sx: isize,
        sy: isize,
    ) {
        let mut in_buf = [0.0f32; 64];
        let mut out_buf = [0.0f32; 64];
        let mut col = 0;
        // SAFETY: caller verified all offsets `k * sx` in `src` and `k * sy` in injective `dst` for `k in 0..len`.
        unsafe {
            while col < len {
                let chunk = (len - col).min(64);
                let in_ptr = if sx == 1 {
                    src.add(col)
                } else {
                    pack_strided_tile(src, sx, col, chunk, len, &mut in_buf);
                    in_buf.as_ptr()
                };
                let out_ptr = if sy == 1 {
                    dst.add(col)
                } else {
                    out_buf.as_mut_ptr()
                };
                let mut k = 0;
                while k + 8 <= chunk {
                    let v = unary_vec::<OP>(_mm256_loadu_ps(in_ptr.add(k)));
                    _mm256_storeu_ps(out_ptr.add(k), v);
                    k += 8;
                }
                while k < chunk {
                    *out_ptr.add(k) = scalar_unary::<OP>(*in_ptr.add(k));
                    k += 1;
                }
                if sy != 1 {
                    for j in 0..chunk {
                        *dst.offset((col + j) as isize * sy) = *out_buf.get_unchecked(j);
                    }
                }
                col += chunk;
            }
        }
    }

    /// Pack-compute-scatter `[f32; 64]` stack-tile AVX2 kernel for strided binary rows.
    /// Never writes any sentinel hole between strided destination elements.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn binary_strided_tile_impl<const OP: i32>(
        left: *const f32,
        right: *const f32,
        dst: *mut f32,
        len: usize,
        sa: isize,
        sb: isize,
        so: isize,
    ) {
        let mut a_buf = [0.0f32; 64];
        let mut b_buf = [0.0f32; 64];
        let mut out_buf = [0.0f32; 64];
        let mut col = 0;
        // SAFETY: caller verified all offsets `k * sa`, `k * sb`, and `k * so` for `k in 0..len`.
        unsafe {
            // Direct register-only AVX2 fast path for stride-2 `left` & `dst` with unit-stride `right`
            // (`gapped-add`/`gapped-mul`): uses `_mm256_maskstore_ps` with even-lane mask so untouched
            // odd sentinel holes are never written and zero stack buffer traffic occurs.
            if so == 2 && sa == 2 && sb == 1 {
                let even_mask = _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0);
                let mut k = 0usize;
                while k + 8 < len {
                    let lo = left.add(k * 2);
                    let a0 = _mm256_loadu_ps(lo);
                    let a1 = _mm256_loadu_ps(lo.add(8));
                    let a_pack = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                        _mm256_shuffle_ps::<0x88>(a0, a1),
                    )));
                    let b_vec = _mm256_loadu_ps(right.add(k));
                    let res = binary_vec::<OP>(a_pack, b_vec);
                    // Reorder [r0,r1,r2,r3 | r4,r5,r6,r7] -> [r0,r0,r1,r1 | r2,r2,r3,r3] and [r4,r4,r5,r5 | r6,r6,r7,r7]
                    let lo128 = _mm256_castps256_ps128(res);
                    let hi128 = _mm256_extractf128_ps::<1>(res);
                    let d0 = _mm256_set_m128(
                        _mm_unpackhi_ps(lo128, lo128),
                        _mm_unpacklo_ps(lo128, lo128),
                    );
                    let d1 = _mm256_set_m128(
                        _mm_unpackhi_ps(hi128, hi128),
                        _mm_unpacklo_ps(hi128, hi128),
                    );
                    let dst_p = dst.add(k * 2);
                    _mm256_maskstore_ps(dst_p, even_mask, d0);
                    _mm256_maskstore_ps(dst_p.add(8), even_mask, d1);
                    k += 8;
                }
                while k < len {
                    let o = (k * 2) as isize;
                    *dst.offset(o) = scalar_binary::<OP>(*left.offset(o), *right.add(k));
                    k += 1;
                }
                return;
            }
            let a_const = if sa == 0 { *left } else { 0.0 };
            let b_const = if sb == 0 { *right } else { 0.0 };
            let va_const = _mm256_set1_ps(a_const);
            let vb_const = _mm256_set1_ps(b_const);
            while col < len {
                let chunk = (len - col).min(64);
                let a_ptr = if sa == 1 {
                    left.add(col)
                } else if sa == 0 {
                    std::ptr::null()
                } else {
                    pack_strided_tile(left, sa, col, chunk, len, &mut a_buf);
                    a_buf.as_ptr()
                };
                let b_ptr = if sb == 1 {
                    right.add(col)
                } else if sb == 0 {
                    std::ptr::null()
                } else {
                    pack_strided_tile(right, sb, col, chunk, len, &mut b_buf);
                    b_buf.as_ptr()
                };
                let out_ptr = if so == 1 {
                    dst.add(col)
                } else {
                    out_buf.as_mut_ptr()
                };
                let mut k = 0;
                while k + 8 <= chunk {
                    let va = if sa == 0 {
                        va_const
                    } else {
                        _mm256_loadu_ps(a_ptr.add(k))
                    };
                    let vb = if sb == 0 {
                        vb_const
                    } else {
                        _mm256_loadu_ps(b_ptr.add(k))
                    };
                    _mm256_storeu_ps(out_ptr.add(k), binary_vec::<OP>(va, vb));
                    k += 8;
                }
                while k < chunk {
                    let a = if sa == 0 { a_const } else { *a_ptr.add(k) };
                    let b = if sb == 0 { b_const } else { *b_ptr.add(k) };
                    *out_ptr.add(k) = scalar_binary::<OP>(a, b);
                    k += 1;
                }
                if so != 1 {
                    for j in 0..chunk {
                        *dst.offset((col + j) as isize * so) = *out_buf.get_unchecked(j);
                    }
                }
                col += chunk;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(unused_imports)]
pub(crate) use avx2::{
    exp256_ps, log256_ps, sigmoid256_ps, silu_bwd_256_ps, silu256_ps, softplus256_ps, tanh256_ps,
};

/// Execute a unary op on contiguous FP32 slices using AVX2+FMA. Returns `false` if unavailable.
pub(crate) fn unary_contiguous_avx2(op: UnaryOp, src: &[f32], dst: &mut [f32]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if avx2_available() {
        // SAFETY: `avx2_available()` verified AVX2+FMA; slices have identical lengths.
        unsafe {
            match op {
                UnaryOp::Neg => avx2::unary_contiguous_impl::<0>(src, dst),
                UnaryOp::Abs => avx2::unary_contiguous_impl::<1>(src, dst),
                UnaryOp::Square => avx2::unary_contiguous_impl::<2>(src, dst),
                UnaryOp::Reciprocal => avx2::unary_contiguous_impl::<3>(src, dst),
                UnaryOp::Sqrt => avx2::unary_contiguous_impl::<4>(src, dst),
                UnaryOp::Exp => avx2::unary_contiguous_impl::<5>(src, dst),
                UnaryOp::Log => avx2::unary_contiguous_impl::<6>(src, dst),
                UnaryOp::Relu => avx2::unary_contiguous_impl::<7>(src, dst),
                UnaryOp::Sigmoid => avx2::unary_contiguous_impl::<8>(src, dst),
                UnaryOp::Tanh => avx2::unary_contiguous_impl::<9>(src, dst),
                UnaryOp::Silu => avx2::unary_contiguous_impl::<10>(src, dst),
                UnaryOp::Softplus => avx2::unary_contiguous_impl::<11>(src, dst),
            }
        }
        return true;
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = (op, src, dst);
    false
}

/// Execute a binary op on contiguous/scalar-broadcast FP32 slices using AVX2+FMA.
pub(crate) fn binary_contiguous_avx2(
    op: BinaryOp,
    left: &[f32],
    right: &[f32],
    left_bcast: bool,
    right_bcast: bool,
    dst: &mut [f32],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if avx2_available() {
        macro_rules! dispatch {
            ($code:literal) => {
                match (left_bcast, right_bcast) {
                    (false, false) => {
                        avx2::binary_contiguous_impl::<$code, false, false>(left, right, dst)
                    }
                    (true, false) => {
                        avx2::binary_contiguous_impl::<$code, true, false>(left, right, dst)
                    }
                    (false, true) => {
                        avx2::binary_contiguous_impl::<$code, false, true>(left, right, dst)
                    }
                    (true, true) => {
                        avx2::binary_contiguous_impl::<$code, true, true>(left, right, dst)
                    }
                }
            };
        }
        // SAFETY: `avx2_available()` verified AVX2+FMA; caller validated slice lengths.
        unsafe {
            match op {
                BinaryOp::Add => dispatch!(0),
                BinaryOp::Sub => dispatch!(1),
                BinaryOp::Mul => dispatch!(2),
                BinaryOp::Div => dispatch!(3),
            }
        }
        return true;
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = (op, left, right, left_bcast, right_bcast, dst);
    false
}

/// Execute unary backward on contiguous FP32 slices using AVX2+FMA. Returns `false` if unavailable.
pub(crate) fn unary_bwd_contiguous_avx2(
    op: UnaryOp,
    x: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    accumulate: bool,
) -> bool {
    debug_assert_eq!(dy.len(), dx.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if avx2_available() {
        macro_rules! dispatch {
            ($code:literal) => {
                if accumulate {
                    avx2::unary_bwd_contiguous_impl::<$code, true>(x, dy, dx)
                } else {
                    avx2::unary_bwd_contiguous_impl::<$code, false>(x, dy, dx)
                }
            };
        }
        // SAFETY: `avx2_available()` verified AVX2+FMA; caller validated slice lengths.
        unsafe {
            match op {
                UnaryOp::Neg => dispatch!(0),
                UnaryOp::Abs => dispatch!(1),
                UnaryOp::Square => dispatch!(2),
                UnaryOp::Reciprocal => dispatch!(3),
                UnaryOp::Sqrt => dispatch!(4),
                UnaryOp::Exp => dispatch!(5),
                UnaryOp::Log => dispatch!(6),
                UnaryOp::Relu => dispatch!(7),
                UnaryOp::Sigmoid => dispatch!(8),
                UnaryOp::Tanh => dispatch!(9),
                UnaryOp::Silu => dispatch!(10),
                UnaryOp::Softplus => dispatch!(11),
            }
        }
        return true;
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = (op, x, dy, dx, accumulate);
    false
}

/// Execute a 2D cache-blocked 8x8 AVX2 transpose unary kernel.
///
/// # Safety
/// Caller must ensure `avx2_available()` is true and all `(r, c)` in `0..rows x 0..cols`
/// are valid readable offsets `c * src_col_stride + r` from `src` and valid injective
/// writable offsets `r * dst_row_stride + c` from `dst`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) unsafe fn unary_transpose_2d_avx2(
    op: UnaryOp,
    src: *const f32,
    dst: *mut f32,
    rows: usize,
    cols: usize,
    src_col_stride: isize,
    dst_row_stride: isize,
) {
    // SAFETY: caller verified AVX2+FMA availability and valid non-aliasing strided spans.
    unsafe {
        match op {
            UnaryOp::Neg => avx2::unary_transpose_2d_impl::<0>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Abs => avx2::unary_transpose_2d_impl::<1>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Square => avx2::unary_transpose_2d_impl::<2>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Reciprocal => avx2::unary_transpose_2d_impl::<3>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Sqrt => avx2::unary_transpose_2d_impl::<4>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Exp => avx2::unary_transpose_2d_impl::<5>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Log => avx2::unary_transpose_2d_impl::<6>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Relu => avx2::unary_transpose_2d_impl::<7>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Sigmoid => avx2::unary_transpose_2d_impl::<8>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Tanh => avx2::unary_transpose_2d_impl::<9>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Silu => avx2::unary_transpose_2d_impl::<10>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
            UnaryOp::Softplus => avx2::unary_transpose_2d_impl::<11>(
                src,
                dst,
                rows,
                cols,
                src_col_stride,
                dst_row_stride,
            ),
        }
    }
}

/// Execute a 2D cache-blocked 8x8 AVX2 transpose binary kernel.
///
/// # Safety
/// Caller must ensure `avx2_available()` is true, at least one operand is transposed (`sr == 1`),
/// the other is transposed/contiguous/row-broadcast, and all `(r, c)` in `0..rows x 0..cols`
/// stay strictly within valid readable/injective-writable spans.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn binary_transpose_2d_avx2(
    op: BinaryOp,
    left: *const f32,
    right: *const f32,
    dst: *mut f32,
    rows: usize,
    cols: usize,
    a_sr: isize,
    a_sc: isize,
    b_sr: isize,
    b_sc: isize,
    dst_row_stride: isize,
) {
    // SAFETY: caller verified AVX2+FMA availability and valid non-aliasing strided spans.
    unsafe {
        match op {
            BinaryOp::Add => avx2::binary_transpose_2d_impl::<0>(
                left,
                right,
                dst,
                rows,
                cols,
                a_sr,
                a_sc,
                b_sr,
                b_sc,
                dst_row_stride,
            ),
            BinaryOp::Sub => avx2::binary_transpose_2d_impl::<1>(
                left,
                right,
                dst,
                rows,
                cols,
                a_sr,
                a_sc,
                b_sr,
                b_sc,
                dst_row_stride,
            ),
            BinaryOp::Mul => avx2::binary_transpose_2d_impl::<2>(
                left,
                right,
                dst,
                rows,
                cols,
                a_sr,
                a_sc,
                b_sr,
                b_sc,
                dst_row_stride,
            ),
            BinaryOp::Div => avx2::binary_transpose_2d_impl::<3>(
                left,
                right,
                dst,
                rows,
                cols,
                a_sr,
                a_sc,
                b_sr,
                b_sc,
                dst_row_stride,
            ),
        }
    }
}

/// Execute a `[f32; 64]` pack-compute-scatter AVX2 unary row kernel without writing sentinel holes.
///
/// # Safety
/// Caller must ensure `avx2_available()` is true and all `k in 0..len` yield valid offsets
/// `k * sx` in `src` and injective writable offsets `k * sy` in `dst`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) unsafe fn unary_strided_tile_avx2(
    op: UnaryOp,
    src: *const f32,
    dst: *mut f32,
    len: usize,
    sx: isize,
    sy: isize,
) {
    // SAFETY: caller verified AVX2+FMA availability and valid strided bounds.
    unsafe {
        match op {
            UnaryOp::Neg => avx2::unary_strided_tile_impl::<0>(src, dst, len, sx, sy),
            UnaryOp::Abs => avx2::unary_strided_tile_impl::<1>(src, dst, len, sx, sy),
            UnaryOp::Square => avx2::unary_strided_tile_impl::<2>(src, dst, len, sx, sy),
            UnaryOp::Reciprocal => avx2::unary_strided_tile_impl::<3>(src, dst, len, sx, sy),
            UnaryOp::Sqrt => avx2::unary_strided_tile_impl::<4>(src, dst, len, sx, sy),
            UnaryOp::Exp => avx2::unary_strided_tile_impl::<5>(src, dst, len, sx, sy),
            UnaryOp::Log => avx2::unary_strided_tile_impl::<6>(src, dst, len, sx, sy),
            UnaryOp::Relu => avx2::unary_strided_tile_impl::<7>(src, dst, len, sx, sy),
            UnaryOp::Sigmoid => avx2::unary_strided_tile_impl::<8>(src, dst, len, sx, sy),
            UnaryOp::Tanh => avx2::unary_strided_tile_impl::<9>(src, dst, len, sx, sy),
            UnaryOp::Silu => avx2::unary_strided_tile_impl::<10>(src, dst, len, sx, sy),
            UnaryOp::Softplus => avx2::unary_strided_tile_impl::<11>(src, dst, len, sx, sy),
        }
    }
}

/// Execute a `[f32; 64]` pack-compute-scatter AVX2 binary row kernel without writing sentinel holes.
///
/// # Safety
/// Caller must ensure `avx2_available()` is true and all `k in 0..len` yield valid offsets
/// `k * sa`, `k * sb`, and injective writable offsets `k * so`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn binary_strided_tile_avx2(
    op: BinaryOp,
    left: *const f32,
    right: *const f32,
    dst: *mut f32,
    len: usize,
    sa: isize,
    sb: isize,
    so: isize,
) {
    // SAFETY: caller verified AVX2+FMA availability and valid strided bounds.
    unsafe {
        match op {
            BinaryOp::Add => avx2::binary_strided_tile_impl::<0>(left, right, dst, len, sa, sb, so),
            BinaryOp::Sub => avx2::binary_strided_tile_impl::<1>(left, right, dst, len, sa, sb, so),
            BinaryOp::Mul => avx2::binary_strided_tile_impl::<2>(left, right, dst, len, sa, sb, so),
            BinaryOp::Div => avx2::binary_strided_tile_impl::<3>(left, right, dst, len, sa, sb, so),
        }
    }
}
