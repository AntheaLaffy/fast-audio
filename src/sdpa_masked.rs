//! Prepared CPU masked, block-sparse, and sequence-packed Flash-style Scaled Dot-Product Attention.
//!
//! Supports `F32`, `Bf16`, and `F16` natively across all `SdpaMask` variants:
//! - Structural block-skipping masks: `SlidingWindow`, `StreamingChunk`, and `PackedCuSeqlens`
//!   (with sentinel-masked padded-tail early return and optional `StepControlBlock`).
//! - Data-driven masks: 2D `[T_q, T_k]` or 4D broadcastable `[B_m, H_m, T_q, T_k]` `BoolMask`
//!   (with tile-level all-false skip) and `AdditiveBias` (`F32`/`Bf16`/`F16`, with optional `dBias`).
//! - NaN-free all-masked row semantics matching PyTorch `F.scaled_dot_product_attention`
//!   (all-masked rows emit `0.0` output and `0.0` gradient).
//! - L1-tiled (`BR = 32, BC = 64`) execution using Intel oneMKL SGEMM when `feature = "mkl"`, or
//!   register-blocked AVX2+FMA microkernels + Cody-Waite `exp256_ps` on portable x86_64 CPUs.

#![allow(clippy::needless_range_loop)]

use crate::{
    DType, GradientMode, Layout, Result, SdpaMask, SdpaOperand, SdpaSpec, Shape, StepControlBlock,
    TypedTensor, TypedView, TypedViewMut, bf16_to_f32,
    error::invalid,
    f16_to_f32, f32_to_bf16, f32_to_f16,
    rope::{CuSeqlensSlice, packed_segment_for_token, parse_packed_seqlens},
    sdpa::SdpaView4,
};

const BR: usize = 48;
const BC: usize = 64;

#[cfg(feature = "mkl")]
unsafe extern "C" {
    fn fa_mkl_sgemm_layout(
        m: i32,
        n: i32,
        k: i32,
        ta: i32,
        tb: i32,
        lda: i32,
        ldb: i32,
        ldc: i32,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        accumulate: i32,
        threads: i32,
    );
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let max_x = _mm256_set1_ps(88.722_84f32);
    let min_x = _mm256_set1_ps(-103.972_08f32);
    let underflow_mask = _mm256_cmp_ps(x, min_x, _CMP_GT_OS);
    let xc = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        xc, log2e,
    ));
    let c1 = _mm256_set1_ps(f32::from_bits(0x3f31_7200));
    let c2 = _mm256_set1_ps(1.428_606_8e-6_f32);
    let r = _mm256_fnmadd_ps(n, c2, _mm256_fnmadd_ps(n, c1, xc));

    let p6 = _mm256_set1_ps(1.388_888_9e-3f32);
    let p5 = _mm256_set1_ps(8.333_334e-3_f32);
    let p4 = _mm256_set1_ps(4.166_666_8e-2f32);
    let p3 = _mm256_set1_ps(1.666_666_7e-1f32);
    let p2 = _mm256_set1_ps(0.5f32);
    let one = _mm256_set1_ps(1.0f32);

    let mut poly = _mm256_fmadd_ps(p6, r, p5);
    poly = _mm256_fmadd_ps(poly, r, p4);
    poly = _mm256_fmadd_ps(poly, r, p3);
    poly = _mm256_fmadd_ps(poly, r, p2);
    let r2 = _mm256_mul_ps(r, r);
    poly = _mm256_fmadd_ps(poly, r2, _mm256_add_ps(r, one));

    let ni = _mm256_cvtps_epi32(n);
    let min_norm_exp = _mm256_set1_epi32(-126);
    let n1 = _mm256_max_epi32(ni, min_norm_exp);
    let n2 = _mm256_sub_epi32(ni, n1);
    let bias = _mm256_set1_epi32(127);
    let pow2_n1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    let pow2_n2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    let res = _mm256_mul_ps(_mm256_mul_ps(poly, pow2_n1), pow2_n2);
    _mm256_and_ps(res, underflow_mask)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m128);
    let maxs = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_movehl_ps(maxs, maxs);
    _mm_cvtss_f32(_mm_max_ss(maxs, shuf2))
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if a.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; equal slice lengths.
        return unsafe { dot_f32_avx2(a, b) };
    }
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: `i + 16 <= n` and `i + 8 <= n`.
    unsafe {
        while i + 16 <= n {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), v0);
            v1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                v1,
            );
            i += 16;
        }
        v0 = _mm256_add_ps(v0, v1);
        while i + 8 <= n {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), v0);
            i += 8;
        }
        let mut s = hsum256_ps(v0);
        while i < n {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        s
    }
}

#[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn transpose_b_avx2(n: usize, k: usize, b: *const f32, ldb: usize, bt: *mut f32) {
    use std::arch::x86_64::*;
    // Transposes B[n, k] (row stride ldb) into bt[k, n] (row stride n).
    // SAFETY: caller verified bounds for `[n, k]` and `[k, n]`.
    unsafe {
        let mut r = 0;
        while r + 8 <= n {
            let mut kk = 0;
            while kk + 8 <= k {
                let r0 = _mm256_loadu_ps(b.add(r * ldb + kk));
                let r1 = _mm256_loadu_ps(b.add((r + 1) * ldb + kk));
                let r2 = _mm256_loadu_ps(b.add((r + 2) * ldb + kk));
                let r3 = _mm256_loadu_ps(b.add((r + 3) * ldb + kk));
                let r4 = _mm256_loadu_ps(b.add((r + 4) * ldb + kk));
                let r5 = _mm256_loadu_ps(b.add((r + 5) * ldb + kk));
                let r6 = _mm256_loadu_ps(b.add((r + 6) * ldb + kk));
                let r7 = _mm256_loadu_ps(b.add((r + 7) * ldb + kk));

                let t0 = _mm256_unpacklo_ps(r0, r1);
                let t1 = _mm256_unpackhi_ps(r0, r1);
                let t2 = _mm256_unpacklo_ps(r2, r3);
                let t3 = _mm256_unpackhi_ps(r2, r3);
                let t4 = _mm256_unpacklo_ps(r4, r5);
                let t5 = _mm256_unpackhi_ps(r4, r5);
                let t6 = _mm256_unpacklo_ps(r6, r7);
                let t7 = _mm256_unpackhi_ps(r6, r7);

                let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                _mm256_storeu_ps(bt.add(kk * n + r), _mm256_permute2f128_ps::<0x20>(s0, s4));
                _mm256_storeu_ps(
                    bt.add((kk + 1) * n + r),
                    _mm256_permute2f128_ps::<0x20>(s1, s5),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 2) * n + r),
                    _mm256_permute2f128_ps::<0x20>(s2, s6),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 3) * n + r),
                    _mm256_permute2f128_ps::<0x20>(s3, s7),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 4) * n + r),
                    _mm256_permute2f128_ps::<0x31>(s0, s4),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 5) * n + r),
                    _mm256_permute2f128_ps::<0x31>(s1, s5),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 6) * n + r),
                    _mm256_permute2f128_ps::<0x31>(s2, s6),
                );
                _mm256_storeu_ps(
                    bt.add((kk + 7) * n + r),
                    _mm256_permute2f128_ps::<0x31>(s3, s7),
                );
                kk += 8;
            }
            while kk < k {
                for i in 0..8 {
                    *bt.add(kk * n + r + i) = *b.add((r + i) * ldb + kk);
                }
                kk += 1;
            }
            r += 8;
        }
        while r < n {
            let brow = b.add(r * ldb);
            for kk in 0..k {
                *bt.add(kk * n + r) = *brow.add(kk);
            }
            r += 1;
        }
    }
}

#[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    // Pack/transpose B[n, k] into contiguous L1-resident B^T[k, n], then run 6x16 outer-product GEMM.
    let mut bt_stack = [0.0f32; 8192];
    let mut bt_heap = Vec::new();
    let bt_ptr = if k * n <= 8192 {
        bt_stack.as_mut_ptr()
    } else {
        bt_heap.resize(k * n, 0.0);
        bt_heap.as_mut_ptr()
    };
    // SAFETY: caller verified bounds for `a`, `b`, `c`; `bt_ptr` has size `k * n`.
    unsafe {
        transpose_b_avx2(n, k, b, ldb, bt_ptr);
        gemm_nn_avx2(m, n, k, a, lda, bt_ptr, n, c, ldc, accumulate);
    }
}

#[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nn_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    // 6x16 register-blocked outer-product GEMM (12 YMM accumulators + 2 B + 1 A = 15 YMM regs, 0 spills).
    // SAFETY: caller verified bounds for `[m, k]`, `[k, n]`, and `[m, n]`.
    unsafe {
        let mut r = 0;
        while r + 6 <= m {
            let a0 = a.add(r * lda);
            let a1 = a.add((r + 1) * lda);
            let a2 = a.add((r + 2) * lda);
            let a3 = a.add((r + 3) * lda);
            let a4 = a.add((r + 4) * lda);
            let a5 = a.add((r + 5) * lda);
            let c0p = c.add(r * ldc);
            let c1p = c.add((r + 1) * ldc);
            let c2p = c.add((r + 2) * ldc);
            let c3p = c.add((r + 3) * ldc);
            let c4p = c.add((r + 4) * ldc);
            let c5p = c.add((r + 5) * ldc);
            let mut col = 0;
            while col + 16 <= n {
                let (mut v00, mut v01, mut v10, mut v11, mut v20, mut v21) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c0p.add(col + 8)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c1p.add(col + 8)),
                        _mm256_loadu_ps(c2p.add(col)),
                        _mm256_loadu_ps(c2p.add(col + 8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let (mut v30, mut v31, mut v40, mut v41, mut v50, mut v51) = if accumulate {
                    (
                        _mm256_loadu_ps(c3p.add(col)),
                        _mm256_loadu_ps(c3p.add(col + 8)),
                        _mm256_loadu_ps(c4p.add(col)),
                        _mm256_loadu_ps(c4p.add(col + 8)),
                        _mm256_loadu_ps(c5p.add(col)),
                        _mm256_loadu_ps(c5p.add(col + 8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let mut bp = b.add(col);
                let mut kk = 0;
                macro_rules! fma6x16_step {
                    ($off:expr) => {
                        let vb0 = _mm256_loadu_ps(bp);
                        let vb1 = _mm256_loadu_ps(bp.add(8));
                        let va0 = _mm256_broadcast_ss(&*a0.add(kk + $off));
                        v00 = _mm256_fmadd_ps(va0, vb0, v00);
                        v01 = _mm256_fmadd_ps(va0, vb1, v01);
                        let va1 = _mm256_broadcast_ss(&*a1.add(kk + $off));
                        v10 = _mm256_fmadd_ps(va1, vb0, v10);
                        v11 = _mm256_fmadd_ps(va1, vb1, v11);
                        let va2 = _mm256_broadcast_ss(&*a2.add(kk + $off));
                        v20 = _mm256_fmadd_ps(va2, vb0, v20);
                        v21 = _mm256_fmadd_ps(va2, vb1, v21);
                        let va3 = _mm256_broadcast_ss(&*a3.add(kk + $off));
                        v30 = _mm256_fmadd_ps(va3, vb0, v30);
                        v31 = _mm256_fmadd_ps(va3, vb1, v31);
                        let va4 = _mm256_broadcast_ss(&*a4.add(kk + $off));
                        v40 = _mm256_fmadd_ps(va4, vb0, v40);
                        v41 = _mm256_fmadd_ps(va4, vb1, v41);
                        let va5 = _mm256_broadcast_ss(&*a5.add(kk + $off));
                        v50 = _mm256_fmadd_ps(va5, vb0, v50);
                        v51 = _mm256_fmadd_ps(va5, vb1, v51);
                        bp = bp.add(ldb);
                    };
                }
                while kk + 4 <= k {
                    fma6x16_step!(0);
                    fma6x16_step!(1);
                    fma6x16_step!(2);
                    fma6x16_step!(3);
                    kk += 4;
                }
                while kk < k {
                    fma6x16_step!(0);
                    kk += 1;
                }
                _mm256_storeu_ps(c0p.add(col), v00);
                _mm256_storeu_ps(c0p.add(col + 8), v01);
                _mm256_storeu_ps(c1p.add(col), v10);
                _mm256_storeu_ps(c1p.add(col + 8), v11);
                _mm256_storeu_ps(c2p.add(col), v20);
                _mm256_storeu_ps(c2p.add(col + 8), v21);
                _mm256_storeu_ps(c3p.add(col), v30);
                _mm256_storeu_ps(c3p.add(col + 8), v31);
                _mm256_storeu_ps(c4p.add(col), v40);
                _mm256_storeu_ps(c4p.add(col + 8), v41);
                _mm256_storeu_ps(c5p.add(col), v50);
                _mm256_storeu_ps(c5p.add(col + 8), v51);
                col += 16;
            }
            while col + 8 <= n {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c2p.add(col)),
                        _mm256_loadu_ps(c3p.add(col)),
                        _mm256_loadu_ps(c4p.add(col)),
                        _mm256_loadu_ps(c5p.add(col)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                for kk in 0..k {
                    let vb = _mm256_loadu_ps(b.add(kk * ldb + col));
                    v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a0.add(kk)), vb, v0);
                    v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a1.add(kk)), vb, v1);
                    v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a2.add(kk)), vb, v2);
                    v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a3.add(kk)), vb, v3);
                    v4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a4.add(kk)), vb, v4);
                    v5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a5.add(kk)), vb, v5);
                }
                _mm256_storeu_ps(c0p.add(col), v0);
                _mm256_storeu_ps(c1p.add(col), v1);
                _mm256_storeu_ps(c2p.add(col), v2);
                _mm256_storeu_ps(c3p.add(col), v3);
                _mm256_storeu_ps(c4p.add(col), v4);
                _mm256_storeu_ps(c5p.add(col), v5);
                col += 8;
            }
            while col < n {
                let mut s = if accumulate {
                    [
                        *c0p.add(col),
                        *c1p.add(col),
                        *c2p.add(col),
                        *c3p.add(col),
                        *c4p.add(col),
                        *c5p.add(col),
                    ]
                } else {
                    [0.0; 6]
                };
                for kk in 0..k {
                    let bv = *b.add(kk * ldb + col);
                    s[0] += *a0.add(kk) * bv;
                    s[1] += *a1.add(kk) * bv;
                    s[2] += *a2.add(kk) * bv;
                    s[3] += *a3.add(kk) * bv;
                    s[4] += *a4.add(kk) * bv;
                    s[5] += *a5.add(kk) * bv;
                }
                *c0p.add(col) = s[0];
                *c1p.add(col) = s[1];
                *c2p.add(col) = s[2];
                *c3p.add(col) = s[3];
                *c4p.add(col) = s[4];
                *c5p.add(col) = s[5];
                col += 1;
            }
            r += 6;
        }
        while r + 2 <= m {
            let a0 = a.add(r * lda);
            let a1 = a.add((r + 1) * lda);
            let c0p = c.add(r * ldc);
            let c1p = c.add((r + 1) * ldc);
            let mut col = 0;
            while col + 16 <= n {
                let (mut v00, mut v01, mut v10, mut v11) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c0p.add(col + 8)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c1p.add(col + 8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                for kk in 0..k {
                    let brow = b.add(kk * ldb + col);
                    let vb0 = _mm256_loadu_ps(brow);
                    let vb1 = _mm256_loadu_ps(brow.add(8));
                    let va0 = _mm256_broadcast_ss(&*a0.add(kk));
                    v00 = _mm256_fmadd_ps(va0, vb0, v00);
                    v01 = _mm256_fmadd_ps(va0, vb1, v01);
                    let va1 = _mm256_broadcast_ss(&*a1.add(kk));
                    v10 = _mm256_fmadd_ps(va1, vb0, v10);
                    v11 = _mm256_fmadd_ps(va1, vb1, v11);
                }
                _mm256_storeu_ps(c0p.add(col), v00);
                _mm256_storeu_ps(c0p.add(col + 8), v01);
                _mm256_storeu_ps(c1p.add(col), v10);
                _mm256_storeu_ps(c1p.add(col + 8), v11);
                col += 16;
            }
            while col + 8 <= n {
                let (mut v0, mut v1) = if accumulate {
                    (_mm256_loadu_ps(c0p.add(col)), _mm256_loadu_ps(c1p.add(col)))
                } else {
                    (_mm256_setzero_ps(), _mm256_setzero_ps())
                };
                for kk in 0..k {
                    let vb = _mm256_loadu_ps(b.add(kk * ldb + col));
                    v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a0.add(kk)), vb, v0);
                    v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*a1.add(kk)), vb, v1);
                }
                _mm256_storeu_ps(c0p.add(col), v0);
                _mm256_storeu_ps(c1p.add(col), v1);
                col += 8;
            }
            while col < n {
                let mut s0 = if accumulate { *c0p.add(col) } else { 0.0 };
                let mut s1 = if accumulate { *c1p.add(col) } else { 0.0 };
                for kk in 0..k {
                    let bv = *b.add(kk * ldb + col);
                    s0 += *a0.add(kk) * bv;
                    s1 += *a1.add(kk) * bv;
                }
                *c0p.add(col) = s0;
                *c1p.add(col) = s1;
                col += 1;
            }
            r += 2;
        }
        while r < m {
            let a0 = a.add(r * lda);
            let c0p = c.add(r * ldc);
            let mut col = 0;
            while col + 8 <= n {
                let mut v0 = if accumulate {
                    _mm256_loadu_ps(c0p.add(col))
                } else {
                    _mm256_setzero_ps()
                };
                for kk in 0..k {
                    v0 = _mm256_fmadd_ps(
                        _mm256_broadcast_ss(&*a0.add(kk)),
                        _mm256_loadu_ps(b.add(kk * ldb + col)),
                        v0,
                    );
                }
                _mm256_storeu_ps(c0p.add(col), v0);
                col += 8;
            }
            while col < n {
                let mut s = if accumulate { *c0p.add(col) } else { 0.0 };
                for kk in 0..k {
                    s += *a0.add(kk) * *b.add(kk * ldb + col);
                }
                *c0p.add(col) = s;
                col += 1;
            }
            r += 1;
        }
    }
}

#[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tn_avx2(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    // C[m, n] (+)= A[k, m]^T @ B[k, n] with 6x16 register blocking.
    // SAFETY: caller verified bounds for `[k, m]`, `[k, n]`, and `[m, n]`.
    unsafe {
        let mut r = 0;
        while r + 6 <= m {
            let c0p = c.add(r * ldc);
            let c1p = c.add((r + 1) * ldc);
            let c2p = c.add((r + 2) * ldc);
            let c3p = c.add((r + 3) * ldc);
            let c4p = c.add((r + 4) * ldc);
            let c5p = c.add((r + 5) * ldc);
            let mut col = 0;
            while col + 16 <= n {
                let (mut v00, mut v01, mut v10, mut v11, mut v20, mut v21) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c0p.add(col + 8)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c1p.add(col + 8)),
                        _mm256_loadu_ps(c2p.add(col)),
                        _mm256_loadu_ps(c2p.add(col + 8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let (mut v30, mut v31, mut v40, mut v41, mut v50, mut v51) = if accumulate {
                    (
                        _mm256_loadu_ps(c3p.add(col)),
                        _mm256_loadu_ps(c3p.add(col + 8)),
                        _mm256_loadu_ps(c4p.add(col)),
                        _mm256_loadu_ps(c4p.add(col + 8)),
                        _mm256_loadu_ps(c5p.add(col)),
                        _mm256_loadu_ps(c5p.add(col + 8)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                let mut ap = a.add(r);
                let mut bp = b.add(col);
                let mut kk = 0;
                macro_rules! fma6x16_tn_step {
                    () => {
                        let vb0 = _mm256_loadu_ps(bp);
                        let vb1 = _mm256_loadu_ps(bp.add(8));
                        let va0 = _mm256_broadcast_ss(&*ap);
                        v00 = _mm256_fmadd_ps(va0, vb0, v00);
                        v01 = _mm256_fmadd_ps(va0, vb1, v01);
                        let va1 = _mm256_broadcast_ss(&*ap.add(1));
                        v10 = _mm256_fmadd_ps(va1, vb0, v10);
                        v11 = _mm256_fmadd_ps(va1, vb1, v11);
                        let va2 = _mm256_broadcast_ss(&*ap.add(2));
                        v20 = _mm256_fmadd_ps(va2, vb0, v20);
                        v21 = _mm256_fmadd_ps(va2, vb1, v21);
                        let va3 = _mm256_broadcast_ss(&*ap.add(3));
                        v30 = _mm256_fmadd_ps(va3, vb0, v30);
                        v31 = _mm256_fmadd_ps(va3, vb1, v31);
                        let va4 = _mm256_broadcast_ss(&*ap.add(4));
                        v40 = _mm256_fmadd_ps(va4, vb0, v40);
                        v41 = _mm256_fmadd_ps(va4, vb1, v41);
                        let va5 = _mm256_broadcast_ss(&*ap.add(5));
                        v50 = _mm256_fmadd_ps(va5, vb0, v50);
                        v51 = _mm256_fmadd_ps(va5, vb1, v51);
                        ap = ap.add(lda);
                        bp = bp.add(ldb);
                    };
                }
                while kk + 4 <= k {
                    fma6x16_tn_step!();
                    fma6x16_tn_step!();
                    fma6x16_tn_step!();
                    fma6x16_tn_step!();
                    kk += 4;
                }
                while kk < k {
                    fma6x16_tn_step!();
                    kk += 1;
                }
                _mm256_storeu_ps(c0p.add(col), v00);
                _mm256_storeu_ps(c0p.add(col + 8), v01);
                _mm256_storeu_ps(c1p.add(col), v10);
                _mm256_storeu_ps(c1p.add(col + 8), v11);
                _mm256_storeu_ps(c2p.add(col), v20);
                _mm256_storeu_ps(c2p.add(col + 8), v21);
                _mm256_storeu_ps(c3p.add(col), v30);
                _mm256_storeu_ps(c3p.add(col + 8), v31);
                _mm256_storeu_ps(c4p.add(col), v40);
                _mm256_storeu_ps(c4p.add(col + 8), v41);
                _mm256_storeu_ps(c5p.add(col), v50);
                _mm256_storeu_ps(c5p.add(col + 8), v51);
                col += 16;
            }
            while col + 8 <= n {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c2p.add(col)),
                        _mm256_loadu_ps(c3p.add(col)),
                        _mm256_loadu_ps(c4p.add(col)),
                        _mm256_loadu_ps(c5p.add(col)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                for kk in 0..k {
                    let arow = a.add(kk * lda + r);
                    let vb = _mm256_loadu_ps(b.add(kk * ldb + col));
                    v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow), vb, v0);
                    v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(1)), vb, v1);
                    v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(2)), vb, v2);
                    v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(3)), vb, v3);
                    v4 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(4)), vb, v4);
                    v5 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(5)), vb, v5);
                }
                _mm256_storeu_ps(c0p.add(col), v0);
                _mm256_storeu_ps(c1p.add(col), v1);
                _mm256_storeu_ps(c2p.add(col), v2);
                _mm256_storeu_ps(c3p.add(col), v3);
                _mm256_storeu_ps(c4p.add(col), v4);
                _mm256_storeu_ps(c5p.add(col), v5);
                col += 8;
            }
            while col < n {
                let mut s = if accumulate {
                    [
                        *c0p.add(col),
                        *c1p.add(col),
                        *c2p.add(col),
                        *c3p.add(col),
                        *c4p.add(col),
                        *c5p.add(col),
                    ]
                } else {
                    [0.0; 6]
                };
                for kk in 0..k {
                    let arow = a.add(kk * lda + r);
                    let bv = *b.add(kk * ldb + col);
                    s[0] += *arow * bv;
                    s[1] += *arow.add(1) * bv;
                    s[2] += *arow.add(2) * bv;
                    s[3] += *arow.add(3) * bv;
                    s[4] += *arow.add(4) * bv;
                    s[5] += *arow.add(5) * bv;
                }
                *c0p.add(col) = s[0];
                *c1p.add(col) = s[1];
                *c2p.add(col) = s[2];
                *c3p.add(col) = s[3];
                *c4p.add(col) = s[4];
                *c5p.add(col) = s[5];
                col += 1;
            }
            r += 6;
        }
        while r + 4 <= m {
            let c0p = c.add(r * ldc);
            let c1p = c.add((r + 1) * ldc);
            let c2p = c.add((r + 2) * ldc);
            let c3p = c.add((r + 3) * ldc);
            let mut col = 0;
            while col + 16 <= n {
                let (mut v00, mut v01, mut v10, mut v11, mut v20, mut v21, mut v30, mut v31) =
                    if accumulate {
                        (
                            _mm256_loadu_ps(c0p.add(col)),
                            _mm256_loadu_ps(c0p.add(col + 8)),
                            _mm256_loadu_ps(c1p.add(col)),
                            _mm256_loadu_ps(c1p.add(col + 8)),
                            _mm256_loadu_ps(c2p.add(col)),
                            _mm256_loadu_ps(c2p.add(col + 8)),
                            _mm256_loadu_ps(c3p.add(col)),
                            _mm256_loadu_ps(c3p.add(col + 8)),
                        )
                    } else {
                        (
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        )
                    };
                for kk in 0..k {
                    let arow = a.add(kk * lda + r);
                    let brow = b.add(kk * ldb + col);
                    let vb0 = _mm256_loadu_ps(brow);
                    let vb1 = _mm256_loadu_ps(brow.add(8));
                    let va0 = _mm256_broadcast_ss(&*arow);
                    v00 = _mm256_fmadd_ps(va0, vb0, v00);
                    v01 = _mm256_fmadd_ps(va0, vb1, v01);
                    let va1 = _mm256_broadcast_ss(&*arow.add(1));
                    v10 = _mm256_fmadd_ps(va1, vb0, v10);
                    v11 = _mm256_fmadd_ps(va1, vb1, v11);
                    let va2 = _mm256_broadcast_ss(&*arow.add(2));
                    v20 = _mm256_fmadd_ps(va2, vb0, v20);
                    v21 = _mm256_fmadd_ps(va2, vb1, v21);
                    let va3 = _mm256_broadcast_ss(&*arow.add(3));
                    v30 = _mm256_fmadd_ps(va3, vb0, v30);
                    v31 = _mm256_fmadd_ps(va3, vb1, v31);
                }
                _mm256_storeu_ps(c0p.add(col), v00);
                _mm256_storeu_ps(c0p.add(col + 8), v01);
                _mm256_storeu_ps(c1p.add(col), v10);
                _mm256_storeu_ps(c1p.add(col + 8), v11);
                _mm256_storeu_ps(c2p.add(col), v20);
                _mm256_storeu_ps(c2p.add(col + 8), v21);
                _mm256_storeu_ps(c3p.add(col), v30);
                _mm256_storeu_ps(c3p.add(col + 8), v31);
                col += 16;
            }
            while col + 8 <= n {
                let (mut v0, mut v1, mut v2, mut v3) = if accumulate {
                    (
                        _mm256_loadu_ps(c0p.add(col)),
                        _mm256_loadu_ps(c1p.add(col)),
                        _mm256_loadu_ps(c2p.add(col)),
                        _mm256_loadu_ps(c3p.add(col)),
                    )
                } else {
                    (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    )
                };
                for kk in 0..k {
                    let arow = a.add(kk * lda + r);
                    let vb = _mm256_loadu_ps(b.add(kk * ldb + col));
                    v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow), vb, v0);
                    v1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(1)), vb, v1);
                    v2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(2)), vb, v2);
                    v3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*arow.add(3)), vb, v3);
                }
                _mm256_storeu_ps(c0p.add(col), v0);
                _mm256_storeu_ps(c1p.add(col), v1);
                _mm256_storeu_ps(c2p.add(col), v2);
                _mm256_storeu_ps(c3p.add(col), v3);
                col += 8;
            }
            while col < n {
                let mut s = if accumulate {
                    [*c0p.add(col), *c1p.add(col), *c2p.add(col), *c3p.add(col)]
                } else {
                    [0.0; 4]
                };
                for kk in 0..k {
                    let arow = a.add(kk * lda + r);
                    let bv = *b.add(kk * ldb + col);
                    s[0] += *arow * bv;
                    s[1] += *arow.add(1) * bv;
                    s[2] += *arow.add(2) * bv;
                    s[3] += *arow.add(3) * bv;
                }
                *c0p.add(col) = s[0];
                *c1p.add(col) = s[1];
                *c2p.add(col) = s[2];
                *c3p.add(col) = s[3];
                col += 1;
            }
            r += 4;
        }
        while r < m {
            let c0p = c.add(r * ldc);
            for col in 0..n {
                let mut s = if accumulate { *c0p.add(col) } else { 0.0 };
                for kk in 0..k {
                    s += *a.add(kk * lda + r) * *b.add(kk * ldb + col);
                }
                *c0p.add(col) = s;
            }
            r += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tile_gemm_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(feature = "mkl")]
    {
        // SAFETY: validated row-major tile slice bounds.
        unsafe {
            fa_mkl_sgemm_layout(
                m as i32,
                n as i32,
                k as i32,
                0,
                1,
                lda as i32,
                ldb as i32,
                ldc as i32,
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                i32::from(accumulate),
                1,
            );
        }
        return;
    }
    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    if crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; tile slice bounds guaranteed by caller.
        unsafe {
            gemm_nt_avx2(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
                accumulate,
            );
        }
        return;
    }
    #[cfg(not(feature = "mkl"))]
    for r in 0..m {
        let arow = &a[r * lda..r * lda + k];
        let crow = &mut c[r * ldc..r * ldc + n];
        for col in 0..n {
            let brow = &b[col * ldb..col * ldb + k];
            let mut acc = if accumulate { crow[col] } else { 0.0 };
            for kk in 0..k {
                acc += arow[kk] * brow[kk];
            }
            crow[col] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tile_gemm_nn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(feature = "mkl")]
    {
        // SAFETY: validated row-major tile slice bounds.
        unsafe {
            fa_mkl_sgemm_layout(
                m as i32,
                n as i32,
                k as i32,
                0,
                0,
                lda as i32,
                ldb as i32,
                ldc as i32,
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                i32::from(accumulate),
                1,
            );
        }
        return;
    }
    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    if crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; tile slice bounds guaranteed by caller.
        unsafe {
            gemm_nn_avx2(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
                accumulate,
            );
        }
        return;
    }
    #[cfg(not(feature = "mkl"))]
    for r in 0..m {
        let crow = &mut c[r * ldc..r * ldc + n];
        if !accumulate {
            crow.fill(0.0);
        }
        for kk in 0..k {
            let av = a[r * lda + kk];
            let brow = &b[kk * ldb..kk * ldb + n];
            for col in 0..n {
                crow[col] += av * brow[col];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tile_gemm_tn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(feature = "mkl")]
    {
        // SAFETY: validated row-major tile slice bounds.
        unsafe {
            fa_mkl_sgemm_layout(
                m as i32,
                n as i32,
                k as i32,
                1,
                0,
                lda as i32,
                ldb as i32,
                ldc as i32,
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                i32::from(accumulate),
                1,
            );
        }
        return;
    }
    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    if crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; tile slice bounds guaranteed by caller.
        unsafe {
            gemm_tn_avx2(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
                accumulate,
            );
        }
        return;
    }
    #[cfg(not(feature = "mkl"))]
    for r in 0..m {
        let crow = &mut c[r * ldc..r * ldc + n];
        if !accumulate {
            crow.fill(0.0);
        }
        for kk in 0..k {
            let av = a[kk * lda + r];
            let brow = &b[kk * ldb..kk * ldb + n];
            for col in 0..n {
                crow[col] += av * brow[col];
            }
        }
    }
}

#[inline]
fn exp_row_shifted(row: &mut [f32], m: f32) -> f32 {
    if !m.is_finite() {
        row.fill(0.0);
        return 0.0;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if row.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA verified.
        return unsafe { exp_row_shifted_avx2(row, m) };
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        let p = if *v == f32::NEG_INFINITY {
            0.0
        } else {
            (*v - m).exp()
        };
        *v = p;
        sum += p;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_row_shifted_avx2(row: &mut [f32], m: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let n8 = n & !7;
    let ptr = row.as_mut_ptr();
    let vm = _mm256_set1_ps(m);
    let mut vsum = _mm256_setzero_ps();
    // SAFETY: `n8 <= n`.
    unsafe {
        let mut c = 0;
        while c < n8 {
            let vs = _mm256_loadu_ps(ptr.add(c));
            let vp = exp256_ps(_mm256_sub_ps(vs, vm));
            _mm256_storeu_ps(ptr.add(c), vp);
            vsum = _mm256_add_ps(vsum, vp);
            c += 8;
        }
        let mut rem = 0.0f32;
        for j in n8..n {
            let v = *ptr.add(j);
            let p = if v == f32::NEG_INFINITY {
                0.0
            } else {
                (v - m).exp()
            };
            *ptr.add(j) = p;
            rem += p;
        }
        hsum256_ps(vsum) + rem
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_row_avx2(dst: &mut [f32], factor: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let ptr = dst.as_mut_ptr();
    let vf = _mm256_set1_ps(factor);
    let mut c = 0;
    // SAFETY: `c + 8 <= n`.
    unsafe {
        while c + 8 <= n {
            _mm256_storeu_ps(ptr.add(c), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(c)), vf));
            c += 8;
        }
        while c < n {
            *ptr.add(c) *= factor;
            c += 1;
        }
    }
}

#[inline]
fn scale_row(dst: &mut [f32], factor: f32) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if dst.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2 checked.
        unsafe {
            scale_row_avx2(dst, factor);
        }
        return;
    }
    for v in dst.iter_mut() {
        *v *= factor;
    }
}

/// Resolved mask payload for one execution call.
enum MaskData<'a> {
    None,
    Packed {
        cu: CuSeqlensSlice<'a>,
        active_segs: usize,
        active_tokens: usize,
    },
    Bool {
        data: &'a [bool],
        mask_batch: usize,
        mask_heads: usize,
    },
    BiasF32 {
        data: &'a [f32],
        mask_batch: usize,
        mask_heads: usize,
    },
    BiasBf16 {
        data: &'a [u16],
        mask_batch: usize,
        mask_heads: usize,
    },
    BiasF16 {
        data: &'a [u16],
        mask_batch: usize,
        mask_heads: usize,
    },
}

fn validate_mask_shape_only(
    shape: &Shape,
    mask_batch: usize,
    mask_heads: usize,
    sq: usize,
    sk: usize,
) -> Result<()> {
    let dims = shape.dims();
    let ok =
        (dims.len() == 2 && mask_batch == 1 && mask_heads == 1 && dims[0] == sq && dims[1] == sk)
            || (dims.len() == 4
                && dims[0] == mask_batch
                && dims[1] == mask_heads
                && dims[2] == sq
                && dims[3] == sk);
    if !ok {
        return Err(invalid("SDPA mask/bias shape differs from SdpaMask spec"));
    }
    Ok(())
}

fn validate_mask_shape(
    layout: &Layout,
    mask_batch: usize,
    mask_heads: usize,
    sq: usize,
    sk: usize,
) -> Result<()> {
    if !layout.is_contiguous() || layout.offset() != 0 {
        return Err(invalid(
            "SDPA mask/bias view must be contiguous with zero offset",
        ));
    }
    validate_mask_shape_only(layout.shape(), mask_batch, mask_heads, sq, sk)
}

/// Internal borrowed mask/bias/cu_seqlens input avoiding any host allocation on `cpu::Tape`.
#[derive(Clone, Copy)]
pub(crate) enum MaskInput<'a> {
    Typed(&'a TypedTensor),
    F32(&'a crate::Tensor),
}

fn resolve_mask_data<'a>(
    spec: SdpaSpec,
    mask_or_cu: Option<MaskInput<'a>>,
    ctrl: Option<&StepControlBlock>,
) -> Result<MaskData<'a>> {
    match spec.mask() {
        SdpaMask::None
        | SdpaMask::Causal
        | SdpaMask::SlidingWindow { .. }
        | SdpaMask::StreamingChunk { .. } => Ok(MaskData::None),
        SdpaMask::PackedCuSeqlens { max_segments, .. } => {
            let Some(MaskInput::Typed(mv)) = mask_or_cu else {
                return Err(invalid("PackedCuSeqlens requires U32/I64 cu_seqlens input"));
            };
            let cu = CuSeqlensSlice::from_typed_tensor(mv)?;
            if cu.len() != max_segments + 1 {
                return Err(invalid("cu_seqlens length differs from max_segments + 1"));
            }
            let (active_segs, active_tokens) = parse_packed_seqlens(cu, spec.seq_q(), ctrl)?;
            Ok(MaskData::Packed {
                cu,
                active_segs,
                active_tokens,
            })
        }
        SdpaMask::BoolMask {
            mask_batch,
            mask_heads,
        } => {
            let Some(MaskInput::Typed(mv)) = mask_or_cu else {
                return Err(invalid("BoolMask requires Bool mask input"));
            };
            validate_mask_shape_only(
                mv.shape(),
                mask_batch,
                mask_heads,
                spec.seq_q(),
                spec.seq_k(),
            )?;
            let TypedTensor::Bool(bt) = mv else {
                return Err(invalid("BoolMask requires DType::Bool input"));
            };
            Ok(MaskData::Bool {
                data: bt.data(),
                mask_batch,
                mask_heads,
            })
        }
        SdpaMask::AdditiveBias {
            mask_batch,
            mask_heads,
            bias_dtype,
        } => match mask_or_cu {
            Some(MaskInput::F32(t)) => {
                if bias_dtype != DType::F32 {
                    return Err(invalid("AdditiveBias dtype differs from SdpaMask spec"));
                }
                validate_mask_shape_only(
                    t.shape(),
                    mask_batch,
                    mask_heads,
                    spec.seq_q(),
                    spec.seq_k(),
                )?;
                Ok(MaskData::BiasF32 {
                    data: t.data(),
                    mask_batch,
                    mask_heads,
                })
            }
            Some(MaskInput::Typed(mv)) => {
                if mv.dtype() != bias_dtype {
                    return Err(invalid("AdditiveBias dtype differs from SdpaMask spec"));
                }
                validate_mask_shape_only(
                    mv.shape(),
                    mask_batch,
                    mask_heads,
                    spec.seq_q(),
                    spec.seq_k(),
                )?;
                match mv {
                    TypedTensor::F32(t) => Ok(MaskData::BiasF32 {
                        data: t.data(),
                        mask_batch,
                        mask_heads,
                    }),
                    TypedTensor::Bf16(t) => Ok(MaskData::BiasBf16 {
                        data: t.bits(),
                        mask_batch,
                        mask_heads,
                    }),
                    TypedTensor::F16(t) => Ok(MaskData::BiasF16 {
                        data: t.bits(),
                        mask_batch,
                        mask_heads,
                    }),
                    _ => Err(invalid("AdditiveBias requires F32, Bf16, or F16 bias")),
                }
            }
            None => Err(invalid("AdditiveBias requires bias tensor input")),
        },
    }
}

/// Computes exact per-row valid key interval `[k_lo, k_hi)` for query index `i`.
#[inline]
fn row_key_bounds(spec: SdpaSpec, mask: &MaskData<'_>, i: usize) -> (usize, usize) {
    let sk = spec.seq_k();
    match spec.mask() {
        SdpaMask::None | SdpaMask::BoolMask { .. } | SdpaMask::AdditiveBias { .. } => (0, sk),
        SdpaMask::Causal => (0, (i + 1).min(sk)),
        SdpaMask::SlidingWindow { left, right } => {
            let lo = i.saturating_sub(left).min(sk);
            let hi = match right {
                Some(r) => i.saturating_add(r).saturating_add(1).min(sk),
                None => sk,
            };
            (lo, hi.max(lo))
        }
        SdpaMask::StreamingChunk {
            chunk_size,
            left_chunks,
            causal_in_chunk,
        } => {
            let c = i / chunk_size;
            let lo = c
                .saturating_sub(left_chunks)
                .saturating_mul(chunk_size)
                .min(sk);
            let hi = if causal_in_chunk {
                (i + 1).min(sk)
            } else {
                (c + 1).saturating_mul(chunk_size).min(sk)
            };
            (lo, hi.max(lo))
        }
        SdpaMask::PackedCuSeqlens {
            is_causal,
            window_left,
            ..
        } => {
            let MaskData::Packed {
                cu,
                active_segs,
                active_tokens,
            } = *mask
            else {
                return (0, 0);
            };
            let Some((s0, s1)) =
                packed_segment_for_token(cu, active_segs, active_tokens, spec.seq_q(), i)
            else {
                return (0, 0);
            };
            let lo = match window_left {
                Some(w) => s0.max(i.saturating_sub(w)),
                None => s0,
            };
            let hi = if is_causal { s1.min(i + 1) } else { s1 };
            (lo, hi.max(lo))
        }
    }
}

/// Loads `[rows, d]` rows starting at `t0` into contiguous FP32 tile buffer `dst`.
#[allow(clippy::too_many_arguments)]
fn pack_tile_to_f32(
    src: &TypedView<'_>,
    view: SdpaView4,
    b: usize,
    h: usize,
    t0: usize,
    rows: usize,
    d: usize,
    dst: &mut [f32],
) {
    let contig = view.inner_contiguous(d);
    let s3 = view.strides[3];
    match src {
        TypedView::F32(v) => {
            let data = v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let out = &mut dst[r * d..(r + 1) * d];
                if contig {
                    out.copy_from_slice(&data[base as usize..base as usize + d]);
                } else {
                    for k in 0..d {
                        out[k] = data[(base + k as isize * s3) as usize];
                    }
                }
            }
        }
        TypedView::Bf16(v) => {
            let data = v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let out = &mut dst[r * d..(r + 1) * d];
                if contig {
                    let sl = &data[base as usize..base as usize + d];
                    for k in 0..d {
                        out[k] = bf16_to_f32(sl[k]);
                    }
                } else {
                    for k in 0..d {
                        out[k] = bf16_to_f32(data[(base + k as isize * s3) as usize]);
                    }
                }
            }
        }
        TypedView::F16(v) => {
            let data = v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let out = &mut dst[r * d..(r + 1) * d];
                if contig {
                    let sl = &data[base as usize..base as usize + d];
                    for k in 0..d {
                        out[k] = f16_to_f32(sl[k]);
                    }
                } else {
                    for k in 0..d {
                        out[k] = f16_to_f32(data[(base + k as isize * s3) as usize]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Writes or accumulates FP32 tile `[rows, d]` into typed output view at `(b, h, t0..)`.
#[allow(clippy::too_many_arguments)]
fn store_tile_from_f32(
    dst: &mut TypedViewMut<'_>,
    view: SdpaView4,
    b: usize,
    h: usize,
    t0: usize,
    rows: usize,
    d: usize,
    src: &[f32],
    accumulate: bool,
) {
    let contig = view.inner_contiguous(d);
    let s3 = view.strides[3];
    match dst {
        TypedViewMut::F32(v) => {
            let data = &mut *v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let inp = &src[r * d..(r + 1) * d];
                if contig {
                    let out = &mut data[base as usize..base as usize + d];
                    if accumulate {
                        for k in 0..d {
                            out[k] += inp[k];
                        }
                    } else {
                        out.copy_from_slice(inp);
                    }
                } else {
                    for k in 0..d {
                        let idx = (base + k as isize * s3) as usize;
                        if accumulate {
                            data[idx] += inp[k];
                        } else {
                            data[idx] = inp[k];
                        }
                    }
                }
            }
        }
        TypedViewMut::Bf16(v) => {
            let data = &mut *v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let inp = &src[r * d..(r + 1) * d];
                for k in 0..d {
                    let idx = if contig {
                        base as usize + k
                    } else {
                        (base + k as isize * s3) as usize
                    };
                    if accumulate {
                        data[idx] = f32_to_bf16(bf16_to_f32(data[idx]) + inp[k]);
                    } else {
                        data[idx] = f32_to_bf16(inp[k]);
                    }
                }
            }
        }
        TypedViewMut::F16(v) => {
            let data = &mut *v.data;
            for r in 0..rows {
                let base = view.row_base(b, h, t0 + r);
                let inp = &src[r * d..(r + 1) * d];
                for k in 0..d {
                    let idx = if contig {
                        base as usize + k
                    } else {
                        (base + k as isize * s3) as usize
                    };
                    if accumulate {
                        data[idx] = f32_to_f16(f16_to_f32(data[idx]) + inp[k]);
                    } else {
                        data[idx] = f32_to_f16(inp[k]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

fn zero_typed_view(
    dst: &mut TypedViewMut<'_>,
    view: SdpaView4,
    b_len: usize,
    h_len: usize,
    t_len: usize,
    d: usize,
) {
    let contig = view.inner_contiguous(d);
    let s3 = view.strides[3];
    match dst {
        TypedViewMut::F32(v) => {
            let data = &mut *v.data;
            for b in 0..b_len {
                for h in 0..h_len {
                    for t in 0..t_len {
                        let base = view.row_base(b, h, t);
                        if contig {
                            data[base as usize..base as usize + d].fill(0.0);
                        } else {
                            for k in 0..d {
                                data[(base + k as isize * s3) as usize] = 0.0;
                            }
                        }
                    }
                }
            }
        }
        TypedViewMut::Bf16(v) => {
            let data = &mut *v.data;
            for b in 0..b_len {
                for h in 0..h_len {
                    for t in 0..t_len {
                        let base = view.row_base(b, h, t);
                        if contig {
                            data[base as usize..base as usize + d].fill(0);
                        } else {
                            for k in 0..d {
                                data[(base + k as isize * s3) as usize] = 0;
                            }
                        }
                    }
                }
            }
        }
        TypedViewMut::F16(v) => {
            let data = &mut *v.data;
            for b in 0..b_len {
                for h in 0..h_len {
                    for t in 0..t_len {
                        let base = view.row_base(b, h, t);
                        if contig {
                            data[base as usize..base as usize + d].fill(0);
                        } else {
                            for k in 0..d {
                                data[(base + k as isize * s3) as usize] = 0;
                            }
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn bool_tile_has_any(
    data: &[bool],
    bm: usize,
    hm: usize,
    mh: usize,
    sq: usize,
    sk: usize,
    i0: usize,
    br: usize,
    j0: usize,
    bc: usize,
) -> bool {
    let head_base = (bm * mh + hm) * sq * sk;
    for r in 0..br {
        let row = &data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
        if row.iter().any(|&v| v) {
            return true;
        }
    }
    false
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_row_max_avx2(row: &mut [f32], scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let ptr = row.as_mut_ptr();
    let vscale = _mm256_set1_ps(scale);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut c = 0;
    // SAFETY: `c + 8 <= n`.
    unsafe {
        while c + 8 <= n {
            let vs = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(c)), vscale);
            _mm256_storeu_ps(ptr.add(c), vs);
            vmax = _mm256_max_ps(vmax, vs);
            c += 8;
        }
        let mut mt = hmax256_ps(vmax);
        while c < n {
            let sc = *ptr.add(c) * scale;
            *ptr.add(c) = sc;
            if sc > mt || sc.is_nan() {
                mt = sc;
            }
            c += 1;
        }
        mt
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn bias_f32_row_max_avx2(row: &mut [f32], bias: &[f32], scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_mut_ptr();
    let bp = bias.as_ptr();
    let vscale = _mm256_set1_ps(scale);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut c = 0;
    // SAFETY: `c + 8 <= n` and `bias.len() == n`.
    unsafe {
        while c + 8 <= n {
            let vs = _mm256_fmadd_ps(
                _mm256_loadu_ps(rp.add(c)),
                vscale,
                _mm256_loadu_ps(bp.add(c)),
            );
            _mm256_storeu_ps(rp.add(c), vs);
            vmax = _mm256_max_ps(vmax, vs);
            c += 8;
        }
        let mut mt = hmax256_ps(vmax);
        while c < n {
            let sc = *rp.add(c) * scale + *bp.add(c);
            *rp.add(c) = sc;
            if sc > mt || sc.is_nan() {
                mt = sc;
            }
            c += 1;
        }
        mt
    }
}

/// Applies scale + structural range / BoolMask / AdditiveBias onto `s_tile[br * bc]`, returning
/// per-row tile maxima in `row_max[0..br]` (or `-INFINITY` if all entries in the tile are masked).
#[allow(clippy::too_many_arguments)]
fn apply_scale_and_mask_tile(
    s_tile: &mut [f32],
    row_klo: &[usize],
    row_khi: &[usize],
    mask: &MaskData<'_>,
    b: usize,
    h: usize,
    sq: usize,
    sk: usize,
    i0: usize,
    br: usize,
    j0: usize,
    bc: usize,
    scale: f32,
    row_max: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let use_avx2 = crate::simd_math::avx2_available();
    match *mask {
        MaskData::None | MaskData::Packed { .. } => {
            for r in 0..br {
                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                let klo = row_klo[r];
                let khi = row_khi[r];
                let c_lo = klo.saturating_sub(j0).min(bc);
                let c_hi = khi.saturating_sub(j0).min(bc);
                if c_lo >= c_hi {
                    s_row.fill(f32::NEG_INFINITY);
                    row_max[r] = f32::NEG_INFINITY;
                    continue;
                }
                s_row[..c_lo].fill(f32::NEG_INFINITY);
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                let mt = if use_avx2 && c_hi - c_lo >= 8 {
                    // SAFETY: runtime AVX2+FMA checked.
                    unsafe { scale_row_max_avx2(&mut s_row[c_lo..c_hi], scale) }
                } else {
                    let mut mt = f32::NEG_INFINITY;
                    for c in c_lo..c_hi {
                        let sc = s_row[c] * scale;
                        s_row[c] = sc;
                        if sc > mt || sc.is_nan() {
                            mt = sc;
                        }
                    }
                    mt
                };
                #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                let mt = {
                    let mut mt = f32::NEG_INFINITY;
                    for c in c_lo..c_hi {
                        let sc = s_row[c] * scale;
                        s_row[c] = sc;
                        if sc > mt || sc.is_nan() {
                            mt = sc;
                        }
                    }
                    mt
                };
                s_row[c_hi..bc].fill(f32::NEG_INFINITY);
                row_max[r] = mt;
            }
        }
        MaskData::Bool {
            data,
            mask_batch,
            mask_heads,
        } => {
            let bm = if mask_batch == 1 { 0 } else { b };
            let hm = if mask_heads == 1 { 0 } else { h };
            let head_base = (bm * mask_heads + hm) * sq * sk;
            for r in 0..br {
                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                let m_row =
                    &data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let mut mt = f32::NEG_INFINITY;
                for c in 0..bc {
                    if m_row[c] {
                        let sc = s_row[c] * scale;
                        s_row[c] = sc;
                        if sc > mt || sc.is_nan() {
                            mt = sc;
                        }
                    } else {
                        s_row[c] = f32::NEG_INFINITY;
                    }
                }
                row_max[r] = mt;
            }
        }
        MaskData::BiasF32 {
            data,
            mask_batch,
            mask_heads,
        } => {
            let bm = if mask_batch == 1 { 0 } else { b };
            let hm = if mask_heads == 1 { 0 } else { h };
            let head_base = (bm * mask_heads + hm) * sq * sk;
            for r in 0..br {
                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                let b_row =
                    &data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                let mt = if use_avx2 && bc >= 8 {
                    // SAFETY: runtime AVX2+FMA checked; equal slice lengths.
                    unsafe { bias_f32_row_max_avx2(s_row, b_row, scale) }
                } else {
                    let mut mt = f32::NEG_INFINITY;
                    for c in 0..bc {
                        let sc = s_row[c] * scale + b_row[c];
                        s_row[c] = sc;
                        if sc > mt || sc.is_nan() {
                            mt = sc;
                        }
                    }
                    mt
                };
                #[cfg(not(all(target_arch = "x86_64", not(miri))))]
                let mt = {
                    let mut mt = f32::NEG_INFINITY;
                    for c in 0..bc {
                        let sc = s_row[c] * scale + b_row[c];
                        s_row[c] = sc;
                        if sc > mt || sc.is_nan() {
                            mt = sc;
                        }
                    }
                    mt
                };
                row_max[r] = mt;
            }
        }
        MaskData::BiasBf16 {
            data,
            mask_batch,
            mask_heads,
        } => {
            let bm = if mask_batch == 1 { 0 } else { b };
            let hm = if mask_heads == 1 { 0 } else { h };
            let head_base = (bm * mask_heads + hm) * sq * sk;
            for r in 0..br {
                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                let b_row =
                    &data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let mut mt = f32::NEG_INFINITY;
                for c in 0..bc {
                    let sc = s_row[c] * scale + bf16_to_f32(b_row[c]);
                    s_row[c] = sc;
                    if sc > mt || sc.is_nan() {
                        mt = sc;
                    }
                }
                row_max[r] = mt;
            }
        }
        MaskData::BiasF16 {
            data,
            mask_batch,
            mask_heads,
        } => {
            let bm = if mask_batch == 1 { 0 } else { b };
            let hm = if mask_heads == 1 { 0 } else { h };
            let head_base = (bm * mask_heads + hm) * sq * sk;
            for r in 0..br {
                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                let b_row =
                    &data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let mut mt = f32::NEG_INFINITY;
                for c in 0..bc {
                    let sc = s_row[c] * scale + f16_to_f32(b_row[c]);
                    s_row[c] = sc;
                    if sc > mt || sc.is_nan() {
                        mt = sc;
                    }
                }
                row_max[r] = mt;
            }
        }
    }
}

#[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
#[allow(clippy::too_many_arguments)]
fn pretranspose_kv_head(
    src: &TypedView<'_>,
    view: SdpaView4,
    f32_direct: bool,
    b: usize,
    h_kv: usize,
    sk: usize,
    d: usize,
    pack_buf: &mut [f32],
    dst: &mut [f32],
) {
    let mut j0 = 0;
    while j0 < sk {
        let bc = (sk - j0).min(BC);
        let (slice, ld): (&[f32], usize) = if f32_direct {
            let TypedView::F32(tv) = src else {
                unreachable!()
            };
            let b0 = view.row_base(b, h_kv, j0) as usize;
            (
                &tv.data[b0..],
                if sk <= 1 { d } else { view.strides[2] as usize },
            )
        } else {
            pack_tile_to_f32(src, view, b, h_kv, j0, bc, d, &mut pack_buf[..bc * d]);
            (&pack_buf[..bc * d], d)
        };
        // SAFETY: runtime AVX2+FMA checked by caller; `dst[j0*d..(j0+bc)*d]` has length `bc * d`.
        unsafe {
            transpose_b_avx2(bc, d, slice.as_ptr(), ld, dst.as_mut_ptr().add(j0 * d));
        }
        j0 += bc;
    }
}

/// Prepared CPU masked / block-sparse / packed SDPA forward plan (`F32`, `Bf16`, `F16`).
pub struct MaskedSdpaPlan {
    spec: SdpaSpec,
    dtype: DType,
    q_layout: Layout,
    k_layout: Layout,
    v_layout: Layout,
    o_layout: Layout,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    ov: SdpaView4,
}

impl MaskedSdpaPlan {
    pub fn new(
        spec: SdpaSpec,
        dtype: DType,
        query: &Layout,
        key: &Layout,
        value: &Layout,
        output: &Layout,
    ) -> Result<Self> {
        if !dtype.is_float() {
            return Err(invalid("MaskedSdpaPlan requires F32, Bf16, or F16 dtype"));
        }
        let qs = spec.query_shape();
        let kvs = spec.kv_shape();
        let qv = SdpaView4::new(query, &qs, false)?;
        let kv = SdpaView4::new(key, &kvs, false)?;
        let vv = SdpaView4::new(value, &kvs, false)?;
        let ov = SdpaView4::new(output, &qs, true)?;
        Ok(Self {
            spec,
            dtype,
            q_layout: query.clone(),
            k_layout: key.clone(),
            v_layout: value.clone(),
            o_layout: output.clone(),
            qv,
            kv,
            vv,
            ov,
        })
    }

    pub fn spec(&self) -> SdpaSpec {
        self.spec
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    pub fn run(
        &self,
        query: &TypedView<'_>,
        key: &TypedView<'_>,
        value: &TypedView<'_>,
        mask_or_cu: Option<&TypedTensor>,
        ctrl: Option<&StepControlBlock>,
        output: &mut TypedViewMut<'_>,
    ) -> Result<()> {
        self.run_inner(
            query,
            key,
            value,
            mask_or_cu.map(MaskInput::Typed),
            ctrl,
            output,
        )
    }

    pub(crate) fn run_inner(
        &self,
        query: &TypedView<'_>,
        key: &TypedView<'_>,
        value: &TypedView<'_>,
        mask_or_cu: Option<MaskInput<'_>>,
        ctrl: Option<&StepControlBlock>,
        output: &mut TypedViewMut<'_>,
    ) -> Result<()> {
        self.run_inner_with_saved(query, key, value, mask_or_cu, ctrl, output, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_inner_with_saved(
        &self,
        query: &TypedView<'_>,
        key: &TypedView<'_>,
        value: &TypedView<'_>,
        mask_or_cu: Option<MaskInput<'_>>,
        ctrl: Option<&StepControlBlock>,
        output: &mut TypedViewMut<'_>,
        mut lse_out: Option<&mut [f32]>,
        mut o_f32_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if query.dtype() != self.dtype
            || key.dtype() != self.dtype
            || value.dtype() != self.dtype
            || output.dtype() != self.dtype
        {
            return Err(invalid("MaskedSdpaPlan dtype differs from prepared plan"));
        }
        if query.layout() != &self.q_layout
            || key.layout() != &self.k_layout
            || value.layout() != &self.v_layout
            || output.layout() != &self.o_layout
        {
            return Err(invalid("MaskedSdpaPlan layouts differ from prepared plan"));
        }
        let s = self.spec;
        if s.batch() == 0 || s.num_heads() == 0 || s.seq_q() == 0 || s.head_dim() == 0 {
            return Ok(());
        }
        let mask_data = resolve_mask_data(s, mask_or_cu, ctrl)?;
        let gqa = s.num_heads() / s.num_kv_heads();
        let d = s.head_dim();
        let scale = s.scale();
        let sq = s.seq_q();
        let sk = s.seq_k();

        let mut s_tile = [0.0f32; BR * BC];
        let mut row_max = [f32::NEG_INFINITY; BR];
        let mut m_prev = [f32::NEG_INFINITY; BR];
        let mut l_acc = [0.0f32; BR];
        let mut row_klo = [0usize; BR];
        let mut row_khi = [0usize; BR];

        // Stack buffers for D <= 128 (zero heap allocs for all standard audio head dims).
        let mut q_stack = [0.0f32; BR * 128];
        let mut k_stack = [0.0f32; BC * 128];
        let mut v_stack = [0.0f32; BC * 128];
        let mut o_stack = [0.0f32; BR * 128];
        let mut q_heap = Vec::new();
        let mut k_heap = Vec::new();
        let mut v_heap = Vec::new();
        let mut o_heap = Vec::new();
        let (q_buf, k_buf, v_buf, o_buf): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) =
            if d <= 128 {
                (
                    &mut q_stack[..BR * d],
                    &mut k_stack[..BC * d],
                    &mut v_stack[..BC * d],
                    &mut o_stack[..BR * d],
                )
            } else {
                q_heap.resize(BR * d, 0.0);
                k_heap.resize(BC * d, 0.0);
                v_heap.resize(BC * d, 0.0);
                o_heap.resize(BR * d, 0.0);
                (&mut q_heap, &mut k_heap, &mut v_heap, &mut o_heap)
            };

        let f32_direct_q = self.dtype == DType::F32
            && self.qv.inner_contiguous(d)
            && self.qv.strides[2] >= d as isize;
        let f32_direct_k = self.dtype == DType::F32
            && self.kv.inner_contiguous(d)
            && self.kv.strides[2] >= d as isize;
        let f32_direct_v = self.dtype == DType::F32
            && self.vv.inner_contiguous(d)
            && self.vv.strides[2] >= d as isize;

        #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
        let use_kt_cache = sk >= BC && sk * d <= 262_144 && crate::simd_math::avx2_available();
        #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
        let mut kt_head = if use_kt_cache {
            vec![0.0f32; sk * d]
        } else {
            Vec::new()
        };

        for b in 0..s.batch() {
            for h_kv in 0..s.num_kv_heads() {
                #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
                if use_kt_cache {
                    pretranspose_kv_head(
                        key,
                        self.kv,
                        f32_direct_k,
                        b,
                        h_kv,
                        sk,
                        d,
                        k_buf,
                        &mut kt_head,
                    );
                }
                for gq in 0..gqa {
                    let h = h_kv * gqa + gq;
                    let mut i0 = 0;
                    while i0 < sq {
                        let br = (sq - i0).min(BR);
                        let mut blk_kmin = sk;
                        let mut blk_kmax = 0usize;
                        for r in 0..br {
                            let (lo, hi) = row_key_bounds(s, &mask_data, i0 + r);
                            row_klo[r] = lo;
                            row_khi[r] = hi;
                            if lo < hi {
                                blk_kmin = blk_kmin.min(lo);
                                blk_kmax = blk_kmax.max(hi);
                            }
                            m_prev[r] = f32::NEG_INFINITY;
                            l_acc[r] = 0.0;
                        }
                        o_buf[..br * d].fill(0.0);

                        if blk_kmin >= blk_kmax {
                            store_tile_from_f32(
                                output,
                                self.ov,
                                b,
                                h,
                                i0,
                                br,
                                d,
                                &o_buf[..br * d],
                                false,
                            );
                            let bh = b * s.num_heads() + h;
                            if let Some(lse) = lse_out.as_deref_mut() {
                                lse[bh * sq + i0..bh * sq + i0 + br].fill(f32::NEG_INFINITY);
                            }
                            if let Some(osave) = o_f32_out.as_deref_mut() {
                                osave[(bh * sq + i0) * d..(bh * sq + i0 + br) * d].fill(0.0);
                            }
                            i0 += br;
                            continue;
                        }

                        let (q_slice, ldq): (&[f32], usize) = if f32_direct_q {
                            let TypedView::F32(qv) = query else {
                                unreachable!()
                            };
                            let qb0 = self.qv.row_base(b, h, i0) as usize;
                            let ld = if sq <= 1 {
                                d
                            } else {
                                self.qv.strides[2] as usize
                            };
                            (&qv.data[qb0..], ld)
                        } else {
                            pack_tile_to_f32(query, self.qv, b, h, i0, br, d, &mut q_buf[..br * d]);
                            (&q_buf[..br * d], d)
                        };

                        let mut j0 = blk_kmin;
                        while j0 < blk_kmax {
                            let bc = (blk_kmax - j0).min(BC);
                            if let MaskData::Bool {
                                data,
                                mask_batch,
                                mask_heads,
                            } = mask_data
                            {
                                let bm = if mask_batch == 1 { 0 } else { b };
                                let hm = if mask_heads == 1 { 0 } else { h };
                                if !bool_tile_has_any(
                                    data, bm, hm, mask_heads, sq, sk, i0, br, j0, bc,
                                ) {
                                    j0 += bc;
                                    continue;
                                }
                            }

                            #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
                            let used_kt =
                                use_kt_cache && j0.is_multiple_of(BC) && bc == (sk - j0).min(BC);
                            #[cfg(not(all(
                                not(feature = "mkl"),
                                target_arch = "x86_64",
                                not(miri)
                            )))]
                            let used_kt = false;
                            if used_kt {
                                #[cfg(all(
                                    not(feature = "mkl"),
                                    target_arch = "x86_64",
                                    not(miri)
                                ))]
                                tile_gemm_nn(
                                    br,
                                    bc,
                                    d,
                                    q_slice,
                                    ldq,
                                    &kt_head[j0 * d..(j0 + bc) * d],
                                    bc,
                                    &mut s_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            } else {
                                let (k_slice, ldk): (&[f32], usize) = if f32_direct_k {
                                    let TypedView::F32(kv) = key else {
                                        unreachable!()
                                    };
                                    let kb0 = self.kv.row_base(b, h_kv, j0) as usize;
                                    let ld = if sk <= 1 {
                                        d
                                    } else {
                                        self.kv.strides[2] as usize
                                    };
                                    (&kv.data[kb0..], ld)
                                } else {
                                    pack_tile_to_f32(
                                        key,
                                        self.kv,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &mut k_buf[..bc * d],
                                    );
                                    (&k_buf[..bc * d], d)
                                };
                                tile_gemm_nt(
                                    br,
                                    bc,
                                    d,
                                    q_slice,
                                    ldq,
                                    k_slice,
                                    ldk,
                                    &mut s_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            }
                            apply_scale_and_mask_tile(
                                &mut s_tile[..br * bc],
                                &row_klo[..br],
                                &row_khi[..br],
                                &mask_data,
                                b,
                                h,
                                sq,
                                sk,
                                i0,
                                br,
                                j0,
                                bc,
                                scale,
                                &mut row_max[..br],
                            );

                            let mut tile_active = false;
                            for r in 0..br {
                                let mt = row_max[r];
                                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                                if mt == f32::NEG_INFINITY {
                                    s_row.fill(0.0);
                                    continue;
                                }
                                tile_active = true;
                                let mp = m_prev[r];
                                let m_new = if mp.is_nan() || mt.is_nan() {
                                    f32::NAN
                                } else {
                                    mp.max(mt)
                                };
                                if l_acc[r] > 0.0 {
                                    let alpha = if mp == f32::NEG_INFINITY {
                                        0.0
                                    } else {
                                        (mp - m_new).exp()
                                    };
                                    if alpha != 1.0 {
                                        scale_row(&mut o_buf[r * d..(r + 1) * d], alpha);
                                        l_acc[r] *= alpha;
                                    }
                                }
                                m_prev[r] = m_new;
                                l_acc[r] += exp_row_shifted(s_row, m_new);
                            }

                            if tile_active {
                                let (v_slice, ldv): (&[f32], usize) = if f32_direct_v {
                                    let TypedView::F32(vv) = value else {
                                        unreachable!()
                                    };
                                    let vb0 = self.vv.row_base(b, h_kv, j0) as usize;
                                    let ld = if sk <= 1 {
                                        d
                                    } else {
                                        self.vv.strides[2] as usize
                                    };
                                    (&vv.data[vb0..], ld)
                                } else {
                                    pack_tile_to_f32(
                                        value,
                                        self.vv,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &mut v_buf[..bc * d],
                                    );
                                    (&v_buf[..bc * d], d)
                                };
                                tile_gemm_nn(
                                    br,
                                    d,
                                    bc,
                                    &s_tile[..br * bc],
                                    bc,
                                    v_slice,
                                    ldv,
                                    &mut o_buf[..br * d],
                                    d,
                                    true,
                                );
                            }
                            j0 += bc;
                        }

                        let bh = b * s.num_heads() + h;
                        for r in 0..br {
                            let (inv_l, lse_val) = if l_acc[r] > 0.0 && m_prev[r].is_finite() {
                                (1.0 / l_acc[r], m_prev[r] + l_acc[r].ln())
                            } else {
                                (0.0, f32::NEG_INFINITY)
                            };
                            scale_row(&mut o_buf[r * d..(r + 1) * d], inv_l);
                            if let Some(lse) = lse_out.as_deref_mut() {
                                lse[bh * sq + i0 + r] = lse_val;
                            }
                        }
                        if let Some(osave) = o_f32_out.as_deref_mut() {
                            osave[(bh * sq + i0) * d..(bh * sq + i0 + br) * d]
                                .copy_from_slice(&o_buf[..br * d]);
                        }
                        store_tile_from_f32(
                            output,
                            self.ov,
                            b,
                            h,
                            i0,
                            br,
                            d,
                            &o_buf[..br * d],
                            false,
                        );
                        i0 += br;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Prepared CPU masked / block-sparse / packed SDPA local VJP (`dQ`, `dK`, `dV`, `dBias`).
pub struct MaskedSdpaBackward {
    spec: SdpaSpec,
    operand: SdpaOperand,
    dtype: DType,
    q_layout: Layout,
    k_layout: Layout,
    v_layout: Layout,
    dy_layout: Layout,
    out_layout: Layout,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    dyv: SdpaView4,
    outv: Option<SdpaView4>,
    bias_dims: Option<(usize, usize)>,
}

impl MaskedSdpaBackward {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        operand: SdpaOperand,
        spec: SdpaSpec,
        dtype: DType,
        query: &Layout,
        key: &Layout,
        value: &Layout,
        upstream: &Layout,
        output: &Layout,
    ) -> Result<Self> {
        if !dtype.is_float() {
            return Err(invalid(
                "MaskedSdpaBackward requires F32, Bf16, or F16 dtype",
            ));
        }
        let qs = spec.query_shape();
        let kvs = spec.kv_shape();
        let qv = SdpaView4::new(query, &qs, false)?;
        let kv = SdpaView4::new(key, &kvs, false)?;
        let vv = SdpaView4::new(value, &kvs, false)?;
        let dyv = SdpaView4::new(upstream, &qs, false)?;
        let (outv, bias_dims) = match operand {
            SdpaOperand::Query => (Some(SdpaView4::new(output, &qs, true)?), None),
            SdpaOperand::Key | SdpaOperand::Value => {
                (Some(SdpaView4::new(output, &kvs, true)?), None)
            }
            SdpaOperand::Bias => {
                let SdpaMask::AdditiveBias {
                    mask_batch,
                    mask_heads,
                    ..
                } = spec.mask()
                else {
                    return Err(invalid(
                        "SdpaOperand::Bias backward requires SdpaMask::AdditiveBias",
                    ));
                };
                validate_mask_shape(output, mask_batch, mask_heads, spec.seq_q(), spec.seq_k())?;
                (None, Some((mask_batch, mask_heads)))
            }
        };
        Ok(Self {
            spec,
            operand,
            dtype,
            q_layout: query.clone(),
            k_layout: key.clone(),
            v_layout: value.clone(),
            dy_layout: upstream.clone(),
            out_layout: output.clone(),
            qv,
            kv,
            vv,
            dyv,
            outv,
            bias_dims,
        })
    }

    pub fn spec(&self) -> SdpaSpec {
        self.spec
    }
    pub fn operand(&self) -> SdpaOperand {
        self.operand
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn input_dependencies(&self) -> [bool; 4] {
        let need_mask = self.spec.requires_mask_input();
        match self.operand {
            SdpaOperand::Query | SdpaOperand::Key | SdpaOperand::Bias => {
                [true, true, true, need_mask]
            }
            SdpaOperand::Value => [true, true, false, need_mask],
        }
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        size_of::<Self>()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        query: Option<&TypedView<'_>>,
        key: Option<&TypedView<'_>>,
        value: Option<&TypedView<'_>>,
        mask_or_cu: Option<&TypedTensor>,
        ctrl: Option<&StepControlBlock>,
        upstream: &TypedView<'_>,
        output: &mut TypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        self.run_inner(
            query,
            key,
            value,
            mask_or_cu.map(MaskInput::Typed),
            ctrl,
            upstream,
            output,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_inner(
        &self,
        query: Option<&TypedView<'_>>,
        key: Option<&TypedView<'_>>,
        value: Option<&TypedView<'_>>,
        mask_or_cu: Option<MaskInput<'_>>,
        ctrl: Option<&StepControlBlock>,
        upstream: &TypedView<'_>,
        output: &mut TypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        let q = query.ok_or_else(|| invalid("MaskedSdpaBackward requires saved query"))?;
        let k = key.ok_or_else(|| invalid("MaskedSdpaBackward requires saved key"))?;
        if q.layout() != &self.q_layout
            || k.layout() != &self.k_layout
            || upstream.layout() != &self.dy_layout
            || output.layout() != &self.out_layout
        {
            return Err(invalid(
                "MaskedSdpaBackward layouts differ from prepared plan",
            ));
        }
        if q.dtype() != self.dtype || k.dtype() != self.dtype || upstream.dtype() != self.dtype {
            return Err(invalid(
                "MaskedSdpaBackward dtype differs from prepared plan",
            ));
        }
        let v_opt = if self.operand != SdpaOperand::Value {
            let v = value.ok_or_else(|| invalid("MaskedSdpaBackward requires saved value"))?;
            if v.layout() != &self.v_layout || v.dtype() != self.dtype {
                return Err(invalid(
                    "MaskedSdpaBackward value layout/dtype differs from prepared plan",
                ));
            }
            Some(v)
        } else {
            None
        };
        match self.operand {
            SdpaOperand::Query => run_masked_sdpa_bwd_all(
                self.spec,
                self.dtype,
                self.qv,
                self.kv,
                self.vv,
                self.dyv,
                q,
                k,
                v_opt,
                mask_or_cu,
                ctrl,
                upstream,
                Some((output, self.outv.unwrap(), mode)),
                None,
                None,
                None,
            ),
            SdpaOperand::Key => run_masked_sdpa_bwd_all(
                self.spec,
                self.dtype,
                self.qv,
                self.kv,
                self.vv,
                self.dyv,
                q,
                k,
                v_opt,
                mask_or_cu,
                ctrl,
                upstream,
                None,
                Some((output, self.outv.unwrap(), mode)),
                None,
                None,
            ),
            SdpaOperand::Value => run_masked_sdpa_bwd_all(
                self.spec,
                self.dtype,
                self.qv,
                self.kv,
                self.vv,
                self.dyv,
                q,
                k,
                v_opt,
                mask_or_cu,
                ctrl,
                upstream,
                None,
                None,
                Some((output, self.outv.unwrap(), mode)),
                None,
            ),
            SdpaOperand::Bias => {
                let (mb, mh) = self.bias_dims.unwrap();
                run_masked_sdpa_bwd_all(
                    self.spec,
                    self.dtype,
                    self.qv,
                    self.kv,
                    self.vv,
                    self.dyv,
                    q,
                    k,
                    v_opt,
                    mask_or_cu,
                    ctrl,
                    upstream,
                    None,
                    None,
                    None,
                    Some((output, mb, mh, mode)),
                )
            }
        }
    }
}

/// Fused single-pass CPU backward computing any subset of `(dQ, dK, dV, dBias)` simultaneously
/// over only the active sparse tiles (eliminates redundant `Q@K^T` and `softmax` recomputation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_masked_sdpa_bwd_all(
    spec: SdpaSpec,
    dtype: DType,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    dyv: SdpaView4,
    query: &TypedView<'_>,
    key: &TypedView<'_>,
    value: Option<&TypedView<'_>>,
    mask_or_cu: Option<MaskInput<'_>>,
    ctrl: Option<&StepControlBlock>,
    upstream: &TypedView<'_>,
    dq_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dk_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dv_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dbias_out: Option<(&mut TypedViewMut<'_>, usize, usize, GradientMode)>,
) -> Result<()> {
    run_masked_sdpa_bwd_all_with_saved(
        spec, dtype, qv, kv, vv, dyv, query, key, value, mask_or_cu, ctrl, upstream, None, None,
        dq_out, dk_out, dv_out, dbias_out,
    )
}

/// Same as `run_masked_sdpa_bwd_all`, optionally consuming saved forward `LSE` and FP32 `O`
/// to skip Pass 1 completely (5 GEMMs instead of 7 GEMMs, 1 `exp` instead of 2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_masked_sdpa_bwd_all_with_saved(
    spec: SdpaSpec,
    dtype: DType,
    qv: SdpaView4,
    kv: SdpaView4,
    vv: SdpaView4,
    dyv: SdpaView4,
    query: &TypedView<'_>,
    key: &TypedView<'_>,
    value: Option<&TypedView<'_>>,
    mask_or_cu: Option<MaskInput<'_>>,
    ctrl: Option<&StepControlBlock>,
    upstream: &TypedView<'_>,
    saved_lse: Option<&[f32]>,
    saved_o_f32: Option<&[f32]>,
    mut dq_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    mut dk_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    mut dv_out: Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    mut dbias_out: Option<(&mut TypedViewMut<'_>, usize, usize, GradientMode)>,
) -> Result<()> {
    if spec.batch() == 0 || spec.num_heads() == 0 || spec.seq_q() == 0 || spec.head_dim() == 0 {
        return Ok(());
    }
    let mask_data = resolve_mask_data(spec, mask_or_cu, ctrl)?;
    let gqa = spec.num_heads() / spec.num_kv_heads();
    let d = spec.head_dim();
    let scale = spec.scale();
    let sq = spec.seq_q();
    let sk = spec.seq_k();
    let need_ds = dq_out.is_some() || dk_out.is_some() || dbias_out.is_some();

    // Clear targets in Overwrite mode once before tiled accumulation.
    if let Some((dst, view, mode)) = dq_out.as_mut() {
        if *mode == GradientMode::Overwrite {
            zero_typed_view(dst, *view, spec.batch(), spec.num_heads(), sq, d);
        }
    }
    if let Some((dst, view, mode)) = dk_out.as_mut() {
        if *mode == GradientMode::Overwrite {
            zero_typed_view(dst, *view, spec.batch(), spec.num_kv_heads(), sk, d);
        }
    }
    if let Some((dst, view, mode)) = dv_out.as_mut() {
        if *mode == GradientMode::Overwrite {
            zero_typed_view(dst, *view, spec.batch(), spec.num_kv_heads(), sk, d);
        }
    }
    if let Some((dst, _, _, mode)) = dbias_out.as_mut() {
        if *mode == GradientMode::Overwrite {
            match dst {
                TypedViewMut::F32(v) => v.data.fill(0.0),
                TypedViewMut::Bf16(v) => v.data.fill(0),
                TypedViewMut::F16(v) => v.data.fill(0),
                _ => return Err(invalid("dBias requires F32, Bf16, or F16")),
            }
        }
    }

    let mut s_tile = [0.0f32; BR * BC];
    let mut dp_tile = [0.0f32; BR * BC];
    let mut ds_tile = [0.0f32; BR * BC];
    let mut row_max = [f32::NEG_INFINITY; BR];
    let mut m_prev = [f32::NEG_INFINITY; BR];
    let mut l_acc = [0.0f32; BR];
    let mut d_num = [0.0f32; BR];
    let mut d_row = [0.0f32; BR];
    let mut row_klo = [0usize; BR];
    let mut row_khi = [0usize; BR];

    let mut q_stack = [0.0f32; BR * 128];
    let mut k_stack = [0.0f32; BC * 128];
    let mut v_stack = [0.0f32; BC * 128];
    let mut dy_stack = [0.0f32; BR * 128];
    let mut dq_stack = [0.0f32; BR * 128];
    let mut dk_stack = [0.0f32; BC * 128];
    let mut dv_stack = [0.0f32; BC * 128];
    let mut q_heap = Vec::new();
    let mut k_heap = Vec::new();
    let mut v_heap = Vec::new();
    let mut dy_heap = Vec::new();
    let mut dq_heap = Vec::new();
    let mut dk_heap = Vec::new();
    let mut dv_heap = Vec::new();
    let (q_buf, k_buf, v_buf, dy_buf, dq_buf, dk_buf, dv_buf) = if d <= 128 {
        (
            &mut q_stack[..BR * d],
            &mut k_stack[..BC * d],
            &mut v_stack[..BC * d],
            &mut dy_stack[..BR * d],
            &mut dq_stack[..BR * d],
            &mut dk_stack[..BC * d],
            &mut dv_stack[..BC * d],
        )
    } else {
        q_heap.resize(BR * d, 0.0);
        k_heap.resize(BC * d, 0.0);
        v_heap.resize(BC * d, 0.0);
        dy_heap.resize(BR * d, 0.0);
        dq_heap.resize(BR * d, 0.0);
        dk_heap.resize(BC * d, 0.0);
        dv_heap.resize(BC * d, 0.0);
        (
            q_heap.as_mut_slice(),
            k_heap.as_mut_slice(),
            v_heap.as_mut_slice(),
            dy_heap.as_mut_slice(),
            dq_heap.as_mut_slice(),
            dk_heap.as_mut_slice(),
            dv_heap.as_mut_slice(),
        )
    };

    let f32_direct_q = dtype == DType::F32 && qv.inner_contiguous(d) && qv.strides[2] >= d as isize;
    let f32_direct_k = dtype == DType::F32 && kv.inner_contiguous(d) && kv.strides[2] >= d as isize;
    let f32_direct_v = dtype == DType::F32 && vv.inner_contiguous(d) && vv.strides[2] >= d as isize;
    let f32_direct_dy =
        dtype == DType::F32 && dyv.inner_contiguous(d) && dyv.strides[2] >= d as isize;

    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    let use_kvt_cache = sk >= BC && sk * d <= 262_144 && crate::simd_math::avx2_available();
    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    let mut kt_head = if use_kvt_cache {
        vec![0.0f32; sk * d]
    } else {
        Vec::new()
    };
    #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
    let mut vt_head = if use_kvt_cache && need_ds {
        vec![0.0f32; sk * d]
    } else {
        Vec::new()
    };

    for b in 0..spec.batch() {
        for h_kv in 0..spec.num_kv_heads() {
            #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
            if use_kvt_cache {
                pretranspose_kv_head(key, kv, f32_direct_k, b, h_kv, sk, d, k_buf, &mut kt_head);
                if need_ds {
                    let v_view = value.unwrap();
                    pretranspose_kv_head(
                        v_view,
                        vv,
                        f32_direct_v,
                        b,
                        h_kv,
                        sk,
                        d,
                        v_buf,
                        &mut vt_head,
                    );
                }
            }
            for gq in 0..gqa {
                let h = h_kv * gqa + gq;
                let mut i0 = 0;
                while i0 < sq {
                    let br = (sq - i0).min(BR);
                    let mut blk_kmin = sk;
                    let mut blk_kmax = 0usize;
                    for r in 0..br {
                        let (lo, hi) = row_key_bounds(spec, &mask_data, i0 + r);
                        row_klo[r] = lo;
                        row_khi[r] = hi;
                        if lo < hi {
                            blk_kmin = blk_kmin.min(lo);
                            blk_kmax = blk_kmax.max(hi);
                        }
                        m_prev[r] = f32::NEG_INFINITY;
                        l_acc[r] = 0.0;
                        d_num[r] = 0.0;
                    }
                    if blk_kmin >= blk_kmax {
                        i0 += br;
                        continue;
                    }

                    let (q_slice, ldq): (&[f32], usize) = if f32_direct_q {
                        let TypedView::F32(qtv) = query else {
                            unreachable!()
                        };
                        let qb0 = qv.row_base(b, h, i0) as usize;
                        (
                            &qtv.data[qb0..],
                            if sq <= 1 { d } else { qv.strides[2] as usize },
                        )
                    } else {
                        pack_tile_to_f32(query, qv, b, h, i0, br, d, &mut q_buf[..br * d]);
                        (&q_buf[..br * d], d)
                    };

                    let (dy_slice, lddy): (&[f32], usize) = if f32_direct_dy {
                        let TypedView::F32(dytv) = upstream else {
                            unreachable!()
                        };
                        let dyb0 = dyv.row_base(b, h, i0) as usize;
                        (
                            &dytv.data[dyb0..],
                            if sq <= 1 { d } else { dyv.strides[2] as usize },
                        )
                    } else {
                        pack_tile_to_f32(upstream, dyv, b, h, i0, br, d, &mut dy_buf[..br * d]);
                        (&dy_buf[..br * d], d)
                    };

                    let single_tile = blk_kmax - blk_kmin <= BC;
                    if single_tile {
                        // Single active KV tile: compute P, dP, dS, dQ, dK, dV, dBias in ONE pass!
                        let j0 = blk_kmin;
                        let bc = blk_kmax - j0;
                        let skip_bool = if let MaskData::Bool {
                            data,
                            mask_batch,
                            mask_heads,
                        } = mask_data
                        {
                            let bm = if mask_batch == 1 { 0 } else { b };
                            let hm = if mask_heads == 1 { 0 } else { h };
                            !bool_tile_has_any(data, bm, hm, mask_heads, sq, sk, i0, br, j0, bc)
                        } else {
                            false
                        };
                        if !skip_bool {
                            let (k_slice, ldk): (&[f32], usize) = if f32_direct_k {
                                let TypedView::F32(ktv) = key else {
                                    unreachable!()
                                };
                                let kb0 = kv.row_base(b, h_kv, j0) as usize;
                                (
                                    &ktv.data[kb0..],
                                    if sk <= 1 { d } else { kv.strides[2] as usize },
                                )
                            } else {
                                pack_tile_to_f32(key, kv, b, h_kv, j0, bc, d, &mut k_buf[..bc * d]);
                                (&k_buf[..bc * d], d)
                            };
                            tile_gemm_nt(
                                br,
                                bc,
                                d,
                                q_slice,
                                ldq,
                                k_slice,
                                ldk,
                                &mut s_tile[..br * bc],
                                bc,
                                false,
                            );
                            apply_scale_and_mask_tile(
                                &mut s_tile[..br * bc],
                                &row_klo[..br],
                                &row_khi[..br],
                                &mask_data,
                                b,
                                h,
                                sq,
                                sk,
                                i0,
                                br,
                                j0,
                                bc,
                                scale,
                                &mut row_max[..br],
                            );
                            if need_ds {
                                let v_view = value.unwrap();
                                let (v_slice, ldv): (&[f32], usize) = if f32_direct_v {
                                    let TypedView::F32(vtv) = v_view else {
                                        unreachable!()
                                    };
                                    let vb0 = vv.row_base(b, h_kv, j0) as usize;
                                    (
                                        &vtv.data[vb0..],
                                        if sk <= 1 { d } else { vv.strides[2] as usize },
                                    )
                                } else {
                                    pack_tile_to_f32(
                                        v_view,
                                        vv,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &mut v_buf[..bc * d],
                                    );
                                    (&v_buf[..bc * d], d)
                                };
                                tile_gemm_nt(
                                    br,
                                    bc,
                                    d,
                                    dy_slice,
                                    lddy,
                                    v_slice,
                                    ldv,
                                    &mut dp_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            }
                            for r in 0..br {
                                let m = row_max[r];
                                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                                let ds_row = &mut ds_tile[r * bc..(r + 1) * bc];
                                if !m.is_finite() {
                                    s_row.fill(0.0);
                                    ds_row.fill(0.0);
                                    continue;
                                }
                                let sum = exp_row_shifted(s_row, m);
                                let inv_l = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                                if need_ds {
                                    let dp_row = &dp_tile[r * bc..(r + 1) * bc];
                                    let mut dot = 0.0f32;
                                    for c in 0..bc {
                                        let p = s_row[c] * inv_l;
                                        s_row[c] = p;
                                        dot += p * dp_row[c];
                                    }
                                    for c in 0..bc {
                                        let p = s_row[c];
                                        ds_row[c] =
                                            if p == 0.0 { 0.0 } else { p * (dp_row[c] - dot) };
                                    }
                                } else {
                                    scale_row(s_row, inv_l);
                                }
                            }
                            accumulate_bwd_tile(
                                b,
                                h,
                                h_kv,
                                sq,
                                sk,
                                i0,
                                br,
                                j0,
                                bc,
                                d,
                                scale,
                                q_slice,
                                ldq,
                                k_slice,
                                ldk,
                                dy_slice,
                                lddy,
                                &s_tile[..br * bc],
                                &mut ds_tile[..br * bc],
                                &mut dq_buf[..br * d],
                                &mut dk_buf[..bc * d],
                                &mut dv_buf[..bc * d],
                                &mut dq_out,
                                &mut dk_out,
                                &mut dv_out,
                                &mut dbias_out,
                            );
                        }
                        i0 += br;
                        continue;
                    }

                    let use_saved_lse = saved_lse.is_some() && (!need_ds || saved_o_f32.is_some());
                    let bh = b * spec.num_heads() + h;

                    if use_saved_lse {
                        let lse_all = saved_lse.unwrap();
                        for r in 0..br {
                            m_prev[r] = lse_all[bh * sq + i0 + r];
                            l_acc[r] = if m_prev[r].is_finite() { 1.0 } else { 0.0 };
                        }
                        if need_ds {
                            let o_all = saved_o_f32.unwrap();
                            for r in 0..br {
                                let o_row =
                                    &o_all[(bh * sq + i0 + r) * d..(bh * sq + i0 + r + 1) * d];
                                let dy_row = &dy_slice[r * lddy..r * lddy + d];
                                d_row[r] = dot_f32(o_row, dy_row);
                            }
                        }
                    } else {
                        // Pass 1: accumulate per-row `m_prev`, `l_acc`, and `d_num` across active KV tiles.
                        let mut j0 = blk_kmin;
                        while j0 < blk_kmax {
                            let bc = (blk_kmax - j0).min(BC);
                            if let MaskData::Bool {
                                data,
                                mask_batch,
                                mask_heads,
                            } = mask_data
                            {
                                let bm = if mask_batch == 1 { 0 } else { b };
                                let hm = if mask_heads == 1 { 0 } else { h };
                                if !bool_tile_has_any(
                                    data, bm, hm, mask_heads, sq, sk, i0, br, j0, bc,
                                ) {
                                    j0 += bc;
                                    continue;
                                }
                            }
                            let (k_slice, ldk): (&[f32], usize) = if f32_direct_k {
                                let TypedView::F32(ktv) = key else {
                                    unreachable!()
                                };
                                let kb0 = kv.row_base(b, h_kv, j0) as usize;
                                (
                                    &ktv.data[kb0..],
                                    if sk <= 1 { d } else { kv.strides[2] as usize },
                                )
                            } else {
                                pack_tile_to_f32(key, kv, b, h_kv, j0, bc, d, &mut k_buf[..bc * d]);
                                (&k_buf[..bc * d], d)
                            };
                            tile_gemm_nt(
                                br,
                                bc,
                                d,
                                q_slice,
                                ldq,
                                k_slice,
                                ldk,
                                &mut s_tile[..br * bc],
                                bc,
                                false,
                            );
                            apply_scale_and_mask_tile(
                                &mut s_tile[..br * bc],
                                &row_klo[..br],
                                &row_khi[..br],
                                &mask_data,
                                b,
                                h,
                                sq,
                                sk,
                                i0,
                                br,
                                j0,
                                bc,
                                scale,
                                &mut row_max[..br],
                            );
                            if need_ds {
                                let v_view = value.unwrap();
                                let (v_slice, ldv): (&[f32], usize) = if f32_direct_v {
                                    let TypedView::F32(vtv) = v_view else {
                                        unreachable!()
                                    };
                                    let vb0 = vv.row_base(b, h_kv, j0) as usize;
                                    (
                                        &vtv.data[vb0..],
                                        if sk <= 1 { d } else { vv.strides[2] as usize },
                                    )
                                } else {
                                    pack_tile_to_f32(
                                        v_view,
                                        vv,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &mut v_buf[..bc * d],
                                    );
                                    (&v_buf[..bc * d], d)
                                };
                                tile_gemm_nt(
                                    br,
                                    bc,
                                    d,
                                    dy_slice,
                                    lddy,
                                    v_slice,
                                    ldv,
                                    &mut dp_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            }
                            for r in 0..br {
                                let mt = row_max[r];
                                if mt == f32::NEG_INFINITY {
                                    continue;
                                }
                                let mp = m_prev[r];
                                let m_new = if mp.is_nan() || mt.is_nan() {
                                    f32::NAN
                                } else {
                                    mp.max(mt)
                                };
                                if l_acc[r] > 0.0 {
                                    let alpha = if mp == f32::NEG_INFINITY {
                                        0.0
                                    } else {
                                        (mp - m_new).exp()
                                    };
                                    l_acc[r] *= alpha;
                                    d_num[r] *= alpha;
                                }
                                m_prev[r] = m_new;
                                let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                                let sum = exp_row_shifted(s_row, m_new);
                                l_acc[r] += sum;
                                if need_ds {
                                    let dp_row = &dp_tile[r * bc..(r + 1) * bc];
                                    d_num[r] += dot_f32(s_row, dp_row);
                                }
                            }
                            j0 += bc;
                        }

                        for r in 0..br {
                            d_row[r] = if l_acc[r] > 0.0 && m_prev[r].is_finite() {
                                d_num[r] / l_acc[r]
                            } else {
                                0.0
                            };
                        }
                    }

                    // Pass 2: accumulate dQ, dK, dV, dBias across active KV tiles.
                    if dq_out.is_some() {
                        dq_buf[..br * d].fill(0.0);
                    }
                    let mut j0 = blk_kmin;
                    while j0 < blk_kmax {
                        let bc = (blk_kmax - j0).min(BC);
                        if let MaskData::Bool {
                            data,
                            mask_batch,
                            mask_heads,
                        } = mask_data
                        {
                            let bm = if mask_batch == 1 { 0 } else { b };
                            let hm = if mask_heads == 1 { 0 } else { h };
                            if !bool_tile_has_any(data, bm, hm, mask_heads, sq, sk, i0, br, j0, bc)
                            {
                                j0 += bc;
                                continue;
                            }
                        }
                        let (k_slice, ldk): (&[f32], usize) = if f32_direct_k {
                            let TypedView::F32(ktv) = key else {
                                unreachable!()
                            };
                            let kb0 = kv.row_base(b, h_kv, j0) as usize;
                            (
                                &ktv.data[kb0..],
                                if sk <= 1 { d } else { kv.strides[2] as usize },
                            )
                        } else {
                            pack_tile_to_f32(key, kv, b, h_kv, j0, bc, d, &mut k_buf[..bc * d]);
                            (&k_buf[..bc * d], d)
                        };
                        #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
                        let used_kvt =
                            use_kvt_cache && j0.is_multiple_of(BC) && bc == (sk - j0).min(BC);
                        #[cfg(not(all(not(feature = "mkl"), target_arch = "x86_64", not(miri))))]
                        let used_kvt = false;
                        if used_kvt {
                            #[cfg(all(not(feature = "mkl"), target_arch = "x86_64", not(miri)))]
                            tile_gemm_nn(
                                br,
                                bc,
                                d,
                                q_slice,
                                ldq,
                                &kt_head[j0 * d..(j0 + bc) * d],
                                bc,
                                &mut s_tile[..br * bc],
                                bc,
                                false,
                            );
                        } else {
                            tile_gemm_nt(
                                br,
                                bc,
                                d,
                                q_slice,
                                ldq,
                                k_slice,
                                ldk,
                                &mut s_tile[..br * bc],
                                bc,
                                false,
                            );
                        }
                        apply_scale_and_mask_tile(
                            &mut s_tile[..br * bc],
                            &row_klo[..br],
                            &row_khi[..br],
                            &mask_data,
                            b,
                            h,
                            sq,
                            sk,
                            i0,
                            br,
                            j0,
                            bc,
                            scale,
                            &mut row_max[..br],
                        );
                        if need_ds {
                            if used_kvt {
                                #[cfg(all(
                                    not(feature = "mkl"),
                                    target_arch = "x86_64",
                                    not(miri)
                                ))]
                                tile_gemm_nn(
                                    br,
                                    bc,
                                    d,
                                    dy_slice,
                                    lddy,
                                    &vt_head[j0 * d..(j0 + bc) * d],
                                    bc,
                                    &mut dp_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            } else {
                                let v_view = value.unwrap();
                                let (v_slice, ldv): (&[f32], usize) = if f32_direct_v {
                                    let TypedView::F32(vtv) = v_view else {
                                        unreachable!()
                                    };
                                    let vb0 = vv.row_base(b, h_kv, j0) as usize;
                                    (
                                        &vtv.data[vb0..],
                                        if sk <= 1 { d } else { vv.strides[2] as usize },
                                    )
                                } else {
                                    pack_tile_to_f32(
                                        v_view,
                                        vv,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &mut v_buf[..bc * d],
                                    );
                                    (&v_buf[..bc * d], d)
                                };
                                tile_gemm_nt(
                                    br,
                                    bc,
                                    d,
                                    dy_slice,
                                    lddy,
                                    v_slice,
                                    ldv,
                                    &mut dp_tile[..br * bc],
                                    bc,
                                    false,
                                );
                            }
                        }
                        for r in 0..br {
                            let s_row = &mut s_tile[r * bc..(r + 1) * bc];
                            let ds_row = &mut ds_tile[r * bc..(r + 1) * bc];
                            if l_acc[r] == 0.0
                                || !m_prev[r].is_finite()
                                || row_max[r] == f32::NEG_INFINITY
                            {
                                s_row.fill(0.0);
                                ds_row.fill(0.0);
                                continue;
                            }
                            let _ = exp_row_shifted(s_row, m_prev[r]);
                            if use_saved_lse {
                                if need_ds {
                                    compute_ds_row(
                                        s_row,
                                        &dp_tile[r * bc..(r + 1) * bc],
                                        d_row[r],
                                        ds_row,
                                    );
                                }
                            } else {
                                let inv_l = 1.0 / l_acc[r];
                                if need_ds {
                                    compute_ds_row_scaled(
                                        s_row,
                                        &dp_tile[r * bc..(r + 1) * bc],
                                        inv_l,
                                        d_row[r],
                                        ds_row,
                                    );
                                } else {
                                    scale_row(s_row, inv_l);
                                }
                            }
                        }

                        // Accumulate dQ in `dq_buf` across all tiles, then store once per Q-block.
                        if let Some((ref mut dst, mask_batch, mask_heads, _)) = dbias_out {
                            let bm = if mask_batch == 1 { 0 } else { b };
                            let hm = if mask_heads == 1 { 0 } else { h };
                            let head_base = (bm * mask_heads + hm) * sq * sk;
                            accumulate_dbias_tile(
                                dst,
                                head_base,
                                sk,
                                i0,
                                br,
                                j0,
                                bc,
                                &ds_tile[..br * bc],
                            );
                        }
                        if let Some((dst, view, _)) = dv_out.as_mut() {
                            if let TypedViewMut::F32(dtv) = dst {
                                if view.inner_contiguous(d) && view.strides[2] >= d as isize {
                                    let base = view.row_base(b, h_kv, j0) as usize;
                                    let lddv = if sk <= 1 { d } else { view.strides[2] as usize };
                                    tile_gemm_tn(
                                        bc,
                                        d,
                                        br,
                                        &s_tile[..br * bc],
                                        bc,
                                        dy_slice,
                                        lddy,
                                        &mut dtv.data[base..],
                                        lddv,
                                        true,
                                    );
                                } else {
                                    tile_gemm_tn(
                                        bc,
                                        d,
                                        br,
                                        &s_tile[..br * bc],
                                        bc,
                                        dy_slice,
                                        lddy,
                                        &mut dv_buf[..bc * d],
                                        d,
                                        false,
                                    );
                                    store_tile_from_f32(
                                        dst,
                                        *view,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &dv_buf[..bc * d],
                                        true,
                                    );
                                }
                            } else {
                                tile_gemm_tn(
                                    bc,
                                    d,
                                    br,
                                    &s_tile[..br * bc],
                                    bc,
                                    dy_slice,
                                    lddy,
                                    &mut dv_buf[..bc * d],
                                    d,
                                    false,
                                );
                                store_tile_from_f32(
                                    dst,
                                    *view,
                                    b,
                                    h_kv,
                                    j0,
                                    bc,
                                    d,
                                    &dv_buf[..bc * d],
                                    true,
                                );
                            }
                        }
                        if dq_out.is_some() || dk_out.is_some() {
                            scale_row(&mut ds_tile[..br * bc], scale);
                            if dq_out.is_some() {
                                tile_gemm_nn(
                                    br,
                                    d,
                                    bc,
                                    &ds_tile[..br * bc],
                                    bc,
                                    k_slice,
                                    ldk,
                                    &mut dq_buf[..br * d],
                                    d,
                                    true,
                                );
                            }
                            if let Some((dst, view, _)) = dk_out.as_mut() {
                                if let TypedViewMut::F32(dtv) = dst {
                                    if view.inner_contiguous(d) && view.strides[2] >= d as isize {
                                        let base = view.row_base(b, h_kv, j0) as usize;
                                        let lddk =
                                            if sk <= 1 { d } else { view.strides[2] as usize };
                                        tile_gemm_tn(
                                            bc,
                                            d,
                                            br,
                                            &ds_tile[..br * bc],
                                            bc,
                                            q_slice,
                                            ldq,
                                            &mut dtv.data[base..],
                                            lddk,
                                            true,
                                        );
                                    } else {
                                        tile_gemm_tn(
                                            bc,
                                            d,
                                            br,
                                            &ds_tile[..br * bc],
                                            bc,
                                            q_slice,
                                            ldq,
                                            &mut dk_buf[..bc * d],
                                            d,
                                            false,
                                        );
                                        store_tile_from_f32(
                                            dst,
                                            *view,
                                            b,
                                            h_kv,
                                            j0,
                                            bc,
                                            d,
                                            &dk_buf[..bc * d],
                                            true,
                                        );
                                    }
                                } else {
                                    tile_gemm_tn(
                                        bc,
                                        d,
                                        br,
                                        &ds_tile[..br * bc],
                                        bc,
                                        q_slice,
                                        ldq,
                                        &mut dk_buf[..bc * d],
                                        d,
                                        false,
                                    );
                                    store_tile_from_f32(
                                        dst,
                                        *view,
                                        b,
                                        h_kv,
                                        j0,
                                        bc,
                                        d,
                                        &dk_buf[..bc * d],
                                        true,
                                    );
                                }
                            }
                        }
                        j0 += bc;
                    }
                    if let Some((dst, view, _)) = dq_out.as_mut() {
                        store_tile_from_f32(dst, *view, b, h, i0, br, d, &dq_buf[..br * d], true);
                    }
                    i0 += br;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_bwd_tile(
    b: usize,
    h: usize,
    h_kv: usize,
    sq: usize,
    sk: usize,
    i0: usize,
    br: usize,
    j0: usize,
    bc: usize,
    d: usize,
    scale: f32,
    q_slice: &[f32],
    ldq: usize,
    k_slice: &[f32],
    ldk: usize,
    dy_slice: &[f32],
    lddy: usize,
    p_tile: &[f32],
    ds_tile: &mut [f32],
    dq_buf: &mut [f32],
    dk_buf: &mut [f32],
    dv_buf: &mut [f32],
    dq_out: &mut Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dk_out: &mut Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dv_out: &mut Option<(&mut TypedViewMut<'_>, SdpaView4, GradientMode)>,
    dbias_out: &mut Option<(&mut TypedViewMut<'_>, usize, usize, GradientMode)>,
) {
    if let Some((dst, mask_batch, mask_heads, _)) = dbias_out.as_mut() {
        let bm = if *mask_batch == 1 { 0 } else { b };
        let hm = if *mask_heads == 1 { 0 } else { h };
        let head_base = (bm * *mask_heads + hm) * sq * sk;
        accumulate_dbias_tile(dst, head_base, sk, i0, br, j0, bc, ds_tile);
    }
    if let Some((dst, view, _)) = dv_out.as_mut() {
        tile_gemm_tn(bc, d, br, p_tile, bc, dy_slice, lddy, dv_buf, d, false);
        store_tile_from_f32(dst, *view, b, h_kv, j0, bc, d, dv_buf, true);
    }
    if dq_out.is_some() || dk_out.is_some() {
        for v in ds_tile.iter_mut() {
            *v *= scale;
        }
        if let Some((dst, view, _)) = dq_out.as_mut() {
            tile_gemm_nn(br, d, bc, ds_tile, bc, k_slice, ldk, dq_buf, d, false);
            store_tile_from_f32(dst, *view, b, h, i0, br, d, dq_buf, true);
        }
        if let Some((dst, view, _)) = dk_out.as_mut() {
            tile_gemm_tn(bc, d, br, ds_tile, bc, q_slice, ldq, dk_buf, d, false);
            store_tile_from_f32(dst, *view, b, h_kv, j0, bc, d, dk_buf, true);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_ds_row_avx2(p_row: &[f32], dp_row: &[f32], dr: f32, ds_row: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = p_row.len();
    let pp = p_row.as_ptr();
    let dpp = dp_row.as_ptr();
    let dsp = ds_row.as_mut_ptr();
    let vdr = _mm256_set1_ps(dr);
    let vzero = _mm256_setzero_ps();
    let mut c = 0;
    // SAFETY: equal slice lengths `n`.
    unsafe {
        while c + 8 <= n {
            let vp = _mm256_loadu_ps(pp.add(c));
            let nz = _mm256_cmp_ps(vp, vzero, _CMP_NEQ_OQ);
            let vds = _mm256_and_ps(
                _mm256_mul_ps(vp, _mm256_sub_ps(_mm256_loadu_ps(dpp.add(c)), vdr)),
                nz,
            );
            _mm256_storeu_ps(dsp.add(c), vds);
            c += 8;
        }
        while c < n {
            let p = *pp.add(c);
            *dsp.add(c) = if p == 0.0 {
                0.0
            } else {
                p * (*dpp.add(c) - dr)
            };
            c += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_ds_row_scaled_avx2(
    p_row: &mut [f32],
    dp_row: &[f32],
    inv_l: f32,
    dr: f32,
    ds_row: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = p_row.len();
    let pp = p_row.as_mut_ptr();
    let dpp = dp_row.as_ptr();
    let dsp = ds_row.as_mut_ptr();
    let vinv = _mm256_set1_ps(inv_l);
    let vdr = _mm256_set1_ps(dr);
    let vzero = _mm256_setzero_ps();
    let mut c = 0;
    // SAFETY: equal slice lengths `n`.
    unsafe {
        while c + 8 <= n {
            let vp = _mm256_mul_ps(_mm256_loadu_ps(pp.add(c)), vinv);
            _mm256_storeu_ps(pp.add(c), vp);
            let nz = _mm256_cmp_ps(vp, vzero, _CMP_NEQ_OQ);
            let vds = _mm256_and_ps(
                _mm256_mul_ps(vp, _mm256_sub_ps(_mm256_loadu_ps(dpp.add(c)), vdr)),
                nz,
            );
            _mm256_storeu_ps(dsp.add(c), vds);
            c += 8;
        }
        while c < n {
            let p = *pp.add(c) * inv_l;
            *pp.add(c) = p;
            *dsp.add(c) = if p == 0.0 {
                0.0
            } else {
                p * (*dpp.add(c) - dr)
            };
            c += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_row_f32_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut c = 0;
    // SAFETY: equal slice lengths `n`.
    unsafe {
        while c + 8 <= n {
            let v = _mm256_add_ps(_mm256_loadu_ps(dp.add(c)), _mm256_loadu_ps(sp.add(c)));
            _mm256_storeu_ps(dp.add(c), v);
            c += 8;
        }
        while c < n {
            *dp.add(c) += *sp.add(c);
            c += 1;
        }
    }
}

#[inline]
fn compute_ds_row(p_row: &[f32], dp_row: &[f32], dr: f32, ds_row: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if p_row.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; equal slice lengths.
        unsafe {
            compute_ds_row_avx2(p_row, dp_row, dr, ds_row);
        }
        return;
    }
    for c in 0..p_row.len() {
        let p = p_row[c];
        ds_row[c] = if p == 0.0 { 0.0 } else { p * (dp_row[c] - dr) };
    }
}

#[inline]
fn compute_ds_row_scaled(
    p_row: &mut [f32],
    dp_row: &[f32],
    inv_l: f32,
    dr: f32,
    ds_row: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if p_row.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: runtime AVX2+FMA checked; equal slice lengths.
        unsafe {
            compute_ds_row_scaled_avx2(p_row, dp_row, inv_l, dr, ds_row);
        }
        return;
    }
    for c in 0..p_row.len() {
        let p = p_row[c] * inv_l;
        p_row[c] = p;
        ds_row[c] = if p == 0.0 { 0.0 } else { p * (dp_row[c] - dr) };
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_dbias_tile(
    dst: &mut TypedViewMut<'_>,
    head_base: usize,
    sk: usize,
    i0: usize,
    br: usize,
    j0: usize,
    bc: usize,
    ds_tile: &[f32],
) {
    match dst {
        TypedViewMut::F32(v) => {
            let data = &mut *v.data;
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            let use_avx2 = bc >= 8 && crate::simd_math::avx2_available();
            for r in 0..br {
                let row =
                    &mut data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let src = &ds_tile[r * bc..(r + 1) * bc];
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_avx2 {
                    // SAFETY: runtime AVX2 checked; `row.len() == src.len() == bc`.
                    unsafe {
                        add_row_f32_avx2(row, src);
                    }
                    continue;
                }
                for c in 0..bc {
                    row[c] += src[c];
                }
            }
        }
        TypedViewMut::Bf16(v) => {
            let data = &mut *v.data;
            for r in 0..br {
                let row =
                    &mut data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let src = &ds_tile[r * bc..(r + 1) * bc];
                for c in 0..bc {
                    row[c] = f32_to_bf16(bf16_to_f32(row[c]) + src[c]);
                }
            }
        }
        TypedViewMut::F16(v) => {
            let data = &mut *v.data;
            for r in 0..br {
                let row =
                    &mut data[head_base + (i0 + r) * sk + j0..head_base + (i0 + r) * sk + j0 + bc];
                let src = &ds_tile[r * bc..(r + 1) * bc];
                for c in 0..bc {
                    row[c] = f32_to_f16(f16_to_f32(row[c]) + src[c]);
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Validates a 2D `[T_q, T_k]` or 4D `[B_m, H_m, T_q, T_k]` attention mask shape against `Q`/`K`.
pub(crate) fn infer_mask_batch_heads(
    mask_shape: &Shape,
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_k: usize,
) -> Result<(usize, usize)> {
    let dims = mask_shape.dims();
    match *dims {
        [tq, tk] if tq == seq_q && tk == seq_k => Ok((1, 1)),
        [bm, hm, tq, tk]
            if (bm == 1 || bm == batch)
                && (hm == 1 || hm == num_heads)
                && tq == seq_q
                && tk == seq_k =>
        {
            Ok((bm, hm))
        }
        _ => Err(invalid(
            "SDPA attn_mask must have shape [Tq, Tk] or broadcastable [1|B, 1|H, Tq, Tk]",
        )),
    }
}
