#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fast_audio::{
    Bf16Tensor, BinaryOp, BoolTensor, DType, F16Tensor, GradientMode, IndexTensor, Layout,
    ReduceOp, Result, RopeLayout, RopeScaling, RopeSpec, SdpaMask, SdpaOperand, SdpaSpec, Shape,
    Shared, StepControlBlock, Tensor, TypedTensor, U32Tensor, UnaryOp,
    autograd::{Binding, Builder},
    bf16_to_f32,
    cpu::{
        Cpu, MaskedSdpaBackward, MaskedSdpaPlan, RopeBackward, RopePlan, Tape, TypedRopeBackward,
        TypedRopePlan, TypedTape,
    },
    f16_to_f32, f32_to_bf16, f32_to_f16,
};

// ============================================================================
// Deterministic generators, dtype helpers, and assertion utilities
// ============================================================================

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn quantize_for_dtype(dtype: DType, vals: &[f32]) -> Vec<f32> {
    match dtype {
        DType::F32 => vals.to_vec(),
        DType::Bf16 => vals.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect(),
        DType::F16 => vals.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect(),
        _ => unreachable!("quantize_for_dtype only supports float dtypes"),
    }
}

fn make_typed(dtype: DType, dims: &[usize], vals: &[f32]) -> Result<TypedTensor> {
    let t = Tensor::from_vec(dims, vals.to_vec())?;
    match dtype {
        DType::F32 => Ok(TypedTensor::F32(t)),
        DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
        DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_f32(&t)?)),
        _ => unreachable!("make_typed only supports float dtypes"),
    }
}

fn to_f32_vec(t: &TypedTensor) -> Vec<f32> {
    t.to_f32().unwrap().data().to_vec()
}

fn extract_strided_f32(buf: &[f32], layout: &Layout) -> Vec<f32> {
    let dims = layout.shape().dims();
    let strides = layout.strides();
    let base = layout.offset() as isize;
    assert_eq!(dims.len(), 4);
    let mut out = Vec::with_capacity(layout.shape().len());
    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                for i3 in 0..dims[3] {
                    let idx = base
                        + i0 as isize * strides[0]
                        + i1 as isize * strides[1]
                        + i2 as isize * strides[2]
                        + i3 as isize * strides[3];
                    out.push(buf[idx as usize]);
                }
            }
        }
    }
    out
}

fn assert_all_finite(actual: &[f32], label: &str) {
    for (i, &v) in actual.iter().enumerate() {
        assert!(v.is_finite(), "{label}[{i}] is not finite: {v}");
    }
}

fn assert_close_f64(actual: &[f32], expected: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite(),
            "{label}[{i}]: non-finite actual={a} (expected={e})"
        );
        let diff = (a as f64 - e).abs();
        let limit = atol + rtol * e.abs();
        assert!(
            diff <= limit,
            "{label}[{i}]: actual={a} expected={e} diff={diff} > limit={limit} (atol={atol}, rtol={rtol})"
        );
    }
}

fn assert_exact_zero(actual: &[f32], label: &str) {
    for (i, &v) in actual.iter().enumerate() {
        assert_eq!(v, 0.0, "{label}[{i}]: expected exact 0.0, got {v}");
    }
}

fn dtype_rope_tols(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F32 => (2e-5, 2e-5),
        DType::F16 => (5e-3, 5e-3),
        DType::Bf16 => (2e-2, 2e-2),
        _ => unreachable!(),
    }
}

fn dtype_sdpa_tols(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F32 => (5e-5, 5e-5),
        DType::F16 => (1.5e-2, 1.5e-2),
        DType::Bf16 => (4.5e-2, 4e-2),
        _ => unreachable!(),
    }
}

// ============================================================================
// Independent FP64 analytical reference oracles (no production helper calls)
// ============================================================================

fn oracle_rope_freqs_and_mscale(
    rotary_dim: usize,
    base: f32,
    scaling: RopeScaling,
) -> (Vec<f64>, f64) {
    let half = rotary_dim / 2;
    let d_f = rotary_dim as f64;
    let base_f = base as f64;
    match scaling {
        RopeScaling::None => {
            let freqs = (0..half)
                .map(|j| base_f.powf(-(2.0 * j as f64) / d_f))
                .collect();
            (freqs, 1.0)
        }
        RopeScaling::Linear { factor } => {
            let f = factor as f64;
            let freqs = (0..half)
                .map(|j| base_f.powf(-(2.0 * j as f64) / d_f) / f)
                .collect();
            (freqs, 1.0)
        }
        RopeScaling::NtkAware { factor } => {
            let f = factor as f64;
            let exp = if rotary_dim > 2 {
                d_f / (d_f - 2.0)
            } else {
                1.0
            };
            let b_scaled = base_f * f.powf(exp);
            let freqs = (0..half)
                .map(|j| b_scaled.powf(-(2.0 * j as f64) / d_f))
                .collect();
            (freqs, 1.0)
        }
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
        } => {
            let f = factor as f64;
            let orig_max = original_max_position_embeddings as f64;
            let bf = beta_fast as f64;
            let bs = beta_slow as f64;
            let two_pi = 2.0 * std::f64::consts::PI;
            let freqs = (0..half)
                .map(|j| {
                    let theta = base_f.powf(-(2.0 * j as f64) / d_f);
                    let r = orig_max * theta / two_pi;
                    let gamma = ((r - bs) / (bf - bs)).clamp(0.0, 1.0);
                    (theta / f) * (1.0 - gamma) + theta * gamma
                })
                .collect();
            let mscale = match attention_factor {
                Some(m) => m as f64,
                None => {
                    if f <= 1.0 {
                        1.0
                    } else {
                        0.1 * f.ln() + 1.0
                    }
                }
            };
            (freqs, mscale)
        }
    }
}

/// Resolves active packed segments `[start, end)` directly from raw `i64` cu_seqlens
/// (negative values or values > `seq_len` act as padding sentinels).
fn oracle_packed_segments(
    cu: &[i64],
    seq_len: usize,
    ctrl: Option<&StepControlBlock>,
) -> (Vec<(usize, usize)>, usize) {
    assert!(cu.len() >= 2 && cu[0] == 0);
    let max_segs = cu.len() - 1;
    let seg_cap = ctrl
        .filter(|c| c.num_segments > 0)
        .map(|c| (c.num_segments as usize).min(max_segs))
        .unwrap_or(max_segs);
    let mut segs = Vec::new();
    let mut prev = 0usize;
    for s in 0..seg_cap {
        let raw_end = cu[s + 1];
        if raw_end < 0 || (raw_end as usize) > seq_len {
            break;
        }
        let end = raw_end as usize;
        assert!(end >= prev);
        segs.push((prev, end));
        prev = end;
    }
    let active_tokens = ctrl
        .filter(|c| c.active_tokens > 0)
        .map(|c| prev.min(c.active_tokens as usize))
        .unwrap_or(prev);
    let clamped = segs
        .into_iter()
        .filter_map(|(s0, s1)| {
            let e = s1.min(active_tokens);
            (s0 < e).then_some((s0, e))
        })
        .collect();
    (clamped, active_tokens)
}

fn oracle_segment_of(segs: &[(usize, usize)], t: usize) -> Option<(usize, usize)> {
    segs.iter().copied().find(|&(s0, s1)| t >= s0 && t < s1)
}

/// Independent FP64 analytical RoPE forward and VJP reference.
fn fp64_rope_oracle(
    dims: [usize; 4],
    seq_axis: usize,
    rotary_dim: usize,
    base: f32,
    static_pos_offset: usize,
    layout: RopeLayout,
    scaling: RopeScaling,
    cu_seqlens: Option<&[i64]>,
    dyn_pos_offset: i64,
    ctrl: Option<&StepControlBlock>,
    x: &[f32],
    dy: &[f32],
) -> (Vec<f64>, Vec<f64>) {
    let [d0, d1, d2, d3] = dims;
    let total = d0 * d1 * d2 * d3;
    assert_eq!(x.len(), total);
    assert_eq!(dy.len(), total);
    let seq_len = dims[seq_axis];
    let num_heads = dims[if seq_axis == 2 { 1 } else { 2 }];
    let half = rotary_dim / 2;
    let (freqs, mscale) = oracle_rope_freqs_and_mscale(rotary_dim, base, scaling);
    let segs = cu_seqlens.map(|cu| oracle_packed_segments(cu, seq_len, ctrl).0);
    let total_off =
        static_pos_offset as i64 + dyn_pos_offset + ctrl.map_or(0, |c| c.pos_offset as i64);

    let mut y = vec![0.0f64; total];
    let mut dx = vec![0.0f64; total];

    let idx4 = |b: usize, i1: usize, i2: usize, k: usize| ((b * d1 + i1) * d2 + i2) * d3 + k;

    for b in 0..d0 {
        for t in 0..seq_len {
            let local_t = match &segs {
                Some(s) => oracle_segment_of(s, t).map(|(s0, _)| t - s0),
                None => Some(t),
            };
            let Some(lt) = local_t else {
                // Padded tail emits exact 0.0 forward and exact 0.0 gradient.
                continue;
            };
            let pos = (lt as i64 + total_off) as f64;
            for h in 0..num_heads {
                let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                for j in 0..half {
                    let angle = pos * freqs[j];
                    let c = angle.cos() * mscale;
                    let s = angle.sin() * mscale;
                    let (k0, k1) = match layout {
                        RopeLayout::HalfSplit => (j, j + half),
                        RopeLayout::Interleaved => (2 * j, 2 * j + 1),
                    };
                    let p0 = idx4(b, i1, i2, k0);
                    let p1 = idx4(b, i1, i2, k1);
                    let x0 = x[p0] as f64;
                    let x1 = x[p1] as f64;
                    y[p0] = x0 * c - x1 * s;
                    y[p1] = x0 * s + x1 * c;

                    let g0 = dy[p0] as f64;
                    let g1 = dy[p1] as f64;
                    // Transpose of [[c, -s], [s, c]] is [[c, s], [-s, c]] (both carry mscale).
                    dx[p0] = g0 * c + g1 * s;
                    dx[p1] = -g0 * s + g1 * c;
                }
                for k in rotary_dim..d3 {
                    let p = idx4(b, i1, i2, k);
                    y[p] = x[p] as f64;
                    dx[p] = dy[p] as f64;
                }
            }
        }
    }
    (y, dx)
}

/// Independent FP64 analytical masked SDPA forward and backward reference.
///
/// `entry_bias(b, h, i, j)` returns `Some(bias)` if `(i, j)` is unmasked (where `bias = 0.0` for
/// structural/bool masks, or the additive bias value; non-finite `-inf` bias is treated as masked)
/// and `None` if masked out.
fn fp64_masked_sdpa_oracle(
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    scale: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dy: &[f32],
    bias_dims: Option<(usize, usize)>,
    entry_bias: impl Fn(usize, usize, usize, usize) -> Option<f64>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let gqa = num_heads / num_kv_heads;
    let sc = scale as f64;
    let mut out = vec![0.0f64; batch * num_heads * seq_q * head_dim];
    let mut dq = vec![0.0f64; batch * num_heads * seq_q * head_dim];
    let mut dk = vec![0.0f64; batch * num_kv_heads * seq_k * head_dim];
    let mut dv = vec![0.0f64; batch * num_kv_heads * seq_k * head_dim];
    let mut dbias = match bias_dims {
        Some((mb, mh)) => vec![0.0f64; mb * mh * seq_q * seq_k],
        None => Vec::new(),
    };

    for b in 0..batch {
        for h in 0..num_heads {
            let h_kv = h / gqa;
            for i in 0..seq_q {
                let q_off = ((b * num_heads + h) * seq_q + i) * head_dim;
                let mut logits = vec![f64::NEG_INFINITY; seq_k];
                let mut max_l = f64::NEG_INFINITY;
                for j in 0..seq_k {
                    if let Some(bias_val) = entry_bias(b, h, i, j) {
                        if bias_val.is_finite() {
                            let k_off = ((b * num_kv_heads + h_kv) * seq_k + j) * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim {
                                dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                            }
                            let l = dot * sc + bias_val;
                            logits[j] = l;
                            if l > max_l {
                                max_l = l;
                            }
                        }
                    }
                }
                if !max_l.is_finite() {
                    // All-masked row: exact 0.0 output, 0.0 dQ, 0.0 contributions to dK/dV/dBias.
                    continue;
                }
                let mut probs = vec![0.0f64; seq_k];
                let mut z = 0.0f64;
                for j in 0..seq_k {
                    if logits[j].is_finite() {
                        let e = (logits[j] - max_l).exp();
                        probs[j] = e;
                        z += e;
                    }
                }
                for p in &mut probs {
                    *p /= z;
                }
                for j in 0..seq_k {
                    let p = probs[j];
                    if p == 0.0 {
                        continue;
                    }
                    let v_off = ((b * num_kv_heads + h_kv) * seq_k + j) * head_dim;
                    for d in 0..head_dim {
                        out[q_off + d] += p * v[v_off + d] as f64;
                    }
                }
                let mut d_row = 0.0f64;
                for d in 0..head_dim {
                    d_row += out[q_off + d] * dy[q_off + d] as f64;
                }
                for j in 0..seq_k {
                    let p = probs[j];
                    if p == 0.0 {
                        continue;
                    }
                    let kv_off = ((b * num_kv_heads + h_kv) * seq_k + j) * head_dim;
                    let mut dp = 0.0f64;
                    for d in 0..head_dim {
                        dp += dy[q_off + d] as f64 * v[kv_off + d] as f64;
                        dv[kv_off + d] += p * dy[q_off + d] as f64;
                    }
                    let ds = p * (dp - d_row);
                    if let Some((mb, mh)) = bias_dims {
                        let bm = if mb == 1 { 0 } else { b };
                        let hm = if mh == 1 { 0 } else { h };
                        dbias[((bm * mh + hm) * seq_q + i) * seq_k + j] += ds;
                    }
                    let ds_sc = ds * sc;
                    for d in 0..head_dim {
                        dq[q_off + d] += ds_sc * k[kv_off + d] as f64;
                        dk[kv_off + d] += ds_sc * q[q_off + d] as f64;
                    }
                }
            }
        }
    }
    (out, dq, dk, dv, dbias)
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

// ============================================================================
// 1. StepControlBlock ABI, size/alignment (64B), and builder methods
// ============================================================================

#[test]
fn step_control_block_size_alignment_and_builders() {
    assert_eq!(std::mem::size_of::<StepControlBlock>(), 64);
    assert_eq!(std::mem::align_of::<StepControlBlock>(), 64);

    let def = StepControlBlock::default();
    let fresh = StepControlBlock::new();
    assert_eq!(def, fresh);
    assert_eq!(def.pos_offset, 0);
    assert_eq!(def.kv_len, 0);
    assert_eq!(def.active_batch, 0);
    assert_eq!(def.active_tokens, 0);
    assert_eq!(def.num_segments, 0);
    assert_eq!(def.pad_sentinel, -1);
    assert_eq!(def.step, 0);
    assert_eq!(def.reserved, [0u64; 4]);

    const BUILT: StepControlBlock = StepControlBlock::new()
        .with_pos_offset(42)
        .with_kv_len(512)
        .with_active_batch(3)
        .with_packed_segments(5, 192)
        .with_step(999_999_999_123);
    assert_eq!(BUILT.pos_offset, 42);
    assert_eq!(BUILT.kv_len, 512);
    assert_eq!(BUILT.active_batch, 3);
    assert_eq!(BUILT.num_segments, 5);
    assert_eq!(BUILT.active_tokens, 192);
    assert_eq!(BUILT.pad_sentinel, -1);
    assert_eq!(BUILT.step, 999_999_999_123);
    assert_eq!(BUILT.reserved, [0u64; 4]);

    // Stack alignment check at runtime.
    let aligned = BUILT;
    assert_eq!(((&aligned as *const StepControlBlock) as usize) % 64, 0);
}

// ============================================================================
// 2. RoPE: Layouts, Scaling (None/Linear/NtkAware/Yarn + mscale), seq_axis,
//    partial rotary_dim, F32/Bf16/F16, strided views, Overwrite/Accumulate,
//    packed cu_seqlens, dynamic pos_offset, StepControlBlock, and TypedTape
// ============================================================================

#[test]
fn rope_layouts_scalings_axes_partial_dim_and_finite_diff() -> Result<()> {
    let scalings = [
        ("none", RopeScaling::None),
        ("linear", RopeScaling::Linear { factor: 2.5 }),
        ("ntk", RopeScaling::NtkAware { factor: 4.0 }),
        (
            "yarn_default_mscale",
            RopeScaling::Yarn {
                factor: 8.0,
                original_max_position_embeddings: 2048,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
            },
        ),
        (
            "yarn_explicit_mscale",
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 512,
                beta_fast: 16.0,
                beta_slow: 2.0,
                attention_factor: Some(1.37),
            },
        ),
    ];

    // Shapes exercising:
    // - seq_axis = 2 ([B, H, T, D]) & seq_axis = 1 ([B, T, H, D])
    // - small scalar rotary_dim (half = 3 < 8) with partial dim
    // - large AVX2+FMA+F16C rotary_dim with scalar remainder (half = 18 -> 16 SIMD + 2 scalar) and untouched tail
    // - full rotary_dim == head_dim (half = 16 exact AVX2)
    let geometries: &[([usize; 4], usize, Option<usize>, usize)] = &[
        ([2, 3, 7, 10], 2, Some(6), 5),   // [B,H,T,D], partial scalar
        ([2, 9, 3, 44], 1, Some(36), 11), // [B,T,H,D], partial AVX2 + remainder + tail
        ([1, 2, 6, 32], 2, None, 0),      // [B,H,T,D], full AVX2 exact
    ];

    let mut seed = 100u64;
    for &(dims, seq_axis, rotary_dim, pos_offset) in geometries {
        let shape = Shape::new(dims)?;
        let layout4 = Layout::contiguous(dims)?;
        let rdim = rotary_dim.unwrap_or(dims[3]);
        for rope_layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            for &(scale_name, scaling) in &scalings {
                seed += 1;
                let spec = RopeSpec::new(&shape, seq_axis, rotary_dim, 10_000.0, pos_offset)?
                    .with_layout(rope_layout)
                    .with_scaling(scaling)?;

                // Verify YaRN mscale is actively > 1.0 so forward AND backward VJP genuinely test it.
                if scale_name == "yarn_default_mscale" {
                    let exp_m = (0.1 * 8.0f64.ln() + 1.0) as f32;
                    assert!((spec.mscale() - exp_m).abs() < 1e-6);
                    assert!(spec.mscale() > 1.2);
                } else if scale_name == "yarn_explicit_mscale" {
                    assert!((spec.mscale() - 1.37).abs() < 1e-6);
                } else {
                    assert_eq!(spec.mscale(), 1.0);
                }

                let raw_x = det_f32(shape.len(), seed * 2, 0.8);
                let raw_dy = det_f32(shape.len(), seed * 2 + 1, 0.7);

                // Untyped F32 RopePlan / RopeBackward
                let fwd_f32 = RopePlan::new(&spec, &layout4, &layout4)?;
                let bwd_f32 = RopeBackward::new(&spec, &layout4, &layout4)?;
                assert!(!bwd_f32.input_required());
                let x_t = Tensor::from_vec(dims, raw_x.clone())?;
                let dy_t = Tensor::from_vec(dims, raw_dy.clone())?;
                let mut y_t = Tensor::from_vec(dims, vec![99.0; shape.len()])?;
                let mut dx_t = Tensor::from_vec(dims, vec![-77.0; shape.len()])?;
                fwd_f32.run(&x_t.view(&layout4)?, &mut y_t.view_mut(&layout4)?)?;
                bwd_f32.run(
                    &dy_t.view(&layout4)?,
                    &mut dx_t.view_mut(&layout4)?,
                    GradientMode::Overwrite,
                )?;

                let (y_ref, dx_ref) = fp64_rope_oracle(
                    dims,
                    seq_axis,
                    rdim,
                    10_000.0,
                    pos_offset,
                    rope_layout,
                    scaling,
                    None,
                    0,
                    None,
                    &raw_x,
                    &raw_dy,
                );
                let tag =
                    format!("rope({dims:?},ax={seq_axis},r={rdim},{rope_layout:?},{scale_name})");
                assert_close_f64(y_t.data(), &y_ref, 2e-5, 2e-5, &format!("{tag} F32 fwd"));
                assert_close_f64(dx_t.data(), &dx_ref, 2e-5, 2e-5, &format!("{tag} F32 bwd"));

                // Verify untouched tail dims are bit-for-bit preserved (and NEVER scaled by YaRN mscale!).
                if rdim < dims[3] {
                    let d3 = dims[3];
                    for row in 0..(shape.len() / d3) {
                        for k in rdim..d3 {
                            assert_eq!(
                                y_t.data()[row * d3 + k],
                                raw_x[row * d3 + k],
                                "{tag} forward tail dim {k} mutated"
                            );
                            assert_eq!(
                                dx_t.data()[row * d3 + k],
                                raw_dy[row * d3 + k],
                                "{tag} backward tail dim {k} mutated"
                            );
                        }
                    }
                }

                // Adjoint inner-product check: <RoPE(x), dy> == <x, RoPE^T(dy)> (directly validates mscale in VJP!).
                let lhs = dot_f64(y_t.data(), dy_t.data());
                let rhs = dot_f64(x_t.data(), dx_t.data());
                assert!(
                    (lhs - rhs).abs() <= 1e-4,
                    "{tag} adjoint mismatch: lhs={lhs} rhs={rhs}"
                );

                // Central finite-difference gradient check on smaller shape for EVERY layout x scaling.
                if dims == [2, 3, 7, 10] {
                    let eps = 1e-3f32;
                    let mut x_pert = raw_x.clone();
                    let mut y_plus = Tensor::zeros(dims)?;
                    let mut y_minus = Tensor::zeros(dims)?;
                    // Check rotary dims AND tail dims across multiple positions.
                    for idx in (0..raw_x.len()).step_by(7) {
                        let orig = x_pert[idx];
                        x_pert[idx] = orig + eps;
                        let tp = Tensor::from_vec(dims, x_pert.clone())?;
                        fwd_f32.run(&tp.view(&layout4)?, &mut y_plus.view_mut(&layout4)?)?;
                        let lp = dot_f64(y_plus.data(), &raw_dy);

                        x_pert[idx] = orig - eps;
                        let tm = Tensor::from_vec(dims, x_pert.clone())?;
                        fwd_f32.run(&tm.view(&layout4)?, &mut y_minus.view_mut(&layout4)?)?;
                        let lm = dot_f64(y_minus.data(), &raw_dy);
                        x_pert[idx] = orig;

                        let fd = (lp - lm) / (2.0 * eps as f64);
                        assert!(
                            (dx_t.data()[idx] as f64 - fd).abs() <= 2e-3,
                            "{tag} FD[{idx}]: analytical={} fd={fd}",
                            dx_t.data()[idx]
                        );
                    }
                }

                // TypedRopePlan / TypedRopeBackward across F32, Bf16, F16
                for dtype in [DType::F32, DType::Bf16, DType::F16] {
                    let (atol, rtol) = dtype_rope_tols(dtype);
                    let qx = quantize_for_dtype(dtype, &raw_x);
                    let qdy = quantize_for_dtype(dtype, &raw_dy);
                    let (ty_ref, tdx_ref) = fp64_rope_oracle(
                        dims,
                        seq_axis,
                        rdim,
                        10_000.0,
                        pos_offset,
                        rope_layout,
                        scaling,
                        None,
                        0,
                        None,
                        &qx,
                        &qdy,
                    );

                    let x_tt = make_typed(dtype, &dims, &raw_x)?;
                    let dy_tt = make_typed(dtype, &dims, &raw_dy)?;
                    let mut y_tt = TypedTensor::zeros(dtype, dims)?;
                    let mut dx_tt = TypedTensor::zeros(dtype, dims)?;

                    let tfwd = TypedRopePlan::new(&spec, dtype, &layout4, &layout4)?;
                    let tbwd =
                        TypedRopeBackward::new(&spec, dtype, &layout4, &layout4, false, false)?;
                    assert!(!tbwd.input_required());
                    assert_eq!(tbwd.input_dependencies(), [false, false, false, false]);

                    tfwd.run(
                        &x_tt.view(&layout4)?,
                        None,
                        None,
                        None,
                        &mut y_tt.view_mut(&layout4)?,
                    )?;
                    tbwd.run(
                        &dy_tt.view(&layout4)?,
                        None,
                        None,
                        None,
                        &mut dx_tt.view_mut(&layout4)?,
                        GradientMode::Overwrite,
                    )?;

                    assert_close_f64(
                        &to_f32_vec(&y_tt),
                        &ty_ref,
                        atol,
                        rtol,
                        &format!("{tag} {dtype:?} fwd"),
                    );
                    assert_close_f64(
                        &to_f32_vec(&dx_tt),
                        &tdx_ref,
                        atol,
                        rtol,
                        &format!("{tag} {dtype:?} bwd"),
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rope_strided_views_and_overwrite_vs_accumulate() -> Result<()> {
    // 1) Permuted view: storage [B=2, T=7, H=3, D=20] viewed as [B=2, H=3, T=7, D=20] (seq_axis=2)
    // 2) Inner-strided view: storage [B=2, H=3, T=7, D*2=40] sliced along axis 3 with step=2 (strides[3]==2)
    let dims = [2usize, 3, 7, 20];
    let shape = Shape::new(dims)?;
    let scaling = RopeScaling::Yarn {
        factor: 4.0,
        original_max_position_embeddings: 128,
        beta_fast: 16.0,
        beta_slow: 1.0,
        attention_factor: Some(1.25),
    };

    let view_cases: Vec<(&str, [usize; 4], Layout, Layout)> = vec![
        (
            "permuted",
            [2, 7, 3, 20],
            Layout::contiguous([2, 7, 3, 20])?.permute(&[0, 2, 1, 3])?,
            Layout::contiguous([2, 7, 3, 20])?.permute(&[0, 2, 1, 3])?,
        ),
        (
            "inner_strided_step2",
            [2, 3, 7, 40],
            Layout::contiguous([2, 3, 7, 40])?.slice(3, 1, 20, 2)?,
            Layout::contiguous([2, 3, 7, 40])?.slice(3, 0, 20, 2)?,
        ),
    ];

    for rope_layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
        let spec = RopeSpec::new(&shape, 2, Some(16), 10_000.0, 3)?
            .with_layout(rope_layout)
            .with_scaling(scaling)?;
        for (vname, backing_dims, in_l, out_l) in &view_cases {
            let backing_len: usize = backing_dims.iter().product();
            let raw_x_back = det_f32(backing_len, 301, 0.7);
            let raw_dy_back = det_f32(backing_len, 302, 0.6);
            let raw_init_back = det_f32(backing_len, 303, 0.5);

            for dtype in [DType::F32, DType::Bf16, DType::F16] {
                let (atol, rtol) = dtype_rope_tols(dtype);
                let x_tt = make_typed(dtype, backing_dims, &raw_x_back)?;
                let dy_tt = make_typed(dtype, backing_dims, &raw_dy_back)?;
                let mut y_tt = make_typed(dtype, backing_dims, &raw_init_back)?;
                let mut dx_tt = make_typed(dtype, backing_dims, &raw_init_back)?;

                let qx_logical = extract_strided_f32(&to_f32_vec(&x_tt), in_l);
                let qdy_logical = extract_strided_f32(&to_f32_vec(&dy_tt), in_l);
                let init_logical = extract_strided_f32(&to_f32_vec(&dx_tt), out_l);

                let (y_ref, dx_ref) = fp64_rope_oracle(
                    dims,
                    2,
                    16,
                    10_000.0,
                    3,
                    rope_layout,
                    scaling,
                    None,
                    0,
                    None,
                    &qx_logical,
                    &qdy_logical,
                );

                let fwd = TypedRopePlan::new(&spec, dtype, in_l, out_l)?;
                let bwd = TypedRopeBackward::new(&spec, dtype, in_l, out_l, false, false)?;

                // Forward overwrites view slots cleanly.
                fwd.run(
                    &x_tt.view(in_l)?,
                    None,
                    None,
                    None,
                    &mut y_tt.view_mut(out_l)?,
                )?;
                let y_got = extract_strided_f32(&to_f32_vec(&y_tt), out_l);
                assert_close_f64(
                    &y_got,
                    &y_ref,
                    atol,
                    rtol,
                    &format!("strided rope {vname} {rope_layout:?} {dtype:?} fwd"),
                );

                // Backward Overwrite clobbers prefilled values.
                bwd.run(
                    &dy_tt.view(in_l)?,
                    None,
                    None,
                    None,
                    &mut dx_tt.view_mut(out_l)?,
                    GradientMode::Overwrite,
                )?;
                let dx_ow = extract_strided_f32(&to_f32_vec(&dx_tt), out_l);
                assert_close_f64(
                    &dx_ow,
                    &dx_ref,
                    atol,
                    rtol,
                    &format!("strided rope {vname} {rope_layout:?} {dtype:?} bwd Overwrite"),
                );

                // Backward Accumulate adds onto prefilled values.
                let mut dx_acc_tt = make_typed(dtype, backing_dims, &raw_init_back)?;
                bwd.run(
                    &dy_tt.view(in_l)?,
                    None,
                    None,
                    None,
                    &mut dx_acc_tt.view_mut(out_l)?,
                    GradientMode::Accumulate,
                )?;
                let dx_acc = extract_strided_f32(&to_f32_vec(&dx_acc_tt), out_l);
                let exp_acc: Vec<f64> = init_logical
                    .iter()
                    .zip(&dx_ref)
                    .map(|(&p, &g)| p as f64 + g)
                    .collect();
                assert_close_f64(
                    &dx_acc,
                    &exp_acc,
                    atol * 2.0,
                    rtol * 2.0,
                    &format!("strided rope {vname} {rope_layout:?} {dtype:?} bwd Accumulate"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn rope_packed_cuseqlens_sentinels_and_dynamic_pos_offset_plan_reuse() -> Result<()> {
    // Test both seq_axis=1 ([B=1, T=16, H=3, D=40], rdim=36 -> AVX2+remainder+tail)
    // and seq_axis=2 ([B=1, H=2, T=16, D=12], rdim=8 -> scalar).
    let configs: &[([usize; 4], usize, usize)] = &[([1, 16, 3, 40], 1, 36), ([1, 2, 16, 12], 2, 8)];

    let scaling = RopeScaling::Yarn {
        factor: 4.0,
        original_max_position_embeddings: 256,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: None,
    };

    for &(dims, seq_axis, rdim) in configs {
        let shape = Shape::new(dims)?;
        let layout4 = Layout::contiguous(dims)?;
        let num_heads = dims[if seq_axis == 2 { 1 } else { 2 }];
        let head_dim = dims[3];
        let seq_len = dims[seq_axis];

        for rope_layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            let spec = RopeSpec::new(&shape, seq_axis, Some(rdim), 10_000.0, 2)?
                .with_layout(rope_layout)
                .with_scaling(scaling)?
                .with_packed_segments(4)?
                .with_dynamic_pos_offset();

            let raw_x = det_f32(shape.len(), 501, 0.7);
            let raw_dy = det_f32(shape.len(), 502, 0.7);

            for dtype in [DType::F32, DType::Bf16, DType::F16] {
                let (atol, rtol) = dtype_rope_tols(dtype);
                let x_tt = make_typed(dtype, &dims, &raw_x)?;
                let dy_tt = make_typed(dtype, &dims, &raw_dy)?;
                let qx = to_f32_vec(&x_tt);
                let qdy = to_f32_vec(&dy_tt);

                // Prepare ONCE and reuse across multiple cu_seqlens, pos_offset tensors, and StepControlBlocks!
                let fwd = TypedRopePlan::new(&spec, dtype, &layout4, &layout4)?;
                let bwd = TypedRopeBackward::new(&spec, dtype, &layout4, &layout4, true, true)?;
                assert_eq!(bwd.input_dependencies(), [false, true, true, false]);

                // Run 1: U32 cu_seqlens with u32::MAX sentinel padded tail (tokens 12..16), U32 pos_offset=[1](5)
                let cu_u32 =
                    TypedTensor::U32(U32Tensor::from_vec([5], vec![0u32, 4, 9, 12, u32::MAX])?);
                let cu_u32_i64 = [0i64, 4, 9, 12, -1];
                let off_u32 = TypedTensor::U32(U32Tensor::from_vec([1], vec![5u32])?);

                // Prefill output & gradient with garbage to verify sentinel tail becomes EXACT 0.0!
                let sentinel_fill = vec![6.5f32; shape.len()];
                let mut y = make_typed(dtype, &dims, &sentinel_fill)?;
                let mut dx = make_typed(dtype, &dims, &sentinel_fill)?;
                fwd.run(
                    &x_tt.view(&layout4)?,
                    Some(&cu_u32),
                    Some(&off_u32),
                    None,
                    &mut y.view_mut(&layout4)?,
                )?;
                bwd.run(
                    &dy_tt.view(&layout4)?,
                    Some(&cu_u32),
                    Some(&off_u32),
                    None,
                    &mut dx.view_mut(&layout4)?,
                    GradientMode::Overwrite,
                )?;

                let (y_ref1, dx_ref1) = fp64_rope_oracle(
                    dims,
                    seq_axis,
                    rdim,
                    10_000.0,
                    2,
                    rope_layout,
                    scaling,
                    Some(&cu_u32_i64),
                    5,
                    None,
                    &qx,
                    &qdy,
                );
                let y_v = to_f32_vec(&y);
                let dx_v = to_f32_vec(&dx);
                assert_close_f64(&y_v, &y_ref1, atol, rtol, "packed rope run1 fwd");
                assert_close_f64(&dx_v, &dx_ref1, atol, rtol, "packed rope run1 bwd");

                // Check padded tail tokens 12..16 are EXACT 0.0!
                for t in 12..seq_len {
                    for h in 0..num_heads {
                        let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                        let base = (i1 * dims[2] + i2) * head_dim;
                        assert_exact_zero(&y_v[base..base + head_dim], "packed rope run1 fwd pad");
                        assert_exact_zero(&dx_v[base..base + head_dim], "packed rope run1 bwd pad");
                    }
                }

                // Verify Accumulate mode preserves prefilled values on padded tail (adds 0.0).
                let mut dx_acc = make_typed(dtype, &dims, &sentinel_fill)?;
                let prev_fill = to_f32_vec(&dx_acc);
                bwd.run(
                    &dy_tt.view(&layout4)?,
                    Some(&cu_u32),
                    Some(&off_u32),
                    None,
                    &mut dx_acc.view_mut(&layout4)?,
                    GradientMode::Accumulate,
                )?;
                let dx_acc_v = to_f32_vec(&dx_acc);
                let exp_acc: Vec<f64> = prev_fill
                    .iter()
                    .zip(&dx_ref1)
                    .map(|(&p, &g)| p as f64 + g)
                    .collect();
                assert_close_f64(
                    &dx_acc_v,
                    &exp_acc,
                    atol * 2.0,
                    rtol * 2.0,
                    "packed rope run1 bwd Accumulate",
                );

                // Run 2 (SAME plan): I64 cu_seqlens with -1 sentinel, I64 scalar pos_offset=[] (19),
                // AND StepControlBlock adding pos_offset=13 AND clamping via with_packed_segments(2, 7)!
                let cu_i64_vals = vec![0i64, 3, 10, 14, -1];
                let cu_i64 = TypedTensor::I64(IndexTensor::from_vec([5], cu_i64_vals.clone())?);
                let off_i64_scalar = TypedTensor::I64(IndexTensor::from_vec([], vec![19i64])?);
                let ctrl = StepControlBlock::new()
                    .with_pos_offset(13)
                    .with_packed_segments(2, 7);

                let mut y2 = make_typed(dtype, &dims, &sentinel_fill)?;
                let mut dx2 = make_typed(dtype, &dims, &sentinel_fill)?;
                fwd.run(
                    &x_tt.view(&layout4)?,
                    Some(&cu_i64),
                    Some(&off_i64_scalar),
                    Some(&ctrl),
                    &mut y2.view_mut(&layout4)?,
                )?;
                bwd.run(
                    &dy_tt.view(&layout4)?,
                    Some(&cu_i64),
                    Some(&off_i64_scalar),
                    Some(&ctrl),
                    &mut dx2.view_mut(&layout4)?,
                    GradientMode::Overwrite,
                )?;

                let (y_ref2, dx_ref2) = fp64_rope_oracle(
                    dims,
                    seq_axis,
                    rdim,
                    10_000.0,
                    2,
                    rope_layout,
                    scaling,
                    Some(&cu_i64_vals),
                    19,
                    Some(&ctrl),
                    &qx,
                    &qdy,
                );
                let y2_v = to_f32_vec(&y2);
                let dx2_v = to_f32_vec(&dx2);
                assert_close_f64(&y2_v, &y_ref2, atol, rtol, "packed rope run2 ctrl fwd");
                assert_close_f64(&dx2_v, &dx_ref2, atol, rtol, "packed rope run2 ctrl bwd");
                // Tokens 7..16 clamped by StepControlBlock::with_packed_segments(2, 7) must be exact 0.0!
                for t in 7..seq_len {
                    for h in 0..num_heads {
                        let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                        let base = (i1 * dims[2] + i2) * head_dim;
                        assert_exact_zero(
                            &y2_v[base..base + head_dim],
                            "packed rope run2 ctrl pad",
                        );
                        assert_exact_zero(
                            &dx2_v[base..base + head_dim],
                            "packed rope run2 ctrl bwd pad",
                        );
                    }
                }

                // Run 3 (SAME plan): unpacked dynamic pos_offset via StepControlBlock ONLY,
                // changing offset across 3 calls (0 -> 27 -> 111) without recreating plan!
                for off_step in [0i32, 27, 111] {
                    let ctrl_off = StepControlBlock::new().with_pos_offset(off_step);
                    let mut y3 = TypedTensor::zeros(dtype, dims)?;
                    let mut dx3 = TypedTensor::zeros(dtype, dims)?;
                    fwd.run(
                        &x_tt.view(&layout4)?,
                        None,
                        None,
                        Some(&ctrl_off),
                        &mut y3.view_mut(&layout4)?,
                    )?;
                    bwd.run(
                        &dy_tt.view(&layout4)?,
                        None,
                        None,
                        Some(&ctrl_off),
                        &mut dx3.view_mut(&layout4)?,
                        GradientMode::Overwrite,
                    )?;
                    let (y_ref3, dx_ref3) = fp64_rope_oracle(
                        dims,
                        seq_axis,
                        rdim,
                        10_000.0,
                        2,
                        rope_layout,
                        scaling,
                        None,
                        0,
                        Some(&ctrl_off),
                        &qx,
                        &qdy,
                    );
                    assert_close_f64(
                        &to_f32_vec(&y3),
                        &y_ref3,
                        atol,
                        rtol,
                        &format!("rope dyn_ctrl off={off_step} fwd"),
                    );
                    assert_close_f64(
                        &to_f32_vec(&dx3),
                        &dx_ref3,
                        atol,
                        rtol,
                        &format!("rope dyn_ctrl off={off_step} bwd"),
                    );
                }
            }

            // Explicit per-segment position reset sanity check: identical token vectors at seg0[0]
            // and seg1[0] must produce identical rotated outputs under cu_seqlens!
            let row_vec = det_f32(head_dim, 999, 0.7);
            let mut same_x = vec![0.0f32; shape.len()];
            for t in [0usize, 5] {
                for h in 0..num_heads {
                    let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                    let base = (i1 * dims[2] + i2) * head_dim;
                    same_x[base..base + head_dim].copy_from_slice(&row_vec);
                }
            }
            let x_same = TypedTensor::F32(Tensor::from_vec(dims, same_x)?);
            let cu_reset = TypedTensor::I64(IndexTensor::from_vec([5], vec![0, 5, 11, -1, -1])?);
            let mut y_same = TypedTensor::zeros(DType::F32, dims)?;
            let fwd = TypedRopePlan::new(&spec, DType::F32, &layout4, &layout4)?;
            fwd.run(
                &x_same.view(&layout4)?,
                Some(&cu_reset),
                None,
                None,
                &mut y_same.view_mut(&layout4)?,
            )?;
            let y_slice = y_same.as_f32()?.data();
            let (i1_a, i2_a) = (0, 0);
            let (i1_b, i2_b) = if seq_axis == 2 { (0, 5) } else { (5, 0) };
            let base_a = (i1_a * dims[2] + i2_a) * head_dim;
            let base_b = (i1_b * dims[2] + i2_b) * head_dim;
            assert_eq!(
                &y_slice[base_a..base_a + head_dim],
                &y_slice[base_b..base_b + head_dim],
                "packed RoPE failed to reset position at segment boundary"
            );
        }
    }
    Ok(())
}

#[test]
fn rope_typed_tape_with_spec_packed_and_dynamic_offset() -> Result<()> {
    let dims = [1usize, 10, 2, 12]; // [B=1, T=10, H=2, D=12], seq_axis=1
    let shape = Shape::new(dims)?;
    let scaling = RopeScaling::Yarn {
        factor: 4.0,
        original_max_position_embeddings: 64,
        beta_fast: 16.0,
        beta_slow: 1.0,
        attention_factor: Some(1.3),
    };
    let spec = RopeSpec::new(&shape, 1, Some(8), 10_000.0, 1)?
        .with_layout(RopeLayout::Interleaved)
        .with_scaling(scaling)?
        .with_packed_segments(3)?
        .with_dynamic_pos_offset();

    let mut b = Builder::new()?;
    let x = b.leaf_typed(dims, DType::F32, true)?;
    let cu = b.u32_input([4])?;
    let pos_off = b.index_input([1])?;
    let tgt = b.leaf_typed(dims, DType::F32, false)?;
    let y = b.rope_with_spec(x, spec.clone(), Some(cu), Some(pos_off))?;
    let diff = b.binary(BinaryOp::Sub, y, tgt)?;
    let sq = b.unary(UnaryOp::Square, diff)?;
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
    let prog = b.finish(&[loss, y])?;

    let x_vals = det_f32(shape.len(), 601, 0.6);
    let tgt_vals = det_f32(shape.len(), 602, 0.5);
    let sx = Shared::new(TypedTensor::F32(Tensor::from_vec(dims, x_vals.clone())?))?;
    let scu = Shared::new(TypedTensor::U32(U32Tensor::from_vec(
        [4],
        vec![0u32, 3, 7, u32::MAX],
    )?))?;
    let soff = Shared::new(TypedTensor::I64(IndexTensor::from_vec([1], vec![4i64])?))?;
    let stgt = Shared::new(TypedTensor::F32(Tensor::from_vec(dims, tgt_vals.clone())?))?;

    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, sx.clone()),
            Binding::new(cu, scu.clone()),
            Binding::new(pos_off, soff.clone()),
            Binding::new(tgt, stgt.clone()),
        ],
    )?;

    // Step 1 with cu=[0,3,7,MAX] and pos_offset=[4]
    tape.forward()?;
    let y_out1 = tape.output(y)?.storage().as_f32()?.data().to_vec();
    let l1 = tape.output(loss)?.storage().as_f32()?.data()[0];

    let n = shape.len() as f32;
    let dy_vals: Vec<f32> = y_out1
        .iter()
        .zip(&tgt_vals)
        .map(|(&yv, &tv)| 2.0 * (yv - tv) / n)
        .collect();
    let (y_ref1, dx_ref1) = fp64_rope_oracle(
        dims,
        1,
        8,
        10_000.0,
        1,
        RopeLayout::Interleaved,
        scaling,
        Some(&[0, 3, 7, -1]),
        4,
        None,
        &x_vals,
        &dy_vals,
    );
    assert_close_f64(&y_out1, &y_ref1, 2e-5, 2e-5, "TypedTape rope_with_spec fwd");

    let one = TypedTensor::F32(Tensor::from_vec([], vec![1.0])?);
    let zero_y = TypedTensor::zeros(DType::F32, dims)?;
    let l_scalar = Layout::contiguous([])?;
    let l_y = Layout::contiguous(dims)?;
    tape.backward(
        &[
            fast_audio::autograd::Seed::new(loss, &one, &l_scalar),
            fast_audio::autograd::Seed::new(y, &zero_y, &l_y),
        ],
        GradientMode::Overwrite,
    )?;
    let gx = tape.gradient(x)?.unwrap().as_f32()?.data().to_vec();
    assert_close_f64(&gx, &dx_ref1, 2e-5, 2e-5, "TypedTape rope_with_spec bwd");
    // Padded tail tokens 7..10 must have exact 0.0 gradient!
    assert_exact_zero(&gx[7 * 2 * 12..], "TypedTape packed rope padded tail grad");

    // Central finite-difference verification of gx on TypedTape
    let eps = 1e-3f32;
    for idx in (0..x_vals.len()).step_by(9) {
        {
            let mut w = sx.write()?;
            w.as_f32_mut()?.data_mut()[idx] = x_vals[idx] + eps;
        }
        tape.forward()?;
        let lp = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
        {
            let mut w = sx.write()?;
            w.as_f32_mut()?.data_mut()[idx] = x_vals[idx] - eps;
        }
        tape.forward()?;
        let lm = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
        {
            let mut w = sx.write()?;
            w.as_f32_mut()?.data_mut()[idx] = x_vals[idx];
        }
        let fd = (lp - lm) / (2.0 * eps as f64);
        assert!(
            (gx[idx] as f64 - fd).abs() <= 2e-3,
            "TypedTape rope FD[{idx}]: got={} fd={fd}",
            gx[idx]
        );
    }

    // Mutate dynamic pos_offset and cu_seqlens in-place WITHOUT recreating TypedTape!
    {
        let mut w_off = soff.write()?;
        if let TypedTensor::I64(ref mut idx_t) = *w_off {
            idx_t.data_mut()[0] = 23;
        }
        let mut w_cu = scu.write()?;
        if let TypedTensor::U32(ref mut u_t) = *w_cu {
            u_t.data_mut().copy_from_slice(&[0, 4, 8, 10]);
        }
    }
    tape.forward()?;
    let y_out2 = tape.output(y)?.storage().as_f32()?.data().to_vec();
    let (y_ref2, _) = fp64_rope_oracle(
        dims,
        1,
        8,
        10_000.0,
        1,
        RopeLayout::Interleaved,
        scaling,
        Some(&[0, 4, 8, 10]),
        23,
        None,
        &x_vals,
        &dy_vals,
    );
    assert_close_f64(
        &y_out2,
        &y_ref2,
        2e-5,
        2e-5,
        "TypedTape rope_with_spec mutated offset+cu fwd",
    );

    // Run SGD steps and confirm loss decreases.
    let l_before = tape.output(loss)?.storage().as_f32()?.data()[0];
    assert!(l1.is_finite() && l_before.is_finite());
    for _ in 0..4 {
        tape.forward()?;
        tape.backward(
            &[
                fast_audio::autograd::Seed::new(loss, &one, &l_scalar),
                fast_audio::autograd::Seed::new(y, &zero_y, &l_y),
            ],
            GradientMode::Overwrite,
        )?;
        tape.sgd(&[x], 0.5)?;
    }
    tape.forward()?;
    let l_after = tape.output(loss)?.storage().as_f32()?.data()[0];
    assert!(
        l_after < l_before,
        "expected RoPE TypedTape loss decrease: {l_before} -> {l_after}"
    );
    Ok(())
}

// ============================================================================
// 3. Masked & Block-Sparse SDPA Tests
// ============================================================================

/// Helper running MaskedSdpaPlan + MaskedSdpaBackward (dQ, dK, dV, optional dBias) and checking
/// against the independent FP64 oracle + zero-NaN invariants.
fn check_masked_sdpa_case(
    label: &str,
    spec: SdpaSpec,
    dtype: DType,
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    dy_raw: &[f32],
    mask_or_cu: Option<&TypedTensor>,
    ctrl: Option<&StepControlBlock>,
    bias_dims: Option<(usize, usize)>,
    entry_bias: impl Fn(usize, usize, usize, usize) -> Option<f64>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let qs = spec.query_shape();
    let kvs = spec.kv_shape();
    let lq = Layout::contiguous(qs.dims())?;
    let lkv = Layout::contiguous(kvs.dims())?;

    let q_tt = make_typed(dtype, qs.dims(), q_raw)?;
    let k_tt = make_typed(dtype, kvs.dims(), k_raw)?;
    let v_tt = make_typed(dtype, kvs.dims(), v_raw)?;
    let dy_tt = make_typed(dtype, qs.dims(), dy_raw)?;

    let qq = to_f32_vec(&q_tt);
    let qk = to_f32_vec(&k_tt);
    let qv = to_f32_vec(&v_tt);
    let qdy = to_f32_vec(&dy_tt);

    let (ro, rdq, rdk, rdv, rdbias) = fp64_masked_sdpa_oracle(
        spec.batch(),
        spec.num_heads(),
        spec.num_kv_heads(),
        spec.seq_q(),
        spec.seq_k(),
        spec.head_dim(),
        spec.scale(),
        &qq,
        &qk,
        &qv,
        &qdy,
        bias_dims,
        entry_bias,
    );

    let fwd = MaskedSdpaPlan::new(spec, dtype, &lq, &lkv, &lkv, &lq)?;
    let bq = MaskedSdpaBackward::new(SdpaOperand::Query, spec, dtype, &lq, &lkv, &lkv, &lq, &lq)?;
    let bk = MaskedSdpaBackward::new(SdpaOperand::Key, spec, dtype, &lq, &lkv, &lkv, &lq, &lkv)?;
    let bv = MaskedSdpaBackward::new(SdpaOperand::Value, spec, dtype, &lq, &lkv, &lkv, &lq, &lkv)?;

    let need_m = spec.requires_mask_input();
    assert_eq!(bq.input_dependencies(), [true, true, true, need_m]);
    assert_eq!(bk.input_dependencies(), [true, true, true, need_m]);
    assert_eq!(bv.input_dependencies(), [true, true, false, need_m]);

    // Prefill outputs with non-zero garbage to verify Overwrite clobbers all entries (including masked rows!).
    let mut o_tt = make_typed(dtype, qs.dims(), &vec![7.25; qs.len()])?;
    let mut dq_tt = make_typed(dtype, qs.dims(), &vec![-5.5; qs.len()])?;
    let mut dk_tt = make_typed(dtype, kvs.dims(), &vec![4.5; kvs.len()])?;
    let mut dv_tt = make_typed(dtype, kvs.dims(), &vec![-3.5; kvs.len()])?;

    fwd.run(
        &q_tt.view(&lq)?,
        &k_tt.view(&lkv)?,
        &v_tt.view(&lkv)?,
        mask_or_cu,
        ctrl,
        &mut o_tt.view_mut(&lq)?,
    )?;
    bq.run(
        Some(&q_tt.view(&lq)?),
        Some(&k_tt.view(&lkv)?),
        Some(&v_tt.view(&lkv)?),
        mask_or_cu,
        ctrl,
        &dy_tt.view(&lq)?,
        &mut dq_tt.view_mut(&lq)?,
        GradientMode::Overwrite,
    )?;
    bk.run(
        Some(&q_tt.view(&lq)?),
        Some(&k_tt.view(&lkv)?),
        Some(&v_tt.view(&lkv)?),
        mask_or_cu,
        ctrl,
        &dy_tt.view(&lq)?,
        &mut dk_tt.view_mut(&lkv)?,
        GradientMode::Overwrite,
    )?;
    // Explicitly pass value = None for dV to verify zero V dependency!
    bv.run(
        Some(&q_tt.view(&lq)?),
        Some(&k_tt.view(&lkv)?),
        None,
        mask_or_cu,
        ctrl,
        &dy_tt.view(&lq)?,
        &mut dv_tt.view_mut(&lkv)?,
        GradientMode::Overwrite,
    )?;

    let o_v = to_f32_vec(&o_tt);
    let dq_v = to_f32_vec(&dq_tt);
    let dk_v = to_f32_vec(&dk_tt);
    let dv_v = to_f32_vec(&dv_tt);

    assert_all_finite(&o_v, &format!("{label} O"));
    assert_all_finite(&dq_v, &format!("{label} dQ"));
    assert_all_finite(&dk_v, &format!("{label} dK"));
    assert_all_finite(&dv_v, &format!("{label} dV"));

    let (atol, rtol) = dtype_sdpa_tols(dtype);
    assert_close_f64(&o_v, &ro, atol, rtol, &format!("{label} {dtype:?} O"));
    assert_close_f64(&dq_v, &rdq, atol, rtol, &format!("{label} {dtype:?} dQ"));
    assert_close_f64(
        &dk_v,
        &rdk,
        atol * 1.5,
        rtol * 1.5,
        &format!("{label} {dtype:?} dK"),
    );
    assert_close_f64(
        &dv_v,
        &rdv,
        atol * 1.5,
        rtol * 1.5,
        &format!("{label} {dtype:?} dV"),
    );

    let mut dbias_v = Vec::new();
    if let (Some(_), Some(mask_t)) = (bias_dims, mask_or_cu) {
        let bias_dtype = mask_t.dtype();
        let lb = Layout::contiguous(mask_t.shape().dims())?;
        let bb =
            MaskedSdpaBackward::new(SdpaOperand::Bias, spec, dtype, &lq, &lkv, &lkv, &lq, &lb)?;
        assert_eq!(bb.input_dependencies(), [true, true, true, true]);
        let mut db_tt = make_typed(
            bias_dtype,
            mask_t.shape().dims(),
            &vec![-2.5; mask_t.shape().len()],
        )?;
        bb.run(
            Some(&q_tt.view(&lq)?),
            Some(&k_tt.view(&lkv)?),
            Some(&v_tt.view(&lkv)?),
            mask_or_cu,
            ctrl,
            &dy_tt.view(&lq)?,
            &mut db_tt.view_mut(&lb)?,
            GradientMode::Overwrite,
        )?;
        dbias_v = to_f32_vec(&db_tt);
        assert_all_finite(&dbias_v, &format!("{label} dBias"));
        let (b_atol, b_rtol) = dtype_sdpa_tols(bias_dtype);
        let eff_atol = atol.max(b_atol) * 2.0;
        let eff_rtol = rtol.max(b_rtol) * 2.0;
        assert_close_f64(
            &dbias_v,
            &rdbias,
            eff_atol,
            eff_rtol,
            &format!("{label} {dtype:?}/{bias_dtype:?} dBias"),
        );
    }

    Ok((o_v, dq_v, dk_v, dv_v, dbias_v))
}

#[test]
fn masked_sdpa_sliding_window_mha_gqa_cross_attn_and_tape() -> Result<()> {
    // Cases: causal (right: Some(0)), symmetric (left: 4, right: Some(4)), unbounded right (right: None),
    // cross-attention (seq_q != seq_k, including late queries whose window falls past seq_k!),
    // and multi-tile (> BR=32, > BC=64) with D=64 AVX2/FMA tiles.
    let cases: &[(
        &str,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<usize>,
    )] = &[
        ("causal_mha", 2, 3, 3, 19, 19, 32, 5, Some(0)),
        ("sym_gqa", 1, 6, 2, 37, 37, 48, 4, Some(4)),
        ("unbounded_right_cross", 1, 4, 2, 15, 23, 24, 3, None),
        ("cross_all_masked_tail", 1, 2, 2, 14, 6, 16, 2, Some(2)),
        ("multitile_gqa_d64", 1, 4, 2, 70, 140, 64, 40, Some(35)),
    ];

    for (ci, &(name, b, h, hkv, tq, tk, d, left, right)) in cases.iter().enumerate() {
        let mask = SdpaMask::SlidingWindow { left, right };
        let spec = SdpaSpec::new_masked(b, h, hkv, tq, tk, d, None, mask)?;
        assert!(spec.is_block_sparse());
        assert!(!spec.requires_mask_input());

        let q_raw = det_f32(spec.query_shape().len(), 1000 + ci as u64 * 4, 0.5);
        let k_raw = det_f32(spec.kv_shape().len(), 1001 + ci as u64 * 4, 0.5);
        let v_raw = det_f32(spec.kv_shape().len(), 1002 + ci as u64 * 4, 0.5);
        let dy_raw = det_f32(spec.query_shape().len(), 1003 + ci as u64 * 4, 0.5);

        let dtypes: &[DType] = if tq > 64 {
            &[DType::F32, DType::Bf16]
        } else {
            &[DType::F32, DType::Bf16, DType::F16]
        };

        for &dtype in dtypes {
            let (o_v, dq_v, _, _, _) = check_masked_sdpa_case(
                &format!("window_{name}"),
                spec,
                dtype,
                &q_raw,
                &k_raw,
                &v_raw,
                &dy_raw,
                None,
                None,
                None,
                |_, _, i, j| {
                    let lo = i.saturating_sub(left);
                    let ok_hi = match right {
                        Some(r) => j <= i.saturating_add(r),
                        None => true,
                    };
                    (j >= lo && ok_hi).then_some(0.0)
                },
            )?;
            if name == "cross_all_masked_tail" {
                // Queries i >= 8 have lo = i - 2 >= 6 == tk -> empty window -> exact 0.0 O and dQ!
                for hi in 0..h {
                    for i in 8..tq {
                        let off = (hi * tq + i) * d;
                        assert_exact_zero(&o_v[off..off + d], "window empty tail O");
                        assert_exact_zero(&dq_v[off..off + d], "window empty tail dQ");
                    }
                }
            }
        }
    }

    // Central finite-difference check on SlidingWindow (GQA + symmetric + cross-attn)
    let fd_spec = SdpaSpec::new_masked(
        1,
        4,
        2,
        6,
        8,
        8,
        None,
        SdpaMask::SlidingWindow {
            left: 2,
            right: Some(1),
        },
    )?;
    let lq = Layout::contiguous(fd_spec.query_shape().dims())?;
    let lkv = Layout::contiguous(fd_spec.kv_shape().dims())?;
    let q0 = det_f32(fd_spec.query_shape().len(), 1201, 0.45);
    let k0 = det_f32(fd_spec.kv_shape().len(), 1202, 0.45);
    let v0 = det_f32(fd_spec.kv_shape().len(), 1203, 0.45);
    let dy0 = det_f32(fd_spec.query_shape().len(), 1204, 0.45);
    let (_, dq, dk, dv, _) = check_masked_sdpa_case(
        "window_fd",
        fd_spec,
        DType::F32,
        &q0,
        &k0,
        &v0,
        &dy0,
        None,
        None,
        None,
        |_, _, i, j| (j >= i.saturating_sub(2) && j <= i + 1).then_some(0.0),
    )?;
    let fwd = MaskedSdpaPlan::new(fd_spec, DType::F32, &lq, &lkv, &lkv, &lq)?;
    let eval_f = |qv: &[f32], kv: &[f32], vv: &[f32]| -> Result<f64> {
        let qt = TypedTensor::F32(Tensor::from_vec(lq.shape().dims(), qv.to_vec())?);
        let kt = TypedTensor::F32(Tensor::from_vec(lkv.shape().dims(), kv.to_vec())?);
        let vt = TypedTensor::F32(Tensor::from_vec(lkv.shape().dims(), vv.to_vec())?);
        let mut ot = TypedTensor::zeros(DType::F32, lq.shape().dims())?;
        fwd.run(
            &qt.view(&lq)?,
            &kt.view(&lkv)?,
            &vt.view(&lkv)?,
            None,
            None,
            &mut ot.view_mut(&lq)?,
        )?;
        Ok(dot_f64(ot.as_f32()?.data(), &dy0))
    };
    let eps = 1e-3f32;
    for idx in (0..q0.len()).step_by(11) {
        let (mut p, mut m) = (q0.clone(), q0.clone());
        p[idx] += eps;
        m[idx] -= eps;
        let fd = (eval_f(&p, &k0, &v0)? - eval_f(&m, &k0, &v0)?) / (2.0 * eps as f64);
        assert!((dq[idx] as f64 - fd).abs() < 2e-3, "window FD dQ[{idx}]");
    }
    for idx in (0..k0.len()).step_by(9) {
        let (mut p, mut m) = (k0.clone(), k0.clone());
        p[idx] += eps;
        m[idx] -= eps;
        let fd = (eval_f(&q0, &p, &v0)? - eval_f(&q0, &m, &v0)?) / (2.0 * eps as f64);
        assert!((dk[idx] as f64 - fd).abs() < 2e-3, "window FD dK[{idx}]");

        let (mut vp, mut vm) = (v0.clone(), v0.clone());
        vp[idx] += eps;
        vm[idx] -= eps;
        let fdv = (eval_f(&q0, &k0, &vp)? - eval_f(&q0, &k0, &vm)?) / (2.0 * eps as f64);
        assert!((dv[idx] as f64 - fdv).abs() < 2e-3, "window FD dV[{idx}]");
    }

    // Verify cpu::Tape (strict F32) and cpu::TypedTape (Bf16) support Builder::sdpa_window.
    {
        let mut b = Builder::new()?;
        let ql = b.leaf([1, 4, 12, 16], true)?;
        let kl = b.leaf([1, 2, 12, 16], true)?;
        let vl = b.leaf([1, 2, 12, 16], true)?;
        let out = b.sdpa_window(ql, kl, vl, None, 3, Some(1))?;
        let sq = b.unary(UnaryOp::Square, out)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = b.finish(&[loss])?;

        let sq_s = Shared::new(Tensor::from_vec(
            [1, 4, 12, 16],
            det_f32(4 * 12 * 16, 1210, 0.5),
        )?)?;
        let sk_s = Shared::new(Tensor::from_vec(
            [1, 2, 12, 16],
            det_f32(2 * 12 * 16, 1211, 0.5),
        )?)?;
        let sv_s = Shared::new(Tensor::from_vec(
            [1, 2, 12, 16],
            det_f32(2 * 12 * 16, 1212, 0.5),
        )?)?;
        let mut tape = Tape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(ql, sq_s),
                Binding::new(kl, sk_s),
                Binding::new(vl, sv_s),
            ],
        )?;
        tape.forward()?;
        let l0 = tape.output(loss)?.storage().data()[0];
        tape.backward_scalar(GradientMode::Overwrite)?;
        tape.sgd(&[ql, kl, vl], 0.2)?;
        tape.forward()?;
        let l1 = tape.output(loss)?.storage().data()[0];
        assert!(
            l1 < l0,
            "cpu::Tape sdpa_window loss did not decrease: {l0} -> {l1}"
        );
    }
    Ok(())
}

#[test]
fn masked_sdpa_streaming_chunk_causal_noncausal_and_tape() -> Result<()> {
    let cases: &[(
        &str,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
    )] = &[
        ("chunk_noncausal_l0", 2, 2, 2, 17, 17, 24, 5, 0, false),
        ("chunk_noncausal_l1", 1, 4, 2, 23, 23, 32, 7, 1, false),
        ("chunk_noncausal_l2_cross", 1, 3, 3, 19, 25, 16, 6, 2, false),
        ("chunk_causal_l0", 2, 4, 2, 21, 21, 32, 6, 0, true),
        ("chunk_causal_l1", 1, 2, 2, 25, 25, 40, 8, 1, true),
        (
            "chunk_causal_l2_multitile",
            1,
            4,
            2,
            75,
            75,
            64,
            24,
            3,
            true,
        ),
    ];

    for (ci, &(name, b, h, hkv, tq, tk, d, chunk_size, left_chunks, causal_in_chunk)) in
        cases.iter().enumerate()
    {
        let mask = SdpaMask::StreamingChunk {
            chunk_size,
            left_chunks,
            causal_in_chunk,
        };
        let spec = SdpaSpec::new_masked(b, h, hkv, tq, tk, d, None, mask)?;
        assert!(spec.is_block_sparse());
        assert!(!spec.requires_mask_input());

        let q_raw = det_f32(spec.query_shape().len(), 2000 + ci as u64 * 4, 0.5);
        let k_raw = det_f32(spec.kv_shape().len(), 2001 + ci as u64 * 4, 0.5);
        let v_raw = det_f32(spec.kv_shape().len(), 2002 + ci as u64 * 4, 0.5);
        let dy_raw = det_f32(spec.query_shape().len(), 2003 + ci as u64 * 4, 0.5);

        let dtypes: &[DType] = if tq > 64 {
            &[DType::F32, DType::F16]
        } else {
            &[DType::F32, DType::Bf16, DType::F16]
        };

        for &dtype in dtypes {
            check_masked_sdpa_case(
                name,
                spec,
                dtype,
                &q_raw,
                &k_raw,
                &v_raw,
                &dy_raw,
                None,
                None,
                None,
                |_, _, i, j| {
                    let cq = i / chunk_size;
                    let lo = cq.saturating_sub(left_chunks) * chunk_size;
                    let hi = if causal_in_chunk {
                        i + 1
                    } else {
                        (cq + 1) * chunk_size
                    };
                    (j >= lo && j < hi).then_some(0.0)
                },
            )?;
        }
    }

    // cpu::Tape & cpu::TypedTape verification for Builder::sdpa_chunk
    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let mut b = Builder::new()?;
        let ql = b.leaf_typed([1, 2, 13, 16], dtype, true)?;
        let kl = b.leaf_typed([1, 2, 13, 16], dtype, true)?;
        let vl = b.leaf_typed([1, 2, 13, 16], dtype, true)?;
        let out = b.sdpa_chunk(ql, kl, vl, None, 4, 1, true)?;
        let out_f32 = if dtype == DType::F32 {
            out
        } else {
            b.cast(out, DType::F32)?
        };
        let sq = b.unary(UnaryOp::Square, out_f32)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = b.finish(&[loss])?;

        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(
                    ql,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 13, 16],
                        &det_f32(2 * 13 * 16, 2201, 0.5),
                    )?)?,
                ),
                Binding::new(
                    kl,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 13, 16],
                        &det_f32(2 * 13 * 16, 2202, 0.5),
                    )?)?,
                ),
                Binding::new(
                    vl,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 13, 16],
                        &det_f32(2 * 13 * 16, 2203, 0.5),
                    )?)?,
                ),
            ],
        )?;
        tape.forward()?;
        let l0 = tape.output(loss)?.storage().as_f32()?.data()[0];
        tape.backward_scalar(GradientMode::Overwrite)?;
        tape.sgd(&[ql, kl, vl], 0.3)?;
        tape.forward()?;
        let l1 = tape.output(loss)?.storage().as_f32()?.data()[0];
        assert!(
            l1 < l0,
            "TypedTape sdpa_chunk {dtype:?} loss did not decrease: {l0} -> {l1}"
        );
    }
    Ok(())
}

#[test]
fn masked_sdpa_packed_cuseqlens_reuse_sentinels_and_multitile() -> Result<()> {
    let t = 32usize;
    let h = 4usize;
    let hkv = 2usize;
    let d = 24usize;

    for &(is_causal, window_left) in &[
        (false, None),
        (true, None),
        (false, Some(4)),
        (true, Some(3)),
    ] {
        let mask = SdpaMask::PackedCuSeqlens {
            max_segments: 4,
            is_causal,
            window_left,
        };
        let spec = SdpaSpec::new_masked(1, h, hkv, t, t, d, None, mask)?;
        let lq = Layout::contiguous(spec.query_shape().dims())?;
        let lkv = Layout::contiguous(spec.kv_shape().dims())?;

        let q_raw = det_f32(spec.query_shape().len(), 3001, 0.5);
        let k_raw = det_f32(spec.kv_shape().len(), 3002, 0.5);
        let v_raw = det_f32(spec.kv_shape().len(), 3003, 0.5);
        let dy_raw = det_f32(spec.query_shape().len(), 3004, 0.5);

        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            // Prepare plans ONCE and reuse across 3 different cu_seqlens / StepControlBlock runs!
            let fwd = MaskedSdpaPlan::new(spec, dtype, &lq, &lkv, &lkv, &lq)?;
            let bq = MaskedSdpaBackward::new(
                SdpaOperand::Query,
                spec,
                dtype,
                &lq,
                &lkv,
                &lkv,
                &lq,
                &lq,
            )?;
            let bk =
                MaskedSdpaBackward::new(SdpaOperand::Key, spec, dtype, &lq, &lkv, &lkv, &lq, &lkv)?;
            let bv = MaskedSdpaBackward::new(
                SdpaOperand::Value,
                spec,
                dtype,
                &lq,
                &lkv,
                &lkv,
                &lq,
                &lkv,
            )?;

            let q_tt = make_typed(dtype, lq.shape().dims(), &q_raw)?;
            let k_tt = make_typed(dtype, lkv.shape().dims(), &k_raw)?;
            let v_tt = make_typed(dtype, lkv.shape().dims(), &v_raw)?;
            let dy_tt = make_typed(dtype, lq.shape().dims(), &dy_raw)?;
            let (qq, qk, qv, qdy) = (
                to_f32_vec(&q_tt),
                to_f32_vec(&k_tt),
                to_f32_vec(&v_tt),
                to_f32_vec(&dy_tt),
            );
            let (atol, rtol) = dtype_sdpa_tols(dtype);

            let cu_run1 =
                TypedTensor::U32(U32Tensor::from_vec([5], vec![0u32, 6, 15, 22, u32::MAX])?);
            let cu_run2 = TypedTensor::I64(IndexTensor::from_vec([5], vec![0i64, 8, 17, 25, 32])?);
            let cu_run3 = TypedTensor::I64(IndexTensor::from_vec([5], vec![0i64, 7, 16, 26, -1])?);
            let ctrl3 = StepControlBlock::new().with_packed_segments(2, 14);

            let runs: &[(&str, &TypedTensor, &[i64], Option<&StepControlBlock>, usize)] = &[
                ("u32_sentinel", &cu_run1, &[0, 6, 15, 22, -1], None, 22),
                ("i64_full", &cu_run2, &[0, 8, 17, 25, 32], None, 32),
                (
                    "i64_ctrl_clamp",
                    &cu_run3,
                    &[0, 7, 16, 26, -1],
                    Some(&ctrl3),
                    14,
                ),
            ];

            for &(rname, cu_tensor, cu_i64, ctrl, active_tokens) in runs {
                let (segs, _) = oracle_packed_segments(cu_i64, t, ctrl);
                let (ro, rdq, rdk, rdv, _) = fp64_masked_sdpa_oracle(
                    1,
                    h,
                    hkv,
                    t,
                    t,
                    d,
                    spec.scale(),
                    &qq,
                    &qk,
                    &qv,
                    &qdy,
                    None,
                    |_, _, i, j| {
                        let (s0, s1) = oracle_segment_of(&segs, i)?;
                        if j < s0 || j >= s1 {
                            return None;
                        }
                        if is_causal && j > i {
                            return None;
                        }
                        if let Some(wl) = window_left {
                            if j < i.saturating_sub(wl) {
                                return None;
                            }
                        }
                        Some(0.0)
                    },
                );

                // Prefill with non-zero sentinel to ensure padded tail rows become EXACT 0.0!
                let mut o_tt = make_typed(dtype, lq.shape().dims(), &vec![8.5; lq.shape().len()])?;
                let mut dq_tt =
                    make_typed(dtype, lq.shape().dims(), &vec![-6.5; lq.shape().len()])?;
                let mut dk_tt =
                    make_typed(dtype, lkv.shape().dims(), &vec![5.5; lkv.shape().len()])?;
                let mut dv_tt =
                    make_typed(dtype, lkv.shape().dims(), &vec![-4.5; lkv.shape().len()])?;

                fwd.run(
                    &q_tt.view(&lq)?,
                    &k_tt.view(&lkv)?,
                    &v_tt.view(&lkv)?,
                    Some(cu_tensor),
                    ctrl,
                    &mut o_tt.view_mut(&lq)?,
                )?;
                bq.run(
                    Some(&q_tt.view(&lq)?),
                    Some(&k_tt.view(&lkv)?),
                    Some(&v_tt.view(&lkv)?),
                    Some(cu_tensor),
                    ctrl,
                    &dy_tt.view(&lq)?,
                    &mut dq_tt.view_mut(&lq)?,
                    GradientMode::Overwrite,
                )?;
                bk.run(
                    Some(&q_tt.view(&lq)?),
                    Some(&k_tt.view(&lkv)?),
                    Some(&v_tt.view(&lkv)?),
                    Some(cu_tensor),
                    ctrl,
                    &dy_tt.view(&lq)?,
                    &mut dk_tt.view_mut(&lkv)?,
                    GradientMode::Overwrite,
                )?;
                bv.run(
                    Some(&q_tt.view(&lq)?),
                    Some(&k_tt.view(&lkv)?),
                    None,
                    Some(cu_tensor),
                    ctrl,
                    &dy_tt.view(&lq)?,
                    &mut dv_tt.view_mut(&lkv)?,
                    GradientMode::Overwrite,
                )?;

                let (o_v, dq_v, dk_v, dv_v) = (
                    to_f32_vec(&o_tt),
                    to_f32_vec(&dq_tt),
                    to_f32_vec(&dk_tt),
                    to_f32_vec(&dv_tt),
                );
                let tag = format!("packed(c={is_causal},wl={window_left:?},{dtype:?},{rname})");
                assert_close_f64(&o_v, &ro, atol, rtol, &format!("{tag} O"));
                assert_close_f64(&dq_v, &rdq, atol, rtol, &format!("{tag} dQ"));
                assert_close_f64(&dk_v, &rdk, atol * 1.5, rtol * 1.5, &format!("{tag} dK"));
                assert_close_f64(&dv_v, &rdv, atol * 1.5, rtol * 1.5, &format!("{tag} dV"));

                // Padded tail tokens [active_tokens..t) must emit exact 0.0 in O, dQ, dK, dV!
                for hi in 0..h {
                    for ti in active_tokens..t {
                        let off = (hi * t + ti) * d;
                        assert_exact_zero(&o_v[off..off + d], &format!("{tag} pad O"));
                        assert_exact_zero(&dq_v[off..off + d], &format!("{tag} pad dQ"));
                    }
                }
                for hi in 0..hkv {
                    for ti in active_tokens..t {
                        let off = (hi * t + ti) * d;
                        assert_exact_zero(&dk_v[off..off + d], &format!("{tag} pad dK"));
                        assert_exact_zero(&dv_v[off..off + d], &format!("{tag} pad dV"));
                    }
                }
            }
        }
    }

    // Multi-tile packed sequence (segment 0 length 80 > BC=64, segment 1 length 40, padded tail 120..136)
    let mt_spec = SdpaSpec::new_masked(
        1,
        2,
        2,
        136,
        136,
        64,
        None,
        SdpaMask::PackedCuSeqlens {
            max_segments: 3,
            is_causal: true,
            window_left: None,
        },
    )?;
    let mt_cu = TypedTensor::I64(IndexTensor::from_vec([4], vec![0, 80, 120, -1])?);
    let mt_q = det_f32(mt_spec.query_shape().len(), 3101, 0.45);
    let mt_k = det_f32(mt_spec.kv_shape().len(), 3102, 0.45);
    let mt_v = det_f32(mt_spec.kv_shape().len(), 3103, 0.45);
    let mt_dy = det_f32(mt_spec.query_shape().len(), 3104, 0.45);
    let (mt_segs, _) = oracle_packed_segments(&[0, 80, 120, -1], 136, None);
    let (mo, mdq, mdk, mdv, _) = check_masked_sdpa_case(
        "packed_multitile_d64",
        mt_spec,
        DType::F32,
        &mt_q,
        &mt_k,
        &mt_v,
        &mt_dy,
        Some(&mt_cu),
        None,
        None,
        |_, _, i, j| {
            let (s0, s1) = oracle_segment_of(&mt_segs, i)?;
            (j >= s0 && j < s1 && j <= i).then_some(0.0)
        },
    )?;
    for hi in 0..2 {
        for ti in 120..136 {
            let off = (hi * 136 + ti) * 64;
            assert_exact_zero(&mo[off..off + 64], "multitile packed pad O");
            assert_exact_zero(&mdq[off..off + 64], "multitile packed pad dQ");
            assert_exact_zero(&mdk[off..off + 64], "multitile packed pad dK");
            assert_exact_zero(&mdv[off..off + 64], "multitile packed pad dV");
        }
    }
    Ok(())
}

#[test]
fn masked_sdpa_bool_mask_broadcast_all_false_rows_and_sparse_tile_skip() -> Result<()> {
    // 1) Broadcast modes: 2D [Tq, Tk], 4D [1, H, Tq, Tk], 4D [B, 1, Tq, Tk], 4D [B, H, Tq, Tk]
    //    Every case includes all-False query rows AND an all-False key column!
    let (b, h, hkv, tq, tk, d) = (2usize, 4usize, 2usize, 13usize, 15usize, 20usize);
    let q_raw = det_f32(b * h * tq * d, 4001, 0.5);
    let k_raw = det_f32(b * hkv * tk * d, 4002, 0.5);
    let v_raw = det_f32(b * hkv * tk * d, 4003, 0.5);
    let dy_raw = det_f32(b * h * tq * d, 4004, 0.5);

    let bcast_cases: &[(&str, Vec<usize>, usize, usize)] = &[
        ("bool_2d", vec![tq, tk], 1, 1),
        ("bool_4d_1h", vec![1, h, tq, tk], 1, h),
        ("bool_4d_b1", vec![b, 1, tq, tk], b, 1),
        ("bool_4d_bh", vec![b, h, tq, tk], b, h),
    ];

    for &(name, ref mask_dims, mb, mh) in bcast_cases {
        let mut mask_vals = vec![false; mb * mh * tq * tk];
        for bm in 0..mb {
            for hm in 0..mh {
                for i in 0..tq {
                    // Rows 0 and 6 are completely all-False!
                    if i == 0 || i == 6 {
                        continue;
                    }
                    for j in 0..tk {
                        // Column 4 is completely all-False!
                        if j == 4 {
                            continue;
                        }
                        let keep = ((bm * 7 + hm * 5 + i * 3 + j) % 3) != 0;
                        mask_vals[((bm * mh + hm) * tq + i) * tk + j] = keep;
                    }
                }
            }
        }
        let mask_tt =
            TypedTensor::Bool(BoolTensor::from_vec(mask_dims.clone(), mask_vals.clone())?);
        let spec = SdpaSpec::new_masked(
            b,
            h,
            hkv,
            tq,
            tk,
            d,
            None,
            SdpaMask::BoolMask {
                mask_batch: mb,
                mask_heads: mh,
            },
        )?;

        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            let (o_v, dq_v, dk_v, dv_v, _) = check_masked_sdpa_case(
                name,
                spec,
                dtype,
                &q_raw,
                &k_raw,
                &v_raw,
                &dy_raw,
                Some(&mask_tt),
                None,
                None,
                |bi, hi, i, j| {
                    let bmi = if mb == 1 { 0 } else { bi };
                    let hmi = if mh == 1 { 0 } else { hi };
                    mask_vals[((bmi * mh + hmi) * tq + i) * tk + j].then_some(0.0)
                },
            )?;
            // Exact 0.0 on all-False query rows (0 and 6) and all-False key column (4), 0 NaNs!
            for bi in 0..b {
                for hi in 0..h {
                    for i in [0usize, 6] {
                        let off = ((bi * h + hi) * tq + i) * d;
                        assert_exact_zero(
                            &o_v[off..off + d],
                            &format!("{name} {dtype:?} all-False O"),
                        );
                        assert_exact_zero(
                            &dq_v[off..off + d],
                            &format!("{name} {dtype:?} all-False dQ"),
                        );
                    }
                }
                for hi in 0..hkv {
                    let off = ((bi * hkv + hi) * tk + 4) * d;
                    assert_exact_zero(
                        &dk_v[off..off + d],
                        &format!("{name} {dtype:?} all-False col dK"),
                    );
                    assert_exact_zero(
                        &dv_v[off..off + d],
                        &format!("{name} {dtype:?} all-False col dV"),
                    );
                }
            }
        }
    }

    // 2) Sparse block-diagonal BoolMask spanning multiple 32x64 tiles to trigger `bool_tile_has_any` skips!
    //    Tq=70, Tk=136:
    //    - Q rows 0..32 attend only to K cols 0..32 (so K tiles [64..128) and [128..136) are completely false & skipped!)
    //    - Q rows 32..36 are completely all-False (all-False rows in multi-tile regime!)
    //    - Q rows 36..70 attend only to K cols 96..136 (so K tile [0..64) is completely false & skipped!)
    let (sb, sh, shkv, stq, stk, sd) = (1usize, 2usize, 1usize, 70usize, 136usize, 64usize);
    let mut sparse_mask = vec![false; stq * stk];
    for i in 0..32 {
        for j in 0..32 {
            sparse_mask[i * stk + j] = j <= i;
        }
    }
    for i in 36..70 {
        for j in 96..136 {
            sparse_mask[i * stk + j] = (i + j) % 2 == 0;
        }
    }
    let sparse_tt = TypedTensor::Bool(BoolTensor::from_vec([stq, stk], sparse_mask.clone())?);
    let sparse_spec = SdpaSpec::new_masked(
        sb,
        sh,
        shkv,
        stq,
        stk,
        sd,
        None,
        SdpaMask::BoolMask {
            mask_batch: 1,
            mask_heads: 1,
        },
    )?;
    let sq_raw = det_f32(sparse_spec.query_shape().len(), 4101, 0.45);
    let sk_raw = det_f32(sparse_spec.kv_shape().len(), 4102, 0.45);
    let sv_raw = det_f32(sparse_spec.kv_shape().len(), 4103, 0.45);
    let sdy_raw = det_f32(sparse_spec.query_shape().len(), 4104, 0.45);
    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let (so, sdq, sdk, sdv, _) = check_masked_sdpa_case(
            "sparse_block_diag_bool",
            sparse_spec,
            dtype,
            &sq_raw,
            &sk_raw,
            &sv_raw,
            &sdy_raw,
            Some(&sparse_tt),
            None,
            None,
            |_, _, i, j| sparse_mask[i * stk + j].then_some(0.0),
        )?;
        // All-False rows 32..36 must be exact 0.0; unused key cols 32..96 must have exact 0.0 dK & dV!
        for hi in 0..sh {
            for i in 32..36 {
                let off = (hi * stq + i) * sd;
                assert_exact_zero(&so[off..off + sd], "sparse bool all-False row O");
                assert_exact_zero(&sdq[off..off + sd], "sparse bool all-False row dQ");
            }
        }
        for j in 32..96 {
            let off = j * sd;
            assert_exact_zero(&sdk[off..off + sd], "sparse bool skipped key col dK");
            assert_exact_zero(&sdv[off..off + sd], "sparse bool skipped key col dV");
        }
    }

    // 3) Finite-difference check for BoolMask (including all-False row) & TypedTape Builder::sdpa_masked
    let mut tb = Builder::new()?;
    let ql = tb.leaf_typed([1, 2, 5, 6], DType::F32, true)?;
    let kl = tb.leaf_typed([1, 2, 5, 6], DType::F32, true)?;
    let vl = tb.leaf_typed([1, 2, 5, 6], DType::F32, true)?;
    let ml = tb.mask_input([5, 5])?;
    let out = tb.sdpa_masked(ql, kl, vl, ml, None)?;
    let sq = tb.unary(UnaryOp::Square, out)?;
    let loss = tb.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
    let prog = tb.finish(&[loss])?;

    let mut m5 = vec![true; 25];
    // Make row 2 completely all-False!
    for j in 0..5 {
        m5[2 * 5 + j] = false;
    }
    let q_s = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [1, 2, 5, 6],
        det_f32(60, 4201, 0.5),
    )?))?;
    let k_s = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [1, 2, 5, 6],
        det_f32(60, 4202, 0.5),
    )?))?;
    let v_s = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [1, 2, 5, 6],
        det_f32(60, 4203, 0.5),
    )?))?;
    let m_s = Shared::new(TypedTensor::Bool(BoolTensor::from_vec([5, 5], m5)?))?;
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(ql, q_s.clone()),
            Binding::new(kl, k_s.clone()),
            Binding::new(vl, v_s.clone()),
            Binding::new(ml, m_s),
        ],
    )?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;
    let gq = tape.gradient(ql)?.unwrap().as_f32()?.data().to_vec();
    let gk = tape.gradient(kl)?.unwrap().as_f32()?.data().to_vec();
    let gv = tape.gradient(vl)?.unwrap().as_f32()?.data().to_vec();
    assert_all_finite(&gq, "TypedTape bool gq");
    assert_all_finite(&gk, "TypedTape bool gk");
    assert_all_finite(&gv, "TypedTape bool gv");
    // Row 2 of both heads must have exact 0.0 dQ!
    assert_exact_zero(&gq[2 * 6..3 * 6], "TypedTape bool all-False h0 dQ");
    assert_exact_zero(
        &gq[(5 + 2) * 6..(5 + 3) * 6],
        "TypedTape bool all-False h1 dQ",
    );

    let eps = 1e-3f32;
    for idx in (0..60).step_by(7) {
        let orig = q_s.read()?.as_f32()?.data()[idx];
        q_s.write()?.as_f32_mut()?.data_mut()[idx] = orig + eps;
        tape.forward()?;
        let lp = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
        q_s.write()?.as_f32_mut()?.data_mut()[idx] = orig - eps;
        tape.forward()?;
        let lm = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
        q_s.write()?.as_f32_mut()?.data_mut()[idx] = orig;
        let fd = (lp - lm) / (2.0 * eps as f64);
        assert!(
            (gq[idx] as f64 - fd).abs() < 2e-3,
            "TypedTape bool FD dQ[{idx}]: got={} fd={fd}",
            gq[idx]
        );
    }
    Ok(())
}

#[test]
fn masked_sdpa_additive_bias_inf_dbias_finite_diff_and_tapes() -> Result<()> {
    // 1) All dtypes (F32, Bf16, F16 + mixed F32 bias with Bf16 QKV), 2D and 4D broadcasts,
    //    -inf masked entries AND completely all-(-inf) query rows, single-tile & multi-tile!
    let (b, h, hkv, tq, tk, d) = (2usize, 4usize, 2usize, 11usize, 14usize, 16usize);
    let q_raw = det_f32(b * h * tq * d, 5001, 0.5);
    let k_raw = det_f32(b * hkv * tk * d, 5002, 0.5);
    let v_raw = det_f32(b * hkv * tk * d, 5003, 0.5);
    let dy_raw = det_f32(b * h * tq * d, 5004, 0.5);

    let bcast_cases: &[(&str, Vec<usize>, usize, usize)] = &[
        ("bias_2d", vec![tq, tk], 1, 1),
        ("bias_4d_1h", vec![1, h, tq, tk], 1, h),
        ("bias_4d_b1", vec![b, 1, tq, tk], b, 1),
        ("bias_4d_bh", vec![b, h, tq, tk], b, h),
    ];

    for &(name, ref bias_shape_dims, mb, mh) in bcast_cases {
        let mut bias_raw = det_f32(mb * mh * tq * tk, 5100 + mb as u64 * 10 + mh as u64, 0.6);
        for bm in 0..mb {
            for hm in 0..mh {
                // Row 3 is completely -inf (all-masked row -> exact 0.0 O, dQ, dBias, 0 NaNs!)
                for j in 0..tk {
                    bias_raw[((bm * mh + hm) * tq + 3) * tk + j] = f32::NEG_INFINITY;
                }
                // Scatter individual -inf entries (must produce exact 0.0 dBias & 0 NaNs!)
                for i in 0..tq {
                    for j in 0..tk {
                        if (i + j) % 5 == 0 {
                            bias_raw[((bm * mh + hm) * tq + i) * tk + j] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        let dtype_pairs = [
            (DType::F32, DType::F32),
            (DType::Bf16, DType::Bf16),
            (DType::F16, DType::F16),
            (DType::Bf16, DType::F32), // mixed FP32 bias on BF16 Q/K/V
        ];

        for (qkv_dt, bias_dt) in dtype_pairs {
            let bias_tt = make_typed(bias_dt, bias_shape_dims, &bias_raw)?;
            let qbias = to_f32_vec(&bias_tt);
            let spec = SdpaSpec::new_masked(
                b,
                h,
                hkv,
                tq,
                tk,
                d,
                None,
                SdpaMask::AdditiveBias {
                    mask_batch: mb,
                    mask_heads: mh,
                    bias_dtype: bias_dt,
                },
            )?;
            let (o_v, dq_v, _, _, dbias_v) = check_masked_sdpa_case(
                name,
                spec,
                qkv_dt,
                &q_raw,
                &k_raw,
                &v_raw,
                &dy_raw,
                Some(&bias_tt),
                None,
                Some((mb, mh)),
                |bi, hi, i, j| {
                    let bmi = if mb == 1 { 0 } else { bi };
                    let hmi = if mh == 1 { 0 } else { hi };
                    let v = qbias[((bmi * mh + hmi) * tq + i) * tk + j];
                    v.is_finite().then_some(v as f64)
                },
            )?;

            // All-(-inf) row 3 must have exact 0.0 O and exact 0.0 dQ!
            for bi in 0..b {
                for hi in 0..h {
                    let off = ((bi * h + hi) * tq + 3) * d;
                    assert_exact_zero(&o_v[off..off + d], &format!("{name} all-inf row O"));
                    assert_exact_zero(&dq_v[off..off + d], &format!("{name} all-inf row dQ"));
                }
            }
            // Every -inf entry in bias must have exact 0.0 dBias!
            for (idx, (&bv, &dbv)) in qbias.iter().zip(&dbias_v).enumerate() {
                if bv == f32::NEG_INFINITY {
                    assert_eq!(
                        dbv, 0.0,
                        "{name} {qkv_dt:?}/{bias_dt:?} -inf entry [{idx}] has non-zero dBias={dbv}"
                    );
                }
            }
        }
    }

    // 2) Multi-tile AdditiveBias (Tq=38, Tk=76 > BC=64) with an all-(-inf) row + scattered -inf entries
    let (mtq, mtk, md) = (38usize, 76usize, 64usize);
    let mut mt_bias_raw = det_f32(2 * mtq * mtk, 5201, 0.5);
    for hm in 0..2 {
        for j in 0..mtk {
            mt_bias_raw[(hm * mtq + 10) * mtk + j] = f32::NEG_INFINITY;
            mt_bias_raw[(hm * mtq + 35) * mtk + j] = f32::NEG_INFINITY;
        }
        for i in 0..mtq {
            mt_bias_raw[(hm * mtq + i) * mtk + 65] = f32::NEG_INFINITY;
        }
    }
    let mt_bias_tt = TypedTensor::F32(Tensor::from_vec([1, 2, mtq, mtk], mt_bias_raw.clone())?);
    let mt_spec = SdpaSpec::new_masked(
        1,
        2,
        1,
        mtq,
        mtk,
        md,
        None,
        SdpaMask::AdditiveBias {
            mask_batch: 1,
            mask_heads: 2,
            bias_dtype: DType::F32,
        },
    )?;
    let (mto, mtdq, _, _, mtdb) = check_masked_sdpa_case(
        "bias_multitile_inf",
        mt_spec,
        DType::F32,
        &det_f32(mt_spec.query_shape().len(), 5202, 0.45),
        &det_f32(mt_spec.kv_shape().len(), 5203, 0.45),
        &det_f32(mt_spec.kv_shape().len(), 5204, 0.45),
        &det_f32(mt_spec.query_shape().len(), 5205, 0.45),
        Some(&mt_bias_tt),
        None,
        Some((1, 2)),
        |_, hi, i, j| {
            let v = mt_bias_raw[(hi * mtq + i) * mtk + j];
            v.is_finite().then_some(v as f64)
        },
    )?;
    for hi in 0..2 {
        for i in [10usize, 35] {
            let off = (hi * mtq + i) * md;
            assert_exact_zero(&mto[off..off + md], "multitile bias all-inf O");
            assert_exact_zero(&mtdq[off..off + md], "multitile bias all-inf dQ");
        }
    }
    for (idx, (&bv, &dbv)) in mt_bias_raw.iter().zip(&mtdb).enumerate() {
        if bv == f32::NEG_INFINITY {
            assert_eq!(dbv, 0.0, "multitile bias -inf [{idx}] dBias={dbv}");
        }
    }

    // 3) Central finite-difference check for dBias (2D broadcast-reduced AND 4D non-broadcast)
    for &(label, b_dims, mb, mh) in &[
        ("fd_bias_2d", &[6usize, 7][..], 1usize, 1usize),
        ("fd_bias_4d", &[2usize, 3, 6, 7][..], 2usize, 3usize),
    ] {
        let spec = SdpaSpec::new_masked(
            2,
            3,
            3,
            6,
            7,
            8,
            None,
            SdpaMask::AdditiveBias {
                mask_batch: mb,
                mask_heads: mh,
                bias_dtype: DType::F32,
            },
        )?;
        let qv = det_f32(spec.query_shape().len(), 5301, 0.45);
        let kv = det_f32(spec.kv_shape().len(), 5302, 0.45);
        let vv = det_f32(spec.kv_shape().len(), 5303, 0.45);
        let dyv = det_f32(spec.query_shape().len(), 5304, 0.45);
        let mut bv_raw = det_f32(mb * mh * 6 * 7, 5305, 0.45);
        // Put a -inf entry to make sure finite entries next to -inf still match FD!
        bv_raw[3] = f32::NEG_INFINITY;
        let b_tt = TypedTensor::F32(Tensor::from_vec(b_dims, bv_raw.clone())?);

        let (_, _, _, _, dbias) = check_masked_sdpa_case(
            label,
            spec,
            DType::F32,
            &qv,
            &kv,
            &vv,
            &dyv,
            Some(&b_tt),
            None,
            Some((mb, mh)),
            |bi, hi, i, j| {
                let bmi = if mb == 1 { 0 } else { bi };
                let hmi = if mh == 1 { 0 } else { hi };
                let v = bv_raw[((bmi * mh + hmi) * 6 + i) * 7 + j];
                v.is_finite().then_some(v as f64)
            },
        )?;

        let lq = Layout::contiguous(spec.query_shape().dims())?;
        let lkv = Layout::contiguous(spec.kv_shape().dims())?;
        let fwd = MaskedSdpaPlan::new(spec, DType::F32, &lq, &lkv, &lkv, &lq)?;
        let qt = TypedTensor::F32(Tensor::from_vec(lq.shape().dims(), qv)?);
        let kt = TypedTensor::F32(Tensor::from_vec(lkv.shape().dims(), kv)?);
        let vt = TypedTensor::F32(Tensor::from_vec(lkv.shape().dims(), vv)?);
        let mut ot = TypedTensor::zeros(DType::F32, lq.shape().dims())?;
        let eps = 1e-3f32;
        for idx in (0..bv_raw.len()).step_by(5) {
            if !bv_raw[idx].is_finite() {
                assert_eq!(dbias[idx], 0.0);
                continue;
            }
            let (mut bp, mut bm) = (bv_raw.clone(), bv_raw.clone());
            bp[idx] += eps;
            bm[idx] -= eps;
            let tp = TypedTensor::F32(Tensor::from_vec(b_dims, bp)?);
            let tm = TypedTensor::F32(Tensor::from_vec(b_dims, bm)?);
            fwd.run(
                &qt.view(&lq)?,
                &kt.view(&lkv)?,
                &vt.view(&lkv)?,
                Some(&tp),
                None,
                &mut ot.view_mut(&lq)?,
            )?;
            let lp = dot_f64(ot.as_f32()?.data(), &dyv);
            fwd.run(
                &qt.view(&lq)?,
                &kt.view(&lkv)?,
                &vt.view(&lkv)?,
                Some(&tm),
                None,
                &mut ot.view_mut(&lq)?,
            )?;
            let lm = dot_f64(ot.as_f32()?.data(), &dyv);
            let fd = (lp - lm) / (2.0 * eps as f64);
            assert!(
                (dbias[idx] as f64 - fd).abs() < 2e-3,
                "{label} FD dBias[{idx}]: got={} fd={fd}",
                dbias[idx]
            );
        }
    }

    // 4) cpu::Tape (strict F32) AND cpu::TypedTape (F32, Bf16, F16) with learnable AdditiveBias
    {
        let mut bld = Builder::new()?;
        let ql = bld.leaf([2, 2, 6, 8], true)?;
        let kl = bld.leaf([2, 2, 6, 8], true)?;
        let vl = bld.leaf([2, 2, 6, 8], true)?;
        let bl = bld.leaf([1, 2, 6, 6], true)?;
        let out = bld.sdpa_masked(ql, kl, vl, bl, None)?;
        let sq = bld.unary(UnaryOp::Square, out)?;
        let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let sq_s = Shared::new(Tensor::from_vec(
            [2, 2, 6, 8],
            det_f32(2 * 2 * 6 * 8, 5401, 0.5),
        )?)?;
        let sk_s = Shared::new(Tensor::from_vec(
            [2, 2, 6, 8],
            det_f32(2 * 2 * 6 * 8, 5402, 0.5),
        )?)?;
        let sv_s = Shared::new(Tensor::from_vec(
            [2, 2, 6, 8],
            det_f32(2 * 2 * 6 * 8, 5403, 0.5),
        )?)?;
        let sb_s = Shared::new(Tensor::from_vec(
            [1, 2, 6, 6],
            det_f32(2 * 6 * 6, 5404, 0.4),
        )?)?;
        let mut tape = Tape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(ql, sq_s),
                Binding::new(kl, sk_s),
                Binding::new(vl, sv_s),
                Binding::new(bl, sb_s.clone()),
            ],
        )?;
        tape.forward()?;
        let l0 = tape.output(loss)?.storage().data()[0];
        tape.backward_scalar(GradientMode::Overwrite)?;
        let gb = tape.gradient(bl)?.unwrap().data().to_vec();
        assert_all_finite(&gb, "cpu::Tape dBias");
        assert!(
            gb.iter().any(|&v| v.abs() > 1e-4),
            "cpu::Tape dBias unexpectedly all zero"
        );
        tape.sgd(&[bl], 0.5)?;
        tape.forward()?;
        let l1 = tape.output(loss)?.storage().data()[0];
        assert!(
            l1 < l0,
            "cpu::Tape bias-only SGD did not reduce loss: {l0} -> {l1}"
        );
    }

    // TypedTape with learnable bias across F32, Bf16, F16 (including only-V + bias trainable!)
    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let mut bld = Builder::new()?;
        let ql = bld.leaf_typed([1, 2, 7, 8], dtype, true)?;
        let kl = bld.leaf_typed([1, 2, 7, 8], dtype, true)?;
        let vl = bld.leaf_typed([1, 2, 7, 8], dtype, true)?;
        let bl = bld.leaf_typed([7, 7], dtype, true)?;
        let out = bld.sdpa_masked(ql, kl, vl, bl, None)?;
        let out_f32 = if dtype == DType::F32 {
            out
        } else {
            bld.cast(out, DType::F32)?
        };
        let sq = bld.unary(UnaryOp::Square, out_f32)?;
        let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(
                    ql,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 7, 8],
                        &det_f32(2 * 7 * 8, 5501, 0.5),
                    )?)?,
                ),
                Binding::new(
                    kl,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 7, 8],
                        &det_f32(2 * 7 * 8, 5502, 0.5),
                    )?)?,
                ),
                Binding::new(
                    vl,
                    Shared::new(make_typed(
                        dtype,
                        &[1, 2, 7, 8],
                        &det_f32(2 * 7 * 8, 5503, 0.5),
                    )?)?,
                ),
                Binding::new(
                    bl,
                    Shared::new(make_typed(dtype, &[7, 7], &det_f32(49, 5504, 0.4))?)?,
                ),
            ],
        )?;
        tape.forward()?;
        let l0 = tape.output(loss)?.storage().as_f32()?.data()[0];
        tape.backward_scalar(GradientMode::Overwrite)?;
        let gb = to_f32_vec(tape.gradient(bl)?.unwrap());
        assert_all_finite(&gb, &format!("TypedTape {dtype:?} dBias"));
        assert!(gb.iter().any(|&v| v.abs() > 1e-4));
        tape.sgd(&[ql, kl, vl, bl], 0.4)?;
        tape.forward()?;
        let l1 = tape.output(loss)?.storage().as_f32()?.data()[0];
        assert!(
            l1 < l0,
            "TypedTape {dtype:?} AdditiveBias loss did not decrease: {l0} -> {l1}"
        );
    }

    Ok(())
}

/// Regression test for frozen Q/K (`requires_grad = false`) + trainable V & AdditiveBias on `TypedTape`.
#[test]
fn masked_sdpa_typed_tape_frozen_qk_trainable_v_and_bias() -> Result<()> {
    let mut bld = Builder::new()?;
    let ql = bld.leaf_typed([1, 2, 6, 8], DType::F32, false)?;
    let kl = bld.leaf_typed([1, 2, 6, 8], DType::F32, false)?;
    let vl = bld.leaf_typed([1, 2, 6, 8], DType::F32, true)?;
    let bl = bld.leaf_typed([6, 6], DType::F32, true)?;
    let out = bld.sdpa_masked(ql, kl, vl, bl, None)?;
    let sq = bld.unary(UnaryOp::Square, out)?;
    let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
    let prog = bld.finish(&[loss])?;
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(
                ql,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 6, 8],
                    &det_f32(96, 5601, 0.5),
                )?)?,
            ),
            Binding::new(
                kl,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 6, 8],
                    &det_f32(96, 5602, 0.5),
                )?)?,
            ),
            Binding::new(
                vl,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 6, 8],
                    &det_f32(96, 5603, 0.5),
                )?)?,
            ),
            Binding::new(
                bl,
                Shared::new(make_typed(DType::F32, &[6, 6], &det_f32(36, 5604, 0.4))?)?,
            ),
        ],
    )?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;
    let gv = tape.gradient(vl)?.unwrap().as_f32()?.data();
    let gb = tape.gradient(bl)?.unwrap().as_f32()?.data();
    assert_all_finite(gv, "TypedTape frozen QK trainable V+Bias dV");
    assert_all_finite(gb, "TypedTape frozen QK trainable V+Bias dBias");
    assert!(gb.iter().any(|&v| v.abs() > 1e-4));
    Ok(())
}

#[test]
fn masked_sdpa_strided_views_large_head_dims_and_grad_modes() -> Result<()> {
    // 1) Non-contiguous permuted [B, T, H, D].permute([0, 2, 1, 3]) AND inner-strided (strides[3]==2) views
    //    plus GradientMode::Overwrite vs Accumulate across dQ, dK, dV, AND dBias!
    let (b, h, hkv, tq, tk, d) = (2usize, 4usize, 2usize, 10usize, 12usize, 16usize);
    let spec = SdpaSpec::new_masked(
        b,
        h,
        hkv,
        tq,
        tk,
        d,
        None,
        SdpaMask::AdditiveBias {
            mask_batch: 1,
            mask_heads: h,
            bias_dtype: DType::F32,
        },
    )?;

    let view_configs: Vec<(&str, [usize; 4], Layout, [usize; 4], Layout)> = vec![
        (
            "permuted",
            [b, tq, h, d],
            Layout::contiguous([b, tq, h, d])?.permute(&[0, 2, 1, 3])?,
            [b, tk, hkv, d],
            Layout::contiguous([b, tk, hkv, d])?.permute(&[0, 2, 1, 3])?,
        ),
        (
            "inner_strided_step2",
            [b, h, tq, d * 2],
            Layout::contiguous([b, h, tq, d * 2])?.slice(3, 1, d, 2)?,
            [b, hkv, tk, d * 2],
            Layout::contiguous([b, hkv, tk, d * 2])?.slice(3, 0, d, 2)?,
        ),
    ];

    let bias_raw = det_f32(h * tq * tk, 6005, 0.5);
    let bias_tt = TypedTensor::F32(Tensor::from_vec([1, h, tq, tk], bias_raw.clone())?);
    let lb = Layout::contiguous([1, h, tq, tk])?;

    for (vname, q_back_dims, lq, kv_back_dims, lkv) in &view_configs {
        let q_back_len: usize = q_back_dims.iter().product();
        let kv_back_len: usize = kv_back_dims.iter().product();
        let raw_q = det_f32(q_back_len, 6001, 0.5);
        let raw_k = det_f32(kv_back_len, 6002, 0.5);
        let raw_v = det_f32(kv_back_len, 6003, 0.5);
        let raw_dy = det_f32(q_back_len, 6004, 0.5);
        let init_q = det_f32(q_back_len, 6006, 0.4);
        let init_kv = det_f32(kv_back_len, 6007, 0.4);
        let init_b = det_f32(h * tq * tk, 6008, 0.4);

        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            let (atol, rtol) = dtype_sdpa_tols(dtype);
            let q_tt = make_typed(dtype, q_back_dims, &raw_q)?;
            let k_tt = make_typed(dtype, kv_back_dims, &raw_k)?;
            let v_tt = make_typed(dtype, kv_back_dims, &raw_v)?;
            let dy_tt = make_typed(dtype, q_back_dims, &raw_dy)?;

            let qq = extract_strided_f32(&to_f32_vec(&q_tt), lq);
            let qk = extract_strided_f32(&to_f32_vec(&k_tt), lkv);
            let qv = extract_strided_f32(&to_f32_vec(&v_tt), lkv);
            let qdy = extract_strided_f32(&to_f32_vec(&dy_tt), lq);

            let (ro, rdq, rdk, rdv, rdb) = fp64_masked_sdpa_oracle(
                b,
                h,
                hkv,
                tq,
                tk,
                d,
                spec.scale(),
                &qq,
                &qk,
                &qv,
                &qdy,
                Some((1, h)),
                |_, hi, i, j| Some(bias_raw[(hi * tq + i) * tk + j] as f64),
            );

            let fwd = MaskedSdpaPlan::new(spec, dtype, lq, lkv, lkv, lq)?;
            let bq =
                MaskedSdpaBackward::new(SdpaOperand::Query, spec, dtype, lq, lkv, lkv, lq, lq)?;
            let bk = MaskedSdpaBackward::new(SdpaOperand::Key, spec, dtype, lq, lkv, lkv, lq, lkv)?;
            let bv =
                MaskedSdpaBackward::new(SdpaOperand::Value, spec, dtype, lq, lkv, lkv, lq, lkv)?;
            let bb =
                MaskedSdpaBackward::new(SdpaOperand::Bias, spec, dtype, lq, lkv, lkv, lq, &lb)?;

            let mut o_tt = make_typed(dtype, q_back_dims, &init_q)?;
            fwd.run(
                &q_tt.view(lq)?,
                &k_tt.view(lkv)?,
                &v_tt.view(lkv)?,
                Some(&bias_tt),
                None,
                &mut o_tt.view_mut(lq)?,
            )?;
            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&o_tt), lq),
                &ro,
                atol,
                rtol,
                &format!("strided sdpa {vname} {dtype:?} O"),
            );

            // Overwrite mode
            let mut dq_ow = make_typed(dtype, q_back_dims, &init_q)?;
            let mut dk_ow = make_typed(dtype, kv_back_dims, &init_kv)?;
            let mut dv_ow = make_typed(dtype, kv_back_dims, &init_kv)?;
            let mut db_ow = make_typed(DType::F32, &[1, h, tq, tk], &init_b)?;
            bq.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dq_ow.view_mut(lq)?,
                GradientMode::Overwrite,
            )?;
            bk.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dk_ow.view_mut(lkv)?,
                GradientMode::Overwrite,
            )?;
            bv.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                None,
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dv_ow.view_mut(lkv)?,
                GradientMode::Overwrite,
            )?;
            bb.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut db_ow.view_mut(&lb)?,
                GradientMode::Overwrite,
            )?;

            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dq_ow), lq),
                &rdq,
                atol,
                rtol,
                &format!("strided sdpa {vname} {dtype:?} dQ OW"),
            );
            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dk_ow), lkv),
                &rdk,
                atol * 1.5,
                rtol * 1.5,
                &format!("strided sdpa {vname} {dtype:?} dK OW"),
            );
            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dv_ow), lkv),
                &rdv,
                atol * 1.5,
                rtol * 1.5,
                &format!("strided sdpa {vname} {dtype:?} dV OW"),
            );
            assert_close_f64(
                &to_f32_vec(&db_ow),
                &rdb,
                atol * 2.0,
                rtol * 2.0,
                &format!("strided sdpa {vname} {dtype:?} dBias OW"),
            );

            // Accumulate mode adds onto prefilled values!
            let mut dq_ac = make_typed(dtype, q_back_dims, &init_q)?;
            let mut dk_ac = make_typed(dtype, kv_back_dims, &init_kv)?;
            let mut dv_ac = make_typed(dtype, kv_back_dims, &init_kv)?;
            let mut db_ac = make_typed(DType::F32, &[1, h, tq, tk], &init_b)?;
            let prev_q = extract_strided_f32(&to_f32_vec(&dq_ac), lq);
            let prev_kv = extract_strided_f32(&to_f32_vec(&dk_ac), lkv);
            let prev_b = to_f32_vec(&db_ac);

            bq.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dq_ac.view_mut(lq)?,
                GradientMode::Accumulate,
            )?;
            bk.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dk_ac.view_mut(lkv)?,
                GradientMode::Accumulate,
            )?;
            bv.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                None,
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut dv_ac.view_mut(lkv)?,
                GradientMode::Accumulate,
            )?;
            bb.run(
                Some(&q_tt.view(lq)?),
                Some(&k_tt.view(lkv)?),
                Some(&v_tt.view(lkv)?),
                Some(&bias_tt),
                None,
                &dy_tt.view(lq)?,
                &mut db_ac.view_mut(&lb)?,
                GradientMode::Accumulate,
            )?;

            let exp_dq: Vec<f64> = prev_q
                .iter()
                .zip(&rdq)
                .map(|(&p, &g)| p as f64 + g)
                .collect();
            let exp_dk: Vec<f64> = prev_kv
                .iter()
                .zip(&rdk)
                .map(|(&p, &g)| p as f64 + g)
                .collect();
            let exp_dv: Vec<f64> = prev_kv
                .iter()
                .zip(&rdv)
                .map(|(&p, &g)| p as f64 + g)
                .collect();
            let exp_db: Vec<f64> = prev_b
                .iter()
                .zip(&rdb)
                .map(|(&p, &g)| p as f64 + g)
                .collect();

            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dq_ac), lq),
                &exp_dq,
                atol * 2.0,
                rtol * 2.0,
                &format!("strided sdpa {vname} {dtype:?} dQ ACC"),
            );
            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dk_ac), lkv),
                &exp_dk,
                atol * 2.5,
                rtol * 2.5,
                &format!("strided sdpa {vname} {dtype:?} dK ACC"),
            );
            assert_close_f64(
                &extract_strided_f32(&to_f32_vec(&dv_ac), lkv),
                &exp_dv,
                atol * 2.5,
                rtol * 2.5,
                &format!("strided sdpa {vname} {dtype:?} dV ACC"),
            );
            assert_close_f64(
                &to_f32_vec(&db_ac),
                &exp_db,
                atol * 2.5,
                rtol * 2.5,
                &format!("strided sdpa {vname} {dtype:?} dBias ACC"),
            );
        }
    }

    // 2) Large head dims D = 64, 96 (AVX2/FMA 16-col & 8-col register-blocked tiles) and D = 136 (>128 heap scratch)
    //    with multi-tile sequence length Tq=40, Tk=72 > BC=64!
    for &hd in &[64usize, 96, 136] {
        let spec = SdpaSpec::new_masked(
            1,
            2,
            1,
            40,
            72,
            hd,
            None,
            SdpaMask::SlidingWindow {
                left: 50,
                right: Some(25),
            },
        )?;
        let q = det_f32(spec.query_shape().len(), 6200 + hd as u64, 0.4);
        let k = det_f32(spec.kv_shape().len(), 6201 + hd as u64, 0.4);
        let v = det_f32(spec.kv_shape().len(), 6202 + hd as u64, 0.4);
        let dy = det_f32(spec.query_shape().len(), 6203 + hd as u64, 0.4);
        for dtype in [DType::F32, DType::Bf16] {
            check_masked_sdpa_case(
                &format!("large_hd_{hd}"),
                spec,
                dtype,
                &q,
                &k,
                &v,
                &dy,
                None,
                None,
                None,
                |_, _, i, j| (j >= i.saturating_sub(50) && j <= i + 25).then_some(0.0),
            )?;
        }
    }
    Ok(())
}

#[test]
fn typed_tape_end_to_end_packed_rope_packed_sdpa_and_bias_sdpa() -> Result<()> {
    // End-to-end audio transformer training graph on cpu::TypedTape combining:
    //   1) Packed RoPE (`Builder::rope_with_spec` with `cu_seqlens`, dynamic `pos_offset`, Interleaved + YaRN)
    //   2) PackedCuSeqlens SDPA (`Builder::sdpa_packed`, causal + window_left=4)
    //   3) AdditiveBias SDPA (`Builder::sdpa_masked` with learnable bias parameter `[1, H, T, T]`)
    //   4) Residual combine + MSE loss + central finite-difference gradient check + SGD convergence
    let (b_n, h, hkv, t, d) = (1usize, 2usize, 2usize, 10usize, 8usize);
    let q_shape = Shape::new([b_n, h, t, d])?;
    let rope_spec = RopeSpec::new(&q_shape, 2, Some(6), 10_000.0, 0)?
        .with_layout(RopeLayout::Interleaved)
        .with_scaling(RopeScaling::Yarn {
            factor: 4.0,
            original_max_position_embeddings: 64,
            beta_fast: 16.0,
            beta_slow: 1.0,
            attention_factor: Some(1.2),
        })?
        .with_packed_segments(3)?
        .with_dynamic_pos_offset();

    for dtype in [DType::F32, DType::Bf16] {
        let mut bld = Builder::new()?;
        let q1 = bld.leaf_typed([b_n, h, t, d], dtype, true)?;
        let k1 = bld.leaf_typed([b_n, hkv, t, d], dtype, true)?;
        let v1 = bld.leaf_typed([b_n, hkv, t, d], dtype, true)?;
        let cu = bld.u32_input([4])?;
        let pos_off = bld.index_input([1])?;

        // Layer 1: Packed RoPE on Q1/K1 -> PackedCuSeqlens causal windowed SDPA
        let q1_rot = bld.rope_with_spec(q1, rope_spec.clone(), Some(cu), Some(pos_off))?;
        let k1_rot = bld.rope_with_spec(k1, rope_spec.clone(), Some(cu), Some(pos_off))?;
        let h1 = bld.sdpa_packed(q1_rot, k1_rot, v1, cu, None, true, Some(4))?;

        // Layer 2: AdditiveBias SDPA with learnable bias parameter `[1, H, T, T]`
        let k2 = bld.leaf_typed([b_n, hkv, t, d], dtype, true)?;
        let v2 = bld.leaf_typed([b_n, hkv, t, d], dtype, true)?;
        let bias = bld.leaf_typed([1, h, t, t], dtype, true)?;
        let h2 = bld.sdpa_masked(h1, k2, v2, bias, None)?;

        let combined = bld.binary(BinaryOp::Add, h1, h2)?;
        let target = bld.leaf_typed([b_n, h, t, d], dtype, false)?;
        let diff = bld.binary(BinaryOp::Sub, combined, target)?;
        let diff_f32 = if dtype == DType::F32 {
            diff
        } else {
            bld.cast(diff, DType::F32)?
        };
        let sq = bld.unary(UnaryOp::Square, diff_f32)?;
        let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let sq1 = Shared::new(make_typed(
            dtype,
            &[b_n, h, t, d],
            &det_f32(h * t * d, 7001, 0.5),
        )?)?;
        let sk1 = Shared::new(make_typed(
            dtype,
            &[b_n, hkv, t, d],
            &det_f32(hkv * t * d, 7002, 0.5),
        )?)?;
        let sv1 = Shared::new(make_typed(
            dtype,
            &[b_n, hkv, t, d],
            &det_f32(hkv * t * d, 7003, 0.5),
        )?)?;
        let sk2 = Shared::new(make_typed(
            dtype,
            &[b_n, hkv, t, d],
            &det_f32(hkv * t * d, 7004, 0.5),
        )?)?;
        let sv2 = Shared::new(make_typed(
            dtype,
            &[b_n, hkv, t, d],
            &det_f32(hkv * t * d, 7005, 0.5),
        )?)?;
        let sbias = Shared::new(make_typed(
            dtype,
            &[1, h, t, t],
            &det_f32(h * t * t, 7006, 0.4),
        )?)?;
        let stgt = Shared::new(make_typed(
            dtype,
            &[b_n, h, t, d],
            &det_f32(h * t * d, 7007, 0.5),
        )?)?;
        // 2 active segments [0..4), [4..8), padded tail [8..10)
        let scu = Shared::new(TypedTensor::U32(U32Tensor::from_vec(
            [4],
            vec![0, 4, 8, u32::MAX],
        )?))?;
        let soff = Shared::new(TypedTensor::I64(IndexTensor::from_vec([1], vec![3i64])?))?;

        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(q1, sq1.clone()),
                Binding::new(k1, sk1.clone()),
                Binding::new(v1, sv1.clone()),
                Binding::new(cu, scu),
                Binding::new(pos_off, soff),
                Binding::new(k2, sk2.clone()),
                Binding::new(v2, sv2.clone()),
                Binding::new(bias, sbias.clone()),
                Binding::new(target, stgt),
            ],
        )?;

        tape.forward()?;
        let l0 = tape.output(loss)?.storage().as_f32()?.data()[0];
        assert!(l0.is_finite());
        tape.backward_scalar(GradientMode::Overwrite)?;

        let gq1 = to_f32_vec(tape.gradient(q1)?.unwrap());
        let gk1 = to_f32_vec(tape.gradient(k1)?.unwrap());
        let gv1 = to_f32_vec(tape.gradient(v1)?.unwrap());
        let gbias = to_f32_vec(tape.gradient(bias)?.unwrap());
        assert_all_finite(&gq1, "e2e gq1");
        assert_all_finite(&gk1, "e2e gk1");
        assert_all_finite(&gv1, "e2e gv1");
        assert_all_finite(&gbias, "e2e gbias");
        // Learnable bias parameter MUST receive non-zero gradient!
        assert!(
            gbias.iter().any(|&v| v.abs() > 1e-4),
            "e2e {dtype:?} bias parameter received zero gradient"
        );
        // Padded tail tokens 8..10 in q1/k1/v1 flow ONLY through packed RoPE + packed SDPA -> exact 0.0 gradient!
        for hi in 0..h {
            for ti in 8..10 {
                let off = (hi * t + ti) * d;
                assert_exact_zero(&gq1[off..off + d], &format!("e2e {dtype:?} pad gq1"));
                assert_exact_zero(&gk1[off..off + d], &format!("e2e {dtype:?} pad gk1"));
                assert_exact_zero(&gv1[off..off + d], &format!("e2e {dtype:?} pad gv1"));
            }
        }

        // Full central finite-difference gradient check on F32 for q1, k1, v1, k2, v2, and bias!
        if dtype == DType::F32 {
            let eps = 1e-3f32;
            let checks: &[(&str, &Shared<TypedTensor>, &[f32])] = &[
                ("q1", &sq1, &gq1),
                ("k1", &sk1, &gk1),
                ("v1", &sv1, &gv1),
                ("bias", &sbias, &gbias),
            ];
            for &(pname, shared, grad) in checks {
                for idx in (0..grad.len()).step_by(11) {
                    let orig = shared.read()?.as_f32()?.data()[idx];
                    shared.write()?.as_f32_mut()?.data_mut()[idx] = orig + eps;
                    tape.forward()?;
                    let lp = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
                    shared.write()?.as_f32_mut()?.data_mut()[idx] = orig - eps;
                    tape.forward()?;
                    let lm = tape.output(loss)?.storage().as_f32()?.data()[0] as f64;
                    shared.write()?.as_f32_mut()?.data_mut()[idx] = orig;
                    let fd = (lp - lm) / (2.0 * eps as f64);
                    assert!(
                        (grad[idx] as f64 - fd).abs() < 2e-3,
                        "e2e FD {pname}[{idx}]: got={} fd={fd}",
                        grad[idx]
                    );
                }
            }
        }

        // 5 SGD steps must reduce loss cleanly.
        let params = [q1, k1, v1, k2, v2, bias];
        for _ in 0..5 {
            tape.forward()?;
            tape.backward_scalar(GradientMode::Overwrite)?;
            tape.sgd(&params, 0.5)?;
        }
        tape.forward()?;
        let l5 = tape.output(loss)?.storage().as_f32()?.data()[0];
        assert!(
            l5 < l0,
            "e2e {dtype:?} TypedTape loss did not decrease: l0={l0} l5={l5}"
        );
    }
    Ok(())
}

// ============================================================================
// 4. Fast Miri smoke test exercising all unsafe/view/packed/bool/bias/TypedTape paths
// ============================================================================

#[test]
fn miri_b3_rope_and_masked_sdpa_smoke() -> Result<()> {
    // 1) StepControlBlock ABI
    assert_eq!(std::mem::size_of::<StepControlBlock>(), 64);
    assert_eq!(std::mem::align_of::<StepControlBlock>(), 64);
    let ctrl = StepControlBlock::new()
        .with_pos_offset(3)
        .with_packed_segments(2, 4);

    // 2) RoPE: F32 RopePlan/Backward + TypedRopePlan/Backward (F32/Bf16/F16),
    //    HalfSplit & Interleaved, YaRN, strided inner view, packed cu_seqlens (U32 & I64), dynamic pos_offset.
    let rope_shape = Shape::new([1, 2, 5, 6])?;
    let l_contig = Layout::contiguous([1, 2, 5, 6])?;
    let l_strided = Layout::contiguous([1, 2, 5, 12])?.slice(3, 0, 6, 2)?;
    let r_spec = RopeSpec::new(&rope_shape, 2, Some(4), 10_000.0, 1)?
        .with_layout(RopeLayout::Interleaved)
        .with_scaling(RopeScaling::Yarn {
            factor: 2.0,
            original_max_position_embeddings: 32,
            beta_fast: 16.0,
            beta_slow: 1.0,
            attention_factor: Some(1.15),
        })?
        .with_packed_segments(2)?
        .with_dynamic_pos_offset();

    let x_f32 = Tensor::from_vec([1, 2, 5, 12], det_f32(120, 9001, 0.5))?;
    let mut y_f32 = Tensor::zeros([1, 2, 5, 12])?;
    RopePlan::new(&r_spec, &l_strided, &l_strided)?
        .run(&x_f32.view(&l_strided)?, &mut y_f32.view_mut(&l_strided)?)?;
    let mut dx_f32 = Tensor::zeros([1, 2, 5, 12])?;
    RopeBackward::new(&r_spec, &l_strided, &l_strided)?.run(
        &y_f32.view(&l_strided)?,
        &mut dx_f32.view_mut(&l_strided)?,
        GradientMode::Accumulate,
    )?;

    let cu_u32 = TypedTensor::U32(U32Tensor::from_vec([3], vec![0u32, 2, u32::MAX])?);
    let cu_i64 = TypedTensor::I64(IndexTensor::from_vec([3], vec![0i64, 2, 4])?);
    let off_i64 = TypedTensor::I64(IndexTensor::from_vec([1], vec![2i64])?);
    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let x_tt = make_typed(dtype, &[1, 2, 5, 6], &det_f32(60, 9002, 0.5))?;
        let mut y_tt = TypedTensor::zeros(dtype, [1, 2, 5, 6])?;
        let mut dx_tt = TypedTensor::zeros(dtype, [1, 2, 5, 6])?;
        let tf = TypedRopePlan::new(&r_spec, dtype, &l_contig, &l_contig)?;
        let tb = TypedRopeBackward::new(&r_spec, dtype, &l_contig, &l_contig, true, true)?;
        tf.run(
            &x_tt.view(&l_contig)?,
            Some(&cu_u32),
            Some(&off_i64),
            Some(&ctrl),
            &mut y_tt.view_mut(&l_contig)?,
        )?;
        tb.run(
            &y_tt.view(&l_contig)?,
            Some(&cu_i64),
            Some(&off_i64),
            Some(&ctrl),
            &mut dx_tt.view_mut(&l_contig)?,
            GradientMode::Overwrite,
        )?;
        assert_all_finite(&to_f32_vec(&y_tt), "miri rope y");
        assert_all_finite(&to_f32_vec(&dx_tt), "miri rope dx");
    }

    // 3) MaskedSdpaPlan / MaskedSdpaBackward across SlidingWindow, StreamingChunk, PackedCuSeqlens,
    //    BoolMask (with all-False row), AdditiveBias (with -inf row + dBias), permuted views, F32/Bf16/F16.
    let (h, hkv, t, d) = (2usize, 1usize, 5usize, 4usize);
    let l_perm_q = Layout::contiguous([1, t, h, d])?.permute(&[0, 2, 1, 3])?;
    let l_perm_kv = Layout::contiguous([1, t, hkv, d])?.permute(&[0, 2, 1, 3])?;
    let l_b2 = Layout::contiguous([t, t])?;

    let q_p = make_typed(DType::Bf16, &[1, t, h, d], &det_f32(t * h * d, 9010, 0.5))?;
    let k_p = make_typed(
        DType::Bf16,
        &[1, t, hkv, d],
        &det_f32(t * hkv * d, 9011, 0.5),
    )?;
    let v_p = make_typed(
        DType::Bf16,
        &[1, t, hkv, d],
        &det_f32(t * hkv * d, 9012, 0.5),
    )?;
    let dy_p = make_typed(DType::Bf16, &[1, t, h, d], &det_f32(t * h * d, 9013, 0.5))?;
    let mut o_p = TypedTensor::zeros(DType::Bf16, [1, t, h, d])?;
    let mut dq_p = TypedTensor::zeros(DType::Bf16, [1, t, h, d])?;

    // Permuted BF16 SlidingWindow + StreamingChunk
    for mask in [
        SdpaMask::SlidingWindow {
            left: 2,
            right: Some(1),
        },
        SdpaMask::StreamingChunk {
            chunk_size: 2,
            left_chunks: 1,
            causal_in_chunk: true,
        },
    ] {
        let sp = SdpaSpec::new_masked(1, h, hkv, t, t, d, None, mask)?;
        MaskedSdpaPlan::new(
            sp,
            DType::Bf16,
            &l_perm_q,
            &l_perm_kv,
            &l_perm_kv,
            &l_perm_q,
        )?
        .run(
            &q_p.view(&l_perm_q)?,
            &k_p.view(&l_perm_kv)?,
            &v_p.view(&l_perm_kv)?,
            None,
            None,
            &mut o_p.view_mut(&l_perm_q)?,
        )?;
        MaskedSdpaBackward::new(
            SdpaOperand::Query,
            sp,
            DType::Bf16,
            &l_perm_q,
            &l_perm_kv,
            &l_perm_kv,
            &l_perm_q,
            &l_perm_q,
        )?
        .run(
            Some(&q_p.view(&l_perm_q)?),
            Some(&k_p.view(&l_perm_kv)?),
            Some(&v_p.view(&l_perm_kv)?),
            None,
            None,
            &dy_p.view(&l_perm_q)?,
            &mut dq_p.view_mut(&l_perm_q)?,
            GradientMode::Overwrite,
        )?;
    }

    // F16 PackedCuSeqlens + F32 BoolMask (all-False row 2) + F32 AdditiveBias (-inf row 1 + dBias Overwrite/Accumulate)
    let lq_c = Layout::contiguous([1, h, t, d])?;
    let lkv_c = Layout::contiguous([1, hkv, t, d])?;
    let q_f16 = make_typed(DType::F16, &[1, h, t, d], &det_f32(h * t * d, 9020, 0.5))?;
    let k_f16 = make_typed(
        DType::F16,
        &[1, hkv, t, d],
        &det_f32(hkv * t * d, 9021, 0.5),
    )?;
    let v_f16 = make_typed(
        DType::F16,
        &[1, hkv, t, d],
        &det_f32(hkv * t * d, 9022, 0.5),
    )?;
    let mut o_f16 = TypedTensor::zeros(DType::F16, [1, h, t, d])?;
    let p_spec = SdpaSpec::new_masked(
        1,
        h,
        hkv,
        t,
        t,
        d,
        None,
        SdpaMask::PackedCuSeqlens {
            max_segments: 2,
            is_causal: true,
            window_left: Some(2),
        },
    )?;
    MaskedSdpaPlan::new(p_spec, DType::F16, &lq_c, &lkv_c, &lkv_c, &lq_c)?.run(
        &q_f16.view(&lq_c)?,
        &k_f16.view(&lkv_c)?,
        &v_f16.view(&lkv_c)?,
        Some(&cu_u32),
        Some(&ctrl),
        &mut o_f16.view_mut(&lq_c)?,
    )?;
    assert_all_finite(&to_f32_vec(&o_f16), "miri packed f16 O");

    let q_f = make_typed(DType::F32, &[1, h, t, d], &det_f32(h * t * d, 9030, 0.5))?;
    let k_f = make_typed(
        DType::F32,
        &[1, hkv, t, d],
        &det_f32(hkv * t * d, 9031, 0.5),
    )?;
    let v_f = make_typed(
        DType::F32,
        &[1, hkv, t, d],
        &det_f32(hkv * t * d, 9032, 0.5),
    )?;
    let dy_f = make_typed(DType::F32, &[1, h, t, d], &det_f32(h * t * d, 9033, 0.5))?;
    let mut o_f = TypedTensor::zeros(DType::F32, [1, h, t, d])?;
    let mut dq_f = TypedTensor::zeros(DType::F32, [1, h, t, d])?;
    let mut dk_f = TypedTensor::zeros(DType::F32, [1, hkv, t, d])?;
    let mut dv_f = TypedTensor::zeros(DType::F32, [1, hkv, t, d])?;

    let mut bmask = vec![true; t * t];
    for j in 0..t {
        bmask[2 * t + j] = false;
    }
    let bm_tt = TypedTensor::Bool(BoolTensor::from_vec([t, t], bmask)?);
    let bm_spec = SdpaSpec::new_masked(
        1,
        h,
        hkv,
        t,
        t,
        d,
        None,
        SdpaMask::BoolMask {
            mask_batch: 1,
            mask_heads: 1,
        },
    )?;
    MaskedSdpaPlan::new(bm_spec, DType::F32, &lq_c, &lkv_c, &lkv_c, &lq_c)?.run(
        &q_f.view(&lq_c)?,
        &k_f.view(&lkv_c)?,
        &v_f.view(&lkv_c)?,
        Some(&bm_tt),
        None,
        &mut o_f.view_mut(&lq_c)?,
    )?;
    MaskedSdpaBackward::new(
        SdpaOperand::Query,
        bm_spec,
        DType::F32,
        &lq_c,
        &lkv_c,
        &lkv_c,
        &lq_c,
        &lq_c,
    )?
    .run(
        Some(&q_f.view(&lq_c)?),
        Some(&k_f.view(&lkv_c)?),
        Some(&v_f.view(&lkv_c)?),
        Some(&bm_tt),
        None,
        &dy_f.view(&lq_c)?,
        &mut dq_f.view_mut(&lq_c)?,
        GradientMode::Overwrite,
    )?;
    assert_exact_zero(&to_f32_vec(&o_f)[2 * d..3 * d], "miri bool all-False O");
    assert_exact_zero(&to_f32_vec(&dq_f)[2 * d..3 * d], "miri bool all-False dQ");

    let mut bias_v = det_f32(t * t, 9040, 0.4);
    for j in 0..t {
        bias_v[t + j] = f32::NEG_INFINITY;
    }
    let bias_tt = TypedTensor::F32(Tensor::from_vec([t, t], bias_v)?);
    let ab_spec = SdpaSpec::new_masked(
        1,
        h,
        hkv,
        t,
        t,
        d,
        None,
        SdpaMask::AdditiveBias {
            mask_batch: 1,
            mask_heads: 1,
            bias_dtype: DType::F32,
        },
    )?;
    let mut db_f = TypedTensor::zeros(DType::F32, [t, t])?;
    MaskedSdpaPlan::new(ab_spec, DType::F32, &lq_c, &lkv_c, &lkv_c, &lq_c)?.run(
        &q_f.view(&lq_c)?,
        &k_f.view(&lkv_c)?,
        &v_f.view(&lkv_c)?,
        Some(&bias_tt),
        None,
        &mut o_f.view_mut(&lq_c)?,
    )?;
    MaskedSdpaBackward::new(
        SdpaOperand::Key,
        ab_spec,
        DType::F32,
        &lq_c,
        &lkv_c,
        &lkv_c,
        &lq_c,
        &lkv_c,
    )?
    .run(
        Some(&q_f.view(&lq_c)?),
        Some(&k_f.view(&lkv_c)?),
        Some(&v_f.view(&lkv_c)?),
        Some(&bias_tt),
        None,
        &dy_f.view(&lq_c)?,
        &mut dk_f.view_mut(&lkv_c)?,
        GradientMode::Overwrite,
    )?;
    MaskedSdpaBackward::new(
        SdpaOperand::Value,
        ab_spec,
        DType::F32,
        &lq_c,
        &lkv_c,
        &lkv_c,
        &lq_c,
        &lkv_c,
    )?
    .run(
        Some(&q_f.view(&lq_c)?),
        Some(&k_f.view(&lkv_c)?),
        None,
        Some(&bias_tt),
        None,
        &dy_f.view(&lq_c)?,
        &mut dv_f.view_mut(&lkv_c)?,
        GradientMode::Overwrite,
    )?;
    let bb = MaskedSdpaBackward::new(
        SdpaOperand::Bias,
        ab_spec,
        DType::F32,
        &lq_c,
        &lkv_c,
        &lkv_c,
        &lq_c,
        &l_b2,
    )?;
    bb.run(
        Some(&q_f.view(&lq_c)?),
        Some(&k_f.view(&lkv_c)?),
        Some(&v_f.view(&lkv_c)?),
        Some(&bias_tt),
        None,
        &dy_f.view(&lq_c)?,
        &mut db_f.view_mut(&l_b2)?,
        GradientMode::Overwrite,
    )?;
    bb.run(
        Some(&q_f.view(&lq_c)?),
        Some(&k_f.view(&lkv_c)?),
        Some(&v_f.view(&lkv_c)?),
        Some(&bias_tt),
        None,
        &dy_f.view(&lq_c)?,
        &mut db_f.view_mut(&l_b2)?,
        GradientMode::Accumulate,
    )?;
    assert_all_finite(&to_f32_vec(&db_f), "miri dBias");

    // 4) Compact TypedTape combining packed RoPE + packed SDPA + BoolMask SDPA + AdditiveBias SDPA
    let mut bld = Builder::new()?;
    let qt = bld.leaf_typed([1, 2, 4, 4], DType::F32, true)?;
    let kt = bld.leaf_typed([1, 2, 4, 4], DType::F32, true)?;
    let vt = bld.leaf_typed([1, 2, 4, 4], DType::F32, true)?;
    let cu_l = bld.u32_input([3])?;
    let off_l = bld.index_input([1])?;
    let bm_l = bld.mask_input([4, 4])?;
    let ab_l = bld.leaf_typed([4, 4], DType::F32, true)?;
    let r_sp = RopeSpec::new(&Shape::new([1, 2, 4, 4])?, 2, Some(4), 10_000.0, 0)?
        .with_packed_segments(2)?
        .with_dynamic_pos_offset();
    let qr = bld.rope_with_spec(qt, r_sp.clone(), Some(cu_l), Some(off_l))?;
    let kr = bld.rope_with_spec(kt, r_sp, Some(cu_l), Some(off_l))?;
    let s1 = bld.sdpa_packed(qr, kr, vt, cu_l, None, true, None)?;
    let s2 = bld.sdpa_masked(s1, kt, vt, bm_l, None)?;
    let s3 = bld.sdpa_masked(s2, kt, vt, ab_l, None)?;
    let sq = bld.unary(UnaryOp::Square, s3)?;
    let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
    let prog = bld.finish(&[loss])?;

    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(
                qt,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 4, 4],
                    &det_f32(32, 9101, 0.4),
                )?)?,
            ),
            Binding::new(
                kt,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 4, 4],
                    &det_f32(32, 9102, 0.4),
                )?)?,
            ),
            Binding::new(
                vt,
                Shared::new(make_typed(
                    DType::F32,
                    &[1, 2, 4, 4],
                    &det_f32(32, 9103, 0.4),
                )?)?,
            ),
            Binding::new(
                cu_l,
                Shared::new(TypedTensor::U32(U32Tensor::from_vec([3], vec![0, 2, 4])?))?,
            ),
            Binding::new(
                off_l,
                Shared::new(TypedTensor::I64(IndexTensor::from_vec([1], vec![1])?))?,
            ),
            Binding::new(
                bm_l,
                Shared::new(TypedTensor::Bool(BoolTensor::from_vec(
                    [4, 4],
                    vec![true; 16],
                )?))?,
            ),
            Binding::new(
                ab_l,
                Shared::new(make_typed(DType::F32, &[4, 4], &det_f32(16, 9104, 0.3))?)?,
            ),
        ],
    )?;
    tape.forward()?;
    let l0 = tape.output(loss)?.storage().as_f32()?.data()[0];
    tape.backward_scalar(GradientMode::Overwrite)?;
    tape.sgd(&[qt, kt, vt, ab_l], 0.1)?;
    tape.forward()?;
    let l1 = tape.output(loss)?.storage().as_f32()?.data()[0];
    assert!(l0.is_finite() && l1.is_finite());
    Ok(())
}
