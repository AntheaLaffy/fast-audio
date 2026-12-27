use fast_audio::{
    AdamWConfig, Bf16Tensor, BinaryOp, CastSpec, Checkpoint, DType, F16Tensor, GradientMode,
    Layout, NormKind, NormSpec, ReduceOp, Shape, Shared, Tensor, TypedTensor, TypedView,
    TypedViewMut,
    autograd::{Binding, Builder, Seed},
    bf16_to_f32,
    cpu::{AdamW, CastBackward, Cpu, TypedTape},
    f32_to_bf16,
};

fn ref_layer_norm_f64(x: &[f64], groups: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut y = vec![0.0; groups * d];
    for g in 0..groups {
        let base = g * d;
        let mean: f64 = x[base..base + d].iter().sum::<f64>() / d as f64;
        let var: f64 = x[base..base + d]
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / d as f64;
        let rstd = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            y[base + i] = (x[base + i] - mean) * rstd;
        }
    }
    y
}

fn ref_layer_norm_bwd_f64(x: &[f64], dy: &[f64], groups: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut dx = vec![0.0; groups * d];
    let inv_d = 1.0 / d as f64;
    for g in 0..groups {
        let base = g * d;
        let mean: f64 = x[base..base + d].iter().sum::<f64>() * inv_d;
        let var: f64 = x[base..base + d]
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            * inv_d;
        let rstd = 1.0 / (var + eps).sqrt();
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        for i in 0..d {
            let norm = (x[base + i] - mean) * rstd;
            s1 += dy[base + i];
            s2 += dy[base + i] * norm;
        }
        s1 *= inv_d;
        s2 *= inv_d;
        for i in 0..d {
            let norm = (x[base + i] - mean) * rstd;
            dx[base + i] = rstd * (dy[base + i] - s1 - norm * s2);
        }
    }
    dx
}

fn ref_rms_norm_bwd_f64(x: &[f64], dy: &[f64], groups: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut dx = vec![0.0; groups * d];
    let inv_d = 1.0 / d as f64;
    for g in 0..groups {
        let base = g * d;
        let sq: f64 = x[base..base + d].iter().map(|&v| v * v).sum::<f64>() * inv_d;
        let rstd = 1.0 / (sq + eps).sqrt();
        let mut s2 = 0.0;
        for i in 0..d {
            s2 += dy[base + i] * (x[base + i] * rstd);
        }
        s2 *= inv_d;
        for i in 0..d {
            let norm = x[base + i] * rstd;
            dx[base + i] = rstd * (dy[base + i] - norm * s2);
        }
    }
    dx
}

#[test]
fn cpu_typed_adamw_mixed_precision_clipping_dynamic_lr_and_checkpoint() {
    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([2, 3], DType::Bf16, false).unwrap();
    let w_bf16 = b.leaf_typed([3, 4], DType::Bf16, true).unwrap();
    let w_f16 = b.leaf_typed([4, 2], DType::F16, true).unwrap();
    let bias_f32 = b.leaf_typed([2, 2], DType::F32, true).unwrap();

    let h1 = b.matmul(x, w_bf16).unwrap();
    let h1_f16 = b.cast(h1, DType::F16).unwrap();
    let h2 = b.matmul(h1_f16, w_f16).unwrap();
    let h2_f32 = b.cast(h2, DType::F32).unwrap();
    let sum = b.binary(BinaryOp::Add, h2_f32, bias_f32).unwrap();
    let sq = b.binary(BinaryOp::Mul, sum, sum).unwrap();
    let loss = b.reduce(ReduceOp::Sum, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let x_val = Bf16Tensor::from_f32(
        &Tensor::from_vec([2, 3], vec![0.5, -1.25, 0.75, -0.5, 1.0, 0.25]).unwrap(),
    )
    .unwrap();
    let w1_f32 =
        Tensor::from_vec([3, 4], (0..12).map(|i| ((i as f32) - 5.5) * 0.1).collect()).unwrap();
    let w2_f32 =
        Tensor::from_vec([4, 2], (0..8).map(|i| ((i as f32) - 3.5) * 0.15).collect()).unwrap();
    let b32_init = Tensor::from_vec([2, 2], vec![0.2, -0.3, 0.1, -0.15]).unwrap();

    let x_shared = Shared::new(TypedTensor::Bf16(x_val)).unwrap();
    let w1_shared = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&w1_f32).unwrap())).unwrap();
    let w2_shared = Shared::new(TypedTensor::F16(F16Tensor::from_f32(&w2_f32).unwrap())).unwrap();
    let b32_shared = Shared::new(TypedTensor::F32(b32_init)).unwrap();

    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, x_shared),
            Binding::new(w_bf16, w1_shared.clone()),
            Binding::new(w_f16, w2_shared.clone()),
            Binding::new(bias_f32, b32_shared.clone()),
        ],
    )
    .unwrap();

    let cfg = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.99,
        eps: 1e-7,
        weight_decay: 0.02,
        max_grad_norm: Some(0.5),
    };
    let leaves = [w_bf16, w_f16, bias_f32];
    let mut opt = AdamW::for_program(&prog, &leaves, cfg).unwrap();
    assert_eq!(opt.dtypes(), &[DType::Bf16, DType::F16, DType::F32]);
    // 2*f32 moments for all 3 + 1*f32 master for Bf16 & F16 only (none for F32 leaf).
    assert_eq!(opt.state_bytes(), (12 + 8 + 4) * 8 + (12 + 8) * 4);
    assert!(opt.master_weight(bias_f32).unwrap().is_none());

    // Strict-FP32 `apply_slices` must reject mixed-precision optimizers.
    let mut dummy_t = Tensor::zeros([3, 4]).unwrap();
    let dummy_g = Tensor::zeros([3, 4]).unwrap();
    assert!(
        opt.apply_slices(
            &mut [
                &mut dummy_t,
                &mut Tensor::zeros([4, 2]).unwrap(),
                &mut Tensor::zeros([2, 2]).unwrap()
            ],
            &[
                &dummy_g,
                &Tensor::zeros([4, 2]).unwrap(),
                &Tensor::zeros([2, 2]).unwrap()
            ],
        )
        .is_err()
    );

    tape.step_scalar_adamw(&mut opt).unwrap();
    assert_eq!(opt.step_count(), 1);
    tape.forward().unwrap();
    let loss1 = tape
        .output(loss)
        .unwrap()
        .storage()
        .to_f32()
        .unwrap()
        .data()[0];

    // Dynamic LR change + multi-step convergence check.
    opt.set_lr(5e-3).unwrap();
    for _ in 0..4 {
        tape.step_scalar_adamw(&mut opt).unwrap();
    }
    assert_eq!(opt.step_count(), 5);
    tape.forward().unwrap();
    let loss5 = tape
        .output(loss)
        .unwrap()
        .storage()
        .to_f32()
        .unwrap()
        .data()[0];
    assert!(
        loss5 < loss1,
        "expected loss to decrease: {loss1} -> {loss5}"
    );

    let master_w1 = opt.master_weight(w_bf16).unwrap().unwrap().clone();
    let master_w2 = opt.master_weight(w_f16).unwrap().unwrap().clone();
    let w1_mirror = w1_shared.read().unwrap().as_bf16().unwrap().clone();
    for (&m, &bits) in master_w1.data().iter().zip(w1_mirror.bits()) {
        assert_eq!(bits, f32_to_bf16(m));
    }

    let ckpt = Checkpoint::from_cpu_typed_state(
        &[
            ("w_bf16", &w1_shared),
            ("w_f16", &w2_shared),
            ("bias_f32", &b32_shared),
        ],
        Some((
            &opt,
            &[("w_bf16", w_bf16), ("w_f16", w_f16), ("bias_f32", bias_f32)],
        )),
    )
    .unwrap();
    assert_eq!(ckpt.param("w_bf16").unwrap().data(), master_w1.data());
    assert_eq!(ckpt.param("w_f16").unwrap().data(), master_w2.data());

    let encoded = ckpt.to_bytes().unwrap();
    let decoded = Checkpoint::from_bytes(&encoded).unwrap();

    // Atomic error check on shape mismatch before overwriting state.
    let bad_shape = Shared::new(TypedTensor::Bf16(Bf16Tensor::zeros([2, 2]).unwrap())).unwrap();
    assert!(
        decoded
            .restore_cpu_typed_state(
                &[
                    ("w_bf16", &bad_shape),
                    ("w_f16", &w2_shared),
                    ("bias_f32", &b32_shared),
                ],
                Some((
                    &mut opt,
                    &[("w_bf16", w_bf16), ("w_f16", w_f16), ("bias_f32", bias_f32)],
                )),
            )
            .is_err()
    );
    assert_eq!(opt.step_count(), 5);

    tape.step_scalar_adamw(&mut opt).unwrap();
    assert_eq!(opt.step_count(), 6);
    decoded
        .restore_cpu_typed_state(
            &[
                ("w_bf16", &w1_shared),
                ("w_f16", &w2_shared),
                ("bias_f32", &b32_shared),
            ],
            Some((
                &mut opt,
                &[("w_bf16", w_bf16), ("w_f16", w_f16), ("bias_f32", bias_f32)],
            )),
        )
        .unwrap();
    assert_eq!(opt.step_count(), 5);
    assert_eq!(opt.config().lr, 5e-3);
    assert_eq!(
        opt.master_weight(w_bf16).unwrap().unwrap().data(),
        master_w1.data()
    );
    assert_eq!(
        opt.master_weight(w_f16).unwrap().unwrap().data(),
        master_w2.data()
    );
    assert_eq!(
        w1_shared.read().unwrap().as_bf16().unwrap().bits(),
        w1_mirror.bits()
    );
}

#[test]
fn cast_avx2_accumulate_and_bf16_sgd_bit_exact_parity() {
    let base_f32 = [
        -0.0_f32,
        0.0,
        1.0,
        -2.5,
        0.125,
        f32::from_bits(0x3f80_8000), // exact tie to even
        f32::from_bits(0x3f81_8000), // exact tie to odd
        f32::from_bits(0x0000_0001), // min subnormal
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234), // quiet NaN payload
        std::f32::consts::PI,
    ];

    for &len in &[0usize, 1, 7, 15, 16, 17, 33, 65] {
        let src_vals: Vec<f32> = (0..len).map(|i| base_f32[i % base_f32.len()]).collect();
        let init_vals: Vec<f32> = (0..len)
            .map(|i| {
                let x = ((i as f32) - (len as f32) * 0.5) * 0.05;
                if i % 11 == 5 { -x } else { x }
            })
            .collect();

        // 1. CastBackward (Accumulate): F32 upstream -> Bf16 grad
        let l = Layout::contiguous([len]).unwrap();
        let bwd_f32_to_bf16 =
            CastBackward::new(CastSpec::new(DType::Bf16, DType::F32).unwrap(), &l, &l).unwrap();
        let up_f32 = Tensor::from_vec([len], src_vals.clone()).unwrap();
        let mut dst_bf16 =
            Bf16Tensor::from_f32(&Tensor::from_vec([len], init_vals.clone()).unwrap()).unwrap();
        let mut ref_bf16_bits = dst_bf16.bits().to_vec();
        for (o, &s) in ref_bf16_bits.iter_mut().zip(&src_vals) {
            *o = f32_to_bf16(bf16_to_f32(*o) + s);
        }
        bwd_f32_to_bf16
            .run(
                &TypedView::F32(up_f32.view(&l).unwrap()),
                &mut TypedViewMut::Bf16(dst_bf16.view_mut(&l).unwrap()),
                GradientMode::Accumulate,
            )
            .unwrap();
        for (&got, &exp) in dst_bf16.bits().iter().zip(&ref_bf16_bits) {
            let both_nan = bf16_to_f32(got).is_nan() && bf16_to_f32(exp).is_nan();
            assert!(
                got == exp || both_nan,
                "F32->Bf16 len={len}: got {got:#x}, exp {exp:#x}"
            );
        }

        // 2. CastBackward (Accumulate): Bf16 -> Bf16
        let bwd_bf16_to_bf16 =
            CastBackward::new(CastSpec::new(DType::Bf16, DType::Bf16).unwrap(), &l, &l).unwrap();
        let up_bf16 = Bf16Tensor::from_f32(&up_f32).unwrap();
        let mut dst_bf16_2 =
            Bf16Tensor::from_f32(&Tensor::from_vec([len], init_vals.clone()).unwrap()).unwrap();
        let mut ref_bf16_2 = dst_bf16_2.bits().to_vec();
        for (o, &s) in ref_bf16_2.iter_mut().zip(up_bf16.bits()) {
            *o = f32_to_bf16(bf16_to_f32(*o) + bf16_to_f32(s));
        }
        bwd_bf16_to_bf16
            .run(
                &TypedView::Bf16(up_bf16.view(&l).unwrap()),
                &mut TypedViewMut::Bf16(dst_bf16_2.view_mut(&l).unwrap()),
                GradientMode::Accumulate,
            )
            .unwrap();
        for (&got, &exp) in dst_bf16_2.bits().iter().zip(&ref_bf16_2) {
            let both_nan = bf16_to_f32(got).is_nan() && bf16_to_f32(exp).is_nan();
            assert!(
                got == exp || both_nan,
                "Bf16->Bf16 len={len}: got {got:#x}, exp {exp:#x}"
            );
        }

        // 3. CastBackward (Accumulate): Bf16 -> F32
        let bwd_bf16_to_f32 =
            CastBackward::new(CastSpec::new(DType::F32, DType::Bf16).unwrap(), &l, &l).unwrap();
        let mut dst_f32 = Tensor::from_vec([len], init_vals.clone()).unwrap();
        let mut ref_f32 = dst_f32.data().to_vec();
        for (o, &s) in ref_f32.iter_mut().zip(up_bf16.bits()) {
            *o += bf16_to_f32(s);
        }
        bwd_bf16_to_f32
            .run(
                &TypedView::Bf16(up_bf16.view(&l).unwrap()),
                &mut TypedViewMut::F32(dst_f32.view_mut(&l).unwrap()),
                GradientMode::Accumulate,
            )
            .unwrap();
        for (&got, &exp) in dst_f32.data().iter().zip(&ref_f32) {
            let both_nan = got.is_nan() && exp.is_nan();
            assert!(
                got.to_bits() == exp.to_bits() || both_nan,
                "Bf16->F32 len={len}: got {got}, exp {exp}"
            );
        }
    }

    // 4. TypedHost BF16 SGD bit-exact parity across odd + >=16 lengths via TypedTape::step_scalar.
    let mut b = Builder::new().unwrap();
    let p = b.leaf_typed([37], DType::Bf16, true).unwrap();
    let p2 = b.binary(BinaryOp::Mul, p, p).unwrap();
    let loss = b.reduce(ReduceOp::Sum, p2, &[0], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let p_init_vals: Vec<f32> = (0..37).map(|i| ((i as f32) - 18.0) * 0.125).collect();
    let p_bf16_init = Bf16Tensor::from_f32(&Tensor::from_vec([37], p_init_vals).unwrap()).unwrap();
    let p_shared = Shared::new(TypedTensor::Bf16(p_bf16_init.clone())).unwrap();
    let mut tape =
        TypedTape::new(Cpu::Reference, &prog, &[Binding::new(p, p_shared.clone())]).unwrap();

    let lr = 0.05f32;
    tape.forward().unwrap();
    tape.backward_scalar(GradientMode::Overwrite).unwrap();
    tape.sgd(&[p], lr).unwrap();
    let updated = p_shared.read().unwrap().as_bf16().unwrap().clone();
    for (idx, (&orig_b, &got_b)) in p_bf16_init.bits().iter().zip(updated.bits()).enumerate() {
        let g_b = f32_to_bf16(bf16_to_f32(orig_b) * 2.0);
        let exp_b = f32_to_bf16(bf16_to_f32(orig_b) - lr * bf16_to_f32(g_b));
        assert_eq!(got_b, exp_b, "BF16 SGD mismatch at index {idx}");
    }
}

#[test]
fn bf16_norm_direct_layer_and_rms_overwrite_and_accumulate() {
    for is_rms in [false, true] {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 3, 19], DType::Bf16, true).unwrap();
        let norm_shape = Shape::new([2, 3, 19]).unwrap();
        let norm_spec = if is_rms {
            NormSpec::new(NormKind::RmsNorm, &norm_shape, 1, 1e-5).unwrap()
        } else {
            NormSpec::new(NormKind::LayerNorm, &norm_shape, 1, 1e-5).unwrap()
        };
        let y = if is_rms {
            b.rms_norm(x, 1, 1e-5).unwrap()
        } else {
            b.layer_norm(x, 1, 1e-5).unwrap()
        };
        let prog = b.finish(&[y]).unwrap();

        let x_f32 = Tensor::from_vec(
            [2, 3, 19],
            (0..114)
                .map(|i| (((i * 17 % 41) as f32) - 20.0) * 0.1)
                .collect(),
        )
        .unwrap();
        let x_bf16 = Bf16Tensor::from_f32(&x_f32).unwrap();
        let x_shared = Shared::new(TypedTensor::Bf16(x_bf16.clone())).unwrap();

        let dy_f32 = Tensor::from_vec(
            [2, 3, 19],
            (0..114)
                .map(|i| (((i * 13 % 29) as f32) - 14.0) * 0.08)
                .collect(),
        )
        .unwrap();
        let dy_bf16 = TypedTensor::Bf16(Bf16Tensor::from_f32(&dy_f32).unwrap());
        let seed_layout = Layout::contiguous([2, 3, 19]).unwrap();

        let mut tape = TypedTape::new(Cpu::Reference, &prog, &[Binding::new(x, x_shared)]).unwrap();
        assert_eq!(norm_spec.groups(), 6);
        assert_eq!(tape.resources().operator_workspace_bytes, 0);

        tape.forward().unwrap();
        let out_f32 = tape.output(y).unwrap().storage().to_f32().unwrap();
        let x_f64: Vec<f64> = x_bf16
            .bits()
            .iter()
            .map(|&u| bf16_to_f32(u) as f64)
            .collect();
        let dy_f64: Vec<f64> = dy_bf16
            .as_bf16()
            .unwrap()
            .bits()
            .iter()
            .map(|&u| bf16_to_f32(u) as f64)
            .collect();

        let y_ref = if is_rms {
            let mut out = vec![0.0; 114];
            for g in 0..6 {
                let base = g * 19;
                let sq: f64 = x_f64[base..base + 19].iter().map(|&v| v * v).sum::<f64>() / 19.0;
                let rstd = 1.0 / (sq + 1e-5).sqrt();
                for i in 0..19 {
                    out[base + i] = x_f64[base + i] * rstd;
                }
            }
            out
        } else {
            ref_layer_norm_f64(&x_f64, 6, 19, 1e-5)
        };
        for (&got, &exp) in out_f32.data().iter().zip(&y_ref) {
            assert!(
                (got as f64 - exp).abs() <= 2e-2,
                "fwd norm mismatch (rms={is_rms}): got {got}, exp {exp}"
            );
        }

        tape.backward(
            &[Seed::new(y, &dy_bf16, &seed_layout)],
            GradientMode::Overwrite,
        )
        .unwrap();
        let dx_ref = if is_rms {
            ref_rms_norm_bwd_f64(&x_f64, &dy_f64, 6, 19, 1e-5)
        } else {
            ref_layer_norm_bwd_f64(&x_f64, &dy_f64, 6, 19, 1e-5)
        };
        let dx_ow = tape.gradient(x).unwrap().unwrap().to_f32().unwrap();
        for (&got, &exp) in dx_ow.data().iter().zip(&dx_ref) {
            assert!(
                (got as f64 - exp).abs() <= 2e-2,
                "bwd overwrite norm mismatch (rms={is_rms}): got {got}, exp {exp}"
            );
        }

        tape.backward(
            &[Seed::new(y, &dy_bf16, &seed_layout)],
            GradientMode::Accumulate,
        )
        .unwrap();
        let dx_acc = tape.gradient(x).unwrap().unwrap().to_f32().unwrap();
        for (&got, &exp) in dx_acc.data().iter().zip(&dx_ref) {
            assert!(
                (got as f64 - 2.0 * exp).abs() <= 3e-2,
                "bwd accumulate norm mismatch (rms={is_rms}): got {got}, exp {}",
                2.0 * exp
            );
        }
    }

    let _ = Shape::new([2, 3, 19]).unwrap();
}

#[cfg(feature = "onednn")]
#[test]
fn onednn_bf16_isa_detection_and_bf16_matmul_and_conv() {
    use fast_audio::{
        Conv1dSpec, Conv2dSpec,
        onednn::{
            Bf16Conv1d, Bf16Conv2d, Bf16Matmul, Bf16Support, FaOnednnMatmulDesc, TrainConvKind,
            bf16_support, effective_cpu_isa,
        },
    };

    let support = bf16_support();
    let isa_name = effective_cpu_isa();
    assert!(!isa_name.is_empty());
    assert!(support >= Bf16Support::None);

    // 1. 3D BF16 Matmul (overwrite + accumulate post-op)
    let (batch, m, k, n) = (2, 5, 7, 6);
    let a_f32 = Tensor::from_vec(
        [batch, m, k],
        (0..batch * m * k)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect(),
    )
    .unwrap();
    let b_f32 = Tensor::from_vec(
        [batch, k, n],
        (0..batch * k * n)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect(),
    )
    .unwrap();
    let a_bf16 = Bf16Tensor::from_f32(&a_f32).unwrap();
    let b_bf16 = Bf16Tensor::from_f32(&b_f32).unwrap();

    let la = Layout::contiguous([batch, m, k]).unwrap();
    let lb = Layout::contiguous([batch, k, n]).unwrap();
    let lc = Layout::contiguous([batch, m, n]).unwrap();

    let desc_ow = FaOnednnMatmulDesc::for_layouts(
        &la,
        &lb,
        &lc,
        DType::Bf16,
        DType::Bf16,
        DType::Bf16,
        false,
        2,
    )
    .unwrap()
    .unwrap();
    if let Some(mut mm_ow) = Bf16Matmul::try_new(&desc_ow).unwrap() {
        assert!(!mm_ow.implementation().is_empty());
        let mut c_bf16 = Bf16Tensor::zeros([batch, m, n]).unwrap();
        mm_ow.run_bf16(&a_bf16, &b_bf16, &mut c_bf16).unwrap();

        let desc_acc = FaOnednnMatmulDesc::for_layouts(
            &la,
            &lb,
            &lc,
            DType::Bf16,
            DType::Bf16,
            DType::Bf16,
            true,
            2,
        )
        .unwrap()
        .unwrap();
        let mut mm_acc = Bf16Matmul::try_new(&desc_acc).unwrap().unwrap();
        mm_acc.run_bf16(&a_bf16, &b_bf16, &mut c_bf16).unwrap();

        let c_got = c_bf16.to_f32().unwrap();
        let af: Vec<f64> = a_bf16
            .bits()
            .iter()
            .map(|&u| bf16_to_f32(u) as f64)
            .collect();
        let bf: Vec<f64> = b_bf16
            .bits()
            .iter()
            .map(|&u| bf16_to_f32(u) as f64)
            .collect();
        for bi in 0..batch {
            for mi in 0..m {
                for ni in 0..n {
                    let mut sum = 0.0;
                    for ki in 0..k {
                        sum += af[(bi * m + mi) * k + ki] * bf[(bi * k + ki) * n + ni];
                    }
                    let got = c_got.data()[(bi * m + mi) * n + ni] as f64;
                    assert!(
                        (got - 2.0 * sum).abs() <= 4e-2,
                        "oneDNN Bf16Matmul mismatch at ({bi},{mi},{ni}): got {got}, exp {}",
                        2.0 * sum
                    );
                }
            }
        }
    }

    // 2. Trainable Bf16Conv1d (Forward + BackwardData + BackwardWeights)
    let c1_spec = Conv1dSpec {
        batch: 2,
        in_channels: 3,
        out_channels: 4,
        input_len: 9,
        kernel: 3,
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let x1 = Bf16Tensor::from_f32(
        &Tensor::from_vec(
            [2, 3, 9],
            (0..54).map(|i| ((i as f32) - 27.0) * 0.05).collect(),
        )
        .unwrap(),
    )
    .unwrap();
    let w1 = Bf16Tensor::from_f32(
        &Tensor::from_vec(
            [4, 3, 3],
            (0..36).map(|i| ((i as f32) - 18.0) * 0.06).collect(),
        )
        .unwrap(),
    )
    .unwrap();
    let bias1 =
        Bf16Tensor::from_f32(&Tensor::from_vec([4], vec![0.1, -0.2, 0.3, -0.1]).unwrap()).unwrap();
    if let Some(mut fwd1) =
        Bf16Conv1d::try_new_conv(&c1_spec, TrainConvKind::Forward, true, 2).unwrap()
    {
        let mut y1 = Bf16Tensor::zeros([2, 4, 9]).unwrap();
        fwd1.run(&x1, &w1, Some(&bias1), &mut y1).unwrap();
        let x1_f = x1.to_f32().unwrap();
        let w1_f = w1.to_f32().unwrap();
        let b1_f = bias1.to_f32().unwrap();
        let y1_f = y1.to_f32().unwrap();
        for n_i in 0..2 {
            for oc in 0..4 {
                for ol in 0..9 {
                    let mut sum = b1_f.data()[oc] as f64;
                    for ic in 0..3 {
                        for k_i in 0..3 {
                            let il = ol as isize + k_i as isize - 1;
                            if (0..9).contains(&il) {
                                sum += (x1_f.data()[(n_i * 3 + ic) * 9 + il as usize] as f64)
                                    * (w1_f.data()[(oc * 3 + ic) * 3 + k_i] as f64);
                            }
                        }
                    }
                    let got = y1_f.data()[(n_i * 4 + oc) * 9 + ol] as f64;
                    assert!(
                        (got - sum).abs() <= 2e-2,
                        "oneDNN Bf16Conv1d fwd mismatch: got {got}, exp {sum}"
                    );
                }
            }
        }
        let dy1 = Bf16Tensor::from_f32(
            &Tensor::from_vec(
                [2, 4, 9],
                (0..72).map(|i| ((i as f32) - 36.0) * 0.04).collect(),
            )
            .unwrap(),
        )
        .unwrap();
        let dy1_f = dy1.to_f32().unwrap();
        if let Some(mut bd1) =
            Bf16Conv1d::try_new_conv(&c1_spec, TrainConvKind::BackwardData, false, 2).unwrap()
        {
            let mut dx1 = Bf16Tensor::zeros([2, 3, 9]).unwrap();
            bd1.run(&dy1, &w1, None, &mut dx1).unwrap();
            let dx1_f = dx1.to_f32().unwrap();
            for n_i in 0..2 {
                for ic in 0..3 {
                    for il in 0..9 {
                        let mut sum = 0.0;
                        for oc in 0..4 {
                            for k_i in 0..3 {
                                let ol = il as isize + 1 - k_i as isize;
                                if (0..9).contains(&ol) {
                                    sum += (dy1_f.data()[(n_i * 4 + oc) * 9 + ol as usize] as f64)
                                        * (w1_f.data()[(oc * 3 + ic) * 3 + k_i] as f64);
                                }
                            }
                        }
                        let got = dx1_f.data()[(n_i * 3 + ic) * 9 + il] as f64;
                        assert!(
                            (got - sum).abs() <= 2e-2,
                            "oneDNN Bf16Conv1d bwd_data mismatch: got {got}, exp {sum}"
                        );
                    }
                }
            }
        }
        if let Some(mut bw1) =
            Bf16Conv1d::try_new_conv(&c1_spec, TrainConvKind::BackwardWeights, false, 2).unwrap()
        {
            let mut dw1 = Bf16Tensor::zeros([4, 3, 3]).unwrap();
            bw1.run(&x1, &dy1, None, &mut dw1).unwrap();
            let dw1_f = dw1.to_f32().unwrap();
            for oc in 0..4 {
                for ic in 0..3 {
                    for k_i in 0..3 {
                        let mut sum = 0.0;
                        for n_i in 0..2 {
                            for ol in 0..9 {
                                let il = ol as isize + k_i as isize - 1;
                                if (0..9).contains(&il) {
                                    sum += (x1_f.data()[(n_i * 3 + ic) * 9 + il as usize] as f64)
                                        * (dy1_f.data()[(n_i * 4 + oc) * 9 + ol] as f64);
                                }
                            }
                        }
                        let got = dw1_f.data()[(oc * 3 + ic) * 3 + k_i] as f64;
                        assert!(
                            (got - sum).abs() <= 2e-2,
                            "oneDNN Bf16Conv1d bwd_weights mismatch: got {got}, exp {sum}"
                        );
                    }
                }
            }
        }
    }

    // 3. Trainable Bf16Conv2d (Forward + BackwardData + BackwardWeights)
    let c2_spec = Conv2dSpec {
        batch: 2,
        in_channels: 2,
        out_channels: 3,
        input: [5, 5],
        kernel: [3, 3],
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
        transposed: false,
        output_padding: [0, 0],
    };
    let x2 = Bf16Tensor::from_f32(
        &Tensor::from_vec(
            [2, 2, 5, 5],
            (0..100).map(|i| ((i as f32) * 0.09).sin()).collect(),
        )
        .unwrap(),
    )
    .unwrap();
    let w2 = Bf16Tensor::from_f32(
        &Tensor::from_vec(
            [3, 2, 3, 3],
            (0..54).map(|i| ((i as f32) * 0.13).cos()).collect(),
        )
        .unwrap(),
    )
    .unwrap();
    if let Some(mut fwd2) = Bf16Conv2d::try_new(&c2_spec, TrainConvKind::Forward, false, 2).unwrap()
    {
        let mut y2 = Bf16Tensor::zeros([2, 3, 5, 5]).unwrap();
        fwd2.run(&x2, &w2, None, &mut y2).unwrap();
        if let Some(mut bd2) =
            Bf16Conv2d::try_new(&c2_spec, TrainConvKind::BackwardData, false, 2).unwrap()
        {
            let mut dx2 = Bf16Tensor::zeros([2, 2, 5, 5]).unwrap();
            bd2.run(&y2, &w2, None, &mut dx2).unwrap();
        }
        if let Some(mut bw2) =
            Bf16Conv2d::try_new(&c2_spec, TrainConvKind::BackwardWeights, false, 2).unwrap()
        {
            let mut dw2 = Bf16Tensor::zeros([3, 2, 3, 3]).unwrap();
            bw2.run(&x2, &y2, None, &mut dw2).unwrap();
        }
    }
}
