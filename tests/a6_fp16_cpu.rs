use fast_audio::{
    AdamWConfig, BinaryOp, Checkpoint, DType, F16Tensor, GradScalerConfig, GradScalerState,
    ReduceOp, Shared, Tensor, TypedTensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{AdamW, Cpu, GradScaler, TypedTape},
    f32_to_f16,
};

fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + seed * 19 + 5) % 29) as f32 - 14.0) * scale)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn f32_bits(t: &Tensor) -> Vec<u32> {
    t.data().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn grad_scaler_config_validation_and_cpu_state_transitions() {
    let default_cfg = GradScalerConfig::default();
    assert_eq!(default_cfg.init_scale, 65536.0);
    assert_eq!(default_cfg.growth_factor, 2.0);
    assert_eq!(default_cfg.backoff_factor, 0.5);
    assert_eq!(default_cfg.growth_interval, 2000);
    default_cfg.validate().unwrap();

    // Invalid configs must be rejected.
    let bad_configs = [
        GradScalerConfig {
            init_scale: 0.0,
            ..default_cfg
        },
        GradScalerConfig {
            init_scale: -8.0,
            ..default_cfg
        },
        GradScalerConfig {
            init_scale: f32::NAN,
            ..default_cfg
        },
        GradScalerConfig {
            init_scale: f32::INFINITY,
            ..default_cfg
        },
        GradScalerConfig {
            growth_factor: 1.0,
            ..default_cfg
        },
        GradScalerConfig {
            growth_factor: 0.5,
            ..default_cfg
        },
        GradScalerConfig {
            growth_factor: f32::INFINITY,
            ..default_cfg
        },
        GradScalerConfig {
            backoff_factor: 0.0,
            ..default_cfg
        },
        GradScalerConfig {
            backoff_factor: 1.0,
            ..default_cfg
        },
        GradScalerConfig {
            backoff_factor: -0.25,
            ..default_cfg
        },
        GradScalerConfig {
            backoff_factor: f32::NAN,
            ..default_cfg
        },
        GradScalerConfig {
            growth_interval: 0,
            ..default_cfg
        },
        GradScalerConfig {
            growth_interval: -3,
            ..default_cfg
        },
    ];
    for cfg in bad_configs {
        assert!(cfg.validate().is_err(), "expected invalid config: {cfg:?}");
        assert!(GradScaler::new(cfg).is_err());
    }

    let cfg = GradScalerConfig {
        init_scale: 64.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 3,
    };
    let mut scaler = GradScaler::new(cfg).unwrap();
    assert_eq!(scaler.config(), cfg);
    assert_eq!(scaler.scale(), 64.0);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 0,
        }
    );

    // Invalid set_state arguments must fail atomically without mutating state.
    assert!(scaler.set_state(0.0, 0, 0).is_err());
    assert!(scaler.set_state(-1.0, 0, 0).is_err());
    assert!(scaler.set_state(f32::NAN, 0, 0).is_err());
    assert!(scaler.set_state(f32::INFINITY, 0, 0).is_err());
    assert!(scaler.set_state(64.0, -1, 0).is_err());
    assert_eq!(scaler.scale(), 64.0);

    // Exercise state transitions through CpuAdamW::apply_typed_slices_scaled on a tiny [2, 2] leaf.
    let mut b = Builder::new().unwrap();
    let w = b.leaf_typed([2, 2], DType::F16, true).unwrap();
    let wf = b.cast(w, DType::F32).unwrap();
    let sq = b.unary(UnaryOp::Square, wf).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let mut opt = AdamW::for_program(
        &prog,
        &[w],
        AdamWConfig {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-7,
            weight_decay: 0.01,
            max_grad_norm: Some(1.0),
        },
    )
    .unwrap();

    let mut p = TypedTensor::F16(
        F16Tensor::from_f32(&Tensor::from_vec([2, 2], vec![0.5, -0.25, 0.75, -0.5]).unwrap())
            .unwrap(),
    );
    let clean_g = TypedTensor::F16(
        F16Tensor::from_f32(&Tensor::from_vec([2, 2], vec![4.0, -2.0, 6.0, -4.0]).unwrap())
            .unwrap(),
    );
    let inf_g = TypedTensor::F16(
        F16Tensor::from_f32(
            &Tensor::from_vec([2, 2], vec![4.0, f32::INFINITY, 6.0, -4.0]).unwrap(),
        )
        .unwrap(),
    );

    // Clean steps 1 & 2 advance growth_tracker without growing scale yet.
    opt.apply_typed_slices_scaled(&mut [&mut p], &[&clean_g], &mut scaler)
        .unwrap();
    assert_eq!(opt.step_count(), 1);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 1,
            found_inf: false,
            overflow_count: 0,
        }
    );

    opt.apply_typed_slices_scaled(&mut [&mut p], &[&clean_g], &mut scaler)
        .unwrap();
    assert_eq!(opt.step_count(), 2);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 2,
            found_inf: false,
            overflow_count: 0,
        }
    );

    // Overflow step backs off scale, resets growth_tracker, increments overflow_count,
    // and leaves parameter, master weight, moments, and step_count bit-identically untouched.
    let snap_p = p.as_f16().unwrap().bits().to_vec();
    let snap_master = f32_bits(opt.master_weight(w).unwrap().unwrap());
    let (m0, v0) = opt.moments(w).unwrap();
    let snap_m = f32_bits(m0);
    let snap_v = f32_bits(v0);

    opt.apply_typed_slices_scaled(&mut [&mut p], &[&inf_g], &mut scaler)
        .unwrap();
    assert_eq!(opt.step_count(), 2);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 32.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 1,
        }
    );
    assert_eq!(p.as_f16().unwrap().bits(), snap_p.as_slice());
    assert_eq!(
        f32_bits(opt.master_weight(w).unwrap().unwrap()),
        snap_master
    );
    let (m1, v1) = opt.moments(w).unwrap();
    assert_eq!(f32_bits(m1), snap_m);
    assert_eq!(f32_bits(v1), snap_v);

    // 3 consecutive clean steps reach growth_interval=3 -> scale doubles to 64.0 and tracker resets.
    for expected_tracker in [1, 2] {
        opt.apply_typed_slices_scaled(&mut [&mut p], &[&clean_g], &mut scaler)
            .unwrap();
        assert_eq!(scaler.state().growth_tracker, expected_tracker);
        assert_eq!(scaler.state().scale, 32.0);
        assert!(!scaler.state().found_inf);
    }
    opt.apply_typed_slices_scaled(&mut [&mut p], &[&clean_g], &mut scaler)
        .unwrap();
    assert_eq!(opt.step_count(), 5);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 1,
        }
    );

    // Restore arbitrary state with set_state and verify next clean step triggers growth immediately.
    scaler.set_state(128.0, 2, 7).unwrap();
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 128.0,
            growth_tracker: 2,
            found_inf: false,
            overflow_count: 7,
        }
    );
    opt.apply_typed_slices_scaled(&mut [&mut p], &[&clean_g], &mut scaler)
        .unwrap();
    assert_eq!(opt.step_count(), 6);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 256.0,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 7,
        }
    );
}

#[test]
fn cpu_fp16_mlp_norm_swiglu_scaled_parity_overflow_skip_and_checkpoint() {
    // Miri-friendly dimensions exercising FP16 RMSNorm + SwiGLU + MLP + Residual + Cast(F16->F32) + MSE.
    let (bs, d, h) = (2, 4, 6);
    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([bs, d], DType::F16, false).unwrap();
    let tgt = b.leaf_typed([bs, d], DType::F16, false).unwrap();
    let wg = b.leaf_typed([d, h], DType::F16, true).unwrap();
    let wu = b.leaf_typed([d, h], DType::F16, true).unwrap();
    let wd = b.leaf_typed([h, d], DType::F16, true).unwrap();
    let bias = b.leaf_typed([d], DType::F16, true).unwrap();

    let n = b.rms_norm(x, 1, 1e-5).unwrap();
    let g = b.matmul(n, wg).unwrap();
    let u = b.matmul(n, wu).unwrap();
    let sg = b.unary(UnaryOp::Silu, g).unwrap();
    let sw = b.binary(BinaryOp::Mul, sg, u).unwrap();
    let proj = b.matmul(sw, wd).unwrap();
    let biased = b.binary(BinaryOp::Add, proj, bias).unwrap();
    let out = b.binary(BinaryOp::Add, biased, x).unwrap();
    let p_f32 = b.cast(out, DType::F32).unwrap();
    let t_f32 = b.cast(tgt, DType::F32).unwrap();
    let diff = b.binary(BinaryOp::Sub, p_f32, t_f32).unwrap();
    let sq = b.unary(UnaryOp::Square, diff).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let hx =
        F16Tensor::from_f32(&Tensor::from_vec([bs, d], pattern(bs * d, 1, 0.04)).unwrap()).unwrap();
    let htgt =
        F16Tensor::from_f32(&Tensor::from_vec([bs, d], pattern(bs * d, 2, 0.04)).unwrap()).unwrap();
    let hwg =
        F16Tensor::from_f32(&Tensor::from_vec([d, h], pattern(d * h, 3, 0.03)).unwrap()).unwrap();
    let hwu =
        F16Tensor::from_f32(&Tensor::from_vec([d, h], pattern(d * h, 4, 0.03)).unwrap()).unwrap();
    let hwd =
        F16Tensor::from_f32(&Tensor::from_vec([h, d], pattern(h * d, 5, 0.03)).unwrap()).unwrap();
    let hbias = F16Tensor::from_f32(&Tensor::from_vec([d], pattern(d, 6, 0.02)).unwrap()).unwrap();

    // Unscaled reference pipeline.
    let ux = Shared::new(TypedTensor::F16(hx.clone())).unwrap();
    let utgt = Shared::new(TypedTensor::F16(htgt.clone())).unwrap();
    let uwg = Shared::new(TypedTensor::F16(hwg.clone())).unwrap();
    let uwu = Shared::new(TypedTensor::F16(hwu.clone())).unwrap();
    let uwd = Shared::new(TypedTensor::F16(hwd.clone())).unwrap();
    let ubias = Shared::new(TypedTensor::F16(hbias.clone())).unwrap();

    // Scaled pipeline.
    let sx = Shared::new(TypedTensor::F16(hx.clone())).unwrap();
    let stgt = Shared::new(TypedTensor::F16(htgt)).unwrap();
    let swg = Shared::new(TypedTensor::F16(hwg)).unwrap();
    let swu = Shared::new(TypedTensor::F16(hwu)).unwrap();
    let swd = Shared::new(TypedTensor::F16(hwd)).unwrap();
    let sbias = Shared::new(TypedTensor::F16(hbias)).unwrap();

    let mut unscaled_tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, ux),
            Binding::new(tgt, utgt),
            Binding::new(wg, uwg.clone()),
            Binding::new(wu, uwu.clone()),
            Binding::new(wd, uwd.clone()),
            Binding::new(bias, ubias.clone()),
        ],
    )
    .unwrap();
    let mut scaled_tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, sx.clone()),
            Binding::new(tgt, stgt),
            Binding::new(wg, swg.clone()),
            Binding::new(wu, swu.clone()),
            Binding::new(wd, swd.clone()),
            Binding::new(bias, sbias.clone()),
        ],
    )
    .unwrap();

    let cfg = AdamWConfig {
        lr: 2e-2,
        beta1: 0.9,
        beta2: 0.99,
        eps: 1e-7,
        weight_decay: 0.01,
        max_grad_norm: Some(1.0),
    };
    let leaves = [wg, wu, wd, bias];
    let mut opt_unscaled = AdamW::for_program(&prog, &leaves, cfg).unwrap();
    let mut opt_scaled = AdamW::for_program(&prog, &leaves, cfg).unwrap();
    assert_eq!(opt_scaled.dtypes(), &[DType::F16; 4]);

    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 64.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 3,
    })
    .unwrap();

    scaled_tape.forward().unwrap();
    let loss0 = scaled_tape
        .output(loss)
        .unwrap()
        .storage()
        .as_f32()
        .unwrap()
        .data()[0];

    // 3 finite steps with clean power-of-two scale (64.0) must match unscaled AdamW closely.
    for _ in 0..3 {
        unscaled_tape.step_scalar_adamw(&mut opt_unscaled).unwrap();
        scaled_tape
            .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
            .unwrap();
    }
    assert_eq!(opt_unscaled.step_count(), 3);
    assert_eq!(opt_scaled.step_count(), 3);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 128.0,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 0,
        }
    );

    scaled_tape.forward().unwrap();
    let loss3 = scaled_tape
        .output(loss)
        .unwrap()
        .storage()
        .as_f32()
        .unwrap()
        .data()[0];
    assert!(
        loss3 < loss0,
        "expected FP16 scaled training loss to decrease: {loss0} -> {loss3}"
    );

    for &leaf in &leaves {
        let u_master = opt_unscaled.master_weight(leaf).unwrap().unwrap();
        let s_master = opt_scaled.master_weight(leaf).unwrap().unwrap();
        let diff = max_abs_diff(u_master.data(), s_master.data());
        assert!(
            diff <= 1e-3,
            "scaled vs unscaled master weight mismatch on {leaf:?}: max_diff={diff}"
        );
    }

    // Snapshot FP16 mirrors, FP32 master weights, and moments before injecting overflows.
    let shared_params = [&swg, &swu, &swd, &sbias];
    let snap_mirrors: Vec<Vec<u16>> = shared_params
        .iter()
        .map(|s| s.read().unwrap().as_f16().unwrap().bits().to_vec())
        .collect();
    let snap_masters: Vec<Vec<u32>> = leaves
        .iter()
        .map(|&l| f32_bits(opt_scaled.master_weight(l).unwrap().unwrap()))
        .collect();
    let snap_moments: Vec<(Vec<u32>, Vec<u32>)> = leaves
        .iter()
        .map(|&l| {
            let (m, v) = opt_scaled.moments(l).unwrap();
            (f32_bits(m), f32_bits(v))
        })
        .collect();

    let assert_bit_identical = |opt: &AdamW| {
        assert_eq!(opt.step_count(), 3);
        for (i, s) in shared_params.iter().enumerate() {
            assert_eq!(
                s.read().unwrap().as_f16().unwrap().bits(),
                snap_mirrors[i].as_slice(),
                "F16 mirror {i} mutated during skipped overflow step"
            );
        }
        for (i, &l) in leaves.iter().enumerate() {
            assert_eq!(
                f32_bits(opt.master_weight(l).unwrap().unwrap()),
                snap_masters[i],
                "FP32 master {i} mutated during skipped overflow step"
            );
            let (m, v) = opt.moments(l).unwrap();
            assert_eq!(f32_bits(m), snap_moments[i].0, "moment m[{i}] mutated");
            assert_eq!(f32_bits(v), snap_moments[i].1, "moment v[{i}] mutated");
        }
    };

    // Overflow 1: explicit +Inf injected in-place into bound input x.
    {
        let mut guard = sx.write().unwrap();
        let dst = guard.as_f16_mut().unwrap().bits_mut();
        dst[0] = f32_to_f16(f32::INFINITY);
    }
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 1,
        }
    );
    assert_bit_identical(&opt_scaled);

    // Overflow 2: explicit NaN injected in-place into bound input x.
    {
        let mut guard = sx.write().unwrap();
        let dst = guard.as_f16_mut().unwrap().bits_mut();
        dst[0] = f32_to_f16(f32::NAN);
    }
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 32.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 2,
        }
    );
    assert_bit_identical(&opt_scaled);

    // Overflow 3: finite large FP16 input (30000.0 <= 65504.0) causing scaled FP16 backward grad overflow.
    {
        let mut guard = sx.write().unwrap();
        guard
            .as_f16_mut()
            .unwrap()
            .bits_mut()
            .fill(f32_to_f16(30000.0));
    }
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 16.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 3,
        }
    );
    assert_bit_identical(&opt_scaled);

    // Restore clean x in-place and resume training cleanly.
    {
        let mut guard = sx.write().unwrap();
        guard
            .as_f16_mut()
            .unwrap()
            .bits_mut()
            .copy_from_slice(hx.bits());
    }
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    assert_eq!(opt_scaled.step_count(), 5);
    assert_eq!(
        scaler.state(),
        GradScalerState {
            scale: 16.0,
            growth_tracker: 2,
            found_inf: false,
            overflow_count: 3,
        }
    );

    // Verify F16 mirrors match rounded FP32 master weights and changed from step 3.
    let master_wg_5 = opt_scaled.master_weight(wg).unwrap().unwrap().clone();
    assert_ne!(f32_bits(&master_wg_5), snap_masters[0]);
    for (&m, &bits) in master_wg_5
        .data()
        .iter()
        .zip(swg.read().unwrap().as_f16().unwrap().bits())
    {
        assert!(m.is_finite());
        assert_eq!(bits, f32_to_f16(m));
    }

    // Verify Checkpoint save/round-trip/restore on F16 parameters + master weights + moments.
    let ckpt = Checkpoint::from_cpu_typed_state(
        &[("wg", &swg), ("wu", &swu), ("wd", &swd), ("bias", &sbias)],
        Some((
            &opt_scaled,
            &[("wg", wg), ("wu", wu), ("wd", wd), ("bias", bias)],
        )),
    )
    .unwrap();
    assert_eq!(ckpt.step_count(), 5);
    assert_eq!(ckpt.param("wg").unwrap().data(), master_wg_5.data());

    let snap_step5_mirrors: Vec<Vec<u16>> = shared_params
        .iter()
        .map(|s| s.read().unwrap().as_f16().unwrap().bits().to_vec())
        .collect();
    let snap_step5_moments: Vec<(Vec<u32>, Vec<u32>)> = leaves
        .iter()
        .map(|&l| {
            let (m, v) = opt_scaled.moments(l).unwrap();
            (f32_bits(m), f32_bits(v))
        })
        .collect();

    let encoded = ckpt.to_bytes().unwrap();
    let decoded = Checkpoint::from_bytes(&encoded).unwrap();

    // Advance one more step, then restore step 5 bit-identically.
    scaled_tape
        .step_scalar_adamw_scaled(&mut opt_scaled, &mut scaler)
        .unwrap();
    assert_eq!(opt_scaled.step_count(), 6);

    decoded
        .restore_cpu_typed_state(
            &[("wg", &swg), ("wu", &swu), ("wd", &swd), ("bias", &sbias)],
            Some((
                &mut opt_scaled,
                &[("wg", wg), ("wu", wu), ("wd", wd), ("bias", bias)],
            )),
        )
        .unwrap();
    assert_eq!(opt_scaled.step_count(), 5);
    assert_eq!(
        f32_bits(opt_scaled.master_weight(wg).unwrap().unwrap()),
        f32_bits(&master_wg_5)
    );
    for (i, s) in shared_params.iter().enumerate() {
        assert_eq!(
            s.read().unwrap().as_f16().unwrap().bits(),
            snap_step5_mirrors[i].as_slice()
        );
    }
    for (i, &l) in leaves.iter().enumerate() {
        let (m, v) = opt_scaled.moments(l).unwrap();
        assert_eq!(f32_bits(m), snap_step5_moments[i].0);
        assert_eq!(f32_bits(v), snap_step5_moments[i].1);
    }
}

#[test]
fn cpu_scaled_step_rejects_non_f32_loss_root_and_supports_no_clip_overflow() {
    // 1. Non-F32 scalar loss root (F16) must be rejected cleanly by step_scalar_adamw_scaled.
    {
        let mut b = Builder::new().unwrap();
        let w = b.leaf_typed([2, 2], DType::F16, true).unwrap();
        let sq = b.unary(UnaryOp::Square, w).unwrap();
        let loss_f16 = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss_f16]).unwrap();

        let sw = Shared::new(TypedTensor::F16(
            F16Tensor::from_f32(&Tensor::from_vec([2, 2], vec![0.25, -0.5, 0.75, -0.25]).unwrap())
                .unwrap(),
        ))
        .unwrap();
        let mut tape = TypedTape::new(Cpu::Reference, &prog, &[Binding::new(w, sw)]).unwrap();
        let mut opt = AdamW::for_program(&prog, &[w], AdamWConfig::default()).unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig::default()).unwrap();

        assert!(
            tape.step_scalar_adamw_scaled(&mut opt, &mut scaler)
                .is_err()
        );
        assert_eq!(opt.step_count(), 0);
        assert_eq!(scaler.state().overflow_count, 0);
        assert_eq!(scaler.scale(), 65536.0);
    }

    // 2. max_grad_norm = None still detects Inf/NaN and skips update cleanly.
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 3], DType::F16, false).unwrap();
        let w = b.leaf_typed([3, 2], DType::F16, true).unwrap();
        let y = b.matmul(x, w).unwrap();
        let yf = b.cast(y, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, yf).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx =
            F16Tensor::from_f32(&Tensor::from_vec([2, 3], pattern(6, 7, 0.05)).unwrap()).unwrap();
        let hw =
            F16Tensor::from_f32(&Tensor::from_vec([3, 2], pattern(6, 8, 0.05)).unwrap()).unwrap();
        let sx = Shared::new(TypedTensor::F16(hx.clone())).unwrap();
        let sw = Shared::new(TypedTensor::F16(hw)).unwrap();

        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[Binding::new(x, sx.clone()), Binding::new(w, sw.clone())],
        )
        .unwrap();
        let mut opt = AdamW::for_program(
            &prog,
            &[w],
            AdamWConfig {
                lr: 1e-2,
                max_grad_norm: None,
                ..AdamWConfig::default()
            },
        )
        .unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 128.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2,
        })
        .unwrap();

        tape.step_scalar_adamw_scaled(&mut opt, &mut scaler)
            .unwrap();
        assert_eq!(opt.step_count(), 1);
        assert!(!scaler.state().found_inf);

        let snap_bits = sw.read().unwrap().as_f16().unwrap().bits().to_vec();
        let snap_master = f32_bits(opt.master_weight(w).unwrap().unwrap());

        {
            let mut guard = sx.write().unwrap();
            guard.as_f16_mut().unwrap().bits_mut()[0] = f32_to_f16(f32::NAN);
        }
        tape.step_scalar_adamw_scaled(&mut opt, &mut scaler)
            .unwrap();
        assert_eq!(opt.step_count(), 1);
        assert!(scaler.state().found_inf);
        assert_eq!(scaler.scale(), 64.0);
        assert_eq!(scaler.state().overflow_count, 1);
        assert_eq!(
            sw.read().unwrap().as_f16().unwrap().bits(),
            snap_bits.as_slice()
        );
        assert_eq!(
            f32_bits(opt.master_weight(w).unwrap().unwrap()),
            snap_master
        );

        // Recover cleanly after restoring x.
        {
            let mut guard = sx.write().unwrap();
            guard
                .as_f16_mut()
                .unwrap()
                .bits_mut()
                .copy_from_slice(hx.bits());
        }
        tape.step_scalar_adamw_scaled(&mut opt, &mut scaler)
            .unwrap();
        assert_eq!(opt.step_count(), 2);
        assert!(!scaler.state().found_inf);
    }
}
