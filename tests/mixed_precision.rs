use fast_audio::{
    Bf16Tensor, BinaryOp, CastSpec, DType, Error, F16Tensor, FrozenWeight, GradientMode, Layout,
    ReduceOp, Shared, Tensor, Tracked, TypedTensor, TypedView, TypedViewMut, UnaryOp, WeightLayout,
    autograd::{Binding, Builder, Seed},
    bf16_to_f32,
    cpu::{CastBackward, CastPlan, Cpu, Tape, TypedTape},
    f16_to_f32, f32_to_bf16, f32_to_f16,
};
use std::sync::Arc;

#[test]
fn f16_and_typed_tensor_roundtrip_and_strided_views() {
    let vals = vec![-3.5_f32, -0.25, -0.0, 0.0, 0.125, 1.0, 2.5, 42.0];
    let t_f32 = Tensor::from_vec([2, 4], vals.clone()).unwrap();
    let t_bf16 = Bf16Tensor::from_f32(&t_f32).unwrap();
    let t_f16 = F16Tensor::from_f32(&t_f32).unwrap();

    assert_eq!(t_f32.dtype(), DType::F32);
    assert_eq!(t_bf16.dtype(), DType::Bf16);
    assert_eq!(t_f16.dtype(), DType::F16);
    assert_eq!(t_f16.byte_len(), 16);

    for (&orig, &bits) in vals.iter().zip(t_f16.bits()) {
        assert_eq!(bits, f32_to_f16(orig));
        assert!((f16_to_f32(bits) - orig).abs() <= 1e-3);
    }

    // Permuted + reversed slice strided views on Bf16Tensor and F16Tensor (Miri-checked).
    let base = Layout::contiguous([2, 4]).unwrap();
    let rev = base.slice(1, 3, 4, -1).unwrap();
    let perm = rev.permute(&[1, 0]).unwrap();

    let v_bf16 = t_bf16.view(&perm).unwrap();
    let v_f16 = t_f16.view(&perm).unwrap();
    let expected_bf16: Vec<u16> = (0..4)
        .flat_map(|c| {
            let src_c = 3 - c;
            [f32_to_bf16(vals[src_c]), f32_to_bf16(vals[4 + src_c])]
        })
        .collect();
    let expected_f16: Vec<u16> = (0..4)
        .flat_map(|c| {
            let src_c = 3 - c;
            [f32_to_f16(vals[src_c]), f32_to_f16(vals[4 + src_c])]
        })
        .collect();
    assert_eq!(v_bf16.iter().copied().collect::<Vec<_>>(), expected_bf16);
    assert_eq!(v_f16.iter().copied().collect::<Vec<_>>(), expected_f16);
    // DoubleEndedIterator reverse check.
    let mut rev_expected_f16 = expected_f16.clone();
    rev_expected_f16.reverse();
    assert_eq!(
        v_f16.iter().rev().copied().collect::<Vec<_>>(),
        rev_expected_f16
    );

    // Mutable strided view rejects broadcast (overlapping) and mutates injective view safely.
    let mut mut_f16 = t_f16.clone();
    let bcast = Layout::contiguous([1, 4])
        .unwrap()
        .broadcast_to([2, 4])
        .unwrap();
    assert!(matches!(
        mut_f16.view_mut(&bcast),
        Err(Error::Unsupported(_))
    ));
    {
        let mut vm = mut_f16.view_mut(&perm).unwrap();
        for slot in vm.iter_mut() {
            *slot = f32_to_f16(f16_to_f32(*slot) + 1.0);
        }
    }
    let after = mut_f16.to_f32().unwrap();
    for (&orig, &got) in vals.iter().zip(after.data()) {
        assert!((got - (orig + 1.0)).abs() <= 1e-2);
    }

    // TypedTensor cast matrix across F32/Bf16/F16.
    let typed = TypedTensor::from(t_f32.clone());
    let as_bf16 = typed.cast(DType::Bf16).unwrap();
    let as_f16 = as_bf16.cast(DType::F16).unwrap();
    let back_f32 = as_f16.cast(DType::F32).unwrap();
    assert_eq!(as_bf16.dtype(), DType::Bf16);
    assert_eq!(as_f16.dtype(), DType::F16);
    assert_eq!(back_f32.dtype(), DType::F32);
    for (&orig, &got) in vals.iter().zip(back_f32.as_f32().unwrap().data()) {
        assert!((got - orig).abs() <= 0.05);
    }
}

#[test]
fn frozen_weight_wraps_without_locking_or_copying() {
    let w = Bf16Tensor::from_f32(&Tensor::from_vec([2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap())
        .unwrap();
    let raw_ptr = w.bits().as_ptr();
    let tracked = Tracked::new(w).unwrap();
    let frozen = FrozenWeight::from_tracked(tracked, WeightLayout::ColMajor);
    assert_eq!(frozen.dtype(), DType::Bf16);
    assert_eq!(frozen.shape().dims(), &[2, 3]);
    assert_eq!(frozen.byte_len(), 12);
    assert_eq!(frozen.weight_layout(), WeightLayout::ColMajor);
    assert_eq!(frozen.bits().as_ptr(), raw_ptr);

    let cloned = frozen.clone();
    assert_eq!(cloned.bits().as_ptr(), raw_ptr);

    // Shared -> FrozenWeight rejects aliased shared owners and succeeds when unique.
    let shared = Shared::new(F16Tensor::zeros([4]).unwrap()).unwrap();
    let alias = shared.clone();
    assert!(matches!(
        FrozenWeight::from_shared(shared, WeightLayout::RowMajor),
        Err(Error::StorageBorrowConflict)
    ));
    let frozen_f16 = FrozenWeight::from_shared(alias, WeightLayout::ChannelsLast).unwrap();
    assert_eq!(frozen_f16.dtype(), DType::F16);
    assert_eq!(frozen_f16.weight_layout(), WeightLayout::ChannelsLast);

    // SavedRead::view works for Bf16Tensor, F16Tensor, and TypedTensor.
    let shared_typed = Shared::new(TypedTensor::Bf16(
        Bf16Tensor::from_f32(&Tensor::from_vec([2], vec![1.5, -2.5]).unwrap()).unwrap(),
    ))
    .unwrap();
    let layout = Arc::new(Layout::contiguous([2]).unwrap());
    let saved = shared_typed.save(&layout).unwrap();
    let read = saved.read().unwrap();
    let view = read.view().unwrap();
    assert_eq!(view.dtype(), DType::Bf16);
}

#[test]
fn cast_plan_avx2_matches_scalar_bit_for_bit_including_edge_cases() {
    // 73 elements (> 16 and non-multiple of 8) exercises both AVX2 vector loop and scalar tail.
    let mut vals = Vec::with_capacity(73);
    vals.extend_from_slice(&[
        0.0_f32,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7f80_0001), // signaling NaN
        f32::from_bits(0x3f80_8000), // exact tie to even (lsb=0 -> round down)
        f32::from_bits(0x3f81_8000), // exact tie to even (lsb=1 -> round up)
        f32::from_bits(0x0000_0001), // smallest FP32 subnormal
        f32::from_bits(0x7f7f_ffff), // max finite FP32 -> rounds to +inf in BF16
        f32::from_bits(0xff7f_ffff), // min finite FP32 -> rounds to -inf in BF16
    ]);
    for i in vals.len()..73 {
        vals.push((i as f32 - 36.5) * 0.13712345);
    }

    let layout = Layout::contiguous([73]).unwrap();
    let src_f32 = Tensor::from_vec([73], vals.clone()).unwrap();
    let mut dst_bf16 = Bf16Tensor::zeros([73]).unwrap();
    let plan_to_bf16 = CastPlan::new(
        CastSpec::new(DType::F32, DType::Bf16).unwrap(),
        &layout,
        &layout,
    )
    .unwrap();
    plan_to_bf16
        .run(
            &TypedView::F32(src_f32.view(&layout).unwrap()),
            &mut TypedViewMut::Bf16(dst_bf16.view_mut(&layout).unwrap()),
        )
        .unwrap();

    for (idx, (&x, &got_bits)) in vals.iter().zip(dst_bf16.bits()).enumerate() {
        let ref_bits = f32_to_bf16(x);
        if x.is_nan() {
            assert!(
                bf16_to_f32(got_bits).is_nan(),
                "index {idx}: expected NaN, got {got_bits:#06x}"
            );
            assert_eq!(got_bits, ref_bits, "index {idx}: NaN quiet bit mismatch");
        } else {
            assert_eq!(
                got_bits,
                ref_bits,
                "index {idx}: input {x:?} ({:#010x}) -> got {got_bits:#06x} != ref {ref_bits:#06x}",
                x.to_bits()
            );
        }
    }

    // Roundtrip BF16 -> F32 bit-exact check.
    let mut back_f32 = Tensor::zeros([73]).unwrap();
    let plan_to_f32 = CastPlan::new(
        CastSpec::new(DType::Bf16, DType::F32).unwrap(),
        &layout,
        &layout,
    )
    .unwrap();
    plan_to_f32
        .run(
            &TypedView::Bf16(dst_bf16.view(&layout).unwrap()),
            &mut TypedViewMut::F32(back_f32.view_mut(&layout).unwrap()),
        )
        .unwrap();
    for (idx, (&b, &got)) in dst_bf16.bits().iter().zip(back_f32.data()).enumerate() {
        assert_eq!(got.to_bits(), bf16_to_f32(b).to_bits(), "index {idx}");
    }
}

#[test]
fn cast_all_nine_pairs_contiguous_strided_and_backward_accumulate() {
    let dtypes = [DType::F32, DType::Bf16, DType::F16];
    let base_vals = vec![-2.5_f32, -0.5, 0.25, 1.0, 3.5, 7.25];
    let base_f32 = Tensor::from_vec([2, 3], base_vals).unwrap();
    let contig = Layout::contiguous([2, 3]).unwrap();
    let strided_src = Layout::contiguous([3, 2])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let strided_dst = Layout::contiguous([2, 3])
        .unwrap()
        .slice(1, 2, 3, -1)
        .unwrap();

    for src_dt in dtypes {
        for dst_dt in dtypes {
            let spec = CastSpec::new(src_dt, dst_dt).unwrap();
            let src_t = TypedTensor::from(base_f32.clone()).cast(src_dt).unwrap();
            let mut dst_t = TypedTensor::zeros(dst_dt, [2, 3]).unwrap();

            let fwd = CastPlan::new(spec, &contig, &contig).unwrap();
            fwd.run(
                &src_t.view(&contig).unwrap(),
                &mut dst_t.view_mut(&contig).unwrap(),
            )
            .unwrap();

            // Check against reference scalar conversion.
            let expected = src_t.cast(dst_dt).unwrap().to_f32().unwrap();
            let got = dst_t.to_f32().unwrap();
            for (&e, &g) in expected.data().iter().zip(got.data()) {
                assert_eq!(e.to_bits(), g.to_bits());
            }

            // Strided forward + backward Overwrite + Accumulate (payload-free: !input_required).
            let src_s_base =
                Tensor::from_vec([3, 2], vec![1.0, -2.0, 0.5, 3.0, -1.5, 4.0]).unwrap();
            let src_s = TypedTensor::from(src_s_base).cast(src_dt).unwrap();
            let mut dst_s = TypedTensor::zeros(dst_dt, [2, 3]).unwrap();
            let fwd_s = CastPlan::new(spec, &strided_src, &strided_dst).unwrap();
            fwd_s
                .run(
                    &src_s.view(&strided_src).unwrap(),
                    &mut dst_s.view_mut(&strided_dst).unwrap(),
                )
                .unwrap();

            let bwd = CastBackward::new(spec, &contig, &contig).unwrap();
            assert!(!bwd.input_required());
            let mut dx = TypedTensor::zeros(src_dt, [2, 3]).unwrap();
            bwd.run(
                &dst_t.view(&contig).unwrap(),
                &mut dx.view_mut(&contig).unwrap(),
                GradientMode::Overwrite,
            )
            .unwrap();
            bwd.run(
                &dst_t.view(&contig).unwrap(),
                &mut dx.view_mut(&contig).unwrap(),
                GradientMode::Accumulate,
            )
            .unwrap();
            let dx_f32 = dx.to_f32().unwrap();
            for (&e, &g) in expected.data().iter().zip(dx_f32.data()) {
                let want = match src_dt {
                    DType::F32 => e + e,
                    DType::Bf16 => bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(e)) + e)),
                    DType::F16 => f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(e)) + e)),
                    _ => unreachable!(),
                };
                assert!(
                    (g - want).abs() <= 1e-2,
                    "{src_dt:?}<-{dst_dt:?}: {g} vs {want}"
                );
            }
        }
    }
}

#[test]
fn builder_rejects_implicit_casts_and_strict_tape_rejects_bf16() {
    let mut b = Builder::new().unwrap();
    let x_f32 = b.leaf_typed([2, 4], DType::F32, true).unwrap();
    let w_bf16 = b.leaf_typed([4, 3], DType::Bf16, true).unwrap();
    assert_eq!(b.dtype(x_f32).unwrap(), DType::F32);
    assert_eq!(b.dtype(w_bf16).unwrap(), DType::Bf16);

    // Implicit cast in matmul / binary / STFT must be rejected at build time.
    assert!(b.matmul(x_f32, w_bf16).is_err());
    let y_f32 = b.leaf_typed([4, 3], DType::F32, false).unwrap();
    assert!(b.binary(BinaryOp::Add, y_f32, w_bf16).is_err());
    let wav_bf16 = b.leaf_typed([1, 16], DType::Bf16, false).unwrap();
    assert!(b.stft(wav_bf16, 8, 4, None).is_err());
    // Non-float leaf_typed is rejected.
    assert!(b.leaf_typed([2], DType::I64, false).is_err());

    // Strict FP32 cpu::Tape rejects a program with a BF16 leaf/cast.
    let mut b2 = Builder::new().unwrap();
    let x = b2.leaf([4], true).unwrap();
    let x_bf16 = b2.cast(x, DType::Bf16).unwrap();
    let y = b2.cast(x_bf16, DType::F32).unwrap();
    let loss = b2.reduce(ReduceOp::Sum, y, &[0], false).unwrap();
    let prog = b2.finish(&[loss]).unwrap();
    let x_owner = Shared::new(Tensor::from_vec([4], vec![1., 2., 3., 4.]).unwrap()).unwrap();
    assert!(matches!(
        Tape::new(Cpu::Reference, &prog, &[Binding::new(x, x_owner)]),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn cpu_typed_tape_mixed_precision_bf16_and_f16_training_and_accounting() {
    for low_dt in [DType::Bf16, DType::F16] {
        // FP32 master weights -> explicit Cast -> low-precision Matmul + RMSNorm + SiLU + Residual -> Cast F32 -> Mean loss.
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([3, 4], low_dt, false).unwrap();
        let w = b.leaf_typed([4, 4], DType::F32, true).unwrap();
        let bias = b.leaf_typed([1, 4], low_dt, true).unwrap();

        let w_low = b.cast(w, low_dt).unwrap();
        let mm = b.matmul(x, w_low).unwrap();
        let biased = b.binary(BinaryOp::Add, mm, bias).unwrap();
        let normed = b.rms_norm(biased, 1, 1e-5).unwrap();
        let act = b.unary(UnaryOp::Silu, normed).unwrap();
        let act_t = b.permute(act, &[1, 0]).unwrap();
        let act_f32 = b.cast(act_t, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, act_f32).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        assert_eq!(prog.dtype(w_low).unwrap(), low_dt);
        assert_eq!(prog.dtype(act_t).unwrap(), low_dt);
        assert_eq!(prog.dtype(loss).unwrap(), DType::F32);

        let x_data = Tensor::from_vec(
            [3, 4],
            vec![
                0.5, -0.25, 0.75, 0.125, -0.5, 1.0, 0.25, -0.75, 0.25, 0.5, -0.5, 0.5,
            ],
        )
        .unwrap();
        let w_data = Tensor::from_vec(
            [4, 4],
            vec![
                0.4, -0.1, 0.2, 0.3, -0.2, 0.5, -0.1, 0.2, 0.1, 0.2, 0.6, -0.3, -0.3, 0.1, 0.2, 0.4,
            ],
        )
        .unwrap();
        let b_data = Tensor::from_vec([1, 4], vec![0.1, -0.1, 0.05, 0.2]).unwrap();

        let x_shared =
            Shared::new(TypedTensor::from(x_data.clone()).cast(low_dt).unwrap()).unwrap();
        let w_shared = Shared::new(TypedTensor::F32(w_data.clone())).unwrap();
        let b_shared =
            Shared::new(TypedTensor::from(b_data.clone()).cast(low_dt).unwrap()).unwrap();

        // Wrong binding dtype must fail cleanly.
        assert!(
            TypedTape::new(
                Cpu::Reference,
                &prog,
                &[
                    Binding::new(x, Shared::new(TypedTensor::F32(x_data.clone())).unwrap()),
                    Binding::new(w, w_shared.clone()),
                    Binding::new(bias, b_shared.clone()),
                ]
            )
            .is_err()
        );

        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, x_shared),
                Binding::new(w, w_shared.clone()),
                Binding::new(bias, b_shared.clone()),
            ],
        )
        .unwrap();

        let res = tape.resources();
        assert!(res.activation_bytes > 0);
        assert!(res.gradient_bytes > 0);
        assert_eq!(res.scalar_seed_bytes, 4);

        tape.forward().unwrap();
        let loss0 = tape
            .output(loss)
            .unwrap()
            .storage()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(loss0.is_finite() && loss0 > 0.0);

        // Wrong seed dtype must fail cleanly.
        let bad_seed_t = TypedTensor::zeros(low_dt, []).unwrap();
        let scalar_layout = Layout::contiguous([]).unwrap();
        assert!(
            tape.backward(
                &[Seed::new(loss, &bad_seed_t, &scalar_layout)],
                GradientMode::Overwrite
            )
            .is_err()
        );

        tape.backward_scalar(GradientMode::Overwrite).unwrap();
        let gw = tape.gradient(w).unwrap().unwrap().as_f32().unwrap().clone();
        let gb = tape.gradient(bias).unwrap().unwrap().to_f32().unwrap();
        assert_eq!(tape.gradient(bias).unwrap().unwrap().dtype(), low_dt);

        // Finite-difference check against an equivalent FP32 program for w gradient!
        let mut bf = Builder::new().unwrap();
        let fx = bf.leaf([3, 4], false).unwrap();
        let fw = bf.leaf([4, 4], true).unwrap();
        let fb = bf.leaf([1, 4], true).unwrap();
        let fmm = bf.matmul(fx, fw).unwrap();
        let fbi = bf.binary(BinaryOp::Add, fmm, fb).unwrap();
        let fnm = bf.rms_norm(fbi, 1, 1e-5).unwrap();
        let fact = bf.unary(UnaryOp::Silu, fnm).unwrap();
        let fact_t = bf.permute(fact, &[1, 0]).unwrap();
        let fsq = bf.unary(UnaryOp::Square, fact_t).unwrap();
        let floss = bf.reduce(ReduceOp::Mean, fsq, &[0, 1], false).unwrap();
        let fprog = bf.finish(&[floss]).unwrap();
        let mut ftape = Tape::new(
            Cpu::Reference,
            &fprog,
            &[
                Binding::new(fx, Shared::new(x_data).unwrap()),
                Binding::new(fw, Shared::new(w_data).unwrap()),
                Binding::new(fb, Shared::new(b_data).unwrap()),
            ],
        )
        .unwrap();
        ftape.forward().unwrap();
        ftape.backward_scalar(GradientMode::Overwrite).unwrap();
        let fgw = ftape.gradient(fw).unwrap().unwrap();
        let fgb = ftape.gradient(fb).unwrap().unwrap();
        let tol = if low_dt == DType::Bf16 { 0.03 } else { 0.008 };
        for (i, (&got, &ref_g)) in gw.data().iter().zip(fgw.data()).enumerate() {
            assert!(
                (got - ref_g).abs() <= tol,
                "{low_dt:?} dW[{i}]: got {got} vs ref {ref_g}"
            );
        }
        for (i, (&got, &ref_g)) in gb.data().iter().zip(fgb.data()).enumerate() {
            assert!(
                (got - ref_g).abs() <= tol,
                "{low_dt:?} dB[{i}]: got {got} vs ref {ref_g}"
            );
        }

        // Accumulate doubles gradient cleanly, then SGD lowers loss.
        tape.backward_scalar(GradientMode::Accumulate).unwrap();
        let gw2 = tape.gradient(w).unwrap().unwrap().as_f32().unwrap();
        for (&g1, &g2) in gw.data().iter().zip(gw2.data()) {
            assert!((g2 - 2.0 * g1).abs() <= 1e-5);
        }
        tape.sgd(&[w, bias], 0.25).unwrap();
        tape.forward().unwrap();
        let loss1 = tape
            .output(loss)
            .unwrap()
            .storage()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(
            loss1 < loss0,
            "{low_dt:?}: expected SGD to decrease loss ({loss1} >= {loss0})"
        );
    }
}
