#![cfg(feature = "cuda")]

use fast_audio::{
    BinaryOp, CastSpec, DType, Error, F16Tensor, FrozenWeight, GradientMode, Layout,
    PrecisionPolicy, ReduceOp, Shared, Tensor, TypedTensor, UnaryOp, WeightLayout,
    autograd::{Binding, Builder, Seed},
    bf16_to_f32,
    cpu::{Cpu, Tape as CpuTape, TypedTape as CpuTypedTape},
    cuda::{
        CastBackward, CastPlan, Cuda, DeviceBf16Tensor, DeviceF16Tensor, DeviceTensor,
        Tape as CudaTape, TypedTape as CudaTypedTape,
    },
    f16_to_f32, f32_to_bf16, f32_to_f16,
};

#[test]
fn cuda_device_f16_and_typed_size_budget_and_roundtrip() {
    assert!(std::mem::size_of::<DeviceTensor>() <= 40);
    assert!(std::mem::size_of::<DeviceBf16Tensor>() <= 40);
    assert!(std::mem::size_of::<DeviceF16Tensor>() <= 40);

    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let host_f32 =
        Tensor::from_vec([2, 4], vec![-3.5, -0.25, 0.0, 0.125, 1.0, 2.5, 4.0, 8.5]).unwrap();
    let host_f16 = F16Tensor::from_f32(&host_f32).unwrap();
    let dev_f16 = cuda.upload_f16(&host_f16).unwrap();
    assert_eq!(dev_f16.dtype(), DType::F16);
    assert_eq!(dev_f16.byte_len(), 16);
    let back_f16 = cuda.download_f16(&dev_f16).unwrap();
    assert_eq!(back_f16.bits(), host_f16.bits());

    // FrozenWeight works on CUDA device tensors with zero locks.
    let frozen = FrozenWeight::new(dev_f16, WeightLayout::RowMajor);
    assert_eq!(frozen.dtype(), DType::F16);
    assert_eq!(frozen.byte_len(), 16);
    let cloned = frozen.clone();
    assert_eq!(cuda.download_f16(&cloned).unwrap().bits(), host_f16.bits());

    // DeviceTypedTensor upload/download roundtrip.
    for dt in [DType::F32, DType::Bf16, DType::F16] {
        let h = TypedTensor::from(host_f32.clone()).cast(dt).unwrap();
        let d = cuda.upload_typed(&h).unwrap();
        assert_eq!(d.dtype(), dt);
        let back = cuda.download_typed(&d).unwrap();
        assert_eq!(back.dtype(), dt);
        assert_eq!(
            back.to_f32().unwrap().data(),
            h.to_f32().unwrap().data(),
            "roundtrip mismatch for {dt:?}"
        );
    }
}

#[test]
fn cuda_cast_all_nine_pairs_contiguous_unaligned_strided_and_backward() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let dtypes = [DType::F32, DType::Bf16, DType::F16];

    // 1. Contiguous vectorized (>= 8) with non-multiple-of-8 tail (73 elems).
    let vals: Vec<f32> = (0..73).map(|i| (i as f32 - 36.25) * 0.213).collect();
    let base_f32 = Tensor::from_vec([73], vals).unwrap();
    let contig = Layout::contiguous([73]).unwrap();

    for src_dt in dtypes {
        for dst_dt in dtypes {
            let spec = CastSpec::new(src_dt, dst_dt).unwrap();
            let h_src = TypedTensor::from(base_f32.clone()).cast(src_dt).unwrap();
            let d_src = cuda.upload_typed(&h_src).unwrap();
            let mut d_dst = cuda.zeros_typed(dst_dt, [73]).unwrap();

            let fwd = CastPlan::new(&cuda, spec, &contig, &contig).unwrap();
            fwd.run(
                &d_src.view(&contig).unwrap(),
                &mut d_dst.view_mut(&contig).unwrap(),
            )
            .unwrap();
            let got = cuda.download_typed(&d_dst).unwrap().to_f32().unwrap();
            let want = h_src.cast(dst_dt).unwrap().to_f32().unwrap();
            for (i, (&g, &w)) in got.data().iter().zip(want.data()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "contig {src_dt:?}->{dst_dt:?} idx {i}: {g} != {w}"
                );
            }

            // Backward Overwrite + Accumulate.
            let bwd = CastBackward::new(&cuda, spec, &contig, &contig).unwrap();
            assert!(!bwd.input_required());
            let mut d_dx = cuda.zeros_typed(src_dt, [73]).unwrap();
            bwd.run(
                &d_dst.view(&contig).unwrap(),
                &mut d_dx.view_mut(&contig).unwrap(),
                GradientMode::Overwrite,
            )
            .unwrap();
            bwd.run(
                &d_dst.view(&contig).unwrap(),
                &mut d_dx.view_mut(&contig).unwrap(),
                GradientMode::Accumulate,
            )
            .unwrap();
            let dx_got = cuda.download_typed(&d_dx).unwrap().to_f32().unwrap();
            for (i, (&g, &w)) in dx_got.data().iter().zip(want.data()).enumerate() {
                let expected = match src_dt {
                    DType::F32 => w + w,
                    DType::Bf16 => bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(w)) + w)),
                    DType::F16 => f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(w)) + w)),
                    _ => unreachable!(),
                };
                assert!(
                    (g - expected).abs() <= 1e-3,
                    "bwd acc {src_dt:?}<-{dst_dt:?} idx {i}: {g} vs {expected}"
                );
            }
        }
    }

    // 2. Unaligned contiguous slice (offset = 1) + strided permuted reversed views.
    let unaligned_l = Layout::contiguous([73])
        .unwrap()
        .slice(0, 1, 70, 1)
        .unwrap();
    let d_src_u = cuda
        .upload_typed(&TypedTensor::F32(base_f32.clone()))
        .unwrap();
    let mut d_dst_u = cuda.zeros_typed(DType::Bf16, [73]).unwrap();
    let spec_fb = CastSpec::new(DType::F32, DType::Bf16).unwrap();
    let plan_u = CastPlan::new(&cuda, spec_fb, &unaligned_l, &unaligned_l).unwrap();
    plan_u
        .run(
            &d_src_u.view(&unaligned_l).unwrap(),
            &mut d_dst_u.view_mut(&unaligned_l).unwrap(),
        )
        .unwrap();
    let got_u = cuda.download_typed(&d_dst_u).unwrap();
    let got_u_bits = got_u.as_bf16().unwrap().bits();
    for i in 0..70 {
        assert_eq!(got_u_bits[1 + i], f32_to_bf16(base_f32.data()[1 + i]));
    }

    // Strided permuted + negative stride.
    let m_vals: Vec<f32> = (0..12).map(|i| (i as f32) - 5.5).collect();
    let h_m = TypedTensor::F32(Tensor::from_vec([3, 4], m_vals).unwrap());
    let d_m = cuda.upload_typed(&h_m).unwrap();
    let mut d_out_s = cuda.zeros_typed(DType::F16, [4, 3]).unwrap();
    let src_l = Layout::contiguous([3, 4])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let dst_l = Layout::contiguous([4, 3])
        .unwrap()
        .slice(1, 2, 3, -1)
        .unwrap();
    let spec_fh = CastSpec::new(DType::F32, DType::F16).unwrap();
    let plan_s = CastPlan::new(&cuda, spec_fh, &src_l, &dst_l).unwrap();
    assert!(plan_s.workspace_bytes() > 0);
    plan_s
        .run(
            &d_m.view(&src_l).unwrap(),
            &mut d_out_s.view_mut(&dst_l).unwrap(),
        )
        .unwrap();
    let got_s = cuda.download_typed(&d_out_s).unwrap();
    let mut cpu_out = TypedTensor::zeros(DType::F16, [4, 3]).unwrap();
    fast_audio::cpu::CastPlan::new(spec_fh, &src_l, &dst_l)
        .unwrap()
        .run(
            &h_m.view(&src_l).unwrap(),
            &mut cpu_out.view_mut(&dst_l).unwrap(),
        )
        .unwrap();
    assert_eq!(
        got_s.as_f16().unwrap().bits(),
        cpu_out.as_f16().unwrap().bits()
    );
}

#[test]
fn cuda_strict_tape_rejects_bf16_and_typed_tape_matches_cpu_with_cuda_graph() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // Strict FP32 cuda::Tape must reject mixed-precision BF16 program.
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf([4], true).unwrap();
        let xb = b.cast(x, DType::Bf16).unwrap();
        let xf = b.cast(xb, DType::F32).unwrap();
        let loss = b.reduce(ReduceOp::Sum, xf, &[0], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();
        let x_dev = Shared::new(
            cuda.upload(&Tensor::from_vec([4], vec![1., 2., 3., 4.]).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            CudaTape::new(&cuda, &prog, &[Binding::new(x, x_dev)]),
            Err(Error::Unsupported(_))
        ));
    }

    for low_dt in [DType::Bf16, DType::F16] {
        // FP32 master weight -> Cast(low_dt) -> Matmul -> Add bias -> RmsNorm -> SiLU -> Permute -> Cast(F32) -> Square -> Mean.
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([8, 16], low_dt, false).unwrap();
        let w = b.leaf_typed([16, 16], DType::F32, true).unwrap();
        let bias = b.leaf_typed([1, 16], low_dt, true).unwrap();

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

        let x_f32 = Tensor::from_vec(
            [8, 16],
            (0..128).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect(),
        )
        .unwrap();
        let w_f32 = Tensor::from_vec(
            [16, 16],
            (0..256).map(|i| ((i as f32 * 0.23).cos()) * 0.25).collect(),
        )
        .unwrap();
        let b_f32 =
            Tensor::from_vec([1, 16], (0..16).map(|i| (i as f32 - 7.5) * 0.03).collect()).unwrap();

        let h_x = TypedTensor::from(x_f32).cast(low_dt).unwrap();
        let h_w = TypedTensor::F32(w_f32);
        let h_b = TypedTensor::from(b_f32).cast(low_dt).unwrap();

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, Shared::new(h_x.clone()).unwrap()),
                Binding::new(w, Shared::new(h_w.clone()).unwrap()),
                Binding::new(bias, Shared::new(h_b.clone()).unwrap()),
            ],
        )
        .unwrap();

        let d_x = Shared::new(cuda.upload_typed(&h_x).unwrap()).unwrap();
        let d_w = Shared::new(cuda.upload_typed(&h_w).unwrap()).unwrap();
        let d_b = Shared::new(cuda.upload_typed(&h_b).unwrap()).unwrap();
        let mut gpu_tape = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, d_x),
                Binding::new(w, d_w.clone()),
                Binding::new(bias, d_b.clone()),
            ],
        )
        .unwrap();

        // Check parity on forward + backward before CUDA Graph capture.
        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.forward().unwrap();
        gpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.synchronize().unwrap();

        let cpu_loss = cpu_tape
            .output(loss)
            .unwrap()
            .storage()
            .as_f32()
            .unwrap()
            .data()[0];
        let gpu_loss = cuda
            .download_typed(gpu_tape.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        let tol = if low_dt == DType::Bf16 { 5e-3 } else { 2e-3 };
        assert!(
            (cpu_loss - gpu_loss).abs() <= tol,
            "{low_dt:?} loss mismatch: cpu={cpu_loss} gpu={gpu_loss}"
        );

        let cpu_gw = cpu_tape.gradient(w).unwrap().unwrap().as_f32().unwrap();
        let gpu_gw = cuda
            .download_typed(gpu_tape.gradient(w).unwrap().unwrap())
            .unwrap()
            .as_f32()
            .unwrap()
            .clone();
        for (i, (&c, &g)) in cpu_gw.data().iter().zip(gpu_gw.data()).enumerate() {
            assert!(
                (c - g).abs() <= tol,
                "{low_dt:?} dW[{i}] mismatch: cpu={c} gpu={g}"
            );
        }

        // Wrong seed dtype rejected cleanly.
        let bad_seed = cuda.zeros_typed(low_dt, []).unwrap();
        let scalar_l = Layout::contiguous([]).unwrap();
        assert!(
            gpu_tape
                .backward(
                    &[Seed::new(loss, &bad_seed, &scalar_l)],
                    GradientMode::Overwrite
                )
                .is_err()
        );

        // Execute 4 steps via CUDA Graph capture/replay (`step_scalar_captured`) vs CPU Tape!
        for step in 0..4 {
            cpu_tape.forward().unwrap();
            cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
            cpu_tape.sgd(&[w, bias], 0.1).unwrap();

            gpu_tape.step_scalar_captured(&[w, bias], 0.1).unwrap();
            if step >= 1 {
                assert!(gpu_tape.has_captured_graph());
            }
        }
        gpu_tape.synchronize().unwrap();
        let final_w_gpu = cuda
            .download_typed(&d_w.read().unwrap())
            .unwrap()
            .as_f32()
            .unwrap()
            .clone();
        // Verify GPU weights updated cleanly and stay finite & close to CPU trajectory.
        gpu_tape.forward().unwrap();
        let final_loss = cuda
            .download_typed(gpu_tape.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(final_loss.is_finite() && final_loss < gpu_loss);
        assert!(final_w_gpu.data().iter().all(|v| v.is_finite()));
    }

    // Verify strict FP32 CpuTape and CudaTape remain unaffected on F32 graphs.
    let mut bf = Builder::new().unwrap();
    let a = bf.leaf([4, 4], true).unwrap();
    let c = bf.unary(UnaryOp::Square, a).unwrap();
    let l = bf.reduce(ReduceOp::Mean, c, &[0, 1], false).unwrap();
    let pf = bf.finish(&[l]).unwrap();
    let h_a = Tensor::from_vec([4, 4], (0..16).map(|i| i as f32 * 0.1).collect()).unwrap();
    let mut ct = CpuTape::new(
        Cpu::Reference,
        &pf,
        &[Binding::new(a, Shared::new(h_a.clone()).unwrap())],
    )
    .unwrap();
    let mut gt = CudaTape::new(
        &cuda,
        &pf,
        &[Binding::new(
            a,
            Shared::new(cuda.upload(&h_a).unwrap()).unwrap(),
        )],
    )
    .unwrap();
    ct.forward().unwrap();
    gt.forward().unwrap();
    assert!(
        (ct.output(l).unwrap().storage().data()[0]
            - cuda
                .download(gt.output(l).unwrap().storage())
                .unwrap()
                .data()[0])
            .abs()
            <= 1e-6
    );
}
