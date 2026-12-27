#![cfg(feature = "cuda")]

use fast_audio::{
    AdamWConfig, Bf16Tensor, BinaryOp, Checkpoint, DType, F16Tensor, GradientMode, Layout,
    PrecisionPolicy, ReduceOp, Shared, Tensor, TypedTensor, UnaryOp,
    autograd::{Binding, Builder, Seed},
    cpu::{self, Cpu, TypedTape as CpuTypedTape},
    cuda::{self, Cuda, TypedTape},
};

fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 41 + seed * 17 + 3) % 31) as f32 - 15.0) * scale)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn typed_tape_nvrtc_mixed_precision_fusion_mlp_swiglu_and_conv_tail() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // 1. SwiGLU + down-projection + BiasAdd + Cast(BF16 -> F32) + Mean tail after Matmul barrier.
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([4, 16], DType::Bf16, false).unwrap();
        let wg = b.leaf_typed([16, 32], DType::Bf16, true).unwrap();
        let wu = b.leaf_typed([16, 32], DType::Bf16, true).unwrap();
        let wd = b.leaf_typed([32, 32], DType::Bf16, true).unwrap();
        let bias = b.leaf_typed([32], DType::Bf16, true).unwrap();
        let g = b.matmul(x, wg).unwrap();
        let u = b.matmul(x, wu).unwrap();
        let sg = b.unary(UnaryOp::Silu, g).unwrap();
        let sw = b.binary(BinaryOp::Mul, sg, u).unwrap();
        let d_out = b.matmul(sw, wd).unwrap();
        let out_b = b.binary(BinaryOp::Add, d_out, bias).unwrap();
        let f32_sw = b.cast(out_b, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, f32_sw).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx = Bf16Tensor::from_f32(&Tensor::from_vec([4, 16], pattern(64, 1, 0.04)).unwrap())
            .unwrap();
        let hwg = Bf16Tensor::from_f32(&Tensor::from_vec([16, 32], pattern(512, 2, 0.03)).unwrap())
            .unwrap();
        let hwu = Bf16Tensor::from_f32(&Tensor::from_vec([16, 32], pattern(512, 3, 0.03)).unwrap())
            .unwrap();
        let hwd =
            Bf16Tensor::from_f32(&Tensor::from_vec([32, 32], pattern(1024, 8, 0.03)).unwrap())
                .unwrap();
        let hbias =
            Bf16Tensor::from_f32(&Tensor::from_vec([32], pattern(32, 4, 0.05)).unwrap()).unwrap();

        let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
        let cwg = Shared::new(TypedTensor::Bf16(hwg.clone())).unwrap();
        let cwu = Shared::new(TypedTensor::Bf16(hwu.clone())).unwrap();
        let cwd = Shared::new(TypedTensor::Bf16(hwd.clone())).unwrap();
        let cb = Shared::new(TypedTensor::Bf16(hbias.clone())).unwrap();

        let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
        let gwg = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hwg)).unwrap()).unwrap();
        let gwu = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hwu)).unwrap()).unwrap();
        let gwd = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hwd)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hbias)).unwrap()).unwrap();

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, cx),
                Binding::new(wg, cwg.clone()),
                Binding::new(wu, cwu.clone()),
                Binding::new(wd, cwd.clone()),
                Binding::new(bias, cb.clone()),
            ],
        )
        .unwrap();
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, gx),
                Binding::new(wg, gwg.clone()),
                Binding::new(wu, gwu.clone()),
                Binding::new(wd, gwd.clone()),
                Binding::new(bias, gb.clone()),
            ],
        )
        .unwrap();

        let lr = 0.02f32;
        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        cpu_tape.sgd(&[wg, wu, wd, bias], lr).unwrap();

        let seed_one = cuda
            .upload_typed(&TypedTensor::F32(Tensor::from_vec([], vec![1.0]).unwrap()))
            .unwrap();
        let seed_layout = Layout::contiguous([]).unwrap();
        gpu_tape
            .step_captured(
                &[Seed::new(loss, &seed_one, &seed_layout)],
                &[wg, wu, wd, bias],
                lr,
            )
            .unwrap();
        assert!(
            gpu_tape.has_fused_plan(),
            "expected mixed NVRTC tail fusion"
        );
        // Second call captures CUDA Graph and executes.
        gpu_tape
            .step_captured(
                &[Seed::new(loss, &seed_one, &seed_layout)],
                &[wg, wu, wd, bias],
                lr,
            )
            .unwrap();
        assert!(gpu_tape.has_captured_graph());
        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        cpu_tape.sgd(&[wg, wu, wd, bias], lr).unwrap();

        let c_bias = cb.read().unwrap().to_f32().unwrap();
        let g_bias = cuda
            .download_typed(&gb.read().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(c_bias.data(), g_bias.data()) <= 2e-2);
        let c_wg = cwg.read().unwrap().to_f32().unwrap();
        let g_wg = cuda
            .download_typed(&gwg.read().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(c_wg.data(), g_wg.data()) <= 2e-2);
    }

    // 2. Conv1d + BiasAdd + Silu + Mean NVRTC tail fusion (with cudnn enabled).
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 8, 16], DType::Bf16, false).unwrap();
        let w = b.leaf_typed([8, 8, 3], DType::Bf16, true).unwrap();
        let bias = b.leaf_typed([1, 8, 1], DType::Bf16, true).unwrap();
        let conv = b.conv1d(x, w, 1, 1, 1, 1).unwrap();
        let h = b.binary(BinaryOp::Add, conv, bias).unwrap();
        let a = b.unary(UnaryOp::Silu, h).unwrap();
        let sq = b.unary(UnaryOp::Square, a).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx =
            Bf16Tensor::from_f32(&Tensor::from_vec([2, 8, 16], pattern(256, 5, 0.03)).unwrap())
                .unwrap();
        let hw = Bf16Tensor::from_f32(&Tensor::from_vec([8, 8, 3], pattern(192, 6, 0.04)).unwrap())
            .unwrap();
        let hbias =
            Bf16Tensor::from_f32(&Tensor::from_vec([1, 8, 1], pattern(8, 7, 0.05)).unwrap())
                .unwrap();

        let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
        let cw = Shared::new(TypedTensor::Bf16(hw.clone())).unwrap();
        let cb = Shared::new(TypedTensor::Bf16(hbias.clone())).unwrap();
        let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
        let gw = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hw)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hbias)).unwrap()).unwrap();

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, cx),
                Binding::new(w, cw.clone()),
                Binding::new(bias, cb.clone()),
            ],
        )
        .unwrap();
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, gx),
                Binding::new(w, gw.clone()),
                Binding::new(bias, gb.clone()),
            ],
        )
        .unwrap();

        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        cpu_tape.sgd(&[w, bias], 0.01).unwrap();

        gpu_tape.step_scalar(&[w, bias], 0.01).unwrap();
        assert!(gpu_tape.has_fused_plan());

        let c_w = cw.read().unwrap().to_f32().unwrap();
        let g_w = cuda
            .download_typed(&gw.read().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(c_w.data(), g_w.data()) <= 2e-2);
    }
}

#[test]
fn typed_tape_bf16_unary_all_ops_and_binary_broadcast_zero_workspace() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // Test all 12 UnaryOps on positive inputs > 0 (so Sqrt/Log finite), non-multiple-of-8 len = 37.
    let ops = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Square,
        UnaryOp::Reciprocal,
        UnaryOp::Sqrt,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Relu,
        UnaryOp::Sigmoid,
        UnaryOp::Tanh,
        UnaryOp::Silu,
        UnaryOp::Softplus,
    ];
    let pos_vals: Vec<f32> = (0..37).map(|i| 0.25 + (i as f32) * 0.05).collect();
    let x_bf16 = Bf16Tensor::from_f32(&Tensor::from_vec([37], pos_vals).unwrap()).unwrap();
    let dy_bf16 = TypedTensor::Bf16(
        Bf16Tensor::from_f32(&Tensor::from_vec([37], pattern(37, 9, 0.05)).unwrap()).unwrap(),
    );
    let g_dy = cuda.upload_typed(&dy_bf16).unwrap();
    let layout = Layout::contiguous([37]).unwrap();

    for op in ops {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([37], DType::Bf16, true).unwrap();
        let y = b.unary(op, x).unwrap();
        let prog = b.finish(&[y]).unwrap();

        let cx = Shared::new(TypedTensor::Bf16(x_bf16.clone())).unwrap();
        let gx = Shared::new(
            cuda.upload_typed(&TypedTensor::Bf16(x_bf16.clone()))
                .unwrap(),
        )
        .unwrap();

        let mut ct = CpuTypedTape::new(Cpu::Reference, &prog, &[Binding::new(x, cx)]).unwrap();
        let mut gt = TypedTape::new(&cuda, &prog, &[Binding::new(x, gx)]).unwrap();
        assert_eq!(gt.resources().operator_workspace_bytes, 0);

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(y, &dy_bf16, &layout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(y, &g_dy, &layout)], GradientMode::Overwrite)
            .unwrap();
        ct.backward(&[Seed::new(y, &dy_bf16, &layout)], GradientMode::Accumulate)
            .unwrap();
        gt.backward(&[Seed::new(y, &g_dy, &layout)], GradientMode::Accumulate)
            .unwrap();

        let cg = ct.gradient(x).unwrap().unwrap().to_f32().unwrap();
        let gg = cuda
            .download_typed(gt.gradient(x).unwrap().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(
            max_abs_diff(cg.data(), gg.data()) <= 4e-2,
            "UnaryOp::{op:?} grad diff too large"
        );
    }

    // Trailing-axis broadcast BinaryOps ([4, 7, 35] op [35]) with 0 operator workspace.
    for bop in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div] {
        let mut b = Builder::new().unwrap();
        let a = b.leaf_typed([4, 7, 35], DType::Bf16, true).unwrap();
        let bias = b.leaf_typed([35], DType::Bf16, true).unwrap();
        let out = b.binary(bop, a, bias).unwrap();
        let prog = b.finish(&[out]).unwrap();

        let ha = Bf16Tensor::from_f32(
            &Tensor::from_vec(
                [4, 7, 35],
                (0..980).map(|i| 0.5 + ((i % 19) as f32) * 0.05).collect(),
            )
            .unwrap(),
        )
        .unwrap();
        let hb = Bf16Tensor::from_f32(
            &Tensor::from_vec(
                [35],
                (0..35).map(|i| 0.6 + ((i % 7) as f32) * 0.1).collect(),
            )
            .unwrap(),
        )
        .unwrap();
        let ca = Shared::new(TypedTensor::Bf16(ha.clone())).unwrap();
        let cb = Shared::new(TypedTensor::Bf16(hb.clone())).unwrap();
        let ga = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(ha)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hb)).unwrap()).unwrap();

        let mut ct = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[Binding::new(a, ca), Binding::new(bias, cb)],
        )
        .unwrap();
        let mut gt =
            TypedTape::new(&cuda, &prog, &[Binding::new(a, ga), Binding::new(bias, gb)]).unwrap();

        let hdy = TypedTensor::Bf16(
            Bf16Tensor::from_f32(&Tensor::from_vec([4, 7, 35], pattern(980, 12, 0.03)).unwrap())
                .unwrap(),
        );
        let gdy = cuda.upload_typed(&hdy).unwrap();
        let lout = Layout::contiguous([4, 7, 35]).unwrap();

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Overwrite)
            .unwrap();

        let cy = ct.output(out).unwrap().storage().to_f32().unwrap();
        let gy = cuda
            .download_typed(gt.output(out).unwrap().storage())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(cy.data(), gy.data()) <= 4e-2);
        let cda = ct.gradient(a).unwrap().unwrap().to_f32().unwrap();
        let gda = cuda
            .download_typed(gt.gradient(a).unwrap().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(cda.data(), gda.data()) <= 4e-2);
    }
}

#[test]
fn typed_tape_adamw_captured_mixed_leaves_clip_dynamic_lr_and_checkpoint() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([2, 8], DType::Bf16, false).unwrap();
    let w_bf16 = b.leaf_typed([8, 16], DType::Bf16, true).unwrap();
    let w_f16 = b.leaf_typed([16, 8], DType::F16, true).unwrap();
    let bias_f32 = b.leaf_typed([8], DType::F32, true).unwrap();

    let h1 = b.matmul(x, w_bf16).unwrap();
    let a1 = b.unary(UnaryOp::Silu, h1).unwrap();
    let a1_f16 = b.cast(a1, DType::F16).unwrap();
    let h2 = b.matmul(a1_f16, w_f16).unwrap();
    let h2_f32 = b.cast(h2, DType::F32).unwrap();
    let sum = b.binary(BinaryOp::Add, h2_f32, bias_f32).unwrap();
    let sq = b.unary(UnaryOp::Square, sum).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let hx =
        Bf16Tensor::from_f32(&Tensor::from_vec([2, 8], pattern(16, 1, 0.08)).unwrap()).unwrap();
    let hw1 =
        Bf16Tensor::from_f32(&Tensor::from_vec([8, 16], pattern(128, 2, 0.05)).unwrap()).unwrap();
    let hw2 =
        F16Tensor::from_f32(&Tensor::from_vec([16, 8], pattern(128, 3, 0.05)).unwrap()).unwrap();
    let hb = Tensor::from_vec([8], pattern(8, 4, 0.04)).unwrap();

    let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
    let cw1 = Shared::new(TypedTensor::Bf16(hw1.clone())).unwrap();
    let cw2 = Shared::new(TypedTensor::F16(hw2.clone())).unwrap();
    let cb = Shared::new(TypedTensor::F32(hb.clone())).unwrap();

    let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
    let gw1 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hw1)).unwrap()).unwrap();
    let gw2 = Shared::new(cuda.upload_typed(&TypedTensor::F16(hw2)).unwrap()).unwrap();
    let gb = Shared::new(cuda.upload_typed(&TypedTensor::F32(hb)).unwrap()).unwrap();

    let mut cpu_tape = CpuTypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, cx),
            Binding::new(w_bf16, cw1.clone()),
            Binding::new(w_f16, cw2.clone()),
            Binding::new(bias_f32, cb.clone()),
        ],
    )
    .unwrap();
    let mut gpu_tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(x, gx),
            Binding::new(w_bf16, gw1.clone()),
            Binding::new(w_f16, gw2.clone()),
            Binding::new(bias_f32, gb.clone()),
        ],
    )
    .unwrap();

    let cfg = AdamWConfig {
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.99,
        eps: 1e-7,
        weight_decay: 0.02,
        max_grad_norm: Some(0.5),
    };
    let leaves = [w_bf16, w_f16, bias_f32];
    let mut cpu_opt = cpu::AdamW::for_program(&prog, &leaves, cfg).unwrap();
    let mut gpu_opt = cuda::AdamW::for_program(&cuda, &prog, &leaves, cfg).unwrap();

    for step in 0..10 {
        if step == 4 {
            cpu_opt.set_lr(0.004).unwrap();
            gpu_opt.set_lr(0.004).unwrap();
        }
        cpu_tape.step_scalar_adamw(&mut cpu_opt).unwrap();
        gpu_tape.step_scalar_adamw_captured(&mut gpu_opt).unwrap();
        if step >= 1 {
            assert!(gpu_tape.has_captured_graph());
        }
    }
    assert!(gpu_tape.has_fused_plan());
    assert_eq!(cpu_opt.step_count(), 10);
    assert_eq!(gpu_opt.step_count(), 10);

    let g_master = gpu_opt.download_master(w_bf16).unwrap().unwrap();
    let c_master = cpu_opt.master_weight(w_bf16).unwrap().unwrap();
    assert!(max_abs_diff(c_master.data(), g_master.data()) <= 2e-2);

    // Cross-device checkpoint GPU -> bytes -> CPU -> GPU round-trip.
    let ckpt_gpu = Checkpoint::from_cuda_typed_state(
        &cuda,
        &[("w_bf16", &gw1), ("w_f16", &gw2), ("bias_f32", &gb)],
        Some((
            &gpu_opt,
            &[("w_bf16", w_bf16), ("w_f16", w_f16), ("bias_f32", bias_f32)],
        )),
    )
    .unwrap();
    let raw = ckpt_gpu.to_bytes().unwrap();
    let parsed = Checkpoint::from_bytes(&raw).unwrap();

    gpu_tape.step_scalar_adamw_captured(&mut gpu_opt).unwrap();
    assert_eq!(gpu_opt.step_count(), 11);
    parsed
        .restore_cuda_typed_state(
            &cuda,
            &[("w_bf16", &gw1), ("w_f16", &gw2), ("bias_f32", &gb)],
            Some((
                &mut gpu_opt,
                &[("w_bf16", w_bf16), ("w_f16", w_f16), ("bias_f32", bias_f32)],
            )),
        )
        .unwrap();
    assert_eq!(gpu_opt.step_count(), 10);
    let restored_master = gpu_opt.download_master(w_bf16).unwrap().unwrap();
    assert_eq!(restored_master.data(), g_master.data());
}

#[test]
fn typed_tape_peephole_bias_silu_and_channel_broadcast_parity() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // 1. Channel-broadcast [2, 8, 16] + [1, 8, 1] -> Silu with multi-use `x` (exercises both
    //    peephole Bf16BiasSilu and the Accumulate-dx `fa_cuda_bf16_bias_silu_bwd_db` branch)
    //    AND second conv-style BiasAdd [2, 8, 16] + [1, 8, 1] (exercises Bf16AddBiasBwd).
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 8, 16], DType::Bf16, true).unwrap();
        let b1 = b.leaf_typed([1, 8, 1], DType::Bf16, true).unwrap();
        let b2 = b.leaf_typed([1, 8, 1], DType::Bf16, true).unwrap();
        let h1 = b.binary(BinaryOp::Add, x, b1).unwrap();
        let a1 = b.unary(UnaryOp::Silu, h1).unwrap();
        let h2 = b.binary(BinaryOp::Add, a1, b2).unwrap();
        // Skip connection forces `x` to have Accumulate gradient mode on one edge.
        let out = b.binary(BinaryOp::Add, h2, x).unwrap();
        let prog = b.finish(&[out]).unwrap();

        let hx =
            Bf16Tensor::from_f32(&Tensor::from_vec([2, 8, 16], pattern(256, 21, 0.04)).unwrap())
                .unwrap();
        let hb1 = Bf16Tensor::from_f32(&Tensor::from_vec([1, 8, 1], pattern(8, 22, 0.05)).unwrap())
            .unwrap();
        let hb2 = Bf16Tensor::from_f32(&Tensor::from_vec([1, 8, 1], pattern(8, 23, 0.05)).unwrap())
            .unwrap();

        let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
        let cb1 = Shared::new(TypedTensor::Bf16(hb1.clone())).unwrap();
        let cb2 = Shared::new(TypedTensor::Bf16(hb2.clone())).unwrap();
        let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
        let gb1 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hb1)).unwrap()).unwrap();
        let gb2 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hb2)).unwrap()).unwrap();

        let mut ct = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, cx),
                Binding::new(b1, cb1),
                Binding::new(b2, cb2),
            ],
        )
        .unwrap();
        let mut gt = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, gx),
                Binding::new(b1, gb1),
                Binding::new(b2, gb2),
            ],
        )
        .unwrap();
        assert_eq!(gt.resources().operator_workspace_bytes, 0);

        let hdy = TypedTensor::Bf16(
            Bf16Tensor::from_f32(&Tensor::from_vec([2, 8, 16], pattern(256, 24, 0.03)).unwrap())
                .unwrap(),
        );
        let gdy = cuda.upload_typed(&hdy).unwrap();
        let lout = Layout::contiguous([2, 8, 16]).unwrap();

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Accumulate)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Accumulate)
            .unwrap();

        for leaf in [x, b1, b2] {
            let cg = ct.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gt.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            assert!(
                max_abs_diff(cg.data(), gg.data()) <= 4e-2,
                "channel-broadcast BiasSilu grad mismatch"
            );
        }
    }

    // 2. Trailing-axis 2D [8, 32] + [32] -> Silu (exercises Overwrite-dx -> L2-hot AddBiasBwd fast path).
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([8, 32], DType::Bf16, true).unwrap();
        let bias = b.leaf_typed([32], DType::Bf16, true).unwrap();
        let h = b.binary(BinaryOp::Add, x, bias).unwrap();
        let a = b.unary(UnaryOp::Silu, h).unwrap();
        let prog = b.finish(&[a]).unwrap();

        let hx = Bf16Tensor::from_f32(&Tensor::from_vec([8, 32], pattern(256, 25, 0.05)).unwrap())
            .unwrap();
        let hb =
            Bf16Tensor::from_f32(&Tensor::from_vec([32], pattern(32, 26, 0.05)).unwrap()).unwrap();
        let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
        let cb = Shared::new(TypedTensor::Bf16(hb.clone())).unwrap();
        let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hb)).unwrap()).unwrap();

        let mut ct = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[Binding::new(x, cx), Binding::new(bias, cb)],
        )
        .unwrap();
        let mut gt =
            TypedTape::new(&cuda, &prog, &[Binding::new(x, gx), Binding::new(bias, gb)]).unwrap();
        assert_eq!(gt.resources().operator_workspace_bytes, 0);

        let hdy = TypedTensor::Bf16(
            Bf16Tensor::from_f32(&Tensor::from_vec([8, 32], pattern(256, 27, 0.04)).unwrap())
                .unwrap(),
        );
        let gdy = cuda.upload_typed(&hdy).unwrap();
        let lout = Layout::contiguous([8, 32]).unwrap();

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(a, &hdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(a, &gdy, &lout)], GradientMode::Overwrite)
            .unwrap();

        for leaf in [x, bias] {
            let cg = ct.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gt.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            assert!(
                max_abs_diff(cg.data(), gg.data()) <= 4e-2,
                "2D BiasSilu grad mismatch"
            );
        }
    }
}

#[test]
fn typed_tape_peephole_swiglu_split_reversed_and_tied_parity() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // Test both `silu(g) * u` and `u * silu(g)` (exercises backward_pair single-launch dg+du).
    for reversed in [false, true] {
        let mut b = Builder::new().unwrap();
        let g = b.leaf_typed([4, 24], DType::Bf16, true).unwrap();
        let u = b.leaf_typed([4, 24], DType::Bf16, true).unwrap();
        let sg = b.unary(UnaryOp::Silu, g).unwrap();
        let out = if reversed {
            b.binary(BinaryOp::Mul, u, sg).unwrap()
        } else {
            b.binary(BinaryOp::Mul, sg, u).unwrap()
        };
        let prog = b.finish(&[out]).unwrap();

        let hg = Bf16Tensor::from_f32(&Tensor::from_vec([4, 24], pattern(96, 31, 0.05)).unwrap())
            .unwrap();
        let hu = Bf16Tensor::from_f32(&Tensor::from_vec([4, 24], pattern(96, 32, 0.05)).unwrap())
            .unwrap();
        let cg = Shared::new(TypedTensor::Bf16(hg.clone())).unwrap();
        let cu = Shared::new(TypedTensor::Bf16(hu.clone())).unwrap();
        let gg = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hg)).unwrap()).unwrap();
        let gu = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hu)).unwrap()).unwrap();

        let mut ct = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[Binding::new(g, cg), Binding::new(u, cu)],
        )
        .unwrap();
        let mut gt =
            TypedTape::new(&cuda, &prog, &[Binding::new(g, gg), Binding::new(u, gu)]).unwrap();
        assert_eq!(gt.resources().operator_workspace_bytes, 0);

        let hdy = TypedTensor::Bf16(
            Bf16Tensor::from_f32(&Tensor::from_vec([4, 24], pattern(96, 33, 0.04)).unwrap())
                .unwrap(),
        );
        let gdy = cuda.upload_typed(&hdy).unwrap();
        let lout = Layout::contiguous([4, 24]).unwrap();

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Accumulate)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Accumulate)
            .unwrap();

        for leaf in [g, u] {
            let cgrad = ct.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let ggrad = cuda
                .download_typed(gt.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            assert!(
                max_abs_diff(cgrad.data(), ggrad.data()) <= 4e-2,
                "SwiGLU (reversed={reversed}) grad mismatch"
            );
        }
    }

    // Tied operands `silu(x) * x` (e0.target == e1.target -> skips backward_pair, accumulates sequentially).
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([4, 19], DType::Bf16, true).unwrap();
        let sx = b.unary(UnaryOp::Silu, x).unwrap();
        let out = b.binary(BinaryOp::Mul, sx, x).unwrap();
        let prog = b.finish(&[out]).unwrap();

        let hx = Bf16Tensor::from_f32(&Tensor::from_vec([4, 19], pattern(76, 34, 0.05)).unwrap())
            .unwrap();
        let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
        let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();

        let mut ct = CpuTypedTape::new(Cpu::Reference, &prog, &[Binding::new(x, cx)]).unwrap();
        let mut gt = TypedTape::new(&cuda, &prog, &[Binding::new(x, gx)]).unwrap();
        let hdy = TypedTensor::Bf16(
            Bf16Tensor::from_f32(&Tensor::from_vec([4, 19], pattern(76, 35, 0.04)).unwrap())
                .unwrap(),
        );
        let gdy = cuda.upload_typed(&hdy).unwrap();
        let lout = Layout::contiguous([4, 19]).unwrap();

        ct.forward().unwrap();
        gt.forward().unwrap();
        ct.backward(&[Seed::new(out, &hdy, &lout)], GradientMode::Overwrite)
            .unwrap();
        gt.backward(&[Seed::new(out, &gdy, &lout)], GradientMode::Overwrite)
            .unwrap();

        let cgrad = ct.gradient(x).unwrap().unwrap().to_f32().unwrap();
        let ggrad = cuda
            .download_typed(gt.gradient(x).unwrap().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(max_abs_diff(cgrad.data(), ggrad.data()) <= 4e-2);
    }
}

#[test]
fn typed_tape_multi_barrier_residual_skip_nvrtc_fusion_and_fresh_adamw() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // Residual skip across two Matmul barriers: `h1 = x @ w1 + x; h2 = rms_norm(h1) @ w2 + h1 -> MSE`.
    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([8, 16], DType::Bf16, false).unwrap();
    let tgt = b.leaf_typed([8, 16], DType::Bf16, false).unwrap();
    let w1 = b.leaf_typed([16, 16], DType::Bf16, true).unwrap();
    let w2 = b.leaf_typed([16, 16], DType::Bf16, true).unwrap();
    let m1 = b.matmul(x, w1).unwrap();
    let h1 = b.binary(BinaryOp::Add, m1, x).unwrap();
    let n = b.rms_norm(h1, 1, 1e-5).unwrap();
    let m2 = b.matmul(n, w2).unwrap();
    let h2 = b.binary(BinaryOp::Add, m2, h1).unwrap();
    let p_f32 = b.cast(h2, DType::F32).unwrap();
    let t_f32 = b.cast(tgt, DType::F32).unwrap();
    let diff = b.binary(BinaryOp::Sub, p_f32, t_f32).unwrap();
    let sq = b.unary(UnaryOp::Square, diff).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let hx =
        Bf16Tensor::from_f32(&Tensor::from_vec([8, 16], pattern(128, 41, 0.05)).unwrap()).unwrap();
    let ht =
        Bf16Tensor::from_f32(&Tensor::from_vec([8, 16], pattern(128, 42, 0.05)).unwrap()).unwrap();
    let hw1 =
        Bf16Tensor::from_f32(&Tensor::from_vec([16, 16], pattern(256, 43, 0.04)).unwrap()).unwrap();
    let hw2 =
        Bf16Tensor::from_f32(&Tensor::from_vec([16, 16], pattern(256, 44, 0.04)).unwrap()).unwrap();

    let cx = Shared::new(TypedTensor::Bf16(hx.clone())).unwrap();
    let ct_s = Shared::new(TypedTensor::Bf16(ht.clone())).unwrap();
    let cw1 = Shared::new(TypedTensor::Bf16(hw1.clone())).unwrap();
    let cw2 = Shared::new(TypedTensor::Bf16(hw2.clone())).unwrap();

    let gx = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hx)).unwrap()).unwrap();
    let gt_s = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(ht)).unwrap()).unwrap();
    let gw1 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hw1)).unwrap()).unwrap();
    let gw2 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(hw2)).unwrap()).unwrap();

    let mut cpu_tape = CpuTypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(x, cx),
            Binding::new(tgt, ct_s),
            Binding::new(w1, cw1.clone()),
            Binding::new(w2, cw2.clone()),
        ],
    )
    .unwrap();
    let mut gpu_tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(x, gx),
            Binding::new(tgt, gt_s),
            Binding::new(w1, gw1.clone()),
            Binding::new(w2, gw2.clone()),
        ],
    )
    .unwrap();

    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        max_grad_norm: Some(1.0),
    };
    let mut cpu_opt = cpu::AdamW::for_program(&prog, &[w1, w2], cfg).unwrap();
    let mut gpu_opt = cuda::AdamW::for_program(&cuda, &prog, &[w1, w2], cfg).unwrap();

    for step in 0..4 {
        cpu_tape.step_scalar_adamw(&mut cpu_opt).unwrap();
        gpu_tape.step_scalar_adamw_captured(&mut gpu_opt).unwrap();
        if step >= 1 {
            assert!(gpu_tape.has_captured_graph());
        }
    }
    assert!(
        gpu_tape.has_fused_plan(),
        "expected multi-barrier residual-skip NVRTC tail fusion"
    );
    let c_m1 = cpu_opt.master_weight(w1).unwrap().unwrap();
    let g_m1 = gpu_opt.download_master(w1).unwrap().unwrap();
    assert!(max_abs_diff(c_m1.data(), g_m1.data()) <= 2e-2);

    // Passing a fresh CudaAdamW to an already-warmed TypedTape after invalidate_capture must
    // prepare descriptors outside capture and succeed cleanly.
    gpu_tape.invalidate_capture();
    let mut fresh_opt = cuda::AdamW::for_program(&cuda, &prog, &[w1, w2], cfg).unwrap();
    gpu_tape.step_scalar_adamw_captured(&mut fresh_opt).unwrap();
    assert!(gpu_tape.has_captured_graph());
    assert_eq!(fresh_opt.step_count(), 1);
}
