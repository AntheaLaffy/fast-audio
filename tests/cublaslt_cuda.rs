#![cfg(feature = "cuda")]

use fast_audio::{
    BinaryOp, DType, GradientMode, PrecisionPolicy, ReduceOp, Shared, Tensor, TypedTensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{Cpu, TypedTape as CpuTypedTape},
    cuda::{
        CublasLtDesc, CublasLtMatmulPlan, CublasLtRoute, Cuda, MatmulEpilogue,
        TypedTape as CudaTypedTape,
    },
};

fn ref_act(x: f64, ep: MatmulEpilogue) -> f64 {
    match ep {
        MatmulEpilogue::None | MatmulEpilogue::Bias => x,
        MatmulEpilogue::Relu | MatmulEpilogue::ReluBias => x.max(0.0),
        MatmulEpilogue::Gelu | MatmulEpilogue::GeluBias => {
            let s = (2.0_f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (s * (x + 0.044715 * x * x * x)).tanh())
        }
        MatmulEpilogue::Silu | MatmulEpilogue::SiluBias => x / (1.0 + (-x).exp()),
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_gemm_f64(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c_init: &[f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f64,
    beta: f64,
    ep: MatmulEpilogue,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..k {
                let av = if trans_a { a[p * m + r] } else { a[r * k + p] } as f64;
                let bv = if trans_b { b[c * k + p] } else { b[p * n + c] } as f64;
                sum += av * bv;
            }
            let mut val = alpha * sum
                + if beta != 0.0 {
                    beta * c_init[r * n + c] as f64
                } else {
                    0.0
                };
            if let Some(bs) = bias {
                val += bs[c] as f64;
            }
            out[r * n + c] = ref_act(val, ep);
        }
    }
    out
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(1013904223))
                & 1023;
            (h as f32 / 1024.0 - 0.5) * scale
        })
        .collect()
}

#[test]
fn cublaslt_dense_transposes_epilogues_and_low_batch_gemv_match_fp64() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let mut dtypes = vec![DType::F16];
    if cuda.supports_bf16_tensor_cores() {
        dtypes.push(DType::Bf16);
    }

    let epilogues = [
        MatmulEpilogue::None,
        MatmulEpilogue::Bias,
        MatmulEpilogue::Relu,
        MatmulEpilogue::ReluBias,
        MatmulEpilogue::Gelu,
        MatmulEpilogue::GeluBias,
        MatmulEpilogue::Silu,
        MatmulEpilogue::SiluBias,
    ];

    for dt in dtypes {
        let tol = if dt == DType::Bf16 { 4e-2 } else { 1.5e-2 };

        // 1. Low-batch GEMV NT (M = 1, 2, 3, 4, 8; large aligned N=256, K=128 and odd N=37, K=53)
        for &(m, n, k, expect_route) in &[
            (1, 256, 128, CublasLtRoute::WarpGemvNt),
            (2, 256, 128, CublasLtRoute::WarpGemvNt),
            (3, 256, 128, CublasLtRoute::WarpGemvNt),
            (4, 256, 128, CublasLtRoute::WarpGemvNt),
            (8, 256, 128, CublasLtRoute::WarpGemvNt),
            (1, 37, 53, CublasLtRoute::WarpGemvNt),
            (4, 37, 53, CublasLtRoute::WarpGemvNt),
        ] {
            for &ep in &epilogues {
                let a_h =
                    TypedTensor::from(Tensor::from_vec([m, k], det_vec(m * k, 11, 0.5)).unwrap())
                        .cast(dt)
                        .unwrap();
                let b_h =
                    TypedTensor::from(Tensor::from_vec([n, k], det_vec(n * k, 22, 0.5)).unwrap())
                        .cast(dt)
                        .unwrap();
                let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 33, 0.3)).unwrap())
                    .cast(dt)
                    .unwrap();
                let c0_h =
                    TypedTensor::from(Tensor::from_vec([m, n], det_vec(m * n, 44, 0.2)).unwrap())
                        .cast(dt)
                        .unwrap();

                let d_a = cuda.upload_typed(&a_h).unwrap();
                let d_b = cuda.upload_typed(&b_h).unwrap();
                let d_bias = cuda.upload_typed(&bias_h).unwrap();
                let mut d_c = cuda.upload_typed(&c0_h).unwrap();

                let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, true);
                desc.epilogue = ep;
                let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
                assert_eq!(plan.route(), expect_route);
                assert_eq!(plan.workspace_bytes(), 0);
                assert!(plan.has_fused_epilogue());

                let beta = if ep == MatmulEpilogue::None { 1.0 } else { 0.0 };
                plan.run_typed(
                    &d_a,
                    &d_b,
                    if ep.has_bias() { Some(&d_bias) } else { None },
                    &mut d_c,
                    1.0,
                    beta,
                )
                .unwrap();

                let got = cuda.download_typed(&d_c).unwrap().to_f32().unwrap();
                let a_q = a_h.to_f32().unwrap();
                let b_q = b_h.to_f32().unwrap();
                let bias_q = bias_h.to_f32().unwrap();
                let c0_q = c0_h.to_f32().unwrap();
                let want = ref_gemm_f64(
                    a_q.data(),
                    b_q.data(),
                    if ep.has_bias() {
                        Some(bias_q.data())
                    } else {
                        None
                    },
                    c0_q.data(),
                    m,
                    n,
                    k,
                    false,
                    true,
                    1.0,
                    beta as f64,
                    ep,
                );
                for (idx, (&g, &w)) in got.data().iter().zip(&want).enumerate() {
                    let err = (g as f64 - w).abs();
                    assert!(
                        err <= tol,
                        "GEMV NT {dt:?} m={m} n={n} k={k} ep={ep:?} idx={idx}: got={g} want={w} err={err}"
                    );
                }
            }
        }

        // 2. Low-batch GEMV NN (trans_b = false, M = 1, 4, N = 128, K = 64)
        for &m in &[1usize, 4] {
            let (n, k) = (128, 64);
            let a_h = TypedTensor::from(Tensor::from_vec([m, k], det_vec(m * k, 51, 0.5)).unwrap())
                .cast(dt)
                .unwrap();
            let b_h = TypedTensor::from(Tensor::from_vec([k, n], det_vec(k * n, 52, 0.5)).unwrap())
                .cast(dt)
                .unwrap();
            let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 53, 0.25)).unwrap())
                .cast(dt)
                .unwrap();
            let d_a = cuda.upload_typed(&a_h).unwrap();
            let d_b = cuda.upload_typed(&b_h).unwrap();
            let d_bias = cuda.upload_typed(&bias_h).unwrap();
            let mut d_c = cuda.zeros_typed(dt, [m, n]).unwrap();

            let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, false);
            desc.epilogue = MatmulEpilogue::SiluBias;
            let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
            assert_eq!(plan.route(), CublasLtRoute::WarpGemvNn);
            plan.run_typed(&d_a, &d_b, Some(&d_bias), &mut d_c, 1.0, 0.0)
                .unwrap();

            let got = cuda.download_typed(&d_c).unwrap().to_f32().unwrap();
            let a_q = a_h.to_f32().unwrap();
            let b_q = b_h.to_f32().unwrap();
            let bias_q = bias_h.to_f32().unwrap();
            let want = ref_gemm_f64(
                a_q.data(),
                b_q.data(),
                Some(bias_q.data()),
                &vec![0.0; m * n],
                m,
                n,
                k,
                false,
                false,
                1.0,
                0.0,
                MatmulEpilogue::SiluBias,
            );
            for (idx, (&g, &w)) in got.data().iter().zip(&want).enumerate() {
                assert!(
                    (g as f64 - w).abs() <= tol,
                    "GEMV NN {dt:?} m={m} idx={idx}: got={g} want={w}"
                );
            }
        }

        // 3. Large GEMM (M = 64 > 8 -> CublasLtHeuristic) across all 4 transpose combos & all epilogues + FP32 out!
        for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
            let (m, n, k) = (64, 96, 80);
            let a_shape = if ta { [k, m] } else { [m, k] };
            let b_shape = if tb { [n, k] } else { [k, n] };
            let a_h =
                TypedTensor::from(Tensor::from_vec(a_shape, det_vec(m * k, 61, 0.4)).unwrap())
                    .cast(dt)
                    .unwrap();
            let b_h =
                TypedTensor::from(Tensor::from_vec(b_shape, det_vec(n * k, 62, 0.4)).unwrap())
                    .cast(dt)
                    .unwrap();
            let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 63, 0.25)).unwrap())
                .cast(dt)
                .unwrap();
            let d_a = cuda.upload_typed(&a_h).unwrap();
            let d_b = cuda.upload_typed(&b_h).unwrap();
            let d_bias = cuda.upload_typed(&bias_h).unwrap();

            for &ep in &epilogues {
                let mut d_c = cuda.zeros_typed(dt, [m, n]).unwrap();
                let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, ta, tb);
                desc.epilogue = ep;
                desc.require_deterministic = true;
                let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
                assert_eq!(plan.route(), CublasLtRoute::CublasLtHeuristic);
                plan.run_typed(
                    &d_a,
                    &d_b,
                    if ep.has_bias() { Some(&d_bias) } else { None },
                    &mut d_c,
                    1.0,
                    0.0,
                )
                .unwrap();
                let got = cuda.download_typed(&d_c).unwrap().to_f32().unwrap();
                let a_q = a_h.to_f32().unwrap();
                let b_q = b_h.to_f32().unwrap();
                let bias_q = bias_h.to_f32().unwrap();
                let want = ref_gemm_f64(
                    a_q.data(),
                    b_q.data(),
                    if ep.has_bias() {
                        Some(bias_q.data())
                    } else {
                        None
                    },
                    &vec![0.0; m * n],
                    m,
                    n,
                    k,
                    ta,
                    tb,
                    1.0,
                    0.0,
                    ep,
                );
                for (idx, (&g, &w)) in got.data().iter().zip(&want).enumerate() {
                    let err = (g as f64 - w).abs();
                    assert!(
                        err <= tol,
                        "LtGEMM {dt:?} ta={ta} tb={tb} ep={ep:?} idx={idx}: got={g} want={w} err={err}"
                    );
                }
            }
        }

        // 4. Strided Batched BMM with broadcast (stride_b = 0) via CublasLtHeuristic!
        {
            let (batch, m, n, k) = (4, 32, 48, 64);
            let a_h = TypedTensor::from(
                Tensor::from_vec([batch, m, k], det_vec(batch * m * k, 71, 0.35)).unwrap(),
            )
            .cast(dt)
            .unwrap();
            let b_h =
                TypedTensor::from(Tensor::from_vec([1, k, n], det_vec(k * n, 72, 0.35)).unwrap())
                    .cast(dt)
                    .unwrap();
            let d_a = cuda.upload_typed(&a_h).unwrap();
            let d_b = cuda.upload_typed(&b_h).unwrap();
            let mut d_c = cuda.zeros_typed(dt, [batch, m, n]).unwrap();
            let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, false);
            desc.batch_count = batch;
            desc.stride_a = (m * k) as i64;
            desc.stride_b = 0; // broadcast B across all batches!
            desc.stride_c = (m * n) as i64;
            let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
            assert_eq!(plan.route(), CublasLtRoute::CublasLtHeuristic);
            plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)
                .unwrap();

            let got = cuda.download_typed(&d_c).unwrap().to_f32().unwrap();
            let a_q = a_h.to_f32().unwrap();
            let b_q = b_h.to_f32().unwrap();
            for bi in 0..batch {
                let want = ref_gemm_f64(
                    &a_q.data()[bi * m * k..(bi + 1) * m * k],
                    b_q.data(),
                    None,
                    &vec![0.0; m * n],
                    m,
                    n,
                    k,
                    false,
                    false,
                    1.0,
                    0.0,
                    MatmulEpilogue::None,
                );
                for (idx, (&g, &w)) in got.data()[bi * m * n..(bi + 1) * m * n]
                    .iter()
                    .zip(&want)
                    .enumerate()
                {
                    assert!(
                        (g as f64 - w).abs() <= tol,
                        "LtBMM {dt:?} b={bi} idx={idx}: got={g} want={w}"
                    );
                }
            }
        }
    }

    // 5. Strict-FP32 session must reject TF32 cublasLt plan, and missing/extra bias must be rejected.
    let strict_cuda = Cuda::new(0).unwrap();
    let mut tf32_desc = CublasLtDesc::dense_2d(DType::F32, 32, 32, 32, false, false);
    tf32_desc.use_tf32 = true;
    assert!(CublasLtMatmulPlan::new(&strict_cuda, tf32_desc).is_err());

    let mut bias_desc = CublasLtDesc::dense_2d(DType::F16, 4, 32, 32, false, true);
    bias_desc.epilogue = MatmulEpilogue::Bias;
    let bias_plan = CublasLtMatmulPlan::new(&cuda, bias_desc).unwrap();
    let da = cuda.zeros_typed(DType::F16, [4, 32]).unwrap();
    let db = cuda.zeros_typed(DType::F16, [32, 32]).unwrap();
    let mut dc = cuda.zeros_typed(DType::F16, [4, 32]).unwrap();
    assert!(
        bias_plan
            .run_typed(&da, &db, None, &mut dc, 1.0, 0.0)
            .is_err()
    );
}

#[test]
fn typed_tape_uses_cublaslt_for_matmul_and_bmm_with_cuda_graph() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let mut dtypes = vec![DType::F16];
    if cuda.supports_bf16_tensor_cores() {
        dtypes.push(DType::Bf16);
    }

    for dt in dtypes {
        // Build a graph exercising:
        // 1. Broadcast 4D BMM: Q[2, 4, 16, 32] @ K^T[2, 1, 32, 16] (via permute)
        // 2. Reshape + Matmul with transposed weight W^T[16, 16]
        // 3. Explicit Cast -> F32 -> Square -> Mean loss
        let mut b = Builder::new().unwrap();
        let q = b.leaf_typed([2, 4, 16, 32], dt, true).unwrap();
        let k = b.leaf_typed([2, 1, 16, 32], dt, true).unwrap();
        let w = b.leaf_typed([16, 16], DType::F32, true).unwrap();

        let kt = b.permute(k, &[0, 1, 3, 2]).unwrap();
        let scores = b.bmm(q, kt).unwrap(); // [2, 4, 16, 16]
        let flat = b.reshape(scores, [128, 16]).unwrap();
        let w_low = b.cast(w, dt).unwrap();
        let wt = b.permute(w_low, &[1, 0]).unwrap();
        let proj = b.matmul(flat, wt).unwrap(); // [128, 16]
        let act = b.unary(UnaryOp::Silu, proj).unwrap();
        let out_f32 = b.cast(act, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, out_f32).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let h_q = TypedTensor::from(
            Tensor::from_vec([2, 4, 16, 32], det_vec(2 * 4 * 16 * 32, 81, 0.3)).unwrap(),
        )
        .cast(dt)
        .unwrap();
        let h_k = TypedTensor::from(
            Tensor::from_vec([2, 1, 16, 32], det_vec(2 * 16 * 32, 82, 0.3)).unwrap(),
        )
        .cast(dt)
        .unwrap();
        let h_w = TypedTensor::F32(Tensor::from_vec([16, 16], det_vec(256, 83, 0.25)).unwrap());

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(q, Shared::new(h_q.clone()).unwrap()),
                Binding::new(k, Shared::new(h_k.clone()).unwrap()),
                Binding::new(w, Shared::new(h_w.clone()).unwrap()),
            ],
        )
        .unwrap();
        let mut gpu_tape = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q, Shared::new(cuda.upload_typed(&h_q).unwrap()).unwrap()),
                Binding::new(k, Shared::new(cuda.upload_typed(&h_k).unwrap()).unwrap()),
                Binding::new(w, Shared::new(cuda.upload_typed(&h_w).unwrap()).unwrap()),
            ],
        )
        .unwrap();

        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.forward().unwrap();
        gpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.synchronize().unwrap();

        let tol = if dt == DType::Bf16 { 1.5e-2 } else { 5e-3 };
        let c_loss = cpu_tape
            .output(loss)
            .unwrap()
            .storage()
            .as_f32()
            .unwrap()
            .data()[0];
        let g_loss = cuda
            .download_typed(gpu_tape.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(
            (c_loss - g_loss).abs() <= tol,
            "{dt:?} loss: cpu={c_loss} gpu={g_loss}"
        );

        for leaf in [q, k, w] {
            let cg = cpu_tape.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gpu_tape.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            for (idx, (&c, &g)) in cg.data().iter().zip(gg.data()).enumerate() {
                assert!(
                    (c - g).abs() <= tol,
                    "{dt:?} grad mismatch leaf={leaf:?} idx={idx}: cpu={c} gpu={g}"
                );
            }
        }

        // Verify CUDA Graph capture/replay executes 4 SGD steps cleanly and lowers loss.
        for step in 0..4 {
            gpu_tape.step_scalar_captured(&[q, k, w], 0.1).unwrap();
            if step >= 1 {
                assert!(gpu_tape.has_captured_graph());
            }
        }
        gpu_tape.synchronize().unwrap();
        gpu_tape.forward().unwrap();
        let final_loss = cuda
            .download_typed(gpu_tape.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(final_loss.is_finite() && final_loss < g_loss);
    }

    // Also verify low-batch M=4 Matmul inside TypedTape uses WarpGemv and matches CPU!
    let mut b2 = Builder::new().unwrap();
    let x = b2.leaf_typed([4, 128], DType::F16, false).unwrap();
    let w = b2.leaf_typed([256, 128], DType::F16, true).unwrap();
    let wt = b2.permute(w, &[1, 0]).unwrap();
    let y = b2.matmul(x, wt).unwrap();
    let yf = b2.cast(y, DType::F32).unwrap();
    let sq = b2.binary(BinaryOp::Mul, yf, yf).unwrap();
    let loss = b2.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let p2 = b2.finish(&[loss]).unwrap();

    let hx = TypedTensor::from(Tensor::from_vec([4, 128], det_vec(512, 91, 0.3)).unwrap())
        .cast(DType::F16)
        .unwrap();
    let hw = TypedTensor::from(Tensor::from_vec([256, 128], det_vec(256 * 128, 92, 0.2)).unwrap())
        .cast(DType::F16)
        .unwrap();
    let mut ct2 = CpuTypedTape::new(
        Cpu::Reference,
        &p2,
        &[
            Binding::new(x, Shared::new(hx.clone()).unwrap()),
            Binding::new(w, Shared::new(hw.clone()).unwrap()),
        ],
    )
    .unwrap();
    let mut gt2 = CudaTypedTape::new(
        &cuda,
        &p2,
        &[
            Binding::new(x, Shared::new(cuda.upload_typed(&hx).unwrap()).unwrap()),
            Binding::new(w, Shared::new(cuda.upload_typed(&hw).unwrap()).unwrap()),
        ],
    )
    .unwrap();
    ct2.forward().unwrap();
    ct2.backward_scalar(GradientMode::Overwrite).unwrap();
    gt2.forward().unwrap();
    gt2.backward_scalar(GradientMode::Overwrite).unwrap();
    gt2.synchronize().unwrap();
    let cl2 = ct2.output(loss).unwrap().storage().as_f32().unwrap().data()[0];
    let gl2 = cuda
        .download_typed(gt2.output(loss).unwrap().storage())
        .unwrap()
        .as_f32()
        .unwrap()
        .data()[0];
    assert!(
        (cl2 - gl2).abs() <= 5e-3,
        "M=4 GEMV TypedTape loss: cpu={cl2} gpu={gl2}"
    );
}
