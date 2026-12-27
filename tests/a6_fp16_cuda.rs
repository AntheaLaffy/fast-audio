#![cfg(feature = "cuda")]

use fast_audio::{
    AdamWConfig, BinaryOp, Checkpoint, DType, F16Tensor, GradScalerConfig, GradScalerState,
    GradientMode, Layout, PrecisionPolicy, ReduceOp, SdpaSpec, Shared, Tensor, TypedTensor,
    UnaryOp,
    autograd::{Binding, Builder, Seed},
    cpu::{self, Cpu, TypedTape as CpuTypedTape},
    cuda::{
        self, CublasLtDesc, CublasLtMatmulPlan, CublasLtRoute, Cuda, DeviceF16Tensor,
        DeviceTypedTensor, F16SdpaPlan, F16SdpaStrides, MatmulEpilogue, TypedTape,
    },
    f32_to_f16,
};
#[cfg(feature = "cudnn")]
use fast_audio::{
    Conv1dSpec, Conv2dSpec, ConvTranspose1dSpec,
    cuda::{
        ConvEpilogue, ConvGraphOp, ConvLayout, ConvolutionPolicy, CudnnTcConvDesc, CudnnTcConvPlan,
    },
};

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

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs_diff_f64(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    got.iter()
        .zip(expected.iter())
        .map(|(&g, &e)| (g as f64 - e).abs())
        .fold(0.0_f64, f64::max)
}

fn f32_bits(t: &Tensor) -> Vec<u32> {
    t.data().iter().map(|v| v.to_bits()).collect()
}

fn upload_f16(cuda: &Cuda, dims: &[usize], data: &[f32]) -> (DeviceF16Tensor, Vec<f32>) {
    let t = Tensor::from_vec(dims, data.to_vec()).unwrap();
    let f16 = F16Tensor::from_f32(&t).unwrap();
    let rt = f16.to_f32().unwrap().data().to_vec();
    let dev = cuda.upload_f16(&f16).unwrap();
    (dev, rt)
}

fn download_f16_f32(cuda: &Cuda, dev: &DeviceF16Tensor) -> Vec<f32> {
    cuda.download_f16(dev)
        .unwrap()
        .to_f32()
        .unwrap()
        .data()
        .to_vec()
}

struct Fp64SdpaOut {
    o: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
}

fn fp64_sdpa_ref(spec: SdpaSpec, q: &[f32], k: &[f32], v: &[f32], dout: &[f32]) -> Fp64SdpaOut {
    let b = spec.batch();
    let hq = spec.num_heads();
    let hkv = spec.num_kv_heads();
    let gqa = hq / hkv;
    let tq = spec.seq_q();
    let tk = spec.seq_k();
    let d = spec.head_dim();
    let scale = spec.scale() as f64;
    let causal = spec.is_causal();

    let mut o = vec![0.0_f64; b * hq * tq * d];
    let mut dq = vec![0.0_f64; b * hq * tq * d];
    let mut dk = vec![0.0_f64; b * hkv * tk * d];
    let mut dv = vec![0.0_f64; b * hkv * tk * d];

    for bi in 0..b {
        for hi in 0..hq {
            let hki = hi / gqa;
            let q_off = (bi * hq + hi) * tq * d;
            let k_off = (bi * hkv + hki) * tk * d;
            for qi in 0..tq {
                let k_end = if causal { (qi + 1).min(tk) } else { tk };
                let mut max_s = f64::NEG_INFINITY;
                let mut scores = vec![0.0_f64; k_end];
                for ki in 0..k_end {
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        dot += q[q_off + qi * d + di] as f64 * k[k_off + ki * d + di] as f64;
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0_f64;
                let mut probs = vec![0.0_f64; k_end];
                for ki in 0..k_end {
                    let p = (scores[ki] - max_s).exp();
                    probs[ki] = p;
                    sum_e += p;
                }
                let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for p in &mut probs {
                    *p *= inv_sum;
                }
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..k_end {
                        acc += probs[ki] * v[k_off + ki * d + di] as f64;
                    }
                    o[q_off + qi * d + di] = acc;
                }
                let mut d_row = 0.0_f64;
                for di in 0..d {
                    d_row += o[q_off + qi * d + di] * dout[q_off + qi * d + di] as f64;
                }
                for ki in 0..k_end {
                    let p = probs[ki];
                    let mut dp = 0.0_f64;
                    for di in 0..d {
                        let do_val = dout[q_off + qi * d + di] as f64;
                        dp += do_val * v[k_off + ki * d + di] as f64;
                        dv[k_off + ki * d + di] += p * do_val;
                    }
                    let ds = p * (dp - d_row) * scale;
                    for di in 0..d {
                        dq[q_off + qi * d + di] += ds * k[k_off + ki * d + di] as f64;
                        dk[k_off + ki * d + di] += ds * q[q_off + qi * d + di] as f64;
                    }
                }
            }
        }
    }
    Fp64SdpaOut { o, dq, dk, dv }
}

fn ref_matmul_act(x: f64, ep: MatmulEpilogue) -> f64 {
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
            out[r * n + c] = ref_matmul_act(val, ep);
        }
    }
    out
}

#[cfg(feature = "cudnn")]
fn nchw_to_nhwc(src: &[f32], n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..n {
        for ci in 0..c {
            for hi in 0..h {
                for wi in 0..w {
                    dst[((bi * h + hi) * w + wi) * c + ci] = src[((bi * c + ci) * h + hi) * w + wi];
                }
            }
        }
    }
    dst
}

#[cfg(feature = "cudnn")]
fn nhwc_to_nchw(src: &[f32], n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..n {
        for ci in 0..c {
            for hi in 0..h {
                for wi in 0..w {
                    dst[((bi * c + ci) * h + hi) * w + wi] = src[((bi * h + hi) * w + wi) * c + ci];
                }
            }
        }
    }
    dst
}

#[cfg(feature = "cudnn")]
fn ref_conv_ep(x: f64, ep: ConvEpilogue) -> f64 {
    match ep {
        ConvEpilogue::None | ConvEpilogue::Bias => x,
        ConvEpilogue::Relu | ConvEpilogue::ReluBias => x.max(0.0),
        ConvEpilogue::Silu | ConvEpilogue::SiluBias => x / (1.0 + (-x).exp()),
        ConvEpilogue::Gelu | ConvEpilogue::GeluBias => {
            let s = (2.0_f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (s * (x + 0.044715 * x * x * x)).tanh())
        }
    }
}

#[test]
fn f16_sdpa_plan_fwd_bwd_mha_gqa_causal_strided_and_infer() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed).unwrap();
    assert!(cuda.supports_fp16_tensor_cores());
    let has_sm80_fused_bwd = cuda.compute_capability().unwrap().0 >= 8;

    // Covers TC head dims D in {32, 64, 80, 96, 128, 256} + non-TC fallback D = 48,
    // MHA & GQA (h_q=8, h_kv=2), causal & non-causal, and non-multiple T (including T = 73).
    let cases = [
        (2, 4, 4, 73, 109, 32, false),
        (2, 8, 2, 73, 73, 64, true),
        (1, 4, 2, 73, 73, 80, true),
        (1, 4, 4, 65, 97, 96, false),
        (2, 8, 2, 73, 73, 128, true),
        (1, 4, 2, 71, 71, 256, true),
        (1, 4, 2, 37, 45, 48, true),
    ];

    for (idx, &(b, hq, hkv, tq, tk, d, causal)) in cases.iter().enumerate() {
        let spec = SdpaSpec::new(b, hq, hkv, tq, tk, d, None, causal).unwrap();
        let (dq_d, q_rt) = upload_f16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 1 + idx as u64, 0.7),
        );
        let (dk_d, k_rt) = upload_f16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 11 + idx as u64, 0.7),
        );
        let (dv_d, v_rt) = upload_f16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 21 + idx as u64, 0.7),
        );
        let (ddo_d, do_rt) = upload_f16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 31 + idx as u64, 0.7),
        );

        let ref_out = fp64_sdpa_ref(spec, &q_rt, &k_rt, &v_rt, &do_rt);

        let mut train_plan = F16SdpaPlan::new(&cuda, spec).unwrap();
        let expected_ws = if has_sm80_fused_bwd && matches!(d, 64 | 96 | 128 | 256) {
            (2 * b * hq * tq + b * hq * tq * d) * size_of::<f32>()
        } else {
            2 * b * hq * tq * size_of::<f32>()
        };
        assert_eq!(
            train_plan.workspace_bytes(),
            expected_ws,
            "unexpected F16SdpaPlan workspace size for D={d}"
        );

        let mut o_dev = cuda.zeros_f16([b, hq, tq, d]).unwrap();
        train_plan.forward(&dq_d, &dk_d, &dv_d, &mut o_dev).unwrap();

        let mut grad_q = cuda.zeros_f16([b, hq, tq, d]).unwrap();
        let mut grad_k = cuda.zeros_f16([b, hkv, tk, d]).unwrap();
        let mut grad_v = cuda.zeros_f16([b, hkv, tk, d]).unwrap();
        train_plan
            .backward(
                &dq_d,
                &dk_d,
                &dv_d,
                &o_dev,
                &ddo_d,
                &mut grad_q,
                &mut grad_k,
                &mut grad_v,
                GradientMode::Overwrite,
            )
            .unwrap();
        cuda.synchronize().unwrap();

        let o_host = download_f16_f32(&cuda, &o_dev);
        let dq_host = download_f16_f32(&cuda, &grad_q);
        let dk_host = download_f16_f32(&cuda, &grad_k);
        let dv_host = download_f16_f32(&cuda, &grad_v);

        let o_err = max_abs_diff_f64(&o_host, &ref_out.o);
        let dq_err = max_abs_diff_f64(&dq_host, &ref_out.dq);
        let dk_err = max_abs_diff_f64(&dk_host, &ref_out.dk);
        let dv_err = max_abs_diff_f64(&dv_host, &ref_out.dv);
        assert!(o_err <= 1e-2, "case {idx} D={d} O err={o_err}");
        assert!(dq_err <= 2e-2, "case {idx} D={d} dQ err={dq_err}");
        assert!(dk_err <= 3e-2, "case {idx} D={d} dK err={dk_err}");
        assert!(dv_err <= 2e-2, "case {idx} D={d} dV err={dv_err}");

        // Inference-only zero-workspace plan: workspace_bytes() == 0, exact forward parity, rejects backward.
        let mut infer_plan = F16SdpaPlan::new_inference(&cuda, spec).unwrap();
        assert_eq!(infer_plan.workspace_bytes(), 0);
        let mut o_inf = cuda.zeros_f16([b, hq, tq, d]).unwrap();
        infer_plan
            .forward_infer(&dq_d, &dk_d, &dv_d, &mut o_inf)
            .unwrap();
        cuda.synchronize().unwrap();
        let o_inf_host = download_f16_f32(&cuda, &o_inf);
        assert_eq!(
            o_inf_host, o_host,
            "case {idx} D={d}: inference forward must match training forward"
        );
        assert!(
            infer_plan
                .backward(
                    &dq_d,
                    &dk_d,
                    &dv_d,
                    &o_inf,
                    &ddo_d,
                    &mut grad_q,
                    &mut grad_k,
                    &mut grad_v,
                    GradientMode::Overwrite,
                )
                .is_err()
        );

        // Verify GradientMode::Accumulate doubles dQ, dK, dV cleanly.
        train_plan
            .backward(
                &dq_d,
                &dk_d,
                &dv_d,
                &o_dev,
                &ddo_d,
                &mut grad_q,
                &mut grad_k,
                &mut grad_v,
                GradientMode::Accumulate,
            )
            .unwrap();
        cuda.synchronize().unwrap();
        let dq2_ref: Vec<f64> = ref_out.dq.iter().map(|v| v * 2.0).collect();
        let dk2_ref: Vec<f64> = ref_out.dk.iter().map(|v| v * 2.0).collect();
        let dv2_ref: Vec<f64> = ref_out.dv.iter().map(|v| v * 2.0).collect();
        assert!(max_abs_diff_f64(&download_f16_f32(&cuda, &grad_q), &dq2_ref) <= 4e-2);
        assert!(max_abs_diff_f64(&download_f16_f32(&cuda, &grad_k), &dk2_ref) <= 6e-2);
        assert!(max_abs_diff_f64(&download_f16_f32(&cuda, &grad_v), &dv2_ref) <= 4e-2);
    }

    // Zero-copy strided [B, T, H, D] layout (GQA h_q=8, h_kv=2, T=73, D in {64, 128}, causal):
    // forward_strided, forward_strided_infer, and backward_strided (Overwrite + Accumulate).
    for &d in &[64usize, 128] {
        let (b, hq, hkv, t) = (2, 8, 2, 73);
        let spec = SdpaSpec::new(b, hq, hkv, t, t, d, None, true).unwrap();

        let to_bthd = |src: &[f32], heads: usize| -> Vec<f32> {
            let mut dst = vec![0.0_f32; src.len()];
            for bi in 0..b {
                for hi in 0..heads {
                    for ti in 0..t {
                        for di in 0..d {
                            dst[((bi * t + ti) * heads + hi) * d + di] =
                                src[((bi * heads + hi) * t + ti) * d + di];
                        }
                    }
                }
            }
            dst
        };
        let from_bthd = |src: &[f32], heads: usize| -> Vec<f32> {
            let mut dst = vec![0.0_f32; src.len()];
            for bi in 0..b {
                for hi in 0..heads {
                    for ti in 0..t {
                        for di in 0..d {
                            dst[((bi * heads + hi) * t + ti) * d + di] =
                                src[((bi * t + ti) * heads + hi) * d + di];
                        }
                    }
                }
            }
            dst
        };

        let q_bhtd = det_vec(b * hq * t * d, 101 + d as u64, 0.6);
        let k_bhtd = det_vec(b * hkv * t * d, 102 + d as u64, 0.6);
        let v_bhtd = det_vec(b * hkv * t * d, 103 + d as u64, 0.6);
        let do_bhtd = det_vec(b * hq * t * d, 104 + d as u64, 0.6);

        let (dq_d, q_rt) = upload_f16(&cuda, &[b, t, hq, d], &to_bthd(&q_bhtd, hq));
        let (dk_d, k_rt) = upload_f16(&cuda, &[b, t, hkv, d], &to_bthd(&k_bhtd, hkv));
        let (dv_d, v_rt) = upload_f16(&cuda, &[b, t, hkv, d], &to_bthd(&v_bhtd, hkv));
        let (ddo_d, do_rt) = upload_f16(&cuda, &[b, t, hq, d], &to_bthd(&do_bhtd, hq));

        let ref_out = fp64_sdpa_ref(
            spec,
            &from_bthd(&q_rt, hq),
            &from_bthd(&k_rt, hkv),
            &from_bthd(&v_rt, hkv),
            &from_bthd(&do_rt, hq),
        );

        let sq = F16SdpaStrides::bthd(t, hq, d);
        let sk = F16SdpaStrides::bthd(t, hkv, d);

        let mut plan = F16SdpaPlan::new(&cuda, spec).unwrap();
        let mut infer_plan = F16SdpaPlan::new_inference(&cuda, spec).unwrap();
        assert_eq!(infer_plan.workspace_bytes(), 0);

        let mut o_d = cuda.zeros_f16([b, t, hq, d]).unwrap();
        let mut o_inf_d = cuda.zeros_f16([b, t, hq, d]).unwrap();
        let mut gq_d = cuda.zeros_f16([b, t, hq, d]).unwrap();
        let mut gk_d = cuda.zeros_f16([b, t, hkv, d]).unwrap();
        let mut gv_d = cuda.zeros_f16([b, t, hkv, d]).unwrap();

        plan.forward_strided(&dq_d, 0, sq, &dk_d, 0, sk, &dv_d, 0, sk, &mut o_d, 0, sq)
            .unwrap();
        infer_plan
            .forward_strided_infer(
                &dq_d,
                0,
                sq,
                &dk_d,
                0,
                sk,
                &dv_d,
                0,
                sk,
                &mut o_inf_d,
                0,
                sq,
            )
            .unwrap();
        plan.backward_strided(
            &dq_d,
            0,
            sq,
            &dk_d,
            0,
            sk,
            &dv_d,
            0,
            sk,
            &o_d,
            0,
            sq,
            &ddo_d,
            0,
            sq,
            &mut gq_d,
            0,
            sq,
            &mut gk_d,
            0,
            sk,
            &mut gv_d,
            0,
            sk,
            GradientMode::Overwrite,
        )
        .unwrap();
        cuda.synchronize().unwrap();

        let o_bhtd = from_bthd(&download_f16_f32(&cuda, &o_d), hq);
        let o_inf_bhtd = from_bthd(&download_f16_f32(&cuda, &o_inf_d), hq);
        assert_eq!(o_bhtd, o_inf_bhtd);
        assert!(max_abs_diff_f64(&o_bhtd, &ref_out.o) <= 1e-2);
        assert!(
            max_abs_diff_f64(&from_bthd(&download_f16_f32(&cuda, &gq_d), hq), &ref_out.dq) <= 2e-2
        );
        assert!(
            max_abs_diff_f64(
                &from_bthd(&download_f16_f32(&cuda, &gk_d), hkv),
                &ref_out.dk
            ) <= 3e-2
        );
        assert!(
            max_abs_diff_f64(
                &from_bthd(&download_f16_f32(&cuda, &gv_d), hkv),
                &ref_out.dv
            ) <= 2e-2
        );

        plan.backward_strided(
            &dq_d,
            0,
            sq,
            &dk_d,
            0,
            sk,
            &dv_d,
            0,
            sk,
            &o_d,
            0,
            sq,
            &ddo_d,
            0,
            sq,
            &mut gq_d,
            0,
            sq,
            &mut gk_d,
            0,
            sk,
            &mut gv_d,
            0,
            sk,
            GradientMode::Accumulate,
        )
        .unwrap();
        cuda.synchronize().unwrap();
        let dq2: Vec<f64> = ref_out.dq.iter().map(|v| v * 2.0).collect();
        let dk2: Vec<f64> = ref_out.dk.iter().map(|v| v * 2.0).collect();
        let dv2: Vec<f64> = ref_out.dv.iter().map(|v| v * 2.0).collect();
        assert!(max_abs_diff_f64(&from_bthd(&download_f16_f32(&cuda, &gq_d), hq), &dq2) <= 4e-2);
        assert!(max_abs_diff_f64(&from_bthd(&download_f16_f32(&cuda, &gk_d), hkv), &dk2) <= 6e-2);
        assert!(max_abs_diff_f64(&from_bthd(&download_f16_f32(&cuda, &gv_d), hkv), &dv2) <= 4e-2);
    }
}

#[test]
fn f16_cublaslt_gemm_gemv_and_cudnn_conv() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed).unwrap();
    let tol = 1.5e-2;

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

    // 1. F16 Low-batch GEMV NT (M = 1..=4, aligned N=256, K=128 + odd N=37, K=53) across epilogues.
    for &(m, n, k) in &[
        (1usize, 256usize, 128usize),
        (2, 256, 128),
        (3, 256, 128),
        (4, 256, 128),
        (1, 37, 53),
        (4, 37, 53),
    ] {
        for &ep in &epilogues {
            let a_h = TypedTensor::from(Tensor::from_vec([m, k], det_vec(m * k, 11, 0.5)).unwrap())
                .cast(DType::F16)
                .unwrap();
            let b_h = TypedTensor::from(Tensor::from_vec([n, k], det_vec(n * k, 22, 0.5)).unwrap())
                .cast(DType::F16)
                .unwrap();
            let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 33, 0.3)).unwrap())
                .cast(DType::F16)
                .unwrap();
            let c0_h =
                TypedTensor::from(Tensor::from_vec([m, n], det_vec(m * n, 44, 0.2)).unwrap())
                    .cast(DType::F16)
                    .unwrap();

            let d_a = cuda.upload_typed(&a_h).unwrap();
            let d_b = cuda.upload_typed(&b_h).unwrap();
            let d_bias = cuda.upload_typed(&bias_h).unwrap();
            let mut d_c = cuda.upload_typed(&c0_h).unwrap();

            let mut desc = CublasLtDesc::dense_2d(DType::F16, m, n, k, false, true);
            desc.epilogue = ep;
            let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
            assert_eq!(plan.route(), CublasLtRoute::WarpGemvNt);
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
            assert!(
                max_abs_diff_f64(got.data(), &want) <= tol,
                "F16 GEMV NT m={m} n={n} k={k} ep={ep:?} exceeded tol"
            );
        }
    }

    // 2. F16 Low-batch GEMV NN (M = 1..=4, trans_b = false) with fused Bias/ReLU/GELU/SiLU epilogues.
    for (m_idx, &m) in [1usize, 2, 3, 4].iter().enumerate() {
        let ep = [
            MatmulEpilogue::Bias,
            MatmulEpilogue::ReluBias,
            MatmulEpilogue::GeluBias,
            MatmulEpilogue::SiluBias,
        ][m_idx];
        let (n, k) = (128, 64);
        let a_h = TypedTensor::from(Tensor::from_vec([m, k], det_vec(m * k, 51, 0.5)).unwrap())
            .cast(DType::F16)
            .unwrap();
        let b_h = TypedTensor::from(Tensor::from_vec([k, n], det_vec(k * n, 52, 0.5)).unwrap())
            .cast(DType::F16)
            .unwrap();
        let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 53, 0.25)).unwrap())
            .cast(DType::F16)
            .unwrap();

        let d_a = cuda.upload_typed(&a_h).unwrap();
        let d_b = cuda.upload_typed(&b_h).unwrap();
        let d_bias = cuda.upload_typed(&bias_h).unwrap();
        let mut d_c = cuda.zeros_typed(DType::F16, [m, n]).unwrap();

        let mut desc = CublasLtDesc::dense_2d(DType::F16, m, n, k, false, false);
        desc.epilogue = ep;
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
            ep,
        );
        assert!(
            max_abs_diff_f64(got.data(), &want) <= tol,
            "F16 GEMV NN m={m} ep={ep:?} exceeded tol"
        );
    }

    // 3. F16 Dense GEMM (M=64, N=96, K=80) across all 4 transpose combos & all epilogues.
    for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
        let (m, n, k) = (64, 96, 80);
        let a_shape = if ta { [k, m] } else { [m, k] };
        let b_shape = if tb { [n, k] } else { [k, n] };
        let a_h = TypedTensor::from(Tensor::from_vec(a_shape, det_vec(m * k, 61, 0.4)).unwrap())
            .cast(DType::F16)
            .unwrap();
        let b_h = TypedTensor::from(Tensor::from_vec(b_shape, det_vec(n * k, 62, 0.4)).unwrap())
            .cast(DType::F16)
            .unwrap();
        let bias_h = TypedTensor::from(Tensor::from_vec([n], det_vec(n, 63, 0.25)).unwrap())
            .cast(DType::F16)
            .unwrap();
        let d_a = cuda.upload_typed(&a_h).unwrap();
        let d_b = cuda.upload_typed(&b_h).unwrap();
        let d_bias = cuda.upload_typed(&bias_h).unwrap();

        for &ep in &epilogues {
            let mut d_c = cuda.zeros_typed(DType::F16, [m, n]).unwrap();
            let mut desc = CublasLtDesc::dense_2d(DType::F16, m, n, k, ta, tb);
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
            assert!(
                max_abs_diff_f64(got.data(), &want) <= tol,
                "F16 LtGEMM ta={ta} tb={tb} ep={ep:?} exceeded tol"
            );
        }
    }

    // 4. F16 Strided BMM (both broadcast stride_b=0 and non-broadcast).
    for &broadcast_b in &[true, false] {
        let (batch, m, n, k) = (4, 32, 48, 64);
        let a_h = TypedTensor::from(
            Tensor::from_vec([batch, m, k], det_vec(batch * m * k, 71, 0.35)).unwrap(),
        )
        .cast(DType::F16)
        .unwrap();
        let b_batch = if broadcast_b { 1 } else { batch };
        let b_h = TypedTensor::from(
            Tensor::from_vec([b_batch, k, n], det_vec(b_batch * k * n, 72, 0.35)).unwrap(),
        )
        .cast(DType::F16)
        .unwrap();
        let d_a = cuda.upload_typed(&a_h).unwrap();
        let d_b = cuda.upload_typed(&b_h).unwrap();
        let mut d_c = cuda.zeros_typed(DType::F16, [batch, m, n]).unwrap();

        let mut desc = CublasLtDesc::dense_2d(DType::F16, m, n, k, false, false);
        desc.batch_count = batch;
        desc.stride_a = (m * k) as i64;
        desc.stride_b = if broadcast_b { 0 } else { (k * n) as i64 };
        desc.stride_c = (m * n) as i64;
        let plan = CublasLtMatmulPlan::new(&cuda, desc).unwrap();
        assert_eq!(plan.route(), CublasLtRoute::CublasLtHeuristic);
        plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)
            .unwrap();

        let got = cuda.download_typed(&d_c).unwrap().to_f32().unwrap();
        let a_q = a_h.to_f32().unwrap();
        let b_q = b_h.to_f32().unwrap();
        for bi in 0..batch {
            let b_off = if broadcast_b { 0 } else { bi * k * n };
            let want = ref_gemm_f64(
                &a_q.data()[bi * m * k..(bi + 1) * m * k],
                &b_q.data()[b_off..b_off + k * n],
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
            assert!(
                max_abs_diff_f64(&got.data()[bi * m * n..(bi + 1) * m * n], &want) <= tol,
                "F16 Strided BMM broadcast={broadcast_b} b={bi} exceeded tol"
            );
        }
    }

    // 5. cuDNN v9 FP16 Tensor Core Conv1d, Conv2d, and ConvTranspose1d (NCHW + NHWC, Fwd/dX/dW).
    #[cfg(feature = "cudnn")]
    {
        // 5a. Conv1d (grouped, dilated, strided)
        let c1 = Conv1dSpec {
            batch: 2,
            in_channels: 16,
            out_channels: 16,
            input_len: 24,
            kernel: 3,
            stride: 2,
            padding: 1,
            dilation: 2,
            groups: 2,
        };
        let ol1 = c1.output_len().unwrap();
        let x1_f32 = Tensor::from_vec([2, 16, 24], det_vec(2 * 16 * 24, 111, 0.4)).unwrap();
        let w1_f32 = Tensor::from_vec([16, 8, 3], det_vec(16 * 8 * 3, 112, 0.3)).unwrap();
        let b1_f32 = Tensor::from_vec([16], det_vec(16, 113, 0.2)).unwrap();
        let dy1_f32 = Tensor::from_vec([2, 16, ol1], det_vec(2 * 16 * ol1, 114, 0.3)).unwrap();

        let (y1_ref, dx1_ref, dw1_ref) = {
            let mut b = Builder::new().unwrap();
            let vx = b.leaf([2, 16, 24], true).unwrap();
            let vw = b.leaf([16, 8, 3], true).unwrap();
            let vy = b
                .conv1d(vx, vw, c1.stride, c1.padding, c1.dilation, c1.groups)
                .unwrap();
            let prog = b.finish(&[vy]).unwrap();
            let mut ct = CpuTypedTape::new(
                Cpu::Reference,
                &prog,
                &[
                    Binding::new(vx, Shared::new(TypedTensor::F32(x1_f32.clone())).unwrap()),
                    Binding::new(vw, Shared::new(TypedTensor::F32(w1_f32.clone())).unwrap()),
                ],
            )
            .unwrap();
            ct.forward().unwrap();
            let y_r = ct.output(vy).unwrap().storage().as_f32().unwrap().clone();
            let dy_l = Layout::contiguous([2, 16, ol1]).unwrap();
            ct.backward(
                &[Seed::new(vy, &TypedTensor::F32(dy1_f32.clone()), &dy_l)],
                GradientMode::Overwrite,
            )
            .unwrap();
            (
                y_r,
                ct.gradient(vx).unwrap().unwrap().as_f32().unwrap().clone(),
                ct.gradient(vw).unwrap().unwrap().as_f32().unwrap().clone(),
            )
        };

        for layout in [ConvLayout::Nchw, ConvLayout::Nhwc] {
            let xd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(x1_f32.data(), 2, 16, 1, 24)
            } else {
                x1_f32.data().to_vec()
            };
            let wd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(w1_f32.data(), 16, 8, 1, 3)
            } else {
                w1_f32.data().to_vec()
            };
            let dyd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(dy1_f32.data(), 2, 16, 1, ol1)
            } else {
                dy1_f32.data().to_vec()
            };

            let gx = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, 24], xd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gw = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([16, 8, 3], wd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gb = cuda
                .upload_typed(&TypedTensor::from(b1_f32.clone()).cast(DType::F16).unwrap())
                .unwrap();
            let gdy = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, ol1], dyd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();

            for ep in [
                ConvEpilogue::None,
                ConvEpilogue::Bias,
                ConvEpilogue::ReluBias,
                ConvEpilogue::SiluBias,
                ConvEpilogue::GeluBias,
            ] {
                let desc = CudnnTcConvDesc::from_conv1d(
                    c1,
                    DType::F16,
                    false,
                    ConvGraphOp::Forward,
                    layout,
                    layout,
                    ep,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap();
                let plan = CudnnTcConvPlan::new(&cuda, desc).unwrap();
                let mut gout = cuda.zeros_typed(DType::F16, [2, 16, ol1]).unwrap();
                plan.run_typed(
                    &gx,
                    &gw,
                    if ep.has_bias() { Some(&gb) } else { None },
                    &mut gout,
                    GradientMode::Overwrite,
                )
                .unwrap();
                let raw = cuda.download_typed(&gout).unwrap().to_f32().unwrap();
                let got = if layout == ConvLayout::Nhwc {
                    nhwc_to_nchw(raw.data(), 2, 16, 1, ol1)
                } else {
                    raw.data().to_vec()
                };
                for bi in 0..2 {
                    for ci in 0..16 {
                        for ti in 0..ol1 {
                            let idx = (bi * 16 + ci) * ol1 + ti;
                            let mut want = y1_ref.data()[idx] as f64;
                            if ep.has_bias() {
                                want += b1_f32.data()[ci] as f64;
                            }
                            want = ref_conv_ep(want, ep);
                            assert!(
                                (got[idx] as f64 - want).abs() <= tol,
                                "F16 Conv1d fwd {layout:?} {ep:?} idx={idx}"
                            );
                        }
                    }
                }
            }

            let dx_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv1d(
                    c1,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardData,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdx = cuda.zeros_typed(DType::F16, [2, 16, 24]).unwrap();
            dx_plan
                .run_typed(&gdy, &gw, None, &mut gdx, GradientMode::Overwrite)
                .unwrap();
            dx_plan
                .run_typed(&gdy, &gw, None, &mut gdx, GradientMode::Accumulate)
                .unwrap();
            let raw_dx = cuda.download_typed(&gdx).unwrap().to_f32().unwrap();
            let got_dx = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dx.data(), 2, 16, 1, 24)
            } else {
                raw_dx.data().to_vec()
            };
            let dx2: Vec<f64> = dx1_ref.data().iter().map(|&v| v as f64 * 2.0).collect();
            assert!(max_abs_diff_f64(&got_dx, &dx2) <= tol * 2.0);

            let dw_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv1d(
                    c1,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardFilter,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdw = cuda.zeros_typed(DType::F16, [16, 8, 3]).unwrap();
            dw_plan
                .run_typed(&gx, &gdy, None, &mut gdw, GradientMode::Overwrite)
                .unwrap();
            dw_plan
                .run_typed(&gx, &gdy, None, &mut gdw, GradientMode::Accumulate)
                .unwrap();
            let raw_dw = cuda.download_typed(&gdw).unwrap().to_f32().unwrap();
            let got_dw = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dw.data(), 16, 8, 1, 3)
            } else {
                raw_dw.data().to_vec()
            };
            let dw2: Vec<f64> = dw1_ref.data().iter().map(|&v| v as f64 * 2.0).collect();
            assert!(max_abs_diff_f64(&got_dw, &dw2) <= tol * 2.5);
        }

        // 5b. Conv2d (grouped, strided, dilated, NCHW + NHWC, Fwd/dX/dW)
        let c2 = Conv2dSpec {
            batch: 2,
            in_channels: 16,
            out_channels: 16,
            input: [8, 10],
            kernel: [3, 3],
            stride: [2, 1],
            padding: [1, 2],
            dilation: [1, 2],
            groups: 2,
            transposed: false,
            output_padding: [0, 0],
        };
        let [_, _, oh2, ow2] = c2.output_shape().unwrap();
        let x2_f32 = Tensor::from_vec([2, 16, 8, 10], det_vec(2 * 16 * 8 * 10, 121, 0.4)).unwrap();
        let w2_f32 = Tensor::from_vec([16, 8, 3, 3], det_vec(16 * 8 * 3 * 3, 122, 0.3)).unwrap();
        let dy2_f32 =
            Tensor::from_vec([2, 16, oh2, ow2], det_vec(2 * 16 * oh2 * ow2, 123, 0.3)).unwrap();

        let (y2_ref, dx2_ref, dw2_ref) = {
            let mut b = Builder::new().unwrap();
            let vx = b.leaf([2, 16, 8, 10], true).unwrap();
            let vw = b.leaf([16, 8, 3, 3], true).unwrap();
            let vy = b
                .conv2d(vx, vw, c2.stride, c2.padding, c2.dilation, c2.groups)
                .unwrap();
            let prog = b.finish(&[vy]).unwrap();
            let mut ct = CpuTypedTape::new(
                Cpu::Reference,
                &prog,
                &[
                    Binding::new(vx, Shared::new(TypedTensor::F32(x2_f32.clone())).unwrap()),
                    Binding::new(vw, Shared::new(TypedTensor::F32(w2_f32.clone())).unwrap()),
                ],
            )
            .unwrap();
            ct.forward().unwrap();
            let y_r = ct.output(vy).unwrap().storage().as_f32().unwrap().clone();
            let dy_l = Layout::contiguous([2, 16, oh2, ow2]).unwrap();
            ct.backward(
                &[Seed::new(vy, &TypedTensor::F32(dy2_f32.clone()), &dy_l)],
                GradientMode::Overwrite,
            )
            .unwrap();
            (
                y_r,
                ct.gradient(vx).unwrap().unwrap().as_f32().unwrap().clone(),
                ct.gradient(vw).unwrap().unwrap().as_f32().unwrap().clone(),
            )
        };

        for layout in [ConvLayout::Nchw, ConvLayout::Nhwc] {
            let xd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(x2_f32.data(), 2, 16, 8, 10)
            } else {
                x2_f32.data().to_vec()
            };
            let wd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(w2_f32.data(), 16, 8, 3, 3)
            } else {
                w2_f32.data().to_vec()
            };
            let dyd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(dy2_f32.data(), 2, 16, oh2, ow2)
            } else {
                dy2_f32.data().to_vec()
            };

            let gx = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, 8, 10], xd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gw = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([16, 8, 3, 3], wd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gdy = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, oh2, ow2], dyd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();

            let fwd_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv2d(
                    c2,
                    DType::F16,
                    false,
                    ConvGraphOp::Forward,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::RequireDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            assert!(fwd_plan.info().deterministic);
            let mut gy = cuda.zeros_typed(DType::F16, [2, 16, oh2, ow2]).unwrap();
            fwd_plan
                .run_typed(&gx, &gw, None, &mut gy, GradientMode::Overwrite)
                .unwrap();
            let raw_y = cuda.download_typed(&gy).unwrap().to_f32().unwrap();
            let got_y = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_y.data(), 2, 16, oh2, ow2)
            } else {
                raw_y.data().to_vec()
            };
            let y2_f64: Vec<f64> = y2_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_y, &y2_f64) <= tol);

            let dx_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv2d(
                    c2,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardData,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdx = cuda.zeros_typed(DType::F16, [2, 16, 8, 10]).unwrap();
            dx_plan
                .run_typed(&gdy, &gw, None, &mut gdx, GradientMode::Overwrite)
                .unwrap();
            let raw_dx = cuda.download_typed(&gdx).unwrap().to_f32().unwrap();
            let got_dx = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dx.data(), 2, 16, 8, 10)
            } else {
                raw_dx.data().to_vec()
            };
            let dx2_f64: Vec<f64> = dx2_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_dx, &dx2_f64) <= tol);

            let dw_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv2d(
                    c2,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardFilter,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdw = cuda.zeros_typed(DType::F16, [16, 8, 3, 3]).unwrap();
            dw_plan
                .run_typed(&gx, &gdy, None, &mut gdw, GradientMode::Overwrite)
                .unwrap();
            let raw_dw = cuda.download_typed(&gdw).unwrap().to_f32().unwrap();
            let got_dw = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dw.data(), 16, 8, 3, 3)
            } else {
                raw_dw.data().to_vec()
            };
            let dw2_f64: Vec<f64> = dw2_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_dw, &dw2_f64) <= tol * 1.5);
        }

        // 5c. ConvTranspose1d (NCHW + NHWC, Forward + BackwardData + BackwardFilter)
        let ct1 = ConvTranspose1dSpec {
            batch: 2,
            in_channels: 16,
            out_channels: 8,
            input_len: 16,
            kernel: 4,
            stride: 2,
            padding: 1,
            output_padding: 1,
            dilation: 1,
            groups: 1,
        };
        let olt1 = ct1.output_len().unwrap();
        let xt_f32 = Tensor::from_vec([2, 16, 16], det_vec(2 * 16 * 16, 131, 0.35)).unwrap();
        let wt_f32 = Tensor::from_vec([16, 8, 4], det_vec(16 * 8 * 4, 132, 0.25)).unwrap();
        let dyt_f32 = Tensor::from_vec([2, 8, olt1], det_vec(2 * 8 * olt1, 133, 0.3)).unwrap();

        let (yt_ref, dxt_ref, dwt_ref) = {
            let mut b = Builder::new().unwrap();
            let vx = b.leaf([2, 16, 16], true).unwrap();
            let vw = b.leaf([16, 8, 4], true).unwrap();
            let vy = b
                .conv_transpose1d(
                    vx,
                    vw,
                    ct1.stride,
                    ct1.padding,
                    ct1.output_padding,
                    ct1.dilation,
                    ct1.groups,
                )
                .unwrap();
            let prog = b.finish(&[vy]).unwrap();
            let mut ct = CpuTypedTape::new(
                Cpu::Reference,
                &prog,
                &[
                    Binding::new(vx, Shared::new(TypedTensor::F32(xt_f32.clone())).unwrap()),
                    Binding::new(vw, Shared::new(TypedTensor::F32(wt_f32.clone())).unwrap()),
                ],
            )
            .unwrap();
            ct.forward().unwrap();
            let y_r = ct.output(vy).unwrap().storage().as_f32().unwrap().clone();
            let dy_l = Layout::contiguous([2, 8, olt1]).unwrap();
            ct.backward(
                &[Seed::new(vy, &TypedTensor::F32(dyt_f32.clone()), &dy_l)],
                GradientMode::Overwrite,
            )
            .unwrap();
            (
                y_r,
                ct.gradient(vx).unwrap().unwrap().as_f32().unwrap().clone(),
                ct.gradient(vw).unwrap().unwrap().as_f32().unwrap().clone(),
            )
        };

        for layout in [ConvLayout::Nchw, ConvLayout::Nhwc] {
            let xd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(xt_f32.data(), 2, 16, 1, 16)
            } else {
                xt_f32.data().to_vec()
            };
            let wd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(wt_f32.data(), 16, 8, 1, 4)
            } else {
                wt_f32.data().to_vec()
            };
            let dyd = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(dyt_f32.data(), 2, 8, 1, olt1)
            } else {
                dyt_f32.data().to_vec()
            };

            let gx = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, 16], xd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gw = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([16, 8, 4], wd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();
            let gdy = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 8, olt1], dyd).unwrap())
                        .cast(DType::F16)
                        .unwrap(),
                )
                .unwrap();

            let fwd_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    ct1,
                    DType::F16,
                    false,
                    ConvGraphOp::Forward,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gy = cuda.zeros_typed(DType::F16, [2, 8, olt1]).unwrap();
            fwd_plan
                .run_typed(&gx, &gw, None, &mut gy, GradientMode::Overwrite)
                .unwrap();
            let raw_y = cuda.download_typed(&gy).unwrap().to_f32().unwrap();
            let got_y = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_y.data(), 2, 8, 1, olt1)
            } else {
                raw_y.data().to_vec()
            };
            let yt_f64: Vec<f64> = yt_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_y, &yt_f64) <= tol);

            let dx_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    ct1,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardData,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdx = cuda.zeros_typed(DType::F16, [2, 16, 16]).unwrap();
            dx_plan
                .run_typed(&gdy, &gw, None, &mut gdx, GradientMode::Overwrite)
                .unwrap();
            let raw_dx = cuda.download_typed(&gdx).unwrap().to_f32().unwrap();
            let got_dx = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dx.data(), 2, 16, 1, 16)
            } else {
                raw_dx.data().to_vec()
            };
            let dxt_f64: Vec<f64> = dxt_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_dx, &dxt_f64) <= tol);

            // ConvTranspose dW takes (dY, X -> dW) per cuDNN duality.
            let dw_plan = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    ct1,
                    DType::F16,
                    false,
                    ConvGraphOp::BackwardFilter,
                    layout,
                    layout,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )
                .unwrap(),
            )
            .unwrap();
            let mut gdw = cuda.zeros_typed(DType::F16, [16, 8, 4]).unwrap();
            dw_plan
                .run_typed(&gdy, &gx, None, &mut gdw, GradientMode::Overwrite)
                .unwrap();
            let raw_dw = cuda.download_typed(&gdw).unwrap().to_f32().unwrap();
            let got_dw = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(raw_dw.data(), 16, 8, 1, 4)
            } else {
                raw_dw.data().to_vec()
            };
            let dwt_f64: Vec<f64> = dwt_ref.data().iter().map(|&v| v as f64).collect();
            assert!(max_abs_diff_f64(&got_dw, &dwt_f64) <= tol * 1.5);
        }
    }
}

#[test]
fn f16_typed_tape_nvrtc_fusion_peepholes_and_cpu_parity() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed).unwrap();

    // (a) FP16 SwiGLU + down-projection + BiasAdd + Cast(F16->F32) + Mean:
    // verifies NVRTC tail fusion (has_fused_plan), captured graph, and CPU TypedTape parity.
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([4, 16], DType::F16, false).unwrap();
        let wg = b.leaf_typed([16, 32], DType::F16, true).unwrap();
        let wu = b.leaf_typed([16, 32], DType::F16, true).unwrap();
        let wd = b.leaf_typed([32, 32], DType::F16, true).unwrap();
        let bias = b.leaf_typed([32], DType::F16, true).unwrap();

        let g = b.matmul(x, wg).unwrap();
        let u = b.matmul(x, wu).unwrap();
        let sg = b.unary(UnaryOp::Silu, g).unwrap();
        let sw = b.binary(BinaryOp::Mul, sg, u).unwrap();
        let d_out = b.matmul(sw, wd).unwrap();
        let out_b = b.binary(BinaryOp::Add, d_out, bias).unwrap();
        let f32_out = b.cast(out_b, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, f32_out).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx =
            F16Tensor::from_f32(&Tensor::from_vec([4, 16], det_vec(64, 1, 0.35)).unwrap()).unwrap();
        let hwg = F16Tensor::from_f32(&Tensor::from_vec([16, 32], det_vec(512, 2, 0.25)).unwrap())
            .unwrap();
        let hwu = F16Tensor::from_f32(&Tensor::from_vec([16, 32], det_vec(512, 3, 0.25)).unwrap())
            .unwrap();
        let hwd = F16Tensor::from_f32(&Tensor::from_vec([32, 32], det_vec(1024, 4, 0.25)).unwrap())
            .unwrap();
        let hbias =
            F16Tensor::from_f32(&Tensor::from_vec([32], det_vec(32, 5, 0.2)).unwrap()).unwrap();

        let cx = Shared::new(TypedTensor::F16(hx.clone())).unwrap();
        let cwg = Shared::new(TypedTensor::F16(hwg.clone())).unwrap();
        let cwu = Shared::new(TypedTensor::F16(hwu.clone())).unwrap();
        let cwd = Shared::new(TypedTensor::F16(hwd.clone())).unwrap();
        let cb = Shared::new(TypedTensor::F16(hbias.clone())).unwrap();

        let gx = Shared::new(cuda.upload_typed(&TypedTensor::F16(hx)).unwrap()).unwrap();
        let gwg = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwg)).unwrap()).unwrap();
        let gwu = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwu)).unwrap()).unwrap();
        let gwd = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwd)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::F16(hbias)).unwrap()).unwrap();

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

        let cfg = AdamWConfig {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-7,
            weight_decay: 0.01,
            max_grad_norm: Some(1.0),
        };
        let sc_cfg = GradScalerConfig {
            init_scale: 64.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 10,
        };
        let leaves = [wg, wu, wd, bias];
        let mut cpu_opt = cpu::AdamW::for_program(&prog, &leaves, cfg).unwrap();
        let mut gpu_opt = cuda::AdamW::for_program(&cuda, &prog, &leaves, cfg).unwrap();
        let mut cpu_scaler = cpu::GradScaler::new(sc_cfg).unwrap();
        let mut gpu_scaler = cuda::GradScaler::from_config(&cuda, sc_cfg).unwrap();

        for step in 0..3 {
            cpu_tape
                .step_scalar_adamw_scaled(&mut cpu_opt, &mut cpu_scaler)
                .unwrap();
            gpu_tape
                .step_scalar_adamw_scaled_captured(&mut gpu_opt, &mut gpu_scaler)
                .unwrap();
            if step >= 1 {
                assert!(gpu_tape.has_captured_graph());
            }
        }
        assert!(
            gpu_tape.has_fused_plan(),
            "expected FP16 NVRTC tail fusion for SwiGLU+Bias+Cast+Mean"
        );
        assert_eq!(gpu_opt.sync_step_count().unwrap(), 3);
        assert_eq!(gpu_scaler.state().unwrap(), cpu_scaler.state());

        for &leaf in &leaves {
            let cm = cpu_opt.master_weight(leaf).unwrap().unwrap();
            let gm = gpu_opt.download_master(leaf).unwrap().unwrap();
            assert!(
                max_abs_diff_f32(cm.data(), gm.data()) <= 1.5e-2,
                "FP16 SwiGLU master mismatch on {leaf:?}"
            );
        }
    }

    // (b) FP16 Audio Transformer block: RMSNorm + Q/K/V + FP16 SDPA + OutProj + Residual + SwiGLU + MSE
    {
        let (bs, heads, t, d_head) = (2, 4, 32, 32);
        let d = heads * d_head;
        let bt = bs * t;
        let h_ff = 256;

        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([bt, d], DType::F16, false).unwrap();
        let tgt = b.leaf_typed([bt, d], DType::F16, false).unwrap();
        let wq = b.leaf_typed([d, d], DType::F16, true).unwrap();
        let wk = b.leaf_typed([d, d], DType::F16, true).unwrap();
        let wv = b.leaf_typed([d, d], DType::F16, true).unwrap();
        let wo = b.leaf_typed([d, d], DType::F16, true).unwrap();
        let wg = b.leaf_typed([d, h_ff], DType::F16, true).unwrap();
        let wu = b.leaf_typed([d, h_ff], DType::F16, true).unwrap();
        let wd = b.leaf_typed([h_ff, d], DType::F16, true).unwrap();

        let n1 = b.rms_norm(x, 1, 1e-5).unwrap();
        let q = b.matmul(n1, wq).unwrap();
        let k = b.matmul(n1, wk).unwrap();
        let v = b.matmul(n1, wv).unwrap();
        let q4 = b.reshape(q, [bs, t, heads, d_head]).unwrap();
        let k4 = b.reshape(k, [bs, t, heads, d_head]).unwrap();
        let v4 = b.reshape(v, [bs, t, heads, d_head]).unwrap();
        let qp = b.permute(q4, &[0, 2, 1, 3]).unwrap();
        let kp = b.permute(k4, &[0, 2, 1, 3]).unwrap();
        let vp = b.permute(v4, &[0, 2, 1, 3]).unwrap();
        let attn = b.sdpa(qp, kp, vp, None, true).unwrap();
        let ap = b.permute(attn, &[0, 2, 1, 3]).unwrap();
        let ap_c = b.cast(ap, DType::F16).unwrap();
        let af = b.reshape(ap_c, [bt, d]).unwrap();
        let o = b.matmul(af, wo).unwrap();
        let h1 = b.binary(BinaryOp::Add, o, x).unwrap();

        let n2 = b.rms_norm(h1, 1, 1e-5).unwrap();
        let g = b.matmul(n2, wg).unwrap();
        let u = b.matmul(n2, wu).unwrap();
        let sg = b.unary(UnaryOp::Silu, g).unwrap();
        let sw = b.binary(BinaryOp::Mul, sg, u).unwrap();
        let ffn = b.matmul(sw, wd).unwrap();
        let h2 = b.binary(BinaryOp::Add, ffn, h1).unwrap();
        let pf = b.cast(h2, DType::F32).unwrap();
        let tf = b.cast(tgt, DType::F32).unwrap();
        let diff = b.binary(BinaryOp::Sub, pf, tf).unwrap();
        let sq = b.unary(UnaryOp::Square, diff).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let make_pair = |dims: &[usize], seed: u64, scale: f32| {
            let len: usize = dims.iter().product();
            let f16 =
                F16Tensor::from_f32(&Tensor::from_vec(dims, det_vec(len, seed, scale)).unwrap())
                    .unwrap();
            let c = Shared::new(TypedTensor::F16(f16.clone())).unwrap();
            let g = Shared::new(cuda.upload_typed(&TypedTensor::F16(f16)).unwrap()).unwrap();
            (c, g)
        };
        let (cx, gx) = make_pair(&[bt, d], 21, 0.3);
        let (ct, gt) = make_pair(&[bt, d], 22, 0.3);
        let (cwq, gwq) = make_pair(&[d, d], 23, 0.12);
        let (cwk, gwk) = make_pair(&[d, d], 24, 0.12);
        let (cwv, gwv) = make_pair(&[d, d], 25, 0.12);
        let (cwo, gwo) = make_pair(&[d, d], 26, 0.12);
        let (cwg, gwg) = make_pair(&[d, h_ff], 27, 0.12);
        let (cwu, gwu) = make_pair(&[d, h_ff], 28, 0.12);
        let (cwd, gwd) = make_pair(&[h_ff, d], 29, 0.12);

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, cx),
                Binding::new(tgt, ct),
                Binding::new(wq, cwq),
                Binding::new(wk, cwk),
                Binding::new(wv, cwv),
                Binding::new(wo, cwo),
                Binding::new(wg, cwg),
                Binding::new(wu, cwu),
                Binding::new(wd, cwd),
            ],
        )
        .unwrap();
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, gx),
                Binding::new(tgt, gt),
                Binding::new(wq, gwq),
                Binding::new(wk, gwk),
                Binding::new(wv, gwv),
                Binding::new(wo, gwo),
                Binding::new(wg, gwg),
                Binding::new(wu, gwu),
                Binding::new(wd, gwd),
            ],
        )
        .unwrap();

        cpu_tape.forward().unwrap();
        cpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.forward().unwrap();
        gpu_tape.backward_scalar(GradientMode::Overwrite).unwrap();
        gpu_tape.synchronize().unwrap();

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
            (c_loss - g_loss).abs() <= 1e-2,
            "FP16 Transformer loss mismatch: cpu={c_loss} gpu={g_loss}"
        );

        let leaves = [wq, wk, wv, wo, wg, wu, wd];
        for leaf in leaves {
            let cg = cpu_tape.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gpu_tape.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            let diff = max_abs_diff_f32(cg.data(), gg.data());
            assert!(
                diff <= 2e-2,
                "FP16 Transformer grad mismatch on {leaf:?}: max_diff={diff}"
            );
        }

        // Verify captured GradScaler step on the full FP16 Transformer block.
        let mut gpu_opt = cuda::AdamW::for_program(
            &cuda,
            &prog,
            &leaves,
            AdamWConfig {
                lr: 1e-3,
                max_grad_norm: Some(1.0),
                ..AdamWConfig::default()
            },
        )
        .unwrap();
        let mut gpu_scaler =
            cuda::GradScaler::from_config(&cuda, GradScalerConfig::default()).unwrap();
        gpu_tape
            .step_scalar_adamw_scaled_captured(&mut gpu_opt, &mut gpu_scaler)
            .unwrap();
        gpu_tape
            .step_scalar_adamw_scaled_captured(&mut gpu_opt, &mut gpu_scaler)
            .unwrap();
        assert!(gpu_tape.has_captured_graph());
        assert_eq!(gpu_opt.sync_step_count().unwrap(), 2);
        assert!(!gpu_scaler.state().unwrap().found_inf);
    }

    // (c) cuDNN FP16 Conv1d + Bias + Silu + Residual block.
    #[cfg(feature = "cudnn")]
    {
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 8, 16], DType::F16, false).unwrap();
        let w = b.leaf_typed([8, 8, 3], DType::F16, true).unwrap();
        let bias = b.leaf_typed([1, 8, 1], DType::F16, true).unwrap();
        let conv = b.conv1d(x, w, 1, 1, 1, 1).unwrap();
        let h = b.binary(BinaryOp::Add, conv, bias).unwrap();
        let a = b.unary(UnaryOp::Silu, h).unwrap();
        let res = b.binary(BinaryOp::Add, a, x).unwrap();
        let rf = b.cast(res, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, rf).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx = F16Tensor::from_f32(&Tensor::from_vec([2, 8, 16], det_vec(256, 31, 0.3)).unwrap())
            .unwrap();
        let hw = F16Tensor::from_f32(&Tensor::from_vec([8, 8, 3], det_vec(192, 32, 0.25)).unwrap())
            .unwrap();
        let hb = F16Tensor::from_f32(&Tensor::from_vec([1, 8, 1], det_vec(8, 33, 0.2)).unwrap())
            .unwrap();

        let cx = Shared::new(TypedTensor::F16(hx.clone())).unwrap();
        let cw = Shared::new(TypedTensor::F16(hw.clone())).unwrap();
        let cb = Shared::new(TypedTensor::F16(hb.clone())).unwrap();
        let gx = Shared::new(cuda.upload_typed(&TypedTensor::F16(hx)).unwrap()).unwrap();
        let gw = Shared::new(cuda.upload_typed(&TypedTensor::F16(hw)).unwrap()).unwrap();
        let gb = Shared::new(cuda.upload_typed(&TypedTensor::F16(hb)).unwrap()).unwrap();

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

        let cfg = AdamWConfig {
            lr: 1e-2,
            max_grad_norm: Some(1.0),
            ..AdamWConfig::default()
        };
        let sc_cfg = GradScalerConfig {
            init_scale: 128.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 10,
        };
        let mut cpu_opt = cpu::AdamW::for_program(&prog, &[w, bias], cfg).unwrap();
        let mut gpu_opt = cuda::AdamW::for_program(&cuda, &prog, &[w, bias], cfg).unwrap();
        let mut cpu_scaler = cpu::GradScaler::new(sc_cfg).unwrap();
        let mut gpu_scaler = cuda::GradScaler::from_config(&cuda, sc_cfg).unwrap();

        for _ in 0..2 {
            cpu_tape
                .step_scalar_adamw_scaled(&mut cpu_opt, &mut cpu_scaler)
                .unwrap();
            gpu_tape
                .step_scalar_adamw_scaled_captured(&mut gpu_opt, &mut gpu_scaler)
                .unwrap();
        }
        assert!(gpu_tape.has_fused_plan());
        assert!(gpu_tape.has_captured_graph());
        for leaf in [w, bias] {
            let cm = cpu_opt.master_weight(leaf).unwrap().unwrap();
            let gm = gpu_opt.download_master(leaf).unwrap().unwrap();
            assert!(
                max_abs_diff_f32(cm.data(), gm.data()) <= 1.5e-2,
                "FP16 Conv1d block master mismatch on {leaf:?}"
            );
        }
    }
}

#[test]
fn f16_grad_scaler_captured_cuda_graph_overflow_skip_and_growth() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed).unwrap();

    // FP16 MLP/SwiGLU with F32 MSE scalar loss.
    let (bs, d, h) = (4, 16, 32);
    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([bs, d], DType::F16, false).unwrap();
    let tgt = b.leaf_typed([bs, d], DType::F16, false).unwrap();
    let wg = b.leaf_typed([d, h], DType::F16, true).unwrap();
    let wu = b.leaf_typed([d, h], DType::F16, true).unwrap();
    let wd = b.leaf_typed([h, d], DType::F16, true).unwrap();
    let bias = b.leaf_typed([d], DType::F16, true).unwrap();

    let g = b.matmul(x, wg).unwrap();
    let u = b.matmul(x, wu).unwrap();
    let sg = b.unary(UnaryOp::Silu, g).unwrap();
    let sw = b.binary(BinaryOp::Mul, sg, u).unwrap();
    let proj = b.matmul(sw, wd).unwrap();
    let out = b.binary(BinaryOp::Add, proj, bias).unwrap();
    let pf = b.cast(out, DType::F32).unwrap();
    let tf = b.cast(tgt, DType::F32).unwrap();
    let diff = b.binary(BinaryOp::Sub, pf, tf).unwrap();
    let sq = b.unary(UnaryOp::Square, diff).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let hx = F16Tensor::from_f32(&Tensor::from_vec([bs, d], det_vec(bs * d, 41, 0.35)).unwrap())
        .unwrap();
    let htgt = F16Tensor::from_f32(&Tensor::from_vec([bs, d], det_vec(bs * d, 42, 0.35)).unwrap())
        .unwrap();
    let hwg =
        F16Tensor::from_f32(&Tensor::from_vec([d, h], det_vec(d * h, 43, 0.25)).unwrap()).unwrap();
    let hwu =
        F16Tensor::from_f32(&Tensor::from_vec([d, h], det_vec(d * h, 44, 0.25)).unwrap()).unwrap();
    let hwd =
        F16Tensor::from_f32(&Tensor::from_vec([h, d], det_vec(h * d, 45, 0.25)).unwrap()).unwrap();
    let hbias = F16Tensor::from_f32(&Tensor::from_vec([d], det_vec(d, 46, 0.2)).unwrap()).unwrap();

    let gx = Shared::new(cuda.upload_typed(&TypedTensor::F16(hx.clone())).unwrap()).unwrap();
    let gtgt = Shared::new(cuda.upload_typed(&TypedTensor::F16(htgt)).unwrap()).unwrap();
    let gwg = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwg)).unwrap()).unwrap();
    let gwu = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwu)).unwrap()).unwrap();
    let gwd = Shared::new(cuda.upload_typed(&TypedTensor::F16(hwd)).unwrap()).unwrap();
    let gbias = Shared::new(cuda.upload_typed(&TypedTensor::F16(hbias)).unwrap()).unwrap();

    let mut tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(x, gx.clone()),
            Binding::new(tgt, gtgt),
            Binding::new(wg, gwg.clone()),
            Binding::new(wu, gwu.clone()),
            Binding::new(wd, gwd.clone()),
            Binding::new(bias, gbias.clone()),
        ],
    )
    .unwrap();

    let leaves = [wg, wu, wd, bias];
    let shared_params = [&gwg, &gwu, &gwd, &gbias];
    let mut opt = cuda::AdamW::for_program(
        &cuda,
        &prog,
        &leaves,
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
    let mut scaler = cuda::GradScaler::from_config(
        &cuda,
        GradScalerConfig {
            init_scale: 256.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 3,
        },
    )
    .unwrap();

    // Steps 1 & 2: warmup + CUDA Graph capture.
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(tape.has_captured_graph());
    assert_eq!(opt.sync_step_count().unwrap(), 2);
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 256.0,
            growth_tracker: 2,
            found_inf: false,
            overflow_count: 0,
        }
    );

    // Step 3 (clean, inside captured CUDA Graph): growth_interval=3 triggers -> scale doubles to 512.0.
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(tape.has_captured_graph());
    assert_eq!(opt.sync_step_count().unwrap(), 3);
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 512.0,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 0,
        }
    );

    // Snapshot all FP16 mirror params, FP32 master weights, and (m, v) moments at step 3.
    let snap_mirrors: Vec<Vec<u16>> = shared_params
        .iter()
        .map(|s| {
            cuda.download_typed(&s.read().unwrap())
                .unwrap()
                .as_f16()
                .unwrap()
                .bits()
                .to_vec()
        })
        .collect();
    let snap_masters: Vec<Vec<u32>> = leaves
        .iter()
        .map(|&l| f32_bits(&opt.download_master(l).unwrap().unwrap()))
        .collect();
    let snap_moments: Vec<(Vec<u32>, Vec<u32>)> = leaves
        .iter()
        .map(|&l| {
            let (m, v) = opt.download_moments(l).unwrap();
            (f32_bits(&m), f32_bits(&v))
        })
        .collect();

    let assert_device_bit_identical = |opt: &mut cuda::AdamW| {
        assert_eq!(opt.sync_step_count().unwrap(), 3);
        for (i, s) in shared_params.iter().enumerate() {
            let got = cuda
                .download_typed(&s.read().unwrap())
                .unwrap()
                .as_f16()
                .unwrap()
                .bits()
                .to_vec();
            assert_eq!(
                got, snap_mirrors[i],
                "FP16 mirror {i} changed on skipped overflow step"
            );
        }
        for (i, &l) in leaves.iter().enumerate() {
            let got_master = f32_bits(&opt.download_master(l).unwrap().unwrap());
            assert_eq!(
                got_master, snap_masters[i],
                "FP32 master {i} changed on skipped overflow step"
            );
            let (m, v) = opt.download_moments(l).unwrap();
            assert_eq!(f32_bits(&m), snap_moments[i].0, "moment m[{i}] changed");
            assert_eq!(f32_bits(&v), snap_moments[i].1, "moment v[{i}] changed");
        }
    };

    // Step 4: INJECT +Inf IN-PLACE WITHOUT RECAPTURE!
    let mut inf_bits = hx.bits().to_vec();
    inf_bits[0] = f32_to_f16(f32::INFINITY);
    let inf_x = F16Tensor::from_bits([bs, d], inf_bits).unwrap();
    {
        let mut guard = gx.write().unwrap();
        cuda.copy_f16_from_host(&inf_x, guard.as_f16_mut().unwrap())
            .unwrap();
    }
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(
        tape.has_captured_graph(),
        "in-place Inf injection must replay captured CUDA Graph with 0 recapture"
    );
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 256.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 1,
        }
    );
    assert_device_bit_identical(&mut opt);

    // Step 5: INJECT NaN IN-PLACE WITHOUT RECAPTURE!
    let mut nan_bits = hx.bits().to_vec();
    nan_bits[0] = f32_to_f16(f32::NAN);
    let nan_x = F16Tensor::from_bits([bs, d], nan_bits).unwrap();
    {
        let mut guard = gx.write().unwrap();
        cuda.copy_f16_from_host(&nan_x, guard.as_f16_mut().unwrap())
            .unwrap();
    }
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(
        tape.has_captured_graph(),
        "in-place NaN injection must replay captured CUDA Graph with 0 recapture"
    );
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 128.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 2,
        }
    );
    assert_device_bit_identical(&mut opt);

    // Step 6: Restore clean x in-place AND update LR dynamically -> replays exact same graph!
    {
        let mut guard = gx.write().unwrap();
        cuda.copy_f16_from_host(&hx, guard.as_f16_mut().unwrap())
            .unwrap();
    }
    opt.set_lr(5e-3).unwrap();
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(
        tape.has_captured_graph(),
        "recovery + dynamic set_lr must replay captured CUDA Graph with 0 recapture"
    );
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 128.0,
            growth_tracker: 1,
            found_inf: false,
            overflow_count: 2,
        }
    );
    assert_eq!(opt.sync_step_count().unwrap(), 4);

    let step4_master_wg = opt.download_master(wg).unwrap().unwrap();
    assert!(step4_master_wg.data().iter().all(|v| v.is_finite()));
    assert_ne!(f32_bits(&step4_master_wg), snap_masters[0]);

    // Checkpoint must save the exact committed device step count (4, NOT 6!).
    let ckpt = Checkpoint::from_cuda_typed_state(
        &cuda,
        &[("wg", &gwg), ("wu", &gwu), ("wd", &gwd), ("bias", &gbias)],
        Some((&opt, &[("wg", wg), ("wu", wu), ("wd", wd), ("bias", bias)])),
    )
    .unwrap();
    assert_eq!(
        ckpt.step_count(),
        4,
        "checkpoint must record committed device step count (4), not total calls (6)"
    );
    assert_eq!(ckpt.param("wg").unwrap().data(), step4_master_wg.data());

    let encoded = ckpt.to_bytes().unwrap();
    let decoded = Checkpoint::from_bytes(&encoded).unwrap();

    // Advance one more clean step (committed step -> 5), then restore step 4 bit-identically.
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert_eq!(opt.sync_step_count().unwrap(), 5);

    decoded
        .restore_cuda_typed_state(
            &cuda,
            &[("wg", &gwg), ("wu", &gwu), ("wd", &gwd), ("bias", &gbias)],
            Some((
                &mut opt,
                &[("wg", wg), ("wu", wu), ("wd", wd), ("bias", bias)],
            )),
        )
        .unwrap();
    assert_eq!(opt.sync_step_count().unwrap(), 4);
    assert_eq!(
        f32_bits(&opt.download_master(wg).unwrap().unwrap()),
        f32_bits(&step4_master_wg)
    );

    // Verify cuda::GradScaler::set_state round-trip on device.
    scaler.set_state(512.0, 2, 1).unwrap();
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 512.0,
            growth_tracker: 2,
            found_inf: false,
            overflow_count: 1,
        }
    );
}

#[test]
fn f16_grad_scaler_no_clip_overflow_skip() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed).unwrap();

    let (bs, d_in, d_out) = (4, 16, 16);
    let mut b = Builder::new().unwrap();
    let x = b.leaf_typed([bs, d_in], DType::F16, false).unwrap();
    let w = b.leaf_typed([d_in, d_out], DType::F16, true).unwrap();
    let bias = b.leaf_typed([d_out], DType::F16, true).unwrap();
    let h = b.matmul(x, w).unwrap();
    let out = b.binary(BinaryOp::Add, h, bias).unwrap();
    let out_f = b.cast(out, DType::F32).unwrap();
    let sq = b.unary(UnaryOp::Square, out_f).unwrap();
    let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false).unwrap();
    let prog = b.finish(&[loss]).unwrap();

    let hx =
        F16Tensor::from_f32(&Tensor::from_vec([bs, d_in], det_vec(bs * d_in, 81, 0.3)).unwrap())
            .unwrap();
    let hw = F16Tensor::from_f32(
        &Tensor::from_vec([d_in, d_out], det_vec(d_in * d_out, 82, 0.25)).unwrap(),
    )
    .unwrap();
    let hb =
        F16Tensor::from_f32(&Tensor::from_vec([d_out], det_vec(d_out, 83, 0.2)).unwrap()).unwrap();

    let gx = Shared::new(cuda.upload_typed(&TypedTensor::F16(hx.clone())).unwrap()).unwrap();
    let gw = Shared::new(cuda.upload_typed(&TypedTensor::F16(hw)).unwrap()).unwrap();
    let gb = Shared::new(cuda.upload_typed(&TypedTensor::F16(hb)).unwrap()).unwrap();

    let mut tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(x, gx.clone()),
            Binding::new(w, gw.clone()),
            Binding::new(bias, gb.clone()),
        ],
    )
    .unwrap();

    // Explicitly disable grad norm clipping: max_grad_norm = None!
    let mut opt = cuda::AdamW::for_program(
        &cuda,
        &prog,
        &[w, bias],
        AdamWConfig {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-7,
            weight_decay: 0.01,
            max_grad_norm: None,
        },
    )
    .unwrap();
    let mut scaler = cuda::GradScaler::new(&cuda, 128.0, 2.0, 0.5, 4).unwrap();

    // 1. Uncaptured step_scalar_adamw_scaled with max_grad_norm = None.
    tape.step_scalar_adamw_scaled(&mut opt, &mut scaler)
        .unwrap();
    assert_eq!(opt.sync_step_count().unwrap(), 1);
    assert!(!scaler.state().unwrap().found_inf);

    // 2. Capture CUDA Graph via step_scalar_adamw_scaled_captured (steps 2 & 3).
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(tape.has_captured_graph());
    assert_eq!(opt.sync_step_count().unwrap(), 3);

    let snap_w_bits = cuda
        .download_typed(&gw.read().unwrap())
        .unwrap()
        .as_f16()
        .unwrap()
        .bits()
        .to_vec();
    let snap_w_master = f32_bits(&opt.download_master(w).unwrap().unwrap());
    let snap_b_master = f32_bits(&opt.download_master(bias).unwrap().unwrap());

    // Inject +Inf in-place: even with compute_norm == 0 (max_grad_norm == None), scaler detects Inf and skips!
    let mut inf_bits = hx.bits().to_vec();
    inf_bits[0] = f32_to_f16(f32::INFINITY);
    let inf_x = F16Tensor::from_bits([bs, d_in], inf_bits).unwrap();
    {
        let mut guard = gx.write().unwrap();
        cuda.copy_f16_from_host(&inf_x, guard.as_f16_mut().unwrap())
            .unwrap();
    }
    tape.step_scalar_adamw_scaled_captured(&mut opt, &mut scaler)
        .unwrap();
    assert!(tape.has_captured_graph());
    assert_eq!(opt.sync_step_count().unwrap(), 3);
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 64.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 1,
        }
    );
    assert_eq!(
        cuda.download_typed(&gw.read().unwrap())
            .unwrap()
            .as_f16()
            .unwrap()
            .bits(),
        snap_w_bits.as_slice()
    );
    assert_eq!(
        f32_bits(&opt.download_master(w).unwrap().unwrap()),
        snap_w_master
    );
    assert_eq!(
        f32_bits(&opt.download_master(bias).unwrap().unwrap()),
        snap_b_master
    );

    // 3. Also exercise manual reset_step + forward + scaled backward + apply_adamw_scaled on
    //    overflow and clean recovery.
    let scale_val = scaler.state().unwrap().scale;
    let seed_dev: DeviceTypedTensor = cuda
        .upload_typed(&TypedTensor::F32(
            Tensor::from_vec([], vec![scale_val]).unwrap(),
        ))
        .unwrap();
    let seed_layout = Layout::contiguous([]).unwrap();
    scaler.reset_step().unwrap();
    tape.forward().unwrap();
    tape.backward(
        &[Seed::new(loss, &seed_dev, &seed_layout)],
        GradientMode::Overwrite,
    )
    .unwrap();
    tape.apply_adamw_scaled(&mut opt, &mut scaler).unwrap();
    assert_eq!(opt.sync_step_count().unwrap(), 3);
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 32.0,
            growth_tracker: 0,
            found_inf: true,
            overflow_count: 2,
        }
    );
    assert_eq!(
        f32_bits(&opt.download_master(w).unwrap().unwrap()),
        snap_w_master
    );

    // Restore clean x -> reset_step + apply_adamw_scaled commits step 4 cleanly.
    {
        let mut guard = gx.write().unwrap();
        cuda.copy_f16_from_host(&hx, guard.as_f16_mut().unwrap())
            .unwrap();
    }
    let clean_seed = cuda
        .upload_typed(&TypedTensor::F32(Tensor::from_vec([], vec![32.0]).unwrap()))
        .unwrap();
    scaler.reset_step().unwrap();
    tape.forward().unwrap();
    tape.backward(
        &[Seed::new(loss, &clean_seed, &seed_layout)],
        GradientMode::Overwrite,
    )
    .unwrap();
    tape.apply_adamw_scaled(&mut opt, &mut scaler).unwrap();
    assert_eq!(opt.sync_step_count().unwrap(), 4);
    assert_eq!(
        scaler.state().unwrap(),
        GradScalerState {
            scale: 32.0,
            growth_tracker: 1,
            found_inf: false,
            overflow_count: 2,
        }
    );
    assert_ne!(
        f32_bits(&opt.download_master(w).unwrap().unwrap()),
        snap_w_master
    );
}
