#![cfg(feature = "cuda")]

use fast_audio::{
    BinaryOp, DType, GradientMode, PrecisionPolicy, ReduceOp, SdpaSpec, Shared, Tensor,
    TypedTensor, UnaryOp,
    autograd::{Binding, Builder},
    cuda::{
        Bf16SdpaPlan, Bf16SdpaStrides, Cuda, DeviceBf16Tensor, DeviceTypedTensor,
        TypedTape as CudaTypedTape,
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

fn max_abs_diff(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    got.iter()
        .zip(expected.iter())
        .map(|(&g, &e)| (g as f64 - e).abs())
        .fold(0.0_f64, f64::max)
}

fn upload_bf16(cuda: &Cuda, dims: &[usize], data: &[f32]) -> (DeviceBf16Tensor, Vec<f32>) {
    let t = Tensor::from_vec(dims, data.to_vec()).unwrap();
    let bf = fast_audio::Bf16Tensor::from_f32(&t).unwrap();
    let rt = bf.to_f32().unwrap().data().to_vec();
    let dev = cuda.upload_bf16(&bf).unwrap();
    (dev, rt)
}

fn download_bf16_f32(cuda: &Cuda, dev: &DeviceBf16Tensor) -> Vec<f32> {
    cuda.download_bf16(dev)
        .unwrap()
        .to_f32()
        .unwrap()
        .data()
        .to_vec()
}

#[test]
fn bf16_sdpa_all_head_dims_mha_gqa_and_non_multiple_match_fp64() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // Test all TC head dims + non-TC generic fallback (48), MHA + GQA, causal + non-causal,
    // and non-multiple sequence lengths.
    let cases = [
        (2, 4, 4, 77, 133, 32, false),
        (2, 8, 2, 193, 193, 64, true),
        (1, 4, 2, 131, 131, 80, true),
        (1, 4, 4, 65, 97, 96, false),
        (2, 8, 2, 140, 140, 128, true),
        (1, 4, 2, 71, 71, 256, true),
        (1, 4, 2, 37, 45, 48, true),
    ];

    for (idx, &(b, hq, hkv, tq, tk, d, causal)) in cases.iter().enumerate() {
        let spec = SdpaSpec::new(b, hq, hkv, tq, tk, d, None, causal).unwrap();
        let (dq_d, q_rt) = upload_bf16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 1 + idx as u64, 0.7),
        );
        let (dk_d, k_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 11 + idx as u64, 0.7),
        );
        let (dv_d, v_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 21 + idx as u64, 0.7),
        );
        let (ddo_d, do_rt) = upload_bf16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 31 + idx as u64, 0.7),
        );

        let ref_out = fp64_sdpa_ref(spec, &q_rt, &k_rt, &v_rt, &do_rt);

        let mut train_plan = Bf16SdpaPlan::new(&cuda, spec).unwrap();
        let expected_ws = if matches!(d, 64 | 96 | 128 | 256) {
            (2 * b * hq * tq + b * hq * tq * d) * size_of::<f32>()
        } else {
            2 * b * hq * tq * size_of::<f32>()
        };
        assert_eq!(
            train_plan.workspace_bytes(),
            expected_ws,
            "unexpected workspace size for D={d}"
        );
        let mut o_dev = cuda.zeros_bf16([b, hq, tq, d]).unwrap();
        train_plan.forward(&dq_d, &dk_d, &dv_d, &mut o_dev).unwrap();

        let mut grad_q = cuda.zeros_bf16([b, hq, tq, d]).unwrap();
        let mut grad_k = cuda.zeros_bf16([b, hkv, tk, d]).unwrap();
        let mut grad_v = cuda.zeros_bf16([b, hkv, tk, d]).unwrap();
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

        let o_host = download_bf16_f32(&cuda, &o_dev);
        let dq_host = download_bf16_f32(&cuda, &grad_q);
        let dk_host = download_bf16_f32(&cuda, &grad_k);
        let dv_host = download_bf16_f32(&cuda, &grad_v);

        let o_err = max_abs_diff(&o_host, &ref_out.o);
        let dq_err = max_abs_diff(&dq_host, &ref_out.dq);
        let dk_err = max_abs_diff(&dk_host, &ref_out.dk);
        let dv_err = max_abs_diff(&dv_host, &ref_out.dv);
        assert!(o_err <= 1.5e-2, "case {idx} D={d} O err={o_err}");
        assert!(dq_err <= 3.5e-2, "case {idx} D={d} dQ err={dq_err}");
        assert!(dk_err <= 4.5e-2, "case {idx} D={d} dK err={dk_err}");
        assert!(dv_err <= 3.5e-2, "case {idx} D={d} dV err={dv_err}");

        // Inference zero-LSE plan: 0 workspace, exact forward parity, rejects backward.
        let mut infer_plan = Bf16SdpaPlan::new_inference(&cuda, spec).unwrap();
        assert_eq!(infer_plan.workspace_bytes(), 0);
        let mut o_inf = cuda.zeros_bf16([b, hq, tq, d]).unwrap();
        infer_plan
            .forward_infer(&dq_d, &dk_d, &dv_d, &mut o_inf)
            .unwrap();
        cuda.synchronize().unwrap();
        let o_inf_host = download_bf16_f32(&cuda, &o_inf);
        assert_eq!(
            o_inf_host, o_host,
            "inference forward should match training forward"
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

        // Verify GradientMode::Accumulate doubles gradients cleanly.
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
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_q), &dq2_ref) <= 7e-2);
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_k), &dk2_ref) <= 9e-2);
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_v), &dv2_ref) <= 7e-2);
    }
}

#[test]
fn bf16_sdpa_strided_bthd_views_match_fp64() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let (b, hq, hkv, t, d) = (2, 4, 2, 96, 64);
    let spec = SdpaSpec::new(b, hq, hkv, t, t, d, None, true).unwrap();

    // Build contiguous [B, H, T, D] host data and permute into [B, T, H, D] layout.
    let q_bhtd = det_vec(b * hq * t * d, 101, 0.6);
    let k_bhtd = det_vec(b * hkv * t * d, 102, 0.6);
    let v_bhtd = det_vec(b * hkv * t * d, 103, 0.6);
    let do_bhtd = det_vec(b * hq * t * d, 104, 0.6);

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

    let (dq_d, q_bthd_rt) = upload_bf16(&cuda, &[b, t, hq, d], &to_bthd(&q_bhtd, hq));
    let (dk_d, k_bthd_rt) = upload_bf16(&cuda, &[b, t, hkv, d], &to_bthd(&k_bhtd, hkv));
    let (dv_d, v_bthd_rt) = upload_bf16(&cuda, &[b, t, hkv, d], &to_bthd(&v_bhtd, hkv));
    let (ddo_d, do_bthd_rt) = upload_bf16(&cuda, &[b, t, hq, d], &to_bthd(&do_bhtd, hq));

    let ref_out = fp64_sdpa_ref(
        spec,
        &from_bthd(&q_bthd_rt, hq),
        &from_bthd(&k_bthd_rt, hkv),
        &from_bthd(&v_bthd_rt, hkv),
        &from_bthd(&do_bthd_rt, hq),
    );

    let sq = Bf16SdpaStrides::bthd(t, hq, d);
    let sk = Bf16SdpaStrides::bthd(t, hkv, d);
    let mut plan = Bf16SdpaPlan::new(&cuda, spec).unwrap();
    let mut o_d = cuda.zeros_bf16([b, t, hq, d]).unwrap();
    let mut gq_d = cuda.zeros_bf16([b, t, hq, d]).unwrap();
    let mut gk_d = cuda.zeros_bf16([b, t, hkv, d]).unwrap();
    let mut gv_d = cuda.zeros_bf16([b, t, hkv, d]).unwrap();

    plan.forward_strided(&dq_d, 0, sq, &dk_d, 0, sk, &dv_d, 0, sk, &mut o_d, 0, sq)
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

    assert!(max_abs_diff(&from_bthd(&download_bf16_f32(&cuda, &o_d), hq), &ref_out.o) <= 1.5e-2);
    assert!(
        max_abs_diff(
            &from_bthd(&download_bf16_f32(&cuda, &gq_d), hq),
            &ref_out.dq
        ) <= 3.5e-2
    );
    assert!(
        max_abs_diff(
            &from_bthd(&download_bf16_f32(&cuda, &gk_d), hkv),
            &ref_out.dk
        ) <= 4.5e-2
    );
    assert!(
        max_abs_diff(
            &from_bthd(&download_bf16_f32(&cuda, &gv_d), hkv),
            &ref_out.dv
        ) <= 3.5e-2
    );
}

#[test]
fn bf16_sdpa_typed_tape_full_selective_shared_kv_transposed_and_captured_step() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();

    // 1. Full gradient parity across D in {64, 80, 128, 256} inside TypedTape.
    for &(b, hq, hkv, tq, tk, d, causal) in &[
        (2, 4, 2, 96, 96, 64, true),
        (1, 4, 2, 73, 101, 80, false),
        (1, 4, 2, 80, 80, 128, true),
        (1, 2, 2, 65, 65, 256, true),
    ] {
        let mut builder = Builder::new().unwrap();
        let q = builder
            .leaf_typed([b, hq, tq, d], DType::Bf16, true)
            .unwrap();
        let k = builder
            .leaf_typed([b, hkv, tk, d], DType::Bf16, true)
            .unwrap();
        let v = builder
            .leaf_typed([b, hkv, tk, d], DType::Bf16, true)
            .unwrap();
        let w = builder
            .leaf_typed([b, hq, tq, d], DType::Bf16, false)
            .unwrap();
        let o = builder.sdpa(q, k, v, None, causal).unwrap();
        let prod = builder.binary(BinaryOp::Mul, o, w).unwrap();
        let prod_f32 = builder.cast(prod, DType::F32).unwrap();
        let loss = builder
            .reduce(ReduceOp::Sum, prod_f32, &[0, 1, 2, 3], false)
            .unwrap();
        let prog = builder.finish(&[loss]).unwrap();

        let (dq_d, q_rt) = upload_bf16(&cuda, &[b, hq, tq, d], &det_vec(b * hq * tq * d, 201, 0.5));
        let (dk_d, k_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 202, 0.5),
        );
        let (dv_d, v_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 203, 0.5),
        );
        let (dw_d, w_rt) = upload_bf16(&cuda, &[b, hq, tq, d], &det_vec(b * hq * tq * d, 204, 0.5));

        let spec = SdpaSpec::new(b, hq, hkv, tq, tk, d, None, causal).unwrap();
        let ref_out = fp64_sdpa_ref(spec, &q_rt, &k_rt, &v_rt, &w_rt);

        let mut tape = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q, Shared::new(DeviceTypedTensor::Bf16(dq_d)).unwrap()),
                Binding::new(k, Shared::new(DeviceTypedTensor::Bf16(dk_d)).unwrap()),
                Binding::new(v, Shared::new(DeviceTypedTensor::Bf16(dv_d)).unwrap()),
                Binding::new(w, Shared::new(DeviceTypedTensor::Bf16(dw_d)).unwrap()),
            ],
        )
        .unwrap();
        // Workspace includes LSE + D_row + optional dQ_accum (O is pinned; direct dK/dV skip caches).
        let base_ws = 2 * b * hq * tq * size_of::<f32>();
        let expected_ws = if matches!(d, 64 | 96 | 128 | 256) {
            base_ws + b * hq * tq * d * size_of::<f32>()
        } else {
            base_ws
        };
        assert!(tape.resources().operator_workspace_bytes >= expected_ws);

        tape.forward().unwrap();
        tape.backward_scalar(GradientMode::Overwrite).unwrap();
        tape.synchronize().unwrap();

        let dq_got =
            download_bf16_f32(&cuda, tape.gradient(q).unwrap().unwrap().as_bf16().unwrap());
        let dk_got =
            download_bf16_f32(&cuda, tape.gradient(k).unwrap().unwrap().as_bf16().unwrap());
        let dv_got =
            download_bf16_f32(&cuda, tape.gradient(v).unwrap().unwrap().as_bf16().unwrap());
        assert!(
            max_abs_diff(&dq_got, &ref_out.dq) <= 3.5e-2,
            "D={d} TypedTape dQ"
        );
        assert!(
            max_abs_diff(&dk_got, &ref_out.dk) <= 4.5e-2,
            "D={d} TypedTape dK"
        );
        assert!(
            max_abs_diff(&dv_got, &ref_out.dv) <= 3.5e-2,
            "D={d} TypedTape dV"
        );
    }

    // 2. Selective gradient subsets + inference-only zero workspace.
    let (b, hq, hkv, t, d) = (2, 4, 2, 64, 64);
    let q_init = det_vec(b * hq * t * d, 301, 0.5);
    let k_init = det_vec(b * hkv * t * d, 302, 0.5);
    let v_init = det_vec(b * hkv * t * d, 303, 0.5);
    let w_init = det_vec(b * hq * t * d, 304, 0.5);
    let (_, q_rt) = upload_bf16(&cuda, &[b, hq, t, d], &q_init);
    let (_, k_rt) = upload_bf16(&cuda, &[b, hkv, t, d], &k_init);
    let (_, v_rt) = upload_bf16(&cuda, &[b, hkv, t, d], &v_init);
    let (_, w_rt) = upload_bf16(&cuda, &[b, hq, t, d], &w_init);
    let spec = SdpaSpec::new(b, hq, hkv, t, t, d, None, true).unwrap();
    let ref_out = fp64_sdpa_ref(spec, &q_rt, &k_rt, &v_rt, &w_rt);

    // Pure SDPA inference-only TypedTape has strictly 0 operator workspace bytes.
    {
        let mut builder = Builder::new().unwrap();
        let q = builder
            .leaf_typed([b, hq, t, d], DType::Bf16, false)
            .unwrap();
        let k = builder
            .leaf_typed([b, hkv, t, d], DType::Bf16, false)
            .unwrap();
        let v = builder
            .leaf_typed([b, hkv, t, d], DType::Bf16, false)
            .unwrap();
        let o = builder.sdpa(q, k, v, None, true).unwrap();
        let prog = builder.finish(&[o]).unwrap();
        let (hq_d, _) = upload_bf16(&cuda, &[b, hq, t, d], &q_init);
        let (hk_d, _) = upload_bf16(&cuda, &[b, hkv, t, d], &k_init);
        let (hv_d, _) = upload_bf16(&cuda, &[b, hkv, t, d], &v_init);
        let mut tape = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q, Shared::new(DeviceTypedTensor::Bf16(hq_d)).unwrap()),
                Binding::new(k, Shared::new(DeviceTypedTensor::Bf16(hk_d)).unwrap()),
                Binding::new(v, Shared::new(DeviceTypedTensor::Bf16(hv_d)).unwrap()),
            ],
        )
        .unwrap();
        assert_eq!(tape.resources().operator_workspace_bytes, 0);
        tape.forward().unwrap();
        tape.synchronize().unwrap();
        let o_got = download_bf16_f32(&cuda, tape.output(o).unwrap().storage().as_bf16().unwrap());
        assert!(max_abs_diff(&o_got, &ref_out.o) <= 1.5e-2);
    }

    for &(qg, kg, vg) in &[
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, true, false),
        (true, false, true),
        (false, true, true),
    ] {
        let mut builder = Builder::new().unwrap();
        let q = builder.leaf_typed([b, hq, t, d], DType::Bf16, qg).unwrap();
        let k = builder.leaf_typed([b, hkv, t, d], DType::Bf16, kg).unwrap();
        let v = builder.leaf_typed([b, hkv, t, d], DType::Bf16, vg).unwrap();
        let w = builder
            .leaf_typed([b, hq, t, d], DType::Bf16, false)
            .unwrap();
        let o = builder.sdpa(q, k, v, None, true).unwrap();
        let prod = builder.binary(BinaryOp::Mul, o, w).unwrap();
        let prod_f32 = builder.cast(prod, DType::F32).unwrap();
        let loss = builder
            .reduce(ReduceOp::Sum, prod_f32, &[0, 1, 2, 3], false)
            .unwrap();
        let prog = builder.finish(&[loss]).unwrap();
        let (hq_d, _) = upload_bf16(&cuda, &[b, hq, t, d], &q_init);
        let (hk_d, _) = upload_bf16(&cuda, &[b, hkv, t, d], &k_init);
        let (hv_d, _) = upload_bf16(&cuda, &[b, hkv, t, d], &v_init);
        let (hw_d, _) = upload_bf16(&cuda, &[b, hq, t, d], &w_init);
        let mut tape = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q, Shared::new(DeviceTypedTensor::Bf16(hq_d)).unwrap()),
                Binding::new(k, Shared::new(DeviceTypedTensor::Bf16(hk_d)).unwrap()),
                Binding::new(v, Shared::new(DeviceTypedTensor::Bf16(hv_d)).unwrap()),
                Binding::new(w, Shared::new(DeviceTypedTensor::Bf16(hw_d)).unwrap()),
            ],
        )
        .unwrap();
        tape.forward().unwrap();
        tape.backward_scalar(GradientMode::Overwrite).unwrap();
        tape.synchronize().unwrap();
        if qg {
            let got =
                download_bf16_f32(&cuda, tape.gradient(q).unwrap().unwrap().as_bf16().unwrap());
            assert!(max_abs_diff(&got, &ref_out.dq) <= 3.5e-2);
        }
        if kg {
            let got =
                download_bf16_f32(&cuda, tape.gradient(k).unwrap().unwrap().as_bf16().unwrap());
            assert!(max_abs_diff(&got, &ref_out.dk) <= 4.5e-2);
        }
        if vg {
            let got =
                download_bf16_f32(&cuda, tape.gradient(v).unwrap().unwrap().as_bf16().unwrap());
            assert!(max_abs_diff(&got, &ref_out.dv) <= 3.5e-2);
        }
    }

    // 3. Shared K == V leaf + transposed [B, T, H, D] views + CUDA Graph capture/replay!
    {
        let mut builder = Builder::new().unwrap();
        let qt = builder
            .leaf_typed([b, t, hq, d], DType::Bf16, true)
            .unwrap();
        let kvt = builder
            .leaf_typed([b, t, hkv, d], DType::Bf16, true)
            .unwrap();
        let q = builder.permute(qt, &[0, 2, 1, 3]).unwrap();
        let kv = builder.permute(kvt, &[0, 2, 1, 3]).unwrap();
        let o = builder.sdpa(q, kv, kv, None, true).unwrap();
        let o_f32 = builder.cast(o, DType::F32).unwrap();
        let sq = builder.unary(UnaryOp::Square, o_f32).unwrap();
        let loss = builder
            .reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)
            .unwrap();
        let prog = builder.finish(&[loss]).unwrap();

        let q_init = TypedTensor::from(
            Tensor::from_vec([b, t, hq, d], det_vec(b * t * hq * d, 401, 0.5)).unwrap(),
        )
        .cast(DType::Bf16)
        .unwrap();
        let kv_init = TypedTensor::from(
            Tensor::from_vec([b, t, hkv, d], det_vec(b * t * hkv * d, 402, 0.5)).unwrap(),
        )
        .cast(DType::Bf16)
        .unwrap();

        let mut uncaptured = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(
                    qt,
                    Shared::new(cuda.upload_typed(&q_init).unwrap()).unwrap(),
                ),
                Binding::new(
                    kvt,
                    Shared::new(cuda.upload_typed(&kv_init).unwrap()).unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut captured = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(
                    qt,
                    Shared::new(cuda.upload_typed(&q_init).unwrap()).unwrap(),
                ),
                Binding::new(
                    kvt,
                    Shared::new(cuda.upload_typed(&kv_init).unwrap()).unwrap(),
                ),
            ],
        )
        .unwrap();

        for step in 0..5 {
            uncaptured.step_scalar(&[qt, kvt], 0.05).unwrap();
            captured.step_scalar_captured(&[qt, kvt], 0.05).unwrap();
            if step >= 1 {
                assert!(captured.has_captured_graph());
            }
        }
        uncaptured.forward().unwrap();
        captured.forward().unwrap();
        uncaptured.synchronize().unwrap();
        captured.synchronize().unwrap();

        let l_uncap = cuda
            .download_typed(uncaptured.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        let l_cap = cuda
            .download_typed(captured.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(
            (l_uncap - l_cap).abs() <= 1e-5,
            "captured vs uncaptured loss mismatch: {l_cap} vs {l_uncap}"
        );
    }
}

#[cfg(feature = "cudnn")]
#[test]
fn bf16_sdpa_deterministic_policy_uses_zero_atomic_route() {
    let cuda =
        Cuda::with_convolution_policy(0, fast_audio::cuda::ConvolutionPolicy::RequireDeterministic)
            .unwrap();
    for (idx, &(b, hq, hkv, tq, tk, d, causal)) in
        [(2, 8, 2, 128, 128, 64, true), (1, 4, 2, 96, 96, 128, true)]
            .iter()
            .enumerate()
    {
        let spec = SdpaSpec::new(b, hq, hkv, tq, tk, d, None, causal).unwrap();
        let (dq_d, q_rt) = upload_bf16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 501 + idx as u64, 0.7),
        );
        let (dk_d, k_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 511 + idx as u64, 0.7),
        );
        let (dv_d, v_rt) = upload_bf16(
            &cuda,
            &[b, hkv, tk, d],
            &det_vec(b * hkv * tk * d, 521 + idx as u64, 0.7),
        );
        let (ddo_d, do_rt) = upload_bf16(
            &cuda,
            &[b, hq, tq, d],
            &det_vec(b * hq * tq * d, 531 + idx as u64, 0.7),
        );
        let ref_out = fp64_sdpa_ref(spec, &q_rt, &k_rt, &v_rt, &do_rt);

        let mut plan = Bf16SdpaPlan::new(&cuda, spec).unwrap();
        assert_eq!(plan.workspace_bytes(), 2 * b * hq * tq * size_of::<f32>());

        let mut o_dev = cuda.zeros_bf16([b, hq, tq, d]).unwrap();
        let mut grad_q = cuda.zeros_bf16([b, hq, tq, d]).unwrap();
        let mut grad_k = cuda.zeros_bf16([b, hkv, tk, d]).unwrap();
        let mut grad_v = cuda.zeros_bf16([b, hkv, tk, d]).unwrap();
        plan.forward(&dq_d, &dk_d, &dv_d, &mut o_dev).unwrap();
        plan.backward(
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

        assert!(max_abs_diff(&download_bf16_f32(&cuda, &o_dev), &ref_out.o) <= 1.5e-2);
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_q), &ref_out.dq) <= 3.5e-2);
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_k), &ref_out.dk) <= 4.5e-2);
        assert!(max_abs_diff(&download_bf16_f32(&cuda, &grad_v), &ref_out.dv) <= 3.5e-2);
    }
}
