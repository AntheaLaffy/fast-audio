//! Ticket A4 BF16 Tensor Core FlashAttention-2 benchmark & parity exporter:
//! - Prefill inference (zero-LSE `Bf16SdpaPlan::new_inference` / `forward_infer`, 0 workspace)
//! - Full training (`forward` + zero-atomic `dQ`/`dK`/`dV`, zero GQA scratch)
//! - `TypedTape` BF16 SDPA + CUDA Graph capture (`step_scalar_captured`)
//!
//! Covers `D in {32, 64, 80, 96, 128, 256}`, MHA & GQA, causal & non-causal, `T = 512..4096`.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("sdpa-bf16-bench requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    use fast_audio::{
        Bf16Tensor, BinaryOp, DType, GradientMode, Layout, PrecisionPolicy, ReduceOp, SdpaSpec,
        Shared, Tensor,
        autograd::{Binding, Builder, Seed},
        cuda::{Bf16SdpaPlan, Cuda, DeviceTypedTensor, TypedTape},
    };
    use std::env;
    use std::time::{Duration, Instant};

    let mut warmup: usize = 10;
    let mut iters: usize = 40;
    let mut verify = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup),
            "--iters" => iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters),
            "--verify" => verify = true,
            _ => {}
        }
    }

    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed)?;
    let gpu_name = cuda.device_name()?;
    let (cc_maj, cc_min) = cuda.compute_capability()?;

    let det_bf16 = |dims: &[usize], seed: u64, scale: f32| -> fast_audio::Result<Bf16Tensor> {
        let len: usize = dims.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let x = ((i as u64)
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(1013904223))
                    & 1023) as f32;
                (x / 1024.0 - 0.5) * scale
            })
            .collect();
        Bf16Tensor::from_f32(&Tensor::from_vec(dims, data)?)
    };

    let percentile = |sorted: &[f64], p: f64| -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    };

    if verify {
        let mut checks = Vec::new();
        for &(name, b, hq, hkv, tq, tk, d, causal) in &[
            (
                "d32_non_causal",
                2usize,
                4usize,
                4usize,
                77usize,
                133usize,
                32usize,
                false,
            ),
            ("d64_gqa_causal", 2, 8, 2, 193, 193, 64, true),
            ("d80_gqa_causal", 1, 4, 2, 131, 131, 80, true),
            ("d96_mha_full", 1, 4, 4, 96, 128, 96, false),
            ("d128_gqa_causal", 2, 8, 2, 140, 140, 128, true),
            ("d256_gqa_causal", 1, 4, 2, 97, 97, 256, true),
        ] {
            let spec = SdpaSpec::new(b, hq, hkv, tq, tk, d, None, causal)?;
            let q = cuda.upload_bf16(&det_bf16(&[b, hq, tq, d], 1, 0.7)?)?;
            let k = cuda.upload_bf16(&det_bf16(&[b, hkv, tk, d], 2, 0.7)?)?;
            let v = cuda.upload_bf16(&det_bf16(&[b, hkv, tk, d], 3, 0.7)?)?;
            let dout = cuda.upload_bf16(&det_bf16(&[b, hq, tq, d], 4, 0.7)?)?;

            let mut plan = Bf16SdpaPlan::new(&cuda, spec)?;
            let mut o = cuda.zeros_bf16([b, hq, tq, d])?;
            let mut dq = cuda.zeros_bf16([b, hq, tq, d])?;
            let mut dk = cuda.zeros_bf16([b, hkv, tk, d])?;
            let mut dv = cuda.zeros_bf16([b, hkv, tk, d])?;
            plan.forward(&q, &k, &v, &mut o)?;
            plan.backward(
                &q,
                &k,
                &v,
                &o,
                &dout,
                &mut dq,
                &mut dk,
                &mut dv,
                GradientMode::Overwrite,
            )?;

            let mut inf_plan = Bf16SdpaPlan::new_inference(&cuda, spec)?;
            let mut o_inf = cuda.zeros_bf16([b, hq, tq, d])?;
            inf_plan.forward_infer(&q, &k, &v, &mut o_inf)?;
            cuda.synchronize()?;

            checks.push(serde_json::json!({
                "name": name,
                "b": b,
                "hq": hq,
                "hkv": hkv,
                "tq": tq,
                "tk": tk,
                "d": d,
                "causal": causal,
                "train_ws_bytes": plan.workspace_bytes(),
                "infer_ws_bytes": inf_plan.workspace_bytes(),
                "o_head": &cuda.download_bf16(&o)?.to_f32()?.data()[..16],
                "o_inf_head": &cuda.download_bf16(&o_inf)?.to_f32()?.data()[..16],
                "dq_head": &cuda.download_bf16(&dq)?.to_f32()?.data()[..16],
                "dk_head": &cuda.download_bf16(&dk)?.to_f32()?.data()[..16],
                "dv_head": &cuda.download_bf16(&dv)?.to_f32()?.data()[..16],
            }));
        }

        // TypedTape parity check
        let (b, hq, hkv, t, d) = (2usize, 4usize, 2usize, 128usize, 64usize);
        let mut builder = Builder::new()?;
        let qv = builder.leaf_typed([b, hq, t, d], DType::Bf16, true)?;
        let kv = builder.leaf_typed([b, hkv, t, d], DType::Bf16, true)?;
        let vv = builder.leaf_typed([b, hkv, t, d], DType::Bf16, true)?;
        let wv = builder.leaf_typed([b, hq, t, d], DType::Bf16, false)?;
        let ov = builder.sdpa(qv, kv, vv, None, true)?;
        let prod = builder.binary(BinaryOp::Mul, ov, wv)?;
        let prod_f32 = builder.cast(prod, DType::F32)?;
        let loss = builder.reduce(ReduceOp::Sum, prod_f32, &[0, 1, 2, 3], false)?;
        let prog = builder.finish(&[loss])?;

        let qd = cuda.upload_bf16(&det_bf16(&[b, hq, t, d], 1, 0.7)?)?;
        let kd = cuda.upload_bf16(&det_bf16(&[b, hkv, t, d], 2, 0.7)?)?;
        let vd = cuda.upload_bf16(&det_bf16(&[b, hkv, t, d], 3, 0.7)?)?;
        let wd = cuda.upload_bf16(&det_bf16(&[b, hq, t, d], 4, 0.7)?)?;
        let mut tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(qv, Shared::new(DeviceTypedTensor::Bf16(qd))?),
                Binding::new(kv, Shared::new(DeviceTypedTensor::Bf16(kd))?),
                Binding::new(vv, Shared::new(DeviceTypedTensor::Bf16(vd))?),
                Binding::new(wv, Shared::new(DeviceTypedTensor::Bf16(wd))?),
            ],
        )?;
        tape.forward()?;
        tape.backward_scalar(GradientMode::Overwrite)?;
        tape.synchronize()?;
        let dq_t = cuda
            .download_typed(tape.gradient(qv)?.unwrap())?
            .to_f32()?
            .data()[..16]
            .to_vec();
        let dk_t = cuda
            .download_typed(tape.gradient(kv)?.unwrap())?
            .to_f32()?
            .data()[..16]
            .to_vec();
        let dv_t = cuda
            .download_typed(tape.gradient(vv)?.unwrap())?
            .to_f32()?
            .data()[..16]
            .to_vec();

        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "gpu": gpu_name,
                "cc": [cc_maj, cc_min],
                "dtype": "bf16",
                "checks": checks,
                "typed_tape_check": {
                    "b": b, "hq": hq, "hkv": hkv, "t": t, "d": d, "causal": true,
                    "ws_bytes": tape.resources().operator_workspace_bytes,
                    "dq_head": dq_t,
                    "dk_head": dk_t,
                    "dv_head": dv_t,
                }
            }))
            .unwrap()
        );
        return Ok(());
    }

    let mut cases = Vec::new();
    for &(name, b, hq, hkv, t, d, causal) in &[
        (
            "mha_t512_d64_causal",
            4usize,
            8usize,
            8usize,
            512usize,
            64usize,
            true,
        ),
        ("mha_t1024_d64_causal", 4, 8, 8, 1024, 64, true),
        ("mha_t2048_d64_causal", 4, 8, 8, 2048, 64, true),
        ("mha_t4096_d64_causal", 4, 8, 8, 4096, 64, true),
        ("mha_t1024_d64_full", 4, 8, 8, 1024, 64, false),
        ("mha_t512_d128_causal", 4, 8, 8, 512, 128, true),
        ("mha_t1024_d128_causal", 4, 8, 8, 1024, 128, true),
        ("mha_t2048_d128_causal", 4, 8, 8, 2048, 128, true),
        ("mha_t4096_d128_causal", 4, 8, 8, 4096, 128, true),
        ("mha_t1024_d128_full", 4, 8, 8, 1024, 128, false),
        ("gqa_t1024_d128_causal", 4, 8, 2, 1024, 128, true),
        ("gqa_t4096_d128_causal", 4, 8, 2, 4096, 128, true),
        ("mha_t1024_d256_causal", 2, 8, 8, 1024, 256, true),
    ] {
        let spec = SdpaSpec::new(b, hq, hkv, t, t, d, None, causal)?;
        let q = cuda.upload_bf16(&det_bf16(&[b, hq, t, d], 11, 0.5)?)?;
        let k = cuda.upload_bf16(&det_bf16(&[b, hkv, t, d], 12, 0.5)?)?;
        let v = cuda.upload_bf16(&det_bf16(&[b, hkv, t, d], 13, 0.5)?)?;
        let dout = cuda.upload_bf16(&det_bf16(&[b, hq, t, d], 14, 0.5)?)?;
        let mut o = cuda.zeros_bf16([b, hq, t, d])?;
        let mut dq = cuda.zeros_bf16([b, hq, t, d])?;
        let mut dk = cuda.zeros_bf16([b, hkv, t, d])?;
        let mut dv = cuda.zeros_bf16([b, hkv, t, d])?;

        let t_prep = Instant::now();
        let mut inf_plan = Bf16SdpaPlan::new_inference(&cuda, spec)?;
        let mut train_plan = Bf16SdpaPlan::new(&cuda, spec)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        // 1. Inference forward-only (zero-LSE)
        let first_infer_ms = cuda
            .measure(1, || inf_plan.forward_infer(&q, &k, &v, &mut o))?
            .device_us
            / 1e3;
        for _ in 0..warmup {
            inf_plan.forward_infer(&q, &k, &v, &mut o)?;
        }
        cuda.synchronize()?;
        let mut inf_t = Vec::with_capacity(iters);
        for _ in 0..iters {
            inf_t.push(
                cuda.measure(1, || inf_plan.forward_infer(&q, &k, &v, &mut o))?
                    .device_us
                    / 1e3,
            );
        }
        inf_t.sort_by(|a, b| a.total_cmp(b));

        // 2. Training (fwd + bwd)
        let mut run_train = || -> fast_audio::Result<()> {
            train_plan.forward(&q, &k, &v, &mut o)?;
            train_plan.backward(
                &q,
                &k,
                &v,
                &o,
                &dout,
                &mut dq,
                &mut dk,
                &mut dv,
                GradientMode::Overwrite,
            )
        };
        let first_train_ms = cuda.measure(1, &mut run_train)?.device_us / 1e3;
        for _ in 0..warmup {
            run_train()?;
        }
        cuda.synchronize()?;
        let mut tr_t = Vec::with_capacity(iters);
        for _ in 0..iters {
            tr_t.push(cuda.measure(1, &mut run_train)?.device_us / 1e3);
        }
        tr_t.sort_by(|a, b| a.total_cmp(b));

        let mask_factor = if causal { 0.5 } else { 1.0 };
        let fwd_flops =
            4.0 * (b as f64) * (hq as f64) * (t as f64) * (t as f64) * (d as f64) * mask_factor;
        let train_flops =
            14.0 * (b as f64) * (hq as f64) * (t as f64) * (t as f64) * (d as f64) * mask_factor;
        let inf_med = percentile(&inf_t, 0.50);
        let tr_med = percentile(&tr_t, 0.50);

        cases.push(serde_json::json!({
            "name": name,
            "b": b,
            "hq": hq,
            "hkv": hkv,
            "t": t,
            "d": d,
            "causal": causal,
            "prep_ms": prep_ms,
            "infer_ws_bytes": inf_plan.workspace_bytes(),
            "train_ws_bytes": train_plan.workspace_bytes(),
            "first_infer_ms": first_infer_ms,
            "infer_median_ms": inf_med,
            "infer_p95_ms": percentile(&inf_t, 0.95),
            "infer_p99_ms": percentile(&inf_t, 0.99),
            "infer_tflops": fwd_flops / (inf_med * 1e9),
            "first_train_ms": first_train_ms,
            "train_median_ms": tr_med,
            "train_p95_ms": percentile(&tr_t, 0.95),
            "train_p99_ms": percentile(&tr_t, 0.99),
            "train_tflops": train_flops / (tr_med * 1e9),
        }));
        std::thread::sleep(Duration::from_millis(50));
    }

    // 3. TypedTape BF16 SDPA captured training step (GQA T=1024 D=64)
    let (b, hq, hkv, t, d) = (4usize, 8usize, 2usize, 1024usize, 64usize);
    let mut builder = Builder::new()?;
    let qv = builder.leaf_typed([b, hq, t, d], DType::Bf16, true)?;
    let kv = builder.leaf_typed([b, hkv, t, d], DType::Bf16, true)?;
    let vv = builder.leaf_typed([b, hkv, t, d], DType::Bf16, true)?;
    let ov = builder.sdpa(qv, kv, vv, None, true)?;
    let prog = builder.finish(&[ov])?;
    let mut tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(
                qv,
                Shared::new(DeviceTypedTensor::Bf16(cuda.upload_bf16(&det_bf16(
                    &[b, hq, t, d],
                    21,
                    0.4,
                )?)?))?,
            ),
            Binding::new(
                kv,
                Shared::new(DeviceTypedTensor::Bf16(cuda.upload_bf16(&det_bf16(
                    &[b, hkv, t, d],
                    22,
                    0.4,
                )?)?))?,
            ),
            Binding::new(
                vv,
                Shared::new(DeviceTypedTensor::Bf16(cuda.upload_bf16(&det_bf16(
                    &[b, hkv, t, d],
                    23,
                    0.4,
                )?)?))?,
            ),
        ],
    )?;
    let w_dev = DeviceTypedTensor::Bf16(cuda.upload_bf16(&det_bf16(&[b, hq, t, d], 24, 0.4)?)?);
    let w_layout = Layout::contiguous([b, hq, t, d])?;
    let seed = [Seed::new(ov, &w_dev, &w_layout)];
    // Warmup + capture
    for _ in 0..(warmup.max(3)) {
        tape.step_captured(&seed, &[qv, kv, vv], 1e-4)?;
    }
    cuda.synchronize()?;
    let mut cap_t = Vec::with_capacity(iters);
    for _ in 0..iters {
        cap_t.push(
            cuda.measure(1, || tape.step_captured(&seed, &[qv, kv, vv], 1e-4))?
                .device_us
                / 1e3,
        );
    }
    cap_t.sort_by(|a, b| a.total_cmp(b));
    let tape_case = serde_json::json!({
        "name": "typed_tape_gqa_t1024_d64_causal_captured",
        "b": b, "hq": hq, "hkv": hkv, "t": t, "d": d, "causal": true,
        "has_captured_graph": tape.has_captured_graph(),
        "operator_ws_bytes": tape.resources().operator_workspace_bytes,
        "median_ms": percentile(&cap_t, 0.50),
        "p95_ms": percentile(&cap_t, 0.95),
        "p99_ms": percentile(&cap_t, 0.99),
    });

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "gpu": gpu_name,
            "cc": [cc_maj, cc_min],
            "dtype": "bf16",
            "cases": cases,
            "typed_tape": tape_case,
        }))
        .unwrap()
    );
    Ok(())
}
