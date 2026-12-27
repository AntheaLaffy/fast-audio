//! Ticket A2 CUDA benchmark & parity exporter:
//! 1. Low-batch `M = 1, 2, 4, 8` Warp-Reduced GEMV (HBM bandwidth & fused Bias+GELU/SiLU epilogues)
//! 2. Dense Tensor Core GEMM (`M = 512, 2048, 4096`) via `cublasLt` heuristic cache (plain & fused Bias+GELU)
//! 3. Strided Batched `Bmm` (`[16, 512, 64] @ [16, 64, 512]`)
//! 4. End-to-end mixed-precision `TypedTape` 2-layer FFN (`[2048, 1024] -> [2048, 2048] -> [2048, 1024]`)
//!
//! Runs in `FP16` on `sm_75` (T4) and in `BF16` (or `--dtype fp16|bf16`) on `sm_80+` (L4/A100/G4).

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cublaslt-bench requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    use fast_audio::{
        BinaryOp, DType, PrecisionPolicy, ReduceOp, Shared, Tensor, TypedTensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{CublasLtDesc, CublasLtMatmulPlan, Cuda, MatmulEpilogue, TypedTape},
    };
    use std::env;
    use std::time::Instant;

    let mut warmup: usize = 15;
    let mut iters: usize = 60;
    let mut dtype_arg = String::from("auto");
    let mut verify = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup),
            "--iters" => iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters),
            "--dtype" => dtype_arg = args.next().unwrap_or(dtype_arg),
            "--verify" => verify = true,
            _ => {}
        }
    }

    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed)?;
    let gpu_name = cuda.device_name()?;
    let (cc_maj, cc_min) = cuda.compute_capability()?;
    let dt = match dtype_arg.as_str() {
        "bf16" => DType::Bf16,
        "fp16" | "f16" => DType::F16,
        _ => {
            if cuda.supports_bf16_tensor_cores() {
                DType::Bf16
            } else {
                DType::F16
            }
        }
    };
    let dt_str = if dt == DType::Bf16 { "bf16" } else { "fp16" };

    let make_tensor = |dims: &[usize], scale: f32, seed: u64| -> fast_audio::Result<Tensor> {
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
        Tensor::from_vec(dims, data)
    };

    let percentile = |sorted: &[f64], p: f64| -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    };

    if verify {
        let mut checks = Vec::new();
        for &(label, m, n, k, ep) in &[
            (
                "gemv_m1_gelu_bias",
                1usize,
                1024usize,
                1024usize,
                MatmulEpilogue::GeluBias,
            ),
            ("gemv_m4_silu_bias", 4, 1024, 1024, MatmulEpilogue::SiluBias),
            (
                "gemm_m128_gelu_bias",
                128,
                1024,
                1024,
                MatmulEpilogue::GeluBias,
            ),
            (
                "gemm_m128_silu_bias",
                128,
                1024,
                1024,
                MatmulEpilogue::SiluBias,
            ),
        ] {
            let a = TypedTensor::from(make_tensor(&[m, k], 0.4, 11)?).cast(dt)?;
            let b = TypedTensor::from(make_tensor(&[n, k], 0.2, 22)?).cast(dt)?;
            let bias = TypedTensor::from(make_tensor(&[n], 0.2, 33)?).cast(dt)?;
            let da = cuda.upload_typed(&a)?;
            let db = cuda.upload_typed(&b)?;
            let dbias = cuda.upload_typed(&bias)?;
            let mut dc = cuda.zeros_typed(dt, [m, n])?;
            let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, true);
            desc.epilogue = ep;
            let plan = CublasLtMatmulPlan::new(&cuda, desc)?;
            plan.run_typed(&da, &db, Some(&dbias), &mut dc, 1.0, 0.0)?;
            let out = cuda.download_typed(&dc)?.to_f32()?;
            checks.push(serde_json::json!({
                "name": label,
                "m": m, "n": n, "k": k,
                "route": format!("{:?}", plan.route()),
                "head": out.data()[..16],
            }));
        }
        let report = serde_json::json!({
            "gpu": gpu_name,
            "cc": [cc_maj, cc_min],
            "dtype": dt_str,
            "checks": checks,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return Ok(());
    }

    let mut results = Vec::new();

    // 1. Low-batch GEMV inference suite (M = 1, 2, 4, 8) — Y = X[M,K] @ W[N,K]^T (+ Bias + Act)
    let gemv_cases = [
        (
            "gemv_m1_4096x4096",
            1usize,
            4096usize,
            4096usize,
            MatmulEpilogue::None,
        ),
        (
            "gemv_m1_4096x4096_gelu_bias",
            1,
            4096,
            4096,
            MatmulEpilogue::GeluBias,
        ),
        (
            "gemv_m1_4096x4096_silu_bias",
            1,
            4096,
            4096,
            MatmulEpilogue::SiluBias,
        ),
        ("gemv_m4_4096x4096", 4, 4096, 4096, MatmulEpilogue::None),
        (
            "gemv_m4_4096x4096_silu_bias",
            4,
            4096,
            4096,
            MatmulEpilogue::SiluBias,
        ),
        (
            "gemv_m1_2048x1024_silu_bias",
            1,
            2048,
            1024,
            MatmulEpilogue::SiluBias,
        ),
        (
            "gemv_m4_2048x1024_silu_bias",
            4,
            2048,
            1024,
            MatmulEpilogue::SiluBias,
        ),
    ];
    for (name, m, n, k, ep) in gemv_cases {
        let da = cuda.zeros_typed(dt, [m, k])?;
        let db = cuda.zeros_typed(dt, [n, k])?;
        let dbias = cuda.zeros_typed(dt, [n])?;
        let mut dc = cuda.zeros_typed(dt, [m, n])?;
        let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, true);
        desc.epilogue = ep;
        let t_prep = Instant::now();
        let plan = CublasLtMatmulPlan::new(&cuda, desc)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let bias_opt = if ep.has_bias() { Some(&dbias) } else { None };
        let first_ms = cuda
            .measure(1, || plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0))?
            .device_us
            / 1e3;
        for _ in 0..warmup {
            plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0)?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ms = cuda
                .measure(1, || plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0))?
                .device_us
                / 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = percentile(&times, 0.50);
        let bytes =
            ((m * k + n * k + m * n + if ep.has_bias() { n } else { 0 }) * dt.byte_size()) as f64;
        let gbps = (bytes / 1e9) / (med / 1e3);
        let tflops = (2.0 * m as f64 * n as f64 * k as f64 / 1e12) / (med / 1e3);
        results.push(serde_json::json!({
            "name": name,
            "kind": "gemv",
            "m": m, "n": n, "k": k,
            "route": format!("{:?}", plan.route()),
            "fused_epilogue": plan.has_fused_epilogue(),
            "workspace_bytes": plan.workspace_bytes(),
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "median_ms": med,
            "p95_ms": percentile(&times, 0.95),
            "p99_ms": percentile(&times, 0.99),
            "gbps": gbps,
            "tflops": tflops,
        }));
    }

    // 2. Dense Tensor Core GEMM training/prefill suite (M = 512, 2048, 4096)
    let gemm_cases = [
        (
            "gemm_m512_2048x1024",
            512usize,
            2048usize,
            1024usize,
            MatmulEpilogue::None,
        ),
        (
            "gemm_m2048_2048x1024",
            2048,
            2048,
            1024,
            MatmulEpilogue::None,
        ),
        (
            "gemm_m2048_2048x1024_gelu_bias",
            2048,
            2048,
            1024,
            MatmulEpilogue::GeluBias,
        ),
        (
            "gemm_m2048_2048x1024_silu_bias",
            2048,
            2048,
            1024,
            MatmulEpilogue::SiluBias,
        ),
        (
            "gemm_m4096_1024x1024",
            4096,
            1024,
            1024,
            MatmulEpilogue::None,
        ),
    ];
    for (name, m, n, k, ep) in gemm_cases {
        let da = cuda.zeros_typed(dt, [m, k])?;
        let db = cuda.zeros_typed(dt, [n, k])?;
        let dbias = cuda.zeros_typed(dt, [n])?;
        let mut dc = cuda.zeros_typed(dt, [m, n])?;
        let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, true);
        desc.epilogue = ep;
        let t_prep = Instant::now();
        let plan = CublasLtMatmulPlan::new(&cuda, desc)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let bias_opt = if ep.has_bias() { Some(&dbias) } else { None };
        let first_ms = cuda
            .measure(1, || plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0))?
            .device_us
            / 1e3;
        for _ in 0..warmup {
            plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0)?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ms = cuda
                .measure(1, || plan.run_typed(&da, &db, bias_opt, &mut dc, 1.0, 0.0))?
                .device_us
                / 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = percentile(&times, 0.50);
        let tflops = (2.0 * m as f64 * n as f64 * k as f64 / 1e12) / (med / 1e3);
        results.push(serde_json::json!({
            "name": name,
            "kind": "gemm",
            "m": m, "n": n, "k": k,
            "route": format!("{:?}", plan.route()),
            "fused_epilogue": plan.has_fused_epilogue(),
            "workspace_bytes": plan.workspace_bytes(),
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "median_ms": med,
            "p95_ms": percentile(&times, 0.95),
            "p99_ms": percentile(&times, 0.99),
            "tflops": tflops,
        }));
    }

    // 3. Strided Batched BMM ([16, 512, 64] @ [16, 64, 512])
    {
        let (batch, m, n, k) = (16usize, 512usize, 512usize, 64usize);
        let da = cuda.zeros_typed(dt, [batch, m, k])?;
        let db = cuda.zeros_typed(dt, [batch, k, n])?;
        let mut dc = cuda.zeros_typed(dt, [batch, m, n])?;
        let mut desc = CublasLtDesc::dense_2d(dt, m, n, k, false, false);
        desc.batch_count = batch;
        desc.stride_a = (m * k) as i64;
        desc.stride_b = (k * n) as i64;
        desc.stride_c = (m * n) as i64;
        let t_prep = Instant::now();
        let plan = CublasLtMatmulPlan::new(&cuda, desc)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let first_ms = cuda
            .measure(1, || plan.run_typed(&da, &db, None, &mut dc, 1.0, 0.0))?
            .device_us
            / 1e3;
        for _ in 0..warmup {
            plan.run_typed(&da, &db, None, &mut dc, 1.0, 0.0)?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ms = cuda
                .measure(1, || plan.run_typed(&da, &db, None, &mut dc, 1.0, 0.0))?
                .device_us
                / 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = percentile(&times, 0.50);
        let tflops = (2.0 * batch as f64 * m as f64 * n as f64 * k as f64 / 1e12) / (med / 1e3);
        results.push(serde_json::json!({
            "name": "bmm_16x512x64x512",
            "kind": "bmm",
            "batch": batch, "m": m, "n": n, "k": k,
            "route": format!("{:?}", plan.route()),
            "workspace_bytes": plan.workspace_bytes(),
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "median_ms": med,
            "p95_ms": percentile(&times, 0.95),
            "p99_ms": percentile(&times, 0.99),
            "tflops": tflops,
        }));
    }

    // 4. End-to-end mixed-precision TypedTape 2-layer FFN ([2048, 1024] -> [2048, 2048] -> [2048, 1024])
    {
        let (m, d, h) = (2048usize, 1024usize, 2048usize);
        let x_f32 = make_tensor(&[m, d], 0.5, 1)?;
        let w1_f32 = make_tensor(&[d, h], 0.04, 2)?;
        let w2_f32 = make_tensor(&[h, d], 0.04, 3)?;
        let t_prep = Instant::now();
        let mut b = Builder::new()?;
        let x = b.leaf_typed([m, d], dt, false)?;
        let w1 = b.leaf_typed([d, h], DType::F32, true)?;
        let w2 = b.leaf_typed([h, d], DType::F32, true)?;
        let w1_l = b.cast(w1, dt)?;
        let w2_l = b.cast(w2, dt)?;
        let n1 = b.rms_norm(x, 1, 1e-5)?;
        let h1 = b.matmul(n1, w1_l)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let out = b.matmul(a1, w2_l)?;
        let res = b.binary(BinaryOp::Add, out, x)?;
        let res_f32 = b.cast(res, DType::F32)?;
        let sq = b.unary(UnaryOp::Square, res_f32)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
        let prog = b.finish(&[loss])?;
        let dx = Shared::new(cuda.upload_typed(&TypedTensor::from(x_f32).cast(dt)?)?)?;
        let dw1 = Shared::new(cuda.upload_typed(&TypedTensor::F32(w1_f32))?)?;
        let dw2 = Shared::new(cuda.upload_typed(&TypedTensor::F32(w2_f32))?)?;
        let mut tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, dx),
                Binding::new(w1, dw1),
                Binding::new(w2, dw2),
            ],
        )?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let r = tape.resources();
        let first_ms = cuda
            .measure(1, || tape.step_scalar_captured(&[w1, w2], 1e-4))?
            .device_us
            / 1e3;
        let t_cap = Instant::now();
        tape.step_scalar_captured(&[w1, w2], 1e-4)?;
        cuda.synchronize()?;
        let capture_ms = t_cap.elapsed().as_secs_f64() * 1e3;
        for _ in 0..warmup {
            tape.step_scalar_captured(&[w1, w2], 1e-4)?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ms = cuda
                .measure(1, || tape.step_scalar_captured(&[w1, w2], 1e-4))?
                .device_us
                / 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = percentile(&times, 0.50);
        let tape_bytes = r.activation_bytes
            + r.gradient_bytes
            + r.edge_scratch_bytes
            + r.operator_workspace_bytes;
        let weight_bytes = m * d * 2 + (d * h + h * d) * 4;
        results.push(serde_json::json!({
            "name": "ffn_2048x1024x2048_tc_typed_tape_captured",
            "kind": "tape",
            "captured": tape.has_captured_graph(),
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "capture_ms": capture_ms,
            "median_ms": med,
            "p95_ms": percentile(&times, 0.95),
            "p99_ms": percentile(&times, 0.99),
            "weight_bytes": weight_bytes,
            "tape_bytes": tape_bytes,
            "total_device_bytes": weight_bytes + tape_bytes,
            "activation_bytes": r.activation_bytes,
            "gradient_bytes": r.gradient_bytes,
            "workspace_bytes": r.operator_workspace_bytes,
        }));
    }

    let report = serde_json::json!({
        "gpu": gpu_name,
        "cc": [cc_maj, cc_min],
        "dtype": dt_str,
        "warmup": warmup,
        "iters": iters,
        "benchmarks": results,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
