//! Ticket A1 CUDA benchmark & parity exporter:
//! 1. High-bandwidth 128-bit vectorized `CastPlan` (F32 <-> BF16, F32 <-> F16, BF16 <-> F16)
//! 2. Strict-FP32 `cuda::Tape` regression control vs mixed-precision `cuda::TypedTape` (BF16 TC + CUDA Graph).
//! 3. Deterministic 10-step BF16 `TypedTape` trajectory exporter (`--verify`) for PyTorch `autocast(bf16)` parity.
//!
//! Run on CUDA GPU:
//!   `cargo run --release --features cuda --example mixed-precision-bench -- --warmup 10 --iters 50`
//!   `cargo run --release --features cuda --example mixed-precision-bench -- --verify`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("mixed-precision-bench requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    use fast_audio::{
        BinaryOp, CastSpec, DType, GradientMode, Layout, PrecisionPolicy, ReduceOp, Shared, Tensor,
        TypedTensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{CastPlan, Cuda, Tape, TypedTape},
    };
    use std::env;
    use std::time::Instant;

    let mut warmup: usize = 10;
    let mut iters: usize = 50;
    let mut verify = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => {
                warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup);
            }
            "--iters" => {
                iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters);
            }
            "--verify" => {
                verify = true;
            }
            _ => {}
        }
    }

    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed)?;
    let gpu_name = cuda.device_name()?;

    let make_tensor = |dims: [usize; 2], scale: f32, seed: u64| -> fast_audio::Result<Tensor> {
        let len = dims[0] * dims[1];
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
        let (m, d, h) = (64usize, 64usize, 128usize);
        let lr = 0.05f32;
        let x_f32 = make_tensor([m, d], 0.5, 1)?;
        let w1_f32 = make_tensor([d, h], 0.2, 2)?;
        let w2_f32 = make_tensor([h, d], 0.2, 3)?;

        let mut b = Builder::new()?;
        let x = b.leaf_typed([m, d], DType::Bf16, false)?;
        let w1 = b.leaf_typed([d, h], DType::F32, true)?;
        let w2 = b.leaf_typed([h, d], DType::F32, true)?;
        let w1_b = b.cast(w1, DType::Bf16)?;
        let w2_b = b.cast(w2, DType::Bf16)?;
        let n1 = b.rms_norm(x, 1, 1e-5)?;
        let h1 = b.matmul(n1, w1_b)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let out = b.matmul(a1, w2_b)?;
        let res = b.binary(BinaryOp::Add, out, x)?;
        let res_f32 = b.cast(res, DType::F32)?;
        let sq = b.unary(UnaryOp::Square, res_f32)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
        let prog = b.finish(&[loss])?;

        let dx = Shared::new(cuda.upload_typed(&TypedTensor::from(x_f32).cast(DType::Bf16)?)?)?;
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

        let mut losses = Vec::with_capacity(10);
        let mut step0_dw1_head = Vec::new();
        let mut step0_dw2_head = Vec::new();
        for step in 0..10 {
            tape.forward()?;
            tape.backward_scalar(GradientMode::Overwrite)?;
            cuda.synchronize()?;
            let l = cuda
                .download_typed(tape.output(loss)?.storage())?
                .as_f32()?
                .data()[0];
            losses.push(l);
            if step == 0 {
                let g1 = cuda.download_typed(tape.gradient(w1)?.unwrap())?;
                let g2 = cuda.download_typed(tape.gradient(w2)?.unwrap())?;
                step0_dw1_head = g1.as_f32()?.data()[..16].to_vec();
                step0_dw2_head = g2.as_f32()?.data()[..16].to_vec();
            }
            tape.sgd(&[w1, w2], lr)?;
            cuda.synchronize()?;
        }

        let out = serde_json::json!({
            "gpu": gpu_name,
            "m": m,
            "d": d,
            "h": h,
            "lr": lr,
            "losses": losses,
            "step0_dw1_head": step0_dw1_head,
            "step0_dw2_head": step0_dw2_head,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return Ok(());
    }

    // 1. Cast HBM bandwidth suite at N = 16,777,216 (16M elements).
    let n_cast = 16 * 1024 * 1024;
    let cast_layout = Layout::contiguous([n_cast])?;
    let cast_pairs = [
        ("cast_f32_to_bf16_16m", DType::F32, DType::Bf16),
        ("cast_bf16_to_f32_16m", DType::Bf16, DType::F32),
        ("cast_f32_to_f16_16m", DType::F32, DType::F16),
        ("cast_f16_to_f32_16m", DType::F16, DType::F32),
        ("cast_bf16_to_f16_16m", DType::Bf16, DType::F16),
    ];

    let mut results = Vec::new();
    for (name, src_dt, dst_dt) in cast_pairs {
        let d_src = cuda.zeros_typed(src_dt, [n_cast])?;
        let mut d_dst = cuda.zeros_typed(dst_dt, [n_cast])?;
        let spec = CastSpec::new(src_dt, dst_dt)?;
        let t_prep = Instant::now();
        let plan = CastPlan::new(&cuda, spec, &cast_layout, &cast_layout)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let src_v = d_src.view(&cast_layout)?;
        let mut dst_v = d_dst.view_mut(&cast_layout)?;
        let first_ms = cuda.measure(1, || plan.run(&src_v, &mut dst_v))?.device_us / 1e3;
        for _ in 0..warmup {
            plan.run(&src_v, &mut dst_v)?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ms = cuda.measure(1, || plan.run(&src_v, &mut dst_v))?.device_us / 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = percentile(&times, 0.50);
        let p95_ms = percentile(&times, 0.95);
        let p99_ms = percentile(&times, 0.99);
        let total_bytes = (n_cast * (src_dt.byte_size() + dst_dt.byte_size())) as f64;
        let gbps = (total_bytes / 1e9) / (median_ms / 1e3);
        results.push(serde_json::json!({
            "name": name,
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "median_ms": median_ms,
            "p95_ms": p95_ms,
            "p99_ms": p99_ms,
            "gbps": gbps,
            "bytes_moved": total_bytes as u64,
        }));
    }

    // 2. Composed 2-layer Audio FFN block: [2048, 1024] -> [2048, 2048] -> [2048, 1024]
    // Compare Strict FP32 cuda::Tape vs Mixed-Precision BF16 cuda::TypedTape (CUDA Graph captured).
    let (m, d, h) = (2048usize, 1024usize, 2048usize);
    let x_f32 = make_tensor([m, d], 0.5, 1)?;
    let w1_f32 = make_tensor([d, h], 0.04, 2)?;
    let w2_f32 = make_tensor([h, d], 0.04, 3)?;

    // 2a. Strict FP32 cuda::Tape
    let fp32_ms = {
        let t_prep = Instant::now();
        let mut b = Builder::new()?;
        let x = b.leaf([m, d], false)?;
        let w1 = b.leaf([d, h], true)?;
        let w2 = b.leaf([h, d], true)?;
        let n1 = b.rms_norm(x, 1, 1e-5)?;
        let h1 = b.matmul(n1, w1)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let out = b.matmul(a1, w2)?;
        let res = b.binary(BinaryOp::Add, out, x)?;
        let sq = b.unary(UnaryOp::Square, res)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
        let prog = b.finish(&[loss])?;
        let dx = Shared::new(cuda.upload(&x_f32)?)?;
        let dw1 = Shared::new(cuda.upload(&w1_f32)?)?;
        let dw2 = Shared::new(cuda.upload(&w2_f32)?)?;
        let mut tape = Tape::new(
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
        // Call 1: uncaptured warm step; Call 2: CUDA Graph capture + launch.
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
        let p95 = percentile(&times, 0.95);
        let p99 = percentile(&times, 0.99);
        let total_mem = r.activation_bytes
            + r.gradient_bytes
            + r.edge_scratch_bytes
            + r.operator_workspace_bytes;
        let weight_bytes = (m * d + d * h + h * d) * 4;
        results.push(serde_json::json!({
            "name": "ffn_2048x1024x2048_fp32_tape_captured",
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "capture_ms": capture_ms,
            "median_ms": med,
            "p95_ms": p95,
            "p99_ms": p99,
            "captured": tape.has_captured_graph(),
            "weight_bytes": weight_bytes,
            "tape_bytes": total_mem,
            "total_device_bytes": weight_bytes + total_mem,
            "activation_bytes": r.activation_bytes,
            "gradient_bytes": r.gradient_bytes,
            "edge_scratch_bytes": r.edge_scratch_bytes,
            "workspace_bytes": r.operator_workspace_bytes,
        }));
        med
    };

    // 2b. Mixed-precision BF16 cuda::TypedTape (FP32 master weights cast to BF16, BF16 TC Matmul + RmsNorm, FP32 loss)
    let bf16_ms = {
        let t_prep = Instant::now();
        let mut b = Builder::new()?;
        let x = b.leaf_typed([m, d], DType::Bf16, false)?;
        let w1 = b.leaf_typed([d, h], DType::F32, true)?;
        let w2 = b.leaf_typed([h, d], DType::F32, true)?;
        let w1_b = b.cast(w1, DType::Bf16)?;
        let w2_b = b.cast(w2, DType::Bf16)?;
        let n1 = b.rms_norm(x, 1, 1e-5)?;
        let h1 = b.matmul(n1, w1_b)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let out = b.matmul(a1, w2_b)?;
        let res = b.binary(BinaryOp::Add, out, x)?;
        let res_f32 = b.cast(res, DType::F32)?;
        let sq = b.unary(UnaryOp::Square, res_f32)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
        let prog = b.finish(&[loss])?;
        let dx = Shared::new(cuda.upload_typed(&TypedTensor::from(x_f32).cast(DType::Bf16)?)?)?;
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
        let p95 = percentile(&times, 0.95);
        let p99 = percentile(&times, 0.99);
        let total_mem = r.activation_bytes
            + r.gradient_bytes
            + r.edge_scratch_bytes
            + r.operator_workspace_bytes;
        let weight_bytes = m * d * 2 + (d * h + h * d) * 4;
        results.push(serde_json::json!({
            "name": "ffn_2048x1024x2048_bf16_typed_tape_captured",
            "prep_ms": prep_ms,
            "first_ms": first_ms,
            "capture_ms": capture_ms,
            "median_ms": med,
            "p95_ms": p95,
            "p99_ms": p99,
            "captured": tape.has_captured_graph(),
            "weight_bytes": weight_bytes,
            "tape_bytes": total_mem,
            "total_device_bytes": weight_bytes + total_mem,
            "activation_bytes": r.activation_bytes,
            "gradient_bytes": r.gradient_bytes,
            "edge_scratch_bytes": r.edge_scratch_bytes,
            "workspace_bytes": r.operator_workspace_bytes,
            "speedup_vs_fp32_tape": fp32_ms / med,
        }));
        med
    };
    let _ = bf16_ms;

    let report = serde_json::json!({
        "gpu": gpu_name,
        "warmup": warmup,
        "iters": iters,
        "benchmarks": results,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
