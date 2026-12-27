//! Ticket A5 Intel CPU BF16/oneDNN & mixed-precision training benchmark.
//!
//! Run on Intel CPU:
//!   `cargo run --release --features mkl,onednn --example bench_a5_cpu -- --threads 4 --warmup 10 --iters 50`

use fast_audio::{
    AdamWConfig, Bf16Tensor, BinaryOp, DType, Layout, ReduceOp, Result, Shared, Tensor,
    TypedTensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{AdamW, Cpu, TypedTape},
};
use std::{env, time::Instant};

fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let m = ((i.wrapping_mul(173) + seed.wrapping_mul(31) + 7) % 127) as i32 - 63;
            (m as f32) * (scale / 63.0)
        })
        .collect()
}

fn bf16_shared(dims: &[usize], seed: usize, scale: f32) -> Result<Shared<TypedTensor>> {
    let len: usize = dims.iter().product();
    let t = Tensor::from_vec(dims, det_vec(len, seed, scale))?;
    Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?))
}

fn select_cpu(threads: u16) -> Result<Cpu> {
    #[cfg(feature = "mkl")]
    {
        Cpu::mkl(threads)
    }
    #[cfg(not(feature = "mkl"))]
    {
        let _ = threads;
        Ok(Cpu::Reference)
    }
}

struct CpuStats {
    prep_ms: f64,
    first_call_us: f64,
    median_us: f64,
    p95_us: f64,
    p99_us: f64,
    extra_bytes: usize,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len().saturating_sub(1))]
}

fn time_stats<F: FnMut() -> Result<()>>(
    prep_ms: f64,
    extra_bytes: usize,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<CpuStats> {
    let t_first = Instant::now();
    f()?;
    let first_call_us = t_first.elapsed().as_secs_f64() * 1e6;
    for _ in 0..warmup.saturating_sub(1) {
        f()?;
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Ok(CpuStats {
        prep_ms,
        first_call_us,
        median_us: percentile_sorted(&times, 0.50),
        p95_us: percentile_sorted(&times, 0.95),
        p99_us: percentile_sorted(&times, 0.99),
        extra_bytes,
    })
}

fn push_stat(results: &mut Vec<String>, name: &str, st: &CpuStats) {
    results.push(format!(
        "{{\"name\":\"{name}\",\"prep_ms\":{:.3},\"first_call_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"bytes\":{}}}",
        st.prep_ms, st.first_call_us, st.median_us, st.p95_us, st.p99_us, st.extra_bytes
    ));
}

fn main() -> Result<()> {
    let mut warmup: usize = 5;
    let mut iters: usize = 30;
    let mut threads: u16 = 4;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => {
                warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup);
            }
            "--iters" => {
                iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters);
            }
            "--threads" => {
                threads = args.next().and_then(|s| s.parse().ok()).unwrap_or(threads);
            }
            _ => {}
        }
    }

    let cpu = select_cpu(threads)?;
    let (isa_name, support_tier) = {
        #[cfg(feature = "onednn")]
        {
            (
                fast_audio::onednn::effective_cpu_isa().to_string(),
                format!("{:?}", fast_audio::onednn::bf16_support()),
            )
        }
        #[cfg(not(feature = "onednn"))]
        {
            ("none".to_string(), "Disabled".to_string())
        }
    };

    let mut results: Vec<String> = Vec::new();

    // 1. Direct oneDNN Bf16Matmul & Bf16Conv1d (if supported by effective ISA)
    #[cfg(feature = "onednn")]
    {
        use fast_audio::{
            Conv1dSpec,
            onednn::{Bf16Conv1d, Bf16Matmul, FaOnednnMatmulDesc, TrainConvKind},
        };
        let (m, k, n) = (512, 512, 512);
        let a = Bf16Tensor::from_f32(&Tensor::from_vec([m, k], det_vec(m * k, 1, 0.2))?)?;
        let b = Bf16Tensor::from_f32(&Tensor::from_vec([k, n], det_vec(k * n, 2, 0.04))?)?;
        let mut c = Bf16Tensor::zeros([m, n])?;
        let la = Layout::contiguous([m, k])?;
        let lb = Layout::contiguous([k, n])?;
        let lc = Layout::contiguous([m, n])?;
        let desc = FaOnednnMatmulDesc::for_layouts(
            &la,
            &lb,
            &lc,
            DType::Bf16,
            DType::Bf16,
            DType::Bf16,
            false,
            threads,
        )?
        .unwrap();
        let t_prep_mm = Instant::now();
        if let Some(mut mm) = Bf16Matmul::try_new(&desc)? {
            let prep_ms = t_prep_mm.elapsed().as_secs_f64() * 1e3;
            let ws = mm.workspace_bytes();
            let st = time_stats(prep_ms, ws, warmup, iters, || mm.run_bf16(&a, &b, &mut c))?;
            push_stat(&mut results, "bf16_matmul_512", &st);
        }

        let spec = Conv1dSpec {
            batch: 8,
            in_channels: 128,
            out_channels: 128,
            input_len: 512,
            kernel: 3,
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let x1 = Bf16Tensor::from_f32(&Tensor::from_vec(
            spec.input_shape(),
            det_vec(8 * 128 * 512, 3, 0.2),
        )?)?;
        let w1 = Bf16Tensor::from_f32(&Tensor::from_vec(
            spec.weight_shape(),
            det_vec(128 * 128 * 3, 4, 0.03),
        )?)?;
        let mut y1 = Bf16Tensor::zeros([8, 128, 512])?;
        let t_prep_c = Instant::now();
        if let Some(mut conv) =
            Bf16Conv1d::try_new_conv(&spec, TrainConvKind::Forward, false, threads)?
        {
            let prep_ms = t_prep_c.elapsed().as_secs_f64() * 1e3;
            let ws = conv.workspace_bytes();
            let st = time_stats(prep_ms, ws, warmup, iters, || {
                conv.run(&x1, &w1, None, &mut y1)
            })?;
            push_stat(&mut results, "bf16_conv1d_fwd", &st);
        }
    }

    // 2. Direct Bf16Norm fwd+bwd on TypedTape
    {
        let mut b = Builder::new()?;
        let x = b.leaf_typed([32, 512], DType::Bf16, true)?;
        let nrm = b.rms_norm(x, 1, 1e-5)?;
        let prog = b.finish(&[nrm])?;
        let bx = bf16_shared(&[32, 512], 5, 0.2)?;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(cpu, &prog, &[Binding::new(x, bx)])?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let bytes = res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes;
        let dy = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [32, 512],
            det_vec(32 * 512, 6, 0.1),
        )?)?);
        let ldy = Layout::contiguous([32, 512])?;
        let st = time_stats(prep_ms, bytes, warmup, iters, || {
            tape.forward()?;
            let seed = fast_audio::autograd::Seed::new(nrm, &dy, &ldy);
            tape.backward(&[seed], fast_audio::GradientMode::Overwrite)
        })?;
        push_stat(&mut results, "bf16_rmsnorm_fwd_bwd", &st);
    }

    // 3. End-to-end BF16 MLP training step (`TypedTape + cpu::AdamW`)
    {
        let (bs, d_in, d_hid, d_out) = (32, 256, 512, 256);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs, d_in], DType::Bf16, false)?;
        let tgt = b.leaf_typed([bs, d_out], DType::Bf16, false)?;
        let w1 = b.leaf_typed([d_in, d_hid], DType::Bf16, true)?;
        let b1 = b.leaf_typed([d_hid], DType::Bf16, true)?;
        let w2 = b.leaf_typed([d_hid, d_out], DType::Bf16, true)?;
        let b2 = b.leaf_typed([d_out], DType::Bf16, true)?;
        let h1 = b.matmul(x, w1)?;
        let h1b = b.binary(BinaryOp::Add, h1, b1)?;
        let a1 = b.unary(UnaryOp::Silu, h1b)?;
        let h2 = b.matmul(a1, w2)?;
        let out = b.binary(BinaryOp::Add, h2, b2)?;
        let p_f32 = b.cast(out, DType::F32)?;
        let t_f32 = b.cast(tgt, DType::F32)?;
        let diff = b.binary(BinaryOp::Sub, p_f32, t_f32)?;
        let sq = b.unary(UnaryOp::Square, diff)?;
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1], false)?;
        let prog = b.finish(&[loss])?;

        let bx = bf16_shared(&[bs, d_in], 7, 0.2)?;
        let btgt = bf16_shared(&[bs, d_out], 8, 0.2)?;
        let bw1 = bf16_shared(&[d_in, d_hid], 9, 0.04)?;
        let bb1 = bf16_shared(&[d_hid], 10, 0.01)?;
        let bw2 = bf16_shared(&[d_hid, d_out], 11, 0.04)?;
        let bb2 = bf16_shared(&[d_out], 12, 0.01)?;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(x, bx),
                Binding::new(tgt, btgt),
                Binding::new(w1, bw1),
                Binding::new(b1, bb1),
                Binding::new(w2, bw2),
                Binding::new(b2, bb2),
            ],
        )?;
        let mut opt = AdamW::for_program(
            &prog,
            &[w1, b1, w2, b2],
            AdamWConfig {
                max_grad_norm: Some(1.0),
                ..Default::default()
            },
        )?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let bytes = res.activation_bytes
            + res.gradient_bytes
            + res.operator_workspace_bytes
            + opt.state_bytes();
        let st = time_stats(prep_ms, bytes, warmup, iters, || {
            tape.step_scalar_adamw(&mut opt)
        })?;
        push_stat(&mut results, "bf16_mlp_adamw_step", &st);
    }

    println!(
        "{{\"isa\":\"{isa_name}\",\"bf16_support\":\"{support_tier}\",\"threads\":{threads},\"benchmarks\":[{}]}}",
        results.join(",")
    );
    Ok(())
}
