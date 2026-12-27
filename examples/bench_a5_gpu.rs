//! Ticket A5 GPU benchmark & 50-step PyTorch parity exporter (BF16 mixed-precision training):
//! 1. BF16 MLP (`Matmul -> Bias -> Silu -> Matmul -> Bias -> Cast(F32) -> MSE`)
//! 2. BF16 SwiGLU + Residual + RMSNorm Block (`B=8, T=512, D=512, H=1536`)
//! 3. BF16 Audio Transformer Block (`RMSNorm + QKV + FA2 SDPA + OutProj + Residual + RMSNorm + SwiGLU`)
//! 4. BF16 Conv1d Encoder Block (`Conv1d -> Bias -> Silu -> Conv1d -> Bias + Residual -> MSE`)
//!
//! Run on CUDA GPU:
//!   `cargo run --release --features cuda,cudnn --example bench_a5_gpu -- --warmup 20 --iters 200`
//!   `cargo run --release --features cuda,cudnn --example bench_a5_gpu -- --verify`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_a5_gpu requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    inner::run()
}

#[cfg(feature = "cuda")]
mod inner {
    use fast_audio::{
        AdamWConfig, Bf16Tensor, BinaryOp, DType, PrecisionPolicy, ReduceOp, Result, Shared,
        Tensor, TypedTensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{self, Cuda, TypedTape},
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

    fn bf16_shared(
        cuda: &Cuda,
        dims: &[usize],
        seed: usize,
        scale: f32,
    ) -> Result<Shared<fast_audio::cuda::DeviceTypedTensor>> {
        let len: usize = dims.iter().product();
        let t = Tensor::from_vec(dims, det_vec(len, seed, scale))?;
        let bf = Bf16Tensor::from_f32(&t)?;
        Shared::new(cuda.upload_typed(&TypedTensor::Bf16(bf))?)
    }

    fn mse_loss(
        b: &mut Builder,
        pred: fast_audio::autograd::Value,
        target: fast_audio::autograd::Value,
        axes: &[usize],
    ) -> Result<fast_audio::autograd::Value> {
        let p_f32 = b.cast(pred, DType::F32)?;
        let t_f32 = b.cast(target, DType::F32)?;
        let diff = b.binary(BinaryOp::Sub, p_f32, t_f32)?;
        let sq = b.unary(UnaryOp::Square, diff)?;
        b.reduce(ReduceOp::Mean, sq, axes, false)
    }

    struct BenchStats {
        prep_ms: f64,
        first_call_us: f64,
        capture_call_us: f64,
        uncaptured_median_us: f64,
        median_us: f64,
        p95_us: f64,
        p99_us: f64,
        fused: bool,
        captured: bool,
        weights_bytes: usize,
        optimizer_state_bytes: usize,
        activation_bytes: usize,
        gradient_bytes: usize,
        operator_workspace_bytes: usize,
        operator_host_metadata_bytes: usize,
        tokens_per_step: usize,
        approx_flops_per_step: f64,
        losses: Vec<f32>,
    }

    fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_captured(
        cuda: &Cuda,
        tape: &mut TypedTape,
        opt: &mut cuda::AdamW,
        loss_val: fast_audio::autograd::Value,
        weights_bytes: usize,
        tokens_per_step: usize,
        approx_flops_per_step: f64,
        prep_ms: f64,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
    ) -> Result<BenchStats> {
        let mut losses = Vec::new();
        if verify_steps > 0 {
            for _ in 0..verify_steps {
                tape.forward()?;
                let v = cuda
                    .download_typed(tape.output(loss_val)?.storage())?
                    .to_f32()?
                    .data()[0];
                losses.push(v);
                tape.step_scalar_adamw_captured(opt)?;
            }
            cuda.synchronize()?;
            let res = tape.resources();
            return Ok(BenchStats {
                prep_ms,
                first_call_us: 0.0,
                capture_call_us: 0.0,
                uncaptured_median_us: 0.0,
                median_us: 0.0,
                p95_us: 0.0,
                p99_us: 0.0,
                fused: tape.has_fused_plan(),
                captured: tape.has_captured_graph(),
                weights_bytes,
                optimizer_state_bytes: opt.state_bytes(),
                activation_bytes: res.activation_bytes,
                gradient_bytes: res.gradient_bytes,
                operator_workspace_bytes: res.operator_workspace_bytes,
                operator_host_metadata_bytes: res.operator_host_metadata_bytes,
                tokens_per_step,
                approx_flops_per_step,
                losses,
            });
        }

        // Step 0 of captured API = cold step (triggers NVRTC compile + AdamW prep + warmup),
        // Step 1 = CUDA Graph capture.
        let t_first = Instant::now();
        tape.step_scalar_adamw_captured(opt)?;
        cuda.synchronize()?;
        let first_call_us = t_first.elapsed().as_secs_f64() * 1e6;

        let t_cap = Instant::now();
        tape.step_scalar_adamw_captured(opt)?;
        cuda.synchronize()?;
        let capture_call_us = t_cap.elapsed().as_secs_f64() * 1e6;

        let rem_warmup = warmup.saturating_sub(2).max(2);
        for _ in 0..rem_warmup {
            tape.step_scalar_adamw_captured(opt)?;
        }
        cuda.synchronize()?;

        let mut times_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            tape.step_scalar_adamw_captured(opt)?;
            cuda.synchronize()?;
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(|a, b| a.total_cmp(b));

        // Measure uncaptured (fused) baseline on same session after captured timing.
        let uncap_warmup = warmup.clamp(2, 5);
        let uncap_iters = iters.clamp(5, 20);
        for _ in 0..uncap_warmup {
            tape.step_scalar_adamw(opt)?;
        }
        cuda.synchronize()?;
        let mut uncap_times = Vec::with_capacity(uncap_iters);
        for _ in 0..uncap_iters {
            let t0 = Instant::now();
            tape.step_scalar_adamw(opt)?;
            cuda.synchronize()?;
            uncap_times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        uncap_times.sort_by(|a, b| a.total_cmp(b));
        let uncaptured_median_us = percentile_sorted(&uncap_times, 0.50);
        let res = tape.resources();
        Ok(BenchStats {
            prep_ms,
            first_call_us,
            capture_call_us,
            uncaptured_median_us,
            median_us: percentile_sorted(&times_us, 0.50),
            p95_us: percentile_sorted(&times_us, 0.95),
            p99_us: percentile_sorted(&times_us, 0.99),
            fused: tape.has_fused_plan(),
            captured: tape.has_captured_graph(),
            weights_bytes,
            optimizer_state_bytes: opt.state_bytes(),
            activation_bytes: res.activation_bytes,
            gradient_bytes: res.gradient_bytes,
            operator_workspace_bytes: res.operator_workspace_bytes,
            operator_host_metadata_bytes: res.operator_host_metadata_bytes,
            tokens_per_step,
            approx_flops_per_step,
            losses,
        })
    }

    fn adamw_cfg(lr: f32) -> AdamWConfig {
        AdamWConfig {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: Some(1.0),
        }
    }

    fn run_mlp(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
    ) -> Result<BenchStats> {
        let (bs, d_in, d_hid, d_out) = (64, 512, 1024, 512);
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
        let loss = mse_loss(&mut b, out, tgt, &[0, 1])?;
        let prog = b.finish(&[loss])?;

        let bx = bf16_shared(cuda, &[bs, d_in], 1, 0.25)?;
        let btgt = bf16_shared(cuda, &[bs, d_out], 2, 0.25)?;
        let bw1 = bf16_shared(cuda, &[d_in, d_hid], 3, 0.04)?;
        let bb1 = bf16_shared(cuda, &[d_hid], 4, 0.01)?;
        let bw2 = bf16_shared(cuda, &[d_hid, d_out], 5, 0.04)?;
        let bb2 = bf16_shared(cuda, &[d_out], 6, 0.01)?;
        let weights_bytes = (d_in * d_hid + d_hid + d_hid * d_out + d_out) * 2;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(
            cuda,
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
        let mut opt = cuda::AdamW::for_program(cuda, &prog, &[w1, b1, w2, b2], adamw_cfg(1e-3))?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        // 3x GEMM (fwd + dX + dW) for 2 linears: 6 * bs * (d_in*d_hid + d_hid*d_out)
        let flops = 6.0 * (bs as f64) * ((d_in * d_hid + d_hid * d_out) as f64);
        measure_captured(
            cuda,
            &mut tape,
            &mut opt,
            loss,
            weights_bytes,
            bs,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
        )
    }

    fn run_swiglu(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
    ) -> Result<BenchStats> {
        let (bs_t, d, h) = (8 * 512, 512, 1536);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs_t, d], DType::Bf16, false)?;
        let tgt = b.leaf_typed([bs_t, d], DType::Bf16, false)?;
        let wg = b.leaf_typed([d, h], DType::Bf16, true)?;
        let wu = b.leaf_typed([d, h], DType::Bf16, true)?;
        let wd = b.leaf_typed([h, d], DType::Bf16, true)?;

        let n = b.rms_norm(x, 1, 1e-5)?;
        let g = b.matmul(n, wg)?;
        let u = b.matmul(n, wu)?;
        let sg = b.unary(UnaryOp::Silu, g)?;
        let m = b.binary(BinaryOp::Mul, sg, u)?;
        let d_out = b.matmul(m, wd)?;
        let res = b.binary(BinaryOp::Add, d_out, x)?;
        let loss = mse_loss(&mut b, res, tgt, &[0, 1])?;
        let prog = b.finish(&[loss])?;

        let bx = bf16_shared(cuda, &[bs_t, d], 11, 0.2)?;
        let btgt = bf16_shared(cuda, &[bs_t, d], 12, 0.2)?;
        let bwg = bf16_shared(cuda, &[d, h], 13, 0.03)?;
        let bwu = bf16_shared(cuda, &[d, h], 14, 0.03)?;
        let bwd = bf16_shared(cuda, &[h, d], 15, 0.03)?;
        let weights_bytes = (3 * d * h) * 2;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(
            cuda,
            &prog,
            &[
                Binding::new(x, bx),
                Binding::new(tgt, btgt),
                Binding::new(wg, bwg),
                Binding::new(wu, bwu),
                Binding::new(wd, bwd),
            ],
        )?;
        let mut opt = cuda::AdamW::for_program(cuda, &prog, &[wg, wu, wd], adamw_cfg(1e-3))?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let flops = 6.0 * (bs_t as f64) * ((3 * d * h) as f64);
        measure_captured(
            cuda,
            &mut tape,
            &mut opt,
            loss,
            weights_bytes,
            bs_t,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
        )
    }

    fn run_transformer(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
    ) -> Result<BenchStats> {
        let (bs, heads, t, d_head) = (4, 8, 512, 64);
        let d = heads * d_head;
        let bt = bs * t;
        let h_ff = 1536;

        let mut b = Builder::new()?;
        let x = b.leaf_typed([bt, d], DType::Bf16, false)?;
        let tgt = b.leaf_typed([bt, d], DType::Bf16, false)?;
        let wq = b.leaf_typed([d, d], DType::Bf16, true)?;
        let wk = b.leaf_typed([d, d], DType::Bf16, true)?;
        let wv = b.leaf_typed([d, d], DType::Bf16, true)?;
        let wo = b.leaf_typed([d, d], DType::Bf16, true)?;
        let wg = b.leaf_typed([d, h_ff], DType::Bf16, true)?;
        let wu = b.leaf_typed([d, h_ff], DType::Bf16, true)?;
        let wd = b.leaf_typed([h_ff, d], DType::Bf16, true)?;

        let n1 = b.rms_norm(x, 1, 1e-5)?;
        let q = b.matmul(n1, wq)?;
        let k = b.matmul(n1, wk)?;
        let v = b.matmul(n1, wv)?;
        let q4 = b.reshape(q, [bs, t, heads, d_head])?;
        let k4 = b.reshape(k, [bs, t, heads, d_head])?;
        let v4 = b.reshape(v, [bs, t, heads, d_head])?;
        let qp = b.permute(q4, &[0, 2, 1, 3])?;
        let kp = b.permute(k4, &[0, 2, 1, 3])?;
        let vp = b.permute(v4, &[0, 2, 1, 3])?;
        let attn = b.sdpa(qp, kp, vp, None, true)?;
        let ap = b.permute(attn, &[0, 2, 1, 3])?;
        let ap_c = b.cast(ap, DType::Bf16)?;
        let af = b.reshape(ap_c, [bt, d])?;
        let o = b.matmul(af, wo)?;
        let h1 = b.binary(BinaryOp::Add, o, x)?;

        let n2 = b.rms_norm(h1, 1, 1e-5)?;
        let g = b.matmul(n2, wg)?;
        let u = b.matmul(n2, wu)?;
        let sg = b.unary(UnaryOp::Silu, g)?;
        let ffn_in = b.binary(BinaryOp::Mul, sg, u)?;
        let ffn_out = b.matmul(ffn_in, wd)?;
        let h2 = b.binary(BinaryOp::Add, ffn_out, h1)?;
        let loss = mse_loss(&mut b, h2, tgt, &[0, 1])?;
        let prog = b.finish(&[loss])?;

        let bx = bf16_shared(cuda, &[bt, d], 21, 0.2)?;
        let btgt = bf16_shared(cuda, &[bt, d], 22, 0.2)?;
        let bwq = bf16_shared(cuda, &[d, d], 23, 0.03)?;
        let bwk = bf16_shared(cuda, &[d, d], 24, 0.03)?;
        let bwv = bf16_shared(cuda, &[d, d], 25, 0.03)?;
        let bwo = bf16_shared(cuda, &[d, d], 26, 0.03)?;
        let bwg = bf16_shared(cuda, &[d, h_ff], 27, 0.03)?;
        let bwu = bf16_shared(cuda, &[d, h_ff], 28, 0.03)?;
        let bwd = bf16_shared(cuda, &[h_ff, d], 29, 0.03)?;
        let weights_bytes = (4 * d * d + 3 * d * h_ff) * 2;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(
            cuda,
            &prog,
            &[
                Binding::new(x, bx),
                Binding::new(tgt, btgt),
                Binding::new(wq, bwq),
                Binding::new(wk, bwk),
                Binding::new(wv, bwv),
                Binding::new(wo, bwo),
                Binding::new(wg, bwg),
                Binding::new(wu, bwu),
                Binding::new(wd, bwd),
            ],
        )?;
        let leaves = [wq, wk, wv, wo, wg, wu, wd];
        let mut opt = cuda::AdamW::for_program(cuda, &prog, &leaves, adamw_cfg(1e-4))?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let dense_flops = 6.0 * (bt as f64) * ((4 * d * d + 3 * d * h_ff) as f64);
        // Causal SDPA (fwd 0.5 + bwd 1.25 -> 1.75 * 4 * bs * heads * t^2 * d_head)
        let sdpa_flops =
            7.0 * (bs as f64) * (heads as f64) * (t as f64) * (t as f64) * (d_head as f64);
        measure_captured(
            cuda,
            &mut tape,
            &mut opt,
            loss,
            weights_bytes,
            bt,
            dense_flops + sdpa_flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
        )
    }

    fn run_conv1d(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
    ) -> Result<BenchStats> {
        let (bs, c, len) = (8, 256, 1024);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs, c, len], DType::Bf16, false)?;
        let tgt = b.leaf_typed([bs, c, len], DType::Bf16, false)?;
        let w1 = b.leaf_typed([c, c, 3], DType::Bf16, true)?;
        let b1 = b.leaf_typed([1, c, 1], DType::Bf16, true)?;
        let w2 = b.leaf_typed([c, c, 3], DType::Bf16, true)?;
        let b2 = b.leaf_typed([1, c, 1], DType::Bf16, true)?;

        let c1 = b.conv1d(x, w1, 1, 1, 1, 1)?;
        let h1 = b.binary(BinaryOp::Add, c1, b1)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let c2 = b.conv1d(a1, w2, 1, 1, 1, 1)?;
        let h2 = b.binary(BinaryOp::Add, c2, b2)?;
        let out = b.binary(BinaryOp::Add, h2, x)?;
        let loss = mse_loss(&mut b, out, tgt, &[0, 1, 2])?;
        let prog = b.finish(&[loss])?;

        let bx = bf16_shared(cuda, &[bs, c, len], 31, 0.2)?;
        let btgt = bf16_shared(cuda, &[bs, c, len], 32, 0.2)?;
        let bw1 = bf16_shared(cuda, &[c, c, 3], 33, 0.02)?;
        let bb1 = bf16_shared(cuda, &[1, c, 1], 34, 0.01)?;
        let bw2 = bf16_shared(cuda, &[c, c, 3], 35, 0.02)?;
        let bb2 = bf16_shared(cuda, &[1, c, 1], 36, 0.01)?;
        let weights_bytes = (2 * c * c * 3 + 2 * c) * 2;
        let t_prep = Instant::now();
        let mut tape = TypedTape::new(
            cuda,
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
        let mut opt = cuda::AdamW::for_program(cuda, &prog, &[w1, b1, w2, b2], adamw_cfg(1e-3))?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let flops = 2.0 * 6.0 * (bs as f64) * (len as f64) * ((c * c * 3) as f64);
        measure_captured(
            cuda,
            &mut tape,
            &mut opt,
            loss,
            weights_bytes,
            bs * len,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
        )
    }

    pub fn run() -> Result<()> {
        let mut warmup: usize = 20;
        let mut iters: usize = 200;
        let mut verify = false;
        let mut case_filter: Option<String> = None;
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
                "--case" => {
                    case_filter = args.next();
                }
                _ => {}
            }
        }

        let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed)?;
        let verify_steps = if verify { 50 } else { 0 };
        let mut cases: Vec<(&str, BenchStats)> = Vec::new();
        let want = |name: &str| case_filter.as_deref().is_none_or(|f| f == name);
        if want("bf16_mlp") {
            cases.push(("bf16_mlp", run_mlp(&cuda, warmup, iters, verify_steps)?));
        }
        if want("bf16_swiglu") {
            cases.push((
                "bf16_swiglu",
                run_swiglu(&cuda, warmup, iters, verify_steps)?,
            ));
        }
        if want("bf16_transformer") {
            cases.push((
                "bf16_transformer",
                run_transformer(&cuda, warmup, iters, verify_steps)?,
            ));
        }
        if want("bf16_conv1d") {
            cases.push((
                "bf16_conv1d",
                run_conv1d(&cuda, warmup, iters, verify_steps)?,
            ));
        }

        let mut json_entries = Vec::new();
        for (name, st) in cases {
            let loss_str: Vec<String> = st.losses.iter().map(|v| format!("{v:.8}")).collect();
            let tflops = if st.median_us > 0.0 {
                st.approx_flops_per_step / (st.median_us * 1e6)
            } else {
                0.0
            };
            let tokens_per_sec = if st.median_us > 0.0 {
                (st.tokens_per_step as f64) / (st.median_us * 1e-6)
            } else {
                0.0
            };
            json_entries.push(format!(
                "{{\"name\":\"{name}\",\"prep_ms\":{:.3},\"first_call_us\":{:.3},\"capture_call_us\":{:.3},\"uncaptured_median_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"tflops\":{tflops:.3},\"tokens_per_sec\":{tokens_per_sec:.1},\"fused\":{},\"captured\":{},\"weights_bytes\":{},\"optimizer_state_bytes\":{},\"activation_bytes\":{},\"gradient_bytes\":{},\"operator_workspace_bytes\":{},\"operator_host_metadata_bytes\":{},\"losses\":[{}]}}",
                st.prep_ms,
                st.first_call_us,
                st.capture_call_us,
                st.uncaptured_median_us,
                st.median_us,
                st.p95_us,
                st.p99_us,
                st.fused,
                st.captured,
                st.weights_bytes,
                st.optimizer_state_bytes,
                st.activation_bytes,
                st.gradient_bytes,
                st.operator_workspace_bytes,
                st.operator_host_metadata_bytes,
                loss_str.join(",")
            ));
        }
        println!("[{}]", json_entries.join(","));
        Ok(())
    }
}
