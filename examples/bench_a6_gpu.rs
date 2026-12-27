//! Ticket A6 GPU benchmark & 50-step PyTorch parity exporter (IEEE FP16 Tensor Core training
//! with zero-sync captured `GradScaler` + FP16 GEMV/SDPA roofline operators):
//!
//! End-to-end FP16 training workloads (with `GradScaler` inside 1 CUDA Graph):
//! 1. `f16_mlp`: `Matmul -> Bias -> Silu -> Matmul -> Bias -> Cast(F32) -> MSE`
//! 2. `f16_swiglu`: `RMSNorm + SwiGLU + Residual -> Cast(F32) -> MSE` (`B=8, T=512, D=512, H=1536`)
//! 3. `f16_transformer`: Audio Transformer Block (`RMSNorm + QKV + FP16 FA2 SDPA + OutProj + Residual + SwiGLU`)
//! 4. `f16_conv1d` (`cudnn`): Conv1d Encoder Block (`Conv1d -> Bias -> Silu -> Conv1d -> Bias + Residual -> MSE`)
//!
//! Standalone FP16 roofline & PyTorch parity operator workloads:
//! 5. `f16_gemv_m1`: `M=1, K=2048, N=2048` (`WarpGemvNt`, reports HBM GB/s)
//! 6. `f16_gemv_m4`: `M=4, K=2048, N=2048` (`WarpGemvNt`, reports HBM GB/s)
//! 7. `f16_sdpa_d64_t1024_infer`: `B=4, H=8, T=1024, D=64` causal inference (`workspace_bytes == 0`)
//! 8. `f16_sdpa_d64_t1024_train`: `B=4, H=8, T=1024, D=64` causal forward + backward
//! 9. `f16_sdpa_d128_t1024_infer`: `B=4, H=8, T=1024, D=128` causal inference (`workspace_bytes == 0`)
//! 10. `f16_sdpa_d128_t1024_train`: `B=4, H=8, T=1024, D=128` causal forward + backward
//!
//! Run on CUDA GPU (`T4 sm_75` or `L4 sm_89`):
//!   `cargo run --release --features cuda,cudnn --example bench_a6_gpu -- --warmup 20 --iters 200`
//!   `cargo run --release --features cuda,cudnn --example bench_a6_gpu -- --verify`
//!   `cargo run --release --features cuda,cudnn --example bench_a6_gpu -- --only f16_gemv_m1`
//!   `cargo run --release --features cuda,cudnn --example bench_a6_gpu -- --nsys-case f16_transformer`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_a6_gpu requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    inner::run()
}

#[cfg(feature = "cuda")]
mod inner {
    use fast_audio::{
        AdamWConfig, BinaryOp, DType, F16Tensor, GradScalerConfig, GradientMode, PrecisionPolicy,
        ReduceOp, Result, SdpaSpec, Shared, Tensor, TypedTensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{
            self, CublasLtDesc, CublasLtMatmulPlan, Cuda, DeviceTypedTensor, F16SdpaPlan, TypedTape,
        },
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

    fn f16_shared(
        cuda: &Cuda,
        dims: &[usize],
        seed: usize,
        scale: f32,
    ) -> Result<Shared<DeviceTypedTensor>> {
        let len: usize = dims.iter().product();
        let t = Tensor::from_vec(dims, det_vec(len, seed, scale))?;
        let f16 = F16Tensor::from_f32(&t)?;
        Shared::new(cuda.upload_typed(&TypedTensor::F16(f16))?)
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
        kind: &'static str,
        route: String,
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
        bytes_per_step: usize,
        final_scale: f32,
        overflow_count: u64,
        step_count: u64,
        losses: Vec<f32>,
    }

    fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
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

    fn default_scaler(cuda: &Cuda) -> Result<cuda::GradScaler> {
        cuda::GradScaler::from_config(cuda, GradScalerConfig::default())
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_captured_scaled(
        cuda: &Cuda,
        tape: &mut TypedTape,
        opt: &mut cuda::AdamW,
        scaler: &mut cuda::GradScaler,
        loss_val: fast_audio::autograd::Value,
        weights_bytes: usize,
        tokens_per_step: usize,
        approx_flops_per_step: f64,
        prep_ms: f64,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
        nsys_replays: usize,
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
                tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
            }
            cuda.synchronize()?;
            let sc = scaler.state()?;
            let step_count = opt.sync_step_count()?;
            let res = tape.resources();
            return Ok(BenchStats {
                kind: "train",
                route: "TypedTape+GradScaler".to_string(),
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
                bytes_per_step: 0,
                final_scale: sc.scale,
                overflow_count: sc.overflow_count,
                step_count,
                losses,
            });
        }

        // Step 0 = cold warmup (NVRTC compile + AdamW prep + scaler init), Step 1 = CUDA Graph capture.
        let t_first = Instant::now();
        tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
        cuda.synchronize()?;
        let first_call_us = t_first.elapsed().as_secs_f64() * 1e6;

        let t_cap = Instant::now();
        tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
        cuda.synchronize()?;
        let capture_call_us = t_cap.elapsed().as_secs_f64() * 1e6;

        if nsys_replays > 0 {
            for _ in 0..3 {
                tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
            }
            cuda.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..nsys_replays {
                tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
            }
            cuda.synchronize()?;
            let mean_us = t0.elapsed().as_secs_f64() * 1e6 / (nsys_replays as f64);
            let sc = scaler.state()?;
            let step_count = opt.sync_step_count()?;
            let res = tape.resources();
            return Ok(BenchStats {
                kind: "train",
                route: "TypedTape+GradScaler".to_string(),
                prep_ms,
                first_call_us,
                capture_call_us,
                uncaptured_median_us: 0.0,
                median_us: mean_us,
                p95_us: mean_us,
                p99_us: mean_us,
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
                bytes_per_step: 0,
                final_scale: sc.scale,
                overflow_count: sc.overflow_count,
                step_count,
                losses,
            });
        }

        let rem_warmup = warmup.saturating_sub(2).max(2);
        for _ in 0..rem_warmup {
            tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
        }
        cuda.synchronize()?;

        let mut times_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            tape.step_scalar_adamw_scaled_captured(opt, scaler)?;
            cuda.synchronize()?;
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(|a, b| a.total_cmp(b));

        // Uncaptured scaled baseline on the same session.
        let uncap_warmup = warmup.clamp(2, 5);
        let uncap_iters = iters.clamp(5, 20);
        for _ in 0..uncap_warmup {
            tape.step_scalar_adamw_scaled(opt, scaler)?;
        }
        cuda.synchronize()?;
        let mut uncap_times = Vec::with_capacity(uncap_iters);
        for _ in 0..uncap_iters {
            let t0 = Instant::now();
            tape.step_scalar_adamw_scaled(opt, scaler)?;
            cuda.synchronize()?;
            uncap_times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        uncap_times.sort_by(|a, b| a.total_cmp(b));

        let sc = scaler.state()?;
        let step_count = opt.sync_step_count()?;
        let res = tape.resources();
        Ok(BenchStats {
            kind: "train",
            route: "TypedTape+GradScaler".to_string(),
            prep_ms,
            first_call_us,
            capture_call_us,
            uncaptured_median_us: percentile_sorted(&uncap_times, 0.50),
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
            bytes_per_step: 0,
            final_scale: sc.scale,
            overflow_count: sc.overflow_count,
            step_count,
            losses,
        })
    }

    fn run_mlp(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let (bs, d_in, d_hid, d_out) = (64, 512, 1024, 512);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs, d_in], DType::F16, false)?;
        let tgt = b.leaf_typed([bs, d_out], DType::F16, false)?;
        let w1 = b.leaf_typed([d_in, d_hid], DType::F16, true)?;
        let b1 = b.leaf_typed([d_hid], DType::F16, true)?;
        let w2 = b.leaf_typed([d_hid, d_out], DType::F16, true)?;
        let b2 = b.leaf_typed([d_out], DType::F16, true)?;

        let h1 = b.matmul(x, w1)?;
        let h1b = b.binary(BinaryOp::Add, h1, b1)?;
        let a1 = b.unary(UnaryOp::Silu, h1b)?;
        let h2 = b.matmul(a1, w2)?;
        let out = b.binary(BinaryOp::Add, h2, b2)?;
        let loss = mse_loss(&mut b, out, tgt, &[0, 1])?;
        let prog = b.finish(&[loss])?;

        let bx = f16_shared(cuda, &[bs, d_in], 1, 0.25)?;
        let btgt = f16_shared(cuda, &[bs, d_out], 2, 0.25)?;
        let bw1 = f16_shared(cuda, &[d_in, d_hid], 3, 0.04)?;
        let bb1 = f16_shared(cuda, &[d_hid], 4, 0.01)?;
        let bw2 = f16_shared(cuda, &[d_hid, d_out], 5, 0.04)?;
        let bb2 = f16_shared(cuda, &[d_out], 6, 0.01)?;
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
        let mut scaler = default_scaler(cuda)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let flops = 6.0 * (bs as f64) * ((d_in * d_hid + d_hid * d_out) as f64);
        measure_captured_scaled(
            cuda,
            &mut tape,
            &mut opt,
            &mut scaler,
            loss,
            weights_bytes,
            bs,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
            nsys_replays,
        )
    }

    fn run_swiglu(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let (bs_t, d, h) = (8 * 512, 512, 1536);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs_t, d], DType::F16, false)?;
        let tgt = b.leaf_typed([bs_t, d], DType::F16, false)?;
        let wg = b.leaf_typed([d, h], DType::F16, true)?;
        let wu = b.leaf_typed([d, h], DType::F16, true)?;
        let wd = b.leaf_typed([h, d], DType::F16, true)?;

        let n = b.rms_norm(x, 1, 1e-5)?;
        let g = b.matmul(n, wg)?;
        let u = b.matmul(n, wu)?;
        let sg = b.unary(UnaryOp::Silu, g)?;
        let m = b.binary(BinaryOp::Mul, sg, u)?;
        let d_out = b.matmul(m, wd)?;
        let res = b.binary(BinaryOp::Add, d_out, x)?;
        let loss = mse_loss(&mut b, res, tgt, &[0, 1])?;
        let prog = b.finish(&[loss])?;

        let bx = f16_shared(cuda, &[bs_t, d], 11, 0.2)?;
        let btgt = f16_shared(cuda, &[bs_t, d], 12, 0.2)?;
        let bwg = f16_shared(cuda, &[d, h], 13, 0.03)?;
        let bwu = f16_shared(cuda, &[d, h], 14, 0.03)?;
        let bwd = f16_shared(cuda, &[h, d], 15, 0.03)?;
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
        let mut scaler = default_scaler(cuda)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let flops = 6.0 * (bs_t as f64) * ((3 * d * h) as f64);
        measure_captured_scaled(
            cuda,
            &mut tape,
            &mut opt,
            &mut scaler,
            loss,
            weights_bytes,
            bs_t,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
            nsys_replays,
        )
    }

    fn run_transformer(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let (bs, heads, t, d_head) = (4, 8, 512, 64);
        let d = heads * d_head;
        let bt = bs * t;
        let h_ff = 1536;

        let mut b = Builder::new()?;
        let x = b.leaf_typed([bt, d], DType::F16, false)?;
        let tgt = b.leaf_typed([bt, d], DType::F16, false)?;
        let wq = b.leaf_typed([d, d], DType::F16, true)?;
        let wk = b.leaf_typed([d, d], DType::F16, true)?;
        let wv = b.leaf_typed([d, d], DType::F16, true)?;
        let wo = b.leaf_typed([d, d], DType::F16, true)?;
        let wg = b.leaf_typed([d, h_ff], DType::F16, true)?;
        let wu = b.leaf_typed([d, h_ff], DType::F16, true)?;
        let wd = b.leaf_typed([h_ff, d], DType::F16, true)?;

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
        let ap_c = b.cast(ap, DType::F16)?;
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

        let bx = f16_shared(cuda, &[bt, d], 21, 0.2)?;
        let btgt = f16_shared(cuda, &[bt, d], 22, 0.2)?;
        let bwq = f16_shared(cuda, &[d, d], 23, 0.03)?;
        let bwk = f16_shared(cuda, &[d, d], 24, 0.03)?;
        let bwv = f16_shared(cuda, &[d, d], 25, 0.03)?;
        let bwo = f16_shared(cuda, &[d, d], 26, 0.03)?;
        let bwg = f16_shared(cuda, &[d, h_ff], 27, 0.03)?;
        let bwu = f16_shared(cuda, &[d, h_ff], 28, 0.03)?;
        let bwd = f16_shared(cuda, &[h_ff, d], 29, 0.03)?;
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
        let mut scaler = default_scaler(cuda)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let dense_flops = 6.0 * (bt as f64) * ((4 * d * d + 3 * d * h_ff) as f64);
        let sdpa_flops =
            7.0 * (bs as f64) * (heads as f64) * (t as f64) * (t as f64) * (d_head as f64);
        measure_captured_scaled(
            cuda,
            &mut tape,
            &mut opt,
            &mut scaler,
            loss,
            weights_bytes,
            bt,
            dense_flops + sdpa_flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
            nsys_replays,
        )
    }

    #[cfg(feature = "cudnn")]
    fn run_conv1d(
        cuda: &Cuda,
        warmup: usize,
        iters: usize,
        verify_steps: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let (bs, c, len) = (8, 256, 1024);
        let mut b = Builder::new()?;
        let x = b.leaf_typed([bs, c, len], DType::F16, false)?;
        let tgt = b.leaf_typed([bs, c, len], DType::F16, false)?;
        let w1 = b.leaf_typed([c, c, 3], DType::F16, true)?;
        let b1 = b.leaf_typed([1, c, 1], DType::F16, true)?;
        let w2 = b.leaf_typed([c, c, 3], DType::F16, true)?;
        let b2 = b.leaf_typed([1, c, 1], DType::F16, true)?;

        let c1 = b.conv1d(x, w1, 1, 1, 1, 1)?;
        let h1 = b.binary(BinaryOp::Add, c1, b1)?;
        let a1 = b.unary(UnaryOp::Silu, h1)?;
        let c2 = b.conv1d(a1, w2, 1, 1, 1, 1)?;
        let h2 = b.binary(BinaryOp::Add, c2, b2)?;
        let out = b.binary(BinaryOp::Add, h2, x)?;
        let loss = mse_loss(&mut b, out, tgt, &[0, 1, 2])?;
        let prog = b.finish(&[loss])?;

        let bx = f16_shared(cuda, &[bs, c, len], 31, 0.2)?;
        let btgt = f16_shared(cuda, &[bs, c, len], 32, 0.2)?;
        let bw1 = f16_shared(cuda, &[c, c, 3], 33, 0.02)?;
        let bb1 = f16_shared(cuda, &[1, c, 1], 34, 0.01)?;
        let bw2 = f16_shared(cuda, &[c, c, 3], 35, 0.02)?;
        let bb2 = f16_shared(cuda, &[1, c, 1], 36, 0.01)?;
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
        let mut scaler = default_scaler(cuda)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        let flops = 2.0 * 6.0 * (bs as f64) * (len as f64) * ((c * c * 3) as f64);
        measure_captured_scaled(
            cuda,
            &mut tape,
            &mut opt,
            &mut scaler,
            loss,
            weights_bytes,
            bs * len,
            flops,
            prep_ms,
            warmup,
            iters,
            verify_steps,
            nsys_replays,
        )
    }

    fn run_gemv(
        cuda: &Cuda,
        m: usize,
        k: usize,
        n: usize,
        warmup: usize,
        iters: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let a_h = F16Tensor::from_f32(&Tensor::from_vec([m, k], det_vec(m * k, 41, 0.25))?)?;
        let b_h = F16Tensor::from_f32(&Tensor::from_vec([n, k], det_vec(n * k, 42, 0.04))?)?;
        let d_a = cuda.upload_typed(&TypedTensor::F16(a_h))?;
        let d_b = cuda.upload_typed(&TypedTensor::F16(b_h))?;
        let mut d_c = cuda.zeros_typed(DType::F16, [m, n])?;

        let t_prep = Instant::now();
        let desc = CublasLtDesc::dense_2d(DType::F16, m, n, k, false, true);
        let plan = CublasLtMatmulPlan::new(cuda, desc)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        let route = format!("{:?}", plan.route());
        let weights_bytes = n * k * 2;
        let activation_bytes = (m * k + m * n) * 2;
        let bytes_per_step = weights_bytes + activation_bytes;
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

        let t_first = Instant::now();
        plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)?;
        cuda.synchronize()?;
        let first_call_us = t_first.elapsed().as_secs_f64() * 1e6;

        if nsys_replays > 0 {
            for _ in 0..5 {
                plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)?;
            }
            cuda.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..nsys_replays {
                plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)?;
            }
            cuda.synchronize()?;
            let mean_us = t0.elapsed().as_secs_f64() * 1e6 / (nsys_replays as f64);
            return Ok(BenchStats {
                kind: "op",
                route,
                prep_ms,
                first_call_us,
                capture_call_us: 0.0,
                uncaptured_median_us: mean_us,
                median_us: mean_us,
                p95_us: mean_us,
                p99_us: mean_us,
                fused: false,
                captured: false,
                weights_bytes,
                optimizer_state_bytes: 0,
                activation_bytes,
                gradient_bytes: 0,
                operator_workspace_bytes: plan.workspace_bytes(),
                operator_host_metadata_bytes: plan.host_metadata_bytes(),
                tokens_per_step: m,
                approx_flops_per_step: flops,
                bytes_per_step,
                final_scale: 0.0,
                overflow_count: 0,
                step_count: 0,
                losses: Vec::new(),
            });
        }

        // Batch 16 calls per synchronized timing sample so HBM-bound ~25-40 us GEMV isn't skewed by sync round-trip.
        const OP_BATCH: usize = 16;
        for _ in 0..warmup.max(4) {
            for _ in 0..OP_BATCH {
                plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)?;
            }
        }
        cuda.synchronize()?;

        let mut times_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            for _ in 0..OP_BATCH {
                plan.run_typed(&d_a, &d_b, None, &mut d_c, 1.0, 0.0)?;
            }
            cuda.synchronize()?;
            times_us.push(t0.elapsed().as_secs_f64() * 1e6 / (OP_BATCH as f64));
        }
        times_us.sort_by(|a, b| a.total_cmp(b));
        let median_us = percentile_sorted(&times_us, 0.50);
        Ok(BenchStats {
            kind: "op",
            route,
            prep_ms,
            first_call_us,
            capture_call_us: 0.0,
            uncaptured_median_us: median_us,
            median_us,
            p95_us: percentile_sorted(&times_us, 0.95),
            p99_us: percentile_sorted(&times_us, 0.99),
            fused: false,
            captured: false,
            weights_bytes,
            optimizer_state_bytes: 0,
            activation_bytes,
            gradient_bytes: 0,
            operator_workspace_bytes: plan.workspace_bytes(),
            operator_host_metadata_bytes: plan.host_metadata_bytes(),
            tokens_per_step: m,
            approx_flops_per_step: flops,
            bytes_per_step,
            final_scale: 0.0,
            overflow_count: 0,
            step_count: 0,
            losses: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sdpa_op(
        cuda: &Cuda,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        train: bool,
        warmup: usize,
        iters: usize,
        nsys_replays: usize,
    ) -> Result<BenchStats> {
        let spec = SdpaSpec::new(b, h, h, t, t, d, None, true)?;
        let len = b * h * t * d;
        let q = cuda.upload_f16(&F16Tensor::from_f32(&Tensor::from_vec(
            [b, h, t, d],
            det_vec(len, 51, 0.35),
        )?)?)?;
        let k = cuda.upload_f16(&F16Tensor::from_f32(&Tensor::from_vec(
            [b, h, t, d],
            det_vec(len, 52, 0.35),
        )?)?)?;
        let v = cuda.upload_f16(&F16Tensor::from_f32(&Tensor::from_vec(
            [b, h, t, d],
            det_vec(len, 53, 0.35),
        )?)?)?;
        let mut o = cuda.zeros_f16([b, h, t, d])?;
        let dout = cuda.upload_f16(&F16Tensor::from_f32(&Tensor::from_vec(
            [b, h, t, d],
            det_vec(len, 54, 0.35),
        )?)?)?;
        let mut dq = cuda.zeros_f16([b, h, t, d])?;
        let mut dk = cuda.zeros_f16([b, h, t, d])?;
        let mut dv = cuda.zeros_f16([b, h, t, d])?;

        let t_prep = Instant::now();
        let mut plan = if train {
            F16SdpaPlan::new(cuda, spec)?
        } else {
            F16SdpaPlan::new_inference(cuda, spec)?
        };
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        let activation_bytes = len * 2 * 4;
        let gradient_bytes = if train { len * 2 * 4 } else { 0 };
        let flops = if train {
            7.0 * (b as f64) * (h as f64) * (t as f64) * (t as f64) * (d as f64)
        } else {
            2.0 * (b as f64) * (h as f64) * (t as f64) * (t as f64) * (d as f64)
        };
        let route = if train {
            "F16SdpaPlan(fwd+bwd)".to_string()
        } else {
            "F16SdpaPlan(infer)".to_string()
        };

        let mut step_once = || -> Result<()> {
            if train {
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
                )
            } else {
                plan.forward_infer(&q, &k, &v, &mut o)
            }
        };

        let t_first = Instant::now();
        step_once()?;
        cuda.synchronize()?;
        let first_call_us = t_first.elapsed().as_secs_f64() * 1e6;

        if nsys_replays > 0 {
            for _ in 0..3 {
                step_once()?;
            }
            cuda.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..nsys_replays {
                step_once()?;
            }
            cuda.synchronize()?;
            let mean_us = t0.elapsed().as_secs_f64() * 1e6 / (nsys_replays as f64);
            return Ok(BenchStats {
                kind: "op",
                route,
                prep_ms,
                first_call_us,
                capture_call_us: 0.0,
                uncaptured_median_us: mean_us,
                median_us: mean_us,
                p95_us: mean_us,
                p99_us: mean_us,
                fused: false,
                captured: false,
                weights_bytes: 0,
                optimizer_state_bytes: 0,
                activation_bytes,
                gradient_bytes,
                operator_workspace_bytes: plan.workspace_bytes(),
                operator_host_metadata_bytes: size_of::<F16SdpaPlan>(),
                tokens_per_step: b * t,
                approx_flops_per_step: flops,
                bytes_per_step: 0,
                final_scale: 0.0,
                overflow_count: 0,
                step_count: 0,
                losses: Vec::new(),
            });
        }

        for _ in 0..warmup.max(4) {
            step_once()?;
        }
        cuda.synchronize()?;

        let mut times_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            step_once()?;
            cuda.synchronize()?;
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(|a, b| a.total_cmp(b));
        let median_us = percentile_sorted(&times_us, 0.50);
        Ok(BenchStats {
            kind: "op",
            route,
            prep_ms,
            first_call_us,
            capture_call_us: 0.0,
            uncaptured_median_us: median_us,
            median_us,
            p95_us: percentile_sorted(&times_us, 0.95),
            p99_us: percentile_sorted(&times_us, 0.99),
            fused: false,
            captured: false,
            weights_bytes: 0,
            optimizer_state_bytes: 0,
            activation_bytes,
            gradient_bytes,
            operator_workspace_bytes: plan.workspace_bytes(),
            operator_host_metadata_bytes: size_of::<F16SdpaPlan>(),
            tokens_per_step: b * t,
            approx_flops_per_step: flops,
            bytes_per_step: 0,
            final_scale: 0.0,
            overflow_count: 0,
            step_count: 0,
            losses: Vec::new(),
        })
    }

    pub fn run() -> Result<()> {
        let mut warmup: usize = 20;
        let mut iters: usize = 200;
        let mut verify = false;
        let mut only_filter: Option<String> = None;
        let mut nsys_case: Option<String> = None;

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
                "--only" | "--case" => {
                    only_filter = args.next();
                }
                "--nsys-case" => {
                    nsys_case = args.next();
                }
                _ => {}
            }
        }

        let cuda = Cuda::with_precision(0, PrecisionPolicy::Fp16Mixed)?;
        let verify_steps = if verify && nsys_case.is_none() { 50 } else { 0 };
        let nsys_replays = if nsys_case.is_some() { 10 } else { 0 };
        let active_filter = nsys_case.as_deref().or(only_filter.as_deref());

        let want = |name: &str, kind: &str| -> bool {
            if let Some(f) = active_filter {
                if f == "train" {
                    return kind == "train";
                }
                if f == "ops" {
                    return kind == "op";
                }
                return f.split(',').any(|part| part.trim() == name);
            }
            if verify { kind == "train" } else { true }
        };

        let mut cases: Vec<(&str, BenchStats)> = Vec::new();
        if want("f16_mlp", "train") {
            cases.push((
                "f16_mlp",
                run_mlp(&cuda, warmup, iters, verify_steps, nsys_replays)?,
            ));
        }
        if want("f16_swiglu", "train") {
            cases.push((
                "f16_swiglu",
                run_swiglu(&cuda, warmup, iters, verify_steps, nsys_replays)?,
            ));
        }
        if want("f16_transformer", "train") {
            cases.push((
                "f16_transformer",
                run_transformer(&cuda, warmup, iters, verify_steps, nsys_replays)?,
            ));
        }
        #[cfg(feature = "cudnn")]
        if want("f16_conv1d", "train") {
            cases.push((
                "f16_conv1d",
                run_conv1d(&cuda, warmup, iters, verify_steps, nsys_replays)?,
            ));
        }
        if want("f16_gemv_m1", "op") {
            cases.push((
                "f16_gemv_m1",
                run_gemv(&cuda, 1, 2048, 2048, warmup, iters, nsys_replays)?,
            ));
        }
        if want("f16_gemv_m4", "op") {
            cases.push((
                "f16_gemv_m4",
                run_gemv(&cuda, 4, 2048, 2048, warmup, iters, nsys_replays)?,
            ));
        }
        if want("f16_sdpa_d64_t1024_infer", "op") {
            cases.push((
                "f16_sdpa_d64_t1024_infer",
                run_sdpa_op(&cuda, 4, 8, 1024, 64, false, warmup, iters, nsys_replays)?,
            ));
        }
        if want("f16_sdpa_d64_t1024_train", "op") {
            cases.push((
                "f16_sdpa_d64_t1024_train",
                run_sdpa_op(&cuda, 4, 8, 1024, 64, true, warmup, iters, nsys_replays)?,
            ));
        }
        if want("f16_sdpa_d128_t1024_infer", "op") {
            cases.push((
                "f16_sdpa_d128_t1024_infer",
                run_sdpa_op(&cuda, 4, 8, 1024, 128, false, warmup, iters, nsys_replays)?,
            ));
        }
        if want("f16_sdpa_d128_t1024_train", "op") {
            cases.push((
                "f16_sdpa_d128_t1024_train",
                run_sdpa_op(&cuda, 4, 8, 1024, 128, true, warmup, iters, nsys_replays)?,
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
            let gb_per_s = if st.median_us > 0.0 && st.bytes_per_step > 0 {
                (st.bytes_per_step as f64) / (st.median_us * 1e3)
            } else {
                0.0
            };
            let tokens_per_sec = if st.median_us > 0.0 {
                (st.tokens_per_step as f64) / (st.median_us * 1e-6)
            } else {
                0.0
            };
            json_entries.push(format!(
                "{{\"name\":\"{name}\",\"kind\":\"{}\",\"route\":\"{}\",\"prep_ms\":{:.3},\"first_call_us\":{:.3},\"capture_call_us\":{:.3},\"uncaptured_median_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"tflops\":{tflops:.3},\"gb_per_s\":{gb_per_s:.2},\"tokens_per_sec\":{tokens_per_sec:.1},\"fused\":{},\"captured\":{},\"weights_bytes\":{},\"optimizer_state_bytes\":{},\"activation_bytes\":{},\"gradient_bytes\":{},\"operator_workspace_bytes\":{},\"operator_host_metadata_bytes\":{},\"final_scale\":{:.3},\"overflow_count\":{},\"step_count\":{},\"nsys_replays\":{},\"losses\":[{}]}}",
                st.kind,
                st.route,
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
                st.final_scale,
                st.overflow_count,
                st.step_count,
                nsys_replays,
                loss_str.join(",")
            ));
        }
        println!("[{}]", json_entries.join(","));
        Ok(())
    }
}
