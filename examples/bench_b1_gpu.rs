//! Ticket B1 CUDA benchmark, parity exporter, and nsys profiler target for Complex64 ops
//! and TypedTape complex training with non-differentiable auxiliary leaves.
//!
//! Run on CUDA GPU (e.g. L4 sm_89 or T4 sm_75):
//!   `cargo run --release --features cuda --example bench_b1_gpu -- --warmup 15 --iters 60`
//!   `cargo run --release --features cuda --example bench_b1_gpu -- --verify`
//!   `cargo run --release --features cuda --example bench_b1_gpu -- --nsys-case complex_tape_spec_step`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_b1_gpu requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    inner::run()
}

#[cfg(feature = "cuda")]
mod inner {
    use fast_audio::{
        BoolTensor, Complex64, Complex64Tensor, ComplexBinaryOp, DType, GradientMode, IndexTensor,
        Layout, ReduceOp, Result, Shared, Tensor, TypedTensor, U32Tensor,
        autograd::{Binding, Builder},
        cuda::{
            ComplexAbsBackward, ComplexAbsPlan, ComplexBinaryBackward, ComplexBinaryPlan,
            ComplexConjBackward, ComplexConjPlan, Cuda, TypedTape,
        },
    };
    use std::{env, time::Instant};

    fn det_complex(len: usize, seed: usize, scale: f32) -> Vec<Complex64> {
        (0..len)
            .map(|i| {
                let a = ((i.wrapping_mul(173) + seed.wrapping_mul(31) + 7) % 127) as i32 - 63;
                let b = ((i.wrapping_mul(251) + seed.wrapping_mul(53) + 19) % 127) as i32 - 63;
                Complex64::new((a as f32) * (scale / 63.0), (b as f32) * (scale / 63.0))
            })
            .collect()
    }

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let a = ((i.wrapping_mul(197) + seed.wrapping_mul(41) + 11) % 127) as i32 - 63;
                (a as f32) * (scale / 63.0)
            })
            .collect()
    }

    fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    }

    struct GpuStats {
        prep_ms: f64,
        first_call_us: f64,
        capture_call_us: f64,
        median_us: f64,
        p95_us: f64,
        p99_us: f64,
        bytes_moved: usize,
        workspace_bytes: usize,
        activation_bytes: usize,
        gradient_bytes: usize,
        weights_bytes: usize,
        captured: bool,
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_op<F: FnMut() -> Result<()>>(
        cuda: &Cuda,
        prep_ms: f64,
        bytes_moved: usize,
        workspace_bytes: usize,
        weights_bytes: usize,
        warmup: usize,
        iters: usize,
        mut f: F,
    ) -> Result<GpuStats> {
        let first_call_us = cuda.measure(1, &mut f)?.device_us;
        for _ in 0..warmup {
            f()?;
        }
        cuda.synchronize()?;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            times.push(cuda.measure(1, &mut f)?.device_us);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        Ok(GpuStats {
            prep_ms,
            first_call_us,
            capture_call_us: 0.0,
            median_us: percentile_sorted(&times, 0.50),
            p95_us: percentile_sorted(&times, 0.95),
            p99_us: percentile_sorted(&times, 0.99),
            bytes_moved,
            workspace_bytes,
            activation_bytes: 0,
            gradient_bytes: 0,
            weights_bytes,
            captured: false,
        })
    }

    fn format_row(name: &str, kind: &str, st: &GpuStats) -> String {
        let gbps = if st.bytes_moved > 0 && st.median_us > 0.0 {
            (st.bytes_moved as f64 / 1e9) / (st.median_us / 1e6)
        } else {
            0.0
        };
        format!(
            "{{\"name\":\"{name}\",\"kind\":\"{kind}\",\"prep_ms\":{:.4},\"first_call_us\":{:.3},\"capture_call_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"bytes_moved\":{},\"gbps\":{:.3},\"workspace_bytes\":{},\"activation_bytes\":{},\"gradient_bytes\":{},\"weights_bytes\":{},\"captured\":{}}}",
            st.prep_ms,
            st.first_call_us,
            st.capture_call_us,
            st.median_us,
            st.p95_us,
            st.p99_us,
            st.bytes_moved,
            gbps,
            st.workspace_bytes,
            st.activation_bytes,
            st.gradient_bytes,
            st.weights_bytes,
            st.captured
        )
    }

    struct SpecProgram {
        prog: fast_audio::autograd::Program,
        x: fast_audio::autograd::Value,
        w: fast_audio::autograd::Value,
        bias: fast_audio::autograd::Value,
        aux_idx: fast_audio::autograd::Value,
        aux_mask: fast_audio::autograd::Value,
        aux_u32: fast_audio::autograd::Value,
        loss: fast_audio::autograd::Value,
    }

    fn build_spec_tape_program(
        b_dim: usize,
        f_dim: usize,
        t_dim: usize,
        eps: f32,
    ) -> Result<SpecProgram> {
        let mut builder = Builder::new()?;
        let x = builder.complex_leaf([b_dim, f_dim, t_dim], false)?;
        let w = builder.complex_leaf([b_dim, f_dim, t_dim], true)?;
        let bias = builder.complex_leaf([1, f_dim, 1], true)?;
        let aux_idx = builder.index_input([b_dim])?;
        let aux_mask = builder.mask_input([b_dim, f_dim])?;
        let aux_u32 = builder.u32_input([b_dim])?;
        let xc = builder.complex_conj(x)?;
        let prod = builder.complex_binary(ComplexBinaryOp::Mul, xc, w)?;
        let shifted = builder.complex_binary(ComplexBinaryOp::Sub, prod, bias)?;
        let mag = builder.complex_abs(shifted, eps)?;
        let loss = builder.reduce(ReduceOp::Mean, mag, &[0, 1, 2], false)?;
        let prog = builder.finish(&[loss])?;
        Ok(SpecProgram {
            prog,
            x,
            w,
            bias,
            aux_idx,
            aux_mask,
            aux_u32,
            loss,
        })
    }

    fn run_verify(cuda: &Cuda, gpu_name: &str) -> Result<()> {
        let (b_dim, f_dim, t_dim) = (2usize, 17usize, 32usize);
        let eps = 1e-6f32;
        let lr = 0.05f32;
        let SpecProgram {
            prog,
            x,
            w,
            bias,
            aux_idx,
            aux_mask,
            aux_u32,
            loss,
        } = build_spec_tape_program(b_dim, f_dim, t_dim, eps)?;
        let n = b_dim * f_dim * t_dim;
        let x_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
            Complex64Tensor::from_vec([b_dim, f_dim, t_dim], det_complex(n, 1, 0.5))?,
        ))?)?;
        let w_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
            Complex64Tensor::from_vec([b_dim, f_dim, t_dim], det_complex(n, 2, 0.5))?,
        ))?)?;
        let b_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
            Complex64Tensor::from_vec([1, f_dim, 1], det_complex(f_dim, 3, 0.25))?,
        ))?)?;
        let idx_t = Shared::new(cuda.upload_typed(&TypedTensor::from(IndexTensor::from_vec(
            [b_dim],
            vec![0; b_dim],
        )?))?)?;
        let mask_t = Shared::new(cuda.upload_typed(&TypedTensor::from(BoolTensor::from_vec(
            [b_dim, f_dim],
            vec![true; b_dim * f_dim],
        )?))?)?;
        let u32_t = Shared::new(cuda.upload_typed(&TypedTensor::from(U32Tensor::from_vec(
            [b_dim],
            vec![7; b_dim],
        )?))?)?;
        let mut tape = TypedTape::new(
            cuda,
            &prog,
            &[
                Binding::new(x, x_t),
                Binding::new(w, w_t),
                Binding::new(bias, b_t),
                Binding::new(aux_idx, idx_t),
                Binding::new(aux_mask, mask_t),
                Binding::new(aux_u32, u32_t),
            ],
        )?;

        let mut losses = Vec::with_capacity(10);
        let mut step0_dw_head = Vec::new();
        let mut step0_db_head = Vec::new();
        for step in 0..10 {
            tape.forward()?;
            cuda.synchronize()?;
            let loss_val = cuda
                .download_typed(tape.output(loss)?.storage())?
                .as_f32()?
                .data()[0];
            losses.push(loss_val);
            tape.backward_scalar(GradientMode::Overwrite)?;
            cuda.synchronize()?;
            if step == 0 {
                let gw = cuda.download_typed(tape.gradient(w)?.unwrap())?;
                for z in &gw.as_complex64()?.data()[..8] {
                    step0_dw_head.push(z.re);
                    step0_dw_head.push(z.im);
                }
                let gb = cuda.download_typed(tape.gradient(bias)?.unwrap())?;
                for z in &gb.as_complex64()?.data()[..8] {
                    step0_db_head.push(z.re);
                    step0_db_head.push(z.im);
                }
            }
            tape.sgd(&[w, bias], lr)?;
            cuda.synchronize()?;
        }

        let fmt_vec = |vals: &[f32]| -> String {
            vals.iter()
                .map(|v| format!("{v:.9e}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        println!(
            "{{\"device\":\"cuda\",\"gpu\":\"{gpu_name}\",\"shape\":[{b_dim},{f_dim},{t_dim}],\"eps\":{eps:.9e},\"lr\":{lr:.9e},\"losses\":[{}],\"step0_dw_head\":[{}],\"step0_db_head\":[{}]}}",
            fmt_vec(&losses),
            fmt_vec(&step0_dw_head),
            fmt_vec(&step0_db_head)
        );
        Ok(())
    }

    pub fn run() -> Result<()> {
        let mut warmup: usize = 15;
        let mut iters: usize = 60;
        let mut verify = false;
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
                "--verify" => verify = true,
                "--nsys-case" => {
                    nsys_case = args.next();
                }
                _ => {}
            }
        }

        let cuda = Cuda::new(0)?;
        let gpu_name = cuda.device_name()?;
        if verify {
            return run_verify(&cuda, &gpu_name);
        }

        if let Some(case) = nsys_case.as_deref() {
            if case != "complex_tape_spec_step" {
                return Err(fast_audio::Error::Invalid(format!(
                    "unsupported --nsys-case: {case}"
                )));
            }
            let (tb, tf, tt) = (16usize, 257usize, 256usize);
            let tn = tb * tf * tt;
            let SpecProgram {
                prog,
                x,
                w,
                bias,
                aux_idx,
                aux_mask,
                aux_u32,
                ..
            } = build_spec_tape_program(tb, tf, tt, 1e-6)?;
            let x_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([tb, tf, tt], det_complex(tn, 21, 0.5))?,
            ))?)?;
            let w_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([tb, tf, tt], det_complex(tn, 22, 0.5))?,
            ))?)?;
            let b_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([1, tf, 1], det_complex(tf, 23, 0.25))?,
            ))?)?;
            let idx_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                IndexTensor::from_vec([tb], vec![0; tb])?,
            ))?)?;
            let mask_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                BoolTensor::from_vec([tb, tf], vec![true; tb * tf])?,
            ))?)?;
            let u32_t = Shared::new(
                cuda.upload_typed(&TypedTensor::from(U32Tensor::from_vec([tb], vec![7; tb])?))?,
            )?;
            let mut tape = TypedTape::new(
                &cuda,
                &prog,
                &[
                    Binding::new(x, x_t),
                    Binding::new(w, w_t),
                    Binding::new(bias, b_t),
                    Binding::new(aux_idx, idx_t),
                    Binding::new(aux_mask, mask_t),
                    Binding::new(aux_u32, u32_t),
                ],
            )?;
            // Call 1 uncaptured, call 2 captures CUDA Graph, then 14 graph replays.
            tape.step_scalar_captured(&[w, bias], 1e-4)?;
            tape.step_scalar_captured(&[w, bias], 1e-4)?;
            for _ in 0..14 {
                tape.step_scalar_captured(&[w, bias], 1e-4)?;
            }
            tape.synchronize()?;
            println!(
                "{{\"nsys_case\":\"{case}\",\"captured\":{},\"replays\":14}}",
                tape.has_captured_graph()
            );
            return Ok(());
        }

        let mut rows = Vec::new();

        // Large DRAM-bound dense footprint: 8M Complex64 = 64 MB/tensor (>> L4 48 MB L2 cache).
        let n_dense = 8 * 1024 * 1024;
        let dense_layout = Layout::contiguous([n_dense])?;
        let d_a = cuda.upload_complex64(&Complex64Tensor::from_vec(
            [n_dense],
            det_complex(n_dense, 1, 0.5),
        )?)?;
        let d_b = cuda.upload_complex64(&Complex64Tensor::from_vec(
            [n_dense],
            det_complex(n_dense, 2, 0.5),
        )?)?;
        let d_dy_c = cuda.upload_complex64(&Complex64Tensor::from_vec(
            [n_dense],
            det_complex(n_dense, 3, 0.5),
        )?)?;
        let d_dy_r = cuda.upload(&Tensor::from_vec([n_dense], det_f32(n_dense, 4, 0.5))?)?;
        let mut d_out_c = cuda.zeros_complex64([n_dense])?;
        let mut d_out_r = cuda.zeros([n_dense])?;

        // 1. ComplexConjPlan fwd + bwd (128 MB)
        {
            let t0 = Instant::now();
            let plan = ComplexConjPlan::new(&cuda, &dense_layout, &dense_layout)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 16,
                plan.workspace_bytes(),
                n_dense * 16,
                warmup,
                iters,
                || plan.run(&d_a, &mut d_out_c),
            )?;
            rows.push(format_row("complex_conj_fwd_8m", "op", &st));
        }
        {
            let t0 = Instant::now();
            let plan = ComplexConjBackward::new(&cuda, &dense_layout, &dense_layout)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 16,
                plan.workspace_bytes(),
                n_dense * 16,
                warmup,
                iters,
                || plan.run(&d_dy_c, &mut d_out_c, GradientMode::Overwrite),
            )?;
            rows.push(format_row("complex_conj_bwd_8m", "op", &st));
        }

        // 2. ComplexBinaryPlan Add + Mul fwd + Mul bwd (192 MB)
        {
            let t0 = Instant::now();
            let plan = ComplexBinaryPlan::new(
                &cuda,
                ComplexBinaryOp::Add,
                &dense_layout,
                &dense_layout,
                &dense_layout,
            )?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 24,
                plan.workspace_bytes(),
                n_dense * 24,
                warmup,
                iters,
                || plan.run(&d_a, &d_b, &mut d_out_c),
            )?;
            rows.push(format_row("complex_add_fwd_8m", "op", &st));
        }
        {
            let t0 = Instant::now();
            let plan = ComplexBinaryPlan::new(
                &cuda,
                ComplexBinaryOp::Mul,
                &dense_layout,
                &dense_layout,
                &dense_layout,
            )?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 24,
                plan.workspace_bytes(),
                n_dense * 24,
                warmup,
                iters,
                || plan.run(&d_a, &d_b, &mut d_out_c),
            )?;
            rows.push(format_row("complex_mul_fwd_8m", "op", &st));
        }
        {
            let t0 = Instant::now();
            let plan = ComplexBinaryBackward::new(
                &cuda,
                ComplexBinaryOp::Mul,
                0,
                &dense_layout,
                &dense_layout,
                &dense_layout,
                &dense_layout,
            )?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 24,
                plan.workspace_bytes(),
                n_dense * 24,
                warmup,
                iters,
                || {
                    plan.run_operand(
                        None,
                        Some(&d_b),
                        &d_dy_c,
                        &mut d_out_c,
                        GradientMode::Overwrite,
                    )
                },
            )?;
            rows.push(format_row("complex_mul_bwd_8m", "op", &st));
        }

        // 3. ComplexAbsPlan fwd (96 MB) + bwd (160 MB)
        {
            let t0 = Instant::now();
            let plan = ComplexAbsPlan::new(&cuda, &dense_layout, &dense_layout, 1e-6)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 12,
                plan.workspace_bytes(),
                n_dense * 12,
                warmup,
                iters,
                || plan.run(&d_a, &mut d_out_r),
            )?;
            rows.push(format_row("complex_abs_fwd_8m", "op", &st));
        }
        {
            let t0 = Instant::now();
            let plan =
                ComplexAbsBackward::new(&cuda, &dense_layout, &dense_layout, &dense_layout, 1e-6)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                n_dense * 20,
                plan.workspace_bytes(),
                n_dense * 20,
                warmup,
                iters,
                || plan.run(&d_a, &d_dy_r, &mut d_out_c, GradientMode::Overwrite),
            )?;
            rows.push(format_row("complex_abs_bwd_8m", "op", &st));
        }

        drop((d_a, d_b, d_dy_c, d_dy_r, d_out_c, d_out_r));

        // 4. Broadcast audio spectral filter: [32, 513, 512] * [1, 513, 1] (8.4M complex)
        {
            let (sb, sf, st_dim) = (32usize, 513usize, 512usize);
            let sn = sb * sf * st_dim;
            let d_x = cuda.upload_complex64(&Complex64Tensor::from_vec(
                [sb, sf, st_dim],
                det_complex(sn, 10, 0.5),
            )?)?;
            let d_f = cuda.upload_complex64(&Complex64Tensor::from_vec(
                [1, sf, 1],
                det_complex(sf, 11, 0.5),
            )?)?;
            let d_dy = cuda.upload_complex64(&Complex64Tensor::from_vec(
                [sb, sf, st_dim],
                det_complex(sn, 12, 0.5),
            )?)?;
            let mut d_out = cuda.zeros_complex64([sb, sf, st_dim])?;
            let mut d_df = cuda.zeros_complex64([1, sf, 1])?;
            let lx = Layout::contiguous([sb, sf, st_dim])?;
            let lf = Layout::contiguous([1, sf, 1])?;

            let t0 = Instant::now();
            let plan = ComplexBinaryPlan::new(&cuda, ComplexBinaryOp::Mul, &lx, &lf, &lx)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = measure_op(
                &cuda,
                prep_ms,
                sn * 16 + sf * 8,
                plan.workspace_bytes(),
                sn * 16 + sf * 8,
                warmup,
                iters,
                || plan.run(&d_x, &d_f, &mut d_out),
            )?;
            rows.push(format_row("complex_bcast_mul_fwd_spec", "op", &st));

            let t1 = Instant::now();
            let bplan =
                ComplexBinaryBackward::new(&cuda, ComplexBinaryOp::Mul, 1, &lx, &lf, &lx, &lf)?;
            let prep_b_ms = t1.elapsed().as_secs_f64() * 1e3;
            let st_b = measure_op(
                &cuda,
                prep_b_ms,
                sn * 16 + sf * 8,
                bplan.workspace_bytes(),
                sn * 16 + sf * 8,
                warmup,
                iters,
                || bplan.run_operand(Some(&d_x), None, &d_dy, &mut d_df, GradientMode::Overwrite),
            )?;
            rows.push(format_row("complex_bcast_mul_bwd_filter", "op", &st_b));
        }

        // 5. End-to-end single-CUDA-Graph TypedTape complex spectral training step ([16, 257, 256])
        {
            let (tb, tf, tt) = (16usize, 257usize, 256usize);
            let tn = tb * tf * tt;
            let t0 = Instant::now();
            let SpecProgram {
                prog,
                x,
                w,
                bias,
                aux_idx,
                aux_mask,
                aux_u32,
                ..
            } = build_spec_tape_program(tb, tf, tt, 1e-6)?;
            let x_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([tb, tf, tt], det_complex(tn, 21, 0.5))?,
            ))?)?;
            let w_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([tb, tf, tt], det_complex(tn, 22, 0.5))?,
            ))?)?;
            let b_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                Complex64Tensor::from_vec([1, tf, 1], det_complex(tf, 23, 0.25))?,
            ))?)?;
            let idx_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                IndexTensor::from_vec([tb], vec![0; tb])?,
            ))?)?;
            let mask_t = Shared::new(cuda.upload_typed(&TypedTensor::from(
                BoolTensor::from_vec([tb, tf], vec![true; tb * tf])?,
            ))?)?;
            let u32_t = Shared::new(
                cuda.upload_typed(&TypedTensor::from(U32Tensor::from_vec([tb], vec![7; tb])?))?,
            )?;
            let mut tape = TypedTape::new(
                &cuda,
                &prog,
                &[
                    Binding::new(x, x_t),
                    Binding::new(w, w_t),
                    Binding::new(bias, b_t),
                    Binding::new(aux_idx, idx_t),
                    Binding::new(aux_mask, mask_t),
                    Binding::new(aux_u32, u32_t),
                ],
            )?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let res = tape.resources();
            let first_call_us = cuda
                .measure(1, || tape.step_scalar_captured(&[w, bias], 1e-4))?
                .device_us;
            let t_cap = Instant::now();
            tape.step_scalar_captured(&[w, bias], 1e-4)?;
            cuda.synchronize()?;
            let capture_call_us = t_cap.elapsed().as_secs_f64() * 1e6;
            for _ in 0..warmup {
                tape.step_scalar_captured(&[w, bias], 1e-4)?;
            }
            cuda.synchronize()?;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                times.push(
                    cuda.measure(1, || tape.step_scalar_captured(&[w, bias], 1e-4))?
                        .device_us,
                );
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let bytes_moved = tn * (16 + 24 + 16 + 12 + 4 + 20 + 24 + 16 + 24);
            let st = GpuStats {
                prep_ms,
                first_call_us,
                capture_call_us,
                median_us: percentile_sorted(&times, 0.50),
                p95_us: percentile_sorted(&times, 0.95),
                p99_us: percentile_sorted(&times, 0.99),
                bytes_moved,
                workspace_bytes: res.operator_workspace_bytes,
                activation_bytes: res.activation_bytes,
                gradient_bytes: res.gradient_bytes,
                weights_bytes: (tn * 2 + tf) * DType::Complex64.byte_size(),
                captured: tape.has_captured_graph(),
            };
            rows.push(format_row("complex_tape_spec_step", "train", &st));
        }

        println!(
            "{{\"device\":\"cuda\",\"gpu\":\"{gpu_name}\",\"dtype\":\"Complex64\",\"warmup\":{warmup},\"iters\":{iters},\"cases\":[{}]}}",
            rows.join(",")
        );
        Ok(())
    }
}
