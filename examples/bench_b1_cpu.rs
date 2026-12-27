//! Ticket B1 CPU benchmark & numerical parity exporter for Complex64 operators and TypedTape.
//!
//! Run:
//!   `cargo run --release --example bench_b1_cpu -- --warmup 10 --iters 40`
//!   `cargo run --release --example bench_b1_cpu -- --verify`

use fast_audio::{
    BoolTensor, Complex64, Complex64Tensor, ComplexBinaryOp, DType, GradientMode, IndexTensor,
    Layout, ReduceOp, Result, Shared, Tensor, TypedTensor, U32Tensor,
    autograd::{Binding, Builder},
    cpu::{
        ComplexAbsBackward, ComplexAbsPlan, ComplexBinaryBackward, ComplexBinaryPlan,
        ComplexConjBackward, ComplexConjPlan, Cpu, TypedTape,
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

struct Stats {
    prep_ms: f64,
    first_call_us: f64,
    median_us: f64,
    p95_us: f64,
    p99_us: f64,
    bytes_moved: usize,
    extra_bytes: usize,
}

fn time_cpu<F: FnMut() -> Result<()>>(
    prep_ms: f64,
    bytes_moved: usize,
    extra_bytes: usize,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<Stats> {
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
    Ok(Stats {
        prep_ms,
        first_call_us,
        median_us: percentile_sorted(&times, 0.50),
        p95_us: percentile_sorted(&times, 0.95),
        p99_us: percentile_sorted(&times, 0.99),
        bytes_moved,
        extra_bytes,
    })
}

fn format_row(name: &str, kind: &str, st: &Stats) -> String {
    let gbps = if st.bytes_moved > 0 && st.median_us > 0.0 {
        (st.bytes_moved as f64 / 1e9) / (st.median_us / 1e6)
    } else {
        0.0
    };
    format!(
        "{{\"name\":\"{name}\",\"kind\":\"{kind}\",\"prep_ms\":{:.4},\"first_call_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"bytes_moved\":{},\"gbps\":{:.3},\"extra_bytes\":{}}}",
        st.prep_ms,
        st.first_call_us,
        st.median_us,
        st.p95_us,
        st.p99_us,
        st.bytes_moved,
        gbps,
        st.extra_bytes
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

fn run_verify() -> Result<()> {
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
    let x_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
        [b_dim, f_dim, t_dim],
        det_complex(n, 1, 0.5),
    )?))?;
    let w_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
        [b_dim, f_dim, t_dim],
        det_complex(n, 2, 0.5),
    )?))?;
    let b_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
        [1, f_dim, 1],
        det_complex(f_dim, 3, 0.25),
    )?))?;
    let idx_t = Shared::new(TypedTensor::from(IndexTensor::from_vec(
        [b_dim],
        vec![0; b_dim],
    )?))?;
    let mask_t = Shared::new(TypedTensor::from(BoolTensor::from_vec(
        [b_dim, f_dim],
        vec![true; b_dim * f_dim],
    )?))?;
    let u32_t = Shared::new(TypedTensor::from(U32Tensor::from_vec(
        [b_dim],
        vec![7; b_dim],
    )?))?;
    let mut tape = TypedTape::new(
        Cpu::Reference,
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
        let loss_val = tape.output(loss)?.storage().as_f32()?.data()[0];
        losses.push(loss_val);
        tape.backward_scalar(GradientMode::Overwrite)?;
        if step == 0 {
            let gw = tape.gradient(w)?.unwrap().as_complex64()?;
            for z in &gw.data()[..8] {
                step0_dw_head.push(z.re);
                step0_dw_head.push(z.im);
            }
            let gb = tape.gradient(bias)?.unwrap().as_complex64()?;
            for z in &gb.data()[..8] {
                step0_db_head.push(z.re);
                step0_db_head.push(z.im);
            }
        }
        tape.sgd(&[w, bias], lr)?;
    }

    let fmt_vec = |vals: &[f32]| -> String {
        vals.iter()
            .map(|v| format!("{v:.9e}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    println!(
        "{{\"device\":\"cpu\",\"shape\":[{b_dim},{f_dim},{t_dim}],\"eps\":{eps:.9e},\"lr\":{lr:.9e},\"losses\":[{}],\"step0_dw_head\":[{}],\"step0_db_head\":[{}]}}",
        fmt_vec(&losses),
        fmt_vec(&step0_dw_head),
        fmt_vec(&step0_db_head)
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut warmup: usize = 8;
    let mut iters: usize = 30;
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
            "--verify" => verify = true,
            _ => {}
        }
    }
    if verify {
        return run_verify();
    }

    let mut rows = Vec::new();

    // 0. Measured single-thread host STREAM copy ceiling (2M Complex64 = 16 MB read + 16 MB write)
    let n_dense = 2 * 1024 * 1024;
    let a = Complex64Tensor::from_vec([n_dense], det_complex(n_dense, 1, 0.5))?;
    let b = Complex64Tensor::from_vec([n_dense], det_complex(n_dense, 2, 0.5))?;
    let dy_c = Complex64Tensor::from_vec([n_dense], det_complex(n_dense, 3, 0.5))?;
    let dy_r = Tensor::from_vec([n_dense], det_f32(n_dense, 4, 0.5))?;
    let mut out_c = Complex64Tensor::zeros([n_dense])?;
    let mut out_r = Tensor::zeros([n_dense])?;
    let dense_layout = Layout::contiguous([n_dense])?;

    {
        let st = time_cpu(0.0, n_dense * 8 * 2, 0, warmup, iters, || {
            out_c.data_mut().copy_from_slice(a.data());
            Ok(())
        })?;
        rows.push(format_row("ceiling_memcpy_2m", "ceiling", &st));
    }

    // 1. ComplexConjPlan fwd + bwd
    {
        let t0 = Instant::now();
        let plan = ComplexConjPlan::new(&dense_layout, &dense_layout)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let av = a.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 16, 0, warmup, iters, || {
            plan.run(&av, &mut ov)
        })?;
        rows.push(format_row("complex_conj_fwd_2m", "op", &st));
    }
    {
        let t0 = Instant::now();
        let plan = ComplexConjBackward::new(&dense_layout, &dense_layout)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let yv = dy_c.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 16, 0, warmup, iters, || {
            plan.run(&yv, &mut ov, GradientMode::Overwrite)
        })?;
        rows.push(format_row("complex_conj_bwd_2m", "op", &st));
    }

    // 2. ComplexBinaryPlan Add + Mul fwd + Mul bwd
    {
        let t0 = Instant::now();
        let plan = ComplexBinaryPlan::new(
            ComplexBinaryOp::Add,
            &dense_layout,
            &dense_layout,
            &dense_layout,
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let av = a.view(&dense_layout)?;
        let bv = b.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 24, 0, warmup, iters, || {
            plan.run(&av, &bv, &mut ov)
        })?;
        rows.push(format_row("complex_add_fwd_2m", "op", &st));
    }
    {
        let t0 = Instant::now();
        let plan = ComplexBinaryPlan::new(
            ComplexBinaryOp::Mul,
            &dense_layout,
            &dense_layout,
            &dense_layout,
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let av = a.view(&dense_layout)?;
        let bv = b.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 24, 0, warmup, iters, || {
            plan.run(&av, &bv, &mut ov)
        })?;
        rows.push(format_row("complex_mul_fwd_2m", "op", &st));
    }
    {
        let t0 = Instant::now();
        let plan = ComplexBinaryBackward::new(
            ComplexBinaryOp::Mul,
            0,
            &dense_layout,
            &dense_layout,
            &dense_layout,
            &dense_layout,
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let bv = b.view(&dense_layout)?;
        let yv = dy_c.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 24, 0, warmup, iters, || {
            plan.run_operand(None, Some(&bv), &yv, &mut ov, GradientMode::Overwrite)
        })?;
        rows.push(format_row("complex_mul_bwd_2m", "op", &st));
    }

    // 3. ComplexAbsPlan fwd + bwd (eps = 1e-6)
    {
        let t0 = Instant::now();
        let plan = ComplexAbsPlan::new(&dense_layout, &dense_layout, 1e-6)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let av = a.view(&dense_layout)?;
        let mut ov = out_r.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 12, 0, warmup, iters, || {
            plan.run(&av, &mut ov)
        })?;
        rows.push(format_row("complex_abs_fwd_2m", "op", &st));
    }
    {
        let t0 = Instant::now();
        let plan = ComplexAbsBackward::new(&dense_layout, &dense_layout, &dense_layout, 1e-6)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let av = a.view(&dense_layout)?;
        let yv = dy_r.view(&dense_layout)?;
        let mut ov = out_c.view_mut(&dense_layout)?;
        let st = time_cpu(prep_ms, n_dense * 20, 0, warmup, iters, || {
            plan.run(&av, &yv, &mut ov, GradientMode::Overwrite)
        })?;
        rows.push(format_row("complex_abs_bwd_2m", "op", &st));
    }

    // 4. Broadcast audio spectral filter: [8, 257, 256] * [1, 257, 1] fwd & filter bwd
    {
        let (sb, sf, st_dim) = (8usize, 257usize, 256usize);
        let sn = sb * sf * st_dim;
        let sx = Complex64Tensor::from_vec([sb, sf, st_dim], det_complex(sn, 10, 0.5))?;
        let sfilt = Complex64Tensor::from_vec([1, sf, 1], det_complex(sf, 11, 0.5))?;
        let sdy = Complex64Tensor::from_vec([sb, sf, st_dim], det_complex(sn, 12, 0.5))?;
        let mut sout = Complex64Tensor::zeros([sb, sf, st_dim])?;
        let mut sdfilt = Complex64Tensor::zeros([1, sf, 1])?;
        let lx = Layout::contiguous([sb, sf, st_dim])?;
        let lf = Layout::contiguous([1, sf, 1])?;

        let t0 = Instant::now();
        let plan = ComplexBinaryPlan::new(ComplexBinaryOp::Mul, &lx, &lf, &lx)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let xv = sx.view(&lx)?;
        let fv = sfilt.view(&lf)?;
        let mut ov = sout.view_mut(&lx)?;
        let st = time_cpu(prep_ms, sn * 16 + sf * 8, 0, warmup, iters, || {
            plan.run(&xv, &fv, &mut ov)
        })?;
        rows.push(format_row("complex_bcast_mul_fwd_spec", "op", &st));

        let t1 = Instant::now();
        let bplan = ComplexBinaryBackward::new(ComplexBinaryOp::Mul, 1, &lx, &lf, &lx, &lf)?;
        let prep_b_ms = t1.elapsed().as_secs_f64() * 1e3;
        let yv = sdy.view(&lx)?;
        let mut dfv = sdfilt.view_mut(&lf)?;
        let st_b = time_cpu(prep_b_ms, sn * 16 + sf * 8, 0, warmup, iters, || {
            bplan.run_operand(Some(&xv), None, &yv, &mut dfv, GradientMode::Overwrite)
        })?;
        rows.push(format_row("complex_bcast_mul_bwd_filter", "op", &st_b));
    }

    // 5. End-to-end TypedTape complex spectral training step with auxiliary inputs ([4, 257, 256])
    {
        let (tb, tf, tt) = (4usize, 257usize, 256usize);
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
        let x_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
            [tb, tf, tt],
            det_complex(tn, 21, 0.5),
        )?))?;
        let w_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
            [tb, tf, tt],
            det_complex(tn, 22, 0.5),
        )?))?;
        let b_t = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
            [1, tf, 1],
            det_complex(tf, 23, 0.25),
        )?))?;
        let idx_t = Shared::new(TypedTensor::from(IndexTensor::from_vec([tb], vec![0; tb])?))?;
        let mask_t = Shared::new(TypedTensor::from(BoolTensor::from_vec(
            [tb, tf],
            vec![true; tb * tf],
        )?))?;
        let u32_t = Shared::new(TypedTensor::from(U32Tensor::from_vec([tb], vec![7; tb])?))?;
        let mut tape = TypedTape::new(
            Cpu::Reference,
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
        let extra = res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes;
        // Effective minimum bytes across fwd + bwd + sgd for the complex spectral chain.
        let bytes_moved = tn * (16 + 24 + 16 + 12 + 4 + 20 + 24 + 16 + 24);
        let st = time_cpu(prep_ms, bytes_moved, extra, warmup, iters, || {
            tape.forward()?;
            tape.backward_scalar(GradientMode::Overwrite)?;
            tape.sgd(&[w, bias], 1e-4)
        })?;
        rows.push(format_row("complex_tape_spec_step", "train", &st));
    }

    let isa = {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                "avx2+fma"
            } else {
                "scalar"
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            "scalar"
        }
    };

    println!(
        "{{\"device\":\"cpu\",\"isa\":\"{isa}\",\"dtype\":\"{:?}\",\"warmup\":{warmup},\"iters\":{iters},\"cases\":[{}]}}",
        DType::Complex64,
        rows.join(",")
    );
    Ok(())
}
