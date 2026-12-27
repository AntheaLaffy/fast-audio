//! Ticket B2 CPU benchmark & numerical parity exporter for typed Embedding, IndexSelect,
//! Gather, deterministic ScatterAdd, and RVQ+STE TypedTape training.
//!
//! Run:
//!   `cargo run --release --example bench_b2_cpu -- --warmup 6 --iters 20`
//!   `cargo run --release --example bench_b2_cpu -- --verify`

use fast_audio::{
    Bf16Tensor, BinaryOp, DType, EmbeddingSpec, GatherSpec, GradientMode, IndexSelectSpec,
    IndexTensor, Layout, ReduceOp, Result, ScatterAddSpec, Shape, Shared, Tensor, TypedTensor,
    U32Tensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{
        CopyPlan, Cpu, EmbeddingBackward, EmbeddingPlan, GatherPlan, IndexSelectBackward,
        IndexSelectPlan, ScatterAddPlan, TypedTape,
    },
};
use std::{env, time::Instant};

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = ((i.wrapping_mul(173) + seed.wrapping_mul(37) + 13) % 127) as i32 - 63;
            (v as f32) * (scale / 63.0)
        })
        .collect()
}

fn det_indices_i64(len: usize, limit: usize, seed: usize, hot_mod: Option<usize>) -> Vec<i64> {
    (0..len)
        .map(|i| {
            let x = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(1013904223)) >> 8;
            let v = if let Some(hm) = hot_mod {
                if i % 4 == 0 { x % hm } else { x % limit }
            } else {
                x % limit
            };
            v as i64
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

struct RvqProgram {
    prog: fast_audio::autograd::Program,
    z_e: fast_audio::autograd::Value,
    cb0: fast_audio::autograd::Value,
    cb1: fast_audio::autograd::Value,
    idx0: fast_audio::autograd::Value,
    idx1: fast_audio::autograd::Value,
    g_idx: fast_audio::autograd::Value,
    base: fast_audio::autograd::Value,
    target: fast_audio::autograd::Value,
    loss: fast_audio::autograd::Value,
}

fn build_rvq_program(
    bsz: usize,
    t_len: usize,
    d: usize,
    v: usize,
    g_k: usize,
    dtype: DType,
) -> Result<RvqProgram> {
    let mut b = Builder::new()?;
    let z_e = b.leaf_typed([bsz, t_len, d], dtype, true)?;
    let cb0 = b.leaf_typed([v, d], dtype, true)?;
    let cb1 = b.leaf_typed([v, d], dtype, true)?;
    let idx0 = b.index_input([bsz, t_len])?;
    let idx1 = b.u32_input([bsz, t_len])?;
    let g_idx = b.index_input([bsz, t_len, g_k])?;
    let base = b.leaf_typed([bsz, t_len, d], dtype, true)?;
    let target = b.leaf_typed([bsz, t_len, d], dtype, false)?;

    let q0 = b.embedding(cb0, idx0, Some(0))?;
    let q1 = b.embedding(cb1, idx1, None)?;
    let z_q = b.binary(BinaryOp::Add, q0, q1)?;
    let diff = b.binary(BinaryOp::Sub, z_q, z_e)?;
    let diff_det = b.detach(diff)?;
    let z_ste = b.binary(BinaryOp::Add, z_e, diff_det)?;

    let ze_det = b.detach(z_e)?;
    let c_diff = b.binary(BinaryOp::Sub, z_q, ze_det)?;
    let c_sq = b.unary(UnaryOp::Square, c_diff)?;
    let c_sq_f32 = if dtype == DType::F32 {
        c_sq
    } else {
        b.cast(c_sq, DType::F32)?
    };
    let commit_loss = b.reduce(ReduceOp::Mean, c_sq_f32, &[0, 1, 2], false)?;

    let gathered = b.gather(z_ste, 2, g_idx)?;
    let scattered = b.scatter_add(base, 2, g_idx, gathered)?;
    let r_diff = b.binary(BinaryOp::Sub, scattered, target)?;
    let r_sq = b.unary(UnaryOp::Square, r_diff)?;
    let r_sq_f32 = if dtype == DType::F32 {
        r_sq
    } else {
        b.cast(r_sq, DType::F32)?
    };
    let recon_loss = b.reduce(ReduceOp::Mean, r_sq_f32, &[0, 1, 2], false)?;
    let loss = b.binary(BinaryOp::Add, recon_loss, commit_loss)?;
    let prog = b.finish(&[loss])?;
    Ok(RvqProgram {
        prog,
        z_e,
        cb0,
        cb1,
        idx0,
        idx1,
        g_idx,
        base,
        target,
        loss,
    })
}

fn run_verify() -> Result<()> {
    let (bsz, t_len, d, v, g_k) = (4usize, 16usize, 32usize, 64usize, 8usize);
    let lr = 0.05f32;
    let rp = build_rvq_program(bsz, t_len, d, v, g_k, DType::F32)?;
    let ze_t = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [bsz, t_len, d],
        det_f32(bsz * t_len * d, 1, 0.5),
    )?))?;
    let c0_t = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [v, d],
        det_f32(v * d, 2, 0.5),
    )?))?;
    let c1_t = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [v, d],
        det_f32(v * d, 3, 0.5),
    )?))?;
    let idx0_v = det_indices_i64(bsz * t_len, v, 4, Some(8));
    let idx1_v: Vec<u32> = det_indices_i64(bsz * t_len, v, 5, Some(8))
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let g_v = det_indices_i64(bsz * t_len * g_k, d, 6, None);
    let base_t = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [bsz, t_len, d],
        det_f32(bsz * t_len * d, 7, 0.4),
    )?))?;
    let tgt_t = Shared::new(TypedTensor::F32(Tensor::from_vec(
        [bsz, t_len, d],
        det_f32(bsz * t_len * d, 8, 0.4),
    )?))?;
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &rp.prog,
        &[
            Binding::new(rp.z_e, ze_t),
            Binding::new(rp.cb0, c0_t),
            Binding::new(rp.cb1, c1_t),
            Binding::new(
                rp.idx0,
                Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                    [bsz, t_len],
                    idx0_v,
                )?))?,
            ),
            Binding::new(
                rp.idx1,
                Shared::new(TypedTensor::U32(U32Tensor::from_vec([bsz, t_len], idx1_v)?))?,
            ),
            Binding::new(
                rp.g_idx,
                Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                    [bsz, t_len, g_k],
                    g_v,
                )?))?,
            ),
            Binding::new(rp.base, base_t),
            Binding::new(rp.target, tgt_t),
        ],
    )?;

    let mut losses = Vec::with_capacity(10);
    let mut step0_g_cb0 = Vec::new();
    let mut step0_g_ze = Vec::new();
    for step in 0..10 {
        tape.forward()?;
        losses.push(tape.output(rp.loss)?.storage().as_f32()?.data()[0]);
        tape.backward_scalar(GradientMode::Overwrite)?;
        if step == 0 {
            step0_g_cb0.extend_from_slice(&tape.gradient(rp.cb0)?.unwrap().as_f32()?.data()[..64]);
            step0_g_ze.extend_from_slice(&tape.gradient(rp.z_e)?.unwrap().as_f32()?.data()[..32]);
        }
        tape.sgd(&[rp.z_e, rp.cb0, rp.cb1, rp.base], lr)?;
    }

    // High-collision BF16 embedding backward verification (V=1024, D=128, N=4096)
    let (cv, cd, cn) = (1024usize, 128usize, 4096usize);
    let c_spec = EmbeddingSpec::new(cv, cd, &Shape::new([cn])?, Some(0))?;
    let c_idx = TypedTensor::I64(IndexTensor::from_vec(
        [cn],
        det_indices_i64(cn, cv, 11, Some(16)),
    )?);
    let c_up = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
        [cn, cd],
        det_f32(cn * cd, 12, 0.25),
    )?)?);
    let mut c_gw = TypedTensor::zeros(DType::Bf16, [cv, cd])?;
    EmbeddingBackward::new(c_spec).run_typed(&c_idx, &c_up, &mut c_gw, GradientMode::Overwrite)?;
    let c_gw_head = c_gw.to_f32()?.data()[..256].to_vec();

    // High-collision 1D scatter_add verification (65536 -> 1024, F32)
    let s_spec = ScatterAddSpec::new(&Shape::new([1024])?, 0, &Shape::new([65536])?)?;
    let s_idx = TypedTensor::I64(IndexTensor::from_vec(
        [65536],
        det_indices_i64(65536, 1024, 15, Some(16)),
    )?);
    let s_src = TypedTensor::F32(Tensor::from_vec([65536], det_f32(65536, 16, 0.25))?);
    let mut s_out = TypedTensor::zeros(DType::F32, [1024])?;
    ScatterAddPlan::new(s_spec).run(None, &s_idx, &s_src, &mut s_out, GradientMode::Overwrite)?;
    let s_out_head = s_out.as_f32()?.data()[..64].to_vec();

    let fmt = |vals: &[f32]| -> String {
        vals.iter()
            .map(|v| format!("{v:.9e}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    println!(
        "{{\"device\":\"cpu\",\"shape\":[{bsz},{t_len},{d},{v},{g_k}],\"lr\":{lr:.9e},\"losses\":[{}],\"step0_g_cb0\":[{}],\"step0_g_ze\":[{}],\"bf16_coll_gw_head\":[{}],\"scatter_1d_head\":[{}]}}",
        fmt(&losses),
        fmt(&step0_g_cb0),
        fmt(&step0_g_ze),
        fmt(&c_gw_head),
        fmt(&s_out_head),
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut warmup: usize = 6;
    let mut iters: usize = 20;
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

    // 0. 8 MB memcpy ceiling
    let copy_layout = Layout::contiguous([2 * 1024 * 1024])?;
    let src_copy = Tensor::from_vec([2 * 1024 * 1024], det_f32(2 * 1024 * 1024, 1, 1.0))?;
    let mut dst_copy = Tensor::zeros([2 * 1024 * 1024])?;
    let copy_plan = CopyPlan::new(&copy_layout, &copy_layout)?;
    rows.push(format_row(
        "ceiling_memcpy_8m",
        "ceiling",
        &time_cpu(0.0, 2 * 1024 * 1024 * 8, 0, warmup, iters, || {
            copy_plan.run(
                &src_copy.view(&copy_layout)?,
                &mut dst_copy.view_mut(&copy_layout)?,
            )
        })?,
    ));

    // 1-2. RVQ Embedding V=1024, D=128, N=8192, BF16 (high collision)
    {
        let (v, d, n) = (1024usize, 128usize, 8192usize);
        let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
        let table = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [v, d],
            det_f32(v * d, 1, 0.5),
        )?)?);
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [n],
            det_indices_i64(n, v, 2, Some(16)),
        )?);
        let up = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [n, d],
            det_f32(n * d, 3, 0.5),
        )?)?);
        let mut out = TypedTensor::zeros(DType::Bf16, [n, d])?;
        let mut gw = TypedTensor::zeros(DType::Bf16, [v, d])?;
        let t0 = Instant::now();
        let fwd = EmbeddingPlan::new(spec.clone());
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "embed_fwd_v1024_d128_n8192_bf16",
            "op",
            &time_cpu(p_fwd, n * d * 4 + n * 8, 0, warmup, iters, || {
                fwd.run_typed(&table, &idx, &mut out)
            })?,
        ));
        let t1 = Instant::now();
        let bwd = EmbeddingBackward::new_typed(spec, up.dtype());
        let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "embed_bwd_v1024_d128_n8192_bf16_coll",
            "op",
            &time_cpu(
                p_bwd,
                (n * d + v * d) * 2 + n * 8,
                bwd.host_scratch_bytes(),
                warmup,
                iters,
                || bwd.run_typed(&idx, &up, &mut gw, GradientMode::Overwrite),
            )?,
        ));
    }

    // 3-4. Large-vocab Embedding V=65536, D=512, N=8192, BF16
    {
        let (v, d, n) = (65536usize, 512usize, 8192usize);
        let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
        let table = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [v, d],
            det_f32(v * d, 4, 0.5),
        )?)?);
        let idx = TypedTensor::I64(IndexTensor::from_vec([n], det_indices_i64(n, v, 5, None))?);
        let up = TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [n, d],
            det_f32(n * d, 6, 0.5),
        )?)?);
        let mut out = TypedTensor::zeros(DType::Bf16, [n, d])?;
        let mut gw = TypedTensor::zeros(DType::Bf16, [v, d])?;
        let t0 = Instant::now();
        let fwd = EmbeddingPlan::new(spec.clone());
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "embed_fwd_v65536_d512_n8192_bf16",
            "op",
            &time_cpu(p_fwd, n * d * 4 + n * 8, 0, warmup, iters, || {
                fwd.run_typed(&table, &idx, &mut out)
            })?,
        ));
        let t1 = Instant::now();
        let bwd = EmbeddingBackward::new_typed(spec, up.dtype());
        let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "embed_bwd_v65536_d512_n8192_bf16",
            "op",
            &time_cpu(
                p_bwd,
                (n * d + v * d) * 2 + n * 8,
                bwd.host_scratch_bytes(),
                warmup,
                iters,
                || bwd.run_typed(&idx, &up, &mut gw, GradientMode::Overwrite),
            )?,
        ));
    }

    // 5. Large-vocab FP32 Embedding Backward V=16384, D=256, N=8192
    {
        let (v, d, n) = (16384usize, 256usize, 8192usize);
        let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [n],
            det_indices_i64(n, v, 7, Some(64)),
        )?);
        let up = TypedTensor::F32(Tensor::from_vec([n, d], det_f32(n * d, 8, 0.5))?);
        let mut gw = TypedTensor::zeros(DType::F32, [v, d])?;
        let t0 = Instant::now();
        let bwd = EmbeddingBackward::new_typed(spec, up.dtype());
        let p_bwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "embed_bwd_v16384_d256_n8192_f32",
            "op",
            &time_cpu(
                p_bwd,
                (n * d + v * d) * 4 + n * 8,
                bwd.host_scratch_bytes(),
                warmup,
                iters,
                || bwd.run_typed(&idx, &up, &mut gw, GradientMode::Overwrite),
            )?,
        ));
    }

    // 6-7. IndexSelect [64, 512, 128] axis=1, K=256, F32
    {
        let spec = IndexSelectSpec::new(&Shape::new([64, 512, 128])?, 1, 256)?;
        let x = TypedTensor::F32(Tensor::from_vec(
            [64, 512, 128],
            det_f32(64 * 512 * 128, 9, 0.5),
        )?);
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [256],
            det_indices_i64(256, 512, 10, Some(32)),
        )?);
        let dy = TypedTensor::F32(Tensor::from_vec(
            [64, 256, 128],
            det_f32(64 * 256 * 128, 11, 0.5),
        )?);
        let mut out = TypedTensor::zeros(DType::F32, [64, 256, 128])?;
        let mut dx = TypedTensor::zeros(DType::F32, [64, 512, 128])?;
        let t0 = Instant::now();
        let fwd = IndexSelectPlan::new(spec.clone())?;
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "index_select_fwd_64x512x128_k256_f32",
            "op",
            &time_cpu(p_fwd, 64 * 256 * 128 * 8, 0, warmup, iters, || {
                fwd.run(&x, &idx, &mut out)
            })?,
        ));
        let t1 = Instant::now();
        let bwd = IndexSelectBackward::new(spec)?;
        let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "index_select_bwd_64x512x128_k256_f32",
            "op",
            &time_cpu(
                p_bwd,
                (64 * 256 * 128 + 64 * 512 * 128) * 4,
                0,
                warmup,
                iters,
                || bwd.run(&idx, &dy, &mut dx, GradientMode::Overwrite),
            )?,
        ));
    }

    // 8. Gather [64, 128, 512] axis=2, K=32, F32
    {
        let spec = GatherSpec::new(&Shape::new([64, 128, 512])?, 2, &Shape::new([64, 128, 32])?)?;
        let x = TypedTensor::F32(Tensor::from_vec(
            [64, 128, 512],
            det_f32(64 * 128 * 512, 12, 0.5),
        )?);
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [64, 128, 32],
            det_indices_i64(64 * 128 * 32, 512, 13, None),
        )?);
        let mut out = TypedTensor::zeros(DType::F32, [64, 128, 32])?;
        let t0 = Instant::now();
        let fwd = GatherPlan::new(spec);
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "gather_fwd_64x128x512_k32_f32",
            "op",
            &time_cpu(p_fwd, 64 * 128 * 32 * 16, 0, warmup, iters, || {
                fwd.run(&x, &idx, &mut out)
            })?,
        ));
    }

    // 9. ScatterAdd fiber-regime [64, 128, 64] axis=1, K=16, F32
    {
        let spec = ScatterAddSpec::new(&Shape::new([64, 128, 64])?, 1, &Shape::new([64, 16, 64])?)?;
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [64, 16, 64],
            det_indices_i64(64 * 16 * 64, 128, 14, Some(8)),
        )?);
        let src = TypedTensor::F32(Tensor::from_vec(
            [64, 16, 64],
            det_f32(64 * 16 * 64, 15, 0.5),
        )?);
        let mut out = TypedTensor::zeros(DType::F32, [64, 128, 64])?;
        let t0 = Instant::now();
        let fwd = ScatterAddPlan::new(spec);
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "scatter_add_fiber_64x128x64_k16_f32",
            "op",
            &time_cpu(
                p_fwd,
                64 * 16 * 64 * 12 + 64 * 128 * 64 * 4,
                0,
                warmup,
                iters,
                || fwd.run(None, &idx, &src, &mut out, GradientMode::Overwrite),
            )?,
        ));
    }

    // 10. ScatterAdd high-collision 1D 65536 -> 1024, F32
    {
        let spec = ScatterAddSpec::new(&Shape::new([1024])?, 0, &Shape::new([65536])?)?;
        let idx = TypedTensor::I64(IndexTensor::from_vec(
            [65536],
            det_indices_i64(65536, 1024, 16, Some(16)),
        )?);
        let src = TypedTensor::F32(Tensor::from_vec([65536], det_f32(65536, 17, 0.5))?);
        let mut out = TypedTensor::zeros(DType::F32, [1024])?;
        let t0 = Instant::now();
        let fwd = ScatterAddPlan::new(spec);
        let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
        rows.push(format_row(
            "scatter_add_coll_1d_n65536_to_1024_f32",
            "op",
            &time_cpu(p_fwd, 65536 * 12 + 1024 * 4, 0, warmup, iters, || {
                fwd.run(None, &idx, &src, &mut out, GradientMode::Overwrite)
            })?,
        ));
    }

    // 11. End-to-end RVQ+STE TypedTape training step (B=32, T=128, D=128, V=1024, K=16, BF16)
    {
        let (bsz, t_len, d, v, g_k) = (32usize, 128usize, 128usize, 1024usize, 16usize);
        let t0 = Instant::now();
        let rp = build_rvq_program(bsz, t_len, d, v, g_k, DType::Bf16)?;
        let ze = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 1, 0.5),
        )?)?))?;
        let c0 = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [v, d],
            det_f32(v * d, 2, 0.5),
        )?)?))?;
        let c1 = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [v, d],
            det_f32(v * d, 3, 0.5),
        )?)?))?;
        let idx0 = Shared::new(TypedTensor::I64(IndexTensor::from_vec(
            [bsz, t_len],
            det_indices_i64(bsz * t_len, v, 4, Some(16)),
        )?))?;
        let idx1 = Shared::new(TypedTensor::U32(U32Tensor::from_vec(
            [bsz, t_len],
            det_indices_i64(bsz * t_len, v, 5, Some(16))
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        )?))?;
        let g_idx = Shared::new(TypedTensor::I64(IndexTensor::from_vec(
            [bsz, t_len, g_k],
            det_indices_i64(bsz * t_len * g_k, d, 6, None),
        )?))?;
        let base = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 7, 0.4),
        )?)?))?;
        let tgt = Shared::new(TypedTensor::Bf16(Bf16Tensor::from_f32(&Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 8, 0.4),
        )?)?))?;
        let mut tape = TypedTape::new(
            Cpu::Reference,
            &rp.prog,
            &[
                Binding::new(rp.z_e, ze),
                Binding::new(rp.cb0, c0),
                Binding::new(rp.cb1, c1),
                Binding::new(rp.idx0, idx0),
                Binding::new(rp.idx1, idx1),
                Binding::new(rp.g_idx, g_idx),
                Binding::new(rp.base, base),
                Binding::new(rp.target, tgt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let extra = res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes;
        rows.push(format_row(
            "rvq_ste_tape_step_b32_t128_d128_v1024_bf16",
            "tape",
            &time_cpu(prep_ms, 0, extra, warmup.min(3), iters.min(10), || {
                tape.forward()?;
                tape.backward_scalar(GradientMode::Overwrite)?;
                tape.sgd(&[rp.z_e, rp.cb0, rp.cb1, rp.base], 1e-4)
            })?,
        ));
    }

    println!("{{\"backend\":\"cpu\",\"cases\":[{}]}}", rows.join(","));
    Ok(())
}
