//! Ticket B2 CUDA benchmark, parity exporter, and nsys profiler target for typed Embedding,
//! IndexSelect, Gather, zero-atomic deterministic ScatterAdd, and single-CUDA-Graph RVQ+STE
//! TypedTape training.
//!
//! Run on CUDA GPU:
//!   `cargo run --release --features cuda --example bench_b2_gpu -- --warmup 15 --iters 50`
//!   `cargo run --release --features cuda --example bench_b2_gpu -- --verify`
//!   `cargo run --release --features cuda --example bench_b2_gpu -- --nsys-case rvq_ste_tape_step_b32_t128_d128_v1024_bf16`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_b2_gpu requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    inner::run()
}

#[cfg(feature = "cuda")]
mod inner {
    use fast_audio::{
        Bf16Tensor, BinaryOp, DType, EmbeddingSpec, GatherSpec, GradientMode, IndexSelectSpec,
        IndexTensor, ReduceOp, Result, ScatterAddSpec, Shape, Shared, Tensor, TypedTensor,
        U32Tensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{
            CopyPlan, Cuda, GatherPlan, IndexSelectBackward, IndexSelectPlan, ScatterAddPlan,
            TypedEmbeddingBackward, TypedEmbeddingPlan, TypedTape,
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

    fn run_verify(cuda: &Cuda, gpu_name: &str) -> Result<()> {
        let (bsz, t_len, d, v, g_k) = (4usize, 16usize, 32usize, 64usize, 8usize);
        let lr = 0.05f32;
        let rp = build_rvq_program(bsz, t_len, d, v, g_k, DType::F32)?;
        let ze_t = Shared::new(cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 1, 0.5),
        )?))?)?;
        let c0_t = Shared::new(cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [v, d],
            det_f32(v * d, 2, 0.5),
        )?))?)?;
        let c1_t = Shared::new(cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [v, d],
            det_f32(v * d, 3, 0.5),
        )?))?)?;
        let idx0_v = det_indices_i64(bsz * t_len, v, 4, Some(8));
        let idx1_v: Vec<u32> = det_indices_i64(bsz * t_len, v, 5, Some(8))
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let g_v = det_indices_i64(bsz * t_len * g_k, d, 6, None);
        let base_t = Shared::new(cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 7, 0.4),
        )?))?)?;
        let tgt_t = Shared::new(cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [bsz, t_len, d],
            det_f32(bsz * t_len * d, 8, 0.4),
        )?))?)?;
        let mut tape =
            TypedTape::new(
                cuda,
                &rp.prog,
                &[
                    Binding::new(rp.z_e, ze_t),
                    Binding::new(rp.cb0, c0_t),
                    Binding::new(rp.cb1, c1_t),
                    Binding::new(
                        rp.idx0,
                        Shared::new(cuda.upload_typed(&TypedTensor::I64(
                            IndexTensor::from_vec([bsz, t_len], idx0_v)?,
                        ))?)?,
                    ),
                    Binding::new(
                        rp.idx1,
                        Shared::new(cuda.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
                            [bsz, t_len],
                            idx1_v,
                        )?))?)?,
                    ),
                    Binding::new(
                        rp.g_idx,
                        Shared::new(cuda.upload_typed(&TypedTensor::I64(
                            IndexTensor::from_vec([bsz, t_len, g_k], g_v)?,
                        ))?)?,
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
            cuda.synchronize()?;
            losses.push(
                cuda.download_typed(tape.output(rp.loss)?.storage())?
                    .as_f32()?
                    .data()[0],
            );
            tape.backward_scalar(GradientMode::Overwrite)?;
            cuda.synchronize()?;
            if step == 0 {
                let g0 = cuda.download_typed(tape.gradient(rp.cb0)?.unwrap())?;
                step0_g_cb0.extend_from_slice(&g0.as_f32()?.data()[..64]);
                let gz = cuda.download_typed(tape.gradient(rp.z_e)?.unwrap())?;
                step0_g_ze.extend_from_slice(&gz.as_f32()?.data()[..32]);
            }
            tape.sgd(&[rp.z_e, rp.cb0, rp.cb1, rp.base], lr)?;
            cuda.synchronize()?;
        }

        // High-collision BF16 embedding backward verification (V=1024, D=128, N=4096)
        let (cv, cd, cn) = (1024usize, 128usize, 4096usize);
        let c_spec = EmbeddingSpec::new(cv, cd, &Shape::new([cn])?, Some(0))?;
        let c_idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
            [cn],
            det_indices_i64(cn, cv, 11, Some(16)),
        )?))?;
        let c_up = cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
            &Tensor::from_vec([cn, cd], det_f32(cn * cd, 12, 0.25))?,
        )?))?;
        let mut c_gw = cuda.zeros_typed(DType::Bf16, [cv, cd])?;
        TypedEmbeddingBackward::new(cuda, c_spec, DType::Bf16, DType::I64)?.run(
            &c_idx,
            &c_up,
            &mut c_gw,
            GradientMode::Overwrite,
        )?;
        cuda.synchronize()?;
        let c_gw_head = cuda.download_typed(&c_gw)?.to_f32()?.data()[..256].to_vec();

        // High-collision 1D scatter_add verification (65536 -> 1024, F32)
        let s_spec = ScatterAddSpec::new(&Shape::new([1024])?, 0, &Shape::new([65536])?)?;
        let s_idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
            [65536],
            det_indices_i64(65536, 1024, 15, Some(16)),
        )?))?;
        let s_src = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
            [65536],
            det_f32(65536, 16, 0.25),
        )?))?;
        let mut s_out = cuda.zeros_typed(DType::F32, [1024])?;
        ScatterAddPlan::new(cuda, s_spec, DType::F32, DType::I64)?.run(
            None,
            &s_idx,
            &s_src,
            &mut s_out,
            GradientMode::Overwrite,
        )?;
        cuda.synchronize()?;
        let s_out_head = cuda.download_typed(&s_out)?.as_f32()?.data()[..64].to_vec();

        let fmt = |vals: &[f32]| -> String {
            vals.iter()
                .map(|v| format!("{v:.9e}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        println!(
            "{{\"device\":\"cuda\",\"gpu\":\"{gpu_name}\",\"shape\":[{bsz},{t_len},{d},{v},{g_k}],\"lr\":{lr:.9e},\"losses\":[{}],\"step0_g_cb0\":[{}],\"step0_g_ze\":[{}],\"bf16_coll_gw_head\":[{}],\"scatter_1d_head\":[{}]}}",
            fmt(&losses),
            fmt(&step0_g_cb0),
            fmt(&step0_g_ze),
            fmt(&c_gw_head),
            fmt(&s_out_head),
        );
        Ok(())
    }

    pub fn run() -> Result<()> {
        let mut warmup: usize = 15;
        let mut iters: usize = 50;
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

        // Dedicated single-case nsys profiler mode for zero-noise CUDA Graph timeline capture.
        if let Some(case_name) = nsys_case {
            if case_name == "rvq_ste_tape_step_b32_t128_d128_v1024_bf16" {
                let (bsz, t_len, d, v, g_k) = (32usize, 128usize, 128usize, 1024usize, 16usize);
                let rp = build_rvq_program(bsz, t_len, d, v, g_k, DType::Bf16)?;
                let ze =
                    Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                        &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 1, 0.5))?,
                    )?))?)?;
                let c0 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(
                    Bf16Tensor::from_f32(&Tensor::from_vec([v, d], det_f32(v * d, 2, 0.5))?)?,
                ))?)?;
                let c1 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(
                    Bf16Tensor::from_f32(&Tensor::from_vec([v, d], det_f32(v * d, 3, 0.5))?)?,
                ))?)?;
                let idx0 =
                    Shared::new(cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                        [bsz, t_len],
                        det_indices_i64(bsz * t_len, v, 4, Some(16)),
                    )?))?)?;
                let idx1 = Shared::new(
                    cuda.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
                        [bsz, t_len],
                        det_indices_i64(bsz * t_len, v, 5, Some(16))
                            .into_iter()
                            .map(|x| x as u32)
                            .collect(),
                    )?))?,
                )?;
                let g_idx =
                    Shared::new(cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                        [bsz, t_len, g_k],
                        det_indices_i64(bsz * t_len * g_k, d, 6, None),
                    )?))?)?;
                let base =
                    Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                        &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 7, 0.4))?,
                    )?))?)?;
                let tgt =
                    Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                        &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 8, 0.4))?,
                    )?))?)?;
                let mut tape = TypedTape::new(
                    &cuda,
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
                let upd = [rp.z_e, rp.cb0, rp.cb1, rp.base];
                for _ in 0..3 {
                    tape.step_scalar_captured(&upd, 1e-4)?;
                }
                cuda.synchronize()?;
                unsafe extern "C" {
                    fn cudaProfilerStart() -> i32;
                    fn cudaProfilerStop() -> i32;
                }
                // SAFETY: pointer-free profiler commands for the live, synchronized session.
                if unsafe { cudaProfilerStart() } != 0 {
                    return Err(fast_audio::Error::Invalid(
                        "CUDA profiler start failed".into(),
                    ));
                }
                for _ in 0..20 {
                    tape.step_scalar_captured(&upd, 1e-4)?;
                }
                cuda.synchronize()?;
                // SAFETY: ends the range started above on the same live session.
                if unsafe { cudaProfilerStop() } != 0 {
                    return Err(fast_audio::Error::Invalid(
                        "CUDA profiler stop failed".into(),
                    ));
                }
                println!(
                    "{{\"nsys_case\":\"{case_name}\",\"captured\":{},\"replays\":20}}",
                    tape.has_captured_graph()
                );
                return Ok(());
            }
            return Err(fast_audio::Error::Invalid(format!(
                "unknown nsys case {case_name}"
            )));
        }

        let mut rows = Vec::new();

        // 0. 8 MB D2D copy ceiling
        {
            let layout = fast_audio::Layout::contiguous([2 * 1024 * 1024])?;
            let src = cuda.upload(&Tensor::from_vec(
                [2 * 1024 * 1024],
                det_f32(2 * 1024 * 1024, 1, 1.0),
            )?)?;
            let mut dst = cuda.zeros([2 * 1024 * 1024])?;
            let plan = CopyPlan::new(&cuda, &layout, &layout)?;
            rows.push(format_row(
                "ceiling_memcpy_8m",
                "ceiling",
                &measure_op(&cuda, 0.0, 2 * 1024 * 1024 * 8, 0, 0, warmup, iters, || {
                    plan.run(&src.view(&layout)?, &mut dst.view_mut(&layout)?)
                })?,
            ));
        }

        // 1-2. RVQ Embedding V=1024, D=128, N=8192, BF16 (high collision)
        {
            let (v, d, n) = (1024usize, 128usize, 8192usize);
            let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
            let table = cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([v, d], det_f32(v * d, 1, 0.5))?,
            )?))?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [n],
                det_indices_i64(n, v, 2, Some(16)),
            )?))?;
            let up = cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([n, d], det_f32(n * d, 3, 0.5))?,
            )?))?;
            let mut out = cuda.zeros_typed(DType::Bf16, [n, d])?;
            let mut gw = cuda.zeros_typed(DType::Bf16, [v, d])?;
            let t0 = Instant::now();
            let fwd = TypedEmbeddingPlan::new(&cuda, spec.clone(), DType::Bf16, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "embed_fwd_v1024_d128_n8192_bf16",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    n * d * 4 + n * 8,
                    fwd.workspace_bytes(),
                    v * d * 2,
                    warmup,
                    iters,
                    || fwd.run(&table, &idx, &mut out),
                )?,
            ));
            let t1 = Instant::now();
            let bwd = TypedEmbeddingBackward::new(&cuda, spec, DType::Bf16, DType::I64)?;
            let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "embed_bwd_v1024_d128_n8192_bf16_coll",
                "op",
                &measure_op(
                    &cuda,
                    p_bwd,
                    (n * d + v * d) * 2 + n * 8,
                    bwd.workspace_bytes(),
                    v * d * 2,
                    warmup,
                    iters,
                    || bwd.run(&idx, &up, &mut gw, GradientMode::Overwrite),
                )?,
            ));
        }

        // 3-4. Large-vocab Embedding V=65536, D=512, N=8192, BF16
        {
            let (v, d, n) = (65536usize, 512usize, 8192usize);
            let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
            let table = cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([v, d], det_f32(v * d, 4, 0.5))?,
            )?))?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [n],
                det_indices_i64(n, v, 5, None),
            )?))?;
            let up = cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([n, d], det_f32(n * d, 6, 0.5))?,
            )?))?;
            let mut out = cuda.zeros_typed(DType::Bf16, [n, d])?;
            let mut gw = cuda.zeros_typed(DType::Bf16, [v, d])?;
            let t0 = Instant::now();
            let fwd = TypedEmbeddingPlan::new(&cuda, spec.clone(), DType::Bf16, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "embed_fwd_v65536_d512_n8192_bf16",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    n * d * 4 + n * 8,
                    fwd.workspace_bytes(),
                    v * d * 2,
                    warmup,
                    iters,
                    || fwd.run(&table, &idx, &mut out),
                )?,
            ));
            let t1 = Instant::now();
            let bwd = TypedEmbeddingBackward::new(&cuda, spec, DType::Bf16, DType::I64)?;
            let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "embed_bwd_v65536_d512_n8192_bf16",
                "op",
                &measure_op(
                    &cuda,
                    p_bwd,
                    (n * d + v * d) * 2 + n * 8,
                    bwd.workspace_bytes(),
                    v * d * 2,
                    warmup,
                    iters,
                    || bwd.run(&idx, &up, &mut gw, GradientMode::Overwrite),
                )?,
            ));
        }

        // 5. Large-vocab FP32 Embedding Backward V=16384, D=256, N=8192
        {
            let (v, d, n) = (16384usize, 256usize, 8192usize);
            let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [n],
                det_indices_i64(n, v, 7, Some(64)),
            )?))?;
            let up = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [n, d],
                det_f32(n * d, 8, 0.5),
            )?))?;
            let mut gw = cuda.zeros_typed(DType::F32, [v, d])?;
            let t0 = Instant::now();
            let bwd = TypedEmbeddingBackward::new(&cuda, spec, DType::F32, DType::I64)?;
            let p_bwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "embed_bwd_v16384_d256_n8192_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_bwd,
                    (n * d + v * d) * 4 + n * 8,
                    bwd.workspace_bytes(),
                    v * d * 4,
                    warmup,
                    iters,
                    || bwd.run(&idx, &up, &mut gw, GradientMode::Overwrite),
                )?,
            ));
        }

        // 6-7. IndexSelect [64, 512, 128] axis=1, K=256, F32
        {
            let spec = IndexSelectSpec::new(&Shape::new([64, 512, 128])?, 1, 256)?;
            let x = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [64, 512, 128],
                det_f32(64 * 512 * 128, 9, 0.5),
            )?))?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [256],
                det_indices_i64(256, 512, 10, Some(32)),
            )?))?;
            let dy = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [64, 256, 128],
                det_f32(64 * 256 * 128, 11, 0.5),
            )?))?;
            let mut out = cuda.zeros_typed(DType::F32, [64, 256, 128])?;
            let mut dx = cuda.zeros_typed(DType::F32, [64, 512, 128])?;
            let t0 = Instant::now();
            let fwd = IndexSelectPlan::new(&cuda, spec.clone(), DType::F32, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "index_select_fwd_64x512x128_k256_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    64 * 256 * 128 * 8,
                    fwd.workspace_bytes(),
                    0,
                    warmup,
                    iters,
                    || fwd.run(&x, &idx, &mut out),
                )?,
            ));
            let t1 = Instant::now();
            let bwd = IndexSelectBackward::new(&cuda, spec, DType::F32, DType::I64)?;
            let p_bwd = t1.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "index_select_bwd_64x512x128_k256_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_bwd,
                    (64 * 256 * 128 + 64 * 512 * 128) * 4,
                    bwd.workspace_bytes(),
                    0,
                    warmup,
                    iters,
                    || bwd.run(&idx, &dy, &mut dx, GradientMode::Overwrite),
                )?,
            ));
        }

        // 8. Gather [64, 128, 512] axis=2, K=32, F32
        {
            let spec =
                GatherSpec::new(&Shape::new([64, 128, 512])?, 2, &Shape::new([64, 128, 32])?)?;
            let x = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [64, 128, 512],
                det_f32(64 * 128 * 512, 12, 0.5),
            )?))?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [64, 128, 32],
                det_indices_i64(64 * 128 * 32, 512, 13, None),
            )?))?;
            let mut out = cuda.zeros_typed(DType::F32, [64, 128, 32])?;
            let t0 = Instant::now();
            let fwd = GatherPlan::new(&cuda, spec, DType::F32, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "gather_fwd_64x128x512_k32_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    64 * 128 * 32 * 16,
                    fwd.workspace_bytes(),
                    0,
                    warmup,
                    iters,
                    || fwd.run(&x, &idx, &mut out),
                )?,
            ));
        }

        // 9. ScatterAdd fiber-regime [64, 128, 64] axis=1, K=16, F32
        {
            let spec =
                ScatterAddSpec::new(&Shape::new([64, 128, 64])?, 1, &Shape::new([64, 16, 64])?)?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [64, 16, 64],
                det_indices_i64(64 * 16 * 64, 128, 14, Some(8)),
            )?))?;
            let src = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [64, 16, 64],
                det_f32(64 * 16 * 64, 15, 0.5),
            )?))?;
            let mut out = cuda.zeros_typed(DType::F32, [64, 128, 64])?;
            let t0 = Instant::now();
            let fwd = ScatterAddPlan::new(&cuda, spec, DType::F32, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "scatter_add_fiber_64x128x64_k16_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    64 * 16 * 64 * 12 + 64 * 128 * 64 * 4,
                    fwd.workspace_bytes(),
                    0,
                    warmup,
                    iters,
                    || fwd.run(None, &idx, &src, &mut out, GradientMode::Overwrite),
                )?,
            ));
        }

        // 10. ScatterAdd high-collision 1D 65536 -> 1024, F32 (Regime B CUB)
        {
            let spec = ScatterAddSpec::new(&Shape::new([1024])?, 0, &Shape::new([65536])?)?;
            let idx = cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                [65536],
                det_indices_i64(65536, 1024, 16, Some(16)),
            )?))?;
            let src = cuda.upload_typed(&TypedTensor::F32(Tensor::from_vec(
                [65536],
                det_f32(65536, 17, 0.5),
            )?))?;
            let mut out = cuda.zeros_typed(DType::F32, [1024])?;
            let t0 = Instant::now();
            let fwd = ScatterAddPlan::new(&cuda, spec, DType::F32, DType::I64)?;
            let p_fwd = t0.elapsed().as_secs_f64() * 1e3;
            rows.push(format_row(
                "scatter_add_coll_1d_n65536_to_1024_f32",
                "op",
                &measure_op(
                    &cuda,
                    p_fwd,
                    65536 * 12 + 1024 * 4,
                    fwd.workspace_bytes(),
                    0,
                    warmup,
                    iters,
                    || fwd.run(None, &idx, &src, &mut out, GradientMode::Overwrite),
                )?,
            ));
        }

        // 11. End-to-end RVQ+STE TypedTape training step in 1 single CUDA Graph (BF16)
        {
            let (bsz, t_len, d, v, g_k) = (32usize, 128usize, 128usize, 1024usize, 16usize);
            let t0 = Instant::now();
            let rp = build_rvq_program(bsz, t_len, d, v, g_k, DType::Bf16)?;
            let ze = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 1, 0.5))?,
            )?))?)?;
            let c0 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([v, d], det_f32(v * d, 2, 0.5))?,
            )?))?)?;
            let c1 = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([v, d], det_f32(v * d, 3, 0.5))?,
            )?))?)?;
            let idx0 = Shared::new(cuda.upload_typed(&TypedTensor::I64(
                IndexTensor::from_vec([bsz, t_len], det_indices_i64(bsz * t_len, v, 4, Some(16)))?,
            ))?)?;
            let idx1 = Shared::new(
                cuda.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
                    [bsz, t_len],
                    det_indices_i64(bsz * t_len, v, 5, Some(16))
                        .into_iter()
                        .map(|x| x as u32)
                        .collect(),
                )?))?,
            )?;
            let g_idx =
                Shared::new(cuda.upload_typed(&TypedTensor::I64(IndexTensor::from_vec(
                    [bsz, t_len, g_k],
                    det_indices_i64(bsz * t_len * g_k, d, 6, None),
                )?))?)?;
            let base =
                Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                    &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 7, 0.4))?,
                )?))?)?;
            let tgt = Shared::new(cuda.upload_typed(&TypedTensor::Bf16(Bf16Tensor::from_f32(
                &Tensor::from_vec([bsz, t_len, d], det_f32(bsz * t_len * d, 8, 0.4))?,
            )?))?)?;
            let mut tape = TypedTape::new(
                &cuda,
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
            let upd = [rp.z_e, rp.cb0, rp.cb1, rp.base];

            let first_call_us = cuda
                .measure(1, || tape.step_scalar_captured(&upd, 1e-4))?
                .device_us;
            let capture_call_us = cuda
                .measure(1, || tape.step_scalar_captured(&upd, 1e-4))?
                .device_us;
            for _ in 0..warmup {
                tape.step_scalar_captured(&upd, 1e-4)?;
            }
            cuda.synchronize()?;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                times.push(
                    cuda.measure(1, || tape.step_scalar_captured(&upd, 1e-4))?
                        .device_us,
                );
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let res = tape.resources();
            let weights_bytes = (2 * bsz * t_len * d + 2 * v * d) * 2;
            rows.push(format_row(
                "rvq_ste_tape_step_b32_t128_d128_v1024_bf16",
                "tape",
                &GpuStats {
                    prep_ms,
                    first_call_us,
                    capture_call_us,
                    median_us: percentile_sorted(&times, 0.50),
                    p95_us: percentile_sorted(&times, 0.95),
                    p99_us: percentile_sorted(&times, 0.99),
                    bytes_moved: 0,
                    workspace_bytes: res.operator_workspace_bytes,
                    activation_bytes: res.activation_bytes,
                    gradient_bytes: res.gradient_bytes,
                    weights_bytes,
                    captured: tape.has_captured_graph(),
                },
            ));
        }

        println!(
            "{{\"backend\":\"cuda\",\"gpu\":\"{gpu_name}\",\"cases\":[{}]}}",
            rows.join(",")
        );
        Ok(())
    }
}
