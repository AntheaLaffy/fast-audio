//! Ticket B3 CPU benchmark & numerical parity exporter for extended RoPE (HalfSplit/Interleaved,
//! YaRN, packed `cu_seqlens`, dynamic `StepControlBlock`), block-sparse / masked / packed SDPA
//! (`SlidingWindow`, `StreamingChunk`, `PackedCuSeqlens`, 4D `BoolMask`, 4D differentiable
//! `AdditiveBias`), and end-to-end packed RoPE + SDPA `TypedTape` training.
//!
//! CLI protocol (shared with `bench_b3_gpu` and `tools/bench_b3_vs_pytorch.py`):
//!   `cargo run --release --example bench_b3_cpu -- --verify [json_path]`
//!   `cargo run --release --example bench_b3_cpu -- --bench [--warmup 4] [--iters 15] [--threads 1] [--case <name>]...`

use fast_audio::{
    Bf16Tensor, BinaryOp, BoolTensor, DType, GradientMode, Layout, ReduceOp, Result, RopeLayout,
    RopeScaling, RopeSpec, Shape, Shared, StepControlBlock, Tensor, TypedTensor, U32Tensor,
    UnaryOp,
    autograd::{Binding, Builder, Seed},
    cpu::{Cpu, TypedRopeBackward, TypedRopePlan, TypedTape},
};
use std::{
    env, fs,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

// Packed utterance length schedules (with sentinel-masked trailing slots).
const PACKED_ROPE_2048_LENS: [usize; 8] = [128, 256, 192, 320, 160, 288, 224, 240]; // sum=1808, tail=240
const PACKED_SDPA_1024_LENS: [usize; 8] = [240, 64, 144, 48, 192, 80, 96, 32]; // sum=896, avg=112, max=240<=256, tail=128
const VERIFY_ROPE_128_LENS: [usize; 4] = [35, 22, 41, 14]; // sum=112, tail=16
const VERIFY_SDPA_192_LENS: [usize; 4] = [55, 29, 64, 20]; // sum=168, tail=24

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

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    let step = scale / 63.0;
    (0..len)
        .map(|i| {
            let v = ((i.wrapping_mul(173) + seed.wrapping_mul(37) + 13) % 127) as i32 - 63;
            (v as f32) * step
        })
        .collect()
}

fn make_typed_tensor(dims: &[usize], dtype: DType, seed: usize, scale: f32) -> Result<TypedTensor> {
    let len: usize = dims.iter().product();
    let t = Tensor::from_vec(dims, det_f32(len, seed, scale))?;
    match dtype {
        DType::F32 => Ok(TypedTensor::F32(t)),
        DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
        _ => Err(fast_audio::Error::Invalid(format!(
            "unsupported bench_b3_cpu float dtype {dtype:?}"
        ))),
    }
}

fn build_cu_seqlens_u32(seg_lens: &[usize], extra_sentinel_slots: usize) -> Result<TypedTensor> {
    let mut vals = Vec::with_capacity(seg_lens.len() + 1 + extra_sentinel_slots);
    let mut acc = 0u32;
    vals.push(0);
    for &l in seg_lens {
        acc += l as u32;
        vals.push(acc);
    }
    for _ in 0..extra_sentinel_slots {
        vals.push(u32::MAX);
    }
    Ok(TypedTensor::U32(U32Tensor::from_vec([vals.len()], vals)?))
}

fn build_bool_mask(b_len: usize, h_len: usize, t_len: usize) -> Result<TypedTensor> {
    let n_kblk = (t_len / 64).max(1);
    let tail_start = t_len.saturating_sub(32);
    let mut data = Vec::with_capacity(b_len * h_len * t_len * t_len);
    for b in 0..b_len {
        for h in 0..h_len {
            let parity = (b + h) % 2;
            for i in 0..t_len {
                let row_all_false = i >= tail_start || (b == 0 && i == 31);
                let diag_blk = i / 64;
                let alt_blk = (diag_blk + 1 + parity) % n_kblk;
                for j in 0..t_len {
                    let keep = if row_all_false {
                        false
                    } else {
                        let bj = j / 64;
                        (bj == diag_blk && j <= i) || (bj == alt_blk && (j % 64) < 32)
                    };
                    data.push(keep);
                }
            }
        }
    }
    Ok(TypedTensor::Bool(BoolTensor::from_vec(
        [b_len, h_len, t_len, t_len],
        data,
    )?))
}

fn build_alibi_bias(h_len: usize, t_len: usize, dtype: DType) -> Result<TypedTensor> {
    let mut data = Vec::with_capacity(h_len * t_len * t_len);
    for h in 0..h_len {
        let slope = 2.0_f64.powf(-8.0 * ((h + 1) as f64) / (h_len as f64)) as f32;
        for i in 0..t_len {
            for j in 0..t_len {
                let dist = i.abs_diff(j) as f32;
                data.push(-slope * dist * 0.05_f32);
            }
        }
    }
    let t = Tensor::from_vec([1, h_len, t_len, t_len], data)?;
    match dtype {
        DType::F32 => Ok(TypedTensor::F32(t)),
        DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
        _ => Err(fast_audio::Error::Invalid("unsupported bias dtype".into())),
    }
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
    flops: u64,
    workspace_bytes: usize,
    extra_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn time_cpu<F: FnMut() -> Result<()>>(
    prep_ms: f64,
    bytes_moved: usize,
    flops: u64,
    workspace_bytes: usize,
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
        flops,
        workspace_bytes,
        extra_bytes,
    })
}

fn format_row(
    name: &str,
    op: &str,
    kind: &str,
    dtype: &str,
    params_json: &str,
    st: &Stats,
) -> String {
    let gbps = if st.bytes_moved > 0 && st.median_us > 0.0 {
        (st.bytes_moved as f64 / 1e9) / (st.median_us / 1e6)
    } else {
        0.0
    };
    let tflops = if st.flops > 0 && st.median_us > 0.0 {
        (st.flops as f64 / 1e12) / (st.median_us / 1e6)
    } else {
        0.0
    };
    format!(
        "{{\"name\":\"{name}\",\"op\":\"{op}\",\"kind\":\"{kind}\",\"dtype\":\"{dtype}\",\"params\":{params_json},\"prep_ms\":{:.4},\"first_call_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"bytes_moved\":{},\"flops\":{},\"gbps\":{:.3},\"tflops\":{:.5},\"workspace_bytes\":{},\"extra_bytes\":{},\"captured\":false}}",
        st.prep_ms,
        st.first_call_us,
        st.median_us,
        st.p95_us,
        st.p99_us,
        st.bytes_moved,
        st.flops,
        gbps,
        tflops,
        st.workspace_bytes,
        st.extra_bytes
    )
}

fn format_usize_slice(vals: &[usize]) -> String {
    let inner = vals
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{inner}]")
}

fn write_f32_array(w: &mut impl Write, vals: &[f32]) -> io::Result<usize> {
    w.write_all(b"[")?;
    let mut nans = 0usize;
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        if v.is_finite() {
            write!(w, "{v:.9e}")?;
        } else {
            nans += 1;
            w.write_all(b"null")?;
        }
    }
    w.write_all(b"]")?;
    Ok(nans)
}

fn write_verify_case(
    w: &mut impl Write,
    first: &mut bool,
    name: &str,
    op: &str,
    dtype: &str,
    params_json: &str,
    tensors: &[(&str, Vec<f32>)],
) -> io::Result<()> {
    if !*first {
        w.write_all(b",")?;
    }
    *first = false;
    write!(
        w,
        "{{\"name\":\"{name}\",\"op\":\"{op}\",\"dtype\":\"{dtype}\",\"params\":{params_json},\"nan_counts\":{{"
    )?;
    for (i, (k, vals)) in tensors.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        let nans = vals.iter().filter(|v| !v.is_finite()).count();
        write!(w, "\"{k}\":{nans}")?;
    }
    w.write_all(b"},\"tensors\":{")?;
    for (i, (k, vals)) in tensors.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "\"{k}\":")?;
        let _ = write_f32_array(w, vals)?;
    }
    w.write_all(b"}}")
}

fn run_verify(cpu: Cpu, out_path: Option<&str>) -> Result<()> {
    let mut writer: Box<dyn Write> = match out_path {
        Some("-") | None => Box::new(BufWriter::new(io::stdout().lock())),
        Some(p) => {
            if let Some(parent) = Path::new(p).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
                }
            }
            let file =
                fs::File::create(p).map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
            Box::new(BufWriter::new(file))
        }
    };

    writer
        .write_all(b"{\"backend\":\"cpu\",\"gpu\":null,\"cases\":[")
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    let mut first = true;

    // 1. rope_halfsplit_yarn_f32
    {
        let (b, t, h, d) = (2usize, 96usize, 4usize, 64usize);
        let pos_offset = 37i32;
        let orig_max = 32usize;
        let factor = 4.0f32;
        let beta_fast = 32.0f32;
        let beta_slow = 1.0f32;
        let base = 10000.0f32;
        let shape = Shape::new([b, t, h, d])?;
        let layout = Layout::contiguous([b, t, h, d])?;
        let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
            .with_layout(RopeLayout::HalfSplit)
            .with_scaling(RopeScaling::Yarn {
                factor,
                original_max_position_embeddings: orig_max,
                beta_fast,
                beta_slow,
                attention_factor: None,
            })?
            .with_dynamic_pos_offset();
        let ctrl = StepControlBlock::new().with_pos_offset(pos_offset);
        let x = make_typed_tensor(&[b, t, h, d], DType::F32, 1, 0.5)?;
        let dy = make_typed_tensor(&[b, t, h, d], DType::F32, 2, 0.5)?;
        let mut out = TypedTensor::zeros(DType::F32, [b, t, h, d])?;
        let mut dx = TypedTensor::zeros(DType::F32, [b, t, h, d])?;
        TypedRopePlan::new(&spec, DType::F32, &layout, &layout)?.run(
            &x.view(&layout)?,
            None,
            None,
            Some(&ctrl),
            &mut out.view_mut(&layout)?,
        )?;
        TypedRopeBackward::new(&spec, DType::F32, &layout, &layout, false, false)?.run(
            &dy.view(&layout)?,
            None,
            None,
            Some(&ctrl),
            &mut dx.view_mut(&layout)?,
            GradientMode::Overwrite,
        )?;
        let params = format!(
            "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"factor\":{factor},\"original_max_position_embeddings\":{orig_max},\"beta_fast\":{beta_fast},\"beta_slow\":{beta_slow},\"pos_offset\":{pos_offset}}}"
        );
        write_verify_case(
            &mut writer,
            &mut first,
            "rope_halfsplit_yarn_f32",
            "rope_halfsplit_yarn",
            "f32",
            &params,
            &[
                ("out", out.to_f32()?.into_vec()),
                ("dx", dx.to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 2 & 3. rope_interleaved_packed_{f32, bf16}
    for (name, dtype_str, dtype) in [
        ("rope_interleaved_packed_f32", "f32", DType::F32),
        ("rope_interleaved_packed_bf16", "bf16", DType::Bf16),
    ] {
        let (b, t, h, d) = (1usize, 128usize, 4usize, 64usize);
        let base = 10000.0f32;
        let segs = &VERIFY_ROPE_128_LENS;
        let max_segs = segs.len() + 2;
        let shape = Shape::new([b, t, h, d])?;
        let layout = Layout::contiguous([b, t, h, d])?;
        let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
            .with_layout(RopeLayout::Interleaved)
            .with_packed_segments(max_segs)?;
        let cu = build_cu_seqlens_u32(segs, 2)?;
        let x = make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?;
        let dy = make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?;
        let mut out = TypedTensor::zeros(dtype, [b, t, h, d])?;
        let mut dx = TypedTensor::zeros(dtype, [b, t, h, d])?;
        TypedRopePlan::new(&spec, dtype, &layout, &layout)?.run(
            &x.view(&layout)?,
            Some(&cu),
            None,
            None,
            &mut out.view_mut(&layout)?,
        )?;
        TypedRopeBackward::new(&spec, dtype, &layout, &layout, true, false)?.run(
            &dy.view(&layout)?,
            Some(&cu),
            None,
            None,
            &mut dx.view_mut(&layout)?,
            GradientMode::Overwrite,
        )?;
        let params = format!(
            "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        write_verify_case(
            &mut writer,
            &mut first,
            name,
            "rope_interleaved_packed",
            dtype_str,
            &params,
            &[
                ("out", out.to_f32()?.into_vec()),
                ("dx", dx.to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 4. sdpa_sliding_window_f32
    {
        let (b, h, t, d, left, right) = (2usize, 2usize, 192usize, 64usize, 48usize, 0usize);
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let out = builder.sdpa_window(q, k, v, None, left, Some(right))?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"left\":{left},\"right\":{right}}}"
        );
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_sliding_window_f32",
            "sdpa_sliding_window",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 5. sdpa_streaming_chunk_f32
    {
        let (b, h, t, d, chunk_size, left_chunks, causal_in_chunk) =
            (2usize, 2usize, 192usize, 64usize, 32usize, 2usize, false);
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let out = builder.sdpa_chunk(q, k, v, None, chunk_size, left_chunks, causal_in_chunk)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"chunk_size\":{chunk_size},\"left_chunks\":{left_chunks},\"causal_in_chunk\":{causal_in_chunk}}}"
        );
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_streaming_chunk_f32",
            "sdpa_streaming_chunk",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 6. sdpa_packed_cu_seqlens_f32
    {
        let (b, h, t, d) = (1usize, 4usize, 192usize, 64usize);
        let segs = &VERIFY_SDPA_192_LENS;
        let cu_t = build_cu_seqlens_u32(segs, 2)?;
        let cu_len = cu_t.shape().dims()[0];
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let cu = builder.u32_input([cu_len])?;
        let out = builder.sdpa_packed(q, k, v, cu, None, true, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(cu, Shared::new(cu_t)?),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true,\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_packed_cu_seqlens_f32",
            "sdpa_packed_cu_seqlens",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 7. sdpa_packed_padded_dense_baseline_f32
    {
        let (b, h, t, d) = (4usize, 2usize, 64usize, 64usize);
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let out = builder.sdpa_window(q, k, v, None, t, Some(0))?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true}}");
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_packed_padded_dense_baseline_f32",
            "sdpa_packed_padded_dense_baseline",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 8. sdpa_bool_mask_f32 (includes both all-false trailing block and single all-false row)
    {
        let (b, h, t, d) = (2usize, 2usize, 128usize, 64usize);
        let mask_t = build_bool_mask(b, h, t)?;
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let mask = builder.mask_input([b, h, t, t])?;
        let out = builder.sdpa_masked(q, k, v, mask, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(mask, Shared::new(mask_t)?),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d}}}");
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_bool_mask_f32",
            "sdpa_bool_mask",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 9. sdpa_additive_bias_f32 (4D ALiBi-style broadcast [1, H, T, T] with differentiable dBias)
    {
        let (b, h, t, d) = (2usize, 2usize, 128usize, 64usize);
        let bias_t = build_alibi_bias(h, t, DType::F32)?;
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let bias = builder.leaf_typed([1, h, t, t], DType::F32, true)?;
        let out = builder.sdpa_masked(q, k, v, bias, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let bt = Shared::new(bias_t)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(bias, bt),
            ],
        )?;
        tape.forward()?;
        tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)?;
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"mask_batch\":1}}");
        write_verify_case(
            &mut writer,
            &mut first,
            "sdpa_additive_bias_f32",
            "sdpa_additive_bias",
            "f32",
            &params,
            &[
                ("out", tape.output(out)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v)?.unwrap().to_f32()?.into_vec()),
                ("dbias", tape.gradient(bias)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    // 10. e2e_packed_rope_sdpa_step_f32
    {
        let (b, h, t, d) = (1usize, 4usize, 192usize, 64usize);
        let base = 10000.0f32;
        let segs = &VERIFY_SDPA_192_LENS;
        let max_segs = segs.len() + 2;
        let cu_t = build_cu_seqlens_u32(segs, 2)?;
        let cu_len = cu_t.shape().dims()[0];
        let rope_spec = RopeSpec::new(&Shape::new([b, h, t, d])?, 2, Some(d), base, 0)?
            .with_layout(RopeLayout::HalfSplit)
            .with_packed_segments(max_segs)?;
        let mut builder = Builder::new()?;
        let q_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let cu = builder.u32_input([cu_len])?;
        let target = builder.leaf_typed([b, h, t, d], DType::F32, false)?;
        let q_rot = builder.rope_with_spec(q_in, rope_spec.clone(), Some(cu), None)?;
        let k_rot = builder.rope_with_spec(k_in, rope_spec, Some(cu), None)?;
        let attn = builder.sdpa_packed(q_rot, k_rot, v_in, cu, None, true, None)?;
        let diff = builder.binary(BinaryOp::Sub, attn, target)?;
        let sq = builder.unary(UnaryOp::Square, diff)?;
        let loss = builder.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = builder.finish(&[loss])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let tt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.4)?)?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q_in, qt),
                Binding::new(k_in, kt),
                Binding::new(v_in, vt),
                Binding::new(cu, Shared::new(cu_t)?),
                Binding::new(target, tt),
            ],
        )?;
        tape.forward()?;
        tape.backward_scalar(GradientMode::Overwrite)?;
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"base\":{base},\"is_causal\":true,\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        write_verify_case(
            &mut writer,
            &mut first,
            "e2e_packed_rope_sdpa_step_f32",
            "e2e_packed_rope_sdpa_step",
            "f32",
            &params,
            &[
                ("loss", tape.output(loss)?.storage().to_f32()?.into_vec()),
                ("dq", tape.gradient(q_in)?.unwrap().to_f32()?.into_vec()),
                ("dk", tape.gradient(k_in)?.unwrap().to_f32()?.into_vec()),
                ("dv", tape.gradient(v_in)?.unwrap().to_f32()?.into_vec()),
            ],
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    }

    writer
        .write_all(b"]}\n")
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    writer
        .flush()
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
    Ok(())
}

fn should_run(selected: &[String], name: &str) -> bool {
    selected.is_empty() || selected.iter().any(|c| c == name)
}

fn sdpa_flops_fwd_bwd(b: usize, h: usize, d: usize, active_pairs_per_head: u64) -> u64 {
    // Forward: Q@K^T (2D) + P@V (2D) = 4D; Backward: Q@K^T + dO@V^T + P^T@dO + dS@K + dS^T@Q = 10D.
    (b as u64) * (h as u64) * active_pairs_per_head * (14 * d as u64)
}

fn main() -> Result<()> {
    let mut warmup: usize = 4;
    let mut iters: usize = 15;
    let mut threads: u16 = 1;
    let mut verify = false;
    let mut verify_out: Option<String> = None;
    let mut cases: Vec<String> = Vec::new();

    let mut args = env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--verify" => {
                verify = true;
                if let Some(next) = args.peek() {
                    if !next.starts_with("--") {
                        verify_out = args.next();
                    }
                }
            }
            "--bench" => {}
            "--warmup" => {
                warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup);
            }
            "--iters" => {
                iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters);
            }
            "--threads" => {
                threads = args.next().and_then(|s| s.parse().ok()).unwrap_or(threads);
            }
            "--case" => {
                if let Some(c) = args.next() {
                    cases.push(c);
                }
            }
            _ => {}
        }
    }

    let cpu = select_cpu(threads)?;
    if verify {
        return run_verify(cpu, verify_out.as_deref());
    }

    let mut rows = Vec::new();

    // 1. rope_halfsplit_yarn_f32: B=4, T=1024, H=8, D=64, YaRN + dynamic StepControlBlock pos_offset
    if should_run(&cases, "rope_halfsplit_yarn_f32") {
        let (b, t, h, d) = (4usize, 1024usize, 8usize, 64usize);
        let pos_offset = 128i32;
        let orig_max = 512usize;
        let factor = 4.0f32;
        let beta_fast = 32.0f32;
        let beta_slow = 1.0f32;
        let base = 10000.0f32;
        let shape = Shape::new([b, t, h, d])?;
        let layout = Layout::contiguous([b, t, h, d])?;
        let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
            .with_layout(RopeLayout::HalfSplit)
            .with_scaling(RopeScaling::Yarn {
                factor,
                original_max_position_embeddings: orig_max,
                beta_fast,
                beta_slow,
                attention_factor: None,
            })?
            .with_dynamic_pos_offset();
        let ctrl = StepControlBlock::new().with_pos_offset(pos_offset);
        let x = make_typed_tensor(&[b, t, h, d], DType::F32, 1, 0.5)?;
        let dy = make_typed_tensor(&[b, t, h, d], DType::F32, 2, 0.5)?;
        let mut y = TypedTensor::zeros(DType::F32, [b, t, h, d])?;
        let mut dx = TypedTensor::zeros(DType::F32, [b, t, h, d])?;
        let t0 = Instant::now();
        let fwd = TypedRopePlan::new(&spec, DType::F32, &layout, &layout)?;
        let bwd = TypedRopeBackward::new(&spec, DType::F32, &layout, &layout, false, false)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let bytes = 4 * b * t * h * d * 4;
        let params = format!(
            "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"factor\":{factor},\"original_max_position_embeddings\":{orig_max},\"beta_fast\":{beta_fast},\"beta_slow\":{beta_slow},\"pos_offset\":{pos_offset}}}"
        );
        rows.push(format_row(
            "rope_halfsplit_yarn_f32",
            "rope_halfsplit_yarn",
            "op",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                bytes,
                0,
                fwd.workspace_bytes() + bwd.workspace_bytes(),
                fwd.host_metadata_bytes() + bwd.host_metadata_bytes(),
                warmup,
                iters,
                || {
                    fwd.run(
                        &x.view(&layout)?,
                        None,
                        None,
                        Some(&ctrl),
                        &mut y.view_mut(&layout)?,
                    )?;
                    bwd.run(
                        &dy.view(&layout)?,
                        None,
                        None,
                        Some(&ctrl),
                        &mut dx.view_mut(&layout)?,
                        GradientMode::Overwrite,
                    )
                },
            )?,
        ));
    }

    // 2 & 3. rope_interleaved_packed_{f32, bf16}: B=1, T=2048, H=8, D=64, 8 utterances + padded tail
    for (name, dtype_str, dtype) in [
        ("rope_interleaved_packed_f32", "f32", DType::F32),
        ("rope_interleaved_packed_bf16", "bf16", DType::Bf16),
    ] {
        if !should_run(&cases, name) {
            continue;
        }
        let (b, t, h, d) = (1usize, 2048usize, 8usize, 64usize);
        let base = 10000.0f32;
        let segs = &PACKED_ROPE_2048_LENS;
        let max_segs = segs.len() + 2;
        let shape = Shape::new([b, t, h, d])?;
        let layout = Layout::contiguous([b, t, h, d])?;
        let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
            .with_layout(RopeLayout::Interleaved)
            .with_packed_segments(max_segs)?;
        let cu = build_cu_seqlens_u32(segs, 2)?;
        let x = make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?;
        let dy = make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?;
        let mut y = TypedTensor::zeros(dtype, [b, t, h, d])?;
        let mut dx = TypedTensor::zeros(dtype, [b, t, h, d])?;
        let t0 = Instant::now();
        let fwd = TypedRopePlan::new(&spec, dtype, &layout, &layout)?;
        let bwd = TypedRopeBackward::new(&spec, dtype, &layout, &layout, true, false)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let bytes = 4 * b * t * h * d * dtype.byte_size();
        let params = format!(
            "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        rows.push(format_row(
            name,
            "rope_interleaved_packed",
            "op",
            dtype_str,
            &params,
            &time_cpu(
                prep_ms,
                bytes,
                0,
                fwd.workspace_bytes() + bwd.workspace_bytes(),
                fwd.host_metadata_bytes() + bwd.host_metadata_bytes(),
                warmup,
                iters,
                || {
                    fwd.run(
                        &x.view(&layout)?,
                        Some(&cu),
                        None,
                        None,
                        &mut y.view_mut(&layout)?,
                    )?;
                    bwd.run(
                        &dy.view(&layout)?,
                        Some(&cu),
                        None,
                        None,
                        &mut dx.view_mut(&layout)?,
                        GradientMode::Overwrite,
                    )
                },
            )?,
        ));
    }

    // 4. sdpa_sliding_window_f32: B=2, H=8, T=1024, D=64, SlidingWindow { left: 128, right: Some(0) }
    if should_run(&cases, "sdpa_sliding_window_f32") {
        let (b, h, t, d, left, right) = (2usize, 8usize, 1024usize, 64usize, 128usize, 0usize);
        let t0 = Instant::now();
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let out = builder.sdpa_window(q, k, v, None, left, Some(right))?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let active_pairs: u64 = (0..t)
            .map(|i| ((i + right).min(t - 1) - i.saturating_sub(left) + 1) as u64)
            .sum();
        let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"left\":{left},\"right\":{right}}}"
        );
        rows.push(format_row(
            "sdpa_sliding_window_f32",
            "sdpa_sliding_window",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 5. sdpa_streaming_chunk_f32: B=2, H=8, T=1024, D=64, chunk=64, left_chunks=2, causal_in_chunk=false
    if should_run(&cases, "sdpa_streaming_chunk_f32") {
        let (b, h, t, d, chunk_size, left_chunks, causal_in_chunk) =
            (2usize, 8usize, 1024usize, 64usize, 64usize, 2usize, false);
        let t0 = Instant::now();
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let out = builder.sdpa_chunk(q, k, v, None, chunk_size, left_chunks, causal_in_chunk)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let active_pairs: u64 = (0..t)
            .map(|i| {
                let c = i / chunk_size;
                let lo = c.saturating_sub(left_chunks) * chunk_size;
                let hi = ((c + 1) * chunk_size).min(t);
                (hi - lo) as u64
            })
            .sum();
        let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"chunk_size\":{chunk_size},\"left_chunks\":{left_chunks},\"causal_in_chunk\":{causal_in_chunk}}}"
        );
        rows.push(format_row(
            "sdpa_streaming_chunk_f32",
            "sdpa_streaming_chunk",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 6. sdpa_packed_cu_seqlens_f32: B=1, H=8, T=1024, D=64, 8 variable-length utterances (avg 112) + padded tail
    if should_run(&cases, "sdpa_packed_cu_seqlens_f32") {
        let (b, h, t, d) = (1usize, 8usize, 1024usize, 64usize);
        let segs = &PACKED_SDPA_1024_LENS;
        let t0 = Instant::now();
        let cu_t = build_cu_seqlens_u32(segs, 2)?;
        let cu_len = cu_t.shape().dims()[0];
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let cu = builder.u32_input([cu_len])?;
        let out = builder.sdpa_packed(q, k, v, cu, None, true, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(cu, Shared::new(cu_t)?),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let active_pairs: u64 = segs.iter().map(|&l| (l * (l + 1) / 2) as u64).sum();
        let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true,\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        rows.push(format_row(
            "sdpa_packed_cu_seqlens_f32",
            "sdpa_packed_cu_seqlens",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 7. sdpa_packed_padded_dense_baseline_f32: same 8 utterances padded to [8, 8, 256, 64] dense causal SDPA
    if should_run(&cases, "sdpa_packed_padded_dense_baseline_f32") {
        let (b, h, t, d) = (8usize, 8usize, 256usize, 64usize);
        let t0 = Instant::now();
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        // Equivalent dense causal mask (0 <= j <= i for all i in 0..256) using the identical tiled MaskedSdpa kernel.
        let out = builder.sdpa_window(q, k, v, None, t, Some(0))?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let active_pairs = (t * (t + 1) / 2) as u64;
        let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true}}");
        rows.push(format_row(
            "sdpa_packed_padded_dense_baseline_f32",
            "sdpa_packed_padded_dense_baseline",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 8. sdpa_bool_mask_f32: B=2, H=8, T=512, D=64, 4D block-sparse BoolMask (with all-false padded rows)
    if should_run(&cases, "sdpa_bool_mask_f32") {
        let (b, h, t, d) = (2usize, 8usize, 512usize, 64usize);
        let t0 = Instant::now();
        let mask_t = build_bool_mask(b, h, t)?;
        let active_total: u64 = match &mask_t {
            TypedTensor::Bool(bt) => bt.data().iter().filter(|&&v| v).count() as u64,
            _ => unreachable!(),
        };
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let mask = builder.mask_input([b, h, t, t])?;
        let out = builder.sdpa_masked(q, k, v, mask, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(mask, Shared::new(mask_t)?),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let flops = active_total * (14 * d as u64);
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d}}}");
        rows.push(format_row(
            "sdpa_bool_mask_f32",
            "sdpa_bool_mask",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 9. sdpa_additive_bias_f32: B=2, H=8, T=512, D=64, 4D ALiBi AdditiveBias with differentiable dBias
    if should_run(&cases, "sdpa_additive_bias_f32") {
        let (b, h, t, d) = (2usize, 8usize, 512usize, 64usize);
        let t0 = Instant::now();
        let bias_t = build_alibi_bias(h, t, DType::F32)?;
        let mut builder = Builder::new()?;
        let q = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let bias = builder.leaf_typed([1, h, t, t], DType::F32, true)?;
        let out = builder.sdpa_masked(q, k, v, bias, None)?;
        let prog = builder.finish(&[out])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let bt = Shared::new(bias_t)?;
        let dy = make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.5)?;
        let out_layout = Layout::contiguous([b, h, t, d])?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q, qt),
                Binding::new(k, kt),
                Binding::new(v, vt),
                Binding::new(bias, bt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let flops = sdpa_flops_fwd_bwd(b, h, d, (t * t) as u64);
        let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"mask_batch\":1}}");
        rows.push(format_row(
            "sdpa_additive_bias_f32",
            "sdpa_additive_bias",
            "sdpa",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward(&[Seed::new(out, &dy, &out_layout)], GradientMode::Overwrite)
                },
            )?,
        ));
    }

    // 10. e2e_packed_rope_sdpa_step_f32: TypedTape step combining packed RoPE + PackedCuSeqlens SDPA fwd+bwd
    if should_run(&cases, "e2e_packed_rope_sdpa_step_f32") {
        let (b, h, t, d) = (1usize, 8usize, 1024usize, 64usize);
        let base = 10000.0f32;
        let segs = &PACKED_SDPA_1024_LENS;
        let max_segs = segs.len() + 2;
        let t0 = Instant::now();
        let cu_t = build_cu_seqlens_u32(segs, 2)?;
        let cu_len = cu_t.shape().dims()[0];
        let rope_spec = RopeSpec::new(&Shape::new([b, h, t, d])?, 2, Some(d), base, 0)?
            .with_layout(RopeLayout::HalfSplit)
            .with_packed_segments(max_segs)?;
        let mut builder = Builder::new()?;
        let q_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let k_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let v_in = builder.leaf_typed([b, h, t, d], DType::F32, true)?;
        let cu = builder.u32_input([cu_len])?;
        let target = builder.leaf_typed([b, h, t, d], DType::F32, false)?;
        let q_rot = builder.rope_with_spec(q_in, rope_spec.clone(), Some(cu), None)?;
        let k_rot = builder.rope_with_spec(k_in, rope_spec, Some(cu), None)?;
        let attn = builder.sdpa_packed(q_rot, k_rot, v_in, cu, None, true, None)?;
        let diff = builder.binary(BinaryOp::Sub, attn, target)?;
        let sq = builder.unary(UnaryOp::Square, diff)?;
        let loss = builder.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
        let prog = builder.finish(&[loss])?;
        let qt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 1, 0.5)?)?;
        let kt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 2, 0.5)?)?;
        let vt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 3, 0.5)?)?;
        let tt = Shared::new(make_typed_tensor(&[b, h, t, d], DType::F32, 4, 0.4)?)?;
        let mut tape = TypedTape::new(
            cpu,
            &prog,
            &[
                Binding::new(q_in, qt),
                Binding::new(k_in, kt),
                Binding::new(v_in, vt),
                Binding::new(cu, Shared::new(cu_t)?),
                Binding::new(target, tt),
            ],
        )?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let res = tape.resources();
        let active_pairs: u64 = segs.iter().map(|&l| (l * (l + 1) / 2) as u64).sum();
        let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
        let params = format!(
            "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"base\":{base},\"is_causal\":true,\"seg_lens\":{}}}",
            format_usize_slice(segs)
        );
        rows.push(format_row(
            "e2e_packed_rope_sdpa_step_f32",
            "e2e_packed_rope_sdpa_step",
            "tape",
            "f32",
            &params,
            &time_cpu(
                prep_ms,
                0,
                flops,
                res.operator_workspace_bytes,
                res.activation_bytes + res.gradient_bytes + res.operator_workspace_bytes,
                warmup,
                iters,
                || {
                    tape.forward()?;
                    tape.backward_scalar(GradientMode::Overwrite)
                },
            )?,
        ));
    }

    println!(
        "{{\"backend\":\"cpu\",\"gpu\":null,\"threads\":{threads},\"cases\":[{}]}}",
        rows.join(",")
    );
    Ok(())
}
