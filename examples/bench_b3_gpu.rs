//! Ticket B3 CUDA benchmark & numerical parity exporter for extended RoPE (HalfSplit/Interleaved,
//! YaRN, packed `cu_seqlens`, dynamic `DeviceStepControlBlock`), block-sparse / masked / packed
//! FlashAttention-2 (`SlidingWindow`, `StreamingChunk`, `PackedCuSeqlens`, 4D `BoolMask`, 4D
//! differentiable `AdditiveBias`), dense causal baseline (`Bf16SdpaPlan`/`F16SdpaPlan`/`SdpaPlan`),
//! and single-CUDA-Graph captured packed RoPE + SDPA `TypedTape` training.
//!
//! CLI protocol (shared with `bench_b3_cpu` and `tools/bench_b3_vs_pytorch.py`):
//!   `cargo run --release --features cuda --example bench_b3_gpu -- --verify [json_path]`
//!   `cargo run --release --features cuda --example bench_b3_gpu -- --bench [--warmup 15] [--iters 50] [--case <name>]...`

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_b3_gpu requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> fast_audio::Result<()> {
    inner::run()
}

#[cfg(feature = "cuda")]
mod inner {
    use fast_audio::{
        Bf16Tensor, BinaryOp, BoolTensor, DType, F16Tensor, GradientMode, Layout, ReduceOp, Result,
        RopeLayout, RopeScaling, RopeSpec, SdpaMask, SdpaSpec, Shape, Shared, StepControlBlock,
        Tensor, TypedTensor, U32Tensor, UnaryOp,
        autograd::{Binding, Builder},
        cuda::{
            Bf16SdpaPlan, Cuda, F16SdpaPlan, MaskedSdpaBackward, MaskedSdpaPlan, TypedRopeBackward,
            TypedRopePlan, TypedTape,
        },
    };
    use std::{
        env, fs,
        io::{self, BufWriter, Write},
        path::Path,
        time::Instant,
    };

    // Packed utterance length schedules (with trailing u32::MAX sentinels for padded slots).
    const PACKED_ROPE_4096_LENS: [usize; 8] = [256, 512, 384, 640, 320, 576, 448, 480]; // sum=3616, tail=480
    const PACKED_SDPA_2048_LENS: [usize; 8] = [480, 128, 288, 96, 384, 160, 192, 64]; // sum=1792, max=480<=512, avg=224, tail=256
    const VERIFY_ROPE_128_LENS: [usize; 4] = [35, 22, 41, 14]; // sum=112, tail=16
    const VERIFY_SDPA_192_LENS: [usize; 4] = [55, 29, 64, 20]; // sum=168, tail=24

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        let step = scale / 63.0;
        (0..len)
            .map(|i| {
                let v = ((i.wrapping_mul(173) + seed.wrapping_mul(37) + 13) % 127) as i32 - 63;
                (v as f32) * step
            })
            .collect()
    }

    fn make_typed_tensor(
        dims: &[usize],
        dtype: DType,
        seed: usize,
        scale: f32,
    ) -> Result<TypedTensor> {
        let len: usize = dims.iter().product();
        let t = Tensor::from_vec(dims, det_f32(len, seed, scale))?;
        match dtype {
            DType::F32 => Ok(TypedTensor::F32(t)),
            DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
            DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_f32(&t)?)),
            _ => Err(fast_audio::Error::Invalid(format!(
                "unsupported bench_b3_gpu float dtype {dtype:?}"
            ))),
        }
    }

    fn build_cu_seqlens_u32(
        seg_lens: &[usize],
        extra_sentinel_slots: usize,
    ) -> Result<TypedTensor> {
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
            DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_f32(&t)?)),
            _ => Err(fast_audio::Error::Invalid("unsupported bias dtype".into())),
        }
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                _ => out.push(ch),
            }
        }
        out
    }

    fn format_usize_slice(vals: &[usize]) -> String {
        let inner = vals
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!("[{inner}]")
    }

    fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    }

    fn sdpa_flops_fwd_bwd(b: usize, h: usize, d: usize, active_pairs_per_head: u64) -> u64 {
        (b as u64) * (h as u64) * active_pairs_per_head * (14 * d as u64)
    }

    struct GpuStats {
        prep_ms: f64,
        first_call_us: f64,
        capture_call_us: f64,
        median_us: f64,
        p95_us: f64,
        p99_us: f64,
        bytes_moved: usize,
        flops: u64,
        workspace_bytes: usize,
        extra_bytes: usize,
        captured: bool,
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_gpu<F: FnMut() -> Result<()>>(
        cuda: &Cuda,
        prep_ms: f64,
        bytes_moved: usize,
        flops: u64,
        workspace_bytes: usize,
        extra_bytes: usize,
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
            flops,
            workspace_bytes,
            extra_bytes,
            captured: false,
        })
    }

    fn format_row(
        name: &str,
        op: &str,
        kind: &str,
        dtype: &str,
        params_json: &str,
        st: &GpuStats,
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
            "{{\"name\":\"{name}\",\"op\":\"{op}\",\"kind\":\"{kind}\",\"dtype\":\"{dtype}\",\"params\":{params_json},\"prep_ms\":{:.4},\"first_call_us\":{:.3},\"capture_call_us\":{:.3},\"median_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"bytes_moved\":{},\"flops\":{},\"gbps\":{:.3},\"tflops\":{:.5},\"workspace_bytes\":{},\"extra_bytes\":{},\"captured\":{}}}",
            st.prep_ms,
            st.first_call_us,
            st.capture_call_us,
            st.median_us,
            st.p95_us,
            st.p99_us,
            st.bytes_moved,
            st.flops,
            gbps,
            tflops,
            st.workspace_bytes,
            st.extra_bytes,
            st.captured
        )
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

    fn should_run(selected: &[String], name: &str) -> bool {
        selected.is_empty() || selected.iter().any(|c| c == name)
    }

    fn dtypes_bf16_f32(supports_bf16: bool) -> Vec<(&'static str, DType)> {
        let mut v = Vec::new();
        if supports_bf16 {
            v.push(("bf16", DType::Bf16));
        }
        v.push(("f32", DType::F32));
        v
    }

    fn dtypes_bf16_fp16_f32(supports_bf16: bool) -> Vec<(&'static str, DType)> {
        let mut v = Vec::new();
        if supports_bf16 {
            v.push(("bf16", DType::Bf16));
        }
        v.push(("fp16", DType::F16));
        v.push(("f32", DType::F32));
        v
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_masked_sdpa(
        cuda: &Cuda,
        writer: &mut impl Write,
        first: &mut bool,
        name: &str,
        op: &str,
        dtype_str: &str,
        dtype: DType,
        spec: SdpaSpec,
        mask_h: Option<TypedTensor>,
        params: &str,
    ) -> Result<()> {
        let (b, h, t, d) = (
            spec.batch(),
            spec.num_heads(),
            spec.seq_q(),
            spec.head_dim(),
        );
        let layout = Layout::contiguous([b, h, t, d])?;
        let q = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 1, 0.5)?)?;
        let k = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 2, 0.5)?)?;
        let v = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 3, 0.5)?)?;
        let dy = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 4, 0.5)?)?;
        let mask_d = mask_h.as_ref().map(|m| cuda.upload_typed(m)).transpose()?;
        let mut o = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut lse = cuda.zeros([b * h, t])?;
        let mut dq = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dk = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dv = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dbias = match spec.mask() {
            SdpaMask::AdditiveBias { bias_dtype, .. } => {
                let m = mask_h.as_ref().unwrap();
                Some(cuda.zeros_typed(bias_dtype, m.shape().dims())?)
            }
            _ => None,
        };
        let fwd = MaskedSdpaPlan::new(cuda, dtype, spec, &layout, &layout, &layout, &layout)?;
        let mut bwd =
            MaskedSdpaBackward::new_all(cuda, dtype, spec, &layout, &layout, &layout, &layout)?;
        fwd.run_saving_lse_with_tile_state(
            &q.view(&layout)?,
            &k.view(&layout)?,
            &v.view(&layout)?,
            mask_d.as_ref(),
            None,
            &mut o.view_mut(&layout)?,
            &mut lse,
            bwd.bool_tile_state_mut(),
        )?;
        {
            let mut dq_v = dq.view_mut(&layout)?;
            let mut dk_v = dk.view_mut(&layout)?;
            let mut dv_v = dv.view_mut(&layout)?;
            let ts_valid = bwd.has_bool_tile_state();
            bwd.run_all_with_tile_state(
                &q.view(&layout)?,
                &k.view(&layout)?,
                Some(&v.view(&layout)?),
                Some(&o.view(&layout)?),
                Some(&lse),
                mask_d.as_ref(),
                None,
                &dy.view(&layout)?,
                Some(&mut dq_v),
                Some(&mut dk_v),
                Some(&mut dv_v),
                dbias.as_mut(),
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                ts_valid,
            )?;
        }
        cuda.synchronize()?;
        let mut tensors = vec![
            ("out", cuda.download_typed(&o)?.to_f32()?.into_vec()),
            ("dq", cuda.download_typed(&dq)?.to_f32()?.into_vec()),
            ("dk", cuda.download_typed(&dk)?.to_f32()?.into_vec()),
            ("dv", cuda.download_typed(&dv)?.to_f32()?.into_vec()),
        ];
        if let Some(ref db) = dbias {
            tensors.push(("dbias", cuda.download_typed(db)?.to_f32()?.into_vec()));
        }
        write_verify_case(writer, first, name, op, dtype_str, params, &tensors)
            .map_err(|e| fast_audio::Error::Invalid(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    fn bench_masked_sdpa(
        cuda: &Cuda,
        name: &str,
        op: &str,
        dtype_str: &str,
        dtype: DType,
        spec: SdpaSpec,
        mask_h: Option<TypedTensor>,
        flops: u64,
        params: &str,
        warmup: usize,
        iters: usize,
    ) -> Result<String> {
        let (b, h, t, d) = (
            spec.batch(),
            spec.num_heads(),
            spec.seq_q(),
            spec.head_dim(),
        );
        let layout = Layout::contiguous([b, h, t, d])?;
        let q = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 1, 0.5)?)?;
        let k = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 2, 0.5)?)?;
        let v = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 3, 0.5)?)?;
        let dy = cuda.upload_typed(&make_typed_tensor(&[b, h, t, d], dtype, 4, 0.5)?)?;
        let mask_d = mask_h.as_ref().map(|m| cuda.upload_typed(m)).transpose()?;
        let mut o = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut lse = cuda.zeros([b * h, t])?;
        let mut dq = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dk = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dv = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dbias = match spec.mask() {
            SdpaMask::AdditiveBias { bias_dtype, .. } => {
                let m = mask_h.as_ref().unwrap();
                Some(cuda.zeros_typed(bias_dtype, m.shape().dims())?)
            }
            _ => None,
        };
        let t0 = Instant::now();
        let fwd = MaskedSdpaPlan::new(cuda, dtype, spec, &layout, &layout, &layout, &layout)?;
        let mut bwd =
            MaskedSdpaBackward::new_all(cuda, dtype, spec, &layout, &layout, &layout, &layout)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ws = fwd.workspace_bytes() + bwd.workspace_bytes() + b * h * t * 4;
        let extra = mask_d.as_ref().map_or(0, |m| m.byte_len());
        let stats = measure_gpu(cuda, prep_ms, 0, flops, ws, extra, warmup, iters, || {
            fwd.run_saving_lse_with_tile_state(
                &q.view(&layout)?,
                &k.view(&layout)?,
                &v.view(&layout)?,
                mask_d.as_ref(),
                None,
                &mut o.view_mut(&layout)?,
                &mut lse,
                bwd.bool_tile_state_mut(),
            )?;
            let mut dq_v = dq.view_mut(&layout)?;
            let mut dk_v = dk.view_mut(&layout)?;
            let mut dv_v = dv.view_mut(&layout)?;
            let ts_valid = bwd.has_bool_tile_state();
            bwd.run_all_with_tile_state(
                &q.view(&layout)?,
                &k.view(&layout)?,
                Some(&v.view(&layout)?),
                Some(&o.view(&layout)?),
                Some(&lse),
                mask_d.as_ref(),
                None,
                &dy.view(&layout)?,
                Some(&mut dq_v),
                Some(&mut dk_v),
                Some(&mut dv_v),
                dbias.as_mut(),
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                GradientMode::Overwrite,
                ts_valid,
            )
        })?;
        Ok(format_row(name, op, "sdpa", dtype_str, params, &stats))
    }

    // ========================================================================
    // --verify: numerical parity exporter matching tools/bench_b3_vs_pytorch.py
    // ========================================================================

    fn run_verify(cuda: &Cuda, gpu_name: &str, out_path: Option<&str>) -> Result<()> {
        let supports_bf16 = cuda.supports_bf16_tensor_cores();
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

        let gpu_esc = json_escape(gpu_name);
        write!(
            writer,
            "{{\"backend\":\"cuda\",\"gpu\":\"{gpu_esc}\",\"cases\":["
        )
        .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
        let mut first = true;

        // 1. rope_halfsplit_yarn_{bf16, f32}
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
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
            let ctrl = cuda
                .upload_step_control_block(&StepControlBlock::new().with_pos_offset(pos_offset))?;
            let x = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?)?;
            let dy = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?)?;
            let mut out = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let mut dx = cuda.zeros_typed(dtype, [b, t, h, d])?;
            TypedRopePlan::new(cuda, dtype, &spec, &layout, &layout)?.run_with_ctrl(
                &x.view(&layout)?,
                None,
                None,
                Some(&ctrl),
                &mut out.view_mut(&layout)?,
            )?;
            TypedRopeBackward::new(cuda, dtype, &spec, &layout, &layout)?.run_with_ctrl(
                &dy.view(&layout)?,
                None,
                None,
                Some(&ctrl),
                &mut dx.view_mut(&layout)?,
                GradientMode::Overwrite,
            )?;
            cuda.synchronize()?;
            let params = format!(
                "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"factor\":{factor},\"original_max_position_embeddings\":{orig_max},\"beta_fast\":{beta_fast},\"beta_slow\":{beta_slow},\"pos_offset\":{pos_offset}}}"
            );
            write_verify_case(
                &mut writer,
                &mut first,
                &format!("rope_halfsplit_yarn_{dtype_str}"),
                "rope_halfsplit_yarn",
                dtype_str,
                &params,
                &[
                    ("out", cuda.download_typed(&out)?.to_f32()?.into_vec()),
                    ("dx", cuda.download_typed(&dx)?.to_f32()?.into_vec()),
                ],
            )
            .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
        }

        // 2. rope_interleaved_packed_{bf16, fp16, f32}
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let (b, t, h, d) = (1usize, 128usize, 4usize, 64usize);
            let base = 10000.0f32;
            let segs = &VERIFY_ROPE_128_LENS;
            let max_segs = segs.len() + 2;
            let shape = Shape::new([b, t, h, d])?;
            let layout = Layout::contiguous([b, t, h, d])?;
            let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
                .with_layout(RopeLayout::Interleaved)
                .with_packed_segments(max_segs)?;
            let cu = cuda.upload_typed(&build_cu_seqlens_u32(segs, 2)?)?;
            let x = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?)?;
            let dy = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?)?;
            let mut out = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let mut dx = cuda.zeros_typed(dtype, [b, t, h, d])?;
            TypedRopePlan::new(cuda, dtype, &spec, &layout, &layout)?.run(
                &x.view(&layout)?,
                Some(&cu),
                None,
                &mut out.view_mut(&layout)?,
            )?;
            TypedRopeBackward::new(cuda, dtype, &spec, &layout, &layout)?.run(
                &dy.view(&layout)?,
                Some(&cu),
                None,
                &mut dx.view_mut(&layout)?,
                GradientMode::Overwrite,
            )?;
            cuda.synchronize()?;
            let params = format!(
                "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            write_verify_case(
                &mut writer,
                &mut first,
                &format!("rope_interleaved_packed_{dtype_str}"),
                "rope_interleaved_packed",
                dtype_str,
                &params,
                &[
                    ("out", cuda.download_typed(&out)?.to_f32()?.into_vec()),
                    ("dx", cuda.download_typed(&dx)?.to_f32()?.into_vec()),
                ],
            )
            .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
        }

        // 3. sdpa_sliding_window_{bf16, fp16, f32}
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let (b, h, t, d, left, right) = (2usize, 2usize, 192usize, 64usize, 48usize, 0usize);
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::SlidingWindow {
                    left,
                    right: Some(right),
                },
            )?;
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"left\":{left},\"right\":{right}}}"
            );
            verify_masked_sdpa(
                cuda,
                &mut writer,
                &mut first,
                &format!("sdpa_sliding_window_{dtype_str}"),
                "sdpa_sliding_window",
                dtype_str,
                dtype,
                spec,
                None,
                &params,
            )?;
        }

        // 4. sdpa_streaming_chunk_{bf16, fp16, f32}
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let (b, h, t, d, chunk_size, left_chunks, causal_in_chunk) =
                (2usize, 2usize, 192usize, 64usize, 32usize, 2usize, false);
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::StreamingChunk {
                    chunk_size,
                    left_chunks,
                    causal_in_chunk,
                },
            )?;
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"chunk_size\":{chunk_size},\"left_chunks\":{left_chunks},\"causal_in_chunk\":{causal_in_chunk}}}"
            );
            verify_masked_sdpa(
                cuda,
                &mut writer,
                &mut first,
                &format!("sdpa_streaming_chunk_{dtype_str}"),
                "sdpa_streaming_chunk",
                dtype_str,
                dtype,
                spec,
                None,
                &params,
            )?;
        }

        // 5. sdpa_packed_cu_seqlens_{bf16, fp16, f32}
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let (b, h, t, d) = (1usize, 4usize, 192usize, 64usize);
            let segs = &VERIFY_SDPA_192_LENS;
            let cu_h = build_cu_seqlens_u32(segs, 2)?;
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::PackedCuSeqlens {
                    max_segments: segs.len() + 2,
                    is_causal: true,
                    window_left: None,
                },
            )?;
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true,\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            verify_masked_sdpa(
                cuda,
                &mut writer,
                &mut first,
                &format!("sdpa_packed_cu_seqlens_{dtype_str}"),
                "sdpa_packed_cu_seqlens",
                dtype_str,
                dtype,
                spec,
                Some(cu_h),
                &params,
            )?;
        }

        // 6. sdpa_packed_padded_dense_baseline_{bf16, fp16, f32} via Bf16SdpaPlan / F16SdpaPlan / SdpaPlan
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let (b, h, t, d) = (4usize, 2usize, 64usize, 64usize);
            let spec = SdpaSpec::new(b, h, h, t, t, d, None, true)?;
            let q_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 1, 0.5))?;
            let k_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 2, 0.5))?;
            let v_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 3, 0.5))?;
            let dy_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4, 0.5))?;
            let (o_v, dq_v, dk_v, dv_v) = match dtype {
                DType::Bf16 => {
                    let q = cuda.upload_bf16(&Bf16Tensor::from_f32(&q_f)?)?;
                    let k = cuda.upload_bf16(&Bf16Tensor::from_f32(&k_f)?)?;
                    let v = cuda.upload_bf16(&Bf16Tensor::from_f32(&v_f)?)?;
                    let dy = cuda.upload_bf16(&Bf16Tensor::from_f32(&dy_f)?)?;
                    let mut o = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dq = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dk = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dv = cuda.zeros_bf16([b, h, t, d])?;
                    let mut plan = Bf16SdpaPlan::new(cuda, spec)?;
                    plan.forward(&q, &k, &v, &mut o)?;
                    plan.backward(
                        &q,
                        &k,
                        &v,
                        &o,
                        &dy,
                        &mut dq,
                        &mut dk,
                        &mut dv,
                        GradientMode::Overwrite,
                    )?;
                    cuda.synchronize()?;
                    (
                        cuda.download_bf16(&o)?.to_f32()?.into_vec(),
                        cuda.download_bf16(&dq)?.to_f32()?.into_vec(),
                        cuda.download_bf16(&dk)?.to_f32()?.into_vec(),
                        cuda.download_bf16(&dv)?.to_f32()?.into_vec(),
                    )
                }
                DType::F16 => {
                    let q = cuda.upload_f16(&F16Tensor::from_f32(&q_f)?)?;
                    let k = cuda.upload_f16(&F16Tensor::from_f32(&k_f)?)?;
                    let v = cuda.upload_f16(&F16Tensor::from_f32(&v_f)?)?;
                    let dy = cuda.upload_f16(&F16Tensor::from_f32(&dy_f)?)?;
                    let mut o = cuda.zeros_f16([b, h, t, d])?;
                    let mut dq = cuda.zeros_f16([b, h, t, d])?;
                    let mut dk = cuda.zeros_f16([b, h, t, d])?;
                    let mut dv = cuda.zeros_f16([b, h, t, d])?;
                    let mut plan = F16SdpaPlan::new(cuda, spec)?;
                    plan.forward(&q, &k, &v, &mut o)?;
                    plan.backward(
                        &q,
                        &k,
                        &v,
                        &o,
                        &dy,
                        &mut dq,
                        &mut dk,
                        &mut dv,
                        GradientMode::Overwrite,
                    )?;
                    cuda.synchronize()?;
                    (
                        cuda.download_f16(&o)?.to_f32()?.into_vec(),
                        cuda.download_f16(&dq)?.to_f32()?.into_vec(),
                        cuda.download_f16(&dk)?.to_f32()?.into_vec(),
                        cuda.download_f16(&dv)?.to_f32()?.into_vec(),
                    )
                }
                DType::F32 => {
                    let params =
                        format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true}}");
                    verify_masked_sdpa(
                        cuda,
                        &mut writer,
                        &mut first,
                        &format!("sdpa_packed_padded_dense_baseline_{dtype_str}"),
                        "sdpa_packed_padded_dense_baseline",
                        dtype_str,
                        dtype,
                        spec,
                        None,
                        &params,
                    )?;
                    continue;
                }
                _ => unreachable!(),
            };
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true}}");
            write_verify_case(
                &mut writer,
                &mut first,
                &format!("sdpa_packed_padded_dense_baseline_{dtype_str}"),
                "sdpa_packed_padded_dense_baseline",
                dtype_str,
                &params,
                &[("out", o_v), ("dq", dq_v), ("dk", dk_v), ("dv", dv_v)],
            )
            .map_err(|e| fast_audio::Error::Invalid(e.to_string()))?;
        }

        // 7. sdpa_bool_mask_{bf16, f32}
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let (b, h, t, d) = (2usize, 2usize, 128usize, 64usize);
            let mask_h = build_bool_mask(b, h, t)?;
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::BoolMask {
                    mask_batch: b,
                    mask_heads: h,
                },
            )?;
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d}}}");
            verify_masked_sdpa(
                cuda,
                &mut writer,
                &mut first,
                &format!("sdpa_bool_mask_{dtype_str}"),
                "sdpa_bool_mask",
                dtype_str,
                dtype,
                spec,
                Some(mask_h),
                &params,
            )?;
        }

        // 8. sdpa_additive_bias_{bf16, f32}
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let (b, h, t, d) = (2usize, 2usize, 128usize, 64usize);
            let bias_h = build_alibi_bias(h, t, dtype)?;
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::AdditiveBias {
                    mask_batch: 1,
                    mask_heads: h,
                    bias_dtype: dtype,
                },
            )?;
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"mask_batch\":1}}");
            verify_masked_sdpa(
                cuda,
                &mut writer,
                &mut first,
                &format!("sdpa_additive_bias_{dtype_str}"),
                "sdpa_additive_bias",
                dtype_str,
                dtype,
                spec,
                Some(bias_h),
                &params,
            )?;
        }

        // 9. e2e_packed_rope_sdpa_step_{bf16, f32}
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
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
            let q_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let k_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let v_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let cu = builder.u32_input([cu_len])?;
            let target = builder.leaf_typed([b, h, t, d], dtype, false)?;
            let q_rot = builder.rope_with_spec(q_in, rope_spec.clone(), Some(cu), None)?;
            let k_rot = builder.rope_with_spec(k_in, rope_spec, Some(cu), None)?;
            let attn = builder.sdpa_packed(q_rot, k_rot, v_in, cu, None, true, None)?;
            let diff = builder.binary(BinaryOp::Sub, attn, target)?;
            let sq = builder.unary(UnaryOp::Square, diff)?;
            let sq_f32 = if dtype == DType::F32 {
                sq
            } else {
                builder.cast(sq, DType::F32)?
            };
            let loss = builder.reduce(ReduceOp::Mean, sq_f32, &[0, 1, 2, 3], false)?;
            let prog = builder.finish(&[loss])?;

            let mut tape = TypedTape::new(
                cuda,
                &prog,
                &[
                    Binding::new(
                        q_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            1,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(
                        k_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            2,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(
                        v_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            3,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(cu, Shared::new(cuda.upload_typed(&cu_t)?)?),
                    Binding::new(
                        target,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            4,
                            0.4,
                        )?)?)?,
                    ),
                ],
            )?;
            tape.forward()?;
            tape.backward_scalar(GradientMode::Overwrite)?;
            cuda.synchronize()?;
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"base\":{base},\"is_causal\":true,\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            write_verify_case(
                &mut writer,
                &mut first,
                &format!("e2e_packed_rope_sdpa_step_{dtype_str}"),
                "e2e_packed_rope_sdpa_step",
                dtype_str,
                &params,
                &[
                    (
                        "loss",
                        cuda.download_typed(tape.output(loss)?.storage())?
                            .to_f32()?
                            .into_vec(),
                    ),
                    (
                        "dq",
                        cuda.download_typed(tape.gradient(q_in)?.unwrap())?
                            .to_f32()?
                            .into_vec(),
                    ),
                    (
                        "dk",
                        cuda.download_typed(tape.gradient(k_in)?.unwrap())?
                            .to_f32()?
                            .into_vec(),
                    ),
                    (
                        "dv",
                        cuda.download_typed(tape.gradient(v_in)?.unwrap())?
                            .to_f32()?
                            .into_vec(),
                    ),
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

    // ========================================================================
    // --bench: CUDA Event-timed GPU benchmark suite
    // ========================================================================

    pub fn run() -> Result<()> {
        let mut warmup: usize = 15;
        let mut iters: usize = 50;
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
                "--case" => {
                    if let Some(c) = args.next() {
                        cases.push(c);
                    }
                }
                _ => {}
            }
        }

        let cuda = Cuda::new(0)?;
        let gpu_name = cuda.device_name()?;
        let supports_bf16 = cuda.supports_bf16_tensor_cores();
        if verify {
            return run_verify(&cuda, &gpu_name, verify_out.as_deref());
        }

        let mut rows = Vec::new();

        // 1. rope_halfsplit_yarn_{bf16, f32}: B=8, T=2048, H=16, D=64, YaRN + DeviceStepControlBlock pos_offset
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let name = format!("rope_halfsplit_yarn_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, t, h, d) = (8usize, 2048usize, 16usize, 64usize);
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
            let ctrl = cuda
                .upload_step_control_block(&StepControlBlock::new().with_pos_offset(pos_offset))?;
            let x = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?)?;
            let dy = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?)?;
            let mut y = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let mut dx = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let t0 = Instant::now();
            let fwd = TypedRopePlan::new(&cuda, dtype, &spec, &layout, &layout)?;
            let bwd = TypedRopeBackward::new(&cuda, dtype, &spec, &layout, &layout)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let bytes = 4 * b * t * h * d * dtype.byte_size();
            let params = format!(
                "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"factor\":{factor},\"original_max_position_embeddings\":{orig_max},\"beta_fast\":{beta_fast},\"beta_slow\":{beta_slow},\"pos_offset\":{pos_offset}}}"
            );
            rows.push(format_row(
                &name,
                "rope_halfsplit_yarn",
                "op",
                dtype_str,
                &params,
                &measure_gpu(
                    &cuda,
                    prep_ms,
                    bytes,
                    0,
                    fwd.workspace_bytes() + bwd.workspace_bytes(),
                    fwd.host_metadata_bytes() + bwd.host_metadata_bytes(),
                    warmup,
                    iters,
                    || {
                        fwd.run_with_ctrl(
                            &x.view(&layout)?,
                            None,
                            None,
                            Some(&ctrl),
                            &mut y.view_mut(&layout)?,
                        )?;
                        bwd.run_with_ctrl(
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

        // 2. rope_interleaved_packed_{bf16, fp16, f32}: B=1, T=4096, H=16, D=64, 8 segments + padded tail
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let name = format!("rope_interleaved_packed_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, t, h, d) = (1usize, 4096usize, 16usize, 64usize);
            let base = 10000.0f32;
            let segs = &PACKED_ROPE_4096_LENS;
            let max_segs = segs.len() + 2;
            let shape = Shape::new([b, t, h, d])?;
            let layout = Layout::contiguous([b, t, h, d])?;
            let spec = RopeSpec::new(&shape, 1, Some(d), base, 0)?
                .with_layout(RopeLayout::Interleaved)
                .with_packed_segments(max_segs)?;
            let cu = cuda.upload_typed(&build_cu_seqlens_u32(segs, 2)?)?;
            let x = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 1, 0.5)?)?;
            let dy = cuda.upload_typed(&make_typed_tensor(&[b, t, h, d], dtype, 2, 0.5)?)?;
            let mut y = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let mut dx = cuda.zeros_typed(dtype, [b, t, h, d])?;
            let t0 = Instant::now();
            let fwd = TypedRopePlan::new(&cuda, dtype, &spec, &layout, &layout)?;
            let bwd = TypedRopeBackward::new(&cuda, dtype, &spec, &layout, &layout)?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
            let bytes = 4 * b * t * h * d * dtype.byte_size();
            let params = format!(
                "{{\"B\":{b},\"T\":{t},\"H\":{h},\"D\":{d},\"seq_axis\":1,\"base\":{base},\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            rows.push(format_row(
                &name,
                "rope_interleaved_packed",
                "op",
                dtype_str,
                &params,
                &measure_gpu(
                    &cuda,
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
                            &mut y.view_mut(&layout)?,
                        )?;
                        bwd.run(
                            &dy.view(&layout)?,
                            Some(&cu),
                            None,
                            &mut dx.view_mut(&layout)?,
                            GradientMode::Overwrite,
                        )
                    },
                )?,
            ));
        }

        // 3. sdpa_sliding_window_{bf16, fp16, f32}: B=4, H=16, T=2048, D=64, left=128, right=Some(0)
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let name = format!("sdpa_sliding_window_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d, left, right) = (4usize, 16usize, 2048usize, 64usize, 128usize, 0usize);
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::SlidingWindow {
                    left,
                    right: Some(right),
                },
            )?;
            let active_pairs: u64 = (0..t)
                .map(|i| ((i + right).min(t - 1) - i.saturating_sub(left) + 1) as u64)
                .sum();
            let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"left\":{left},\"right\":{right}}}"
            );
            rows.push(bench_masked_sdpa(
                &cuda,
                &name,
                "sdpa_sliding_window",
                dtype_str,
                dtype,
                spec,
                None,
                flops,
                &params,
                warmup,
                iters,
            )?);
        }

        // 4. sdpa_streaming_chunk_{bf16, fp16, f32}: B=4, H=16, T=2048, D=64, chunk=64, left_chunks=2, causal_in_chunk=false
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let name = format!("sdpa_streaming_chunk_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d, chunk_size, left_chunks, causal_in_chunk) =
                (4usize, 16usize, 2048usize, 64usize, 64usize, 2usize, false);
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::StreamingChunk {
                    chunk_size,
                    left_chunks,
                    causal_in_chunk,
                },
            )?;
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
            rows.push(bench_masked_sdpa(
                &cuda,
                &name,
                "sdpa_streaming_chunk",
                dtype_str,
                dtype,
                spec,
                None,
                flops,
                &params,
                warmup,
                iters,
            )?);
        }

        // 5. sdpa_packed_cu_seqlens_{bf16, fp16, f32}: B=1, H=16, T=2048, D=64, 8 utterances (sum=1792, avg=224, tail=256)
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let name = format!("sdpa_packed_cu_seqlens_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d) = (1usize, 16usize, 2048usize, 64usize);
            let segs = &PACKED_SDPA_2048_LENS;
            let cu_h = build_cu_seqlens_u32(segs, 2)?;
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::PackedCuSeqlens {
                    max_segments: segs.len() + 2,
                    is_causal: true,
                    window_left: None,
                },
            )?;
            let active_pairs: u64 = segs.iter().map(|&l| (l * (l + 1) / 2) as u64).sum();
            let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true,\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            rows.push(bench_masked_sdpa(
                &cuda,
                &name,
                "sdpa_packed_cu_seqlens",
                dtype_str,
                dtype,
                spec,
                Some(cu_h),
                flops,
                &params,
                warmup,
                iters,
            )?);
        }

        // 6. sdpa_packed_padded_dense_baseline_{bf16, fp16, f32}: [8, 16, 512, 64] dense causal SDPA via Bf16SdpaPlan/F16SdpaPlan/SdpaPlan
        for (dtype_str, dtype) in dtypes_bf16_fp16_f32(supports_bf16) {
            let name = format!("sdpa_packed_padded_dense_baseline_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d) = (8usize, 16usize, 512usize, 64usize);
            let spec = SdpaSpec::new(b, h, h, t, t, d, None, true)?;
            let active_pairs = (t * (t + 1) / 2) as u64;
            let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"is_causal\":true}}");
            let q_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 1, 0.5))?;
            let k_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 2, 0.5))?;
            let v_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 3, 0.5))?;
            let dy_f = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4, 0.5))?;
            let stats = match dtype {
                DType::Bf16 => {
                    let q = cuda.upload_bf16(&Bf16Tensor::from_f32(&q_f)?)?;
                    let k = cuda.upload_bf16(&Bf16Tensor::from_f32(&k_f)?)?;
                    let v = cuda.upload_bf16(&Bf16Tensor::from_f32(&v_f)?)?;
                    let dy = cuda.upload_bf16(&Bf16Tensor::from_f32(&dy_f)?)?;
                    let mut o = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dq = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dk = cuda.zeros_bf16([b, h, t, d])?;
                    let mut dv = cuda.zeros_bf16([b, h, t, d])?;
                    let t0 = Instant::now();
                    let mut plan = Bf16SdpaPlan::new(&cuda, spec)?;
                    let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let ws = plan.workspace_bytes();
                    measure_gpu(&cuda, prep_ms, 0, flops, ws, 0, warmup, iters, || {
                        plan.forward(&q, &k, &v, &mut o)?;
                        plan.backward(
                            &q,
                            &k,
                            &v,
                            &o,
                            &dy,
                            &mut dq,
                            &mut dk,
                            &mut dv,
                            GradientMode::Overwrite,
                        )
                    })?
                }
                DType::F16 => {
                    let q = cuda.upload_f16(&F16Tensor::from_f32(&q_f)?)?;
                    let k = cuda.upload_f16(&F16Tensor::from_f32(&k_f)?)?;
                    let v = cuda.upload_f16(&F16Tensor::from_f32(&v_f)?)?;
                    let dy = cuda.upload_f16(&F16Tensor::from_f32(&dy_f)?)?;
                    let mut o = cuda.zeros_f16([b, h, t, d])?;
                    let mut dq = cuda.zeros_f16([b, h, t, d])?;
                    let mut dk = cuda.zeros_f16([b, h, t, d])?;
                    let mut dv = cuda.zeros_f16([b, h, t, d])?;
                    let t0 = Instant::now();
                    let mut plan = F16SdpaPlan::new(&cuda, spec)?;
                    let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let ws = plan.workspace_bytes();
                    measure_gpu(&cuda, prep_ms, 0, flops, ws, 0, warmup, iters, || {
                        plan.forward(&q, &k, &v, &mut o)?;
                        plan.backward(
                            &q,
                            &k,
                            &v,
                            &o,
                            &dy,
                            &mut dq,
                            &mut dk,
                            &mut dv,
                            GradientMode::Overwrite,
                        )
                    })?
                }
                DType::F32 => {
                    rows.push(bench_masked_sdpa(
                        &cuda,
                        &name,
                        "sdpa_packed_padded_dense_baseline",
                        dtype_str,
                        dtype,
                        spec,
                        None,
                        flops,
                        &params,
                        warmup,
                        iters,
                    )?);
                    continue;
                }
                _ => unreachable!(),
            };
            rows.push(format_row(
                &name,
                "sdpa_packed_padded_dense_baseline",
                "sdpa",
                dtype_str,
                &params,
                &stats,
            ));
        }

        // 7. sdpa_bool_mask_{bf16, f32}: B=4, H=16, T=1024, D=64, 4D sparse BoolMask with all-false padded tail rows
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let name = format!("sdpa_bool_mask_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d) = (4usize, 16usize, 1024usize, 64usize);
            let mask_h = build_bool_mask(b, h, t)?;
            let active_total: u64 = match &mask_h {
                TypedTensor::Bool(bt) => bt.data().iter().filter(|&&v| v).count() as u64,
                _ => unreachable!(),
            };
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::BoolMask {
                    mask_batch: b,
                    mask_heads: h,
                },
            )?;
            let flops = active_total * (14 * d as u64);
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d}}}");
            rows.push(bench_masked_sdpa(
                &cuda,
                &name,
                "sdpa_bool_mask",
                dtype_str,
                dtype,
                spec,
                Some(mask_h),
                flops,
                &params,
                warmup,
                iters,
            )?);
        }

        // 8. sdpa_additive_bias_{bf16, f32}: B=4, H=16, T=1024, D=64, 4D ALiBi AdditiveBias + differentiable dBias
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let name = format!("sdpa_additive_bias_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d) = (4usize, 16usize, 1024usize, 64usize);
            let bias_h = build_alibi_bias(h, t, dtype)?;
            let spec = SdpaSpec::new_masked(
                b,
                h,
                h,
                t,
                t,
                d,
                None,
                SdpaMask::AdditiveBias {
                    mask_batch: 1,
                    mask_heads: h,
                    bias_dtype: dtype,
                },
            )?;
            let flops = sdpa_flops_fwd_bwd(b, h, d, (t * t) as u64);
            let params = format!("{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"mask_batch\":1}}");
            rows.push(bench_masked_sdpa(
                &cuda,
                &name,
                "sdpa_additive_bias",
                dtype_str,
                dtype,
                spec,
                Some(bias_h),
                flops,
                &params,
                warmup,
                iters,
            )?);
        }

        // 9. e2e_packed_rope_sdpa_step_{bf16, f32}: single-CUDA-Graph captured TypedTape step
        for (dtype_str, dtype) in dtypes_bf16_f32(supports_bf16) {
            let name = format!("e2e_packed_rope_sdpa_step_{dtype_str}");
            if !should_run(&cases, &name) {
                continue;
            }
            let (b, h, t, d) = (1usize, 16usize, 2048usize, 64usize);
            let base = 10000.0f32;
            let segs = &PACKED_SDPA_2048_LENS;
            let max_segs = segs.len() + 2;
            let t0 = Instant::now();
            let cu_t = build_cu_seqlens_u32(segs, 2)?;
            let cu_len = cu_t.shape().dims()[0];
            let rope_spec = RopeSpec::new(&Shape::new([b, h, t, d])?, 2, Some(d), base, 0)?
                .with_layout(RopeLayout::HalfSplit)
                .with_packed_segments(max_segs)?;
            let mut builder = Builder::new()?;
            let q_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let k_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let v_in = builder.leaf_typed([b, h, t, d], dtype, true)?;
            let cu = builder.u32_input([cu_len])?;
            let target = builder.leaf_typed([b, h, t, d], dtype, false)?;
            let q_rot = builder.rope_with_spec(q_in, rope_spec.clone(), Some(cu), None)?;
            let k_rot = builder.rope_with_spec(k_in, rope_spec, Some(cu), None)?;
            let attn = builder.sdpa_packed(q_rot, k_rot, v_in, cu, None, true, None)?;
            let diff = builder.binary(BinaryOp::Sub, attn, target)?;
            let sq = builder.unary(UnaryOp::Square, diff)?;
            let sq_f32 = if dtype == DType::F32 {
                sq
            } else {
                builder.cast(sq, DType::F32)?
            };
            let loss = builder.reduce(ReduceOp::Mean, sq_f32, &[0, 1, 2, 3], false)?;
            let prog = builder.finish(&[loss])?;

            let mut tape = TypedTape::new(
                &cuda,
                &prog,
                &[
                    Binding::new(
                        q_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            1,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(
                        k_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            2,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(
                        v_in,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            3,
                            0.5,
                        )?)?)?,
                    ),
                    Binding::new(cu, Shared::new(cuda.upload_typed(&cu_t)?)?),
                    Binding::new(
                        target,
                        Shared::new(cuda.upload_typed(&make_typed_tensor(
                            &[b, h, t, d],
                            dtype,
                            4,
                            0.4,
                        )?)?)?,
                    ),
                ],
            )?;
            let prep_ms = t0.elapsed().as_secs_f64() * 1e3;

            let first_call_us = cuda
                .measure(1, || tape.step_scalar_captured(&[], 0.0))?
                .device_us;
            let capture_call_us = cuda
                .measure(1, || tape.step_scalar_captured(&[], 0.0))?
                .device_us;
            for _ in 0..warmup {
                tape.step_scalar_captured(&[], 0.0)?;
            }
            cuda.synchronize()?;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                times.push(
                    cuda.measure(1, || tape.step_scalar_captured(&[], 0.0))?
                        .device_us,
                );
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let res = tape.resources();
            let active_pairs: u64 = segs.iter().map(|&l| (l * (l + 1) / 2) as u64).sum();
            let flops = sdpa_flops_fwd_bwd(b, h, d, active_pairs);
            let params = format!(
                "{{\"B\":{b},\"H\":{h},\"T\":{t},\"D\":{d},\"base\":{base},\"is_causal\":true,\"seg_lens\":{}}}",
                format_usize_slice(segs)
            );
            rows.push(format_row(
                &name,
                "e2e_packed_rope_sdpa_step",
                "tape",
                dtype_str,
                &params,
                &GpuStats {
                    prep_ms,
                    first_call_us,
                    capture_call_us,
                    median_us: percentile_sorted(&times, 0.50),
                    p95_us: percentile_sorted(&times, 0.95),
                    p99_us: percentile_sorted(&times, 0.99),
                    bytes_moved: 0,
                    flops,
                    workspace_bytes: res.operator_workspace_bytes,
                    extra_bytes: res.activation_bytes
                        + res.gradient_bytes
                        + res.operator_workspace_bytes,
                    captured: tape.has_captured_graph(),
                },
            ));
        }

        let gpu_esc = json_escape(&gpu_name);
        println!(
            "{{\"backend\":\"cuda\",\"gpu\":\"{gpu_esc}\",\"cases\":[{}]}}",
            rows.join(",")
        );
        Ok(())
    }
}
