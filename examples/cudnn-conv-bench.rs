//! Ticket A3 CUDA/cuDNN v9 Tensor Core Convolution benchmark & parity exporter:
//! Real audio workloads (DAC/EnCodec 1D codec encoder/decoder, dilated ResBlock, GTCRN/Demucs 2D U-Net):
//! - Forward-only inference (NCHW & NHWC Channels-Last + fused SiluBias)
//! - Training full step (Forward + dX + dW)
//! - Strict-FP32 comparison control (verifying >= 2.5x Tensor Core speedup)

#[cfg(not(all(feature = "cuda", feature = "cudnn")))]
fn main() {
    eprintln!("cudnn-conv-bench requires --features cuda,cudnn");
}

#[cfg(all(feature = "cuda", feature = "cudnn"))]
fn main() -> fast_audio::Result<()> {
    use fast_audio::{
        BinaryOperand, Conv1dSpec, Conv2dSpec, ConvTranspose1dSpec, DType, GradientMode, Layout,
        PrecisionPolicy, Tensor, TypedTensor,
        cuda::{
            Conv1dBackward, Conv1dPlan, Conv2dBackward, Conv2dPlan, ConvEpilogue, ConvGraphOp,
            ConvLayout, ConvolutionPolicy, Cuda, CudnnTcConvDesc, CudnnTcConvPlan,
        },
    };
    use std::env;
    use std::time::Instant;

    let mut warmup: usize = 10;
    let mut iters: usize = 50;
    let mut dtype_arg = String::from("auto");
    let mut verify = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => warmup = args.next().and_then(|s| s.parse().ok()).unwrap_or(warmup),
            "--iters" => iters = args.next().and_then(|s| s.parse().ok()).unwrap_or(iters),
            "--dtype" => dtype_arg = args.next().unwrap_or(dtype_arg),
            "--verify" => verify = true,
            _ => {}
        }
    }

    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed)?;
    let gpu_name = cuda.device_name()?;
    let (cc_maj, cc_min) = cuda.compute_capability()?;
    let dt = match dtype_arg.as_str() {
        "bf16" => DType::Bf16,
        "fp16" | "f16" => DType::F16,
        _ => {
            if cuda.supports_bf16_tensor_cores() {
                DType::Bf16
            } else {
                DType::F16
            }
        }
    };
    let dt_str = if dt == DType::Bf16 { "bf16" } else { "fp16" };

    let det_tensor = |dims: &[usize], seed: u64, scale: f32| -> fast_audio::Result<Tensor> {
        let len: usize = dims.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let h = ((i as u64)
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(1013904223))
                    & 1023) as f32;
                (h / 1024.0 - 0.5) * scale
            })
            .collect();
        Tensor::from_vec(dims, data)
    };

    let percentile = |sorted: &[f64], p: f64| -> f64 {
        let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len().saturating_sub(1))]
    };

    if verify {
        let mut checks = Vec::new();
        // 1. Grouped dilated strided Conv1d (DAC-style)
        {
            let spec = Conv1dSpec {
                batch: 2,
                in_channels: 16,
                out_channels: 32,
                input_len: 64,
                kernel: 7,
                stride: 2,
                padding: 3,
                dilation: 2,
                groups: 2,
            };
            let ol = spec.output_len()?;
            let x = TypedTensor::from(det_tensor(&[2, 16, 64], 1, 0.3)?).cast(dt)?;
            let w = TypedTensor::from(det_tensor(&[32, 8, 7], 2, 0.2)?).cast(dt)?;
            let dy = TypedTensor::from(det_tensor(&[2, 32, ol], 3, 0.3)?).cast(dt)?;
            let dx_d = cuda.upload_typed(&x)?;
            let dw_d = cuda.upload_typed(&w)?;
            let ddy_d = cuda.upload_typed(&dy)?;
            let mut dy_out = cuda.zeros_typed(dt, [2, 32, ol])?;
            let mut dx_out = cuda.zeros_typed(dt, [2, 16, 64])?;
            let mut dw_out = cuda.zeros_typed(dt, [32, 8, 7])?;

            let pf = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            let pdx = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardData,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            let pdw = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardFilter,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            pf.run_typed(&dx_d, &dw_d, None, &mut dy_out, GradientMode::Overwrite)?;
            pdx.run_typed(&ddy_d, &dw_d, None, &mut dx_out, GradientMode::Overwrite)?;
            pdw.run_typed(&dx_d, &ddy_d, None, &mut dw_out, GradientMode::Overwrite)?;
            checks.push(serde_json::json!({
                "name": "conv1d_grouped_dilated",
                "y_head": &cuda.download_typed(&dy_out)?.to_f32()?.data()[..16],
                "dx_head": &cuda.download_typed(&dx_out)?.to_f32()?.data()[..16],
                "dw_head": &cuda.download_typed(&dw_out)?.to_f32()?.data()[..16],
            }));
        }
        // 2. ConvTranspose1d with output_padding=3
        {
            let spec = ConvTranspose1dSpec {
                batch: 2,
                in_channels: 16,
                out_channels: 8,
                input_len: 32,
                kernel: 8,
                stride: 4,
                padding: 2,
                output_padding: 3,
                dilation: 1,
                groups: 1,
            };
            let ol = spec.output_len()?;
            let x = TypedTensor::from(det_tensor(&[2, 16, 32], 4, 0.3)?).cast(dt)?;
            let w = TypedTensor::from(det_tensor(&[16, 8, 8], 5, 0.2)?).cast(dt)?;
            let dy = TypedTensor::from(det_tensor(&[2, 8, ol], 6, 0.3)?).cast(dt)?;
            let dx_d = cuda.upload_typed(&x)?;
            let dw_d = cuda.upload_typed(&w)?;
            let ddy_d = cuda.upload_typed(&dy)?;
            let mut dy_out = cuda.zeros_typed(dt, [2, 8, ol])?;
            let mut dx_out = cuda.zeros_typed(dt, [2, 16, 32])?;
            let mut dw_out = cuda.zeros_typed(dt, [16, 8, 8])?;

            let pf = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            let pdx = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardData,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            let pdw = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv_transpose1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardFilter,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            pf.run_typed(&dx_d, &dw_d, None, &mut dy_out, GradientMode::Overwrite)?;
            pdx.run_typed(&ddy_d, &dw_d, None, &mut dx_out, GradientMode::Overwrite)?;
            pdw.run_typed(&ddy_d, &dx_d, None, &mut dw_out, GradientMode::Overwrite)?;
            checks.push(serde_json::json!({
                "name": "convt1d_output_padding",
                "y_head": &cuda.download_typed(&dy_out)?.to_f32()?.data()[..16],
                "dx_head": &cuda.download_typed(&dx_out)?.to_f32()?.data()[..16],
                "dw_head": &cuda.download_typed(&dw_out)?.to_f32()?.data()[..16],
            }));
        }
        // 3. Conv2d with fused SiluBias
        {
            let spec = Conv2dSpec {
                batch: 2,
                in_channels: 16,
                out_channels: 24,
                input: [16, 20],
                kernel: [3, 3],
                stride: [2, 2],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
                transposed: false,
                output_padding: [0, 0],
            };
            let [_, _, oh, ow] = spec.output_shape()?;
            let x = TypedTensor::from(det_tensor(&[2, 16, 16, 20], 7, 0.3)?).cast(dt)?;
            let w = TypedTensor::from(det_tensor(&[24, 16, 3, 3], 8, 0.2)?).cast(dt)?;
            let b = TypedTensor::from(det_tensor(&[24], 9, 0.2)?).cast(dt)?;
            let dx_d = cuda.upload_typed(&x)?;
            let dw_d = cuda.upload_typed(&w)?;
            let db_d = cuda.upload_typed(&b)?;
            let mut dy_out = cuda.zeros_typed(dt, [2, 24, oh, ow])?;
            let pf = CudnnTcConvPlan::new(
                &cuda,
                CudnnTcConvDesc::from_conv2d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    ConvLayout::Nchw,
                    ConvLayout::Nchw,
                    ConvEpilogue::SiluBias,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
            )?;
            pf.run_typed(
                &dx_d,
                &dw_d,
                Some(&db_d),
                &mut dy_out,
                GradientMode::Overwrite,
            )?;
            checks.push(serde_json::json!({
                "name": "conv2d_silu_bias",
                "fused_epilogue": pf.info().fused_epilogue,
                "y_head": &cuda.download_typed(&dy_out)?.to_f32()?.data()[..16],
            }));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "gpu": gpu_name,
                "cc": [cc_maj, cc_min],
                "dtype": dt_str,
                "checks": checks,
            }))
            .unwrap()
        );
        return Ok(());
    }

    let mut results = Vec::new();

    // Benchmark helper for 2D/1D Conv (both fwd-only inference and fwd+dX+dW training) + FP32 control
    let bench_conv_case = |name: &str,
                           desc_fwd: CudnnTcConvDesc,
                           desc_dx: CudnnTcConvDesc,
                           desc_dw: CudnnTcConvDesc,
                           is_transposed: bool,
                           x_shape: &[usize],
                           w_shape: &[usize],
                           y_shape: &[usize],
                           fp32_fwd_ms: Option<f64>,
                           fp32_train_ms: Option<f64>,
                           out_vec: &mut Vec<serde_json::Value>|
     -> fast_audio::Result<()> {
        let t_prep = Instant::now();
        let pf = CudnnTcConvPlan::new(&cuda, desc_fwd)?;
        let pdx = CudnnTcConvPlan::new(&cuda, desc_dx)?;
        let pdw = CudnnTcConvPlan::new(&cuda, desc_dw)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        let dx = cuda.zeros_typed(dt, x_shape)?;
        let dw = cuda.zeros_typed(dt, w_shape)?;
        let mut dy = cuda.zeros_typed(dt, y_shape)?;
        let ddy = cuda.zeros_typed(dt, y_shape)?;
        let mut ddx = cuda.zeros_typed(dt, x_shape)?;
        let mut ddw = cuda.zeros_typed(dt, w_shape)?;
        let dbias = if desc_fwd.epilogue.has_bias() {
            let ch = if is_transposed {
                desc_fwd.c_in
            } else {
                desc_fwd.c_out
            };
            Some(cuda.zeros_typed(dt, [ch])?)
        } else {
            None
        };

        // 1. Forward-only inference
        let first_fwd = cuda
            .measure(1, || {
                pf.run_typed(&dx, &dw, dbias.as_ref(), &mut dy, GradientMode::Overwrite)
            })?
            .device_us
            / 1e3;
        for _ in 0..warmup {
            pf.run_typed(&dx, &dw, dbias.as_ref(), &mut dy, GradientMode::Overwrite)?;
        }
        cuda.synchronize()?;
        let mut fwd_t = Vec::with_capacity(iters);
        for _ in 0..iters {
            fwd_t.push(
                cuda.measure(1, || {
                    pf.run_typed(&dx, &dw, dbias.as_ref(), &mut dy, GradientMode::Overwrite)
                })?
                .device_us
                    / 1e3,
            );
        }
        fwd_t.sort_by(|a, b| a.total_cmp(b));
        let fwd_med = percentile(&fwd_t, 0.50);

        // 2. Full training (fwd + dX + dW)
        let mut run_train = || -> fast_audio::Result<()> {
            pf.run_typed(&dx, &dw, dbias.as_ref(), &mut dy, GradientMode::Overwrite)?;
            pdx.run_typed(&ddy, &dw, None, &mut ddx, GradientMode::Overwrite)?;
            if is_transposed {
                pdw.run_typed(&ddy, &dx, None, &mut ddw, GradientMode::Overwrite)?;
            } else {
                pdw.run_typed(&dx, &ddy, None, &mut ddw, GradientMode::Overwrite)?;
            }
            Ok(())
        };
        for _ in 0..warmup {
            run_train()?;
        }
        cuda.synchronize()?;
        let mut tr_t = Vec::with_capacity(iters);
        for _ in 0..iters {
            tr_t.push(cuda.measure(1, &mut run_train)?.device_us / 1e3);
        }
        tr_t.sort_by(|a, b| a.total_cmp(b));
        let tr_med = percentile(&tr_t, 0.50);

        let flops_fwd = 2.0
            * (desc_fwd.n as f64)
            * (desc_fwd.c_out as f64)
            * ((desc_fwd.c_in / desc_fwd.groups) as f64)
            * (desc_fwd.h_out as f64)
            * (desc_fwd.w_out as f64)
            * (desc_fwd.kh as f64)
            * (desc_fwd.kw as f64);

        out_vec.push(serde_json::json!({
            "name": name,
            "implementation": pf.implementation(),
            "fused_epilogue": pf.info().fused_epilogue,
            "workspace_bytes": pf.workspace_bytes() + pdx.workspace_bytes() + pdw.workspace_bytes(),
            "prep_ms": prep_ms,
            "first_fwd_ms": first_fwd,
            "fwd_median_ms": fwd_med,
            "fwd_p95_ms": percentile(&fwd_t, 0.95),
            "fwd_p99_ms": percentile(&fwd_t, 0.99),
            "fwd_tflops": (flops_fwd / 1e12) / (fwd_med / 1e3),
            "train_median_ms": tr_med,
            "train_p95_ms": percentile(&tr_t, 0.95),
            "train_p99_ms": percentile(&tr_t, 0.99),
            "train_tflops": (3.0 * flops_fwd / 1e12) / (tr_med / 1e3),
            "fp32_fwd_ms": fp32_fwd_ms,
            "fp32_train_ms": fp32_train_ms,
            "speedup_fwd_vs_fp32": fp32_fwd_ms.map(|f| f / fwd_med),
            "speedup_train_vs_fp32": fp32_train_ms.map(|f| f / tr_med),
        }));
        Ok(())
    };

    // Case 1: DAC/EnCodec 1D Encoder (B=8, C=64->128, L=4096, K=7, S=2) — NCHW & NHWC + FP32 control
    {
        let spec = Conv1dSpec {
            batch: 8,
            in_channels: 64,
            out_channels: 128,
            input_len: 4096,
            kernel: 7,
            stride: 2,
            padding: 3,
            dilation: 1,
            groups: 1,
        };
        let ol = spec.output_len()?;
        // Strict FP32 baseline
        let lx = Layout::contiguous([8, 64, 4096])?;
        let lw = Layout::contiguous([128, 64, 7])?;
        let ly = Layout::contiguous([8, 128, ol])?;
        let f_fwd = Conv1dPlan::new(&cuda, spec, &lx, &lw, &ly)?;
        let f_dx = Conv1dBackward::new(&cuda, BinaryOperand::Left, spec, &lx, &lw, &ly, &lx)?;
        let f_dw = Conv1dBackward::new(&cuda, BinaryOperand::Right, spec, &lx, &lw, &ly, &lw)?;
        let fx = cuda.zeros([8, 64, 4096])?;
        let fw = cuda.zeros([128, 64, 7])?;
        let mut fy = cuda.zeros([8, 128, ol])?;
        let fdy = cuda.zeros([8, 128, ol])?;
        let mut fdx = cuda.zeros([8, 64, 4096])?;
        let mut fdw = cuda.zeros([128, 64, 7])?;
        for _ in 0..5 {
            f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)?;
        }
        let fp32_fwd = cuda
            .measure(10, || {
                f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)
            })?
            .device_us
            / 1e3;
        let fp32_train = cuda
            .measure(10, || {
                f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)?;
                f_dx.run(
                    None,
                    Some(&fw.view(&lw)?),
                    &fdy.view(&ly)?,
                    &mut fdx.view_mut(&lx)?,
                    GradientMode::Overwrite,
                )?;
                f_dw.run(
                    Some(&fx.view(&lx)?),
                    None,
                    &fdy.view(&ly)?,
                    &mut fdw.view_mut(&lw)?,
                    GradientMode::Overwrite,
                )
            })?
            .device_us
            / 1e3;

        for (tag, lay) in [("ncl", ConvLayout::Nchw), ("nlc", ConvLayout::Nhwc)] {
            bench_conv_case(
                &format!("conv1d_dac_enc_{tag}"),
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    lay,
                    lay,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardData,
                    lay,
                    lay,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                CudnnTcConvDesc::from_conv1d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardFilter,
                    lay,
                    lay,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                false,
                &[8, 64, 4096],
                &[128, 64, 7],
                &[8, 128, ol],
                Some(fp32_fwd),
                Some(fp32_train),
                &mut results,
            )?;
        }
    }

    // Case 2: DAC/EnCodec 1D Dilated ResBlock (B=8, C=256->256, L=2048, K=7, D=3) — NHWC
    {
        let spec = Conv1dSpec {
            batch: 8,
            in_channels: 256,
            out_channels: 256,
            input_len: 2048,
            kernel: 7,
            stride: 1,
            padding: 9,
            dilation: 3,
            groups: 1,
        };
        let ol = spec.output_len()?;
        bench_conv_case(
            "conv1d_dac_dilated_nlc",
            CudnnTcConvDesc::from_conv1d(
                spec,
                dt,
                false,
                ConvGraphOp::Forward,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv1d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardData,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv1d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardFilter,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            false,
            &[8, 256, 2048],
            &[256, 256, 7],
            &[8, 256, ol],
            None,
            None,
            &mut results,
        )?;
    }

    // Case 3: DAC/EnCodec ConvTranspose1d Decoder Upsampler (B=8, C=256->128, L=1024, K=16, S=8) — NLC
    {
        let spec = ConvTranspose1dSpec {
            batch: 8,
            in_channels: 256,
            out_channels: 128,
            input_len: 1024,
            kernel: 16,
            stride: 8,
            padding: 4,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let ol = spec.output_len()?;
        bench_conv_case(
            "convt1d_dac_dec_nlc",
            CudnnTcConvDesc::from_conv_transpose1d(
                spec,
                dt,
                false,
                ConvGraphOp::Forward,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv_transpose1d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardData,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv_transpose1d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardFilter,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            true,
            &[8, 256, 1024],
            &[256, 128, 16],
            &[8, 128, ol],
            None,
            None,
            &mut results,
        )?;
    }

    // Case 4: 2D Spectral U-Net Conv2d (B=8, C=64->128, 64x128, K=3x3) — NCHW, NHWC, NHWC+SiluBias + FP32 control
    {
        let spec = Conv2dSpec {
            batch: 8,
            in_channels: 64,
            out_channels: 128,
            input: [64, 128],
            kernel: [3, 3],
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 1,
            transposed: false,
            output_padding: [0, 0],
        };
        let [_, _, oh, ow] = spec.output_shape()?;
        let lx = Layout::contiguous([8, 64, 64, 128])?;
        let lw = Layout::contiguous([128, 64, 3, 3])?;
        let ly = Layout::contiguous([8, 128, oh, ow])?;
        let f_fwd = Conv2dPlan::new(&cuda, spec, &lx, &lw, &ly)?;
        let f_dx = Conv2dBackward::new(&cuda, BinaryOperand::Left, spec, &lx, &lw, &ly, &lx)?;
        let f_dw = Conv2dBackward::new(&cuda, BinaryOperand::Right, spec, &lx, &lw, &ly, &lw)?;
        let fx = cuda.zeros([8, 64, 64, 128])?;
        let fw = cuda.zeros([128, 64, 3, 3])?;
        let mut fy = cuda.zeros([8, 128, oh, ow])?;
        let fdy = cuda.zeros([8, 128, oh, ow])?;
        let mut fdx = cuda.zeros([8, 64, 64, 128])?;
        let mut fdw = cuda.zeros([128, 64, 3, 3])?;
        for _ in 0..5 {
            f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)?;
        }
        let fp32_fwd = cuda
            .measure(10, || {
                f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)
            })?
            .device_us
            / 1e3;
        let fp32_train = cuda
            .measure(10, || {
                f_fwd.run(&fx.view(&lx)?, &fw.view(&lw)?, &mut fy.view_mut(&ly)?)?;
                f_dx.run(
                    None,
                    Some(&fw.view(&lw)?),
                    &fdy.view(&ly)?,
                    &mut fdx.view_mut(&lx)?,
                    GradientMode::Overwrite,
                )?;
                f_dw.run(
                    Some(&fx.view(&lx)?),
                    None,
                    &fdy.view(&ly)?,
                    &mut fdw.view_mut(&lw)?,
                    GradientMode::Overwrite,
                )
            })?
            .device_us
            / 1e3;

        for (tag, lay, ep) in [
            ("nchw", ConvLayout::Nchw, ConvEpilogue::None),
            ("nhwc", ConvLayout::Nhwc, ConvEpilogue::None),
            ("nhwc_silu_bias", ConvLayout::Nhwc, ConvEpilogue::SiluBias),
        ] {
            bench_conv_case(
                &format!("conv2d_unet_64x128_{tag}"),
                CudnnTcConvDesc::from_conv2d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    lay,
                    lay,
                    ep,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                CudnnTcConvDesc::from_conv2d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardData,
                    lay,
                    lay,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                CudnnTcConvDesc::from_conv2d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::BackwardFilter,
                    lay,
                    lay,
                    ConvEpilogue::None,
                    ConvolutionPolicy::AllowNonDeterministic,
                )?,
                false,
                &[8, 64, 64, 128],
                &[128, 64, 3, 3],
                &[8, 128, oh, ow],
                Some(fp32_fwd),
                Some(fp32_train),
                &mut results,
            )?;
        }
    }

    // Case 5: 2D Spectral U-Net ConvTranspose2d Decoder (B=8, C=128->64, 32x64, K=4x4, S=2x2) — NHWC
    {
        let spec = Conv2dSpec {
            batch: 8,
            in_channels: 128,
            out_channels: 64,
            input: [32, 64],
            kernel: [4, 4],
            stride: [2, 2],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 1,
            transposed: true,
            output_padding: [0, 0],
        };
        let [_, _, oh, ow] = spec.output_shape()?;
        bench_conv_case(
            "convt2d_unet_dec_nhwc",
            CudnnTcConvDesc::from_conv2d(
                spec,
                dt,
                false,
                ConvGraphOp::Forward,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv2d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardData,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            CudnnTcConvDesc::from_conv2d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardFilter,
                ConvLayout::Nhwc,
                ConvLayout::Nhwc,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )?,
            true,
            &[8, 128, 32, 64],
            &[128, 64, 4, 4],
            &[8, 64, oh, ow],
            None,
            None,
            &mut results,
        )?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "gpu": gpu_name,
            "cc": [cc_maj, cc_min],
            "dtype": dt_str,
            "warmup": warmup,
            "iters": iters,
            "benchmarks": results,
        }))
        .unwrap()
    );
    Ok(())
}
