#![cfg(all(feature = "cuda", feature = "cudnn"))]

use fast_audio::{
    Conv1dSpec, Conv2dSpec, ConvTranspose1dSpec, DType, GradientMode, PrecisionPolicy, ReduceOp,
    Shared, Tensor, TypedTensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{Cpu, TypedTape as CpuTypedTape},
    cuda::{
        ConvEpilogue, ConvGraphOp, ConvLayout, ConvolutionPolicy, Cuda, CudnnTcConvDesc,
        CudnnTcConvPlan, TypedTape as CudaTypedTape,
    },
};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(1013904223))
                & 1023;
            (h as f32 / 1024.0 - 0.5) * scale
        })
        .collect()
}

fn nchw_to_nhwc(src: &[f32], n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..n {
        for ci in 0..c {
            for hi in 0..h {
                for wi in 0..w {
                    dst[((bi * h + hi) * w + wi) * c + ci] = src[((bi * c + ci) * h + hi) * w + wi];
                }
            }
        }
    }
    dst
}

fn nhwc_to_nchw(src: &[f32], n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..n {
        for ci in 0..c {
            for hi in 0..h {
                for wi in 0..w {
                    dst[((bi * c + ci) * h + hi) * w + wi] = src[((bi * h + hi) * w + wi) * c + ci];
                }
            }
        }
    }
    dst
}

fn ref_ep(x: f64, ep: ConvEpilogue) -> f64 {
    match ep {
        ConvEpilogue::None | ConvEpilogue::Bias => x,
        ConvEpilogue::Relu | ConvEpilogue::ReluBias => x.max(0.0),
        ConvEpilogue::Silu | ConvEpilogue::SiluBias => x / (1.0 + (-x).exp()),
        ConvEpilogue::Gelu | ConvEpilogue::GeluBias => {
            let s = (2.0_f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (s * (x + 0.044715 * x * x * x)).tanh())
        }
    }
}

#[test]
fn cudnn_tc_conv2d_nchw_nhwc_epilogues_and_accumulate_match_cpu() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let mut dtypes = vec![DType::F16];
    if cuda.supports_bf16_tensor_cores() {
        dtypes.push(DType::Bf16);
    }

    let spec = Conv2dSpec {
        batch: 2,
        in_channels: 16,
        out_channels: 16,
        input: [8, 10],
        kernel: [3, 3],
        stride: [2, 1],
        padding: [1, 2],
        dilation: [1, 2],
        groups: 2,
        transposed: false,
        output_padding: [0, 0],
    };
    let [_, _, oh, ow] = spec.output_shape().unwrap();

    // CPU reference via Builder (strict FP32)
    let x_f32 = Tensor::from_vec([2, 16, 8, 10], det_vec(2 * 16 * 8 * 10, 101, 0.4)).unwrap();
    let w_f32 = Tensor::from_vec([16, 8, 3, 3], det_vec(16 * 8 * 3 * 3, 102, 0.3)).unwrap();
    let b_f32 = Tensor::from_vec([16], det_vec(16, 103, 0.25)).unwrap();

    let mut cb = Builder::new().unwrap();
    let vx = cb.leaf([2, 16, 8, 10], true).unwrap();
    let vw = cb.leaf([16, 8, 3, 3], true).unwrap();
    let vy = cb
        .conv2d(
            vx,
            vw,
            spec.stride,
            spec.padding,
            spec.dilation,
            spec.groups,
        )
        .unwrap();
    let prog = cb.finish(&[vy]).unwrap();
    let mut cpu_tape = CpuTypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(vx, Shared::new(TypedTensor::F32(x_f32.clone())).unwrap()),
            Binding::new(vw, Shared::new(TypedTensor::F32(w_f32.clone())).unwrap()),
        ],
    )
    .unwrap();
    cpu_tape.forward().unwrap();
    let y_ref = cpu_tape
        .output(vy)
        .unwrap()
        .storage()
        .as_f32()
        .unwrap()
        .clone();

    let dy_f32 = Tensor::from_vec([2, 16, oh, ow], det_vec(2 * 16 * oh * ow, 104, 0.3)).unwrap();
    let dy_layout = fast_audio::Layout::contiguous([2, 16, oh, ow]).unwrap();
    cpu_tape
        .backward(
            &[fast_audio::autograd::Seed::new(
                vy,
                &TypedTensor::F32(dy_f32.clone()),
                &dy_layout,
            )],
            GradientMode::Overwrite,
        )
        .unwrap();
    let dx_ref = cpu_tape
        .gradient(vx)
        .unwrap()
        .unwrap()
        .as_f32()
        .unwrap()
        .clone();
    let dw_ref = cpu_tape
        .gradient(vw)
        .unwrap()
        .unwrap()
        .as_f32()
        .unwrap()
        .clone();

    for dt in dtypes {
        let tol = if dt == DType::Bf16 { 5e-2 } else { 1.5e-2 };
        for layout in [ConvLayout::Nchw, ConvLayout::Nhwc] {
            let x_data = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(x_f32.data(), 2, 16, 8, 10)
            } else {
                x_f32.data().to_vec()
            };
            let w_data = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(w_f32.data(), 16, 8, 3, 3)
            } else {
                w_f32.data().to_vec()
            };
            let dy_data = if layout == ConvLayout::Nhwc {
                nchw_to_nhwc(dy_f32.data(), 2, 16, oh, ow)
            } else {
                dy_f32.data().to_vec()
            };

            let dx = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, 8, 10], x_data).unwrap())
                        .cast(dt)
                        .unwrap(),
                )
                .unwrap();
            let dw = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([16, 8, 3, 3], w_data).unwrap())
                        .cast(dt)
                        .unwrap(),
                )
                .unwrap();
            let db = cuda
                .upload_typed(&TypedTensor::from(b_f32.clone()).cast(dt).unwrap())
                .unwrap();
            let ddy = cuda
                .upload_typed(
                    &TypedTensor::from(Tensor::from_vec([2, 16, oh, ow], dy_data).unwrap())
                        .cast(dt)
                        .unwrap(),
                )
                .unwrap();

            // 1. Forward with fused epilogues (None, Bias, ReluBias, SiluBias, GeluBias)
            for ep in [
                ConvEpilogue::None,
                ConvEpilogue::Bias,
                ConvEpilogue::ReluBias,
                ConvEpilogue::SiluBias,
                ConvEpilogue::GeluBias,
            ] {
                let desc = CudnnTcConvDesc::from_conv2d(
                    spec,
                    dt,
                    false,
                    ConvGraphOp::Forward,
                    layout,
                    layout,
                    ep,
                    ConvolutionPolicy::RequireDeterministic,
                )
                .unwrap();
                let plan = CudnnTcConvPlan::new(&cuda, desc).unwrap();
                assert!(plan.info().deterministic);
                let mut d_out = cuda.zeros_typed(dt, [2, 16, oh, ow]).unwrap();
                plan.run_typed(
                    &dx,
                    &dw,
                    if ep.has_bias() { Some(&db) } else { None },
                    &mut d_out,
                    GradientMode::Overwrite,
                )
                .unwrap();
                let got_raw = cuda.download_typed(&d_out).unwrap().to_f32().unwrap();
                let got = if layout == ConvLayout::Nhwc {
                    nhwc_to_nchw(got_raw.data(), 2, 16, oh, ow)
                } else {
                    got_raw.data().to_vec()
                };
                for bi in 0..2 {
                    for ci in 0..16 {
                        for hi in 0..oh {
                            for wi in 0..ow {
                                let idx = ((bi * 16 + ci) * oh + hi) * ow + wi;
                                let mut want = y_ref.data()[idx] as f64;
                                if ep.has_bias() {
                                    want += b_f32.data()[ci] as f64;
                                }
                                want = ref_ep(want, ep);
                                assert!(
                                    (got[idx] as f64 - want).abs() <= tol,
                                    "Conv2d fwd {dt:?} {layout:?} {ep:?} idx={idx}: got={} want={want}",
                                    got[idx]
                                );
                            }
                        }
                    }
                }
            }

            // 2. Backward Data (dX) Overwrite + Accumulate
            let dx_desc = CudnnTcConvDesc::from_conv2d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardData,
                layout,
                layout,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )
            .unwrap();
            let dx_plan = CudnnTcConvPlan::new(&cuda, dx_desc).unwrap();
            let mut d_dx = cuda.zeros_typed(dt, [2, 16, 8, 10]).unwrap();
            dx_plan
                .run_typed(&ddy, &dw, None, &mut d_dx, GradientMode::Overwrite)
                .unwrap();
            dx_plan
                .run_typed(&ddy, &dw, None, &mut d_dx, GradientMode::Accumulate)
                .unwrap();
            let got_dx_raw = cuda.download_typed(&d_dx).unwrap().to_f32().unwrap();
            let got_dx = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(got_dx_raw.data(), 2, 16, 8, 10)
            } else {
                got_dx_raw.data().to_vec()
            };
            for (i, (&g, &r)) in got_dx.iter().zip(dx_ref.data()).enumerate() {
                assert!(
                    ((g - 2.0 * r) as f64).abs() <= tol * 2.0,
                    "Conv2d dX acc {dt:?} {layout:?} idx={i}: got={g} want={}",
                    2.0 * r
                );
            }

            // 3. Backward Filter (dW) Overwrite + Accumulate
            let dw_desc = CudnnTcConvDesc::from_conv2d(
                spec,
                dt,
                false,
                ConvGraphOp::BackwardFilter,
                layout,
                layout,
                ConvEpilogue::None,
                ConvolutionPolicy::AllowNonDeterministic,
            )
            .unwrap();
            let dw_plan = CudnnTcConvPlan::new(&cuda, dw_desc).unwrap();
            let mut d_dw = cuda.zeros_typed(dt, [16, 8, 3, 3]).unwrap();
            dw_plan
                .run_typed(&dx, &ddy, None, &mut d_dw, GradientMode::Overwrite)
                .unwrap();
            dw_plan
                .run_typed(&dx, &ddy, None, &mut d_dw, GradientMode::Accumulate)
                .unwrap();
            let got_dw_raw = cuda.download_typed(&d_dw).unwrap().to_f32().unwrap();
            let got_dw = if layout == ConvLayout::Nhwc {
                nhwc_to_nchw(got_dw_raw.data(), 16, 8, 3, 3)
            } else {
                got_dw_raw.data().to_vec()
            };
            for (i, (&g, &r)) in got_dw.iter().zip(dw_ref.data()).enumerate() {
                assert!(
                    ((g - 2.0 * r) as f64).abs() <= tol * 2.5,
                    "Conv2d dW acc {dt:?} {layout:?} idx={i}: got={g} want={}",
                    2.0 * r
                );
            }
        }
    }

    // Strict-FP32 session rejects TF32 cuDNN plan.
    let strict = Cuda::new(0).unwrap();
    let tf32_desc = CudnnTcConvDesc::from_conv2d(
        spec,
        DType::F32,
        true,
        ConvGraphOp::Forward,
        ConvLayout::Nchw,
        ConvLayout::Nchw,
        ConvEpilogue::None,
        ConvolutionPolicy::AllowNonDeterministic,
    )
    .unwrap();
    assert!(CudnnTcConvPlan::new(&strict, tf32_desc).is_err());
}

#[test]
fn typed_tape_conv1d_conv2d_and_transposed_with_output_padding_and_cuda_graph() {
    let cuda = Cuda::with_precision(0, PrecisionPolicy::Bf16Mixed).unwrap();
    let mut dtypes = vec![DType::F16];
    if cuda.supports_bf16_tensor_cores() {
        dtypes.push(DType::Bf16);
    }

    for dt in dtypes {
        let tol = if dt == DType::Bf16 { 5e-2 } else { 1.5e-2 };

        // 1D codec-style chain: Conv1d (grouped, dilated, strided) -> SiLU -> ConvTranspose1d (output_padding=1) -> F32 MSE
        let mut b = Builder::new().unwrap();
        let x = b.leaf_typed([2, 8, 32], dt, true).unwrap();
        let w1 = b.leaf_typed([16, 4, 5], DType::F32, true).unwrap();
        let w2 = b.leaf_typed([16, 8, 4], DType::F32, true).unwrap();
        let w1_l = b.cast(w1, dt).unwrap();
        let w2_l = b.cast(w2, dt).unwrap();
        let c1 = b.conv1d(x, w1_l, 2, 2, 2, 2).unwrap();
        let a1 = b.unary(UnaryOp::Silu, c1).unwrap();
        let c2 = b.conv_transpose1d(a1, w2_l, 2, 1, 1, 1, 1).unwrap();
        let out_f32 = b.cast(c2, DType::F32).unwrap();
        let sq = b.unary(UnaryOp::Square, out_f32).unwrap();
        let loss = b.reduce(ReduceOp::Mean, sq, &[0, 1, 2], false).unwrap();
        let prog = b.finish(&[loss]).unwrap();

        let hx =
            TypedTensor::from(Tensor::from_vec([2, 8, 32], det_vec(2 * 8 * 32, 201, 0.8)).unwrap())
                .cast(dt)
                .unwrap();
        let hw1 =
            TypedTensor::F32(Tensor::from_vec([16, 4, 5], det_vec(16 * 4 * 5, 202, 0.6)).unwrap());
        let hw2 =
            TypedTensor::F32(Tensor::from_vec([16, 8, 4], det_vec(16 * 8 * 4, 203, 0.6)).unwrap());

        let mut ct = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(x, Shared::new(hx.clone()).unwrap()),
                Binding::new(w1, Shared::new(hw1.clone()).unwrap()),
                Binding::new(w2, Shared::new(hw2.clone()).unwrap()),
            ],
        )
        .unwrap();
        let mut gt = CudaTypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(x, Shared::new(cuda.upload_typed(&hx).unwrap()).unwrap()),
                Binding::new(w1, Shared::new(cuda.upload_typed(&hw1).unwrap()).unwrap()),
                Binding::new(w2, Shared::new(cuda.upload_typed(&hw2).unwrap()).unwrap()),
            ],
        )
        .unwrap();

        ct.forward().unwrap();
        ct.backward_scalar(GradientMode::Overwrite).unwrap();
        gt.forward().unwrap();
        gt.backward_scalar(GradientMode::Overwrite).unwrap();
        gt.synchronize().unwrap();

        let cl = ct.output(loss).unwrap().storage().as_f32().unwrap().data()[0];
        let gl = cuda
            .download_typed(gt.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(
            (cl - gl).abs() <= tol,
            "1D conv chain {dt:?} loss: cpu={cl} gpu={gl}"
        );

        for leaf in [x, w1, w2] {
            let cg = ct.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gt.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            for (i, (&c, &g)) in cg.data().iter().zip(gg.data()).enumerate() {
                assert!(
                    (c - g).abs() <= tol,
                    "1D conv chain {dt:?} grad leaf={leaf:?} idx={i}: cpu={c} gpu={g}"
                );
            }
        }

        // Verify CUDA Graph capture/replay executes 4 SGD steps cleanly and lowers loss.
        for step in 0..4 {
            gt.step_scalar_captured(&[w1, w2], 0.5).unwrap();
            if step >= 1 {
                assert!(gt.has_captured_graph());
            }
        }
        gt.synchronize().unwrap();
        gt.forward().unwrap();
        let final_l = cuda
            .download_typed(gt.output(loss).unwrap().storage())
            .unwrap()
            .as_f32()
            .unwrap()
            .data()[0];
        assert!(
            final_l.is_finite() && final_l < gl,
            "1D conv chain {dt:?} captured SGD did not reduce loss: gl={gl} final_l={final_l}"
        );

        // 2D spectral U-Net chain: Conv2d -> ConvTranspose2d (output_padding=[1, 1]) -> F32 MSE
        let mut b2 = Builder::new().unwrap();
        let x2 = b2.leaf_typed([2, 8, 8, 12], dt, true).unwrap();
        let wc1 = b2.leaf_typed([16, 8, 3, 3], DType::F32, true).unwrap();
        let wc2 = b2.leaf_typed([16, 8, 3, 3], DType::F32, true).unwrap();
        let wc1_l = b2.cast(wc1, dt).unwrap();
        let wc2_l = b2.cast(wc2, dt).unwrap();
        let e1 = b2.conv2d(x2, wc1_l, [2, 2], [1, 1], [1, 1], 1).unwrap();
        let d1 = b2
            .conv_transpose2d(e1, wc2_l, [2, 2], [1, 1], [1, 1], [1, 1], 1)
            .unwrap();
        let df = b2.cast(d1, DType::F32).unwrap();
        let sq2 = b2.unary(UnaryOp::Square, df).unwrap();
        let l2 = b2
            .reduce(ReduceOp::Mean, sq2, &[0, 1, 2, 3], false)
            .unwrap();
        let p2 = b2.finish(&[l2]).unwrap();

        let hx2 = TypedTensor::from(
            Tensor::from_vec([2, 8, 8, 12], det_vec(2 * 8 * 8 * 12, 211, 0.3)).unwrap(),
        )
        .cast(dt)
        .unwrap();
        let hwc1 = TypedTensor::F32(
            Tensor::from_vec([16, 8, 3, 3], det_vec(16 * 8 * 9, 212, 0.2)).unwrap(),
        );
        let hwc2 = TypedTensor::F32(
            Tensor::from_vec([16, 8, 3, 3], det_vec(16 * 8 * 9, 213, 0.2)).unwrap(),
        );

        let mut ct2 = CpuTypedTape::new(
            Cpu::Reference,
            &p2,
            &[
                Binding::new(x2, Shared::new(hx2.clone()).unwrap()),
                Binding::new(wc1, Shared::new(hwc1.clone()).unwrap()),
                Binding::new(wc2, Shared::new(hwc2.clone()).unwrap()),
            ],
        )
        .unwrap();
        let mut gt2 = CudaTypedTape::new(
            &cuda,
            &p2,
            &[
                Binding::new(x2, Shared::new(cuda.upload_typed(&hx2).unwrap()).unwrap()),
                Binding::new(wc1, Shared::new(cuda.upload_typed(&hwc1).unwrap()).unwrap()),
                Binding::new(wc2, Shared::new(cuda.upload_typed(&hwc2).unwrap()).unwrap()),
            ],
        )
        .unwrap();
        ct2.forward().unwrap();
        ct2.backward_scalar(GradientMode::Overwrite).unwrap();
        gt2.forward().unwrap();
        gt2.backward_scalar(GradientMode::Overwrite).unwrap();
        gt2.synchronize().unwrap();

        for leaf in [x2, wc1, wc2] {
            let cg = ct2.gradient(leaf).unwrap().unwrap().to_f32().unwrap();
            let gg = cuda
                .download_typed(gt2.gradient(leaf).unwrap().unwrap())
                .unwrap()
                .to_f32()
                .unwrap();
            for (i, (&c, &g)) in cg.data().iter().zip(gg.data()).enumerate() {
                assert!(
                    (c - g).abs() <= tol,
                    "2D conv+transpose {dt:?} grad leaf={leaf:?} idx={i}: cpu={c} gpu={g}"
                );
            }
        }
    }

    // Smoke-check Conv1dSpec / ConvTranspose1dSpec direct descriptors (including depthwise groups == C).
    let dw_spec = Conv1dSpec {
        batch: 2,
        in_channels: 16,
        out_channels: 16,
        input_len: 64,
        kernel: 7,
        stride: 1,
        padding: 3,
        dilation: 2,
        groups: 16,
    };
    let dw_desc = CudnnTcConvDesc::from_conv1d(
        dw_spec,
        DType::F16,
        false,
        ConvGraphOp::Forward,
        ConvLayout::Nhwc,
        ConvLayout::Nhwc,
        ConvEpilogue::SiluBias,
        ConvolutionPolicy::AllowNonDeterministic,
    )
    .unwrap();
    let _dw_plan = CudnnTcConvPlan::new(&cuda, dw_desc).unwrap();

    let tr_spec = ConvTranspose1dSpec {
        batch: 2,
        in_channels: 16,
        out_channels: 8,
        input_len: 32,
        kernel: 8,
        stride: 4,
        padding: 2,
        output_padding: 2,
        dilation: 1,
        groups: 1,
    };
    let tr_desc = CudnnTcConvDesc::from_conv_transpose1d(
        tr_spec,
        DType::F16,
        false,
        ConvGraphOp::Forward,
        ConvLayout::Nchw,
        ConvLayout::Nchw,
        ConvEpilogue::None,
        ConvolutionPolicy::AllowNonDeterministic,
    )
    .unwrap();
    let _tr_plan = CudnnTcConvPlan::new(&cuda, tr_desc).unwrap();
}
