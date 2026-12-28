#![cfg(feature = "cuda")]
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fast_audio::{
    Bf16Tensor, BinaryOp, BoolTensor, DType, F16Tensor, GradientMode, IndexTensor, Layout,
    ReduceOp, Result, RopeLayout, RopeScaling, RopeSpec, SdpaMask, SdpaOperand, SdpaSpec, Shape,
    Shared, StepControlBlock, Tensor, TypedTensor, U32Tensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{
        Cpu, MaskedSdpaBackward as CpuMaskedSdpaBackward, MaskedSdpaPlan as CpuMaskedSdpaPlan,
        RopeBackward as CpuRopeBackward, RopePlan as CpuRopePlan, Tape as CpuTape,
        TypedRopeBackward as CpuTypedRopeBackward, TypedRopePlan as CpuTypedRopePlan,
        TypedTape as CpuTypedTape,
    },
    cuda::{
        Cuda, DeviceTypedTensor, MaskedSdpaBackward, MaskedSdpaPlan, RopeBackward, RopePlan, Tape,
        TypedRopeBackward, TypedRopePlan, TypedTape,
    },
};

#[allow(dead_code)]
mod support;

// ============================================================================
// Deterministic generators, dtype helpers, and assertion utilities
// ============================================================================

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn supported_float_dtypes(cuda: &Cuda) -> Vec<DType> {
    let mut out = vec![DType::F32, DType::F16];
    if cuda.supports_bf16_tensor_cores() {
        out.push(DType::Bf16);
    }
    out
}

fn make_typed(dtype: DType, dims: &[usize], vals: &[f32]) -> Result<TypedTensor> {
    let t = Tensor::from_vec(dims, vals.to_vec())?;
    match dtype {
        DType::F32 => Ok(TypedTensor::F32(t)),
        DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
        DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_f32(&t)?)),
        _ => unreachable!("make_typed only supports float dtypes"),
    }
}

fn to_f32_vec(t: &TypedTensor) -> Vec<f32> {
    t.to_f32().unwrap().data().to_vec()
}

fn dl_f32_vec(cuda: &Cuda, t: &DeviceTypedTensor) -> Result<Vec<f32>> {
    Ok(cuda.download_typed(t)?.to_f32()?.into_vec())
}

fn extract_strided_f32(buf: &[f32], layout: &Layout) -> Vec<f32> {
    let dims = layout.shape().dims();
    let strides = layout.strides();
    let base = layout.offset() as isize;
    assert_eq!(dims.len(), 4);
    let mut out = Vec::with_capacity(layout.shape().len());
    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                for i3 in 0..dims[3] {
                    let idx = base
                        + i0 as isize * strides[0]
                        + i1 as isize * strides[1]
                        + i2 as isize * strides[2]
                        + i3 as isize * strides[3];
                    out.push(buf[idx as usize]);
                }
            }
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f64, rtol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}]: non-finite actual={a} expected={e}"
        );
        let diff = (a as f64 - e as f64).abs();
        let limit = atol + rtol * (e as f64).abs();
        assert!(
            diff <= limit,
            "{label}[{i}]: actual={a} expected={e} diff={diff} > limit={limit} (atol={atol}, rtol={rtol})"
        );
    }
}

fn assert_exact_zero(actual: &[f32], label: &str) {
    for (i, &v) in actual.iter().enumerate() {
        assert_eq!(v, 0.0, "{label}[{i}]: expected exact 0.0, got {v}");
    }
}

fn rope_tols(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F32 => (3e-5, 3e-5),
        DType::F16 => (6e-3, 6e-3),
        DType::Bf16 => (2.5e-2, 2.5e-2),
        _ => unreachable!(),
    }
}

fn sdpa_tols(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F32 => (2e-4, 2e-4),
        DType::F16 => (2e-2, 2e-2),
        DType::Bf16 => (6e-2, 6e-2),
        _ => unreachable!(),
    }
}

// ============================================================================
// 1. DeviceStepControlBlock roundtrip
// ============================================================================

#[test]
fn cuda_step_control_block_roundtrip() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let mut ctrl = cuda.step_control_block()?;
    assert_eq!(ctrl.read()?, StepControlBlock::new());

    let c1 = StepControlBlock::new()
        .with_pos_offset(42)
        .with_kv_len(128)
        .with_active_batch(3)
        .with_packed_segments(4, 200)
        .with_step(7);
    ctrl.update(&c1)?;
    assert_eq!(ctrl.read()?, c1);

    let c2 = StepControlBlock::new()
        .with_pos_offset(-15)
        .with_packed_segments(2, 96)
        .with_step(99);
    ctrl.update(&c2)?;
    assert_eq!(ctrl.read()?, c2);

    let uploaded = cuda.upload_step_control_block(&c1)?;
    assert_eq!(uploaded.read()?, c1);
    Ok(())
}

// ============================================================================
// 2. TypedRopePlan / TypedRopeBackward + RopePlan / RopeBackward parity
// ============================================================================

#[test]
fn cuda_typed_rope_layouts_scalings_axes_partial_and_accumulate() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);

    let scalings = [
        ("none", RopeScaling::None),
        ("linear", RopeScaling::Linear { factor: 2.0 }),
        ("ntk", RopeScaling::NtkAware { factor: 4.0 }),
        (
            "yarn_auto",
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 64,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
            },
        ),
        (
            "yarn_explicit",
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 64,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: Some(1.25),
            },
        ),
    ];

    for (sname, scaling) in scalings {
        for rope_layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            for (seq_axis, dims, rdim) in [
                (1usize, [2usize, 136, 4, 64], 64usize),
                (2usize, [2usize, 4, 136, 64], 32usize), // partial rotary_dim < head_dim
            ] {
                let shape = Shape::new(dims)?;
                let layout = Layout::contiguous(dims)?;
                let spec = RopeSpec::new(&shape, seq_axis, Some(rdim), 10_000.0, 5)?
                    .with_layout(rope_layout)
                    .with_scaling(scaling)?;
                let total = shape.len();
                let x_raw = det_f32(total, 100 + seq_axis as u64, 0.6);
                let dy_raw = det_f32(total, 200 + rdim as u64, 0.5);
                let init_raw = det_f32(total, 300, 0.4);

                for &dtype in &dtypes {
                    let (atol, rtol) = rope_tols(dtype);
                    let x_h = make_typed(dtype, &dims, &x_raw)?;
                    let dy_h = make_typed(dtype, &dims, &dy_raw)?;
                    let init_h = make_typed(dtype, &dims, &init_raw)?;

                    let cpu_fwd = CpuTypedRopePlan::new(&spec, dtype, &layout, &layout)?;
                    let cpu_bwd =
                        CpuTypedRopeBackward::new(&spec, dtype, &layout, &layout, false, false)?;
                    let mut ref_y = TypedTensor::zeros(dtype, dims)?;
                    let mut ref_dx_ow = init_h.clone();
                    let mut ref_dx_ac = init_h.clone();
                    cpu_fwd.run(
                        &x_h.view(&layout)?,
                        None,
                        None,
                        None,
                        &mut ref_y.view_mut(&layout)?,
                    )?;
                    cpu_bwd.run(
                        &dy_h.view(&layout)?,
                        None,
                        None,
                        None,
                        &mut ref_dx_ow.view_mut(&layout)?,
                        GradientMode::Overwrite,
                    )?;
                    cpu_bwd.run(
                        &dy_h.view(&layout)?,
                        None,
                        None,
                        None,
                        &mut ref_dx_ac.view_mut(&layout)?,
                        GradientMode::Accumulate,
                    )?;

                    let x_d = cuda.upload_typed(&x_h)?;
                    let dy_d = cuda.upload_typed(&dy_h)?;
                    let mut y_d = cuda.zeros_typed(dtype, dims)?;
                    let mut dx_ow_d = cuda.upload_typed(&init_h)?;
                    let mut dx_ac_d = cuda.upload_typed(&init_h)?;

                    let g_fwd = TypedRopePlan::new(&cuda, dtype, &spec, &layout, &layout)?;
                    let g_bwd = TypedRopeBackward::new(&cuda, dtype, &spec, &layout, &layout)?;
                    assert!(!g_bwd.input_required());
                    g_fwd.run(&x_d.view(&layout)?, None, None, &mut y_d.view_mut(&layout)?)?;
                    g_bwd.run(
                        &dy_d.view(&layout)?,
                        None,
                        None,
                        &mut dx_ow_d.view_mut(&layout)?,
                        GradientMode::Overwrite,
                    )?;
                    g_bwd.run(
                        &dy_d.view(&layout)?,
                        None,
                        None,
                        &mut dx_ac_d.view_mut(&layout)?,
                        GradientMode::Accumulate,
                    )?;
                    cuda.synchronize()?;

                    let tag =
                        format!("rope {sname} {rope_layout:?} ax={seq_axis} r={rdim} {dtype:?}");
                    assert_close(
                        &dl_f32_vec(&cuda, &y_d)?,
                        &to_f32_vec(&ref_y),
                        atol,
                        rtol,
                        &format!("{tag} y"),
                    );
                    assert_close(
                        &dl_f32_vec(&cuda, &dx_ow_d)?,
                        &to_f32_vec(&ref_dx_ow),
                        atol,
                        rtol,
                        &format!("{tag} dx_ow"),
                    );
                    assert_close(
                        &dl_f32_vec(&cuda, &dx_ac_d)?,
                        &to_f32_vec(&ref_dx_ac),
                        atol * 2.0,
                        rtol * 2.0,
                        &format!("{tag} dx_ac"),
                    );
                }
            }
        }
    }

    // Legacy FP32 RopePlan / RopeBackward (HalfSplit & Interleaved, Overwrite & Accumulate).
    for rope_layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
        let dims = [2usize, 4, 68, 64];
        let shape = Shape::new(dims)?;
        let layout = Layout::contiguous(dims)?;
        let spec = RopeSpec::new(&shape, 2, Some(48), 10_000.0, 3)?.with_layout(rope_layout);
        let x_h = Tensor::from_vec(dims, det_f32(shape.len(), 401, 0.5))?;
        let dy_h = Tensor::from_vec(dims, det_f32(shape.len(), 402, 0.5))?;
        let init_h = Tensor::from_vec(dims, det_f32(shape.len(), 403, 0.3))?;
        let mut ref_y = Tensor::zeros(dims)?;
        let mut ref_dx = init_h.clone();
        CpuRopePlan::new(&spec, &layout, &layout)?
            .run(&x_h.view(&layout)?, &mut ref_y.view_mut(&layout)?)?;
        CpuRopeBackward::new(&spec, &layout, &layout)?.run(
            &dy_h.view(&layout)?,
            &mut ref_dx.view_mut(&layout)?,
            GradientMode::Accumulate,
        )?;

        let x_d = cuda.upload(&x_h)?;
        let dy_d = cuda.upload(&dy_h)?;
        let mut y_d = cuda.zeros(dims)?;
        let mut dx_d = cuda.upload(&init_h)?;
        RopePlan::new(&cuda, &spec, &layout, &layout)?
            .run(&x_d.view(&layout)?, &mut y_d.view_mut(&layout)?)?;
        RopeBackward::new(&cuda, &spec, &layout, &layout)?.run(
            &dy_d.view(&layout)?,
            &mut dx_d.view_mut(&layout)?,
            GradientMode::Accumulate,
        )?;
        cuda.synchronize()?;
        assert_close(
            cuda.download(&y_d)?.data(),
            ref_y.data(),
            3e-5,
            3e-5,
            "f32 RopePlan y",
        );
        assert_close(
            cuda.download(&dx_d)?.data(),
            ref_dx.data(),
            6e-5,
            6e-5,
            "f32 RopeBackward acc",
        );
    }
    Ok(())
}

#[test]
fn cuda_typed_rope_strided_packed_and_dynamic_offset() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);

    // 1. Strided views: (a) permuted [B, T, H, D] -> [B, H, T, D], (b) non-unit inner stride.
    let strided_cases = [
        (
            "permuted_bthd",
            [2usize, 24, 4, 32],
            Layout::contiguous([2, 24, 4, 32])?.permute(&[0, 2, 1, 3])?,
            2usize,
            24usize,
        ),
        (
            "nonunit_inner",
            [1usize, 2, 16, 32],
            Layout::contiguous([1, 2, 16, 32])?.slice(3, 0, 16, 2)?,
            2usize,
            12usize,
        ),
    ];
    for (cname, back_dims, view_l, seq_axis, rdim) in &strided_cases {
        let back_len: usize = back_dims.iter().product();
        let spec = RopeSpec::new(view_l.shape(), *seq_axis, Some(*rdim), 10_000.0, 2)?
            .with_layout(RopeLayout::Interleaved);
        let x_raw = det_f32(back_len, 501, 0.5);
        let dy_raw = det_f32(back_len, 502, 0.5);
        let init_raw = det_f32(back_len, 503, 0.3);

        for &dtype in &dtypes {
            let (atol, rtol) = rope_tols(dtype);
            let x_h = make_typed(dtype, back_dims, &x_raw)?;
            let dy_h = make_typed(dtype, back_dims, &dy_raw)?;
            let mut ref_y = make_typed(dtype, back_dims, &init_raw)?;
            let mut ref_dx = make_typed(dtype, back_dims, &init_raw)?;
            CpuTypedRopePlan::new(&spec, dtype, view_l, view_l)?.run(
                &x_h.view(view_l)?,
                None,
                None,
                None,
                &mut ref_y.view_mut(view_l)?,
            )?;
            CpuTypedRopeBackward::new(&spec, dtype, view_l, view_l, false, false)?.run(
                &dy_h.view(view_l)?,
                None,
                None,
                None,
                &mut ref_dx.view_mut(view_l)?,
                GradientMode::Accumulate,
            )?;

            let x_d = cuda.upload_typed(&x_h)?;
            let dy_d = cuda.upload_typed(&dy_h)?;
            let mut y_d = cuda.upload_typed(&make_typed(dtype, back_dims, &init_raw)?)?;
            let mut dx_d = cuda.upload_typed(&make_typed(dtype, back_dims, &init_raw)?)?;
            TypedRopePlan::new(&cuda, dtype, &spec, view_l, view_l)?.run(
                &x_d.view(view_l)?,
                None,
                None,
                &mut y_d.view_mut(view_l)?,
            )?;
            TypedRopeBackward::new(&cuda, dtype, &spec, view_l, view_l)?.run(
                &dy_d.view(view_l)?,
                None,
                None,
                &mut dx_d.view_mut(view_l)?,
                GradientMode::Accumulate,
            )?;
            cuda.synchronize()?;

            assert_close(
                &extract_strided_f32(&dl_f32_vec(&cuda, &y_d)?, view_l),
                &extract_strided_f32(&to_f32_vec(&ref_y), view_l),
                atol,
                rtol,
                &format!("strided rope {cname} {dtype:?} y"),
            );
            assert_close(
                &extract_strided_f32(&dl_f32_vec(&cuda, &dx_d)?, view_l),
                &extract_strided_f32(&to_f32_vec(&ref_dx), view_l),
                atol * 2.0,
                rtol * 2.0,
                &format!("strided rope {cname} {dtype:?} dx"),
            );
        }
    }

    // 2. Packed cu_seqlens (U32 & I64 with sentinels + exact 0.0 padded tail) + dynamic pos_offset
    //    (U32/I64 scalar AND reused DeviceStepControlBlock across multiple offsets!).
    let (b, t, h, d) = (1usize, 136usize, 4usize, 64usize);
    let dims = [b, t, h, d];
    let shape = Shape::new(dims)?;
    let layout = Layout::contiguous(dims)?;
    let max_segs = 5usize; // [0, 37, 66, 112, sentinel, sentinel], padded tail = 112..136
    let active_tokens = 112usize;
    let cu_u32_h = TypedTensor::U32(U32Tensor::from_vec(
        [max_segs + 1],
        vec![0, 37, 66, 112, u32::MAX, u32::MAX],
    )?);
    let cu_i64_h = TypedTensor::I64(IndexTensor::from_vec(
        [max_segs + 1],
        vec![0, 37, 66, 112, -1, -1],
    )?);
    let off_u32_h = TypedTensor::U32(U32Tensor::from_vec([1], vec![17u32])?);
    let off_i64_h = TypedTensor::I64(IndexTensor::from_vec([], vec![23i64])?);

    let cu_u32_d = cuda.upload_typed(&cu_u32_h)?;
    let cu_i64_d = cuda.upload_typed(&cu_i64_h)?;
    let off_u32_d = cuda.upload_typed(&off_u32_h)?;
    let off_i64_d = cuda.upload_typed(&off_i64_h)?;
    let mut ctrl_d = cuda.step_control_block()?;

    let x_raw = det_f32(shape.len(), 601, 0.5);
    let dy_raw = det_f32(shape.len(), 602, 0.5);
    let garbage_raw = det_f32(shape.len(), 603, 1.0);

    for &dtype in &dtypes {
        let (atol, rtol) = rope_tols(dtype);
        let x_h = make_typed(dtype, &dims, &x_raw)?;
        let dy_h = make_typed(dtype, &dims, &dy_raw)?;
        let garbage_h = make_typed(dtype, &dims, &garbage_raw)?;
        let x_d = cuda.upload_typed(&x_h)?;
        let dy_d = cuda.upload_typed(&dy_h)?;

        let spec = RopeSpec::new(&shape, 1, Some(d), 10_000.0, 0)?
            .with_layout(RopeLayout::Interleaved)
            .with_scaling(RopeScaling::Yarn {
                factor: 4.0,
                original_max_position_embeddings: 64,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
            })?
            .with_packed_segments(max_segs)?
            .with_dynamic_pos_offset();

        let cpu_fwd = CpuTypedRopePlan::new(&spec, dtype, &layout, &layout)?;
        let cpu_bwd = CpuTypedRopeBackward::new(&spec, dtype, &layout, &layout, true, true)?;
        let g_fwd = TypedRopePlan::new(&cuda, dtype, &spec, &layout, &layout)?;
        let g_bwd = TypedRopeBackward::new(&cuda, dtype, &spec, &layout, &layout)?;

        // Reuse the SAME CUDA plans across:
        //  (a) U32 cu_seqlens + U32 pos_offset + ctrl(pos_offset=0)
        //  (b) I64 cu_seqlens + I64 pos_offset + ctrl(pos_offset=37)
        //  (c) U32 cu_seqlens + None pos_offset + ctrl(pos_offset=128)
        let runs: [(
            &str,
            &TypedTensor,
            &DeviceTypedTensor,
            Option<(&TypedTensor, &DeviceTypedTensor)>,
            i32,
        ); 3] = [
            (
                "u32_cu_u32_off",
                &cu_u32_h,
                &cu_u32_d,
                Some((&off_u32_h, &off_u32_d)),
                0,
            ),
            (
                "i64_cu_i64_off_ctrl37",
                &cu_i64_h,
                &cu_i64_d,
                Some((&off_i64_h, &off_i64_d)),
                37,
            ),
            ("u32_cu_ctrl128", &cu_u32_h, &cu_u32_d, None, 128),
        ];

        for (rname, cu_h, cu_d, off_pair, ctrl_off) in runs {
            let ctrl_h = StepControlBlock::new().with_pos_offset(ctrl_off);
            ctrl_d.update(&ctrl_h)?;

            let mut ref_y = garbage_h.clone();
            let mut ref_dx = garbage_h.clone();
            cpu_fwd.run(
                &x_h.view(&layout)?,
                Some(cu_h),
                off_pair.map(|p| p.0),
                Some(&ctrl_h),
                &mut ref_y.view_mut(&layout)?,
            )?;
            cpu_bwd.run(
                &dy_h.view(&layout)?,
                Some(cu_h),
                off_pair.map(|p| p.0),
                Some(&ctrl_h),
                &mut ref_dx.view_mut(&layout)?,
                GradientMode::Overwrite,
            )?;

            let mut y_d = cuda.upload_typed(&garbage_h)?;
            let mut dx_d = cuda.upload_typed(&garbage_h)?;
            g_fwd.run_with_ctrl(
                &x_d.view(&layout)?,
                Some(cu_d),
                off_pair.map(|p| p.1),
                Some(&ctrl_d),
                &mut y_d.view_mut(&layout)?,
            )?;
            g_bwd.run_with_ctrl(
                &dy_d.view(&layout)?,
                Some(cu_d),
                off_pair.map(|p| p.1),
                Some(&ctrl_d),
                &mut dx_d.view_mut(&layout)?,
                GradientMode::Overwrite,
            )?;
            cuda.synchronize()?;

            let y_got = dl_f32_vec(&cuda, &y_d)?;
            let dx_got = dl_f32_vec(&cuda, &dx_d)?;
            assert_close(
                &y_got,
                &to_f32_vec(&ref_y),
                atol,
                rtol,
                &format!("packed rope {rname} {dtype:?} y"),
            );
            assert_close(
                &dx_got,
                &to_f32_vec(&ref_dx),
                atol,
                rtol,
                &format!("packed rope {rname} {dtype:?} dx"),
            );
            // Padded tail tokens [active_tokens..t] MUST be exact 0.0 (even over prefilled garbage!).
            let tail_start = active_tokens * h * d;
            assert_exact_zero(
                &y_got[tail_start..],
                &format!("packed rope {rname} {dtype:?} y tail"),
            );
            assert_exact_zero(
                &dx_got[tail_start..],
                &format!("packed rope {rname} {dtype:?} dx tail"),
            );
        }
    }
    Ok(())
}

// ============================================================================
// Shared MaskedSdpa CPU-vs-CUDA parity helper
// ============================================================================

fn check_masked_sdpa_parity(
    cuda: &Cuda,
    label: &str,
    spec: SdpaSpec,
    dtype: DType,
    q_h: &TypedTensor,
    k_h: &TypedTensor,
    v_h: &TypedTensor,
    dy_h: &TypedTensor,
    lq: &Layout,
    lkv: &Layout,
    mask_h: Option<&TypedTensor>,
    check_single_operand: bool,
    check_accumulate: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
    let (atol, rtol) = sdpa_tols(dtype);
    let has_bias = matches!(spec.mask(), SdpaMask::AdditiveBias { .. });
    let bias_info = match spec.mask() {
        SdpaMask::AdditiveBias { bias_dtype, .. } => {
            let m = mask_h.expect("AdditiveBias requires mask tensor");
            Some((bias_dtype, Layout::contiguous(m.shape().dims())?))
        }
        _ => None,
    };

    // CPU reference forward & backward (Overwrite)
    let cpu_fwd = CpuMaskedSdpaPlan::new(spec, dtype, lq, lkv, lkv, lq)?;
    let cpu_bq = CpuMaskedSdpaBackward::new(SdpaOperand::Query, spec, dtype, lq, lkv, lkv, lq, lq)?;
    let cpu_bk = CpuMaskedSdpaBackward::new(SdpaOperand::Key, spec, dtype, lq, lkv, lkv, lq, lkv)?;
    let cpu_bv =
        CpuMaskedSdpaBackward::new(SdpaOperand::Value, spec, dtype, lq, lkv, lkv, lq, lkv)?;

    let mut ref_o = TypedTensor::zeros(dtype, q_h.shape().dims())?;
    let mut ref_dq = TypedTensor::zeros(dtype, q_h.shape().dims())?;
    let mut ref_dk = TypedTensor::zeros(dtype, k_h.shape().dims())?;
    let mut ref_dv = TypedTensor::zeros(dtype, v_h.shape().dims())?;
    cpu_fwd.run(
        &q_h.view(lq)?,
        &k_h.view(lkv)?,
        &v_h.view(lkv)?,
        mask_h,
        None,
        &mut ref_o.view_mut(lq)?,
    )?;
    cpu_bq.run(
        Some(&q_h.view(lq)?),
        Some(&k_h.view(lkv)?),
        Some(&v_h.view(lkv)?),
        mask_h,
        None,
        &dy_h.view(lq)?,
        &mut ref_dq.view_mut(lq)?,
        GradientMode::Overwrite,
    )?;
    cpu_bk.run(
        Some(&q_h.view(lq)?),
        Some(&k_h.view(lkv)?),
        Some(&v_h.view(lkv)?),
        mask_h,
        None,
        &dy_h.view(lq)?,
        &mut ref_dk.view_mut(lkv)?,
        GradientMode::Overwrite,
    )?;
    cpu_bv.run(
        Some(&q_h.view(lq)?),
        Some(&k_h.view(lkv)?),
        None,
        mask_h,
        None,
        &dy_h.view(lq)?,
        &mut ref_dv.view_mut(lkv)?,
        GradientMode::Overwrite,
    )?;

    let ref_db = if let Some((bdt, ref bl)) = bias_info {
        let cpu_bb =
            CpuMaskedSdpaBackward::new(SdpaOperand::Bias, spec, dtype, lq, lkv, lkv, lq, bl)?;
        let mut db = TypedTensor::zeros(bdt, bl.shape().dims())?;
        cpu_bb.run(
            Some(&q_h.view(lq)?),
            Some(&k_h.view(lkv)?),
            Some(&v_h.view(lkv)?),
            mask_h,
            None,
            &dy_h.view(lq)?,
            &mut db.view_mut(bl)?,
            GradientMode::Overwrite,
        )?;
        Some(db)
    } else {
        None
    };

    // CUDA forward (saving LSE) + fused run_all backward
    let q_d = cuda.upload_typed(q_h)?;
    let k_d = cuda.upload_typed(k_h)?;
    let v_d = cuda.upload_typed(v_h)?;
    let dy_d = cuda.upload_typed(dy_h)?;
    let mask_d = mask_h.map(|m| cuda.upload_typed(m)).transpose()?;

    let mut o_d = cuda.zeros_typed(dtype, q_h.shape().dims())?;
    let mut lse_d = cuda.zeros([spec.batch() * spec.num_heads(), spec.seq_q()])?;
    let mut dq_d = cuda.zeros_typed(dtype, q_h.shape().dims())?;
    let mut dk_d = cuda.zeros_typed(dtype, k_h.shape().dims())?;
    let mut dv_d = cuda.zeros_typed(dtype, v_h.shape().dims())?;
    let mut db_d = bias_info
        .as_ref()
        .map(|(bdt, bl)| cuda.zeros_typed(*bdt, bl.shape().dims()))
        .transpose()?;

    let g_fwd = MaskedSdpaPlan::new(cuda, dtype, spec, lq, lkv, lkv, lq)?;
    let mut g_bwd = MaskedSdpaBackward::new_all(cuda, dtype, spec, lq, lkv, lkv, lq)?;

    g_fwd.run_saving_lse(
        &q_d.view(lq)?,
        &k_d.view(lkv)?,
        &v_d.view(lkv)?,
        mask_d.as_ref(),
        None,
        &mut o_d.view_mut(lq)?,
        &mut lse_d,
    )?;
    {
        let mut dq_v = dq_d.view_mut(lq)?;
        let mut dk_v = dk_d.view_mut(lkv)?;
        let mut dv_v = dv_d.view_mut(lkv)?;
        g_bwd.run_all(
            &q_d.view(lq)?,
            &k_d.view(lkv)?,
            Some(&v_d.view(lkv)?),
            Some(&o_d.view(lq)?),
            Some(&lse_d),
            mask_d.as_ref(),
            None,
            &dy_d.view(lq)?,
            Some(&mut dq_v),
            Some(&mut dk_v),
            Some(&mut dv_v),
            db_d.as_mut(),
            GradientMode::Overwrite,
            GradientMode::Overwrite,
            GradientMode::Overwrite,
            GradientMode::Overwrite,
        )?;
    }
    cuda.synchronize()?;

    let o_got = extract_strided_f32(&dl_f32_vec(cuda, &o_d)?, lq);
    let dq_got = extract_strided_f32(&dl_f32_vec(cuda, &dq_d)?, lq);
    let dk_got = extract_strided_f32(&dl_f32_vec(cuda, &dk_d)?, lkv);
    let dv_got = extract_strided_f32(&dl_f32_vec(cuda, &dv_d)?, lkv);
    let db_got = db_d.as_ref().map(|t| dl_f32_vec(cuda, t)).transpose()?;

    assert_close(
        &o_got,
        &extract_strided_f32(&to_f32_vec(&ref_o), lq),
        atol,
        rtol,
        &format!("{label} {dtype:?} O"),
    );
    assert_close(
        &dq_got,
        &extract_strided_f32(&to_f32_vec(&ref_dq), lq),
        atol * 1.5,
        rtol * 1.5,
        &format!("{label} {dtype:?} dQ"),
    );
    assert_close(
        &dk_got,
        &extract_strided_f32(&to_f32_vec(&ref_dk), lkv),
        atol * 2.0,
        rtol * 2.0,
        &format!("{label} {dtype:?} dK"),
    );
    assert_close(
        &dv_got,
        &extract_strided_f32(&to_f32_vec(&ref_dv), lkv),
        atol * 2.0,
        rtol * 2.0,
        &format!("{label} {dtype:?} dV"),
    );
    if let (Some(got_b), Some(ref_b)) = (db_got.as_ref(), ref_db.as_ref()) {
        assert_close(
            got_b,
            &to_f32_vec(ref_b),
            atol * 2.5,
            rtol * 2.5,
            &format!("{label} {dtype:?} dBias"),
        );
    }

    // Optional Accumulate check: running a second time with Accumulate should yield 2x Overwrite.
    if check_accumulate {
        {
            let mut dq_v = dq_d.view_mut(lq)?;
            let mut dk_v = dk_d.view_mut(lkv)?;
            let mut dv_v = dv_d.view_mut(lkv)?;
            g_bwd.run_all(
                &q_d.view(lq)?,
                &k_d.view(lkv)?,
                Some(&v_d.view(lkv)?),
                Some(&o_d.view(lq)?),
                Some(&lse_d),
                mask_d.as_ref(),
                None,
                &dy_d.view(lq)?,
                Some(&mut dq_v),
                Some(&mut dk_v),
                Some(&mut dv_v),
                db_d.as_mut(),
                GradientMode::Accumulate,
                GradientMode::Accumulate,
                GradientMode::Accumulate,
                GradientMode::Accumulate,
            )?;
        }
        cuda.synchronize()?;
        let dq2: Vec<f32> = dq_got.iter().map(|&v| v * 2.0).collect();
        let dk2: Vec<f32> = dk_got.iter().map(|&v| v * 2.0).collect();
        let dv2: Vec<f32> = dv_got.iter().map(|&v| v * 2.0).collect();
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &dq_d)?, lq),
            &dq2,
            atol * 2.5,
            rtol * 2.5,
            &format!("{label} {dtype:?} dQ acc"),
        );
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &dk_d)?, lkv),
            &dk2,
            atol * 2.5,
            rtol * 2.5,
            &format!("{label} {dtype:?} dK acc"),
        );
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &dv_d)?, lkv),
            &dv2,
            atol * 2.5,
            rtol * 2.5,
            &format!("{label} {dtype:?} dV acc"),
        );
        if let (Some(db_t), Some(got_b)) = (db_d.as_ref(), db_got.as_ref()) {
            let db2: Vec<f32> = got_b.iter().map(|&v| v * 2.0).collect();
            assert_close(
                &dl_f32_vec(cuda, db_t)?,
                &db2,
                atol * 3.0,
                rtol * 3.0,
                &format!("{label} {dtype:?} dBias acc"),
            );
        }
    }

    // Optional single-operand MaskedSdpaBackward::new + run check (including recompute-LSE path).
    if check_single_operand {
        let mut s_dq = cuda.zeros_typed(dtype, q_h.shape().dims())?;
        let mut s_dk = cuda.zeros_typed(dtype, k_h.shape().dims())?;
        let mut s_dv = cuda.zeros_typed(dtype, v_h.shape().dims())?;
        let mut bq_s =
            MaskedSdpaBackward::new(cuda, dtype, SdpaOperand::Query, spec, lq, lkv, lkv, lq, lq)?;
        let mut bk_s =
            MaskedSdpaBackward::new(cuda, dtype, SdpaOperand::Key, spec, lq, lkv, lkv, lq, lkv)?;
        let mut bv_s =
            MaskedSdpaBackward::new(cuda, dtype, SdpaOperand::Value, spec, lq, lkv, lkv, lq, lkv)?;
        bq_s.run(
            Some(&q_d.view(lq)?),
            Some(&k_d.view(lkv)?),
            Some(&v_d.view(lkv)?),
            mask_d.as_ref(),
            &dy_d.view(lq)?,
            &mut s_dq.view_mut(lq)?,
            GradientMode::Overwrite,
        )?;
        bk_s.run(
            Some(&q_d.view(lq)?),
            Some(&k_d.view(lkv)?),
            Some(&v_d.view(lkv)?),
            mask_d.as_ref(),
            &dy_d.view(lq)?,
            &mut s_dk.view_mut(lkv)?,
            GradientMode::Overwrite,
        )?;
        bv_s.run(
            Some(&q_d.view(lq)?),
            Some(&k_d.view(lkv)?),
            None,
            mask_d.as_ref(),
            &dy_d.view(lq)?,
            &mut s_dv.view_mut(lkv)?,
            GradientMode::Overwrite,
        )?;
        let s_db = if has_bias {
            let (bdt, bl) = bias_info.as_ref().unwrap();
            let mut db_t = cuda.zeros_typed(*bdt, bl.shape().dims())?;
            let mut bb_s = MaskedSdpaBackward::new(
                cuda,
                dtype,
                SdpaOperand::Bias,
                spec,
                lq,
                lkv,
                lkv,
                lq,
                bl,
            )?;
            bb_s.run(
                Some(&q_d.view(lq)?),
                Some(&k_d.view(lkv)?),
                Some(&v_d.view(lkv)?),
                mask_d.as_ref(),
                &dy_d.view(lq)?,
                &mut db_t.view_mut(bl)?,
                GradientMode::Overwrite,
            )?;
            Some(db_t)
        } else {
            None
        };
        cuda.synchronize()?;
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &s_dq)?, lq),
            &extract_strided_f32(&to_f32_vec(&ref_dq), lq),
            atol * 1.5,
            rtol * 1.5,
            &format!("{label} {dtype:?} single dQ"),
        );
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &s_dk)?, lkv),
            &extract_strided_f32(&to_f32_vec(&ref_dk), lkv),
            atol * 2.0,
            rtol * 2.0,
            &format!("{label} {dtype:?} single dK"),
        );
        assert_close(
            &extract_strided_f32(&dl_f32_vec(cuda, &s_dv)?, lkv),
            &extract_strided_f32(&to_f32_vec(&ref_dv), lkv),
            atol * 2.0,
            rtol * 2.0,
            &format!("{label} {dtype:?} single dV"),
        );
        if let (Some(got_b), Some(ref_b)) = (s_db.as_ref(), ref_db.as_ref()) {
            assert_close(
                &dl_f32_vec(cuda, got_b)?,
                &to_f32_vec(ref_b),
                atol * 2.5,
                rtol * 2.5,
                &format!("{label} {dtype:?} single dBias"),
            );
        }
    }

    Ok((o_got, dq_got, dk_got, dv_got, db_got))
}

// ============================================================================
// 3. MaskedSdpa: SlidingWindow & StreamingChunk (multi-tile, TC D={32,64,96,128}, non-TC D=48, strided)
// ============================================================================

#[test]
fn cuda_masked_sdpa_sliding_window_and_streaming_chunk() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);

    // SlidingWindow matrix covering D in {32, 64, 96, 128} (Tensor Core) + D = 48 (non-TC fallback),
    // MHA & GQA, causal / symmetric / unbounded right, multi-tile T >= 132.
    let sw_configs: &[(
        &str,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        SdpaMask,
        bool,
    )] = &[
        (
            "sw_d32_causal_mha",
            1,
            2,
            2,
            136,
            136,
            32,
            SdpaMask::SlidingWindow {
                left: 48,
                right: Some(0),
            },
            false,
        ),
        (
            "sw_d64_sym_gqa",
            2,
            4,
            2,
            136,
            136,
            64,
            SdpaMask::SlidingWindow {
                left: 40,
                right: Some(40),
            },
            true,
        ),
        (
            "sw_d96_unbounded_gqa",
            1,
            4,
            2,
            136,
            136,
            96,
            SdpaMask::SlidingWindow {
                left: 56,
                right: None,
            },
            false,
        ),
        (
            "sw_d128_causal_gqa",
            1,
            4,
            2,
            136,
            136,
            128,
            SdpaMask::SlidingWindow {
                left: 64,
                right: Some(0),
            },
            false,
        ),
        (
            "sw_d48_nontc_rect",
            1,
            4,
            2,
            68,
            136,
            48,
            SdpaMask::SlidingWindow {
                left: 36,
                right: Some(12),
            },
            true,
        ),
    ];

    for &(name, b, h, hkv, tq, tk, d, mask, do_extra) in sw_configs {
        let spec = SdpaSpec::new_masked(b, h, hkv, tq, tk, d, None, mask)?;
        let lq = Layout::contiguous([b, h, tq, d])?;
        let lkv = Layout::contiguous([b, hkv, tk, d])?;
        let q_raw = det_f32(b * h * tq * d, 1001 + d as u64, 0.4);
        let k_raw = det_f32(b * hkv * tk * d, 1002 + d as u64, 0.4);
        let v_raw = det_f32(b * hkv * tk * d, 1003 + d as u64, 0.4);
        let dy_raw = det_f32(b * h * tq * d, 1004 + d as u64, 0.4);

        for &dtype in &dtypes {
            let q_h = make_typed(dtype, &[b, h, tq, d], &q_raw)?;
            let k_h = make_typed(dtype, &[b, hkv, tk, d], &k_raw)?;
            let v_h = make_typed(dtype, &[b, hkv, tk, d], &v_raw)?;
            let dy_h = make_typed(dtype, &[b, h, tq, d], &dy_raw)?;
            check_masked_sdpa_parity(
                &cuda, name, spec, dtype, &q_h, &k_h, &v_h, &dy_h, &lq, &lkv, None, do_extra,
                do_extra,
            )?;
        }
    }

    // Strided permuted [B, T, H, D] -> permute([0, 2, 1, 3]) SlidingWindow view (multi-tile T=136, D=64).
    {
        let (b, h, hkv, t, d) = (1usize, 4usize, 2usize, 136usize, 64usize);
        let spec = SdpaSpec::new_masked(
            b,
            h,
            hkv,
            t,
            t,
            d,
            None,
            SdpaMask::SlidingWindow {
                left: 48,
                right: Some(0),
            },
        )?;
        let lq = Layout::contiguous([b, t, h, d])?.permute(&[0, 2, 1, 3])?;
        let lkv = Layout::contiguous([b, t, hkv, d])?.permute(&[0, 2, 1, 3])?;
        let q_raw = det_f32(b * t * h * d, 1101, 0.4);
        let k_raw = det_f32(b * t * hkv * d, 1102, 0.4);
        let v_raw = det_f32(b * t * hkv * d, 1103, 0.4);
        let dy_raw = det_f32(b * t * h * d, 1104, 0.4);
        for &dtype in &dtypes {
            let q_h = make_typed(dtype, &[b, t, h, d], &q_raw)?;
            let k_h = make_typed(dtype, &[b, t, hkv, d], &k_raw)?;
            let v_h = make_typed(dtype, &[b, t, hkv, d], &v_raw)?;
            let dy_h = make_typed(dtype, &[b, t, h, d], &dy_raw)?;
            check_masked_sdpa_parity(
                &cuda,
                "sw_strided_bthd",
                spec,
                dtype,
                &q_h,
                &k_h,
                &v_h,
                &dy_h,
                &lq,
                &lkv,
                None,
                false,
                true,
            )?;
        }
    }

    // StreamingChunk: causal_in_chunk = false & true, left_chunks = 0 & 2, D = 64 & 128, T = 136.
    let sc_configs: &[(&str, usize, usize, usize, bool)] = &[
        ("sc_d64_lc2_noncausal", 64, 32, 2, false),
        ("sc_d64_lc0_causal", 64, 32, 0, true),
        ("sc_d128_lc2_causal", 128, 32, 2, true),
    ];
    for &(name, d, chunk_size, left_chunks, causal_in_chunk) in sc_configs {
        let (b, h, hkv, t) = (1usize, 4usize, 2usize, 136usize);
        let spec = SdpaSpec::new_masked(
            b,
            h,
            hkv,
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
        let lq = Layout::contiguous([b, h, t, d])?;
        let lkv = Layout::contiguous([b, hkv, t, d])?;
        let q_raw = det_f32(b * h * t * d, 1201 + d as u64, 0.4);
        let k_raw = det_f32(b * hkv * t * d, 1202 + d as u64, 0.4);
        let v_raw = det_f32(b * hkv * t * d, 1203 + d as u64, 0.4);
        let dy_raw = det_f32(b * h * t * d, 1204 + d as u64, 0.4);
        for &dtype in &dtypes {
            let q_h = make_typed(dtype, &[b, h, t, d], &q_raw)?;
            let k_h = make_typed(dtype, &[b, hkv, t, d], &k_raw)?;
            let v_h = make_typed(dtype, &[b, hkv, t, d], &v_raw)?;
            let dy_h = make_typed(dtype, &[b, h, t, d], &dy_raw)?;
            check_masked_sdpa_parity(
                &cuda,
                name,
                spec,
                dtype,
                &q_h,
                &k_h,
                &v_h,
                &dy_h,
                &lq,
                &lkv,
                None,
                d == 64 && !causal_in_chunk,
                false,
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// 4. MaskedSdpa: PackedCuSeqlens (U32 & I64, causal/non-causal, window_left, dynamic reuse)
// ============================================================================

#[test]
fn cuda_masked_sdpa_packed_cu_seqlens() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);
    let (b, h, hkv, t) = (1usize, 4usize, 2usize, 136usize);
    let max_segs = 5usize;
    let active1 = 112usize; // [0, 35, 64, 112, sentinel, sentinel] -> tail 112..136
    let cu_u32_1 = TypedTensor::U32(U32Tensor::from_vec(
        [max_segs + 1],
        vec![0, 35, 64, 112, u32::MAX, u32::MAX],
    )?);
    let cu_i64_1 = TypedTensor::I64(IndexTensor::from_vec(
        [max_segs + 1],
        vec![0, 35, 64, 112, -1, -1],
    )?);

    let configs: &[(&str, usize, bool, Option<usize>, &TypedTensor)] = &[
        ("packed_d64_causal_u32", 64, true, None, &cu_u32_1),
        ("packed_d64_noncausal_i64", 64, false, None, &cu_i64_1),
        ("packed_d128_causal_win_u32", 128, true, Some(32), &cu_u32_1),
    ];

    for &(name, d, is_causal, window_left, cu_h) in configs {
        let spec = SdpaSpec::new_masked(
            b,
            h,
            hkv,
            t,
            t,
            d,
            None,
            SdpaMask::PackedCuSeqlens {
                max_segments: max_segs,
                is_causal,
                window_left,
            },
        )?;
        let lq = Layout::contiguous([b, h, t, d])?;
        let lkv = Layout::contiguous([b, hkv, t, d])?;
        let q_raw = det_f32(b * h * t * d, 2001 + d as u64, 0.4);
        let k_raw = det_f32(b * hkv * t * d, 2002 + d as u64, 0.4);
        let v_raw = det_f32(b * hkv * t * d, 2003 + d as u64, 0.4);
        let dy_raw = det_f32(b * h * t * d, 2004 + d as u64, 0.4);

        for &dtype in &dtypes {
            let q_h = make_typed(dtype, &[b, h, t, d], &q_raw)?;
            let k_h = make_typed(dtype, &[b, hkv, t, d], &k_raw)?;
            let v_h = make_typed(dtype, &[b, hkv, t, d], &v_raw)?;
            let dy_h = make_typed(dtype, &[b, h, t, d], &dy_raw)?;
            let (o_got, dq_got, dk_got, dv_got, _) = check_masked_sdpa_parity(
                &cuda,
                name,
                spec,
                dtype,
                &q_h,
                &k_h,
                &v_h,
                &dy_h,
                &lq,
                &lkv,
                Some(cu_h),
                d == 64 && is_causal,
                false,
            )?;
            // Padded tail tokens [active1..t] MUST be exact 0.0 in O, dQ, dK, dV.
            for hi in 0..h {
                for ti in active1..t {
                    let off = (hi * t + ti) * d;
                    assert_exact_zero(&o_got[off..off + d], &format!("{name} {dtype:?} O tail"));
                    assert_exact_zero(&dq_got[off..off + d], &format!("{name} {dtype:?} dQ tail"));
                }
            }
            for hi in 0..hkv {
                for ti in active1..t {
                    let off = (hi * t + ti) * d;
                    assert_exact_zero(&dk_got[off..off + d], &format!("{name} {dtype:?} dK tail"));
                    assert_exact_zero(&dv_got[off..off + d], &format!("{name} {dtype:?} dV tail"));
                }
            }
        }
    }

    // Dynamic cu_seqlens mutation on the SAME prepared MaskedSdpaPlan & MaskedSdpaBackward
    // without re-preparing!
    let d = 64usize;
    let spec = SdpaSpec::new_masked(
        b,
        h,
        hkv,
        t,
        t,
        d,
        None,
        SdpaMask::PackedCuSeqlens {
            max_segments: max_segs,
            is_causal: true,
            window_left: Some(40),
        },
    )?;
    let lq = Layout::contiguous([b, h, t, d])?;
    let lkv = Layout::contiguous([b, hkv, t, d])?;
    let q_raw = det_f32(b * h * t * d, 2101, 0.4);
    let k_raw = det_f32(b * hkv * t * d, 2102, 0.4);
    let v_raw = det_f32(b * hkv * t * d, 2103, 0.4);
    let dy_raw = det_f32(b * h * t * d, 2104, 0.4);

    let schedules: [(&str, [u32; 6], usize); 2] = [
        ("sched_a", [0, 48, 88, 124, u32::MAX, u32::MAX], 124),
        ("sched_b", [0, 22, 55, 79, 98, u32::MAX], 98),
    ];

    for &dtype in &dtypes {
        let (atol, rtol) = sdpa_tols(dtype);
        let q_h = make_typed(dtype, &[b, h, t, d], &q_raw)?;
        let k_h = make_typed(dtype, &[b, hkv, t, d], &k_raw)?;
        let v_h = make_typed(dtype, &[b, hkv, t, d], &v_raw)?;
        let dy_h = make_typed(dtype, &[b, h, t, d], &dy_raw)?;
        let q_d = cuda.upload_typed(&q_h)?;
        let k_d = cuda.upload_typed(&k_h)?;
        let v_d = cuda.upload_typed(&v_h)?;
        let dy_d = cuda.upload_typed(&dy_h)?;
        let mut o_d = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut lse_d = cuda.zeros([b * h, t])?;
        let mut dq_d = cuda.zeros_typed(dtype, [b, h, t, d])?;
        let mut dk_d = cuda.zeros_typed(dtype, [b, hkv, t, d])?;
        let mut dv_d = cuda.zeros_typed(dtype, [b, hkv, t, d])?;
        let mut cu_d = cuda.zeros_typed(DType::U32, [max_segs + 1])?;

        // Prepare ONE set of CUDA plans and reuse across both schedules.
        let g_fwd = MaskedSdpaPlan::new(&cuda, dtype, spec, &lq, &lkv, &lkv, &lq)?;
        let mut g_bwd = MaskedSdpaBackward::new_all(&cuda, dtype, spec, &lq, &lkv, &lkv, &lq)?;
        let c_fwd = CpuMaskedSdpaPlan::new(spec, dtype, &lq, &lkv, &lkv, &lq)?;
        let c_bq =
            CpuMaskedSdpaBackward::new(SdpaOperand::Query, spec, dtype, &lq, &lkv, &lkv, &lq, &lq)?;
        let c_bk =
            CpuMaskedSdpaBackward::new(SdpaOperand::Key, spec, dtype, &lq, &lkv, &lkv, &lq, &lkv)?;
        let c_bv = CpuMaskedSdpaBackward::new(
            SdpaOperand::Value,
            spec,
            dtype,
            &lq,
            &lkv,
            &lkv,
            &lq,
            &lkv,
        )?;

        for (sname, vals, active) in schedules {
            let cu_u32 = U32Tensor::from_vec([max_segs + 1], vals.to_vec())?;
            if let DeviceTypedTensor::U32(ref mut dev_u32) = cu_d {
                cuda.copy_u32_from_host(&cu_u32, dev_u32)?;
            }
            let cu_h = TypedTensor::U32(cu_u32);

            let mut ref_o = TypedTensor::zeros(dtype, [b, h, t, d])?;
            let mut ref_dq = TypedTensor::zeros(dtype, [b, h, t, d])?;
            let mut ref_dk = TypedTensor::zeros(dtype, [b, hkv, t, d])?;
            let mut ref_dv = TypedTensor::zeros(dtype, [b, hkv, t, d])?;
            c_fwd.run(
                &q_h.view(&lq)?,
                &k_h.view(&lkv)?,
                &v_h.view(&lkv)?,
                Some(&cu_h),
                None,
                &mut ref_o.view_mut(&lq)?,
            )?;
            c_bq.run(
                Some(&q_h.view(&lq)?),
                Some(&k_h.view(&lkv)?),
                Some(&v_h.view(&lkv)?),
                Some(&cu_h),
                None,
                &dy_h.view(&lq)?,
                &mut ref_dq.view_mut(&lq)?,
                GradientMode::Overwrite,
            )?;
            c_bk.run(
                Some(&q_h.view(&lq)?),
                Some(&k_h.view(&lkv)?),
                Some(&v_h.view(&lkv)?),
                Some(&cu_h),
                None,
                &dy_h.view(&lq)?,
                &mut ref_dk.view_mut(&lkv)?,
                GradientMode::Overwrite,
            )?;
            c_bv.run(
                Some(&q_h.view(&lq)?),
                Some(&k_h.view(&lkv)?),
                None,
                Some(&cu_h),
                None,
                &dy_h.view(&lq)?,
                &mut ref_dv.view_mut(&lkv)?,
                GradientMode::Overwrite,
            )?;

            g_fwd.run_saving_lse(
                &q_d.view(&lq)?,
                &k_d.view(&lkv)?,
                &v_d.view(&lkv)?,
                Some(&cu_d),
                None,
                &mut o_d.view_mut(&lq)?,
                &mut lse_d,
            )?;
            {
                let mut dq_v = dq_d.view_mut(&lq)?;
                let mut dk_v = dk_d.view_mut(&lkv)?;
                let mut dv_v = dv_d.view_mut(&lkv)?;
                g_bwd.run_all(
                    &q_d.view(&lq)?,
                    &k_d.view(&lkv)?,
                    Some(&v_d.view(&lkv)?),
                    Some(&o_d.view(&lq)?),
                    Some(&lse_d),
                    Some(&cu_d),
                    None,
                    &dy_d.view(&lq)?,
                    Some(&mut dq_v),
                    Some(&mut dk_v),
                    Some(&mut dv_v),
                    None,
                    GradientMode::Overwrite,
                    GradientMode::Overwrite,
                    GradientMode::Overwrite,
                    GradientMode::Overwrite,
                )?;
            }
            cuda.synchronize()?;

            let o_got = dl_f32_vec(&cuda, &o_d)?;
            let dq_got = dl_f32_vec(&cuda, &dq_d)?;
            let dk_got = dl_f32_vec(&cuda, &dk_d)?;
            let dv_got = dl_f32_vec(&cuda, &dv_d)?;
            assert_close(
                &o_got,
                &to_f32_vec(&ref_o),
                atol,
                rtol,
                &format!("reuse {sname} {dtype:?} O"),
            );
            assert_close(
                &dq_got,
                &to_f32_vec(&ref_dq),
                atol * 1.5,
                rtol * 1.5,
                &format!("reuse {sname} {dtype:?} dQ"),
            );
            assert_close(
                &dk_got,
                &to_f32_vec(&ref_dk),
                atol * 2.0,
                rtol * 2.0,
                &format!("reuse {sname} {dtype:?} dK"),
            );
            assert_close(
                &dv_got,
                &to_f32_vec(&ref_dv),
                atol * 2.0,
                rtol * 2.0,
                &format!("reuse {sname} {dtype:?} dV"),
            );
            for hi in 0..h {
                for ti in active..t {
                    let off = (hi * t + ti) * d;
                    assert_exact_zero(&o_got[off..off + d], &format!("reuse {sname} O tail"));
                    assert_exact_zero(&dq_got[off..off + d], &format!("reuse {sname} dQ tail"));
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 5. MaskedSdpa: BoolMask (2D & 4D, tile-skip, all-False rows) & AdditiveBias (-inf rows, dBias)
// ============================================================================

#[test]
fn cuda_masked_sdpa_bool_mask_and_additive_bias() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);

    // 1. BoolMask: 2D [T, T] + 4D broadcast [B, H, T, T] with sparse tile-skip AND all-False rows!
    for (name, b, h, hkv, t, d, mb, mh, is_2d) in [
        (
            "bool_2d_d64",
            1usize,
            4usize,
            2usize,
            136usize,
            64usize,
            1usize,
            1usize,
            true,
        ),
        ("bool_4d_d64", 2, 4, 2, 136, 64, 2, 4, false),
        ("bool_4d_bcast_d128", 2, 2, 2, 136, 128, 1, 2, false),
    ] {
        let mut mask_vals = Vec::with_capacity(mb * mh * t * t);
        let tail_start = t - 24; // full trailing all-False rows
        for bi in 0..mb {
            for hi in 0..mh {
                let parity = (bi + hi) % 2;
                for i in 0..t {
                    // Isolated all-False row i = 17 inside active tile + trailing all-False rows.
                    let all_false = i == 17 || i >= tail_start;
                    let diag_blk = i / 64;
                    let n_blk = (t / 64).max(1);
                    let alt_blk = (diag_blk + 1 + parity) % n_blk;
                    for j in 0..t {
                        let keep = if all_false {
                            false
                        } else {
                            let bj = j / 64;
                            (bj == diag_blk && j <= i) || (bj == alt_blk && (j % 64) < 24)
                        };
                        mask_vals.push(keep);
                    }
                }
            }
        }
        let mask_h = if is_2d {
            TypedTensor::Bool(BoolTensor::from_vec([t, t], mask_vals)?)
        } else {
            TypedTensor::Bool(BoolTensor::from_vec([mb, mh, t, t], mask_vals)?)
        };
        let spec = SdpaSpec::new_masked(
            b,
            h,
            hkv,
            t,
            t,
            d,
            None,
            SdpaMask::BoolMask {
                mask_batch: mb,
                mask_heads: mh,
            },
        )?;
        let lq = Layout::contiguous([b, h, t, d])?;
        let lkv = Layout::contiguous([b, hkv, t, d])?;
        let q_raw = det_f32(b * h * t * d, 3001 + d as u64, 0.4);
        let k_raw = det_f32(b * hkv * t * d, 3002 + d as u64, 0.4);
        let v_raw = det_f32(b * hkv * t * d, 3003 + d as u64, 0.4);
        let dy_raw = det_f32(b * h * t * d, 3004 + d as u64, 0.4);

        for &dtype in &dtypes {
            let q_h = make_typed(dtype, &[b, h, t, d], &q_raw)?;
            let k_h = make_typed(dtype, &[b, hkv, t, d], &k_raw)?;
            let v_h = make_typed(dtype, &[b, hkv, t, d], &v_raw)?;
            let dy_h = make_typed(dtype, &[b, h, t, d], &dy_raw)?;
            let (o_got, dq_got, _, _, _) = check_masked_sdpa_parity(
                &cuda,
                name,
                spec,
                dtype,
                &q_h,
                &k_h,
                &v_h,
                &dy_h,
                &lq,
                &lkv,
                Some(&mask_h),
                is_2d,
                is_2d,
            )?;
            // All-False rows (i = 17 and i >= tail_start) MUST be exact 0.0 with 0 NaNs.
            for bi in 0..b {
                for hi in 0..h {
                    for i in std::iter::once(17).chain(tail_start..t) {
                        let off = ((bi * h + hi) * t + i) * d;
                        assert_exact_zero(
                            &o_got[off..off + d],
                            &format!("{name} {dtype:?} all-False O"),
                        );
                        assert_exact_zero(
                            &dq_got[off..off + d],
                            &format!("{name} {dtype:?} all-False dQ"),
                        );
                    }
                }
            }
        }
    }

    // 2. AdditiveBias: F32, F16, and (when supported) Bf16 biases, 2D & 4D broadcast,
    //    -inf rows -> exact 0.0 & 0 NaNs, differentiable dBias (Overwrite & Accumulate).
    for (name, b, h, hkv, t, d, mb, mh, is_2d) in [
        (
            "bias_2d_d64",
            1usize,
            4usize,
            2usize,
            136usize,
            64usize,
            1usize,
            1usize,
            true,
        ),
        ("bias_4d_bcast_d64", 2, 4, 2, 136, 64, 1, 4, false),
        ("bias_4d_full_d128", 1, 2, 2, 136, 128, 1, 2, false),
    ] {
        let mut bias_raw = det_f32(mb * mh * t * t, 3100 + d as u64, 0.35);
        // Make row i = 19 completely -inf, plus partial -inf cells on row i = 7.
        for bi in 0..mb {
            for hi in 0..mh {
                for j in 0..t {
                    bias_raw[((bi * mh + hi) * t + 19) * t + j] = f32::NEG_INFINITY;
                    if j % 3 == 0 {
                        bias_raw[((bi * mh + hi) * t + 7) * t + j] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        let lq = Layout::contiguous([b, h, t, d])?;
        let lkv = Layout::contiguous([b, hkv, t, d])?;
        let q_raw = det_f32(b * h * t * d, 3201 + d as u64, 0.4);
        let k_raw = det_f32(b * hkv * t * d, 3202 + d as u64, 0.4);
        let v_raw = det_f32(b * hkv * t * d, 3203 + d as u64, 0.4);
        let dy_raw = det_f32(b * h * t * d, 3204 + d as u64, 0.4);

        for &dtype in &dtypes {
            // Test matched bias_dtype == dtype, plus mixed F32 bias with half QKV on the 4D broadcast case.
            let mut bias_dtypes = vec![dtype];
            if !is_2d && d == 64 && dtype != DType::F32 {
                bias_dtypes.push(DType::F32);
            }
            for bias_dtype in bias_dtypes {
                let bias_h = if is_2d {
                    make_typed(bias_dtype, &[t, t], &bias_raw)?
                } else {
                    make_typed(bias_dtype, &[mb, mh, t, t], &bias_raw)?
                };
                let spec = SdpaSpec::new_masked(
                    b,
                    h,
                    hkv,
                    t,
                    t,
                    d,
                    None,
                    SdpaMask::AdditiveBias {
                        mask_batch: mb,
                        mask_heads: mh,
                        bias_dtype,
                    },
                )?;
                let q_h = make_typed(dtype, &[b, h, t, d], &q_raw)?;
                let k_h = make_typed(dtype, &[b, hkv, t, d], &k_raw)?;
                let v_h = make_typed(dtype, &[b, hkv, t, d], &v_raw)?;
                let dy_h = make_typed(dtype, &[b, h, t, d], &dy_raw)?;
                let (o_got, dq_got, _, _, db_got) = check_masked_sdpa_parity(
                    &cuda,
                    &format!("{name}_bdt_{bias_dtype:?}"),
                    spec,
                    dtype,
                    &q_h,
                    &k_h,
                    &v_h,
                    &dy_h,
                    &lq,
                    &lkv,
                    Some(&bias_h),
                    is_2d,
                    !is_2d && d == 64,
                )?;
                // All -inf row i = 19 MUST be exact 0.0 in O, dQ, and dBias (0 NaNs).
                for bi in 0..b {
                    for hi in 0..h {
                        let off = ((bi * h + hi) * t + 19) * d;
                        assert_exact_zero(&o_got[off..off + d], &format!("{name} -inf O"));
                        assert_exact_zero(&dq_got[off..off + d], &format!("{name} -inf dQ"));
                    }
                }
                let db = db_got.expect("dBias returned");
                for bi in 0..mb {
                    for hi in 0..mh {
                        let row_off = ((bi * mh + hi) * t + 19) * t;
                        assert_exact_zero(&db[row_off..row_off + t], &format!("{name} -inf dBias"));
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 6. Strict FP32 cuda::Tape vs cpu::Tape (SlidingWindow, StreamingChunk, AdditiveBias+dBias, Interleaved RoPE)
// ============================================================================

#[test]
fn cuda_tape_f32_b3_ops() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let (b, h, t, d) = (2usize, 2usize, 68usize, 64usize);
    let q_shape = Shape::new([b, h, t, d])?;
    let rope_spec =
        RopeSpec::new(&q_shape, 2, Some(48), 10_000.0, 4)?.with_layout(RopeLayout::Interleaved);

    let mut bld = Builder::new()?;
    let q = bld.leaf([b, h, t, d], true)?;
    let k = bld.leaf([b, h, t, d], true)?;
    let v = bld.leaf([b, h, t, d], true)?;
    let bias = bld.leaf([1, h, t, t], true)?;
    let target = bld.leaf([b, h, t, d], false)?;

    let qr = bld.rope_with_spec(q, rope_spec.clone(), None, None)?;
    let kr = bld.rope_with_spec(k, rope_spec, None, None)?;
    let s_win = bld.sdpa_window(qr, kr, v, None, 24, Some(0))?;
    let s_chk = bld.sdpa_chunk(s_win, kr, v, None, 16, 1, true)?;
    let s_bias = bld.sdpa_masked(s_chk, kr, v, bias, None)?;
    let diff = bld.binary(BinaryOp::Sub, s_bias, target)?;
    let sq = bld.unary(UnaryOp::Square, diff)?;
    let loss = bld.reduce(ReduceOp::Mean, sq, &[0, 1, 2, 3], false)?;
    let prog = bld.finish(&[loss])?;

    let q_h = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4001, 0.4))?;
    let k_h = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4002, 0.4))?;
    let v_h = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4003, 0.4))?;
    let bias_h = Tensor::from_vec([1, h, t, t], det_f32(h * t * t, 4004, 0.3))?;
    let tgt_h = Tensor::from_vec([b, h, t, d], det_f32(b * h * t * d, 4005, 0.4))?;

    let mut cpu_tape = CpuTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(q, Shared::new(q_h.clone())?),
            Binding::new(k, Shared::new(k_h.clone())?),
            Binding::new(v, Shared::new(v_h.clone())?),
            Binding::new(bias, Shared::new(bias_h.clone())?),
            Binding::new(target, Shared::new(tgt_h.clone())?),
        ],
    )?;
    let mut gpu_tape = Tape::new(
        &cuda,
        &prog,
        &[
            Binding::new(q, Shared::new(cuda.upload(&q_h)?)?),
            Binding::new(k, Shared::new(cuda.upload(&k_h)?)?),
            Binding::new(v, Shared::new(cuda.upload(&v_h)?)?),
            Binding::new(bias, Shared::new(cuda.upload(&bias_h)?)?),
            Binding::new(target, Shared::new(cuda.upload(&tgt_h)?)?),
        ],
    )?;

    cpu_tape.forward()?;
    cpu_tape.backward_scalar(GradientMode::Overwrite)?;
    gpu_tape.forward()?;
    gpu_tape.backward_scalar(GradientMode::Overwrite)?;
    cuda.synchronize()?;

    let c_loss = cpu_tape.output(loss)?.storage().data()[0];
    let g_loss = cuda.download(gpu_tape.output(loss)?.storage())?.data()[0];
    assert_close(&[g_loss], &[c_loss], 2e-4, 2e-4, "cuda::Tape loss");
    for (name, val) in [("q", q), ("k", k), ("v", v), ("bias", bias)] {
        let cg = cpu_tape.gradient(val)?.unwrap().data();
        let gg = cuda.download(gpu_tape.gradient(val)?.unwrap())?;
        assert_close(
            gg.data(),
            cg,
            3e-4,
            3e-4,
            &format!("cuda::Tape grad {name}"),
        );
    }
    let db = cuda.download(gpu_tape.gradient(bias)?.unwrap())?;
    assert!(
        db.data().iter().any(|&v| v.abs() > 1e-6),
        "cuda::Tape dBias should be non-zero"
    );
    Ok(())
}

// ============================================================================
// 7. cuda::TypedTape E2E packed RoPE + PackedCuSeqlens + AdditiveBias + frozen QK edge case
// ============================================================================

#[test]
fn cuda_typed_tape_end_to_end_and_frozen_qk_edge_case() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);

    // Part A: E2E Packed RoPE -> PackedCuSeqlens SDPA -> AdditiveBias SDPA -> MSE loss.
    let (b, h, hkv, t, d) = (1usize, 4usize, 2usize, 136usize, 64usize);
    let max_segs = 4usize;
    let active_tokens = 112usize;
    let cu_h = TypedTensor::U32(U32Tensor::from_vec(
        [max_segs + 1],
        vec![0, 40, 74, 112, u32::MAX],
    )?);
    let off_h = TypedTensor::I64(IndexTensor::from_vec([1], vec![11i64])?);
    let rope_q_spec = RopeSpec::new(&Shape::new([b, h, t, d])?, 2, Some(d), 10_000.0, 0)?
        .with_layout(RopeLayout::Interleaved)
        .with_packed_segments(max_segs)?
        .with_dynamic_pos_offset();
    let rope_k_spec = RopeSpec::new(&Shape::new([b, hkv, t, d])?, 2, Some(d), 10_000.0, 0)?
        .with_layout(RopeLayout::Interleaved)
        .with_packed_segments(max_segs)?
        .with_dynamic_pos_offset();

    for &dtype in &dtypes {
        let (atol, rtol) = sdpa_tols(dtype);
        let mut bld = Builder::new()?;
        let q1 = bld.leaf_typed([b, h, t, d], dtype, true)?;
        let k1 = bld.leaf_typed([b, hkv, t, d], dtype, true)?;
        let v1 = bld.leaf_typed([b, hkv, t, d], dtype, true)?;
        let cu = bld.u32_input([max_segs + 1])?;
        let pos_off = bld.index_input([1])?;
        let k2 = bld.leaf_typed([b, hkv, t, d], dtype, true)?;
        let v2 = bld.leaf_typed([b, hkv, t, d], dtype, true)?;
        let bias = bld.leaf_typed([1, h, t, t], dtype, true)?;
        let target = bld.leaf_typed([b, h, t, d], dtype, false)?;

        let q1_r = bld.rope_with_spec(q1, rope_q_spec.clone(), Some(cu), Some(pos_off))?;
        let k1_r = bld.rope_with_spec(k1, rope_k_spec.clone(), Some(cu), Some(pos_off))?;
        let h1 = bld.sdpa_packed(q1_r, k1_r, v1, cu, None, true, Some(32))?;
        let h2 = bld.sdpa_masked(h1, k2, v2, bias, None)?;
        let combined = bld.binary(BinaryOp::Add, h1, h2)?;
        let diff = bld.binary(BinaryOp::Sub, combined, target)?;
        let diff_f32 = if dtype == DType::F32 {
            diff
        } else {
            bld.cast(diff, DType::F32)?
        };
        let sq = bld.unary(UnaryOp::Square, diff_f32)?;
        let loss = bld.reduce(ReduceOp::Sum, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let q1_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 5001, 0.4))?;
        let k1_h = make_typed(dtype, &[b, hkv, t, d], &det_f32(hkv * t * d, 5002, 0.4))?;
        let v1_h = make_typed(dtype, &[b, hkv, t, d], &det_f32(hkv * t * d, 5003, 0.4))?;
        let k2_h = make_typed(dtype, &[b, hkv, t, d], &det_f32(hkv * t * d, 5004, 0.4))?;
        let v2_h = make_typed(dtype, &[b, hkv, t, d], &det_f32(hkv * t * d, 5005, 0.4))?;
        let bias_h = make_typed(dtype, &[1, h, t, t], &det_f32(h * t * t, 5006, 0.25))?;
        let tgt_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 5007, 0.4))?;

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(q1, Shared::new(q1_h.clone())?),
                Binding::new(k1, Shared::new(k1_h.clone())?),
                Binding::new(v1, Shared::new(v1_h.clone())?),
                Binding::new(cu, Shared::new(cu_h.clone())?),
                Binding::new(pos_off, Shared::new(off_h.clone())?),
                Binding::new(k2, Shared::new(k2_h.clone())?),
                Binding::new(v2, Shared::new(v2_h.clone())?),
                Binding::new(bias, Shared::new(bias_h.clone())?),
                Binding::new(target, Shared::new(tgt_h.clone())?),
            ],
        )?;
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q1, Shared::new(cuda.upload_typed(&q1_h)?)?),
                Binding::new(k1, Shared::new(cuda.upload_typed(&k1_h)?)?),
                Binding::new(v1, Shared::new(cuda.upload_typed(&v1_h)?)?),
                Binding::new(cu, Shared::new(cuda.upload_typed(&cu_h)?)?),
                Binding::new(pos_off, Shared::new(cuda.upload_typed(&off_h)?)?),
                Binding::new(k2, Shared::new(cuda.upload_typed(&k2_h)?)?),
                Binding::new(v2, Shared::new(cuda.upload_typed(&v2_h)?)?),
                Binding::new(bias, Shared::new(cuda.upload_typed(&bias_h)?)?),
                Binding::new(target, Shared::new(cuda.upload_typed(&tgt_h)?)?),
            ],
        )?;

        cpu_tape.forward()?;
        cpu_tape.backward_scalar(GradientMode::Overwrite)?;
        gpu_tape.forward()?;
        gpu_tape.backward_scalar(GradientMode::Overwrite)?;
        cuda.synchronize()?;

        let c_loss = cpu_tape.output(loss)?.storage().as_f32()?.data()[0];
        let g_loss = cuda
            .download_typed(gpu_tape.output(loss)?.storage())?
            .as_f32()?
            .data()[0];
        assert_close(
            &[g_loss],
            &[c_loss],
            atol,
            rtol,
            &format!("e2e {dtype:?} loss"),
        );

        for (lname, val) in [
            ("q1", q1),
            ("k1", k1),
            ("v1", v1),
            ("k2", k2),
            ("v2", v2),
            ("bias", bias),
        ] {
            let cg = to_f32_vec(cpu_tape.gradient(val)?.unwrap());
            let gg = dl_f32_vec(&cuda, gpu_tape.gradient(val)?.unwrap())?;
            assert_close(
                &gg,
                &cg,
                atol * 1.5,
                rtol * 1.5,
                &format!("e2e {dtype:?} grad {lname}"),
            );
        }

        // Padded tail tokens [active_tokens..t] in q1/k1/v1 must have exact 0.0 gradient.
        let gq1 = dl_f32_vec(&cuda, gpu_tape.gradient(q1)?.unwrap())?;
        let gk1 = dl_f32_vec(&cuda, gpu_tape.gradient(k1)?.unwrap())?;
        let gv1 = dl_f32_vec(&cuda, gpu_tape.gradient(v1)?.unwrap())?;
        for hi in 0..h {
            for ti in active_tokens..t {
                let off = (hi * t + ti) * d;
                assert_exact_zero(&gq1[off..off + d], &format!("e2e {dtype:?} pad gq1"));
            }
        }
        for hi in 0..hkv {
            for ti in active_tokens..t {
                let off = (hi * t + ti) * d;
                assert_exact_zero(&gk1[off..off + d], &format!("e2e {dtype:?} pad gk1"));
                assert_exact_zero(&gv1[off..off + d], &format!("e2e {dtype:?} pad gv1"));
            }
        }
    }

    // Part B: Frozen Q & K (requires_grad = false) + trainable V & AdditiveBias (requires_grad = true).
    // Exercises TypedTape MaskedSdpa launcher = operand 2 (Value) + cached operand 3 (Bias)!
    for &dtype in &dtypes {
        let (atol, rtol) = sdpa_tols(dtype);
        let (fb, fh, fhkv, ft, fd) = (2usize, 4usize, 2usize, 72usize, 64usize);
        let mut bld = Builder::new()?;
        let q = bld.leaf_typed([fb, fh, ft, fd], dtype, false)?;
        let k = bld.leaf_typed([fb, fhkv, ft, fd], dtype, false)?;
        let v = bld.leaf_typed([fb, fhkv, ft, fd], dtype, true)?;
        let bias = bld.leaf_typed([1, fh, ft, ft], dtype, true)?;
        let target = bld.leaf_typed([fb, fh, ft, fd], dtype, false)?;
        let out = bld.sdpa_masked(q, k, v, bias, None)?;
        let diff = bld.binary(BinaryOp::Sub, out, target)?;
        let diff_f32 = if dtype == DType::F32 {
            diff
        } else {
            bld.cast(diff, DType::F32)?
        };
        let sq = bld.unary(UnaryOp::Square, diff_f32)?;
        let loss = bld.reduce(ReduceOp::Sum, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let q_h = make_typed(
            dtype,
            &[fb, fh, ft, fd],
            &det_f32(fb * fh * ft * fd, 5101, 0.4),
        )?;
        let k_h = make_typed(
            dtype,
            &[fb, fhkv, ft, fd],
            &det_f32(fb * fhkv * ft * fd, 5102, 0.4),
        )?;
        let v_h = make_typed(
            dtype,
            &[fb, fhkv, ft, fd],
            &det_f32(fb * fhkv * ft * fd, 5103, 0.4),
        )?;
        let bias_h = make_typed(dtype, &[1, fh, ft, ft], &det_f32(fh * ft * ft, 5104, 0.3))?;
        let tgt_h = make_typed(
            dtype,
            &[fb, fh, ft, fd],
            &det_f32(fb * fh * ft * fd, 5105, 0.4),
        )?;

        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(q, Shared::new(q_h.clone())?),
                Binding::new(k, Shared::new(k_h.clone())?),
                Binding::new(v, Shared::new(v_h.clone())?),
                Binding::new(bias, Shared::new(bias_h.clone())?),
                Binding::new(target, Shared::new(tgt_h.clone())?),
            ],
        )?;
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q, Shared::new(cuda.upload_typed(&q_h)?)?),
                Binding::new(k, Shared::new(cuda.upload_typed(&k_h)?)?),
                Binding::new(v, Shared::new(cuda.upload_typed(&v_h)?)?),
                Binding::new(bias, Shared::new(cuda.upload_typed(&bias_h)?)?),
                Binding::new(target, Shared::new(cuda.upload_typed(&tgt_h)?)?),
            ],
        )?;

        cpu_tape.forward()?;
        cpu_tape.backward_scalar(GradientMode::Overwrite)?;
        gpu_tape.forward()?;
        gpu_tape.backward_scalar(GradientMode::Overwrite)?;
        cuda.synchronize()?;

        assert!(gpu_tape.gradient(q)?.is_none());
        assert!(gpu_tape.gradient(k)?.is_none());
        let gv = dl_f32_vec(&cuda, gpu_tape.gradient(v)?.unwrap())?;
        let gb = dl_f32_vec(&cuda, gpu_tape.gradient(bias)?.unwrap())?;
        assert_close(
            &gv,
            &to_f32_vec(cpu_tape.gradient(v)?.unwrap()),
            atol * 1.5,
            rtol * 1.5,
            &format!("frozen_qk {dtype:?} dV"),
        );
        assert_close(
            &gb,
            &to_f32_vec(cpu_tape.gradient(bias)?.unwrap()),
            atol * 2.0,
            rtol * 2.0,
            &format!("frozen_qk {dtype:?} dBias"),
        );
        assert!(
            gb.iter().any(|&v| v.abs() > 1e-6),
            "frozen_qk {dtype:?} dBias must be non-zero"
        );
    }
    Ok(())
}

// ============================================================================
// 8. Single CUDA Graph capture & replay with dynamic metadata (0 recapture!)
// ============================================================================

#[test]
fn cuda_typed_tape_single_graph_capture_dynamic_metadata_zero_recapture() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let dtypes = supported_float_dtypes(&cuda);
    let (b, h, t, d) = (1usize, 4usize, 136usize, 64usize);
    let max_segs = 5usize;

    let rope_spec = RopeSpec::new(&Shape::new([b, h, t, d])?, 2, Some(d), 10_000.0, 0)?
        .with_layout(RopeLayout::HalfSplit)
        .with_packed_segments(max_segs)?
        .with_dynamic_pos_offset();

    let sched0 = ([0u32, 32, 80, 120, u32::MAX, u32::MAX], 0u32, 120usize);
    let sched1 = ([0u32, 45, 72, 118, 130, u32::MAX], 19u32, 130usize);
    let sched2 = ([0u32, 20, 96, u32::MAX, u32::MAX, u32::MAX], 64u32, 96usize);

    for &dtype in &dtypes {
        let (atol, rtol) = sdpa_tols(dtype);
        let mut bld = Builder::new()?;
        let q_in = bld.leaf_typed([b, h, t, d], dtype, true)?;
        let k_in = bld.leaf_typed([b, h, t, d], dtype, true)?;
        let v_in = bld.leaf_typed([b, h, t, d], dtype, true)?;
        let cu = bld.u32_input([max_segs + 1])?;
        let pos_off = bld.u32_input([1])?;
        let target = bld.leaf_typed([b, h, t, d], dtype, false)?;

        let q_rot = bld.rope_with_spec(q_in, rope_spec.clone(), Some(cu), Some(pos_off))?;
        let k_rot = bld.rope_with_spec(k_in, rope_spec.clone(), Some(cu), Some(pos_off))?;
        let attn = bld.sdpa_packed(q_rot, k_rot, v_in, cu, None, true, Some(48))?;
        let diff = bld.binary(BinaryOp::Sub, attn, target)?;
        let diff_f32 = if dtype == DType::F32 {
            diff
        } else {
            bld.cast(diff, DType::F32)?
        };
        let sq = bld.unary(UnaryOp::Square, diff_f32)?;
        let loss = bld.reduce(ReduceOp::Sum, sq, &[0, 1, 2, 3], false)?;
        let prog = bld.finish(&[loss])?;

        let q_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 6001, 0.4))?;
        let k_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 6002, 0.4))?;
        let v_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 6003, 0.4))?;
        let tgt_h = make_typed(dtype, &[b, h, t, d], &det_f32(h * t * d, 6004, 0.4))?;
        let cu0_u32 = U32Tensor::from_vec([max_segs + 1], sched0.0.to_vec())?;
        let off0_u32 = U32Tensor::from_vec([1], vec![sched0.1])?;

        let cu_cpu = Shared::new(TypedTensor::U32(cu0_u32.clone()))?;
        let off_cpu = Shared::new(TypedTensor::U32(off0_u32.clone()))?;
        let mut cpu_tape = CpuTypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(q_in, Shared::new(q_h.clone())?),
                Binding::new(k_in, Shared::new(k_h.clone())?),
                Binding::new(v_in, Shared::new(v_h.clone())?),
                Binding::new(cu, cu_cpu.clone()),
                Binding::new(pos_off, off_cpu.clone()),
                Binding::new(target, Shared::new(tgt_h.clone())?),
            ],
        )?;

        let cu_gpu = Shared::new(cuda.upload_typed(&TypedTensor::U32(cu0_u32))?)?;
        let off_gpu = Shared::new(cuda.upload_typed(&TypedTensor::U32(off0_u32))?)?;
        let mut gpu_tape = TypedTape::new(
            &cuda,
            &prog,
            &[
                Binding::new(q_in, Shared::new(cuda.upload_typed(&q_h)?)?),
                Binding::new(k_in, Shared::new(cuda.upload_typed(&k_h)?)?),
                Binding::new(v_in, Shared::new(cuda.upload_typed(&v_h)?)?),
                Binding::new(cu, cu_gpu.clone()),
                Binding::new(pos_off, off_gpu.clone()),
                Binding::new(target, Shared::new(cuda.upload_typed(&tgt_h)?)?),
            ],
        )?;

        // Call 1 warms uncaptured; call 2 captures the ONE CUDA Graph (leaves=&[], rate=0.0 keeps weights fixed).
        gpu_tape.step_scalar_captured(&[], 0.0)?;
        assert!(!gpu_tape.has_captured_graph());
        gpu_tape.step_scalar_captured(&[], 0.0)?;
        cuda.synchronize()?;
        assert!(gpu_tape.has_captured_graph());

        let mut prev_dq: Option<Vec<f32>> = None;
        for (rname, (cu_vals, off_val, active_tokens)) in [("replay1", sched1), ("replay2", sched2)]
        {
            let cu_new = U32Tensor::from_vec([max_segs + 1], cu_vals.to_vec())?;
            let off_new = U32Tensor::from_vec([1], vec![off_val])?;

            // In-place device updates preserving storage_id and device pointers (0 recapture!).
            {
                let mut g = cu_gpu.write()?;
                let DeviceTypedTensor::U32(dev_u32) = &mut *g else {
                    unreachable!();
                };
                cuda.copy_u32_from_host(&cu_new, dev_u32)?;
            }
            {
                let mut g = off_gpu.write()?;
                let DeviceTypedTensor::U32(dev_u32) = &mut *g else {
                    unreachable!();
                };
                cuda.copy_u32_from_host(&off_new, dev_u32)?;
            }
            *cu_cpu.write()? = TypedTensor::U32(cu_new);
            *off_cpu.write()? = TypedTensor::U32(off_new);

            // Replay MUST allocate 0 Rust heap bytes (proving reusable == true and 0 recapture!).
            support::no_allocations(|| {
                gpu_tape.step_scalar_captured(&[], 0.0).unwrap();
            });
            cuda.synchronize()?;
            assert!(
                gpu_tape.has_captured_graph(),
                "{rname} {dtype:?}: captured graph was invalidated!"
            );

            cpu_tape.forward()?;
            cpu_tape.backward_scalar(GradientMode::Overwrite)?;

            let dq_gpu = dl_f32_vec(&cuda, gpu_tape.gradient(q_in)?.unwrap())?;
            let dk_gpu = dl_f32_vec(&cuda, gpu_tape.gradient(k_in)?.unwrap())?;
            let dv_gpu = dl_f32_vec(&cuda, gpu_tape.gradient(v_in)?.unwrap())?;
            assert_close(
                &dq_gpu,
                &to_f32_vec(cpu_tape.gradient(q_in)?.unwrap()),
                atol * 1.5,
                rtol * 1.5,
                &format!("graph {rname} {dtype:?} dQ"),
            );
            assert_close(
                &dk_gpu,
                &to_f32_vec(cpu_tape.gradient(k_in)?.unwrap()),
                atol * 2.0,
                rtol * 2.0,
                &format!("graph {rname} {dtype:?} dK"),
            );
            assert_close(
                &dv_gpu,
                &to_f32_vec(cpu_tape.gradient(v_in)?.unwrap()),
                atol * 2.0,
                rtol * 2.0,
                &format!("graph {rname} {dtype:?} dV"),
            );

            // Verify each replay's distinct padded tail is exact 0.0.
            for hi in 0..h {
                for ti in active_tokens..t {
                    let off = (hi * t + ti) * d;
                    assert_exact_zero(
                        &dq_gpu[off..off + d],
                        &format!("graph {rname} {dtype:?} dQ tail"),
                    );
                    assert_exact_zero(
                        &dk_gpu[off..off + d],
                        &format!("graph {rname} {dtype:?} dK tail"),
                    );
                    assert_exact_zero(
                        &dv_gpu[off..off + d],
                        &format!("graph {rname} {dtype:?} dV tail"),
                    );
                }
            }

            if let Some(prev) = prev_dq.as_ref() {
                let max_diff = dq_gpu
                    .iter()
                    .zip(prev)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff > 1e-4,
                    "graph {dtype:?}: replay2 matched replay1 — dynamic metadata was not read!"
                );
            }
            prev_dq = Some(dq_gpu);
        }
    }
    Ok(())
}
