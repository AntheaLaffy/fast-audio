#![cfg(feature = "cuda")]

use fast_audio::{
    Bf16Tensor, BinaryOp, DType, EmbeddingSpec, F16Tensor, GatherSpec, GradientMode,
    IndexSelectSpec, IndexTensor, ReduceOp, Result, ScatterAddSpec, Shape, Shared, Tensor,
    TypedTensor, U32Tensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{
        Cpu, EmbeddingBackward as CpuEmbeddingBackward, EmbeddingPlan as CpuEmbeddingPlan,
        GatherBackward as CpuGatherBackward, GatherPlan as CpuGatherPlan,
        IndexSelectBackward as CpuIndexSelectBackward, IndexSelectPlan as CpuIndexSelectPlan,
        ScatterAddBackward as CpuScatterAddBackward, ScatterAddPlan as CpuScatterAddPlan,
        TypedTape as CpuTypedTape,
    },
    cuda::{
        Cuda, GatherBackward, GatherPlan, IndexSelectBackward, IndexSelectPlan, ScatterAddBackward,
        ScatterAddPlan, Tape, TypedEmbeddingBackward, TypedEmbeddingPlan, TypedTape,
    },
};

#[allow(dead_code)]
mod support;

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = ((i.wrapping_mul(173) + seed.wrapping_mul(37) + 13) % 127) as i32 - 63;
            (v as f32) * (scale / 63.0)
        })
        .collect()
}

fn make_typed(dtype: DType, dims: &[usize], vals: Vec<f32>) -> Result<TypedTensor> {
    let t = Tensor::from_vec(dims, vals)?;
    match dtype {
        DType::F32 => Ok(TypedTensor::F32(t)),
        DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_f32(&t)?)),
        DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_f32(&t)?)),
        _ => unreachable!(),
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "index {i}: actual={a} expected={e} diff={} tol={tol}",
            (a - e).abs()
        );
    }
}

#[test]
fn cuda_embedding_all_dtypes_indices_padding_and_determinism() -> Result<()> {
    let cuda = Cuda::new(0)?;
    // Exercise both vectorized (D=128) and unaligned/scalar (D=19) paths plus padding_idx.
    for (v, d, n, pad) in [
        (64usize, 128usize, 512usize, Some(3i64)),
        (33, 19, 127, Some(0)),
    ] {
        let idx_i64: Vec<i64> = (0..n).map(|i| ((i * 13 + 5) % v) as i64).collect();
        let idx_u32: Vec<u32> = idx_i64.iter().map(|&x| x as u32).collect();
        let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, pad)?;

        let cpu_fwd = CpuEmbeddingPlan::new(spec.clone());
        let cpu_bwd = CpuEmbeddingBackward::new(spec.clone());

        let table_f32 = det_f32(v * d, 1, 0.7);
        let up_f32 = det_f32(n * d, 2, 0.5);

        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            let tol = match dtype {
                DType::F32 => 2e-5,
                DType::Bf16 => 2e-2,
                DType::F16 => 4e-3,
                _ => unreachable!(),
            };
            let table_h = make_typed(dtype, &[v, d], table_f32.clone())?;
            let up_h = make_typed(dtype, &[n, d], up_f32.clone())?;
            let table_d = cuda.upload_typed(&table_h)?;
            let up_d = cuda.upload_typed(&up_h)?;

            for idx_h in [
                TypedTensor::I64(IndexTensor::from_vec([n], idx_i64.clone())?),
                TypedTensor::U32(U32Tensor::from_vec([n], idx_u32.clone())?),
            ] {
                let mut ref_out = TypedTensor::zeros(dtype, [n, d])?;
                let mut ref_gw = TypedTensor::zeros(dtype, [v, d])?;
                cpu_fwd.run_typed(&table_h, &idx_h, &mut ref_out)?;
                cpu_bwd.run_typed(&idx_h, &up_h, &mut ref_gw, GradientMode::Overwrite)?;

                let idx_d = cuda.upload_typed(&idx_h)?;
                let g_fwd = TypedEmbeddingPlan::new(&cuda, spec.clone(), dtype, idx_h.dtype())?;
                let g_bwd = TypedEmbeddingBackward::new(&cuda, spec.clone(), dtype, idx_h.dtype())?;
                assert_eq!(g_fwd.workspace_bytes(), 0);
                assert!(g_bwd.workspace_bytes() > 0);

                let mut out_d = cuda.zeros_typed(dtype, [n, d])?;
                let mut gw_d = cuda.zeros_typed(dtype, [v, d])?;
                g_fwd.run(&table_d, &idx_d, &mut out_d)?;
                g_bwd.run(&idx_d, &up_d, &mut gw_d, GradientMode::Overwrite)?;
                cuda.synchronize()?;

                let out_got = cuda.download_typed(&out_d)?.to_f32()?.data().to_vec();
                let gw_got = cuda.download_typed(&gw_d)?.to_f32()?.data().to_vec();
                assert_close(&out_got, ref_out.to_f32()?.data(), tol);
                assert_close(&gw_got, ref_gw.to_f32()?.data(), tol);

                if let Some(p) = pad {
                    let p = p as usize;
                    assert!(gw_got[p * d..(p + 1) * d].iter().all(|&x| x == 0.0));
                }

                // Exact bit-for-bit determinism across repeated GPU backward runs!
                let mut gw_d2 = cuda.zeros_typed(dtype, [v, d])?;
                g_bwd.run(&idx_d, &up_d, &mut gw_d2, GradientMode::Overwrite)?;
                cuda.synchronize()?;
                let gw_got2 = cuda.download_typed(&gw_d2)?.to_f32()?.data().to_vec();
                assert_eq!(gw_got, gw_got2);

                // Accumulate mode matches 2x overwrite.
                g_bwd.run(&idx_d, &up_d, &mut gw_d, GradientMode::Accumulate)?;
                cuda.synchronize()?;
                let gw_acc = cuda.download_typed(&gw_d)?.to_f32()?.data().to_vec();
                let ref_2x: Vec<f32> = ref_gw.to_f32()?.data().iter().map(|&x| x * 2.0).collect();
                assert_close(&gw_acc, &ref_2x, tol * 2.0);
            }
        }
    }
    Ok(())
}

#[test]
fn cuda_embedding_large_vocab_and_100pct_collision_determinism() -> Result<()> {
    let cuda = Cuda::new(0)?;
    // 1. Large vocab V=65536 (BF16, D=128)
    let (v, d, n) = (65536usize, 128usize, 2048usize);
    let spec = EmbeddingSpec::new(v, d, &Shape::new([n])?, None)?;
    let idx_h = TypedTensor::I64(IndexTensor::from_vec(
        [n],
        (0..n).map(|i| ((i * 97 + 13) % v) as i64).collect(),
    )?);
    let idx_d = cuda.upload_typed(&idx_h)?;
    let up_d = cuda.upload_typed(&make_typed(DType::Bf16, &[n, d], det_f32(n * d, 5, 0.5))?)?;
    let mut gw_d = cuda.zeros_typed(DType::Bf16, [v, d])?;
    let bwd = TypedEmbeddingBackward::new(&cuda, spec, DType::Bf16, DType::I64)?;
    bwd.run(&idx_d, &up_d, &mut gw_d, GradientMode::Overwrite)?;
    cuda.synchronize()?;
    let run1 = cuda.download_typed(&gw_d)?.as_bf16()?.bits().to_vec();
    bwd.run(&idx_d, &up_d, &mut gw_d, GradientMode::Overwrite)?;
    cuda.synchronize()?;
    let run2 = cuda.download_typed(&gw_d)?.as_bf16()?.bits().to_vec();
    assert_eq!(run1, run2);

    // 2. 100% single-index collision (N=2048 all targeting row 7, BF16 FP32 accumulation!)
    let c_spec = EmbeddingSpec::new(16, 128, &Shape::new([2048])?, None)?;
    let c_idx = cuda.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
        [2048],
        vec![7u32; 2048],
    )?))?;
    let c_up = cuda.upload_typed(&make_typed(
        DType::Bf16,
        &[2048, 128],
        vec![1.0 / 512.0; 2048 * 128],
    )?)?;
    let mut c_gw = cuda.upload_typed(&make_typed(DType::Bf16, &[16, 128], vec![1.0; 16 * 128])?)?;
    let c_bwd = TypedEmbeddingBackward::new(&cuda, c_spec, DType::Bf16, DType::U32)?;
    c_bwd.run(&c_idx, &c_up, &mut c_gw, GradientMode::Accumulate)?;
    cuda.synchronize()?;
    let got = cuda.download_typed(&c_gw)?.to_f32()?.data().to_vec();
    // 1.0 + 2048 * (1/512) = 5.0 exactly!
    assert_close(&got[7 * 128..8 * 128], &[5.0; 128], 1e-5);
    assert_close(&got[0..128], &[1.0; 128], 1e-5);
    Ok(())
}

#[test]
fn cuda_index_select_gather_and_scatter_add_regimes_match_cpu() -> Result<()> {
    let cuda = Cuda::new(0)?;
    // 1. IndexSelect on non-outer axis
    let is_spec = IndexSelectSpec::new(&Shape::new([4, 32, 64])?, 1, 48)?;
    let is_idx_h = TypedTensor::U32(U32Tensor::from_vec(
        [48],
        (0..48).map(|i| ((i * 7 + 1) % 32) as u32).collect(),
    )?);
    let x_h = make_typed(DType::Bf16, &[4, 32, 64], det_f32(4 * 32 * 64, 3, 0.6))?;
    let dy_h = make_typed(DType::Bf16, &[4, 48, 64], det_f32(4 * 48 * 64, 4, 0.5))?;
    let mut ref_y = TypedTensor::zeros(DType::Bf16, [4, 48, 64])?;
    let mut ref_dx = TypedTensor::zeros(DType::Bf16, [4, 32, 64])?;
    CpuIndexSelectPlan::new(is_spec.clone())?.run(&x_h, &is_idx_h, &mut ref_y)?;
    CpuIndexSelectBackward::new(is_spec.clone())?.run(
        &is_idx_h,
        &dy_h,
        &mut ref_dx,
        GradientMode::Overwrite,
    )?;

    let x_d = cuda.upload_typed(&x_h)?;
    let dy_d = cuda.upload_typed(&dy_h)?;
    let is_idx_d = cuda.upload_typed(&is_idx_h)?;
    let mut y_d = cuda.zeros_typed(DType::Bf16, [4, 48, 64])?;
    let mut dx_d = cuda.zeros_typed(DType::Bf16, [4, 32, 64])?;
    IndexSelectPlan::new(&cuda, is_spec.clone(), DType::Bf16, DType::U32)?
        .run(&x_d, &is_idx_d, &mut y_d)?;
    IndexSelectBackward::new(&cuda, is_spec, DType::Bf16, DType::U32)?.run(
        &is_idx_d,
        &dy_d,
        &mut dx_d,
        GradientMode::Overwrite,
    )?;
    cuda.synchronize()?;
    assert_close(
        cuda.download_typed(&y_d)?.to_f32()?.data(),
        ref_y.to_f32()?.data(),
        1e-5,
    );
    assert_close(
        cuda.download_typed(&dx_d)?.to_f32()?.data(),
        ref_dx.to_f32()?.data(),
        2e-2,
    );

    // 2. Gather + ScatterAdd covering:
    //    (a) Regime A Fiber: F32, matched dims, outer*inner = 4096 >= 4096, K = 8
    //    (b) Regime B CUB Sort+ReduceByKey: 1D high-collision (outer*inner = 1)
    //    (c) Regime B CUB general sub-shape: index.dims[j] < out.dims[j] (BF16)
    let cases = [
        (
            vec![64usize, 16, 64],
            1usize,
            vec![64usize, 8, 64],
            DType::F32,
            true,
        ),
        (vec![16usize], 0usize, vec![4096usize], DType::F32, false),
        (
            vec![4usize, 8, 6],
            1usize,
            vec![3usize, 10, 5],
            DType::Bf16,
            false,
        ),
    ];
    for (out_dims, axis, idx_dims, dtype, expect_fiber) in cases {
        let out_shape = Shape::new(out_dims.clone())?;
        let idx_shape = Shape::new(idx_dims.clone())?;
        let axis_dim = out_dims[axis];
        let idx_vals: Vec<i64> = (0..idx_shape.len())
            .map(|i| ((i * 5 + 1) % axis_dim) as i64)
            .collect();
        let idx_h = TypedTensor::I64(IndexTensor::from_vec(idx_dims.clone(), idx_vals)?);
        let src_h = make_typed(dtype, &idx_dims, det_f32(idx_shape.len(), 7, 0.5))?;
        let base_h = make_typed(dtype, &out_dims, det_f32(out_shape.len(), 8, 0.4))?;

        let g_spec = GatherSpec::new(&out_shape, axis, &idx_shape)?;
        let s_spec = ScatterAddSpec::new(&out_shape, axis, &idx_shape)?;

        let mut ref_g = TypedTensor::zeros(dtype, idx_dims.clone())?;
        let mut ref_gb = TypedTensor::zeros(dtype, out_dims.clone())?;
        let mut ref_s = TypedTensor::zeros(dtype, out_dims.clone())?;
        let mut ref_sb = TypedTensor::zeros(dtype, idx_dims.clone())?;
        CpuGatherPlan::new(g_spec.clone()).run(&base_h, &idx_h, &mut ref_g)?;
        CpuGatherBackward::new(g_spec.clone()).run(
            &idx_h,
            &src_h,
            &mut ref_gb,
            GradientMode::Overwrite,
        )?;
        CpuScatterAddPlan::new(s_spec.clone()).run(
            Some(&base_h),
            &idx_h,
            &src_h,
            &mut ref_s,
            GradientMode::Overwrite,
        )?;
        CpuScatterAddBackward::new(s_spec.clone()).run(
            &idx_h,
            &base_h,
            &mut ref_sb,
            GradientMode::Overwrite,
        )?;

        let idx_d = cuda.upload_typed(&idx_h)?;
        let src_d = cuda.upload_typed(&src_h)?;
        let base_d = cuda.upload_typed(&base_h)?;

        let g_plan = GatherPlan::new(&cuda, g_spec.clone(), dtype, DType::I64)?;
        let g_bwd = GatherBackward::new(&cuda, g_spec, dtype, DType::I64)?;
        let s_plan = ScatterAddPlan::new(&cuda, s_spec.clone(), dtype, DType::I64)?;
        let s_bwd = ScatterAddBackward::new(&cuda, s_spec, dtype, DType::I64)?;
        assert_eq!(s_plan.uses_fiber_regime(), expect_fiber);
        assert_eq!(s_plan.workspace_bytes() == 0, expect_fiber);

        let mut out_g = cuda.zeros_typed(dtype, idx_dims.clone())?;
        let mut out_gb = cuda.zeros_typed(dtype, out_dims.clone())?;
        let mut out_s = cuda.zeros_typed(dtype, out_dims.clone())?;
        let mut out_sb = cuda.zeros_typed(dtype, idx_dims.clone())?;
        g_plan.run(&base_d, &idx_d, &mut out_g)?;
        g_bwd.run(&idx_d, &src_d, &mut out_gb, GradientMode::Overwrite)?;
        s_plan.run(
            Some(&base_d),
            &idx_d,
            &src_d,
            &mut out_s,
            GradientMode::Overwrite,
        )?;
        s_bwd.run(&idx_d, &base_d, &mut out_sb, GradientMode::Overwrite)?;
        cuda.synchronize()?;

        let tol = if dtype == DType::F32 { 2e-4 } else { 3e-2 };
        assert_close(
            cuda.download_typed(&out_g)?.to_f32()?.data(),
            ref_g.to_f32()?.data(),
            tol,
        );
        assert_close(
            cuda.download_typed(&out_gb)?.to_f32()?.data(),
            ref_gb.to_f32()?.data(),
            tol,
        );
        assert_close(
            cuda.download_typed(&out_s)?.to_f32()?.data(),
            ref_s.to_f32()?.data(),
            tol,
        );
        assert_close(
            cuda.download_typed(&out_sb)?.to_f32()?.data(),
            ref_sb.to_f32()?.data(),
            tol,
        );
    }
    Ok(())
}

#[test]
fn cuda_bounds_foreign_session_and_strict_tape_rejection() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let other = Cuda::new(0)?;
    let spec = EmbeddingSpec::new(8, 16, &Shape::new([4])?, None)?;
    let plan = TypedEmbeddingPlan::new(&cuda, spec, DType::F32, DType::U32)?;
    let table = cuda.zeros_typed(DType::F32, [8, 16])?;
    let mut out = cuda.zeros_typed(DType::F32, [4, 16])?;

    // OOB U32 index caught synchronously on host via max_val tracking (0 GPU syncs).
    let bad_u32 = cuda.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
        [4],
        vec![0, 7, 8, 1],
    )?))?;
    assert!(plan.run(&table, &bad_u32, &mut out).is_err());

    // Foreign CUDA session rejected.
    let foreign_idx = other.upload_typed(&TypedTensor::U32(U32Tensor::from_vec(
        [4],
        vec![0, 1, 2, 3],
    )?))?;
    assert!(plan.run(&table, &foreign_idx, &mut out).is_err());

    // Strict FP32 cuda::Tape rejects indexing ops.
    let mut b = Builder::new()?;
    let w = b.leaf([8, 16], true)?;
    let i = b.index_input([4])?;
    let y = b.embedding(w, i, None)?;
    let loss = b.reduce(ReduceOp::Mean, y, &[0, 1], false)?;
    let prog = b.finish(&[loss])?;
    let w_s = Shared::new(cuda.zeros([8, 16])?)?;
    let i_s = Shared::new(cuda.zeros([4])?)?;
    assert!(Tape::new(&cuda, &prog, &[Binding::new(w, w_s), Binding::new(i, i_s)]).is_err());
    Ok(())
}

#[test]
fn cuda_typed_tape_rvq_ste_graph_capture_matches_cpu() -> Result<()> {
    let cuda = Cuda::new(0)?;
    let (bsz, t_len, d, v) = (4usize, 16usize, 32usize, 64usize);
    let mut b = Builder::new()?;
    let z_e = b.leaf_typed([bsz, t_len, d], DType::Bf16, true)?;
    let cb0 = b.leaf_typed([v, d], DType::Bf16, true)?;
    let cb1 = b.leaf_typed([v, d], DType::Bf16, true)?;
    let idx0 = b.index_input([bsz, t_len])?;
    let idx1 = b.u32_input([bsz, t_len])?;
    let sel_idx = b.u32_input([8])?;
    let g_idx = b.index_input([bsz, 8, 8])?;
    let base = b.leaf_typed([bsz, 8, d], DType::Bf16, true)?;
    let target = b.leaf_typed([bsz, 8, d], DType::Bf16, false)?;

    let q0 = b.embedding(cb0, idx0, Some(0))?;
    let q1 = b.embedding(cb1, idx1, None)?;
    let z_q = b.binary(BinaryOp::Add, q0, q1)?;
    let diff = b.binary(BinaryOp::Sub, z_q, z_e)?;
    let diff_det = b.detach(diff)?;
    let z_ste = b.binary(BinaryOp::Add, z_e, diff_det)?;
    let ze_det = b.detach(z_e)?;
    let commit_diff = b.binary(BinaryOp::Sub, z_q, ze_det)?;
    let commit = b.unary(UnaryOp::Square, commit_diff)?;
    let commit_f32 = b.cast(commit, DType::F32)?;
    let commit_loss = b.reduce(ReduceOp::Mean, commit_f32, &[0, 1, 2], false)?;

    let selected = b.index_select(z_ste, 1, sel_idx)?;
    let gathered = b.gather(selected, 2, g_idx)?;
    let scattered = b.scatter_add(base, 2, g_idx, gathered)?;
    let recon_diff = b.binary(BinaryOp::Sub, scattered, target)?;
    let recon = b.unary(UnaryOp::Square, recon_diff)?;
    let recon_f32 = b.cast(recon, DType::F32)?;
    let recon_loss = b.reduce(ReduceOp::Mean, recon_f32, &[0, 1, 2], false)?;
    let loss = b.binary(BinaryOp::Add, recon_loss, commit_loss)?;
    let prog = b.finish(&[loss])?;

    let ze_h = make_typed(
        DType::Bf16,
        &[bsz, t_len, d],
        det_f32(bsz * t_len * d, 1, 0.5),
    )?;
    let c0_h = make_typed(DType::Bf16, &[v, d], det_f32(v * d, 2, 0.5))?;
    let c1_h = make_typed(DType::Bf16, &[v, d], det_f32(v * d, 3, 0.5))?;
    let idx0_h = TypedTensor::I64(IndexTensor::from_vec(
        [bsz, t_len],
        (0..bsz * t_len).map(|i| ((i * 7) % v) as i64).collect(),
    )?);
    let idx1_h = TypedTensor::U32(U32Tensor::from_vec(
        [bsz, t_len],
        (0..bsz * t_len)
            .map(|i| ((i * 11 + 3) % v) as u32)
            .collect(),
    )?);
    let sel_h = TypedTensor::U32(U32Tensor::from_vec([8], vec![0, 3, 7, 15, 3, 2, 9, 1])?);
    let g_h = TypedTensor::I64(IndexTensor::from_vec(
        [bsz, 8, 8],
        (0..bsz * 64).map(|i| ((i * 5 + 2) % d) as i64).collect(),
    )?);
    let base_h = make_typed(DType::Bf16, &[bsz, 8, d], det_f32(bsz * 8 * d, 4, 0.4))?;
    let tgt_h = make_typed(DType::Bf16, &[bsz, 8, d], det_f32(bsz * 8 * d, 5, 0.4))?;

    let ze_cpu = Shared::new(ze_h.clone())?;
    let c0_cpu = Shared::new(c0_h.clone())?;
    let mut cpu_tape = CpuTypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(z_e, ze_cpu.clone()),
            Binding::new(cb0, c0_cpu.clone()),
            Binding::new(cb1, Shared::new(c1_h.clone())?),
            Binding::new(idx0, Shared::new(idx0_h.clone())?),
            Binding::new(idx1, Shared::new(idx1_h.clone())?),
            Binding::new(sel_idx, Shared::new(sel_h.clone())?),
            Binding::new(g_idx, Shared::new(g_h.clone())?),
            Binding::new(base, Shared::new(base_h.clone())?),
            Binding::new(target, Shared::new(tgt_h.clone())?),
        ],
    )?;
    let ze_gpu = Shared::new(cuda.upload_typed(&ze_h)?)?;
    let c0_gpu = Shared::new(cuda.upload_typed(&c0_h)?)?;
    let mut gpu_tape = TypedTape::new(
        &cuda,
        &prog,
        &[
            Binding::new(z_e, ze_gpu.clone()),
            Binding::new(cb0, c0_gpu.clone()),
            Binding::new(cb1, Shared::new(cuda.upload_typed(&c1_h)?)?),
            Binding::new(idx0, Shared::new(cuda.upload_typed(&idx0_h)?)?),
            Binding::new(idx1, Shared::new(cuda.upload_typed(&idx1_h)?)?),
            Binding::new(sel_idx, Shared::new(cuda.upload_typed(&sel_h)?)?),
            Binding::new(g_idx, Shared::new(cuda.upload_typed(&g_h)?)?),
            Binding::new(base, Shared::new(cuda.upload_typed(&base_h)?)?),
            Binding::new(target, Shared::new(cuda.upload_typed(&tgt_h)?)?),
        ],
    )?;

    // First call warms, the second captures, and only the third is a prepared replay.
    for step in 0..3 {
        cpu_tape.forward()?;
        cpu_tape.backward_scalar(GradientMode::Overwrite)?;
        cpu_tape.sgd(&[z_e, cb0, cb1, base], 0.05)?;

        if step < 2 {
            gpu_tape.step_scalar_captured(&[z_e, cb0, cb1, base], 0.05)?;
        } else {
            assert!(gpu_tape.has_captured_graph());
            support::no_allocations(|| {
                gpu_tape
                    .step_scalar_captured(&[z_e, cb0, cb1, base], 0.05)
                    .unwrap();
            });
        }
    }
    cuda.synchronize()?;
    assert!(gpu_tape.has_captured_graph());
    assert_close(
        cuda.download_typed(gpu_tape.gradient(cb0)?.unwrap())?
            .to_f32()?
            .data(),
        cpu_tape.gradient(cb0)?.unwrap().to_f32()?.data(),
        3e-2,
    );
    assert_close(
        cuda.download_typed(gpu_tape.gradient(z_e)?.unwrap())?
            .to_f32()?
            .data(),
        cpu_tape.gradient(z_e)?.unwrap().to_f32()?.data(),
        3e-2,
    );
    assert_close(
        cuda.download_typed(&*c0_gpu.read()?)?.to_f32()?.data(),
        c0_cpu.read()?.to_f32()?.data(),
        3e-2,
    );
    assert_close(
        cuda.download_typed(&*ze_gpu.read()?)?.to_f32()?.data(),
        ze_cpu.read()?.to_f32()?.data(),
        3e-2,
    );

    // Post-update forward loss parity after 3 captured SGD steps.
    cpu_tape.forward()?;
    gpu_tape.forward()?;
    cuda.synchronize()?;
    let cpu_loss = cpu_tape.output(loss)?.storage().as_f32()?.data()[0];
    let gpu_loss = cuda
        .download_typed(gpu_tape.output(loss)?.storage())?
        .as_f32()?
        .data()[0];
    assert!(
        (cpu_loss - gpu_loss).abs() <= 2e-2,
        "post-update loss mismatch: cpu={cpu_loss} gpu={gpu_loss}"
    );
    Ok(())
}
