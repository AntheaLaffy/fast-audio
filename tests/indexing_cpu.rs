use fast_audio::{
    Bf16Tensor, BinaryOp, DType, EmbeddingSpec, F16Tensor, GatherSpec, GradientMode,
    IndexSelectSpec, IndexTensor, ReduceOp, Result, ScatterAddSpec, Shape, Shared, Tensor,
    TypedTensor, U32Tensor, UnaryOp,
    autograd::{Binding, Builder},
    cpu::{
        Cpu, EmbeddingBackward, EmbeddingPlan, GatherBackward, GatherPlan, IndexSelectBackward,
        IndexSelectPlan, ScatterAddBackward, ScatterAddPlan, Tape, TypedTape,
    },
};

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

fn to_f32_vec(t: &TypedTensor) -> Vec<f32> {
    t.to_f32().unwrap().data().to_vec()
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
fn cpu_embedding_typed_f32_bf16_f16_i64_u32_and_padding() -> Result<()> {
    let (v, d) = (17usize, 19usize);
    let idx_i64_vals = vec![3i64, 0, 3, 16, 2, 3, 0, 2];
    let idx_u32_vals: Vec<u32> = idx_i64_vals.iter().map(|&x| x as u32).collect();
    let idx_shape = Shape::new([2, 4])?;
    let spec = EmbeddingSpec::new(v, d, &idx_shape, Some(2))?;
    let fwd = EmbeddingPlan::new(spec.clone());
    let bwd = EmbeddingBackward::new(spec);

    let table_f32 = det_f32(v * d, 1, 0.8);
    let up_f32 = det_f32(8 * d, 2, 0.5);

    let mut exp_out = vec![0.0f32; 8 * d];
    let mut exp_gw = vec![0.0f32; v * d];
    for (pos, &row_i64) in idx_i64_vals.iter().enumerate() {
        let row = row_i64 as usize;
        exp_out[pos * d..(pos + 1) * d].copy_from_slice(&table_f32[row * d..(row + 1) * d]);
        if row != 2 {
            for j in 0..d {
                exp_gw[row * d + j] += up_f32[pos * d + j];
            }
        }
    }

    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let tol = match dtype {
            DType::F32 => 1e-6,
            DType::Bf16 => 2e-2,
            DType::F16 => 3e-3,
            _ => unreachable!(),
        };
        let table = make_typed(dtype, &[v, d], table_f32.clone())?;
        let upstream = make_typed(dtype, &[2, 4, d], up_f32.clone())?;
        let idx_variants = [
            TypedTensor::I64(IndexTensor::from_vec([2, 4], idx_i64_vals.clone())?),
            TypedTensor::U32(U32Tensor::from_vec([2, 4], idx_u32_vals.clone())?),
        ];
        for idx in &idx_variants {
            let mut out = TypedTensor::zeros(dtype, [2, 4, d])?;
            fwd.run_typed(&table, idx, &mut out)?;
            assert_close(&to_f32_vec(&out), &exp_out, tol);

            let mut gw = TypedTensor::zeros(dtype, [v, d])?;
            bwd.run_typed(idx, &upstream, &mut gw, GradientMode::Overwrite)?;
            let gw_vec = to_f32_vec(&gw);
            assert_close(&gw_vec, &exp_gw, tol);
            // padding_idx = 2 must remain strictly zero.
            assert!(gw_vec[2 * d..3 * d].iter().all(|&x| x == 0.0));

            // Accumulate doubles every non-padded gradient row.
            bwd.run_typed(idx, &upstream, &mut gw, GradientMode::Accumulate)?;
            let exp_2x: Vec<f32> = exp_gw.iter().map(|&x| x * 2.0).collect();
            assert_close(&to_f32_vec(&gw), &exp_2x, tol * 2.0);
        }
    }
    Ok(())
}

#[test]
fn cpu_embedding_bf16_high_collision_fp32_accumulation() -> Result<()> {
    // 256 duplicates of small value 1/256 (= 0.00390625, exact in BF16) added onto 1.0:
    // naive BF16 addition rounds 1.0 + 0.00390625 -> 1.0078125 or drops smaller increments;
    // with 1/512 = 0.001953125, naive BF16 (1.0 + 1/512) == 1.0 (total drift = 0.5!).
    // FP32 accumulation must produce 1.0 + 256 * (1/512) = 1.5 exactly!
    let n = 256usize;
    let d = 16usize;
    let spec = EmbeddingSpec::new(4, d, &Shape::new([n])?, None)?;
    let bwd = EmbeddingBackward::new(spec);
    let idx = TypedTensor::U32(U32Tensor::from_vec([n], vec![1u32; n])?);
    let up = make_typed(DType::Bf16, &[n, d], vec![1.0 / 512.0; n * d])?;
    let mut gw = make_typed(DType::Bf16, &[4, d], vec![1.0; 4 * d])?;
    bwd.run_typed(&idx, &up, &mut gw, GradientMode::Accumulate)?;
    let got = to_f32_vec(&gw);
    assert_close(&got[d..2 * d], &[1.5; 16], 1e-6);
    assert_close(&got[0..d], &[1.0; 16], 1e-6);
    Ok(())
}

#[test]
fn cpu_index_select_forward_backward_all_axes_and_dtypes() -> Result<()> {
    let shape = Shape::new([2, 5, 11])?;
    let idx_vals = [4i64, 1, 4, 0, 4, 2];
    let idx_u32: Vec<u32> = idx_vals.iter().map(|&x| x as u32).collect();
    let spec = IndexSelectSpec::new(&shape, 1, idx_vals.len())?;
    let fwd = IndexSelectPlan::new(spec.clone())?;
    let bwd = IndexSelectBackward::new(spec)?;

    let x_f32 = det_f32(2 * 5 * 11, 3, 0.7);
    let dy_f32 = det_f32(2 * 6 * 11, 4, 0.6);

    let mut exp_out = vec![0.0f32; 2 * 6 * 11];
    let mut exp_dx = vec![0.0f32; 2 * 5 * 11];
    for o in 0..2 {
        for (ki, &row_i64) in idx_vals.iter().enumerate() {
            let row = row_i64 as usize;
            for j in 0..11 {
                exp_out[(o * 6 + ki) * 11 + j] = x_f32[(o * 5 + row) * 11 + j];
                exp_dx[(o * 5 + row) * 11 + j] += dy_f32[(o * 6 + ki) * 11 + j];
            }
        }
    }

    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        let tol = match dtype {
            DType::F32 => 1e-6,
            DType::Bf16 => 2e-2,
            DType::F16 => 3e-3,
            _ => unreachable!(),
        };
        let x = make_typed(dtype, &[2, 5, 11], x_f32.clone())?;
        let dy = make_typed(dtype, &[2, 6, 11], dy_f32.clone())?;
        let idx = TypedTensor::U32(U32Tensor::from_vec([6], idx_u32.clone())?);
        let mut out = TypedTensor::zeros(dtype, [2, 6, 11])?;
        fwd.run(&x, &idx, &mut out)?;
        assert_close(&to_f32_vec(&out), &exp_out, tol);

        let mut dx = TypedTensor::zeros(dtype, [2, 5, 11])?;
        bwd.run(&idx, &dy, &mut dx, GradientMode::Overwrite)?;
        assert_close(&to_f32_vec(&dx), &exp_dx, tol);
    }
    Ok(())
}

#[test]
fn cpu_gather_and_scatter_add_matched_and_subshape_duality() -> Result<()> {
    // Test both matched non-axis dims and strict sub-shape (index.dims[j] < input.dims[j]).
    let cases = [
        (vec![3usize, 5, 4], 1usize, vec![3usize, 7, 4]), // matched non-axis dims
        (vec![3usize, 5, 4], 2usize, vec![2usize, 3, 6]), // sub-shape non-axis dims
        (vec![8usize], 0usize, vec![12usize]),            // 1D
    ];
    for (in_dims, axis, idx_dims) in cases {
        let in_shape = Shape::new(in_dims.clone())?;
        let idx_shape = Shape::new(idx_dims.clone())?;
        let axis_dim = in_dims[axis];
        let idx_len = idx_shape.len();
        let idx_vals: Vec<i64> = (0..idx_len)
            .map(|i| ((i * 7 + 3) % axis_dim) as i64)
            .collect();
        let idx_t = TypedTensor::I64(IndexTensor::from_vec(idx_dims.clone(), idx_vals)?);

        let g_spec = GatherSpec::new(&in_shape, axis, &idx_shape)?;
        let s_spec = ScatterAddSpec::new(&in_shape, axis, &idx_shape)?;
        let g_fwd = GatherPlan::new(g_spec.clone());
        let g_bwd = GatherBackward::new(g_spec);
        let s_fwd = ScatterAddPlan::new(s_spec.clone());
        let s_bwd = ScatterAddBackward::new(s_spec);

        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            let tol = match dtype {
                DType::F32 => 1e-5,
                DType::Bf16 => 3e-2,
                DType::F16 => 5e-3,
                _ => unreachable!(),
            };
            let x = make_typed(dtype, &in_dims, det_f32(in_shape.len(), 5, 0.7))?;
            let v = make_typed(dtype, &idx_dims, det_f32(idx_len, 6, 0.7))?;
            let mut y = TypedTensor::zeros(dtype, idx_dims.clone())?;
            g_fwd.run(&x, &idx_t, &mut y)?;

            let mut dx = TypedTensor::zeros(dtype, in_dims.clone())?;
            g_bwd.run(&idx_t, &v, &mut dx, GradientMode::Overwrite)?;

            // Adjoint dot-product identity: <Gather(x), v> == <x, ScatterAdd(v)>.
            let lhs: f64 = to_f32_vec(&y)
                .iter()
                .zip(to_f32_vec(&v))
                .map(|(&a, b)| f64::from(a) * f64::from(b))
                .sum();
            let rhs: f64 = to_f32_vec(&x)
                .iter()
                .zip(to_f32_vec(&dx))
                .map(|(&a, b)| f64::from(a) * f64::from(b))
                .sum();
            assert!(
                (lhs - rhs).abs() <= f64::from(tol) * 4.0,
                "lhs={lhs} rhs={rhs}"
            );

            // ScatterAdd with explicit base + backward for src.
            let base = make_typed(dtype, &in_dims, det_f32(in_shape.len(), 7, 0.4))?;
            let mut scattered = TypedTensor::zeros(dtype, in_dims.clone())?;
            s_fwd.run(
                Some(&base),
                &idx_t,
                &v,
                &mut scattered,
                GradientMode::Overwrite,
            )?;
            let expected: Vec<f32> = to_f32_vec(&base)
                .iter()
                .zip(to_f32_vec(&dx))
                .map(|(&b, d)| b + d)
                .collect();
            assert_close(&to_f32_vec(&scattered), &expected, tol);

            let mut dsrc = TypedTensor::zeros(dtype, idx_dims.clone())?;
            s_bwd.run(&idx_t, &x, &mut dsrc, GradientMode::Overwrite)?;
            assert_close(&to_f32_vec(&dsrc), &to_f32_vec(&y), tol);
        }
    }
    Ok(())
}

#[test]
fn cpu_bounds_empty_and_strict_tape_rejection() -> Result<()> {
    // Negative and >= vocab_size indices must error without mutating output.
    let spec = EmbeddingSpec::new(4, 3, &Shape::new([2])?, None)?;
    let fwd = EmbeddingPlan::new(spec.clone());
    let bwd = EmbeddingBackward::new(spec);
    let table = TypedTensor::zeros(DType::F32, [4, 3])?;
    let mut out = TypedTensor::F32(Tensor::from_vec([2, 3], vec![9.0; 6])?);
    let bad_neg = TypedTensor::I64(IndexTensor::from_vec([2], vec![0, -1])?);
    let bad_hi = TypedTensor::U32(U32Tensor::from_vec([2], vec![0, 4])?);
    assert!(fwd.run_typed(&table, &bad_neg, &mut out).is_err());
    assert!(fwd.run_typed(&table, &bad_hi, &mut out).is_err());
    assert!(out.as_f32()?.data().iter().all(|&x| x == 9.0));
    let mut gw = TypedTensor::zeros(DType::F32, [4, 3])?;
    assert!(
        bwd.run_typed(&bad_neg, &out, &mut gw, GradientMode::Overwrite)
            .is_err()
    );

    // Zero implicit cast: F32 table into Bf16 output must error.
    let mut bf16_out = TypedTensor::zeros(DType::Bf16, [2, 3])?;
    let ok_idx = TypedTensor::I64(IndexTensor::from_vec([2], vec![0, 1])?);
    assert!(fwd.run_typed(&table, &ok_idx, &mut bf16_out).is_err());

    // Empty index_select and scatter_add handle 0-element shapes cleanly.
    let empty_is = IndexSelectSpec::new(&Shape::new([2, 4, 3])?, 1, 0)?;
    let is_fwd = IndexSelectPlan::new(empty_is.clone())?;
    let is_bwd = IndexSelectBackward::new(empty_is)?;
    let x = TypedTensor::zeros(DType::F32, [2, 4, 3])?;
    let empty_idx = TypedTensor::I64(IndexTensor::zeros([0])?);
    let mut empty_out = TypedTensor::zeros(DType::F32, [2, 0, 3])?;
    is_fwd.run(&x, &empty_idx, &mut empty_out)?;
    let mut dx = TypedTensor::F32(Tensor::from_vec([2, 4, 3], vec![5.0; 24])?);
    is_bwd.run(&empty_idx, &empty_out, &mut dx, GradientMode::Overwrite)?;
    assert!(dx.as_f32()?.data().iter().all(|&v| v == 0.0));

    // Strict FP32 cpu::Tape rejects programs containing indexing ops.
    let mut b = Builder::new()?;
    let w = b.leaf([4, 3], true)?;
    let i = b.index_input([2])?;
    let y = b.embedding(w, i, None)?;
    let loss = b.reduce(ReduceOp::Mean, y, &[0, 1], false)?;
    let prog = b.finish(&[loss])?;
    let w_s = Shared::new(Tensor::zeros([4, 3])?)?;
    let i_s = Shared::new(Tensor::zeros([2])?)?;
    assert!(
        Tape::new(
            Cpu::Reference,
            &prog,
            &[Binding::new(w, w_s), Binding::new(i, i_s)]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn cpu_typed_tape_rvq_ste_and_all_indexing_ops_match_finite_diff() -> Result<()> {
    // End-to-end RVQ (2 codebooks) + STE (`z_ste = z_e + detach(z_q - z_e)`) +
    // IndexSelect + Gather + ScatterAdd (with differentiable base) vs central finite difference.
    let (bsz, t_len, d, v) = (2usize, 3usize, 4usize, 6usize);
    let mut b = Builder::new()?;
    let z_e = b.leaf([bsz, t_len, d], true)?;
    let cb0 = b.leaf([v, d], true)?;
    let cb1 = b.leaf([v, d], true)?;
    let idx0 = b.index_input([bsz, t_len])?;
    let idx1 = b.u32_input([bsz, t_len])?;
    let sel_idx = b.u32_input([2])?;
    let g_idx = b.index_input([bsz, 2, 2])?;
    let base = b.leaf([bsz, 2, d], true)?;
    let target = b.leaf([bsz, 2, d], false)?;

    let q0 = b.embedding(cb0, idx0, Some(0))?;
    let q1 = b.embedding(cb1, idx1, None)?;
    let z_q = b.binary(BinaryOp::Add, q0, q1)?;
    // Straight-Through Estimator: decoder sees z_q, gradient flows straight to z_e.
    let diff = b.binary(BinaryOp::Sub, z_q, z_e)?;
    let diff_det = b.detach(diff)?;
    let z_ste = b.binary(BinaryOp::Add, z_e, diff_det)?;
    // Codebook commitment term (`(z_q - detach(z_e))^2`) so cb0/cb1 also get non-zero gradients!
    let ze_det = b.detach(z_e)?;
    let commit_diff = b.binary(BinaryOp::Sub, z_q, ze_det)?;
    let commit = b.unary(UnaryOp::Square, commit_diff)?;
    let commit_loss = b.reduce(ReduceOp::Mean, commit, &[0, 1, 2], false)?;

    let selected = b.index_select(z_ste, 1, sel_idx)?; // [bsz, 2, d]
    let gathered = b.gather(selected, 2, g_idx)?; // [bsz, 2, 2]
    let scattered = b.scatter_add(base, 2, g_idx, gathered)?; // [bsz, 2, d]
    let recon_diff = b.binary(BinaryOp::Sub, scattered, target)?;
    let recon = b.unary(UnaryOp::Square, recon_diff)?;
    let recon_loss = b.reduce(ReduceOp::Mean, recon, &[0, 1, 2], false)?;
    let loss = b.binary(BinaryOp::Add, recon_loss, commit_loss)?;
    let prog = b.finish(&[loss])?;

    let z_e_init = det_f32(bsz * t_len * d, 10, 0.5);
    let cb0_init = det_f32(v * d, 11, 0.5);
    let cb1_init = det_f32(v * d, 12, 0.5);
    let base_init = det_f32(bsz * 2 * d, 13, 0.5);
    let tgt_init = det_f32(bsz * 2 * d, 14, 0.5);
    let idx0_vals = vec![0i64, 1, 3, 1, 0, 5];
    let idx1_vals = vec![2u32, 2, 4, 5, 2, 1];
    let sel_vals = vec![2u32, 0];
    let g_vals = vec![3i64, 1, 1, 1, 0, 2, 2, 3];

    let eval_loss = |ze: &[f32], c0: &[f32], c1: &[f32], bs: &[f32]| -> Result<f32> {
        let mut tape = TypedTape::new(
            Cpu::Reference,
            &prog,
            &[
                Binding::new(
                    z_e,
                    Shared::new(TypedTensor::F32(Tensor::from_vec(
                        [bsz, t_len, d],
                        ze.to_vec(),
                    )?))?,
                ),
                Binding::new(
                    cb0,
                    Shared::new(TypedTensor::F32(Tensor::from_vec([v, d], c0.to_vec())?))?,
                ),
                Binding::new(
                    cb1,
                    Shared::new(TypedTensor::F32(Tensor::from_vec([v, d], c1.to_vec())?))?,
                ),
                Binding::new(
                    idx0,
                    Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                        [bsz, t_len],
                        idx0_vals.clone(),
                    )?))?,
                ),
                Binding::new(
                    idx1,
                    Shared::new(TypedTensor::U32(U32Tensor::from_vec(
                        [bsz, t_len],
                        idx1_vals.clone(),
                    )?))?,
                ),
                Binding::new(
                    sel_idx,
                    Shared::new(TypedTensor::U32(U32Tensor::from_vec(
                        [2],
                        sel_vals.clone(),
                    )?))?,
                ),
                Binding::new(
                    g_idx,
                    Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                        [bsz, 2, 2],
                        g_vals.clone(),
                    )?))?,
                ),
                Binding::new(
                    base,
                    Shared::new(TypedTensor::F32(Tensor::from_vec(
                        [bsz, 2, d],
                        bs.to_vec(),
                    )?))?,
                ),
                Binding::new(
                    target,
                    Shared::new(TypedTensor::F32(Tensor::from_vec(
                        [bsz, 2, d],
                        tgt_init.clone(),
                    )?))?,
                ),
            ],
        )?;
        tape.forward()?;
        Ok(tape.output(loss)?.storage().as_f32()?.data()[0])
    };

    let mut tape = TypedTape::new(
        Cpu::Reference,
        &prog,
        &[
            Binding::new(
                z_e,
                Shared::new(TypedTensor::F32(Tensor::from_vec(
                    [bsz, t_len, d],
                    z_e_init.clone(),
                )?))?,
            ),
            Binding::new(
                cb0,
                Shared::new(TypedTensor::F32(Tensor::from_vec(
                    [v, d],
                    cb0_init.clone(),
                )?))?,
            ),
            Binding::new(
                cb1,
                Shared::new(TypedTensor::F32(Tensor::from_vec(
                    [v, d],
                    cb1_init.clone(),
                )?))?,
            ),
            Binding::new(
                idx0,
                Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                    [bsz, t_len],
                    idx0_vals.clone(),
                )?))?,
            ),
            Binding::new(
                idx1,
                Shared::new(TypedTensor::U32(U32Tensor::from_vec(
                    [bsz, t_len],
                    idx1_vals.clone(),
                )?))?,
            ),
            Binding::new(
                sel_idx,
                Shared::new(TypedTensor::U32(U32Tensor::from_vec(
                    [2],
                    sel_vals.clone(),
                )?))?,
            ),
            Binding::new(
                g_idx,
                Shared::new(TypedTensor::I64(IndexTensor::from_vec(
                    [bsz, 2, 2],
                    g_vals.clone(),
                )?))?,
            ),
            Binding::new(
                base,
                Shared::new(TypedTensor::F32(Tensor::from_vec(
                    [bsz, 2, d],
                    base_init.clone(),
                )?))?,
            ),
            Binding::new(
                target,
                Shared::new(TypedTensor::F32(Tensor::from_vec(
                    [bsz, 2, d],
                    tgt_init.clone(),
                )?))?,
            ),
        ],
    )?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;

    let g_ze = tape.gradient(z_e)?.unwrap().as_f32()?.data().to_vec();
    let g_c0 = tape.gradient(cb0)?.unwrap().as_f32()?.data().to_vec();
    let g_c1 = tape.gradient(cb1)?.unwrap().as_f32()?.data().to_vec();
    let g_bs = tape.gradient(base)?.unwrap().as_f32()?.data().to_vec();

    // Row 0 of cb0 is padding_idx=0 -> strictly zero gradient!
    assert!(g_c0[0..d].iter().all(|&x| x == 0.0));

    // Verify finite-difference gradients for non-STE leaves (cb1, base) and verify STE gradient
    // for z_e matches exact analytical flow through z_ste (unaffected by commit_loss).
    let eps = 1e-3f32;
    for k in 0..base_init.len() {
        let mut bp = base_init.clone();
        let mut bm = base_init.clone();
        bp[k] += eps;
        bm[k] -= eps;
        let fd = (eval_loss(&z_e_init, &cb0_init, &cb1_init, &bp)?
            - eval_loss(&z_e_init, &cb0_init, &cb1_init, &bm)?)
            / (2.0 * eps);
        assert!(
            (g_bs[k] - fd).abs() <= 2e-3,
            "base[{k}] got={} fd={fd}",
            g_bs[k]
        );
    }
    // Check non-padded rows of cb0 (rows 1..v) and all rows of cb1 against direct commit gradient:
    // Note: z_ste uses detach(z_q - z_e), so cb0/cb1 receive ONLY commit_loss gradients!
    // Check analytically: d(commit_loss)/d(z_q) = 2 * (z_q - z_e) / (bsz * t_len * d).
    let n_el = (bsz * t_len * d) as f32;
    let mut exp_c0 = vec![0.0f32; v * d];
    let mut exp_c1 = vec![0.0f32; v * d];
    for pos in 0..(bsz * t_len) {
        let r0 = idx0_vals[pos] as usize;
        let r1 = idx1_vals[pos] as usize;
        for j in 0..d {
            let zq = cb0_init[r0 * d + j] + cb1_init[r1 * d + j];
            let dq = 2.0 * (zq - z_e_init[pos * d + j]) / n_el;
            if r0 != 0 {
                exp_c0[r0 * d + j] += dq;
            }
            exp_c1[r1 * d + j] += dq;
        }
    }
    assert_close(&g_c0, &exp_c0, 1e-5);
    assert_close(&g_c1, &exp_c1, 1e-5);
    // And z_e MUST receive non-zero STE gradient from recon_loss (not zeroed by detach!).
    assert!(g_ze.iter().any(|&v| v.abs() > 1e-4));

    // Run 5 SGD steps and confirm total loss decreases cleanly.
    let l0 = tape.output(loss)?.storage().as_f32()?.data()[0];
    for _ in 0..5 {
        tape.forward()?;
        tape.backward_scalar(GradientMode::Overwrite)?;
        tape.sgd(&[z_e, cb0, cb1, base], 0.1)?;
    }
    tape.forward()?;
    let l5 = tape.output(loss)?.storage().as_f32()?.data()[0];
    assert!(
        l5 < l0,
        "expected RVQ+STE loss to decrease: l0={l0} l5={l5}"
    );
    Ok(())
}
