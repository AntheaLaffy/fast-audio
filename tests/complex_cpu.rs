use fast_audio::{
    BoolTensor, Complex64, Complex64Tensor, DType, GradientMode, IndexTensor, Layout, Shared,
    Tensor, TypedTensor, U32Tensor,
    autograd::{Binding, Builder},
    cpu::{
        ComplexAbsBackward, ComplexAbsPlan, ComplexBinaryBackward, ComplexBinaryOp,
        ComplexBinaryPlan, ComplexConjBackward, ComplexConjPlan, Cpu, TypedTape,
    },
};

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance, "index {index}: {a} != {b}");
    }
}

fn typed_complex_data(tensor: &TypedTensor) -> &[Complex64] {
    match tensor {
        TypedTensor::Complex64(tensor) => tensor.data(),
        other => panic!("expected Complex64 tensor, got {:?}", other.dtype()),
    }
}

#[test]
fn auxiliary_storage_supports_signed_strides_and_mutation() {
    let reverse_rows = Layout::from_strides([2, 3], [-3, 1], 3).unwrap();
    let mut indices = U32Tensor::from_vec([2, 3], vec![0, 1, 2, 3, 4, 5]).unwrap();
    let view = indices.view(&reverse_rows).unwrap();
    assert_eq!(
        view.iter().copied().collect::<Vec<_>>(),
        vec![3, 4, 5, 0, 1, 2]
    );
    {
        let mut view = indices.view_mut(&reverse_rows).unwrap();
        for value in view.iter_mut() {
            *value += 10;
        }
    }
    assert_eq!(indices.data(), &[10, 11, 12, 13, 14, 15]);

    let mask = BoolTensor::from_vec([2, 3], vec![false, true, false, true, false, true]).unwrap();
    let view = mask.view(&reverse_rows).unwrap();
    assert_eq!(
        view.iter().copied().collect::<Vec<_>>(),
        vec![true, false, true, false, true, false]
    );
    let bad = Layout::contiguous([2, 4]).unwrap();
    assert!(mask.view(&bad).is_err());
}

#[test]
fn complex_storage_has_exact_pair_view_and_typed_metadata() {
    let mut tensor = Complex64Tensor::from_vec(
        [2],
        vec![Complex64::new(1.25, -2.5), Complex64::new(3.0, 4.5)],
    )
    .unwrap();
    assert_eq!(tensor.dtype(), DType::Complex64);
    assert_eq!(tensor.byte_len(), 16);
    let pairs = tensor.as_real().unwrap();
    assert_eq!(pairs.layout().shape().dims(), &[2, 2]);
    assert_eq!(pairs.as_slice().unwrap(), &[1.25, -2.5, 3.0, 4.5]);
    drop(pairs);
    {
        let mut pairs = tensor.as_real_mut().unwrap();
        pairs.as_slice_mut().unwrap()[1] = 9.0;
    }
    assert_eq!(tensor.data()[0], Complex64::new(1.25, 9.0));

    assert_eq!(DType::U32.byte_size(), 4);
    assert_eq!(DType::Bool.byte_size(), 1);
    assert!(DType::U32.is_auxiliary());
    assert!(DType::Bool.is_auxiliary());
    assert!(DType::Complex64.is_complex());
    assert!(fast_audio::TypedTensor::zeros(DType::Complex64, [2]).is_ok());
}

#[test]
fn complex_cpu_plans_handle_broadcasts_signed_strides_and_local_vjps() {
    let left_layout = Layout::from_strides([2, 1], [-1, 1], 1).unwrap();
    let right_layout = Layout::contiguous([1, 3]).unwrap();
    let output_layout = Layout::contiguous([2, 3]).unwrap();
    let left = Complex64Tensor::from_vec(
        [2, 1],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
    )
    .unwrap();
    let right = Complex64Tensor::from_vec(
        [1, 3],
        vec![
            Complex64::new(2.0, -1.0),
            Complex64::new(-1.0, 0.5),
            Complex64::new(0.25, 3.0),
        ],
    )
    .unwrap();
    let mut output = Complex64Tensor::zeros([2, 3]).unwrap();
    let mut conjugated = Complex64Tensor::zeros([2, 1]).unwrap();
    ComplexConjPlan::new(&left_layout, &left_layout)
        .unwrap()
        .run(
            &left.view(&left_layout).unwrap(),
            &mut conjugated.view_mut(&left_layout).unwrap(),
        )
        .unwrap();
    assert_eq!(
        conjugated.data(),
        &[Complex64::new(1.0, -2.0), Complex64::new(3.0, -4.0)]
    );
    let plan = ComplexBinaryPlan::new(
        ComplexBinaryOp::Mul,
        &left_layout,
        &right_layout,
        &output_layout,
    )
    .unwrap();
    plan.run(
        &left.view(&left_layout).unwrap(),
        &right.view(&right_layout).unwrap(),
        &mut output.view_mut(&output_layout).unwrap(),
    )
    .unwrap();
    let expected = [
        Complex64::new(10.0, 5.0),
        Complex64::new(-5.0, -2.5),
        Complex64::new(-11.25, 10.0),
        Complex64::new(4.0, 3.0),
        Complex64::new(-2.0, -1.5),
        Complex64::new(-5.75, 3.5),
    ];
    assert_eq!(output.data(), &expected);

    let dy = Complex64Tensor::from_vec([2, 3], vec![Complex64::new(1.0, 0.0); 6]).unwrap();
    let mut dleft = Complex64Tensor::zeros([2, 1]).unwrap();
    ComplexBinaryBackward::new(
        ComplexBinaryOp::Mul,
        0,
        &left_layout,
        &right_layout,
        &output_layout,
        &left_layout,
    )
    .unwrap()
    .run(
        &left.view(&left_layout).unwrap(),
        &right.view(&right_layout).unwrap(),
        &dy.view(&output_layout).unwrap(),
        &mut dleft.view_mut(&left_layout).unwrap(),
        GradientMode::Overwrite,
    )
    .unwrap();
    assert_eq!(
        dleft.data(),
        &[Complex64::new(1.25, -2.5), Complex64::new(1.25, -2.5)]
    );

    let mut dright = Complex64Tensor::zeros([1, 3]).unwrap();
    ComplexBinaryBackward::new(
        ComplexBinaryOp::Mul,
        1,
        &left_layout,
        &right_layout,
        &output_layout,
        &right_layout,
    )
    .unwrap()
    .run(
        &left.view(&left_layout).unwrap(),
        &right.view(&right_layout).unwrap(),
        &dy.view(&output_layout).unwrap(),
        &mut dright.view_mut(&right_layout).unwrap(),
        GradientMode::Overwrite,
    )
    .unwrap();
    assert_eq!(
        dright.data(),
        &[
            Complex64::new(4.0, -6.0),
            Complex64::new(4.0, -6.0),
            Complex64::new(4.0, -6.0)
        ]
    );

    let mut dconj = Complex64Tensor::zeros([2, 1]).unwrap();
    ComplexConjBackward::new(&left_layout, &left_layout)
        .unwrap()
        .run(
            &left.view(&left_layout).unwrap(),
            &mut dconj.view_mut(&left_layout).unwrap(),
            GradientMode::Overwrite,
        )
        .unwrap();
    assert_eq!(
        dconj.data(),
        &[Complex64::new(1.0, -2.0), Complex64::new(3.0, -4.0)]
    );
}

#[test]
fn complex_abs_plan_has_stable_zero_subgradient() {
    let layout = Layout::contiguous([3]).unwrap();
    let source = Complex64Tensor::from_vec(
        [3],
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 2.0),
        ],
    )
    .unwrap();
    let mut output = Tensor::zeros([3]).unwrap();
    ComplexAbsPlan::new(&layout, &layout, 1e-3)
        .unwrap()
        .run(
            &source.view(&layout).unwrap(),
            &mut output.view_mut(&layout).unwrap(),
        )
        .unwrap();
    assert_close(output.data(), &[5.0000005, 0.001, 2.236068], 2e-6);

    let upstream = Tensor::from_vec([3], vec![2.0, 7.0, -1.0]).unwrap();
    let mut dx = Complex64Tensor::zeros([3]).unwrap();
    ComplexAbsBackward::new(&layout, &layout, &layout, 0.0)
        .unwrap()
        .run(
            &source.view(&layout).unwrap(),
            &upstream.view(&layout).unwrap(),
            &mut dx.view_mut(&layout).unwrap(),
            GradientMode::Overwrite,
        )
        .unwrap();
    assert_eq!(
        dx.data(),
        &[
            Complex64::new(1.2, 1.6),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.4472136, -0.8944272),
        ]
    );
    assert!(ComplexAbsPlan::new(&layout, &layout, -1.0).is_err());
}

#[test]
fn auxiliary_builder_leaves_are_bound_without_gradients() {
    let mut builder = Builder::new().unwrap();
    let index = builder.index_input([2]).unwrap();
    let mask = builder.mask_input([2]).unwrap();
    let codes = builder.u32_input([2]).unwrap();
    let program = builder.finish(&[index, mask, codes]).unwrap();
    assert_eq!(program.dtype(index).unwrap(), DType::I64);
    assert_eq!(program.dtype(mask).unwrap(), DType::Bool);
    assert_eq!(program.dtype(codes).unwrap(), DType::U32);
    assert!(!program.requires_grad(index).unwrap());
    assert!(!program.requires_grad(mask).unwrap());
    assert!(!program.requires_grad(codes).unwrap());

    let index_owner = Shared::new(fast_audio::TypedTensor::from(
        IndexTensor::from_vec([2], vec![4, 1]).unwrap(),
    ))
    .unwrap();
    let mask_owner = Shared::new(fast_audio::TypedTensor::from(
        BoolTensor::from_vec([2], vec![true, false]).unwrap(),
    ))
    .unwrap();
    let codes_owner = Shared::new(fast_audio::TypedTensor::from(
        U32Tensor::from_vec([2], vec![7, 9]).unwrap(),
    ))
    .unwrap();
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &program,
        &[
            Binding::new(index, index_owner),
            Binding::new(mask, mask_owner),
            Binding::new(codes, codes_owner),
        ],
    )
    .unwrap();
    tape.forward().unwrap();
    assert!(tape.gradient(index).unwrap().is_none());
    assert!(tape.gradient(mask).unwrap().is_none());
    assert!(tape.gradient(codes).unwrap().is_none());
    assert_eq!(tape.output(index).unwrap().storage().dtype(), DType::I64);
}

#[test]
fn complex_typed_tape_runs_forward_and_complex_gradients() -> fast_audio::Result<()> {
    let mut builder = Builder::new()?;
    let left = builder.complex_leaf([2, 1], true)?;
    let right = builder.complex_leaf([1, 2], true)?;
    let product = builder.complex_binary(ComplexBinaryOp::Mul, left, right)?;
    let root = builder.complex_conj(product)?;
    let program = builder.finish(&[root])?;

    let mut tape = TypedTape::new(
        Cpu::Reference,
        &program,
        &[
            Binding::new(
                left,
                Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
                    [2, 1],
                    vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
                )?))?,
            ),
            Binding::new(
                right,
                Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
                    [1, 2],
                    vec![Complex64::new(2.0, -1.0), Complex64::new(-1.0, 0.5)],
                )?))?,
            ),
        ],
    )?;
    tape.forward()?;
    let output = tape.output(root)?;
    assert_eq!(output.storage().dtype(), DType::Complex64);
    let output_tensor = output.storage().clone();
    let output_layout = output.layout().clone();
    drop(output);
    assert_eq!(
        typed_complex_data(&output_tensor),
        &[
            Complex64::new(4.0, -3.0),
            Complex64::new(-2.0, 1.5),
            Complex64::new(10.0, -5.0),
            Complex64::new(-5.0, 2.5),
        ]
    );

    let seed = TypedTensor::from(Complex64Tensor::from_vec(
        [2, 2],
        vec![Complex64::new(1.0, 0.0); 4],
    )?);
    tape.backward(
        &[fast_audio::autograd::Seed::new(root, &seed, &output_layout)],
        GradientMode::Overwrite,
    )?;
    let left_grad = tape.gradient(left)?.unwrap();
    let right_grad = tape.gradient(right)?.unwrap();
    assert_eq!(
        typed_complex_data(left_grad),
        &[Complex64::new(1.0, 0.5), Complex64::new(1.0, 0.5)]
    );
    assert_eq!(
        typed_complex_data(right_grad),
        &[Complex64::new(4.0, -6.0), Complex64::new(4.0, -6.0)]
    );
    Ok(())
}

#[test]
fn complex_abs_typed_tape_propagates_real_seed_and_zero_subgradient() -> fast_audio::Result<()> {
    let mut builder = Builder::new()?;
    let input = builder.complex_leaf([3], true)?;
    let magnitude = builder.complex_abs(input, 0.0)?;
    let loss = builder.reduce(fast_audio::ReduceOp::Sum, magnitude, &[0], false)?;
    let program = builder.finish(&[loss])?;
    let owner = Shared::new(TypedTensor::from(Complex64Tensor::from_vec(
        [3],
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 2.0),
        ],
    )?))?;
    let mut tape = TypedTape::new(Cpu::Reference, &program, &[Binding::new(input, owner)])?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;
    assert_eq!(
        typed_complex_data(tape.gradient(input)?.unwrap()),
        &[
            Complex64::new(0.6, 0.8),
            Complex64::new(0.0, 0.0),
            Complex64::new(-0.4472136, 0.8944272),
        ]
    );
    Ok(())
}

#[path = "support/complex.rs"]
mod reference;
#[allow(dead_code)]
mod support;

#[test]
fn complex_training_matches_physical_fp64_gradients() -> fast_audio::Result<()> {
    let (program, [x, y], loss) = reference::graph()?;
    let [a, b] = reference::inputs()?;
    let (a, b) = (Shared::new(a)?, Shared::new(b)?);
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &program,
        &[Binding::new(x, a.clone()), Binding::new(y, b.clone())],
    )?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;
    reference::check_backward(
        "cpu",
        tape.output(loss)?.storage().as_f32()?.data()[0],
        tape.gradient(x)?.unwrap(),
        tape.gradient(y)?.unwrap(),
    );
    support::no_allocations(|| {
        tape.backward_scalar(GradientMode::Accumulate).unwrap();
    });
    reference::check_gradients(tape.gradient(x)?.unwrap(), tape.gradient(y)?.unwrap(), 2.);
    tape.sgd(&[x, y], reference::RATE / 2.)?;
    reference::check_steps(&*a.read()?, &*b.read()?, 1);
    tape.zero_grad()?;
    reference::check_gradients(tape.gradient(x)?.unwrap(), tape.gradient(y)?.unwrap(), 0.);
    Ok(())
}

#[test]
fn complex_scalar_requires_explicit_seed_and_only_saves_the_multiplier() -> fast_audio::Result<()> {
    use fast_audio::{Error, UnaryOp, autograd::Seed};
    let mut builder = Builder::new()?;
    let x = builder.complex_leaf([], true)?;
    let y = builder.complex_leaf([], false)?;
    let mask = builder.mask_input([])?;
    assert!(builder.cast(x, DType::F32).is_err());
    assert!(builder.unary(UnaryOp::Square, x).is_err());
    assert!(builder.complex_abs(mask, 0.).is_err());
    assert!(builder.cast(mask, DType::F32).is_err());
    let product = builder.complex_binary(ComplexBinaryOp::Mul, x, y)?;
    let program = builder.finish(&[product])?;
    let scalar = |a, b| {
        TypedTensor::from(Complex64Tensor::from_vec([], vec![Complex64::new(a, b)]).unwrap())
    };
    let a = Shared::new(scalar(1., 2.))?;
    let b = Shared::new(scalar(-2., 3.))?;
    let mut tape = TypedTape::new(
        Cpu::Reference,
        &program,
        &[
            Binding::new(x, a.clone()),
            Binding::new(y, b.clone()),
            Binding::new(mask, Shared::new(TypedTensor::zeros(DType::Bool, [])?)?),
        ],
    )?;
    tape.forward()?;
    assert!(tape.backward_scalar(GradientMode::Overwrite).is_err());
    let layout = Layout::contiguous([])?;
    let seed = scalar(2., 1.);
    let seeds = [Seed::new(product, &seed, &layout)];
    a.write()?.as_complex64_mut()?.data_mut()[0] = Complex64::default();
    tape.backward(&seeds, GradientMode::Overwrite)?;
    assert_eq!(
        tape.gradient(x)?.unwrap().as_complex64()?.data(),
        &[Complex64::new(-1., -8.)]
    );
    b.write()?.as_complex64_mut()?.data_mut()[0] = Complex64::default();
    assert!(matches!(
        tape.backward(&seeds, GradientMode::Overwrite),
        Err(Error::StorageModified { .. })
    ));
    Ok(())
}

#[test]
fn spectral_pair_views_preserve_signed_strides_and_exclusive_writes() -> fast_audio::Result<()> {
    let pairs = Layout::from_strides([2, 2], [-4, 1], 4)?;
    let complex = pairs.as_complex()?;
    assert_eq!(complex.as_real()?, pairs);
    let mut real = Tensor::from_vec([3, 2], vec![1., 2., 3., 4., 5., 6.])?;
    let view = real.view_as_complex(&complex)?;
    assert_eq!(view.get(&[0]), Some(&Complex64::new(5., 6.)));
    assert_eq!(view.as_real()?.as_view().get(&[1, 1]), Some(&2.));
    let mut view = real.view_as_complex_mut(&complex)?;
    *view.get_mut(&[1]).unwrap() = Complex64::new(-1., -2.);
    *view.as_real_mut()?.as_view_mut().get_mut(&[0, 1]).unwrap() = -6.;
    assert_eq!(real.data(), &[-1., -2., 3., 4., 5., -6.]);
    for layout in [
        Layout::contiguous([2, 3])?,
        Layout::from_strides([2, 2], [3, 1], 0)?,
        Layout::from_strides([2, 2], [2, 1], 1)?,
        Layout::from_strides([2, 2], [1, 2], 0)?,
    ] {
        assert!(layout.as_complex().is_err());
    }
    let broadcast = Layout::from_strides([4, 2], [0, 1], 0)?.as_complex()?;
    assert!(real.view_as_complex_mut(&broadcast).is_err());
    assert_eq!(
        Layout::contiguous([0, 2])?.as_complex()?.shape().dims(),
        &[0]
    );
    Ok(())
}

#[test]
fn magnitude_handles_extreme_finite_scales() -> fast_audio::Result<()> {
    let input = Complex64Tensor::from_vec(
        [2],
        vec![Complex64::new(3e25, 4e25), Complex64::new(3e-30, 4e-30)],
    )?;
    let layout = Layout::contiguous([2])?;
    let mut output = Tensor::zeros([2])?;
    let mut grad = Complex64Tensor::zeros([2])?;
    ComplexAbsPlan::new(&layout, &layout, 0.)?
        .run(&input.view(&layout)?, &mut output.view_mut(&layout)?)?;
    support::close(output.data(), &[5e25, 5e-30], 0., 2e-7);
    let dy = Tensor::from_vec([2], vec![1., 1.])?;
    ComplexAbsBackward::new(&layout, &layout, &layout, 0.)?.run(
        &input.view(&layout)?,
        &dy.view(&layout)?,
        &mut grad.view_mut(&layout)?,
        GradientMode::Overwrite,
    )?;
    support::close(
        grad.as_real()?.as_slice().unwrap(),
        &[0.6, 0.8, 0.6, 0.8],
        0.,
        2e-7,
    );
    Ok(())
}

#[test]
fn complex_cpu_vectorized_dense_and_broadcast_paths_match_scalar() -> fast_audio::Result<()> {
    // Length 37 exercises AVX2 8-wide, 4-wide, and scalar tail paths plus zero/normal entries.
    let n = 37usize;
    let layout = Layout::contiguous([n])?;
    let a_vals: Vec<_> = (0..n)
        .map(|i| {
            if i == 13 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new((i as f32 - 18.0) * 0.17, (11.0 - i as f32) * 0.13)
            }
        })
        .collect();
    let b_vals: Vec<_> = (0..n)
        .map(|i| Complex64::new((i as f32 - 7.0) * 0.11, (i as f32 - 20.0) * 0.19))
        .collect();
    let dy_vals: Vec<_> = (0..n)
        .map(|i| Complex64::new((i as f32) * 0.05 - 0.8, 0.9 - (i as f32) * 0.04))
        .collect();
    let dy_r_vals: Vec<_> = (0..n).map(|i| (i as f32 - 15.0) * 0.09).collect();

    let a = Complex64Tensor::from_vec([n], a_vals.clone())?;
    let b = Complex64Tensor::from_vec([n], b_vals.clone())?;
    let dy = Complex64Tensor::from_vec([n], dy_vals.clone())?;
    let dy_r = Tensor::from_vec([n], dy_r_vals.clone())?;

    let mut out = Complex64Tensor::zeros([n])?;
    ComplexConjPlan::new(&layout, &layout)?.run(&a.view(&layout)?, &mut out.view_mut(&layout)?)?;
    for (i, &av) in a_vals.iter().enumerate() {
        assert_eq!(out.data()[i], av.conj());
    }
    ComplexConjBackward::new(&layout, &layout)?.run(
        &dy.view(&layout)?,
        &mut out.view_mut(&layout)?,
        GradientMode::Accumulate,
    )?;
    for i in 0..n {
        let exp = Complex64::new(a_vals[i].re + dy_vals[i].re, -a_vals[i].im - dy_vals[i].im);
        assert_close(
            &[out.data()[i].re, out.data()[i].im],
            &[exp.re, exp.im],
            1e-6,
        );
    }

    for op in [
        ComplexBinaryOp::Add,
        ComplexBinaryOp::Sub,
        ComplexBinaryOp::Mul,
    ] {
        ComplexBinaryPlan::new(op, &layout, &layout, &layout)?.run(
            &a.view(&layout)?,
            &b.view(&layout)?,
            &mut out.view_mut(&layout)?,
        )?;
        for i in 0..n {
            let (ar, ai, br, bi) = (a_vals[i].re, a_vals[i].im, b_vals[i].re, b_vals[i].im);
            let exp = match op {
                ComplexBinaryOp::Add => Complex64::new(ar + br, ai + bi),
                ComplexBinaryOp::Sub => Complex64::new(ar - br, ai - bi),
                ComplexBinaryOp::Mul => Complex64::new(ar * br - ai * bi, ar * bi + ai * br),
            };
            assert_close(
                &[out.data()[i].re, out.data()[i].im],
                &[exp.re, exp.im],
                2e-6,
            );
        }
        let mut grad = Complex64Tensor::from_vec([n], vec![Complex64::new(0.25, -0.5); n])?;
        for operand in [0usize, 1] {
            ComplexBinaryBackward::new(op, operand, &layout, &layout, &layout, &layout)?.run(
                &a.view(&layout)?,
                &b.view(&layout)?,
                &dy.view(&layout)?,
                &mut grad.view_mut(&layout)?,
                GradientMode::Overwrite,
            )?;
            for i in 0..n {
                let (ar, ai, br, bi, yr, yi) = (
                    a_vals[i].re,
                    a_vals[i].im,
                    b_vals[i].re,
                    b_vals[i].im,
                    dy_vals[i].re,
                    dy_vals[i].im,
                );
                let exp = match (op, operand) {
                    (ComplexBinaryOp::Add, _) | (ComplexBinaryOp::Sub, 0) => Complex64::new(yr, yi),
                    (ComplexBinaryOp::Sub, _) => Complex64::new(-yr, -yi),
                    (ComplexBinaryOp::Mul, 0) => {
                        Complex64::new(yr * br + yi * bi, yi * br - yr * bi)
                    }
                    (ComplexBinaryOp::Mul, _) => {
                        Complex64::new(yr * ar + yi * ai, yi * ar - yr * ai)
                    }
                };
                assert_close(
                    &[grad.data()[i].re, grad.data()[i].im],
                    &[exp.re, exp.im],
                    2e-6,
                );
            }
        }
    }

    let mut mag = Tensor::zeros([n])?;
    ComplexAbsPlan::new(&layout, &layout, 0.0)?
        .run(&a.view(&layout)?, &mut mag.view_mut(&layout)?)?;
    let mut grad_abs = Complex64Tensor::zeros([n])?;
    ComplexAbsBackward::new(&layout, &layout, &layout, 0.0)?.run(
        &a.view(&layout)?,
        &dy_r.view(&layout)?,
        &mut grad_abs.view_mut(&layout)?,
        GradientMode::Overwrite,
    )?;
    for i in 0..n {
        let exp_y = a_vals[i].abs_eps(0.0);
        assert_close(&[mag.data()[i]], &[exp_y], 1e-6);
        let exp_g = if exp_y == 0.0 {
            Complex64::default()
        } else {
            Complex64::new(
                (a_vals[i].re / exp_y) * dy_r_vals[i],
                (a_vals[i].im / exp_y) * dy_r_vals[i],
            )
        };
        assert_close(
            &[grad_abs.data()[i].re, grad_abs.data()[i].im],
            &[exp_g.re, exp_g.im],
            2e-6,
        );
    }

    // Spectral broadcast shape [4, 5, 19] * [1, 5, 1] exercises inner-row AVX2 broadcast fwd & bwd.
    let (sb, sf, st) = (4usize, 5usize, 19usize);
    let sn = sb * sf * st;
    let lx = Layout::contiguous([sb, sf, st])?;
    let lf = Layout::contiguous([1, sf, 1])?;
    let sx_v: Vec<_> = (0..sn)
        .map(|i| {
            Complex64::new(
                ((i % 23) as f32 - 11.0) * 0.1,
                ((i % 17) as f32 - 8.0) * 0.1,
            )
        })
        .collect();
    let sf_v: Vec<_> = (0..sf)
        .map(|i| Complex64::new(0.5 + i as f32 * 0.1, -0.3 + i as f32 * 0.07))
        .collect();
    let sdy_v: Vec<_> = (0..sn)
        .map(|i| {
            Complex64::new(
                ((i % 19) as f32 - 9.0) * 0.08,
                ((i % 13) as f32 - 6.0) * 0.08,
            )
        })
        .collect();
    let sx = Complex64Tensor::from_vec([sb, sf, st], sx_v.clone())?;
    let sfilt = Complex64Tensor::from_vec([1, sf, 1], sf_v.clone())?;
    let sdy = Complex64Tensor::from_vec([sb, sf, st], sdy_v.clone())?;
    let mut sout = Complex64Tensor::zeros([sb, sf, st])?;
    let mut sdx = Complex64Tensor::zeros([sb, sf, st])?;
    let mut sdf = Complex64Tensor::zeros([1, sf, 1])?;
    ComplexBinaryPlan::new(ComplexBinaryOp::Mul, &lx, &lf, &lx)?.run(
        &sx.view(&lx)?,
        &sfilt.view(&lf)?,
        &mut sout.view_mut(&lx)?,
    )?;
    ComplexBinaryBackward::new(ComplexBinaryOp::Mul, 0, &lx, &lf, &lx, &lx)?.run_operand(
        None,
        Some(&sfilt.view(&lf)?),
        &sdy.view(&lx)?,
        &mut sdx.view_mut(&lx)?,
        GradientMode::Overwrite,
    )?;
    ComplexBinaryBackward::new(ComplexBinaryOp::Mul, 1, &lx, &lf, &lx, &lf)?.run_operand(
        Some(&sx.view(&lx)?),
        None,
        &sdy.view(&lx)?,
        &mut sdf.view_mut(&lf)?,
        GradientMode::Overwrite,
    )?;
    let mut exp_df = vec![Complex64::default(); sf];
    for b_i in 0..sb {
        for f_i in 0..sf {
            let fv = sf_v[f_i];
            for t_i in 0..st {
                let idx = (b_i * sf + f_i) * st + t_i;
                let xv = sx_v[idx];
                let yv = sdy_v[idx];
                let exp_o =
                    Complex64::new(xv.re * fv.re - xv.im * fv.im, xv.re * fv.im + xv.im * fv.re);
                assert_close(
                    &[sout.data()[idx].re, sout.data()[idx].im],
                    &[exp_o.re, exp_o.im],
                    2e-6,
                );
                let exp_dx =
                    Complex64::new(yv.re * fv.re + yv.im * fv.im, yv.im * fv.re - yv.re * fv.im);
                assert_close(
                    &[sdx.data()[idx].re, sdx.data()[idx].im],
                    &[exp_dx.re, exp_dx.im],
                    2e-6,
                );
                exp_df[f_i].re += yv.re * xv.re + yv.im * xv.im;
                exp_df[f_i].im += yv.im * xv.re - yv.re * xv.im;
            }
        }
    }
    for (f_i, &exp) in exp_df.iter().enumerate() {
        assert_close(
            &[sdf.data()[f_i].re, sdf.data()[f_i].im],
            &[exp.re, exp.im],
            2e-5,
        );
    }
    Ok(())
}
