#![cfg(feature = "cuda")]

use fast_audio::{
    BoolTensor, Complex64, Complex64Tensor, ComplexBinaryOp, DType, GradientMode, Layout, Tensor,
    TypedTensor, U32Tensor,
    cuda::{
        ComplexAbsBackward, ComplexAbsPlan, ComplexBinaryBackward, ComplexBinaryPlan,
        ComplexConjPlan, Cuda,
    },
};

fn assert_close_complex(actual: &[Complex64], expected: &[Complex64], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual.re - expected.re).abs() <= tolerance
                && (actual.im - expected.im).abs() <= tolerance,
            "index {index}: {actual:?} != {expected:?}"
        );
    }
}

fn logical_complex(tensor: &Complex64Tensor, layout: &Layout) -> Vec<Complex64> {
    tensor.view(layout).unwrap().iter().copied().collect()
}

fn logical_f32(tensor: &Tensor, layout: &Layout) -> Vec<f32> {
    tensor.view(layout).unwrap().iter().copied().collect()
}

#[test]
fn cuda_auxiliary_storage_roundtrips_without_implicit_casts() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    let u32_host = U32Tensor::from_vec([2, 2], vec![0, 1, u32::MAX - 1, u32::MAX])?;
    let bool_host = BoolTensor::from_vec([2, 2], vec![true, false, false, true])?;
    let complex_host = Complex64Tensor::from_vec(
        [2],
        vec![Complex64::new(-1.25, 2.5), Complex64::new(3.0, -4.0)],
    )?;

    let u32_device = cuda.upload_u32(&u32_host)?;
    let bool_device = cuda.upload_bool(&bool_host)?;
    let complex_device = cuda.upload_complex64(&complex_host)?;
    assert_eq!(u32_device.dtype(), DType::U32);
    assert_eq!(bool_device.dtype(), DType::Bool);
    assert_eq!(complex_device.dtype(), DType::Complex64);
    assert_eq!(cuda.download_u32(&u32_device)?.data(), u32_host.data());
    assert_eq!(cuda.download_bool(&bool_device)?.data(), bool_host.data());
    assert_eq!(
        cuda.download_complex64(&complex_device)?.data(),
        complex_host.data()
    );

    assert_eq!(
        cuda.upload_typed(&TypedTensor::from(u32_host))?.dtype(),
        DType::U32
    );
    assert_eq!(
        cuda.upload_typed(&TypedTensor::from(bool_host))?.dtype(),
        DType::Bool
    );
    assert_eq!(
        cuda.upload_typed(&TypedTensor::from(complex_host))?.dtype(),
        DType::Complex64
    );
    let pairs = complex_device.into_real()?;
    assert_eq!(pairs.shape().dims(), &[2, 2]);
    assert_eq!(cuda.download(&pairs)?.data(), &[-1.25, 2.5, 3., -4.]);
    let complex = pairs.into_complex64()?;
    assert_eq!(complex.shape().dims(), &[2]);
    assert_eq!(
        cuda.download_complex64(&complex)?.data()[1],
        Complex64::new(3., -4.)
    );
    assert!(cuda.zeros([2, 3])?.into_complex64().is_err());
    assert!(TypedTensor::zeros(DType::U32, [2, 2])?.to_f32().is_err());
    Ok(())
}

#[test]
fn cuda_complex_strided_forward_backward_and_magnitude_match_reference() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    let foreign = Cuda::new(0)?;
    let reverse = Layout::from_strides([2, 1], [-1, 1], 1)?;
    let right_layout = Layout::contiguous([1, 3])?;
    let output_layout = Layout::contiguous([2, 3])?;

    let left_host = Complex64Tensor::from_vec(
        [2, 1],
        vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
    )?;
    let right_host = Complex64Tensor::from_vec(
        [1, 3],
        vec![
            Complex64::new(2.0, -1.0),
            Complex64::new(-1.0, 0.5),
            Complex64::new(0.25, 3.0),
        ],
    )?;
    let left = cuda.upload_complex64(&left_host)?;
    let right = cuda.upload_complex64(&right_host)?;
    let mut conjugated = cuda.zeros_complex64([2, 1])?;
    ComplexConjPlan::new(&cuda, &reverse, &reverse)?.run(&left, &mut conjugated)?;
    assert_close_complex(
        &logical_complex(&cuda.download_complex64(&conjugated)?, &reverse),
        &[Complex64::new(3.0, -4.0), Complex64::new(1.0, -2.0)],
        0.0,
    );

    let mut output = cuda.zeros_complex64([2, 3])?;
    let invalid_source_layout = Layout::from_strides([2, 1], [1, 1], 2)?;
    let invalid_conj =
        ComplexConjPlan::new(&cuda, &invalid_source_layout, &Layout::contiguous([2, 1])?)?;
    let mut invalid_destination = cuda.zeros_complex64([2, 1])?;
    assert!(invalid_conj.run(&left, &mut invalid_destination).is_err());
    let binary = ComplexBinaryPlan::new(
        &cuda,
        ComplexBinaryOp::Mul,
        &reverse,
        &right_layout,
        &output_layout,
    )?;
    binary.run(&left, &right, &mut output)?;
    assert_close_complex(
        cuda.download_complex64(&output)?.data(),
        &[
            Complex64::new(10.0, 5.0),
            Complex64::new(-5.0, -2.5),
            Complex64::new(-11.25, 10.0),
            Complex64::new(4.0, 3.0),
            Complex64::new(-2.0, -1.5),
            Complex64::new(-5.75, 3.5),
        ],
        2e-6,
    );

    let upstream_host = Complex64Tensor::from_vec([2, 3], vec![Complex64::new(1.0, 0.0); 6])?;
    let upstream = cuda.upload_complex64(&upstream_host)?;
    let mut dleft = cuda.zeros_complex64([2, 1])?;
    ComplexBinaryBackward::new(
        &cuda,
        ComplexBinaryOp::Mul,
        0,
        &reverse,
        &right_layout,
        &output_layout,
        &reverse,
    )?
    .run(
        &left,
        &right,
        &upstream,
        &mut dleft,
        GradientMode::Overwrite,
    )?;
    assert_close_complex(
        &logical_complex(&cuda.download_complex64(&dleft)?, &reverse),
        &[Complex64::new(1.25, -2.5); 2],
        2e-6,
    );

    let mut dright = cuda.zeros_complex64([1, 3])?;
    ComplexBinaryBackward::new(
        &cuda,
        ComplexBinaryOp::Mul,
        1,
        &reverse,
        &right_layout,
        &output_layout,
        &right_layout,
    )?
    .run(
        &left,
        &right,
        &upstream,
        &mut dright,
        GradientMode::Overwrite,
    )?;
    assert_close_complex(
        cuda.download_complex64(&dright)?.data(),
        &[Complex64::new(4.0, -6.0); 3],
        2e-6,
    );

    let abs_host = Complex64Tensor::from_vec(
        [2, 1],
        vec![Complex64::new(3.0, 4.0), Complex64::new(0.0, 0.0)],
    )?;
    let abs_source = cuda.upload_complex64(&abs_host)?;
    let abs_upstream = cuda.upload(&Tensor::from_vec([2, 1], vec![2.0, 7.0])?)?;
    let mut abs_gradient = cuda.zeros_complex64([2, 1])?;
    let mut abs_output = cuda.zeros([2, 1])?;
    ComplexAbsPlan::new(&cuda, &reverse, &reverse, 1e-3)?.run(&abs_source, &mut abs_output)?;
    let abs_values = logical_f32(&cuda.download(&abs_output)?, &reverse);
    assert!((abs_values[0] - 0.001).abs() <= 2e-6);
    assert!((abs_values[1] - 5.0000005).abs() <= 2e-6);
    ComplexAbsBackward::new(&cuda, &reverse, &reverse, &reverse, 0.0)?.run(
        &abs_source,
        &abs_upstream,
        &mut abs_gradient,
        GradientMode::Overwrite,
    )?;
    assert_close_complex(
        &logical_complex(&cuda.download_complex64(&abs_gradient)?, &reverse),
        &[Complex64::new(0.0, 0.0), Complex64::new(1.2, 1.6)],
        2e-6,
    );

    let foreign_left = foreign.upload_complex64(&left_host)?;
    assert!(binary.run(&foreign_left, &right, &mut output).is_err());
    Ok(())
}

#[path = "support/complex.rs"]
mod reference;
#[allow(dead_code)]
mod support;
use fast_audio::{
    IndexTensor, Shared,
    autograd::{Binding, Builder, Seed},
    cuda::TypedTape,
};

#[test]
fn cuda_complex_training_and_graph_replay_match_physical_fp64_gradients() -> fast_audio::Result<()>
{
    let cuda = Cuda::new(0)?;
    let (program, [x, y], loss) = reference::graph()?;
    let [a, b] = reference::inputs()?;
    let a = Shared::new(cuda.upload_typed(&a)?)?;
    let b = Shared::new(cuda.upload_typed(&b)?)?;
    let mut tape = TypedTape::new(
        &cuda,
        &program,
        &[Binding::new(x, a.clone()), Binding::new(y, b.clone())],
    )?;
    tape.forward()?;
    tape.backward_scalar(GradientMode::Overwrite)?;
    reference::check_backward(
        "cuda",
        cuda.download_typed(tape.output(loss)?.storage())?
            .as_f32()?
            .data()[0],
        &cuda.download_typed(tape.gradient(x)?.unwrap())?,
        &cuda.download_typed(tape.gradient(y)?.unwrap())?,
    );
    support::no_allocations(|| {
        tape.backward_scalar(GradientMode::Accumulate).unwrap();
    });
    reference::check_gradients(
        &cuda.download_typed(tape.gradient(x)?.unwrap())?,
        &cuda.download_typed(tape.gradient(y)?.unwrap())?,
        2.,
    );
    tape.sgd(&[x, y], reference::RATE / 2.)?;
    tape.zero_grad()?;
    reference::check_gradients(
        &cuda.download_typed(tape.gradient(x)?.unwrap())?,
        &cuda.download_typed(tape.gradient(y)?.unwrap())?,
        0.,
    );
    for step in 2..=5 {
        tape.step_scalar_captured(&[x, y], reference::RATE)?;
        tape.synchronize()?;
        reference::check_steps(
            &cuda.download_typed(&*a.read()?)?,
            &cuda.download_typed(&*b.read()?)?,
            step,
        );
    }
    assert!(tape.has_captured_graph());
    Ok(())
}

#[test]
fn cuda_complex_scalar_seed_and_selective_saves() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    let mut builder = Builder::new()?;
    let x = builder.complex_leaf([], true)?;
    let y = builder.complex_leaf([], false)?;
    let product = builder.complex_binary(ComplexBinaryOp::Mul, x, y)?;
    let program = builder.finish(&[product])?;
    let scalar = |a, b| {
        cuda.upload_typed(&Complex64Tensor::from_vec([], vec![Complex64::new(a, b)])?.into())
    };
    let a = Shared::new(scalar(1., 2.)?)?;
    let b = Shared::new(scalar(-2., 3.)?)?;
    let mut tape = TypedTape::new(
        &cuda,
        &program,
        &[Binding::new(x, a.clone()), Binding::new(y, b.clone())],
    )?;
    tape.forward()?;
    assert!(tape.backward_scalar(GradientMode::Overwrite).is_err());
    let layout = Layout::contiguous([])?;
    let seed = scalar(2., 1.)?;
    let seeds = [Seed::new(product, &seed, &layout)];
    drop(a.write()?);
    tape.backward(&seeds, GradientMode::Overwrite)?;
    assert_eq!(
        cuda.download_typed(tape.gradient(x)?.unwrap())?
            .as_complex64()?
            .data(),
        &[Complex64::new(-1., -8.)]
    );
    drop(b.write()?);
    assert!(matches!(
        tape.backward(&seeds, GradientMode::Overwrite),
        Err(fast_audio::Error::StorageModified { .. })
    ));
    Ok(())
}

#[test]
fn cuda_empty_broadcast_gradient_preserves_gaps_and_accumulation() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    let empty = Layout::contiguous([0, 3])?;
    let row = Layout::contiguous([1, 3])?;
    let gapped = Layout::from_strides([1, 3], [6, -2], 5)?;
    let plan = ComplexBinaryBackward::new(
        &cuda,
        ComplexBinaryOp::Mul,
        1,
        &empty,
        &row,
        &empty,
        &gapped,
    )?;
    let upstream = cuda.zeros_complex64([0, 3])?;
    let value = Complex64::new(3., -2.);
    let mut dst = cuda.upload_complex64(&Complex64Tensor::from_vec([6], vec![value; 6])?)?;
    plan.run_operand(
        Some(&upstream),
        None,
        &upstream,
        &mut dst,
        GradientMode::Accumulate,
    )?;
    assert_eq!(cuda.download_complex64(&dst)?.data(), &[value; 6]);
    plan.run_operand(
        Some(&upstream),
        None,
        &upstream,
        &mut dst,
        GradientMode::Overwrite,
    )?;
    assert_eq!(
        cuda.download_complex64(&dst)?.data(),
        &[value, Complex64::default()].repeat(3)
    );
    Ok(())
}

#[test]
fn cuda_typed_tape_binds_auxiliary_leaves_without_gradients() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    let mut builder = Builder::new()?;
    let index = builder.index_input([2])?;
    let mask = builder.mask_input([2])?;
    let codes = builder.u32_input([2])?;
    let program = builder.finish(&[index, mask, codes])?;
    let inputs = [
        (
            index,
            TypedTensor::from(IndexTensor::from_vec([2], vec![1, 0])?),
        ),
        (
            mask,
            TypedTensor::from(BoolTensor::from_vec([2], vec![true, false])?),
        ),
        (
            codes,
            TypedTensor::from(U32Tensor::from_vec([2], vec![0, u32::MAX])?),
        ),
    ];
    let mut bindings = Vec::new();
    for (leaf, input) in &inputs {
        bindings.push(Binding::new(*leaf, Shared::new(cuda.upload_typed(input)?)?));
    }
    let mut tape = TypedTape::new(&cuda, &program, &bindings)?;
    tape.forward()?;
    for (leaf, input) in &inputs {
        assert!(tape.gradient(*leaf)?.is_none());
        let output = cuda.download_typed(tape.output(*leaf)?.storage())?;
        assert_eq!(output.dtype(), input.dtype());
        assert!(output.to_f32().is_err());
    }
    Ok(())
}

#[test]
fn cuda_complex_dense_vec4_and_block_broadcast_match_cpu() -> fast_audio::Result<()> {
    let cuda = Cuda::new(0)?;
    // Length 37 tests float4 vectorized dense paths + odd/mod-4 tails + zero/extreme abs.
    let n = 37usize;
    let layout = Layout::contiguous([n])?;
    let a_vals: Vec<_> = (0..n)
        .map(|i| match i {
            13 => Complex64::new(0.0, 0.0),
            14 => Complex64::new(3e25, 4e25),
            15 => Complex64::new(3e-30, 4e-30),
            _ => Complex64::new((i as f32 - 18.0) * 0.17, (11.0 - i as f32) * 0.13),
        })
        .collect();
    let b_vals: Vec<_> = (0..n)
        .map(|i| Complex64::new((i as f32 - 7.0) * 0.11, (i as f32 - 20.0) * 0.19))
        .collect();
    let dy_vals: Vec<_> = (0..n)
        .map(|i| Complex64::new((i as f32) * 0.05 - 0.8, 0.9 - (i as f32) * 0.04))
        .collect();
    let dy_r_vals: Vec<_> = (0..n).map(|i| (i as f32 - 15.0) * 0.09).collect();

    let d_a = cuda.upload_complex64(&Complex64Tensor::from_vec([n], a_vals.clone())?)?;
    let d_b = cuda.upload_complex64(&Complex64Tensor::from_vec([n], b_vals.clone())?)?;
    let d_dy = cuda.upload_complex64(&Complex64Tensor::from_vec([n], dy_vals.clone())?)?;
    let d_dy_r = cuda.upload(&Tensor::from_vec([n], dy_r_vals.clone())?)?;
    let mut d_out = cuda.zeros_complex64([n])?;
    let mut d_mag = cuda.zeros([n])?;

    let conj = ComplexConjPlan::new(&cuda, &layout, &layout)?;
    assert_eq!(conj.workspace_bytes(), 0);
    conj.run(&d_a, &mut d_out)?;
    assert_close_complex(
        cuda.download_complex64(&d_out)?.data(),
        &a_vals.iter().map(|z| z.conj()).collect::<Vec<_>>(),
        0.0,
    );

    let mul = ComplexBinaryPlan::new(&cuda, ComplexBinaryOp::Mul, &layout, &layout, &layout)?;
    assert_eq!(mul.workspace_bytes(), 0);
    mul.run(&d_a, &d_b, &mut d_out)?;
    let mut cpu_mul = Complex64Tensor::zeros([n])?;
    fast_audio::cpu::ComplexBinaryPlan::new(ComplexBinaryOp::Mul, &layout, &layout, &layout)?.run(
        &Complex64Tensor::from_vec([n], a_vals.clone())?.view(&layout)?,
        &Complex64Tensor::from_vec([n], b_vals.clone())?.view(&layout)?,
        &mut cpu_mul.view_mut(&layout)?,
    )?;
    let gpu_mul = cuda.download_complex64(&d_out)?;
    for i in 0..n {
        if i == 14 {
            assert!((gpu_mul.data()[i].re - cpu_mul.data()[i].re).abs() <= 1e20);
        } else {
            assert_close_complex(&gpu_mul.data()[i..i + 1], &cpu_mul.data()[i..i + 1], 2e-6);
        }
    }

    let mul_bwd = ComplexBinaryBackward::new(
        &cuda,
        ComplexBinaryOp::Mul,
        0,
        &layout,
        &layout,
        &layout,
        &layout,
    )?;
    assert_eq!(mul_bwd.workspace_bytes(), 0);
    mul_bwd.run_operand(None, Some(&d_b), &d_dy, &mut d_out, GradientMode::Overwrite)?;
    let mut cpu_mul_bwd = Complex64Tensor::zeros([n])?;
    fast_audio::cpu::ComplexBinaryBackward::new(
        ComplexBinaryOp::Mul,
        0,
        &layout,
        &layout,
        &layout,
        &layout,
    )?
    .run_operand(
        None,
        Some(&Complex64Tensor::from_vec([n], b_vals)?.view(&layout)?),
        &Complex64Tensor::from_vec([n], dy_vals)?.view(&layout)?,
        &mut cpu_mul_bwd.view_mut(&layout)?,
        GradientMode::Overwrite,
    )?;
    assert_close_complex(
        cuda.download_complex64(&d_out)?.data(),
        cpu_mul_bwd.data(),
        2e-6,
    );

    let abs_p = ComplexAbsPlan::new(&cuda, &layout, &layout, 0.0)?;
    assert_eq!(abs_p.workspace_bytes(), 0);
    abs_p.run(&d_a, &mut d_mag)?;
    let abs_b = ComplexAbsBackward::new(&cuda, &layout, &layout, &layout, 0.0)?;
    assert_eq!(abs_b.workspace_bytes(), 0);
    abs_b.run(&d_a, &d_dy_r, &mut d_out, GradientMode::Overwrite)?;
    let gpu_mag = cuda.download(&d_mag)?;
    let gpu_abs_g = cuda.download_complex64(&d_out)?;
    for (i, (&av, &dy_v)) in a_vals.iter().zip(&dy_r_vals).enumerate() {
        let exp_y = av.abs_eps(0.0);
        assert!((gpu_mag.data()[i] - exp_y).abs() <= exp_y.abs() * 2e-6 + 1e-7);
        let exp_g = if exp_y == 0.0 {
            Complex64::default()
        } else {
            Complex64::new((av.re / exp_y) * dy_v, (av.im / exp_y) * dy_v)
        };
        assert_close_complex(&gpu_abs_g.data()[i..i + 1], &[exp_g], 2e-6);
    }

    // Block-reduced broadcast backward: [8, 5, 19] -> [1, 5, 1] has red_len = 152 >= 64.
    let (sb, sf, st) = (8usize, 5usize, 19usize);
    let sn = sb * sf * st;
    let lx = Layout::contiguous([sb, sf, st])?;
    let lf = Layout::contiguous([1, sf, 1])?;
    let sx_t = Complex64Tensor::from_vec(
        [sb, sf, st],
        (0..sn)
            .map(|i| {
                Complex64::new(
                    ((i % 23) as f32 - 11.0) * 0.1,
                    ((i % 17) as f32 - 8.0) * 0.1,
                )
            })
            .collect(),
    )?;
    let sdy_t = Complex64Tensor::from_vec(
        [sb, sf, st],
        (0..sn)
            .map(|i| {
                Complex64::new(
                    ((i % 19) as f32 - 9.0) * 0.08,
                    ((i % 13) as f32 - 6.0) * 0.08,
                )
            })
            .collect(),
    )?;
    let mut cpu_df = Complex64Tensor::zeros([1, sf, 1])?;
    fast_audio::cpu::ComplexBinaryBackward::new(ComplexBinaryOp::Mul, 1, &lx, &lf, &lx, &lf)?
        .run_operand(
            Some(&sx_t.view(&lx)?),
            None,
            &sdy_t.view(&lx)?,
            &mut cpu_df.view_mut(&lf)?,
            GradientMode::Overwrite,
        )?;
    let d_sx = cuda.upload_complex64(&sx_t)?;
    let d_sdy = cuda.upload_complex64(&sdy_t)?;
    let mut d_df = cuda.zeros_complex64([1, sf, 1])?;
    ComplexBinaryBackward::new(&cuda, ComplexBinaryOp::Mul, 1, &lx, &lf, &lx, &lf)?.run_operand(
        Some(&d_sx),
        None,
        &d_sdy,
        &mut d_df,
        GradientMode::Overwrite,
    )?;
    assert_close_complex(cuda.download_complex64(&d_df)?.data(), cpu_df.data(), 2e-5);
    Ok(())
}
