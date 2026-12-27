//! Independent real-coordinate oracle for a branched complex training step.
use fast_audio::{
    Complex64, Complex64Tensor, ComplexBinaryOp, ReduceOp, Result, TypedTensor,
    autograd::{Builder, Program, Value},
};

pub const RATE: f32 = 0.03125;
const EPS: f32 = 0.125;
type Coordinates = [f64; 14];
const INPUT: Coordinates = [
    0.25, -1., 0.5, 0.75, -0.375, 1.25, -1.5, 0.25, // x
    -0.25, 1.25, 0.75, -0.5, 1.5, 0.375, // y
];

pub fn graph() -> Result<(Program, [Value; 2], Value)> {
    let mut builder = Builder::new()?;
    let x = builder.complex_leaf([4], true)?;
    let y = builder.complex_leaf([3, 1], true)?;
    let selected = builder.slice(x, 0, 3, 2, -2)?;
    let expanded = builder.broadcast_to(selected, [3, 2])?;
    let a = builder.complex_conj(expanded)?;
    let b = builder.complex_conj(y)?;
    let product = builder.complex_binary(ComplexBinaryOp::Mul, a, y)?;
    let residual = builder.complex_binary(ComplexBinaryOp::Sub, product, b)?;
    let magnitude = builder.complex_abs(residual, EPS)?;
    let loss = builder.reduce(ReduceOp::Sum, magnitude, &[0, 1], false)?;
    Ok((builder.finish(&[loss])?, [x, y], loss))
}

pub fn inputs() -> Result<[TypedTensor; 2]> {
    let values = |v: &[f64]| {
        v.chunks_exact(2)
            .map(|p| Complex64::new(p[0] as f32, p[1] as f32))
            .collect()
    };
    Ok([
        Complex64Tensor::from_vec([4], values(&INPUT[..8]))?.into(),
        Complex64Tensor::from_vec([3, 1], values(&INPUT[8..]))?.into(),
    ])
}

fn loss(p: &Coordinates) -> f64 {
    let mut sum = 0.;
    for row in [8, 10, 12] {
        let (c, d) = (p[row], p[row + 1]);
        for col in [6, 2] {
            let (a, b) = (p[col], p[col + 1]);
            let re = a * c + b * d - c;
            let im = a * d - b * c + d;
            sum += (re * re + im * im + f64::from(EPS).powi(2)).sqrt();
        }
    }
    sum
}

fn gradient(p: &Coordinates) -> Coordinates {
    std::array::from_fn(|i| {
        let mut plus = *p;
        let mut minus = *p;
        let h = 1e-5;
        plus[i] += h;
        minus[i] -= h;
        (loss(&plus) - loss(&minus)) / (2. * h)
    })
}

fn coordinates(x: &TypedTensor, y: &TypedTensor) -> Vec<f32> {
    [x, y]
        .into_iter()
        .flat_map(|t| t.as_complex64().unwrap().data())
        .flat_map(|z| [z.re, z.im])
        .collect()
}

pub fn check_backward(device: &str, output: f32, dx: &TypedTensor, dy: &TypedTensor) {
    let actual = coordinates(dx, dy);
    crate::support::close(&[output], &[loss(&INPUT)], 2e-6, 1e-6);
    crate::support::close(&actual, &gradient(&INPUT), 2e-6, 1e-6);
    #[cfg(not(miri))]
    if let Some(path) = std::env::var_os("FA_COMPLEX_EXPORT") {
        let data = serde_json::json!({
            "device": device, "input": INPUT, "eps": EPS, "loss": output, "gradient": actual,
        });
        std::fs::write(path, data.to_string()).unwrap();
    }
    #[cfg(miri)]
    let _ = device;
}

pub fn check_gradients(dx: &TypedTensor, dy: &TypedTensor, factor: f64) {
    let expected = gradient(&INPUT).map(|g| factor * g);
    crate::support::close(&coordinates(dx, dy), &expected, factor * 2e-6, 1e-6);
}

pub fn check_steps(x: &TypedTensor, y: &TypedTensor, steps: usize) {
    let mut p = INPUT;
    for _ in 0..steps {
        let grad = gradient(&p);
        for (w, g) in p.iter_mut().zip(grad) {
            *w -= f64::from(RATE) * g;
        }
    }
    crate::support::close(&coordinates(x, y), &p, 2e-6, 1e-6);
}
