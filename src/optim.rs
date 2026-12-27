#[cfg(feature = "cuda")]
use crate::{Bf16Tensor, F16Tensor};
use crate::{
    DType, Result, Shape, Shared, Tensor, TypedTensor,
    autograd::{Program, Value},
    bf16_to_f32,
    error::invalid,
    f16_to_f32, f32_to_bf16, f32_to_f16,
};
use std::{collections::BTreeMap, fs, path::Path};

#[cfg(feature = "cuda")]
use crate::cuda::{Cuda, DeviceTensor, DeviceTypedTensor};
#[cfg(feature = "cuda")]
use std::{ffi::c_void, ptr::NonNull};

/// Hyperparameters for dynamic loss scaling in FP16 mixed-precision training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScalerConfig {
    pub init_scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: i32,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
        }
    }
}

impl GradScalerConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.init_scale.is_finite() || self.init_scale <= 0.0 {
            return Err(invalid("GradScaler init_scale must be finite and positive"));
        }
        if !self.growth_factor.is_finite() || self.growth_factor <= 1.0 {
            return Err(invalid("GradScaler growth_factor must be finite and > 1.0"));
        }
        if !self.backoff_factor.is_finite()
            || self.backoff_factor <= 0.0
            || self.backoff_factor >= 1.0
        {
            return Err(invalid(
                "GradScaler backoff_factor must lie strictly in (0, 1)",
            ));
        }
        if self.growth_interval <= 0 {
            return Err(invalid("GradScaler growth_interval must be >= 1"));
        }
        Ok(())
    }
}

/// Snapshot of host or device dynamic loss scaler state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScalerState {
    pub scale: f32,
    pub growth_tracker: i32,
    pub found_inf: bool,
    pub overflow_count: u64,
}

/// Host dynamic loss scaler matching `cuda::GradScaler` semantics.
#[derive(Clone, Debug)]
pub struct CpuGradScaler {
    config: GradScalerConfig,
    scale: f32,
    growth_tracker: i32,
    found_inf: bool,
    overflow_count: u64,
}

impl CpuGradScaler {
    pub fn new(config: GradScalerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            scale: config.init_scale,
            growth_tracker: 0,
            found_inf: false,
            overflow_count: 0,
        })
    }

    pub fn config(&self) -> GradScalerConfig {
        self.config
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn state(&self) -> GradScalerState {
        GradScalerState {
            scale: self.scale,
            growth_tracker: self.growth_tracker,
            found_inf: self.found_inf,
            overflow_count: self.overflow_count,
        }
    }

    pub fn set_state(
        &mut self,
        scale: f32,
        growth_tracker: i32,
        overflow_count: u64,
    ) -> Result<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("GradScaler scale must be finite and positive"));
        }
        if growth_tracker < 0 {
            return Err(invalid("GradScaler growth_tracker must be >= 0"));
        }
        self.scale = scale;
        self.growth_tracker = growth_tracker;
        self.overflow_count = overflow_count;
        self.found_inf = false;
        Ok(())
    }

    pub(crate) fn begin_step(&mut self) -> f32 {
        self.found_inf = false;
        self.scale
    }

    pub(crate) fn finish_step(&mut self, overflowed: bool) {
        self.found_inf = overflowed;
        if overflowed {
            self.scale = (self.scale * self.config.backoff_factor).max(1e-12);
            self.growth_tracker = 0;
            self.overflow_count = self.overflow_count.saturating_add(1);
        } else {
            self.growth_tracker += 1;
            if self.growth_tracker >= self.config.growth_interval {
                self.scale = (self.scale * self.config.growth_factor).min(f32::MAX);
                self.growth_tracker = 0;
            }
        }
    }
}

/// Hyperparameters for strict-FP32 decoupled `AdamW` with optional global L2 gradient clipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: Option<f32>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: None,
        }
    }
}

impl AdamWConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(invalid("AdamW lr must be finite and nonnegative"));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(invalid("AdamW beta1 must lie in [0, 1)"));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(invalid("AdamW beta2 must lie in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(invalid("AdamW eps must be finite and positive"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(invalid("AdamW weight_decay must be finite and nonnegative"));
        }
        if let Some(norm) = self.max_grad_norm {
            if !norm.is_finite() || norm <= 0.0 {
                return Err(invalid("AdamW max_grad_norm must be finite and positive"));
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn non_lr_fingerprint(&self) -> (u32, u32, u32, u32, Option<u32>) {
        (
            self.beta1.to_bits(),
            self.beta2.to_bits(),
            self.eps.to_bits(),
            self.weight_decay.to_bits(),
            self.max_grad_norm.map(f32::to_bits),
        )
    }
}

fn validate_program_leaves(program: &Program, leaves: &[Value]) -> Result<Vec<(Shape, DType)>> {
    if leaves.is_empty() {
        return Err(invalid("AdamW requires at least one parameter leaf"));
    }
    let mut specs = Vec::with_capacity(leaves.len());
    for (idx, &leaf) in leaves.iter().enumerate() {
        if leaves[..idx].contains(&leaf) {
            return Err(invalid("AdamW received duplicate parameter leaf"));
        }
        if !program.leaves().contains(&leaf) {
            return Err(invalid(
                "AdamW leaf is not a declared leaf of this training program",
            ));
        }
        if !program.requires_grad(leaf)? {
            return Err(invalid("AdamW parameter leaf must have requires_grad=true"));
        }
        let dt = program.dtype(leaf)?;
        if !matches!(dt, DType::F32 | DType::Bf16 | DType::F16) {
            return Err(invalid(
                "AdamW only supports floating-point parameter leaves (F32, Bf16, F16)",
            ));
        }
        specs.push((program.shape(leaf)?.clone(), dt));
    }
    Ok(specs)
}

#[cfg(feature = "cuda")]
#[inline]
fn dtype_abi_tag(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(invalid(
            "AdamW supports floating-point dtypes (F32, Bf16, F16)",
        )),
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_f64_avx2(data: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = data.len();
    let ptr = data.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut i = 0usize;
    // SAFETY: all loads stay strictly within `data[..n]`.
    unsafe {
        while i + 16 <= n {
            let v0 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
            let v1 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4)));
            let v2 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 8)));
            let v3 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 12)));
            acc0 = _mm256_fmadd_pd(v0, v0, acc0);
            acc1 = _mm256_fmadd_pd(v1, v1, acc1);
            acc2 = _mm256_fmadd_pd(v2, v2, acc2);
            acc3 = _mm256_fmadd_pd(v3, v3, acc3);
            i += 16;
        }
        while i + 4 <= n {
            let v0 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
            acc0 = _mm256_fmadd_pd(v0, v0, acc0);
            i += 4;
        }
        let sum = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum);
        let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while i < n {
            let v = *ptr.add(i) as f64;
            total += v * v;
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn adamw_update_f32_avx2(
    p_data: &mut [f32],
    g_data: &[f32],
    m_data: &mut [f32],
    v_data: &mut [f32],
    scale: f32,
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    decay_factor: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    step_size: f32,
) {
    use std::arch::x86_64::*;
    let n = p_data.len();
    let pp = p_data.as_mut_ptr();
    let gp = g_data.as_ptr();
    let mp = m_data.as_mut_ptr();
    let vp = v_data.as_mut_ptr();

    let v_scale = _mm256_set1_ps(scale);
    let v_b1 = _mm256_set1_ps(b1);
    let v_1mb1 = _mm256_set1_ps(one_minus_b1);
    let v_b2 = _mm256_set1_ps(b2);
    let v_1mb2 = _mm256_set1_ps(one_minus_b2);
    let v_decay = _mm256_set1_ps(decay_factor);
    let v_inv_bc2 = _mm256_set1_ps(inv_sqrt_bc2);
    let v_eps = _mm256_set1_ps(eps);
    let v_step = _mm256_set1_ps(step_size);

    let mut i = 0usize;
    // SAFETY: caller ensures all four slices have identical length `n`.
    unsafe {
        while i + 8 <= n {
            let g = _mm256_mul_ps(_mm256_loadu_ps(gp.add(i)), v_scale);
            let p = _mm256_loadu_ps(pp.add(i));
            let m = _mm256_loadu_ps(mp.add(i));
            let v = _mm256_loadu_ps(vp.add(i));

            let p_decayed = _mm256_mul_ps(p, v_decay);
            let mi = _mm256_fmadd_ps(v_1mb1, g, _mm256_mul_ps(v_b1, m));
            let g2 = _mm256_mul_ps(g, g);
            let vi = _mm256_fmadd_ps(v_1mb2, g2, _mm256_mul_ps(v_b2, v));
            let denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vi), v_inv_bc2, v_eps);
            let p_new = _mm256_fnmadd_ps(v_step, _mm256_div_ps(mi, denom), p_decayed);

            _mm256_storeu_ps(mp.add(i), mi);
            _mm256_storeu_ps(vp.add(i), vi);
            _mm256_storeu_ps(pp.add(i), p_new);
            i += 8;
        }
        while i < n {
            let gi = *gp.add(i) * scale;
            let p_decayed = *pp.add(i) * decay_factor;
            let mi = b1 * *mp.add(i) + one_minus_b1 * gi;
            let vi = b2 * *vp.add(i) + one_minus_b2 * (gi * gi);
            let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
            *mp.add(i) = mi;
            *vp.add(i) = vi;
            *pp.add(i) = p_decayed - step_size * (mi / denom);
            i += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn adamw_update_f32_slice(
    p_data: &mut [f32],
    g_data: &[f32],
    m_data: &mut [f32],
    v_data: &mut [f32],
    scale: f32,
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    decay_factor: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    step_size: f32,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if p_data.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: `avx2_available()` verified AVX2+FMA; caller validated equal shapes.
        unsafe {
            adamw_update_f32_avx2(
                p_data,
                g_data,
                m_data,
                v_data,
                scale,
                b1,
                one_minus_b1,
                b2,
                one_minus_b2,
                decay_factor,
                inv_sqrt_bc2,
                eps,
                step_size,
            );
        }
        return;
    }
    for i in 0..p_data.len() {
        let g = g_data[i] * scale;
        let p_decayed = p_data[i] * decay_factor;
        let mi = b1 * m_data[i] + one_minus_b1 * g;
        let vi = b2 * v_data[i] + one_minus_b2 * (g * g);
        let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
        m_data[i] = mi;
        v_data[i] = vi;
        p_data[i] = p_decayed - step_size * (mi / denom);
    }
}

#[inline]
fn sum_sq_f64(data: &[f32]) -> f64 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if data.len() >= 8 && crate::simd_math::avx2_available() {
        // SAFETY: `avx2_available()` verified AVX2+FMA support.
        return unsafe { sum_sq_f64_avx2(data) };
    }
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let a0 = c[0] as f64;
        let a1 = c[1] as f64;
        let a2 = c[2] as f64;
        let a3 = c[3] as f64;
        let a4 = c[4] as f64;
        let a5 = c[5] as f64;
        let a6 = c[6] as f64;
        let a7 = c[7] as f64;
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
        s4 += a4 * a4;
        s5 += a5 * a5;
        s6 += a6 * a6;
        s7 += a7 * a7;
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &x in rem {
        let v = x as f64;
        total += v * v;
    }
    total
}

#[inline]
fn sum_sq_u16_f64(bits: &[u16], to_f32: fn(u16) -> f32) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;
    let chunks = bits.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let a0 = to_f32(c[0]) as f64;
        let a1 = to_f32(c[1]) as f64;
        let a2 = to_f32(c[2]) as f64;
        let a3 = to_f32(c[3]) as f64;
        let a4 = to_f32(c[4]) as f64;
        let a5 = to_f32(c[5]) as f64;
        let a6 = to_f32(c[6]) as f64;
        let a7 = to_f32(c[7]) as f64;
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
        s4 += a4 * a4;
        s5 += a5 * a5;
        s6 += a6 * a6;
        s7 += a7 * a7;
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for &b in rem {
        let v = to_f32(b) as f64;
        total += v * v;
    }
    total
}

fn sum_sq_typed_f64(t: &TypedTensor) -> f64 {
    match t {
        TypedTensor::F32(x) => sum_sq_f64(x.data()),
        TypedTensor::Bf16(x) => sum_sq_u16_f64(x.bits(), bf16_to_f32),
        TypedTensor::F16(x) => sum_sq_u16_f64(x.bits(), f16_to_f32),
        _ => 0.0,
    }
}

/// Native CPU decoupled `AdamW` optimizer with FP32 moments, lazy FP32 master weights for
/// `Bf16`/`F16` parameters, and optional deterministic global L2 gradient clipping.
pub struct CpuAdamW {
    config: AdamWConfig,
    step: u64,
    leaves: Vec<Value>,
    shapes: Vec<Shape>,
    dtypes: Vec<DType>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    masters: Vec<Option<Tensor>>,
    master_initialized: Vec<bool>,
}

impl CpuAdamW {
    pub fn for_program(program: &Program, leaves: &[Value], config: AdamWConfig) -> Result<Self> {
        config.validate()?;
        let specs = validate_program_leaves(program, leaves)?;
        let mut shapes = Vec::with_capacity(specs.len());
        let mut dtypes = Vec::with_capacity(specs.len());
        let mut m = Vec::with_capacity(specs.len());
        let mut v = Vec::with_capacity(specs.len());
        let mut masters = Vec::with_capacity(specs.len());
        let mut master_initialized = Vec::with_capacity(specs.len());
        for (shape, dtype) in specs {
            m.push(Tensor::zeros(shape.dims())?);
            v.push(Tensor::zeros(shape.dims())?);
            if dtype == DType::F32 {
                masters.push(None);
                master_initialized.push(true);
            } else {
                masters.push(Some(Tensor::zeros(shape.dims())?));
                master_initialized.push(false);
            }
            shapes.push(shape);
            dtypes.push(dtype);
        }
        Ok(Self {
            config,
            step: 0,
            leaves: leaves.to_vec(),
            shapes,
            dtypes,
            m,
            v,
            masters,
            master_initialized,
        })
    }

    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    pub fn set_lr(&mut self, lr: f32) -> Result<()> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(invalid("AdamW lr must be finite and nonnegative"));
        }
        self.config.lr = lr;
        Ok(())
    }

    pub fn set_config(&mut self, config: AdamWConfig) -> Result<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn leaves(&self) -> &[Value] {
        &self.leaves
    }

    pub fn state_bytes(&self) -> usize {
        let moments: usize = self
            .shapes
            .iter()
            .map(|s| s.len() * size_of::<f32>() * 2)
            .sum();
        let masters: usize = self
            .masters
            .iter()
            .flatten()
            .map(|m| m.shape().len() * size_of::<f32>())
            .sum();
        moments + masters
    }

    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    pub fn master_weight(&self, leaf: Value) -> Result<Option<&Tensor>> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CPU AdamW optimizer"))?;
        if self.master_initialized[idx] {
            Ok(self.masters[idx].as_ref())
        } else {
            Ok(None)
        }
    }

    pub fn set_master_weight(&mut self, leaf: Value, src: &Tensor) -> Result<()> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CPU AdamW optimizer"))?;
        let master = self.masters[idx]
            .as_mut()
            .ok_or_else(|| invalid("F32 parameter leaf does not use a separate master weight"))?;
        if src.shape() != &self.shapes[idx] {
            return Err(invalid("master weight shape differs from optimizer"));
        }
        master.data_mut().copy_from_slice(src.data());
        self.master_initialized[idx] = true;
        Ok(())
    }

    pub fn moments(&self, leaf: Value) -> Result<(&Tensor, &Tensor)> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CPU AdamW optimizer"))?;
        Ok((&self.m[idx], &self.v[idx]))
    }

    pub(crate) fn load_state_parts(
        &mut self,
        step: u64,
        config: AdamWConfig,
        moments: &[(&Value, &Tensor, &Tensor)],
    ) -> Result<()> {
        config.validate()?;
        if moments.len() != self.leaves.len() {
            return Err(invalid("checkpoint moment count differs from optimizer"));
        }
        for &(leaf, m_src, v_src) in moments {
            let idx = self
                .leaves
                .iter()
                .position(|l| l == leaf)
                .ok_or_else(|| invalid("checkpoint references leaf absent from optimizer"))?;
            if m_src.shape() != &self.shapes[idx] || v_src.shape() != &self.shapes[idx] {
                return Err(invalid("checkpoint moment shape differs from optimizer"));
            }
        }
        for &(leaf, m_src, v_src) in moments {
            let idx = self.leaves.iter().position(|l| l == leaf).unwrap();
            self.m[idx].data_mut().copy_from_slice(m_src.data());
            self.v[idx].data_mut().copy_from_slice(v_src.data());
        }
        self.step = step;
        self.config = config;
        Ok(())
    }

    /// Apply one AdamW update directly to `(params, grads)` slices aligned with `self.leaves()`.
    pub fn apply_slices(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) -> Result<()> {
        if !self.dtypes.iter().all(|&d| d == DType::F32) {
            return Err(invalid(
                "CpuAdamW::apply_slices requires all F32 leaves; use apply_typed_slices for mixed precision",
            ));
        }
        if params.len() != self.leaves.len() || grads.len() != self.leaves.len() {
            return Err(invalid("AdamW parameter/gradient count mismatch"));
        }
        for (idx, ((p, g), expected)) in params.iter().zip(grads).zip(&self.shapes).enumerate() {
            if p.shape() != expected || g.shape() != expected {
                return Err(invalid(format!(
                    "AdamW tensor shape mismatch at parameter {idx}"
                )));
            }
        }
        let scale = if let Some(max_norm) = self.config.max_grad_norm {
            let mut total_sq = 0.0f64;
            for g in grads {
                total_sq += sum_sq_f64(g.data());
            }
            let norm = total_sq.sqrt();
            let clip = (max_norm as f64) / (norm + 1e-6);
            if clip < 1.0 { clip as f32 } else { 1.0f32 }
        } else {
            1.0f32
        };

        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("AdamW step counter overflow"))?;
        let t = next_step as f64;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let eps = self.config.eps;
        let lr = self.config.lr;
        let wd = self.config.weight_decay;
        let bc1 = 1.0 - (b1 as f64).powf(t);
        let bc2 = 1.0 - (b2 as f64).powf(t);
        let step_size = (lr as f64 / bc1) as f32;
        let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
        let decay_factor = (1.0 - (lr as f64) * (wd as f64)) as f32;
        let one_minus_b1 = 1.0f32 - b1;
        let one_minus_b2 = 1.0f32 - b2;

        for idx in 0..self.leaves.len() {
            adamw_update_f32_slice(
                params[idx].data_mut(),
                grads[idx].data(),
                self.m[idx].data_mut(),
                self.v[idx].data_mut(),
                scale,
                b1,
                one_minus_b1,
                b2,
                one_minus_b2,
                decay_factor,
                inv_sqrt_bc2,
                eps,
                step_size,
            );
        }
        self.step = next_step;
        Ok(())
    }

    /// Apply one mixed-precision `AdamW` update to `(params, grads)` slices aligned with
    /// `self.leaves()`. Low-precision (`Bf16`/`F16`) leaves maintain FP32 master weights & moments
    /// internally and update the mirror weights cleanly with round-to-nearest-even.
    pub fn apply_typed_slices(
        &mut self,
        params: &mut [&mut TypedTensor],
        grads: &[&TypedTensor],
    ) -> Result<()> {
        self.apply_typed_slices_inner(params, grads, None)
    }

    /// Apply one scaled mixed-precision `AdamW` update using `CpuGradScaler`.
    /// If any unscaled gradient is non-finite, parameters/moments/step remain untouched and
    /// `scaler` backs off.
    pub fn apply_typed_slices_scaled(
        &mut self,
        params: &mut [&mut TypedTensor],
        grads: &[&TypedTensor],
        scaler: &mut CpuGradScaler,
    ) -> Result<()> {
        self.apply_typed_slices_inner(params, grads, Some(scaler))
    }

    fn apply_typed_slices_inner(
        &mut self,
        params: &mut [&mut TypedTensor],
        grads: &[&TypedTensor],
        mut scaler: Option<&mut CpuGradScaler>,
    ) -> Result<()> {
        if params.len() != self.leaves.len() || grads.len() != self.leaves.len() {
            return Err(invalid("AdamW parameter/gradient count mismatch"));
        }
        for (idx, ((p, g), (expected_shape, expected_dtype))) in params
            .iter()
            .zip(grads)
            .zip(self.shapes.iter().zip(&self.dtypes))
            .enumerate()
        {
            if p.shape() != expected_shape || g.shape() != expected_shape {
                return Err(invalid(format!(
                    "AdamW tensor shape mismatch at parameter {idx}"
                )));
            }
            if p.dtype() != *expected_dtype || g.dtype() != *expected_dtype {
                return Err(invalid(format!(
                    "AdamW tensor dtype mismatch at parameter {idx}"
                )));
            }
        }
        for (idx, p) in params.iter().enumerate() {
            if !self.master_initialized[idx] {
                if let Some(master) = self.masters[idx].as_mut() {
                    match p {
                        TypedTensor::F32(t) => master.data_mut().copy_from_slice(t.data()),
                        TypedTensor::Bf16(t) => {
                            for (dst, &bits) in master.data_mut().iter_mut().zip(t.bits()) {
                                *dst = bf16_to_f32(bits);
                            }
                        }
                        TypedTensor::F16(t) => {
                            for (dst, &bits) in master.data_mut().iter_mut().zip(t.bits()) {
                                *dst = f16_to_f32(bits);
                            }
                        }
                        _ => return Err(invalid("AdamW requires floating-point tensors")),
                    }
                    self.master_initialized[idx] = true;
                }
            }
        }

        let inv_scale = scaler.as_ref().map_or(1.0f32, |s| 1.0f32 / s.scale());
        if let Some(sc) = scaler.as_deref_mut() {
            let overflow = grads.iter().any(|g| match g {
                TypedTensor::F32(t) => t.data().iter().any(|&v| !(v * inv_scale).is_finite()),
                TypedTensor::Bf16(t) => t
                    .bits()
                    .iter()
                    .any(|&b| !(bf16_to_f32(b) * inv_scale).is_finite()),
                TypedTensor::F16(t) => t
                    .bits()
                    .iter()
                    .any(|&b| !(f16_to_f32(b) * inv_scale).is_finite()),
                _ => true,
            });
            if overflow {
                sc.finish_step(true);
                return Ok(());
            }
        }

        let scale = if let Some(max_norm) = self.config.max_grad_norm {
            let mut total_sq = 0.0f64;
            for g in grads {
                total_sq += sum_sq_typed_f64(g) * (inv_scale as f64) * (inv_scale as f64);
            }
            let norm = total_sq.sqrt();
            let clip = (max_norm as f64) / (norm + 1e-6);
            inv_scale * (if clip < 1.0 { clip as f32 } else { 1.0f32 })
        } else {
            inv_scale
        };

        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("AdamW step counter overflow"))?;
        let t = next_step as f64;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let eps = self.config.eps;
        let lr = self.config.lr;
        let wd = self.config.weight_decay;
        let bc1 = 1.0 - (b1 as f64).powf(t);
        let bc2 = 1.0 - (b2 as f64).powf(t);
        let step_size = (lr as f64 / bc1) as f32;
        let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
        let decay_factor = (1.0 - (lr as f64) * (wd as f64)) as f32;
        let one_minus_b1 = 1.0f32 - b1;
        let one_minus_b2 = 1.0f32 - b2;

        for idx in 0..self.leaves.len() {
            let m_data = self.m[idx].data_mut();
            let v_data = self.v[idx].data_mut();
            match (&mut *params[idx], grads[idx]) {
                (TypedTensor::F32(p), TypedTensor::F32(g)) => {
                    adamw_update_f32_slice(
                        p.data_mut(),
                        g.data(),
                        m_data,
                        v_data,
                        scale,
                        b1,
                        one_minus_b1,
                        b2,
                        one_minus_b2,
                        decay_factor,
                        inv_sqrt_bc2,
                        eps,
                        step_size,
                    );
                }
                (TypedTensor::Bf16(p), TypedTensor::Bf16(g)) => {
                    let master = self.masters[idx]
                        .as_mut()
                        .expect("Bf16 leaf has preallocated master tensor")
                        .data_mut();
                    let p_bits = p.bits_mut();
                    let g_bits = g.bits();
                    for i in 0..master.len() {
                        let gi = bf16_to_f32(g_bits[i]) * scale;
                        let p_decayed = master[i] * decay_factor;
                        let mi = b1 * m_data[i] + one_minus_b1 * gi;
                        let vi = b2 * v_data[i] + one_minus_b2 * (gi * gi);
                        let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
                        let p_new = p_decayed - step_size * (mi / denom);
                        m_data[i] = mi;
                        v_data[i] = vi;
                        master[i] = p_new;
                        p_bits[i] = f32_to_bf16(p_new);
                    }
                }
                (TypedTensor::F16(p), TypedTensor::F16(g)) => {
                    let master = self.masters[idx]
                        .as_mut()
                        .expect("F16 leaf has preallocated master tensor")
                        .data_mut();
                    let p_bits = p.bits_mut();
                    let g_bits = g.bits();
                    for i in 0..master.len() {
                        let gi = f16_to_f32(g_bits[i]) * scale;
                        let p_decayed = master[i] * decay_factor;
                        let mi = b1 * m_data[i] + one_minus_b1 * gi;
                        let vi = b2 * v_data[i] + one_minus_b2 * (gi * gi);
                        let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
                        let p_new = p_decayed - step_size * (mi / denom);
                        m_data[i] = mi;
                        v_data[i] = vi;
                        master[i] = p_new;
                        p_bits[i] = f32_to_f16(p_new);
                    }
                }
                _ => {
                    return Err(invalid(format!(
                        "AdamW parameter/gradient dtype mismatch at parameter {idx}"
                    )));
                }
            }
        }
        self.step = next_step;
        if let Some(sc) = scaler {
            sc.finish_step(false);
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn fa_cuda_adamw_state_create(
        ctx: *mut c_void,
        total_partials: u64,
        initial_lr: f32,
        out_ctrl: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_adamw_state_destroy(ctx: *mut c_void, ctrl: *mut c_void);
    fn fa_cuda_adamw_set_lr(ctx: *mut c_void, ctrl: *mut c_void, lr: f32) -> i32;
    fn fa_cuda_adamw_set_step(ctx: *mut c_void, ctrl: *mut c_void, step: u64) -> i32;
    fn fa_cuda_adamw_bump_step(ctx: *mut c_void, ctrl: *mut c_void) -> i32;
    fn fa_cuda_adamw_grad_norm_partial(
        ctx: *mut c_void,
        n: u64,
        grad: *const f32,
        ctrl: *mut c_void,
        partials_offset: u64,
        grid: u32,
    ) -> i32;
    fn fa_cuda_adamw_grad_norm_finalize(
        ctx: *mut c_void,
        ctrl: *mut c_void,
        total_partials: u64,
        max_grad_norm: f32,
    ) -> i32;
    fn fa_cuda_adamw_param(
        ctx: *mut c_void,
        n: u64,
        param: *mut f32,
        grad: *const f32,
        m: *mut f32,
        v: *mut f32,
        ctrl: *mut c_void,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        use_grad_scale: i32,
    ) -> i32;
    fn fa_cuda_adamw_init_master(
        ctx: *mut c_void,
        mirror_dtype: i32,
        n: u64,
        mirror_param: *const c_void,
        master_f32: *mut f32,
    ) -> i32;
    fn fa_cuda_adamw_sync_mirror(
        ctx: *mut c_void,
        mirror_dtype: i32,
        n: u64,
        master_f32: *const f32,
        mirror_param: *mut c_void,
    ) -> i32;
    #[allow(dead_code)]
    fn fa_cuda_adamw_grad_norm_partial_typed(
        ctx: *mut c_void,
        grad_dtype: i32,
        n: u64,
        grad: *const c_void,
        ctrl: *mut c_void,
        partials_offset: u64,
        grid: u32,
    ) -> i32;
    #[allow(dead_code)]
    fn fa_cuda_adamw_master_param(
        ctx: *mut c_void,
        mirror_dtype: i32,
        grad_dtype: i32,
        n: u64,
        master_f32: *mut f32,
        mirror_param: *mut c_void,
        grad: *const c_void,
        m_f32: *mut f32,
        v_f32: *mut f32,
        ctrl: *mut c_void,
        found_inf_opt: *mut u32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        use_grad_scale: i32,
    ) -> i32;
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FaAdamwParamDesc {
    master_f32: *mut f32,
    mirror_param: *mut c_void,
    grad: *const c_void,
    m_f32: *mut f32,
    v_f32: *mut f32,
    n: u64,
    norm_block_offset: u32,
    norm_blocks: u32,
    upd_block_offset: u32,
    upd_blocks: u32,
    mirror_dtype: i32,
    grad_dtype: i32,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<FaAdamwParamDesc>() == 72);

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn fa_cuda_adamw_descs_create(
        ctx: *mut c_void,
        capacity: u32,
        out_descs: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_adamw_descs_destroy(ctx: *mut c_void, descs: *mut c_void);
    fn fa_cuda_adamw_descs_upload(
        ctx: *mut c_void,
        count: u32,
        host_descs: *const FaAdamwParamDesc,
        dev_descs: *mut c_void,
    ) -> i32;
    fn fa_cuda_adamw_grad_norm_multi_typed(
        ctx: *mut c_void,
        num_params: u32,
        dev_descs: *const c_void,
        total_blocks: u32,
        ctrl: *mut c_void,
        found_inf_opt: *mut u32,
        inv_scale_opt: *const f32,
        compute_norm: i32,
    ) -> i32;
    fn fa_cuda_adamw_finalize_and_prepare(
        ctx: *mut c_void,
        ctrl: *mut c_void,
        total_partials: u64,
        max_grad_norm: f32,
        use_grad_norm: i32,
        found_inf_opt: *const u32,
        inv_scale_opt: *const f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
    ) -> i32;
    fn fa_cuda_adamw_master_multi_param(
        ctx: *mut c_void,
        num_params: u32,
        dev_descs: *const c_void,
        total_blocks: u32,
        ctrl: *mut c_void,
        found_inf_opt: *mut u32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        use_grad_scale: i32,
    ) -> i32;
    fn fa_cuda_adamw_read_step(ctx: *mut c_void, ctrl: *mut c_void, out_step: *mut u64) -> i32;
}

#[cfg(feature = "cuda")]
struct CudaAdamWDescs {
    cuda: Cuda,
    ptr: NonNull<c_void>,
    capacity: u32,
}

#[cfg(feature = "cuda")]
impl Drop for CudaAdamWDescs {
    fn drop(&mut self) {
        // SAFETY: sole descriptor buffer owner retains live CUDA session; native syncs before free.
        unsafe { fa_cuda_adamw_descs_destroy(self.cuda.session.ptr(), self.ptr.as_ptr()) }
    }
}

#[cfg(feature = "cuda")]
struct CudaAdamWCtrl {
    cuda: Cuda,
    ptr: NonNull<c_void>,
    total_partials: u64,
}

#[cfg(feature = "cuda")]
impl Drop for CudaAdamWCtrl {
    fn drop(&mut self) {
        // SAFETY: sole device control-block owner retains live CUDA session; native syncs before free.
        unsafe { fa_cuda_adamw_state_destroy(self.cuda.session.ptr(), self.ptr.as_ptr()) }
    }
}

/// Native CUDA decoupled `AdamW` optimizer with FP32 moments, lazy FP32 master weights for
/// `Bf16`/`F16` parameters, zero-sync deterministic global L2 gradient clipping, and
/// single-CUDA-Graph dynamic-LR training steps.
#[cfg(feature = "cuda")]
pub struct CudaAdamW {
    cuda: Cuda,
    config: AdamWConfig,
    host_step: u64,
    leaves: Vec<Value>,
    shapes: Vec<Shape>,
    dtypes: Vec<DType>,
    m: Vec<DeviceTensor>,
    v: Vec<DeviceTensor>,
    masters: Vec<Option<DeviceTensor>>,
    master_initialized: Vec<bool>,
    norm_grids: Vec<u32>,
    partials_offsets: Vec<u64>,
    ctrl: CudaAdamWCtrl,
    descs: CudaAdamWDescs,
    cached_descs: Vec<FaAdamwParamDesc>,
}

#[cfg(feature = "cuda")]
impl CudaAdamW {
    pub fn for_program(
        cuda: &Cuda,
        program: &Program,
        leaves: &[Value],
        config: AdamWConfig,
    ) -> Result<Self> {
        config.validate()?;
        let specs = validate_program_leaves(program, leaves)?;
        let mut shapes = Vec::with_capacity(specs.len());
        let mut dtypes = Vec::with_capacity(specs.len());
        let mut m = Vec::with_capacity(specs.len());
        let mut v = Vec::with_capacity(specs.len());
        let mut masters = Vec::with_capacity(specs.len());
        let mut master_initialized = Vec::with_capacity(specs.len());
        let mut norm_grids = Vec::with_capacity(specs.len());
        let mut partials_offsets = Vec::with_capacity(specs.len());
        let mut total_partials = 0u64;
        for (shape, dtype) in specs {
            m.push(cuda.zeros(shape.dims())?);
            v.push(cuda.zeros(shape.dims())?);
            if dtype == DType::F32 {
                masters.push(None);
                master_initialized.push(true);
            } else {
                masters.push(Some(cuda.zeros(shape.dims())?));
                master_initialized.push(false);
            }
            let n = shape.len() as u64;
            let grid = if n == 0 {
                1u32
            } else {
                n.div_ceil(256).min(256) as u32
            };
            partials_offsets.push(total_partials);
            norm_grids.push(grid);
            total_partials += grid as u64;
            shapes.push(shape);
            dtypes.push(dtype);
        }
        let mut raw_ctrl = std::ptr::null_mut();
        // SAFETY: live CUDA session and validated initial_lr.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_state_create(cuda.session.ptr(), total_partials, config.lr, &mut raw_ctrl)
        })?;
        let ptr = crate::cuda::nonnull(raw_ctrl)?;
        let cap = (shapes.len() as u32).max(1);
        let mut raw_descs = std::ptr::null_mut();
        // SAFETY: live CUDA session and valid descriptor capacity.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_descs_create(cuda.session.ptr(), cap, &mut raw_descs)
        })?;
        let descs_ptr = crate::cuda::nonnull(raw_descs)?;
        Ok(Self {
            cuda: cuda.clone(),
            config,
            host_step: 0,
            leaves: leaves.to_vec(),
            shapes,
            dtypes,
            m,
            v,
            masters,
            master_initialized,
            norm_grids,
            partials_offsets,
            ctrl: CudaAdamWCtrl {
                cuda: cuda.clone(),
                ptr,
                total_partials,
            },
            descs: CudaAdamWDescs {
                cuda: cuda.clone(),
                ptr: descs_ptr,
                capacity: cap,
            },
            cached_descs: Vec::new(),
        })
    }

    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    /// Update the learning rate on device asynchronously (4-byte scalar write). Captured CUDA
    /// Graphs continue replaying with zero re-capture under dynamic LR schedules.
    pub fn set_lr(&mut self, lr: f32) -> Result<()> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(invalid("AdamW lr must be finite and nonnegative"));
        }
        self.config.lr = lr;
        // SAFETY: live session and owned device control block; scalar passed by value.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_set_lr(self.cuda.session.ptr(), self.ctrl.ptr.as_ptr(), lr)
        })
    }

    pub fn set_config(&mut self, config: AdamWConfig) -> Result<()> {
        config.validate()?;
        let lr_changed = config.lr.to_bits() != self.config.lr.to_bits();
        self.config = config;
        if lr_changed {
            // SAFETY: live session and owned device control block.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_set_lr(self.cuda.session.ptr(), self.ctrl.ptr.as_ptr(), config.lr)
            })?;
        }
        Ok(())
    }

    pub fn step_count(&self) -> u64 {
        self.host_step
    }

    pub(crate) fn read_device_step(&self) -> Result<u64> {
        let mut step = 0u64;
        // SAFETY: live session and owned device control block; native syncs stream before writing step.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_read_step(self.cuda.session.ptr(), self.ctrl.ptr.as_ptr(), &mut step)
        })?;
        Ok(step)
    }

    /// Synchronize with the CUDA stream and update/return the exact committed step counter
    /// (accurate even when `GradScaler` skips overflow steps inside CUDA Graphs without host sync).
    pub fn sync_step_count(&mut self) -> Result<u64> {
        let step = self.read_device_step()?;
        self.host_step = step;
        Ok(step)
    }

    pub fn leaves(&self) -> &[Value] {
        &self.leaves
    }

    pub fn state_bytes(&self) -> usize {
        let moments: usize = self
            .shapes
            .iter()
            .map(|s| s.len() * size_of::<f32>() * 2)
            .sum();
        let masters: usize = self
            .masters
            .iter()
            .flatten()
            .map(|m| m.shape().len() * size_of::<f32>())
            .sum();
        let ctrl_bytes = 32
            + (self.ctrl.total_partials.max(1) as usize) * size_of::<f64>()
            + (self.descs.capacity as usize) * size_of::<FaAdamwParamDesc>();
        moments + masters + ctrl_bytes
    }

    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    pub fn download_master(&self, leaf: Value) -> Result<Option<Tensor>> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CUDA AdamW optimizer"))?;
        if !self.master_initialized[idx] {
            return Ok(None);
        }
        match &self.masters[idx] {
            Some(master) => Ok(Some(self.cuda.download(master)?)),
            None => Ok(None),
        }
    }

    pub fn set_master_weight(&mut self, leaf: Value, src: &Tensor) -> Result<()> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CUDA AdamW optimizer"))?;
        let master = self.masters[idx]
            .as_mut()
            .ok_or_else(|| invalid("F32 parameter leaf does not use a separate master weight"))?;
        if src.shape() != &self.shapes[idx] {
            return Err(invalid("master weight shape differs from CUDA optimizer"));
        }
        self.cuda.copy_from_host(src, master)?;
        self.master_initialized[idx] = true;
        Ok(())
    }

    pub(crate) fn masters_initialized(&self) -> bool {
        self.master_initialized.iter().all(|&b| b)
    }

    pub(crate) fn ensure_descs_prepared_typed(
        &mut self,
        params: &[&DeviceTypedTensor],
        grads: &[&DeviceTypedTensor],
    ) -> Result<()> {
        if params.len() != self.leaves.len() || grads.len() != self.leaves.len() {
            return Err(invalid("CUDA AdamW parameter/gradient count mismatch"));
        }
        let mut host_descs = Vec::with_capacity(self.leaves.len());
        let mut total_norm_blocks = 0u32;
        let mut total_upd_blocks = 0u32;
        for idx in 0..self.leaves.len() {
            let n = self.shapes[idx].len() as u64;
            if n == 0 {
                continue;
            }
            let tag = dtype_abi_tag(self.dtypes[idx])?;
            let norm_b = self.norm_grids[idx].min(n.div_ceil(2048).max(1) as u32);
            let upd_b = n.div_ceil(1024).clamp(1, 4096) as u32;
            let master_ptr = self.masters[idx]
                .as_mut()
                .map_or(std::ptr::null_mut(), DeviceTensor::write);
            host_descs.push(FaAdamwParamDesc {
                master_f32: master_ptr,
                mirror_param: params[idx].raw_read().cast_mut(),
                grad: grads[idx].raw_read(),
                m_f32: self.m[idx].write(),
                v_f32: self.v[idx].write(),
                n,
                norm_block_offset: total_norm_blocks,
                norm_blocks: norm_b,
                upd_block_offset: total_upd_blocks,
                upd_blocks: upd_b,
                mirror_dtype: tag,
                grad_dtype: tag,
            });
            total_norm_blocks = total_norm_blocks.saturating_add(norm_b);
            total_upd_blocks = total_upd_blocks.saturating_add(upd_b);
        }
        let active_params = host_descs.len() as u32;
        if host_descs != self.cached_descs {
            // SAFETY: live session, validated host descriptor slice and device buffer of sufficient capacity.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_descs_upload(
                    self.cuda.session.ptr(),
                    active_params,
                    host_descs.as_ptr(),
                    self.descs.ptr.as_ptr(),
                )
            })?;
            self.cached_descs = host_descs;
        }
        Ok(())
    }

    pub(crate) fn master_ptrs(&self) -> Vec<Option<*const f32>> {
        self.masters
            .iter()
            .map(|m| m.as_ref().map(|t| t.read()))
            .collect()
    }

    pub(crate) fn matches_master_ptrs(&self, expected: &[Option<*const f32>]) -> bool {
        self.masters.len() == expected.len()
            && self
                .masters
                .iter()
                .zip(expected)
                .all(|(m, &em)| m.as_ref().map(|t| t.read()) == em)
    }

    /// Initialize uninitialized FP32 master weights from device mirror tensors. Must be called
    /// outside CUDA Graph capture so initial copy kernels do not pollute captured replays.
    pub(crate) fn ensure_masters_initialized_typed(
        &mut self,
        params: &[&DeviceTypedTensor],
    ) -> Result<()> {
        if params.len() != self.leaves.len() {
            return Err(invalid("CUDA AdamW parameter count mismatch"));
        }
        for (idx, (p, (expected_shape, expected_dtype))) in params
            .iter()
            .zip(self.shapes.iter().zip(&self.dtypes))
            .enumerate()
        {
            self.cuda.owns_typed(p)?;
            if p.shape() != expected_shape {
                return Err(invalid(format!(
                    "CUDA AdamW tensor shape mismatch at parameter {idx}"
                )));
            }
            if p.dtype() != *expected_dtype {
                return Err(invalid(format!(
                    "CUDA AdamW tensor dtype mismatch at parameter {idx}"
                )));
            }
        }
        let ctx = self.cuda.session.ptr();
        for idx in 0..self.leaves.len() {
            if !self.master_initialized[idx] {
                if let Some(master) = self.masters[idx].as_mut() {
                    let tag = dtype_abi_tag(self.dtypes[idx])?;
                    let n = self.shapes[idx].len() as u64;
                    // SAFETY: live session, validated mirror & master allocations of identical element count.
                    crate::cuda::check(unsafe {
                        fa_cuda_adamw_init_master(
                            ctx,
                            tag,
                            n,
                            params[idx].raw_read(),
                            master.write(),
                        )
                    })?;
                    self.master_initialized[idx] = true;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn sync_mirror_device(
        &self,
        leaf: Value,
        mirror: &mut DeviceTypedTensor,
    ) -> Result<()> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CUDA AdamW optimizer"))?;
        self.cuda.owns_typed(mirror)?;
        if mirror.shape() != &self.shapes[idx] || mirror.dtype() != self.dtypes[idx] {
            return Err(invalid("CUDA AdamW mirror shape or dtype mismatch"));
        }
        if !self.master_initialized[idx] {
            return Err(invalid("CUDA AdamW master weight has not been initialized"));
        }
        let master = self.masters[idx]
            .as_ref()
            .ok_or_else(|| invalid("F32 leaf has no separate master buffer"))?;
        let tag = dtype_abi_tag(self.dtypes[idx])?;
        let n = self.shapes[idx].len() as u64;
        // SAFETY: live session, initialized FP32 master buffer, and exclusive owned mirror buffer.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_sync_mirror(
                self.cuda.session.ptr(),
                tag,
                n,
                master.read(),
                mirror.raw_write(),
            )
        })
    }

    pub fn download_moments(&self, leaf: Value) -> Result<(Tensor, Tensor)> {
        let idx = self
            .leaves
            .iter()
            .position(|&l| l == leaf)
            .ok_or_else(|| invalid("leaf is not managed by this CUDA AdamW optimizer"))?;
        Ok((
            self.cuda.download(&self.m[idx])?,
            self.cuda.download(&self.v[idx])?,
        ))
    }

    pub(crate) fn ctrl_ptr(&self) -> *mut c_void {
        self.ctrl.ptr.as_ptr()
    }

    pub(crate) fn moment_ptrs(&self) -> Vec<(*const f32, *const f32)> {
        self.m
            .iter()
            .zip(&self.v)
            .map(|(m, v)| (m.read(), v.read()))
            .collect()
    }

    pub(crate) fn matches_moment_ptrs(&self, expected: &[(*const f32, *const f32)]) -> bool {
        self.m.len() == expected.len()
            && self
                .m
                .iter()
                .zip(&self.v)
                .zip(expected)
                .all(|((m, v), &(em, ev))| m.read() == em && v.read() == ev)
    }

    pub(crate) fn same_session(&self, other: &Cuda) -> bool {
        std::rc::Rc::ptr_eq(&self.cuda.session, &other.session)
    }

    pub(crate) fn bump_host_step(&mut self) -> Result<()> {
        self.host_step = self
            .host_step
            .checked_add(1)
            .ok_or_else(|| invalid("AdamW step counter overflow"))?;
        Ok(())
    }

    pub(crate) fn enqueue_apply_slices(
        &mut self,
        params: &mut [&mut DeviceTensor],
        grads: &[&DeviceTensor],
        bump_host: bool,
    ) -> Result<()> {
        if !self.dtypes.iter().all(|&d| d == DType::F32) {
            return Err(invalid(
                "CudaAdamW::enqueue_apply_slices requires all F32 leaves; use TypedTape for mixed precision",
            ));
        }
        if params.len() != self.leaves.len() || grads.len() != self.leaves.len() {
            return Err(invalid("CUDA AdamW parameter/gradient count mismatch"));
        }
        for (idx, ((p, g), expected)) in params.iter().zip(grads).zip(&self.shapes).enumerate() {
            self.cuda.owns(p)?;
            self.cuda.owns(g)?;
            if p.shape() != expected || g.shape() != expected {
                return Err(invalid(format!(
                    "CUDA AdamW tensor shape mismatch at parameter {idx}"
                )));
            }
        }
        let ctx = self.cuda.session.ptr();
        let ctrl = self.ctrl.ptr.as_ptr();

        // 1. Optional deterministic two-stage FP64 global L2 gradient norm clipping
        let use_grad_scale = if let Some(max_norm) = self.config.max_grad_norm {
            for (idx, g) in grads.iter().enumerate() {
                // SAFETY: validated session, non-null owned gradient & preallocated partials slice.
                crate::cuda::check(unsafe {
                    fa_cuda_adamw_grad_norm_partial(
                        ctx,
                        g.shape().len() as u64,
                        g.read(),
                        ctrl,
                        self.partials_offsets[idx],
                        self.norm_grids[idx],
                    )
                })?;
            }
            // SAFETY: all block partials were enqueued on the same FIFO stream above.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_grad_norm_finalize(ctx, ctrl, self.ctrl.total_partials, max_norm)
            })?;
            1
        } else {
            0
        };

        // 2. Increment on-device step counter before parameter updates read `*d_step`
        // SAFETY: live session and owned device control block.
        crate::cuda::check(unsafe { fa_cuda_adamw_bump_step(ctx, ctrl) })?;

        // 3. Single-pass decoupled AdamW kernel per parameter
        for idx in 0..self.leaves.len() {
            let n = self.shapes[idx].len() as u64;
            // SAFETY: exclusive mutable param/m/v and distinct immutable grad on the same session.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_param(
                    ctx,
                    n,
                    params[idx].write(),
                    grads[idx].read(),
                    self.m[idx].write(),
                    self.v[idx].write(),
                    ctrl,
                    self.config.beta1,
                    self.config.beta2,
                    self.config.eps,
                    self.config.weight_decay,
                    use_grad_scale,
                )
            })?;
        }

        if bump_host {
            self.bump_host_step()?;
        }
        Ok(())
    }

    pub(crate) fn enqueue_apply_typed_slices(
        &mut self,
        params: &mut [&mut DeviceTypedTensor],
        grads: &[&DeviceTypedTensor],
        bump_host: bool,
    ) -> Result<()> {
        self.enqueue_apply_typed_slices_scaled(
            params,
            grads,
            std::ptr::null_mut(),
            std::ptr::null(),
            bump_host,
        )
    }

    pub(crate) fn enqueue_apply_typed_slices_scaled(
        &mut self,
        params: &mut [&mut DeviceTypedTensor],
        grads: &[&DeviceTypedTensor],
        found_inf_opt: *mut u32,
        inv_scale_opt: *const f32,
        bump_host: bool,
    ) -> Result<()> {
        if params.len() != self.leaves.len() || grads.len() != self.leaves.len() {
            return Err(invalid("CUDA AdamW parameter/gradient count mismatch"));
        }
        for (idx, ((p, g), (expected_shape, expected_dtype))) in params
            .iter()
            .zip(grads)
            .zip(self.shapes.iter().zip(&self.dtypes))
            .enumerate()
        {
            self.cuda.owns_typed(p)?;
            self.cuda.owns_typed(g)?;
            if p.shape() != expected_shape || g.shape() != expected_shape {
                return Err(invalid(format!(
                    "CUDA AdamW tensor shape mismatch at parameter {idx}"
                )));
            }
            if p.dtype() != *expected_dtype || g.dtype() != *expected_dtype {
                return Err(invalid(format!(
                    "CUDA AdamW tensor dtype mismatch at parameter {idx}"
                )));
            }
        }
        let ctx = self.cuda.session.ptr();
        let ctrl = self.ctrl.ptr.as_ptr();

        for (idx, p) in params.iter().enumerate() {
            if !self.master_initialized[idx] {
                if let Some(master) = self.masters[idx].as_mut() {
                    let tag = dtype_abi_tag(self.dtypes[idx])?;
                    let n = self.shapes[idx].len() as u64;
                    // SAFETY: live session, validated mirror & master allocations; non-capture path only.
                    crate::cuda::check(unsafe {
                        fa_cuda_adamw_init_master(ctx, tag, n, p.raw_read(), master.write())
                    })?;
                    self.master_initialized[idx] = true;
                }
            }
        }

        // Build multi-tensor descriptor list (uploads once before CUDA Graph capture; 0 H2D copies during replay).
        let mut host_descs = Vec::with_capacity(self.leaves.len());
        let mut total_norm_blocks = 0u32;
        let mut total_upd_blocks = 0u32;
        for idx in 0..self.leaves.len() {
            let n = self.shapes[idx].len() as u64;
            if n == 0 {
                continue;
            }
            let dt = self.dtypes[idx];
            let tag = dtype_abi_tag(dt)?;
            let norm_b = self.norm_grids[idx].min(n.div_ceil(2048).max(1) as u32);
            let upd_b = n.div_ceil(1024).clamp(1, 4096) as u32;
            let master_ptr = self.masters[idx]
                .as_mut()
                .map_or(std::ptr::null_mut(), DeviceTensor::write);
            host_descs.push(FaAdamwParamDesc {
                master_f32: master_ptr,
                mirror_param: params[idx].raw_write(),
                grad: grads[idx].raw_read(),
                m_f32: self.m[idx].write(),
                v_f32: self.v[idx].write(),
                n,
                norm_block_offset: total_norm_blocks,
                norm_blocks: norm_b,
                upd_block_offset: total_upd_blocks,
                upd_blocks: upd_b,
                mirror_dtype: tag,
                grad_dtype: tag,
            });
            total_norm_blocks = total_norm_blocks.saturating_add(norm_b);
            total_upd_blocks = total_upd_blocks.saturating_add(upd_b);
        }
        let active_params = host_descs.len() as u32;
        if host_descs != self.cached_descs {
            // SAFETY: live session, validated host descriptor slice and device buffer of sufficient capacity.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_descs_upload(
                    ctx,
                    active_params,
                    host_descs.as_ptr(),
                    self.descs.ptr.as_ptr(),
                )
            })?;
            self.cached_descs = host_descs;
        }

        // 1. Optional deterministic multi-tensor vectorized grad norm + non-finite overflow detection
        let (use_grad_norm, max_norm_val) = match self.config.max_grad_norm {
            Some(max_norm) => (1, max_norm),
            None => (0, 1.0f32),
        };
        let has_scaler = !found_inf_opt.is_null();
        if (use_grad_norm != 0 || has_scaler) && total_norm_blocks > 0 {
            // SAFETY: validated device descriptor table, control buffer, and persistent scaler pointers.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_grad_norm_multi_typed(
                    ctx,
                    active_params,
                    self.descs.ptr.as_ptr(),
                    total_norm_blocks,
                    ctrl,
                    found_inf_opt,
                    inv_scale_opt,
                    use_grad_norm,
                )
            })?;
        }

        // 2. Finalize unscaled grad norm, combine inv_scale * clip into ctrl->grad_scale, bump step
        // only when finite, and precompute bc1/bc2 scalars ONCE.
        let use_grad_scale = i32::from(use_grad_norm != 0 || has_scaler);
        // SAFETY: live session, owned device control block, and persistent scaler pointers on FIFO stream.
        crate::cuda::check(unsafe {
            fa_cuda_adamw_finalize_and_prepare(
                ctx,
                ctrl,
                total_norm_blocks as u64,
                max_norm_val,
                use_grad_norm,
                found_inf_opt,
                inv_scale_opt,
                self.config.beta1,
                self.config.beta2,
                self.config.weight_decay,
            )
        })?;

        // 3. Single multi-tensor 128-bit vectorized mixed-precision AdamW kernel launch
        if total_upd_blocks > 0 {
            // SAFETY: validated device descriptor table, precomputed control scalars, and persistent found_inf ptr.
            crate::cuda::check(unsafe {
                fa_cuda_adamw_master_multi_param(
                    ctx,
                    active_params,
                    self.descs.ptr.as_ptr(),
                    total_upd_blocks,
                    ctrl,
                    found_inf_opt,
                    self.config.beta1,
                    self.config.beta2,
                    self.config.eps,
                    use_grad_scale,
                )
            })?;
        }

        if bump_host && !has_scaler {
            self.bump_host_step()?;
        }
        Ok(())
    }

    pub(crate) fn load_state_parts(
        &mut self,
        step: u64,
        config: AdamWConfig,
        moments: &[(&Value, &Tensor, &Tensor)],
    ) -> Result<()> {
        config.validate()?;
        if moments.len() != self.leaves.len() {
            return Err(invalid(
                "checkpoint moment count differs from CUDA optimizer",
            ));
        }
        for &(leaf, m_src, v_src) in moments {
            let idx =
                self.leaves.iter().position(|l| l == leaf).ok_or_else(|| {
                    invalid("checkpoint references leaf absent from CUDA optimizer")
                })?;
            if m_src.shape() != &self.shapes[idx] || v_src.shape() != &self.shapes[idx] {
                return Err(invalid(
                    "checkpoint moment shape differs from CUDA optimizer",
                ));
            }
        }
        for &(leaf, m_src, v_src) in moments {
            let idx = self.leaves.iter().position(|l| l == leaf).unwrap();
            self.cuda.copy_from_host(m_src, &mut self.m[idx])?;
            self.cuda.copy_from_host(v_src, &mut self.v[idx])?;
        }
        let ctx = self.cuda.session.ptr();
        let ctrl = self.ctrl.ptr.as_ptr();
        // SAFETY: live session and owned device control block; scalars passed by value.
        crate::cuda::check(unsafe { fa_cuda_adamw_set_step(ctx, ctrl, step) })?;
        // SAFETY: live session and owned device control block; finite positive lr checked above.
        crate::cuda::check(unsafe { fa_cuda_adamw_set_lr(ctx, ctrl, config.lr) })?;
        self.host_step = step;
        self.config = config;
        Ok(())
    }
}

const CKPT_MAGIC: &[u8; 8] = b"FACKPT01";
const CKPT_VERSION: u32 = 1;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Deterministic, self-checksummed, cross-device (CPU <-> CUDA) training checkpoint.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    step_count: u64,
    config: Option<AdamWConfig>,
    params: BTreeMap<String, Tensor>,
    moments: BTreeMap<String, (Tensor, Tensor)>,
}

impl Checkpoint {
    pub fn new(step_count: u64, config: Option<AdamWConfig>) -> Result<Self> {
        if let Some(cfg) = config {
            cfg.validate()?;
        }
        Ok(Self {
            step_count,
            config,
            params: BTreeMap::new(),
            moments: BTreeMap::new(),
        })
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    pub fn config(&self) -> Option<AdamWConfig> {
        self.config
    }

    pub fn param(&self, name: &str) -> Option<&Tensor> {
        self.params.get(name)
    }

    pub fn moments(&self, name: &str) -> Option<(&Tensor, &Tensor)> {
        self.moments.get(name).map(|(m, v)| (m, v))
    }

    pub fn add_param(&mut self, name: impl Into<String>, tensor: &Tensor) -> Result<()> {
        let key = name.into();
        if key.is_empty() || self.params.contains_key(&key) {
            return Err(invalid(
                "checkpoint parameter name must be non-empty and unique",
            ));
        }
        self.params.insert(key, tensor.clone());
        Ok(())
    }

    pub fn add_moments(&mut self, name: impl Into<String>, m: &Tensor, v: &Tensor) -> Result<()> {
        let key = name.into();
        if key.is_empty() || self.moments.contains_key(&key) {
            return Err(invalid(
                "checkpoint moment name must be non-empty and unique",
            ));
        }
        if m.shape() != v.shape() {
            return Err(invalid("checkpoint m and v shapes differ"));
        }
        self.moments.insert(key, (m.clone(), v.clone()));
        Ok(())
    }

    /// Snapshot CPU shared parameter tensors and optional CPU `AdamW` optimizer state.
    pub fn from_cpu_state(
        params: &[(&str, &Shared<Tensor>)],
        optimizer: Option<(&CpuAdamW, &[(&str, Value)])>,
    ) -> Result<Self> {
        let (step, cfg) = match optimizer {
            Some((opt, _)) => (opt.step_count(), Some(opt.config())),
            None => (0, None),
        };
        let mut ckpt = Self::new(step, cfg)?;
        for &(name, shared) in params {
            let guard = shared.read()?;
            ckpt.add_param(name, &guard)?;
        }
        if let Some((opt, mapping)) = optimizer {
            if mapping.len() != opt.leaves().len() {
                return Err(invalid(
                    "checkpoint optimizer mapping count differs from leaves",
                ));
            }
            for &(name, leaf) in mapping {
                let (m, v) = opt.moments(leaf)?;
                ckpt.add_moments(name, m, v)?;
            }
        }
        Ok(ckpt)
    }

    /// Restore CPU shared parameter tensors and optional CPU `AdamW` optimizer state atomically.
    pub fn restore_cpu_state(
        &self,
        params: &[(&str, &Shared<Tensor>)],
        optimizer: Option<(&mut CpuAdamW, &[(&str, Value)])>,
    ) -> Result<()> {
        // Validate every parameter before mutating anything.
        for &(name, shared) in params {
            let src = self
                .params
                .get(name)
                .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
            let read = shared.read()?;
            if read.shape() != src.shape() {
                return Err(invalid(format!(
                    "checkpoint parameter '{name}' shape differs"
                )));
            }
            drop(read);
            shared.check_writable()?;
        }
        if let Some((opt, mapping)) = optimizer {
            let cfg = self
                .config
                .ok_or_else(|| invalid("checkpoint does not contain AdamW configuration"))?;
            let mut entries = Vec::with_capacity(mapping.len());
            for (name, leaf) in mapping {
                let (m, v) = self
                    .moments
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing moments '{name}'")))?;
                entries.push((leaf, m, v));
            }
            opt.load_state_parts(self.step_count, cfg, &entries)?;
        }
        for &(name, shared) in params {
            let src = &self.params[name];
            let mut dst = shared.write()?;
            dst.data_mut().copy_from_slice(src.data());
        }
        Ok(())
    }

    /// Snapshot CUDA shared parameter tensors and optional CUDA `AdamW` optimizer state to host.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_state(
        cuda: &Cuda,
        params: &[(&str, &Shared<DeviceTensor>)],
        optimizer: Option<(&CudaAdamW, &[(&str, Value)])>,
    ) -> Result<Self> {
        let (step, cfg) = match optimizer {
            Some((opt, _)) => (opt.read_device_step()?, Some(opt.config())),
            None => (0, None),
        };
        let mut ckpt = Self::new(step, cfg)?;
        for &(name, shared) in params {
            let guard = shared.read()?;
            let host = cuda.download(&guard)?;
            ckpt.add_param(name, &host)?;
        }
        if let Some((opt, mapping)) = optimizer {
            if mapping.len() != opt.leaves().len() {
                return Err(invalid(
                    "checkpoint optimizer mapping count differs from leaves",
                ));
            }
            for &(name, leaf) in mapping {
                let (m, v) = opt.download_moments(leaf)?;
                ckpt.add_moments(name, &m, &v)?;
            }
        }
        Ok(ckpt)
    }

    /// Restore CUDA shared parameter tensors and optional CUDA `AdamW` optimizer state from host.
    #[cfg(feature = "cuda")]
    pub fn restore_cuda_state(
        &self,
        cuda: &Cuda,
        params: &[(&str, &Shared<DeviceTensor>)],
        optimizer: Option<(&mut CudaAdamW, &[(&str, Value)])>,
    ) -> Result<()> {
        for &(name, shared) in params {
            let src = self
                .params
                .get(name)
                .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
            let read = shared.read()?;
            cuda.owns(&read)?;
            if read.shape() != src.shape() {
                return Err(invalid(format!(
                    "checkpoint parameter '{name}' shape differs"
                )));
            }
            drop(read);
            shared.check_writable()?;
        }
        if let Some((opt, mapping)) = optimizer {
            let cfg = self
                .config
                .ok_or_else(|| invalid("checkpoint does not contain AdamW configuration"))?;
            let mut entries = Vec::with_capacity(mapping.len());
            for (name, leaf) in mapping {
                let (m, v) = self
                    .moments
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing moments '{name}'")))?;
                entries.push((leaf, m, v));
            }
            opt.load_state_parts(self.step_count, cfg, &entries)?;
        }
        for &(name, shared) in params {
            let src = &self.params[name];
            let mut dst = shared.write()?;
            cuda.copy_from_host(src, &mut dst)?;
        }
        Ok(())
    }

    /// Snapshot mixed-precision CPU shared parameter tensors (`TypedTensor`) and optional CPU
    /// `AdamW` optimizer state. Authoritative FP32 master weights are saved when initialized.
    pub fn from_cpu_typed_state(
        params: &[(&str, &Shared<TypedTensor>)],
        optimizer: Option<(&CpuAdamW, &[(&str, Value)])>,
    ) -> Result<Self> {
        let (step, cfg) = match optimizer {
            Some((opt, _)) => (opt.step_count(), Some(opt.config())),
            None => (0, None),
        };
        let mut ckpt = Self::new(step, cfg)?;
        let leaf_map: BTreeMap<&str, Value> = match optimizer {
            Some((opt, mapping)) => {
                if mapping.len() != opt.leaves().len() {
                    return Err(invalid(
                        "checkpoint optimizer mapping count differs from leaves",
                    ));
                }
                mapping.iter().copied().collect()
            }
            None => BTreeMap::new(),
        };
        for &(name, shared) in params {
            if let (Some((opt, _)), Some(&leaf)) = (optimizer, leaf_map.get(name)) {
                if let Some(master) = opt.master_weight(leaf)? {
                    ckpt.add_param(name, master)?;
                    continue;
                }
            }
            let guard = shared.read()?;
            let host = guard.to_f32()?;
            ckpt.add_param(name, &host)?;
        }
        if let Some((opt, mapping)) = optimizer {
            for &(name, leaf) in mapping {
                let (m, v) = opt.moments(leaf)?;
                ckpt.add_moments(name, m, v)?;
            }
        }
        Ok(ckpt)
    }

    /// Restore mixed-precision CPU shared parameter tensors (`TypedTensor`) and optional CPU
    /// `AdamW` optimizer state atomically. Updates FP32 master weights and rounded mirrors.
    pub fn restore_cpu_typed_state(
        &self,
        params: &[(&str, &Shared<TypedTensor>)],
        optimizer: Option<(&mut CpuAdamW, &[(&str, Value)])>,
    ) -> Result<()> {
        for &(name, shared) in params {
            let src = self
                .params
                .get(name)
                .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
            let read = shared.read()?;
            if !read.dtype().is_float() {
                return Err(invalid(
                    "checkpoint parameter requires floating-point storage",
                ));
            }
            if read.shape() != src.shape() {
                return Err(invalid(format!(
                    "checkpoint parameter '{name}' shape differs"
                )));
            }
            drop(read);
            shared.check_writable()?;
        }
        if let Some((opt, mapping)) = optimizer {
            let cfg = self
                .config
                .ok_or_else(|| invalid("checkpoint does not contain AdamW configuration"))?;
            let mut entries = Vec::with_capacity(mapping.len());
            for (name, leaf) in mapping {
                let (m, v) = self
                    .moments
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing moments '{name}'")))?;
                let p_src = self
                    .params
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
                let idx =
                    opt.leaves().iter().position(|l| l == leaf).ok_or_else(|| {
                        invalid("checkpoint references leaf absent from optimizer")
                    })?;
                if p_src.shape() != &opt.shapes[idx] {
                    return Err(invalid(format!(
                        "checkpoint parameter '{name}' shape differs from optimizer"
                    )));
                }
                entries.push((leaf, m, v));
            }
            opt.load_state_parts(self.step_count, cfg, &entries)?;
            for &(name, leaf) in mapping {
                let idx = opt
                    .leaves()
                    .iter()
                    .position(|&l| l == leaf)
                    .ok_or_else(|| invalid("checkpoint references leaf absent from optimizer"))?;
                if opt.dtypes()[idx] != DType::F32 {
                    opt.set_master_weight(leaf, &self.params[name])?;
                }
            }
        }
        for &(name, shared) in params {
            let src = &self.params[name];
            let mut dst = shared.write()?;
            match &mut *dst {
                TypedTensor::F32(t) => t.data_mut().copy_from_slice(src.data()),
                TypedTensor::Bf16(t) => {
                    for (out, &v) in t.bits_mut().iter_mut().zip(src.data()) {
                        *out = f32_to_bf16(v);
                    }
                }
                TypedTensor::F16(t) => {
                    for (out, &v) in t.bits_mut().iter_mut().zip(src.data()) {
                        *out = f32_to_f16(v);
                    }
                }
                _ => {
                    return Err(invalid(
                        "checkpoint parameter requires floating-point storage",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Snapshot mixed-precision CUDA shared parameter tensors (`DeviceTypedTensor`) and optional
    /// CUDA `AdamW` optimizer state to host. Authoritative FP32 masters are saved when initialized.
    #[cfg(feature = "cuda")]
    pub fn from_cuda_typed_state(
        cuda: &Cuda,
        params: &[(&str, &Shared<DeviceTypedTensor>)],
        optimizer: Option<(&CudaAdamW, &[(&str, Value)])>,
    ) -> Result<Self> {
        let (step, cfg) = match optimizer {
            Some((opt, _)) => (opt.read_device_step()?, Some(opt.config())),
            None => (0, None),
        };
        let mut ckpt = Self::new(step, cfg)?;
        let leaf_map: BTreeMap<&str, Value> = match optimizer {
            Some((opt, mapping)) => {
                if mapping.len() != opt.leaves().len() {
                    return Err(invalid(
                        "checkpoint optimizer mapping count differs from leaves",
                    ));
                }
                mapping.iter().copied().collect()
            }
            None => BTreeMap::new(),
        };
        for &(name, shared) in params {
            if let (Some((opt, _)), Some(&leaf)) = (optimizer, leaf_map.get(name)) {
                if let Some(master) = opt.download_master(leaf)? {
                    ckpt.add_param(name, &master)?;
                    continue;
                }
            }
            let guard = shared.read()?;
            let host = cuda.download_typed(&guard)?.to_f32()?;
            ckpt.add_param(name, &host)?;
        }
        if let Some((opt, mapping)) = optimizer {
            for &(name, leaf) in mapping {
                let (m, v) = opt.download_moments(leaf)?;
                ckpt.add_moments(name, &m, &v)?;
            }
        }
        Ok(ckpt)
    }

    /// Restore mixed-precision CUDA shared parameter tensors (`DeviceTypedTensor`) and optional
    /// CUDA `AdamW` optimizer state atomically. Restores FP32 masters and syncs device mirrors.
    #[cfg(feature = "cuda")]
    pub fn restore_cuda_typed_state(
        &self,
        cuda: &Cuda,
        params: &[(&str, &Shared<DeviceTypedTensor>)],
        optimizer: Option<(&mut CudaAdamW, &[(&str, Value)])>,
    ) -> Result<()> {
        for &(name, shared) in params {
            let src = self
                .params
                .get(name)
                .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
            let read = shared.read()?;
            cuda.owns_typed(&read)?;
            if !read.dtype().is_float() {
                return Err(invalid(
                    "checkpoint parameter requires floating-point storage",
                ));
            }
            if read.shape() != src.shape() {
                return Err(invalid(format!(
                    "checkpoint parameter '{name}' shape differs"
                )));
            }
            drop(read);
            shared.check_writable()?;
        }
        let mut restored_leaves: BTreeMap<&str, Value> = BTreeMap::new();
        if let Some((opt, mapping)) = optimizer {
            let cfg = self
                .config
                .ok_or_else(|| invalid("checkpoint does not contain AdamW configuration"))?;
            let mut entries = Vec::with_capacity(mapping.len());
            for (name, leaf) in mapping {
                let (m, v) = self
                    .moments
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing moments '{name}'")))?;
                let p_src = self
                    .params
                    .get(*name)
                    .ok_or_else(|| invalid(format!("checkpoint missing parameter '{name}'")))?;
                let idx = opt.leaves().iter().position(|l| l == leaf).ok_or_else(|| {
                    invalid("checkpoint references leaf absent from CUDA optimizer")
                })?;
                if p_src.shape() != &opt.shapes[idx] {
                    return Err(invalid(format!(
                        "checkpoint parameter '{name}' shape differs from CUDA optimizer"
                    )));
                }
                entries.push((leaf, m, v));
            }
            opt.load_state_parts(self.step_count, cfg, &entries)?;
            for &(name, leaf) in mapping {
                let idx = opt
                    .leaves()
                    .iter()
                    .position(|&l| l == leaf)
                    .ok_or_else(|| {
                        invalid("checkpoint references leaf absent from CUDA optimizer")
                    })?;
                if opt.dtypes()[idx] != DType::F32 {
                    opt.set_master_weight(leaf, &self.params[name])?;
                    restored_leaves.insert(name, leaf);
                }
            }
            for &(name, shared) in params {
                let src = &self.params[name];
                let mut dst = shared.write()?;
                if let Some(&leaf) = restored_leaves.get(name) {
                    opt.sync_mirror_device(leaf, &mut dst)?;
                } else {
                    match &mut *dst {
                        DeviceTypedTensor::F32(t) => cuda.copy_from_host(src, t)?,
                        DeviceTypedTensor::Bf16(t) => {
                            let host = Bf16Tensor::from_f32(src)?;
                            cuda.copy_bf16_from_host(&host, t)?;
                        }
                        DeviceTypedTensor::F16(t) => {
                            let host = F16Tensor::from_f32(src)?;
                            cuda.copy_f16_from_host(&host, t)?;
                        }
                        _ => {
                            return Err(invalid(
                                "checkpoint parameter requires floating-point storage",
                            ));
                        }
                    }
                }
            }
        } else {
            for &(name, shared) in params {
                let src = &self.params[name];
                let mut dst = shared.write()?;
                match &mut *dst {
                    DeviceTypedTensor::F32(t) => cuda.copy_from_host(src, t)?,
                    DeviceTypedTensor::Bf16(t) => {
                        let host = Bf16Tensor::from_f32(src)?;
                        cuda.copy_bf16_from_host(&host, t)?;
                    }
                    DeviceTypedTensor::F16(t) => {
                        let host = F16Tensor::from_f32(src)?;
                        cuda.copy_f16_from_host(&host, t)?;
                    }
                    _ => {
                        return Err(invalid(
                            "checkpoint parameter requires floating-point storage",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(CKPT_MAGIC);
        buf.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        buf.extend_from_slice(&self.step_count.to_le_bytes());
        match self.config {
            Some(cfg) => {
                buf.push(1u8);
                buf.extend_from_slice(&cfg.lr.to_le_bytes());
                buf.extend_from_slice(&cfg.beta1.to_le_bytes());
                buf.extend_from_slice(&cfg.beta2.to_le_bytes());
                buf.extend_from_slice(&cfg.eps.to_le_bytes());
                buf.extend_from_slice(&cfg.weight_decay.to_le_bytes());
                match cfg.max_grad_norm {
                    Some(n) => {
                        buf.push(1u8);
                        buf.extend_from_slice(&n.to_le_bytes());
                    }
                    None => {
                        buf.push(0u8);
                        buf.extend_from_slice(&0.0f32.to_le_bytes());
                    }
                }
            }
            None => {
                buf.push(0u8);
                buf.extend_from_slice(&[0u8; 25]);
            }
        }
        let n_params = u32::try_from(self.params.len())
            .map_err(|_| invalid("checkpoint parameter count overflows u32"))?;
        let n_moments = u32::try_from(self.moments.len())
            .map_err(|_| invalid("checkpoint moment count overflows u32"))?;
        buf.extend_from_slice(&n_params.to_le_bytes());
        buf.extend_from_slice(&n_moments.to_le_bytes());

        let write_tensor = |out: &mut Vec<u8>, name: &str, t: &Tensor| -> Result<()> {
            let name_bytes = name.as_bytes();
            let name_len = u32::try_from(name_bytes.len())
                .map_err(|_| invalid("checkpoint tensor name too long"))?;
            let rank = u32::try_from(t.shape().dims().len())
                .map_err(|_| invalid("checkpoint tensor rank overflows u32"))?;
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&rank.to_le_bytes());
            for &d in t.shape().dims() {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            for &v in t.data() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        };

        for (name, t) in &self.params {
            write_tensor(&mut buf, name, t)?;
        }
        for (name, (m, v)) in &self.moments {
            write_tensor(&mut buf, name, m)?;
            write_tensor(&mut buf, name, v)?;
        }
        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 + 4 + 4 + 8 + 26 + 4 + 4 + 8 {
            return Err(invalid("checkpoint archive is truncated"));
        }
        let payload_len = bytes.len() - 8;
        let payload = &bytes[..payload_len];
        let expected_crc = u64::from_le_bytes(bytes[payload_len..].try_into().unwrap());
        if fnv1a_64(payload) != expected_crc {
            return Err(invalid("checkpoint checksum mismatch (corrupted data)"));
        }
        let mut cursor = 0usize;
        let read_exact = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            if *cur + n > payload.len() {
                return Err(invalid("checkpoint payload truncated"));
            }
            let slice = &payload[*cur..*cur + n];
            *cur += n;
            Ok(slice)
        };
        if read_exact(&mut cursor, 8)? != CKPT_MAGIC {
            return Err(invalid("checkpoint magic mismatch"));
        }
        let version = u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
        if version != CKPT_VERSION {
            return Err(invalid(format!("unsupported checkpoint version {version}")));
        }
        let flags = u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
        if flags != 0 {
            return Err(invalid("unsupported checkpoint flags"));
        }
        let step_count = u64::from_le_bytes(read_exact(&mut cursor, 8)?.try_into().unwrap());
        let has_cfg = read_exact(&mut cursor, 1)?[0];
        let config = match has_cfg {
            0 => {
                let _ = read_exact(&mut cursor, 25)?;
                None
            }
            1 => {
                let lr = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let beta1 = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let beta2 = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let eps = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let weight_decay =
                    f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let has_norm = read_exact(&mut cursor, 1)?[0];
                let norm_val = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                let max_grad_norm = match has_norm {
                    0 => None,
                    1 => Some(norm_val),
                    _ => return Err(invalid("invalid max_grad_norm tag in checkpoint")),
                };
                let cfg = AdamWConfig {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    max_grad_norm,
                };
                cfg.validate()?;
                Some(cfg)
            }
            _ => return Err(invalid("invalid optimizer config tag in checkpoint")),
        };
        let n_params = u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap()) as usize;
        let n_moments =
            u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap()) as usize;

        let read_tensor = |cur: &mut usize| -> Result<(String, Tensor)> {
            let name_len = u32::from_le_bytes(read_exact(cur, 4)?.try_into().unwrap()) as usize;
            let name = std::str::from_utf8(read_exact(cur, name_len)?)
                .map_err(|_| invalid("checkpoint tensor name is not valid UTF-8"))?
                .to_string();
            let rank = u32::from_le_bytes(read_exact(cur, 4)?.try_into().unwrap()) as usize;
            if rank > 64 {
                return Err(invalid("checkpoint tensor rank exceeds limit"));
            }
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                let d = u64::from_le_bytes(read_exact(cur, 8)?.try_into().unwrap());
                let d_usize =
                    usize::try_from(d).map_err(|_| invalid("checkpoint dim overflows usize"))?;
                dims.push(d_usize);
            }
            let shape = Shape::new(dims)?;
            let byte_len = shape
                .len()
                .checked_mul(4)
                .ok_or_else(|| invalid("checkpoint tensor byte length overflows"))?;
            let raw = read_exact(cur, byte_len)?;
            let mut data = Vec::with_capacity(shape.len());
            for chunk in raw.chunks_exact(4) {
                data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok((name, Tensor::from_vec(shape.dims(), data)?))
        };

        let mut ckpt = Self::new(step_count, config)?;
        for _ in 0..n_params {
            let (name, t) = read_tensor(&mut cursor)?;
            ckpt.add_param(name, &t)?;
        }
        for _ in 0..n_moments {
            let (name_m, m) = read_tensor(&mut cursor)?;
            let (name_v, v) = read_tensor(&mut cursor)?;
            if name_m != name_v {
                return Err(invalid("checkpoint m/v moment names do not match"));
            }
            ckpt.add_moments(name_m, &m, &v)?;
        }
        if cursor != payload.len() {
            return Err(invalid("checkpoint contains unexpected trailing bytes"));
        }
        Ok(ckpt)
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).map_err(|e| invalid(format!("failed to write checkpoint: {e}")))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes =
            fs::read(path).map_err(|e| invalid(format!("failed to read checkpoint: {e}")))?;
        Self::from_bytes(&bytes)
    }
}
