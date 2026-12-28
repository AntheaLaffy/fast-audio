//! Prepared differentiable Rotary Positional Embedding (`RoPE`) on CPU.
//!
//! Supports:
//! - Both `HalfSplit` (`(d, d + rotary_dim/2)`) and `Interleaved` (`(2*d, 2*d + 1)`) layouts.
//! - Frequency scaling policies: `None`, `Linear`, `NtkAware`, and `Yarn` (with attention `mscale`).
//! - Native `F32`, `Bf16`, and `F16` storage (`TypedRopePlan` / `TypedRopeBackward`) with runtime
//!   AVX2+FMA (+ F16C) single-pass kernels.
//! - Per-packed-segment position resets via `cu_seqlens` (`U32`/`I64`) with sentinel-masked padded
//!   tail early-return, and optional dynamic `pos_offset` / `StepControlBlock`.
//!
//! Because scaled rotation is linear (`y = m * R(theta) x`, `dx = m * R(-theta) dy`),
//! `RopeBackward` and `TypedRopeBackward` never save forward input `x` (`input_required() == false`).

use crate::{
    DType, GradientMode, Layout, Result, Shape, StepControlBlock, TensorView, TensorViewMut,
    TypedTensor, TypedView, TypedViewMut, bf16_to_f32, error::invalid, f16_to_f32, f32_to_bf16,
    f32_to_f16,
};

/// Pair layout convention along the rotary subspace `0..rotary_dim`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum RopeLayout {
    /// NeoX / Llama / Qwen / Whisper half-split pairs `(d, d + rotary_dim / 2)`.
    #[default]
    HalfSplit = 0,
    /// GPT-J / RoFormer / Conformer interleaved adjacent pairs `(2*d, 2*d + 1)`.
    Interleaved = 1,
}

/// Frequency scaling policy for extended-context audio Rotary Positional Embeddings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RopeScaling {
    /// Standard unscaled RoPE (`theta_i = base^(-2i / rotary_dim)`, `mscale = 1.0`).
    #[default]
    None,
    /// Linear position interpolation (`theta_i' = theta_i / factor`).
    Linear { factor: f32 },
    /// NTK-aware base scaling (`base' = base * factor^(d_r / (d_r - 2))`).
    NtkAware { factor: f32 },
    /// YaRN (Peng et al. 2023) ramp interpolation + attention temperature scaling `mscale`.
    Yarn {
        factor: f32,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        attention_factor: Option<f32>,
    },
}

impl RopeScaling {
    fn validate(&self) -> Result<()> {
        match *self {
            Self::None => Ok(()),
            Self::Linear { factor } | Self::NtkAware { factor } => {
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(invalid("RoPE scaling factor must be finite and positive"));
                }
                Ok(())
            }
            Self::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => {
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(invalid("YaRN scaling factor must be finite and positive"));
                }
                if original_max_position_embeddings == 0 {
                    return Err(invalid(
                        "YaRN original_max_position_embeddings must be positive",
                    ));
                }
                if !beta_fast.is_finite()
                    || !beta_slow.is_finite()
                    || beta_slow <= 0.0
                    || beta_fast <= beta_slow
                {
                    return Err(invalid("YaRN requires finite 0 < beta_slow < beta_fast"));
                }
                if let Some(m) = attention_factor {
                    if !m.is_finite() || m <= 0.0 {
                        return Err(invalid("YaRN attention_factor must be finite and positive"));
                    }
                }
                Ok(())
            }
        }
    }

    /// Returns the rotary amplitude scale factor (`1.0` unless YaRN).
    pub fn mscale(&self) -> f32 {
        match *self {
            Self::Yarn {
                factor,
                attention_factor,
                ..
            } => attention_factor.unwrap_or_else(|| {
                if factor <= 1.0 {
                    1.0
                } else {
                    (0.1 * (factor as f64).ln() + 1.0) as f32
                }
            }),
            _ => 1.0,
        }
    }
}

/// Validated geometry, layout, frequency schedule, and dynamic packing options for 4D RoPE.
///
/// Supports both `[B, H, T, D]` (`seq_axis == 2`) and `[B, T, H, D]` (`seq_axis == 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeSpec {
    shape: Shape,
    seq_axis: usize,
    rotary_dim: usize,
    base: f32,
    position_offset: usize,
    layout: RopeLayout,
    scaling: RopeScaling,
    max_segments: Option<usize>,
    dynamic_pos_offset: bool,
}

impl RopeSpec {
    pub fn new(
        shape: &Shape,
        seq_axis: usize,
        rotary_dim: Option<usize>,
        base: f32,
        position_offset: usize,
    ) -> Result<Self> {
        let dims = shape.dims();
        if dims.len() != 4 {
            return Err(invalid(
                "RoPE requires a rank-4 tensor [B,H,T,D] or [B,T,H,D]",
            ));
        }
        if seq_axis != 1 && seq_axis != 2 {
            return Err(invalid(
                "RoPE seq_axis must be 1 ([B,T,H,D]) or 2 ([B,H,T,D])",
            ));
        }
        let head_dim = dims[3];
        let rdim = rotary_dim.unwrap_or(head_dim);
        if rdim == 0 || (rdim & 1) != 0 || rdim > head_dim {
            return Err(invalid(
                "RoPE rotary_dim must be positive, even, and <= head_dim",
            ));
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(invalid("RoPE base frequency must be finite and positive"));
        }
        Ok(Self {
            shape: shape.clone(),
            seq_axis,
            rotary_dim: rdim,
            base,
            position_offset,
            layout: RopeLayout::HalfSplit,
            scaling: RopeScaling::None,
            max_segments: None,
            dynamic_pos_offset: false,
        })
    }

    pub fn with_layout(mut self, layout: RopeLayout) -> Self {
        self.layout = layout;
        self
    }

    pub fn with_scaling(mut self, scaling: RopeScaling) -> Result<Self> {
        scaling.validate()?;
        self.scaling = scaling;
        Ok(self)
    }

    pub fn with_packed_segments(mut self, max_segments: usize) -> Result<Self> {
        if max_segments == 0 {
            return Err(invalid("RoPE packed max_segments must be positive"));
        }
        self.max_segments = Some(max_segments);
        Ok(self)
    }

    pub fn with_dynamic_pos_offset(mut self) -> Self {
        self.dynamic_pos_offset = true;
        self
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn seq_axis(&self) -> usize {
        self.seq_axis
    }
    pub fn seq_len(&self) -> usize {
        self.shape.dims()[self.seq_axis]
    }
    pub fn head_dim(&self) -> usize {
        self.shape.dims()[3]
    }
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }
    pub fn base(&self) -> f32 {
        self.base
    }
    pub fn position_offset(&self) -> usize {
        self.position_offset
    }
    pub fn layout(&self) -> RopeLayout {
        self.layout
    }
    pub fn scaling(&self) -> RopeScaling {
        self.scaling
    }
    pub fn max_segments(&self) -> Option<usize> {
        self.max_segments
    }
    pub fn has_dynamic_pos_offset(&self) -> bool {
        self.dynamic_pos_offset
    }
    pub fn mscale(&self) -> f32 {
        self.scaling.mscale()
    }
    pub fn batch(&self) -> usize {
        self.shape.dims()[0]
    }
    pub fn num_heads(&self) -> usize {
        self.shape.dims()[if self.seq_axis == 2 { 1 } else { 2 }]
    }

    /// Computes exact FP64 inverse frequencies of length `rotary_dim / 2` under `self.scaling`.
    pub fn inv_freq_f64(&self) -> Vec<f64> {
        let half = self.rotary_dim / 2;
        let rdim_f = self.rotary_dim as f64;
        let base_f = self.base as f64;
        match self.scaling {
            RopeScaling::None => (0..half)
                .map(|i| base_f.powf(-(2.0 * i as f64) / rdim_f))
                .collect(),
            RopeScaling::Linear { factor } => {
                let inv_f = 1.0 / (factor as f64);
                (0..half)
                    .map(|i| base_f.powf(-(2.0 * i as f64) / rdim_f) * inv_f)
                    .collect()
            }
            RopeScaling::NtkAware { factor } => {
                let factor_f = factor as f64;
                let exp = if self.rotary_dim > 2 {
                    rdim_f / (rdim_f - 2.0)
                } else {
                    1.0
                };
                let scaled_base = base_f * factor_f.powf(exp);
                (0..half)
                    .map(|i| scaled_base.powf(-(2.0 * i as f64) / rdim_f))
                    .collect()
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                ..
            } => {
                let factor_f = factor as f64;
                let orig_max = original_max_position_embeddings as f64;
                let bf = beta_fast as f64;
                let bs = beta_slow as f64;
                let two_pi = 2.0 * std::f64::consts::PI;
                (0..half)
                    .map(|i| {
                        let theta = base_f.powf(-(2.0 * i as f64) / rdim_f);
                        let r = orig_max * theta / two_pi;
                        let gamma = ((r - bs) / (bf - bs)).clamp(0.0, 1.0);
                        (theta / factor_f) * (1.0 - gamma) + theta * gamma
                    })
                    .collect()
            }
        }
    }

    pub fn inv_freq_f32(&self) -> Vec<f32> {
        self.inv_freq_f64().into_iter().map(|v| v as f32).collect()
    }

    /// Precomputes exact FP64->FP32 `(cos * mscale, sin * mscale)` tables `[seq_len, rotary_dim / 2]`.
    pub fn build_tables(&self) -> (Vec<f32>, Vec<f32>) {
        let t_len = self.seq_len();
        let half = self.rotary_dim / 2;
        let inv_freq = self.inv_freq_f64();
        let mscale = self.mscale() as f64;
        let mut cos = Vec::with_capacity(t_len * half);
        let mut sin = Vec::with_capacity(t_len * half);
        for t in 0..t_len {
            let pos = (t + self.position_offset) as f64;
            for &w in &inv_freq {
                let angle = pos * w;
                cos.push((angle.cos() * mscale) as f32);
                sin.push((angle.sin() * mscale) as f32);
            }
        }
        (cos, sin)
    }

    pub(crate) fn metadata_bytes(&self) -> usize {
        size_of::<Self>() + self.seq_len() * self.rotary_dim * size_of::<f32>()
    }
}

/// Borrowed 1D packed cumulative-sequence-length slice (`U32` or `I64`).
#[derive(Clone, Copy)]
pub(crate) enum CuSeqlensSlice<'a> {
    U32(&'a [u32]),
    I64(&'a [i64]),
}

impl<'a> CuSeqlensSlice<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::U32(s) => s.len(),
            Self::I64(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn get_valid(&self, idx: usize, seq_len: usize) -> Option<usize> {
        match self {
            Self::U32(s) => {
                let v = s[idx];
                if v == u32::MAX || (v as usize) > seq_len {
                    None
                } else {
                    Some(v as usize)
                }
            }
            Self::I64(s) => {
                let v = s[idx];
                if v < 0 || (v as usize) > seq_len {
                    None
                } else {
                    Some(v as usize)
                }
            }
        }
    }

    pub(crate) fn from_typed_tensor(tensor: &'a TypedTensor) -> Result<Self> {
        if tensor.shape().dims().len() != 1 {
            return Err(invalid(
                "cu_seqlens must be a rank-1 tensor [max_segments + 1]",
            ));
        }
        match tensor {
            TypedTensor::U32(t) => Ok(Self::U32(t.data())),
            TypedTensor::I64(t) => Ok(Self::I64(t.data())),
            _ => Err(invalid("cu_seqlens must have U32 or I64 dtype")),
        }
    }
}

/// Parses monotonic active segment prefix `(num_segments, active_tokens)` from `cu_seqlens`.
///
/// Trailing `-1` (`I64`) or `u32::MAX` (`U32`) entries are sentinel-masked padded segment slots.
pub(crate) fn parse_packed_seqlens(
    cu: CuSeqlensSlice<'_>,
    seq_len: usize,
    ctrl: Option<&StepControlBlock>,
) -> Result<(usize, usize)> {
    let n = cu.len();
    if n < 2 {
        return Err(invalid("cu_seqlens length must be at least 2"));
    }
    let Some(first) = cu.get_valid(0, seq_len) else {
        return Err(invalid("cu_seqlens[0] must be 0"));
    };
    if first != 0 {
        return Err(invalid("cu_seqlens[0] must be 0"));
    }
    let max_segs = n - 1;
    let ctrl_segs = ctrl
        .filter(|c| c.num_segments > 0)
        .map(|c| (c.num_segments as usize).min(max_segs))
        .unwrap_or(max_segs);
    let mut prev = 0usize;
    let mut active_segs = 0usize;
    for s in 0..ctrl_segs {
        let Some(end) = cu.get_valid(s + 1, seq_len) else {
            break;
        };
        if end < prev {
            return Err(invalid("cu_seqlens must be monotonically non-decreasing"));
        }
        prev = end;
        active_segs = s + 1;
    }
    let mut active_tokens = prev;
    if let Some(c) = ctrl {
        if c.active_tokens > 0 {
            active_tokens = active_tokens.min(c.active_tokens as usize);
        }
    }
    Ok((active_segs, active_tokens))
}

/// Resolves token `t`'s owning packed segment `[seg_start, seg_end)`. Returns `None` for padded tail.
#[inline]
pub(crate) fn packed_segment_for_token(
    cu: CuSeqlensSlice<'_>,
    active_segs: usize,
    active_tokens: usize,
    seq_len: usize,
    t: usize,
) -> Option<(usize, usize)> {
    if t >= active_tokens || active_segs == 0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = active_segs;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let v = cu.get_valid(mid, seq_len).unwrap_or(active_tokens);
        if v <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s0 = cu.get_valid(lo, seq_len).unwrap_or(active_tokens);
    let s1 = cu
        .get_valid(lo + 1, seq_len)
        .unwrap_or(active_tokens)
        .min(active_tokens);
    if t >= s0 && t < s1 {
        Some((s0, s1))
    } else {
        None
    }
}

pub(crate) fn read_pos_offset_scalar(tensor: &TypedTensor) -> Result<i64> {
    if tensor.shape().len() != 1 {
        return Err(invalid(
            "RoPE pos_offset input must be a 1-element scalar or [1] tensor",
        ));
    }
    match tensor {
        TypedTensor::I64(t) => Ok(t.data()[0]),
        TypedTensor::U32(t) => Ok(t.data()[0] as i64),
        _ => Err(invalid("RoPE pos_offset input must have I64 or U32 dtype")),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RopeView4 {
    pub offset: isize,
    pub strides: [isize; 4],
}

impl RopeView4 {
    pub(crate) fn new(layout: &Layout, expected: &Shape, writable: bool) -> Result<Self> {
        if layout.shape() != expected {
            return Err(invalid("RoPE layout shape differs from spec"));
        }
        if writable && !layout.is_non_overlapping() {
            return Err(crate::Error::Unsupported(
                "RoPE output layout must be proved non-overlapping".into(),
            ));
        }
        let s = layout.strides();
        Ok(Self {
            offset: layout.offset() as isize,
            strides: [s[0], s[1], s[2], s[3]],
        })
    }

    #[inline]
    pub(crate) fn row_base(&self, d0: usize, d1: usize, d2: usize) -> isize {
        self.offset
            + d0 as isize * self.strides[0]
            + d1 as isize * self.strides[1]
            + d2 as isize * self.strides[2]
    }
}

/// Prepared CPU FP32 `RoPE` forward plan with precomputed `(cos, sin)` tables (zero hot allocations).
pub struct RopePlan {
    spec: RopeSpec,
    input_layout: Layout,
    output_layout: Layout,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopePlan {
    pub fn new(spec: &RopeSpec, input: &Layout, output: &Layout) -> Result<Self> {
        let in_view = RopeView4::new(input, spec.shape(), false)?;
        let out_view = RopeView4::new(output, spec.shape(), true)?;
        let (cos, sin) = spec.build_tables();
        Ok(Self {
            spec: spec.clone(),
            input_layout: input.clone(),
            output_layout: output.clone(),
            in_view,
            out_view,
            cos,
            sin,
        })
    }

    pub fn spec(&self) -> &RopeSpec {
        &self.spec
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.spec.metadata_bytes()
    }

    pub fn run(&self, input: &TensorView<'_>, output: &mut TensorViewMut<'_>) -> Result<()> {
        if input.layout() != &self.input_layout || output.layout() != &self.output_layout {
            return Err(invalid("RoPE layouts differ from prepared plan"));
        }
        run_rope_f32_cpu(
            &self.spec,
            self.in_view,
            self.out_view,
            &self.cos,
            &self.sin,
            None,
            None,
            None,
            None,
            input.data,
            output.data,
            false,
            false,
        )
    }
}

/// Prepared CPU FP32 `RoPE` local VJP (`input_required() == false`, zero hot allocations).
pub struct RopeBackward {
    spec: RopeSpec,
    upstream_layout: Layout,
    output_layout: Layout,
    up_view: RopeView4,
    out_view: RopeView4,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeBackward {
    pub fn new(spec: &RopeSpec, upstream: &Layout, output: &Layout) -> Result<Self> {
        let up_view = RopeView4::new(upstream, spec.shape(), false)?;
        let out_view = RopeView4::new(output, spec.shape(), true)?;
        let (cos, sin) = spec.build_tables();
        Ok(Self {
            spec: spec.clone(),
            upstream_layout: upstream.clone(),
            output_layout: output.clone(),
            up_view,
            out_view,
            cos,
            sin,
        })
    }

    pub fn spec(&self) -> &RopeSpec {
        &self.spec
    }
    pub fn input_required(&self) -> bool {
        false
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.spec.metadata_bytes()
    }

    pub fn run(
        &self,
        upstream: &TensorView<'_>,
        output: &mut TensorViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        if upstream.layout() != &self.upstream_layout || output.layout() != &self.output_layout {
            return Err(invalid("RoPE backward layouts differ from prepared plan"));
        }
        run_rope_f32_cpu(
            &self.spec,
            self.up_view,
            self.out_view,
            &self.cos,
            &self.sin,
            None,
            None,
            None,
            None,
            upstream.data,
            output.data,
            true,
            mode == GradientMode::Accumulate,
        )
    }
}

/// Prepared typed CPU `RoPE` forward plan (`F32`, `Bf16`, `F16`) supporting half-split/interleaved,
/// NTK/YaRN scaling, packed `cu_seqlens` per-segment resets, and dynamic `pos_offset` / `StepControlBlock`.
pub struct TypedRopePlan {
    spec: RopeSpec,
    dtype: DType,
    input_layout: Layout,
    output_layout: Layout,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: Vec<f32>,
    sin: Vec<f32>,
    inv_freq: Vec<f64>,
}

impl TypedRopePlan {
    pub fn new(spec: &RopeSpec, dtype: DType, input: &Layout, output: &Layout) -> Result<Self> {
        if !dtype.is_float() {
            return Err(invalid("TypedRopePlan requires F32, Bf16, or F16 dtype"));
        }
        let in_view = RopeView4::new(input, spec.shape(), false)?;
        let out_view = RopeView4::new(output, spec.shape(), true)?;
        let inv_freq = spec.inv_freq_f64();
        let (cos, sin) = spec.build_tables();
        Ok(Self {
            spec: spec.clone(),
            dtype,
            input_layout: input.clone(),
            output_layout: output.clone(),
            in_view,
            out_view,
            cos,
            sin,
            inv_freq,
        })
    }

    pub fn spec(&self) -> &RopeSpec {
        &self.spec
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.spec.metadata_bytes() + self.inv_freq.len() * size_of::<f64>()
    }

    pub fn run(
        &self,
        input: &TypedView<'_>,
        cu_seqlens: Option<&TypedTensor>,
        pos_offset: Option<&TypedTensor>,
        ctrl: Option<&StepControlBlock>,
        output: &mut TypedViewMut<'_>,
    ) -> Result<()> {
        if input.dtype() != self.dtype || output.dtype() != self.dtype {
            return Err(invalid("TypedRopePlan dtype differs from prepared plan"));
        }
        if input.layout() != &self.input_layout || output.layout() != &self.output_layout {
            return Err(invalid("TypedRopePlan layouts differ from prepared plan"));
        }
        let cu = cu_seqlens
            .map(CuSeqlensSlice::from_typed_tensor)
            .transpose()?;
        let dyn_off = pos_offset.map(read_pos_offset_scalar).transpose()?;
        run_rope_typed_cpu(
            &self.spec,
            self.in_view,
            self.out_view,
            &self.cos,
            &self.sin,
            &self.inv_freq,
            cu,
            dyn_off,
            ctrl,
            input,
            output,
            false,
            false,
        )
    }
}

/// Prepared typed CPU `RoPE` local VJP (`F32`, `Bf16`, `F16`, never saves `x`).
pub struct TypedRopeBackward {
    spec: RopeSpec,
    dtype: DType,
    upstream_layout: Layout,
    output_layout: Layout,
    up_view: RopeView4,
    out_view: RopeView4,
    cos: Vec<f32>,
    sin: Vec<f32>,
    inv_freq: Vec<f64>,
    has_cu_seqlens: bool,
    has_pos_offset: bool,
}

impl TypedRopeBackward {
    pub fn new(
        spec: &RopeSpec,
        dtype: DType,
        upstream: &Layout,
        output: &Layout,
        has_cu_seqlens: bool,
        has_pos_offset: bool,
    ) -> Result<Self> {
        if !dtype.is_float() {
            return Err(invalid(
                "TypedRopeBackward requires F32, Bf16, or F16 dtype",
            ));
        }
        let up_view = RopeView4::new(upstream, spec.shape(), false)?;
        let out_view = RopeView4::new(output, spec.shape(), true)?;
        let inv_freq = spec.inv_freq_f64();
        let (cos, sin) = spec.build_tables();
        Ok(Self {
            spec: spec.clone(),
            dtype,
            upstream_layout: upstream.clone(),
            output_layout: output.clone(),
            up_view,
            out_view,
            cos,
            sin,
            inv_freq,
            has_cu_seqlens,
            has_pos_offset,
        })
    }

    pub fn spec(&self) -> &RopeSpec {
        &self.spec
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn input_required(&self) -> bool {
        false
    }
    pub fn input_dependencies(&self) -> [bool; 4] {
        [false, self.has_cu_seqlens, self.has_pos_offset, false]
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.spec.metadata_bytes() + self.inv_freq.len() * size_of::<f64>()
    }

    pub fn run(
        &self,
        upstream: &TypedView<'_>,
        cu_seqlens: Option<&TypedTensor>,
        pos_offset: Option<&TypedTensor>,
        ctrl: Option<&StepControlBlock>,
        output: &mut TypedViewMut<'_>,
        mode: GradientMode,
    ) -> Result<()> {
        if upstream.dtype() != self.dtype || output.dtype() != self.dtype {
            return Err(invalid(
                "TypedRopeBackward dtype differs from prepared plan",
            ));
        }
        if upstream.layout() != &self.upstream_layout || output.layout() != &self.output_layout {
            return Err(invalid(
                "TypedRopeBackward layouts differ from prepared plan",
            ));
        }
        let cu = cu_seqlens
            .map(CuSeqlensSlice::from_typed_tensor)
            .transpose()?;
        let dyn_off = pos_offset.map(read_pos_offset_scalar).transpose()?;
        run_rope_typed_cpu(
            &self.spec,
            self.up_view,
            self.out_view,
            &self.cos,
            &self.sin,
            &self.inv_freq,
            cu,
            dyn_off,
            ctrl,
            upstream,
            output,
            true,
            mode == GradientMode::Accumulate,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rope_typed_cpu(
    spec: &RopeSpec,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: &[f32],
    sin: &[f32],
    inv_freq: &[f64],
    cu: Option<CuSeqlensSlice<'_>>,
    dyn_off: Option<i64>,
    ctrl: Option<&StepControlBlock>,
    src: &TypedView<'_>,
    dst: &mut TypedViewMut<'_>,
    inverse: bool,
    accumulate: bool,
) -> Result<()> {
    match (src, dst) {
        (TypedView::F32(s), TypedViewMut::F32(d)) => run_rope_f32_cpu(
            spec,
            in_view,
            out_view,
            cos,
            sin,
            Some(inv_freq),
            cu,
            dyn_off,
            ctrl,
            s.data,
            d.data,
            inverse,
            accumulate,
        ),
        (TypedView::Bf16(s), TypedViewMut::Bf16(d)) => run_rope_u16_cpu::<true>(
            spec, in_view, out_view, cos, sin, inv_freq, cu, dyn_off, ctrl, s.data, d.data,
            inverse, accumulate,
        ),
        (TypedView::F16(s), TypedViewMut::F16(d)) => run_rope_u16_cpu::<false>(
            spec, in_view, out_view, cos, sin, inv_freq, cu, dyn_off, ctrl, s.data, d.data,
            inverse, accumulate,
        ),
        _ => Err(invalid("RoPE typed views must have matching float dtypes")),
    }
}

struct PosMode {
    packed: Option<(usize, usize)>,
    delta_off: i64,
}

#[inline]
fn resolve_pos_mode(
    spec: &RopeSpec,
    cu: Option<CuSeqlensSlice<'_>>,
    dyn_off: Option<i64>,
    ctrl: Option<&StepControlBlock>,
) -> Result<PosMode> {
    let seq_len = spec.seq_len();
    let packed = cu
        .map(|slice| parse_packed_seqlens(slice, seq_len, ctrl))
        .transpose()?;
    let delta_off = dyn_off.unwrap_or(0) + ctrl.map_or(0, |c| c.pos_offset as i64);
    Ok(PosMode { packed, delta_off })
}

#[inline]
fn fill_delta_cs(inv_freq: &[f64], delta: i64, cos_d: &mut [f32], sin_d: &mut [f32]) {
    let df = delta as f64;
    for (j, &w) in inv_freq.iter().enumerate() {
        let (s, c) = (df * w).sin_cos();
        cos_d[j] = c as f32;
        sin_d[j] = s as f32;
    }
}

#[inline]
fn shift_cs_row(
    base_c: &[f32],
    base_s: &[f32],
    cos_d: &[f32],
    sin_d: &[f32],
    out_c: &mut [f32],
    out_s: &mut [f32],
) {
    let half = base_c.len();
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if half >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: runtime AVX2+FMA checked; all slices have length `half`.
        unsafe {
            shift_cs_row_avx2(base_c, base_s, cos_d, sin_d, out_c, out_s);
        }
        return;
    }
    for j in 0..half {
        let cb = base_c[j];
        let sb = base_s[j];
        let cd = cos_d[j];
        let sd = sin_d[j];
        out_c[j] = cb * cd - sb * sd;
        out_s[j] = sb * cd + cb * sd;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn shift_cs_row_avx2(
    base_c: &[f32],
    base_s: &[f32],
    cos_d: &[f32],
    sin_d: &[f32],
    out_c: &mut [f32],
    out_s: &mut [f32],
) {
    use std::arch::x86_64::*;
    let half = base_c.len();
    let mut j = 0;
    // SAFETY: `j + 8 <= half`.
    unsafe {
        while j + 8 <= half {
            let cb = _mm256_loadu_ps(base_c.as_ptr().add(j));
            let sb = _mm256_loadu_ps(base_s.as_ptr().add(j));
            let cd = _mm256_loadu_ps(cos_d.as_ptr().add(j));
            let sd = _mm256_loadu_ps(sin_d.as_ptr().add(j));
            let oc = _mm256_fnmadd_ps(sb, sd, _mm256_mul_ps(cb, cd));
            let os = _mm256_fmadd_ps(cb, sd, _mm256_mul_ps(sb, cd));
            _mm256_storeu_ps(out_c.as_mut_ptr().add(j), oc);
            _mm256_storeu_ps(out_s.as_mut_ptr().add(j), os);
            j += 8;
        }
    }
    while j < half {
        let cb = base_c[j];
        let sb = base_s[j];
        let cd = cos_d[j];
        let sd = sin_d[j];
        out_c[j] = cb * cd - sb * sd;
        out_s[j] = sb * cd + cb * sd;
        j += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rope_f32_cpu(
    spec: &RopeSpec,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: &[f32],
    sin: &[f32],
    inv_freq_opt: Option<&[f64]>,
    cu: Option<CuSeqlensSlice<'_>>,
    dyn_off: Option<i64>,
    ctrl: Option<&StepControlBlock>,
    src: &[f32],
    dst: &mut [f32],
    inverse: bool,
    accumulate: bool,
) -> Result<()> {
    let dims = spec.shape().dims();
    let (d0_len, d1_len, d2_len, d3_len) = (dims[0], dims[1], dims[2], dims[3]);
    if d0_len == 0 || d1_len == 0 || d2_len == 0 || d3_len == 0 {
        return Ok(());
    }
    let PosMode { packed, delta_off } = resolve_pos_mode(spec, cu, dyn_off, ctrl)?;
    let has_shift = delta_off != 0;
    let half = spec.rotary_dim() / 2;
    let rdim = spec.rotary_dim();
    let seq_axis = spec.seq_axis();
    let layout = spec.layout();
    let inner_contig = in_view.strides[3] == 1 && out_view.strides[3] == 1;
    let seq_len = spec.seq_len();

    // Static contiguous fast path (no cu_seqlens, no dynamic offset shift).
    if inner_contig && packed.is_none() && !has_shift {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if half >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime CPUID verified AVX2+FMA; layout bounds verified by caller.
            unsafe {
                match layout {
                    RopeLayout::HalfSplit => run_rope_f32_halfsplit_avx2(
                        dims, seq_axis, half, rdim, in_view, out_view, cos, sin, src, dst, inverse,
                        accumulate,
                    ),
                    RopeLayout::Interleaved => run_rope_f32_interleaved_avx2(
                        dims, seq_axis, half, rdim, in_view, out_view, cos, sin, src, dst, inverse,
                        accumulate,
                    ),
                }
            }
            return Ok(());
        }
    }

    // Angle-addition shift: compute cos(delta*w) / sin(delta*w) ONCE for `half` dims (32 trig calls total!).
    let mut stack_dc = [0.0f32; 256];
    let mut stack_ds = [0.0f32; 256];
    let mut heap_dc = Vec::new();
    let mut heap_ds = Vec::new();
    let (delta_c, delta_s): (&mut [f32], &mut [f32]) = if has_shift && half > 256 {
        heap_dc.resize(half, 0.0);
        heap_ds.resize(half, 0.0);
        (&mut heap_dc, &mut heap_ds)
    } else {
        (
            &mut stack_dc[..half.min(256)],
            &mut stack_ds[..half.min(256)],
        )
    };
    if has_shift {
        let inv_freq_owned: Vec<f64>;
        let inv_freq = if let Some(f) = inv_freq_opt {
            f
        } else {
            inv_freq_owned = spec.inv_freq_f64();
            &inv_freq_owned
        };
        fill_delta_cs(inv_freq, delta_off, delta_c, delta_s);
    }

    let mut stack_c = [0.0f32; 256];
    let mut stack_s = [0.0f32; 256];
    let mut heap_c = Vec::new();
    let mut heap_s = Vec::new();
    let (dyn_c, dyn_s): (&mut [f32], &mut [f32]) = if has_shift && half > 256 {
        heap_c.resize(half, 0.0);
        heap_s.resize(half, 0.0);
        (&mut heap_c, &mut heap_s)
    } else {
        (&mut stack_c[..half.min(256)], &mut stack_s[..half.min(256)])
    };

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let use_avx2 = inner_contig
        && half >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let use_avx2 = false;

    let num_heads = spec.num_heads();
    for b in 0..d0_len {
        let mut cur_seg = 0usize;
        for t in 0..seq_len {
            let local_t_opt = match (cu, packed) {
                (Some(slice), Some((active_segs, active_tokens))) => {
                    if t >= active_tokens || active_segs == 0 {
                        None
                    } else {
                        while cur_seg < active_segs {
                            let s1 = slice
                                .get_valid(cur_seg + 1, seq_len)
                                .unwrap_or(active_tokens)
                                .min(active_tokens);
                            if t < s1 {
                                break;
                            }
                            cur_seg += 1;
                        }
                        if cur_seg < active_segs {
                            let s0 = slice.get_valid(cur_seg, seq_len).unwrap_or(active_tokens);
                            let s1 = slice
                                .get_valid(cur_seg + 1, seq_len)
                                .unwrap_or(active_tokens)
                                .min(active_tokens);
                            if t >= s0 && t < s1 {
                                Some(t - s0)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
                _ => Some(t),
            };
            if let Some(local_t) = local_t_opt {
                let off = local_t * half;
                let (c_row, s_row): (&[f32], &[f32]) = if has_shift {
                    shift_cs_row(
                        &cos[off..off + half],
                        &sin[off..off + half],
                        delta_c,
                        delta_s,
                        dyn_c,
                        dyn_s,
                    );
                    (dyn_c, dyn_s)
                } else {
                    (&cos[off..off + half], &sin[off..off + half])
                };
                for h in 0..num_heads {
                    let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                    if inner_contig {
                        let ib = in_view.row_base(b, i1, i2) as usize;
                        let ob = out_view.row_base(b, i1, i2) as usize;
                        let x = &src[ib..ib + d3_len];
                        let y = &mut dst[ob..ob + d3_len];
                        if use_avx2 {
                            #[cfg(all(target_arch = "x86_64", not(miri)))]
                            // SAFETY: runtime AVX2+FMA checked above; bounds guaranteed by layout.
                            unsafe {
                                rope_row_f32_avx2(
                                    x, y, c_row, s_row, half, rdim, layout, inverse, accumulate,
                                );
                            }
                        } else {
                            rope_row_f32_scalar(
                                x, y, c_row, s_row, half, rdim, layout, inverse, accumulate,
                            );
                        }
                    } else {
                        let ib = in_view.row_base(b, i1, i2);
                        let ob = out_view.row_base(b, i1, i2);
                        rope_row_f32_strided(
                            src,
                            dst,
                            ib,
                            ob,
                            in_view.strides[3],
                            out_view.strides[3],
                            d3_len,
                            c_row,
                            s_row,
                            half,
                            rdim,
                            layout,
                            inverse,
                            accumulate,
                        );
                    }
                }
            } else if !accumulate {
                // Sentinel-masked padded tail lane: zero out in Overwrite mode.
                for h in 0..num_heads {
                    let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                    if inner_contig {
                        let ob = out_view.row_base(b, i1, i2) as usize;
                        dst[ob..ob + d3_len].fill(0.0);
                    } else {
                        let ob = out_view.row_base(b, i1, i2);
                        let os3 = out_view.strides[3];
                        for k in 0..d3_len {
                            dst[(ob + k as isize * os3) as usize] = 0.0;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn rope_row_f32_scalar(
    x: &[f32],
    y: &mut [f32],
    c_row: &[f32],
    s_row: &[f32],
    half: usize,
    rdim: usize,
    layout: RopeLayout,
    inverse: bool,
    accumulate: bool,
) {
    match layout {
        RopeLayout::HalfSplit => {
            for j in 0..half {
                let x0 = x[j];
                let x1 = x[j + half];
                let c = c_row[j];
                let s = s_row[j];
                let (r0, r1) = if inverse {
                    (x0 * c + x1 * s, -x0 * s + x1 * c)
                } else {
                    (x0 * c - x1 * s, x0 * s + x1 * c)
                };
                if accumulate {
                    y[j] += r0;
                    y[j + half] += r1;
                } else {
                    y[j] = r0;
                    y[j + half] = r1;
                }
            }
        }
        RopeLayout::Interleaved => {
            for j in 0..half {
                let x0 = x[2 * j];
                let x1 = x[2 * j + 1];
                let c = c_row[j];
                let s = s_row[j];
                let (r0, r1) = if inverse {
                    (x0 * c + x1 * s, -x0 * s + x1 * c)
                } else {
                    (x0 * c - x1 * s, x0 * s + x1 * c)
                };
                if accumulate {
                    y[2 * j] += r0;
                    y[2 * j + 1] += r1;
                } else {
                    y[2 * j] = r0;
                    y[2 * j + 1] = r1;
                }
            }
        }
    }
    for j in rdim..x.len() {
        if accumulate {
            y[j] += x[j];
        } else {
            y[j] = x[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn rope_row_f32_strided(
    src: &[f32],
    dst: &mut [f32],
    ib: isize,
    ob: isize,
    is3: isize,
    os3: isize,
    d3_len: usize,
    c_row: &[f32],
    s_row: &[f32],
    half: usize,
    rdim: usize,
    layout: RopeLayout,
    inverse: bool,
    accumulate: bool,
) {
    for j in 0..half {
        let (j0, j1) = match layout {
            RopeLayout::HalfSplit => (j, j + half),
            RopeLayout::Interleaved => (2 * j, 2 * j + 1),
        };
        let x0 = src[(ib + j0 as isize * is3) as usize];
        let x1 = src[(ib + j1 as isize * is3) as usize];
        let c = c_row[j];
        let s = s_row[j];
        let (r0, r1) = if inverse {
            (x0 * c + x1 * s, -x0 * s + x1 * c)
        } else {
            (x0 * c - x1 * s, x0 * s + x1 * c)
        };
        let o0 = (ob + j0 as isize * os3) as usize;
        let o1 = (ob + j1 as isize * os3) as usize;
        if accumulate {
            dst[o0] += r0;
            dst[o1] += r1;
        } else {
            dst[o0] = r0;
            dst[o1] = r1;
        }
    }
    for j in rdim..d3_len {
        let v = src[(ib + j as isize * is3) as usize];
        let o = (ob + j as isize * os3) as usize;
        if accumulate {
            dst[o] += v;
        } else {
            dst[o] = v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rope_u16_cpu<const IS_BF16: bool>(
    spec: &RopeSpec,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: &[f32],
    sin: &[f32],
    inv_freq: &[f64],
    cu: Option<CuSeqlensSlice<'_>>,
    dyn_off: Option<i64>,
    ctrl: Option<&StepControlBlock>,
    src: &[u16],
    dst: &mut [u16],
    inverse: bool,
    accumulate: bool,
) -> Result<()> {
    let dims = spec.shape().dims();
    let (d0_len, d1_len, d2_len, d3_len) = (dims[0], dims[1], dims[2], dims[3]);
    if d0_len == 0 || d1_len == 0 || d2_len == 0 || d3_len == 0 {
        return Ok(());
    }
    let PosMode { packed, delta_off } = resolve_pos_mode(spec, cu, dyn_off, ctrl)?;
    let has_shift = delta_off != 0;
    let half = spec.rotary_dim() / 2;
    let rdim = spec.rotary_dim();
    let seq_axis = spec.seq_axis();
    let layout = spec.layout();
    let inner_contig = in_view.strides[3] == 1 && out_view.strides[3] == 1;
    let seq_len = spec.seq_len();
    let num_heads = spec.num_heads();

    let mut stack_dc = [0.0f32; 256];
    let mut stack_ds = [0.0f32; 256];
    let mut heap_dc = Vec::new();
    let mut heap_ds = Vec::new();
    let (delta_c, delta_s): (&mut [f32], &mut [f32]) = if has_shift && half > 256 {
        heap_dc.resize(half, 0.0);
        heap_ds.resize(half, 0.0);
        (&mut heap_dc, &mut heap_ds)
    } else {
        (
            &mut stack_dc[..half.min(256)],
            &mut stack_ds[..half.min(256)],
        )
    };
    if has_shift {
        fill_delta_cs(inv_freq, delta_off, delta_c, delta_s);
    }

    let mut stack_c = [0.0f32; 256];
    let mut stack_s = [0.0f32; 256];
    let mut heap_c = Vec::new();
    let mut heap_s = Vec::new();
    let (dyn_c, dyn_s): (&mut [f32], &mut [f32]) = if has_shift && half > 256 {
        heap_c.resize(half, 0.0);
        heap_s.resize(half, 0.0);
        (&mut heap_c, &mut heap_s)
    } else {
        (&mut stack_c[..half.min(256)], &mut stack_s[..half.min(256)])
    };

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let use_avx2 = inner_contig
        && half >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && (IS_BF16 || std::arch::is_x86_feature_detected!("f16c"));
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let use_avx2 = false;

    let to_f32 = |u: u16| {
        if IS_BF16 {
            bf16_to_f32(u)
        } else {
            f16_to_f32(u)
        }
    };
    let from_f32 = |v: f32| {
        if IS_BF16 {
            f32_to_bf16(v)
        } else {
            f32_to_f16(v)
        }
    };

    for b in 0..d0_len {
        let mut cur_seg = 0usize;
        for t in 0..seq_len {
            let local_t_opt = match (cu, packed) {
                (Some(slice), Some((active_segs, active_tokens))) => {
                    if t >= active_tokens || active_segs == 0 {
                        None
                    } else {
                        while cur_seg < active_segs {
                            let s1 = slice
                                .get_valid(cur_seg + 1, seq_len)
                                .unwrap_or(active_tokens)
                                .min(active_tokens);
                            if t < s1 {
                                break;
                            }
                            cur_seg += 1;
                        }
                        if cur_seg < active_segs {
                            let s0 = slice.get_valid(cur_seg, seq_len).unwrap_or(active_tokens);
                            let s1 = slice
                                .get_valid(cur_seg + 1, seq_len)
                                .unwrap_or(active_tokens)
                                .min(active_tokens);
                            if t >= s0 && t < s1 {
                                Some(t - s0)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
                _ => Some(t),
            };
            if let Some(local_t) = local_t_opt {
                let off = local_t * half;
                let (c_row, s_row): (&[f32], &[f32]) = if has_shift {
                    shift_cs_row(
                        &cos[off..off + half],
                        &sin[off..off + half],
                        delta_c,
                        delta_s,
                        dyn_c,
                        dyn_s,
                    );
                    (dyn_c, dyn_s)
                } else {
                    (&cos[off..off + half], &sin[off..off + half])
                };
                for h in 0..num_heads {
                    let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                    if inner_contig {
                        let ib = in_view.row_base(b, i1, i2) as usize;
                        let ob = out_view.row_base(b, i1, i2) as usize;
                        let x = &src[ib..ib + d3_len];
                        let y = &mut dst[ob..ob + d3_len];
                        if use_avx2 {
                            #[cfg(all(target_arch = "x86_64", not(miri)))]
                            // SAFETY: runtime CPUID verified AVX2+FMA (+ F16C for F16); bounds valid.
                            unsafe {
                                if IS_BF16 {
                                    rope_row_bf16_avx2(
                                        x, y, c_row, s_row, half, rdim, layout, inverse, accumulate,
                                    );
                                } else {
                                    rope_row_f16_avx2(
                                        x, y, c_row, s_row, half, rdim, layout, inverse, accumulate,
                                    );
                                }
                            }
                        } else {
                            for j in 0..half {
                                let (j0, j1) = match layout {
                                    RopeLayout::HalfSplit => (j, j + half),
                                    RopeLayout::Interleaved => (2 * j, 2 * j + 1),
                                };
                                let x0 = to_f32(x[j0]);
                                let x1 = to_f32(x[j1]);
                                let c = c_row[j];
                                let s = s_row[j];
                                let (r0, r1) = if inverse {
                                    (x0 * c + x1 * s, -x0 * s + x1 * c)
                                } else {
                                    (x0 * c - x1 * s, x0 * s + x1 * c)
                                };
                                if accumulate {
                                    y[j0] = from_f32(to_f32(y[j0]) + r0);
                                    y[j1] = from_f32(to_f32(y[j1]) + r1);
                                } else {
                                    y[j0] = from_f32(r0);
                                    y[j1] = from_f32(r1);
                                }
                            }
                            for j in rdim..d3_len {
                                if accumulate {
                                    y[j] = from_f32(to_f32(y[j]) + to_f32(x[j]));
                                } else {
                                    y[j] = x[j];
                                }
                            }
                        }
                    } else {
                        let ib = in_view.row_base(b, i1, i2);
                        let ob = out_view.row_base(b, i1, i2);
                        let is3 = in_view.strides[3];
                        let os3 = out_view.strides[3];
                        for j in 0..half {
                            let (j0, j1) = match layout {
                                RopeLayout::HalfSplit => (j, j + half),
                                RopeLayout::Interleaved => (2 * j, 2 * j + 1),
                            };
                            let x0 = to_f32(src[(ib + j0 as isize * is3) as usize]);
                            let x1 = to_f32(src[(ib + j1 as isize * is3) as usize]);
                            let c = c_row[j];
                            let s = s_row[j];
                            let (r0, r1) = if inverse {
                                (x0 * c + x1 * s, -x0 * s + x1 * c)
                            } else {
                                (x0 * c - x1 * s, x0 * s + x1 * c)
                            };
                            let o0 = (ob + j0 as isize * os3) as usize;
                            let o1 = (ob + j1 as isize * os3) as usize;
                            if accumulate {
                                dst[o0] = from_f32(to_f32(dst[o0]) + r0);
                                dst[o1] = from_f32(to_f32(dst[o1]) + r1);
                            } else {
                                dst[o0] = from_f32(r0);
                                dst[o1] = from_f32(r1);
                            }
                        }
                        for j in rdim..d3_len {
                            let v = src[(ib + j as isize * is3) as usize];
                            let o = (ob + j as isize * os3) as usize;
                            if accumulate {
                                dst[o] = from_f32(to_f32(dst[o]) + to_f32(v));
                            } else {
                                dst[o] = v;
                            }
                        }
                    }
                }
            } else if !accumulate {
                for h in 0..num_heads {
                    let (i1, i2) = if seq_axis == 2 { (h, t) } else { (t, h) };
                    if inner_contig {
                        let ob = out_view.row_base(b, i1, i2) as usize;
                        dst[ob..ob + d3_len].fill(0);
                    } else {
                        let ob = out_view.row_base(b, i1, i2);
                        let os3 = out_view.strides[3];
                        for k in 0..d3_len {
                            dst[(ob + k as isize * os3) as usize] = 0;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn deinterleave_8pairs(
    a: std::arch::x86_64::__m256,
    b: std::arch::x86_64::__m256,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // a = [x0, x1, x2, x3 | x4, x5, x6, x7], b = [x8, x9, x10, x11 | x12, x13, x14, x15]
    let ev = _mm256_shuffle_ps::<0x88>(a, b); // [x0, x2, x8, x10 | x4, x6, x12, x14]
    let od = _mm256_shuffle_ps::<0xDD>(a, b); // [x1, x3, x9, x11 | x5, x7, x13, x15]
    // Permute 64-bit lanes [0, 2, 1, 3] = 0xD8 -> [x0, x2, x4, x6 | x8, x10, x12, x14]
    let even = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(ev)));
    let odd = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(od)));
    (even, odd)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn reinterleave_8pairs(
    even: std::arch::x86_64::__m256,
    odd: std::arch::x86_64::__m256,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // even = [r0, r2, r4, r6 | r8, r10, r12, r14], odd = [r1, r3, r5, r7 | r9, r11, r13, r15]
    let lo = _mm256_unpacklo_ps(even, odd); // [r0, r1, r2, r3 | r8, r9, r10, r11]
    let hi = _mm256_unpackhi_ps(even, odd); // [r4, r5, r6, r7 | r12, r13, r14, r15]
    let out0 = _mm256_permute2f128_ps::<0x20>(lo, hi); // [r0..r3 | r4..r7]
    let out1 = _mm256_permute2f128_ps::<0x31>(lo, hi); // [r8..r11 | r12..r15]
    (out0, out1)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_bf16x8_as_f32(ptr: *const u16) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // SAFETY: caller verified 8 readable u16s at `ptr`.
    unsafe {
        let u16s = _mm_loadu_si128(ptr.cast());
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(u16s)))
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn store_f32x8_as_bf16(ptr: *mut u16, v: std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // Exact IEEE RNE f32 -> bf16 with quiet-NaN preservation.
    let bits = _mm256_castps_si256(v);
    let abs_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7FFF_FFFF));
    let is_nan = _mm256_cmpgt_epi32(abs_bits, _mm256_set1_epi32(0x7F80_0000));
    let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    let rounded = _mm256_srli_epi32::<16>(_mm256_add_epi32(bits, bias));
    let qnan = _mm256_or_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(0x0040));
    let res32 = _mm256_blendv_epi8(rounded, qnan, is_nan);
    // Pack 8x u32 (in low 16 bits) into 8x u16 in lower 128-bit lane.
    let lo = _mm256_castsi256_si128(res32);
    let hi = _mm256_extracti128_si256::<1>(res32);
    let packed = _mm_packus_epi32(lo, hi);
    // SAFETY: caller verified 8 writable u16s at `ptr`.
    unsafe { _mm_storeu_si128(ptr.cast(), packed) };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_row_f32_avx2(
    x: &[f32],
    y: &mut [f32],
    c_row: &[f32],
    s_row: &[f32],
    half: usize,
    rdim: usize,
    layout: RopeLayout,
    inverse: bool,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let half8 = half & !7;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();
    // SAFETY: slice bounds guaranteed by caller.
    unsafe {
        match layout {
            RopeLayout::HalfSplit => {
                let mut j = 0;
                while j < half8 {
                    let vx0 = _mm256_loadu_ps(x_ptr.add(j));
                    let vx1 = _mm256_loadu_ps(x_ptr.add(j + half));
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (vr0, vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    if accumulate {
                        _mm256_storeu_ps(
                            y_ptr.add(j),
                            _mm256_add_ps(_mm256_loadu_ps(y_ptr.add(j)), vr0),
                        );
                        _mm256_storeu_ps(
                            y_ptr.add(j + half),
                            _mm256_add_ps(_mm256_loadu_ps(y_ptr.add(j + half)), vr1),
                        );
                    } else {
                        _mm256_storeu_ps(y_ptr.add(j), vr0);
                        _mm256_storeu_ps(y_ptr.add(j + half), vr1);
                    }
                    j += 8;
                }
                while j < half {
                    let x0 = *x_ptr.add(j);
                    let x1 = *x_ptr.add(j + half);
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(j) += r0;
                        *y_ptr.add(j + half) += r1;
                    } else {
                        *y_ptr.add(j) = r0;
                        *y_ptr.add(j + half) = r1;
                    }
                    j += 1;
                }
            }
            RopeLayout::Interleaved => {
                let mut j = 0;
                while j < half8 {
                    let va = _mm256_loadu_ps(x_ptr.add(2 * j));
                    let vb = _mm256_loadu_ps(x_ptr.add(2 * j + 8));
                    let (vx0, vx1) = deinterleave_8pairs(va, vb);
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (vr0, vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    let (out0, out1) = reinterleave_8pairs(vr0, vr1);
                    if accumulate {
                        _mm256_storeu_ps(
                            y_ptr.add(2 * j),
                            _mm256_add_ps(_mm256_loadu_ps(y_ptr.add(2 * j)), out0),
                        );
                        _mm256_storeu_ps(
                            y_ptr.add(2 * j + 8),
                            _mm256_add_ps(_mm256_loadu_ps(y_ptr.add(2 * j + 8)), out1),
                        );
                    } else {
                        _mm256_storeu_ps(y_ptr.add(2 * j), out0);
                        _mm256_storeu_ps(y_ptr.add(2 * j + 8), out1);
                    }
                    j += 8;
                }
                while j < half {
                    let x0 = *x_ptr.add(2 * j);
                    let x1 = *x_ptr.add(2 * j + 1);
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(2 * j) += r0;
                        *y_ptr.add(2 * j + 1) += r1;
                    } else {
                        *y_ptr.add(2 * j) = r0;
                        *y_ptr.add(2 * j + 1) = r1;
                    }
                    j += 1;
                }
            }
        }
        for k in rdim..x.len() {
            let v = *x_ptr.add(k);
            if accumulate {
                *y_ptr.add(k) += v;
            } else {
                *y_ptr.add(k) = v;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_row_bf16_avx2(
    x: &[u16],
    y: &mut [u16],
    c_row: &[f32],
    s_row: &[f32],
    half: usize,
    rdim: usize,
    layout: RopeLayout,
    inverse: bool,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let half8 = half & !7;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();
    // SAFETY: bounds guaranteed by caller.
    unsafe {
        match layout {
            RopeLayout::HalfSplit => {
                let mut j = 0;
                while j < half8 {
                    let vx0 = load_bf16x8_as_f32(x_ptr.add(j));
                    let vx1 = load_bf16x8_as_f32(x_ptr.add(j + half));
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (mut vr0, mut vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    if accumulate {
                        vr0 = _mm256_add_ps(load_bf16x8_as_f32(y_ptr.add(j)), vr0);
                        vr1 = _mm256_add_ps(load_bf16x8_as_f32(y_ptr.add(j + half)), vr1);
                    }
                    store_f32x8_as_bf16(y_ptr.add(j), vr0);
                    store_f32x8_as_bf16(y_ptr.add(j + half), vr1);
                    j += 8;
                }
                while j < half {
                    let x0 = bf16_to_f32(*x_ptr.add(j));
                    let x1 = bf16_to_f32(*x_ptr.add(j + half));
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(j) = f32_to_bf16(bf16_to_f32(*y_ptr.add(j)) + r0);
                        *y_ptr.add(j + half) = f32_to_bf16(bf16_to_f32(*y_ptr.add(j + half)) + r1);
                    } else {
                        *y_ptr.add(j) = f32_to_bf16(r0);
                        *y_ptr.add(j + half) = f32_to_bf16(r1);
                    }
                    j += 1;
                }
            }
            RopeLayout::Interleaved => {
                let mut j = 0;
                while j < half8 {
                    let va = load_bf16x8_as_f32(x_ptr.add(2 * j));
                    let vb = load_bf16x8_as_f32(x_ptr.add(2 * j + 8));
                    let (vx0, vx1) = deinterleave_8pairs(va, vb);
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (vr0, vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    let (mut out0, mut out1) = reinterleave_8pairs(vr0, vr1);
                    if accumulate {
                        out0 = _mm256_add_ps(load_bf16x8_as_f32(y_ptr.add(2 * j)), out0);
                        out1 = _mm256_add_ps(load_bf16x8_as_f32(y_ptr.add(2 * j + 8)), out1);
                    }
                    store_f32x8_as_bf16(y_ptr.add(2 * j), out0);
                    store_f32x8_as_bf16(y_ptr.add(2 * j + 8), out1);
                    j += 8;
                }
                while j < half {
                    let x0 = bf16_to_f32(*x_ptr.add(2 * j));
                    let x1 = bf16_to_f32(*x_ptr.add(2 * j + 1));
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(2 * j) = f32_to_bf16(bf16_to_f32(*y_ptr.add(2 * j)) + r0);
                        *y_ptr.add(2 * j + 1) =
                            f32_to_bf16(bf16_to_f32(*y_ptr.add(2 * j + 1)) + r1);
                    } else {
                        *y_ptr.add(2 * j) = f32_to_bf16(r0);
                        *y_ptr.add(2 * j + 1) = f32_to_bf16(r1);
                    }
                    j += 1;
                }
            }
        }
        for k in rdim..x.len() {
            if accumulate {
                *y_ptr.add(k) =
                    f32_to_bf16(bf16_to_f32(*y_ptr.add(k)) + bf16_to_f32(*x_ptr.add(k)));
            } else {
                *y_ptr.add(k) = *x_ptr.add(k);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_row_f16_avx2(
    x: &[u16],
    y: &mut [u16],
    c_row: &[f32],
    s_row: &[f32],
    half: usize,
    rdim: usize,
    layout: RopeLayout,
    inverse: bool,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let half8 = half & !7;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let c_ptr = c_row.as_ptr();
    let s_ptr = s_row.as_ptr();
    // SAFETY: bounds guaranteed by caller; f16c checked at runtime.
    unsafe {
        match layout {
            RopeLayout::HalfSplit => {
                let mut j = 0;
                while j < half8 {
                    let vx0 = _mm256_cvtph_ps(_mm_loadu_si128(x_ptr.add(j).cast()));
                    let vx1 = _mm256_cvtph_ps(_mm_loadu_si128(x_ptr.add(j + half).cast()));
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (mut vr0, mut vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    if accumulate {
                        vr0 = _mm256_add_ps(
                            _mm256_cvtph_ps(_mm_loadu_si128(y_ptr.add(j).cast())),
                            vr0,
                        );
                        vr1 = _mm256_add_ps(
                            _mm256_cvtph_ps(_mm_loadu_si128(y_ptr.add(j + half).cast())),
                            vr1,
                        );
                    }
                    _mm_storeu_si128(
                        y_ptr.add(j).cast(),
                        _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vr0),
                    );
                    _mm_storeu_si128(
                        y_ptr.add(j + half).cast(),
                        _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vr1),
                    );
                    j += 8;
                }
                while j < half {
                    let x0 = f16_to_f32(*x_ptr.add(j));
                    let x1 = f16_to_f32(*x_ptr.add(j + half));
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(j) = f32_to_f16(f16_to_f32(*y_ptr.add(j)) + r0);
                        *y_ptr.add(j + half) = f32_to_f16(f16_to_f32(*y_ptr.add(j + half)) + r1);
                    } else {
                        *y_ptr.add(j) = f32_to_f16(r0);
                        *y_ptr.add(j + half) = f32_to_f16(r1);
                    }
                    j += 1;
                }
            }
            RopeLayout::Interleaved => {
                let mut j = 0;
                while j < half8 {
                    let va = _mm256_cvtph_ps(_mm_loadu_si128(x_ptr.add(2 * j).cast()));
                    let vb = _mm256_cvtph_ps(_mm_loadu_si128(x_ptr.add(2 * j + 8).cast()));
                    let (vx0, vx1) = deinterleave_8pairs(va, vb);
                    let vc = _mm256_loadu_ps(c_ptr.add(j));
                    let vs = _mm256_loadu_ps(s_ptr.add(j));
                    let (vr0, vr1) = if inverse {
                        (
                            _mm256_fmadd_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmsub_ps(vx1, vc, _mm256_mul_ps(vx0, vs)),
                        )
                    } else {
                        (
                            _mm256_fmsub_ps(vx0, vc, _mm256_mul_ps(vx1, vs)),
                            _mm256_fmadd_ps(vx0, vs, _mm256_mul_ps(vx1, vc)),
                        )
                    };
                    let (mut out0, mut out1) = reinterleave_8pairs(vr0, vr1);
                    if accumulate {
                        out0 = _mm256_add_ps(
                            _mm256_cvtph_ps(_mm_loadu_si128(y_ptr.add(2 * j).cast())),
                            out0,
                        );
                        out1 = _mm256_add_ps(
                            _mm256_cvtph_ps(_mm_loadu_si128(y_ptr.add(2 * j + 8).cast())),
                            out1,
                        );
                    }
                    _mm_storeu_si128(
                        y_ptr.add(2 * j).cast(),
                        _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(out0),
                    );
                    _mm_storeu_si128(
                        y_ptr.add(2 * j + 8).cast(),
                        _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(out1),
                    );
                    j += 8;
                }
                while j < half {
                    let x0 = f16_to_f32(*x_ptr.add(2 * j));
                    let x1 = f16_to_f32(*x_ptr.add(2 * j + 1));
                    let c = *c_ptr.add(j);
                    let s = *s_ptr.add(j);
                    let (r0, r1) = if inverse {
                        (x0 * c + x1 * s, -x0 * s + x1 * c)
                    } else {
                        (x0 * c - x1 * s, x0 * s + x1 * c)
                    };
                    if accumulate {
                        *y_ptr.add(2 * j) = f32_to_f16(f16_to_f32(*y_ptr.add(2 * j)) + r0);
                        *y_ptr.add(2 * j + 1) = f32_to_f16(f16_to_f32(*y_ptr.add(2 * j + 1)) + r1);
                    } else {
                        *y_ptr.add(2 * j) = f32_to_f16(r0);
                        *y_ptr.add(2 * j + 1) = f32_to_f16(r1);
                    }
                    j += 1;
                }
            }
        }
        for k in rdim..x.len() {
            if accumulate {
                *y_ptr.add(k) = f32_to_f16(f16_to_f32(*y_ptr.add(k)) + f16_to_f32(*x_ptr.add(k)));
            } else {
                *y_ptr.add(k) = *x_ptr.add(k);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_rope_f32_halfsplit_avx2(
    dims: &[usize],
    seq_axis: usize,
    half: usize,
    rdim: usize,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: &[f32],
    sin: &[f32],
    src: &[f32],
    dst: &mut [f32],
    inverse: bool,
    accumulate: bool,
) {
    let (d0_len, d1_len, d2_len, d3_len) = (dims[0], dims[1], dims[2], dims[3]);
    for i0 in 0..d0_len {
        for i1 in 0..d1_len {
            for i2 in 0..d2_len {
                let t = if seq_axis == 2 { i2 } else { i1 };
                let off = t * half;
                let ib = in_view.row_base(i0, i1, i2) as usize;
                let ob = out_view.row_base(i0, i1, i2) as usize;
                // SAFETY: caller verified AVX2+FMA and slice bounds.
                unsafe {
                    rope_row_f32_avx2(
                        &src[ib..ib + d3_len],
                        &mut dst[ob..ob + d3_len],
                        &cos[off..off + half],
                        &sin[off..off + half],
                        half,
                        rdim,
                        RopeLayout::HalfSplit,
                        inverse,
                        accumulate,
                    );
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_rope_f32_interleaved_avx2(
    dims: &[usize],
    seq_axis: usize,
    half: usize,
    rdim: usize,
    in_view: RopeView4,
    out_view: RopeView4,
    cos: &[f32],
    sin: &[f32],
    src: &[f32],
    dst: &mut [f32],
    inverse: bool,
    accumulate: bool,
) {
    let (d0_len, d1_len, d2_len, d3_len) = (dims[0], dims[1], dims[2], dims[3]);
    for i0 in 0..d0_len {
        for i1 in 0..d1_len {
            for i2 in 0..d2_len {
                let t = if seq_axis == 2 { i2 } else { i1 };
                let off = t * half;
                let ib = in_view.row_base(i0, i1, i2) as usize;
                let ob = out_view.row_base(i0, i1, i2) as usize;
                // SAFETY: caller verified AVX2+FMA and slice bounds.
                unsafe {
                    rope_row_f32_avx2(
                        &src[ib..ib + d3_len],
                        &mut dst[ob..ob + d3_len],
                        &cos[off..off + half],
                        &sin[off..off + half],
                        half,
                        rdim,
                        RopeLayout::Interleaved,
                        inverse,
                        accumulate,
                    );
                }
            }
        }
    }
}
