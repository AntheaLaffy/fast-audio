//! Typed CPU execution (real and complex arithmetic, auxiliary inputs) over the shared autograd `Core`.
//!
//! `F32` subgraphs run directly through native `Host` plans with zero cast overhead;
//! explicit `Cast` nodes execute `cpu::CastPlan`/`CastBackward` with zero saved activations;
//! `Bf16`/`F16` compute nodes use preallocated FP32 conversion scratch with exact FP32
//! accumulation and zero hot-path allocations.

use super::{
    Binding, Operation, PrepareOptions, Program, Seed,
    backend::{Backend, PlanMemory, Read, Write},
    engine::{Core, PeepholeEdge, PeepholeRewrite},
    host::{Backward as F32Backward, Forward as F32Forward, Host},
};
#[cfg(all(feature = "onednn", feature = "mkl"))]
use crate::Bf16View;
#[cfg(all(feature = "onednn", feature = "mkl"))]
use crate::onednn::{Bf16Conv1d, Bf16Conv2d, Bf16Matmul, FaOnednnMatmulDesc, TrainConvKind};
use crate::{
    Bf16Tensor, BinaryOp, CastSpec, Complex64, ComplexAbsBackward, ComplexAbsPlan,
    ComplexBinaryBackward, ComplexBinaryPlan, ComplexConjBackward, ComplexConjPlan, DType,
    F16Tensor, GradientMode, Layout, NormKind, NormSpec, Result, Shape, Tensor, TypedTensor,
    TypedView, TypedViewMut, UnaryOp, bf16_to_f32,
    cpu::{self, Cpu},
    error::invalid,
    f16_to_f32, f32_to_bf16, f32_to_f16,
};
use std::{cell::RefCell, rc::Rc, sync::Arc};

pub(crate) struct CpuMaskedSdpaState {
    spec: crate::SdpaSpec,
    dtype: DType,
    qv: crate::sdpa::SdpaView4,
    kv: crate::sdpa::SdpaView4,
    vv: crate::sdpa::SdpaView4,
    launch_operand: Option<usize>,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
    has_dbias: bool,
    lse: Option<Vec<f32>>,
    o_f32: Option<Vec<f32>>,
    dk_cache: Option<(TypedTensor, Layout)>,
    dv_cache: Option<(TypedTensor, Layout)>,
    dbias_cache: Option<(TypedTensor, Layout, usize, usize)>,
}

pub(crate) struct TypedHost {
    pub(crate) host: Host,
    last_masked_sdpa: RefCell<Option<Rc<RefCell<CpuMaskedSdpaState>>>>,
}

impl TypedHost {
    fn new(cpu: Cpu) -> Self {
        Self {
            host: Host(cpu),
            last_masked_sdpa: RefCell::new(None),
        }
    }
    #[cfg(all(feature = "onednn", feature = "mkl"))]
    #[inline]
    fn onednn_threads(&self) -> Option<u16> {
        match self.host.0 {
            Cpu::Mkl { threads } => Some(threads.get()),
            Cpu::Reference => None,
        }
    }
}

pub(crate) struct PromotedForward {
    inner: F32Forward,
    input_casts: [Option<cpu::CastPlan>; 4],
    input_bufs: [Option<Tensor>; 4],
    input_layouts: [Option<Layout>; 4],
    out_buf: Tensor,
    out_layout: Layout,
    out_cast: cpu::CastPlan,
}

pub(crate) struct ComplexProjection {
    view: Layout,
    upstream: Layout,
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
pub(crate) enum OneDnnBf16Conv {
    Conv1d(Bf16Conv1d),
    Conv2d(Bf16Conv2d),
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
impl OneDnnBf16Conv {
    fn workspace_bytes(&self) -> usize {
        match self {
            Self::Conv1d(p) => p.workspace_bytes(),
            Self::Conv2d(p) => p.workspace_bytes(),
        }
    }

    fn run(
        &mut self,
        a: &Bf16Tensor,
        b: &Bf16Tensor,
        bias: Option<&Bf16Tensor>,
        out: &mut Bf16Tensor,
    ) -> Result<()> {
        match self {
            Self::Conv1d(p) => p.run(a, b, bias, out),
            Self::Conv2d(p) => p.run(a, b, bias, out),
        }
    }
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
pub(crate) struct OneDnnBf16ConvForward {
    conv: OneDnnBf16Conv,
    has_bias: bool,
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
pub(crate) struct OneDnnBf16ConvBackward {
    conv: OneDnnBf16Conv,
    deps: [bool; 4],
    operand: usize,
    acc_scratch: Bf16Tensor,
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
pub(crate) struct OneDnnBf16MatmulBackward {
    plan_ow: Bf16Matmul,
    plan_acc: Bf16Matmul,
    deps: [bool; 4],
    operand: usize,
    perm_layout: Layout,
    expected_dep: Layout,
    expected_up: Layout,
    expected_out: Layout,
}

pub(crate) enum TypedForward {
    DirectF32(F32Forward),
    Cast(Box<cpu::CastPlan>),
    ComplexConj(Box<ComplexConjPlan>),
    ComplexBinary(Box<ComplexBinaryPlan>),
    ComplexAbs(Box<ComplexAbsPlan>),
    Embedding(Box<cpu::EmbeddingPlan>),
    IndexSelect(Box<cpu::IndexSelectPlan>),
    Gather(Box<cpu::GatherPlan>),
    ScatterAdd(Box<cpu::ScatterAddPlan>),
    TypedRope(Box<cpu::TypedRopePlan>),
    MaskedSdpa {
        plan: Box<cpu::MaskedSdpaPlan>,
        state: Rc<RefCell<CpuMaskedSdpaState>>,
    },
    Norm16 {
        spec: NormSpec,
        dtype: DType,
    },
    HalfUnary {
        op: UnaryOp,
        dtype: DType,
    },
    HalfBinary {
        op: BinaryOp,
        dtype: DType,
    },
    HalfSquareF32 {
        dtype: DType,
    },
    HalfSquareReduce {
        dtype: DType,
        mean: bool,
    },
    NoOp,
    #[cfg(all(feature = "onednn", feature = "mkl"))]
    OneDnnBf16Matmul(Box<Bf16Matmul>),
    #[cfg(all(feature = "onednn", feature = "mkl"))]
    OneDnnBf16Conv(Box<OneDnnBf16ConvForward>),
    Promoted(Box<PromotedForward>),
}

pub(crate) struct PromotedBackward {
    inner: F32Backward,
    deps: [bool; 4],
    input_casts: [Option<cpu::CastPlan>; 4],
    input_bufs: [Option<Tensor>; 4],
    input_layouts: [Option<Layout>; 4],
    upstream_cast: Option<cpu::CastPlan>,
    upstream_buf: Option<Tensor>,
    upstream_layout: Layout,
    out_buf: Tensor,
    out_layout: Layout,
    out_cast: cpu::CastBackward,
}

pub(crate) enum TypedBackward {
    DirectF32(F32Backward),
    Cast(Box<cpu::CastBackward>),
    ComplexConj(Box<ComplexConjBackward>),
    ComplexBinary(Box<ComplexBinaryBackward>),
    ComplexAbs(Box<ComplexAbsBackward>),
    Embedding(Box<cpu::EmbeddingBackward>),
    IndexSelect(Box<cpu::IndexSelectBackward>),
    Gather(Box<cpu::GatherBackward>),
    ScatterAdd(Box<cpu::ScatterAddBackward>),
    TypedRope(Box<cpu::TypedRopeBackward>),
    MaskedSdpa {
        state: Rc<RefCell<CpuMaskedSdpaState>>,
        operand: usize,
        dyv: crate::sdpa::SdpaView4,
        outv: Option<crate::sdpa::SdpaView4>,
        bias_dims: Option<(usize, usize)>,
        cache_copy: Option<Box<cpu::CastBackward>>,
    },
    Norm16 {
        spec: NormSpec,
        dtype: DType,
    },
    HalfUnary {
        op: UnaryOp,
        dtype: DType,
    },
    HalfBinary {
        op: BinaryOp,
        operand: usize,
        dtype: DType,
    },
    HalfSquareF32 {
        dtype: DType,
    },
    HalfSquareReduce {
        dtype: DType,
        mean: bool,
    },
    #[cfg(all(feature = "onednn", feature = "mkl"))]
    OneDnnBf16Matmul(Box<OneDnnBf16MatmulBackward>),
    #[cfg(all(feature = "onednn", feature = "mkl"))]
    OneDnnBf16Conv(Box<OneDnnBf16ConvBackward>),
    Promoted(Box<PromotedBackward>),
}

pub(crate) struct PromotedProjection {
    inner: cpu::ViewBackward,
    upstream_cast: cpu::CastPlan,
    upstream_buf: Tensor,
    upstream_layout: Layout,
    out_buf: Tensor,
    out_layout: Layout,
    out_cast: cpu::CastBackward,
}

pub(crate) enum TypedProjection {
    DirectF32(Box<cpu::ViewBackward>),
    DirectCopy16 { len: usize, dtype: DType },
    Complex64(ComplexProjection),
    Promoted(Box<PromotedProjection>),
}

fn f32_read<'a>(entry: Option<Read<'a, TypedTensor>>) -> Result<Option<Read<'a, Tensor>>> {
    match entry {
        None => Ok(None),
        Some((t, l)) => Ok(Some((t.as_f32()?, l))),
    }
}

fn resolve_f32<'a>(
    input: Option<Read<'a, TypedTensor>>,
    buf: &'a Option<Tensor>,
    layout: &'a Option<Layout>,
) -> Result<Option<Read<'a, Tensor>>> {
    if let Some(b) = buf {
        Ok(Some((b, layout.as_ref().unwrap())))
    } else if let Some((t, l)) = input {
        Ok(Some((t.as_f32()?, l)))
    } else {
        Ok(None)
    }
}

fn u16_bits(t: &TypedTensor) -> Result<&[u16]> {
    match t {
        TypedTensor::Bf16(x) => Ok(x.bits()),
        TypedTensor::F16(x) => Ok(x.bits()),
        _ => Err(invalid("expected 16-bit typed tensor")),
    }
}

fn half_input((tensor, layout): Read<'_, TypedTensor>) -> Result<&[u16]> {
    let start = layout.offset();
    Ok(&u16_bits(tensor)?[start..start + layout.shape().len()])
}

fn u16_bits_mut(t: &mut TypedTensor) -> Result<&mut [u16]> {
    match t {
        TypedTensor::Bf16(x) => Ok(x.bits_mut()),
        TypedTensor::F16(x) => Ok(x.bits_mut()),
        _ => Err(invalid("expected 16-bit typed tensor")),
    }
}

type HalfCodec = (fn(u16) -> f32, fn(f32) -> u16);

fn norm16_forward_dense(
    spec: &NormSpec,
    dtype: DType,
    x: &TypedTensor,
    y: &mut TypedTensor,
) -> Result<()> {
    x.shape().expect(spec.shape().dims())?;
    y.shape().expect(spec.shape().dims())?;
    let (to_f32, from_f32): HalfCodec = match dtype {
        DType::Bf16 => (bf16_to_f32, f32_to_bf16),
        DType::F16 => (f16_to_f32, f32_to_f16),
        _ => return Err(invalid("Norm16 expects Bf16 or F16")),
    };
    let groups = spec.groups();
    let d = spec.inner_len();
    if groups == 0 || d == 0 {
        return Ok(());
    }
    let inv_d = 1.0f32 / d as f32;
    let eps = spec.eps();
    let x_bits = u16_bits(x)?;
    let y_bits = u16_bits_mut(y)?;
    for g in 0..groups {
        let base = g * d;
        let xs = &x_bits[base..base + d];
        let ys = &mut y_bits[base..base + d];
        match spec.kind() {
            NormKind::LayerNorm => {
                let mut sum = 0.0f32;
                for &b in xs {
                    sum += to_f32(b);
                }
                let mean = sum * inv_d;
                let mut var_sum = 0.0f32;
                for &b in xs {
                    let diff = to_f32(b) - mean;
                    var_sum += diff * diff;
                }
                let rstd = 1.0f32 / (var_sum * inv_d + eps).sqrt();
                for (yo, &xb) in ys.iter_mut().zip(xs) {
                    *yo = from_f32((to_f32(xb) - mean) * rstd);
                }
            }
            NormKind::RmsNorm => {
                let mut sq_sum = 0.0f32;
                for &b in xs {
                    let v = to_f32(b);
                    sq_sum += v * v;
                }
                let rstd = 1.0f32 / (sq_sum * inv_d + eps).sqrt();
                for (yo, &xb) in ys.iter_mut().zip(xs) {
                    *yo = from_f32(to_f32(xb) * rstd);
                }
            }
        }
    }
    Ok(())
}

fn norm16_backward_dense(
    spec: &NormSpec,
    dtype: DType,
    x: &TypedTensor,
    dy: &TypedTensor,
    dx: &mut TypedTensor,
    mode: GradientMode,
) -> Result<()> {
    x.shape().expect(spec.shape().dims())?;
    dy.shape().expect(spec.shape().dims())?;
    dx.shape().expect(spec.shape().dims())?;
    let (to_f32, from_f32): HalfCodec = match dtype {
        DType::Bf16 => (bf16_to_f32, f32_to_bf16),
        DType::F16 => (f16_to_f32, f32_to_f16),
        _ => return Err(invalid("Norm16 expects Bf16 or F16")),
    };
    let groups = spec.groups();
    let d = spec.inner_len();
    if groups == 0 || d == 0 {
        return Ok(());
    }
    let inv_d = 1.0f32 / d as f32;
    let eps = spec.eps();
    let accumulate = mode == GradientMode::Accumulate;
    let x_bits = u16_bits(x)?;
    let dy_bits = u16_bits(dy)?;
    let dx_bits = u16_bits_mut(dx)?;
    for g in 0..groups {
        let base = g * d;
        let xs = &x_bits[base..base + d];
        let dys = &dy_bits[base..base + d];
        let dxs = &mut dx_bits[base..base + d];
        match spec.kind() {
            NormKind::LayerNorm => {
                let mut sum = 0.0f32;
                for &b in xs {
                    sum += to_f32(b);
                }
                let mean = sum * inv_d;
                let mut var_sum = 0.0f32;
                for &b in xs {
                    let diff = to_f32(b) - mean;
                    var_sum += diff * diff;
                }
                let rstd = 1.0f32 / (var_sum * inv_d + eps).sqrt();
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for (&xb, &dyb) in xs.iter().zip(dys) {
                    let dyv = to_f32(dyb);
                    let norm = (to_f32(xb) - mean) * rstd;
                    s1 += dyv;
                    s2 += dyv * norm;
                }
                s1 *= inv_d;
                s2 *= inv_d;
                for ((dxo, &xb), &dyb) in dxs.iter_mut().zip(xs).zip(dys) {
                    let norm = (to_f32(xb) - mean) * rstd;
                    let grad = rstd * (to_f32(dyb) - s1 - norm * s2);
                    *dxo = if accumulate {
                        from_f32(to_f32(*dxo) + grad)
                    } else {
                        from_f32(grad)
                    };
                }
            }
            NormKind::RmsNorm => {
                let mut sq_sum = 0.0f32;
                for &b in xs {
                    let v = to_f32(b);
                    sq_sum += v * v;
                }
                let rstd = 1.0f32 / (sq_sum * inv_d + eps).sqrt();
                let mut s2 = 0.0f32;
                for (&xb, &dyb) in xs.iter().zip(dys) {
                    s2 += to_f32(dyb) * (to_f32(xb) * rstd);
                }
                s2 *= inv_d;
                for ((dxo, &xb), &dyb) in dxs.iter_mut().zip(xs).zip(dys) {
                    let norm = to_f32(xb) * rstd;
                    let grad = rstd * (to_f32(dyb) - norm * s2);
                    *dxo = if accumulate {
                        from_f32(to_f32(*dxo) + grad)
                    } else {
                        from_f32(grad)
                    };
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
fn transpose_last2(layout: &Layout) -> Result<Layout> {
    let rank = layout.shape().dims().len();
    if rank < 2 {
        return Err(invalid("transpose_last2 requires rank >= 2"));
    }
    let mut axes: Vec<usize> = (0..rank).collect();
    axes.swap(rank - 2, rank - 1);
    layout.permute(&axes)
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
fn try_onednn_bf16_forward(
    op: &Operation,
    inputs: [Option<(&Layout, DType)>; 4],
    output: (&Layout, DType),
    threads: u16,
) -> Result<Option<TypedForward>> {
    if output.1 != DType::Bf16 || !inputs.iter().flatten().all(|&(_, dt)| dt == DType::Bf16) {
        return Ok(None);
    }
    match op {
        Operation::Matmul | Operation::Bmm(_) => {
            let (Some((al, _)), Some((bl, _))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            let Some(desc) = FaOnednnMatmulDesc::for_layouts(
                al,
                bl,
                output.0,
                DType::Bf16,
                DType::Bf16,
                DType::Bf16,
                false,
                threads,
            )?
            else {
                return Ok(None);
            };
            let Some(plan) = Bf16Matmul::try_new(&desc)? else {
                return Ok(None);
            };
            Ok(Some(TypedForward::OneDnnBf16Matmul(Box::new(plan))))
        }
        Operation::Conv1d(spec) => {
            let (Some((al, _)), Some((bl, _))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if !al.is_contiguous()
                || !bl.is_contiguous()
                || !output.0.is_contiguous()
                || inputs[2].is_some_and(|(cl, _)| !cl.is_contiguous())
            {
                return Ok(None);
            }
            let has_bias = inputs[2].is_some();
            Ok(
                Bf16Conv1d::try_new_conv(spec, TrainConvKind::Forward, has_bias, threads)?.map(
                    |c| {
                        TypedForward::OneDnnBf16Conv(Box::new(OneDnnBf16ConvForward {
                            conv: OneDnnBf16Conv::Conv1d(c),
                            has_bias,
                        }))
                    },
                ),
            )
        }
        Operation::ConvTranspose1d(spec) => {
            let (Some((al, _)), Some((bl, _))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if !al.is_contiguous()
                || !bl.is_contiguous()
                || !output.0.is_contiguous()
                || inputs[2].is_some_and(|(cl, _)| !cl.is_contiguous())
            {
                return Ok(None);
            }
            let has_bias = inputs[2].is_some();
            Ok(
                Bf16Conv1d::try_new_transposed(spec, TrainConvKind::Forward, has_bias, threads)?
                    .map(|c| {
                        TypedForward::OneDnnBf16Conv(Box::new(OneDnnBf16ConvForward {
                            conv: OneDnnBf16Conv::Conv1d(c),
                            has_bias,
                        }))
                    }),
            )
        }
        Operation::Conv2d(spec) | Operation::ConvTranspose2d(spec) => {
            let (Some((al, _)), Some((bl, _))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if !al.is_contiguous()
                || !bl.is_contiguous()
                || !output.0.is_contiguous()
                || inputs[2].is_some_and(|(cl, _)| !cl.is_contiguous())
            {
                return Ok(None);
            }
            let has_bias = inputs[2].is_some();
            Ok(
                Bf16Conv2d::try_new(spec, TrainConvKind::Forward, has_bias, threads)?.map(|c| {
                    TypedForward::OneDnnBf16Conv(Box::new(OneDnnBf16ConvForward {
                        conv: OneDnnBf16Conv::Conv2d(c),
                        has_bias,
                    }))
                }),
            )
        }
        _ => Ok(None),
    }
}

#[cfg(all(feature = "onednn", feature = "mkl"))]
fn try_onednn_bf16_backward(
    op: &Operation,
    operand: usize,
    inputs: [Option<(&Layout, DType)>; 4],
    upstream: (&Layout, DType),
    output: (&Layout, DType),
    threads: u16,
) -> Result<Option<TypedBackward>> {
    if upstream.1 != DType::Bf16 || output.1 != DType::Bf16 {
        return Ok(None);
    }
    match op {
        Operation::Matmul | Operation::Bmm(_) => {
            let (Some((al, adt)), Some((bl, bdt))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if adt != DType::Bf16 || bdt != DType::Bf16 || operand > 1 {
                return Ok(None);
            }
            if let Operation::Bmm(_) = op {
                let target = if operand == 0 { al } else { bl };
                let td = target.shape().dims();
                let ud = upstream.0.shape().dims();
                if td.len() != ud.len() || td[..td.len() - 2] != ud[..ud.len() - 2] {
                    return Ok(None);
                }
            }
            let (deps, expected_dep, perm_layout, left_l, right_l) = if operand == 0 {
                let bt = transpose_last2(bl)?;
                (
                    [false, true, false, false],
                    bl.clone(),
                    bt.clone(),
                    upstream.0.clone(),
                    bt,
                )
            } else {
                let at = transpose_last2(al)?;
                (
                    [true, false, false, false],
                    al.clone(),
                    at.clone(),
                    at,
                    upstream.0.clone(),
                )
            };
            let Some(desc_ow) = FaOnednnMatmulDesc::for_layouts(
                &left_l,
                &right_l,
                output.0,
                DType::Bf16,
                DType::Bf16,
                DType::Bf16,
                false,
                threads,
            )?
            else {
                return Ok(None);
            };
            let Some(desc_acc) = FaOnednnMatmulDesc::for_layouts(
                &left_l,
                &right_l,
                output.0,
                DType::Bf16,
                DType::Bf16,
                DType::Bf16,
                true,
                threads,
            )?
            else {
                return Ok(None);
            };
            let (Some(plan_ow), Some(plan_acc)) = (
                Bf16Matmul::try_new(&desc_ow)?,
                Bf16Matmul::try_new(&desc_acc)?,
            ) else {
                return Ok(None);
            };
            Ok(Some(TypedBackward::OneDnnBf16Matmul(Box::new(
                OneDnnBf16MatmulBackward {
                    plan_ow,
                    plan_acc,
                    deps,
                    operand,
                    perm_layout,
                    expected_dep,
                    expected_up: upstream.0.clone(),
                    expected_out: output.0.clone(),
                },
            ))))
        }
        Operation::Conv1d(spec) => {
            if operand > 1 {
                return Ok(None);
            }
            let (Some((al, adt)), Some((bl, bdt))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if adt != DType::Bf16
                || bdt != DType::Bf16
                || !al.is_contiguous()
                || !bl.is_contiguous()
                || !upstream.0.is_contiguous()
                || !output.0.is_contiguous()
            {
                return Ok(None);
            }
            let (kind, deps) = if operand == 0 {
                (TrainConvKind::BackwardData, [false, true, false, false])
            } else {
                (TrainConvKind::BackwardWeights, [true, false, false, false])
            };
            let Some(conv) = Bf16Conv1d::try_new_conv(spec, kind, false, threads)? else {
                return Ok(None);
            };
            let acc_scratch = Bf16Tensor::zeros(output.0.shape().dims())?;
            Ok(Some(TypedBackward::OneDnnBf16Conv(Box::new(
                OneDnnBf16ConvBackward {
                    conv: OneDnnBf16Conv::Conv1d(conv),
                    deps,
                    operand,
                    acc_scratch,
                },
            ))))
        }
        Operation::ConvTranspose1d(spec) => {
            if operand > 1 {
                return Ok(None);
            }
            let (Some((al, adt)), Some((bl, bdt))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if adt != DType::Bf16
                || bdt != DType::Bf16
                || !al.is_contiguous()
                || !bl.is_contiguous()
                || !upstream.0.is_contiguous()
                || !output.0.is_contiguous()
            {
                return Ok(None);
            }
            let (kind, deps) = if operand == 0 {
                (TrainConvKind::BackwardData, [false, true, false, false])
            } else {
                (TrainConvKind::BackwardWeights, [true, false, false, false])
            };
            let Some(conv) = Bf16Conv1d::try_new_transposed(spec, kind, false, threads)? else {
                return Ok(None);
            };
            let acc_scratch = Bf16Tensor::zeros(output.0.shape().dims())?;
            Ok(Some(TypedBackward::OneDnnBf16Conv(Box::new(
                OneDnnBf16ConvBackward {
                    conv: OneDnnBf16Conv::Conv1d(conv),
                    deps,
                    operand,
                    acc_scratch,
                },
            ))))
        }
        Operation::Conv2d(spec) | Operation::ConvTranspose2d(spec) => {
            if operand > 1 {
                return Ok(None);
            }
            let (Some((al, adt)), Some((bl, bdt))) = (inputs[0], inputs[1]) else {
                return Ok(None);
            };
            if adt != DType::Bf16
                || bdt != DType::Bf16
                || !al.is_contiguous()
                || !bl.is_contiguous()
                || !upstream.0.is_contiguous()
                || !output.0.is_contiguous()
            {
                return Ok(None);
            }
            let (kind, deps) = if operand == 0 {
                (TrainConvKind::BackwardData, [false, true, false, false])
            } else {
                (TrainConvKind::BackwardWeights, [true, false, false, false])
            };
            let Some(conv) = Bf16Conv2d::try_new(spec, kind, false, threads)? else {
                return Ok(None);
            };
            let acc_scratch = Bf16Tensor::zeros(output.0.shape().dims())?;
            Ok(Some(TypedBackward::OneDnnBf16Conv(Box::new(
                OneDnnBf16ConvBackward {
                    conv: OneDnnBf16Conv::Conv2d(conv),
                    deps,
                    operand,
                    acc_scratch,
                },
            ))))
        }
        _ => Ok(None),
    }
}

fn add_mem(mut a: PlanMemory, b: PlanMemory) -> PlanMemory {
    a.workspace = a.workspace.saturating_add(b.workspace);
    a.metadata = a.metadata.saturating_add(b.metadata);
    a.indices = a.indices.saturating_add(b.indices);
    a.shared = a.shared.max(b.shared);
    a
}

impl Backend for TypedHost {
    type Tensor = TypedTensor;
    type Forward = TypedForward;
    type Backward = TypedBackward;
    type Projection = TypedProjection;

    fn check(&self, _: &TypedTensor) -> Result<()> {
        Ok(())
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<TypedTensor> {
        TypedTensor::zeros(dtype, shape.dims())
    }

    fn scalar(&self, value: f32, dtype: DType) -> Result<TypedTensor> {
        match dtype {
            DType::F32 => Ok(TypedTensor::F32(Tensor::from_vec([], vec![value])?)),
            DType::Bf16 => Ok(TypedTensor::Bf16(Bf16Tensor::from_bits(
                [],
                vec![f32_to_bf16(value)],
            )?)),
            DType::F16 => Ok(TypedTensor::F16(F16Tensor::from_bits(
                [],
                vec![f32_to_f16(value)],
            )?)),
            _ => Err(invalid("scalar requires a floating-point dtype")),
        }
    }

    fn clear(&self, tensor: &mut TypedTensor) -> Result<()> {
        match tensor {
            TypedTensor::F32(t) => t.data_mut().fill(0.0),
            TypedTensor::Bf16(t) => t.bits_mut().fill(0),
            TypedTensor::F16(t) => t.bits_mut().fill(0),
            TypedTensor::Complex64(t) => t.data_mut().fill(Complex64::default()),
            _ => return Err(invalid("autograd tensors must use floating-point storage")),
        }
        Ok(())
    }

    fn update(&self, parameter: &mut TypedTensor, gradient: &TypedTensor, rate: f32) -> Result<()> {
        if parameter.shape() != gradient.shape() {
            return Err(invalid("parameter and gradient shapes differ"));
        }
        match (parameter, gradient) {
            (TypedTensor::F32(p), TypedTensor::F32(g)) => {
                for (pv, &gv) in p.data_mut().iter_mut().zip(g.data()) {
                    *pv -= rate * gv;
                }
                Ok(())
            }
            (TypedTensor::Bf16(p), TypedTensor::Bf16(g)) => {
                crate::cast::bf16_sgd_update_cpu(p.bits_mut(), g.bits(), rate);
                Ok(())
            }
            (TypedTensor::F16(p), TypedTensor::F16(g)) => {
                for (pv, &gv) in p.bits_mut().iter_mut().zip(g.bits()) {
                    *pv = f32_to_f16(f16_to_f32(*pv) - rate * f16_to_f32(gv));
                }
                Ok(())
            }
            (TypedTensor::Complex64(p), TypedTensor::Complex64(g)) => {
                for (pv, &gv) in p.data_mut().iter_mut().zip(g.data()) {
                    pv.re -= rate * gv.re;
                    pv.im -= rate * gv.im;
                }
                Ok(())
            }
            _ => Err(invalid("parameter and gradient dtypes differ")),
        }
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn forward_plan(
        &self,
        op: &Operation,
        inputs: [Option<(&Layout, DType)>; 4],
        output: (&Layout, DType),
    ) -> Result<TypedForward> {
        match op {
            Operation::ComplexConj => {
                let (input, dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_conj input is missing"))?;
                if dtype != DType::Complex64 || output.1 != DType::Complex64 {
                    return Err(invalid("complex_conj requires Complex64 input and output"));
                }
                return Ok(TypedForward::ComplexConj(Box::new(ComplexConjPlan::new(
                    input, output.0,
                )?)));
            }
            Operation::ComplexBinary(operation) => {
                let (left, left_dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_binary left input is missing"))?;
                let (right, right_dtype) =
                    inputs[1].ok_or_else(|| invalid("complex_binary right input is missing"))?;
                if left_dtype != DType::Complex64
                    || right_dtype != DType::Complex64
                    || output.1 != DType::Complex64
                {
                    return Err(invalid(
                        "complex_binary requires Complex64 inputs and output",
                    ));
                }
                return Ok(TypedForward::ComplexBinary(Box::new(
                    ComplexBinaryPlan::new(*operation, left, right, output.0)?,
                )));
            }
            Operation::ComplexAbs { eps } => {
                let (input, dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_abs input is missing"))?;
                if dtype != DType::Complex64 || output.1 != DType::F32 {
                    return Err(invalid(
                        "complex_abs requires Complex64 input and F32 output",
                    ));
                }
                return Ok(TypedForward::ComplexAbs(Box::new(ComplexAbsPlan::new(
                    input, output.0, *eps,
                )?)));
            }
            Operation::Embedding(spec) => {
                let (t_l, t_dt) = inputs[0].ok_or_else(|| invalid("embedding table missing"))?;
                let (i_l, i_dt) = inputs[1].ok_or_else(|| invalid("embedding indices missing"))?;
                if !t_l.is_contiguous()
                    || t_l.offset() != 0
                    || !i_l.is_contiguous()
                    || i_l.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("embedding requires contiguous tensors"));
                }
                if !t_dt.is_float() || t_dt != output.1 || !matches!(i_dt, DType::I64 | DType::U32)
                {
                    return Err(invalid("embedding dtype mismatch"));
                }
                return Ok(TypedForward::Embedding(Box::new(cpu::EmbeddingPlan::new(
                    spec.clone(),
                ))));
            }
            Operation::IndexSelect(spec) => {
                let (x_l, x_dt) = inputs[0].ok_or_else(|| invalid("index_select input missing"))?;
                let (i_l, i_dt) =
                    inputs[1].ok_or_else(|| invalid("index_select indices missing"))?;
                if !x_l.is_contiguous()
                    || x_l.offset() != 0
                    || !i_l.is_contiguous()
                    || i_l.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("index_select requires contiguous tensors"));
                }
                if !x_dt.is_float() || x_dt != output.1 || !matches!(i_dt, DType::I64 | DType::U32)
                {
                    return Err(invalid("index_select dtype mismatch"));
                }
                return Ok(TypedForward::IndexSelect(Box::new(
                    cpu::IndexSelectPlan::new(spec.clone())?,
                )));
            }
            Operation::Gather(spec) => {
                let (x_l, x_dt) = inputs[0].ok_or_else(|| invalid("gather input missing"))?;
                let (i_l, i_dt) = inputs[1].ok_or_else(|| invalid("gather indices missing"))?;
                if !x_l.is_contiguous()
                    || x_l.offset() != 0
                    || !i_l.is_contiguous()
                    || i_l.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("gather requires contiguous tensors"));
                }
                if !x_dt.is_float() || x_dt != output.1 || !matches!(i_dt, DType::I64 | DType::U32)
                {
                    return Err(invalid("gather dtype mismatch"));
                }
                return Ok(TypedForward::Gather(Box::new(cpu::GatherPlan::new(
                    spec.clone(),
                ))));
            }
            Operation::ScatterAdd(spec) => {
                let (s_l, s_dt) = inputs[0].ok_or_else(|| invalid("scatter_add src missing"))?;
                let (i_l, i_dt) =
                    inputs[1].ok_or_else(|| invalid("scatter_add indices missing"))?;
                if !s_l.is_contiguous()
                    || s_l.offset() != 0
                    || !i_l.is_contiguous()
                    || i_l.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("scatter_add requires contiguous tensors"));
                }
                if let Some((b_l, b_dt)) = inputs[2] {
                    if !b_l.is_contiguous() || b_l.offset() != 0 {
                        return Err(invalid("scatter_add base must be contiguous"));
                    }
                    if b_dt != output.1 {
                        return Err(invalid("scatter_add base dtype mismatch"));
                    }
                }
                if !s_dt.is_float() || s_dt != output.1 || !matches!(i_dt, DType::I64 | DType::U32)
                {
                    return Err(invalid("scatter_add dtype mismatch"));
                }
                return Ok(TypedForward::ScatterAdd(Box::new(
                    cpu::ScatterAddPlan::new_typed(spec.clone(), output.1),
                )));
            }
            Operation::Rope(spec) => {
                let (x_l, x_dt) = inputs[0].ok_or_else(|| invalid("rope input missing"))?;
                if x_dt != output.1 || !x_dt.is_float() {
                    return Err(invalid(
                        "rope requires matching floating-point input/output",
                    ));
                }
                return Ok(TypedForward::TypedRope(Box::new(cpu::TypedRopePlan::new(
                    spec, x_dt, x_l, output.0,
                )?)));
            }
            Operation::Sdpa(spec) => {
                let (ql, qdt) = inputs[0].ok_or_else(|| invalid("sdpa query missing"))?;
                let (kl, kdt) = inputs[1].ok_or_else(|| invalid("sdpa key missing"))?;
                let (vl, vdt) = inputs[2].ok_or_else(|| invalid("sdpa value missing"))?;
                if !qdt.is_float() || qdt != kdt || qdt != vdt || qdt != output.1 {
                    return Err(invalid("sdpa requires matching float Q/K/V/O dtypes"));
                }
                let plan = cpu::MaskedSdpaPlan::new(*spec, output.1, ql, kl, vl, output.0)?;
                let qv = crate::sdpa::SdpaView4::new(ql, &spec.query_shape(), false)?;
                let kv = crate::sdpa::SdpaView4::new(kl, &spec.kv_shape(), false)?;
                let vv = crate::sdpa::SdpaView4::new(vl, &spec.kv_shape(), false)?;
                let state = Rc::new(RefCell::new(CpuMaskedSdpaState {
                    spec: *spec,
                    dtype: output.1,
                    qv,
                    kv,
                    vv,
                    launch_operand: None,
                    has_dq: false,
                    has_dk: false,
                    has_dv: false,
                    has_dbias: false,
                    lse: None,
                    o_f32: None,
                    dk_cache: None,
                    dv_cache: None,
                    dbias_cache: None,
                }));
                *self.last_masked_sdpa.borrow_mut() = Some(Rc::clone(&state));
                return Ok(TypedForward::MaskedSdpa {
                    plan: Box::new(plan),
                    state,
                });
            }
            _ => {}
        }
        if let Operation::Cast(spec) = op {
            let a = inputs[0].unwrap().0;
            return Ok(TypedForward::Cast(Box::new(cpu::CastPlan::new(
                *spec, a, output.0,
            )?)));
        }
        let all_f32 =
            output.1 == DType::F32 && inputs.iter().flatten().all(|&(_, dt)| dt == DType::F32);
        if all_f32 {
            return Ok(TypedForward::DirectF32(
                self.host.forward_plan(op, inputs, output)?,
            ));
        }
        if let Operation::Norm(spec) = op {
            if matches!(output.1, DType::Bf16 | DType::F16) && output.0.is_contiguous() {
                if let Some((x_layout, dt)) = inputs[0] {
                    if dt == output.1 && x_layout.is_contiguous() {
                        return Ok(TypedForward::Norm16 {
                            spec: spec.clone(),
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        if let Operation::Unary(uop) = op {
            if matches!(uop, UnaryOp::Square | UnaryOp::Neg | UnaryOp::Relu)
                && matches!(output.1, DType::Bf16 | DType::F16)
                && output.0.is_contiguous()
                && output.0.offset() == 0
            {
                if let Some((x_l, dt)) = inputs[0] {
                    if dt == output.1
                        && x_l.is_contiguous()
                        && x_l.offset() == 0
                        && x_l.shape() == output.0.shape()
                    {
                        return Ok(TypedForward::HalfUnary {
                            op: *uop,
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        if let Operation::Binary(bop) = op {
            if matches!(bop, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                && matches!(output.1, DType::Bf16 | DType::F16)
                && output.0.is_contiguous()
                && output.0.offset() == 0
            {
                if let (Some((la, da)), Some((lb, db))) = (inputs[0], inputs[1]) {
                    if da == output.1
                        && db == output.1
                        && la.is_contiguous()
                        && la.offset() == 0
                        && lb.is_contiguous()
                        && lb.offset() == 0
                        && la.shape() == output.0.shape()
                        && lb.shape() == output.0.shape()
                    {
                        return Ok(TypedForward::HalfBinary {
                            op: *bop,
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        #[cfg(all(feature = "onednn", feature = "mkl"))]
        if let Some(threads) = self.onednn_threads() {
            if let Some(plan) = try_onednn_bf16_forward(op, inputs, output, threads)? {
                return Ok(plan);
            }
        }
        let mut input_casts: [Option<cpu::CastPlan>; 4] = [None, None, None, None];
        let mut input_bufs: [Option<Tensor>; 4] = [None, None, None, None];
        let mut input_layouts: [Option<Layout>; 4] = [None, None, None, None];
        for k in 0..4 {
            if let Some((layout, dt)) = inputs[k] {
                if dt == DType::F32 {
                    // Input is already FP32: skip redundant CastPlan and scratch buffer.
                    input_layouts[k] = Some(layout.clone());
                } else {
                    let contig = Layout::contiguous(layout.shape().dims())?;
                    let spec = CastSpec::new(dt, DType::F32)?;
                    input_casts[k] = Some(cpu::CastPlan::new(spec, layout, &contig)?);
                    input_bufs[k] = Some(Tensor::zeros(layout.shape().dims())?);
                    input_layouts[k] = Some(contig);
                }
            }
        }
        let out_layout = Layout::contiguous(output.0.shape().dims())?;
        let out_buf = Tensor::zeros(output.0.shape().dims())?;
        let out_cast =
            cpu::CastPlan::new(CastSpec::new(DType::F32, output.1)?, &out_layout, output.0)?;
        let f32_inputs = [
            input_layouts[0].as_ref().map(|l| (l, DType::F32)),
            input_layouts[1].as_ref().map(|l| (l, DType::F32)),
            input_layouts[2].as_ref().map(|l| (l, DType::F32)),
            input_layouts[3].as_ref().map(|l| (l, DType::F32)),
        ];
        let inner = self
            .host
            .forward_plan(op, f32_inputs, (&out_layout, DType::F32))?;
        Ok(TypedForward::Promoted(Box::new(PromotedForward {
            inner,
            input_casts,
            input_bufs,
            input_layouts,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn backward_plan(
        &self,
        op: &Operation,
        operand: usize,
        inputs: [Option<(&Layout, DType)>; 4],
        upstream: (&Layout, DType),
        output: (&Layout, DType),
    ) -> Result<TypedBackward> {
        match op {
            Operation::ComplexConj => {
                let (_input, input_dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_conj input is missing"))?;
                if input_dtype != DType::Complex64
                    || upstream.1 != DType::Complex64
                    || output.1 != DType::Complex64
                {
                    return Err(invalid("complex_conj gradients require Complex64 storage"));
                }
                return Ok(TypedBackward::ComplexConj(Box::new(
                    ComplexConjBackward::new(upstream.0, output.0)?,
                )));
            }
            Operation::ComplexBinary(operation) => {
                let (left, left_dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_binary left input is missing"))?;
                let (right, right_dtype) =
                    inputs[1].ok_or_else(|| invalid("complex_binary right input is missing"))?;
                if left_dtype != DType::Complex64
                    || right_dtype != DType::Complex64
                    || upstream.1 != DType::Complex64
                    || output.1 != DType::Complex64
                {
                    return Err(invalid(
                        "complex_binary gradients require Complex64 storage",
                    ));
                }
                return Ok(TypedBackward::ComplexBinary(Box::new(
                    ComplexBinaryBackward::new(
                        *operation, operand, left, right, upstream.0, output.0,
                    )?,
                )));
            }
            Operation::ComplexAbs { eps } => {
                let (input, input_dtype) =
                    inputs[0].ok_or_else(|| invalid("complex_abs input is missing"))?;
                if input_dtype != DType::Complex64
                    || upstream.1 != DType::F32
                    || output.1 != DType::Complex64
                {
                    return Err(invalid(
                        "complex_abs gradients require Complex64 input and F32 upstream",
                    ));
                }
                return Ok(TypedBackward::ComplexAbs(Box::new(
                    ComplexAbsBackward::new(input, upstream.0, output.0, *eps)?,
                )));
            }
            Operation::Embedding(spec) => {
                if operand != 0 {
                    return Err(invalid(
                        "embedding only differentiates with respect to table",
                    ));
                }
                if !upstream.0.is_contiguous()
                    || upstream.0.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("embedding backward requires contiguous tensors"));
                }
                return Ok(TypedBackward::Embedding(Box::new(
                    cpu::EmbeddingBackward::new_typed(spec.clone(), output.1),
                )));
            }
            Operation::IndexSelect(spec) => {
                if operand != 0 {
                    return Err(invalid(
                        "index_select only differentiates with respect to input",
                    ));
                }
                if !upstream.0.is_contiguous()
                    || upstream.0.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("index_select backward requires contiguous tensors"));
                }
                return Ok(TypedBackward::IndexSelect(Box::new(
                    cpu::IndexSelectBackward::new_typed(spec.clone(), output.1)?,
                )));
            }
            Operation::Gather(spec) => {
                if operand != 0 {
                    return Err(invalid("gather only differentiates with respect to input"));
                }
                if !upstream.0.is_contiguous()
                    || upstream.0.offset() != 0
                    || !output.0.is_contiguous()
                    || output.0.offset() != 0
                {
                    return Err(invalid("gather backward requires contiguous tensors"));
                }
                return Ok(TypedBackward::Gather(Box::new(
                    cpu::GatherBackward::new_typed(spec.clone(), output.1),
                )));
            }
            Operation::ScatterAdd(spec) => {
                if operand == 0 {
                    if !upstream.0.is_contiguous()
                        || upstream.0.offset() != 0
                        || !output.0.is_contiguous()
                        || output.0.offset() != 0
                    {
                        return Err(invalid("scatter_add backward requires contiguous tensors"));
                    }
                    return Ok(TypedBackward::ScatterAdd(Box::new(
                        cpu::ScatterAddBackward::new(spec.clone()),
                    )));
                }
                if operand == 2 {
                    return Ok(TypedBackward::Cast(Box::new(cpu::CastBackward::new(
                        CastSpec::new(output.1, upstream.1)?,
                        upstream.0,
                        output.0,
                    )?)));
                }
                return Err(invalid("scatter_add indices are not differentiable"));
            }
            Operation::Rope(spec) => {
                if operand != 0 {
                    return Err(invalid("rope auxiliary inputs are not differentiable"));
                }
                if upstream.1 != output.1 || !output.1.is_float() {
                    return Err(invalid(
                        "rope backward requires matching floating-point upstream/output",
                    ));
                }
                return Ok(TypedBackward::TypedRope(Box::new(
                    cpu::TypedRopeBackward::new(
                        spec,
                        output.1,
                        upstream.0,
                        output.0,
                        inputs[1].is_some(),
                        inputs[2].is_some(),
                    )?,
                )));
            }
            Operation::Sdpa(spec) => {
                let state = self
                    .last_masked_sdpa
                    .borrow()
                    .clone()
                    .ok_or_else(|| invalid("masked sdpa backward missing forward state"))?;
                let dyv = crate::sdpa::SdpaView4::new(upstream.0, &spec.query_shape(), false)?;
                let (outv, bias_dims) = match operand {
                    0 => (
                        Some(crate::sdpa::SdpaView4::new(
                            output.0,
                            &spec.query_shape(),
                            true,
                        )?),
                        None,
                    ),
                    1 | 2 => (
                        Some(crate::sdpa::SdpaView4::new(
                            output.0,
                            &spec.kv_shape(),
                            true,
                        )?),
                        None,
                    ),
                    3 => {
                        let crate::SdpaMask::AdditiveBias {
                            mask_batch,
                            mask_heads,
                            ..
                        } = spec.mask()
                        else {
                            return Err(invalid(
                                "sdpa bias backward requires SdpaMask::AdditiveBias",
                            ));
                        };
                        if !output.0.is_contiguous() || output.0.offset() != 0 {
                            return Err(invalid("sdpa dBias output must be contiguous"));
                        }
                        (None, Some((mask_batch, mask_heads)))
                    }
                    _ => return Err(invalid("invalid sdpa backward operand")),
                };
                let cache_copy = {
                    let mut st = state.borrow_mut();
                    let is_launcher = st.launch_operand.is_none();
                    if is_launcher {
                        st.launch_operand = Some(operand);
                        let qs = spec.query_shape();
                        if !qs.is_empty() {
                            let bh = spec.batch() * spec.num_heads();
                            st.lse = Some(vec![f32::NEG_INFINITY; bh * spec.seq_q()]);
                            st.o_f32 = Some(vec![0.0f32; qs.len()]);
                        }
                    }
                    match operand {
                        0 => {
                            st.has_dq = true;
                            None
                        }
                        1 => {
                            st.has_dk = true;
                            if !is_launcher {
                                let kvs = spec.kv_shape();
                                let l = Layout::contiguous(kvs.dims())?;
                                if st.dk_cache.is_none() {
                                    let t = TypedTensor::zeros(output.1, kvs.dims())?;
                                    st.dk_cache = Some((t, l.clone()));
                                }
                                Some(Box::new(cpu::CastBackward::new(
                                    CastSpec::new(output.1, output.1)?,
                                    &l,
                                    output.0,
                                )?))
                            } else {
                                None
                            }
                        }
                        2 => {
                            st.has_dv = true;
                            if !is_launcher {
                                let kvs = spec.kv_shape();
                                let l = Layout::contiguous(kvs.dims())?;
                                if st.dv_cache.is_none() {
                                    let t = TypedTensor::zeros(output.1, kvs.dims())?;
                                    st.dv_cache = Some((t, l.clone()));
                                }
                                Some(Box::new(cpu::CastBackward::new(
                                    CastSpec::new(output.1, output.1)?,
                                    &l,
                                    output.0,
                                )?))
                            } else {
                                None
                            }
                        }
                        3 => {
                            st.has_dbias = true;
                            if !is_launcher {
                                let (mb, mh) = bias_dims.unwrap();
                                let l = Layout::contiguous(output.0.shape().dims())?;
                                if st.dbias_cache.is_none() {
                                    let t = TypedTensor::zeros(output.1, output.0.shape().dims())?;
                                    st.dbias_cache = Some((t, l.clone(), mb, mh));
                                }
                                Some(Box::new(cpu::CastBackward::new(
                                    CastSpec::new(output.1, output.1)?,
                                    &l,
                                    output.0,
                                )?))
                            } else {
                                None
                            }
                        }
                        _ => unreachable!(),
                    }
                };
                return Ok(TypedBackward::MaskedSdpa {
                    state,
                    operand,
                    dyv,
                    outv,
                    bias_dims,
                    cache_copy,
                });
            }
            _ => {}
        }
        if let Operation::Cast(spec) = op {
            return Ok(TypedBackward::Cast(Box::new(cpu::CastBackward::new(
                *spec, upstream.0, output.0,
            )?)));
        }
        let all_f32 = upstream.1 == DType::F32
            && output.1 == DType::F32
            && inputs.iter().flatten().all(|&(_, dt)| dt == DType::F32);
        if all_f32 {
            return Ok(TypedBackward::DirectF32(
                self.host
                    .backward_plan(op, operand, inputs, upstream, output)?,
            ));
        }
        if let Operation::Norm(spec) = op {
            if operand == 0
                && matches!(upstream.1, DType::Bf16 | DType::F16)
                && output.1 == upstream.1
                && upstream.0.is_contiguous()
                && output.0.is_contiguous()
            {
                if let Some((x_layout, dt)) = inputs[0] {
                    if dt == output.1 && x_layout.is_contiguous() {
                        return Ok(TypedBackward::Norm16 {
                            spec: spec.clone(),
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        if let Operation::Unary(uop) = op {
            if operand == 0
                && matches!(uop, UnaryOp::Square | UnaryOp::Neg | UnaryOp::Relu)
                && matches!(upstream.1, DType::Bf16 | DType::F16)
                && output.1 == upstream.1
                && upstream.0.is_contiguous()
                && upstream.0.offset() == 0
                && output.0.is_contiguous()
                && output.0.offset() == 0
                && upstream.0.shape() == output.0.shape()
            {
                if let Some((x_l, dt)) = inputs[0] {
                    if dt == output.1
                        && x_l.is_contiguous()
                        && x_l.offset() == 0
                        && x_l.shape() == output.0.shape()
                    {
                        return Ok(TypedBackward::HalfUnary {
                            op: *uop,
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        if let Operation::Binary(bop) = op {
            if matches!(bop, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                && matches!(upstream.1, DType::Bf16 | DType::F16)
                && output.1 == upstream.1
                && upstream.0.is_contiguous()
                && upstream.0.offset() == 0
                && output.0.is_contiguous()
                && output.0.offset() == 0
                && upstream.0.shape() == output.0.shape()
            {
                if let (Some((la, da)), Some((lb, db))) = (inputs[0], inputs[1]) {
                    if da == output.1
                        && db == output.1
                        && la.is_contiguous()
                        && la.offset() == 0
                        && lb.is_contiguous()
                        && lb.offset() == 0
                        && la.shape() == output.0.shape()
                        && lb.shape() == output.0.shape()
                    {
                        return Ok(TypedBackward::HalfBinary {
                            op: *bop,
                            operand,
                            dtype: output.1,
                        });
                    }
                }
            }
        }
        #[cfg(all(feature = "onednn", feature = "mkl"))]
        if let Some(threads) = self.onednn_threads() {
            if let Some(plan) =
                try_onednn_bf16_backward(op, operand, inputs, upstream, output, threads)?
            {
                return Ok(plan);
            }
        }
        let mut input_layouts: [Option<Layout>; 4] = [None, None, None, None];
        for k in 0..4 {
            if let Some((layout, dt)) = inputs[k] {
                input_layouts[k] = Some(if dt == DType::F32 {
                    layout.clone()
                } else {
                    Layout::contiguous(layout.shape().dims())?
                });
            }
        }
        let upstream_layout = if upstream.1 == DType::F32 {
            upstream.0.clone()
        } else {
            Layout::contiguous(upstream.0.shape().dims())?
        };
        let out_layout = Layout::contiguous(output.0.shape().dims())?;
        let f32_inputs = [
            input_layouts[0].as_ref().map(|l| (l, DType::F32)),
            input_layouts[1].as_ref().map(|l| (l, DType::F32)),
            input_layouts[2].as_ref().map(|l| (l, DType::F32)),
            input_layouts[3].as_ref().map(|l| (l, DType::F32)),
        ];
        let inner = self.host.backward_plan(
            op,
            operand,
            f32_inputs,
            (&upstream_layout, DType::F32),
            (&out_layout, DType::F32),
        )?;
        let deps = Host::dependencies(&inner);
        let mut input_casts: [Option<cpu::CastPlan>; 4] = [None, None, None, None];
        let mut input_bufs: [Option<Tensor>; 4] = [None, None, None, None];
        for k in 0..4 {
            if deps[k] {
                if let Some((layout, dt)) = inputs[k] {
                    if dt != DType::F32 {
                        let contig = input_layouts[k].as_ref().unwrap();
                        let spec = CastSpec::new(dt, DType::F32)?;
                        input_casts[k] = Some(cpu::CastPlan::new(spec, layout, contig)?);
                        input_bufs[k] = Some(Tensor::zeros(layout.shape().dims())?);
                    }
                }
            } else {
                input_layouts[k] = None;
            }
        }
        let (upstream_cast, upstream_buf) = if upstream.1 == DType::F32 {
            (None, None)
        } else {
            (
                Some(cpu::CastPlan::new(
                    CastSpec::new(upstream.1, DType::F32)?,
                    upstream.0,
                    &upstream_layout,
                )?),
                Some(Tensor::zeros(upstream.0.shape().dims())?),
            )
        };
        let out_buf = Tensor::zeros(output.0.shape().dims())?;
        // CastBackward maps `spec.dst()` (F32) -> `spec.src()` (output.1), supporting Accumulate.
        let out_cast =
            cpu::CastBackward::new(CastSpec::new(output.1, DType::F32)?, &out_layout, output.0)?;
        Ok(TypedBackward::Promoted(Box::new(PromotedBackward {
            inner,
            deps,
            input_casts,
            input_bufs,
            input_layouts,
            upstream_cast,
            upstream_buf,
            upstream_layout,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn dependencies(plan: &TypedBackward) -> [bool; 4] {
        match plan {
            TypedBackward::DirectF32(p) => Host::dependencies(p),
            TypedBackward::Cast(p) => [p.input_required(), false, false, false],
            TypedBackward::ComplexConj(p) => [p.input_required(), false, false, false],
            TypedBackward::ComplexBinary(p) => [
                p.input_required() && p.operand() == 1,
                p.input_required() && p.operand() == 0,
                false,
                false,
            ],
            TypedBackward::ComplexAbs(p) => [p.input_required(), false, false, false],
            TypedBackward::Embedding(_)
            | TypedBackward::IndexSelect(_)
            | TypedBackward::Gather(_)
            | TypedBackward::ScatterAdd(_) => [false, true, false, false],
            TypedBackward::TypedRope(p) => p.input_dependencies(),
            TypedBackward::MaskedSdpa { state, operand, .. } => {
                let st = state.borrow();
                if st.launch_operand == Some(*operand) {
                    let need_v = st.has_dq
                        || st.has_dk
                        || st.has_dbias
                        || matches!(st.spec.mask(), crate::SdpaMask::AdditiveBias { .. });
                    [true, true, need_v, st.spec.requires_mask_input()]
                } else {
                    [false, false, false, false]
                }
            }
            TypedBackward::Norm16 { .. } => [true, false, false, false],
            TypedBackward::HalfUnary { op, .. } => [*op != UnaryOp::Neg, false, false, false],
            TypedBackward::HalfBinary { op, operand, .. } => match op {
                BinaryOp::Add | BinaryOp::Sub => [false, false, false, false],
                BinaryOp::Mul => {
                    if *operand == 0 {
                        [false, true, false, false]
                    } else {
                        [true, false, false, false]
                    }
                }
                _ => unreachable!(),
            },
            TypedBackward::HalfSquareF32 { .. } | TypedBackward::HalfSquareReduce { .. } => {
                [true, false, false, false]
            }
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Matmul(p) => p.deps,
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Conv(p) => p.deps,
            TypedBackward::Promoted(p) => p.deps,
        }
    }

    fn forward_memory(plan: &TypedForward) -> PlanMemory {
        match plan {
            TypedForward::DirectF32(p) => Host::forward_memory(p),
            TypedForward::Cast(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::ComplexConj(_) => PlanMemory {
                metadata: size_of::<ComplexConjPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::ComplexBinary(_) => PlanMemory {
                metadata: size_of::<ComplexBinaryPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::ComplexAbs(_) => PlanMemory {
                metadata: size_of::<ComplexAbsPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::Embedding(_) => PlanMemory {
                metadata: size_of::<cpu::EmbeddingPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::IndexSelect(_) => PlanMemory {
                metadata: size_of::<cpu::IndexSelectPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::Gather(_) => PlanMemory {
                metadata: size_of::<cpu::GatherPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::ScatterAdd(p) => PlanMemory {
                workspace: p.host_scratch_bytes(),
                metadata: size_of::<cpu::ScatterAddPlan>(),
                ..PlanMemory::default()
            },
            TypedForward::TypedRope(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::MaskedSdpa { plan, .. } => PlanMemory {
                workspace: plan.workspace_bytes(),
                metadata: plan.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::Norm16 { spec, .. } => PlanMemory {
                metadata: spec.metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedForward::HalfUnary { .. }
            | TypedForward::HalfBinary { .. }
            | TypedForward::HalfSquareF32 { .. }
            | TypedForward::HalfSquareReduce { .. }
            | TypedForward::NoOp => PlanMemory::default(),
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedForward::OneDnnBf16Matmul(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: size_of::<Bf16Matmul>(),
                ..PlanMemory::default()
            },
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedForward::OneDnnBf16Conv(p) => PlanMemory {
                workspace: p.conv.workspace_bytes(),
                metadata: size_of::<OneDnnBf16ConvForward>(),
                ..PlanMemory::default()
            },
            TypedForward::Promoted(p) => {
                let mut scratch = std::mem::size_of_val(p.out_buf.data());
                for b in p.input_bufs.iter().flatten() {
                    scratch = scratch.saturating_add(std::mem::size_of_val(b.data()));
                }
                add_mem(
                    Host::forward_memory(&p.inner),
                    PlanMemory {
                        workspace: scratch,
                        metadata: size_of::<PromotedForward>(),
                        ..PlanMemory::default()
                    },
                )
            }
        }
    }

    fn backward_memory(plan: &TypedBackward) -> PlanMemory {
        match plan {
            TypedBackward::DirectF32(p) => Host::backward_memory(p),
            TypedBackward::Cast(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedBackward::ComplexConj(_) => PlanMemory {
                metadata: size_of::<ComplexConjBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::ComplexBinary(_) => PlanMemory {
                metadata: size_of::<ComplexBinaryBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::ComplexAbs(_) => PlanMemory {
                metadata: size_of::<ComplexAbsBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::Embedding(p) => PlanMemory {
                workspace: p.host_scratch_bytes(),
                metadata: size_of::<cpu::EmbeddingBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::IndexSelect(p) => PlanMemory {
                workspace: p.host_scratch_bytes(),
                metadata: size_of::<cpu::IndexSelectBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::Gather(p) => PlanMemory {
                workspace: p.host_scratch_bytes(),
                metadata: size_of::<cpu::GatherBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::ScatterAdd(_) => PlanMemory {
                metadata: size_of::<cpu::ScatterAddBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::TypedRope(p) => PlanMemory {
                workspace: p.workspace_bytes(),
                metadata: p.host_metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedBackward::MaskedSdpa { state, operand, .. } => {
                let st = state.borrow();
                let ws = if st.launch_operand == Some(*operand) {
                    st.dk_cache
                        .as_ref()
                        .map_or(0, |(t, _)| t.shape().len() * t.dtype().byte_size())
                        + st.dv_cache
                            .as_ref()
                            .map_or(0, |(t, _)| t.shape().len() * t.dtype().byte_size())
                        + st.dbias_cache
                            .as_ref()
                            .map_or(0, |(t, _, _, _)| t.shape().len() * t.dtype().byte_size())
                } else {
                    0
                };
                PlanMemory {
                    workspace: ws,
                    metadata: size_of::<CpuMaskedSdpaState>(),
                    ..PlanMemory::default()
                }
            }
            TypedBackward::Norm16 { spec, .. } => PlanMemory {
                metadata: spec.metadata_bytes(),
                ..PlanMemory::default()
            },
            TypedBackward::HalfUnary { .. }
            | TypedBackward::HalfBinary { .. }
            | TypedBackward::HalfSquareF32 { .. }
            | TypedBackward::HalfSquareReduce { .. } => PlanMemory::default(),
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Matmul(p) => PlanMemory {
                workspace: p
                    .plan_ow
                    .workspace_bytes()
                    .max(p.plan_acc.workspace_bytes()),
                metadata: size_of::<OneDnnBf16MatmulBackward>(),
                ..PlanMemory::default()
            },
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Conv(p) => PlanMemory {
                workspace: p
                    .conv
                    .workspace_bytes()
                    .saturating_add(p.acc_scratch.byte_len()),
                metadata: size_of::<OneDnnBf16ConvBackward>(),
                ..PlanMemory::default()
            },
            TypedBackward::Promoted(p) => {
                let mut scratch = std::mem::size_of_val(p.out_buf.data());
                if let Some(up) = &p.upstream_buf {
                    scratch = scratch.saturating_add(std::mem::size_of_val(up.data()));
                }
                for b in p.input_bufs.iter().flatten() {
                    scratch = scratch.saturating_add(std::mem::size_of_val(b.data()));
                }
                add_mem(
                    Host::backward_memory(&p.inner),
                    PlanMemory {
                        workspace: scratch,
                        metadata: size_of::<PromotedBackward>(),
                        ..PlanMemory::default()
                    },
                )
            }
        }
    }

    fn project_memory(plan: &TypedProjection) -> PlanMemory {
        match plan {
            TypedProjection::DirectF32(p) => Host::project_memory(p),
            TypedProjection::DirectCopy16 { .. } => PlanMemory::default(),
            TypedProjection::Complex64(_) => PlanMemory::default(),
            TypedProjection::Promoted(p) => add_mem(
                Host::project_memory(&p.inner),
                PlanMemory {
                    workspace: std::mem::size_of_val(p.upstream_buf.data())
                        .saturating_add(std::mem::size_of_val(p.out_buf.data())),
                    metadata: size_of::<PromotedProjection>(),
                    ..PlanMemory::default()
                },
            ),
        }
    }

    fn project_plan(
        &self,
        base: &Shape,
        view: &Layout,
        upstream: &Layout,
        dtype: DType,
        limit: usize,
    ) -> Result<TypedProjection> {
        if dtype == DType::F32 {
            return Ok(TypedProjection::DirectF32(Box::new(
                self.host
                    .project_plan(base, view, upstream, DType::F32, limit)?,
            )));
        }
        if dtype == DType::Complex64 {
            view.validate_storage(base.len())?;
            if upstream.shape() != view.shape() {
                return Err(invalid("Complex64 projection shapes differ"));
            }
            return Ok(TypedProjection::Complex64(ComplexProjection {
                view: view.clone(),
                upstream: upstream.clone(),
            }));
        }
        if matches!(dtype, DType::Bf16 | DType::F16)
            && view.offset() == 0
            && view.is_contiguous()
            && view.shape() == base
            && upstream.offset() == 0
            && upstream.is_contiguous()
            && upstream.shape() == base
        {
            return Ok(TypedProjection::DirectCopy16 {
                len: base.len(),
                dtype,
            });
        }
        let upstream_layout = Layout::contiguous(upstream.shape().dims())?;
        let out_layout = Layout::contiguous(base.dims())?;
        let inner = self
            .host
            .project_plan(base, view, &upstream_layout, DType::F32, limit)?;
        let upstream_cast = cpu::CastPlan::new(
            CastSpec::new(dtype, DType::F32)?,
            upstream,
            &upstream_layout,
        )?;
        let upstream_buf = Tensor::zeros(upstream.shape().dims())?;
        let out_buf = Tensor::zeros(base.dims())?;
        let out_cast =
            cpu::CastBackward::new(CastSpec::new(dtype, DType::F32)?, &out_layout, &out_layout)?;
        Ok(TypedProjection::Promoted(Box::new(PromotedProjection {
            inner,
            upstream_cast,
            upstream_buf,
            upstream_layout,
            out_buf,
            out_layout,
            out_cast,
        })))
    }

    fn forward(
        &self,
        plan: &mut TypedForward,
        inputs: [Option<Read<'_, TypedTensor>>; 4],
        output: Write<'_, TypedTensor>,
    ) -> Result<()> {
        match plan {
            TypedForward::ComplexConj(p) => {
                let (src, layout) = inputs[0].unwrap();
                p.run(
                    &src.as_complex64()?.view(layout)?,
                    &mut output.0.as_complex64_mut()?.view_mut(output.1)?,
                )
            }
            TypedForward::ComplexBinary(p) => {
                let (left, ll) = inputs[0].unwrap();
                let (right, rl) = inputs[1].unwrap();
                p.run(
                    &left.as_complex64()?.view(ll)?,
                    &right.as_complex64()?.view(rl)?,
                    &mut output.0.as_complex64_mut()?.view_mut(output.1)?,
                )
            }
            TypedForward::ComplexAbs(p) => {
                let (src, layout) = inputs[0].unwrap();
                p.run(
                    &src.as_complex64()?.view(layout)?,
                    &mut output.0.as_f32_mut()?.view_mut(output.1)?,
                )
            }
            TypedForward::Embedding(p) => {
                p.run_typed(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0)
            }
            TypedForward::IndexSelect(p) => {
                p.run(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0)
            }
            TypedForward::Gather(p) => p.run(inputs[0].unwrap().0, inputs[1].unwrap().0, output.0),
            TypedForward::ScatterAdd(p) => p.run(
                inputs[2].map(|(t, _)| t),
                inputs[1].unwrap().0,
                inputs[0].unwrap().0,
                output.0,
                GradientMode::Overwrite,
            ),
            TypedForward::TypedRope(p) => {
                let (xt, xl) = inputs[0].unwrap();
                let xv = xt.view(xl)?;
                let cu = inputs[1].map(|(t, _)| t);
                let off = inputs[2].map(|(t, _)| t);
                let mut ov = output.0.view_mut(output.1)?;
                p.run(&xv, cu, off, None, &mut ov)
            }
            TypedForward::MaskedSdpa { plan, state } => {
                let qv = inputs[0].unwrap().0.view(inputs[0].unwrap().1)?;
                let kv = inputs[1].unwrap().0.view(inputs[1].unwrap().1)?;
                let vv = inputs[2].unwrap().0.view(inputs[2].unwrap().1)?;
                let mv = inputs[3].map(|(t, _)| crate::sdpa_masked::MaskInput::Typed(t));
                let mut ov = output.0.view_mut(output.1)?;
                let mut st = state.borrow_mut();
                let CpuMaskedSdpaState { lse, o_f32, .. } = &mut *st;
                plan.run_inner_with_saved(
                    &qv,
                    &kv,
                    &vv,
                    mv,
                    None,
                    &mut ov,
                    lse.as_deref_mut(),
                    o_f32.as_deref_mut(),
                )
            }
            TypedForward::DirectF32(p) => {
                let f32_in = [
                    f32_read(inputs[0])?,
                    f32_read(inputs[1])?,
                    f32_read(inputs[2])?,
                    f32_read(inputs[3])?,
                ];
                let out_f32 = output.0.as_f32_mut()?;
                self.host.forward(p, f32_in, (out_f32, output.1))
            }
            TypedForward::Cast(p) => {
                let (src_t, src_l) = inputs[0].unwrap();
                let src_v = src_t.view(src_l)?;
                let mut dst_v = output.0.view_mut(output.1)?;
                p.run(&src_v, &mut dst_v)
            }
            TypedForward::Norm16 { spec, dtype } => {
                let (src_t, src_l) = inputs[0].unwrap();
                if !src_l.is_contiguous() || !output.1.is_contiguous() {
                    return Err(invalid("Norm16 expects contiguous tensors"));
                }
                norm16_forward_dense(spec, *dtype, src_t, output.0)
            }
            TypedForward::HalfUnary { op, dtype } => {
                let src = half_input(inputs[0].unwrap())?;
                let dst = u16_bits_mut(output.0)?;
                half_unary_fwd(*op, *dtype, src, dst);
                Ok(())
            }
            TypedForward::HalfBinary { op, dtype } => {
                let a = half_input(inputs[0].unwrap())?;
                let b = half_input(inputs[1].unwrap())?;
                let dst = u16_bits_mut(output.0)?;
                half_binary_fwd(*op, *dtype, a, b, dst);
                Ok(())
            }
            TypedForward::HalfSquareF32 { dtype } => {
                let x = half_input(inputs[0].unwrap())?;
                let out = output.0.as_f32_mut()?.data_mut();
                for (d, &v) in out.iter_mut().zip(x) {
                    *d = half_square_f32(*dtype, v);
                }
                Ok(())
            }
            TypedForward::HalfSquareReduce { dtype, mean } => {
                let x = half_input(inputs[0].unwrap())?;
                output.0.as_f32_mut()?.data_mut()[0] = half_square_reduce(*dtype, *mean, x);
                Ok(())
            }
            TypedForward::NoOp => Ok(()),
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedForward::OneDnnBf16Matmul(p) => {
                let (at, al) = inputs[0].unwrap();
                let (bt, bl) = inputs[1].unwrap();
                let va = at.view(al)?;
                let vb = bt.view(bl)?;
                let mut vc = output.0.view_mut(output.1)?;
                p.run_views(&va, &vb, &mut vc)
            }
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedForward::OneDnnBf16Conv(p) => {
                let (at, al) = inputs[0].unwrap();
                let (bt, bl) = inputs[1].unwrap();
                if !al.is_contiguous() || !bl.is_contiguous() || !output.1.is_contiguous() {
                    return Err(invalid("oneDNN Bf16Conv expects contiguous tensors"));
                }
                let bias = match (p.has_bias, inputs[2]) {
                    (true, Some((ct, cl))) => {
                        if !cl.is_contiguous() {
                            return Err(invalid("oneDNN Bf16Conv expects contiguous bias"));
                        }
                        Some(ct.as_bf16()?)
                    }
                    (false, None) => None,
                    _ => return Err(invalid("oneDNN Bf16Conv bias mismatch")),
                };
                p.conv
                    .run(at.as_bf16()?, bt.as_bf16()?, bias, output.0.as_bf16_mut()?)
            }
            TypedForward::Promoted(p) => {
                for k in 0..4 {
                    if let (Some((t, l)), Some(cast), Some(buf), Some(cl)) = (
                        inputs[k],
                        p.input_casts[k].as_ref(),
                        p.input_bufs[k].as_mut(),
                        p.input_layouts[k].as_ref(),
                    ) {
                        let src_v = t.view(l)?;
                        let mut dst_v = TypedViewMut::F32(buf.view_mut(cl)?);
                        cast.run(&src_v, &mut dst_v)?;
                    }
                }
                let f32_in = [
                    resolve_f32(inputs[0], &p.input_bufs[0], &p.input_layouts[0])?,
                    resolve_f32(inputs[1], &p.input_bufs[1], &p.input_layouts[1])?,
                    resolve_f32(inputs[2], &p.input_bufs[2], &p.input_layouts[2])?,
                    resolve_f32(inputs[3], &p.input_bufs[3], &p.input_layouts[3])?,
                ];
                self.host
                    .forward(&mut p.inner, f32_in, (&mut p.out_buf, &p.out_layout))?;
                let src_v = TypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.0.view_mut(output.1)?;
                p.out_cast.run(&src_v, &mut dst_v)
            }
        }
    }

    fn backward(
        &self,
        plan: &mut TypedBackward,
        inputs: [Option<Read<'_, TypedTensor>>; 4],
        upstream: Read<'_, TypedTensor>,
        output: Write<'_, TypedTensor>,
        mode: GradientMode,
    ) -> Result<()> {
        match plan {
            TypedBackward::ComplexConj(p) => p.run(
                &upstream.0.as_complex64()?.view(upstream.1)?,
                &mut output.0.as_complex64_mut()?.view_mut(output.1)?,
                mode,
            ),
            TypedBackward::ComplexBinary(p) => {
                let left = inputs[0]
                    .map(|(t, l)| t.as_complex64()?.view(l))
                    .transpose()?;
                let right = inputs[1]
                    .map(|(t, l)| t.as_complex64()?.view(l))
                    .transpose()?;
                p.run_operand(
                    left.as_ref(),
                    right.as_ref(),
                    &upstream.0.as_complex64()?.view(upstream.1)?,
                    &mut output.0.as_complex64_mut()?.view_mut(output.1)?,
                    mode,
                )
            }
            TypedBackward::ComplexAbs(p) => {
                let (src, layout) = inputs[0].unwrap();
                p.run(
                    &src.as_complex64()?.view(layout)?,
                    &upstream.0.as_f32()?.view(upstream.1)?,
                    &mut output.0.as_complex64_mut()?.view_mut(output.1)?,
                    mode,
                )
            }
            TypedBackward::Embedding(p) => {
                p.run_typed(inputs[1].unwrap().0, upstream.0, output.0, mode)
            }
            TypedBackward::IndexSelect(p) => {
                p.run(inputs[1].unwrap().0, upstream.0, output.0, mode)
            }
            TypedBackward::Gather(p) => p.run(inputs[1].unwrap().0, upstream.0, output.0, mode),
            TypedBackward::ScatterAdd(p) => p.run(inputs[1].unwrap().0, upstream.0, output.0, mode),
            TypedBackward::TypedRope(p) => {
                let up_v = upstream.0.view(upstream.1)?;
                let cu = inputs[1].map(|(t, _)| t);
                let off = inputs[2].map(|(t, _)| t);
                let mut ov = output.0.view_mut(output.1)?;
                p.run(&up_v, cu, off, None, &mut ov, mode)
            }
            TypedBackward::MaskedSdpa {
                state,
                operand,
                dyv,
                outv,
                bias_dims,
                cache_copy,
            } => {
                let mut st = state.borrow_mut();
                if st.launch_operand == Some(*operand) {
                    let qv_in = inputs[0].unwrap().0.view(inputs[0].unwrap().1)?;
                    let kv_in = inputs[1].unwrap().0.view(inputs[1].unwrap().1)?;
                    let vv_in = inputs[2].map(|(t, l)| t.view(l)).transpose()?;
                    let mv = inputs[3].map(|(t, _)| crate::sdpa_masked::MaskInput::Typed(t));
                    let up_v = upstream.0.view(upstream.1)?;
                    let mut ov = output.0.view_mut(output.1)?;
                    let spec = st.spec;
                    let dtype = st.dtype;
                    let qv = st.qv;
                    let kv = st.kv;
                    let vv = st.vv;
                    let kvs = spec.kv_shape();
                    let kv_contig_v =
                        crate::sdpa::SdpaView4::new(&Layout::contiguous(kvs.dims())?, &kvs, true)?;
                    let CpuMaskedSdpaState {
                        lse,
                        o_f32,
                        dk_cache,
                        dv_cache,
                        dbias_cache,
                        ..
                    } = &mut *st;
                    let mut dk_cv = dk_cache.as_mut().map(|(t, l)| t.view_mut(l)).transpose()?;
                    let mut dv_cv = dv_cache.as_mut().map(|(t, l)| t.view_mut(l)).transpose()?;
                    let mut db_cv = dbias_cache
                        .as_mut()
                        .map(|(t, l, mb, mh)| Ok::<_, crate::Error>((t.view_mut(l)?, *mb, *mh)))
                        .transpose()?;

                    let (dq_arg, dk_arg, dv_arg, db_arg) = match *operand {
                        0 => (
                            Some((&mut ov, outv.unwrap(), mode)),
                            dk_cv
                                .as_mut()
                                .map(|v| (v, kv_contig_v, GradientMode::Overwrite)),
                            dv_cv
                                .as_mut()
                                .map(|v| (v, kv_contig_v, GradientMode::Overwrite)),
                            db_cv
                                .as_mut()
                                .map(|(v, mb, mh)| (v, *mb, *mh, GradientMode::Overwrite)),
                        ),
                        1 => (
                            None,
                            Some((&mut ov, outv.unwrap(), mode)),
                            dv_cv
                                .as_mut()
                                .map(|v| (v, kv_contig_v, GradientMode::Overwrite)),
                            db_cv
                                .as_mut()
                                .map(|(v, mb, mh)| (v, *mb, *mh, GradientMode::Overwrite)),
                        ),
                        2 => (
                            None,
                            None,
                            Some((&mut ov, outv.unwrap(), mode)),
                            db_cv
                                .as_mut()
                                .map(|(v, mb, mh)| (v, *mb, *mh, GradientMode::Overwrite)),
                        ),
                        _ => (
                            None,
                            None,
                            None,
                            Some((&mut ov, bias_dims.unwrap().0, bias_dims.unwrap().1, mode)),
                        ),
                    };
                    crate::sdpa_masked::run_masked_sdpa_bwd_all_with_saved(
                        spec,
                        dtype,
                        qv,
                        kv,
                        vv,
                        *dyv,
                        &qv_in,
                        &kv_in,
                        vv_in.as_ref(),
                        mv,
                        None,
                        &up_v,
                        lse.as_deref(),
                        o_f32.as_deref(),
                        dq_arg,
                        dk_arg,
                        dv_arg,
                        db_arg,
                    )
                } else {
                    let (src_t, src_l) = match *operand {
                        1 => {
                            let (t, l) = st.dk_cache.as_ref().unwrap();
                            (t, l)
                        }
                        2 => {
                            let (t, l) = st.dv_cache.as_ref().unwrap();
                            (t, l)
                        }
                        _ => {
                            let (t, l, _, _) = st.dbias_cache.as_ref().unwrap();
                            (t, l)
                        }
                    };
                    let src_v = src_t.view(src_l)?;
                    let mut dst_v = output.0.view_mut(output.1)?;
                    cache_copy.as_ref().unwrap().run(&src_v, &mut dst_v, mode)
                }
            }
            TypedBackward::DirectF32(p) => {
                let f32_in = [
                    f32_read(inputs[0])?,
                    f32_read(inputs[1])?,
                    f32_read(inputs[2])?,
                    f32_read(inputs[3])?,
                ];
                let up_f32 = upstream.0.as_f32()?;
                let out_f32 = output.0.as_f32_mut()?;
                self.host
                    .backward(p, f32_in, (up_f32, upstream.1), (out_f32, output.1), mode)
            }
            TypedBackward::Cast(p) => {
                let up_v = upstream.0.view(upstream.1)?;
                let mut dst_v = output.0.view_mut(output.1)?;
                p.run(&up_v, &mut dst_v, mode)
            }
            TypedBackward::Norm16 { spec, dtype } => {
                let (src_t, src_l) = inputs[0].unwrap();
                if !src_l.is_contiguous()
                    || !upstream.1.is_contiguous()
                    || !output.1.is_contiguous()
                {
                    return Err(invalid("Norm16 backward expects contiguous tensors"));
                }
                norm16_backward_dense(spec, *dtype, src_t, upstream.0, output.0, mode)
            }
            TypedBackward::HalfUnary { op, dtype } => {
                let x = inputs[0].map(half_input).transpose()?;
                let dy = u16_bits(upstream.0)?;
                let dx = u16_bits_mut(output.0)?;
                half_unary_bwd(*op, *dtype, x, dy, dx, mode == GradientMode::Accumulate);
                Ok(())
            }
            TypedBackward::HalfBinary { op, operand, dtype } => {
                let a = inputs[0].map(half_input).transpose()?;
                let b = inputs[1].map(half_input).transpose()?;
                let dy = u16_bits(upstream.0)?;
                let dx = u16_bits_mut(output.0)?;
                half_binary_bwd(
                    *op,
                    *operand,
                    *dtype,
                    a,
                    b,
                    dy,
                    dx,
                    mode == GradientMode::Accumulate,
                );
                Ok(())
            }
            TypedBackward::HalfSquareF32 { dtype } => {
                let x = half_input(inputs[0].unwrap())?;
                let dy = upstream.0.as_f32()?.data();
                let dx = u16_bits_mut(output.0)?;
                for (i, &v) in x.iter().enumerate() {
                    half_square_grad(*dtype, v, dy[i], &mut dx[i], mode);
                }
                Ok(())
            }
            TypedBackward::HalfSquareReduce { dtype, mean } => {
                let x = half_input(inputs[0].unwrap())?;
                let dy = upstream.0.as_f32()?.data()[0];
                let dy = if *mean { dy / x.len() as f32 } else { dy };
                let dx = u16_bits_mut(output.0)?;
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if *dtype == DType::Bf16
                    && x.len() >= 8
                    && std::arch::is_x86_feature_detected!("avx2")
                {
                    // SAFETY: the dense square plan guarantees matching lengths.
                    unsafe { bf16_square_grad_avx2(x, dx, dy, mode) };
                    return Ok(());
                }
                for (&v, d) in x.iter().zip(dx) {
                    half_square_grad(*dtype, v, dy, d, mode);
                }
                Ok(())
            }
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Matmul(p) => {
                if upstream.1 != &p.expected_up || output.1 != &p.expected_out {
                    return Err(invalid(
                        "oneDNN Bf16Matmul backward upstream/output layout changed",
                    ));
                }
                let dep_idx = if p.operand == 0 { 1 } else { 0 };
                let (dep_t, dep_l) = inputs[dep_idx].unwrap();
                if dep_l != &p.expected_dep {
                    return Err(invalid(
                        "oneDNN Bf16Matmul backward dependency layout changed",
                    ));
                }
                let perm_v = TypedView::Bf16(Bf16View::from_slice(
                    dep_t.as_bf16()?.bits(),
                    &p.perm_layout,
                )?);
                let up_v = upstream.0.view(upstream.1)?;
                let (va, vb) = if p.operand == 0 {
                    (up_v, perm_v)
                } else {
                    (perm_v, up_v)
                };
                let mut vc = output.0.view_mut(output.1)?;
                match mode {
                    GradientMode::Overwrite => p.plan_ow.run_views(&va, &vb, &mut vc),
                    GradientMode::Accumulate => p.plan_acc.run_views(&va, &vb, &mut vc),
                }
            }
            #[cfg(all(feature = "onednn", feature = "mkl"))]
            TypedBackward::OneDnnBf16Conv(p) => {
                if !upstream.1.is_contiguous() || !output.1.is_contiguous() {
                    return Err(invalid(
                        "oneDNN Bf16Conv backward expects contiguous tensors",
                    ));
                }
                let up_bf16 = upstream.0.as_bf16()?;
                let (a_bf16, b_bf16) = if p.operand == 0 {
                    let (wt, wl) = inputs[1].unwrap();
                    if !wl.is_contiguous() {
                        return Err(invalid(
                            "oneDNN Bf16Conv backward expects contiguous weights",
                        ));
                    }
                    (up_bf16, wt.as_bf16()?)
                } else {
                    let (xt, xl) = inputs[0].unwrap();
                    if !xl.is_contiguous() {
                        return Err(invalid("oneDNN Bf16Conv backward expects contiguous input"));
                    }
                    (xt.as_bf16()?, up_bf16)
                };
                let out_bf16 = output.0.as_bf16_mut()?;
                match mode {
                    GradientMode::Overwrite => p.conv.run(a_bf16, b_bf16, None, out_bf16),
                    GradientMode::Accumulate => {
                        p.conv.run(a_bf16, b_bf16, None, &mut p.acc_scratch)?;
                        crate::cast::cast_bf16_to_bf16_accumulate(
                            p.acc_scratch.bits(),
                            out_bf16.bits_mut(),
                        );
                        Ok(())
                    }
                }
            }
            TypedBackward::Promoted(p) => {
                for k in 0..4 {
                    if let (Some((t, l)), Some(cast), Some(buf), Some(cl)) = (
                        inputs[k],
                        p.input_casts[k].as_ref(),
                        p.input_bufs[k].as_mut(),
                        p.input_layouts[k].as_ref(),
                    ) {
                        let src_v = t.view(l)?;
                        let mut dst_v = TypedViewMut::F32(buf.view_mut(cl)?);
                        cast.run(&src_v, &mut dst_v)?;
                    }
                }
                let up_pair = if let (Some(cast), Some(buf)) =
                    (p.upstream_cast.as_ref(), p.upstream_buf.as_mut())
                {
                    let up_v = upstream.0.view(upstream.1)?;
                    let mut dst_v = TypedViewMut::F32(buf.view_mut(&p.upstream_layout)?);
                    cast.run(&up_v, &mut dst_v)?;
                    (&*buf, &p.upstream_layout)
                } else {
                    (upstream.0.as_f32()?, upstream.1)
                };
                let f32_in = [
                    resolve_f32(inputs[0], &p.input_bufs[0], &p.input_layouts[0])?,
                    resolve_f32(inputs[1], &p.input_bufs[1], &p.input_layouts[1])?,
                    resolve_f32(inputs[2], &p.input_bufs[2], &p.input_layouts[2])?,
                    resolve_f32(inputs[3], &p.input_bufs[3], &p.input_layouts[3])?,
                ];
                self.host.backward(
                    &mut p.inner,
                    f32_in,
                    up_pair,
                    (&mut p.out_buf, &p.out_layout),
                    GradientMode::Overwrite,
                )?;
                let up_f32 = TypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.0.view_mut(output.1)?;
                p.out_cast.run(&up_f32, &mut dst_v, mode)
            }
        }
    }

    fn project(
        &self,
        plan: &mut TypedProjection,
        upstream: Read<'_, TypedTensor>,
        output: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        match plan {
            TypedProjection::DirectF32(p) => {
                let up_f32 = upstream.0.as_f32()?;
                let out_f32 = output.as_f32_mut()?;
                self.host.project(p, (up_f32, upstream.1), out_f32, mode)
            }
            TypedProjection::DirectCopy16 { len, dtype } => {
                if upstream.1.offset() != 0 || !upstream.1.is_contiguous() {
                    return Err(invalid(
                        "DirectCopy16 expects contiguous zero-offset upstream",
                    ));
                }
                let src = u16_bits(upstream.0)?;
                let dst = u16_bits_mut(output)?;
                if src.len() != *len || dst.len() != *len {
                    return Err(invalid("DirectCopy16 length mismatch"));
                }
                match (dtype, mode) {
                    (_, GradientMode::Overwrite) => dst.copy_from_slice(src),
                    (DType::Bf16, GradientMode::Accumulate) => {
                        crate::cast::cast_bf16_to_bf16_accumulate(src, dst)
                    }
                    (DType::F16, GradientMode::Accumulate) => {
                        crate::cast::cast_f16_to_f16_accumulate(src, dst)
                    }
                    _ => return Err(invalid("DirectCopy16 unsupported dtype")),
                }
                Ok(())
            }
            TypedProjection::Complex64(projection) => {
                let src = upstream.0.as_complex64()?.view(&projection.upstream)?;
                let dst = output.as_complex64_mut()?.data_mut();
                if mode == GradientMode::Overwrite {
                    if projection.view.is_contiguous() && projection.view.shape().len() == dst.len()
                    {
                        if let Some(values) = src.as_slice() {
                            dst.copy_from_slice(values);
                            return Ok(());
                        }
                    }
                    dst.fill(Complex64::default());
                }
                for (target, value) in projection.view.offsets().zip(src.iter()) {
                    dst[target].re += value.re;
                    dst[target].im += value.im;
                }
                Ok(())
            }
            TypedProjection::Promoted(p) => {
                {
                    let up_v = upstream.0.view(upstream.1)?;
                    let mut dst_v = TypedViewMut::F32(p.upstream_buf.view_mut(&p.upstream_layout)?);
                    p.upstream_cast.run(&up_v, &mut dst_v)?;
                }
                self.host.project(
                    &mut p.inner,
                    (&p.upstream_buf, &p.upstream_layout),
                    &mut p.out_buf,
                    GradientMode::Overwrite,
                )?;
                let up_f32 = TypedView::F32(p.out_buf.view(&p.out_layout)?);
                let mut dst_v = output.view_mut(&p.out_layout)?;
                p.out_cast.run(&up_f32, &mut dst_v, mode)
            }
        }
    }
}

/// Prepared mixed-precision CPU training tape supporting `F32`, `Bf16`, and `F16` values
/// with explicit `Cast` boundaries and zero hot-path allocations.
pub struct TypedTape {
    core: Core<TypedHost>,
}

impl TypedTape {
    pub fn new(cpu: Cpu, program: &Program, bindings: &[Binding<TypedTensor>]) -> Result<Self> {
        Self::with_options(cpu, program, bindings, PrepareOptions::default())
    }

    pub fn with_options(
        cpu: Cpu,
        program: &Program,
        bindings: &[Binding<TypedTensor>],
        options: PrepareOptions<'_>,
    ) -> Result<Self> {
        let mut core = Core::prepare(TypedHost::new(cpu), program, bindings, options)?;
        fuse_cpu_typed_patterns(&mut core)?;
        core.refresh_plan_memory()?;
        Ok(Self { core })
    }

    super::tape_methods!(TypedTensor);

    /// Apply one mixed-precision `cpu::AdamW` step using currently valid gradients on this tape.
    pub fn apply_adamw(&mut self, optimizer: &mut cpu::AdamW) -> Result<()> {
        let leaves = optimizer.leaves().to_vec();
        self.core.apply_optimizer_update(&leaves, |params, grads| {
            optimizer.apply_typed_slices(params, grads)
        })
    }

    /// Execute forward + Overwrite backward + mixed-precision `cpu::AdamW`.
    pub fn step_adamw(
        &mut self,
        seeds: &[Seed<'_, TypedTensor>],
        optimizer: &mut cpu::AdamW,
    ) -> Result<()> {
        self.core.validate_seeds_for_capture(seeds)?;
        self.core.forward()?;
        self.core.backward(seeds, GradientMode::Overwrite)?;
        self.apply_adamw(optimizer)
    }

    /// Scalar-root shorthand for `step_adamw`.
    pub fn step_scalar_adamw(&mut self, optimizer: &mut cpu::AdamW) -> Result<()> {
        let (value, one, layout) = self.core.scalar_seed_info()?;
        self.step_adamw(&[Seed::new(value, &*one, &layout)], optimizer)
    }

    /// Execute forward + scaled backward + `cpu::AdamW` using `cpu::GradScaler`.
    /// Requires an `F32` scalar loss root so initial scale values (e.g. `65536.0`) never overflow FP16.
    pub fn step_scalar_adamw_scaled(
        &mut self,
        optimizer: &mut cpu::AdamW,
        scaler: &mut cpu::GradScaler,
    ) -> Result<()> {
        let (value, _one, layout) = self.core.scalar_seed_info()?;
        if self.core.program().dtype(value)? != DType::F32 {
            return Err(invalid(
                "step_scalar_adamw_scaled requires an F32 scalar loss root (init_scale=65536 overflows FP16)",
            ));
        }
        let scale_seed = TypedTensor::F32(Tensor::from_vec([], vec![scaler.begin_step()])?);
        let seeds = [Seed::new(value, &scale_seed, &layout)];
        self.core.validate_seeds_for_capture(&seeds)?;
        self.core.forward()?;
        self.core.backward(&seeds, GradientMode::Overwrite)?;
        let leaves = optimizer.leaves().to_vec();
        self.core.apply_optimizer_update(&leaves, |params, grads| {
            optimizer.apply_typed_slices_scaled(params, grads, scaler)
        })
    }
}

fn fuse_cpu_typed_patterns(core: &mut Core<TypedHost>) -> Result<()> {
    // Keep the square input live. Backward needs its rounded value, not the
    // operands of a preceding subtraction, which may have changed since forward.
    for i in 0..core.step_count().saturating_sub(1) {
        core.try_peephole_fuse(i, |_, _, a, b| {
            if b.inputs[0] != Some(a.output) {
                return Ok(None);
            }
            let (fused_forward, backward) = match (a.forward, b.forward) {
                (
                    TypedForward::HalfUnary {
                        op: UnaryOp::Square,
                        dtype,
                    },
                    TypedForward::Cast(cast),
                ) if cast.spec().dst() == DType::F32 => (
                    TypedForward::HalfSquareF32 { dtype: *dtype },
                    TypedBackward::HalfSquareF32 { dtype: *dtype },
                ),
                (
                    TypedForward::HalfSquareF32 { dtype },
                    TypedForward::DirectF32(F32Forward::Reduce(red)),
                ) if matches!(
                    red.spec().operation(),
                    crate::ReduceOp::Mean | crate::ReduceOp::Sum
                ) && red.spec().output_shape().len() == 1
                    && !red.spec().input_shape().is_empty() =>
                {
                    let mean = red.spec().operation() == crate::ReduceOp::Mean;
                    (
                        TypedForward::HalfSquareReduce {
                            dtype: *dtype,
                            mean,
                        },
                        TypedBackward::HalfSquareReduce {
                            dtype: *dtype,
                            mean,
                        },
                    )
                }
                _ => return Ok(None),
            };
            let edges = match a.edges {
                [edge]
                    if matches!(
                        edge.plan,
                        TypedBackward::HalfUnary {
                            op: UnaryOp::Square,
                            ..
                        } | TypedBackward::HalfSquareF32 { .. }
                    ) =>
                {
                    vec![PeepholeEdge {
                        plan: backward,
                        target: edge.target,
                        layout: Arc::clone(edge.layout),
                    }]
                }
                [] => vec![],
                _ => return Ok(None),
            };
            Ok(Some(PeepholeRewrite {
                inputs: a.inputs,
                elided_forward: TypedForward::NoOp,
                fused_forward,
                edges,
            }))
        })?;
    }

    // Detach changes the derivative, but not the value. If the pool still
    // holds the exact same dense binary result, retain the second VJP only.
    // Forward checks all leaf versions across the entire pass.
    let values = &core.program.0.values;
    let mut last_writes = Vec::new();
    for step in &mut core.steps {
        let Some(dst) = &core.owners[step.output] else {
            continue;
        };
        let binary = match step.forward {
            TypedForward::HalfBinary { op, .. } => {
                Some((op, step.inputs.map(|v| v.map(|i| values[i].root))))
            }
            _ => None,
        };
        if let Some((_, previous)) = last_writes
            .iter_mut()
            .find(|(owner, _)| dst.shares_storage(owner))
        {
            if binary.is_some() && *previous == binary {
                step.forward = TypedForward::NoOp;
            }
            *previous = binary;
        } else {
            last_writes.push((dst.clone(), binary));
        }
    }

    // A dense Add (or left Sub) passes its cotangent unchanged. A private
    // intermediate with no other contribution can read that slot directly.
    let mut writers = vec![0usize; core.gradients.len()];
    for slot in core.roots.iter().filter_map(|r| r.gradient) {
        writers[slot] += 1;
    }
    for edge in core.steps.iter().flat_map(|s| &s.edges) {
        writers[edge.target] += 1;
    }
    let mut slots: Vec<_> = (0..writers.len()).collect();
    for step in core.steps.iter_mut().rev() {
        let Some(up) = step.gradient else { continue };
        step.gradient = Some(slots[up]);
        step.edges.retain(|edge| {
            let slot = edge.target;
            let grad = &mut core.gradients[slot];
            if grad.leaf
                || writers[slot] != 1
                || edge.scratch.is_some()
                || !edge.contributes
                || !matches!(
                    edge.plan,
                    TypedBackward::HalfBinary {
                        op: BinaryOp::Add,
                        ..
                    } | TypedBackward::HalfBinary {
                        op: BinaryOp::Sub,
                        operand: 0,
                        ..
                    }
                )
                || core.program.0.values[grad.owner_root].layout.shape() != edge.layout.shape()
            {
                return true;
            }
            slots[slot] = slots[up];
            grad.dead = true;
            false
        });
    }
    // Reverse execution visits the first reader last. An identity VJP at
    // that point can hand off the buffer on Overwrite. Accumulate still adds.
    let mut consumed = vec![false; slots.len()];
    for step in &mut core.steps {
        let Some(up) = step.gradient else { continue };
        if std::mem::replace(&mut consumed[up], true) {
            continue;
        }
        let Some(edge) = step.edges.last_mut() else {
            continue;
        };
        let identity = match &edge.plan {
            TypedBackward::HalfBinary {
                op: BinaryOp::Add, ..
            }
            | TypedBackward::HalfBinary {
                op: BinaryOp::Sub,
                operand: 0,
                ..
            } => true,
            TypedBackward::Cast(p) => p.spec().src() == p.spec().dst(),
            _ => false,
        };
        edge.take_upstream = identity
            && edge.contributes
            && edge.scratch.is_none()
            && values[core.gradients[edge.target].owner_root]
                .layout
                .shape()
                == values[step.output].layout.shape();
    }
    for (slot, &alias) in slots.iter().enumerate() {
        if alias != slot {
            let grad = &mut core.gradients[slot];
            let def = &core.program.0.values[grad.owner_root];
            core.resources.gradient_bytes -= def.layout.shape().len() * def.dtype.byte_size();
            grad.data = core.backend.zeros(&Shape::new([0])?, def.dtype)?;
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn round_bf16_avx2(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castsi256_ps(_mm256_and_si256(
        crate::cast::bf16_rne_bits(v),
        _mm256_set1_epi32(-65536),
    ))
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_bf16_avx2(p: *const u16) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes eight readable BF16 elements.
    let bits = unsafe { _mm_loadu_si128(p.cast()) };
    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16))
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_square_reduce_avx2(x: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    // Split pairs into even/odd lanes only while accumulating. Restore the
    // original lane order once before the prescribed FP32 reduction tree.
    let mut even = [0.0f32; 128];
    let mut odd = [0.0f32; 128];
    let mut i = 0;
    while i + 16 <= x.len() {
        // SAFETY: full vector, and j is a multiple of eight in 0..=120.
        unsafe {
            let (a, b) =
                crate::cast::unpack_bf16_pairs(_mm256_loadu_si256(x.as_ptr().add(i).cast()));
            let j = (i % 256) / 2;
            let e = even.as_mut_ptr().add(j);
            let o = odd.as_mut_ptr().add(j);
            let aa = round_bf16_avx2(_mm256_mul_ps(a, a));
            let bb = round_bf16_avx2(_mm256_mul_ps(b, b));
            _mm256_storeu_ps(e, _mm256_add_ps(_mm256_loadu_ps(e), aa));
            _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), bb));
        }
        i += 16;
    }
    let mut lanes = [0.0f32; 256];
    for j in 0..128 {
        lanes[2 * j] = even[j];
        lanes[2 * j + 1] = odd[j];
    }
    for j in i..x.len() {
        lanes[j % 256] += half_square_f32(DType::Bf16, x[j]);
    }
    crate::reduce::reduce_lanes(lanes)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_square_grad_avx2(x: &[u16], dx: &mut [u16], dy: f32, mode: GradientMode) {
    use std::arch::x86_64::*;
    let vdy = _mm256_set1_ps(bf16_to_f32(f32_to_bf16(dy)));
    let mut i = 0;
    if mode == GradientMode::Overwrite {
        while i + 16 <= x.len() {
            // SAFETY: matching contiguous input and output, one full 16-element chunk.
            unsafe {
                let (a, b) =
                    crate::cast::unpack_bf16_pairs(_mm256_loadu_si256(x.as_ptr().add(i).cast()));
                let g0 = _mm256_mul_ps(_mm256_add_ps(a, a), vdy);
                let g1 = _mm256_mul_ps(_mm256_add_ps(b, b), vdy);
                _mm256_storeu_si256(
                    dx.as_mut_ptr().add(i).cast(),
                    crate::cast::pack_bf16_pairs(g0, g1),
                );
            }
            i += 16;
        }
    }
    while i + 8 <= x.len() {
        // SAFETY: the dense square has equally long input and gradient slices.
        unsafe {
            let v = load_bf16_avx2(x.as_ptr().add(i));
            let mut grad = _mm256_mul_ps(_mm256_add_ps(v, v), vdy);
            let dst = dx.as_mut_ptr().add(i);
            if mode == GradientMode::Accumulate {
                grad = _mm256_add_ps(load_bf16_avx2(dst), grad);
            }
            _mm_storeu_si128(dst.cast(), crate::cast::f32x8_to_bf16x8(grad));
        }
        i += 8;
    }
    for j in i..x.len() {
        half_square_grad(DType::Bf16, x[j], dy, &mut dx[j], mode);
    }
}

fn half_square_f32(dtype: DType, x: u16) -> f32 {
    use crate::cast::{cast_scalar_f32_to_u16 as narrow, cast_scalar_u16_to_f32 as widen};
    let v = widen(x, dtype);
    widen(narrow(v * v, dtype), dtype)
}

fn half_square_grad(dtype: DType, x: u16, dy: f32, dx: &mut u16, mode: GradientMode) {
    use crate::cast::{cast_scalar_f32_to_u16 as narrow, cast_scalar_u16_to_f32 as widen};
    let g = 2.0 * widen(x, dtype) * widen(narrow(dy, dtype), dtype);
    *dx = narrow(
        if mode == GradientMode::Accumulate {
            widen(*dx, dtype) + g
        } else {
            g
        },
        dtype,
    );
}

fn half_square_reduce(dtype: DType, mean: bool, x: &[u16]) -> f32 {
    let n = x.len();
    let square = |i: usize| half_square_f32(dtype, x[i]);
    let sum = match n {
        1 => return square(0),
        2..=32 => crate::reduce::tree::<32>(n, square),
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        _ if dtype == DType::Bf16 && std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: AVX2 detected and the reduction uses 256 lanes for n > 32.
            unsafe { bf16_square_reduce_avx2(x) }
        }
        _ => crate::reduce::tree::<256>(n, square),
    };
    if mean { sum / n as f32 } else { sum }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_unary_fwd_avx2(op: UnaryOp, src: &[u16], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 8 <= n {
            let x = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())),
                16,
            ));
            let y = match op {
                UnaryOp::Square => _mm256_mul_ps(x, x),
                UnaryOp::Neg => _mm256_sub_ps(zero, x),
                UnaryOp::Relu => _mm256_max_ps(x, zero),
                _ => unreachable!(),
            };
            _mm_storeu_si128(dp.add(i).cast(), crate::cast::f32x8_to_bf16x8(y));
            i += 8;
        }
    }
    while i < n {
        let x = bf16_to_f32(src[i]);
        let y = match op {
            UnaryOp::Square => x * x,
            UnaryOp::Neg => -x,
            UnaryOp::Relu => x.max(0.0),
            _ => unreachable!(),
        };
        dst[i] = f32_to_bf16(y);
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_binary_fwd_avx2<const OP: u8>(a: &[u16], b: &[u16], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 16 <= n {
            let (va0, va1) = crate::cast::unpack_bf16_pairs(_mm256_loadu_si256(ap.add(i).cast()));
            let (vb0, vb1) = crate::cast::unpack_bf16_pairs(_mm256_loadu_si256(bp.add(i).cast()));
            let (y0, y1) = match OP {
                x if x == BinaryOp::Add as u8 => (_mm256_add_ps(va0, vb0), _mm256_add_ps(va1, vb1)),
                x if x == BinaryOp::Sub as u8 => (_mm256_sub_ps(va0, vb0), _mm256_sub_ps(va1, vb1)),
                x if x == BinaryOp::Mul as u8 => (_mm256_mul_ps(va0, vb0), _mm256_mul_ps(va1, vb1)),
                _ => unreachable!(),
            };
            _mm256_storeu_si256(dp.add(i).cast(), crate::cast::pack_bf16_pairs(y0, y1));
            i += 16;
        }
        while i + 8 <= n {
            let va = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(ap.add(i).cast())),
                16,
            ));
            let vb = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(i).cast())),
                16,
            ));
            let y = match OP {
                x if x == BinaryOp::Add as u8 => _mm256_add_ps(va, vb),
                x if x == BinaryOp::Sub as u8 => _mm256_sub_ps(va, vb),
                x if x == BinaryOp::Mul as u8 => _mm256_mul_ps(va, vb),
                _ => unreachable!(),
            };
            _mm_storeu_si128(dp.add(i).cast(), crate::cast::f32x8_to_bf16x8(y));
            i += 8;
        }
    }
    while i < n {
        let va = bf16_to_f32(a[i]);
        let vb = bf16_to_f32(b[i]);
        let y = match OP {
            x if x == BinaryOp::Add as u8 => va + vb,
            x if x == BinaryOp::Sub as u8 => va - vb,
            x if x == BinaryOp::Mul as u8 => va * vb,
            _ => unreachable!(),
        };
        dst[i] = f32_to_bf16(y);
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_unary_bwd_avx2(
    op: UnaryOp,
    x: Option<&[u16]>,
    dy: &[u16],
    dx: &mut [u16],
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let n = dy.len();
    let dyp = dy.as_ptr();
    let dxp = dx.as_mut_ptr();
    let xp = x.map_or(std::ptr::null(), <[u16]>::as_ptr);
    let zero = _mm256_setzero_ps();
    let two = _mm256_set1_ps(2.0);
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 8 <= n {
            let vdy = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(dyp.add(i).cast())),
                16,
            ));
            let mut g = match op {
                UnaryOp::Neg => _mm256_sub_ps(zero, vdy),
                UnaryOp::Square => {
                    let vx = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(xp.add(i).cast())),
                        16,
                    ));
                    _mm256_mul_ps(_mm256_mul_ps(two, vx), vdy)
                }
                UnaryOp::Relu => {
                    let vx = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(xp.add(i).cast())),
                        16,
                    ));
                    let mask = _mm256_cmp_ps(vx, zero, _CMP_GT_OQ);
                    _mm256_and_ps(vdy, mask)
                }
                _ => unreachable!(),
            };
            if accumulate {
                let prev = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(dxp.add(i).cast())),
                    16,
                ));
                g = _mm256_add_ps(prev, g);
            }
            _mm_storeu_si128(dxp.add(i).cast(), crate::cast::f32x8_to_bf16x8(g));
            i += 8;
        }
    }
    while i < n {
        let vdy = bf16_to_f32(dy[i]);
        let g = match op {
            UnaryOp::Neg => -vdy,
            UnaryOp::Square => 2.0 * bf16_to_f32(x.unwrap()[i]) * vdy,
            UnaryOp::Relu => {
                if bf16_to_f32(x.unwrap()[i]) > 0.0 {
                    vdy
                } else {
                    0.0
                }
            }
            _ => unreachable!(),
        };
        dx[i] = f32_to_bf16(if accumulate {
            bf16_to_f32(dx[i]) + g
        } else {
            g
        });
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn bf16_binary_bwd_avx2(
    op: BinaryOp,
    operand: usize,
    other: Option<&[u16]>,
    dy: &[u16],
    dx: &mut [u16],
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let n = dy.len();
    let dyp = dy.as_ptr();
    let dxp = dx.as_mut_ptr();
    let op_p = other.map_or(std::ptr::null(), <[u16]>::as_ptr);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: caller verified equal lengths and AVX2 availability.
    unsafe {
        while i + 8 <= n {
            let vdy = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(dyp.add(i).cast())),
                16,
            ));
            let mut g = match op {
                BinaryOp::Add => vdy,
                BinaryOp::Sub => {
                    if operand == 0 {
                        vdy
                    } else {
                        _mm256_sub_ps(zero, vdy)
                    }
                }
                BinaryOp::Mul => {
                    let vo = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(op_p.add(i).cast())),
                        16,
                    ));
                    _mm256_mul_ps(vdy, vo)
                }
                _ => unreachable!(),
            };
            if accumulate {
                let prev = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(dxp.add(i).cast())),
                    16,
                ));
                g = _mm256_add_ps(prev, g);
            }
            _mm_storeu_si128(dxp.add(i).cast(), crate::cast::f32x8_to_bf16x8(g));
            i += 8;
        }
    }
    while i < n {
        let vdy = bf16_to_f32(dy[i]);
        let g = match op {
            BinaryOp::Add => vdy,
            BinaryOp::Sub => {
                if operand == 0 {
                    vdy
                } else {
                    -vdy
                }
            }
            BinaryOp::Mul => vdy * bf16_to_f32(other.unwrap()[i]),
            _ => unreachable!(),
        };
        dx[i] = f32_to_bf16(if accumulate {
            bf16_to_f32(dx[i]) + g
        } else {
            g
        });
        i += 1;
    }
}

fn half_unary_fwd(op: UnaryOp, dtype: DType, src: &[u16], dst: &mut [u16]) {
    if op == UnaryOp::Neg {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s ^ 0x8000;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if dtype == DType::Bf16 && src.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and equal contiguous lengths checked by plan.
        unsafe { bf16_unary_fwd_avx2(op, src, dst) };
        return;
    }
    let to_f32: fn(u16) -> f32 = if dtype == DType::Bf16 {
        bf16_to_f32
    } else {
        f16_to_f32
    };
    let from_f32: fn(f32) -> u16 = if dtype == DType::Bf16 {
        f32_to_bf16
    } else {
        f32_to_f16
    };
    for (d, &s) in dst.iter_mut().zip(src) {
        let x = to_f32(s);
        let y = match op {
            UnaryOp::Square => x * x,
            UnaryOp::Relu => x.max(0.0),
            _ => unreachable!(),
        };
        *d = from_f32(y);
    }
}

fn half_binary_fwd(op: BinaryOp, dtype: DType, a: &[u16], b: &[u16], dst: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if dtype == DType::Bf16 && a.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and equal contiguous lengths checked by plan.
        unsafe {
            match op {
                BinaryOp::Add => bf16_binary_fwd_avx2::<{ BinaryOp::Add as u8 }>(a, b, dst),
                BinaryOp::Sub => bf16_binary_fwd_avx2::<{ BinaryOp::Sub as u8 }>(a, b, dst),
                BinaryOp::Mul => bf16_binary_fwd_avx2::<{ BinaryOp::Mul as u8 }>(a, b, dst),
                _ => unreachable!(),
            }
        }
        return;
    }
    let to_f32: fn(u16) -> f32 = if dtype == DType::Bf16 {
        bf16_to_f32
    } else {
        f16_to_f32
    };
    let from_f32: fn(f32) -> u16 = if dtype == DType::Bf16 {
        f32_to_bf16
    } else {
        f32_to_f16
    };
    for ((d, &sa), &sb) in dst.iter_mut().zip(a).zip(b) {
        let va = to_f32(sa);
        let vb = to_f32(sb);
        let y = match op {
            BinaryOp::Add => va + vb,
            BinaryOp::Sub => va - vb,
            BinaryOp::Mul => va * vb,
            _ => unreachable!(),
        };
        *d = from_f32(y);
    }
}

fn half_unary_bwd(
    op: UnaryOp,
    dtype: DType,
    x: Option<&[u16]>,
    dy: &[u16],
    dx: &mut [u16],
    accumulate: bool,
) {
    if op == UnaryOp::Neg && !accumulate {
        for (d, &s) in dx.iter_mut().zip(dy) {
            *d = s ^ 0x8000;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if dtype == DType::Bf16 && dy.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and equal contiguous lengths checked by plan.
        unsafe { bf16_unary_bwd_avx2(op, x, dy, dx, accumulate) };
        return;
    }
    let to_f32: fn(u16) -> f32 = if dtype == DType::Bf16 {
        bf16_to_f32
    } else {
        f16_to_f32
    };
    let from_f32: fn(f32) -> u16 = if dtype == DType::Bf16 {
        f32_to_bf16
    } else {
        f32_to_f16
    };
    for i in 0..dy.len() {
        let vdy = to_f32(dy[i]);
        let g = match op {
            UnaryOp::Neg => -vdy,
            UnaryOp::Square => 2.0 * to_f32(x.unwrap()[i]) * vdy,
            UnaryOp::Relu => {
                if to_f32(x.unwrap()[i]) > 0.0 {
                    vdy
                } else {
                    0.0
                }
            }
            _ => unreachable!(),
        };
        dx[i] = from_f32(if accumulate { to_f32(dx[i]) + g } else { g });
    }
}

#[allow(clippy::too_many_arguments)]
fn half_binary_bwd(
    op: BinaryOp,
    operand: usize,
    dtype: DType,
    a: Option<&[u16]>,
    b: Option<&[u16]>,
    dy: &[u16],
    dx: &mut [u16],
    accumulate: bool,
) {
    if !accumulate && (op == BinaryOp::Add || (op == BinaryOp::Sub && operand == 0)) {
        dx.copy_from_slice(dy);
        return;
    }
    if !accumulate && op == BinaryOp::Sub && operand == 1 {
        for (d, &s) in dx.iter_mut().zip(dy) {
            *d = s ^ 0x8000;
        }
        return;
    }
    let other = if op == BinaryOp::Mul {
        if operand == 0 { b } else { a }
    } else {
        None
    };
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if dtype == DType::Bf16 && dy.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and equal contiguous lengths checked by plan.
        unsafe { bf16_binary_bwd_avx2(op, operand, other, dy, dx, accumulate) };
        return;
    }
    let to_f32: fn(u16) -> f32 = if dtype == DType::Bf16 {
        bf16_to_f32
    } else {
        f16_to_f32
    };
    let from_f32: fn(f32) -> u16 = if dtype == DType::Bf16 {
        f32_to_bf16
    } else {
        f32_to_f16
    };
    for i in 0..dy.len() {
        let vdy = to_f32(dy[i]);
        let g = match op {
            BinaryOp::Add => vdy,
            BinaryOp::Sub => {
                if operand == 0 {
                    vdy
                } else {
                    -vdy
                }
            }
            BinaryOp::Mul => vdy * to_f32(other.unwrap()[i]),
            _ => unreachable!(),
        };
        dx[i] = from_f32(if accumulate { to_f32(dx[i]) + g } else { g });
    }
}
