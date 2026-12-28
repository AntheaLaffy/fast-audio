//! Explicit fixed-shape reverse-mode programs; inference APIs do not maintain a tape.
//!
//! ```
//! use fast_audio::{GradientMode, ReduceOp, Shared, Tensor, UnaryOp, autograd::{Binding,Builder}, cpu::{Cpu,Tape}};
//! let mut builder=Builder::new()?;
//! let parameter=builder.leaf([2],true)?;
//! let square=builder.unary(UnaryOp::Square,parameter)?;
//! let loss=builder.reduce(ReduceOp::Mean,square,&[0],false)?;
//! let program=builder.finish(&[loss])?;
//! let owner=Shared::new(Tensor::from_vec([2],vec![1.,2.])?)?;
//! let mut tape=Tape::new(Cpu::Reference,&program,&[Binding::new(parameter,owner.clone())])?;
//! tape.forward()?;
//! tape.backward_scalar(GradientMode::Overwrite)?;
//! assert_eq!(tape.gradient(parameter)?.unwrap().data(),&[1.,2.]);
//! tape.sgd(&[parameter],0.1)?;
//! assert_eq!(owner.read()?.data(),&[0.9,1.8]);
//! # Ok::<(),fast_audio::Error>(())
//! ```
pub(crate) mod backend;
pub(crate) mod engine;
pub(crate) mod fusion;
pub(crate) mod host;
mod prepare;
#[cfg(test)]
mod tests;
pub(crate) mod typed_host;
mod update;

use crate::{
    BinaryOp, BmmSpec, CastSpec, CatSpec, CenteredStftSpec, Conv1dSpec, Conv2dSpec,
    ConvTranspose1dSpec, DType, EmbeddingSpec, GatherSpec, IndexSelectSpec, Layout, NormKind,
    NormSpec, PadMode, PadSpec, ReadGuard, ReduceOp, ReduceSpec, Result, RopeSpec, ScatterAddSpec,
    SdpaMask, SdpaSpec, Shape, Shared, SoftmaxKind, SoftmaxSpec, StftSpec, Tensor, Trackable,
    TypedTensor, UnaryOp, error::invalid,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Builder-branded identity. Equal shapes never make values interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value {
    owner: u64,
    pub(crate) index: usize,
}

#[derive(Clone)]
pub(crate) enum Operation {
    Unary(UnaryOp),
    Binary(BinaryOp),
    Reduce(ReduceSpec),
    Matmul,
    Conv1d(Conv1dSpec),
    Conv2d(Conv2dSpec),
    ConvTranspose1d(ConvTranspose1dSpec),
    ConvTranspose2d(Conv2dSpec),
    ComplexConj,
    ComplexBinary(crate::ComplexBinaryOp),
    ComplexAbs {
        eps: f32,
    },
    Stft {
        spec: StftSpec,
        window: Option<Arc<[f32]>>,
    },
    CenteredStft {
        spec: CenteredStftSpec,
        window: Option<Arc<[f32]>>,
    },
    Istft {
        spec: CenteredStftSpec,
        window: Option<Arc<[f32]>>,
    },
    Norm(NormSpec),
    Softmax(SoftmaxSpec),
    Bmm(BmmSpec),
    Sdpa(SdpaSpec),
    Rope(RopeSpec),
    Pad(PadSpec),
    Cat(CatSpec),
    Cast(CastSpec),
    Embedding(EmbeddingSpec),
    IndexSelect(IndexSelectSpec),
    Gather(GatherSpec),
    ScatterAdd(ScatterAddSpec),
}
pub(crate) enum Kind {
    Leaf,
    Alias(usize),
    Compute {
        operation: Operation,
        inputs: [Option<usize>; 4],
    },
}
pub(crate) struct Definition {
    pub layout: Arc<Layout>,
    pub dtype: DType,
    pub root: usize,
    pub requires_grad: bool,
    pub kind: Kind,
}
pub(crate) struct DefinitionGraph {
    owner: u64,
    pub values: Box<[Definition]>,
    pub roots: Box<[Value]>,
    pub leaves: Box<[Value]>,
    pub forward: Box<[usize]>,
    pub gradient_roots: Box<[bool]>,
}

/// Immutable topology shared by independent CPU and CUDA execution instances.
#[derive(Clone)]
pub struct Program(pub(crate) Arc<DefinitionGraph>);
impl Program {
    pub(crate) fn index(&self, value: Value) -> Result<usize> {
        if value.owner != self.0.owner || value.index >= self.0.values.len() {
            return Err(invalid("value does not belong to this training program"));
        }
        Ok(value.index)
    }
    pub fn roots(&self) -> &[Value] {
        &self.0.roots
    }
    pub fn leaves(&self) -> &[Value] {
        &self.0.leaves
    }
    pub fn layout(&self, value: Value) -> Result<&Layout> {
        Ok(&self.0.values[self.index(value)?].layout)
    }
    pub fn shape(&self, value: Value) -> Result<&Shape> {
        Ok(self.layout(value)?.shape())
    }
    pub fn dtype(&self, value: Value) -> Result<DType> {
        Ok(self.0.values[self.index(value)?].dtype)
    }
    pub fn requires_grad(&self, value: Value) -> Result<bool> {
        Ok(self.0.values[self.index(value)?].requires_grad)
    }
}

/// Append-only checked DAG. Failed operations do not append partial nodes.
pub struct Builder {
    owner: u64,
    values: Vec<Definition>,
    leaves: Vec<Value>,
}
impl Builder {
    pub fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let mut current = NEXT.load(Ordering::Relaxed);
        let owner = loop {
            let next = current
                .checked_add(1)
                .ok_or_else(|| invalid("training builder identity exhausted"))?;
            match NEXT.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break current,
                Err(actual) => current = actual,
            }
        };
        Ok(Self {
            owner,
            values: Vec::new(),
            leaves: Vec::new(),
        })
    }
    fn value(&self, index: usize) -> Value {
        Value {
            owner: self.owner,
            index,
        }
    }
    fn index(&self, value: Value) -> Result<usize> {
        if value.owner != self.owner || value.index >= self.values.len() {
            return Err(invalid("value does not belong to this training builder"));
        }
        Ok(value.index)
    }
    pub fn layout(&self, value: Value) -> Result<&Layout> {
        Ok(&self.values[self.index(value)?].layout)
    }
    pub fn shape(&self, value: Value) -> Result<&Shape> {
        Ok(self.layout(value)?.shape())
    }
    pub fn dtype(&self, value: Value) -> Result<DType> {
        Ok(self.values[self.index(value)?].dtype)
    }
    fn same_dtype(&self, a: usize, b: usize, op: &str) -> Result<DType> {
        let da = self.values[a].dtype;
        let db = self.values[b].dtype;
        if da != db {
            return Err(invalid(format!(
                "training {op} requires matching operand dtypes ({da:?} vs {db:?}); insert an explicit cast"
            )));
        }
        Ok(da)
    }
    fn require_f32(&self, a: usize, op: &str) -> Result<DType> {
        let da = self.values[a].dtype;
        if da != DType::F32 {
            return Err(invalid(format!(
                "training {op} requires DType::F32 input (got {da:?}); insert an explicit cast"
            )));
        }
        Ok(da)
    }
    pub fn leaf(&mut self, shape: impl AsRef<[usize]>, requires_grad: bool) -> Result<Value> {
        self.leaf_typed(shape, DType::F32, requires_grad)
    }
    /// Declare a typed differentiable leaf (`F32`, `Bf16`, `F16`, or `Complex64`).
    pub fn leaf_typed(
        &mut self,
        shape: impl AsRef<[usize]>,
        dtype: DType,
        requires_grad: bool,
    ) -> Result<Value> {
        if !dtype.is_float() && !dtype.is_complex() {
            return Err(invalid(
                "training leaf_typed requires F32, Bf16, F16, or Complex64",
            ));
        }
        let layout = Arc::new(Layout::contiguous(shape)?);
        let index = self.values.len();
        let value = self.value(index);
        self.values.push(Definition {
            layout,
            dtype,
            root: index,
            requires_grad,
            kind: Kind::Leaf,
        });
        self.leaves.push(value);
        Ok(value)
    }

    /// Declare a differentiable Complex64 leaf.
    pub fn complex_leaf(
        &mut self,
        shape: impl AsRef<[usize]>,
        requires_grad: bool,
    ) -> Result<Value> {
        self.leaf_typed(shape, DType::Complex64, requires_grad)
    }

    fn auxiliary_leaf(&mut self, shape: impl AsRef<[usize]>, dtype: DType) -> Result<Value> {
        if !dtype.is_auxiliary() {
            return Err(invalid("auxiliary leaves require I64, U32, or Bool dtype"));
        }
        let layout = Arc::new(Layout::contiguous(shape)?);
        let index = self.values.len();
        let value = self.value(index);
        self.values.push(Definition {
            layout,
            dtype,
            root: index,
            requires_grad: false,
            kind: Kind::Leaf,
        });
        self.leaves.push(value);
        Ok(value)
    }

    /// Declare a non-differentiable signed index input for gather, embedding, or loss targets.
    pub fn index_input(&mut self, shape: impl AsRef<[usize]>) -> Result<Value> {
        self.auxiliary_leaf(shape, DType::I64)
    }

    /// Declare a non-differentiable boolean mask input.
    pub fn mask_input(&mut self, shape: impl AsRef<[usize]>) -> Result<Value> {
        self.auxiliary_leaf(shape, DType::Bool)
    }

    /// Declare a non-differentiable unsigned codebook/index input.
    pub fn u32_input(&mut self, shape: impl AsRef<[usize]>) -> Result<Value> {
        self.auxiliary_leaf(shape, DType::U32)
    }
    /// Explicit floating-point cast between `F32`, `Bf16`, and `F16` (no implicit casts occur).
    pub fn cast(&mut self, input: Value, dst: DType) -> Result<Value> {
        let i = self.index(input)?;
        let spec = CastSpec::new(self.values[i].dtype, dst)?;
        let shape = self.values[i].layout.shape().dims().to_vec();
        self.compute(Operation::Cast(spec), [Some(i), None], &shape, dst)
    }
    fn compute(
        &mut self,
        operation: Operation,
        inputs: [Option<usize>; 2],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Value> {
        self.compute4(operation, [inputs[0], inputs[1], None, None], shape, dtype)
    }
    fn compute3(
        &mut self,
        operation: Operation,
        inputs: [Option<usize>; 3],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Value> {
        self.compute4(
            operation,
            [inputs[0], inputs[1], inputs[2], None],
            shape,
            dtype,
        )
    }
    fn compute4(
        &mut self,
        operation: Operation,
        inputs: [Option<usize>; 4],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Value> {
        if !matches!(
            operation,
            Operation::ComplexConj
                | Operation::ComplexBinary(_)
                | Operation::ComplexAbs { .. }
                | Operation::Embedding(_)
                | Operation::IndexSelect(_)
                | Operation::Gather(_)
                | Operation::ScatterAdd(_)
                | Operation::Rope(_)
                | Operation::Sdpa(_)
        ) && inputs
            .iter()
            .flatten()
            .any(|&i| !self.values[i].dtype.is_float())
        {
            return Err(invalid("real arithmetic requires floating-point inputs"));
        }
        let layout = Arc::new(Layout::contiguous(shape)?);
        let requires_grad = inputs
            .into_iter()
            .flatten()
            .any(|i| self.values[i].requires_grad);
        let index = self.values.len();
        self.values.push(Definition {
            layout,
            dtype,
            root: index,
            requires_grad,
            kind: Kind::Compute { operation, inputs },
        });
        Ok(self.value(index))
    }
    pub fn unary(&mut self, operation: UnaryOp, input: Value) -> Result<Value> {
        let i = self.index(input)?;
        let dtype = self.values[i].dtype;
        let shape = self.values[i].layout.shape().dims().to_vec();
        self.compute(Operation::Unary(operation), [Some(i), None], &shape, dtype)
    }
    pub fn binary(&mut self, operation: BinaryOp, left: Value, right: Value) -> Result<Value> {
        let a = self.index(left)?;
        let b = self.index(right)?;
        let dtype = self.same_dtype(a, b, "binary")?;
        let shape =
            crate::pointwise::broadcast_dims(&[&self.values[a].layout, &self.values[b].layout])?;
        self.compute(
            Operation::Binary(operation),
            [Some(a), Some(b)],
            &shape,
            dtype,
        )
    }

    /// Elementwise complex conjugation. Complex gradients use the real Euclidean adjoint.
    pub fn complex_conj(&mut self, input: Value) -> Result<Value> {
        let i = self.index(input)?;
        if self.values[i].dtype != DType::Complex64 {
            return Err(invalid("complex_conj requires a Complex64 input"));
        }
        let shape = self.values[i].layout.shape().dims().to_vec();
        self.compute(
            Operation::ComplexConj,
            [Some(i), None],
            &shape,
            DType::Complex64,
        )
    }

    /// Broadcasted elementwise complex arithmetic.
    pub fn complex_binary(
        &mut self,
        operation: crate::ComplexBinaryOp,
        left: Value,
        right: Value,
    ) -> Result<Value> {
        let a = self.index(left)?;
        let b = self.index(right)?;
        if self.values[a].dtype != DType::Complex64 || self.values[b].dtype != DType::Complex64 {
            return Err(invalid("complex_binary requires Complex64 operands"));
        }
        let shape =
            crate::pointwise::broadcast_dims(&[&self.values[a].layout, &self.values[b].layout])?;
        self.compute(
            Operation::ComplexBinary(operation),
            [Some(a), Some(b)],
            &shape,
            DType::Complex64,
        )
    }

    /// Epsilon-stabilized magnitude of a Complex64 tensor, returning FP32 values.
    pub fn complex_abs(&mut self, input: Value, eps: f32) -> Result<Value> {
        let i = self.index(input)?;
        if self.values[i].dtype != DType::Complex64 {
            return Err(invalid("complex_abs requires a Complex64 input"));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "complex_abs epsilon must be finite and nonnegative",
            ));
        }
        let shape = self.values[i].layout.shape().dims().to_vec();
        self.compute(
            Operation::ComplexAbs { eps },
            [Some(i), None],
            &shape,
            DType::F32,
        )
    }
    pub fn reduce(
        &mut self,
        operation: ReduceOp,
        input: Value,
        axes: &[usize],
        keep_dims: bool,
    ) -> Result<Value> {
        let i = self.index(input)?;
        let dtype = self.values[i].dtype;
        let spec = ReduceSpec::new(operation, self.values[i].layout.shape(), axes, keep_dims)?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(Operation::Reduce(spec), [Some(i), None], &shape, dtype)
    }
    pub fn matmul(&mut self, left: Value, right: Value) -> Result<Value> {
        let a = self.index(left)?;
        let b = self.index(right)?;
        let dtype = self.same_dtype(a, b, "matmul")?;
        let &[m, k] = self.values[a].layout.shape().dims() else {
            return Err(invalid("training matmul left must be rank two"));
        };
        let &[bk, n] = self.values[b].layout.shape().dims() else {
            return Err(invalid("training matmul right must be rank two"));
        };
        if k != bk {
            return Err(invalid("training matmul contraction differs"));
        }
        self.compute(Operation::Matmul, [Some(a), Some(b)], &[m, n], dtype)
    }
    pub fn conv1d(
        &mut self,
        input: Value,
        weight: Value,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let b = self.index(weight)?;
        let dtype = self.same_dtype(a, b, "conv1d")?;
        let &[batch, in_channels, input_len] = self.values[a].layout.shape().dims() else {
            return Err(invalid("training conv1d input must be rank three"));
        };
        let &[out_channels, in_per_group, kernel] = self.values[b].layout.shape().dims() else {
            return Err(invalid("training conv1d weight must be rank three"));
        };
        if groups == 0
            || in_channels % groups != 0
            || out_channels % groups != 0
            || in_per_group != in_channels / groups
        {
            return Err(invalid("training conv1d channel/group mismatch"));
        }
        let spec = Conv1dSpec {
            batch,
            in_channels,
            out_channels,
            input_len,
            kernel,
            stride,
            padding,
            dilation,
            groups,
        };
        let shape = spec.output_shape()?;
        self.compute(Operation::Conv1d(spec), [Some(a), Some(b)], &shape, dtype)
    }
    pub fn conv2d(
        &mut self,
        input: Value,
        weight: Value,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let b = self.index(weight)?;
        let dtype = self.same_dtype(a, b, "conv2d")?;
        let &[batch, in_channels, ih, iw] = self.values[a].layout.shape().dims() else {
            return Err(invalid("training conv2d input must be rank four"));
        };
        let &[out_channels, in_per_group, kh, kw] = self.values[b].layout.shape().dims() else {
            return Err(invalid("training conv2d weight must be rank four"));
        };
        if groups == 0
            || in_channels % groups != 0
            || out_channels % groups != 0
            || in_per_group != in_channels / groups
        {
            return Err(invalid("training conv2d channel/group mismatch"));
        }
        let spec = Conv2dSpec {
            batch,
            in_channels,
            out_channels,
            input: [ih, iw],
            kernel: [kh, kw],
            stride,
            padding,
            dilation,
            groups,
            transposed: false,
            output_padding: [0, 0],
        };
        let shape = spec.output_shape()?;
        self.compute(Operation::Conv2d(spec), [Some(a), Some(b)], &shape, dtype)
    }
    /// Unnormalized one-sided STFT with optional snapshotted length-`fft_size` window.
    pub fn stft(
        &mut self,
        input: Value,
        fft_size: usize,
        hop: usize,
        window: Option<&Tensor>,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.require_f32(a, "STFT")?;
        let &[batch, input_len] = self.values[a].layout.shape().dims() else {
            return Err(invalid(
                "training STFT input must be rank two [batch, samples]",
            ));
        };
        let spec = StftSpec {
            batch,
            input_len,
            fft_size,
            hop,
        };
        let shape = spec.output_shape()?;
        let window = match window {
            Some(w) => Some(Arc::<[f32]>::from(spec.checked_window(w)?)),
            None => None,
        };
        self.compute(
            Operation::Stft { spec, window },
            [Some(a), None],
            &shape,
            dtype,
        )
    }
    /// Reflect-centered one-sided STFT with optional snapshotted length-`fft_size` window.
    pub fn centered_stft(
        &mut self,
        input: Value,
        fft_size: usize,
        hop: usize,
        window: Option<&Tensor>,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.require_f32(a, "centered STFT")?;
        let &[batch, input_len] = self.values[a].layout.shape().dims() else {
            return Err(invalid(
                "training centered STFT input must be rank two [batch, samples]",
            ));
        };
        let spec = StftSpec {
            batch,
            input_len,
            fft_size,
            hop,
        }
        .centered()?;
        let window = match window {
            Some(w) => Some(Arc::<[f32]>::from(spec.spec().checked_window(w)?)),
            None => None,
        };
        let shape = spec.output_shape();
        self.compute(
            Operation::CenteredStft { spec, window },
            [Some(a), None],
            &shape,
            dtype,
        )
    }
    /// Reflect-centered inverse STFT with NOLA validation and optional snapshotted window.
    pub fn istft(
        &mut self,
        spectrum: Value,
        output_len: usize,
        fft_size: usize,
        hop: usize,
        window: Option<&Tensor>,
    ) -> Result<Value> {
        let a = self.index(spectrum)?;
        let dtype = self.require_f32(a, "iSTFT")?;
        let &[batch, frames, bins, pair] = self.values[a].layout.shape().dims() else {
            return Err(invalid(
                "training iSTFT spectrum must be rank four [batch, frames, bins, 2]",
            ));
        };
        let spec = StftSpec {
            batch,
            input_len: output_len,
            fft_size,
            hop,
        }
        .centered()?;
        if frames != spec.frames() || bins != spec.bins() || pair != 2 {
            return Err(invalid("training iSTFT spectrum shape differs from spec"));
        }
        let coeffs = match window {
            Some(w) => spec.spec().checked_window(w)?,
            None => spec.spec().window(),
        };
        spec.normalization(&coeffs)?;
        let window = window.map(|_| Arc::<[f32]>::from(coeffs));
        let shape = spec.input_shape();
        self.compute(
            Operation::Istft { spec, window },
            [Some(a), None],
            &shape,
            dtype,
        )
    }
    /// Parameter-free LayerNorm over the last `normalized_dims` axes.
    pub fn layer_norm(&mut self, input: Value, normalized_dims: usize, eps: f32) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        let spec = NormSpec::new(
            NormKind::LayerNorm,
            self.values[a].layout.shape(),
            normalized_dims,
            eps,
        )?;
        let shape = spec.shape().dims().to_vec();
        self.compute(Operation::Norm(spec), [Some(a), None], &shape, dtype)
    }
    /// Parameter-free RmsNorm over the last `normalized_dims` axes.
    pub fn rms_norm(&mut self, input: Value, normalized_dims: usize, eps: f32) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        let spec = NormSpec::new(
            NormKind::RmsNorm,
            self.values[a].layout.shape(),
            normalized_dims,
            eps,
        )?;
        let shape = spec.shape().dims().to_vec();
        self.compute(Operation::Norm(spec), [Some(a), None], &shape, dtype)
    }
    /// Parameter-free GroupNorm over `[N, C, ...]` split into `num_groups` channel groups.
    pub fn group_norm(&mut self, input: Value, num_groups: usize, eps: f32) -> Result<Value> {
        let a = self.index(input)?;
        let orig_dims = self.values[a].layout.shape().dims().to_vec();
        if orig_dims.len() < 2 || num_groups == 0 || !orig_dims[1].is_multiple_of(num_groups) {
            return Err(invalid(
                "group_norm requires rank >= 2, num_groups > 0, and C % num_groups == 0",
            ));
        }
        let mut grouped = Vec::with_capacity(orig_dims.len() + 1);
        grouped.push(orig_dims[0]);
        grouped.push(num_groups);
        grouped.push(orig_dims[1] / num_groups);
        grouped.extend_from_slice(&orig_dims[2..]);
        let reshaped = self.reshape(input, &grouped)?;
        let normed = self.layer_norm(reshaped, orig_dims.len() - 1, eps)?;
        self.reshape(normed, &orig_dims)
    }
    /// Numerically stable Softmax along `axis`.
    pub fn softmax(&mut self, input: Value, axis: usize) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        let spec = SoftmaxSpec::new(SoftmaxKind::Softmax, self.values[a].layout.shape(), axis)?;
        let shape = spec.shape().dims().to_vec();
        self.compute(Operation::Softmax(spec), [Some(a), None], &shape, dtype)
    }
    /// Numerically stable LogSoftmax along `axis`.
    pub fn log_softmax(&mut self, input: Value, axis: usize) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        let spec = SoftmaxSpec::new(SoftmaxKind::LogSoftmax, self.values[a].layout.shape(), axis)?;
        let shape = spec.shape().dims().to_vec();
        self.compute(Operation::Softmax(spec), [Some(a), None], &shape, dtype)
    }
    /// Arbitrary-rank (`rank >= 2`) broadcast batched matrix multiplication (`left @ right`).
    pub fn bmm(&mut self, left: Value, right: Value) -> Result<Value> {
        let a = self.index(left)?;
        let b = self.index(right)?;
        let dtype = self.same_dtype(a, b, "bmm")?;
        let spec = BmmSpec::new(self.values[a].layout.shape(), self.values[b].layout.shape())?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(Operation::Bmm(spec), [Some(a), Some(b)], &shape, dtype)
    }
    /// Fused Flash-style Scaled Dot-Product Attention (`Q: [B,H,Tq,D]`, `K,V: [B,H_kv,Tk,D]`).
    pub fn sdpa(
        &mut self,
        query: Value,
        key: Value,
        value: Value,
        scale: Option<f32>,
        is_causal: bool,
    ) -> Result<Value> {
        let iq = self.index(query)?;
        let ik = self.index(key)?;
        let iv = self.index(value)?;
        let dtype = self.same_dtype(iq, ik, "sdpa")?;
        self.same_dtype(iq, iv, "sdpa")?;
        let &[bq, hq, tq, dq] = self.values[iq].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa query must be rank four [B, H, Tq, D]",
            ));
        };
        let &[bk, hk, tk, dk] = self.values[ik].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa key must be rank four [B, H_kv, Tk, D]",
            ));
        };
        let &[bv, hv, tv, dv] = self.values[iv].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa value must be rank four [B, H_kv, Tk, D]",
            ));
        };
        if bq != bk || bq != bv || hk != hv || tk != tv || dq != dk || dq != dv {
            return Err(invalid("training sdpa Q/K/V shapes are incompatible"));
        }
        let spec = SdpaSpec::new(bq, hq, hk, tq, tk, dq, scale, is_causal)?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute3(
            Operation::Sdpa(spec),
            [Some(iq), Some(ik), Some(iv)],
            &shape,
            dtype,
        )
    }
    #[allow(clippy::type_complexity)]
    fn validate_sdpa_qkv(
        &self,
        query: Value,
        key: Value,
        value: Value,
    ) -> Result<(
        usize,
        usize,
        usize,
        DType,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    )> {
        let iq = self.index(query)?;
        let ik = self.index(key)?;
        let iv = self.index(value)?;
        let dtype = self.same_dtype(iq, ik, "sdpa")?;
        self.same_dtype(iq, iv, "sdpa")?;
        if !dtype.is_float() {
            return Err(invalid("training sdpa requires floating-point Q/K/V"));
        }
        let &[bq, hq, tq, dq] = self.values[iq].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa query must be rank four [B, H, Tq, D]",
            ));
        };
        let &[bk, hk, tk, dk] = self.values[ik].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa key must be rank four [B, H_kv, Tk, D]",
            ));
        };
        let &[bv, hv, tv, dv] = self.values[iv].layout.shape().dims() else {
            return Err(invalid(
                "training sdpa value must be rank four [B, H_kv, Tk, D]",
            ));
        };
        if bq != bk || bq != bv || hk != hv || tk != tv || dq != dk || dq != dv {
            return Err(invalid("training sdpa Q/K/V shapes are incompatible"));
        }
        Ok((iq, ik, iv, dtype, bq, hq, hk, tq, tk, dq))
    }
    /// Block-skipping sliding-window Scaled Dot-Product Attention (`i - left <= j <= i + right`).
    pub fn sdpa_window(
        &mut self,
        query: Value,
        key: Value,
        value: Value,
        scale: Option<f32>,
        left: usize,
        right: Option<usize>,
    ) -> Result<Value> {
        let (iq, ik, iv, dtype, bq, hq, hk, tq, tk, dq) =
            self.validate_sdpa_qkv(query, key, value)?;
        let spec = SdpaSpec::new_masked(
            bq,
            hq,
            hk,
            tq,
            tk,
            dq,
            scale,
            SdpaMask::SlidingWindow { left, right },
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute3(
            Operation::Sdpa(spec),
            [Some(iq), Some(ik), Some(iv)],
            &shape,
            dtype,
        )
    }
    /// Block-skipping streaming chunk Scaled Dot-Product Attention.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_chunk(
        &mut self,
        query: Value,
        key: Value,
        value: Value,
        scale: Option<f32>,
        chunk_size: usize,
        left_chunks: usize,
        causal_in_chunk: bool,
    ) -> Result<Value> {
        let (iq, ik, iv, dtype, bq, hq, hk, tq, tk, dq) =
            self.validate_sdpa_qkv(query, key, value)?;
        let spec = SdpaSpec::new_masked(
            bq,
            hq,
            hk,
            tq,
            tk,
            dq,
            scale,
            SdpaMask::StreamingChunk {
                chunk_size,
                left_chunks,
                causal_in_chunk,
            },
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute3(
            Operation::Sdpa(spec),
            [Some(iq), Some(ik), Some(iv)],
            &shape,
            dtype,
        )
    }
    /// Block-skipping Sequence Packing SDPA driven by 1D `cu_seqlens` (`U32`/`I64`, length `max_segments + 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_packed(
        &mut self,
        query: Value,
        key: Value,
        value: Value,
        cu_seqlens: Value,
        scale: Option<f32>,
        is_causal: bool,
        window_left: Option<usize>,
    ) -> Result<Value> {
        let (iq, ik, iv, dtype, bq, hq, hk, tq, tk, dq) =
            self.validate_sdpa_qkv(query, key, value)?;
        let icu = self.index(cu_seqlens)?;
        if !matches!(self.values[icu].dtype, DType::U32 | DType::I64) {
            return Err(invalid("sdpa_packed cu_seqlens must have U32 or I64 dtype"));
        }
        let dims = self.values[icu].layout.shape().dims();
        if dims.len() != 1 || dims[0] < 2 {
            return Err(invalid(
                "sdpa_packed cu_seqlens must be rank-1 [max_segments + 1] with length >= 2",
            ));
        }
        let spec = SdpaSpec::new_masked(
            bq,
            hq,
            hk,
            tq,
            tk,
            dq,
            scale,
            SdpaMask::PackedCuSeqlens {
                max_segments: dims[0] - 1,
                is_causal,
                window_left,
            },
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute4(
            Operation::Sdpa(spec),
            [Some(iq), Some(ik), Some(iv), Some(icu)],
            &shape,
            dtype,
        )
    }
    /// Arbitrary masked SDPA accepting a 2D `[Tq, Tk]` or broadcastable 4D `[1|B, 1|H, Tq, Tk]`
    /// `Bool` mask (`mask_input`) or floating-point (`F32`/`Bf16`/`F16`) additive bias tensor.
    pub fn sdpa_masked(
        &mut self,
        query: Value,
        key: Value,
        value: Value,
        attn_mask: Value,
        scale: Option<f32>,
    ) -> Result<Value> {
        let (iq, ik, iv, dtype, bq, hq, hk, tq, tk, dq) =
            self.validate_sdpa_qkv(query, key, value)?;
        let im = self.index(attn_mask)?;
        let (mask_batch, mask_heads) = crate::sdpa_masked::infer_mask_batch_heads(
            self.values[im].layout.shape(),
            bq,
            hq,
            tq,
            tk,
        )?;
        let m_dtype = self.values[im].dtype;
        let mask = if m_dtype == DType::Bool {
            SdpaMask::BoolMask {
                mask_batch,
                mask_heads,
            }
        } else if m_dtype.is_float() {
            SdpaMask::AdditiveBias {
                mask_batch,
                mask_heads,
                bias_dtype: m_dtype,
            }
        } else {
            return Err(invalid(
                "sdpa_masked attn_mask must have Bool, F32, Bf16, or F16 dtype",
            ));
        };
        let spec = SdpaSpec::new_masked(bq, hq, hk, tq, tk, dq, scale, mask)?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute4(
            Operation::Sdpa(spec),
            [Some(iq), Some(ik), Some(iv), Some(im)],
            &shape,
            dtype,
        )
    }
    /// Differentiable 4D Rotary Positional Embedding (`RoPE`, half-split layout).
    pub fn rope(
        &mut self,
        input: Value,
        seq_axis: usize,
        rotary_dim: Option<usize>,
        base: f32,
        position_offset: usize,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        if !dtype.is_float() {
            return Err(invalid("training rope requires floating-point input"));
        }
        let spec = RopeSpec::new(
            self.values[a].layout.shape(),
            seq_axis,
            rotary_dim,
            base,
            position_offset,
        )?;
        let shape = spec.shape().dims().to_vec();
        self.compute(Operation::Rope(spec), [Some(a), None], &shape, dtype)
    }
    /// Differentiable 4D `RoPE` with explicit layout (`HalfSplit`/`Interleaved`), NTK/YaRN scaling,
    /// optional packed `cu_seqlens` (`U32`/`I64`, per-segment position reset), and optional dynamic
    /// device/host scalar `pos_offset` (`U32`/`I64`, shape `[1]` or `[]`).
    pub fn rope_with_spec(
        &mut self,
        input: Value,
        spec: RopeSpec,
        cu_seqlens: Option<Value>,
        pos_offset: Option<Value>,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        if !dtype.is_float() {
            return Err(invalid("training rope requires floating-point input"));
        }
        if self.values[a].layout.shape() != spec.shape() {
            return Err(invalid("training rope input shape differs from RopeSpec"));
        }
        let cu_idx = match cu_seqlens {
            Some(v) => {
                let i = self.index(v)?;
                if !matches!(self.values[i].dtype, DType::I64 | DType::U32) {
                    return Err(invalid("rope cu_seqlens must have I64 or U32 dtype"));
                }
                let dims = self.values[i].layout.shape().dims();
                if dims.len() != 1 || dims[0] < 2 {
                    return Err(invalid(
                        "rope cu_seqlens must be rank-1 [max_segments + 1] with length >= 2",
                    ));
                }
                if let Some(max_s) = spec.max_segments() {
                    if dims[0] != max_s + 1 {
                        return Err(invalid(
                            "rope cu_seqlens length must equal spec.max_segments() + 1",
                        ));
                    }
                }
                Some(i)
            }
            None => {
                if spec.max_segments().is_some() {
                    return Err(invalid(
                        "rope spec declares packed segments but cu_seqlens was not supplied",
                    ));
                }
                None
            }
        };
        let off_idx = match pos_offset {
            Some(v) => {
                let i = self.index(v)?;
                if !matches!(self.values[i].dtype, DType::I64 | DType::U32) {
                    return Err(invalid("rope pos_offset must have I64 or U32 dtype"));
                }
                if self.values[i].layout.shape().len() != 1 {
                    return Err(invalid(
                        "rope pos_offset must have exactly 1 element (shape [] or [1])",
                    ));
                }
                Some(i)
            }
            None => None,
        };
        let shape = spec.shape().dims().to_vec();
        self.compute3(
            Operation::Rope(spec),
            [Some(a), cu_idx, off_idx],
            &shape,
            dtype,
        )
    }
    /// Differentiable 1D transposed convolution (`X: [N,C_in,L]`, `W: [C_in,C_out/g,K]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &mut self,
        input: Value,
        weight: Value,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let b = self.index(weight)?;
        let dtype = self.same_dtype(a, b, "conv_transpose1d")?;
        let &[batch, in_channels, input_len] = self.values[a].layout.shape().dims() else {
            return Err(invalid(
                "training conv_transpose1d input must be rank three",
            ));
        };
        let &[w_in, out_per_group, kernel] = self.values[b].layout.shape().dims() else {
            return Err(invalid(
                "training conv_transpose1d weight must be rank three",
            ));
        };
        if groups == 0 || w_in != in_channels || in_channels % groups != 0 {
            return Err(invalid("training conv_transpose1d channel/group mismatch"));
        }
        let out_channels = out_per_group
            .checked_mul(groups)
            .ok_or_else(|| invalid("conv_transpose1d out_channels overflow"))?;
        let spec = ConvTranspose1dSpec {
            batch,
            in_channels,
            out_channels,
            input_len,
            kernel,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        let shape = spec.output_shape()?;
        self.compute(
            Operation::ConvTranspose1d(spec),
            [Some(a), Some(b)],
            &shape,
            dtype,
        )
    }
    /// Differentiable 2D transposed convolution (`X: [N,C_in,H,W]`, `W: [C_in,C_out/g,Kh,Kw]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d(
        &mut self,
        input: Value,
        weight: Value,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Result<Value> {
        let a = self.index(input)?;
        let b = self.index(weight)?;
        let dtype = self.same_dtype(a, b, "conv_transpose2d")?;
        let &[batch, in_channels, ih, iw] = self.values[a].layout.shape().dims() else {
            return Err(invalid("training conv_transpose2d input must be rank four"));
        };
        let &[w_in, out_per_group, kh, kw] = self.values[b].layout.shape().dims() else {
            return Err(invalid(
                "training conv_transpose2d weight must be rank four",
            ));
        };
        if groups == 0 || w_in != in_channels || in_channels % groups != 0 {
            return Err(invalid("training conv_transpose2d channel/group mismatch"));
        }
        let out_channels = out_per_group
            .checked_mul(groups)
            .ok_or_else(|| invalid("conv_transpose2d out_channels overflow"))?;
        let spec = Conv2dSpec {
            batch,
            in_channels,
            out_channels,
            input: [ih, iw],
            kernel: [kh, kw],
            stride,
            padding,
            dilation,
            groups,
            transposed: true,
            output_padding,
        };
        let shape = spec.output_shape()?;
        self.compute(
            Operation::ConvTranspose2d(spec),
            [Some(a), Some(b)],
            &shape,
            dtype,
        )
    }
    /// Differentiable per-axis `Pad` (`Constant`, `Reflect`, or `Replicate`).
    pub fn pad(&mut self, input: Value, pads: &[(usize, usize)], mode: PadMode) -> Result<Value> {
        let a = self.index(input)?;
        let dtype = self.values[a].dtype;
        let spec = PadSpec::new(self.values[a].layout.shape(), pads, mode)?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(Operation::Pad(spec), [Some(a), None], &shape, dtype)
    }
    /// Differentiable binary concatenation along `axis`.
    pub fn cat(&mut self, left: Value, right: Value, axis: usize) -> Result<Value> {
        let a = self.index(left)?;
        let b = self.index(right)?;
        let dtype = self.same_dtype(a, b, "cat")?;
        let spec = CatSpec::new(
            self.values[a].layout.shape(),
            self.values[b].layout.shape(),
            axis,
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(Operation::Cat(spec), [Some(a), Some(b)], &shape, dtype)
    }
    /// Convenience multi-tensor concatenation chaining `cat` along `axis`.
    pub fn cat_all(&mut self, inputs: &[Value], axis: usize) -> Result<Value> {
        if inputs.is_empty() {
            return Err(invalid("cat_all requires at least one input"));
        }
        let mut acc = inputs[0];
        for &next in &inputs[1..] {
            acc = self.cat(acc, next, axis)?;
        }
        Ok(acc)
    }
    /// Differentiable token/codebook `Embedding` lookup (`table[V, D]`, `indices[...] -> [..., D]`).
    ///
    /// Supports `F32`, `Bf16`, and `F16` tables indexed by `I64` (`index_input`) or `U32`
    /// (`u32_input`) auxiliary leaves with optional `padding_idx` excluded from `dTable`.
    pub fn embedding(
        &mut self,
        table: Value,
        indices: Value,
        padding_idx: Option<i64>,
    ) -> Result<Value> {
        let t = self.index(table)?;
        let idx = self.index(indices)?;
        let dtype = self.values[t].dtype;
        if !dtype.is_float() {
            return Err(invalid("embedding table must have floating-point dtype"));
        }
        if !matches!(self.values[idx].dtype, DType::I64 | DType::U32) {
            return Err(invalid("embedding indices must have I64 or U32 dtype"));
        }
        let &[vocab_size, embed_dim] = self.values[t].layout.shape().dims() else {
            return Err(invalid(
                "embedding table must be rank two [vocab_size, embed_dim]",
            ));
        };
        let spec = EmbeddingSpec::new(
            vocab_size,
            embed_dim,
            self.values[idx].layout.shape(),
            padding_idx,
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(
            Operation::Embedding(spec),
            [Some(t), Some(idx)],
            &shape,
            dtype,
        )
    }
    /// Differentiable 1D slice selection along `axis` (`input[...S...]`, `indices[K]` -> `[...K...]`).
    pub fn index_select(&mut self, input: Value, axis: usize, indices: Value) -> Result<Value> {
        let x = self.index(input)?;
        let idx = self.index(indices)?;
        let dtype = self.values[x].dtype;
        if !dtype.is_float() {
            return Err(invalid("index_select input must have floating-point dtype"));
        }
        if !matches!(self.values[idx].dtype, DType::I64 | DType::U32) {
            return Err(invalid("index_select indices must have I64 or U32 dtype"));
        }
        let &[num_indices] = self.values[idx].layout.shape().dims() else {
            return Err(invalid("index_select indices must be rank one [K]"));
        };
        let spec = IndexSelectSpec::new(self.values[x].layout.shape(), axis, num_indices)?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(
            Operation::IndexSelect(spec),
            [Some(x), Some(idx)],
            &shape,
            dtype,
        )
    }
    /// Differentiable arbitrary-axis `Gather` (`out[i] = input[...index[i]...]`).
    pub fn gather(&mut self, input: Value, axis: usize, indices: Value) -> Result<Value> {
        let x = self.index(input)?;
        let idx = self.index(indices)?;
        let dtype = self.values[x].dtype;
        if !dtype.is_float() {
            return Err(invalid("gather input must have floating-point dtype"));
        }
        if !matches!(self.values[idx].dtype, DType::I64 | DType::U32) {
            return Err(invalid("gather indices must have I64 or U32 dtype"));
        }
        let spec = GatherSpec::new(
            self.values[x].layout.shape(),
            axis,
            self.values[idx].layout.shape(),
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute(Operation::Gather(spec), [Some(x), Some(idx)], &shape, dtype)
    }
    /// Differentiable deterministic arbitrary-axis `ScatterAdd` onto an explicit differentiable `base`.
    pub fn scatter_add(
        &mut self,
        base: Value,
        axis: usize,
        indices: Value,
        src: Value,
    ) -> Result<Value> {
        let b = self.index(base)?;
        let idx = self.index(indices)?;
        let s = self.index(src)?;
        let dtype = self.same_dtype(b, s, "scatter_add")?;
        if !dtype.is_float() {
            return Err(invalid(
                "scatter_add base and src must have floating-point dtype",
            ));
        }
        if !matches!(self.values[idx].dtype, DType::I64 | DType::U32) {
            return Err(invalid("scatter_add indices must have I64 or U32 dtype"));
        }
        if self.values[s].layout.shape() != self.values[idx].layout.shape() {
            return Err(invalid("scatter_add src and indices shapes must match"));
        }
        let spec = ScatterAddSpec::new(
            self.values[b].layout.shape(),
            axis,
            self.values[idx].layout.shape(),
        )?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute3(
            Operation::ScatterAdd(spec),
            [Some(s), Some(idx), Some(b)],
            &shape,
            dtype,
        )
    }
    /// Differentiable deterministic arbitrary-axis `ScatterAdd` starting from zeros.
    pub fn scatter_add_zeros(
        &mut self,
        output_shape: impl AsRef<[usize]>,
        axis: usize,
        indices: Value,
        src: Value,
    ) -> Result<Value> {
        let idx = self.index(indices)?;
        let s = self.index(src)?;
        let dtype = self.values[s].dtype;
        if !dtype.is_float() {
            return Err(invalid(
                "scatter_add_zeros src must have floating-point dtype",
            ));
        }
        if !matches!(self.values[idx].dtype, DType::I64 | DType::U32) {
            return Err(invalid(
                "scatter_add_zeros indices must have I64 or U32 dtype",
            ));
        }
        if self.values[s].layout.shape() != self.values[idx].layout.shape() {
            return Err(invalid(
                "scatter_add_zeros src and indices shapes must match",
            ));
        }
        let out_shape = Shape::new(output_shape)?;
        let spec = ScatterAddSpec::new(&out_shape, axis, self.values[idx].layout.shape())?;
        let shape = spec.output_shape().dims().to_vec();
        self.compute3(
            Operation::ScatterAdd(spec),
            [Some(s), Some(idx), None],
            &shape,
            dtype,
        )
    }
    fn alias(&mut self, input: Value, layout: Layout, detach: bool) -> Result<Value> {
        let i = self.index(input)?;
        let source = &self.values[i];
        layout.validate_storage(self.values[source.root].layout.shape().len())?;
        let definition = Definition {
            layout: Arc::new(layout),
            dtype: source.dtype,
            root: source.root,
            requires_grad: source.requires_grad && !detach,
            kind: Kind::Alias(i),
        };
        let index = self.values.len();
        self.values.push(definition);
        Ok(self.value(index))
    }
    /// Explicit absolute storage-root layout; does not materialize the view.
    pub fn view(&mut self, input: Value, layout: &Layout) -> Result<Value> {
        self.alias(input, layout.clone(), false)
    }
    pub fn permute(&mut self, input: Value, axes: &[usize]) -> Result<Value> {
        self.alias(input, self.layout(input)?.permute(axes)?, false)
    }
    pub fn slice(
        &mut self,
        input: Value,
        axis: usize,
        start: usize,
        count: usize,
        step: isize,
    ) -> Result<Value> {
        self.alias(
            input,
            self.layout(input)?.slice(axis, start, count, step)?,
            false,
        )
    }
    pub fn broadcast_to(&mut self, input: Value, shape: impl AsRef<[usize]>) -> Result<Value> {
        self.alias(input, self.layout(input)?.broadcast_to(shape)?, false)
    }
    pub fn reshape(&mut self, input: Value, shape: impl AsRef<[usize]>) -> Result<Value> {
        self.alias(input, self.layout(input)?.reshape(shape)?, false)
    }
    pub fn detach(&mut self, input: Value) -> Result<Value> {
        self.alias(input, self.layout(input)?.clone(), true)
    }
    pub fn finish(self, roots: &[Value]) -> Result<Program> {
        if roots.is_empty() {
            return Err(invalid("training program needs an output root"));
        }
        for &v in roots {
            self.index(v)?;
        }
        let mut reachable = vec![false; self.values.len()];
        let mut gradients = reachable.clone();
        for &v in roots {
            reachable[v.index] = true;
            if self.values[v.index].requires_grad {
                gradients[self.values[v.index].root] = true;
            }
        }
        for i in (0..self.values.len()).rev() {
            let value = &self.values[i];
            if reachable[i] {
                match &value.kind {
                    Kind::Alias(source) => reachable[*source] = true,
                    Kind::Compute { inputs, .. } => {
                        for source in inputs.iter().flatten() {
                            reachable[*source] = true;
                        }
                    }
                    Kind::Leaf => (),
                }
            }
            if gradients[i] {
                if let Kind::Compute { inputs, .. } = &value.kind {
                    for &source in inputs.iter().flatten() {
                        if self.values[source].requires_grad {
                            gradients[self.values[source].root] = true;
                        }
                    }
                }
            }
        }
        let forward = self
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                (reachable[i] && matches!(v.kind, Kind::Compute { .. })).then_some(i)
            })
            .collect();
        Ok(Program(Arc::new(DefinitionGraph {
            owner: self.owner,
            values: self.values.into_boxed_slice(),
            roots: roots.into(),
            leaves: self.leaves.into_boxed_slice(),
            forward,
            gradient_roots: gradients.into_boxed_slice(),
        })))
    }
}

/// Exact leaf binding. Shared ownership does not copy its payload.
pub struct Binding<T: Trackable> {
    pub(crate) value: Value,
    pub(crate) owner: Shared<T>,
}
impl<T: Trackable> Binding<T> {
    pub fn new(value: Value, owner: Shared<T>) -> Self {
        Self { value, owner }
    }
}
/// Borrowed root seed with geometry fixed by preparation.
pub struct Seed<'a, T: Trackable> {
    pub(crate) value: Value,
    pub(crate) tensor: &'a T,
    pub(crate) layout: &'a Layout,
}
impl<'a, T: Trackable> Seed<'a, T> {
    pub fn new(value: Value, tensor: &'a T, layout: &'a Layout) -> Self {
        Self {
            value,
            tensor,
            layout,
        }
    }
}
pub struct PrepareOptions<'a> {
    pub seed_layouts: Option<&'a [Layout]>,
    pub view_index_limit_bytes: usize,
}
impl Default for PrepareOptions<'_> {
    fn default() -> Self {
        Self {
            seed_layouts: None,
            view_index_limit_bytes: 16 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientStatus {
    Unused,
    Uncomputed,
    Valid,
    Invalid,
}
/// Explicit payload/plan accounting; fixed control headers and vendor internals excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resources {
    pub activation_bytes: usize,
    pub gradient_bytes: usize,
    pub edge_scratch_bytes: usize,
    pub scalar_seed_bytes: usize,
    pub operator_workspace_bytes: usize,
    pub view_index_bytes: usize,
    pub operator_host_metadata_bytes: usize,
    pub max_static_shared_bytes_per_block: usize,
}
/// Output access keeps the tape and original shared owner immutably borrowed.
///
/// ```compile_fail
/// use fast_audio::{Shared,Tensor,autograd::{Binding,Builder},cpu::{Cpu,Tape}};
/// let mut builder=Builder::new().unwrap();
/// let root=builder.leaf([1],false).unwrap();
/// let program=builder.finish(&[root]).unwrap();
/// let owner=Shared::new(Tensor::zeros([1]).unwrap()).unwrap();
/// let mut tape=Tape::new(Cpu::Reference,&program,&[Binding::new(root,owner)]).unwrap();
/// tape.forward().unwrap();
/// let reader=tape.output(root).unwrap();
/// tape.forward().unwrap();
/// assert_eq!(reader.storage().data(),&[0.]);
/// ```
pub struct ReadValue<'a, T: Trackable> {
    pub(crate) storage: ReadGuard<'a, T>,
    pub(crate) layout: &'a Layout,
}
impl<T: Trackable> ReadValue<'_, T> {
    pub fn storage(&self) -> &T {
        &self.storage
    }
    pub fn layout(&self) -> &Layout {
        self.layout
    }
}
impl ReadValue<'_, Tensor> {
    pub fn view(&self) -> Result<crate::TensorView<'_>> {
        self.storage.view(self.layout)
    }
}
impl ReadValue<'_, TypedTensor> {
    pub fn view(&self) -> Result<crate::TypedView<'_>> {
        self.storage.view(self.layout)
    }
}
#[cfg(feature = "cuda")]
impl ReadValue<'_, crate::cuda::DeviceTensor> {
    pub fn view(&self) -> Result<crate::cuda::DeviceView<'_>> {
        self.storage.view(self.layout)
    }
}
#[cfg(feature = "cuda")]
impl ReadValue<'_, crate::cuda::DeviceTypedTensor> {
    pub fn view(&self) -> Result<crate::cuda::DeviceTypedView<'_>> {
        self.storage.view(self.layout)
    }
}

macro_rules! tape_methods {
    ($tensor:ty) => {
        pub fn forward(&mut self) -> crate::Result<()> {
            self.core.forward()
        }
        pub fn backward(
            &mut self,
            seeds: &[crate::autograd::Seed<'_, $tensor>],
            mode: crate::GradientMode,
        ) -> crate::Result<()> {
            self.core.backward(seeds, mode)
        }
        pub fn backward_scalar(&mut self, mode: crate::GradientMode) -> crate::Result<()> {
            self.core.backward_scalar(mode)
        }
        pub fn output(
            &self,
            root: crate::autograd::Value,
        ) -> crate::Result<crate::autograd::ReadValue<'_, $tensor>> {
            self.core.output(root)
        }
        pub fn gradient_status(
            &self,
            leaf: crate::autograd::Value,
        ) -> crate::Result<crate::autograd::GradientStatus> {
            self.core.gradient_status(leaf)
        }
        pub fn gradient(&self, leaf: crate::autograd::Value) -> crate::Result<Option<&$tensor>> {
            self.core.gradient(leaf)
        }
        pub fn zero_grad(&mut self) -> crate::Result<()> {
            self.core.zero_grad()
        }
        pub fn sgd(&mut self, leaves: &[crate::autograd::Value], rate: f32) -> crate::Result<()> {
            self.core.sgd(leaves, rate)
        }
        pub fn synchronize(&mut self) -> crate::Result<()> {
            self.core.synchronize()
        }
        pub fn resources(&self) -> crate::autograd::Resources {
            self.core.resources
        }
    };
}
pub(crate) use tape_methods;
