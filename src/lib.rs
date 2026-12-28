//! Audio tensor and execution primitives with explicit storage, reusable plans, and vendor kernels.
//!
//! `mkl` enables Intel oneMKL. `cuda` enables the NVIDIA CUDA backend. Without
//! either feature the CPU implementation is a correctness reference.
mod adjoint;
pub mod autograd;
mod bmm;
mod cast;
mod complex;
mod conv;
mod conv2d;
mod copy;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
mod dropout;
mod dtype;
mod embedding;
mod error;
pub mod graph;
mod gru;
mod indexing;
mod layout;
mod loss;
mod matmul;
pub mod models;
mod norm;
#[cfg(feature = "onednn")]
pub mod onednn;
mod optim;
mod pointwise;
mod pointwise_backward;
mod reduce;
mod rope;
mod sdpa;
mod sdpa_masked;
mod simd_math;
mod softmax;
mod spec;
mod step_ctrl;
mod stft;
mod storage;
mod structural;
mod tensor;
mod view;

pub use adjoint::{GradientMode, ViewBackwardStrategy};
pub use bmm::BmmSpec;
pub use cast::CastSpec;
pub use complex::{
    ComplexAbsBackward, ComplexAbsPlan, ComplexBinaryBackward, ComplexBinaryOp, ComplexBinaryPlan,
    ComplexConjBackward, ComplexConjPlan,
};
pub use conv::{CONV_WORKSPACE_LIMIT, ConvStrategy};
pub use conv2d::Conv2dSpec;
pub use dropout::{DropoutSpec, philox4x32_10, u32_to_unit_f32};
pub use dtype::{
    Bf16Tensor, BoolTensor, Complex64, Complex64Tensor, DType, F16Tensor, IndexTensor,
    PrecisionPolicy, TypedTensor, U32Tensor, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16,
};
pub use embedding::EmbeddingSpec;
pub use error::{Error, Result};
pub use gru::{GruSpec, GruWeights};
pub use indexing::{GatherSpec, IndexSelectSpec, ScatterAddSpec};
pub use layout::{Layout, LayoutOffsets};
pub use loss::CrossEntropySpec;
pub use matmul::{MATMUL_WORKSPACE_LIMIT, MatmulStrategy};
pub use norm::{NormKind, NormSpec};
pub use optim::{AdamWConfig, Checkpoint, GradScalerConfig, GradScalerState};
pub use pointwise::{BinaryOp, PointwiseStrategy, UnaryOp};
pub use pointwise_backward::BinaryOperand;
pub use reduce::{ReduceOp, ReduceSpec, ReduceStrategy};
pub use rope::{RopeLayout, RopeScaling, RopeSpec};
pub use sdpa::{SdpaMask, SdpaOperand, SdpaSpec};
pub use softmax::{SoftmaxKind, SoftmaxSpec};
pub use spec::{Activation, CenteredStftSpec, Conv1dSpec, ConvTranspose1dSpec, StftSpec};
pub use step_ctrl::StepControlBlock;
pub use storage::{
    FrozenWeight, ReadGuard, SavedRead, SavedValue, Shared, StorageId, StorageVersion, Trackable,
    Tracked, WeightLayout, WriteGuard,
};
pub use structural::{CatSpec, PadMode, PadSpec};
pub use tensor::{Shape, Tensor};
pub use view::{
    Bf16View, Bf16ViewMut, BitsElements, BitsElementsMut, BoolView, BoolViewMut, Complex64RealView,
    Complex64RealViewMut, Complex64View, Complex64ViewMut, Elements, ElementsMut, F16View,
    F16ViewMut, TensorView, TensorViewMut, TypedView, TypedViewMut, U32View, U32ViewMut,
};
