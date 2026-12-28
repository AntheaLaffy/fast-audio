use super::Operation;
use crate::{DType, GradientMode, Layout, Result, Shape, Trackable};

pub(crate) type Read<'a, T> = (&'a T, &'a Layout);
pub(crate) type Write<'a, T> = (&'a mut T, &'a Layout);
#[derive(Default, Clone, Copy)]
pub(crate) struct PlanMemory {
    pub workspace: usize,
    pub metadata: usize,
    pub indices: usize,
    pub shared: usize,
}
#[cfg(feature = "cuda")]
pub(crate) const GRAPH_RES_REDUCE_SCRATCH: u8 = 1 << 0;
#[cfg(feature = "cuda")]
pub(crate) const GRAPH_RES_BLAS_WORKSPACE: u8 = 1 << 1;
pub(crate) const GRAPH_RES_SERIAL: u8 = 1 << 7;

pub(crate) trait Backend {
    type Tensor: Trackable;
    type Forward;
    type Backward;
    type Projection;
    fn check(&self, tensor: &Self::Tensor) -> Result<()>;
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Tensor>;
    fn scalar(&self, value: f32, dtype: DType) -> Result<Self::Tensor>;
    fn clear(&self, tensor: &mut Self::Tensor) -> Result<()>;
    fn update(
        &self,
        parameter: &mut Self::Tensor,
        gradient: &Self::Tensor,
        rate: f32,
    ) -> Result<()>;
    fn supports_batched_update(&self) -> bool {
        false
    }
    fn update_batch(
        &self,
        parameters: &mut [&mut Self::Tensor],
        gradients: &[&Self::Tensor],
        rate: f32,
    ) -> Result<()> {
        for (p, g) in parameters.iter_mut().zip(gradients) {
            self.update(p, g, rate)?;
        }
        Ok(())
    }
    fn synchronize(&self) -> Result<()>;
    fn forward_plan(
        &self,
        op: &Operation,
        inputs: [Option<(&Layout, DType)>; 4],
        output: (&Layout, DType),
    ) -> Result<Self::Forward>;
    fn backward_plan(
        &self,
        op: &Operation,
        operand: usize,
        inputs: [Option<(&Layout, DType)>; 4],
        upstream: (&Layout, DType),
        output: (&Layout, DType),
    ) -> Result<Self::Backward>;
    fn dependencies(plan: &Self::Backward) -> [bool; 4];
    fn forward_memory(plan: &Self::Forward) -> PlanMemory;
    fn backward_memory(plan: &Self::Backward) -> PlanMemory;
    fn project_memory(plan: &Self::Projection) -> PlanMemory;
    fn project_plan(
        &self,
        base: &Shape,
        view: &Layout,
        upstream: &Layout,
        dtype: DType,
        limit: usize,
    ) -> Result<Self::Projection>;
    fn forward(
        &self,
        plan: &mut Self::Forward,
        inputs: [Option<Read<'_, Self::Tensor>>; 4],
        output: Write<'_, Self::Tensor>,
    ) -> Result<()>;
    fn backward(
        &self,
        plan: &mut Self::Backward,
        inputs: [Option<Read<'_, Self::Tensor>>; 4],
        upstream: Read<'_, Self::Tensor>,
        output: Write<'_, Self::Tensor>,
        mode: GradientMode,
    ) -> Result<()>;
    fn backward_inplace(
        &self,
        _plan: &mut Self::Backward,
        _inputs: [Option<Read<'_, Self::Tensor>>; 4],
        _grad: Write<'_, Self::Tensor>,
    ) -> Result<bool> {
        Ok(false)
    }
    #[allow(clippy::too_many_arguments)]
    fn backward_pair(
        &self,
        _plan0: &mut Self::Backward,
        _plan1: &mut Self::Backward,
        _inputs: [Option<Read<'_, Self::Tensor>>; 4],
        _upstream: Read<'_, Self::Tensor>,
        _out0: (Write<'_, Self::Tensor>, GradientMode),
        _out1: (Write<'_, Self::Tensor>, GradientMode),
    ) -> Result<bool> {
        Ok(false)
    }
    fn can_backward_pair(&self, _plan0: &Self::Backward, _plan1: &Self::Backward) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn backward_pair_inplace0(
        &self,
        _plan0: &mut Self::Backward,
        _plan1: &mut Self::Backward,
        _inputs: [Option<Read<'_, Self::Tensor>>; 4],
        _grad0: Write<'_, Self::Tensor>,
        _out1: (Write<'_, Self::Tensor>, GradientMode),
    ) -> Result<bool> {
        Ok(false)
    }
    fn can_backward_pair_inplace0(&self, _plan0: &Self::Backward, _plan1: &Self::Backward) -> bool {
        false
    }
    fn graph_capture_active(&self) -> bool {
        false
    }
    fn tensor_addr(&self, _tensor: &Self::Tensor) -> usize {
        0
    }
    fn forward_resources(&self, _plan: &Self::Forward) -> u8 {
        GRAPH_RES_SERIAL
    }
    fn backward_resources(&self, _plan: &Self::Backward) -> u8 {
        GRAPH_RES_SERIAL
    }
    fn set_stream_slot(&self, _slot: u8) -> Result<()> {
        Ok(())
    }
    fn record_graph_event(&self, _slot: u8, _event: u8) -> Result<()> {
        Ok(())
    }
    fn wait_graph_event(&self, _slot: u8, _event: u8) -> Result<()> {
        Ok(())
    }
    fn project(
        &self,
        plan: &mut Self::Projection,
        upstream: Read<'_, Self::Tensor>,
        output: &mut Self::Tensor,
        mode: GradientMode,
    ) -> Result<()>;
}
