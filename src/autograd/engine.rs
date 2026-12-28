use super::{
    Definition, GradientStatus, Kind, Program, ReadValue, Resources, Seed, Value,
    backend::{Backend, GRAPH_RES_SERIAL},
};
use crate::{
    DType, Error, GradientMode, Layout, ReadGuard, Result, SavedValue, Shared, StorageVersion,
    Trackable, error::invalid,
};
use std::sync::Arc;

pub(crate) struct Gradient<T> {
    pub data: T,
    pub leaf: bool,
    pub owner_root: usize,
    pub initialized: bool,
    pub dead: bool,
}
pub(crate) struct Edge<B: Backend> {
    pub plan: B::Backward,
    pub target: usize,
    pub layout: Arc<Layout>,
    pub dependencies: [bool; 4],
    pub contributes: bool,
    pub take_upstream: bool,
    pub scratch: Option<B::Tensor>,
    pub projection: Option<B::Projection>,
}
pub(crate) struct Step<B: Backend> {
    pub output: usize,
    pub extra_output: Option<usize>,
    pub save_extra: bool,
    pub inputs: [Option<usize>; 4],
    pub forward: B::Forward,
    pub gradient: Option<usize>,
    pub edges: Vec<Edge<B>>,
    pub dependencies: [bool; 4],
    pub saved: [Option<SavedValue<B::Tensor>>; 4],
}
pub(crate) struct PeepholeEdgeRef<'a, B: Backend> {
    pub plan: &'a B::Backward,
    pub target: usize,
    pub layout: &'a Arc<Layout>,
}
pub(crate) struct PeepholeStepRef<'a, B: Backend> {
    pub output: usize,
    pub inputs: [Option<usize>; 4],
    pub forward: &'a B::Forward,
    pub edges: &'a [PeepholeEdgeRef<'a, B>],
}
pub(crate) struct PeepholeEdge<B: Backend> {
    pub plan: B::Backward,
    pub target: usize,
    pub layout: Arc<Layout>,
}
pub(crate) struct PeepholeRewrite<B: Backend> {
    pub inputs: [Option<usize>; 4],
    pub elided_forward: B::Forward,
    pub fused_forward: B::Forward,
    pub edges: Vec<PeepholeEdge<B>>,
}
pub(crate) struct Root<B: Backend> {
    pub layout: Arc<Layout>,
    pub gradient: Option<usize>,
    pub projection: Option<B::Projection>,
}
#[cfg(feature = "cuda")]
pub(crate) struct CorePartsMut<'a, B: Backend> {
    pub backend: &'a B,
    pub program: &'a Program,
    pub owners: &'a mut [Option<Shared<B::Tensor>>],
    pub gradients: &'a mut [Gradient<B::Tensor>],
    pub steps: &'a mut [Step<B>],
    pub roots: &'a [Root<B>],
    pub resources: &'a mut Resources,
}
pub(crate) struct Core<B: Backend> {
    pub(super) backend: B,
    pub(super) program: Program,
    pub(super) owners: Vec<Option<Shared<B::Tensor>>>,
    pub(super) gradients: Vec<Gradient<B::Tensor>>,
    pub(super) value_gradients: Vec<Option<usize>>,
    pub(super) steps: Vec<Step<B>>,
    pub(super) roots: Vec<Root<B>>,
    pub(super) forward_versions: Vec<Option<StorageVersion>>,
    pub(super) scalar_seed: Arc<B::Tensor>,
    pub(super) selected: Vec<bool>,
    pub(super) aliased_leaf_upstreams: Vec<usize>,
    pub(super) forward_ready: bool,
    pub(super) update_ready: bool,
    pub(super) gradient_state: GradientStatus,
    pub(crate) resources: Resources,
}

pub(super) fn read_value<'a, B: Backend>(
    backend: &B,
    owners: &'a [Option<Shared<B::Tensor>>],
    values: &[Definition],
    index: usize,
) -> Result<ReadGuard<'a, B::Tensor>> {
    let root = values[index].root;
    let read = owners[root]
        .as_ref()
        .ok_or_else(|| invalid("training value has no prepared storage"))?
        .read()?;
    backend.check(&read)?;
    if read.shape() != values[root].layout.shape() {
        return Err(invalid("bound training storage shape changed"));
    }
    if read.dtype() != values[root].dtype {
        return Err(invalid("bound training storage dtype changed"));
    }
    Ok(read)
}
pub(super) fn check_version(current: StorageVersion, saved: StorageVersion) -> Result<()> {
    if current.storage_id() != saved.storage_id() {
        Err(Error::StorageIdentityMismatch {
            saved: saved.storage_id(),
            current: current.storage_id(),
        })
    } else if current.generation() != saved.generation() {
        Err(Error::StorageModified {
            storage: saved.storage_id(),
            saved: saved.generation(),
            current: current.generation(),
        })
    } else {
        Ok(())
    }
}
fn read_write<T>(values: &mut [T], read: usize, write: usize) -> Result<(&mut T, &mut T)> {
    if read == write {
        return Err(invalid(
            "internal gradient dependency aliases its own output",
        ));
    }
    if read < write {
        let (left, right) = values.split_at_mut(write);
        Ok((&mut left[read], &mut right[0]))
    } else {
        let (left, right) = values.split_at_mut(read);
        Ok((&mut right[0], &mut left[write]))
    }
}
fn read_write2<T>(
    values: &mut [T],
    read: usize,
    w0: usize,
    w1: usize,
) -> Result<(&T, &mut T, &mut T)> {
    if read == w0 || read == w1 || w0 == w1 {
        return Err(invalid(
            "internal paired gradient targets alias each other or upstream",
        ));
    }
    let ptr = values.as_mut_ptr();
    let len = values.len();
    if read >= len || w0 >= len || w1 >= len {
        return Err(invalid("internal paired gradient index out of range"));
    }
    // SAFETY: `read`, `w0`, and `w1` are checked strictly distinct and in bounds of `values`.
    unsafe { Ok((&*ptr.add(read), &mut *ptr.add(w0), &mut *ptr.add(w1))) }
}
fn mode(initialized: bool) -> GradientMode {
    if initialized {
        GradientMode::Accumulate
    } else {
        GradientMode::Overwrite
    }
}

struct OpAccess {
    reads: Vec<usize>,
    writes: Vec<usize>,
    res: u8,
    noop: bool,
}

struct GraphSchedule {
    stream: Vec<u8>,
    wait_events: Vec<Vec<u8>>,
    record_event: Vec<Option<u8>>,
}

struct StreamSlotGuard<'a, B: Backend>(&'a B);
impl<B: Backend> Drop for StreamSlotGuard<'_, B> {
    fn drop(&mut self) {
        let _ = self.0.set_stream_slot(0);
    }
}

fn addrs_intersect(a: &[usize], b: &[usize]) -> bool {
    a.iter().any(|x| *x != 0 && b.contains(x))
}

fn schedule_graph_ops(ops: &[OpAccess]) -> Option<GraphSchedule> {
    const NUM_STREAMS: usize = 3;
    const MAX_DEP_EVENTS: usize = 59; // event 0 = phase start fork; 61..62 = phase end join
    let n = ops.len();
    if n < 2 {
        return None;
    }
    let mut stream = vec![0u8; n];
    let mut depth = vec![0usize; n];
    let mut wait_ops: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut needs_event = vec![false; n];
    let mut last_on_stream: [Option<usize>; NUM_STREAMS] = [None; NUM_STREAMS];
    let mut stream_load = [0usize; NUM_STREAMS];
    let mut any_aux = false;

    for i in 0..n {
        if ops[i].noop {
            continue;
        }
        let is_serial = (ops[i].res & GRAPH_RES_SERIAL) != 0;
        let mut latest_dep_on_stream: [Option<usize>; NUM_STREAMS] = [None; NUM_STREAMS];
        if is_serial {
            latest_dep_on_stream = last_on_stream;
        } else {
            for j in 0..i {
                if ops[j].noop {
                    continue;
                }
                let conflict = (ops[j].res & GRAPH_RES_SERIAL) != 0
                    || (ops[j].res & ops[i].res) != 0
                    || addrs_intersect(&ops[j].writes, &ops[i].reads)
                    || addrs_intersect(&ops[j].reads, &ops[i].writes)
                    || addrs_intersect(&ops[j].writes, &ops[i].writes);
                if conflict {
                    let sj = stream[j] as usize;
                    latest_dep_on_stream[sj] = Some(j);
                }
            }
        }

        let s = if is_serial {
            0usize
        } else {
            let mut chain_best: Option<(usize, usize)> = None;
            for c in 0..NUM_STREAMS {
                if let (Some(last), Some(dep)) = (last_on_stream[c], latest_dep_on_stream[c]) {
                    if last == dep {
                        let d = depth[dep];
                        if chain_best.is_none_or(|(_, bd)| d > bd) {
                            chain_best = Some((c, d));
                        }
                    }
                }
            }
            if let Some((c, _)) = chain_best {
                c
            } else {
                let mut best = 0usize;
                for c in 1..NUM_STREAMS {
                    if stream_load[c] < stream_load[best] {
                        best = c;
                    }
                }
                best
            }
        };

        stream[i] = s as u8;
        if s != 0 {
            any_aux = true;
        }
        let mut start_d = stream_load[s];
        for (c, &dep_opt) in latest_dep_on_stream.iter().enumerate() {
            if let Some(dep) = dep_opt {
                if depth[dep] > start_d {
                    start_d = depth[dep];
                }
                if c != s {
                    wait_ops[i].push(dep);
                    needs_event[dep] = true;
                }
            }
        }
        depth[i] = start_d + 1;
        stream_load[s] = depth[i];
        last_on_stream[s] = Some(i);
    }

    if !any_aux {
        return None;
    }
    let mut ev_id = vec![None; n];
    let mut next_ev = 1u8;
    for i in 0..n {
        if needs_event[i] {
            if next_ev as usize > MAX_DEP_EVENTS {
                return None;
            }
            ev_id[i] = Some(next_ev);
            next_ev += 1;
        }
    }
    let wait_events = wait_ops
        .into_iter()
        .map(|deps| deps.into_iter().map(|j| ev_id[j].unwrap()).collect())
        .collect();
    Some(GraphSchedule {
        stream,
        wait_events,
        record_event: ev_id,
    })
}

fn prepare_op_stream<B: Backend>(
    backend: &B,
    sched: &GraphSchedule,
    op_idx: usize,
    aux_forked: &mut [bool; 3],
) -> Result<u8> {
    let s = sched.stream[op_idx];
    if s != 0 && !aux_forked[s as usize] {
        backend.wait_graph_event(s, 0)?;
        aux_forked[s as usize] = true;
    }
    for &ev in &sched.wait_events[op_idx] {
        backend.wait_graph_event(s, ev)?;
    }
    backend.set_stream_slot(s)?;
    Ok(s)
}

fn join_aux_streams<B: Backend>(backend: &B, aux_forked: &[bool; 3]) -> Result<()> {
    for (s, &used) in aux_forked.iter().enumerate().skip(1) {
        if used {
            let ev = 60 + s as u8;
            backend.record_graph_event(s as u8, ev)?;
            backend.wait_graph_event(0, ev)?;
        }
    }
    backend.set_stream_slot(0)
}

impl<B: Backend> Core<B> {
    fn run_forward_steps(&mut self, count: usize) -> Result<()> {
        let graph = &self.program.0;
        let sched = if self.backend.graph_capture_active() {
            let mut ops = Vec::with_capacity(count);
            for step in &self.steps[..count] {
                if step.inputs.iter().all(Option::is_none) {
                    ops.push(OpAccess {
                        reads: Vec::new(),
                        writes: Vec::new(),
                        res: 0,
                        noop: true,
                    });
                    continue;
                }
                let mut reads = Vec::with_capacity(3);
                for i in step.inputs.into_iter().flatten() {
                    let r = read_value(&self.backend, &self.owners, &graph.values, i)?;
                    reads.push(self.backend.tensor_addr(&r));
                }
                let out_r = self.owners[step.output].as_ref().unwrap().read()?;
                let mut writes = vec![self.backend.tensor_addr(&out_r)];
                if let Some(extra) = step.extra_output {
                    let extra_r = self.owners[extra].as_ref().unwrap().read()?;
                    writes.push(self.backend.tensor_addr(&extra_r));
                }
                ops.push(OpAccess {
                    reads,
                    writes,
                    res: self.backend.forward_resources(&step.forward),
                    noop: false,
                });
            }
            schedule_graph_ops(&ops)
        } else {
            None
        };
        let _stream_guard = sched.as_ref().map(|_| StreamSlotGuard(&self.backend));
        let mut aux_forked = [false; 3];
        if sched.is_some() {
            self.backend.record_graph_event(0, 0)?;
        }
        for (step_idx, step) in self.steps[..count].iter_mut().enumerate() {
            if step.inputs.iter().all(Option::is_none) {
                continue;
            }
            let a = step.inputs[0]
                .map(|i| read_value(&self.backend, &self.owners, &graph.values, i))
                .transpose()?;
            let b = step.inputs[1]
                .map(|i| read_value(&self.backend, &self.owners, &graph.values, i))
                .transpose()?;
            let c = step.inputs[2]
                .map(|i| read_value(&self.backend, &self.owners, &graph.values, i))
                .transpose()?;
            let d = step.inputs[3]
                .map(|i| read_value(&self.backend, &self.owners, &graph.values, i))
                .transpose()?;
            // Capture while the actual forward readers exclude mutation. Each node
            // retains its own versions, even when a later branch reads the same owner.
            for operand in 0..4 {
                if step.dependencies[operand] {
                    let i = step.inputs[operand].unwrap();
                    step.saved[operand] = Some(
                        self.owners[graph.values[i].root]
                            .as_ref()
                            .unwrap()
                            .save(&graph.values[i].layout)?,
                    );
                }
            }
            let slot = if let Some(ref sc) = sched {
                prepare_op_stream(&self.backend, sc, step_idx, &mut aux_forked)?
            } else {
                0
            };
            let owner = self.owners[step.output].as_ref().unwrap();
            {
                let mut output = owner.write()?;
                let input = [
                    a.as_ref()
                        .map(|t| (&**t, &*graph.values[step.inputs[0].unwrap()].layout)),
                    b.as_ref()
                        .map(|t| (&**t, &*graph.values[step.inputs[1].unwrap()].layout)),
                    c.as_ref()
                        .map(|t| (&**t, &*graph.values[step.inputs[2].unwrap()].layout)),
                    d.as_ref()
                        .map(|t| (&**t, &*graph.values[step.inputs[3].unwrap()].layout)),
                ];
                self.backend.forward(
                    &mut step.forward,
                    input,
                    (&mut output, &graph.values[step.output].layout),
                )?;
            }
            if let Some(ref sc) = sched {
                if let Some(ev) = sc.record_event[step_idx] {
                    self.backend.record_graph_event(slot, ev)?;
                }
            }
            self.forward_versions[step.output] = Some(owner.version()?);
            if let Some(extra) = step.extra_output {
                let extra_owner = self.owners[extra].as_ref().unwrap();
                self.forward_versions[extra] = Some(extra_owner.version()?);
                if step.save_extra {
                    step.saved[2] = Some(extra_owner.save(&graph.values[extra].layout)?);
                }
            }
        }
        if sched.is_some() {
            join_aux_streams(&self.backend, &aux_forked)?;
        }
        Ok(())
    }

    pub(crate) fn forward(&mut self) -> Result<()> {
        self.forward_ready = false;
        self.update_ready = false;
        for step in &mut self.steps {
            step.saved = [None, None, None, None];
        }
        let graph = &self.program.0;
        for leaf in &graph.leaves {
            self.forward_versions[leaf.index] =
                Some(read_value(&self.backend, &self.owners, &graph.values, leaf.index)?.version());
        }
        self.run_forward_steps(self.steps.len())?;
        let graph = &self.program.0;
        for leaf in &graph.leaves {
            let read = read_value(&self.backend, &self.owners, &graph.values, leaf.index)?;
            check_version(read.version(), self.forward_versions[leaf.index].unwrap())?;
        }
        self.forward_ready = true;
        Ok(())
    }
    pub(crate) fn output(&self, value: Value) -> Result<ReadValue<'_, B::Tensor>> {
        let index = self.program.index(value)?;
        if !self.forward_ready {
            return Err(invalid("training outputs require a successful forward"));
        }
        if !self.program.roots().contains(&value) {
            return Err(invalid("value is not a declared output root"));
        }
        let definition = &self.program.0.values[index];
        let storage = read_value(&self.backend, &self.owners, &self.program.0.values, index)?;
        check_version(
            storage.version(),
            self.forward_versions[definition.root].unwrap(),
        )?;
        Ok(ReadValue {
            storage,
            layout: &definition.layout,
        })
    }
    pub(crate) fn leaf_gradient(&self, leaf: Value) -> Result<Option<usize>> {
        let i = self.program.index(leaf)?;
        if !matches!(self.program.0.values[i].kind, Kind::Leaf) {
            return Err(Error::Unsupported(
                "only declared training leaves expose gradients".into(),
            ));
        }
        Ok(self.value_gradients[i])
    }
    pub(crate) fn gradient_status(&self, leaf: Value) -> Result<GradientStatus> {
        Ok(if self.leaf_gradient(leaf)?.is_some() {
            self.gradient_state
        } else {
            GradientStatus::Unused
        })
    }
    pub(crate) fn gradient(&self, leaf: Value) -> Result<Option<&B::Tensor>> {
        let Some(i) = self.leaf_gradient(leaf)? else {
            return Ok(None);
        };
        if self.gradient_state != GradientStatus::Valid {
            return Err(invalid("leaf gradient is not valid"));
        }
        Ok(Some(&self.gradients[i].data))
    }
    pub(crate) fn backward_scalar(&mut self, mode: GradientMode) -> Result<()> {
        let (value, one, layout) = self.scalar_seed_info()?;
        self.backward(&[Seed::new(value, &*one, &layout)], mode)
    }
    fn validate_backward(&self, seeds: &[Seed<'_, B::Tensor>], mode: GradientMode) -> Result<()> {
        if !self.forward_ready {
            return Err(invalid("backward requires a successful forward"));
        }
        if mode == GradientMode::Accumulate && self.gradient_state == GradientStatus::Invalid {
            return Err(invalid(
                "failed gradients require zeroing or a successful overwrite",
            ));
        }
        if seeds.len() != self.roots.len() {
            return Err(invalid(
                "one explicit seed is required for every declared root",
            ));
        }
        for ((seed, root), expected) in seeds.iter().zip(&self.roots).zip(self.program.roots()) {
            if seed.value != *expected || seed.layout != &*root.layout {
                return Err(invalid("root seed identity or prepared layout differs"));
            }
            self.backend.check(seed.tensor)?;
            if seed.tensor.dtype() != self.program.0.values[expected.index].dtype {
                return Err(invalid("root seed dtype differs from program root"));
            }
            root.layout.validate_storage(seed.tensor.shape().len())?;
        }
        for step in &self.steps {
            for value in step.saved.iter().flatten() {
                let read = value.read()?;
                self.backend.check(read.storage())?;
            }
        }
        Ok(())
    }
    fn run_backward_steps(&mut self, count: usize) -> Result<()> {
        let definitions = &self.program.0.values;
        let sched = if self.backend.graph_capture_active() {
            let mut slot_addr: Vec<usize> = self
                .gradients
                .iter()
                .map(|g| self.backend.tensor_addr(&g.data))
                .collect();
            let mut sim_init: Vec<bool> = self.gradients.iter().map(|g| g.initialized).collect();
            let mut ops = Vec::new();
            for step in self.steps[..count].iter().rev() {
                let Some(upstream_index) = step.gradient else {
                    continue;
                };
                if step.edges.len() == 2
                    && step.edges[0].contributes
                    && step.edges[1].contributes
                    && step.edges[0].scratch.is_none()
                    && step.edges[1].scratch.is_none()
                    && step.edges[0].target != step.edges[1].target
                    && step.edges[1].target != upstream_index
                    && ((step.edges[0].target != upstream_index
                        && self
                            .backend
                            .can_backward_pair(&step.edges[0].plan, &step.edges[1].plan))
                        || (step.edges[0].target == upstream_index
                            && self.backend.can_backward_pair_inplace0(
                                &step.edges[0].plan,
                                &step.edges[1].plan,
                            )))
                {
                    let mut reads = vec![slot_addr[upstream_index]];
                    for operand in 0..4 {
                        if step.edges[0].dependencies[operand]
                            || step.edges[1].dependencies[operand]
                        {
                            let s = step.saved[operand].as_ref().unwrap().read()?;
                            reads.push(self.backend.tensor_addr(s.storage()));
                        }
                    }
                    let t0 = step.edges[0].target;
                    let t1 = step.edges[1].target;
                    if sim_init[t0] {
                        reads.push(slot_addr[t0]);
                    }
                    if sim_init[t1] {
                        reads.push(slot_addr[t1]);
                    }
                    let writes = vec![slot_addr[t0], slot_addr[t1]];
                    let res = self.backend.backward_resources(&step.edges[0].plan)
                        | self.backend.backward_resources(&step.edges[1].plan);
                    sim_init[t0] = true;
                    sim_init[t1] = true;
                    ops.push(OpAccess {
                        reads,
                        writes,
                        res,
                        noop: false,
                    });
                    continue;
                }
                for edge in &step.edges {
                    if !edge.contributes {
                        let t = edge.target;
                        if !sim_init[t] {
                            sim_init[t] = true;
                            ops.push(OpAccess {
                                reads: Vec::new(),
                                writes: vec![slot_addr[t]],
                                res: 0,
                                noop: false,
                            });
                        } else {
                            ops.push(OpAccess {
                                reads: Vec::new(),
                                writes: Vec::new(),
                                res: 0,
                                noop: true,
                            });
                        }
                        continue;
                    }
                    if edge.scratch.is_none() && edge.take_upstream && !sim_init[edge.target] {
                        slot_addr.swap(upstream_index, edge.target);
                        sim_init[edge.target] = true;
                        ops.push(OpAccess {
                            reads: Vec::new(),
                            writes: Vec::new(),
                            res: 0,
                            noop: true,
                        });
                        continue;
                    }
                    let mut reads = vec![slot_addr[upstream_index]];
                    for operand in 0..4 {
                        if edge.dependencies[operand] {
                            let s = step.saved[operand].as_ref().unwrap().read()?;
                            reads.push(self.backend.tensor_addr(s.storage()));
                        }
                    }
                    let t = edge.target;
                    if sim_init[t] {
                        reads.push(slot_addr[t]);
                    }
                    let mut writes = vec![slot_addr[t]];
                    if let Some(ref sc) = edge.scratch {
                        writes.push(self.backend.tensor_addr(sc));
                    }
                    sim_init[t] = true;
                    ops.push(OpAccess {
                        reads,
                        writes,
                        res: self.backend.backward_resources(&edge.plan),
                        noop: false,
                    });
                }
            }
            schedule_graph_ops(&ops)
        } else {
            None
        };
        let _stream_guard = sched.as_ref().map(|_| StreamSlotGuard(&self.backend));
        let mut aux_forked = [false; 3];
        if sched.is_some() {
            self.backend.record_graph_event(0, 0)?;
        }
        let mut bwd_op_idx = 0usize;
        for step in self.steps[..count].iter_mut().rev() {
            let Some(upstream_index) = step.gradient else {
                continue;
            };
            if !self.gradients[upstream_index].initialized {
                return Err(invalid(
                    "internal gradient was not initialized by a root or consumer",
                ));
            }
            if step.edges.len() == 2
                && step.edges[0].contributes
                && step.edges[1].contributes
                && step.edges[0].scratch.is_none()
                && step.edges[1].scratch.is_none()
                && step.edges[0].target != step.edges[1].target
                && step.edges[0].target == upstream_index
                && step.edges[1].target != upstream_index
                && self
                    .backend
                    .can_backward_pair_inplace0(&step.edges[0].plan, &step.edges[1].plan)
            {
                let dep0 = step.edges[0].dependencies[0] || step.edges[1].dependencies[0];
                let dep1 = step.edges[0].dependencies[1] || step.edges[1].dependencies[1];
                let dep2 = step.edges[0].dependencies[2] || step.edges[1].dependencies[2];
                let dep3 = step.edges[0].dependencies[3] || step.edges[1].dependencies[3];
                let a = if dep0 {
                    Some(step.saved[0].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let b = if dep1 {
                    Some(step.saved[1].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let c = if dep2 {
                    Some(step.saved[2].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let d = if dep3 {
                    Some(step.saved[3].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let inputs = [
                    a.as_ref().map(|v| (v.storage(), v.layout())),
                    b.as_ref().map(|v| (v.storage(), v.layout())),
                    c.as_ref().map(|v| (v.storage(), v.layout())),
                    d.as_ref().map(|v| (v.storage(), v.layout())),
                ];
                let (e0, e1) = step.edges.split_at_mut(1);
                let (e0, e1) = (&mut e0[0], &mut e1[0]);
                let (t0, t1) = read_write(&mut self.gradients, upstream_index, e1.target)?;
                let slot = if let Some(ref sc) = sched {
                    prepare_op_stream(&self.backend, sc, bwd_op_idx, &mut aux_forked)?
                } else {
                    0
                };
                if self.backend.backward_pair_inplace0(
                    &mut e0.plan,
                    &mut e1.plan,
                    inputs,
                    (&mut t0.data, &e0.layout),
                    ((&mut t1.data, &e1.layout), mode(t1.initialized)),
                )? {
                    if let Some(ref sc) = sched {
                        if let Some(ev) = sc.record_event[bwd_op_idx] {
                            self.backend.record_graph_event(slot, ev)?;
                        }
                        bwd_op_idx += 1;
                    }
                    t0.initialized = true;
                    t1.initialized = true;
                    continue;
                }
            }
            if step.edges.len() == 2
                && step.edges[0].contributes
                && step.edges[1].contributes
                && step.edges[0].scratch.is_none()
                && step.edges[1].scratch.is_none()
                && step.edges[0].target != step.edges[1].target
                && step.edges[0].target != upstream_index
                && step.edges[1].target != upstream_index
                && (sched.is_none()
                    || self
                        .backend
                        .can_backward_pair(&step.edges[0].plan, &step.edges[1].plan))
            {
                let dep0 = step.edges[0].dependencies[0] || step.edges[1].dependencies[0];
                let dep1 = step.edges[0].dependencies[1] || step.edges[1].dependencies[1];
                let dep2 = step.edges[0].dependencies[2] || step.edges[1].dependencies[2];
                let dep3 = step.edges[0].dependencies[3] || step.edges[1].dependencies[3];
                let a = if dep0 {
                    Some(step.saved[0].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let b = if dep1 {
                    Some(step.saved[1].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let c = if dep2 {
                    Some(step.saved[2].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let d = if dep3 {
                    Some(step.saved[3].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let inputs = [
                    a.as_ref().map(|v| (v.storage(), v.layout())),
                    b.as_ref().map(|v| (v.storage(), v.layout())),
                    c.as_ref().map(|v| (v.storage(), v.layout())),
                    d.as_ref().map(|v| (v.storage(), v.layout())),
                ];
                let upstream_layout = &definitions[step.output].layout;
                let (e0, e1) = step.edges.split_at_mut(1);
                let (e0, e1) = (&mut e0[0], &mut e1[0]);
                let (upstream, t0, t1) =
                    read_write2(&mut self.gradients, upstream_index, e0.target, e1.target)?;
                let slot = if let Some(ref sc) = sched {
                    prepare_op_stream(&self.backend, sc, bwd_op_idx, &mut aux_forked)?
                } else {
                    0
                };
                if self.backend.backward_pair(
                    &mut e0.plan,
                    &mut e1.plan,
                    inputs,
                    (&upstream.data, upstream_layout),
                    ((&mut t0.data, &e0.layout), mode(t0.initialized)),
                    ((&mut t1.data, &e1.layout), mode(t1.initialized)),
                )? {
                    if let Some(ref sc) = sched {
                        if let Some(ev) = sc.record_event[bwd_op_idx] {
                            self.backend.record_graph_event(slot, ev)?;
                        }
                        bwd_op_idx += 1;
                    }
                    t0.initialized = true;
                    t1.initialized = true;
                    continue;
                }
            }
            for edge in &mut step.edges {
                let op_idx = bwd_op_idx;
                bwd_op_idx += 1;
                if !edge.contributes {
                    let target = &mut self.gradients[edge.target];
                    if !target.initialized {
                        let slot = if let Some(ref sc) = sched {
                            prepare_op_stream(&self.backend, sc, op_idx, &mut aux_forked)?
                        } else {
                            0
                        };
                        self.backend.clear(&mut target.data)?;
                        if let Some(ref sc) = sched {
                            if let Some(ev) = sc.record_event[op_idx] {
                                self.backend.record_graph_event(slot, ev)?;
                            }
                        }
                        target.initialized = true;
                    }
                    continue;
                }
                let a = if edge.dependencies[0] {
                    Some(step.saved[0].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let b = if edge.dependencies[1] {
                    Some(step.saved[1].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let c = if edge.dependencies[2] {
                    Some(step.saved[2].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let d = if edge.dependencies[3] {
                    Some(step.saved[3].as_ref().unwrap().read()?)
                } else {
                    None
                };
                let inputs = [
                    a.as_ref().map(|v| (v.storage(), v.layout())),
                    b.as_ref().map(|v| (v.storage(), v.layout())),
                    c.as_ref().map(|v| (v.storage(), v.layout())),
                    d.as_ref().map(|v| (v.storage(), v.layout())),
                ];
                let upstream_layout = &definitions[step.output].layout;
                if let Some(scratch) = edge.scratch.as_mut() {
                    let slot = if let Some(ref sc) = sched {
                        prepare_op_stream(&self.backend, sc, op_idx, &mut aux_forked)?
                    } else {
                        0
                    };
                    self.backend.backward(
                        &mut edge.plan,
                        inputs,
                        (&self.gradients[upstream_index].data, upstream_layout),
                        (scratch, &edge.layout),
                        GradientMode::Overwrite,
                    )?;
                    let target = &mut self.gradients[edge.target];
                    self.backend.project(
                        edge.projection.as_mut().unwrap(),
                        (scratch, &edge.layout),
                        &mut target.data,
                        mode(target.initialized),
                    )?;
                    if let Some(ref sc) = sched {
                        if let Some(ev) = sc.record_event[op_idx] {
                            self.backend.record_graph_event(slot, ev)?;
                        }
                    }
                    target.initialized = true;
                } else if upstream_index == edge.target {
                    let slot = if let Some(ref sc) = sched {
                        prepare_op_stream(&self.backend, sc, op_idx, &mut aux_forked)?
                    } else {
                        0
                    };
                    let target = &mut self.gradients[upstream_index];
                    if !self.backend.backward_inplace(
                        &mut edge.plan,
                        inputs,
                        (&mut target.data, &edge.layout),
                    )? {
                        return Err(invalid(
                            "internal gradient dependency aliases its own output",
                        ));
                    }
                    if let Some(ref sc) = sched {
                        if let Some(ev) = sc.record_event[op_idx] {
                            self.backend.record_graph_event(slot, ev)?;
                        }
                    }
                    target.initialized = true;
                } else {
                    let (upstream, target) =
                        read_write(&mut self.gradients, upstream_index, edge.target)?;
                    if edge.take_upstream && !target.initialized {
                        std::mem::swap(&mut upstream.data, &mut target.data);
                        target.initialized = true;
                        continue;
                    }
                    let slot = if let Some(ref sc) = sched {
                        prepare_op_stream(&self.backend, sc, op_idx, &mut aux_forked)?
                    } else {
                        0
                    };
                    self.backend.backward(
                        &mut edge.plan,
                        inputs,
                        (&upstream.data, upstream_layout),
                        (&mut target.data, &edge.layout),
                        mode(target.initialized),
                    )?;
                    if let Some(ref sc) = sched {
                        if let Some(ev) = sc.record_event[op_idx] {
                            self.backend.record_graph_event(slot, ev)?;
                        }
                    }
                    target.initialized = true;
                }
            }
        }
        if sched.is_some() {
            join_aux_streams(&self.backend, &aux_forked)?;
        }
        Ok(())
    }

    pub(crate) fn backward(
        &mut self,
        seeds: &[Seed<'_, B::Tensor>],
        requested: GradientMode,
    ) -> Result<()> {
        self.validate_backward(seeds, requested)?;
        let preserve =
            requested == GradientMode::Accumulate && self.gradient_state == GradientStatus::Valid;
        for gradient in &mut self.gradients {
            gradient.initialized = gradient.leaf && preserve;
        }
        self.gradient_state = GradientStatus::Invalid;
        self.update_ready = false;
        // Single-writer leaf slots that still feed sibling backward edges must hold only the
        // current step's upstream gradient during reverse traversal; preserve prior accumulated
        // leaf gradients out-of-band on `Accumulate` without changing leaf buffer addresses.
        let mut saved_leaf_acc: Vec<(usize, B::Tensor, Layout, B::Projection)> = Vec::new();
        if preserve && !self.aliased_leaf_upstreams.is_empty() {
            for &slot in &self.aliased_leaf_upstreams {
                let def = &self.program.0.values[self.gradients[slot].owner_root];
                let shape = def.layout.shape();
                let layout = Layout::contiguous(shape.dims())?;
                let mut proj =
                    self.backend
                        .project_plan(shape, &layout, &layout, def.dtype, usize::MAX)?;
                let mut tmp = self.backend.zeros(shape, def.dtype)?;
                self.backend.project(
                    &mut proj,
                    (&self.gradients[slot].data, &layout),
                    &mut tmp,
                    GradientMode::Overwrite,
                )?;
                self.gradients[slot].initialized = false;
                saved_leaf_acc.push((slot, tmp, layout, proj));
            }
        }
        // A failure below leaves state invalid, including unwinding after a partial
        // write. No caller can inspect or apply partially accumulated gradients.
        for (seed, root) in seeds.iter().zip(&mut self.roots) {
            if let Some(target) = root.gradient {
                let gradient = &mut self.gradients[target];
                self.backend.project(
                    root.projection.as_mut().unwrap(),
                    (seed.tensor, seed.layout),
                    &mut gradient.data,
                    mode(gradient.initialized),
                )?;
                gradient.initialized = true;
            }
        }
        self.run_backward_steps(self.steps.len())?;
        for (slot, tmp, layout, mut proj) in saved_leaf_acc {
            let gradient = &mut self.gradients[slot];
            self.backend.project(
                &mut proj,
                (&tmp, &layout),
                &mut gradient.data,
                mode(gradient.initialized),
            )?;
            gradient.initialized = true;
        }
        if self.gradients.iter().any(|g| !g.dead && !g.initialized) {
            return Err(invalid("a reachable gradient has no computed contribution"));
        }
        self.gradient_state = GradientStatus::Valid;
        self.update_ready = true;
        Ok(())
    }
    pub(crate) fn zero_grad(&mut self) -> Result<()> {
        self.gradient_state = GradientStatus::Invalid;
        self.update_ready = false;
        for gradient in &mut self.gradients {
            if gradient.leaf {
                self.backend.clear(&mut gradient.data)?;
            }
        }
        self.gradient_state = GradientStatus::Valid;
        Ok(())
    }
    pub(crate) fn synchronize(&mut self) -> Result<()> {
        let result = self.backend.synchronize();
        if result.is_err() {
            self.forward_ready = false;
            self.update_ready = false;
            self.gradient_state = GradientStatus::Invalid;
        }
        result
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }
    pub(crate) fn program(&self) -> &Program {
        &self.program
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn leaf_owner(&self, root: usize) -> &Shared<B::Tensor> {
        self.owners[root].as_ref().unwrap()
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn value_owner(&self, root: usize) -> &Shared<B::Tensor> {
        self.owners[root].as_ref().unwrap()
    }
    pub(crate) fn scalar_seed_info(&self) -> Result<(Value, Arc<B::Tensor>, Arc<Layout>)> {
        if self.roots.len() != 1
            || !self.program.dtype(self.program.roots()[0])?.is_float()
            || !self.roots[0].layout.shape().dims().is_empty()
            || self.roots[0].layout.offset() != 0
        {
            return Err(invalid(
                "implicit backward seed requires one real floating-point root with the default scalar seed layout",
            ));
        }
        Ok((
            self.program.roots()[0],
            Arc::clone(&self.scalar_seed),
            Arc::clone(&self.roots[0].layout),
        ))
    }
    pub(crate) fn validate_seeds_for_capture(&self, seeds: &[Seed<'_, B::Tensor>]) -> Result<()> {
        if seeds.len() != self.roots.len() {
            return Err(invalid(
                "one explicit seed is required for every declared root",
            ));
        }
        for ((seed, root), expected) in seeds.iter().zip(&self.roots).zip(self.program.roots()) {
            if seed.value != *expected || seed.layout != &*root.layout {
                return Err(invalid("root seed identity or prepared layout differs"));
            }
            self.backend.check(seed.tensor)?;
            if seed.tensor.dtype() != self.program.0.values[expected.index].dtype {
                return Err(invalid("root seed dtype differs from program root"));
            }
            root.layout.validate_storage(seed.tensor.shape().len())?;
        }
        Ok(())
    }
    pub(crate) fn select_updated_slots(&mut self, leaves: &[Value]) -> Result<&[bool]> {
        self.selected.fill(false);
        for &leaf in leaves {
            let slot = self
                .leaf_gradient(leaf)?
                .ok_or_else(|| invalid("SGD selected an unused or non-gradient leaf"))?;
            self.selected[slot] = true;
        }
        Ok(&self.selected)
    }
    pub(crate) fn analyze_fusion(
        &self,
        updated_slots: &[bool],
    ) -> Option<super::fusion::FusedStepPlan> {
        super::fusion::analyze_step_fusion(&self.program.0, &self.value_gradients, updated_slots)
    }
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn analyze_mixed_fusion(
        &self,
        updated_slots: &[bool],
    ) -> Option<super::fusion::FusedStepPlan> {
        super::fusion::analyze_mixed_step_fusion(
            &self.program.0,
            &self.value_gradients,
            updated_slots,
        )
    }
    pub(crate) fn preflight_region(&self, region: &super::fusion::RegionPlan) -> Result<()> {
        let values = &self.program.0.values;
        for ext in &region.exts {
            let owner = self.owners[ext.owner_root]
                .as_ref()
                .ok_or_else(|| invalid("training value has no prepared storage"))?;
            {
                let read = owner.read()?;
                self.backend.check(&read)?;
                if read.shape() != values[ext.owner_root].layout.shape() {
                    return Err(invalid("bound training storage shape changed"));
                }
            }
            if ext.update_sgd {
                owner.check_writable()?;
            }
        }
        Ok(())
    }
    pub(crate) fn forward_up_to(&mut self, last_step: usize) -> Result<()> {
        self.forward_ready = false;
        self.update_ready = false;
        for step in &mut self.steps {
            step.saved = [None, None, None, None];
        }
        let graph = &self.program.0;
        for leaf in &graph.leaves {
            self.forward_versions[leaf.index] =
                Some(read_value(&self.backend, &self.owners, &graph.values, leaf.index)?.version());
        }
        self.run_forward_steps(last_step + 1)
    }
    pub(crate) fn backward_from(
        &mut self,
        last_step: usize,
        preinitialized_slots: &[usize],
    ) -> Result<()> {
        for (idx, gradient) in self.gradients.iter_mut().enumerate() {
            gradient.initialized = preinitialized_slots.contains(&idx);
        }
        self.gradient_state = GradientStatus::Invalid;
        self.update_ready = false;
        for step in &self.steps[..=last_step] {
            for value in step.saved.iter().flatten() {
                let read = value.read()?;
                self.backend.check(read.storage())?;
            }
        }
        self.run_backward_steps(last_step + 1)?;
        self.gradient_state = GradientStatus::Valid;
        self.update_ready = true;
        Ok(())
    }
    pub(crate) fn sgd_selected_except(
        &mut self,
        rate: f32,
        updated_in_region: &[bool],
    ) -> Result<()> {
        for (slot, (&selected, gradient)) in self.selected.iter().zip(&self.gradients).enumerate() {
            if !selected || updated_in_region.get(slot).copied().unwrap_or(false) {
                continue;
            }
            let root = gradient.owner_root;
            {
                let parameter =
                    read_value(&self.backend, &self.owners, &self.program.0.values, root)?;
                check_version(parameter.version(), self.forward_versions[root].unwrap())?;
            }
            self.owners[root].as_ref().unwrap().check_writable()?;
        }
        self.forward_ready = false;
        self.update_ready = false;
        self.gradient_state = GradientStatus::Invalid;
        if !self.backend.supports_batched_update() {
            for (slot, (&selected, gradient)) in
                self.selected.iter().zip(&self.gradients).enumerate()
            {
                if !selected || updated_in_region.get(slot).copied().unwrap_or(false) {
                    continue;
                }
                let root = gradient.owner_root;
                let mut parameter = self.owners[root]
                    .as_ref()
                    .unwrap()
                    .write_checked(self.forward_versions[root].unwrap())?;
                self.backend.update(&mut parameter, &gradient.data, rate)?;
            }
            self.gradient_state = GradientStatus::Valid;
            return Ok(());
        }
        for target_dtype in [DType::F32, DType::Bf16, DType::F16, DType::Complex64] {
            let mut slot = 0usize;
            while slot < self.selected.len() {
                let mut batch = [0usize; 8];
                let mut count = 0usize;
                while slot < self.selected.len() && count < 8 {
                    if self.selected[slot]
                        && !updated_in_region.get(slot).copied().unwrap_or(false)
                        && self.program.0.values[self.gradients[slot].owner_root].dtype
                            == target_dtype
                    {
                        batch[count] = slot;
                        count += 1;
                    }
                    slot += 1;
                }
                if count == 0 {
                    break;
                }
                let mut guards = [None, None, None, None, None, None, None, None];
                for (dst, &s) in guards[..count].iter_mut().zip(&batch[..count]) {
                    let root = self.gradients[s].owner_root;
                    *dst = Some(
                        self.owners[root]
                            .as_ref()
                            .unwrap()
                            .write_checked(self.forward_versions[root].unwrap())?,
                    );
                }
                let [
                    mut g0,
                    mut g1,
                    mut g2,
                    mut g3,
                    mut g4,
                    mut g5,
                    mut g6,
                    mut g7,
                ] = guards;
                let gr = |i: usize| &self.gradients[batch[i]].data;
                match count {
                    1 => self.backend.update_batch(
                        &mut [&mut **g0.as_mut().unwrap()],
                        &[gr(0)],
                        rate,
                    )?,
                    2 => self.backend.update_batch(
                        &mut [&mut **g0.as_mut().unwrap(), &mut **g1.as_mut().unwrap()],
                        &[gr(0), gr(1)],
                        rate,
                    )?,
                    3 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2)],
                        rate,
                    )?,
                    4 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                            &mut **g3.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2), gr(3)],
                        rate,
                    )?,
                    5 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                            &mut **g3.as_mut().unwrap(),
                            &mut **g4.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2), gr(3), gr(4)],
                        rate,
                    )?,
                    6 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                            &mut **g3.as_mut().unwrap(),
                            &mut **g4.as_mut().unwrap(),
                            &mut **g5.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2), gr(3), gr(4), gr(5)],
                        rate,
                    )?,
                    7 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                            &mut **g3.as_mut().unwrap(),
                            &mut **g4.as_mut().unwrap(),
                            &mut **g5.as_mut().unwrap(),
                            &mut **g6.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2), gr(3), gr(4), gr(5), gr(6)],
                        rate,
                    )?,
                    8 => self.backend.update_batch(
                        &mut [
                            &mut **g0.as_mut().unwrap(),
                            &mut **g1.as_mut().unwrap(),
                            &mut **g2.as_mut().unwrap(),
                            &mut **g3.as_mut().unwrap(),
                            &mut **g4.as_mut().unwrap(),
                            &mut **g5.as_mut().unwrap(),
                            &mut **g6.as_mut().unwrap(),
                            &mut **g7.as_mut().unwrap(),
                        ],
                        &[gr(0), gr(1), gr(2), gr(3), gr(4), gr(5), gr(6), gr(7)],
                        rate,
                    )?,
                    _ => unreachable!(),
                }
            }
        }
        self.gradient_state = GradientStatus::Valid;
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn internals_mut(&mut self) -> CorePartsMut<'_, B> {
        CorePartsMut {
            backend: &self.backend,
            program: &self.program,
            owners: &mut self.owners,
            gradients: &mut self.gradients,
            steps: &mut self.steps,
            roots: &self.roots,
            resources: &mut self.resources,
        }
    }
    #[allow(clippy::type_complexity)]
    pub(crate) fn owners_and_gradients_mut(
        &mut self,
    ) -> (&[Option<Shared<B::Tensor>>], &mut [Gradient<B::Tensor>]) {
        (&self.owners, &mut self.gradients)
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn gradient_mut(&mut self, slot: usize) -> &mut B::Tensor {
        &mut self.gradients[slot].data
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn gradient_ref(&self, slot: usize) -> &B::Tensor {
        &self.gradients[slot].data
    }
    pub(crate) fn step_count(&self) -> usize {
        self.steps.len()
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn gradient_count(&self) -> usize {
        self.gradients.len()
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn step_forward(&self, idx: usize) -> Option<&B::Forward> {
        self.steps.get(idx).map(|s| &s.forward)
    }
    /// Elide duplicate pure forward steps writing the exact same `(key, root_inputs)` into a
    /// pooled storage buffer that already holds that result (e.g. detach CSE).
    #[cfg(feature = "cuda")]
    pub(crate) fn elide_duplicate_forward_steps<K, F, N>(&mut self, mut key_of: F, mut make_noop: N)
    where
        K: PartialEq,
        F: FnMut(&B::Forward, [Option<usize>; 4]) -> Option<K>,
        N: FnMut() -> B::Forward,
    {
        let values = &self.program.0.values;
        let mut last_writes: Vec<(Shared<B::Tensor>, Option<K>)> = Vec::new();
        for step in &mut self.steps {
            let Some(dst) = &self.owners[step.output] else {
                continue;
            };
            let roots = step.inputs.map(|v| v.map(|i| values[i].root));
            let key = key_of(&step.forward, roots);
            if let Some((_, previous)) = last_writes
                .iter_mut()
                .find(|(owner, _)| dst.shares_storage(owner))
            {
                if key.is_some() && *previous == key {
                    step.forward = make_noop();
                }
                *previous = key;
            } else {
                last_writes.push((dst.clone(), key));
            }
        }
    }
    /// Statically alias private non-leaf intermediate gradient slots (and single-writer leaf
    /// targets) whose only writer is an identity VJP (e.g. dense `Add`, left `Sub`, same-dtype
    /// `Cast`, or dense `ComplexBinary` `Add`/left-`Sub`). When `nvrtc_barrier` is `Some`,
    /// aliasing is restricted strictly to slots whose producers and consumers lie before the
    /// barrier. Leaves pointer addresses immutable across steps, preserving CUDA Graph safety.
    #[cfg(feature = "cuda")]
    pub(crate) fn alias_static_identity_gradients<F>(
        &mut self,
        nvrtc_barrier: Option<usize>,
        protected_slots: &[usize],
        mut is_identity: F,
    ) -> Result<()>
    where
        F: FnMut(&B::Backward) -> bool,
    {
        if self.steps.is_empty() {
            return Ok(());
        }
        let n_grads = self.gradients.len();
        let mut writers = vec![0usize; n_grads];
        for slot in self.roots.iter().filter_map(|r| r.gradient) {
            writers[slot] += 1;
        }
        for edge in self.steps.iter().flat_map(|s| &s.edges) {
            writers[edge.target] += 1;
        }
        let limit = nvrtc_barrier
            .map(|b| b.min(self.steps.len() - 1))
            .unwrap_or(self.steps.len() - 1);
        let mut blocked = vec![false; n_grads];
        for &s in protected_slots {
            if s < n_grads {
                blocked[s] = true;
            }
        }
        if nvrtc_barrier.is_some() {
            for slot in self.roots.iter().filter_map(|r| r.gradient) {
                blocked[slot] = true;
            }
            for step in &self.steps[limit + 1..] {
                if let Some(s) = step.gradient {
                    blocked[s] = true;
                }
                for edge in &step.edges {
                    blocked[edge.target] = true;
                }
            }
        }
        let resolve = |parent: &[usize], mut s: usize| -> usize {
            while parent[s] != s {
                s = parent[s];
            }
            s
        };
        let mut parent: Vec<usize> = (0..n_grads).collect();
        let values = &self.program.0.values;
        for step in self.steps[..=limit].iter_mut().rev() {
            let Some(raw_up) = step.gradient else {
                continue;
            };
            step.edges.retain(|edge| {
                let up = resolve(&parent, raw_up);
                let slot = resolve(&parent, edge.target);
                if slot == up
                    || blocked[slot]
                    || edge.scratch.is_some()
                    || !edge.contributes
                    || edge.layout.offset() != 0
                    || !edge.layout.is_contiguous()
                    || !is_identity(&edge.plan)
                {
                    return true;
                }
                let slot_def = &values[self.gradients[slot].owner_root];
                let up_def = &values[self.gradients[up].owner_root];
                if slot_def.layout.shape() != edge.layout.shape()
                    || up_def.layout.shape() != edge.layout.shape()
                    || slot_def.dtype != up_def.dtype
                {
                    return true;
                }
                if !self.gradients[slot].leaf && writers[slot] == 1 {
                    parent[slot] = up;
                    return false;
                }
                if !blocked[up]
                    && self.gradients[slot].leaf
                    && writers[slot] == 1
                    && writers[up] == 1
                    && !self.gradients[up].leaf
                {
                    parent[up] = slot;
                    return false;
                }
                true
            });
        }
        // Pass 2: rewrite all root/step/edge/value gradient slot references to canonical owners.
        for root in &mut self.roots {
            if let Some(s) = root.gradient {
                root.gradient = Some(resolve(&parent, s));
            }
        }
        for step in &mut self.steps {
            if let Some(s) = step.gradient {
                step.gradient = Some(resolve(&parent, s));
            }
            for edge in &mut step.edges {
                edge.target = resolve(&parent, edge.target);
            }
        }
        for vg in &mut self.value_gradients {
            if let Some(s) = *vg {
                *vg = Some(resolve(&parent, s));
            }
        }
        self.aliased_leaf_upstreams.clear();
        for step in &self.steps {
            if let Some(s) = step.gradient {
                if self.gradients[s].leaf
                    && step.edges.iter().any(|e| e.contributes)
                    && !self.aliased_leaf_upstreams.contains(&s)
                {
                    self.aliased_leaf_upstreams.push(s);
                }
            }
        }
        for slot in 0..n_grads {
            if parent[slot] != slot {
                let grad = &mut self.gradients[slot];
                grad.dead = true;
                let def = &self.program.0.values[grad.owner_root];
                self.resources.gradient_bytes -= def.layout.shape().len() * def.dtype.byte_size();
                grad.data = self.backend.zeros(&crate::Shape::new([0])?, def.dtype)?;
            }
        }
        Ok(())
    }
    /// Statically alias private non-leaf single-writer gradient targets onto their single-reader
    /// upstream gradient slot when the backward step supports safe elementwise in-place execution
    /// (`dy` overwritten with `dx`). Preserves immutable device addresses for CUDA Graph capture
    /// and repeated `backward()` calls.
    #[cfg(feature = "cuda")]
    pub(crate) fn alias_static_inplace_gradients<F, G>(
        &mut self,
        nvrtc_barrier: Option<usize>,
        protected_slots: &[usize],
        mut is_inplace: F,
        mut is_inplace_pair0: G,
    ) -> Result<()>
    where
        F: FnMut(&B::Backward) -> bool,
        G: FnMut(&B::Backward, &B::Backward) -> bool,
    {
        if self.steps.is_empty() {
            return Ok(());
        }
        let n_grads = self.gradients.len();
        let mut writers = vec![0usize; n_grads];
        let mut readers = vec![0usize; n_grads];
        for slot in self.roots.iter().filter_map(|r| r.gradient) {
            writers[slot] += 1;
        }
        for step in &self.steps {
            if let Some(g) = step.gradient {
                readers[g] += 1;
            }
            for edge in &step.edges {
                writers[edge.target] += 1;
            }
        }
        let limit = nvrtc_barrier
            .map(|b| b.min(self.steps.len() - 1))
            .unwrap_or(self.steps.len() - 1);
        let mut blocked = vec![false; n_grads];
        for &s in protected_slots {
            if s < n_grads {
                blocked[s] = true;
            }
        }
        if nvrtc_barrier.is_some() {
            for slot in self.roots.iter().filter_map(|r| r.gradient) {
                blocked[slot] = true;
            }
            for step in &self.steps[limit + 1..] {
                if let Some(s) = step.gradient {
                    blocked[s] = true;
                }
                for edge in &step.edges {
                    blocked[edge.target] = true;
                }
            }
        }
        let resolve = |parent: &[usize], mut s: usize| -> usize {
            while parent[s] != s {
                s = parent[s];
            }
            s
        };
        let mut parent: Vec<usize> = (0..n_grads).collect();
        let values = &self.program.0.values;
        for step in self.steps[..=limit].iter().rev() {
            let Some(raw_up) = step.gradient else {
                continue;
            };
            let ok_plan = match step.edges.as_slice() {
                [e0] => is_inplace(&e0.plan),
                [e0, e1] => {
                    e1.contributes
                        && e1.scratch.is_none()
                        && resolve(&parent, e0.target) != resolve(&parent, e1.target)
                        && resolve(&parent, e1.target) != resolve(&parent, raw_up)
                        && is_inplace_pair0(&e0.plan, &e1.plan)
                }
                _ => false,
            };
            if !ok_plan {
                continue;
            }
            let edge = &step.edges[0];
            let raw_slot = edge.target;
            let up = resolve(&parent, raw_up);
            let slot = resolve(&parent, raw_slot);
            if slot == up
                || parent[raw_slot] != raw_slot
                || blocked[raw_up]
                || blocked[raw_slot]
                || blocked[up]
                || blocked[slot]
                || self.gradients[raw_up].leaf
                || self.gradients[raw_slot].leaf
                || self.gradients[up].leaf
                || self.gradients[slot].leaf
                || readers[raw_up] != 1
                || writers[raw_slot] != 1
                || !edge.contributes
                || edge.scratch.is_some()
                || edge.layout.offset() != 0
                || !edge.layout.is_contiguous()
            {
                continue;
            }
            let slot_def = &values[self.gradients[slot].owner_root];
            let up_def = &values[self.gradients[up].owner_root];
            if slot_def.layout.shape() != edge.layout.shape()
                || up_def.layout.shape() != edge.layout.shape()
                || slot_def.dtype != up_def.dtype
            {
                continue;
            }
            parent[raw_slot] = up;
        }
        if !parent.iter().enumerate().any(|(slot, &p)| p != slot) {
            return Ok(());
        }
        for root in &mut self.roots {
            if let Some(s) = root.gradient {
                root.gradient = Some(resolve(&parent, s));
            }
        }
        for step in &mut self.steps {
            if let Some(s) = step.gradient {
                step.gradient = Some(resolve(&parent, s));
            }
            for edge in &mut step.edges {
                edge.target = resolve(&parent, edge.target);
            }
        }
        for vg in &mut self.value_gradients {
            if let Some(s) = *vg {
                *vg = Some(resolve(&parent, s));
            }
        }
        for slot in 0..n_grads {
            if parent[slot] != slot {
                let grad = &mut self.gradients[slot];
                grad.dead = true;
                let def = &self.program.0.values[grad.owner_root];
                self.resources.gradient_bytes -= def.layout.shape().len() * def.dtype.byte_size();
                grad.data = self.backend.zeros(&crate::Shape::new([0])?, def.dtype)?;
            }
        }
        Ok(())
    }
    pub(crate) fn can_peephole_chain(&self, idx: usize) -> bool {
        if idx + 1 >= self.steps.len() {
            return false;
        }
        let v_mid = self.steps[idx].output;
        if self.steps[idx].inputs.iter().all(Option::is_none)
            || self.program.roots().iter().any(|r| r.index == v_mid)
        {
            return false;
        }
        let values = &self.program.0.values;
        if values
            .iter()
            .enumerate()
            .any(|(i, def)| i != v_mid && def.root == v_mid)
        {
            return false;
        }
        for (k, step) in self.steps.iter().enumerate() {
            if k != idx + 1 && step.inputs.contains(&Some(v_mid)) {
                return false;
            }
        }
        let mid_uses = self.steps[idx + 1]
            .inputs
            .iter()
            .filter(|&&inp| inp == Some(v_mid))
            .count();
        if mid_uses != 1 {
            return false;
        }
        !self.steps[idx]
            .edges
            .iter()
            .any(|e| e.scratch.is_some() || !e.contributes)
            && !self.steps[idx + 1]
                .edges
                .iter()
                .any(|e| e.scratch.is_some() || !e.contributes)
    }

    pub(crate) fn try_peephole_fuse<F>(&mut self, idx: usize, fuse: F) -> Result<Option<usize>>
    where
        F: FnOnce(
            &[Definition],
            &B,
            PeepholeStepRef<'_, B>,
            PeepholeStepRef<'_, B>,
        ) -> Result<Option<PeepholeRewrite<B>>>,
    {
        if !self.can_peephole_chain(idx) {
            return Ok(None);
        }
        let v_mid = self.steps[idx].output;
        let values = &self.program.0.values;
        let s0_edges: Vec<PeepholeEdgeRef<'_, B>> = self.steps[idx]
            .edges
            .iter()
            .map(|e| PeepholeEdgeRef {
                plan: &e.plan,
                target: e.target,
                layout: &e.layout,
            })
            .collect();
        let s1_edges: Vec<PeepholeEdgeRef<'_, B>> = self.steps[idx + 1]
            .edges
            .iter()
            .map(|e| PeepholeEdgeRef {
                plan: &e.plan,
                target: e.target,
                layout: &e.layout,
            })
            .collect();
        let s0 = PeepholeStepRef {
            output: self.steps[idx].output,
            inputs: self.steps[idx].inputs,
            forward: &self.steps[idx].forward,
            edges: &s0_edges,
        };
        let s1 = PeepholeStepRef {
            output: self.steps[idx + 1].output,
            inputs: self.steps[idx + 1].inputs,
            forward: &self.steps[idx + 1].forward,
            edges: &s1_edges,
        };
        let Some(rewrite) = fuse(values, &self.backend, s0, s1)? else {
            return Ok(None);
        };
        let mut step_deps = [false; 4];
        let mut new_edges = Vec::with_capacity(rewrite.edges.len());
        for edge in rewrite.edges {
            let deps = B::dependencies(&edge.plan);
            for k in 0..4 {
                step_deps[k] |= deps[k];
            }
            new_edges.push(Edge {
                take_upstream: false,
                plan: edge.plan,
                target: edge.target,
                layout: edge.layout,
                dependencies: deps,
                contributes: true,
                scratch: None,
                projection: None,
            });
        }
        // If liveness pooling aliased a newly-retained compute input's buffer with `step[idx + 1]`'s
        // output or any other value, decouple it (preferring to recycle the elided `v_mid` buffer).
        let mid_def = &values[v_mid];
        let mid_bytes = mid_def.layout.shape().len() * mid_def.dtype.byte_size();
        let mid = self.owners[v_mid].as_ref().unwrap();
        let shared_elsewhere = |root, storage: &Shared<B::Tensor>| {
            self.owners.iter().enumerate().any(|(other, owner)| {
                other != root && owner.as_ref().is_some_and(|o| o.shares_storage(storage))
            })
        };
        let mid_unique = !shared_elsewhere(v_mid, mid);
        let mut mid_recycled = false;
        let mut decoupled: Vec<(usize, Shared<B::Tensor>, usize)> = Vec::new();
        for inp in rewrite.inputs.iter().flatten() {
            let inp_root = values[*inp].root;
            let inp_def = &values[inp_root];
            // Inputs already saved by either step stay live for the whole reverse pass.
            let already_saved = self.steps[idx..=idx + 1].iter().any(|step| {
                step.inputs
                    .iter()
                    .zip(step.dependencies)
                    .any(|(v, saved)| saved && v.is_some_and(|v| values[v].root == inp_root))
            });
            if !matches!(inp_def.kind, Kind::Compute { .. })
                || already_saved
                || decoupled.iter().any(|(r, _, _)| *r == inp_root)
                || !shared_elsewhere(inp_root, self.owners[inp_root].as_ref().unwrap())
            {
                continue;
            }
            if mid_unique
                && !mid_recycled
                && mid_def.layout.shape() == inp_def.layout.shape()
                && mid_def.dtype == inp_def.dtype
            {
                mid_recycled = true;
                decoupled.push((inp_root, mid.clone(), 0));
            } else {
                let fresh =
                    Shared::new(self.backend.zeros(inp_def.layout.shape(), inp_def.dtype)?)?;
                let extra = inp_def.layout.shape().len() * inp_def.dtype.byte_size();
                decoupled.push((inp_root, fresh, extra));
            }
        }
        self.owners[v_mid] = None;
        if mid_unique && !mid_recycled {
            self.resources.activation_bytes -= mid_bytes;
        }
        for (inp_root, replacement, extra_bytes) in decoupled {
            self.owners[inp_root] = Some(replacement);
            self.resources.activation_bytes =
                self.resources.activation_bytes.saturating_add(extra_bytes);
        }
        if let Some(g_mid) = self.steps[idx].gradient {
            self.gradients[g_mid].dead = true;
            self.gradients[g_mid].data = self
                .backend
                .zeros(&crate::Shape::new([0])?, mid_def.dtype)?;
            self.resources.gradient_bytes -= mid_bytes;
        }
        self.steps[idx].inputs = [None, None, None, None];
        self.steps[idx].forward = rewrite.elided_forward;
        self.steps[idx].gradient = None;
        self.steps[idx].edges.clear();
        self.steps[idx].dependencies = [false; 4];
        self.steps[idx].saved = [None, None, None, None];

        self.steps[idx + 1].inputs = rewrite.inputs;
        self.steps[idx + 1].forward = rewrite.fused_forward;
        self.steps[idx + 1].edges = new_edges;
        self.steps[idx + 1].dependencies = step_deps;
        self.steps[idx + 1].saved = [None, None, None, None];
        Ok(Some(v_mid))
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn capture_leaf_roots(&mut self, leaves: &[Value]) -> Result<Vec<(usize, bool)>> {
        self.selected.fill(false);
        for &leaf in leaves {
            let slot = self
                .leaf_gradient(leaf)?
                .ok_or_else(|| invalid("SGD selected an unused or non-gradient leaf"))?;
            self.selected[slot] = true;
        }
        let mut updated_roots = Vec::new();
        for (selected, gradient) in self.selected.iter().zip(&self.gradients) {
            if *selected {
                updated_roots.push(gradient.owner_root);
            }
        }
        let mut out = Vec::with_capacity(self.program.0.leaves.len());
        for leaf in &self.program.0.leaves {
            let root = self.program.0.values[leaf.index].root;
            if out.iter().any(|&(r, _)| r == root) {
                continue;
            }
            out.push((root, updated_roots.contains(&root)));
        }
        Ok(out)
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn matches_updated_leaves(
        &mut self,
        leaves: &[Value],
        expected_roots: &[usize],
    ) -> Result<bool> {
        self.selected.fill(false);
        for &leaf in leaves {
            let slot = self
                .leaf_gradient(leaf)?
                .ok_or_else(|| invalid("SGD selected an unused or non-gradient leaf"))?;
            self.selected[slot] = true;
        }
        let mut matched = 0usize;
        for (selected, gradient) in self.selected.iter().zip(&self.gradients) {
            if !*selected {
                continue;
            }
            if !expected_roots.contains(&gradient.owner_root) {
                return Ok(false);
            }
            matched += 1;
        }
        Ok(matched == expected_roots.len())
    }
    pub(crate) fn mark_captured_step_done(&mut self, ok: bool) {
        self.forward_ready = false;
        self.update_ready = false;
        self.gradient_state = if ok {
            GradientStatus::Valid
        } else {
            GradientStatus::Invalid
        };
    }
    pub(crate) fn record_leaf_versions(&mut self) -> Result<()> {
        let graph = &self.program.0;
        for leaf in &graph.leaves {
            self.forward_versions[leaf.index] =
                Some(read_value(&self.backend, &self.owners, &graph.values, leaf.index)?.version());
        }
        Ok(())
    }
    pub(crate) fn mark_gradients_ready(&mut self) {
        self.gradient_state = GradientStatus::Valid;
        self.update_ready = true;
    }
    pub(crate) fn validate_optimizer_leaves(
        &self,
        leaves: &[Value],
    ) -> Result<Vec<(usize, usize)>> {
        if !self.update_ready || self.gradient_state != GradientStatus::Valid {
            return Err(invalid(
                "optimizer step requires valid gradients from backward",
            ));
        }
        let mut pairs = Vec::with_capacity(leaves.len());
        for &leaf in leaves {
            let slot = self
                .leaf_gradient(leaf)?
                .ok_or_else(|| invalid("optimizer selected an unused or non-gradient leaf"))?;
            let root = self.gradients[slot].owner_root;
            {
                let parameter =
                    read_value(&self.backend, &self.owners, &self.program.0.values, root)?;
                check_version(parameter.version(), self.forward_versions[root].unwrap())?;
            }
            self.owners[root].as_ref().unwrap().check_writable()?;
            pairs.push((root, slot));
        }
        Ok(pairs)
    }
    pub(crate) fn apply_optimizer_update<F>(&mut self, leaves: &[Value], update: F) -> Result<()>
    where
        F: FnOnce(&mut [&mut B::Tensor], &[&B::Tensor]) -> Result<()>,
    {
        let pairs = self.validate_optimizer_leaves(leaves)?;
        self.forward_ready = false;
        self.update_ready = false;
        self.gradient_state = GradientStatus::Invalid;
        let mut guards = Vec::with_capacity(pairs.len());
        for &(root, _) in &pairs {
            let expected = self.forward_versions[root].unwrap();
            guards.push(
                self.owners[root]
                    .as_ref()
                    .unwrap()
                    .write_checked(expected)?,
            );
        }
        let mut param_refs: Vec<&mut B::Tensor> = guards.iter_mut().map(|g| &mut **g).collect();
        let grad_refs: Vec<&B::Tensor> = pairs
            .iter()
            .map(|&(_, slot)| &self.gradients[slot].data)
            .collect();
        let result = update(&mut param_refs, &grad_refs);
        if result.is_ok() {
            self.gradient_state = GradientStatus::Valid;
        }
        result
    }
}
