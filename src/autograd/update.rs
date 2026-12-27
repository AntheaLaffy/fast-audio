use super::{
    GradientStatus, Value,
    backend::Backend,
    engine::{Core, check_version, read_value},
};
use crate::{Result, error::invalid};

impl<B: Backend> Core<B> {
    pub(crate) fn sgd(&mut self, leaves: &[Value], rate: f32) -> Result<()> {
        if !rate.is_finite() || rate < 0. {
            return Err(invalid("SGD rate must be finite and nonnegative"));
        }
        if leaves.is_empty() {
            return Ok(());
        }
        if self.gradient_state != GradientStatus::Valid || !self.forward_ready || !self.update_ready
        {
            return Err(invalid(
                "SGD requires valid gradients from backward on the current forward",
            ));
        }
        self.selected.fill(false);
        for &leaf in leaves {
            let slot = self
                .leaf_gradient(leaf)?
                .ok_or_else(|| invalid("SGD selected an unused or non-gradient leaf"))?;
            self.selected[slot] = true;
        }
        for (selected, gradient) in self.selected.iter().zip(&self.gradients) {
            if !selected {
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
            for (selected, gradient) in self.selected.iter().zip(&self.gradients) {
                if !selected {
                    continue;
                }
                let root = gradient.owner_root;
                // Recheck under the actual writer: a preflight lease cannot exclude
                // concurrent aliases after it is released. Prior writes are not rolled back.
                let mut parameter = self.owners[root]
                    .as_ref()
                    .unwrap()
                    .write_checked(self.forward_versions[root].unwrap())?;
                self.backend.update(&mut parameter, &gradient.data, rate)?;
            }
            self.gradient_state = GradientStatus::Valid;
            return Ok(());
        }
        // Batch up to 8 parameter updates at a time on the stack (zero hot-path heap allocations).
        let mut slot = 0usize;
        while slot < self.selected.len() {
            let mut batch = [0usize; 8];
            let mut count = 0usize;
            while slot < self.selected.len() && count < 8 {
                if self.selected[slot] {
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
                // Recheck under the actual writer: a preflight lease cannot exclude
                // concurrent aliases after it is released. Prior writes are not rolled back.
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
                1 => {
                    self.backend
                        .update_batch(&mut [&mut **g0.as_mut().unwrap()], &[gr(0)], rate)?
                }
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
        self.gradient_state = GradientStatus::Valid;
        Ok(())
    }
}
