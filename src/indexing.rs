//! Prepared differentiable `IndexSelect`, `Gather`, and deterministic `ScatterAdd` on CPU.
//!
//! All three operators support `F32`, `Bf16`, and `F16` value storage with `I64` or `U32`
//! non-differentiable auxiliary index tensors. Half-precision scatter-adds accumulate in FP32
//! in fixed ascending index order to prevent duplicate-collision rounding drift.

use crate::{
    DType, GradientMode, Result, Shape, TypedTensor, bf16_to_f32,
    embedding::{
        IdxElem, IndexSlice, add_half_row_to_f32_with, f32_row_to_half_with, half_row_to_f32_with,
        has_avx2, has_avx2_f16c,
    },
    error::invalid,
    f16_to_f32, f32_to_bf16, f32_to_f16,
};
use std::cell::RefCell;

/// Validated geometry for `IndexSelect`: `input[outer, S, inner]` indexed along `axis` by
/// 1D `indices[K]` -> `output[outer, K, inner]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexSelectSpec {
    input_shape: Shape,
    output_shape: Shape,
    axis: usize,
    num_indices: usize,
    outer: usize,
    axis_dim: usize,
    inner: usize,
}

impl IndexSelectSpec {
    pub fn new(input_shape: &Shape, axis: usize, num_indices: usize) -> Result<Self> {
        let dims = input_shape.dims();
        if axis >= dims.len() {
            return Err(invalid("index_select axis out of bounds"));
        }
        let mut out_dims = dims.to_vec();
        out_dims[axis] = num_indices;
        let output_shape = Shape::new(out_dims)?;
        let outer = dims[..axis].iter().product();
        let axis_dim = dims[axis];
        let inner = dims[axis + 1..].iter().product();
        Ok(Self {
            input_shape: input_shape.clone(),
            output_shape,
            axis,
            num_indices,
            outer,
            axis_dim,
            inner,
        })
    }

    pub fn input_shape(&self) -> &Shape {
        &self.input_shape
    }
    pub fn output_shape(&self) -> &Shape {
        &self.output_shape
    }
    pub fn index_shape(&self) -> Result<Shape> {
        Shape::new([self.num_indices])
    }
    pub fn axis(&self) -> usize {
        self.axis
    }
    pub fn num_indices(&self) -> usize {
        self.num_indices
    }
    pub fn outer(&self) -> usize {
        self.outer
    }
    pub fn axis_dim(&self) -> usize {
        self.axis_dim
    }
    pub fn inner(&self) -> usize {
        self.inner
    }
}

/// Validated geometry for PyTorch-compatible arbitrary-axis `Gather`:
/// `out[i_0, ..., i_axis, ..., i_{R-1}] = input[i_0, ..., index[i_0, ..., i_axis, ..., i_{R-1}], ..., i_{R-1}]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatherSpec {
    input_shape: Shape,
    index_shape: Shape,
    axis: usize,
    matched_other_dims: bool,
    outer: usize,
    input_axis_dim: usize,
    index_axis_dim: usize,
    inner: usize,
}

impl GatherSpec {
    pub fn new(input_shape: &Shape, axis: usize, index_shape: &Shape) -> Result<Self> {
        let in_dims = input_shape.dims();
        let idx_dims = index_shape.dims();
        if in_dims.is_empty() || in_dims.len() != idx_dims.len() {
            return Err(invalid("gather input and index must have equal rank >= 1"));
        }
        if axis >= in_dims.len() {
            return Err(invalid("gather axis out of bounds"));
        }
        let mut matched = true;
        for j in 0..in_dims.len() {
            if j != axis {
                if idx_dims[j] > in_dims[j] {
                    return Err(invalid(
                        "gather index dimension exceeds input dimension on non-gather axis",
                    ));
                }
                if idx_dims[j] != in_dims[j] {
                    matched = false;
                }
            }
        }
        let outer = idx_dims[..axis].iter().product();
        let inner = idx_dims[axis + 1..].iter().product();
        Ok(Self {
            input_shape: input_shape.clone(),
            index_shape: index_shape.clone(),
            axis,
            matched_other_dims: matched,
            outer,
            input_axis_dim: in_dims[axis],
            index_axis_dim: idx_dims[axis],
            inner,
        })
    }

    pub fn input_shape(&self) -> &Shape {
        &self.input_shape
    }
    pub fn index_shape(&self) -> &Shape {
        &self.index_shape
    }
    pub fn output_shape(&self) -> &Shape {
        &self.index_shape
    }
    pub fn axis(&self) -> usize {
        self.axis
    }
    pub fn matched_other_dims(&self) -> bool {
        self.matched_other_dims
    }
    pub fn outer(&self) -> usize {
        self.outer
    }
    pub fn input_axis_dim(&self) -> usize {
        self.input_axis_dim
    }
    pub fn index_axis_dim(&self) -> usize {
        self.index_axis_dim
    }
    pub fn inner(&self) -> usize {
        self.inner
    }
}

/// Validated geometry for deterministic arbitrary-axis `ScatterAdd`:
/// `out[i_0, ..., index[i_0, ..., k, ..., i_{R-1}], ..., i_{R-1}] += src[i_0, ..., k, ..., i_{R-1}]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterAddSpec {
    output_shape: Shape,
    index_shape: Shape,
    axis: usize,
    matched_other_dims: bool,
    outer: usize,
    output_axis_dim: usize,
    index_axis_dim: usize,
    inner: usize,
}

impl ScatterAddSpec {
    pub fn new(output_shape: &Shape, axis: usize, index_shape: &Shape) -> Result<Self> {
        let out_dims = output_shape.dims();
        let idx_dims = index_shape.dims();
        if out_dims.is_empty() || out_dims.len() != idx_dims.len() {
            return Err(invalid(
                "scatter_add output and index must have equal rank >= 1",
            ));
        }
        if axis >= out_dims.len() {
            return Err(invalid("scatter_add axis out of bounds"));
        }
        let mut matched = true;
        for j in 0..out_dims.len() {
            if j != axis {
                if idx_dims[j] > out_dims[j] {
                    return Err(invalid(
                        "scatter_add index dimension exceeds output dimension on non-scatter axis",
                    ));
                }
                if idx_dims[j] != out_dims[j] {
                    matched = false;
                }
            }
        }
        let outer = idx_dims[..axis].iter().product();
        let inner = idx_dims[axis + 1..].iter().product();
        Ok(Self {
            output_shape: output_shape.clone(),
            index_shape: index_shape.clone(),
            axis,
            matched_other_dims: matched,
            outer,
            output_axis_dim: out_dims[axis],
            index_axis_dim: idx_dims[axis],
            inner,
        })
    }

    pub fn from_gather(spec: &GatherSpec) -> Self {
        Self {
            output_shape: spec.input_shape.clone(),
            index_shape: spec.index_shape.clone(),
            axis: spec.axis,
            matched_other_dims: spec.matched_other_dims,
            outer: spec.outer,
            output_axis_dim: spec.input_axis_dim,
            index_axis_dim: spec.index_axis_dim,
            inner: spec.inner,
        }
    }

    pub fn to_gather(&self) -> GatherSpec {
        GatherSpec {
            input_shape: self.output_shape.clone(),
            index_shape: self.index_shape.clone(),
            axis: self.axis,
            matched_other_dims: self.matched_other_dims,
            outer: self.outer,
            input_axis_dim: self.output_axis_dim,
            index_axis_dim: self.index_axis_dim,
            inner: self.inner,
        }
    }

    pub fn output_shape(&self) -> &Shape {
        &self.output_shape
    }
    pub fn index_shape(&self) -> &Shape {
        &self.index_shape
    }
    pub fn src_shape(&self) -> &Shape {
        &self.index_shape
    }
    pub fn axis(&self) -> usize {
        self.axis
    }
    pub fn matched_other_dims(&self) -> bool {
        self.matched_other_dims
    }
    pub fn outer(&self) -> usize {
        self.outer
    }
    pub fn output_axis_dim(&self) -> usize {
        self.output_axis_dim
    }
    pub fn index_axis_dim(&self) -> usize {
        self.index_axis_dim
    }
    pub fn inner(&self) -> usize {
        self.inner
    }
}

fn dense_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for j in (0..dims.len().saturating_sub(1)).rev() {
        strides[j] = strides[j + 1] * dims[j + 1];
    }
    strides
}

#[inline]
fn mapped_offset(
    flat: usize,
    idx_dims: &[usize],
    target_strides: &[usize],
    axis: usize,
    idx_val: usize,
) -> usize {
    let mut rem = flat;
    let mut out = idx_val * target_strides[axis];
    for j in (0..idx_dims.len()).rev() {
        let d = idx_dims[j];
        let coord = rem % d;
        rem /= d;
        if j != axis {
            out += coord * target_strides[j];
        }
    }
    out
}

/// Prepared CPU `IndexSelect` forward plan.
pub struct IndexSelectPlan {
    spec: IndexSelectSpec,
    index_shape: Shape,
}

impl IndexSelectPlan {
    pub fn new(spec: IndexSelectSpec) -> Result<Self> {
        let index_shape = spec.index_shape()?;
        Ok(Self { spec, index_shape })
    }
    pub fn spec(&self) -> &IndexSelectSpec {
        &self.spec
    }

    pub fn run(
        &self,
        input: &TypedTensor,
        indices: &TypedTensor,
        output: &mut TypedTensor,
    ) -> Result<()> {
        input.shape().expect(self.spec.input_shape.dims())?;
        output.shape().expect(self.spec.output_shape.dims())?;
        if input.dtype() != output.dtype() || !input.dtype().is_float() {
            return Err(invalid(
                "index_select input and output must share a floating-point dtype",
            ));
        }
        if self.spec.output_shape.is_empty() {
            let _ = IndexSlice::from_typed_validated(indices, &self.index_shape, usize::MAX)?;
            return Ok(());
        }
        let idx = IndexSlice::from_typed_validated(indices, &self.index_shape, self.spec.axis_dim)?;
        let (outer, s, k, inner) = (
            self.spec.outer,
            self.spec.axis_dim,
            self.spec.num_indices,
            self.spec.inner,
        );
        match (input, output, idx) {
            (TypedTensor::F32(x), TypedTensor::F32(y), IndexSlice::I64(id)) => {
                copy_index_select(x.data(), id, y.data_mut(), outer, s, k, inner);
            }
            (TypedTensor::F32(x), TypedTensor::F32(y), IndexSlice::U32(id)) => {
                copy_index_select(x.data(), id, y.data_mut(), outer, s, k, inner);
            }
            (TypedTensor::Bf16(x), TypedTensor::Bf16(y), IndexSlice::I64(id)) => {
                copy_index_select(x.bits(), id, y.bits_mut(), outer, s, k, inner);
            }
            (TypedTensor::Bf16(x), TypedTensor::Bf16(y), IndexSlice::U32(id)) => {
                copy_index_select(x.bits(), id, y.bits_mut(), outer, s, k, inner);
            }
            (TypedTensor::F16(x), TypedTensor::F16(y), IndexSlice::I64(id)) => {
                copy_index_select(x.bits(), id, y.bits_mut(), outer, s, k, inner);
            }
            (TypedTensor::F16(x), TypedTensor::F16(y), IndexSlice::U32(id)) => {
                copy_index_select(x.bits(), id, y.bits_mut(), outer, s, k, inner);
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn copy_index_select_avx2<T: Copy, I: IdxElem>(
    src: &[T],
    idx: &[I],
    dst: &mut [T],
    outer: usize,
    s: usize,
    k: usize,
    inner: usize,
) {
    let row_bytes = inner * size_of::<T>();
    let prefetch = s.saturating_mul(row_bytes) > 512 * 1024 && row_bytes >= 128;
    let nt = row_bytes >= 256 && crate::embedding::stream_output(std::mem::size_of_val(dst));
    // SAFETY: all indices are in 0..s and each table produces k full rows.
    // Stream only whole cache lines and fence once for the entire output.
    unsafe {
        for o in 0..outer {
            let from = &src[o * s * inner..(o + 1) * s * inner];
            let to = &mut dst[o * k * inner..(o + 1) * k * inner];
            crate::embedding::embed_fwd_rows_avx2(from, idx, to, inner, prefetch, nt);
        }
        if nt {
            std::arch::x86_64::_mm_sfence();
        }
    }
}

fn copy_index_select<T: Copy, I: IdxElem>(
    src: &[T],
    idx: &[I],
    dst: &mut [T],
    outer: usize,
    s: usize,
    k: usize,
    inner: usize,
) {
    if inner == 1 {
        for o in 0..outer {
            let s_base = o * s;
            let d_base = o * k;
            for (ki, &tok) in idx.iter().enumerate() {
                // SAFETY: caller validated shapes and `tok.as_usize() < s`.
                unsafe {
                    *dst.get_unchecked_mut(d_base + ki) =
                        *src.get_unchecked(s_base + tok.as_usize());
                }
            }
        }
        return;
    }
    let row_bytes = inner * size_of::<T>();
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if (32..=4096).contains(&row_bytes) && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 detected and caller validated shapes & bounds.
        unsafe { copy_index_select_avx2(src, idx, dst, outer, s, k, inner) };
        return;
    }
    let src_p = src.as_ptr().cast::<u8>();
    let dst_p = dst.as_mut_ptr().cast::<u8>();
    for o in 0..outer {
        let s_base = o * s * row_bytes;
        let d_base = o * k * row_bytes;
        for (ki, &tok) in idx.iter().enumerate() {
            let row = tok.as_usize();
            // SAFETY: caller validated shapes and `row < s`; shared `src` cannot alias `&mut dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_p.add(s_base + row * row_bytes),
                    dst_p.add(d_base + ki * row_bytes),
                    row_bytes,
                );
            }
        }
    }
}

/// Prepared CPU `IndexSelect` deterministic backward plan.
pub struct IndexSelectBackward {
    spec: IndexSelectSpec,
    index_shape: Shape,
    acc_f32: RefCell<Vec<f32>>,
}

impl IndexSelectBackward {
    pub fn new(spec: IndexSelectSpec) -> Result<Self> {
        Self::new_typed(spec, DType::F32)
    }

    pub(crate) fn new_typed(spec: IndexSelectSpec, dtype: DType) -> Result<Self> {
        let index_shape = spec.index_shape()?;
        let acc_f32 = if dtype == DType::F32 {
            Vec::new()
        } else {
            vec![0.0f32; spec.input_shape.len()]
        };
        Ok(Self {
            spec,
            index_shape,
            acc_f32: RefCell::new(acc_f32),
        })
    }

    pub fn spec(&self) -> &IndexSelectSpec {
        &self.spec
    }

    pub(crate) fn host_scratch_bytes(&self) -> usize {
        self.acc_f32.borrow().capacity() * size_of::<f32>()
    }

    pub fn run(
        &self,
        indices: &TypedTensor,
        upstream: &TypedTensor,
        grad_input: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        upstream.shape().expect(self.spec.output_shape.dims())?;
        grad_input.shape().expect(self.spec.input_shape.dims())?;
        if upstream.dtype() != grad_input.dtype() || !grad_input.dtype().is_float() {
            return Err(invalid(
                "index_select upstream and grad_input must share a floating-point dtype",
            ));
        }
        if self.spec.output_shape.is_empty() {
            let _ = IndexSlice::from_typed_validated(indices, &self.index_shape, usize::MAX)?;
            if mode == GradientMode::Overwrite {
                clear_typed(grad_input);
            }
            return Ok(());
        }
        let idx = IndexSlice::from_typed_validated(indices, &self.index_shape, self.spec.axis_dim)?;
        match (upstream, grad_input, idx) {
            (TypedTensor::F32(dy), TypedTensor::F32(dx), IndexSlice::I64(id)) => {
                index_select_bwd_f32(id, dy.data(), dx.data_mut(), &self.spec, mode);
            }
            (TypedTensor::F32(dy), TypedTensor::F32(dx), IndexSlice::U32(id)) => {
                index_select_bwd_f32(id, dy.data(), dx.data_mut(), &self.spec, mode);
            }
            (TypedTensor::Bf16(dy), TypedTensor::Bf16(dx), IndexSlice::I64(id)) => {
                self.run_half::<true, i64>(id, dy.bits(), dx.bits_mut(), mode);
            }
            (TypedTensor::Bf16(dy), TypedTensor::Bf16(dx), IndexSlice::U32(id)) => {
                self.run_half::<true, u32>(id, dy.bits(), dx.bits_mut(), mode);
            }
            (TypedTensor::F16(dy), TypedTensor::F16(dx), IndexSlice::I64(id)) => {
                self.run_half::<false, i64>(id, dy.bits(), dx.bits_mut(), mode);
            }
            (TypedTensor::F16(dy), TypedTensor::F16(dx), IndexSlice::U32(id)) => {
                self.run_half::<false, u32>(id, dy.bits(), dx.bits_mut(), mode);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn run_half<const IS_BF16: bool, I: IdxElem>(
        &self,
        idx: &[I],
        dy_bits: &[u16],
        dx_bits: &mut [u16],
        mode: GradientMode,
    ) {
        let simd = if IS_BF16 { has_avx2() } else { has_avx2_f16c() };
        let mut acc = self.acc_f32.borrow_mut();
        if acc.len() != dx_bits.len() {
            acc.resize(dx_bits.len(), 0.0);
        }
        if mode == GradientMode::Accumulate {
            half_row_to_f32_with::<IS_BF16>(&mut acc, dx_bits, simd);
        } else {
            acc.fill(0.0);
        }
        let (outer, s, k, inner) = (
            self.spec.outer,
            self.spec.axis_dim,
            self.spec.num_indices,
            self.spec.inner,
        );
        for o in 0..outer {
            let dx_base = o * s * inner;
            let dy_base = o * k * inner;
            for (ki, &tok) in idx.iter().enumerate() {
                let row = tok.as_usize();
                let dst_off = dx_base + row * inner;
                let src_off = dy_base + ki * inner;
                // SAFETY: caller validated shapes and `row < s`.
                unsafe {
                    add_half_row_to_f32_with::<IS_BF16>(
                        acc.get_unchecked_mut(dst_off..dst_off + inner),
                        dy_bits.get_unchecked(src_off..src_off + inner),
                        simd,
                    );
                }
            }
        }
        f32_row_to_half_with::<IS_BF16>(dx_bits, &acc, simd);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn index_select_bwd_f32_csr_avx2(
    offsets: &[u32],
    entries: &[u32],
    dy: &[f32],
    dx: &mut [f32],
    spec: &IndexSelectSpec,
) {
    use std::arch::x86_64::*;
    let outer = spec.outer;
    let s = spec.axis_dim;
    let k = spec.num_indices;
    let inner = spec.inner;
    let dy_base = dy.as_ptr();
    let dx_base = dx.as_mut_ptr();
    let use_nt = (inner & 7) == 0
        && ((dx_base as usize) & 15) == 0
        && crate::embedding::stream_output(std::mem::size_of_val(dx));
    let aligned32 = ((dx_base as usize) & 31) == 0;
    let zero256 = _mm256_setzero_ps();
    let zero128 = _mm_setzero_ps();
    // SAFETY: caller validated shapes, CSR entries `< k`, and AVX2 availability.
    unsafe {
        for o in 0..outer {
            let dy_slice = dy_base.add(o * k * inner);
            let dx_slice = dx_base.add(o * s * inner);
            for row in 0..s {
                let start = *offsets.get_unchecked(row) as usize;
                let end = *offsets.get_unchecked(row + 1) as usize;
                let dp = dx_slice.add(row * inner);
                let count = end - start;
                if count == 0 {
                    if use_nt {
                        let mut j = 0usize;
                        let limit = if aligned32 {
                            inner
                        } else {
                            _mm_stream_ps(dp, zero128);
                            j = 4;
                            inner - 4
                        };
                        while j + 32 <= limit {
                            _mm256_stream_ps(dp.add(j), zero256);
                            _mm256_stream_ps(dp.add(j + 8), zero256);
                            _mm256_stream_ps(dp.add(j + 16), zero256);
                            _mm256_stream_ps(dp.add(j + 24), zero256);
                            j += 32;
                        }
                        while j + 8 <= limit {
                            _mm256_stream_ps(dp.add(j), zero256);
                            j += 8;
                        }
                        if !aligned32 {
                            _mm_stream_ps(dp.add(j), zero128);
                        }
                    } else {
                        std::ptr::write_bytes(dp, 0, inner);
                    }
                } else if count == 1 {
                    let sp = dy_slice.add(*entries.get_unchecked(start) as usize * inner);
                    if use_nt {
                        let mut j = 0usize;
                        let limit = if aligned32 {
                            inner
                        } else {
                            _mm_stream_ps(dp, _mm_loadu_ps(sp));
                            j = 4;
                            inner - 4
                        };
                        while j + 32 <= limit {
                            let v0 = _mm256_loadu_ps(sp.add(j));
                            let v1 = _mm256_loadu_ps(sp.add(j + 8));
                            let v2 = _mm256_loadu_ps(sp.add(j + 16));
                            let v3 = _mm256_loadu_ps(sp.add(j + 24));
                            _mm256_stream_ps(dp.add(j), v0);
                            _mm256_stream_ps(dp.add(j + 8), v1);
                            _mm256_stream_ps(dp.add(j + 16), v2);
                            _mm256_stream_ps(dp.add(j + 24), v3);
                            j += 32;
                        }
                        while j + 8 <= limit {
                            _mm256_stream_ps(dp.add(j), _mm256_loadu_ps(sp.add(j)));
                            j += 8;
                        }
                        if !aligned32 {
                            _mm_stream_ps(dp.add(j), _mm_loadu_ps(sp.add(j)));
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(sp, dp, inner);
                    }
                } else {
                    let sp0 = dy_slice.add(*entries.get_unchecked(start) as usize * inner);
                    let sp1 = dy_slice.add(*entries.get_unchecked(start + 1) as usize * inner);
                    if count == 2 && use_nt {
                        let mut j = 0usize;
                        let limit = if aligned32 {
                            inner
                        } else {
                            _mm_stream_ps(dp, _mm_add_ps(_mm_loadu_ps(sp0), _mm_loadu_ps(sp1)));
                            j = 4;
                            inner - 4
                        };
                        while j + 8 <= limit {
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(sp0.add(j)),
                                _mm256_loadu_ps(sp1.add(j)),
                            );
                            _mm256_stream_ps(dp.add(j), s0);
                            j += 8;
                        }
                        if !aligned32 {
                            _mm_stream_ps(
                                dp.add(j),
                                _mm_add_ps(_mm_loadu_ps(sp0.add(j)), _mm_loadu_ps(sp1.add(j))),
                            );
                        }
                    } else if use_nt {
                        let mut j = 0usize;
                        let limit = if aligned32 {
                            inner
                        } else {
                            let mut acc = _mm_add_ps(_mm_loadu_ps(sp0), _mm_loadu_ps(sp1));
                            for idx_p in (start + 2)..end {
                                let sp =
                                    dy_slice.add(*entries.get_unchecked(idx_p) as usize * inner);
                                acc = _mm_add_ps(acc, _mm_loadu_ps(sp));
                            }
                            _mm_stream_ps(dp, acc);
                            j = 4;
                            inner - 4
                        };
                        while j + 8 <= limit {
                            let mut acc = _mm256_add_ps(
                                _mm256_loadu_ps(sp0.add(j)),
                                _mm256_loadu_ps(sp1.add(j)),
                            );
                            for idx_p in (start + 2)..end {
                                let sp =
                                    dy_slice.add(*entries.get_unchecked(idx_p) as usize * inner);
                                acc = _mm256_add_ps(acc, _mm256_loadu_ps(sp.add(j)));
                            }
                            _mm256_stream_ps(dp.add(j), acc);
                            j += 8;
                        }
                        if !aligned32 {
                            let mut acc =
                                _mm_add_ps(_mm_loadu_ps(sp0.add(j)), _mm_loadu_ps(sp1.add(j)));
                            for idx_p in (start + 2)..end {
                                let sp =
                                    dy_slice.add(*entries.get_unchecked(idx_p) as usize * inner);
                                acc = _mm_add_ps(acc, _mm_loadu_ps(sp.add(j)));
                            }
                            _mm_stream_ps(dp.add(j), acc);
                        }
                    } else {
                        let mut j = 0usize;
                        while j + 8 <= inner {
                            let mut acc = _mm256_add_ps(
                                _mm256_loadu_ps(sp0.add(j)),
                                _mm256_loadu_ps(sp1.add(j)),
                            );
                            for idx_p in (start + 2)..end {
                                let sp =
                                    dy_slice.add(*entries.get_unchecked(idx_p) as usize * inner);
                                acc = _mm256_add_ps(acc, _mm256_loadu_ps(sp.add(j)));
                            }
                            _mm256_storeu_ps(dp.add(j), acc);
                            j += 8;
                        }
                        while j < inner {
                            let mut acc = *sp0.add(j) + *sp1.add(j);
                            for idx_p in (start + 2)..end {
                                let sp =
                                    dy_slice.add(*entries.get_unchecked(idx_p) as usize * inner);
                                acc += *sp.add(j);
                            }
                            *dp.add(j) = acc;
                            j += 1;
                        }
                    }
                }
            }
        }
        if use_nt {
            _mm_sfence();
        }
    }
}

fn index_select_bwd_f32<I: IdxElem>(
    idx: &[I],
    dy: &[f32],
    dx: &mut [f32],
    spec: &IndexSelectSpec,
    mode: GradientMode,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if mode == GradientMode::Overwrite
        && spec.outer > 1
        && spec.inner >= 8
        && spec.axis_dim <= 4096
        && spec.num_indices <= 4096
        && std::arch::is_x86_feature_detected!("avx2")
    {
        let s = spec.axis_dim;
        let k = spec.num_indices;
        let mut offsets = [0u32; 4097];
        for &tok in idx {
            offsets[tok.as_usize() + 1] += 1;
        }
        for i in 1..=s {
            offsets[i] += offsets[i - 1];
        }
        let mut cursor = [0u32; 4096];
        cursor[..s].copy_from_slice(&offsets[..s]);
        let mut entries = [0u32; 4096];
        for (pos, &tok) in idx.iter().enumerate() {
            let r = tok.as_usize();
            let slot = cursor[r] as usize;
            entries[slot] = pos as u32;
            cursor[r] += 1;
        }
        // SAFETY: AVX2 detected; caller validated shapes and `idx < s`.
        unsafe {
            index_select_bwd_f32_csr_avx2(&offsets[..=s], &entries[..k], dy, dx, spec);
        }
        return;
    }
    let src = dy.chunks_exact(spec.num_indices * spec.inner);
    let dst = dx.chunks_exact_mut(spec.axis_dim * spec.inner);
    for (upstream, grad) in src.zip(dst) {
        crate::embedding::embed_bwd_f32_rows(idx, upstream, grad, spec.inner, None, mode);
    }
}

/// Prepared CPU `Gather` forward plan (also implements `ScatterAdd` backward for `src`).
pub struct GatherPlan {
    spec: GatherSpec,
    in_strides: Box<[usize]>,
}

impl GatherPlan {
    pub fn new(spec: GatherSpec) -> Self {
        let in_strides = dense_strides(spec.input_shape.dims()).into_boxed_slice();
        Self { spec, in_strides }
    }
    pub fn spec(&self) -> &GatherSpec {
        &self.spec
    }

    pub fn run(
        &self,
        input: &TypedTensor,
        indices: &TypedTensor,
        output: &mut TypedTensor,
    ) -> Result<()> {
        self.run_mode(input, indices, output, GradientMode::Overwrite)
    }

    pub(crate) fn run_mode(
        &self,
        input: &TypedTensor,
        indices: &TypedTensor,
        output: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        input.shape().expect(self.spec.input_shape.dims())?;
        output.shape().expect(self.spec.index_shape.dims())?;
        if input.dtype() != output.dtype() || !input.dtype().is_float() {
            return Err(invalid(
                "gather input and output must share a floating-point dtype",
            ));
        }
        if self.spec.index_shape.is_empty() {
            let _ = IndexSlice::from_typed_validated(indices, &self.spec.index_shape, usize::MAX)?;
            return Ok(());
        }
        let idx = IndexSlice::from_typed_validated(
            indices,
            &self.spec.index_shape,
            self.spec.input_axis_dim,
        )?;
        let accumulate = mode == GradientMode::Accumulate;
        match (input, output, idx) {
            (TypedTensor::F32(x), TypedTensor::F32(y), IndexSlice::I64(id)) => {
                gather_f32(
                    &self.spec,
                    &self.in_strides,
                    x.data(),
                    id,
                    y.data_mut(),
                    accumulate,
                );
            }
            (TypedTensor::F32(x), TypedTensor::F32(y), IndexSlice::U32(id)) => {
                gather_f32(
                    &self.spec,
                    &self.in_strides,
                    x.data(),
                    id,
                    y.data_mut(),
                    accumulate,
                );
            }
            (TypedTensor::Bf16(x), TypedTensor::Bf16(y), IndexSlice::I64(id)) => {
                gather_half::<true, i64>(
                    &self.spec,
                    &self.in_strides,
                    x.bits(),
                    id,
                    y.bits_mut(),
                    accumulate,
                );
            }
            (TypedTensor::Bf16(x), TypedTensor::Bf16(y), IndexSlice::U32(id)) => {
                gather_half::<true, u32>(
                    &self.spec,
                    &self.in_strides,
                    x.bits(),
                    id,
                    y.bits_mut(),
                    accumulate,
                );
            }
            (TypedTensor::F16(x), TypedTensor::F16(y), IndexSlice::I64(id)) => {
                gather_half::<false, i64>(
                    &self.spec,
                    &self.in_strides,
                    x.bits(),
                    id,
                    y.bits_mut(),
                    accumulate,
                );
            }
            (TypedTensor::F16(x), TypedTensor::F16(y), IndexSlice::U32(id)) => {
                gather_half::<false, u32>(
                    &self.spec,
                    &self.in_strides,
                    x.bits(),
                    id,
                    y.bits_mut(),
                    accumulate,
                );
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

fn gather_f32<I: IdxElem>(
    spec: &GatherSpec,
    in_strides: &[usize],
    src: &[f32],
    idx: &[I],
    dst: &mut [f32],
    accumulate: bool,
) {
    if spec.matched_other_dims {
        let (outer, s, k, inner) = (
            spec.outer,
            spec.input_axis_dim,
            spec.index_axis_dim,
            spec.inner,
        );
        if inner == 1 {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if !accumulate && k >= 8 {
                // SAFETY: caller validated shapes & `idx < s`.
                unsafe { gather_f32_last_axis_x86(src, idx, dst, outer, s, k) };
                return;
            }
            for o in 0..outer {
                let s_base = o * s;
                let o_base = o * k;
                if accumulate {
                    let mut ki = 0usize;
                    while ki + 4 <= k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                        unsafe {
                            let t0 = idx.get_unchecked(p).as_usize();
                            let t1 = idx.get_unchecked(p + 1).as_usize();
                            let t2 = idx.get_unchecked(p + 2).as_usize();
                            let t3 = idx.get_unchecked(p + 3).as_usize();
                            let v0 = *src.get_unchecked(s_base + t0);
                            let v1 = *src.get_unchecked(s_base + t1);
                            let v2 = *src.get_unchecked(s_base + t2);
                            let v3 = *src.get_unchecked(s_base + t3);
                            *dst.get_unchecked_mut(p) += v0;
                            *dst.get_unchecked_mut(p + 1) += v1;
                            *dst.get_unchecked_mut(p + 2) += v2;
                            *dst.get_unchecked_mut(p + 3) += v3;
                        }
                        ki += 4;
                    }
                    while ki < k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            let tok = idx.get_unchecked(p).as_usize();
                            *dst.get_unchecked_mut(p) += *src.get_unchecked(s_base + tok);
                        }
                        ki += 1;
                    }
                } else {
                    let mut ki = 0usize;
                    while ki + 4 <= k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                        unsafe {
                            let t0 = idx.get_unchecked(p).as_usize();
                            let t1 = idx.get_unchecked(p + 1).as_usize();
                            let t2 = idx.get_unchecked(p + 2).as_usize();
                            let t3 = idx.get_unchecked(p + 3).as_usize();
                            let v0 = *src.get_unchecked(s_base + t0);
                            let v1 = *src.get_unchecked(s_base + t1);
                            let v2 = *src.get_unchecked(s_base + t2);
                            let v3 = *src.get_unchecked(s_base + t3);
                            *dst.get_unchecked_mut(p) = v0;
                            *dst.get_unchecked_mut(p + 1) = v1;
                            *dst.get_unchecked_mut(p + 2) = v2;
                            *dst.get_unchecked_mut(p + 3) = v3;
                        }
                        ki += 4;
                    }
                    while ki < k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            let tok = idx.get_unchecked(p).as_usize();
                            *dst.get_unchecked_mut(p) = *src.get_unchecked(s_base + tok);
                        }
                        ki += 1;
                    }
                }
            }
        } else {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if !accumulate && inner >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and caller validated shapes & `idx < s`.
                unsafe { gather_f32_inner_avx2(src, idx, dst, outer, s, k, inner) };
                return;
            }
            for o in 0..outer {
                let s_base = o * s * inner;
                let o_base = o * k * inner;
                for ki in 0..k {
                    let row = o_base + ki * inner;
                    if accumulate {
                        let mut j = 0usize;
                        while j + 4 <= inner {
                            let p = row + j;
                            // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                            unsafe {
                                let t0 = idx.get_unchecked(p).as_usize();
                                let t1 = idx.get_unchecked(p + 1).as_usize();
                                let t2 = idx.get_unchecked(p + 2).as_usize();
                                let t3 = idx.get_unchecked(p + 3).as_usize();
                                let v0 = *src.get_unchecked(s_base + t0 * inner + j);
                                let v1 = *src.get_unchecked(s_base + t1 * inner + j + 1);
                                let v2 = *src.get_unchecked(s_base + t2 * inner + j + 2);
                                let v3 = *src.get_unchecked(s_base + t3 * inner + j + 3);
                                *dst.get_unchecked_mut(p) += v0;
                                *dst.get_unchecked_mut(p + 1) += v1;
                                *dst.get_unchecked_mut(p + 2) += v2;
                                *dst.get_unchecked_mut(p + 3) += v3;
                            }
                            j += 4;
                        }
                        while j < inner {
                            let p = row + j;
                            // SAFETY: caller validated shapes and `idx[p] < s`.
                            unsafe {
                                let tok = idx.get_unchecked(p).as_usize();
                                *dst.get_unchecked_mut(p) +=
                                    *src.get_unchecked(s_base + tok * inner + j);
                            }
                            j += 1;
                        }
                    } else {
                        let mut j = 0usize;
                        while j + 4 <= inner {
                            let p = row + j;
                            // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                            unsafe {
                                let t0 = idx.get_unchecked(p).as_usize();
                                let t1 = idx.get_unchecked(p + 1).as_usize();
                                let t2 = idx.get_unchecked(p + 2).as_usize();
                                let t3 = idx.get_unchecked(p + 3).as_usize();
                                let v0 = *src.get_unchecked(s_base + t0 * inner + j);
                                let v1 = *src.get_unchecked(s_base + t1 * inner + j + 1);
                                let v2 = *src.get_unchecked(s_base + t2 * inner + j + 2);
                                let v3 = *src.get_unchecked(s_base + t3 * inner + j + 3);
                                *dst.get_unchecked_mut(p) = v0;
                                *dst.get_unchecked_mut(p + 1) = v1;
                                *dst.get_unchecked_mut(p + 2) = v2;
                                *dst.get_unchecked_mut(p + 3) = v3;
                            }
                            j += 4;
                        }
                        while j < inner {
                            let p = row + j;
                            // SAFETY: caller validated shapes and `idx[p] < s`.
                            unsafe {
                                let tok = idx.get_unchecked(p).as_usize();
                                *dst.get_unchecked_mut(p) =
                                    *src.get_unchecked(s_base + tok * inner + j);
                            }
                            j += 1;
                        }
                    }
                }
            }
        }
        return;
    }
    let idx_dims = spec.index_shape.dims();
    for (flat, out_val) in dst.iter_mut().enumerate() {
        let si = mapped_offset(flat, idx_dims, in_strides, spec.axis, idx[flat].as_usize());
        if accumulate {
            *out_val += src[si];
        } else {
            *out_val = src[si];
        }
    }
}

// Keep out of `#[target_feature(enable = "avx2")]` and copy as `u32` so LLVM emits
// plain GPR loads/stores instead of `vinsertps`+`vpermps` shuffle chains on Broadwell/Intel.
#[cfg(all(target_arch = "x86_64", not(miri)))]
unsafe fn gather_f32_last_axis_x86<I: IdxElem>(
    src: &[f32],
    idx: &[I],
    dst: &mut [f32],
    outer: usize,
    s: usize,
    k: usize,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let src_p = src.as_ptr().cast::<u32>();
    let dst_p = dst.as_mut_ptr().cast::<u32>();
    let do_prefetch = std::mem::size_of_val(src) > 512 * 1024;
    // SAFETY: caller validated shapes and `idx < s`; `u32` shares size/alignment with `f32`.
    unsafe {
        if do_prefetch {
            for o in 0..outer {
                let sp = src_p.add(o * s);
                let o_base = o * k;
                let dp = dst_p.add(o_base);
                let ahead = o + 1;
                let mut ki = 0usize;
                if ahead < outer {
                    let next_sp = src_p.add(ahead * s);
                    let pf_base = ahead * k;
                    while ki + 4 <= k {
                        let pf = pf_base + ki;
                        _mm_prefetch(
                            next_sp.add(idx.get_unchecked(pf).as_usize()).cast(),
                            _MM_HINT_T0,
                        );
                        _mm_prefetch(
                            next_sp.add(idx.get_unchecked(pf + 1).as_usize()).cast(),
                            _MM_HINT_T0,
                        );
                        _mm_prefetch(
                            next_sp.add(idx.get_unchecked(pf + 2).as_usize()).cast(),
                            _MM_HINT_T0,
                        );
                        _mm_prefetch(
                            next_sp.add(idx.get_unchecked(pf + 3).as_usize()).cast(),
                            _MM_HINT_T0,
                        );
                        let p = o_base + ki;
                        *dp.add(ki) = *sp.add(idx.get_unchecked(p).as_usize());
                        *dp.add(ki + 1) = *sp.add(idx.get_unchecked(p + 1).as_usize());
                        *dp.add(ki + 2) = *sp.add(idx.get_unchecked(p + 2).as_usize());
                        *dp.add(ki + 3) = *sp.add(idx.get_unchecked(p + 3).as_usize());
                        ki += 4;
                    }
                }
                while ki < k {
                    *dp.add(ki) = *sp.add(idx.get_unchecked(o_base + ki).as_usize());
                    ki += 1;
                }
            }
        } else {
            for o in 0..outer {
                let sp = src_p.add(o * s);
                let o_base = o * k;
                let dp = dst_p.add(o_base);
                let mut ki = 0usize;
                while ki + 4 <= k {
                    let p = o_base + ki;
                    let t0 = idx.get_unchecked(p).as_usize();
                    let t1 = idx.get_unchecked(p + 1).as_usize();
                    let t2 = idx.get_unchecked(p + 2).as_usize();
                    let t3 = idx.get_unchecked(p + 3).as_usize();
                    *dp.add(ki) = *sp.add(t0);
                    *dp.add(ki + 1) = *sp.add(t1);
                    *dp.add(ki + 2) = *sp.add(t2);
                    *dp.add(ki + 3) = *sp.add(t3);
                    ki += 4;
                }
                while ki < k {
                    *dp.add(ki) = *sp.add(idx.get_unchecked(o_base + ki).as_usize());
                    ki += 1;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn gather_f32_inner_avx2<I: IdxElem>(
    src: &[f32],
    idx: &[I],
    dst: &mut [f32],
    outer: usize,
    s: usize,
    k: usize,
    inner: usize,
) {
    use std::arch::x86_64::*;
    let src_p = src.as_ptr();
    let dst_p = dst.as_mut_ptr();
    let use_nt = crate::embedding::stream_output(std::mem::size_of_val(dst));
    // SAFETY: caller validated shapes, `idx < s`, and AVX2 availability.
    unsafe {
        for o in 0..outer {
            let s_ptr = src_p.add(o * s * inner);
            let o_base = o * k * inner;
            for ki in 0..k {
                let row = o_base + ki * inner;
                let dp = dst_p.add(row);
                let mut j = 0usize;
                if use_nt {
                    let mis = (dp as usize) & 31;
                    if mis != 0 && (mis & 3) == 0 {
                        let head = (32 - mis) / 4;
                        let limit = head.min(inner);
                        while j < limit {
                            let tok = idx.get_unchecked(row + j).as_usize();
                            *dp.add(j) = *s_ptr.add(tok * inner + j);
                            j += 1;
                        }
                    }
                    if ((dp.add(j) as usize) & 31) == 0 {
                        while j + 8 <= inner {
                            let p = row + j;
                            let sp = s_ptr.add(j);
                            let v0 = *sp.add(idx.get_unchecked(p).as_usize() * inner);
                            let v1 = *sp.add(idx.get_unchecked(p + 1).as_usize() * inner + 1);
                            let v2 = *sp.add(idx.get_unchecked(p + 2).as_usize() * inner + 2);
                            let v3 = *sp.add(idx.get_unchecked(p + 3).as_usize() * inner + 3);
                            let v4 = *sp.add(idx.get_unchecked(p + 4).as_usize() * inner + 4);
                            let v5 = *sp.add(idx.get_unchecked(p + 5).as_usize() * inner + 5);
                            let v6 = *sp.add(idx.get_unchecked(p + 6).as_usize() * inner + 6);
                            let v7 = *sp.add(idx.get_unchecked(p + 7).as_usize() * inner + 7);
                            let vec = _mm256_set_ps(v7, v6, v5, v4, v3, v2, v1, v0);
                            _mm256_stream_ps(dp.add(j), vec);
                            j += 8;
                        }
                    }
                }
                while j + 8 <= inner {
                    let p = row + j;
                    let sp = s_ptr.add(j);
                    let v0 = *sp.add(idx.get_unchecked(p).as_usize() * inner);
                    let v1 = *sp.add(idx.get_unchecked(p + 1).as_usize() * inner + 1);
                    let v2 = *sp.add(idx.get_unchecked(p + 2).as_usize() * inner + 2);
                    let v3 = *sp.add(idx.get_unchecked(p + 3).as_usize() * inner + 3);
                    let v4 = *sp.add(idx.get_unchecked(p + 4).as_usize() * inner + 4);
                    let v5 = *sp.add(idx.get_unchecked(p + 5).as_usize() * inner + 5);
                    let v6 = *sp.add(idx.get_unchecked(p + 6).as_usize() * inner + 6);
                    let v7 = *sp.add(idx.get_unchecked(p + 7).as_usize() * inner + 7);
                    let vec = _mm256_set_ps(v7, v6, v5, v4, v3, v2, v1, v0);
                    _mm256_storeu_ps(dp.add(j), vec);
                    j += 8;
                }
                while j < inner {
                    let tok = idx.get_unchecked(row + j).as_usize();
                    *dp.add(j) = *s_ptr.add(tok * inner + j);
                    j += 1;
                }
            }
        }
        if use_nt {
            _mm_sfence();
        }
    }
}

fn gather_half<const IS_BF16: bool, I: IdxElem>(
    spec: &GatherSpec,
    in_strides: &[usize],
    src: &[u16],
    idx: &[I],
    dst: &mut [u16],
    accumulate: bool,
) {
    let to_f32 = if IS_BF16 { bf16_to_f32 } else { f16_to_f32 };
    let from_f32 = if IS_BF16 { f32_to_bf16 } else { f32_to_f16 };
    if spec.matched_other_dims {
        let (outer, s, k, inner) = (
            spec.outer,
            spec.input_axis_dim,
            spec.index_axis_dim,
            spec.inner,
        );
        if inner == 1 {
            for o in 0..outer {
                let s_base = o * s;
                let o_base = o * k;
                if accumulate {
                    for ki in 0..k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            let v = *src.get_unchecked(s_base + idx.get_unchecked(p).as_usize());
                            let d = dst.get_unchecked_mut(p);
                            *d = from_f32(to_f32(*d) + to_f32(v));
                        }
                    }
                } else {
                    let mut ki = 0usize;
                    while ki + 4 <= k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                        unsafe {
                            let t0 = idx.get_unchecked(p).as_usize();
                            let t1 = idx.get_unchecked(p + 1).as_usize();
                            let t2 = idx.get_unchecked(p + 2).as_usize();
                            let t3 = idx.get_unchecked(p + 3).as_usize();
                            let v0 = *src.get_unchecked(s_base + t0);
                            let v1 = *src.get_unchecked(s_base + t1);
                            let v2 = *src.get_unchecked(s_base + t2);
                            let v3 = *src.get_unchecked(s_base + t3);
                            *dst.get_unchecked_mut(p) = v0;
                            *dst.get_unchecked_mut(p + 1) = v1;
                            *dst.get_unchecked_mut(p + 2) = v2;
                            *dst.get_unchecked_mut(p + 3) = v3;
                        }
                        ki += 4;
                    }
                    while ki < k {
                        let p = o_base + ki;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            *dst.get_unchecked_mut(p) =
                                *src.get_unchecked(s_base + idx.get_unchecked(p).as_usize());
                        }
                        ki += 1;
                    }
                }
            }
            return;
        }
        for o in 0..outer {
            let s_base = o * s * inner;
            let o_base = o * k * inner;
            if accumulate {
                for ki in 0..k {
                    let row = o_base + ki * inner;
                    for j in 0..inner {
                        let p = row + j;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            let v = *src.get_unchecked(
                                s_base + idx.get_unchecked(p).as_usize() * inner + j,
                            );
                            let d = dst.get_unchecked_mut(p);
                            *d = from_f32(to_f32(*d) + to_f32(v));
                        }
                    }
                }
            } else {
                for ki in 0..k {
                    let row = o_base + ki * inner;
                    for j in 0..inner {
                        let p = row + j;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            *dst.get_unchecked_mut(p) = *src.get_unchecked(
                                s_base + idx.get_unchecked(p).as_usize() * inner + j,
                            );
                        }
                    }
                }
            }
        }
        return;
    }
    let idx_dims = spec.index_shape.dims();
    for (flat, out_bits) in dst.iter_mut().enumerate() {
        let si = mapped_offset(flat, idx_dims, in_strides, spec.axis, idx[flat].as_usize());
        *out_bits = if accumulate {
            from_f32(to_f32(*out_bits) + to_f32(src[si]))
        } else {
            src[si]
        };
    }
}

/// Prepared CPU deterministic `ScatterAdd` plan (also implements `Gather` backward).
pub struct ScatterAddPlan {
    spec: ScatterAddSpec,
    out_strides: Box<[usize]>,
    acc_f32: RefCell<Vec<f32>>,
}

impl ScatterAddPlan {
    pub fn new(spec: ScatterAddSpec) -> Self {
        Self::new_typed(spec, DType::F32)
    }

    pub(crate) fn new_typed(spec: ScatterAddSpec, dtype: DType) -> Self {
        let out_strides = dense_strides(spec.output_shape.dims()).into_boxed_slice();
        let acc_f32 = if dtype == DType::F32 {
            Vec::new()
        } else if spec.matched_other_dims && spec.inner == 1 {
            vec![0.0f32; spec.output_axis_dim]
        } else {
            vec![0.0f32; spec.output_shape.len()]
        };
        Self {
            spec,
            out_strides,
            acc_f32: RefCell::new(acc_f32),
        }
    }

    pub fn spec(&self) -> &ScatterAddSpec {
        &self.spec
    }

    pub(crate) fn host_scratch_bytes(&self) -> usize {
        self.acc_f32.borrow().capacity() * size_of::<f32>()
    }

    /// Executes `output = base + scatter_add(axis, indices, src)` when `base` is `Some`,
    /// or `output = scatter_add(axis, indices, src)` (Overwrite) / `output += scatter_add(...)`
    /// (Accumulate) when `base` is `None`.
    pub fn run(
        &self,
        base: Option<&TypedTensor>,
        indices: &TypedTensor,
        src: &TypedTensor,
        output: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        src.shape().expect(self.spec.index_shape.dims())?;
        output.shape().expect(self.spec.output_shape.dims())?;
        if src.dtype() != output.dtype() || !output.dtype().is_float() {
            return Err(invalid(
                "scatter_add src and output must share a floating-point dtype",
            ));
        }
        if let Some(b) = base {
            b.shape().expect(self.spec.output_shape.dims())?;
            if b.dtype() != output.dtype() {
                return Err(invalid("scatter_add base and output dtypes differ"));
            }
        }
        let idx = IndexSlice::from_typed_validated(
            indices,
            &self.spec.index_shape,
            self.spec.output_axis_dim,
        )?;
        match (base, src, output, idx) {
            (b_opt, TypedTensor::F32(s), TypedTensor::F32(out), IndexSlice::I64(id)) => {
                let base_data = match b_opt {
                    Some(TypedTensor::F32(b)) => Some(b.data()),
                    None => None,
                    _ => unreachable!(),
                };
                scatter_add_f32(
                    &self.spec,
                    &self.out_strides,
                    base_data,
                    id,
                    s.data(),
                    out.data_mut(),
                    mode,
                );
            }
            (b_opt, TypedTensor::F32(s), TypedTensor::F32(out), IndexSlice::U32(id)) => {
                let base_data = match b_opt {
                    Some(TypedTensor::F32(b)) => Some(b.data()),
                    None => None,
                    _ => unreachable!(),
                };
                scatter_add_f32(
                    &self.spec,
                    &self.out_strides,
                    base_data,
                    id,
                    s.data(),
                    out.data_mut(),
                    mode,
                );
            }
            (b_opt, TypedTensor::Bf16(s), TypedTensor::Bf16(out), IndexSlice::I64(id)) => {
                let base_bits = match b_opt {
                    Some(TypedTensor::Bf16(b)) => Some(b.bits()),
                    None => None,
                    _ => unreachable!(),
                };
                self.run_half::<true, i64>(base_bits, id, s.bits(), out.bits_mut(), mode);
            }
            (b_opt, TypedTensor::Bf16(s), TypedTensor::Bf16(out), IndexSlice::U32(id)) => {
                let base_bits = match b_opt {
                    Some(TypedTensor::Bf16(b)) => Some(b.bits()),
                    None => None,
                    _ => unreachable!(),
                };
                self.run_half::<true, u32>(base_bits, id, s.bits(), out.bits_mut(), mode);
            }
            (b_opt, TypedTensor::F16(s), TypedTensor::F16(out), IndexSlice::I64(id)) => {
                let base_bits = match b_opt {
                    Some(TypedTensor::F16(b)) => Some(b.bits()),
                    None => None,
                    _ => unreachable!(),
                };
                self.run_half::<false, i64>(base_bits, id, s.bits(), out.bits_mut(), mode);
            }
            (b_opt, TypedTensor::F16(s), TypedTensor::F16(out), IndexSlice::U32(id)) => {
                let base_bits = match b_opt {
                    Some(TypedTensor::F16(b)) => Some(b.bits()),
                    None => None,
                    _ => unreachable!(),
                };
                self.run_half::<false, u32>(base_bits, id, s.bits(), out.bits_mut(), mode);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn run_half<const IS_BF16: bool, I: IdxElem>(
        &self,
        base_bits: Option<&[u16]>,
        idx: &[I],
        src_bits: &[u16],
        out_bits: &mut [u16],
        mode: GradientMode,
    ) {
        let to_f32 = if IS_BF16 { bf16_to_f32 } else { f16_to_f32 };
        let simd = if IS_BF16 { has_avx2() } else { has_avx2_f16c() };
        let mut acc = self.acc_f32.borrow_mut();

        if self.spec.matched_other_dims && self.spec.inner == 1 {
            let (outer, s, k) = (
                self.spec.outer,
                self.spec.output_axis_dim,
                self.spec.index_axis_dim,
            );
            if acc.len() != s {
                acc.resize(s, 0.0);
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if IS_BF16 && s >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected and caller validated shapes & bounds.
                unsafe {
                    scatter_add_bf16_fiber_avx2(
                        base_bits,
                        idx,
                        src_bits,
                        out_bits,
                        &mut acc,
                        outer,
                        s,
                        k,
                        mode == GradientMode::Accumulate,
                    );
                }
                return;
            }
            for o in 0..outer {
                let d_base = o * s;
                let s_base = o * k;
                if let Some(b) = base_bits {
                    half_row_to_f32_with::<IS_BF16>(&mut acc, &b[d_base..d_base + s], simd);
                } else if mode == GradientMode::Accumulate {
                    half_row_to_f32_with::<IS_BF16>(&mut acc, &out_bits[d_base..d_base + s], simd);
                } else {
                    acc.fill(0.0);
                }
                for ki in 0..k {
                    let p = s_base + ki;
                    // SAFETY: caller validated shapes and `idx[p] < s`.
                    unsafe {
                        let dst_i = idx.get_unchecked(p).as_usize();
                        *acc.get_unchecked_mut(dst_i) += to_f32(*src_bits.get_unchecked(p));
                    }
                }
                f32_row_to_half_with::<IS_BF16>(&mut out_bits[d_base..d_base + s], &acc, simd);
            }
            return;
        }

        if acc.len() != out_bits.len() {
            acc.resize(out_bits.len(), 0.0);
        }
        if let Some(b) = base_bits {
            half_row_to_f32_with::<IS_BF16>(&mut acc, b, simd);
        } else if mode == GradientMode::Accumulate {
            half_row_to_f32_with::<IS_BF16>(&mut acc, out_bits, simd);
        } else {
            acc.fill(0.0);
        }
        if !self.spec.index_shape.is_empty() {
            if self.spec.matched_other_dims {
                let (outer, s, k, inner) = (
                    self.spec.outer,
                    self.spec.output_axis_dim,
                    self.spec.index_axis_dim,
                    self.spec.inner,
                );
                for o in 0..outer {
                    let d_base = o * s * inner;
                    let s_base = o * k * inner;
                    for ki in 0..k {
                        let row = s_base + ki * inner;
                        for j in 0..inner {
                            let p = row + j;
                            // SAFETY: caller validated shapes and `idx[p] < s`.
                            unsafe {
                                let dst_i = d_base + idx.get_unchecked(p).as_usize() * inner + j;
                                *acc.get_unchecked_mut(dst_i) += to_f32(*src_bits.get_unchecked(p));
                            }
                        }
                    }
                }
            } else {
                let idx_dims = self.spec.index_shape.dims();
                for (flat, &sb) in src_bits.iter().enumerate() {
                    let di = mapped_offset(
                        flat,
                        idx_dims,
                        &self.out_strides,
                        self.spec.axis,
                        idx[flat].as_usize(),
                    );
                    acc[di] += to_f32(sb);
                }
            }
        }
        f32_row_to_half_with::<IS_BF16>(out_bits, &acc, simd);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_add_bf16_fiber_avx2<I: IdxElem>(
    base_bits: Option<&[u16]>,
    idx: &[I],
    src_bits: &[u16],
    out_bits: &mut [u16],
    acc: &mut [f32],
    outer: usize,
    s: usize,
    k: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    let acc_p = acc.as_mut_ptr();
    let out_p = out_bits.as_mut_ptr();
    let base_p = base_bits.map_or(std::ptr::null(), <[u16]>::as_ptr);
    let one = _mm256_set1_epi32(1);
    let bias_base = _mm256_set1_epi32(0x7fff);
    let qnan_bit = _mm256_set1_epi32(0x0040);
    let zero = _mm256_setzero_ps();

    // SAFETY: caller validated shapes, `idx[p] < s`, and AVX2 availability.
    unsafe {
        // Sparse-touch fast path: when k <= s/4 and s <= 512, copy/zero the fiber in raw 256-bit
        // chunks and only convert/accumulate the `<= k` actually touched slots in FP32.
        if k * 4 <= s && s <= 512 {
            for o in 0..outer {
                let d_base = o * s;
                let s_base = o * k;
                let op = out_p.add(d_base);
                if !base_p.is_null() {
                    let bp = base_p.add(d_base);
                    let mut i = 0usize;
                    while i + 16 <= s {
                        _mm256_storeu_si256(op.add(i).cast(), _mm256_loadu_si256(bp.add(i).cast()));
                        i += 16;
                    }
                    if i < s {
                        std::ptr::copy_nonoverlapping(bp.add(i), op.add(i), s - i);
                    }
                } else if !accumulate {
                    let z256 = _mm256_setzero_si256();
                    let mut i = 0usize;
                    while i + 16 <= s {
                        _mm256_storeu_si256(op.add(i).cast(), z256);
                        i += 16;
                    }
                    if i < s {
                        std::ptr::write_bytes(op.add(i), 0, s - i);
                    }
                }
                // Repeated destinations may be initialized and stored repeatedly.
                // Only the middle pass adds, in the original index order.
                let keys = idx.get_unchecked(s_base..s_base + k);
                for &key in keys {
                    let j = key.as_usize();
                    *acc_p.add(j) = if base_bits.is_some() || accumulate {
                        bf16_to_f32(*op.add(j))
                    } else {
                        0.0
                    };
                }
                for (ki, &key) in keys.iter().enumerate() {
                    *acc_p.add(key.as_usize()) += bf16_to_f32(*src_bits.get_unchecked(s_base + ki));
                }
                for &key in keys {
                    let j = key.as_usize();
                    *op.add(j) = f32_to_bf16(*acc_p.add(j));
                }
            }
            return;
        }

        for o in 0..outer {
            let d_base = o * s;
            let s_base = o * k;
            let mut i = 0usize;
            if !base_p.is_null() {
                let bp = base_p.add(d_base);
                while i + 8 <= s {
                    let v = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(i).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(acc_p.add(i), v);
                    i += 8;
                }
                while i < s {
                    *acc_p.add(i) = bf16_to_f32(*bp.add(i));
                    i += 1;
                }
            } else if accumulate {
                let op = out_p.add(d_base);
                while i + 8 <= s {
                    let v = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(op.add(i).cast())),
                        16,
                    ));
                    _mm256_storeu_ps(acc_p.add(i), v);
                    i += 8;
                }
                while i < s {
                    *acc_p.add(i) = bf16_to_f32(*op.add(i));
                    i += 1;
                }
            } else {
                while i + 8 <= s {
                    _mm256_storeu_ps(acc_p.add(i), zero);
                    i += 8;
                }
                while i < s {
                    *acc_p.add(i) = 0.0;
                    i += 1;
                }
            }

            let mut ki = 0usize;
            while ki + 4 <= k {
                let p = s_base + ki;
                let d0 = idx.get_unchecked(p).as_usize();
                let d1 = idx.get_unchecked(p + 1).as_usize();
                let d2 = idx.get_unchecked(p + 2).as_usize();
                let d3 = idx.get_unchecked(p + 3).as_usize();
                let v0 = bf16_to_f32(*src_bits.get_unchecked(p));
                let v1 = bf16_to_f32(*src_bits.get_unchecked(p + 1));
                let v2 = bf16_to_f32(*src_bits.get_unchecked(p + 2));
                let v3 = bf16_to_f32(*src_bits.get_unchecked(p + 3));
                *acc_p.add(d0) += v0;
                *acc_p.add(d1) += v1;
                *acc_p.add(d2) += v2;
                *acc_p.add(d3) += v3;
                ki += 4;
            }
            while ki < k {
                let p = s_base + ki;
                let dst_i = idx.get_unchecked(p).as_usize();
                *acc_p.add(dst_i) += bf16_to_f32(*src_bits.get_unchecked(p));
                ki += 1;
            }

            let op = out_p.add(d_base);
            let mut j = 0usize;
            while j + 16 <= s {
                let v0 = _mm256_loadu_ps(acc_p.add(j));
                let u0 = _mm256_castps_si256(v0);
                let sh0 = _mm256_srli_epi32(u0, 16);
                let lsb0 = _mm256_and_si256(sh0, one);
                let rnd0 =
                    _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(bias_base, lsb0)), 16);
                let nan0 = _mm256_castps_si256(_mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
                let r0 = _mm256_blendv_epi8(rnd0, _mm256_or_si256(sh0, qnan_bit), nan0);

                let v1 = _mm256_loadu_ps(acc_p.add(j + 8));
                let u1 = _mm256_castps_si256(v1);
                let sh1 = _mm256_srli_epi32(u1, 16);
                let lsb1 = _mm256_and_si256(sh1, one);
                let rnd1 =
                    _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(bias_base, lsb1)), 16);
                let nan1 = _mm256_castps_si256(_mm256_cmp_ps(v1, v1, _CMP_UNORD_Q));
                let r1 = _mm256_blendv_epi8(rnd1, _mm256_or_si256(sh1, qnan_bit), nan1);

                let packed = _mm256_packus_epi32(r0, r1);
                let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                _mm256_storeu_si256(op.add(j).cast(), ordered);
                j += 16;
            }
            while j + 8 <= s {
                let v = _mm256_loadu_ps(acc_p.add(j));
                let u = _mm256_castps_si256(v);
                let shifted = _mm256_srli_epi32(u, 16);
                let lsb = _mm256_and_si256(shifted, one);
                let rounded =
                    _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(bias_base, lsb)), 16);
                let nan_mask = _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
                let res32 =
                    _mm256_blendv_epi8(rounded, _mm256_or_si256(shifted, qnan_bit), nan_mask);
                let packed = _mm256_packus_epi32(res32, res32);
                let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                _mm_storeu_si128(op.add(j).cast(), _mm256_castsi256_si128(ordered));
                j += 8;
            }
            while j < s {
                *op.add(j) = f32_to_bf16(*acc_p.add(j));
                j += 1;
            }
        }
    }
}

fn scatter_add_f32<I: IdxElem>(
    spec: &ScatterAddSpec,
    out_strides: &[usize],
    base: Option<&[f32]>,
    idx: &[I],
    src: &[f32],
    dst: &mut [f32],
    mode: GradientMode,
) {
    if spec.index_shape.is_empty() {
        if let Some(b) = base {
            dst.copy_from_slice(b);
        } else if mode == GradientMode::Overwrite {
            dst.fill(0.0);
        }
        return;
    }
    if spec.matched_other_dims {
        let (outer, s, k, inner) = (
            spec.outer,
            spec.output_axis_dim,
            spec.index_axis_dim,
            spec.inner,
        );
        let slice_len = s * inner;
        if inner == 1 {
            for o in 0..outer {
                let d_base = o * s;
                let s_base = o * k;
                if let Some(b) = base {
                    dst[d_base..d_base + s].copy_from_slice(&b[d_base..d_base + s]);
                } else if mode == GradientMode::Overwrite {
                    dst[d_base..d_base + s].fill(0.0);
                }
                let mut ki = 0usize;
                while ki + 4 <= k {
                    let p = s_base + ki;
                    // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                    unsafe {
                        let t0 = idx.get_unchecked(p).as_usize();
                        let t1 = idx.get_unchecked(p + 1).as_usize();
                        let t2 = idx.get_unchecked(p + 2).as_usize();
                        let t3 = idx.get_unchecked(p + 3).as_usize();
                        let v0 = *src.get_unchecked(p);
                        let v1 = *src.get_unchecked(p + 1);
                        let v2 = *src.get_unchecked(p + 2);
                        let v3 = *src.get_unchecked(p + 3);
                        *dst.get_unchecked_mut(d_base + t0) += v0;
                        *dst.get_unchecked_mut(d_base + t1) += v1;
                        *dst.get_unchecked_mut(d_base + t2) += v2;
                        *dst.get_unchecked_mut(d_base + t3) += v3;
                    }
                    ki += 4;
                }
                while ki < k {
                    let p = s_base + ki;
                    // SAFETY: caller validated shapes and `idx[p] < s`.
                    unsafe {
                        let tok = idx.get_unchecked(p).as_usize();
                        *dst.get_unchecked_mut(d_base + tok) += *src.get_unchecked(p);
                    }
                    ki += 1;
                }
            }
        } else {
            // Fuse per-outer base copy / zero-fill right before scattering so `dst[o]` stays
            // L1-resident across both phases.
            for o in 0..outer {
                let d_base = o * slice_len;
                let s_base = o * k * inner;
                if let Some(b) = base {
                    dst[d_base..d_base + slice_len].copy_from_slice(&b[d_base..d_base + slice_len]);
                } else if mode == GradientMode::Overwrite {
                    dst[d_base..d_base + slice_len].fill(0.0);
                }
                for ki in 0..k {
                    let row = s_base + ki * inner;
                    let mut j = 0usize;
                    while j + 4 <= inner {
                        let p = row + j;
                        // SAFETY: caller validated shapes and `idx[p..p+4] < s`.
                        unsafe {
                            let t0 = idx.get_unchecked(p).as_usize();
                            let t1 = idx.get_unchecked(p + 1).as_usize();
                            let t2 = idx.get_unchecked(p + 2).as_usize();
                            let t3 = idx.get_unchecked(p + 3).as_usize();
                            let v0 = *src.get_unchecked(p);
                            let v1 = *src.get_unchecked(p + 1);
                            let v2 = *src.get_unchecked(p + 2);
                            let v3 = *src.get_unchecked(p + 3);
                            *dst.get_unchecked_mut(d_base + t0 * inner + j) += v0;
                            *dst.get_unchecked_mut(d_base + t1 * inner + j + 1) += v1;
                            *dst.get_unchecked_mut(d_base + t2 * inner + j + 2) += v2;
                            *dst.get_unchecked_mut(d_base + t3 * inner + j + 3) += v3;
                        }
                        j += 4;
                    }
                    while j < inner {
                        let p = row + j;
                        // SAFETY: caller validated shapes and `idx[p] < s`.
                        unsafe {
                            let tok = idx.get_unchecked(p).as_usize();
                            *dst.get_unchecked_mut(d_base + tok * inner + j) +=
                                *src.get_unchecked(p);
                        }
                        j += 1;
                    }
                }
            }
        }
        return;
    }
    if let Some(b) = base {
        dst.copy_from_slice(b);
    } else if mode == GradientMode::Overwrite {
        dst.fill(0.0);
    }
    let idx_dims = spec.index_shape.dims();
    for (flat, &sv) in src.iter().enumerate() {
        let di = mapped_offset(flat, idx_dims, out_strides, spec.axis, idx[flat].as_usize());
        dst[di] += sv;
    }
}

/// Prepared CPU local VJP for [`GatherPlan`] (deterministic `ScatterAdd`).
pub struct GatherBackward {
    scatter: ScatterAddPlan,
}

impl GatherBackward {
    pub fn new(spec: GatherSpec) -> Self {
        Self::new_typed(spec, DType::F32)
    }

    pub(crate) fn new_typed(spec: GatherSpec, dtype: DType) -> Self {
        Self {
            scatter: ScatterAddPlan::new_typed(ScatterAddSpec::from_gather(&spec), dtype),
        }
    }

    pub(crate) fn host_scratch_bytes(&self) -> usize {
        self.scatter.host_scratch_bytes()
    }

    pub fn run(
        &self,
        indices: &TypedTensor,
        upstream: &TypedTensor,
        grad_input: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.scatter.run(None, indices, upstream, grad_input, mode)
    }
}

/// Prepared CPU local VJP for [`ScatterAddPlan`] (`src` operand via `Gather`).
pub struct ScatterAddBackward {
    gather: GatherPlan,
}

impl ScatterAddBackward {
    pub fn new(spec: ScatterAddSpec) -> Self {
        Self {
            gather: GatherPlan::new(spec.to_gather()),
        }
    }

    pub fn run(
        &self,
        indices: &TypedTensor,
        upstream: &TypedTensor,
        grad_src: &mut TypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.gather.run_mode(upstream, indices, grad_src, mode)
    }
}

fn clear_typed(tensor: &mut TypedTensor) {
    match tensor {
        TypedTensor::F32(t) => t.data_mut().fill(0.0),
        TypedTensor::Bf16(t) => t.bits_mut().fill(0),
        TypedTensor::F16(t) => t.bits_mut().fill(0),
        _ => {}
    }
}
