//! Prepared CUDA typed `Embedding`, `IndexSelect`, `Gather`, and deterministic zero-atomic
//! `ScatterAdd` operators and local VJPs.
//!
//! All operators support `F32`, `Bf16`, and `F16` value storage with `I64` or `U32` indices,
//! zero implicit casts, zero `atomicAdd` instructions, preallocated CUB scratch, and O(1)
//! host-tracked index bounds validation (zero GPU syncs; 100% CUDA Graph capture-safe).

use super::{Cuda, DeviceTypedTensor, check, nonnull};
use crate::{
    DType, EmbeddingSpec, GatherSpec, GradientMode, IndexSelectSpec, Result, ScatterAddSpec, Shape,
    error::invalid,
};
use std::{ffi::c_void, ptr::NonNull};

const FA_IDX_VAL_F32: i32 = 0;
const FA_IDX_VAL_BF16: i32 = 1;
const FA_IDX_VAL_F16: i32 = 2;

const FA_IDX_I64: i32 = 0;
const FA_IDX_U32: i32 = 1;

const FA_MAX_INDEX_RANK: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct FaRankMeta {
    idx_dims: [u32; FA_MAX_INDEX_RANK],
    target_strides: [u64; FA_MAX_INDEX_RANK],
    rank: i32,
    axis: i32,
}

const _: () = assert!(size_of::<FaRankMeta>() == 200);

unsafe extern "C" {
    fn fa_cuda_index_scratch_create_embed_bwd(
        ctx: *mut c_void,
        outer: u64,
        num_indices: u64,
        axis_dim: u64,
        inner: u64,
        val_dtype: i32,
        workspace_bytes_out: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_index_scratch_create_scatter(
        ctx: *mut c_void,
        num_elements: u64,
        out_len: u64,
        workspace_bytes_out: *mut usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn fa_cuda_index_scratch_destroy(scratch: *mut c_void);
    fn fa_cuda_scatter_fiber_prepare(ctx: *mut c_void) -> i32;

    fn fa_cuda_embedding_fwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        vocab_size: u64,
        embed_dim: u64,
        num_indices: u64,
        table: *const c_void,
        indices: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn fa_cuda_embedding_bwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        vocab_size: u64,
        embed_dim: u64,
        num_indices: u64,
        padding_idx: i64,
        has_padding_idx: i32,
        scratch: *mut c_void,
        indices: *const c_void,
        upstream: *const c_void,
        grad_table: *mut c_void,
        accumulate: i32,
    ) -> i32;

    fn fa_cuda_index_select_fwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        outer: u64,
        axis_dim: u64,
        num_indices: u64,
        inner: u64,
        input: *const c_void,
        indices: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn fa_cuda_index_select_bwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        outer: u64,
        axis_dim: u64,
        num_indices: u64,
        inner: u64,
        scratch: *mut c_void,
        indices: *const c_void,
        upstream: *const c_void,
        grad_input: *mut c_void,
        accumulate: i32,
    ) -> i32;

    fn fa_cuda_gather_fwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        matched_other_dims: i32,
        outer: u64,
        in_axis_dim: u64,
        idx_axis_dim: u64,
        inner: u64,
        total: u64,
        meta_opt: *const FaRankMeta,
        input: *const c_void,
        indices: *const c_void,
        out: *mut c_void,
        accumulate: i32,
    ) -> i32;

    fn fa_cuda_scatter_add_fwd_typed(
        ctx: *mut c_void,
        val_dtype: i32,
        idx_dtype: i32,
        matched_other_dims: i32,
        use_fiber_regime: i32,
        outer: u64,
        out_axis_dim: u64,
        idx_axis_dim: u64,
        inner: u64,
        src_len: u64,
        out_len: u64,
        meta_opt: *const FaRankMeta,
        scratch_opt: *mut c_void,
        base_opt: *const c_void,
        indices: *const c_void,
        src: *const c_void,
        out: *mut c_void,
        accumulate: i32,
    ) -> i32;
}

fn val_dtype_code(dt: DType) -> Result<i32> {
    match dt {
        DType::F32 => Ok(FA_IDX_VAL_F32),
        DType::Bf16 => Ok(FA_IDX_VAL_BF16),
        DType::F16 => Ok(FA_IDX_VAL_F16),
        other => Err(invalid(format!(
            "CUDA indexing value dtype must be F32, Bf16, or F16 (got {other:?})"
        ))),
    }
}

fn idx_dtype_code(dt: DType) -> Result<i32> {
    match dt {
        DType::I64 => Ok(FA_IDX_I64),
        DType::U32 => Ok(FA_IDX_U32),
        other => Err(invalid(format!(
            "CUDA index tensor must be I64 or U32 (got {other:?})"
        ))),
    }
}

fn validate_cuda_index(
    cuda: &Cuda,
    indices: &DeviceTypedTensor,
    expected_shape: &Shape,
    expected_dtype: DType,
    limit: usize,
    check_range: bool,
) -> Result<()> {
    cuda.owns_typed(indices)?;
    indices.shape().expect(expected_shape.dims())?;
    if indices.dtype() != expected_dtype {
        return Err(invalid(format!(
            "CUDA index dtype mismatch: expected {:?}, got {:?}",
            expected_dtype,
            indices.dtype()
        )));
    }
    if !check_range || expected_shape.is_empty() {
        return Ok(());
    }
    match indices {
        DeviceTypedTensor::I64(t) => t.validate_range(limit, None),
        DeviceTypedTensor::U32(t) => t.validate_range(limit),
        _ => unreachable!(),
    }
}

fn build_rank_meta(target_dims: &[usize], idx_dims: &[usize], axis: usize) -> Result<FaRankMeta> {
    let rank = idx_dims.len();
    if rank == 0 || rank > FA_MAX_INDEX_RANK {
        return Err(invalid(format!(
            "CUDA general gather/scatter_add supports rank 1..={FA_MAX_INDEX_RANK}, got {rank}"
        )));
    }
    let mut meta = FaRankMeta {
        idx_dims: [0; FA_MAX_INDEX_RANK],
        target_strides: [0; FA_MAX_INDEX_RANK],
        rank: rank as i32,
        axis: axis as i32,
    };
    let mut stride = 1u64;
    for j in (0..rank).rev() {
        if idx_dims[j] > u32::MAX as usize {
            return Err(invalid(
                "CUDA general gather/scatter_add dimension exceeds u32",
            ));
        }
        meta.idx_dims[j] = idx_dims[j] as u32;
        meta.target_strides[j] = stride;
        stride = stride
            .checked_mul(target_dims[j] as u64)
            .ok_or_else(|| invalid("CUDA target stride overflow"))?;
    }
    Ok(meta)
}

struct IndexScratch {
    _cuda: Cuda,
    ptr: NonNull<c_void>,
    workspace_bytes: usize,
}

impl IndexScratch {
    fn new_embed_bwd(
        cuda: &Cuda,
        outer: usize,
        num_indices: usize,
        axis_dim: usize,
        inner: usize,
        val_code: i32,
    ) -> Result<Self> {
        if num_indices > i32::MAX as usize || axis_dim >= u32::MAX as usize {
            return Err(invalid(
                "CUDA indexing backward dimensions exceed 32-bit key limits",
            ));
        }
        let mut raw = std::ptr::null_mut();
        let mut bytes = 0usize;
        // SAFETY: live session and validated dimensions; native allocates owned scratch handle.
        check(unsafe {
            fa_cuda_index_scratch_create_embed_bwd(
                cuda.session.ptr(),
                outer as u64,
                num_indices as u64,
                axis_dim as u64,
                inner as u64,
                val_code,
                &mut bytes,
                &mut raw,
            )
        })?;
        Ok(Self {
            _cuda: cuda.clone(),
            ptr: nonnull(raw)?,
            workspace_bytes: bytes,
        })
    }

    fn new_scatter(cuda: &Cuda, num_elements: usize, out_len: usize) -> Result<Self> {
        if num_elements > i32::MAX as usize || out_len >= u32::MAX as usize {
            return Err(invalid(
                "CUDA scatter_add dimensions exceed 32-bit key limits",
            ));
        }
        let mut raw = std::ptr::null_mut();
        let mut bytes = 0usize;
        // SAFETY: live session and validated dimensions; native allocates owned scratch handle.
        check(unsafe {
            fa_cuda_index_scratch_create_scatter(
                cuda.session.ptr(),
                num_elements as u64,
                out_len as u64,
                &mut bytes,
                &mut raw,
            )
        })?;
        Ok(Self {
            _cuda: cuda.clone(),
            ptr: nonnull(raw)?,
            workspace_bytes: bytes,
        })
    }

    fn ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
    fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
}

impl Drop for IndexScratch {
    fn drop(&mut self) {
        // SAFETY: sole owner; retains live CUDA session.
        unsafe { fa_cuda_index_scratch_destroy(self.ptr()) }
    }
}

/// Prepared CUDA typed `Embedding` forward plan (`F32`/`Bf16`/`F16` + `I64`/`U32`, 0 B workspace).
pub struct TypedEmbeddingPlan {
    cuda: Cuda,
    spec: EmbeddingSpec,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
}

impl TypedEmbeddingPlan {
    pub fn new(
        cuda: &Cuda,
        spec: EmbeddingSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
        })
    }

    pub fn spec(&self) -> &EmbeddingSpec {
        &self.spec
    }
    pub fn value_dtype(&self) -> DType {
        self.val_dtype
    }
    pub fn index_dtype(&self) -> DType {
        self.idx_dtype
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }

    pub fn run(
        &self,
        table: &DeviceTypedTensor,
        indices: &DeviceTypedTensor,
        output: &mut DeviceTypedTensor,
    ) -> Result<()> {
        self.cuda.owns_typed(table)?;
        self.cuda.owns_typed(output)?;
        table
            .shape()
            .expect(&[self.spec.vocab_size(), self.spec.embed_dim()])?;
        output.shape().expect(self.spec.output_shape().dims())?;
        if table.dtype() != self.val_dtype || output.dtype() != self.val_dtype {
            return Err(invalid("CUDA embedding table/output dtype mismatch"));
        }
        validate_cuda_index(
            &self.cuda,
            indices,
            self.spec.index_shape(),
            self.idx_dtype,
            self.spec.vocab_size(),
            true,
        )?;
        // SAFETY: session ownership, exact shapes, dtypes, and host-tracked index bounds validated.
        check(unsafe {
            fa_cuda_embedding_fwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                self.spec.vocab_size() as u64,
                self.spec.embed_dim() as u64,
                self.spec.num_indices() as u64,
                table.raw_read(),
                indices.raw_read(),
                output.raw_write(),
            )
        })
    }
}

// Mirror the explicit static tile in launch_segmented_row_sum_vec. CUDA
// tensors are owned, aligned allocations. CUB internals are excluded.
fn row_shared_bytes(rows: usize, n: usize, width: usize, dtype: DType) -> usize {
    let lanes = 16 / dtype.byte_size();
    #[allow(clippy::manual_is_multiple_of)]
    let vectorized = width % lanes == 0;
    if rows == 0
        || n == 0
        || width == 0
        || (rows <= 2 * n && (64..=u32::MAX as usize).contains(&width) && vectorized)
    {
        return 0;
    }
    let pack = if vectorized { lanes } else { 1 };
    match width / pack {
        1..=8 => 128 * pack * 4,
        9..=64 => 256 * pack * 4,
        _ => 0,
    }
}

/// Prepared CUDA deterministic zero-atomic typed `Embedding` backward (`dTable`).
pub struct TypedEmbeddingBackward {
    cuda: Cuda,
    spec: EmbeddingSpec,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
    scratch: IndexScratch,
}

impl TypedEmbeddingBackward {
    pub fn new(
        cuda: &Cuda,
        spec: EmbeddingSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        let scratch = IndexScratch::new_embed_bwd(
            cuda,
            1,
            spec.num_indices(),
            spec.vocab_size(),
            spec.embed_dim(),
            val_code,
        )?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
            scratch,
        })
    }

    pub fn spec(&self) -> &EmbeddingSpec {
        &self.spec
    }
    pub(super) fn static_shared_bytes(&self) -> usize {
        let rows = self.spec.vocab_size();
        let n = self.spec.num_indices();
        let d = self.spec.embed_dim();
        let row_bytes = d.saturating_mul(self.val_dtype.byte_size());
        if rows > 0 && n > 0 && rows <= 2048 && (row_bytes == 256 || row_bytes == 512) {
            return 256 * 2 + 9 * 4;
        }
        if rows > 2048
            && rows <= 65536
            && n > 0
            && (row_bytes == 256 || row_bytes == 512 || row_bytes == 1024)
        {
            return 0;
        }
        row_shared_bytes(rows, n, d, self.val_dtype)
    }
    pub fn workspace_bytes(&self) -> usize {
        self.scratch.workspace_bytes()
    }

    pub fn run(
        &self,
        indices: &DeviceTypedTensor,
        upstream: &DeviceTypedTensor,
        grad_table: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_typed(upstream)?;
        self.cuda.owns_typed(grad_table)?;
        upstream.shape().expect(self.spec.output_shape().dims())?;
        grad_table
            .shape()
            .expect(&[self.spec.vocab_size(), self.spec.embed_dim()])?;
        if upstream.dtype() != self.val_dtype || grad_table.dtype() != self.val_dtype {
            return Err(invalid(
                "CUDA embedding backward upstream/grad dtype mismatch",
            ));
        }
        validate_cuda_index(
            &self.cuda,
            indices,
            self.spec.index_shape(),
            self.idx_dtype,
            self.spec.vocab_size(),
            true,
        )?;
        let (has_pad, pad_val) = match self.spec.padding_idx() {
            Some(p) => (1, p),
            None => (0, 0),
        };
        // SAFETY: validated ownership, shapes, dtypes, host bounds, and preallocated scratch.
        check(unsafe {
            fa_cuda_embedding_bwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                self.spec.vocab_size() as u64,
                self.spec.embed_dim() as u64,
                self.spec.num_indices() as u64,
                pad_val,
                has_pad,
                self.scratch.ptr(),
                indices.raw_read(),
                upstream.raw_read(),
                grad_table.raw_write(),
                i32::from(mode == GradientMode::Accumulate),
            )
        })
    }
}

/// Prepared CUDA typed `IndexSelect` forward plan (0 B workspace).
pub struct IndexSelectPlan {
    cuda: Cuda,
    spec: IndexSelectSpec,
    index_shape: Shape,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
}

impl IndexSelectPlan {
    pub fn new(
        cuda: &Cuda,
        spec: IndexSelectSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        let index_shape = spec.index_shape()?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            index_shape,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
        })
    }

    pub fn spec(&self) -> &IndexSelectSpec {
        &self.spec
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }

    pub fn run(
        &self,
        input: &DeviceTypedTensor,
        indices: &DeviceTypedTensor,
        output: &mut DeviceTypedTensor,
    ) -> Result<()> {
        self.cuda.owns_typed(input)?;
        self.cuda.owns_typed(output)?;
        input.shape().expect(self.spec.input_shape().dims())?;
        output.shape().expect(self.spec.output_shape().dims())?;
        if input.dtype() != self.val_dtype || output.dtype() != self.val_dtype {
            return Err(invalid("CUDA index_select input/output dtype mismatch"));
        }
        validate_cuda_index(
            &self.cuda,
            indices,
            &self.index_shape,
            self.idx_dtype,
            self.spec.axis_dim(),
            !self.spec.output_shape().is_empty(),
        )?;
        // SAFETY: validated ownership, shapes, dtypes, and host-tracked index bounds.
        check(unsafe {
            fa_cuda_index_select_fwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                self.spec.outer() as u64,
                self.spec.axis_dim() as u64,
                self.spec.num_indices() as u64,
                self.spec.inner() as u64,
                input.raw_read(),
                indices.raw_read(),
                output.raw_write(),
            )
        })
    }
}

/// Prepared CUDA deterministic zero-atomic typed `IndexSelect` backward (`dInput`).
pub struct IndexSelectBackward {
    cuda: Cuda,
    spec: IndexSelectSpec,
    index_shape: Shape,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
    scratch: IndexScratch,
}

impl IndexSelectBackward {
    pub fn new(
        cuda: &Cuda,
        spec: IndexSelectSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        let index_shape = spec.index_shape()?;
        let scratch = IndexScratch::new_embed_bwd(
            cuda,
            spec.outer(),
            spec.num_indices(),
            spec.axis_dim(),
            spec.inner(),
            val_code,
        )?;
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            index_shape,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
            scratch,
        })
    }

    pub fn spec(&self) -> &IndexSelectSpec {
        &self.spec
    }
    pub(super) fn static_shared_bytes(&self) -> usize {
        let outer = self.spec.outer();
        if outer == 0 {
            return 0;
        }
        let rows = self.spec.axis_dim();
        let n = self.spec.num_indices();
        let inner = self.spec.inner();
        let lanes = 16 / self.val_dtype.byte_size();
        let row_bytes = inner.saturating_mul(self.val_dtype.byte_size());
        if outer == 1 && rows > 0 && n > 0 {
            if rows <= 2048 && (row_bytes == 256 || row_bytes == 512) {
                return 256 * 2 + 9 * 4;
            }
            if rows > 2048
                && rows <= 65536
                && (row_bytes == 256 || row_bytes == 512 || row_bytes == 1024)
            {
                return 0;
            }
        }
        #[allow(clippy::manual_is_multiple_of)]
        if outer > 1
            && rows > 0
            && n > 0
            && n <= 512
            && rows <= 2 * n
            && (64..=u32::MAX as usize).contains(&inner)
            && inner % lanes == 0
        {
            return 512 * 4 + 4 * 512 * 2;
        }
        row_shared_bytes(rows, n, inner, self.val_dtype)
    }
    pub fn workspace_bytes(&self) -> usize {
        self.scratch.workspace_bytes()
    }

    pub fn run(
        &self,
        indices: &DeviceTypedTensor,
        upstream: &DeviceTypedTensor,
        grad_input: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_typed(upstream)?;
        self.cuda.owns_typed(grad_input)?;
        upstream.shape().expect(self.spec.output_shape().dims())?;
        grad_input.shape().expect(self.spec.input_shape().dims())?;
        if upstream.dtype() != self.val_dtype || grad_input.dtype() != self.val_dtype {
            return Err(invalid("CUDA index_select backward dtype mismatch"));
        }
        validate_cuda_index(
            &self.cuda,
            indices,
            &self.index_shape,
            self.idx_dtype,
            self.spec.axis_dim(),
            !self.spec.output_shape().is_empty(),
        )?;
        // SAFETY: validated ownership, shapes, dtypes, bounds, and preallocated scratch.
        check(unsafe {
            fa_cuda_index_select_bwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                self.spec.outer() as u64,
                self.spec.axis_dim() as u64,
                self.spec.num_indices() as u64,
                self.spec.inner() as u64,
                self.scratch.ptr(),
                indices.raw_read(),
                upstream.raw_read(),
                grad_input.raw_write(),
                i32::from(mode == GradientMode::Accumulate),
            )
        })
    }
}

/// Prepared CUDA typed `Gather` forward plan (0 B workspace; also implements `ScatterAddBackward`).
pub struct GatherPlan {
    cuda: Cuda,
    spec: GatherSpec,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
    meta: Option<FaRankMeta>,
}

impl GatherPlan {
    pub fn new(cuda: &Cuda, spec: GatherSpec, val_dtype: DType, idx_dtype: DType) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        let meta = if spec.matched_other_dims() {
            None
        } else {
            Some(build_rank_meta(
                spec.input_shape().dims(),
                spec.index_shape().dims(),
                spec.axis(),
            )?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
            meta,
        })
    }

    pub fn spec(&self) -> &GatherSpec {
        &self.spec
    }
    pub fn workspace_bytes(&self) -> usize {
        0
    }

    pub fn run(
        &self,
        input: &DeviceTypedTensor,
        indices: &DeviceTypedTensor,
        output: &mut DeviceTypedTensor,
    ) -> Result<()> {
        self.run_mode(input, indices, output, GradientMode::Overwrite)
    }

    pub(crate) fn run_mode(
        &self,
        input: &DeviceTypedTensor,
        indices: &DeviceTypedTensor,
        output: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_typed(input)?;
        self.cuda.owns_typed(output)?;
        input.shape().expect(self.spec.input_shape().dims())?;
        output.shape().expect(self.spec.output_shape().dims())?;
        if input.dtype() != self.val_dtype || output.dtype() != self.val_dtype {
            return Err(invalid("CUDA gather input/output dtype mismatch"));
        }
        validate_cuda_index(
            &self.cuda,
            indices,
            self.spec.index_shape(),
            self.idx_dtype,
            self.spec.input_axis_dim(),
            true,
        )?;
        let meta_ptr = self
            .meta
            .as_ref()
            .map_or(std::ptr::null(), |m| m as *const FaRankMeta);
        // SAFETY: validated ownership, shapes, dtypes, bounds, and meta pointer lifetime.
        check(unsafe {
            fa_cuda_gather_fwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                i32::from(self.spec.matched_other_dims()),
                self.spec.outer() as u64,
                self.spec.input_axis_dim() as u64,
                self.spec.index_axis_dim() as u64,
                self.spec.inner() as u64,
                self.spec.output_shape().len() as u64,
                meta_ptr,
                input.raw_read(),
                indices.raw_read(),
                output.raw_write(),
                i32::from(mode == GradientMode::Accumulate),
            )
        })
    }
}

/// Prepared CUDA deterministic zero-atomic typed `ScatterAdd` plan (also implements `GatherBackward`).
pub struct ScatterAddPlan {
    cuda: Cuda,
    spec: ScatterAddSpec,
    val_dtype: DType,
    idx_dtype: DType,
    val_code: i32,
    idx_code: i32,
    use_fiber_regime: bool,
    meta: Option<FaRankMeta>,
    scratch: Option<IndexScratch>,
}

impl ScatterAddPlan {
    pub fn new(
        cuda: &Cuda,
        spec: ScatterAddSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        let val_code = val_dtype_code(val_dtype)?;
        let idx_code = idx_dtype_code(idx_dtype)?;
        let meta = if spec.matched_other_dims() {
            None
        } else {
            Some(build_rank_meta(
                spec.output_shape().dims(),
                spec.index_shape().dims(),
                spec.axis(),
            )?)
        };
        let fibers = spec.outer().saturating_mul(spec.inner());
        let use_fiber_regime = spec.matched_other_dims()
            && (spec.index_axis_dim() == 1
                || (spec.inner() == 1
                    && spec.output_axis_dim() <= 256
                    && spec.index_axis_dim() <= 32)
                || (val_dtype == DType::F32 && fibers >= 4096 && spec.index_axis_dim() <= 4096));
        let scratch = if use_fiber_regime {
            // SAFETY: live session; configures SMEM carveout once outside CUDA Graph capture.
            check(unsafe { fa_cuda_scatter_fiber_prepare(cuda.session.ptr()) })?;
            None
        } else {
            Some(IndexScratch::new_scatter(
                cuda,
                spec.src_shape().len(),
                spec.output_shape().len(),
            )?)
        };
        Ok(Self {
            cuda: cuda.clone(),
            spec,
            val_dtype,
            idx_dtype,
            val_code,
            idx_code,
            use_fiber_regime,
            meta,
            scratch,
        })
    }

    pub fn spec(&self) -> &ScatterAddSpec {
        &self.spec
    }
    pub fn uses_fiber_regime(&self) -> bool {
        self.use_fiber_regime
    }
    pub(super) fn static_shared_bytes(&self) -> usize {
        let s = &self.spec;
        if !s.matched_other_dims()
            || s.inner() != 1
            || s.src_shape().is_empty()
            || s.output_shape().is_empty()
        {
            return 0;
        }
        if s.output_axis_dim() <= 256 && s.index_axis_dim() <= 32 {
            4 * 256 * 4
        } else if self.val_dtype == DType::F32
            && s.outer() == 1
            && s.output_axis_dim() <= 1024
            && s.index_axis_dim() >= 4096
        {
            8 * 32 * 4
        } else {
            0
        }
    }
    pub fn workspace_bytes(&self) -> usize {
        self.scratch
            .as_ref()
            .map_or(0, IndexScratch::workspace_bytes)
    }

    pub fn run(
        &self,
        base: Option<&DeviceTypedTensor>,
        indices: &DeviceTypedTensor,
        src: &DeviceTypedTensor,
        output: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.cuda.owns_typed(src)?;
        self.cuda.owns_typed(output)?;
        src.shape().expect(self.spec.src_shape().dims())?;
        output.shape().expect(self.spec.output_shape().dims())?;
        if src.dtype() != self.val_dtype || output.dtype() != self.val_dtype {
            return Err(invalid("CUDA scatter_add src/output dtype mismatch"));
        }
        let base_ptr = match base {
            Some(b) => {
                self.cuda.owns_typed(b)?;
                b.shape().expect(self.spec.output_shape().dims())?;
                if b.dtype() != self.val_dtype {
                    return Err(invalid("CUDA scatter_add base/output dtype mismatch"));
                }
                b.raw_read()
            }
            None => std::ptr::null(),
        };
        validate_cuda_index(
            &self.cuda,
            indices,
            self.spec.index_shape(),
            self.idx_dtype,
            self.spec.output_axis_dim(),
            true,
        )?;
        let meta_ptr = self
            .meta
            .as_ref()
            .map_or(std::ptr::null(), |m| m as *const FaRankMeta);
        let scratch_ptr = self
            .scratch
            .as_ref()
            .map_or(std::ptr::null_mut(), IndexScratch::ptr);
        // SAFETY: validated ownership, shapes, dtypes, host bounds, and preallocated scratch.
        check(unsafe {
            fa_cuda_scatter_add_fwd_typed(
                self.cuda.session.ptr(),
                self.val_code,
                self.idx_code,
                i32::from(self.spec.matched_other_dims()),
                i32::from(self.use_fiber_regime),
                self.spec.outer() as u64,
                self.spec.output_axis_dim() as u64,
                self.spec.index_axis_dim() as u64,
                self.spec.inner() as u64,
                self.spec.src_shape().len() as u64,
                self.spec.output_shape().len() as u64,
                meta_ptr,
                scratch_ptr,
                base_ptr,
                indices.raw_read(),
                src.raw_read(),
                output.raw_write(),
                i32::from(mode == GradientMode::Accumulate),
            )
        })
    }
}

/// Prepared CUDA deterministic zero-atomic `Gather` backward plan (`dInput`).
pub struct GatherBackward {
    scatter: ScatterAddPlan,
}

impl GatherBackward {
    pub fn new(cuda: &Cuda, spec: GatherSpec, val_dtype: DType, idx_dtype: DType) -> Result<Self> {
        Ok(Self {
            scatter: ScatterAddPlan::new(
                cuda,
                ScatterAddSpec::from_gather(&spec),
                val_dtype,
                idx_dtype,
            )?,
        })
    }

    pub(super) fn static_shared_bytes(&self) -> usize {
        self.scatter.static_shared_bytes()
    }
    pub fn workspace_bytes(&self) -> usize {
        self.scatter.workspace_bytes()
    }

    pub fn run(
        &self,
        indices: &DeviceTypedTensor,
        upstream: &DeviceTypedTensor,
        grad_input: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.scatter.run(None, indices, upstream, grad_input, mode)
    }
}

/// Prepared CUDA `ScatterAdd` backward plan (`dSrc` via `Gather`, 0 B workspace).
pub struct ScatterAddBackward {
    gather: GatherPlan,
}

impl ScatterAddBackward {
    pub fn new(
        cuda: &Cuda,
        spec: ScatterAddSpec,
        val_dtype: DType,
        idx_dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            gather: GatherPlan::new(cuda, spec.to_gather(), val_dtype, idx_dtype)?,
        })
    }

    pub fn workspace_bytes(&self) -> usize {
        0
    }

    pub fn run(
        &self,
        indices: &DeviceTypedTensor,
        upstream: &DeviceTypedTensor,
        grad_src: &mut DeviceTypedTensor,
        mode: GradientMode,
    ) -> Result<()> {
        self.gather.run_mode(upstream, indices, grad_src, mode)
    }
}
