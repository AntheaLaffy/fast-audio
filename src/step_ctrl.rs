//! Unified 64-byte cache-line-aligned per-step dynamic control metadata.
//!
//! Keeps per-step dynamic scalars (`pos_offset`, `kv_len`, `active_batch`, `active_tokens`,
//! `num_segments`, `pad_sentinel`, `step`) as fixed-address data so captured CUDA Graphs and
//! prepared CPU plans adapt across steps without graph recapture or plan rebuilds.

/// Unified 64-byte Step Control Block matching `FaStepControlBlock` in `native/cuda_backend.h`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepControlBlock {
    /// Dynamic RoPE position offset added to per-token/per-segment positions (e.g., KV prefix length).
    pub pos_offset: i32,
    /// Dynamic KV cache length for streaming/decode attention (`0` = unused).
    pub kv_len: i32,
    /// Dynamic active batch count inside bucketed plans (`<= 0` = full prepared batch).
    pub active_batch: i32,
    /// Dynamic active token count inside packed buffers (`<= 0` = derived from `cu_seqlens` or full `T`).
    pub active_tokens: i32,
    /// Active segment count in `cu_seqlens` (`<= 0` = derive from `cu_seqlens` / full `max_segments`).
    pub num_segments: i32,
    /// Sentinel lane ID for masked/padded slots (default `-1`).
    pub pad_sentinel: i32,
    /// Monotonic step counter (e.g., Philox RNG / dynamic step tracking).
    pub step: u64,
    /// Reserved zero-initialized words for future control fields.
    pub reserved: [u64; 4],
}

const _: () = assert!(size_of::<StepControlBlock>() == 64 && align_of::<StepControlBlock>() == 64);

impl Default for StepControlBlock {
    fn default() -> Self {
        Self::new()
    }
}

impl StepControlBlock {
    pub const fn new() -> Self {
        Self {
            pos_offset: 0,
            kv_len: 0,
            active_batch: 0,
            active_tokens: 0,
            num_segments: 0,
            pad_sentinel: -1,
            step: 0,
            reserved: [0; 4],
        }
    }

    pub const fn with_pos_offset(mut self, pos_offset: i32) -> Self {
        self.pos_offset = pos_offset;
        self
    }

    pub const fn with_kv_len(mut self, kv_len: i32) -> Self {
        self.kv_len = kv_len;
        self
    }

    pub const fn with_active_batch(mut self, active_batch: i32) -> Self {
        self.active_batch = active_batch;
        self
    }

    pub const fn with_packed_segments(mut self, num_segments: i32, active_tokens: i32) -> Self {
        self.num_segments = num_segments;
        self.active_tokens = active_tokens;
        self
    }

    pub const fn with_step(mut self, step: u64) -> Self {
        self.step = step;
        self
    }
}
