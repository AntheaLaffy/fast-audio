#pragma once
#include "conv.h"
#include <cstdint>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

static constexpr size_t FA_CUDA_REDUCE_SCRATCH_GROUPS = 32;
static constexpr size_t FA_CUDA_BLAS_WORKSPACE_BYTES = 32 * 1024 * 1024;

// Unified 64-byte Step Control Block matching Rust `StepControlBlock` (`src/step_ctrl.rs`).
struct alignas(64) FaStepControlBlock {
    int32_t pos_offset;
    int32_t kv_len;
    int32_t active_batch;
    int32_t active_tokens;
    int32_t num_segments;
    int32_t pad_sentinel;
    uint64_t step;
    uint64_t reserved[4];
};
static_assert(sizeof(FaStepControlBlock) == 64 && alignof(FaStepControlBlock) == 64,
              "FaStepControlBlock ABI mismatch");

// Shared device control block for CUDA-Graph-safe dynamic-LR AdamW (FP32 and BF16 master-weight).
struct AdamwDeviceCtrl {
    uint64_t step;
    float lr;
    float grad_scale;
    float decay_factor;
    float step_size;
    float inv_sqrt_bc2;
    float reserved_pad;
    // Followed immediately by `double partials[total_partials]` at 32-byte offset.
};
static_assert(sizeof(AdamwDeviceCtrl) == 32, "AdamwDeviceCtrl ABI mismatch");

struct FaAdamwParamDesc {
    float *master_f32;
    void *mirror_param;
    const void *grad;
    float *m_f32;
    float *v_f32;
    uint64_t n;
    uint32_t norm_block_offset;
    uint32_t norm_blocks;
    uint32_t upd_block_offset;
    uint32_t upd_blocks;
    int32_t mirror_dtype;
    int32_t grad_dtype;
};
static_assert(sizeof(FaAdamwParamDesc) == 72, "FaAdamwParamDesc ABI mismatch");

struct Context {
    int device;
    int cc_major;
    int cc_minor;
    int sm_count;
    size_t l2_bytes;
    cudaStream_t stream;
    cudaStream_t main_stream;
    cudaStream_t aux_streams[2];
    cudaEvent_t graph_events[64];
    int graph_fork_ready;
    cublasHandle_t blas;       // Permanently CUBLAS_PEDANTIC_MATH (StrictFp32)
    cublasHandle_t blas_tc;    // Tensor Core handle (CUBLAS_DEFAULT_MATH for explicit TF32/BF16/FP16)
    cublasLtHandle_t blas_lt;  // cuBLASLt heuristic-cached Tensor Core handle
    void *cudnn_handle;        // Lazily initialized shared cudnnHandle_t (when cudnn feature enabled)
    void (*cudnn_destroy_fn)(void *);
    int precision_policy;      // 0 = StrictFp32, 1 = Tf32, 2 = Bf16Mixed/Fp16Mixed
    void *blas_workspace;
    void *main_blas_workspace;
    void *aux_blas_workspaces[2];
    int active_stream_slot;
    float *reduce_scratch;
    // SDPA L2-cached P, dS, and GQA partial buffers (allocated at plan creation, freed at context destroy)
    float *sdpa_p_cache;
    float *sdpa_ds_cache;
    size_t sdpa_cache_floats;
    float *sdpa_gqa_scratch;
    size_t sdpa_gqa_scratch_floats;
    const float *sdpa_last_q;
    const float *sdpa_last_k;
    const float *sdpa_last_v;
    const float *sdpa_last_dy;
    uint64_t sdpa_last_bh;
    uint64_t sdpa_last_tq;
    uint64_t sdpa_last_tk;
    uint64_t sdpa_last_d;
    uint32_t sdpa_last_scale_bits;
    int sdpa_last_causal;
    int sdpa_p_mask;
    int sdpa_ds_mask;
    int sdpa_p_tile64_causal;
};
static inline int rt(cudaError_t s) { return s == cudaSuccess ? 0 : 1000 + (int)s; }
static inline int activate(Context *ctx) { return rt(cudaSetDevice(ctx->device)); }
