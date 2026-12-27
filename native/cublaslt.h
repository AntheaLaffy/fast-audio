#pragma once
#include <cstddef>
#include <cstdint>

// Compute / input dtype codes for CublasLtSpec.
static constexpr int32_t FA_LT_DTYPE_F32 = 0;
static constexpr int32_t FA_LT_DTYPE_BF16 = 1;
static constexpr int32_t FA_LT_DTYPE_F16 = 2;
static constexpr int32_t FA_LT_DTYPE_TF32 = 3;

// Epilogue codes for CublasLtSpec.
static constexpr int32_t FA_LT_EPILOGUE_NONE = 0;
static constexpr int32_t FA_LT_EPILOGUE_BIAS = 1;
static constexpr int32_t FA_LT_EPILOGUE_RELU = 2;
static constexpr int32_t FA_LT_EPILOGUE_RELU_BIAS = 3;
static constexpr int32_t FA_LT_EPILOGUE_GELU = 4;
static constexpr int32_t FA_LT_EPILOGUE_GELU_BIAS = 5;
static constexpr int32_t FA_LT_EPILOGUE_SILU = 6;
static constexpr int32_t FA_LT_EPILOGUE_SILU_BIAS = 7;

// Route codes reported by fa_cuda_lt_matmul_create.
static constexpr int32_t FA_LT_ROUTE_EMPTY = 0;
static constexpr int32_t FA_LT_ROUTE_ZERO = 1;
static constexpr int32_t FA_LT_ROUTE_CUBLASLT = 2;
static constexpr int32_t FA_LT_ROUTE_GEMV_NT = 3;
static constexpr int32_t FA_LT_ROUTE_GEMV_NN = 4;

struct CublasLtSpec {
    int32_t dtype;
    int32_t out_dtype;
    int32_t epilogue;
    int32_t trans_a;
    int32_t trans_b;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t lda;
    int32_t ldb;
    int32_t ldc;
    int32_t batch_count;
    int32_t require_deterministic;
    int32_t reserved;
    int64_t stride_a;
    int64_t stride_b;
    int64_t stride_c;
    size_t workspace_limit;
};

static_assert(sizeof(CublasLtSpec) == 88, "CublasLtSpec ABI size mismatch");
static_assert(offsetof(CublasLtSpec, stride_a) == 56, "CublasLtSpec stride_a offset mismatch");
static_assert(offsetof(CublasLtSpec, workspace_limit) == 80, "CublasLtSpec workspace_limit offset mismatch");
