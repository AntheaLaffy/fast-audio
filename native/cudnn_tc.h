#pragma once
#include <cstddef>
#include <cstdint>

static constexpr int32_t FA_CONV_TC_DTYPE_F32 = 0;
static constexpr int32_t FA_CONV_TC_DTYPE_BF16 = 1;
static constexpr int32_t FA_CONV_TC_DTYPE_F16 = 2;

static constexpr int32_t FA_CONV_TC_OP_FWD = 0;
static constexpr int32_t FA_CONV_TC_OP_BWD_DATA = 1;
static constexpr int32_t FA_CONV_TC_OP_BWD_FILTER = 2;

static constexpr int32_t FA_CONV_TC_LAYOUT_NCHW = 0;
static constexpr int32_t FA_CONV_TC_LAYOUT_NHWC = 1;

static constexpr int32_t FA_CONV_TC_EP_NONE = 0;
static constexpr int32_t FA_CONV_TC_EP_BIAS = 1;
static constexpr int32_t FA_CONV_TC_EP_RELU = 2;
static constexpr int32_t FA_CONV_TC_EP_RELU_BIAS = 3;
static constexpr int32_t FA_CONV_TC_EP_SILU = 4;
static constexpr int32_t FA_CONV_TC_EP_SILU_BIAS = 5;
static constexpr int32_t FA_CONV_TC_EP_GELU = 6;
static constexpr int32_t FA_CONV_TC_EP_GELU_BIAS = 7;

struct CudnnTcConvSpec {
    int32_t dtype;
    int32_t use_tf32;
    int32_t op_kind;
    int32_t io_layout;
    int32_t weight_layout;
    int32_t epilogue;
    int32_t n;
    int32_t c_in;
    int32_t h_in;
    int32_t w_in;
    int32_t c_out;
    int32_t h_out;
    int32_t w_out;
    int32_t kh;
    int32_t kw;
    int32_t groups;
    int32_t sh;
    int32_t sw;
    int32_t ph;
    int32_t pw;
    int32_t dh;
    int32_t dw;
    int32_t require_deterministic;
    int32_t reserved;
    size_t workspace_limit;
};

static_assert(sizeof(CudnnTcConvSpec) == 104, "CudnnTcConvSpec ABI size mismatch");
static_assert(offsetof(CudnnTcConvSpec, workspace_limit) == 96, "CudnnTcConvSpec workspace_limit offset");
