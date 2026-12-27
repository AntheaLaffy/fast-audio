#pragma once
#include <stddef.h>
#include <stdint.h>

// Floating-point dtype codes for C FFI.
#define FA_DTYPE_F32  0
#define FA_DTYPE_BF16 1
#define FA_DTYPE_F16  2

// Exact C ABI mirror of Rust NativeCast in src/cuda/cast.rs (32 bytes).
typedef struct {
    uint64_t len;
    int64_t source_offset;
    int64_t destination_offset;
    int32_t rank;
    int32_t contiguous;
} CastDims;
