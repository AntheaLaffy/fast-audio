#pragma once
#include "cuda_backend.h"
#include <cstddef>
#include <cstdint>

// Complex64 binary operation codes.
// Layout: interleaved (re, im) pairs of IEEE FP32 floats (8 bytes/element, 4-byte aligned,
// matching Rust `#[repr(C)] struct Complex64 { re: f32, im: f32 }`).
#define FA_COMPLEX_BIN_ADD 0
#define FA_COMPLEX_BIN_SUB 1
#define FA_COMPLEX_BIN_MUL 2

// Opaque prepared device metadata handles (allocated at plan creation, freed on destroy;
// zero hot allocations and zero H2D copies inside CUDA Graph capture).
struct FaComplexMeta;
struct FaComplexBwdMeta;

extern "C" {

// Prepares immutable device-side coordinate metadata for strided/broadcast complex kernels.
// Copies `dims_host[rank]` and up to 3 stride arrays (`s0_host`, optional `s1_host_opt`,
// optional `s2_host_opt`) into a single device allocation and synchronizes `ctx->stream`
// before returning so host slices may be dropped immediately.
// Stride units: complex element units (2 floats) for Complex64 tensors, float element units
// (1 float) for real F32 tensors (e.g. `abs` dst/dy).
int fa_cuda_complex_meta_create(
    Context *ctx,
    int32_t rank,
    const uint64_t *dims_host,
    const int64_t *s0_host,
    const int64_t *s1_host_opt,
    const int64_t *s2_host_opt,
    size_t *workspace_bytes_out,
    FaComplexMeta **out);

void fa_cuda_complex_meta_destroy(FaComplexMeta *meta);

// Device pointer accessors for callers invoking raw-pointer strided entry points
// (e.g. `fa_cuda_complex_conj_strided`). Valid until `fa_cuda_complex_meta_destroy`.
const uint64_t *fa_cuda_complex_meta_dims_dev(const FaComplexMeta *meta);
const int64_t *fa_cuda_complex_meta_stride_dev(const FaComplexMeta *meta, int32_t slot);

// Prepares immutable device-side metadata for deterministic zero-atomic strided and
// broadcast-reduction complex binary backward.
// - `kept_dims_host[kept_rank]` with strides `kept_sa` (opt), `kept_sb` (opt), `kept_sdy`, `kept_sdx`.
// - `red_dims_host[red_rank]` with strides `red_sa` (opt), `red_sb` (opt), `red_sdy`.
// The upstream `kept_sdy` and `red_sdy` arrays are required when their rank is nonzero.
// Optional operand stride arrays for unused operands may be nullptr (treated as zero).
// All strides are in complex element units (1 complex = 2 floats).
int fa_cuda_complex_bwd_meta_create(
    Context *ctx,
    int32_t kept_rank,
    const uint64_t *kept_dims_host,
    const int64_t *kept_sa_host_opt,
    const int64_t *kept_sb_host_opt,
    const int64_t *kept_sdy_host,
    const int64_t *kept_sdx_host,
    int32_t red_rank,
    const uint64_t *red_dims_host,
    const int64_t *red_sa_host_opt,
    const int64_t *red_sb_host_opt,
    const int64_t *red_sdy_host,
    size_t *workspace_bytes_out,
    FaComplexBwdMeta **out);

void fa_cuda_complex_bwd_meta_destroy(FaComplexBwdMeta *meta);

// 1. Complex conjugate forward / backward (contiguous and strided).
// Bit-exact imaginary sign flip via IEEE XOR 0x80000000u.
int fa_cuda_complex_conj_fwd(
    Context *ctx,
    uint64_t n,
    const float *src,
    float *dst);

int fa_cuda_complex_conj_bwd(
    Context *ctx,
    uint64_t n,
    const float *dy,
    float *dx,
    int accumulate);

// Arbitrary signed-stride conjugate using caller-provided device arrays
// (`dims_dev[rank]`, `stride_src_dev[rank]`, `stride_dst_dev[rank]` in complex element units).
int fa_cuda_complex_conj_strided(
    Context *ctx,
    uint64_t n,
    int rank,
    const uint64_t *dims_dev,
    int64_t off_src,
    const int64_t *stride_src_dev,
    int64_t off_dst,
    const int64_t *stride_dst_dev,
    const float *src,
    float *dst,
    int accumulate);

// Prepared-metadata convenience wrapper for strided conjugate (`s0 = src`, `s1 = dst`).
int fa_cuda_complex_conj_strided_meta(
    Context *ctx,
    uint64_t n,
    const FaComplexMeta *meta,
    int64_t off_src,
    int64_t off_dst,
    const float *src,
    float *dst,
    int accumulate);

// 2. Complex binary forward: Add (0), Sub (1), Mul (2).
int fa_cuda_complex_binary_fwd(
    Context *ctx,
    int op,
    uint64_t n,
    const float *a,
    const float *b,
    float *out);

// Arbitrary signed-stride / broadcast complex binary forward using prepared `FaComplexMeta`
// (`s0 = sa`, `s1 = sb`, `s2 = sout` in complex element units).
int fa_cuda_complex_binary_strided_fwd(
    Context *ctx,
    int op,
    uint64_t n,
    const FaComplexMeta *meta,
    int64_t off_a,
    int64_t off_b,
    int64_t off_out,
    const float *a,
    const float *b,
    float *out);

// 3. Complex binary backward (Wirtinger convention matching CPU/FP64/PyTorch):
//   Add (0): operand 0/1 -> dy
//   Sub (1): operand 0 -> dy, operand 1 -> -dy
//   Mul (2): operand 0 -> dy * conj(b), operand 1 -> dy * conj(a)
// Unused `a_opt` / `b_opt` may be nullptr.
int fa_cuda_complex_binary_bwd(
    Context *ctx,
    int op,
    int operand,
    uint64_t n,
    const float *a_opt,
    const float *b_opt,
    const float *dy,
    float *dx,
    int accumulate);

// Deterministic zero-atomic strided & broadcast-reduction complex binary backward using
// prepared `FaComplexBwdMeta`. Offsets are in complex element units.
int fa_cuda_complex_binary_bwd_broadcast(
    Context *ctx,
    int op,
    int operand,
    const FaComplexBwdMeta *meta,
    int64_t off_a,
    int64_t off_b,
    int64_t off_dy,
    int64_t off_dx,
    const float *a_opt,
    const float *b_opt,
    const float *dy,
    float *dx,
    int accumulate);

// 4. Complex eps-stabilized magnitude forward: dst[i] = sqrtf(re^2 + im^2 + eps^2).
int fa_cuda_complex_abs_fwd(
    Context *ctx,
    uint64_t n,
    float eps,
    const float *src,
    float *dst);

// Arbitrary signed-stride complex abs forward using prepared `FaComplexMeta`
// (`s0 = src` in complex element units, `s1 = dst` in real float element units).
int fa_cuda_complex_abs_strided_fwd(
    Context *ctx,
    uint64_t n,
    float eps,
    const FaComplexMeta *meta,
    int64_t off_src,
    int64_t off_dst,
    const float *src,
    float *dst);

// 5. Complex eps-stabilized magnitude backward:
//   y = sqrtf(re^2 + im^2 + eps^2)
//   grad = (0, 0) if y == 0.0f else ((re / y) * dy, (im / y) * dy)
// Exact zero-subgradient at z = 0, eps = 0 with zero NaN.
int fa_cuda_complex_abs_bwd(
    Context *ctx,
    uint64_t n,
    float eps,
    const float *src,
    const float *dy,
    float *dx,
    int accumulate);

// Arbitrary signed-stride complex abs backward using prepared `FaComplexMeta`
// (`s0 = src` in complex units, `s1 = dy` in real float units, `s2 = dx` in complex units).
int fa_cuda_complex_abs_strided_bwd(
    Context *ctx,
    uint64_t n,
    float eps,
    const FaComplexMeta *meta,
    int64_t off_src,
    int64_t off_dy,
    int64_t off_dx,
    const float *src,
    const float *dy,
    float *dx,
    int accumulate);

} // extern "C"
