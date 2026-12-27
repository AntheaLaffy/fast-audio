## Feature Index

| Lines | Feature |
| --- | --- |
| 1–209 | Tensor Core fragments, shared-memory swizzle, `cp.async` tile loads and warp helpers |
| 210–1315 | `cp.async` Tensor Core forward kernels (`128x64` for `D in {32,80,96,128}`, 2-blk/SM 4-warp `d64_128x64_4w` & `d128_64x64_4w`, `d256`) with zero-LSE mode, L2-aware `head_outer` and Wave-1 reverse causal scheduling |
| 1316–2180 | Zero-atomic deterministic Tensor Core `dQ` (`D=32..256`) and `dK`/`dV` (`D=32..256`) backward kernels |
| 2181–3504 | Single-pass 5-matmul fused backward kernels (`d64_4w` 2-blk/SM, `d96`/`d128` 1-pass coalesced `dQ` staging, `d256`), `zero_kv`, vectorized `dq_f32_to_bf16`, fused `bwd_prep` and `bf16_acc` |
| 3505–3934 | Warp-cooperative signed-stride fallback kernels, SMEM sizing and template launchers |
| 3935–4389 | `extern "C"` preparation, forward, backward, `copy_or_acc` and fused backward dispatch |
