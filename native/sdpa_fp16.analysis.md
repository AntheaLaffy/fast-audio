## Feature Index

| Lines | Feature |
| --- | --- |
| 1–245 | FP16 pack/unpack (`__CUDA_ARCH__ >= 530` SIMD + scalar fallback), Tensor Core `ldmatrix` (`>= 750`) & `mma` (`m16n8k16` SM80+ / `2x m16n8k8` SM75), shared-memory XOR swizzle, `cp.async` (SM80+) & synchronous `uint4` (SM75) tile loads, and warp helpers |
| 246–1367 | SM80+ `cp.async` Tensor Core forward kernels (`128x64` for `D in {32,64,80,96,128}`, 2-blk/SM 4-warp `d64_128x64_4w` & `d128_64x64_4w`, `d256`) with zero-LSE mode, L2-aware `head_outer` and Wave-1 reverse causal scheduling |
| 1368–2250 | SM80+ zero-atomic deterministic Tensor Core `dQ` (`D=32..256`) and `dK`/`dV` (`D=32..256`) backward kernels |
| 2251–3593 | SM80+ single-pass 5-matmul fused backward kernels (`d64_4w` 2-blk/SM, `d96`/`d128` coalesced `dQ` staging, `d256`), `zero_kv`, vectorized `dq_f32_to_f16`, fused `bwd_prep`, and `f16_acc` / `f16_acc_scalar` |
| 3594–4883 | Turing SM75 (T4, <= 48.5 KiB SMEM) compact Tensor Core forward (`D=32..256`), V-then-K `s_KV`-reusing `dQ` (`D=32..256`), and zero-atomic `dK`/`dV` (`D=32..256`) kernels |
| 4884–5448 | Warp-cooperative signed-stride generic fallback kernels, SM80+ & SM75 dynamic SMEM sizing, `ensure_smem` preparation helpers, and template launchers |
| 5449–5982 | `extern "C"` preparation, forward, backward, `copy_or_acc`, and fused backward dispatch (SM80+ / SM75 / generic fallback) |
