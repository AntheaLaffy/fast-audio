## Feature Index

| Lines | Feature |
| --- | --- |
| 1–146 | WAR-safe warp/block reductions, BF16 vector packing and Philox |
| 147–906 | Normalization, softmax, SwiGLU, residual addition, RoPE and embedding kernels |
| 907–1096 | Cross-entropy row work and reductions |
| 1097–1289 | Dropout, AdamW and device loss-scaling kernels |
| 1290–1695 | cuBLAS dispatch and numerical operator launch boundaries |
| 1696–1770 | Cross-entropy launch boundaries |
| 1771–1929 | Dropout, optimizer and loss-scaling launch boundaries |
| 1931–2343 | 128-bit (`uint4`) vectorized BF16 unary (12 ops) & dense/trailing-broadcast binary (4 ops) forward/backward kernels and C ABI launch boundaries |
