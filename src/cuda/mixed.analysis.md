## Feature Index

| Lines | Feature |
| --- | --- |
| 15–475 | Attention stride validation and CUDA ABI declarations |
| 476–820 | Device BF16 and index ownership, uploads, downloads and casts |
| 821–1397 | TF32 matmul and BF16 linear and batched matmul |
| 1398–1955 | BF16 attention preparation (`new_inference`), zero-GQA-scratch workspace sizing, policy-gated fused/0-atomic backward and checked strided forward |
| 1956–2177 | BF16 normalization forward and backward plans |
| 2178–2550 | BF16 softmax, SwiGLU, RoPE and embedding |
| 2551–2744 | Cross-entropy preparation, fused forward/backward and dropout |
| 2745–2998 | Device loss scaling and mixed-precision AdamW with exact state accounting |
| 2999–3698 | Prototype Transformer, exact `Bf16TrainerResources`, batch/step execution, graph capture and replay |
