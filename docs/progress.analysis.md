---
source: progress.md
lines: 2259
generated_at: 2026-12-28
---

Progress navigation by milestone; evidence remains in the source and linked artifacts.

## Feature Index

| Intent | Lines | Notes |
| --- | --- | --- |
| 2026-12-28: Ticket B3 closed (arbitrary audio attention masks, sequence packing `cu_seqlens`, device-offset `RoPE`, block-sparse `Sdpa`, unified `StepControlBlock`) | 2235–2259 | Complete CPU (`b3-intel-i5` 10/10, worst `0.9812×`, gm `2.6033×`, packed `2.57×`, Miri 0 UB), T4 (`b3-t4` 14/14, worst `1.0425×`, gm `2.9272×`, packed `3.13×`/`2.79×`), and RTX 3090 (`b3-rtx3090` 23/23, worst `0.9845×`, gm `1.5517×` / `6.611×` vs Eager, packed `2.32×`/`2.39×`/`2.73×`, 30/30 CUDA tests, 6/6 sanitizer 0 errors/hazards) receipts; 26 publishable suites / 387 cases (387/387 PASS); `audit --publishable-only == []`; `10/25` Phase A–D tickets closed |
| 2026-12-27: Historical regression debt closeout, Ticket B2 closed, SQLite DB & website refresh | 2211–2233 | 315/315 fresh + 25/25 retained = 340/340 publishable cases PASS across 23 suites (RTX 4090 170/170, T4 32/32, Xeon 11/11, EPYC 23/23, Intel i5 79/79); `audit --publishable-only` returns `[]`; only Pre-A GTCRN retains `[EXEMPT: blocked by B4 + C6]`; Colab L4 HTTP 503 recorded transparently |
| 2026-12-21: Performance reopened, B2 indexing in progress | 2183–2209 | Per-case gate before B3, sole GTCRN dependency exception, Intel and T4 screens |
| 2026-12-21: Ticket B1 closed (U32/Bool/Complex64 storage, zero-copy pair views, aux Tape leaves, AVX2+FMA/NT CPU & 128-bit float4/block-bcast CUDA complex plans, CPU & L4 sm_89 receipts) | 2134–2181 | Complete Local Intel, Colab fa-cpu, T4 & L4 Step Measurement Receipts; L4 52/52 0 spills, 20/20 CUDA tests, 3/3 sanitizer 0 errors/hazards, nsys 1 graph/0 hot allocs, 9/9 ops 233.6–257.5 GB/s (102.1%–112.6% measured ceiling), 1.699× vs Eager / 1.240× vs Best / 10/10 vs Inductor; fa-cpu 10/10 wins (2.339× Eager / 2.034× Best); Miri 12/12 0 UB |
| 2026-12-20: Ticket A6 closed / Phase A complete (IEEE FP16 Tensor Core path, SM75/SM80+ FlashAttention-2, zero-sync captured GradScaler, T4 sm_75 & L4 sm_89 receipts) | 2066–2131 | Complete T4 & L4 Step Measurement Receipts; T4 10/10 wins (1.248× train, 1.392× ops, 1.332× all, 240 GB/s M=1 GEMV, max_rel_err=0.00193); L4 1.171× train / 1.092× ops / 4.471× vs Eager, 0 spills, 33/33 CUDA tests, 6/6 sanitizer 0 errors/hazards across T4+L4 |
| 2026-12-17: Ticket A5 closed (mixed-precision NVRTC fusion, unified master-weight AdamW, Intel oneDNN BF16/AVX2 fallback, fa-cpu & L4 sm_89 receipts) | 2019–2064 | Complete fa-cpu & L4 Step Measurement Receipts; 1.162× geomean vs pt_amp (compile+cg), 1.045× vs pt_bf16, 3.836× vs pt_eager; 2.65–5.83× on fa-cpu; 50-step max_rel_err=0.01277; 0 spills; 28/28 CUDA tests; 3/3 sanitizer 0 errors/hazards |
| 2026-12-14: Ticket A4 closed (BF16 Tensor Core FlashAttention-2, cp.async, D=32..256, fused 5-matmul backward, TypedTape integration, L4 sm_89 receipt) | 1943–2017 | Complete L4 Step Measurement Receipt; 1.236× infer / 1.114× train geomean on D=64/128 (1.221× / 1.097× across all 13 cases); 0 spills/stack frames; 14/14 CUDA tests; 3/3 sanitizer 0 errors/hazards |
| 2026-11-26: Ticket A3 closed (cuDNN v9 Graph BF16/FP16/TF32 1D/2D & transposed conv, NCHW/NHWC, fused epilogues, L4 sm_89 receipt) | 1875–1941 | Complete L4 Step Measurement Receipt; 16/16 wins vs PyTorch 2.14.1 cuDNN (1.32–2.35× fwd, 1.13–1.96× train, up to 95.3 TFLOPS / 110.1× vs FP32); 3/3 sanitizer 0 errors/hazards |
| 2026-11-26: Ticket A2 closed (cublasLt TC Matmul/BMM, fused epilogues, M=1..8 WarpGemv, L4 sm_89 receipt + A1 L4 confirm) | 1803–1873 | Complete L4 Step Measurement Receipt; 13/13 A2 operator wins vs PyTorch Eager/Compile/CUDA Graph (1.03–1.89× vs best; 82.2 TFLOPS GEMM; 1171 GB/s L2 GEMV); 5/5 A1 L4 Cast >80% GDDR6 |
| 2026-11-26: Ticket A1 qualified (unified typed storage, FrozenWeight, coalesced Cast, mixed TypedTape on CPU/Miri/T4) | 1735–1801 | Complete Step Measurement Receipt; 7/7 wins vs PyTorch 2.14.1 on T4 (Cast 221–254 GB/s, 1.05–1.21×; FFN 1.12–1.30×; parity 1.86e-9); sm_80+ BF16 TC confirmed in A2 |
| 2026-11-24: Ticket A0 closed (audit, WAR-hazard fix, 6/6 sanitizer pass, nsys trace & 3-block L4 freeze) | 1658–1732 | Complete Step Measurement Receipt; 1.12x speed & 0.72-0.85x VRAM vs PyTorch BF16 compile/graph; long SDPA gap retained for A4 |
| 2026-11-23: objective refocused on comprehensive PyTorch leadership | 1637–1656 | Direction adjustment deferring non-PyTorch framework/C++ inference engine comparisons; preserves historical evidence |
| 2026-11-23: BF16 SDPA fallback and GTCRN C++ inference screen | 1554–1635 | Release A/B, resource traces, CUDA safety and direct CPU ORT comparison |
| 2026-11-23: A0 prototype screen | 1474–1552 | Paired CPU cross-entropy measurements, matched L4 training screen, sanitizer race reproduction and verification |
| 2026-11-23: audio deep learning foundation suite (Norm, Softmax, nonlinear reductions, broadcast BMM, strict-FP32 SDPA, ConvTranspose1d/2d, Pad/Cat, liveness reuse, 2D CPU fusion, AdamW, and Checkpoints) | 3–91 | Read linked contracts and raw reports for scope and limits |
| 2026-11-20: differentiable strided STFT, reflect-centered STFT, and NOLA inverse STFT with whole-step fusion and CUDA Graph capture | 93–151 | Read linked contracts and raw reports for scope and limits |
| 2026-11-20: general whole-step tape fusion compiler (CPU L1-tiled fusion + CUDA NVRTC strict-FP32 fusion + CUDA Graph replay) | 153–225 | Read linked contracts and raw reports for scope and limits |
| 2026-11-20: Intel oneMKL VML transcendentals, multi-SM CUDA split reductions, and guarded CUDA Graph step capture/replay | 227–288 | Read linked contracts and raw reports for scope and limits |
| 2026-11-20: bit-exact CPU/CUDA small-axis reduction, broadcast-backward, and pointwise indexing optimization | 290–332 | Read linked contracts and raw reports for scope and limits |
| 2026-11-20: prepared strided 1D/2D convolutions, local VJPs and tape training verified | 334–359 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: prepared CPU backward dispatch passes fixed confirmation | 361–390 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: isolated CPU backward entries fail screening admission | 392–419 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: CPU backward gains leave the tiny guard unresolved | 421–449 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: complete-step baseline exposes CPU and GPU foundation gaps | 451–483 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: complete-step training characterization enters harness verification | 485–498 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: native tape and procedural training pass frozen acceptance | 500–528 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: native reverse-mode tapes and checked SGD enter composed verification | 530–558 | Read linked contracts and raw reports for scope and limits |
| 2026-10-20: strided matrices, both local VJPs and primitive updates verified | 560–583 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: prepared strided matrices and local VJPs enter frozen verification | 585–600 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: year-one admission and performance qualification made explicit | 602–615 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: full pointwise VJPs and expanded layout gates verified | 617–638 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: pointwise gradient layout coverage expanded after initial verification | 640–658 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: full pointwise local gradients enter frozen verification | 660–677 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: foundation priorities and performance readiness clarified | 679–693 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: strided Sum/Mean and local adjoints verified on CPU/CUDA | 695–724 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: ordered reductions and local derivatives enter frozen verification | 726–744 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: complete pointwise baselines expose nonlinear and layout gaps | 746–775 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: compiled strided writeback passes both hardware harnesses | 777–797 | Read linked contracts and raw reports for scope and limits |
| 2026-10-19: pointwise baseline validation preserves a compiler capability failure | 799–815 | Read linked contracts and raw reports for scope and limits |
| 2026-10-18: general strided unary/binary forward operators verified | 817–849 | Read linked contracts and raw reports for scope and limits |
| 2026-10-18: first prepared CPU/CUDA backward primitive verified | 851–882 | Read linked contracts and raw reports for scope and limits |
| 2026-10-18: retained host/device values and guarded shared storage verified | 884–910 | Read linked contracts and raw reports for scope and limits |
| 2026-10-18: opt-in tracked ownership and mutation versions verified | 912–937 | Read linked contracts and raw reports for scope and limits |
| 2026-10-18: borrowed-layout evidence and source recovery completed | 939–960 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: signed-stride layouts and borrowed host/device views | 962–986 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: explicit cuDNN convolution selection policy | 988–1015 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: first year reserved for framework foundations | 1017–1037 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: prepared mapped addressing and synthesis inventory | 1039–1081 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: audio application priorities confirmed | 1083–1089 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: complete-model latency and memory characterization | 1091–1142 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: complete native GTCRN inference | 1144–1196 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: exact model windows and spatial convolution | 1198–1238 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: real-model reference and prepared GRU | 1240–1281 | Read linked contracts and raw reports for scope and limits |
| 2026-10-17: centered audio reconstruction | 1283–1324 | Read linked contracts and raw reports for scope and limits |
| 2026-10-16: Intel long-window follow-up | 1326–1349 | Read linked contracts and raw reports for scope and limits |
| 2026-10-16: prepared convolution campaign | 1351–1410 | Read linked contracts and raw reports for scope and limits |
| 2026-10-16: initial foundation | 1412–1472 | Read linked contracts and raw reports for scope and limits |

## Logical Sections

| Lines | Content |
| --- | --- |
| 3–583 | Audio deep learning foundation suite (Norm/Softmax/Max/Min/LogSumExp/BMM/SDPA/ConvTranspose/Pad/Cat/liveness reuse/2D CPU fusion/AdamW/Checkpoints), differentiable STFT/CenteredSTFT/iSTFT, whole-step tape fusion compiler, MKL VML/CUDA Graph optimization, bit-exact reduction/backward optimization, verified 1D/2D convolution VJPs, prepared CPU dispatch, native training measurements, tape verification and dense derivatives |
| 585–775 | Foundation admission, pointwise derivatives, reductions and their measured gaps |
| 777–937 | Forward math, view adjoints, retained ownership and tracked versions |
| 939–1037 | Borrowed layouts, repeatability policy, first-year boundary and retained synthesis research |
| 1039–1324 | Earlier priorities and frozen model/GRU/spectral regression evidence |
| 1326–1410 | Original optimization confirmation and unresolved Intel guard |
| 1412–1472 | Initial storage, vendor plans, hardware baselines and Git setup |
| 1474–1552 | A0 prototype correctness, latency, and remaining qualification |
| 1554–1635 | BF16 fallback training and forward attention, and the GTCRN CPU inference comparison |
| 1637–1656 | Direction adjustment refocusing Phases A–D strictly on comprehensive PyTorch leadership |
