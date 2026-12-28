---
mode: maintenance
generated_at: 2026-10-17
---

## Summary

Runnable public-API examples with complete outputs for independent validation.

## Task Guide

| Task | Domain | Target | Also Check |
| --- | --- | --- | --- |
| Reconstruct a waveform or emit PyTorch comparison fixtures | Audio | `audio-roundtrip.rs` | `../tools/check_audio.py`, `../docs/architecture.md` |
| Replay real-model GRU layers with native plans | Sequence | `gru-reference.rs` | `../tools/check_gru.py`, pinned reference captures |
| Replay exact GTCRN spectra and all spatial layers | Model | `gtcrn-stages.rs` | `../tools/check_gtcrn_stages.py`, fresh convolution captures |
| Execute complete native GTCRN on waveforms | Model | `gtcrn-infer.rs` | `../src/models/`, `../tools/check_gtcrn.py`, exported parameters and full traces |
| Benchmark differentiable STFT/iSTFT training | Audio / Training | `spectral-train.rs` | `../docs/stft-backward-v1.md`, CPU MKL/L1-fusion and CUDA cuFFT/NVRTC/CUDA-Graph spectral steps |
| Verify and benchmark foundation operators and training steps against PyTorch | Foundation / Measurement | `audio-foundation-bench.rs` | `../tools/check_new_ops.py`, `../tools/bench_foundation_vs_pytorch.py`, CPU and CUDA strict-FP32 controls |

## Subdirectories

| Dir | Domain | Depends On | Purpose |
| --- | --- | --- | --- |
| [support/](support/CODEMAP.md) | Fixtures | Public host tensor API; serde | Shared FP32 tensor loading and output writing for model replay examples |

## Files

| File | Domain | Deps | Function |
| --- | --- | --- | --- |
| `audio-bf16-bench.rs` | Training / Measurement | ← public CPU and CUDA prepared operators and BF16 trainer | Numerical export and latency worker with CUDA serial wall/event samples, matched initial Transformer weights and a separate general-shape attention probe |
| `audio-roundtrip.rs` | Audio | ← CPU/CUDA public plans; → `../tools/check_audio.py` | Six fixed small/long stereo cases with full input, spectrum, roundtrip and modified-spectrum inverse outputs |
| `gru-reference.rs` | Sequence | ← captured GTCRN tensors, `support/` and public GRU plans; → `../tools/check_gru.py` | Snapshot parameters, replay all 56 layer/shape cases, record outputs/states, workspace and exploratory warm samples |
| `gtcrn-stages.rs` | Model | ← captured GTCRN tensors, `support/`, explicit-window and spatial plans; → stage checker | Replay four exact-window audio cases and 88 isolated convolution instances; record full outputs, preparation/resources and exploratory layer samples |
| `gtcrn-infer.rs` | Model fixture | ← named parameter bundle, graph/model builder, spectral plans, `support/`; → complete checker and paired collector | Existing complete regression pipelines, case/trace controls, explicit cuDNN convolution-policy selection and actual engine/resource metadata |
| `spectral-train.rs` | Audio / Training | ← `autograd::Builder::{centered_stft, istft}`, `cpu::Tape`, `cuda::Tape` | End-to-end differentiable `CenteredStft -> mask+bias -> Istft -> MSE + SGD` benchmark and snapshot exporter for CPU, CUDA and CUDA Graph capture/replay |
| `audio-foundation-bench.rs` | Foundation / Training / Measurement | ← public CPU/CUDA operator plans, `autograd::Builder`, `cpu::{AdamW, Tape}`, `cuda::{AdamW, Tape}` | Unified CPU/CUDA strict-FP32 verification exporter (`--mode verify-json` for `../tools/check_new_ops.py`) and benchmark suite (`--mode bench` for `../tools/bench_foundation_vs_pytorch.py`) covering `training-v1` spectrum/waveform, `LayerNorm`/`RmsNorm`, `Softmax`, `Bmm`, Flash `Sdpa`, Audio Transformer + AdamW and Spectral-Vocoder U-Net + AdamW |
| `mixed-precision-bench.rs` | Mixed Precision / Measurement | ← `cuda::{CastPlan, Tape, TypedTape}`, `autograd::Builder` | Ticket A1 benchmark & `--verify` 10-step BF16 trajectory exporter: 16M-element vectorized `CastPlan` HBM bandwidth and strict-FP32 `Tape` vs mixed-precision BF16 `TypedTape` CUDA Graph FFN step |
| `cublaslt-bench.rs` | Mixed Precision / Dense / GEMV Measurement | ← `cuda::{CublasLtMatmulPlan, TypedTape}`, `autograd::Builder` | Ticket A2 benchmark & `--verify` parity exporter: `M=1..4` warp-reduced GEMV HBM bandwidth, `M=512..4096` `cublasLt` GEMM + fused epilogues, strided BMM and mixed-precision `TypedTape` FFN step |
| `cudnn-conv-bench.rs` | Mixed Precision / Spatial Measurement | ← `cuda::{CudnnTcConvPlan, Conv1dPlan, Conv2dPlan}` | Ticket A3 benchmark & `--verify` parity exporter: DAC/EnCodec 1D/ConvTranspose1d and Spectral U-Net 2D/ConvTranspose2d (`NCHW`/`NHWC` + fused `SiluBias`) vs strict-FP32 controls |
| `bench_a5_cpu.rs` | Mixed Precision / CPU Measurement | ← `onednn`, `cpu::{TypedTape, AdamW}`, `autograd::Builder` | Ticket A5 CPU JSON exporter reporting `effective_cpu_isa()`, `bf16_support()`, direct BF16 RMSNorm/Matmul/Conv1d and BF16 MLP `TypedTape + AdamW` latency |
| `bench_a5_gpu.rs` | Mixed Precision / GPU Measurement | ← `cuda::{TypedTape, AdamW}`, `autograd::Builder` | Ticket A5 GPU JSON & `--verify` 50-step exporter: `bf16_mlp`, `bf16_swiglu`, `bf16_transformer`, `bf16_conv1d` reporting single-CUDA-Graph `captured`, NVRTC `fused`, median latency and 50-step losses |
| `bench_a6_gpu.rs` | Mixed Precision / FP16 GPU Measurement | ← `cuda::{TypedTape, AdamW, GradScaler, CublasLtMatmulPlan, F16SdpaPlan}`, `autograd::Builder` | Ticket A6 FP16 GPU JSON, `--verify` 50-step `GradScaler`, and `--nsys-case` exporter: `f16_mlp`, `f16_swiglu`, `f16_transformer`, `f16_conv1d`, `f16_gemv_m1/m4`, and `f16_sdpa_d64/d128` infer/train |
| `bench_b1_cpu.rs` | Complex64 / CPU Measurement | ← `cpu::{Complex*Plan, Complex*Backward, TypedTape}`, `autograd::Builder` | Ticket B1 CPU JSON & `--verify` 10-step exporter: host STREAM copy ceiling, 2M-element `conj`/`add`/`mul`/`abs_eps` fwd/bwd, `[8, 257, 256] * [1, 257, 1]` spectral broadcast and auxiliary-leaf `TypedTape` step |
| `bench_b1_gpu.rs` | Complex64 / GPU Measurement | ← `cuda::{Complex*Plan, Complex*Backward, TypedTape}`, `autograd::Builder` | Ticket B1 CUDA JSON, `--verify` 10-step exporter, and `--nsys-case` target: 8M-element DRAM-bound `conj`/`add`/`mul`/`abs_eps` fwd/bwd, `[32, 513, 512] * [1, 513, 1]` broadcast and single-CUDA-Graph `TypedTape` step |
| `bench_b2_cpu.rs` | Indexing / CPU Measurement | ← `cpu::{EmbeddingPlan, IndexSelectPlan, GatherPlan, ScatterAddPlan, TypedTape}`, `autograd::Builder` | Ticket B2 CPU JSON & `--verify` 10-step RVQ+STE exporter: 8M memcpy ceiling, BF16/F32 embeddings (high-collision & large vocab), IndexSelect, Gather, fiber/1D ScatterAdd and RVQ+STE `TypedTape` step |
| `bench_b2_gpu.rs` | Indexing / GPU Measurement | ← `cuda::{EmbeddingPlan, IndexSelectPlan, GatherPlan, ScatterAddPlan, TypedTape}`, `autograd::Builder` | Ticket B2 CUDA JSON, `--verify` 10-step RVQ+STE exporter, and `--nsys-case` target: 8M D2D ceiling, BF16/F32 embeddings, IndexSelect, Gather, fiber/1D ScatterAdd and single-CUDA-Graph multi-stream RVQ+STE `TypedTape` step |
| `bench_b3_cpu.rs` | Attention / RoPE CPU Measurement | ← `cpu::{TypedRope*, MaskedSdpa*, TypedTape}`, `autograd::Builder` | Ticket B3 CPU `--verify` & `--bench` JSON exporter: YaRN/packed RoPE, `SlidingWindow`/`StreamingChunk`/`PackedCuSeqlens` vs padded-dense causal, 4D sparse `BoolMask`, 4D ALiBi `AdditiveBias` + `dBias`, and packed RoPE+SDPA `TypedTape` step |
| `bench_b3_gpu.rs` | Attention / RoPE GPU Measurement | ← `cuda::{TypedRope*, MaskedSdpa*, Bf16SdpaPlan, F16SdpaPlan, TypedTape}`, `autograd::Builder` | Ticket B3 CUDA `--verify` & `--bench` JSON exporter (`bf16`/`fp16`/`f32`): extended RoPE, block-sparse/packed/masked SDPA vs padded-dense causal baselines, and single-CUDA-Graph packed RoPE+SDPA `TypedTape` step |
| `sdpa-bf16-bench.rs` | Mixed Precision / Attention Measurement | ← `cuda::{Bf16SdpaPlan, TypedTape}`, `autograd::Builder` | Ticket A4 benchmark & `--verify` parity exporter: `D in {32..256}` MHA/GQA causal/full infer (`WRITE_LSE=false`) & train plus captured `TypedTape` step |
