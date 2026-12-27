# ModelOS Reference Architecture Study and Transfer Blueprint (v1)

**Date:** 2026-12-01  
**Reference Snapshot:** `references/modelos` (fork `AntheaLaffy/modelos`, upstream `yunwei37/modelos`, analyzed at `64492a93e`, daily fast-forward sync via local `modelos-sync.timer`; excluded from `fast-audio` Git tracking and source archives via `.gitignore`).  
**Scope:** Extract concrete, verifiable systems, memory, execution, GPU-program, and engineering-discipline designs from **ModelOS** and map each transferable technique onto `fast-audio`'s active user-space Rust + CUDA/oneMKL/oneDNN Phase A–D tickets (`A4–D5`), while drawing a strict boundary against Ring-0 bare-metal mechanisms that do not apply to user-space Linux/Colab hosts.  
**Related:** [plan-phases-a-d.md](plan-phases-a-d.md), [competitive-analysis-v1.md](competitive-analysis-v1.md), [architecture.md](architecture.md), [benchmarking.md](benchmarking.md), [colab-hardware-evaluation.md](colab-hardware-evaluation.md), [roadmap.md](roadmap.md).

---

## 1. Architectural Positioning: What Transfers vs. What Does Not

ModelOS and `fast-audio` share a core thesis — **eliminate interpreter, runtime, allocator, and scheduling overhead by building model-aware Rust primitives directly over hardware execution mechanisms** — but they target different system layers:

| Dimension | ModelOS (`references/modelos`) | `fast-audio` (Active Mandate) | Transfer Rule |
| --- | --- | --- | --- |
| **Privilege / Host** | Ring-0 bare-metal / KVM-VFIO guest OS on one Blackwell RTX 5090 (no Linux processes, VFS, or `libcuda`) | User-space Rust library on Linux / Google Colab across Intel CPUs (`fa-cpu`) and NVIDIA GPUs (`T4`/`L4`/`A100`/`G4`) | Borrow **data structures, lifetime proofs, execution models, and user-space CUDA equivalents**; never replicate Ring-0 drivers |
| **Workload Focus** | Multi-model LLM HTTP/SSE inference serving (training currently has lifetime objects only in `os/engine/training.rs`, no forward/backward Steps yet) | Audio deep learning **training and inference** (Transformers/Conformers, Spectral U-Nets/GTCRN, Neural Audio Codecs, differentiable DSP) | Apply serving/memory/replay tricks to `FrozenInferencePlan` (`C6`), `d_kv_len` decode (`C5`), and chunked DSP (`B7`), and generalize `Job`/`Round`/`Lease` to full reverse-mode `Tape` (`C1–C3`, `D1`) |
| **Competitive Anchor** | vLLM, SGLang, Strata (and next: `llama.cpp`) | Strictly **PyTorch `2.14+`** across training and inference (external framework comparisons remain deferred per [competitive-analysis-v1.md](competitive-analysis-v1.md)) | Use ModelOS strictly as an **engineering reference**, not a benchmark target |

---

## 2. Pillar 1 — Execution Engine, Double-Buffered Slots, and Zero-Jitter CPU Workers

### 2.1 Non-Blocking `Device` Port, Zero-Storage `Step<'a, 0>`, and Flat Aligned Workspaces
- **ModelOS Reference:**
  - `os/resources/execution.rs:116-189` defines a minimal non-blocking `Device` trait (`post(ticket, op, batch) -> Result<Posted>` with `Accepted | Busy`, and `poll() -> Result<Option<Completion>>`).
  - `os/engine/step.rs:28-512` executes statically acyclic per-round DAGs (`Node { device, op, after }` with `after < index`), including `Step<'a, 0>` backed by caller-charged scratch slices (`Step::new_in`, lines 490-512) and `MaybeUninit` in-place initialization (`open` / `open_boxed`) to avoid giant stack frames.
  - `os/engine/objects.rs:508-632` computes aligned offsets once via `InstanceWorkspaceLayout` into a single caller-owned flat buffer and exposes non-owning `Table<T>` slice views (`os/resources/table.rs:8-35`).
  - `os/engine/policy/batch/implementation.rs:139-164` (`Planner`) and `os/engine/step.rs:865-879` pre-reserve scratch once via `try_reserve_exact` and `.clear()` per turn; small rankings use allocation-free in-place insertion sort (`owner_loop.rs:570-578`).
- **Transfer to `fast-audio` (`C1`, `C2`, `C6`, `D1`):**
  - Keep `TypedTape` and `FrozenInferencePlan` hot-path metadata strictly zero-allocation using pre-reserved scratch tables and a single flat aligned workspace layout (`ArenaLayout` -> typed slice/pointer views).
  - Generalize our execution plans around non-blocking submit/poll boundaries rather than inserting `cudaDeviceSynchronize()` or `cudaStreamSynchronize()` between steps.

### 2.2 Double-Buffered `BindingSlots<2>` and `ManuallyDrop` Fence-Gated Lifetimes
- **ModelOS Reference:**
  - `os/model/program/binding.rs:96-159` and `os/engine/step.rs:883-989` maintain two disjoint `SlotStorage` cells (`BindingSlots` leased via `SlotLease`): while GPU Step `N` executes in Slot 0, the CPU prepares metadata, staging rows, and patches for Step `N+1` in Slot 1, launching immediately when `N` fences.
  - `os/model/program/flight.rs:198-203,292-308` wraps in-flight resources inside `StepTicket<'a, R, N>` using `ManuallyDrop<R>` so resources drop **only** when `is_drained() || !has_posted_work()`. An abandoned or uncertain-fence ticket leaks/quarantines its leases rather than freeing memory under active GPU DMA.
- **Transfer to `fast-audio` (`C5`, `C6`):**
  - Upgrade `native/cuda_backend.h` from a single `cudaStream_t` to 3 non-blocking streams (`compute_stream` with optional high priority via `cudaStreamCreateWithPriority`, plus independent `h2d_stream` and `d2h_stream`) paired with **`BindingSlots<2>`** (two disjoint pinned host staging buffers, device staging slices, and `cudaEventDisableTiming` completion events, keeping timing events opt-in like ModelOS's `os/gpu/program/timing.rs`).
  - Pipeline chunk/step `N+1` CPU framing + H2D transfer on `h2d_stream` while Step `N` runs `cudaGraphLaunch` on `compute_stream` and Step `N-1` reads back on `d2h_stream`, joined on GPU via `cudaStreamWaitEvent`.
  - Guard async pinned staging buffers and donated device slices with fence-gated RAII handles (`StepTicket` semantics) that refuse premature reuse or deallocation until `cudaEventQuery` / completion word confirms GPU retirement.

### 2.3 Cache-Line-Padded Lock-Free SPSC Worker Rings (`CpuQueue<N>` / `CpuPool`)
- **ModelOS Reference:**
  - `os/engine/worker.rs:49-273` implements `CpuQueue<const N: usize>` using `#[repr(align(64))] struct Slot` (isolating `state: AtomicU32` `FREE/POSTED/DONE/QUARANTINED` + `UnsafeCell<MaybeUninit<Descriptor>>` + `Completion`) split into one producer (`CpuDevice`) and one consumer (`Worker`). `CpuPool` dispatches across per-core SPSC rings with zero cross-worker lock contention.
  - `os/platform/wait.rs:51-74` wakes idle workers on address writes with bounded `UMONITOR`/`UMWAIT` (`PRODUCER_CYCLES = 600_000` TSC ticks ≈ 200 µs; `pause` fallback).
- **Transfer to `fast-audio` (`C4`):**
  - Build `src/cpu_pool.rs` around per-worker cache-line-aligned lock-free SPSC queues (`#[repr(align(64))]`) instead of a mutex-guarded central task queue, eliminating cross-core cache-line bouncing on sub-millisecond audio frames.
  - **User-space / Colab adaptation:** Because Linux containers and Colab vCPUs are virtualized and subject to preemption (no `isolcpus` / Ring-0 core ownership), use a **short bounded atomic spin window (`core::hint::spin_loop()`) followed by futex sleep** (configurable via pool policy) rather than unbounded busy-spinning, and coordinate OpenMP/MKL/oneDNN thread counts so vendor pools never oversubscribe our pinned workers.

### 2.4 Between-Step Policy-vs-Mechanism Table Separation
- **ModelOS Reference:**
  - `docs/design.md:41-43,143-156`, `os/engine/policy.rs:1-22`, and `os/engine/objects.rs:1137-1166`: Mechanisms never embed heuristics — they only read plain data tables and emit measured `Observation { tokens, elapsed_ns, busy_ns }`. Policies run **strictly between Steps** (`set_policy` / `attach_policy` are rejected while `self.flight.is_some()`).
- **Transfer to `fast-audio` (`C2`, `C4`, `D1`):**
  - Keep hot execution paths (`Tape::run`, `FrozenInferencePlan::run`, `CpuPool` dispatch) pure mechanisms reading immutable prepared decision tables (CPU-vs-GPU cutoffs, thread fan-out, bucket selection, remat scope, algorithm selection).
  - Isolate adaptive/heuristic choices (duration-bucket sizing, CPU spin duration, runtime autotune caches) into pure between-step policy functions taking measured counters — making them 100% deterministic and unit-testable on CPU without touching CUDA.

---

## 3. Pillar 2 — Canonical `ProgramTemplate`, Dynamic Patching, Coherent Flags, and Kernel Reuse

### 3.1 `ProgramTemplate` + Two-Tier Patching → Bucketed `cudaGraphExec_t` + Step Control Block
- **ModelOS Reference:**
  - `os/gpu/program/sequence.rs:217-835`, `template.rs:31-95`, and `relocation.rs:101-328`: A `ProgramTemplate` seals descriptors + pushbuffers + a partitioned relocation table (`[..patch_end]` holds only per-step dynamic `CopySlot` and worker-flag patches; `[patch_end..]` holds cross-slot relocations). Same-slot replay patches only `[..patch_end]`; cross-slot replay relocates into the alternate `BindingSlots` cell without rebuilding the graph.
  - `docs/design.md:124-128`, `models/src/qwen3_5/arch.rs:14-69`, and `models/src/qwen3_5/README.md:235-254`: **"Inside a Step everything dynamic is data."** Variable token IDs, KV indptrs, positions, and split plans live in a per-step row buffer uploaded by one head `CopySlot`; fixed bucketed programs pad live lanes with `PAD_SLOT_ID = -1` (skipped early in kernels), eliminating per-shape recapture.
- **Transfer to `fast-audio` (`B3`, `C2`, `C5`, `C6`):**
  - Generalize `AdamwDeviceCtrl` (`native/cuda_backend.h:12-17`) into a unified pinned-host + device **Step Control Block** (`active_frames`, `active_batch`, `cu_seqlens` metadata pointers, `d_kv_len`, `d_pos_offset`, `d_step`, `d_lr`, `pad_lane_sentinel = -1`) updated by a single captured H2D node at the head of the graph.
  - Pair geometric duration/batch buckets (`C2`) with masked early-return kernels (skipping padded lanes/segments cleanly) so one `cudaGraphExec_t` per bucket serves arbitrary variable-length audio with **zero recapture**.
  - Where external buffer addresses or copy lengths must change across calls or double-buffered slots, use **`cudaGraphExecMemcpyNodeSetParams` / `cudaGraphExecKernelNodeSetParams`** (~1–3 µs patch) on retained `cudaGraphNode_t` handles, embedding `cublasLt`/`cuDNN`/`cuFFT` captures via `cudaGraphAddChildGraphNode` instead of re-instantiating whole graphs.
  - On CUDA 12.4+ (`L4`/`A100`/`G4`/`T4` with CUDA 13.0 on Colab), evaluate **CUDA Graph Conditional Nodes** (`cudaGraphCondTypeIf` / `While`) for ModelOS Standard-B single-submission dynamic loops (chunked GRU/streaming audio loops, VAD early-skip, or dynamic step skip on FP16 overflow).

### 3.2 Coherent Completion Words & CPU↔GPU Rendezvous (`CoherentFlag`)
- **ModelOS Reference:**
  - `os/gpu/channel.rs:240-267` polls a coherent SYS-fenced release word (`read_volatile` + `fence(Acquire)`) instead of kernel IRQs or driver waits.
  - `os/gpu/program/flag.rs:11-50` and `sequence.rs:718-746` express mid-program GPU→CPU (`publish` via secondary QMD release) and CPU/CE→GPU (`wait_external` via `ACQ_CIRC_GEQ` + `SWITCH_TSG`) rendezvous edges (`H`/`X` flags), allowing a single GPU submission to coordinate with CPU workers (`MtpWorker`, MoE expert staging) without breaking the submission or stalling the owner.
- **Transfer to `fast-audio` (`C5`, `C6`):**
  - Allocate cache-line-aligned `AtomicU32` flags in mapped pinned memory (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`).
  - When `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS` is supported (standard on CUDA 12/13 Linux x86-64; always verify at `Context` init and keep `cudaEventQuery` as fallback), use **`cuStreamWriteValue32`** (or `CU_GRAPH_NODE_TYPE_MEM_OP` inside CUDA Graphs) with system-scope fence for zero-syscall completion polling (`AtomicU32::load(Acquire)`).
  - Use paired `cuStreamWriteValue32(H, epoch)` / `cuStreamWaitValue32(X, epoch, CU_STREAM_WAIT_VALUE_GEQ)` when a pipeline genuinely needs mid-graph CPU DSP/tokenization/staging handoff without breaking a stream or stalling SMs.

### 3.3 `KernelRecipe`, Offline Algo Pinning, and Single-Arena Declarative Graph Compilation
- **ModelOS Reference:**
  - `os/gpu/program/kernel.rs:68-159` (`KernelRecipe` + `ParameterPatch`) and `models/src/qwen3/native/selection.rs:36-101` reuse unmodified production GPU kernels (`cuBLAS`/`cuBLASLt`, CUTLASS, `nvjet`, FlashInfer) via opaque parameter byte templates + typed pointer-offset patch tables and explicit `(M, N, K)` selection tables — zero Python/PyTorch/template bloat at runtime.
  - `os/model/graph/schema.rs:526-545` (`Graph::visit_layout`) and `os/model/graph/compose.rs` lower a declarative model graph (`BufferSpec` + `StageSpec` with layer `residues` bitmasks for hybrid attention mixes) into one 256B-aligned workspace arena and one composed `Program` without per-model boilerplate.
- **Transfer to `fast-audio` (`A4`, `A5`, `C5`, `C6`, `D1`):**
  - **Persistent `cublasLt` & cuDNN v9 Algo Pinning:** Upgrade heuristic-#0 lookup in `native/cublaslt.cu` / `native/cudnn.cu` with an optional startup/offline sweep over `cublasLtMatmulAlgoGetHeuristic` top-N candidates (and cuDNN v9 execution plans), caching the winning 64-byte POD `cublasLtMatmulAlgo_t` keyed by `(sm_arch, spec)` so repeat runs skip autotuning and lock optimal Tensor Core algorithms inside CUDA Graphs.
  - **Direct Driver API AOT Kernel Path:** Since `native/nvrtc_fusion.cu` already loads `libcuda.so.1` dynamically, keep the door open to load AOT `.cubin`/`.fatbin` artifacts via `cuModuleLoadData` + `cuLaunchKernel(..., CU_LAUNCH_PARAM_BUFFER_POINTER)` over packed `#[repr(C)]` parameter blobs if future `sm_80`/`sm_89`/`sm_120` kernels (e.g., CUTLASS/TMA FlashAttention or quantized GEMV post-Phase D) justify it.
  - **Single-Arena `FrozenInferencePlan` + Homogeneous Layer Sharing (`C6`, `D1`):** Adopt `Graph::visit_layout` for `src/infer/` so all intermediates alias inside one 256B-aligned static arena and repeated layers (`residues` / homogeneous blocks) share prepared descriptors in $O(1)$ preparation time in layer count $L$.

---

## 4. Pillar 3 — Object-Level Arenas, Linear Donation, Owner Invalidation, and State Lifecycles

### 4.1 Packed Region Layouts + Sorted-Span `RangeAllocator<R>` + `Snapshot` Preflight
- **ModelOS Reference:**
  - `os/image/activation/resources/plan.rs:27-198` (`PrepareRequirements::pack_region`) packs static templates and double-buffered slots into minimal physical backings (`PREPARE_BACKINGS = 2`: 1 RAM, 1 VRAM) via aligned `(backing, offset, bytes)` `RegionRequirement` records.
  - `os/memory/mod.rs:28-216,415-492` (`RangeAllocator<R>` + `Snapshot<R>`) maintains sorted live spans with automatic coalescing on release, arbitrary power-of-two alignment, exact `allocated` / `free` / `largest_free` accounting, and stack-copied `Snapshot` dry-run preflight checks (`needs_room_for_tiered_asks`) before mutating live state.
  - `os/memory/region.rs:10-69` (`MemoryRegion<B>` + `RegionWrite<'a, B>`) couples `(backing, offset, bytes)` so sub-slices cannot detach from backing ownership or alias mutably.
- **Transfer to `fast-audio` (`C1`, `C2`):**
  - Implement `src/arena.rs` and `src/cuda/arena.rs` with two clean layers:
    1. **Static `ArenaPlan` (`pack_region`):** Packs all static forward/backward activation slots, saved-value slabs, and CUDA Graph scratch into **one** 64B-aligned CPU buffer and **one** 256B-aligned `cudaMalloc` backing. For `C2` (`BucketedTapeCache`), each duration bucket compiles its own offset table onto the **same** max-bucket physical backing (strictly `1.0x` max-bucket VRAM, `< 20 us` switch).
    2. **Dynamic `RangeAllocator<R>` + `Snapshot` preflight:** Manages session-scoped dynamic scratch/workspaces without a heavy caching allocator, auto-coalesces on release, dry-runs room checks before allocation, and directly reports exact `weights`, `optimizer_state`, `saved_activations`, `arena_scratch`, and `vendor_workspace` bytes required by every Step Measurement Receipt.

### 4.2 Linear Return-on-Error Buffer Donation & `Job`/`Round`/`Lease` Training Lifetimes
- **ModelOS Reference:**
  - `os/memory/mod.rs:937-1055` (`begin_move_from_lease`, `try_unpin`, `commit_move`, `abort_move`) and `os/memory/region.rs:241-249` use **non-`Copy`, `#[must_use]` linear capabilities** with **`Result<Out, (Error, Self)>`** return-on-error semantics so a refused transition returns the intact resource without leaking pins or creating unguarded windows.
  - `os/image/activation/retirement.rs:106-116` (`keep_backing` / `take_kept`) transfers physical backings across plan rebuilds without freeing and re-allocating.
  - `os/engine/training.rs:14-271` (`Parameter`, `Job`, `Round`, `Lease`) pins persistent weights + Adam moments and allocates Step-lived `Gradient` objects for the duration of one fenced Round, rolling back atomically on any failure and incrementing `fenced_updates` only on `Status::Complete`.
- **Transfer to `fast-audio` (`C1`, `C3`, `D1`):**
  - Implement `Tape` **Buffer Donation** (`C1`) with by-value ownership transfer returning `Result<DonatedBuffer, (Error, T)>` on geometry/aliasing/session rejection, plus `keep_backing` handoff across bucket/plan rebinds so physical arenas never bounce through `cudaMalloc`/`cudaFree`.
  - Adopt `Job`/`Round`/`Lease` fence-gated lifetime discipline for `TypedTape` training steps — generalized beyond ModelOS's current BF16-only `const P` scaffold to support dynamic parameter counts, FP32 master weights, selective rematerialization slabs (`C3`), and multi-microbatch `grad_accum_steps` (`D1`) where gradient objects persist across the accumulation window and release only after the fenced optimizer step.

### 4.3 Selective Generation Removal via Owner-Driven Invalidation (Commit `64492a93e`)
- **ModelOS Reference:**
  - Commit `64492a93e` (`os/resources/mod.rs:48-51`, `os/memory/mod.rs:499-506`, `docs/design.md:286-294`) deleted `generation: u32` from internal `ObjectId`s, and commits `a9e946131` / `4f3fd4582` (`os/gpu/device/space.rs:157-166`) replaced sampling epochs with immediate owner-side invalidation (`CounterState::Off` on any mapping mutation). External `Handle { slot, generation }` stays **only** at the untrusted client boundary.
- **Transfer to `fast-audio` (`C2`, `C6`):**
  - Keep `Tracked` version/generation checks (`docs/storage-versions-v1.md`) strictly at the **public mutable training API boundary** (catching user-mutated leaves between forward and backward).
  - Strip per-op generation checks, `RwLock` acquisitions, and dynamic version tokens completely from `FrozenInferencePlan` (`C6`) and inside a single captured `Tape` replay (`C2`): the plan/cache owner immediately invalidates its cached `cudaGraphExec_t` or slot bindings whenever a parameter rebinds, a bucket changes, or a streaming state resets.

### 4.4 Validated Zero-Copy `mmap` Directories and Piecewise Chunked H2D Staging
- **ModelOS Reference:**
  - `os/image/mod.rs:334-500` (`NativeDirectory<'a>`) and `os/image/tensors.rs:57-239` validate all offsets, alignments, non-overlapping spans, and bounds **once at open** into a zero-allocation borrowed directory view.
  - `os/image/loading.rs:55-106` (`StagingRanges`) and `os/image/activation/upload.rs:39-62,203-248` chunk large weight transfers into fixed aligned spans so CPU reads / repacking overlap with GPU Copy Engine H2D DMA without staging the entire model in pinned RAM.
- **Transfer to `fast-audio` (`C5`, `C6`):**
  - Define `fast-audio`'s 64B/256B-aligned `mmap` weight bundle (`C6`) with a fixed `#[repr(C)]` header + validated borrowed `WeightDirectory<'a>` binding straight into `FrozenWeight` (`src/storage.rs`) with `< 50 ms` cold start and zero deserialization copies.
  - Stream `mmap` weight uploads to GPU (`C5`/`C6`) through a small double-buffered `PinnedHostBuffer` + async `h2d_stream` (`StagingRanges` pattern), overlapping CPU page-in / weight repacking (`C4`) with PCIe H2D DMA.

### 4.5 Decoupled Physical Backing, Logical Ring/Span Cursors, Fenced `Commit`, and Fast State Park/Wake
- **ModelOS Reference:**
  - `os/memory/state/kv.rs:18-556`, `commit.rs:10-66`, and `os/model/runtime.rs:51-66` (`StateContract` with `HistoryWrites::{Absent, Shadowed, InPlace}`) decouple fixed physical storage, logical span reservations (`AddressReservations`), and fenced `Version` publication (`commit_batch` with single active `writer` — failed rounds leave prior state intact or explicitly quarantine in-place recurrent state).
  - `os/memory/state/kv.rs:354-420` (`reserve_extension` -> `keep_kv` -> `adopt`) grows KV capacity by reserving only delta extents without a 2× peak-memory copy.
  - `os/image/activation/resources/owner/retained.rs:12-612` (`park_state` / `resume_state`) keeps compiled kernels/metadata resident while packing and saving/restoring only mutable runtime state into one reusable pinned RAM backup buffer via one batched async copy.
- **Transfer to `fast-audio` (`B7`, `C5`, `C6`):**
  - Structure `src/dsp_state.rs` (`B7`: `ChunkedConv1d`, `PolyphaseResample`, `StreamingStft`/`Istft`) and `d_kv_len` static/ring KV-Cache (`C5`) with three explicit layers: (1) fixed-address physical buffer (CUDA-Graph-safe), (2) zero-`memmove` logical ring/span cursors, and (3) explicit `commit()` advancing ring pointers, `d_kv_len`, and NOLA overlap tails **only** after fenced execution succeeds (declaring `HistoryWrites` semantics cleanly for truncated-BPTT and error rollback).
  - For long-context audio KV growth (`C5`) beyond initial reservation without 2× VRAM spikes, evaluate paged block tables or CUDA VMM (`cuMemCreate`/`cuMemMap` 2 MiB chunks mapped into a contiguous VA reservation).
  - For multi-stream / multi-model audio serving (`C6`), mirror `park_state`/`resume_state`: keep `FrozenInferencePlan`, `cudaGraphExec_t`, and weights resident while snapshotting/restoring only compact streaming state (GRU hidden states, conv ring tails, KV prefix) via one batched async copy into a reusable pinned buffer.

---

## 5. Pillar 4 — Engineering Discipline, Host-Mock Zero-GPU Testing, and Receipt Ledger

### 5.1 Host-Side Mock Hardware Traits & Deterministic Fault Injection (Colab CU Protection)
- **ModelOS Reference:**
  - Strict one-way module layering (`docs/engineering.md:26,52-58`) puts every hardware boundary behind a minimal trait (`os/resources::Device`, `os/model/runtime.rs::Runtime`, `os/gpu/page_tables.rs::Hardware`, `os/net/transport.rs::Transport`).
  - `os/engine/objects_tests/host_tests.rs:18-277` (`Host` + `HostCpu` + host-backed `GpuDevice` + `Knobs { polls, fail_poll, fail_prepare, cap, committed, steps }`) and `os/gpu/page_tables.rs:696-740` (`fail: Option<usize>` write-count fault injector) execute **813 OS + 353 model unit tests** deterministically on CPU with zero GPU runtime.
- **Transfer to `fast-audio` (Cross-Cutting `A4–D5`):**
  - Place `ArenaBacking`, `StreamSubmit`, `GraphCapture`, and `CheckpointIo` orchestration behind minimal internal traits with host-mock implementations + deterministic fault injectors (OOM on Nth allocation, CUDA Graph capture invalidation, async event delay/error, partial checkpoint write).
  - Verify all state machines (buffer donation rollback, bucket switching, remat scheduling, graph-invalidation triggers, streaming DSP `commit`/rollback) via local `cargo test` + Miri **before** ever renting a Colab `fa-gpu` VM.

### 5.2 Batched `C1` / `C2` / `C3` Verification Cadence Mapped to `fa-cpu` vs. `fa-gpu`
- **ModelOS Reference:**
  - `docs/design-status.md:304-328` and `docs/todo.md:23-56` ban running full GPU suites after every small patch, enforcing three explicit tiers: per-increment focused host tests; `C1` batched contract/function GPU check; `C2` bounded bottleneck screen (time-capped, reusing unchanged baseline receipts); `C3` frozen full collection.
- **Transfer to `fast-audio` (`docs/colab-hardware-evaluation.md`, `plan-phases-a-d.md` §7):**
  - **Per-commit (local / `fa-cpu`):** Focused host/mock tests, `fmt`/`clippy`, Miri (`0 UB`), portable CPU / MKL / oneDNN checks — **0 GPU CU burn**.
  - **`C1` (batched `fa-gpu --gpu L4`):** After a coherent ticket/sub-ticket batch lands, run one focused `L4` session for `--features cuda,cudnn` tests, `compute-sanitizer` (`memcheck`/`racecheck`/`synccheck`), and PyTorch `2.14.1` numerical parity, then `colab stop`.
  - **`C2` (bounded A/B screening on `L4`/`A100`):** Run the smallest discriminating operator/model workload against the immediately preceding frozen anchor and paired PyTorch modes within a hard session time cap.
  - **`C3` (stratum promotion / milestone freeze):** Multi-stratum (`T4`/`L4`/`A100`/`G4`) confirmation for ticket closure and full-model Phase D proofs.

### 5.3 Append-Only Lean Receipt Ledger (`benchmarks/index.jsonl`), Measured Ceilings, and Algorithm-Parity-First
- **ModelOS Reference:**
  - `eval/result.py:40-131` + `eval/bench/bench.py:785-835` + `eval/bench/tables/numbers.toml`: Heavy raw artifacts stay out of Git; each run appends one lean row to `results/index.jsonl` with atomic `.next` writes (`allow_nan=False`), `status: current | superseded | void`, and `measures()`/`carries()` crash filtering so SIGTERM/OOM runs never overwrite prior passing receipts. Report tables render declaratively and print `"no receipt"` for missing cells.
  - `docs/design-status.md:181-243` ("Budget first"): Uses **measured** device/link bandwidths rather than nominal datasheet peaks, explicitly labels optimistic lower bounds vs. unmeasured roofs, and records censored/OOM runs as unscored (never `0`).
  - `docs/algorithms.md:1-44` + `eval/bench/bench.py:90-120`: Requires a row-by-row algorithm parity table against baselines (`same` / `ours on purpose` / `different`) before micro-tuning, and prints `reference_self_agreement()` alongside model parity.
  - `docs/design-status.md:81-91`, `docs/engineering.md:81-96`, and `tools/audit.py`: Strictly distinguishes **implemented** vs. **exercised** (evidence boundary), enforces **no compatibility layers** when replacing internal routes (`docs/design.md:298-304`), and runs a **report-only** lexical audit (hardcoded host paths, duplicate fallbacks, silent `except: pass`, test hooks in runtime) without rigid gameable lint thresholds.
- **Transfer to `fast-audio` (`docs/benchmarking.md`, `tools/`):**
  - Introduce a tracked append-only `benchmarks/index.jsonl` referencing archived receipts under `benchmarks/results/` and Google Drive (`/content/drive/MyDrive/fast-audio-colab/results/`), with atomic `.next` writes (`allow_nan=False`), crash-safe filtering, and a small declarative table renderer (`tools/report.py`) printing `"no receipt"` for unrun strata.
  - Anchor every roofline claim in Step Measurement Receipts against **measured** per-stratum bandwidth/launch ceilings (e.g., actual Colab `L4`/`A100`/`T4`/`G4` copy bandwidth and Intel AVX2 STREAM bandwidth, not datasheet peaks alone) and document PyTorch self-repeatability spread alongside parity tolerances.
  - Add an explicit **Evidence Boundary** distinction (*portable CPU* vs. *MKL/oneDNN* vs. *CUDA L4* vs. *full stratum benchmarked*) and keep an optional report-only hygiene audit (`tools/audit.py`) flagging hardcoded `/content/` or `/home/...` paths, dead fallbacks, and silent exception swallowing.

---

## 6. Explicit Non-Transferable Ring-0 Boundary (Do Not Adopt)

To prevent architectural distraction, the following ModelOS subsystems strictly require Ring-0 / VFIO bare-metal control and are **permanently out of scope** for `fast-audio`:

| ModelOS Ring-0 Mechanism | Source Reference | Why Out of Scope for `fast-audio` | Adopted User-Space Substitute |
| --- | --- | --- | --- |
| Direct GPU pushbuffer/doorbell MMIO & GSP RM runlist/CTA-preemption control | `os/gpu/channel.rs`, `os/gpu/runlist.rs`, `os/gpu/gsp.rs` | Requires bypassing `libcuda` and owning PCIe BAR0/GSP firmware in Ring-0; impossible on Linux user-space / Colab | `cudaGraphExec_t`, `cudaStreamCreateWithPriority`, and `cudaGraphExec*NodeSetParams` |
| Direct GPU page tables (`PageTables`), replayable GPU page faults, hardware access counters, BAR1 NVMe P2P | `os/gpu/page_tables.rs`, `demand.rs`, `os/gpu/access.rs` | Requires kernel GPU MMU ownership and root/GDS modules unavailable in Colab containers | Single-buffer static `Arena` (`C1`), `RangeAllocator`, and optional user-space CUDA VMM (`cuMemMap`) |
| Zero-preemption CPL-0 core ownership (`cr0`/`cr4`/`xsetbv`) & infinite AP busy-spin | `os/engine/worker.rs:21-42`, `os/platform/entry.rs` | Linux / Colab vCPUs are virtualized and preemptible; unbounded busy-spin causes vCPU starvation | Persistent `CpuPool` with bounded atomic spin-then-futex (`C4`) and MKL/oneDNN thread coordination |
| In-loop polled NIC/TCP (`smoltcp`) & raw virtio-blk / NVMe queues | `os/net/`, `os/disk/`, `docs/design.md:69-70` | `fast-audio` is a library/framework, not an HTTP network OS; raw block/NIC bypass is unavailable in Colab | 64B-aligned `mmap` weight bundles (`C6`) + double-buffered pinned `h2d_stream` staging (`C5`) |
| Authoritative physical E820 RAM ledger with zero OS page cache | `os/memory/mod.rs`, `os/platform/objects.rs` | User-space processes sit atop Linux virtual memory and the CUDA driver context | Exact per-category byte accounting (`weights`, `optimizer_state`, `saved_activations`, `arena_scratch`, `vendor_workspace`) + `C1` arena |

---

## 7. Ticket Adoption Matrix (`A4–D5` + Cross-Cutting)

| Target Ticket / Doc | Borrowed Pattern from ModelOS | Concrete Adoption Deliverable in `fast-audio` |
| --- | --- | --- |
| **`A4` (BF16 FA2)** | `KernelRecipe` / algorithm parity before tuning; measured stratum roofline | Verify FA2 algorithmic tiling (`cp.async`, `D=32..256`) and measure actual `L4`/`A100` HBM ceilings before micro-tuning; preserve zero-atomic deterministic backward |
| **`A5` (BF16 NVRTC & AdamW)** | Offline/startup algo pinning; no-compatibility-layer consolidation | Cache optimal `cublasLtMatmulAlgo_t` / cuDNN plans by `(sm_arch, spec)` for captured `TypedTape`; unify master-weight `AdamW` and prepare to retire standalone `src/cuda/mixed.rs` |
| **`B3` (Audio Masks & RoPE)** | Data-driven dynamic inputs (`PAD_SLOT_ID = -1`); Step Control Block | Drive packed `cu_seqlens` / `d_pos_offset` / masked lanes purely from device Step Control Block data so kernels early-return padded lanes inside 1 CUDA Graph |
| **`B7` (Chunked DSP)** | Decoupled backing + logical ring cursors + fenced `Commit` (`StateContract`) | Separate fixed ring storage, zero-`memmove` logical cursors, and explicit `commit()` advancing state/NOLA tails only after execution succeeds |
| **`C1` (Contiguous Arena & Donation)** | `pack_region` + sorted-span `RangeAllocator<R>` + `Snapshot` preflight + linear `Result<_, (Error, Self)>` donation + `keep_backing` | Single 64B/256B-aligned static arena + dynamic `RangeAllocator` with dry-run preflight, return-on-error `Tape` buffer donation, and exact byte breakdown |
| **`C2` (Bucketing & Shared Graphs)** | `ProgramTemplate` two-tier patching + owner-driven invalidation (`64492a93e`) + Step Control Block | Shared max-bucket arena across `BucketedTapeCache`, `cudaGraphExecMemcpyNodeSetParams`/`KernelNodeSetParams` patching, immediate graph invalidation on bucket/shape transitions |
| **`C3` (Selective Remat)** | `Job`/`Round`/`Lease` step-lived slabs + host-mock verification | Scope recomputed scratch onto shared `C1` arena with fence-gated lifetime bounds; test remat liveness/fault paths via host mocks before GPU runs |
| **`C4` (Multi-Core CPU Pool)** | `#[repr(align(64))]` per-worker lock-free SPSC `CpuQueue<N>` + bounded spin-then-futex + between-step policy tables | Implement `src/cpu_pool.rs` with per-worker SPSC rings, short bounded spin before futex (Colab vCPU-safe), and OpenMP/MKL thread coordination |
| **`C5` (Long-Context SDPA, KV & Async H2D)** | `BindingSlots<2>` + multi-stream CE overlap + `CoherentFlag` mapped polling + `StagingRanges` + delta KV growth | Add `compute`/`h2d`/`d2h` streams with `cudaEventDisableTiming`, double-buffered pinned staging, optional `cuStreamWriteValue32` mapped completion polling (fallback `cudaEventQuery`), and fixed-address `d_kv_len` KV-Cache |
| **`C6` (Frozen Inference Runtime)** | Validated zero-copy `NativeDirectory<'a>` (`mmap`) + `Graph::visit_layout` + generation-free hot path + `park_state`/`resume_state` | Strip `Tracked`/`RwLock` checks inside `FrozenInferencePlan`, validate 64B/256B `mmap` weight directory once at open, pack intermediates into 1 arena, and support fast state snapshot/restore for multi-stream serving |
| **`D1` (`nn` & Layer Sharing)** | Declarative `MOSARC01` layer-`residues` composition + `Job`/`Round` accumulation windows | Share prepared operator/fusion descriptors across homogeneous layers in $O(1)$ prep time; extend step-lived gradient leases cleanly over `grad_accum_steps` |
| **Cross-Cutting (`colab-hardware-evaluation.md`, `benchmarking.md`, `tools/`)** | Host-mock hardware traits (`Device`/`Knobs`), batched `C1`/`C2`/`C3` GPU cadence, append-only `index.jsonl`, report-only `audit.py` | Add host-mock CUDA/arena test seams, enforce `C1`/`C2`/`C3` Colab CU cadence, track lean `benchmarks/index.jsonl` receipts with crash-safe declarative reporting, and keep report-only hygiene checks |
