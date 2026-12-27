Project documentation is written in English. `target.md` records the user's long-term
objective; `docs/roadmap.md` tracks implementation and verification milestones.

## CODEMAP Navigation Protocol

Mode: maintenance. Start navigation at `CODEMAP.md`.

- Match Task Guide first; Target is the initial read set. Also Check requires task relevance,
  evidence from target code, or public-contract impact.
- Without a match, descend through matching Domain routes and local Task Guides. Expand
  maintenance reads for a concrete reason. Verify stale paths and ranges against source.
- Read imports for a needed interface contract and consumers for public signature, return,
  or semantics changes. Batch independent targeted reads; filter large result sets first.
- For files over 1000 lines, use companion `.analysis.md` Feature Index ranges, with
  Logical Sections as fallback.
- Evaluate additions, deletions, and modifications. Update affected canonical entries,
  parent routes, exports and ranges. Every included file/directory has one local owner;
  excluded/boundary-only interiors follow the root Scope and Exclusions.
- Retire superseded paths after checking real consumers and replacements. Retain
  compatibility only for a current contract with a checkable removal condition.
- Keep verification evidence separate from navigation/maintenance fingerprints. Report
  incomplete verification explicitly. Learning mode keeps source read-only.

## Remote GPU, Colab CLI, and Hardware Isolation Protocol

- **Dedicated SSH GPU host (`ssh root@aigate`, optional first-class GPU stratum):**
  - Available when online as a high-throughput NVIDIA GPU host (**RTX 3090 24 GiB `sm_86`**
    or **RTX 4090 24 GiB `sm_89`**, depending on active lease; native BF16 Tensor Core, 14 CPU
    cores, 60–90 GiB RAM, 60 GiB overlay disk, CUDA 13.0, cuDNN 9.14, `g++-13`,
    `compute-sanitizer`, `ncu`, Python at `/root/miniconda3/bin/python`, build with
    `CUDA_ARCH=86` or `CUDA_ARCH=89` and `CUDA_HOST_CXX=g++-13`).
  - Operational guardrails on `aigate`: never fill the 60 GiB system/data disk or exceed
    host RAM (clean temporary archives/logs proactively); run long-running commands under
    `setsid nohup ... > output.log 2>&1 &`; enable network acceleration when downloading
    toolchains/packages via `source /etc/waas-script/proxy.sh` (per-shell) and disable via
    `source /etc/waas-script/unset_proxy.sh`.
  - Use `aigate` for fast multi-core GPU builds, iterative Ampere/Ada BF16 kernel tuning,
    `ncu` hardware-counter profiling, and as a fallback/parallel GPU stratum whenever Colab
    `L4` capacity is unavailable (`HTTP 503`). Probe connectivity (`ssh -o ConnectTimeout=5
    root@aigate`) before dispatching; keep per-stratum receipts distinct (`rtx4090` vs
    `rtx3090`/`l4`/`t4`).
- **Google Colab (`colab` CLI):**
  - Use `colab new`, `colab drivemount`, `colab ssh -s <name> -- <cmd>`, `colab upload`,
    `colab download`, and `colab stop` for cloud CPU and Colab GPU execution.
  - Enforce strict instance separation to conserve Compute Units: rent a CPU instance
    (`colab new -s fa-cpu [--high-mem]`) for CPU builds, tests, benchmarks, and Drive cache
    preparation; rent a GPU instance (`colab new -s fa-gpu --gpu <T4|L4|A100|G4>`) strictly
    for GPU builds, GPU tests, and GPU benchmarks. Never run CPU workflows on a GPU instance.
  - Mount Google Drive (`/content/drive`) and maintain a persistent copy of the source
    archive, vendored Cargo crates, and cached toolchain under
    `/content/drive/MyDrive/fast-audio-colab` to accelerate cross-session I/O, while
    compiling and running hot workloads on local ephemeral disk (`/content/fast-audio`).
    Stop active sessions (`colab stop -s <name>`) immediately after syncing artifacts.
    See `docs/colab-hardware-evaluation.md`.

## Performance Regression Line & Dependency-Exemption Protocol

- **Per-Case Hard Floor (`>= 0.95x`, max 5% regression):** Every individual benchmark case
  on every target hardware stratum (CPU and GPU) must achieve at least **`0.95x`** against
  the **strongest compatible PyTorch mode** (`Eager`, `torch.compile`/`Inductor`,
  `CUDA Graph`, and matched `autocast`/`bf16`/`fp16` precision). Never hide or average away
  losing cases behind geometric means or weaker comparators (e.g., citing only vs Eager when
  Inductor or CUDA Graph loses).
- **Mandatory Zero-Unexempted-Regression Closeout Gate:** No ticket may close while any
  benchmark case on any tested stratum remains `< 0.95x` without an approved dependency
  exemption. Audit every `< 0.95x` entry directly from raw JSON receipts (both speedup fields
  and raw latency pairs) and resolve it before closing the ticket.
- **Strict Dependency-Exemption Rule:** A `< 0.95x` case may be exempted **only** when it
  is a **higher-level composite/model benchmark** that genuinely depends on an unbuilt
  lower-level/runtime capability (for example, the legacy fixed-graph GTCRN full-model
  inference benchmark awaiting `B4` fused small-hidden GRU and `C6` `FrozenInferencePlan`
  lowering). **Never exempt a lower-level primitive behind a later phase:** lower-level
  operators are dependencies *of* later phases, not blocked *by* them. Convenience, incomplete
  kernel tuning, or unwired existing fusion infrastructure is never a valid exemption.
- **Required Tagging & Closure Tracking:** Every exempted case MUST carry the explicit tag
  `[EXEMPT: blocked by <Ticket-ID> — <concrete technical reason>]` in both its
  `docs/progress.md` receipt and the **Regression Debt & Exemption Ledger** in
  `docs/plan-phases-a-d.md`. When `<Ticket-ID>` closes, it MUST re-measure and clear every
  case exempted against it to `>= 0.95x`.


# AGENT.md — Pragmatic Engineering & Anti-Defensive Coding Rules

Write direct, lean, production-focused code. Avoid defensive bloat, speculative abstractions, and unnecessary boilerplate.

## 1. Validate Only at True Trust Boundaries
- **Handle external inputs carefully**: Validate and handle errors at system boundaries—network I/O, disk/database reads, user input, config files, and FFI.
- **Trust internal contracts**: Once data is inside the application, trust the type system and caller invariants. Do not re-validate arguments, re-check non-null values, or sanitize data repeatedly across internal functions.

## 2. No Redundant Checks, Assertions, or Fake Fallbacks
- Do not litter internal logic with redundant `assert` / `debug_assert`, paranoid bounds checks, or "just in case" sanity branches.
- Do not add silent fallback paths, dummy default values, or catch-all error swallowing for states that should never happen.
- Do not invent speculative recovery logic for impossible or out-of-scope edge cases.

## 3. Keep Architecture Flat and Direct
- **Avoid premature abstraction**: Do not create wrapper types, trait/interface layers, factories, builders, or manager classes unless multiple concrete implementations actually exist right now.
- **Avoid over-fragmentation**: Do not split linear, cohesive workflows into dozens of tiny single-use helper functions or deeply nested directories/modules. Clear, straightforward, longer functions are preferred over fragmented indirection.
- Prefer plain data structures and explicit control flow over clever meta-programming or generic machinery.

## 4. No Unsolicited Compatibility Shims
- Target only the project's declared platform and runtime environment.
- Do not add cross-platform guards (e.g., `#ifdef`, `#[cfg(...)]`, OS detection branches), legacy shims, polyfills, or backward-compatibility layers unless explicitly requested.

## 5. No Unsolicited Tests, Mocks, or Gates
- Do not write unit tests, integration tests, benchmarks, mock frameworks, or CI/lint gate scripts unless explicitly requested.
- When tests *are* requested, keep them strictly isolated in dedicated test directories (e.g., `tests/`)—never pollute core source files with inline test modules.

## 6. Minimal Diffs & Clean Output
- Modify only what is needed to fulfill the task. Do not refactor unrelated code, add verbose doc-comments on obvious fields/functions, or leave commented-out dead code behind.
- When requirements are ambiguous on a real behavioral choice, ask briefly rather than hedging with defensive branches for every possible interpretation.
