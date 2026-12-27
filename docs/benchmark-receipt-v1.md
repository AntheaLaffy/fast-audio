# Benchmark publication receipt v1

## Purpose

Measurement workers keep their complete raw output and recovery artifacts. At the end
of a successful collection, the producer writes one compact `receipt.json` beside the
raw report. This publication receipt is the stable interface between measurement and
the website. The website does not parse worker-specific reports.

The JSON Schema is [`../benchmarks/protocols/benchmark-receipt-v1.schema.json`](../benchmarks/protocols/benchmark-receipt-v1.schema.json).

## Contract

- `schema_version` is `1`. A breaking field or semantic change requires a new schema
  version and reader support.
- `id` identifies one logical suite and hardware stratum, for example
  `b2-indexing/l4`. Keep it stable across runs.
- `run_id` uniquely identifies the collection. `measured_at` is an RFC 3339 UTC
  timestamp emitted by the collector, never inferred from a directory name.
- `status` is `current`, `superseded`, `void`, or `unscored`. Only `current` receipts
  with `publishable: true` can become the website's latest value. OOM and aborted runs
  are `unscored`, with no fabricated zero metrics.
- `commit`, `protocol_id`, `stratum`, `boundary`, `source`, and `source_sha256` identify
  what was run. `source` is a repository-relative path and `source_sha256` is its
  original content digest. `context.source_retained` records whether the source file is
  still present. New measurements should retain raw evidence. The historical migration
  may set it to `false` when raw archives are intentionally retired.
- `metrics` is a named map. Each row declares `unit`, `value`, `role`, and `publish`.
  Producers mark only user-relevant outcome metrics as publishable. Setup time, debug
  counters, profiler values, and calibration rows can remain in raw data or appear as
  `publish: false` diagnostics. Do not infer relevance from metric names.
- `cases` preserves case identity and per-mode observations. A comparator is explicit
  by framework, mode, precision, and latency. Derived ratios are not authoritative and
  are computed by readers from the latency pair.
- **Canonical vocabulary (DB-friendly, enforced by `tools/benchmark_receipt.py` for all new runs):**
  - `unit`: `"us"` for all latencies, `"GB/s"` for bandwidth, `"TFLOPS"` for compute, `"bytes"` for memory/workspace.
  - `kind`: `"operator"`, `"training"`, `"inference"`, `"sdpa"`, or `"calibration"`.
  - `comparisons[].framework`: `"PyTorch"` (never duplicated inside `mode`).
  - `comparisons[].mode`: real measured mode only (`"eager"`, `"compile"`, `"cudagraph"`, `"compile+cudagraph"`, `"flash"`, `"cudnn"`, `"eager+fused_adamw"`, `"compile+functional_adamw"`). Never emit synthetic `"best"` pseudo-modes; readers and SQL views compute `MIN(latency)` directly.
  - `comparisons[].precision`: `"f32"`, `"bf16"`, `"fp16"`, `"amp_bf16"`, `"amp_fp16"`, `"complex64"`, or `"copy"`.
  - Optional case diagnostic metrics (`role: "diagnostic"`, `publish: false`): `fast_audio_p95` (`us`), `fast_audio_p99` (`us`), `throughput_gbps` (`GB/s`), `throughput_tflops` (`TFLOPS`), `workspace_bytes` (`bytes`), `tracked_bytes` (`bytes`).
- `context` holds optional reproducibility metadata such as `suite`, `device_class`,
  `torch_version`, `cuda_version`, `cudnn_version`, `arch`, `threads`, `blocks`,
  `warmup`, `iters`, `parity_passed`, and `source_retained`. It must not duplicate values
  needed for latest selection or metric filtering.

## Latest selection and presentation

The source registry lists stable receipt IDs and globs for canonical receipts. For each
ID, the website validates matching receipts, keeps publishable `current` records, and
selects the greatest `measured_at`. Two eligible receipts with the same ID and timestamp
are an error, since the producer must make `run_id` and timestamp unambiguous. A newer
`unscored`, `void`, or `superseded` receipt never masks the latest scored current value.

The website renders only metrics with `publish: true` and case comparisons whose
`publish` flag is true. It retains a link to the raw source and displays the receipt
timestamp, commit, protocol, and hardware stratum. CSV exports use the same filtered
rows. Excluded values remain available in the raw evidence and are not silently
discarded by measurement.

## Producer and consumer rollout

1. Measurement collectors emit `receipt.json` only after their existing correctness,
   repeatability, and artifact-seal gates pass. Existing worker JSON remains unchanged.
2. The web source registry adds a `receipt-v1` entry for that ID and raw receipt glob.
3. During migration, the existing suite-specific parsers remain legacy adapters. Once
   every registered source has a canonical receipt, remove those adapters and require
   the schema for all publication data.

## SQLite store

`tools/measurement_db.py` stores receipts in the tracked SQLite database
`benchmarks/measurements.sqlite3`. SQL migrations live in
`tools/measurement-schema-vN.sql` and the active migration is recorded with
`PRAGMA user_version` (currently `3`). Each run,
case, metric and comparator is queryable as rows, while the complete receipt document
is retained for lossless reconstruction. Schema v2 provides `published_comparisons`, and
schema v3 adds `latest_runs`, `latest_comparisons`, `latest_case_summary` (pivoting
`fast_audio`, `p95`, `p99`, bandwidth/TFLOPS, memory, strongest comparator, and
`min_speedup`/`meets_floor`), and `regression_debt` (all active `< 0.95x` cases).
Inserts are transactional and idempotent by
`(id, run_id)`. Reusing that identity with changed content is an error.

The database file is tracked by Git so measurements and queryable rows travel with the
project. Versioned receipt JSON remains the portable seed and audit format. The static
website imports those receipts into SQLite during its build, then emits JSON for
deployment. No database service is required at runtime. Producers write both the
receipt snapshot and the database row, so the database can be rebuilt after a checkout
or local database removal.

Useful commands include

```sh
python3 tools/measurement_db.py sync
python3 tools/measurement_db.py summary
python3 tools/measurement_db.py audit
python3 tools/measurement_db.py latest
python3 tools/measurement_db.py sql "SELECT receipt_id, stratum, case_id, fast_audio_us, strongest_mode, strongest_precision, strongest_comparator_us, min_speedup FROM latest_case_summary ORDER BY receipt_id, min_speedup ASC"
```

The SQL command opens the database read-only. Use SQL aggregates for comparisons and
trends, and keep selection logic explicit about status, publication flags, units,
precision, and hardware stratum.

This protocol standardizes publication and discovery. It does not change the benchmark
acceptance rules, regression floor, or numerical tolerances. Historical raw evidence
retired during migration cannot be reconstructed from its compact publication receipt.
