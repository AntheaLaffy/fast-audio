"""Standardized benchmark publication receipt v1 writer and SQLite ingestion helper.

Every paired benchmark harness in tools/ emits one normalized receipt-v1 JSON file and
atomically ingests its rows into benchmarks/measurements.sqlite3 via measurement_db.

Canonical vocabulary (database-friendly, no framework/precision/best conflation):
- unit:       "us" (latency), "GB/s" (bandwidth), "TFLOPS" (compute), "bytes" (memory)
- kind:       "operator" | "training" | "inference" | "sdpa" | "calibration"
- mode:       "eager" | "compile" | "cudagraph" | "compile+cudagraph" | "flash" | "cudnn"
              | "eager+fused_adamw" | "compile+functional_adamw"
- precision:  "f32" | "bf16" | "fp16" | "amp_bf16" | "amp_fp16" | "complex64" | "copy"
- framework:  "PyTorch"
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from measurement_db import connect, ingest, initialize

ROOT = Path(__file__).resolve().parents[1]

CANONICAL_KINDS = {
    "op": "operator",
    "operator": "operator",
    "train": "training",
    "training": "training",
    "tape": "training",
    "infer": "inference",
    "inference": "inference",
    "sdpa": "sdpa",
    "ceiling": "calibration",
    "calibration": "calibration",
}

MODE_ALIASES = {
    "eager": "eager",
    "Eager": "eager",
    "compile": "compile",
    "compiled": "compile",
    "inductor": "compile",
    "Inductor": "compile",
    "cudagraph": "cudagraph",
    "CUDA Graph": "cudagraph",
    "cuda-graph": "cudagraph",
    "compile+cg": "compile+cudagraph",
    "compile + cg": "compile+cudagraph",
    "compile + CUDA Graph": "compile+cudagraph",
    "compiled_cudagraph": "compile+cudagraph",
    "compiled-cuda-graph": "compile+cudagraph",
    "compile+cudagraph": "compile+cudagraph",
    "flash": "flash",
    "Flash": "flash",
    "cudnn": "cudnn",
    "cuDNN": "cudnn",
    "Eager (fused AdamW)": "eager+fused_adamw",
    "Inductor (functional AdamW)": "compile+functional_adamw",
}

PRECISION_ALIASES = {
    "f32": "f32",
    "fp32": "f32",
    "strict FP32": "f32",
    "bf16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "AMP bf16": "amp_bf16",
    "amp_bf16": "amp_bf16",
    "AMP fp16": "amp_fp16",
    "amp_fp16": "amp_fp16",
    "complex64": "complex64",
    "copy": "copy",
}


def canonical_kind(raw: str) -> str:
    return CANONICAL_KINDS.get(raw, raw)


def canonical_mode(raw: str) -> str:
    if raw in MODE_ALIASES:
        return MODE_ALIASES[raw]
    norm = raw.strip().lower().replace(" ", "")
    if norm in ("compile+cg", "compile+cudagraph", "inductor+cg", "inductor+cudagraph"):
        return "compile+cudagraph"
    if norm in ("cg", "cudagraph"):
        return "cudagraph"
    if norm in ("inductor", "compile", "compiled"):
        return "compile"
    if norm == "eager":
        return "eager"
    return raw.strip()


def canonical_precision(raw: str) -> str:
    return PRECISION_ALIASES.get(raw, raw.strip().lower())


def _detect_commit() -> str:
    env_commit = os.getenv("FA_COMMIT")
    if env_commit:
        return env_commit
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) != 0
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unrecorded"


def _finite_pos(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
        return float(val)
    return None


def _finite_nonneg(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
        return float(val)
    return None


def make_case(
    case_id: str,
    kind: str,
    fast_audio_us: float,
    comparisons: list[tuple[str, str, float | None]],
    *,
    p95_us: float | None = None,
    p99_us: float | None = None,
    gbps: float | None = None,
    tflops: float | None = None,
    workspace_bytes: float | None = None,
    tracked_bytes: float | None = None,
    framework: str = "PyTorch",
) -> dict[str, Any]:
    """Build one canonical receipt-v1 case with outcome latency and optional diagnostics."""
    norm_kind = canonical_kind(kind)
    is_cal = norm_kind == "calibration"
    publish = not is_cal
    fast = _finite_pos(fast_audio_us)
    if fast is None:
        raise ValueError(f"{case_id}: invalid fast_audio_us={fast_audio_us!r}")
    comp_rows = []
    seen = set()
    for raw_mode, raw_prec, raw_lat in comparisons:
        lat = _finite_pos(raw_lat)
        if lat is None:
            continue
        mode = canonical_mode(raw_mode)
        if mode == "best":
            continue
        prec = canonical_precision(raw_prec)
        key = (framework, mode, prec)
        if key in seen:
            continue
        seen.add(key)
        comp_rows.append({
            "framework": framework,
            "mode": mode,
            "precision": prec,
            "latency": lat,
            "unit": "us",
            "publish": publish,
        })
    if not comp_rows:
        raise ValueError(f"{case_id}: no valid comparator latencies")

    metrics: dict[str, dict[str, Any]] = {
        "fast_audio": {
            "unit": "us",
            "value": fast,
            "role": "calibration" if is_cal else "outcome",
            "publish": publish,
        }
    }
    for key, val, unit, allow_zero in (
        ("fast_audio_p95", p95_us, "us", False),
        ("fast_audio_p99", p99_us, "us", False),
        ("throughput_gbps", gbps, "GB/s", False),
        ("throughput_tflops", tflops, "TFLOPS", False),
        ("workspace_bytes", workspace_bytes, "bytes", True),
        ("tracked_bytes", tracked_bytes, "bytes", True),
    ):
        parsed = _finite_nonneg(val) if allow_zero else _finite_pos(val)
        if parsed is not None:
            metrics[key] = {"unit": unit, "value": parsed, "role": "diagnostic", "publish": False}
    return {"id": case_id, "kind": norm_kind, "metrics": metrics, "comparisons": comp_rows}


def store_receipt(
    receipt: dict[str, Any],
    output_directory: Path | str | None = None,
    *,
    source_parent: Path | None = None,
) -> Path:
    source = Path(receipt["source"])
    if not source.is_absolute():
        source = (source_parent / source) if source_parent is not None else (ROOT / source)
    store_v1 = os.getenv("FA_STORE_V1") == "1"
    if output_directory is not None:
        directory = Path(output_directory)
        filename = f"{receipt['run_id']}.receipt.json"
    elif receipt["publishable"] or store_v1:
        directory = ROOT / "benchmarks/receipts/v1" / receipt["id"]
        filename = f"{receipt['run_id']}.json"
    else:
        directory = source_parent if source_parent is not None else source.parent
        filename = f"{source.stem}.{receipt['run_id']}.receipt.json"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / filename
    with NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.replace(temp, dest)
        finally:
            if temp.exists():
                temp.unlink()
    database = Path(os.getenv("FA_MEASUREMENT_DB", ROOT / "benchmarks/measurements.sqlite3"))
    with connect(database) as db:
        initialize(db)
        ingest(db, receipt)
    return dest


def _resolve_identity_and_publish(suite: str, args: Any, report: dict[str, Any]):
    device = report.get("gpu") or report.get("device_label") or report.get("gpu_name") or report.get("device") or "CPU"
    if str(device).lower() in ("cuda", "cpu"):
        device = report.get("gpu") or report.get("gpu_name") or "CPU"
    identity = os.getenv("FA_RECEIPT_ID", f"{suite}-local")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", identity):
        raise ValueError(f"invalid receipt id: {identity}")
    commit = _detect_commit()
    registry = json.loads((ROOT / "website/benchmark-sources.json").read_text(encoding="utf-8"))
    spec = next((s for s in registry["sources"] if s["id"] == identity), None)
    want_publish = ("FA_RECEIPT_ID" in os.environ) and (os.getenv("FA_PUBLISHABLE", "1") != "0") and (spec is not None)
    if "FA_RECEIPT_ID" in os.environ and os.getenv("FA_PUBLISHABLE", "1") != "0":
        if spec is None and os.getenv("FA_STORE_V1") != "1":
            raise ValueError(f"unregistered receipt id: {identity} (set FA_STORE_V1=1 FA_PUBLISHABLE=0 for non-website v1 receipts)")
    if want_publish:
        env_commit = os.getenv("FA_COMMIT")
        if not re.fullmatch(r"[0-9a-f]{7,40}", env_commit or ""):
            raise ValueError("set FA_COMMIT to a clean 7-40 hex git revision for publishable receipts")
        commit = env_commit
        if getattr(args, "only", None) or getattr(args, "skip_verify", False) or getattr(args, "filter", ""):
            raise ValueError("partial or unverified runs cannot replace full published receipts")
        gpu_run = bool(report.get("gpu") or report.get("gpu_name")) or getattr(args, "device", None) == "cuda"
        registered_gpu = any(tag in spec["deviceLabel"] for tag in ("NVIDIA", "Tesla", "RTX", "A100", "L4", "T4", "G4"))
        if gpu_run != registered_gpu:
            raise ValueError(f"{identity} does not match the measured device class")
        if suite == "a5" and not gpu_run and not identity.endswith(f"-t{args.threads}"):
            raise ValueError("CPU thread count does not match the receipt id")
        device = spec["deviceLabel"]
    elif spec is not None:
        device = spec["deviceLabel"]
    boundary = spec["scope"] if spec is not None else suite
    return identity, want_publish, commit, device, boundary


def _extract_cases(suite: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    if suite == "a0":
        for row in report["benchmarks"]:
            name = row["name"]
            fa = row.get("fast_audio", {})
            kind = "training" if ("transformer" in name or "fwd-bwd" in name) else ("sdpa" if "sdpa" in name else "inference")
            pt_info = row["pytorch"]
            modes = []
            for key, mode in (("eager_us", "eager"), ("compile_us", "compile"), ("cudagraph_us", "compile+cudagraph")):
                entry = pt_info.get(key)
                if isinstance(entry, dict) and entry.get("wall_us") is not None:
                    prec = "amp_bf16" if "transformer" in name else "bf16"
                    modes.append((mode, prec, entry["wall_us"]))
            wall_lat = fa.get("wall_latency", {})
            cases.append(make_case(
                name, kind, row["fast_audio_wall_us"], modes,
                p95_us=wall_lat.get("p95_us"), p99_us=wall_lat.get("p99_us"),
                gbps=row.get("achieved_gb_per_s"), tflops=row.get("achieved_tflops"),
            ))

    elif suite == "a1":
        for row in report["cases"]:
            name = row["name"]
            if "pt_median_ms" in row:
                prec = "bf16" if "bf16" in name else ("fp16" if "f16" in name else "f32")
                modes = [("eager", prec, row["pt_median_ms"] * 1000.0)]
                kind = "operator"
            else:
                prec = "amp_bf16" if "bf16" in name else "f32"
                modes = [
                    ("eager", prec, row.get("pt_eager_ms", 0) * 1000.0 if row.get("pt_eager_ms") else None),
                    ("compile", prec, row.get("pt_compile_ms", 0) * 1000.0 if row.get("pt_compile_ms") else None),
                ]
                kind = "training"
            cases.append(make_case(
                name, kind, row["fa_median_ms"] * 1000.0, modes,
                p95_us=row["fa_p95_ms"] * 1000.0 if row.get("fa_p95_ms") else None,
                p99_us=row["fa_p99_ms"] * 1000.0 if row.get("fa_p99_ms") else None,
                gbps=row.get("fa_gbps"),
            ))

    elif suite == "a2":
        dt = canonical_precision(report.get("dtype", "bf16"))
        for row in report["cases"]:
            name = row["name"]
            is_train = "tape" in name or "ffn" in name
            prec = f"amp_{dt}" if is_train and dt in ("bf16", "fp16") else dt
            modes = [
                ("eager", prec, row["pt_eager_ms"] * 1000.0 if row.get("pt_eager_ms") else None),
                ("compile", prec, row["pt_compile_ms"] * 1000.0 if row.get("pt_compile_ms") else None),
                ("cudagraph", prec, row["pt_graph_ms"] * 1000.0 if row.get("pt_graph_ms") else None),
                ("compile+cudagraph", prec, row["pt_compile_graph_ms"] * 1000.0 if row.get("pt_compile_graph_ms") else None),
            ]
            cases.append(make_case(
                name, "training" if is_train else "operator", row["fa_median_ms"] * 1000.0, modes,
                p95_us=row["fa_p95_ms"] * 1000.0 if row.get("fa_p95_ms") else None,
                p99_us=row["fa_p99_ms"] * 1000.0 if row.get("fa_p99_ms") else None,
                gbps=row.get("fa_gbps"), tflops=row.get("fa_tflops"),
            ))

    elif suite == "a3":
        dt = canonical_precision(report.get("dtype", "bf16"))
        for row in report["cases"]:
            name = row["name"]
            cases.append(make_case(
                f"{name} · inference", "inference", row["fa_fwd_ms"] * 1000.0,
                [("cudnn", dt, row["pt_fwd_ms"] * 1000.0)],
                tflops=row.get("fwd_tflops"),
            ))
            cases.append(make_case(
                f"{name} · training", "training", row["fa_train_ms"] * 1000.0,
                [("cudnn", dt, row["pt_train_ms"] * 1000.0)],
                tflops=row.get("train_tflops"),
            ))

    elif suite == "a4":
        for row in report["cases"]:
            for task, label in (("infer", "inference"), ("train", "training")):
                modes = [
                    (mode, "bf16", row[f"pt_{key}_{task}_ms"] * 1000.0)
                    for key, mode in (("flash", "flash"), ("cudnn", "cudnn"))
                    if row.get(f"pt_{key}_{task}_ms") is not None
                ]
                if not modes and row.get(f"pt_best_{task}_ms") is not None:
                    modes.append(("eager", "bf16", row[f"pt_best_{task}_ms"] * 1000.0))
                cases.append(make_case(
                    f"{row['name']} · {label}", "sdpa", row[f"fa_{task}_ms"] * 1000.0, modes,
                    p95_us=row[f"fa_{task}_p95_ms"] * 1000.0 if row.get(f"fa_{task}_p95_ms") else None,
                    p99_us=row[f"fa_{task}_p99_ms"] * 1000.0 if row.get(f"fa_{task}_p99_ms") else None,
                    tflops=row.get(f"fa_{task}_tflops"),
                    workspace_bytes=row.get(f"{task}_ws_bytes"),
                ))
        if "typed_tape" in report:
            tape = report["typed_tape"]
            cases.append(make_case(
                "gqa_t1024_d64_causal · TypedTape", "training", tape["fa_captured_ms"] * 1000.0,
                [("cudagraph", "bf16", tape["pt_cudagraph_ms"] * 1000.0)],
                p99_us=tape["fa_captured_p99_ms"] * 1000.0 if tape.get("fa_captured_p99_ms") else None,
                workspace_bytes=tape.get("operator_ws_bytes"),
            ))

    elif suite in ("a5", "a6"):
        fields = {
            "pt_amp": "amp_bf16",
            "pt_bf16": "bf16",
            "pt_inductor": "bf16",
            "pt_eager": "amp_bf16" if report.get("gpu") else "bf16",
            "pt_amp_fp16": "amp_fp16",
            "pt_fp16": "fp16",
            "pt_fp16_eager": "fp16",
        }
        for group in ("cases", "train_cases", "op_cases"):
            for row in report.get(group, []):
                training = group == "train_cases" or "pt_amp" in row or "pt_amp_fp16" in row or "adamw" in row["name"]
                modes = []
                for key, precision in fields.items():
                    entry = row.get(key)
                    if entry and entry.get("median_us") is not None:
                        mode = entry.get("mode", "compile" if key == "pt_inductor" else "eager")
                        modes.append((mode, precision, entry["median_us"]))
                fa = row["fa"]
                cases.append(make_case(
                    row["name"], "training" if training else "operator", fa["median_us"], modes,
                    p95_us=fa.get("p95_us"), p99_us=fa.get("p99_us"),
                    gbps=row.get("fa_gb_per_s"), tflops=row.get("fa_tflops"),
                    workspace_bytes=fa.get("operator_workspace_bytes"),
                    tracked_bytes=row.get("fa_tracked_bytes"),
                ))

    elif suite in ("b1", "b2"):
        for row in report["cases" if suite == "b1" else "summary"]:
            raw_kind = row["kind"]
            precision = (
                "copy" if raw_kind == "ceiling"
                else "complex64" if suite == "b1"
                else "bf16" if "bf16" in row["name"]
                else "f32"
            )
            modes = [
                (mode, precision, row.get(f"pt_{key}_us"))
                for key, mode in (
                    ("eager", "eager"),
                    ("cg", "cudagraph"),
                    ("compile", "compile"),
                    ("compile_cg", "compile+cudagraph"),
                )
            ]
            cases.append(make_case(
                row["name"], raw_kind, row["fa_median_us"], modes,
                p95_us=row.get("fa_p95_us"), p99_us=row.get("fa_p99_us"),
                gbps=row.get("fa_gbps"),
                workspace_bytes=row.get("workspace_bytes"),
            ))

    elif suite == "foundation":
        for row in report["results"]:
            name = row["name"]
            fa = row["fast_audio"]
            pt = row.get("pytorch", {})
            kind = "training" if ("step" in name or "spectrum" in name or "wave" in name) else "operator"
            modes = [
                (mode, "f32", pt.get(key))
                for key, mode in (
                    ("eager_us", "eager"),
                    ("inductor_us", "compile"),
                    ("cudagraph_us", "cudagraph"),
                    ("eager_fused_us", "eager+fused_adamw"),
                    ("inductor_functional_us", "compile+functional_adamw"),
                )
            ]
            cases.append(make_case(name, kind, fa["wall_us"], modes))

    elif suite == "pointwise":
        for item in report.get("cases", []):
            summary = item.get("summary")
            if not summary:
                continue
            name = item["case"]["name"]
            fa_us = summary["native"]["wall_us_median"]
            modes = [
                (mode, "f32", data["wall_us_median"])
                for mode, data in summary.items()
                if mode != "native" and isinstance(data, dict) and data.get("wall_us_median") is not None
            ]
            cases.append(make_case(name, "operator", fa_us, modes))

    elif suite == "training":
        for item in report.get("cases", []):
            summary = item.get("summary")
            if not summary or "median_wall_us" not in summary:
                continue
            medians = summary["median_wall_us"]
            modes = [(mode, "f32", val) for mode, val in medians.items() if mode != "native"]
            cases.append(make_case(item["case"]["name"], "training", medians["native"], modes))

    else:
        raise ValueError(f"unsupported receipt suite: {suite}")

    return cases


def write_receipt(suite: str, args: Any, source: Path | str, report: dict[str, Any]) -> Path:
    source_path = Path(source).resolve()
    now = datetime.now(timezone.utc)
    identity, publish, commit, device, boundary = _resolve_identity_and_publish(suite, args, report)
    cases = _extract_cases(suite, report)
    if not cases:
        raise ValueError(f"{suite}: empty benchmark report")

    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    source_retained = source_path.is_relative_to(ROOT)
    gpu_run = bool(report.get("gpu") or report.get("gpu_name")) or getattr(args, "device", None) == "cuda"
    blocks = report.get("blocks")
    if isinstance(blocks, list):
        blocks = len(blocks)
    elif not isinstance(blocks, int):
        blocks = getattr(args, "blocks", None)

    parity = report.get("parity")
    parity_passed = parity.get("passed") if isinstance(parity, dict) and "passed" in parity else None

    context: dict[str, Any] = {
        "suite": suite,
        "device_class": "cuda" if gpu_run else "cpu",
        "source_retained": source_retained,
    }
    for src_key, dst_key in (
        ("torch_version", "torch_version"),
        ("pytorch", "torch_version"),
        ("cuda_version", "cuda_version"),
        ("cuda", "cuda_version"),
        ("cudnn_version", "cudnn_version"),
        ("compute_capability", "arch"),
        ("isa", "arch"),
        ("threads", "threads"),
        ("measured_ceiling_gbps", "measured_ceiling_gbps"),
        ("max_50step_rel_err", "max_50step_rel_err"),
    ):
        if report.get(src_key) is not None and dst_key not in context:
            context[dst_key] = report[src_key]
    if blocks is not None:
        context["blocks"] = blocks
    if getattr(args, "warmup", None) is not None:
        context["warmup"] = args.warmup
    if getattr(args, "iters", None) is not None:
        context["iters"] = args.iters
    if parity_passed is not None:
        context["parity_passed"] = bool(parity_passed)

    receipt = {
        "schema_version": 1,
        "id": identity,
        "run_id": run_id,
        "measured_at": now.isoformat().replace("+00:00", "Z"),
        "status": "current",
        "publishable": publish,
        "commit": commit,
        "protocol_id": f"{suite}-v1",
        "stratum": device,
        "boundary": boundary,
        "source": str(source_path.relative_to(ROOT)) if source_retained else source_path.name,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "context": context,
        "metrics": {},
        "cases": cases,
    }
    dest = store_receipt(receipt, source_parent=source_path.parent)
    print(f"Receipt: {dest}")
    return dest
