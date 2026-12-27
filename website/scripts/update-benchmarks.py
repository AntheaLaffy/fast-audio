#!/usr/bin/env python3
"""Refresh the website's latest benchmark receipts and SQLite insights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from measurement_db import connect, initialize, latest, sync

ROOT = Path(__file__).resolve().parents[2]
SOURCE_MAP = ROOT / "website/benchmark-sources.json"
OUTPUT = ROOT / "website/src/data/benchmarkReceipts.json"
GENERATOR_VERSION = 2

KIND_MAP = {
    "op": "operator",
    "operator": "operator",
    "train": "training",
    "training": "training",
    "inference": "inference",
    "sdpa": "sdpa",
    "tape": "training",
    "ceiling": "calibration",
    "calibration": "calibration",
}

MODE_MAP = {
    "eager": "eager",
    "pytorch eager": "eager",
    "pytorch fp16 eager": "eager",
    "pytorch best · eager": "eager",
    "inductor": "compile",
    "pytorch inductor": "compile",
    "pytorch compile": "compile",
    "pytorch best · inductor": "compile",
    "compile": "compile",
    "cudagraph": "cudagraph",
    "pytorch cuda graph": "cudagraph",
    "pytorch best · cudagraph": "cudagraph",
    "eager-cuda-graph": "cudagraph",
    "compile+cudagraph": "compile+cudagraph",
    "pytorch compile + cuda graph": "compile+cudagraph",
    "pytorch best · compiled_cudagraph": "compile+cudagraph",
    "flash": "flash",
    "pytorch flash": "flash",
    "cudnn": "cudnn",
    "pytorch cudnn": "cudnn",
    "eager (fused adamw)": "eager+fused_adamw",
    "eager+fused_adamw": "eager+fused_adamw",
    "inductor (functional adamw)": "compile+functional_adamw",
    "compile+functional_adamw": "compile+functional_adamw",
    "pytorch amp bf16": "amp",
    "pytorch amp fp16": "amp",
    "pytorch bf16": "baseline",
    "pytorch fp16": "baseline",
    "pytorch best": "best",
}


def number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"expected numeric {field}, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"expected finite {field}, got {value!r}")
    return parsed


def optional_number(value: Any) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"receipt root must be an object: {path.relative_to(ROOT)}")
    return value


def normalize_kind(raw: str) -> str:
    return KIND_MAP.get(raw.strip().lower(), raw.strip().lower())


def normalize_comparison(comp: dict[str, Any]) -> tuple[str, str, str]:
    """Return (clean_mode, clean_precision, display_label) without mutating raw receipts."""
    raw_mode = str(comp.get("mode", "")).strip()
    raw_prec = str(comp.get("precision", "")).strip()
    key = raw_mode.lower()

    mode = MODE_MAP.get(key)
    if mode is None:
        stripped = re.sub(r"^pytorch\s+", "", raw_mode, flags=re.IGNORECASE).strip()
        mode = stripped.lower() if stripped else raw_mode.lower()

    prec = raw_prec.lower()
    if prec in ("", "as-recorded"):
        if "amp bf16" in key:
            prec = "amp_bf16"
        elif "amp fp16" in key:
            prec = "amp_fp16"
        elif "bf16" in key:
            prec = "bf16"
        elif "fp16" in key:
            prec = "fp16"
        elif "complex64" in key:
            prec = "complex64"
        else:
            prec = "as-recorded"

    is_legacy_best = key.startswith("pytorch best")
    label_mode = f"best · {mode}" if is_legacy_best and mode != "best" else mode
    label = label_mode if prec == "as-recorded" else f"{label_mode} · {prec}"
    return mode, prec, label


def extract_diagnostics(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    mapping = {
        "fast_audio_p95": "p95Us",
        "fast_audio_p99": "p99Us",
        "throughput_gbps": "gbps",
        "throughput_tflops": "tflops",
        "workspace_bytes": "workspaceBytes",
        "tracked_bytes": "trackedBytes",
    }
    for src_key, dst_key in mapping.items():
        metric = metrics.get(src_key)
        if isinstance(metric, dict):
            val = optional_number(metric.get("value"))
            if val is not None:
                out[dst_key] = val
    return out


def parse_receipt_v1(
    spec: dict[str, Any] | None,
    data: dict[str, Any],
    *,
    require_publishable: bool = True,
) -> dict[str, Any]:
    """Convert the stable publication contract to the website's display model."""
    required = (
        "schema_version", "id", "run_id", "measured_at", "status", "publishable",
        "commit", "protocol_id", "stratum", "boundary", "source", "source_sha256",
        "metrics", "cases",
    )
    missing = [key for key in required if key not in data]
    if missing or data["schema_version"] != 1:
        raise ValueError(f"invalid receipt-v1 fields/version: missing={missing}")
    if spec is not None and data["id"] != spec["id"]:
        raise ValueError(f"receipt id {data['id']!r} does not match registry id {spec['id']!r}")
    if require_publishable and (data["status"] != "current" or data["publishable"] is not True):
        raise ValueError("receipt is not a publishable current result")
    measured_at = data["measured_at"]
    if not isinstance(measured_at, str) or datetime.fromisoformat(measured_at.replace("Z", "+00:00")).utcoffset() is None:
        raise ValueError("measured_at must be an RFC 3339 timestamp with timezone")
    source = Path(data["source"])
    if source.is_absolute() or ".." in source.parts:
        raise ValueError("source must be a repository-relative path")
    if not re.fullmatch(r"[a-f0-9]{64}", data["source_sha256"]):
        raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
    context = data.get("context", {})
    if require_publishable and context.get("source_retained", True) and (
        not (ROOT / source).is_file() or hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != data["source_sha256"]
    ):
        raise ValueError("raw source is missing or its SHA-256 does not match")

    published_cases = []
    calibrations = []
    for item in data["cases"]:
        metrics = item["metrics"]
        fast = metrics.get("fast_audio")
        if fast is None or fast["value"] is None:
            continue
        fast_val = number(fast["value"], f"{item['id']}.fast_audio")
        if fast_val <= 0:
            continue
        kind = normalize_kind(item["kind"])
        role = fast.get("role", "outcome")
        diag = extract_diagnostics(metrics)

        if role == "calibration" or kind == "calibration":
            calibrations.append({
                "name": item["id"],
                "fastAudioUs": fast_val,
                **diag,
            })
            continue

        if require_publishable and fast["publish"] is not True:
            continue

        modes = []
        for comp in item["comparisons"]:
            if require_publishable and comp["publish"] is not True:
                continue
            if comp["unit"] != fast["unit"]:
                raise ValueError(f"{item['id']}: comparator unit differs from fast_audio")
            other_us = number(comp["latency"], f"{item['id']}.latency")
            mode, prec, label = normalize_comparison(comp)
            modes.append({
                "mode": label,
                "rawMode": comp["mode"],
                "cleanMode": mode,
                "precision": prec,
                "otherUs": other_us,
                "speedup": other_us / fast_val,
                "isSyntheticBest": str(comp["mode"]).lower().startswith("pytorch best"),
            })
        if modes:
            row: dict[str, Any] = {
                "name": item["id"],
                "kind": kind,
                "fastAudioUs": fast_val,
                "comparisons": modes,
            }
            if diag:
                row["diagnostics"] = diag
            published_cases.append(row)

    ceiling_gbps = optional_number(context.get("measured_ceiling_gbps"))
    if ceiling_gbps is None:
        for cal in calibrations:
            if "gbps" in cal:
                ceiling_gbps = cal["gbps"]
                break

    suite_name = spec["suite"] if spec is not None else str(context.get("suite") or data["id"])
    return {
        "id": data["id"],
        "suite": suite_name,
        "device": data["stratum"],
        "scope": data["boundary"],
        "comparisonLabel": "Comparator",
        "status": data["status"],
        "publishable": bool(data["publishable"]),
        "measuredAt": measured_at[:10],
        "measuredAtIso": measured_at,
        "dateBasis": "legacy recorded date (day precision)" if context.get("timestamp_precision") == "date" else "receipt measured_at (UTC)",
        "torchVersion": context.get("torch_version"),
        "cudaVersion": context.get("cuda_version"),
        "cudnnVersion": context.get("cudnn_version"),
        "arch": context.get("arch"),
        "threads": context.get("threads"),
        "blocks": context.get("blocks"),
        "warmup": context.get("warmup"),
        "iters": context.get("iters"),
        "parityPassed": context.get("parity_passed"),
        "ceilingGbps": ceiling_gbps,
        "source": source.as_posix(),
        "sourceSha256": data["source_sha256"],
        "sourceRetained": context.get("source_retained", True),
        "commit": data["commit"],
        "protocolId": data["protocol_id"],
        "runId": data["run_id"],
        "cases": published_cases,
        **({"calibrations": calibrations} if calibrations else {}),
    }


def extract_history(db: sqlite3.Connection, latest_receipts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Build compact prior-run deltas for publishable suites with >=2 eligible runs."""
    latest_run_ids = {r["id"]: r["runId"] for r in latest_receipts}
    history: dict[str, list[dict[str, Any]]] = {}
    for receipt_id, latest_run_id in latest_run_ids.items():
        rows = db.execute(
            """SELECT run_id, measured_at, commit_id, document_json
               FROM runs
               WHERE receipt_id=? AND status='current' AND publishable=1 AND run_id!=?
               ORDER BY measured_at DESC, run_id DESC""",
            (receipt_id, latest_run_id),
        ).fetchall()
        if not rows:
            continue
        entries = []
        for row in rows:
            doc = json.loads(row["document_json"])
            cases_map: dict[str, dict[str, Any]] = {}
            for item in doc.get("cases", []):
                fast = item["metrics"].get("fast_audio")
                if not fast or fast.get("role") == "calibration" or fast.get("publish") is not True:
                    continue
                fv = optional_number(fast.get("value"))
                if fv is None or fv <= 0:
                    continue
                pubs = [
                    optional_number(c.get("latency"))
                    for c in item.get("comparisons", [])
                    if c.get("publish") is True and optional_number(c.get("latency")) is not None
                ]
                if not pubs:
                    continue
                strongest = min(pubs)
                cases_map[item["id"]] = {
                    "fastAudioUs": fv,
                    "strongestUs": strongest,
                    "speedup": strongest / fv,
                }
            if cases_map:
                entries.append({
                    "runId": row["run_id"],
                    "measuredAt": row["measured_at"][:10],
                    "commit": row["commit_id"],
                    "cases": cases_map,
                })
        if entries:
            history[receipt_id] = entries
    return history


def extract_archived(db: sqlite3.Connection, active_ids: set[str]) -> list[dict[str, Any]]:
    """Collect superseded hardware receipts and non-publishable reference baselines."""
    rows = db.execute(
        """SELECT receipt_id, run_id, measured_at, status, publishable, document_json
           FROM (
               SELECT r.*,
                      ROW_NUMBER() OVER (
                          PARTITION BY r.receipt_id
                          ORDER BY r.measured_at DESC, r.run_id DESC, r.run_pk DESC
                      ) AS rn
               FROM runs r
           )
           WHERE rn = 1
           ORDER BY receipt_id, measured_at DESC"""
    ).fetchall()
    archived = []
    for row in rows:
        if row["receipt_id"] in active_ids:
            continue
        doc = json.loads(row["document_json"])
        parsed = parse_receipt_v1(None, doc, require_publishable=False)
        archived.append(parsed)
    return archived


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-before", help="skip receipt dates on or before this YYYY-MM-DD date")
    parser.add_argument("--exclude-file", action="append", default=[], help="skip a repository-relative source JSON path; repeatable")
    parser.add_argument("--check", action="store_true", help="report changed output without writing it")
    args = parser.parse_args()
    cutoff = date.fromisoformat(args.exclude_before) if args.exclude_before else None
    excluded = {Path(name).as_posix() for name in args.exclude_file}
    config = load_json(SOURCE_MAP)
    specs = {item["id"]: item for item in config["sources"]}
    database = Path(os.getenv("FA_MEASUREMENT_DB", ROOT / "benchmarks/measurements.sqlite3"))
    with connect(database) as db:
        initialize(db)
        # Sync every versioned receipt directory so superseded and reference runs stay queryable.
        imported = sync(db, ["benchmarks/receipts/v1/*/*.json"])
        records = latest(db, list(specs), cutoff.isoformat() if cutoff else None, excluded)
        records_by_id = {record["id"]: record for record in records}
        missing = sorted(set(specs) - set(records_by_id))
        if missing:
            print("Benchmark refresh stopped. No eligible database receipt for " + ", ".join(missing), file=sys.stderr)
            return 1
        receipts = [parse_receipt_v1(specs[record["id"]], record) for record in records]
        history = extract_history(db, receipts)
        archived = extract_archived(db, set(specs))

    output = {
        "generatorVersion": GENERATOR_VERSION,
        "receipts": receipts,
        "history": history,
        "archived": archived,
    }
    encoded = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    changed = encoded != current
    print(
        f"Imported {imported} new receipts; exported {len(receipts)} latest, "
        f"{sum(len(v) for v in history.values())} historical, and {len(archived)} archived/reference receipts."
    )
    if args.check:
        print("Generated data is current." if not changed else f"Generated data needs refresh: {OUTPUT.relative_to(ROOT)}")
        return 1 if changed else 0
    if changed:
        OUTPUT.write_text(encoded, encoding="utf-8")
        print(f"Updated {OUTPUT.relative_to(ROOT)}")
    else:
        print("No data changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
