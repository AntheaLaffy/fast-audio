#!/usr/bin/env python3
"""Refresh the website's latest benchmark receipts from checked-in JSON evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from measurement_db import connect, initialize, latest, sync

ROOT = Path(__file__).resolve().parents[2]
SOURCE_MAP = ROOT / "website/benchmark-sources.json"
OUTPUT = ROOT / "website/src/data/benchmarkReceipts.json"
GENERATOR_VERSION = 1


def number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"expected numeric {field}, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"expected finite {field}, got {value!r}")
    return parsed


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"receipt root must be an object: {path.relative_to(ROOT)}")
    return value


def parse_receipt_v1(spec: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """Convert the stable publication contract to the website's display model."""
    required = ("schema_version", "id", "run_id", "measured_at", "status", "publishable",
                "commit", "protocol_id", "stratum", "boundary", "source", "source_sha256",
                "metrics", "cases")
    missing = [key for key in required if key not in data]
    if missing or data["schema_version"] != 1:
        raise ValueError(f"invalid receipt-v1 fields/version: missing={missing}")
    if data["id"] != spec["id"]:
        raise ValueError(f"receipt id {data['id']!r} does not match registry id {spec['id']!r}")
    if data["status"] != "current" or data["publishable"] is not True:
        raise ValueError("receipt is not a publishable current result")
    measured_at = data["measured_at"]
    if not isinstance(measured_at, str) or datetime.fromisoformat(measured_at.replace("Z", "+00:00")).utcoffset() is None:
        raise ValueError("measured_at must be an RFC 3339 timestamp with timezone")
    source = Path(data["source"])
    if source.is_absolute() or ".." in source.parts:
        raise ValueError("source must be a repository-relative path")
    if not re.fullmatch(r"[a-f0-9]{64}", data["source_sha256"]):
        raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
    if data.get("context", {}).get("source_retained", True) and (
        not (ROOT / source).is_file() or hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != data["source_sha256"]
    ):
        raise ValueError("raw source is missing or its SHA-256 does not match")
    published_cases = []
    for item in data["cases"]:
        fast = item["metrics"].get("fast_audio")
        if fast is None or fast["publish"] is not True or fast["value"] is None:
            continue
        modes = []
        for comp in item["comparisons"]:
            if comp["publish"] is True:
                if comp["unit"] != fast["unit"]:
                    raise ValueError(f"{item['id']}: comparator unit differs from fast_audio")
                modes.append({"mode": f"{comp['framework']} · {comp['mode']} · {comp['precision']}",
                              "otherUs": number(comp["latency"], f"{item['id']}.latency"),
                              "speedup": number(comp["latency"], f"{item['id']}.latency") / number(fast["value"], f"{item['id']}.fast_audio")})
        if modes:
            published_cases.append({"name": item["id"], "kind": item["kind"],
                                    "fastAudioUs": number(fast["value"], f"{item['id']}.fast_audio"),
                                    "comparisons": modes})
    context = data.get("context", {})
    return {
        "id": spec["id"], "suite": spec["suite"], "device": data["stratum"],
        "scope": data["boundary"], "comparisonLabel": "Comparator",
        "measuredAt": measured_at[:10],
        "dateBasis": "legacy recorded date (day precision)" if context.get("timestamp_precision") == "date" else "receipt measured_at (UTC)",
        "torchVersion": context.get("torch_version"), "cudaVersion": context.get("cuda_version"),
        "blocks": context.get("blocks"), "warmup": context.get("warmup"), "iters": context.get("iters"),
        "source": source.as_posix(), "sourceSha256": data["source_sha256"],
        "sourceRetained": context.get("source_retained", True),
        "commit": data["commit"], "protocolId": data["protocol_id"], "runId": data["run_id"],
        "cases": published_cases,
    }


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
    patterns = [item["glob"] for item in config["sources"]]
    database = Path(os.getenv("FA_MEASUREMENT_DB", ROOT / "benchmarks/measurements.sqlite3"))
    with connect(database) as db:
        initialize(db)
        imported = sync(db, patterns)
        records = latest(db, list(specs), cutoff.isoformat() if cutoff else None, excluded)
    records_by_id = {record["id"]: record for record in records}
    missing = sorted(set(specs) - set(records_by_id))
    if missing:
        print("Benchmark refresh stopped. No eligible database receipt for " + ", ".join(missing), file=sys.stderr)
        return 1
    receipts = [parse_receipt_v1(specs[record["id"]], record) for record in records]

    output = {"generatorVersion": GENERATOR_VERSION, "receipts": receipts}
    encoded = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    changed = encoded != current
    print(f"Imported {imported} new receipts and selected {len(receipts)} latest rows from SQLite.")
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
