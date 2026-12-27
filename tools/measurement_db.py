#!/usr/bin/env python3
"""Transactional SQLite store and read-only query CLI for benchmark receipts."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path(__file__).with_name("measurement-schema-v1.sql")
V2_SCHEMA = Path(__file__).with_name("measurement-schema-v2.sql")
V3_SCHEMA = Path(__file__).with_name("measurement-schema-v3.sql")
DEFAULT_DB = ROOT / "benchmarks/measurements.sqlite3"


def connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = f"file:{path.resolve()}?mode=ro" if read_only else str(path)
    db = sqlite3.connect(target, uri=read_only, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA busy_timeout = 30000")
    return db


def initialize(db: sqlite3.Connection) -> None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > 3:
        raise RuntimeError(f"unsupported measurement database version {version}")
    if version == 0:
        db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA.read_text(encoding="utf-8") + "\nPRAGMA user_version = 1;\nCOMMIT;")
        version = 1
    if version == 1:
        db.executescript("BEGIN IMMEDIATE;\n" + V2_SCHEMA.read_text(encoding="utf-8") + "\nPRAGMA user_version = 2;\nCOMMIT;")
        version = 2
    if version == 2:
        db.executescript("BEGIN IMMEDIATE;\n" + V3_SCHEMA.read_text(encoding="utf-8") + "\nPRAGMA user_version = 3;\nCOMMIT;")


def _validate(receipt: dict[str, Any]) -> None:
    required = ("schema_version", "id", "run_id", "measured_at", "status", "publishable",
                "commit", "protocol_id", "stratum", "boundary", "source", "source_sha256",
                "context", "metrics", "cases")
    missing = [key for key in required if key not in receipt]
    if missing or receipt["schema_version"] != 1:
        raise ValueError(f"invalid benchmark receipt v1 fields/version, missing={missing}")
    timestamp = receipt["measured_at"]
    if not isinstance(timestamp, str) or datetime.fromisoformat(timestamp.replace("Z", "+00:00")).utcoffset() is None:
        raise ValueError("measured_at must be a timezone-aware RFC 3339 timestamp")
    if receipt["status"] not in ("current", "superseded", "void", "unscored"):
        raise ValueError(f"invalid receipt status {receipt['status']!r}")
    for case in receipt["cases"]:
        for metric in case["metrics"].values():
            if metric["role"] not in ("outcome", "diagnostic", "calibration"):
                raise ValueError(f"invalid metric role {metric['role']!r}")


def ingest(db: sqlite3.Connection, receipt: dict[str, Any]) -> bool:
    """Insert one receipt atomically. Re-ingest is idempotent by stable run identity."""
    _validate(receipt)
    document = json.dumps(receipt, ensure_ascii=False, allow_nan=False, sort_keys=True)
    with db:
        old = db.execute("SELECT run_pk, document_json FROM runs WHERE receipt_id=? AND run_id=?",
                         (receipt["id"], receipt["run_id"])).fetchone()
        if old:
            if old["document_json"] != document:
                raise ValueError(f"receipt identity was reused with changed content: {receipt['id']}/{receipt['run_id']}")
            return False
        cursor = db.execute(
            """INSERT INTO runs (receipt_id, run_id, measured_at, status, publishable, commit_id,
               protocol_id, stratum, boundary, source, source_sha256, context_json, document_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (receipt["id"], receipt["run_id"], receipt["measured_at"], receipt["status"],
             int(receipt["publishable"]), receipt["commit"], receipt["protocol_id"],
             receipt["stratum"], receipt["boundary"], receipt["source"], receipt["source_sha256"],
             json.dumps(receipt["context"], ensure_ascii=False, allow_nan=False), document))
        run_pk = cursor.lastrowid
        for metric_id, metric in receipt["metrics"].items():
            db.execute("INSERT INTO metrics VALUES (?, '', ?, ?, ?, ?, ?)",
                       (run_pk, metric_id, metric["unit"], metric["value"], metric["role"], int(metric["publish"])))
        for case in receipt["cases"]:
            db.execute("INSERT INTO cases VALUES (?, ?, ?)", (run_pk, case["id"], case["kind"]))
            for metric_id, metric in case["metrics"].items():
                db.execute("INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (run_pk, case["id"], metric_id, metric["unit"], metric["value"],
                            metric["role"], int(metric["publish"])))
            for position, comparison in enumerate(case["comparisons"]):
                db.execute("INSERT INTO comparisons VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (run_pk, case["id"], position, comparison["framework"], comparison["mode"],
                            comparison["precision"], comparison["latency"], comparison["unit"],
                            int(comparison["publish"])))
    return True


def sync(db: sqlite3.Connection, patterns: list[str] | None = None) -> int:
    patterns = patterns or ["benchmarks/receipts/v1/*/*.json"]
    paths = sorted({path for pattern in patterns for path in ROOT.glob(pattern) if path.is_file()})
    count = 0
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            count += ingest(db, json.load(stream))
    return count


def latest(db: sqlite3.Connection, receipt_ids: list[str] | None = None,
           after: str | None = None, excluded_paths: set[str] | None = None) -> list[dict[str, Any]]:
    filters = ["status='current'", "publishable=1"]
    params: list[Any] = []
    if receipt_ids:
        filters.append("receipt_id IN (" + ",".join("?" for _ in receipt_ids) + ")")
        params.extend(receipt_ids)
    if after:
        filters.append("substr(measured_at, 1, 10) > ?")
        params.append(after)
    if excluded_paths:
        placeholders = ",".join("?" for _ in excluded_paths)
        filters.append(f"source NOT IN ({placeholders}) AND ('benchmarks/receipts/v1/' || receipt_id || '/' || run_id || '.json') NOT IN ({placeholders})")
        params.extend(sorted(excluded_paths))
        params.extend(sorted(excluded_paths))
    where = " AND ".join(filters)
    rows = db.execute(f"""SELECT receipt_id, measured_at, run_id, document_json
        FROM runs WHERE {where} ORDER BY receipt_id, measured_at DESC, run_id DESC""", params).fetchall()
    by_id: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        values = by_id.setdefault(row["receipt_id"], [])
        if values and values[0]["measured_at"] != row["measured_at"]:
            continue
        values.append(row)
    duplicate = [key for key, values in by_id.items() if len(values) > 1]
    if duplicate:
        raise ValueError("ambiguous latest receipt timestamp for " + ", ".join(duplicate))
    return [json.loads(rows[0]["document_json"]) for rows in by_id.values()]


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path(os.getenv("FA_MEASUREMENT_DB", DEFAULT_DB)))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sync", help="ingest versioned receipt JSON into SQLite")
    sub.add_parser("latest", help="print the newest eligible current receipt per suite/stratum")
    audit = sub.add_parser("audit", help="list all latest cases below the 0.95x regression floor")
    audit.add_argument("--publishable-only", action="store_true", help="restrict to publishable receipts")
    sub.add_parser("summary", help="summarize latest pass/fail counts and min speedup per receipt_id")
    query = sub.add_parser("sql", help="run a read-only SQL query")
    query.add_argument("statement")
    args = parser.parse_args()
    if args.command == "sql":
        with connect(args.database, read_only=True) as db:
            cursor = db.execute(args.statement)
            if cursor.description is None:
                raise ValueError("read-only SQL query must return rows")
            print(json.dumps([dict(row) for row in cursor.fetchall()], ensure_ascii=False, indent=2))
        return 0
    with connect(args.database) as db:
        initialize(db)
        if args.command == "sync":
            print(f"Ingested {sync(db)} new receipts")
        elif args.command == "audit":
            where = "WHERE publishable = 1" if args.publishable_only else ""
            rows = db.execute(f"SELECT * FROM regression_debt {where}").fetchall()
            print(json.dumps([dict(row) for row in rows], ensure_ascii=False, indent=2))
        elif args.command == "summary":
            rows = db.execute(
                """SELECT receipt_id, stratum, publishable, measured_at, commit_id,
                          role, min_speedup, meets_floor
                   FROM latest_case_summary
                   ORDER BY receipt_id, case_id"""
            ).fetchall()
            grouped: dict[tuple[Any, ...], list[sqlite3.Row]] = {}
            for row in rows:
                key = (row["receipt_id"], row["stratum"], row["publishable"],
                       row["measured_at"], row["commit_id"])
                grouped.setdefault(key, []).append(row)
            out = []
            for (rid, stratum, pub, ts, commit), items in grouped.items():
                outcome = [r["min_speedup"] for r in items if r["role"] == "outcome" and r["min_speedup"] > 0]
                gm = math.exp(sum(math.log(v) for v in outcome) / len(outcome)) if outcome else None
                out.append({
                    "receipt_id": rid,
                    "stratum": stratum,
                    "publishable": pub,
                    "measured_at": ts,
                    "commit_id": commit,
                    "n_cases": len(items),
                    "n_pass": sum(r["meets_floor"] for r in items),
                    "n_fail": sum(1 - r["meets_floor"] for r in items),
                    "worst_speedup": round(min(r["min_speedup"] for r in items), 4),
                    "geomean_speedup": round(gm, 4) if gm is not None else None,
                })
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(latest(db), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
