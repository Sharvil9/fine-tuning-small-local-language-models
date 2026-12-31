"""Bounded audit of reference SQL from the internal Spider validation split.

This module never reads the frozen holdout or runs a model. It writes an
exclusive evidence file even when an integrity or execution check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from project01.sql_safety import MAX_VM_STEPS, UnsafeSQL, execute_readonly_sql


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inside(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("input path escapes its trusted source root or is not a file")
    return path


def _rank(seed: int, name: str) -> bytes:
    return hashlib.sha256(f"{seed}:{name}".encode()).digest()


def _sample(records: list[dict[str, Any]], seed: int, limit: int) -> list[dict[str, Any]]:
    """Round-robin over deterministically ordered databases and records."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["db_id"]].append(record)
    databases = sorted(groups, key=lambda db: (_rank(seed, db), db))
    for db_id in databases:
        groups[db_id].sort(key=lambda row: (_rank(seed, row["source_id"]), row["source_id"]))
    result = []
    depth = 0
    while len(result) < min(limit, len(records)):
        for db_id in databases:
            if depth < len(groups[db_id]):
                result.append(groups[db_id][depth])
                if len(result) == min(limit, len(records)):
                    break
        depth += 1
    return result


def _category(error: str) -> str:
    text = error.casefold()
    if "elapsed-time" in text:
        return "timeout"
    if "interrupted" in text:
        return "vm_budget"
    if "too big" in text or "byte limit" in text or "memory" in text:
        return "resource_limit"
    if "no such table" in text or "no such column" in text or "ambiguous column" in text:
        return "schema_or_reference_error"
    if "syntax error" in text or "should come after" in text:
        return "reference_sql_syntax"
    if "outside the analytics allowlist" in text or "not authorized" in text:
        return "safety_rejection"
    return "other_execution_error"


def audit_validation(
    prepared_dir: Path,
    source_dir: Path,
    output: Path,
    *,
    seed: int = 42,
    limit: int = 32,
    max_seconds: float = 3.0,
    total_seconds: float = 110.0,
    max_rows: int = 1000,
    max_vm_steps: int = 1000000,
    max_result_bytes: int = 1048576,
) -> dict[str, Any]:
    """Audit validation labels using pinned source bytes and bounded workers."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1500:
        raise ValueError("limit must be an integer between 1 and 1500")
    for name, value, upper in (
        ("max_rows", max_rows, 10000),
        ("max_vm_steps", max_vm_steps, MAX_VM_STEPS),
        ("max_result_bytes", max_result_bytes, 16777216),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
            raise ValueError(f"{name} must be an integer between 1 and {upper}")
    for name, value, upper in (
        ("max_seconds", max_seconds, 15),
        ("total_seconds", total_seconds, 240),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= upper
        ):
            raise ValueError(f"{name} must be finite, positive, and at most {upper}")
    prepared = prepared_dir.resolve(strict=True)
    source = source_dir.resolve(strict=True)
    output = output.absolute()
    if output.resolve().is_relative_to(prepared) or output.resolve().is_relative_to(source):
        raise ValueError("evidence output must be outside raw and prepared data directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the evidence name before checks or execution: never replace a run.
    with output.open("x", encoding="utf-8") as evidence:
        report: dict[str, Any] = {
            "kind": "internal_validation_gold_sql_audit",
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "arguments": {
                "prepared_dir": str(prepared),
                "source_dir": str(source),
                "output": str(output),
                "seed": seed,
                "limit": limit,
                "max_seconds": max_seconds,
                "total_seconds": total_seconds,
                "finalization_reserve_seconds": min(5.0, total_seconds / 2),
                "max_rows": max_rows,
                "max_vm_steps": max_vm_steps,
                "max_result_bytes": max_result_bytes,
            },
            "runtime": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "sqlite": sqlite3.sqlite_version,
                "sqlglot": importlib.metadata.version("sqlglot"),
            },
            "interpretation": "Reference SQL execution audit only; no model or quality metric.",
            "code_sha256": {
                path.name: _hash(path)
                for path in (
                    Path(__file__).resolve(),
                    Path(__file__).with_name("sql_safety.py").resolve(),
                    Path(__file__).with_name("sql_worker.py").resolve(),
                )
            },
            "status": "failed",
        }
        started = time.monotonic()
        try:
            manifest_path = _inside(prepared, "manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validation_path = _inside(prepared, "training", "valid.jsonl")
            training_root = (prepared / "training").resolve(strict=True)
            if not training_root.is_relative_to(prepared) or not validation_path.is_relative_to(
                training_root
            ):
                raise ValueError("validation path escapes the training directory")
            validation_hash = _hash(validation_path)
            if validation_hash != manifest["output_sha256"]["training/valid.jsonl"]:
                raise ValueError("validation data hash mismatch")
            source_hashes = {}
            for name in ("train_spider.json", "tables.json"):
                digest = _hash(_inside(source, name))
                if digest != manifest["source_sha256"][name]:
                    raise ValueError(f"source hash mismatch: {name}")
                source_hashes[name] = digest
            records = []
            seen: set[str] = set()
            allowed_dbs = set(manifest["database_ids"]["valid"])
            with validation_path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    db_id, source_id, query = row["db_id"], row["source_id"], row["query"]
                    if (
                        not isinstance(db_id, str)
                        or not re.fullmatch(r"[A-Za-z0-9_-]+", db_id)
                        or db_id not in allowed_dbs
                        or not isinstance(source_id, str)
                        or not re.fullmatch(r"train_spider\.json:\d+", source_id)
                        or source_id in seen
                        or not isinstance(query, str)
                        or not query.strip()
                    ):
                        raise ValueError("invalid validation record identity or query")
                    seen.add(source_id)
                    records.append(row)
            if len(records) != manifest["counts"]["valid"] or not records:
                raise ValueError("validation record count mismatch or empty split")
            selected = _sample(records, seed, limit)
            databases = {}
            db_hashes = {}
            for db_id in sorted({row["db_id"] for row in selected}):
                relative = f"database/{db_id}/{db_id}.sqlite"
                db = _inside(source, "database", db_id, f"{db_id}.sqlite")
                digest = _hash(db)
                if digest != manifest["database_sha256"][relative]:
                    raise ValueError(f"database hash mismatch: {db_id}")
                databases[db_id] = db
                db_hashes[relative] = digest
            report["inputs"] = {
                "manifest_sha256": _hash(manifest_path),
                "validation_sha256": validation_hash,
                "source_sha256": source_hashes,
                "database_sha256": db_hashes,
            }
            report["selected"] = [
                {"source_id": row["source_id"], "db_id": row["db_id"]} for row in selected
            ]
            report["selection"] = "seeded SHA-256 database round-robin; no holdout access"
            report["results"] = []
            for row in selected:
                # Reserve time for unchanged-database verification and evidence writing.
                remaining = (
                    total_seconds - min(5.0, total_seconds / 2) - (time.monotonic() - started)
                )
                if remaining <= 0:
                    report["results"].append({"source_id": row["source_id"], "status": "deadline"})
                    continue
                query_started = time.monotonic()
                try:
                    result = execute_readonly_sql(
                        databases[row["db_id"]],
                        row["query"],
                        max_seconds=min(max_seconds, remaining),
                        max_rows=max_rows,
                        max_vm_steps=max_vm_steps,
                        max_result_bytes=max_result_bytes,
                    )
                    status = "truncated" if result.truncated else "success"
                    entry = {
                        "source_id": row["source_id"],
                        "status": status,
                        "empty": not result.rows,
                    }
                except UnsafeSQL as exc:
                    entry = {"source_id": row["source_id"], "status": _category(str(exc))}
                entry["elapsed_seconds"] = round(time.monotonic() - query_started, 6)
                report["results"].append(entry)
            for db_id, database in databases.items():
                if _hash(database) != db_hashes[f"database/{db_id}/{db_id}.sqlite"]:
                    raise ValueError(f"database changed during audit: {db_id}")
            counts: dict[str, int] = defaultdict(int)
            for entry in report["results"]:
                counts[entry["status"]] += 1
            report["counts"] = dict(sorted(counts.items()))
            report["empty_successes"] = sum(
                result.get("empty", False)
                for result in report["results"]
                if result["status"] == "success"
            )
            report["status"] = "passed" if counts["success"] == len(selected) else "incomplete"
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_seconds"] = round(time.monotonic() - started, 6)
        json.dump(report, evidence, sort_keys=True, indent=2)
        evidence.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--max-seconds", type=float, default=3.0)
    parser.add_argument("--total-seconds", type=float, default=110.0)
    parser.add_argument("--max-rows", type=int, default=1000)
    parser.add_argument("--max-vm-steps", type=int, default=1000000)
    parser.add_argument("--max-result-bytes", type=int, default=1048576)
    args = parser.parse_args()
    try:
        report = audit_validation(**vars(args))
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "counts": report.get("counts"),
                "evidence": str(args.output),
            }
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
