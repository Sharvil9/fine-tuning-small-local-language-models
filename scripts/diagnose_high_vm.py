"""Run two specific internal-validation references once under bounded higher VM limits.

Uses the private SQLite worker because the public executor caps the diagnostic
VM budget at 10 million. No model assets or final-holdout cases are accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from project01.sql_safety import validate_readonly_sql

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "evidence/gold-resource-diagnosis-20261106.json"
PREPARED = ROOT / "data/processed/spider-v1"
SOURCE = ROOT / "data/raw/official_20261104/spider_data"
IDS = ("train_spider.json:155", "train_spider.json:156")
CAPS = {
    "max_rows": 10_000,
    "max_vm_steps": 50_000_000,
    "max_result_bytes": 8_388_608,
    "max_seconds": 15.0,
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"evidence already exists: {output}")
    prior_hash = sha256(PRIOR)
    if prior_hash != "49377906a0ad5e7bf7d68a302c45bf0dc4f773e9acadbae5f360c3663e406fce":
        raise ValueError("previous resource diagnosis differs from recorded evidence")
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    prior_results = {entry["source_id"]: entry for entry in prior["results"]}
    if any(prior_results.get(case, {}).get("status") != "execution_error" for case in IDS):
        raise ValueError("expected previous resource-limit failures are missing")

    manifest_path = PREPARED / "manifest.json"
    valid_path = PREPARED / "training/valid.jsonl"
    train_path = SOURCE / "train_spider.json"
    tables_path = SOURCE / "tables.json"
    database = (SOURCE / "database/bike_1/bike_1.sqlite").resolve(strict=True)
    if not database.is_relative_to((SOURCE / "database").resolve(strict=True)):
        raise ValueError("database escapes the trusted source directory")
    if Path(str(database) + "-wal").exists():
        raise ValueError("database has a WAL sidecar")
    inputs = {
        "prior_report": PRIOR,
        "manifest": manifest_path,
        "validation": valid_path,
        "source_train": train_path,
        "source_tables": tables_path,
        "database": database,
    }
    before = {name: sha256(path) for name, path in inputs.items()}
    for name in ("manifest", "validation", "source_train", "source_tables"):
        if before[name] != prior["source_after_sha256"][name]:
            raise ValueError(f"input changed since the previous diagnosis: {name}")
    if before["database"] != prior["database_after_sha256"]["bike_1"]:
        raise ValueError("database changed since the previous diagnosis")

    records = {}
    with valid_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["source_id"] in IDS:
                if record["source_id"] in records or record["db_id"] != "bike_1":
                    raise ValueError("duplicate ID or unexpected database")
                digest = hashlib.sha256(record["query"].encode("utf-8")).hexdigest()
                if digest != prior_results[record["source_id"]]["gold_sql_sha256_utf8"]:
                    raise ValueError("reference SQL changed since previous diagnosis")
                records[record["source_id"]] = record
    if set(records) != set(IDS):
        raise ValueError("one or more IDs missing from internal validation")

    report = {
        "kind": "internal_validation_high_vm_diagnosis",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command_argv": [sys.executable, *sys.argv],
        "shell_command": (
            "rtk proxy .venv/bin/python scripts/diagnose_high_vm.py --output " + str(output)
        ),
        "script_sha256": sha256(Path(__file__).resolve()),
        "scope": "Only the two previously interrupted internal-validation cases; no model work.",
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version,
            "sqlglot": importlib.metadata.version("sqlglot"),
        },
        "previous_caps": prior["diagnostic_caps"],
        "diagnostic_caps": CAPS,
        "worker": "project01.sql_worker, fresh process per query, 64 MiB SQLite heap cap",
        "inputs_before_sha256": before,
        "results": [],
    }
    started = time.monotonic()
    for case in IDS:
        sql = validate_readonly_sql(records[case]["query"])
        job = {
            "database": str(database),
            "sql": sql,
            "max_rows": CAPS["max_rows"],
            "max_vm_steps": CAPS["max_vm_steps"],
            "max_result_bytes": CAPS["max_result_bytes"],
        }
        entry = {
            "source_id": case,
            "db_id": "bike_1",
            "gold_sql_sha256_utf8": prior_results[case]["gold_sql_sha256_utf8"],
        }
        query_start = time.monotonic()
        try:
            result = subprocess.run(
                [sys.executable, "-m", "project01.sql_worker"],
                input=json.dumps(job),
                capture_output=True,
                text=True,
                timeout=CAPS["max_seconds"],
                check=False,
            )
            if result.returncode != 0:
                entry.update({"status": "worker_failure", "returncode": result.returncode})
            else:
                data = json.loads(result.stdout)
                if "error" in data:
                    entry.update({"status": "execution_error", "error": data["error"]})
                else:
                    entry.update(
                        {
                            "status": "truncated" if data["truncated"] else "complete",
                            "rows_returned": len(data["rows"]),
                            "result_columns": len(data["columns"]),
                            "empty": not data["rows"],
                        }
                    )
        except subprocess.TimeoutExpired:
            entry["status"] = "timeout"
        except (OSError, ValueError) as exc:
            entry.update({"status": "worker_error", "error_type": type(exc).__name__})
        entry["elapsed_seconds"] = round(time.monotonic() - query_start, 6)
        report["results"].append(entry)
    report["elapsed_seconds"] = round(time.monotonic() - started, 6)
    report["inputs_after_sha256"] = {name: sha256(path) for name, path in inputs.items()}
    report["inputs_unchanged"] = before == report["inputs_after_sha256"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output)
    print(
        json.dumps(
            {
                "results": report["results"],
                "elapsed_seconds": report["elapsed_seconds"],
                "inputs_unchanged": report["inputs_unchanged"],
                "output": str(args.output),
            }
        )
    )
    return 0 if report["inputs_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
