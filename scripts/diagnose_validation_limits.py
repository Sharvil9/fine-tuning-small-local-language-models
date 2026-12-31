"""Recheck only resource-limited internal-validation references under bounded caps.

No labels are edited; no public-dev examples or model assets are read. The
source audit and every affected database are checked against frozen hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shlex
import sqlite3
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from project01.sql_safety import UnsafeSQL, execute_readonly_sql

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "evidence/gold-validation-full-20261105.json"
PREPARED = ROOT / "data/processed/spider-v1"
SOURCE = ROOT / "data/raw/official_20261104/spider_data"
CAPS = {
    "max_rows": 10_000,
    "max_vm_steps": 10_000_000,
    "max_seconds": 10.0,
    "max_result_bytes": 8_388_608,
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"evidence already exists: {output}")
    audit = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    manifest_path = PREPARED / "manifest.json"
    valid_path = PREPARED / "training/valid.jsonl"
    train_path = SOURCE / "train_spider.json"
    tables_path = SOURCE / "tables.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {
        "original_audit": ORIGINAL,
        "manifest": manifest_path,
        "validation": valid_path,
        "source_train": train_path,
        "source_tables": tables_path,
    }
    before = {name: sha256(path) for name, path in files.items()}
    if (
        before["original_audit"]
        != "bd66ad01c90df36c42e94b8b6241646cbc6c403e9ea937c66365ca1c64154006"
    ):
        raise ValueError("original full audit hash differs from recorded evidence")
    if before["manifest"] != audit["inputs"]["manifest_sha256"]:
        raise ValueError("manifest does not match original audit")
    if before["validation"] != audit["inputs"]["validation_sha256"]:
        raise ValueError("validation data changed since original audit")
    for key, filename in (("source_train", "train_spider.json"), ("source_tables", "tables.json")):
        if before[key] != audit["inputs"]["source_sha256"][filename]:
            raise ValueError(f"{key} changed since original audit")
    failures = {
        r["source_id"]: r["status"]
        for r in audit["results"]
        if r["status"] in {"truncated", "vm_budget"}
    }
    syntax = [r["source_id"] for r in audit["results"] if r["status"] == "reference_sql_syntax"]
    if len(failures) != 14 or len(syntax) != 2:
        raise ValueError("original audit no longer has expected 14 resource and 2 syntax cases")
    records = {}
    with valid_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["source_id"] in failures:
                if row["source_id"] in records:
                    raise ValueError("duplicate source ID in validation data")
                records[row["source_id"]] = row
    if set(records) != set(failures):
        raise ValueError("could not find every source ID in internal validation")
    db_files = {}
    for db_id in sorted({row["db_id"] for row in records.values()}):
        if not db_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("invalid database ID")
        db = (SOURCE / "database" / db_id / f"{db_id}.sqlite").resolve(strict=True)
        if not db.is_relative_to((SOURCE / "database").resolve(strict=True)):
            raise ValueError("database path escapes source root")
        if Path(str(db) + "-wal").exists():
            raise ValueError(f"database has WAL sidecar: {db_id}")
        expected = manifest["database_sha256"][f"database/{db_id}/{db_id}.sqlite"]
        if sha256(db) != expected:
            raise ValueError(f"database hash mismatch: {db_id}")
        db_files[db_id] = db
    db_before = {db_id: sha256(path) for db_id, path in db_files.items()}
    report = {
        "kind": "internal_validation_resource_limit_diagnosis",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command_argv": [sys.executable, *sys.argv],
        "shell_command": shlex.join(["rtk", "proxy", sys.executable, *sys.argv]),
        "script_sha256": sha256(Path(__file__)),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version,
            "sqlglot": importlib.metadata.version("sqlglot"),
        },
        "scope": "Recheck 14 resource-limited validation references; no model evaluation.",
        "original_caps": {k: audit["arguments"][k] for k in CAPS},
        "diagnostic_caps": CAPS,
        "source_before_sha256": before,
        "database_before_sha256": db_before,
        "syntax_cases_not_reexecuted": syntax,
        "results": [],
    }
    started = time.monotonic()
    for source_id in sorted(failures):
        row = records[source_id]
        elapsed = time.monotonic()
        result = {
            "source_id": source_id,
            "db_id": row["db_id"],
            "original_status": failures[source_id],
            "gold_sql_sha256_utf8": hashlib.sha256(row["query"].encode()).hexdigest(),
        }
        try:
            query = execute_readonly_sql(db_files[row["db_id"]], row["query"], **CAPS)
            result.update(
                {
                    "status": "truncated" if query.truncated else "complete",
                    "rows_returned": len(query.rows),
                    "result_columns": len(query.columns),
                    "empty": not query.rows,
                }
            )
        except UnsafeSQL as exc:
            result.update({"status": "execution_error", "error": str(exc)})
        result["elapsed_seconds"] = round(time.monotonic() - elapsed, 6)
        report["results"].append(result)
    report["elapsed_seconds"] = round(time.monotonic() - started, 6)
    report["counts"] = dict(Counter(row["status"] for row in report["results"]))
    report["source_after_sha256"] = {name: sha256(path) for name, path in files.items()}
    report["database_after_sha256"] = {key: sha256(path) for key, path in db_files.items()}
    report["inputs_unchanged"] = (
        report["source_before_sha256"] == report["source_after_sha256"]
        and report["database_before_sha256"] == report["database_after_sha256"]
    )
    if not report["inputs_unchanged"]:
        raise ValueError("inputs changed during the diagnostic")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-vm-steps", type=int, default=10_000_000)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    args = parser.parse_args()
    CAPS["max_vm_steps"] = args.max_vm_steps
    CAPS["max_seconds"] = args.max_seconds
    result = run(args.output)
    print(
        json.dumps(
            {
                "counts": result["counts"],
                "elapsed_seconds": result["elapsed_seconds"],
                "inputs_unchanged": result["inputs_unchanged"],
                "output": str(args.output),
            }
        )
    )
    return 0 if result["inputs_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
