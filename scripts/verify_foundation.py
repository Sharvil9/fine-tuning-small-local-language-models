"""Record small, reproducible M01 checks. Never acquires or executes a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--spider-output", type=Path, help="include a prepared data manifest summary"
    )
    parser.add_argument("--spider-source", type=Path, help="also check real-data reproducibility")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; evidence must not be overwritten")
    root = Path(__file__).resolve().parents[1]
    checks = [
        ["uv", "lock", "--check"],
        [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"],
        [sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "scripts"],
        [sys.executable, "-m", "pytest", "-q"],
        [sys.executable, "-m", "project01.cli", "preflight", "--require-native"],
        [sys.executable, "-m", "mlx_lm", "lora", "--help"],
        ["git", "diff", "--check"],
        ["git", "status", "--short", "--branch"],
        ["git", "remote", "-v"],
        ["/usr/sbin/system_profiler", "SPDisplaysDataType"],
    ]
    if args.spider_source:
        checks.append(
            [
                sys.executable,
                "-m",
                "project01.cli",
                "execute-sql",
                "--database",
                str(args.spider_source / "database/hr_1/hr_1.sqlite"),
                "--sql",
                "SELECT COUNT(*) AS table_count FROM sqlite_master WHERE type = 'table'",
            ]
        )
    report = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "M01 environment, tooling and fixture tests; no model operation",
        "command": f"{sys.executable} scripts/verify_foundation.py --output {args.output}",
        "checks": [],
    }
    for command in checks:
        started = time.monotonic()
        try:
            result = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            item = {
                "argv": command,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.TimeoutExpired:
            item = {"argv": command, "returncode": -1, "error": "90 second check timeout"}
        item["elapsed_seconds"] = round(time.monotonic() - started, 4)
        report["checks"].append(item)
        print(f"{'PASS' if item['returncode'] == 0 else 'FAIL'}: {' '.join(command)}", flush=True)
    paths = sorted(
        {
            *root.glob("*.md"),
            *root.glob("docs/*.md"),
            *root.glob("*.toml"),
            root / "uv.lock",
            root / ".python-version",
            *root.glob("configs/*"),
            *root.glob("src/**/*.py"),
            *root.glob("tests/*.py"),
            *root.glob("scripts/*.py"),
        }
    )
    report["file_sha256"] = {}
    for path in paths:
        with path.open("rb") as handle:
            report["file_sha256"][str(path.relative_to(root))] = hashlib.file_digest(
                handle,
                "sha256",
            ).hexdigest()
    if args.spider_output:
        manifest_path = args.spider_output / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["spider"] = {
            key: value for key, value in manifest.items() if key != "removed_training_records"
        }
        report["spider"]["removed_training_record_count"] = len(
            manifest["removed_training_records"],
        )
        with manifest_path.open("rb") as handle:
            report["spider_manifest_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        if args.spider_source:
            from project01.data import prepare_spider

            with tempfile.TemporaryDirectory(prefix="project01-reproduce-") as temporary:
                reproduced = prepare_spider(
                    args.spider_source,
                    Path(temporary) / "prepared",
                    seed=manifest["seed"],
                    validation_fraction=manifest["validation_fraction"],
                )
            matches = all(
                reproduced[key] == manifest[key]
                for key in (
                    "output_sha256",
                    "source_sha256",
                    "database_sha256",
                    "counts",
                    "database_ids",
                )
            )
            report["data_reproduction"] = {
                "matching_source_database_output_hashes_and_splits": matches,
                "note": "Preparation timestamp is intentionally excluded from equality checks.",
            }
            report["checks"].append(
                {
                    "argv": ["prepare_spider", "independent disposable output"],
                    "returncode": 0 if matches else 1,
                }
            )
    report["all_checks_passed"] = all(item["returncode"] == 0 for item in report["checks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Evidence saved: {args.output}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
