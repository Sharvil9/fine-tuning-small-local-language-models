#!/usr/bin/env python3
"""Run one preselected internal-validation case per database, base model only.

This is a small diagnostic, not the registered full-cohort comparison or the
public-dev final test. It never reads the frozen test cases.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import sqlglot

from project01.evaluation import _same_rows
from project01.sql_safety import UnsafeSQL, execute_readonly_sql, validate_readonly_sql

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data/processed/spider-v1"
VALID = PREPARED / "training/valid.jsonl"
MANIFEST = PREPARED / "manifest.json"
AUDIT = ROOT / "evidence/gold-validation-uniform-20261106.json"
DATABASE_ROOT = ROOT / "data/raw/official_20261104/spider_data"
EXPECTED = {
    "audit": "1d75a774055f25d5713f075e03def44521a10ca1752a9518c2e0cca72b914cf2",
    "manifest": "cc30964112dfecfee60e73e787cda88cdbf99489b5df9e9e8363dd481245b3d1",
    "validation": "f2ace331118701047021a22f290ee3f5d58db2b1e0cdf06c91dd619059f3f201",
    "weights": "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6",
}
REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"
SAFETY = {
    "max_rows": 10000,
    "max_vm_steps": 50000000,
    "max_seconds": 15.0,
    "max_result_bytes": 8388608,
}


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat()


def persist(path: Path, obj: object) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def append(out, obj: object) -> None:
    out.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    out.flush()
    os.fsync(out.fileno())


def select_cases(records: list[dict], audit: dict, manifest: dict) -> list[dict]:
    """Choose the minimum SHA-256 of '42:<source_id>' in each valid database."""
    results = audit["results"]
    if len(results) != 1295 or len({r["source_id"] for r in results}) != 1295:
        raise ValueError("invalid uniform audit records")
    eligible = {r["source_id"] for r in results if r["status"] == "success"}
    excluded = {r["source_id"] for r in results if r["status"] != "success"}
    if len(eligible) != 1293 or excluded != {"train_spider.json:4513", "train_spider.json:4514"}:
        raise ValueError("registered eligible cohort or exclusions differ")
    ids = [r["source_id"] for r in records]
    if len(records) != 1295 or len(set(ids)) != 1295 or set(ids) != eligible | excluded:
        raise ValueError("validation records differ from audited cohort")
    dbs = set(manifest["database_ids"]["valid"])
    if len(dbs) != 21 or {r["db_id"] for r in records} != dbs:
        raise ValueError("validation database membership differs from manifest")
    chosen = []
    for db in sorted(dbs):
        options = [r for r in records if r["db_id"] == db and r["source_id"] in eligible]
        if not options:
            raise ValueError(f"no eligible case for {db}")
        chosen.append(
            min(options, key=lambda r: hashlib.sha256(f"42:{r['source_id']}".encode()).hexdigest())
        )
    return chosen


def database_hash(path: Path) -> str:
    if Path(str(path) + "-wal").exists():
        raise ValueError(f"WAL sidecar for {path}")
    return sha(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="verified local checkpoint directory"
    )
    parser.add_argument(
        "--model-manifest", type=Path, required=True, help="verified download provenance JSON"
    )
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="new, nonexistent evidence directory"
    )
    args = parser.parse_args()
    model_dir = args.model_dir.resolve(strict=True)
    if not model_dir.is_dir():
        raise ValueError("model directory must exist locally")
    for key, path in (("audit", AUDIT), ("manifest", MANIFEST), ("validation", VALID)):
        if sha(path) != EXPECTED[key]:
            raise ValueError(f"{key} SHA-256 mismatch")
    audit = json.loads(AUDIT.read_text())
    manifest = json.loads(MANIFEST.read_text())
    with VALID.open(encoding="utf-8") as inp:
        records = [json.loads(line) for line in inp]
    chosen = select_cases(records, audit, manifest)

    model_manifest = json.loads(args.model_manifest.read_text())
    if (
        model_manifest.get("repo") != "mlx-community/gemma-3-text-4b-it-4bit"
        or model_manifest.get("revision") != REVISION
        or model_manifest.get("hub_verification") != "passed"
        or model_manifest.get("expected_weights_sha256") != EXPECTED["weights"]
        or Path(model_manifest["model_dir"]).resolve(strict=True) != model_dir
    ):
        raise ValueError("model provenance does not match the approved local checkpoint")
    files = model_manifest["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("model provenance must identify the downloaded artifacts")
    artifacts = {}
    for name, metadata in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid model artifact path")
        path = model_dir / relative
        if not path.is_file() or path.stat().st_size != metadata["size"]:
            raise ValueError(f"model artifact size mismatch: {name}")
        artifacts[name] = sha(path)
        if artifacts[name] != metadata["sha256"]:
            raise ValueError(f"model artifact hash mismatch: {name}")
    if EXPECTED["weights"] not in artifacts.values():
        raise ValueError("pinned weight hash absent from model provenance")
    actual_files = {
        p.relative_to(model_dir).as_posix()
        for p in model_dir.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(model_dir).parts
    }
    if actual_files != set(files):
        raise ValueError("model directory files differ from the verified download manifest")
    dbs, before = {}, {}
    for record in chosen:
        db_id = record["db_id"]
        relative = f"database/{db_id}/{db_id}.sqlite"
        path = (DATABASE_ROOT / relative).resolve(strict=True)
        if not path.is_relative_to(DATABASE_ROOT.resolve()):
            raise ValueError("database path escapes source root")
        actual = database_hash(path)
        if (
            actual != manifest["database_sha256"][relative]
            or actual != audit["inputs"]["database_sha256"][relative]
        ):
            raise ValueError(f"database hash mismatch: {db_id}")
        dbs[db_id], before[db_id] = path, actual

    args.run_dir.mkdir(parents=True, exist_ok=False)
    run_dir = args.run_dir.resolve()
    config = {
        "created_utc": now(),
        "kind": "base_only_internal_validation_pilot",
        "cohort": {
            "pilot_count": 21,
            "registered_eligible_count": 1293,
            "original_validation_count": 1295,
            "excluded_malformed_reference_ids": [
                "train_spider.json:4513",
                "train_spider.json:4514",
            ],
            "selection": "minimum sha256 of '42:<source_id>' per database; database ID order",
        },
        "cases": [{"source_id": r["source_id"], "db_id": r["db_id"]} for r in chosen],
        "inputs_sha256": {k: EXPECTED[k] for k in ("audit", "manifest", "validation")},
        "model": {
            "local_directory": str(model_dir),
            "declared_repo": "mlx-community/gemma-3-text-4b-it-4bit",
            "declared_revision": REVISION,
            "artifact_sha256": artifacts,
            "download_manifest": str(args.model_manifest.resolve()),
            "download_manifest_sha256": sha(args.model_manifest),
        },
        "generation": {
            "seed": 42,
            "temperature": 0.0,
            "max_tokens": 256,
            "retries": 0,
            "prompt": "prepared user message with checkpoint chat template and generation prompt",
            "gold_sql_in_prompt": False,
        },
        "safety": SAFETY,
        "database_sha256": before,
        "scoring": {
            "gold_value_substitution": False,
            "preserve_distinct": True,
            "metric": "single_database_execution_accuracy",
            "spider_official_test_suite": False,
            "generation_length_limit_is_incorrect": True,
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mlx", "mlx-lm", "sqlglot", "transformers")
        },
        "python": sys.version,
        "platform": platform.platform(),
        "script_sha256": sha(Path(__file__).resolve()),
        "evaluation_sha256": sha(ROOT / "src/project01/evaluation.py"),
        "validator_sha256": sha(ROOT / "src/project01/sql_safety.py"),
        "worker_sha256": sha(ROOT / "src/project01/sql_worker.py"),
    }
    persist(run_dir / "config.json", config)
    with (run_dir / "prompts.jsonl").open("x", encoding="utf-8") as out:
        for record in chosen:
            if len(record["messages"]) != 2 or record["messages"][0]["role"] != "user":
                raise ValueError("unexpected prepared prompt format")
            append(
                out,
                {
                    "source_id": record["source_id"],
                    "db_id": record["db_id"],
                    "messages": [record["messages"][0]],
                },
            )

    # Execute every gold query before loading or prompting the model. Any gold
    # failure invalidates the whole pilot rather than changing its denominator.
    references = []
    for record in chosen:
        sql = validate_readonly_sql(record["query"])
        ordered = sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
        result = execute_readonly_sql(dbs[record["db_id"]], sql, **SAFETY)
        if result.truncated:
            raise ValueError(f"gold query truncated: {record['source_id']}")
        references.append((result, ordered))
    persist(
        run_dir / "gold_preflight.json",
        {
            "completed_utc": now(),
            "count": len(references),
            "empty_gold_results": sum(not result.rows for result, _ in references),
        },
    )

    # A real local model load occurs only after the frozen selection and gold preflight.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(42)
    mx.reset_peak_memory()
    start_load = time.perf_counter()
    model, tokenizer = load(str(model_dir), lazy=False, trust_remote_code=False)
    model.eval()
    load_seconds = time.perf_counter() - start_load
    load_peak = mx.get_peak_memory()
    mx.reset_peak_memory()
    persist(
        run_dir / "tokenizer_runtime.json",
        {
            "chat_template": tokenizer.chat_template,
            "chat_template_sha256": hashlib.sha256(
                json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
            "tokenizer_model_max_length": tokenizer.model_max_length,
            "truncation": False,
        },
    )
    sampler = make_sampler(temp=0.0)
    rows = []
    start_run = time.perf_counter()
    with (run_dir / "predictions.jsonl").open("x", encoding="utf-8") as out:
        for record, (gold, ordered) in zip(chosen, references, strict=True):
            started = time.perf_counter()
            row = {
                "source_id": record["source_id"],
                "db_id": record["db_id"],
                "started_utc": now(),
                "output": "",
                "correct": False,
                "validator_pass": False,
                "empty_match": False,
                "ordered": ordered,
            }
            try:
                prompt = tokenizer.apply_chat_template(
                    [record["messages"][0]],
                    add_generation_prompt=True,
                    tokenize=True,
                    truncation=False,
                    return_dict=False,
                )
                row["prompt_token_ids"] = list(prompt)
                row["prompt_tokens"] = len(prompt)
                final = None
                for final in stream_generate(
                    model, tokenizer, prompt, max_tokens=256, sampler=sampler
                ):
                    row["output"] += final.text
                if final is None:
                    raise RuntimeError("generation yielded no response")
                row.update(
                    {
                        "finish_reason": final.finish_reason,
                        "generation_tokens": final.generation_tokens,
                        "prompt_tps": final.prompt_tps,
                        "generation_tps": final.generation_tps,
                    }
                )
                if final.finish_reason != "stop":
                    row["status"] = "generation_truncated_or_unfinished"
                else:
                    try:
                        prediction = validate_readonly_sql(row["output"])
                    except (UnsafeSQL, ValueError) as exc:
                        row.update(status="invalid_sql", error=str(exc))
                    else:
                        row["validator_pass"] = True
                        try:
                            result = execute_readonly_sql(
                                dbs[record["db_id"]], prediction, **SAFETY
                            )
                        except (UnsafeSQL, OSError, ValueError) as exc:
                            row.update(status="execution_error", error=str(exc))
                        else:
                            row["status"] = "result_truncated" if result.truncated else "scored"
                            row["correct"] = not result.truncated and _same_rows(
                                gold, result, ordered=ordered
                            )
                            row["empty_match"] = (
                                row["correct"] and not gold.rows and not result.rows
                            )
            except Exception as exc:
                row.update(status="generation_error", error=f"{type(exc).__name__}: {exc}")
            row["elapsed_seconds"] = time.perf_counter() - started
            row["finished_utc"] = now()
            append(out, row)
            rows.append(row)

    after = {db_id: database_hash(path) for db_id, path in dbs.items()}
    unchanged = after == before
    summary = {
        "completed_utc": now(),
        "pilot_count": len(rows),
        "expected_pilot_count": 21,
        "eligible_count": 1293,
        "original_validation_count": 1295,
        "correct": sum(r["correct"] for r in rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "validator_pass": sum(r["validator_pass"] for r in rows),
        "empty_matches": sum(r["empty_match"] for r in rows),
        "generation_errors": sum(r["status"] == "generation_error" for r in rows),
        "valid_database_snapshot": unchanged,
        "status_counts": {
            s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})
        },
        "load_seconds": load_seconds,
        "generation_and_scoring_seconds": time.perf_counter() - start_run,
        "load_peak_bytes": load_peak,
        "inference_peak_bytes": mx.get_peak_memory(),
        "database_sha256_after": after,
        "databases_unchanged": unchanged,
        "predictions_sha256": sha(run_dir / "predictions.jsonl"),
        "limitations": [
            "21-case diagnostic; not the full validation cohort or public-dev holdout",
            "single-database execution can reward coincidental or empty matches",
            "not Spider official test-suite accuracy",
            "no gold SQL values are substituted",
        ],
    }
    persist(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not unchanged:
        raise ValueError("database changed during pilot; results are invalid")
    if summary["generation_errors"]:
        raise RuntimeError("one or more generation errors; inspect the preserved pilot evidence")


if __name__ == "__main__":
    main()
