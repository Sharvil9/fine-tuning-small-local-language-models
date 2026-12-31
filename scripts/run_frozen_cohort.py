#!/usr/bin/env python3
"""Generate and score a frozen internal cohort with the pinned base checkpoint.

This script deliberately preserves model text before applying the registered
single-fence policy during scoring. It is not a generic benchmark framework.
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
from collections import Counter
from pathlib import Path

import sqlglot
from run_base_pilot import DATABASE_ROOT, SAFETY, append, database_hash, now, sha
from run_qlora_smoke import REPO, REVISION, WEIGHTS_SHA, event, require, verify_inputs, write_json

from project01.evaluation import _same_rows
from project01.prediction_format import POLICY_ID, normalize_prediction
from project01.sql_safety import UnsafeSQL, execute_readonly_sql, validate_readonly_sql

ROOT = Path(__file__).resolve().parents[1]
COHORT_SHA = "84ba4aabeb42157e7b51bf417f5e0e7bc28a308cc3695d5b02cbeef655bd6ff5"
POLICY_SHA = "270bcc846af94fa1c58f3da26d8710c88541cceedd5153550a194f5032446b2a"
GENERATION = {
    "seed": 42,
    "temperature": 0.0,
    "max_tokens": 256,
    "retries": 0,
    "add_generation_prompt": True,
    "truncation": False,
    "sampler": "mlx_lm.sample_utils.make_sampler(temp=0.0)",
    "draft_model": None,
    "logits_processors": None,
    "prompt_cache": None,
    "max_kv_size": None,
    "prefill_step_size": 2048,
    "kv_bits": None,
    "kv_group_size": 64,
    "quantized_kv_start": 5000,
    "gold_sql_in_prompt": False,
}


def checked_cases(
    prepared: Path, cohort_path: Path, gold_path: Path
) -> tuple[list[dict], dict, dict]:
    manifest_path = prepared / "manifest.json"
    valid_path = prepared / "training/valid.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    require(sha(cohort_path) == COHORT_SHA, "frozen cohort SHA-256 mismatch")
    require(
        cohort.get("policy") == POLICY_ID and cohort.get("policy_sha256") == POLICY_SHA,
        "frozen cohort policy mismatch",
    )
    require(
        sha(ROOT / "docs/scoring-policy-single-fence-v1.md") == POLICY_SHA,
        "registered policy file changed",
    )
    require(
        cohort["input_sha256"]
        == {
            "audit": sha(gold_path),
            "manifest": sha(manifest_path),
            "validation": sha(valid_path),
        },
        "frozen cohort source hashes differ",
    )
    require(
        sha(valid_path) == manifest["output_sha256"]["training/valid.jsonl"],
        "validation data hash mismatch",
    )
    declared = cohort.get("cases")
    require(
        isinstance(declared, list) and len(declared) == 210, "frozen cohort must contain 210 cases"
    )
    with valid_path.open(encoding="utf-8") as handle:
        by_id = {row["source_id"]: row for row in (json.loads(line) for line in handle)}
    require(len(by_id) == manifest["counts"]["valid"] == 1295, "validation ID mismatch")
    ids = [item.get("source_id") for item in declared]
    require(
        all(isinstance(item, str) for item in ids) and len(set(ids)) == 210,
        "frozen cohort has invalid IDs",
    )
    cases = []
    for item in declared:
        source_id, db_id = item.get("source_id"), item.get("db_id")
        require(
            source_id in by_id and isinstance(db_id, str) and by_id[source_id]["db_id"] == db_id,
            "frozen cohort differs from validation data",
        )
        case = by_id[source_id]
        messages = case["messages"]
        require(
            source_id.startswith("train_spider.json:")
            and len(messages) == 2
            and messages[0]["role"] == "user"
            and messages[1]["role"] == "assistant"
            and isinstance(messages[0]["content"], str)
            and messages[0]["content"],
            "unexpected prepared prompt format",
        )
        cases.append(case)
    require(
        len({case["db_id"] for case in cases}) == 21,
        "frozen cohort must cover 21 validation databases",
    )
    require(
        Counter(case["db_id"] for case in cases) == Counter(cohort["per_database_count"]),
        "frozen cohort database allocation mismatch",
    )
    require(
        set(cohort["per_database_count"].values()) == {10},
        "frozen cohort must contain ten cases per database",
    )
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    eligible = {row["source_id"] for row in gold["results"] if row["status"] == "success"}
    require(
        len(eligible) == 1293 and set(ids) <= eligible,
        "frozen cohort includes ineligible reference",
    )
    return cases, manifest, cohort


def build_databases(cases: list[dict], manifest: dict) -> tuple[dict[str, Path], dict[str, str]]:
    result, hashes = {}, {}
    root = DATABASE_ROOT.resolve(strict=True)
    for db_id in sorted({case["db_id"] for case in cases}):
        relative = f"database/{db_id}/{db_id}.sqlite"
        path = (root / relative).resolve(strict=True)
        require(path.is_relative_to(root), "database path escaped Spider source")
        actual = database_hash(path)
        require(
            actual == manifest["database_sha256"][relative], f"database SHA-256 mismatch: {db_id}"
        )
        result[db_id], hashes[db_id] = path, actual
    return result, hashes


def preflight_references(cases: list[dict], databases: dict[str, Path]) -> tuple[list[tuple], dict]:
    references = []
    empty = 0
    for case in cases:
        query = validate_readonly_sql(case["query"])
        ordered = sqlglot.parse_one(query, read="sqlite").args.get("order") is not None
        result = execute_readonly_sql(databases[case["db_id"]], query, **SAFETY)
        if result.truncated:
            raise ValueError(f"gold result truncated: {case['source_id']}")
        empty += not result.rows
        references.append((result, ordered))
    return references, {
        "completed_utc": now(),
        "count": len(references),
        "empty_gold_results": empty,
    }


def score_rows(
    cases: list[dict], rows: list[dict], references: list[tuple], databases: dict[str, Path]
) -> dict:
    results = []
    for case, row, (gold, ordered) in zip(cases, rows, references, strict=True):
        require(
            (case["source_id"], case["db_id"]) == (row["source_id"], row["db_id"]),
            "prediction order differs from frozen cohort",
        )
        outcome = {
            "source_id": case["source_id"],
            "db_id": case["db_id"],
            "finish_reason": row["finish_reason"],
            "validator_pass": False,
            "raw_format_accepted": False,
            "correct": False,
            "empty_match": False,
        }
        if row["finish_reason"] != "stop":
            outcome["status"] = "generation_truncated_or_unfinished"
        else:
            try:
                sql, raw_format = normalize_prediction(row["output"])
                outcome.update(validator_pass=True, raw_format_accepted=raw_format)
                try:
                    candidate = execute_readonly_sql(databases[case["db_id"]], sql, **SAFETY)
                    outcome["status"] = "truncated" if candidate.truncated else "scored"
                    outcome["correct"] = not candidate.truncated and _same_rows(
                        gold, candidate, ordered=ordered
                    )
                    outcome["empty_match"] = (
                        outcome["correct"] and not gold.rows and not candidate.rows
                    )
                except (UnsafeSQL, OSError, ValueError) as exc:
                    outcome.update(status="execution_error", error=f"{type(exc).__name__}: {exc}")
            except (UnsafeSQL, ValueError) as exc:
                outcome.update(status="invalid_sql", error=f"{type(exc).__name__}: {exc}")
        results.append(outcome)
    return {
        "policy": POLICY_ID,
        "case_count": len(results),
        "correct": sum(row["correct"] for row in results),
        "accuracy": sum(row["correct"] for row in results) / len(results),
        "normalized_validator_pass": sum(row["validator_pass"] for row in results),
        "executed_without_truncation": sum(row["status"] == "scored" for row in results),
        "raw_format_accepted": sum(row["raw_format_accepted"] for row in results),
        "empty_matches": sum(row["empty_match"] for row in results),
        "status_counts": dict(Counter(row["status"] for row in results)),
        "cases": results,
        "gold_value_substitution": False,
        "limitations": [
            "database-balanced 210-case internal cohort; not public-dev",
            "single-database execution may reward coincidentally equal or empty results",
            "not Spider official test-suite accuracy",
        ],
    }


def prompt_tokens(tokenizer, message):
    tokens = tokenizer.apply_chat_template(
        [message],
        add_generation_prompt=GENERATION["add_generation_prompt"],
        tokenize=True,
        truncation=GENERATION["truncation"],
        return_dict=False,
    )
    require(
        isinstance(tokens, list) and tokens and all(type(token) is int for token in tokens),
        "chat template did not return prompt token IDs",
    )
    return tokens


def generate_response(model, tokenizer, prompt, sampler):
    from mlx_lm import stream_generate

    output = ""
    final = None
    try:
        for final in stream_generate(
            model,
            tokenizer,
            prompt,
            sampler=sampler,
            **{
                key: GENERATION[key]
                for key in (
                    "max_tokens",
                    "draft_model",
                    "logits_processors",
                    "prompt_cache",
                    "max_kv_size",
                    "prefill_step_size",
                    "kv_bits",
                    "kv_group_size",
                    "quantized_kv_start",
                )
            },
        ):
            output += final.text
        require(
            final is not None and final.finish_reason in ("stop", "length"),
            "model stream did not return a recognized finish reason",
        )
    except Exception as exc:
        return {
            "output": output,
            "finish_reason": "generation_error",
            "error": f"{type(exc).__name__}: {exc}"[:1000],
        }
    return {
        "output": output,
        "finish_reason": final.finish_reason,
        "generation_tokens": final.generation_tokens,
        "prompt_tps": final.prompt_tps,
        "generation_tps": final.generation_tps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--token-audit", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--gold-audit", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    run_dir = args.run_dir.resolve()
    (run_dir / "events.jsonl").touch(exist_ok=False)
    event(run_dir, "started", pid=os.getpid(), kind="frozen_base_cohort")
    started = time.monotonic()
    summary = {"status": "failed", "kind": "frozen_base_cohort", "started_utc": now()}
    try:
        provenance = verify_inputs(
            args.model_dir, args.model_manifest, args.prepared_dir, args.token_audit
        )
        model_dir = Path(provenance["model_dir"])
        cases, data_manifest, cohort = checked_cases(
            args.prepared_dir, args.cohort, args.gold_audit
        )
        databases, before = build_databases(cases, data_manifest)
        references, preflight = preflight_references(cases, databases)
        write_json(run_dir / "gold_preflight.json", preflight)
        with (run_dir / "prompts.jsonl").open("x", encoding="utf-8") as handle:
            for case in cases:
                append(
                    handle,
                    {
                        "source_id": case["source_id"],
                        "db_id": case["db_id"],
                        "messages": [case["messages"][0]],
                    },
                )
        prompt_sha = sha(run_dir / "prompts.jsonl")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(GENERATION["seed"])
        mx.set_memory_limit(16 * 1024**3)
        mx.reset_peak_memory()
        load_started = time.monotonic()
        model, tokenizer = load(str(model_dir), lazy=False, trust_remote_code=False)
        model.eval()
        load_seconds = time.monotonic() - load_started
        load_peak = mx.get_peak_memory()
        mx.reset_peak_memory()
        template = tokenizer.chat_template
        chat_template_sha = hashlib.sha256(
            json.dumps(template, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        model_manifest = json.loads(args.model_manifest.read_text(encoding="utf-8"))
        tokenizer_artifacts = {
            name: item["sha256"]
            for name, item in model_manifest["files"].items()
            if Path(name).name.startswith("tokenizer")
            or name
            in {
                "added_tokens.json",
                "special_tokens_map.json",
            }
        }
        shared = {
            "base_model": REPO,
            "base_revision": REVISION,
            "model_weights_sha256": WEIGHTS_SHA,
            "tokenizer_revision": REVISION,
            "tokenizer_sha256": hashlib.sha256(
                json.dumps(tokenizer_artifacts, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "dataset_sha256": provenance["dataset_manifest_sha256"],
            "schema_serializer": "schema-only-v1",
            "schema_serializer_sha256": sha(ROOT / "src/project01/data.py"),
            "validator_sha256": sha(ROOT / "src/project01/sql_safety.py"),
            "prompt_sha256": prompt_sha,
            "scoring_policy": POLICY_ID,
            "scoring_policy_sha256": POLICY_SHA,
            "normalizer_sha256": sha(ROOT / "src/project01/prediction_format.py"),
            "scorer_sha256": sha(ROOT / "src/project01/evaluation.py"),
            "sql_worker_sha256": sha(ROOT / "src/project01/sql_worker.py"),
            "chat_template_sha256": chat_template_sha,
            "decoding": GENERATION,
            "safety": SAFETY,
        }
        config = {
            "kind": "frozen_base_cohort",
            "configuration_state": "locked_before_generation",
            "created_utc": now(),
            "cohort_sha256": sha(args.cohort),
            "cohort_policy_sha256": cohort["policy_sha256"],
            "cohort_case_count": len(cases),
            "model_provenance_sha256": sha(args.model_manifest),
            "token_audit_sha256": sha(args.token_audit),
            "gold_audit_sha256": sha(args.gold_audit),
            "data_manifest_sha256": sha(args.prepared_dir / "manifest.json"),
            "validation_sha256": cohort["input_sha256"]["validation"],
            "shared": shared,
            "model": {"directory": str(model_dir), "repo": REPO, "revision": REVISION},
            "command_argv": [sys.executable, *sys.argv],
            "pilot_predictions_reused": 0,
            "pilot_reuse_reason": "Generate all 210 through one manifest and inference path.",
            "generation": GENERATION,
            "tokenizer": {
                "chat_template": template,
                "model_max_length": tokenizer.model_max_length,
                "chat_template_sha256": chat_template_sha,
                "artifacts": tokenizer_artifacts,
            },
            "database_sha256_before": before,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("mlx", "mlx-lm", "transformers", "sqlglot")
            },
            "python": sys.version,
            "platform": platform.platform(),
            "script_sha256": sha(Path(__file__).resolve()),
            "policy_sha256": sha(ROOT / "docs/scoring-policy-single-fence-v1.md"),
        }
        require(config["policy_sha256"] == POLICY_SHA, "registered policy file changed")
        write_json(run_dir / "config.json", config)
        event(run_dir, "model_loaded", load_seconds=load_seconds, peak_mlx_bytes=load_peak)
        sampler = make_sampler(temp=GENERATION["temperature"])
        rows = []
        generation_started = time.monotonic()
        with (run_dir / "predictions.jsonl").open("x", encoding="utf-8") as output:
            for index, case in enumerate(cases, 1):
                row = {
                    "source_id": case["source_id"],
                    "db_id": case["db_id"],
                    "started_utc": now(),
                    "output": "",
                    "finish_reason": "generation_error",
                }
                single = time.monotonic()
                try:
                    prompt = prompt_tokens(tokenizer, case["messages"][0])
                    row["prompt_token_ids"] = prompt
                    row["prompt_tokens"] = len(prompt)
                    row.update(generate_response(model, tokenizer, prompt, sampler))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"[:1000]
                row["elapsed_seconds"] = time.monotonic() - single
                row["finished_utc"] = now()
                append(output, row)
                rows.append(row)
                if index % 10 == 0 or index == len(cases):
                    event(
                        run_dir,
                        "generation_progress",
                        completed=index,
                        total=len(cases),
                        peak_mlx_bytes=mx.get_peak_memory(),
                        active_mlx_bytes=mx.get_active_memory(),
                        cache_mlx_bytes=mx.get_cache_memory(),
                    )
        require(
            len(rows) == len(cases) == 210
            and [row["source_id"] for row in rows] == [case["source_id"] for case in cases],
            "incomplete cohort predictions",
        )
        require(
            all(row["finish_reason"] != "generation_error" for row in rows),
            "generation failed for one or more cases; raw output preserved",
        )
        generation_seconds = time.monotonic() - generation_started
        score = score_rows(cases, rows, references, databases)
        after = {db_id: database_hash(path) for db_id, path in databases.items()}
        require(after == before, "database changed during base generation or scoring")
        score.update(
            recorded_utc=now(),
            predictions_sha256=sha(run_dir / "predictions.jsonl"),
            config_sha256=sha(run_dir / "config.json"),
            database_sha256_after=after,
            databases_unchanged=True,
        )
        write_json(run_dir / "score.json", score)
        summary.update(
            status="passed",
            completed_utc=now(),
            case_count=len(rows),
            generation_errors=sum(row["finish_reason"] == "generation_error" for row in rows),
            finish_reason_counts=dict(Counter(row["finish_reason"] for row in rows)),
            load_seconds=load_seconds,
            load_peak_mlx_bytes=load_peak,
            inference_peak_mlx_bytes=mx.get_peak_memory(),
            inference_active_mlx_bytes=mx.get_active_memory(),
            inference_cache_mlx_bytes=mx.get_cache_memory(),
            generation_seconds=generation_seconds,
            predictions_sha256=sha(run_dir / "predictions.jsonl"),
            config_sha256=sha(run_dir / "config.json"),
            score_sha256=sha(run_dir / "score.json"),
            database_sha256_after=after,
            databases_unchanged=True,
        )
        event(
            run_dir,
            "scored",
            correct=score["correct"],
            validator_pass=score["normalized_validator_pass"],
            raw_format_accepted=score["raw_format_accepted"],
            empty_matches=score["empty_matches"],
        )
    except Exception as exc:
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        event(run_dir, "failed", error_type=type(exc).__name__)
    summary["total_elapsed_seconds"] = time.monotonic() - started
    write_json(run_dir / "summary.json", summary)
    event(run_dir, "finalized", status=summary["status"])
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
