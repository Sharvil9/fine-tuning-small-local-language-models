#!/usr/bin/env python3
"""Load the best main-run adapter and score the frozen internal cohort."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

from run_frozen_cohort import (
    COHORT_SHA,
    GENERATION,
    POLICY_SHA,
    REPO,
    REVISION,
    ROOT,
    SAFETY,
    append,
    build_databases,
    checked_cases,
    database_hash,
    generate_response,
    now,
    prompt_tokens,
    sha,
)
from run_main_training import (
    CHECKPOINT_INTERVAL,
    EARLY_STOP,
    LORA,
    MAX_UPDATES,
    NUM_LAYERS,
    SEQUENCE_AUDIT,
    early_stopping,
    frozen_order,
    resume_history,
)
from run_qlora_smoke import MEMORY_LIMIT, event, require, verify_inputs, write_json

from project01.evaluation import PredictionRun, score_paired
from project01.prediction_format import POLICY_ID


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def runtime_versions() -> dict[str, str]:
    return {
        name: importlib.metadata.version(name)
        for name in ("mlx", "mlx-lm", "transformers", "sqlglot")
    }


def verify_predictions(rows: list[dict], cases: list[dict]) -> None:
    identity = [(r["source_id"], r["db_id"]) for r in cases]
    require(
        len(rows) == len(identity) and len(set(identity)) == len(identity),
        "missing or duplicate frozen cases",
    )
    require(
        [(r["source_id"], r["db_id"]) for r in rows] == identity,
        "prediction case identities or order differ from the frozen cohort",
    )
    for row in rows:
        tokens = row["prompt_token_ids"]
        require(
            isinstance(row["output"], str) and row["finish_reason"] in {"stop", "length"},
            "missing raw prediction or MLX-LM finish reason",
        )
        require(
            isinstance(tokens, list)
            and 0 < len(tokens) == row["prompt_tokens"]
            and all(type(token) is int and token >= 0 for token in tokens),
            "missing or invalid saved prompt tokens",
        )


def verify_base(args, cases: list[dict], before: dict, provenance: dict):
    base = args.base_run.resolve(strict=True)
    files = {name: sha(base / f"{name}.json") for name in ("config", "summary", "score")}
    files.update(predictions=sha(base / "predictions.jsonl"), prompts=sha(base / "prompts.jsonl"))
    summary = read_json(base / "summary.json")
    require(
        summary["status"] == "passed"
        and summary["kind"] == "frozen_base_cohort"
        and summary["case_count"] == 210
        and summary["generation_errors"] == 0,
        "frozen base run did not complete successfully",
    )
    for name in ("config", "predictions", "score"):
        require(files[name] == summary[f"{name}_sha256"], f"base {name} hash mismatch")

    config = read_json(base / "config.json")
    shared = config["shared"]
    require(
        config["kind"] == "frozen_base_cohort"
        and config["cohort_case_count"] == 210
        and config["configuration_state"] == "locked_before_generation",
        "base configuration was not locked before generation",
    )
    inputs = {
        "cohort_sha256": args.cohort,
        "cohort_policy_sha256": ROOT / "docs/scoring-policy-single-fence-v1.md",
        "model_provenance_sha256": args.model_manifest,
        "token_audit_sha256": args.token_audit,
        "gold_audit_sha256": args.gold_audit,
        "data_manifest_sha256": args.prepared_dir / "manifest.json",
        "validation_sha256": args.prepared_dir / "training/valid.jsonl",
        "script_sha256": Path(__file__).with_name("run_frozen_cohort.py"),
    }
    for key, path in inputs.items():
        require(config[key] == sha(path), f"base configuration mismatch: {key}")
    require(
        config["cohort_sha256"] == COHORT_SHA and config["policy_sha256"] == POLICY_SHA,
        "base cohort or policy is not the registered version",
    )
    require(
        config["versions"] == runtime_versions()
        and config["python"] == sys.version
        and config["platform"] == platform.platform(),
        "base inference runtime mismatch",
    )
    model_manifest = read_json(args.model_manifest)
    tokenizer_files = {
        name: item["sha256"]
        for name, item in model_manifest["files"].items()
        if Path(name).name.startswith("tokenizer")
        or name in {"added_tokens.json", "special_tokens_map.json"}
    }
    require(tokenizer_files == config["tokenizer"]["artifacts"], "base tokenizer artifacts differ")
    tokenizer_hash = hashlib.sha256(
        json.dumps(tokenizer_files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    expected = {
        "base_model": REPO,
        "base_revision": REVISION,
        "model_weights_sha256": model_manifest["expected_weights_sha256"],
        "tokenizer_revision": REVISION,
        "tokenizer_sha256": tokenizer_hash,
        "dataset_sha256": provenance["dataset_manifest_sha256"],
        "schema_serializer": "schema-only-v1",
        "schema_serializer_sha256": sha(ROOT / "src/project01/data.py"),
        "validator_sha256": sha(ROOT / "src/project01/sql_safety.py"),
        "prompt_sha256": files["prompts"],
        "scoring_policy": POLICY_ID,
        "scoring_policy_sha256": POLICY_SHA,
        "normalizer_sha256": sha(ROOT / "src/project01/prediction_format.py"),
        "scorer_sha256": sha(ROOT / "src/project01/evaluation.py"),
        "sql_worker_sha256": sha(ROOT / "src/project01/sql_worker.py"),
        "decoding": GENERATION,
        "safety": SAFETY,
    }
    require(
        all(shared[key] == val for key, val in expected.items())
        and config["generation"] == GENERATION,
        "base shared inference configuration differs",
    )
    require(
        config["database_sha256_before"] == before == summary["database_sha256_after"],
        "database snapshots differ from the base run",
    )

    prompts = read_jsonl(base / "prompts.jsonl")
    require(
        prompts
        == [
            {"source_id": c["source_id"], "db_id": c["db_id"], "messages": [c["messages"][0]]}
            for c in cases
        ],
        "base prompts differ from frozen prepared messages",
    )
    rows = read_jsonl(base / "predictions.jsonl")
    verify_predictions(rows, cases)
    return config, rows, files


def verify_interrupted_prefix(updates, order):
    require(
        0 < len(updates) < MAX_UPDATES
        and [row["step"] for row in updates] == list(range(1, len(updates) + 1))
        and [row["source_id"] for row in updates] == order[: len(updates)]
        and len(set(row["source_id"] for row in updates)) == len(updates),
        "interrupted updates are not the exact unique frozen-order prefix",
    )


def interrupted_training_report(run: Path, watchdog: Path, console: Path) -> dict:
    """Derive an audit from preserved artifacts; never manufacture training success."""
    run = run.resolve(strict=True)
    require(not (run / "result.json").exists(), "interrupted run already has a result")
    config = read_json(run / "configuration.json")
    require(
        config["script_sha256"] == sha(Path(__file__).with_name("run_main_training.py")),
        "interrupted training source changed",
    )
    for name, expected in config["input_sha256"].items():
        require(sha(ROOT / name) == expected, f"interrupted training input changed: {name}")
    order = read_json(run / "training_order.json")["source_ids"]
    require(
        order == frozen_order(order)
        and sha(run / "training_order.json") == config["training_order_sha256"]
        and sha(run / "validation_probes.json") == config["validation_probes_sha256"],
        "interrupted training order or probes changed",
    )
    audit = {
        row["source_id"]: row for row in read_json(SEQUENCE_AUDIT)["splits"]["train"]["records"]
    }
    training = [
        (key, [0] * audit[key]["full_tokens"], audit[key]["prompt_tokens"]) for key in order
    ]
    source = Path(config["resume"]["source_run"]).resolve(strict=True)
    previous = resume_history(source, {k: v for k, v in config.items() if k != "resume"}, training)
    require(
        previous["hashes"] == config["resume"]["source_artifact_sha256"],
        "interrupted run original history hashes changed",
    )
    events = read_jsonl(run / "events.jsonl")
    imported = [row for row in events if "imported_from" in row]
    require(
        all(row["imported_from"] == str(source) for row in imported)
        and [{k: v for k, v in row.items() if k != "imported_from"} for row in imported]
        == [
            row
            for row in previous["events"]
            if row["stage"] in {"update", "validation_loss", "checkpoint_saved"}
        ],
        "interrupted run imported history differs from original",
    )
    restore = [row for row in events if row["stage"] == "resume_state_verified"]
    require(
        len(restore) == 1
        and restore[0]["exact_tensor_equality"] is True
        and restore[0]["optimizer_step"] == previous["step"]
        and restore[0]["adapter_tensors"] == 112
        and restore[0]["optimizer_tensors"] == 226
        and restore[0]["saved_validation_loss"]
        == previous["result"]["final_checkpoint"]["validation_loss"]
        and abs(restore[0]["validation_loss"] - restore[0]["saved_validation_loss"]) <= 1e-6,
        "interrupted run lacks verified exact state restoration",
    )
    updates = [row for row in events if row["stage"] == "update"]
    verify_interrupted_prefix(updates, order)
    require(events[-1] == updates[-1], "interrupted run has an unexpected terminal event")
    for row in updates:
        lengths = audit[row["source_id"]]
        require(
            row["tokens"] == lengths["full_tokens"]
            and row["supervised_tokens"] == lengths["supervised_tokens"]
            and math.isfinite(row["loss"])
            and math.isfinite(row["gradient_norm"])
            and row["peak_mlx_bytes"] <= MEMORY_LIMIT,
            "interrupted run has invalid masks, numerical state, or memory evidence",
        )
    saved = [row for row in events if row["stage"] == "checkpoint_saved"]
    validations = [row for row in events if row["stage"] == "validation_loss"]
    require(
        [row["step"] for row in saved]
        == list(range(CHECKPOINT_INTERVAL, len(updates) + 1, CHECKPOINT_INTERVAL))
        and [row["step"] for row in validations] == [0] + [row["step"] for row in saved],
        "interrupted checkpoint or validation history is incomplete",
    )
    checkpoints = []
    best, consecutive = validations[0]["loss"], 0
    for logged, validation in zip(saved, validations[1:], strict=True):
        path = (run / logged["relative_path"]).resolve(strict=True)
        require(path.is_relative_to(run / "checkpoints"), "interrupted checkpoint escaped run")
        metadata = read_json(path / "checkpoint.json")
        metadata["checkpoint_manifest_sha256"] = sha(path / "checkpoint.json")
        require(
            all(logged[key] == value for key, value in metadata.items()),
            "interrupted checkpoint manifest disagrees with log",
        )
        for key, filename in (
            ("adapter_sha256", "adapters.safetensors"),
            ("optimizer_sha256", "optimizer.safetensors"),
            ("adapter_config_sha256", "adapter_config.json"),
        ):
            require(sha(path / filename) == metadata[key], "interrupted checkpoint hash mismatch")
        best, consecutive = early_stopping(best, validation["loss"], consecutive)
        require(
            metadata["validation_loss"] == validation["loss"]
            and consecutive == logged["consecutive_deterioration"]
            and consecutive < EARLY_STOP["consecutive_checkpoints"],
            "interrupted training had already violated early stopping",
        )
        checkpoints.append(metadata)
    final_watch = read_jsonl(watchdog)[-1]["final"]
    require(
        final_watch["exit_code"] == 137
        and final_watch["stop_reason"] is None
        and "process terminated by signal 9" in console.read_text(),
        "interruption is not the recorded unclassified signal-9 termination",
    )
    return {
        "status": "interrupted",
        "stop_reason": "external_sigkill",
        "termination_cause": "unknown; no configured watchdog stop trigger",
        "training_run": str(run),
        "configuration_sha256": sha(run / "configuration.json"),
        "event_log_sha256": sha(run / "events.jsonl"),
        "base_run": config["base_run"],
        "completed_updates": len(updates),
        "unique_consumed_records": len(updates),
        "complete_one_pass": False,
        "matched_frozen_order_prefix": True,
        "best_checkpoint": min(checkpoints, key=lambda item: item["validation_loss"]),
        "final_checkpoint": checkpoints[-1],
        "checkpoints": checkpoints,
        "updates_after_last_durable_checkpoint": len(updates) - checkpoints[-1]["step"],
        "consecutive_deterioration": consecutive,
        "resume_state_verified": restore[0],
        "watchdog_path": str(watchdog.resolve()),
        "watchdog_sha256": sha(watchdog),
        "console_path": str(console.resolve()),
        "console_sha256": sha(console),
        "original_result_sha256": previous["hashes"]["result.json"],
        "evaluation_status_note": "Evaluates selected saved adapter from interrupted training.",
    }


def training_evidence_path(args):
    return getattr(args, "interrupted_training_evidence", None) or args.training_run / "result.json"


def verify_best(args, base_files: dict):
    run = args.training_run.resolve(strict=True)
    result = read_json(training_evidence_path(args))
    interrupted = getattr(args, "interrupted_training_evidence", None) is not None
    if interrupted:
        require(
            result["status"] == "interrupted" and result["training_run"] == str(run),
            "explicit interruption evidence is invalid",
        )
        require(
            result
            == interrupted_training_report(
                run, Path(result["watchdog_path"]), Path(result["console_path"])
            ),
            "interruption evidence disagrees with preserved training artifacts",
        )
    else:
        require(
            result["status"] == "passed"
            and result["stop_reason"] in {"one_pass", "early_stopping"},
            "main training lacks a successful completion or registered early stop",
        )
    require(
        result["configuration_sha256"] == sha(run / "configuration.json")
        and result["event_log_sha256"] == sha(run / "events.jsonl"),
        "training configuration or event log hash mismatch",
    )
    with (run / "events.jsonl").open(encoding="utf-8") as handle:
        launch = json.loads(handle.readline())
    training_pid = launch.get("pid")
    require(
        launch.get("stage") == "started"
        and type(training_pid) is int
        and training_pid > 0
        and training_pid != os.getpid(),
        "adapter evaluation must run in a fresh process relative to training",
    )
    source = result["base_run"]
    require(
        Path(source["path"]).resolve(strict=True) == args.base_run.resolve(strict=True)
        and source["cohort_sha256"] == COHORT_SHA
        and all(source[f"{name}_sha256"] == digest for name, digest in base_files.items()),
        "training run is not bound to these base predictions",
    )
    checkpoint = result["best_checkpoint"]
    step = checkpoint["step"]
    require(
        type(step) is int
        and 0 < step <= result["completed_updates"] <= MAX_UPDATES
        and math.isfinite(checkpoint["validation_loss"]),
        "invalid best checkpoint metadata",
    )
    checkpoints = result["checkpoints"]
    require(
        checkpoints[-1] == result["final_checkpoint"]
        and (
            checkpoints[-1]["step"] <= result["completed_updates"]
            if interrupted
            else checkpoints[-1]["step"] == result["completed_updates"]
        )
        and min(checkpoints, key=lambda item: item["validation_loss"]) == checkpoint,
        "best and final checkpoints disagree with the completed checkpoint series",
    )
    path = (run / checkpoint["relative_path"]).resolve(strict=True)
    require(path.is_relative_to(run / "checkpoints"), "best checkpoint path escapes training run")
    artifacts = {
        "adapter_sha256": "adapters.safetensors",
        "adapter_config_sha256": "adapter_config.json",
        "optimizer_sha256": "optimizer.safetensors",
        "checkpoint_manifest_sha256": "checkpoint.json",
    }
    for key, name in artifacts.items():
        file = path / name
        require(
            file.resolve(strict=True).is_relative_to(path) and sha(file) == checkpoint[key],
            f"best checkpoint artifact mismatch: {name}",
        )
    require(
        read_json(path / "checkpoint.json")
        == {key: val for key, val in checkpoint.items() if key != "checkpoint_manifest_sha256"},
        "best checkpoint manifest metadata mismatch",
    )
    config = read_json(path / "adapter_config.json")
    require(
        config["fine_tune_type"] == "lora"
        and config["num_layers"] == NUM_LAYERS
        and config["lora_parameters"] == LORA,
        "best adapter configuration differs from approved QLoRA",
    )
    return path, checkpoint, training_pid


def score_metrics(rows: list[dict]) -> dict:
    statuses = Counter(row["status"] for row in rows)
    count = len(rows)
    correct = sum(row["correct"] for row in rows)
    empty = sum(row["empty_match"] for row in rows)
    return {
        "case_count": count,
        "normalized_parse_and_validator_pass": sum(row["validator_pass"] for row in rows),
        "completed_sql_executions": statuses["scored"],
        "correct": correct,
        "execution_accuracy": correct / count,
        "empty_result_matches": empty,
        "nonempty_result_matches": correct - empty,
        "raw_format_accepted": sum(row["raw_format_accepted"] for row in rows),
        "failure_counts": {
            "generation_truncated_or_unfinished": statuses["generation_truncated_or_unfinished"],
            "invalid_sql": statuses["invalid_sql"],
            "execution_error": statuses["execution_error"],
            "result_truncated": statuses["truncated"],
            "executed_result_mismatch": statuses["scored"] - correct,
        },
    }


def verify_base_rescore(saved: list[dict], paired: list[dict]) -> None:
    fields = ("validator_pass", "raw_format_accepted", "correct", "empty_match")
    for before, row in zip(saved, paired, strict=True):
        after = row["base"]
        before_status = {"result_truncated": "truncated"}.get(before["status"], before["status"])
        require(
            (before["source_id"], before["db_id"]) == (row["source_id"], row["db_id"])
            and before_status == after["status"]
            and all(before[field] == after[field] for field in fields),
            f"paired base rescore differs from frozen score: {row['source_id']}",
        )


def fresh_load_and_predict(args, cases, base_config, base_rows, adapter_dir, training_pid, run_dir):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    mx.set_memory_limit(MEMORY_LIMIT)
    mx.reset_peak_memory()
    mx.random.seed(GENERATION["seed"])
    model_dir = str(args.model_dir.resolve(strict=True))
    probe_tokens = base_rows[0]["prompt_token_ids"]
    base, _ = load(model_dir, lazy=False, trust_remote_code=False)
    base.eval()
    base_logits = base(mx.array([probe_tokens]))[0, -1, :].astype(mx.float32)
    mx.eval(base_logits)
    require(bool(mx.all(mx.isfinite(base_logits)).item()), "non-finite fresh base logits")
    del base
    gc.collect()
    mx.clear_cache()

    model, tokenizer = load(
        model_dir, adapter_path=str(adapter_dir), lazy=False, trust_remote_code=False
    )
    model.eval()
    model_params = {
        key: val
        for key, val in tree_flatten(model.parameters())
        if key.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
    }
    adapter = mx.load(str(adapter_dir / "adapters.safetensors"))
    require(
        model_params and set(model_params) == set(adapter),
        "loaded adapter parameter set differs from best checkpoint",
    )
    equal = mx.stack(
        [
            mx.all(model_params[name] == val) & mx.all(mx.isfinite(val))
            for name, val in adapter.items()
        ]
    )
    require(bool(mx.all(equal).item()), "loaded adapter tensors differ from saved tensors")
    adapted_logits = model(mx.array([probe_tokens]))[0, -1, :].astype(mx.float32)
    mx.eval(adapted_logits)
    require(bool(mx.all(mx.isfinite(adapted_logits)).item()), "non-finite adapted logits")
    delta = mx.abs(adapted_logits - base_logits)
    shift = float(mx.max(delta).item())
    require(math.isfinite(shift) and shift > 0, "loaded adapter has no effect on fresh base logits")
    require(mx.get_peak_memory() <= MEMORY_LIMIT, "MLX peak exceeds 16 GiB soft limit")
    probe = {
        "status": "passed",
        "pid": os.getpid(),
        "training_pid": training_pid,
        "fresh_process_relative_to_training": True,
        "source_id": cases[0]["source_id"],
        "adapter_sha256": sha(adapter_dir / "adapters.safetensors"),
        "prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(probe_tokens, separators=(",", ":")).encode()
        ).hexdigest(),
        "adapter_parameter_tensors": len(adapter),
        "all_adapter_tensors_match": True,
        "max_abs_logit_shift": shift,
        "mean_abs_logit_shift": float(mx.mean(delta).item()),
        "base_top_token": int(mx.argmax(base_logits).item()),
        "adapted_top_token": int(mx.argmax(adapted_logits).item()),
        "base_logits_sha256": hashlib.sha256(np.asarray(base_logits).tobytes()).hexdigest(),
        "adapted_logits_sha256": hashlib.sha256(np.asarray(adapted_logits).tobytes()).hexdigest(),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    write_json(run_dir / "adapter_reload_probe.json", probe)
    event(run_dir, "fresh_adapter_verified", **probe)
    del model_params, adapter, equal, base_logits, adapted_logits, delta

    template = tokenizer.chat_template
    template_hash = hashlib.sha256(
        json.dumps(template, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    require(
        template == base_config["tokenizer"]["chat_template"]
        and template_hash
        == base_config["tokenizer"]["chat_template_sha256"]
        == base_config["shared"]["chat_template_sha256"]
        and tokenizer.model_max_length == base_config["tokenizer"]["model_max_length"],
        "adapted tokenizer chat template differs from frozen base template",
    )
    prompts = [prompt_tokens(tokenizer, case["messages"][0]) for case in cases]
    require(
        prompts == [row["prompt_token_ids"] for row in base_rows],
        "adapted prompt tokens differ from frozen base prompt tokens",
    )
    event(run_dir, "all_prompt_tokens_verified", count=len(prompts))
    mx.random.seed(GENERATION["seed"])
    sampler = make_sampler(temp=GENERATION["temperature"])
    rows = []
    started = time.monotonic()
    with (run_dir / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for index, (case, prompt) in enumerate(zip(cases, prompts, strict=True), 1):
            started_one = time.monotonic()
            row = {
                "source_id": case["source_id"],
                "db_id": case["db_id"],
                "prompt_token_ids": prompt,
                "prompt_tokens": len(prompt),
                "started_utc": now(),
            }
            try:
                row.update(generate_response(model, tokenizer, prompt, sampler))
            except Exception as exc:
                row.update(
                    output="",
                    finish_reason="generation_error",
                    error=f"{type(exc).__name__}: {exc}"[:1000],
                )
            row.update(elapsed_seconds=time.monotonic() - started_one, finished_utc=now())
            append(output, row)
            rows.append(row)
            require(
                row["finish_reason"] in {"stop", "length"},
                f"adapted generation failed on {row['source_id']}",
            )
            require(mx.get_peak_memory() <= MEMORY_LIMIT, "MLX peak exceeds 16 GiB soft limit")
            if index % 10 == 0 or index == len(cases):
                event(
                    run_dir,
                    "generation_progress",
                    completed=index,
                    total=len(cases),
                    peak_mlx_bytes=mx.get_peak_memory(),
                )
    verify_predictions(rows, cases)
    return rows, {
        "generation_seconds": time.monotonic() - started,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "reload_probe": probe,
    }


def run(args, run_dir: Path) -> dict:
    provenance = verify_inputs(
        args.model_dir, args.model_manifest, args.prepared_dir, args.token_audit
    )
    cases, manifest, _ = checked_cases(args.prepared_dir, args.cohort, args.gold_audit)
    databases, before = build_databases(cases, manifest)
    base_config, base_rows, base_files = verify_base(args, cases, before, provenance)
    adapter_dir, checkpoint, training_pid = verify_best(args, base_files)
    training_path = training_evidence_path(args)
    training_result = sha(training_path)
    training_outcome = read_json(training_path)["status"]
    config_path = run_dir / "config.json"
    write_json(
        config_path,
        {
            "configuration_state": "locked_before_generation",
            "created_utc": now(),
            "command_argv": sys.argv,
            "kind": "frozen_adapted_cohort",
            "fresh_process_pid": os.getpid(),
            "training_pid": training_pid,
            "fresh_process_relative_to_training": True,
            "shared": base_config["shared"],
            "base_run_directory": str(args.base_run.resolve(strict=True)),
            "base_artifact_sha256": base_files,
            "database_sha256_before": before,
            "cohort_sha256": COHORT_SHA,
            "policy_sha256": POLICY_SHA,
            "training_run_directory": str(args.training_run.resolve(strict=True)),
            "training_outcome": training_outcome,
            "training_evidence_path": str(training_path.resolve(strict=True)),
            "training_result_sha256": training_result,
            "best_checkpoint": checkpoint,
            "versions": runtime_versions(),
            "script_sha256": sha(Path(__file__)),
        },
    )
    adapted_rows, evidence = fresh_load_and_predict(
        args, cases, base_config, base_rows, adapter_dir, training_pid, run_dir
    )

    def prediction_run(rows, adapter=None):
        return PredictionRun(
            predictions={row["source_id"]: row["output"] for row in rows},
            shared=base_config["shared"],
            adapter=adapter,
            finish_reasons={row["source_id"]: row["finish_reason"] for row in rows},
        )

    _, _, after_files = verify_base(args, cases, before, provenance)
    require(
        after_files == base_files and sha(training_path) == training_result,
        "base or training artifacts changed during adapted inference",
    )
    verify_best(args, base_files)
    require(
        all(database_hash(path) == before[db] for db, path in databases.items()),
        "database snapshot changed during adapted inference",
    )
    paired = score_paired(
        cases,
        databases,
        prediction_run(base_rows),
        prediction_run(adapted_rows, checkpoint["adapter_sha256"]),
        bootstrap_samples=10_000,
        seed=42,
    )
    require(paired["database_sha256"] == before, "database snapshot differs from the base run")
    verify_base_rescore(read_json(args.base_run / "score.json")["cases"], paired["cases"])
    paired.update(
        training_outcome=training_outcome,
        base=score_metrics([row["base"] for row in paired["cases"]]),
        adapted=score_metrics([row["adapted"] for row in paired["cases"]]),
        base_predictions_sha256=base_files["predictions"],
        adapted_predictions_sha256=sha(run_dir / "predictions.jsonl"),
        best_checkpoint_step=checkpoint["step"],
        best_checkpoint_adapter_sha256=checkpoint["adapter_sha256"],
        cohort_sha256=COHORT_SHA,
        gold_value_substitution=False,
        raw_output_changed_cases=sum(
            left["output"] != right["output"]
            for left, right in zip(base_rows, adapted_rows, strict=True)
        ),
        finish_reason_counts={
            "base": dict(Counter(row["finish_reason"] for row in base_rows)),
            "adapted": dict(Counter(row["finish_reason"] for row in adapted_rows)),
        },
    )
    paired["limitations"].append(
        "Database-balanced internal 210-case sample. 21 cases were observed in the base pilot."
    )
    if training_outcome == "interrupted":
        paired["limitations"].append(
            "Training was terminated by signal 9 before the one-pass or early-stop boundary; "
            "this comparison evaluates its saved best checkpoint, not a completed experiment."
        )
    write_json(run_dir / "paired_score.json", paired)
    return {
        "status": "passed",
        "training_outcome": training_outcome,
        "case_count": len(cases),
        "base": paired["base"],
        "adapted": paired["adapted"],
        "delta_percentage_points": paired["delta_percentage_points"],
        "raw_output_changed_cases": paired["raw_output_changed_cases"],
        "config_sha256": sha(config_path),
        "paired_score_sha256": sha(run_dir / "paired_score.json"),
        "predictions_sha256": paired["adapted_predictions_sha256"],
        **evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "model-dir",
        "model-manifest",
        "prepared-dir",
        "token-audit",
        "cohort",
        "gold-audit",
        "base-run",
        "training-run",
        "run-dir",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--interrupted-training-evidence",
        type=Path,
        help="Explicitly evaluate an audited interrupted run, without training success.",
    )
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    run_dir = args.run_dir.resolve(strict=True)
    started = time.monotonic()
    event(run_dir, "started", pid=os.getpid(), command_argv=sys.argv)
    try:
        result = run(args, run_dir)
    except Exception as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
    result.update(total_elapsed_seconds=time.monotonic() - started, finished_utc=now())
    write_json(run_dir / "summary.json", result)
    event(run_dir, "finalized", status=result["status"])
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
