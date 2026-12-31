"""Offline guards for loading and comparing the approved run artifacts."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_paired_cohort_evaluation import (  # noqa: E402
    COHORT_SHA,
    LORA,
    NUM_LAYERS,
    score_metrics,
    sha,
    verify_best,
    verify_interrupted_prefix,
    verify_predictions,
    write_json,
)


def test_raw_predictions_must_follow_frozen_case_order():
    cases = [{"source_id": source, "db_id": "db"} for source in ("a", "b")]
    rows = [
        case
        | {
            "output": "SELECT 1",
            "finish_reason": "stop",
            "prompt_token_ids": [1, 2],
            "prompt_tokens": 2,
        }
        for case in cases
    ]
    verify_predictions(rows, cases)
    with pytest.raises(ValueError, match="order differ"):
        verify_predictions(list(reversed(rows)), cases)
    with pytest.raises(ValueError, match="finish reason"):
        verify_predictions([rows[0] | {"finish_reason": "generation_error"}, rows[1]], cases)


def test_best_checkpoint_checks_all_artifact_hashes(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    run = tmp_path / "training"
    checkpoint = run / "checkpoints/step-00100"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapters.safetensors").write_bytes(b"adapter fixture")
    (checkpoint / "optimizer.safetensors").write_bytes(b"optimizer fixture")
    write_json(
        checkpoint / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": NUM_LAYERS,
            "lora_parameters": LORA,
        },
    )
    manifest = {
        "step": 100,
        "validation_loss": 0.5,
        "relative_path": "checkpoints/step-00100",
        "adapter_sha256": sha(checkpoint / "adapters.safetensors"),
        "adapter_config_sha256": sha(checkpoint / "adapter_config.json"),
        "optimizer_sha256": sha(checkpoint / "optimizer.safetensors"),
    }
    write_json(checkpoint / "checkpoint.json", manifest)
    manifest["checkpoint_manifest_sha256"] = sha(checkpoint / "checkpoint.json")
    final = manifest | {"step": 400, "validation_loss": 0.6}
    base_files = dict.fromkeys(("config", "predictions", "score", "summary"), "0" * 64)
    write_json(run / "configuration.json", {"state": "locked_before_model_load"})
    events = run / "events.jsonl"
    training_pid = os.getpid() + 1
    events.write_text(
        json.dumps({"stage": "started", "pid": training_pid}) + "\n", encoding="utf-8"
    )
    write_json(
        run / "result.json",
        {
            "status": "passed",
            "stop_reason": "early_stopping",
            "completed_updates": 400,
            "configuration_sha256": sha(run / "configuration.json"),
            "event_log_sha256": sha(run / "events.jsonl"),
            "checkpoints": [manifest, final],
            "best_checkpoint": manifest,
            "final_checkpoint": final,
            "base_run": {
                "path": str(base),
                "cohort_sha256": COHORT_SHA,
                **{f"{name}_sha256": digest for name, digest in base_files.items()},
            },
        },
    )
    args = SimpleNamespace(training_run=run, base_run=base)
    assert verify_best(args, base_files) == (checkpoint.resolve(), manifest, training_pid)
    completed = json.loads((run / "result.json").read_text())
    interrupted = completed | {
        "status": "interrupted",
        "stop_reason": "external_sigkill",
        "training_run": str(run.resolve()),
        "completed_updates": 483,
        "watchdog_path": str(tmp_path / "watchdog.jsonl"),
        "console_path": str(tmp_path / "console.log"),
    }
    (run / "result.json").write_text(json.dumps(interrupted))
    with pytest.raises(ValueError, match="successful completion"):
        verify_best(args, base_files)
    (run / "result.json").write_text(json.dumps(completed))
    interruption_file = tmp_path / "interruption.json"
    write_json(interruption_file, interrupted)
    args.interrupted_training_evidence = interruption_file
    monkeypatch.setattr(
        "run_paired_cohort_evaluation.interrupted_training_report", lambda *_args: interrupted
    )
    assert verify_best(args, base_files) == (checkpoint.resolve(), manifest, training_pid)
    interruption_file.write_text(json.dumps(interrupted | {"completed_updates": 484}))
    with pytest.raises(ValueError, match="disagrees with preserved"):
        verify_best(args, base_files)
    del args.interrupted_training_evidence
    (checkpoint / "adapters.safetensors").write_bytes(b"modified fixture")
    with pytest.raises(ValueError, match="artifact mismatch: adapters.safetensors"):
        verify_best(args, base_files)
    events.write_text(json.dumps({"stage": "started", "pid": os.getpid()}) + "\n", encoding="utf-8")
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result["event_log_sha256"] = sha(events)
    result_path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh process relative to training"):
        verify_best(args, base_files)


def test_interrupted_updates_reject_replayed_or_missing_consumption():
    order = ["a", "b", "c", "d"]
    rows = [{"step": i, "source_id": key} for i, key in enumerate(order[:3], 1)]
    verify_interrupted_prefix(rows, order)
    for invalid in (
        rows[1:],
        rows + [rows[-1]],
        list(reversed(rows)),
        rows[:2] + [{"step": 3, "source_id": "b"}],
    ):
        with pytest.raises(ValueError, match="exact unique frozen-order prefix"):
            verify_interrupted_prefix(invalid, order)


def test_empty_matches_and_executed_result_mismatches_remain_separate():
    template = {
        "status": "scored",
        "correct": False,
        "empty_match": False,
        "validator_pass": True,
        "raw_format_accepted": True,
    }
    metrics = score_metrics(
        [
            template | {"correct": True, "empty_match": True},
            template,
            template | {"status": "execution_error"},
            template
            | {"status": "invalid_sql", "validator_pass": False, "raw_format_accepted": False},
        ]
    )
    assert metrics["execution_accuracy"] == 0.25
    assert metrics["completed_sql_executions"] == 2
    assert metrics["empty_result_matches"] == 1
    assert metrics["nonempty_result_matches"] == 0
    assert metrics["failure_counts"]["executed_result_mismatch"] == 1
