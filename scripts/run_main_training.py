#!/usr/bin/env python3
"""Execute the approved one-pass Gemma QLoRA experiment with frozen inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from run_multistep_pilot import COHORT_SHA, GOLD_SHA, choose_validation
from run_qlora_smoke import REPO, REVISION, WEIGHTS_SHA, digest, event, require, write_json
from run_qlora_smoke import verify_inputs as verify_model_and_audit

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/gemma-3-text-4b-it-4bit"
MODEL_MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
PREPARED = ROOT / "data/processed/spider-v1"
TOKEN_AUDIT = ROOT / "evidence/token-audit-20261106.json"
SEQUENCE_AUDIT = ROOT / "evidence/sequence-distribution-20261107.json"
COHORT = ROOT / "evidence/internal-val-stratified-210-v1.json"
GOLD_AUDIT = ROOT / "evidence/gold-validation-uniform-20261106.json"
VALIDATION_SELECTION = ROOT / "runs/multistep-pilot-20261107/selection.json"
APPROVED_PROPOSAL = ROOT / "evidence/training-approval-proposal-20261109.md"
POLICY = ROOT / "docs/scoring-policy-single-fence-v1.md"

SEQUENCE_AUDIT_SHA = "fe58cab35205add99d81520eafd324ec24d199777f6f6832b62e064d4bdd658d"
VALIDATION_SELECTION_SHA = "dee949b801122f27e8db408503e0889ba8e5b101d73667f1b796ad6052ab0746"
EXPECTED_VERSIONS = {"mlx": "0.32.2", "mlx-lm": "0.32.2", "transformers": "5.22.1"}
SEED = 42
SEQUENCE_LIMIT = 3072
MAX_UPDATES = 5695
CHECKPOINT_INTERVAL = 100
MEMORY_LIMIT = 16 * 1024**3
NUM_LAYERS = 8
CLIP_NORM = 1.0
ADAM = {
    "learning_rate": 1e-5,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "bias_correction": False,
}
LORA = {
    "rank": 8,
    "scale": 8.0,
    "dropout": 0.0,
    "keys": [
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.gate_proj",
        "self_attn.o_proj",
        "self_attn.v_proj",
        "self_attn.k_proj",
        "self_attn.q_proj",
    ],
}
EARLY_STOP = {"relative_deterioration": 0.05, "consecutive_checkpoints": 3}
RESUME_VALIDATION_ATOL = 1e-6
ORIGINAL_SOURCE = ROOT / "evidence/run_main_training-before-resume-20261110.py.txt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def frozen_order(ids, expected_count=MAX_UPDATES):
    ids = sorted(ids)
    require(len(ids) == len(set(ids)) == expected_count, "training IDs are not a unique full pass")
    random.Random(SEED).shuffle(ids)
    return ids


def early_stopping(best_loss, current_loss, consecutive):
    require(math.isfinite(best_loss) and math.isfinite(current_loss), "nonfinite validation loss")
    limit = best_loss * (1.0 + EARLY_STOP["relative_deterioration"])
    consecutive = consecutive + 1 if current_loss > limit else 0
    return min(best_loss, current_loss), consecutive


def verify_base_run(base_run, cohort, model_provenance):
    paths = {
        name: base_run / name
        for name in (
            "config.json",
            "summary.json",
            "predictions.jsonl",
            "score.json",
            "prompts.jsonl",
        )
    }
    config = read_json(paths["config.json"])
    summary = read_json(paths["summary.json"])
    score = read_json(paths["score.json"])
    hashes = {name: digest(path) for name, path in paths.items()}
    require(
        summary.get("status") == "passed"
        and summary.get("case_count") == 210
        and summary.get("generation_errors") == 0,
        "completed base cohort required before training",
    )
    for name, key in (
        ("config.json", "config_sha256"),
        ("score.json", "score_sha256"),
        ("predictions.jsonl", "predictions_sha256"),
    ):
        require(summary.get(key) == hashes[name], f"base cohort {name} hash mismatch")
    require(
        config.get("cohort_sha256") == COHORT_SHA and score.get("case_count") == 210,
        "base cohort does not match frozen 210-case register",
    )
    require(
        config.get("model_provenance_sha256") == model_provenance["model_manifest_sha256"],
        "base model provenance differs from training",
    )
    require(
        config.get("data_manifest_sha256") == model_provenance["dataset_manifest_sha256"],
        "base cohort data manifest differs from training",
    )
    require(
        config.get("policy_sha256") == cohort["policy_sha256"] == digest(POLICY)
        and config["shared"]["scoring_policy"] == score["policy"] == "single-fence-v1",
        "base scoring policy does not match approved single-fence-v1",
    )
    require(
        config["shared"]["prompt_sha256"] == hashes["prompts.jsonl"],
        "base cohort prompt artifact hash mismatch",
    )
    require(
        summary.get("databases_unchanged") is True and score.get("databases_unchanged") is True,
        "base cohort database integrity failed",
    )
    expected = [(case["source_id"], case["db_id"]) for case in cohort["cases"]]
    predictions = read_jsonl(paths["predictions.jsonl"])
    for rows in (predictions, score["cases"], read_jsonl(paths["prompts.jsonl"])):
        require(
            [(row["source_id"], row["db_id"]) for row in rows] == expected,
            "base artifact differs from frozen cohort order or coverage",
        )
    require(
        all(
            isinstance(row.get("output"), str)
            and isinstance(row.get("finish_reason"), str)
            and row["finish_reason"]
            for row in predictions
        ),
        "base raw predictions invalid",
    )
    return {
        "path": str(base_run.resolve()),
        "config_sha256": hashes["config.json"],
        "predictions_sha256": hashes["predictions.jsonl"],
        "score_sha256": hashes["score.json"],
        "summary_sha256": hashes["summary.json"],
        "prompts_sha256": hashes["prompts.jsonl"],
        "cohort_sha256": COHORT_SHA,
    }


def encode_record(row, tokenizer, audit):
    source = row["source_id"]
    messages = row["messages"]
    require(
        source.startswith("train_spider.json:")
        and len(messages) == 2
        and messages[0]["role"] == "user"
        and messages[1]["role"] == "assistant"
        and row.get("tools") is None
        and messages[1]["content"].strip(),
        f"unexpected prepared chat structure: {source}",
    )
    settings = {"tools": None, "tokenize": True, "truncation": False, "return_dict": False}
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **settings)
    prefix = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, **settings)
    empty = tokenizer.apply_chat_template(
        [messages[0], {**messages[1], "content": ""}], add_generation_prompt=False, **settings
    )
    require(
        0 < len(prefix) < len(full) <= SEQUENCE_LIMIT
        and full[: len(prefix)] == prefix
        and full != empty,
        f"excess length, answer mask mismatch or empty completion: {source}",
    )
    observed = (row["db_id"], len(full), len(prefix), len(full) - len(prefix))
    expected = (
        audit["db_id"],
        audit["full_tokens"],
        audit["prompt_tokens"],
        audit["supervised_tokens"],
    )
    require(observed == expected, f"untruncated tokenization differs from approved audit: {source}")
    return source, full, len(prefix)


def read_split(rows, split_audit, input_hash, expected_count):
    row_by_id = {row["source_id"]: row for row in rows}
    audit_by_id = {row["source_id"]: row for row in split_audit["records"]}
    require(
        split_audit["input_sha256"] == input_hash
        and len(rows) == len(row_by_id) == len(audit_by_id) == expected_count
        and set(row_by_id) == set(audit_by_id),
        "token audit and prepared records differ",
    )
    return row_by_id, audit_by_id


def memory_sample(mx):
    sample = {
        "peak_mlx_bytes": mx.get_peak_memory(),
        "active_mlx_bytes": mx.get_active_memory(),
        "cache_mlx_bytes": mx.get_cache_memory(),
    }
    require(sample["peak_mlx_bytes"] <= MEMORY_LIMIT, "MLX peak exceeded the 16 GiB soft limit")
    return sample


def save_checkpoint(run_dir, step, loss, adapter_weights, optimizer_state, mx, tree_flatten):
    relative = Path("checkpoints") / f"step-{step:05d}"
    path = run_dir / relative
    path.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(path / "adapters.safetensors"), adapter_weights)
    mx.save_safetensors(str(path / "optimizer.safetensors"), dict(tree_flatten(optimizer_state)))
    write_json(
        path / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": NUM_LAYERS,
            "lora_parameters": LORA,
        },
    )
    metadata = {
        "step": step,
        "relative_path": str(relative),
        "validation_loss": loss,
        "adapter_sha256": digest(path / "adapters.safetensors"),
        "adapter_config_sha256": digest(path / "adapter_config.json"),
        "optimizer_sha256": digest(path / "optimizer.safetensors"),
    }
    write_json(path / "checkpoint.json", metadata)
    return {**metadata, "checkpoint_manifest_sha256": digest(path / "checkpoint.json")}


def inputs(base_run):
    provenance = verify_model_and_audit(MODEL_DIR, MODEL_MANIFEST, PREPARED, TOKEN_AUDIT)
    manifest = read_json(PREPARED / "manifest.json")
    valid = PREPARED / "training/valid.jsonl"
    require(
        digest(valid) == manifest["output_sha256"]["training/valid.jsonl"],
        "validation data hash mismatch",
    )
    for path, expected in (
        (SEQUENCE_AUDIT, SEQUENCE_AUDIT_SHA),
        (COHORT, COHORT_SHA),
        (GOLD_AUDIT, GOLD_SHA),
        (VALIDATION_SELECTION, VALIDATION_SELECTION_SHA),
    ):
        require(digest(path) == expected, f"frozen input changed: {path.name}")
    lengths = read_json(SEQUENCE_AUDIT)
    require(
        lengths["model_manifest_sha256"] == provenance["model_manifest_sha256"]
        and lengths["dataset_manifest_sha256"] == provenance["dataset_manifest_sha256"],
        "length evidence belongs to different inputs",
    )
    cohort = read_json(COHORT)
    base = verify_base_run(base_run, cohort, provenance)
    pinned = {
        Path(provenance["train_path"]): provenance["train_sha256"],
        valid: digest(valid),
        PREPARED / "manifest.json": provenance["dataset_manifest_sha256"],
        MODEL_MANIFEST: provenance["model_manifest_sha256"],
        TOKEN_AUDIT: provenance["token_audit_sha256"],
        SEQUENCE_AUDIT: SEQUENCE_AUDIT_SHA,
        COHORT: COHORT_SHA,
        GOLD_AUDIT: GOLD_SHA,
        VALIDATION_SELECTION: VALIDATION_SELECTION_SHA,
        POLICY: cohort["policy_sha256"],
        base_run / "config.json": base["config_sha256"],
        base_run / "predictions.jsonl": base["predictions_sha256"],
        base_run / "summary.json": base["summary_sha256"],
        base_run / "prompts.jsonl": base["prompts_sha256"],
        base_run / "score.json": base["score_sha256"],
    }
    train, train_audit = read_split(
        read_jsonl(Path(provenance["train_path"])),
        lengths["splits"]["train"],
        provenance["train_sha256"],
        MAX_UPDATES,
    )
    validation, valid_audit = read_split(
        read_jsonl(valid), lengths["splits"]["valid"], pinned[valid], 1295
    )
    require(
        not (set(train) & set(validation))
        and not (
            {row["db_id"] for row in train.values()} & {row["db_id"] for row in validation.values()}
        ),
        "training and validation IDs or databases overlap",
    )
    paired_ids = {case["source_id"] for case in cohort["cases"]}
    gold_eligible = {
        row["source_id"] for row in read_json(GOLD_AUDIT)["results"] if row["status"] == "success"
    }
    fixed = [row["source_id"] for row in read_json(VALIDATION_SELECTION)["validation"]]
    recomputed = choose_validation(list(validation.values()), gold_eligible, paired_ids)
    require(
        len(fixed) == len(set(fixed)) == 21 and fixed == [row["source_id"] for row in recomputed],
        "validation probes changed",
    )
    return provenance, pinned, base, train, train_audit, validation, valid_audit, fixed


def check_inputs(pinned):
    for path, expected in pinned.items():
        require(digest(path) == expected, f"input changed during training: {path.name}")


def input_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def progress_print(*args, **kwargs):
    """Console delivery must not invalidate an already durable checkpoint."""
    try:
        print(*args, **kwargs)
    except BrokenPipeError:
        sys.stdout = open(os.devnull, "w")


def resume_history(source, config, training):
    """Accept only a closed-output failure immediately after a complete checkpoint."""
    old = read_json(source / "result.json")
    old_config = read_json(source / "configuration.json")
    hashes = {
        name: digest(source / name)
        for name in (
            "result.json",
            "configuration.json",
            "events.jsonl",
            "training_order.json",
            "validation_probes.json",
        )
    }
    require(
        old["status"] == "failed"
        and old["stop_reason"] == "guard_or_runtime_failure"
        and old["error"] == {"type": "BrokenPipeError", "message": "[Errno 32] Broken pipe"}
        and old["configuration_sha256"] == hashes["configuration.json"]
        and old["event_log_sha256"] == hashes["events.jsonl"],
        "resume requires a verified closed-output failure",
    )
    require(
        old_config["script_sha256"] == digest(ORIGINAL_SOURCE), "original runner source mismatch"
    )
    invocation = {"script_argv", "python_executable", "script_sha256"}
    require(
        {k: v for k, v in old_config.items() if k not in invocation}
        == {k: v for k, v in config.items() if k not in invocation},
        "resume configuration differs from the original approved run",
    )
    require(
        old["base_run"] == config["base_run"]
        and old["training_order_sha256"]
        == hashes["training_order.json"]
        == config["training_order_sha256"]
        and hashes["validation_probes.json"] == config["validation_probes_sha256"],
        "resume data ordering or validation probes differ",
    )
    history = read_jsonl(source / "events.jsonl")
    updates = [row for row in history if row["stage"] == "update"]
    checkpoints = old["checkpoints"]
    saved = [row for row in history if row["stage"] == "checkpoint_saved"]
    validations = [row for row in history if row["stage"] == "validation_loss"]
    step = old["completed_updates"]
    require(
        type(step) is int
        and 0 < step < MAX_UPDATES
        and step % CHECKPOINT_INTERVAL == 0
        and old["last_attempted_step"] == step
        and len(updates) == step
        and [row["step"] for row in updates] == list(range(1, step + 1))
        and [row["source_id"] for row in updates] == [row[0] for row in training[:step]]
        and old["final_checkpoint"] == checkpoints[-1]
        and checkpoints[-1]["step"] == step
        and history[-2] == saved[-1]
        and history[-1]["stage"] == "failed"
        and history[-1]["error"] == old["error"]
        and history[-1]["completed_updates"] == step,
        "resume is not at the exact final durable update boundary",
    )
    require(
        [row["step"] for row in checkpoints]
        == [row["step"] for row in saved]
        == list(range(CHECKPOINT_INTERVAL, step + 1, CHECKPOINT_INTERVAL))
        and [row["step"] for row in validations] == [0] + [row["step"] for row in saved]
        and validations[0]["loss"] == old["initial_validation_loss"]
        and old["best_checkpoint"] == min(checkpoints, key=lambda row: row["validation_loss"]),
        "resume checkpoint or validation history is incomplete",
    )
    for row, (_, full, offset) in zip(updates, training, strict=False):
        require(
            row["tokens"] == len(full)
            and row["supervised_tokens"] == len(full) - offset
            and math.isfinite(row["loss"])
            and math.isfinite(row["gradient_norm"])
            and row["peak_mlx_bytes"] <= MEMORY_LIMIT,
            "resume contains invalid input masks, losses, gradients or memory evidence",
        )
    best, consecutive = old["initial_validation_loss"], 0
    checkpoint_files = {}
    for checkpoint, logged, validation in zip(checkpoints, saved, validations[1:], strict=True):
        best, consecutive = early_stopping(best, validation["loss"], consecutive)
        require(
            all(logged[key] == value for key, value in checkpoint.items())
            and validation["loss"] == checkpoint["validation_loss"]
            and logged["consecutive_deterioration"] == consecutive
            and consecutive < EARLY_STOP["consecutive_checkpoints"],
            "resume history violated checkpoint selection or early stopping",
        )
        path = source / checkpoint["relative_path"]
        require(
            path.resolve(strict=True).is_relative_to(source / "checkpoints"),
            "resume checkpoint escaped source run",
        )
        for key, filename in (
            ("adapter_sha256", "adapters.safetensors"),
            ("optimizer_sha256", "optimizer.safetensors"),
            ("adapter_config_sha256", "adapter_config.json"),
            ("checkpoint_manifest_sha256", "checkpoint.json"),
        ):
            file = path / filename
            require(digest(file) == checkpoint[key], f"resume checkpoint hash mismatch: {file}")
            checkpoint_files[file] = checkpoint[key]
        require(
            read_json(path / "checkpoint.json")
            == {k: v for k, v in checkpoint.items() if k != "checkpoint_manifest_sha256"}
            and read_json(path / "adapter_config.json")
            == {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA},
            "resume checkpoint metadata differs",
        )
    return {
        "source": source,
        "result": old,
        "hashes": hashes,
        "events": history,
        "updates": updates,
        "step": step,
        "best": best,
        "consecutive": consecutive,
        "checkpoint_files": checkpoint_files,
    }


def import_resume_history(resume, run_dir):
    source = resume["source"]
    event(
        run_dir,
        "resume_history_import",
        source_run=str(source),
        source_artifact_sha256=resume["hashes"],
        imported_updates=resume["step"],
        note="Historical entries below were imported, not re-executed.",
    )
    for row in resume["events"]:
        if row["stage"] in {"update", "validation_loss", "checkpoint_saved"}:
            event(
                run_dir,
                row["stage"],
                **{k: v for k, v in row.items() if k != "stage"},
                imported_from=str(source),
            )
    for checkpoint in resume["result"]["checkpoints"]:
        relative = checkpoint["relative_path"]
        shutil.copytree(source / relative, run_dir / relative)
    for path, expected in resume["checkpoint_files"].items():
        require(
            digest(run_dir / path.relative_to(source)) == expected,
            "copied checkpoint differs from source",
        )


def restore_training_state(model, optimizer, path, step, mx, tree_flatten, tree_unflatten):
    parameters = dict(tree_flatten(model.trainable_parameters()))
    adapter = mx.load(str(path / "adapters.safetensors"))
    initial_state = dict(tree_flatten(optimizer.state))
    saved_state = mx.load(str(path / "optimizer.safetensors"))
    for loaded, expected, name in (
        (adapter, parameters, "adapter"),
        (saved_state, initial_state, "optimizer"),
    ):
        require(loaded.keys() == expected.keys(), f"restored {name} keys differ")
        require(
            all(
                value.shape == expected[key].shape and value.dtype == expected[key].dtype
                for key, value in loaded.items()
            ),
            f"restored {name} shape or dtype differs",
        )
        require(
            bool(
                mx.all(mx.stack([mx.all(mx.isfinite(value)) for value in loaded.values()])).item()
            ),
            f"restored {name} contains nonfinite values",
        )
    require(
        int(saved_state["step"].item()) == step
        and bool(mx.all(saved_state["learning_rate"] == initial_state["learning_rate"]).item()),
        "restored Adam step or learning rate differs",
    )
    model.update(tree_unflatten(list(adapter.items())))
    optimizer.state = tree_unflatten(list(saved_state.items()))
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    for restored, saved in (
        (dict(tree_flatten(model.trainable_parameters())), adapter),
        (dict(tree_flatten(optimizer.state)), saved_state),
    ):
        require(
            restored.keys() == saved.keys()
            and all(bool(mx.all(restored[key] == value).item()) for key, value in saved.items()),
            "saved training state did not reload exactly",
        )
    return {
        "adapter_tensors": len(adapter),
        "optimizer_tensors": len(saved_state),
        "optimizer_step": step,
        "exact_tensor_equality": True,
    }


def run(args, run_dir):
    started = time.monotonic()
    resume = None
    report = {
        "status": "failed",
        "completed_updates": 0,
        "checkpoints": [],
        "started_utc": datetime.now(UTC).isoformat(),
    }
    try:
        provenance, pinned, base, train, train_audit, validation, valid_audit, fixed = inputs(
            args.base_run
        )
        report["base_run"] = base
        versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
        require(versions == EXPECTED_VERSIONS, "MLX/MLX-LM/Transformers versions differ from pilot")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from mlx_lm.utils import load_tokenizer

        tokenizer = load_tokenizer(
            MODEL_DIR,
            tokenizer_config_extra={
                "trust_remote_code": False,
                "local_files_only": True,
            },
        )
        order = frozen_order(train)
        training = [encode_record(train[key], tokenizer, train_audit[key]) for key in order]
        probes = [encode_record(validation[key], tokenizer, valid_audit[key]) for key in fixed]
        check_inputs(pinned)
        watched_paths = list(pinned) + [
            MODEL_DIR / name for name in read_json(MODEL_MANIFEST)["files"]
        ]
        signatures = {path: input_signature(path) for path in watched_paths}
        order_path = run_dir / "training_order.json"
        write_json(
            order_path,
            {
                "source_ids": order,
                "seed": SEED,
                "algorithm": "lexical source IDs then Python Random(seed).shuffle",
            },
        )
        write_json(
            run_dir / "validation_probes.json",
            {
                "source_ids": fixed,
                "count": len(fixed),
                "separate_from_paired_evaluation": True,
                "loss": "token-weighted mean",
            },
        )
        config = {
            "state": "locked_before_model_load",
            "script_argv": sys.argv,
            "python_executable": sys.executable,
            "python": sys.version,
            "platform": platform.platform(),
            "versions": versions,
            "script_sha256": digest(Path(__file__)),
            "approved_proposal_sha256": digest(APPROVED_PROPOSAL),
            "model": {
                "repo": REPO,
                "revision": REVISION,
                "weights_sha256": WEIGHTS_SHA,
                "directory": str(MODEL_DIR),
                "quantization_bits": 4,
                "trust_remote_code": False,
                "lazy": False,
                "initial_adapter": None,
                "tokenizer_local_files_only": True,
                "model_config_overrides": None,
            },
            "provenance": provenance,
            "input_sha256": {str(path.relative_to(ROOT)): value for path, value in pinned.items()},
            "base_run": base,
            "seed": SEED,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "mask_prompt": True,
            "truncation": False,
            "padding": False,
            "max_sequence_length": SEQUENCE_LIMIT,
            "gradient_checkpointing": True,
            "loss": "mlx_lm.tuner.trainer.default_loss",
            "compiled_training_step": False,
            "fine_tune_type": "lora",
            "lora_parameters": LORA,
            "num_layers": NUM_LAYERS,
            "use_dora": False,
            "optimizer": {"name": "Adam", **ADAM},
            "gradient_clip_global_norm": CLIP_NORM,
            "max_updates": MAX_UPDATES,
            "epochs": 1,
            "checkpoint_interval": CHECKPOINT_INTERVAL,
            "early_stop": EARLY_STOP,
            "memory_limit_bytes": MEMORY_LIMIT,
            "memory_limit_note": "MLX allocation threshold is soft. Use process watchdog.",
            "training_order_sha256": digest(order_path),
            "validation_probes_sha256": digest(run_dir / "validation_probes.json"),
            "largest_training_input_tokens": max(len(full) for _, full, _ in training),
            "largest_validation_probe_tokens": max(len(full) for _, full, _ in probes),
        }
        if args.resume_run is not None:
            resume = resume_history(args.resume_run, config, training)
            config["resume"] = {
                "source_run": str(args.resume_run),
                "source_artifact_sha256": resume["hashes"],
                "source_failure": resume["result"]["error"],
                "checkpoint_step": resume["step"],
                "next_update": resume["step"] + 1,
                "optimizer_state_restore_required": True,
                "validation_loss_absolute_tolerance": RESUME_VALIDATION_ATOL,
                "stochastic_state_note": "Dropout is zero; no stochastic training operation.",
            }
            pinned.update(
                {args.resume_run / name: value for name, value in resume["hashes"].items()}
            )
            pinned.update(resume["checkpoint_files"])
            pinned[ORIGINAL_SOURCE] = digest(ORIGINAL_SOURCE)
            signatures.update({path: input_signature(path) for path in pinned})
            report["resume"] = config["resume"]
            report["experiment_started_utc"] = resume["result"]["started_utc"]
            report["previous_elapsed_seconds"] = resume["result"]["elapsed_seconds"]
            report["previous_peak_mlx_bytes"] = max(
                row.get("peak_mlx_bytes", 0) for row in resume["events"]
            )
            report["checkpoints"] = list(resume["result"]["checkpoints"])
            report["best_checkpoint"] = resume["result"]["best_checkpoint"]
            report["final_checkpoint"] = resume["result"]["final_checkpoint"]
            report["completed_updates"] = resume["step"]
        write_json(run_dir / "configuration.json", config)
        if resume:
            import_resume_history(resume, run_dir)
        report["configuration_sha256"] = digest(run_dir / "configuration.json")
        report["training_order_sha256"] = config["training_order_sha256"]
        event(
            run_dir,
            "preflight_passed",
            unique_training_records=len(order),
            max_sequence_tokens=config["largest_training_input_tokens"],
            validation_probes=len(probes),
            config_sha256=report["configuration_sha256"],
        )

        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_unflatten
        from mlx_lm import load
        from mlx_lm.tuner.lora import LoRALinear
        from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
        from mlx_lm.tuner.utils import linear_to_lora_layers

        mx.set_default_device(mx.gpu)
        mx.random.seed(SEED)
        mx.set_memory_limit(MEMORY_LIMIT)
        mx.reset_peak_memory()
        model, _ = load(
            str(MODEL_DIR),
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
            model_config=None,
            adapter_path=None,
            lazy=False,
            return_config=False,
            revision=REVISION,
            trust_remote_code=False,
        )
        model.freeze()
        linear_to_lora_layers(model, NUM_LAYERS, dict(LORA), use_dora=False)
        grad_checkpoint(model.layers[0])
        expected_modules = {
            f"language_model.model.layers.{layer}.{key}"
            for layer in range(len(model.layers) - NUM_LAYERS, len(model.layers))
            for key in LORA["keys"]
        }
        quantized_modules = {
            name
            for name, module in model.named_modules()
            if isinstance(module, LoRALinear)
            and isinstance(module.linear, nn.QuantizedLinear)
            and module.linear.bits == 4
        }
        require(quantized_modules == expected_modules, "4-bit LoRA module coverage mismatch")
        initial = dict(tree_flatten(model.trainable_parameters()))
        expected_tensors = {
            f"{module}.{key}" for module in expected_modules for key in ("lora_a", "lora_b")
        }
        require(initial.keys() == expected_tensors, "unexpected trainable parameters")
        mx.eval(initial)
        report["trainable_tensors"] = len(initial)
        report["trainable_parameters"] = sum(value.size for value in initial.values())
        report["quantized_adapter_modules"] = sorted(quantized_modules)
        optimizer = optim.Adam(**ADAM)
        optimizer.init(model.trainable_parameters())
        loss_and_grad = nn.value_and_grad(model, default_loss)
        event(run_dir, "model_loaded", trainable_tensors=len(initial), **memory_sample(mx))

        def finite(tree):
            checks = [mx.all(mx.isfinite(value)) for _, value in tree_flatten(tree)]
            mx.eval(*checks)
            return all(bool(check.item()) for check in checks)

        def eval_loss(step, stage="validation_loss"):
            model.eval()
            per_row = []
            for source, full, offset in probes:
                loss, count = default_loss(
                    model,
                    mx.array([full], dtype=mx.int32),
                    mx.array([[offset, len(full)]], dtype=mx.int32),
                )
                mx.eval(loss, count)
                value, tokens = float(loss.item()), int(count.item())
                require(
                    math.isfinite(value) and tokens == len(full) - offset > 0,
                    f"nonfinite validation loss or invalid answer mask: {source}",
                )
                memory_sample(mx)
                per_row.append({"source_id": source, "loss": value, "supervised_tokens": tokens})
            loss = sum(row["loss"] * row["supervised_tokens"] for row in per_row)
            loss /= sum(row["supervised_tokens"] for row in per_row)
            event(
                run_dir,
                stage,
                step=step,
                loss=loss,
                per_row=per_row,
                **memory_sample(mx),
            )
            return loss

        start_step = resume["step"] if resume else 0
        if resume:
            restored = restore_training_state(
                model,
                optimizer,
                run_dir / report["final_checkpoint"]["relative_path"],
                start_step,
                mx,
                tree_flatten,
                tree_unflatten,
            )
            restored_loss = eval_loss(start_step, stage="resume_validation_loss")
            expected_loss = report["final_checkpoint"]["validation_loss"]
            require(
                abs(restored_loss - expected_loss) <= RESUME_VALIDATION_ATOL,
                "restored checkpoint validation loss differs",
            )
            event(
                run_dir,
                "resume_state_verified",
                **restored,
                validation_loss=restored_loss,
                saved_validation_loss=expected_loss,
                next_update=start_step + 1,
            )
            report["resume_verification"] = {
                **restored,
                "validation_loss": restored_loss,
                "saved_validation_loss": expected_loss,
            }
            observed_best, consecutive = resume["best"], resume["consecutive"]
            report["initial_validation_loss"] = resume["result"]["initial_validation_loss"]
        else:
            observed_best = eval_loss(0)
            report["initial_validation_loss"] = observed_best
            consecutive = 0
        consumed = order[:start_step]
        consumed_ids = set(consumed)
        total_weighted_loss = (
            sum(row["loss"] * row["supervised_tokens"] for row in resume["updates"])
            if resume
            else 0.0
        )
        total_supervised = (
            sum(row["supervised_tokens"] for row in resume["updates"]) if resume else 0
        )
        interval_weighted_loss = 0.0
        interval_supervised = 0
        last_checkpoint_step = start_step
        stop_reason = "one_pass"
        model.train()
        for step, (source, full, offset) in enumerate(training[start_step:], start=start_step + 1):
            for path, signature in signatures.items():
                require(
                    input_signature(path) == signature,
                    f"input changed before update {step}: {path.name}",
                )
            require(
                step <= MAX_UPDATES
                and source == order[step - 1]
                and source not in consumed_ids
                and 0 < offset < len(full) <= SEQUENCE_LIMIT,
                f"invalid order or input length at update {step}",
            )
            report["last_attempted_step"] = step
            t0 = time.monotonic()
            batch = mx.array([full], dtype=mx.int32)
            lengths = mx.array([[offset, len(full)]], dtype=mx.int32)
            (loss, count), gradients = loss_and_grad(model, batch, lengths)
            mx.eval(loss, count, gradients)
            sample = memory_sample(mx)
            loss_value, supervised = float(loss.item()), int(count.item())
            require(
                math.isfinite(loss_value) and supervised == len(full) - offset,
                f"nonfinite loss or invalid answer mask at update {step}",
            )
            require(
                dict(tree_flatten(gradients)).keys() == expected_tensors and finite(gradients),
                f"unexpected or nonfinite gradients at update {step}",
            )
            clipped, norm = optim.clip_grad_norm(gradients, max_norm=CLIP_NORM)
            mx.eval(clipped, norm)
            norm_value = float(norm.item())
            require(
                math.isfinite(norm_value) and norm_value >= 0 and finite(clipped),
                f"invalid clipped gradient at update {step}",
            )
            memory_sample(mx)
            optimizer.update(model, clipped)
            mx.eval(model.trainable_parameters(), optimizer.state)
            require(
                int(optimizer.step.item()) == step
                and finite(model.trainable_parameters())
                and finite(optimizer.state),
                f"optimizer or adapter state invalid at {step}",
            )
            sample = memory_sample(mx)
            event(
                run_dir,
                "update",
                step=step,
                source_id=source,
                tokens=len(full),
                supervised_tokens=supervised,
                loss=loss_value,
                gradient_norm=norm_value,
                elapsed_seconds=time.monotonic() - t0,
                **sample,
            )
            consumed.append(source)
            consumed_ids.add(source)
            report["completed_updates"] = step
            total_weighted_loss += loss_value * supervised
            interval_weighted_loss += loss_value * supervised
            total_supervised += supervised
            interval_supervised += supervised
            del batch, lengths, loss, count, gradients, clipped, norm
            if step % CHECKPOINT_INTERVAL and step != MAX_UPDATES:
                continue
            check_inputs(pinned)
            validation_loss = eval_loss(step)
            observed_best, consecutive = early_stopping(observed_best, validation_loss, consecutive)
            checkpoint = save_checkpoint(
                run_dir,
                step,
                validation_loss,
                dict(tree_flatten(model.trainable_parameters())),
                optimizer.state,
                mx,
                tree_flatten,
            )
            report["checkpoints"].append(checkpoint)
            report["final_checkpoint"] = checkpoint
            if (
                "best_checkpoint" not in report
                or validation_loss < report["best_checkpoint"]["validation_loss"]
            ):
                report["best_checkpoint"] = checkpoint
            event(
                run_dir,
                "checkpoint_saved",
                **checkpoint,
                consecutive_deterioration=consecutive,
                first_interval_update=last_checkpoint_step + 1,
                interval_training_loss=interval_weighted_loss / interval_supervised,
                best_checkpoint_step=report["best_checkpoint"]["step"],
                **memory_sample(mx),
            )
            progress_print(
                f"update {step}/{MAX_UPDATES} validation={validation_loss:.6f} "
                f"best={report['best_checkpoint']['step']} peak={sample['peak_mlx_bytes']}",
                flush=True,
            )
            interval_weighted_loss = 0.0
            interval_supervised = 0
            last_checkpoint_step = step
            if consecutive >= EARLY_STOP["consecutive_checkpoints"] and step < MAX_UPDATES:
                stop_reason = "early_stopping"
                break
            model.train()

        require(
            consumed == order[: len(consumed)] and len(consumed) == len(consumed_ids),
            "consumption is not an exact prefix of the frozen order",
        )
        require(
            stop_reason != "one_pass" or len(consumed) == MAX_UPDATES,
            "one-pass run ended before consuming the complete order",
        )
        logged = [
            (row["step"], row["source_id"])
            for row in read_jsonl(run_dir / "events.jsonl")
            if row["stage"] == "update"
        ]
        require(
            logged == list(enumerate(consumed, start=1)), "update log and consumed order differ"
        )
        check_inputs(pinned)
        require(
            verify_model_and_audit(MODEL_DIR, MODEL_MANIFEST, PREPARED, TOKEN_AUDIT) == provenance,
            "model or prepared training artifacts changed",
        )
        final = dict(tree_flatten(model.trainable_parameters()))
        deltas = {
            name: mx.max(mx.abs(value.astype(mx.float32) - initial[name].astype(mx.float32)))
            for name, value in final.items()
        }
        mx.eval(deltas)
        max_delta = max(float(value.item()) for value in deltas.values())
        require(math.isfinite(max_delta) and max_delta > 0, "adapter update not demonstrated")
        report.update(
            status="passed",
            stop_reason=stop_reason,
            complete_one_pass=len(consumed) == MAX_UPDATES,
            unique_consumed_records=len(consumed_ids),
            matched_frozen_order_prefix=True,
            total_supervised_tokens=total_supervised,
            training_loss_token_weighted=total_weighted_loss / total_supervised,
            best_observed_validation_loss=observed_best,
            changed_adapter_tensors=sum(float(value.item()) > 0 for value in deltas.values()),
            maximum_adapter_delta=max_delta,
            **memory_sample(mx),
        )
    except Exception as exc:
        report["stop_reason"] = "guard_or_runtime_failure"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        event(
            run_dir, "failed", completed_updates=report["completed_updates"], error=report["error"]
        )
    report["elapsed_seconds"] = time.monotonic() - started
    report["segment_completed_updates"] = report["completed_updates"] - (
        resume["step"] if resume else 0
    )
    report["cumulative_elapsed_seconds"] = (
        report.get("previous_elapsed_seconds", 0) + report["elapsed_seconds"]
    )
    if "peak_mlx_bytes" in report:
        report["segment_peak_mlx_bytes"] = report["peak_mlx_bytes"]
        report["peak_mlx_bytes"] = max(
            report["peak_mlx_bytes"], report.get("previous_peak_mlx_bytes", 0)
        )
    report["completed_utc"] = datetime.now(UTC).isoformat()
    report["event_log_sha256"] = digest(run_dir / "events.jsonl")
    write_json(run_dir / "result.json", report)
    progress_print(
        json.dumps(
            {
                key: report.get(key)
                for key in (
                    "status",
                    "stop_reason",
                    "completed_updates",
                    "best_checkpoint",
                    "final_checkpoint",
                    "peak_mlx_bytes",
                    "elapsed_seconds",
                    "error",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if report["status"] == "passed" else 1


def interrupted(signum, _frame):
    raise InterruptedError(f"received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-run", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    args.base_run = args.base_run.resolve(strict=True)
    if args.resume_run is not None:
        args.resume_run = args.resume_run.resolve(strict=True)
        require(
            args.resume_run.is_relative_to(ROOT / "runs") and args.resume_run != run_dir,
            "resume must read an existing separate project run",
        )
    require(
        run_dir.is_relative_to(ROOT / "runs") and args.base_run.is_relative_to(ROOT / "runs"),
        "training and baseline run directories must be inside this project's runs directory",
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    event(run_dir, "started", pid=os.getpid())
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return run(args, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
