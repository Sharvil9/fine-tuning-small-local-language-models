#!/usr/bin/env python3
"""Execute exactly one registered M18 experiment; comparison scores stay sealed until selection."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import statistics
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from types import SimpleNamespace

from prepare_massive_m18 import ROOT, RUN, TEMPORAL
from run_massive_qlora import LORA, digest, persist, require, verify_model
from run_prompt_comparison import extra_metrics, rows, saved_cases, write_rows
from score_massive_m13 import audited_scores
from supervise_nlu_release import interrupted, supervise

from project01 import intent_slots as nlu

PLAN = RUN / "plan.json"
INIT = ROOT / "runs/massive-nlu-m13-20261117/training/checkpoints/step-01440"
INIT_SHA = "dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90"
TRAINING = RUN / "training"
PYTHON = ROOT / ".m15-validation/venv/bin/python"
ADAM = {"learning_rate": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "bias_correction": False}


def read(path):
    return json.loads(path.read_text())


def append(path, value):
    with path.open("a") as stream:
        stream.write(
            json.dumps({"utc": datetime.now(UTC).isoformat(), **value}, allow_nan=False) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def register():
    require(not PLAN.exists(), "M18 is already registered; never silently replace it")
    freeze = RUN / "frozen/manifest.json"
    manifest = read(freeze)
    adapter = nlu._adapter_info(INIT)
    require(adapter["weights_sha256"] == INIT_SHA, "M13 starting artifact differs")
    model_hashes = verify_model()
    historical_steps = [
        e["elapsed_seconds"]
        for e in rows(ROOT / "runs/massive-nlu-m13-20261117/training/events.jsonl")
        if e.get("stage") == "update"
    ]
    step_median = statistics.median(historical_steps)
    generation_mean = read(ROOT / "evidence/m17-results.json")["costs"]["C"][
        "mean_generation_seconds"
    ]
    locked = {
        str((RUN / "frozen" / name).relative_to(ROOT)): sha
        for name, sha in manifest["artifacts"].items()
    }
    sources = [
        "scripts/prepare_massive_m18.py",
        "scripts/run_massive_m18.py",
        "scripts/train_massive_m18.py",
        "scripts/run_massive_qlora.py",
        "scripts/run_prompt_comparison.py",
        "scripts/score_massive_m13.py",
        "scripts/freeze_massive_m13.py",
        "scripts/freeze_massive_pilot.py",
        "scripts/allocate_prompt_comparison.py",
        "scripts/supervise_nlu_release.py",
        "src/project01/intent_slots.py",
        "configs/m18-training-exclusions.json",
        "docs/m18-nlu.md",
        "uv.lock",
        str(nlu.DEFAULT_LABELS.relative_to(ROOT)),
        str(freeze.relative_to(ROOT)),
        str((RUN / "training-review.json").relative_to(ROOT)),
        str((INIT / "adapters.safetensors").relative_to(ROOT)),
        str((INIT / "adapter_config.json").relative_to(ROOT)),
    ]
    locked.update({name: digest(ROOT / name) for name in sources})
    plan = {
        "registered_utc": datetime.now(UTC).isoformat(),
        "objective": "One M13-initialized, fresh-Adam, targeted extraction experiment",
        "initial_adapter": adapter,
        "shared": nlu._base_config(nlu.DEFAULT_LABELS),
        "locked_sha256": locked,
        "verified_base_files_sha256": model_hashes,
        "training": {
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "steps": 2400,
            "max_seq_length": 704,
            "shuffle": False,
            "packing": False,
            "padding": False,
            "num_layers": 8,
            "lora_parameters": LORA,
            "fine_tune_type": "lora",
            "use_dora": False,
            "optimizer": "Adam",
            "optimizer_parameters": ADAM,
            "gradient_clip_norm": 1.0,
            "activation_checkpointing": True,
            "completion_masking": True,
            "seed": 42,
            "checkpoint_interval": 200,
            "learning_rate_schedule": None,
            "fresh_optimizer": True,
            "rng_policy": "seed 42 before each update and each deterministic probe; dropout 0; "
            "save observed MLX RNG keys and the unit-reset policy in every checkpoint",
            "training_seconds_limit": 18000,
            "mlx_limit_bytes": 16 * 1024**3,
            "rss_limit_bytes": 16 * 1024**3,
        },
        "runtime_projection": {
            "historical_M13_median_optimizer_seconds": step_median,
            "M17_C_mean_generation_seconds": generation_mean,
            "selection_evaluations_max": 13,
            "validation_forward_proxy_seconds": step_median,
            "overhead_allowance_seconds": 900,
            "projected_seconds": 2400 * step_median
            + 13 * 160 * (generation_mean + step_median)
            + 900,
            "scope": "Planning estimate, not a guaranteed runtime; update after step-zero timing",
        },
        "selection": {
            "cohort": "frozen/selection.jsonl",
            "case_count": 160,
            "nonempty_count": 120,
            "rule": "strict nonempty joint count; overall joint count; slot micro-F1; earlier step",
            "new_candidate_guardrails": {
                "intent_accuracy_delta_pp_min": -2,
                "no_slot_joint_delta_pp_min": -3,
                "validator_acceptance_min": 0.97,
                "validator_count_drop_max": 1,
            },
            "require_nonempty_count_gain_over_start": 1,
            "meaningful_improvement_nonempty_correct": 1,
            "minimum_updates_before_early_stop": 1200,
            "consecutive_no_improvement": 4,
            "starting_adapter_is_step_zero_fallback": True,
        },
        "comparison": {
            "cohort": "frozen/comparison.jsonl",
            "case_count": 478,
            "reference_predictions": "reference/predictions.jsonl",
            "scores_sealed_until": "selected-checkpoint.json",
            "primary": "unchanged strict M14 joint exact match; failures retained",
            "diagnostic": "same original symmetric single complete JSON/untagged fence",
            "bootstrap": "10000 paired case resamples within reference-intent strata; seed42",
            "promotion": {
                "joint_gain_pp_min": 5,
                "nonempty_joint_gain_pp_min": 7,
                "paired_ci95_lower_pp_strictly_positive": True,
                "slot_f1_gain_pp_min": 5,
                "intent_delta_pp_min": -2,
                "no_slot_joint_delta_pp_min": -3,
                "validator_acceptance_min": 0.97,
            },
        },
        "recovery": "No replacement. Resume training only at a complete atomic checkpoint "
        "whose full adapter/Adam/RNG-policy/order/selection state verifies, and with no later "
        "update_started event (even an ambiguous one). Restore exactly; never replay consumed "
        "records. Subtract prior elapsed training time from the five-hour cap. Otherwise retain "
        "interruption and evaluate only an already selected durable checkpoint. Inference can "
        "resume missing atomic predictions only, retaining invalid outputs and every attempt.",
        "release": "M13 remains unchanged; no automatic promotion or second run",
    }
    require(
        plan["runtime_projection"]["projected_seconds"] <= 18000,
        "planned training/probe workload exceeds the approved five-hour budget",
    )
    persist(PLAN, plan)
    print(json.dumps({"plan_sha256": digest(PLAN), "registered_utc": plan["registered_utc"]}))


def verify(expected):
    require(digest(PLAN) == expected, "M18 plan identity changed")
    plan = read(PLAN)
    for name, sha in plan["locked_sha256"].items():
        require(digest(ROOT / name) == sha, f"registered M18 input changed: {name}")
    require(
        nlu._base_config(nlu.DEFAULT_LABELS) == plan["shared"],
        "M14 inference configuration changed",
    )
    require(nlu._adapter_info(INIT) == plan["initial_adapter"], "starting M13 changed")
    return plan


def benchmark(condition, expected, resume=False):
    plan = verify(expected)
    require(condition in {"reference", "candidate"}, "unregistered condition")
    if condition == "candidate":
        selected = read(RUN / "selected-checkpoint.json")
        require(selected["plan_sha256"] == expected, "selected adapter plan differs")
        adapter = selected["adapter"]
        require(nlu._adapter_info(ROOT / adapter["path"]) == adapter, "selected adapter changed")
    else:
        adapter = plan["initial_adapter"]
    cohort = rows(RUN / "frozen/comparison.jsonl")
    vectors = rows(RUN / "frozen/comparison-prompts.jsonl")
    directory = RUN / condition
    if directory.exists():
        require(resume, "condition exists; inspect before missing-only recovery")
        require(not (directory / "summary.json").exists(), "condition already completed")
    else:
        require(not resume, "condition does not exist")
        directory.mkdir()
    cfg = {
        "plan_sha256": expected,
        "condition": condition,
        "adapter": adapter,
        "shared": plan["shared"],
    }
    if (directory / "config.json").exists():
        require(read(directory / "config.json") == cfg, "condition changed")
    else:
        persist(directory / "config.json", cfg)
    complete = saved_cases(directory, cohort, vectors, expected, condition)
    attempt_id = uuid.uuid4().hex
    attempt = directory / "attempts" / attempt_id
    attempt.mkdir(parents=True)
    start = time.monotonic()
    peak = loaded = 0
    with (RUN / "model.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        append(
            attempt / "events.jsonl",
            {"stage": "started", "pid": os.getpid(), "already_saved": len(complete)},
        )
        if len(complete) < len(cohort):
            mx, model, tokenizer, sampler, loaded = nlu._load_model(adapter)
            require(loaded == 112, "adapter load did not verify all 112 tensors")
            labels = nlu.load_labels(nlu.DEFAULT_LABELS)
            require(
                all(
                    nlu.prompt_tokens(tokenizer, r["utterance"], labels) == v["prompt_token_ids"]
                    for r, v in zip(cohort, vectors, strict=True)
                ),
                "frozen prompt tokens changed",
            )
            append(
                attempt / "events.jsonl",
                {"stage": "model_loaded", "adapter_tensors_verified": loaded, "adapter": adapter},
            )
            for index, (row, vector) in enumerate(zip(cohort, vectors, strict=True)):
                if index in complete:
                    continue
                generated = nlu._generate(model, tokenizer, vector["prompt_token_ids"], sampler)
                peak = nlu._check_peak(mx)
                record = {
                    "source_id": row["source_id"],
                    "index": index,
                    "condition": condition,
                    "plan_sha256": expected,
                    "adapter_sha256": adapter["weights_sha256"],
                    "prompt_token_ids": vector["prompt_token_ids"],
                    "prompt_tokens": len(vector["prompt_token_ids"]),
                    "attempt_id": attempt_id,
                    "peak_mlx_bytes": peak,
                    **generated,
                }
                pending = attempt / f"case-{index:05d}.json"
                persist(pending, record)
                final = directory / "cases" / f"{index:05d}.json"
                os.link(pending, final)
                fd = os.open(final.parent, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
                append(
                    attempt / "events.jsonl",
                    {"stage": "case_saved", "index": index, "sha256": digest(final)},
                )
                complete[index] = record
                if len(complete) % 25 == 0:
                    print(f"{condition}: {len(complete)}/{len(cohort)} saved", flush=True)
                require(
                    generated["finish_reason"] != "generation_error",
                    "saved generation error; stop, no retry",
                )
        verify(expected)
        predictions = [complete[i] for i in range(len(cohort))]
        output = directory / "predictions.jsonl"
        if output.exists():
            require(rows(output) == predictions, "journal differs from atomic predictions")
        else:
            write_rows(output, predictions)
        prior = [read(p) for p in (directory / "attempts").glob("*/summary.json")]
        prior_loads = [
            event["adapter_tensors_verified"]
            for path in (directory / "attempts").glob("*/events.jsonl")
            for event in rows(path)
            if event.get("stage") == "model_loaded"
        ]
        proof = max([loaded] + prior_loads + [p["adapter_tensors_verified"] for p in prior])
        require(proof == 112, "missing independent adapter load proof")
        summary = {
            "status": "completed",
            "case_count": len(cohort),
            "plan_sha256": expected,
            "adapter": adapter,
            "adapter_tensors_verified": proof,
            "predictions_sha256": digest(output),
            "finish_reason_counts": dict(Counter(r["finish_reason"] for r in predictions)),
            "peak_mlx_bytes": max([peak] + [r["peak_mlx_bytes"] for r in predictions]),
            "elapsed_seconds": time.monotonic() - start,
            "pid": os.getpid(),
        }
        persist(attempt / "summary.json", summary)
        persist(directory / "summary.json", summary)
        append(attempt / "events.jsonl", {"stage": "completed", **summary})


def score(expected):
    verify(expected)
    selected = read(
        RUN / "selected-checkpoint.json"
    )  # Enforce the seal before opening either score set.
    require(selected["plan_sha256"] == expected, "comparison seal is missing")
    cohort = rows(RUN / "frozen/comparison.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    result = {
        "plan_sha256": expected,
        "selection_sha256": digest(RUN / "selected-checkpoint.json"),
        "case_count": 478,
    }
    outputs = {}
    for condition in ["reference", "candidate"]:
        directory = RUN / condition
        summary = read(directory / "summary.json")
        require(
            summary["status"] == "completed" and summary["case_count"] == 478,
            "comparison incomplete",
        )
        require(
            digest(directory / "predictions.jsonl") == summary["predictions_sha256"],
            "predictions changed",
        )
        outputs[condition] = rows(directory / "predictions.jsonl")
        result[condition] = {}
        for mode, diagnostic in [("strict", False), ("diagnostic", True)]:
            scored = audited_scores(cohort, outputs[condition], labels, diagnostic_fence=diagnostic)
            scored["metrics"].update(extra_metrics(cohort, scored["cases"]))
            groups = {
                "temporal": [
                    i
                    for i, r in enumerate(cohort)
                    if any(s["name"] in TEMPORAL for s in r["slots"])
                ],
                "repeated": [
                    i
                    for i, r in enumerate(cohort)
                    if len({s["name"] for s in r["slots"]}) < len(r["slots"])
                ],
            }
            scored["additional_groups"] = {
                name: {
                    "case_count": len(ids),
                    "joint_correct": sum(scored["cases"][i]["joint_exact"] for i in ids),
                    "joint_exact": sum(scored["cases"][i]["joint_exact"] for i in ids) / len(ids)
                    if ids
                    else None,
                }
                for name, ids in groups.items()
            }
            result[condition][mode] = scored
        result[condition]["summary"] = summary
    require(
        all(
            a["prompt_token_ids"] == b["prompt_token_ids"]
            for a, b in zip(outputs["reference"], outputs["candidate"], strict=True)
        ),
        "paired prompt tokens differ",
    )
    for mode in ["strict", "diagnostic"]:
        a = result["reference"][mode]
        b = result["candidate"][mode]
        effect = nlu._paired_joint(cohort, a["cases"], b["cases"])
        for name, ids in [
            ("nonempty", [i for i, r in enumerate(cohort) if r["slots"]]),
            ("no_slot", [i for i, r in enumerate(cohort) if not r["slots"]]),
            ("single_slot", [i for i, r in enumerate(cohort) if len(r["slots"]) == 1]),
            ("multi_slot", [i for i, r in enumerate(cohort) if len(r["slots"]) > 1]),
            (
                "temporal",
                [i for i, r in enumerate(cohort) if any(s["name"] in TEMPORAL for s in r["slots"])],
            ),
            (
                "repeated",
                [
                    i
                    for i, r in enumerate(cohort)
                    if len({s["name"] for s in r["slots"]}) < len(r["slots"])
                ],
            ),
        ]:
            effect[name] = nlu._paired_joint(
                [cohort[i] for i in ids], [a["cases"][i] for i in ids], [b["cases"][i] for i in ids]
            )
        result[mode + "_paired"] = effect
    a = result["reference"]["strict"]["metrics"]
    b = result["candidate"]["strict"]["metrics"]
    effect = result["strict_paired"]
    observed = {
        "joint_gain_pp": effect["delta_pp"],
        "nonempty_joint_gain_pp": effect["nonempty"]["delta_pp"],
        "ci95_lower_pp": effect["ci95_pp"][0],
        "slot_f1_gain_pp": 100 * (b["slot_f1"] - a["slot_f1"]),
        "intent_delta_pp": 100 * (b["intent_accuracy"] - a["intent_accuracy"]),
        "no_slot_joint_delta_pp": effect["no_slot"]["delta_pp"],
        "validator_acceptance": b["valid_rate"],
    }
    gates = dict(
        zip(
            observed,
            [
                observed["joint_gain_pp"] >= 5,
                observed["nonempty_joint_gain_pp"] >= 7,
                observed["ci95_lower_pp"] > 0,
                observed["slot_f1_gain_pp"] >= 5,
                observed["intent_delta_pp"] >= -2,
                observed["no_slot_joint_delta_pp"] >= -3,
                observed["validator_acceptance"] >= 0.97,
            ],
            strict=True,
        )
    )
    result.update(
        observed=observed,
        promotion_gates=gates,
        promotion_criteria_passed=all(gates.values()),
        raw_outputs_changed=sum(
            a["output"] != b["output"]
            for a, b in zip(outputs["reference"], outputs["candidate"], strict=True)
        ),
    )
    persist(RUN / "paired-result.json", result)
    print(json.dumps({"observed": observed, "promotion_gates": gates}, indent=2))


def verify_training_selection(expected):
    """Recompute selection from its own raw probes before comparison scoring is accessible."""
    import math

    from train_massive_m18 import advance_selection, recovery_prefix

    verify(expected)
    report = read(TRAINING / "result.json")
    require(report["status"] == "completed", "training is incomplete")
    require(
        report["stop_reason"] in {"update_budget", "registered_semantic_early_stop"},
        "unregistered training stop",
    )
    require(digest(TRAINING / "events.jsonl") == report["events_sha256"], "training ledger changed")
    order = [r["source_id"] for r in rows(RUN / "frozen/train.jsonl")]
    events = rows(TRAINING / "events.jsonl")
    n = report["completed_updates"]
    require(1200 <= n <= 2400 and n % 200 == 0, "unexpected update boundary")
    recovery_prefix(events, order, n)
    updates = [e for e in events if e.get("stage") == "update"]
    require(
        all(
            math.isfinite(e["loss"])
            and math.isfinite(e["gradient_norm"])
            and e["finite_gradients_and_state"]
            and e["tokens"] <= 704
            and e["supervised_tokens"] > 0
            for e in updates
        ),
        "training numerical/mask violation",
    )
    cohort = rows(RUN / "frozen/selection.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    state = None
    for step in range(0, n + 1, 200):
        directory = TRAINING / "checkpoints" / f"step-{step:05d}"
        checkpoint = read(directory / "checkpoint.json")
        require(
            checkpoint["plan_sha256"] == expected and checkpoint["optimizer_step"] == step,
            "checkpoint trajectory differs",
        )
        for name, sha in checkpoint["artifacts"].items():
            require(digest(directory / name) == sha, "checkpoint artifact changed")
        probes = TRAINING / "probes" / f"step-{step:05d}"
        predictions = rows(probes / "predictions.jsonl")
        require(len(predictions) == 160, "incomplete selection probe denominator")
        scored = audited_scores(cohort, predictions, labels)
        scored["metrics"].update(extra_metrics(cohort, scored["cases"]))
        quality = {
            **scored["metrics"],
            "no_slot_joint_correct": scored["by_slot_count"]["no_slot"]["joint_exact_count"],
            "validator_correct": sum(c["valid"] for c in scored["cases"]),
        }
        require(quality == checkpoint["entry"]["quality"], "selection score replay differs")
        state = advance_selection(state, checkpoint["entry"])
        require(state == read(directory / "state.json")["selection"], "selection state differs")
    selected = read(RUN / "selected-checkpoint.json")
    require(
        selected["selected_additional_updates"] == state["best"]["step"],
        "selected adapter disagrees with preregistered ranking",
    )
    require(selected["selected_quality"] == state["best"]["quality"], "selected metrics differ")
    require(
        selected["adapter"]["weights_sha256"]
        == (INIT_SHA if state["best"]["step"] == 0 else state["best"]["adapter_sha256"]),
        "sealed adapter identity does not match the selected checkpoint",
    )
    persist(
        RUN / "selection-verification.json",
        {
            "plan_sha256": expected,
            "recorded_unique_prefix_updates": n,
            "all_selection_probes_reproduced": True,
            "all_checkpoint_hashes_verified": True,
            "selection_sha256": digest(RUN / "selected-checkpoint.json"),
            "comparison_scores_opened": False,
        },
    )


def sequence(expected):
    verify(expected)
    require(
        not (RUN / "sequence-launch.json").exists(),
        "sequence already launched; inspect durable state",
    )
    persist(
        RUN / "sequence-launch.json",
        {"pid": os.getpid(), "utc": datetime.now(UTC).isoformat(), "plan_sha256": expected},
    )
    with (RUN / "sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for phase, seconds, command in [
            (
                "reference",
                6000,
                [
                    str(PYTHON),
                    str(__file__),
                    "benchmark",
                    "--condition",
                    "reference",
                    "--sha256",
                    expected,
                ],
            ),
            (
                "training",
                18000,
                [str(PYTHON), str(ROOT / "scripts/train_massive_m18.py"), "--sha256", expected],
            ),
            (
                "candidate",
                6000,
                [
                    str(PYTHON),
                    str(__file__),
                    "benchmark",
                    "--condition",
                    "candidate",
                    "--sha256",
                    expected,
                ],
            ),
        ]:
            verify(expected)
            append(
                RUN / "sequence-events.jsonl",
                {"stage": "phase_started", "phase": phase, "command": command},
            )
            # Existing pressure policy, unchanged. Its API accepts the explicitly registered
            # five-hour M18 training cap; the historical CLI's three-hour cap stays intact.
            status = supervise(
                SimpleNamespace(
                    log=RUN / f"{phase}-watchdog.jsonl",
                    seconds=seconds,
                    rss_gib=16,
                    command=["rtk", "proxy", *command],
                )
            )
            append(
                RUN / "sequence-events.jsonl",
                {"stage": "phase_finished", "phase": phase, "exit_code": status},
            )
            require(status == 0, f"{phase} stopped; inspect before any manual recovery")
            if phase == "reference":
                require(
                    not (RUN / "paired-result.json").exists(),
                    "reference scores were opened prematurely",
                )
            if phase == "training":
                require(
                    (RUN / "selected-checkpoint.json").exists(),
                    "training did not seal a durable selection",
                )
                verify_training_selection(expected)
        score(expected)
        append(
            RUN / "sequence-events.jsonl",
            {"stage": "sequence_completed", "result_sha256": digest(RUN / "paired-result.json")},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["register", "benchmark", "score", "sequence"])
    p.add_argument("--sha256")
    p.add_argument("--condition", choices=["reference", "candidate"])
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.command == "register":
        register()
        return
    require(a.sha256 is not None, "sealed plan SHA-256 is required")
    if a.command == "benchmark":
        benchmark(a.condition, a.sha256, a.resume)
    elif a.command == "score":
        score(a.sha256)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        sequence(a.sha256)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    main()
