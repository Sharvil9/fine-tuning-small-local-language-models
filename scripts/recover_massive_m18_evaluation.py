#!/usr/bin/env python3
"""Seal only the already-selected durable fallback after the actual M18 resource stop.

This never loads a model, trains, restores an optimizer or opens comparison scores.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from datetime import UTC, datetime

from run_massive_m18 import INIT, INIT_SHA, RUN, TRAINING, read, verify
from run_massive_qlora import digest, persist, require
from run_prompt_comparison import extra_metrics, rows
from score_massive_m13 import audited_scores
from supervise_nlu_release import PressureGuard
from train_massive_m18 import advance_selection, recovery_prefix

from project01 import intent_slots as nlu

EXPECTED = "19bae630aa4bfade241544753ee451c2f349a43e7d01e8ab8aa8e6b41bfcc398"


def main():
    plan = verify(EXPECTED)
    require(not (RUN / "selected-checkpoint.json").exists(), "selection already sealed")
    require(not (RUN / "paired-result.json").exists(), "comparison scores already opened")
    require(
        not subprocess.run(
            ["rtk", "proxy", "pgrep", "-f", "train_massive_m18.py|run_massive_m18.py"],
            capture_output=True,
            text=True,
        ).stdout,
        "original model/controller process remains alive",
    )
    report = read(TRAINING / "result.json")
    require(
        report["status"] == "failed"
        and report["completed_updates"] == 600
        and report["last_durable_update"] == 400,
        "interruption evidence differs",
    )
    require(digest(TRAINING / "events.jsonl") == report["events_sha256"], "training log changed")
    events = rows(TRAINING / "events.jsonl")
    order = [r["source_id"] for r in rows(RUN / "frozen/train.jsonl")]
    recovery_prefix(events, order, 600)
    try:
        recovery_prefix(events, order, 400)
    except ValueError as exc:
        rejection = str(exc)
    else:
        raise ValueError("spent updates after 400 incorrectly accepted for replay")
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
        "recorded numerical/data failure",
    )
    watchdog = rows(RUN / "training-watchdog.jsonl")
    final = watchdog[-1]["final"]
    guard, first_trigger, trigger_window = PressureGuard(), None, None
    for sample in watchdog:
        if sample.get("stage") != "sample":
            continue
        reason = guard.update(
            sample["elapsed_seconds"], sample["pressure_level"], sample["swap_used_bytes"]
        )
        if reason and first_trigger is None:
            first_trigger = {"elapsed_seconds": sample["elapsed_seconds"], "reason": reason}
            trigger_window = list(guard.pressured_samples)
    require(
        first_trigger and first_trigger["reason"] == final["stop_reason"],
        "watchdog trigger could not be reproduced",
    )
    cohort = rows(RUN / "frozen/selection.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    state = None
    checkpoints = []
    for step in (0, 200, 400):
        directory = TRAINING / "checkpoints" / f"step-{step:05d}"
        checkpoint = read(directory / "checkpoint.json")
        require(
            checkpoint["step"] == checkpoint["optimizer_step"] == step,
            "checkpoint state boundary differs",
        )
        for name, sha in checkpoint["artifacts"].items():
            require(digest(directory / name) == sha, "durable artifact changed")
        saved_state = read(directory / "state.json")
        prefix = (TRAINING / "events.jsonl").read_bytes()[
            : saved_state["update_ledger_bytes_at_checkpoint"]
        ]
        require(
            hashlib.sha256(prefix).hexdigest() == saved_state["update_ledger_sha256_at_checkpoint"],
            "checkpoint ledger prefix changed",
        )
        probe_dir = TRAINING / "probes" / f"step-{step:05d}"
        predictions = rows(probe_dir / "predictions.jsonl")
        require(len(predictions) == 160, "durable selection denominator differs")
        scored = audited_scores(cohort, predictions, labels)
        scored["metrics"].update(extra_metrics(cohort, scored["cases"]))
        quality = {
            **scored["metrics"],
            "no_slot_joint_correct": scored["by_slot_count"]["no_slot"]["joint_exact_count"],
            "validator_correct": sum(c["valid"] for c in scored["cases"]),
        }
        require(quality == checkpoint["entry"]["quality"], "selection replay differs")
        state = advance_selection(state, checkpoint["entry"])
        require(state == saved_state["selection"], "durable selection state differs")
        checkpoints.append(
            {
                "step": step,
                "checkpoint_sha256": digest(directory / "checkpoint.json"),
                "adapter_sha256": checkpoint["entry"]["adapter_sha256"],
                "eligible": state["entries"][-1]["eligible"],
            }
        )
    require(state["best"]["step"] == 0, "recovery must not choose a new checkpoint")
    require(nlu._adapter_info(INIT)["weights_sha256"] == INIT_SHA, "M13 fallback changed")
    assessment = {
        "utc": datetime.now(UTC).isoformat(),
        "plan_sha256": EXPECTED,
        "classification": "BLOCKER: training cannot resume without replaying spent records",
        "recorded_unique_prefix_updates": 600,
        "planned_records": 2400,
        "planned_order_consumed_fraction": 600 / 2400,
        "last_durable_step": 400,
        "unrecoverable_updates_after_checkpoint": 200,
        "resume_allowed": False,
        "resume_rejection": rejection,
        "terminal_training_result_present": True,
        "registered_early_stop_reached": False,
        "planned_pass_completed": False,
        "all_recorded_updates_finite_and_untruncated": True,
        "watchdog_trigger_reproduced": first_trigger,
        "trigger_window": trigger_window,
        "watchdog_final": final,
        "underlying_global_pressure_cause": "unknown",
        "saved_checkpoint_probes_replayed": [0, 200, 400],
        "checkpoints": checkpoints,
        "incomplete_step600_probe_not_used_for_selection": True,
        "durable_preselected_step": 0,
        "comparison_scores_opened": False,
        "next_action": "Evaluation only from the already-selected unchanged M13 fallback, "
        "after verifying normal resource conditions. No training resume/replacement.",
    }
    persist(RUN / "recovery-assessment.json", assessment)
    selected = {
        "plan_sha256": EXPECTED,
        "selected_additional_updates": 0,
        "adapter": plan["initial_adapter"],
        "selected_quality": state["best"]["quality"],
        "selection_state_checkpoint": "checkpoints/step-00400",
        "fallback_to_M13": True,
        "selection_rule": plan["selection"],
        "execution_status": "resource-interrupted; no eligible newly trained checkpoint",
        "recovery_assessment_sha256": digest(RUN / "recovery-assessment.json"),
    }
    persist(RUN / "selected-checkpoint.json", selected)
    persist(
        RUN / "selection-verification.json",
        {
            "plan_sha256": EXPECTED,
            "training_complete": False,
            "recorded_unique_prefix_updates": 600,
            "last_durable_step": 400,
            "all_saved_selection_probes_reproduced": True,
            "all_durable_checkpoint_hashes_verified": True,
            "selection_sha256": digest(RUN / "selected-checkpoint.json"),
            "comparison_scores_opened": False,
        },
    )
    print("Training resume rejected. Durable step-zero M13 fallback sealed for evaluation only.")


if __name__ == "__main__":
    main()
