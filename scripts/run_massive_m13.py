#!/usr/bin/env python3
"""Launch the registered M13 sequence after the detached reference benchmark."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from freeze_massive_m13 import M12, RUN, read_rows
from run_massive_qlora import ROOT, checkpoint_quality_key, digest, event, persist, require
from score_massive_m13 import LABELS, TARGETS, compare

FREEZE_SHA = "53dfdb656fa79e33dd3df879dd1f93e2218e5ff1397a06dc3275efe5ef34a67a"
REFERENCE_PLAN_SHA = "460b2803f22f255b37adf4bd063e41d9adc0aee42ced652f2ca8dfb4fc8e7e4e"
REFERENCE = RUN / "reference"
FROZEN = RUN / "frozen"
COHORT = FROZEN / "dev-paired.jsonl"
TRAIN = RUN / "training"
PLAN = RUN / "training-launch-plan.json"
INIT = M12 / "pilot/checkpoints/step-00960"
PYTHON = ROOT / ".venv/bin/python"
PICK = "@SELECTED@"


def read(path):
    return json.loads(path.read_text())


def verify_inputs(lock):
    for path, expected in lock.items():
        require(digest(ROOT / path) == expected, f"sealed input changed: {path}")


def supervise(phase, seconds, command):
    return [
        "rtk",
        "proxy",
        str(PYTHON),
        "scripts/supervise_model_run.py",
        "--log",
        str(RUN / f"{phase}-watchdog.jsonl"),
        "--seconds",
        str(seconds),
        "--rss-gib",
        "16",
        "rtk",
        "proxy",
        str(PYTHON),
        *map(str, command),
    ]


def make_plan():
    require(digest(FROZEN / "manifest.json") == FREEZE_SHA, "M13 dataset freeze changed")
    reference_plan = RUN / "reference-launch-plan.json"
    require(digest(reference_plan) == REFERENCE_PLAN_SHA, "reference launch plan changed")
    lock = read(reference_plan)["locked_sha256"].copy()
    verify_inputs(lock)
    freeze = read(FROZEN / "manifest.json")
    for name, sha in freeze["artifacts"].items():
        lock[str(FROZEN / name)] = sha
    verify_inputs(lock)

    watchdog = read_rows(RUN / "reference-watchdog.jsonl")[-1]["final"]
    require(watchdog["exit_code"] == 0 and watchdog["stop_reason"] is None, "reference run failed")
    reference_result = RUN / "reference-result.json"
    ref = compare(COHORT, REFERENCE)
    require(ref["reference"]["metrics"]["case_count"] == 500, "reference count differs")
    if reference_result.exists():
        require(read(reference_result) == ref, "saved reference scores differ")
    else:
        persist(reference_result, ref)

    trainer = "scripts/run_massive_qlora.py"
    scorer = "scripts/score_massive_m13.py"
    for path in (
        trainer,
        scorer,
        "scripts/run_massive_m13.py",
        "scripts/run_qlora_smoke.py",
        "scripts/freeze_massive_pilot.py",
        "scripts/freeze_massive_m13.py",
        "scripts/supervise_model_run.py",
        "docs/m13-nlu.md",
        reference_plan,
        reference_result,
        RUN / "reference-watchdog.jsonl",
        *(REFERENCE / name for name in ("config.json", "summary.json", "predictions.jsonl")),
    ):
        lock[str(path)] = digest(ROOT / path)
    commands = [
        (
            "training",
            supervise(
                "training",
                17700,
                [
                    trainer,
                    "--run-dir",
                    TRAIN,
                    "--train",
                    FROZEN / "train.jsonl",
                    "--valid",
                    FROZEN / "valid-probes.jsonl",
                    "--steps",
                    "2400",
                    "--max-seq-length",
                    freeze["token_audit"]["train_sequence_limit"],
                    "--train-sha256",
                    freeze["artifacts"]["train.jsonl"],
                    "--valid-sha256",
                    freeze["artifacts"]["valid-probes.jsonl"],
                    "--warm-start",
                    INIT,
                    "--probe-labels",
                    LABELS,
                ],
            ),
        ),
        (
            "candidate",
            supervise(
                "candidate",
                2700,
                [
                    "-m",
                    "project01.intent_slots",
                    "benchmark",
                    "--cohort",
                    COHORT,
                    "--labels",
                    LABELS,
                    "--run-dir",
                    RUN / "candidate",
                    "--adapter",
                    PICK,
                ],
            ),
        ),
        (
            "paired",
            [
                "rtk",
                "proxy",
                str(PYTHON),
                scorer,
                "--cohort",
                str(COHORT),
                "--reference",
                str(REFERENCE),
                "--candidate",
                str(RUN / "candidate"),
                "--selected",
                str(RUN / "selected-checkpoint.json"),
                "--output",
                str(RUN / "paired-result.json"),
            ],
        ),
        (
            "demo",
            supervise(
                "demo",
                180,
                [
                    "-m",
                    "project01.intent_slots",
                    "predict",
                    "--text",
                    "set an alarm for seven tomorrow morning",
                    "--labels",
                    LABELS,
                    "--adapter",
                    PICK,
                    "--raw-record",
                    RUN / "candidate-demo.json",
                ],
            ),
        ),
    ]
    return {
        "objective": "One M13 warm-start experiment after a verified step-960 baseline",
        "targets": TARGETS,
        "locked_sha256": lock,
        "commands": commands,
        "recovery": "Fail-stop. Compare the process, watchdog, ordered update ledger and last "
        "durable optimizer checkpoint. Preserve any incomplete run. Never repeat the launch.",
    }


def verify_training():
    result = read(TRAIN / "result.json")
    cfg = read(TRAIN / "configuration.json")
    require(
        result["status"] == "passed"
        and result["warm_tensors_verified"] == 112
        and cfg["fresh_optimizer"]
        and cfg["steps"] == 2400,
        "trainer did not complete its registered warm-start operation",
    )
    require(
        digest(TRAIN / "events.jsonl") == result["events_sha256"]
        and digest(TRAIN / "configuration.json") == result["configuration_sha256"],
        "training records changed",
    )
    events = read_rows(TRAIN / "events.jsonl")
    starts = [e for e in events if e["stage"] == "warm_start_verified"]
    require(len(starts) == 1 and starts[0]["initial_optimizer_step"] == 0, "optimizer init differs")
    updates = [e for e in events if e["stage"] == "update"]
    n = result["completed_updates"]
    require(600 <= n <= 2400 and n == len(updates), "unexpected completed update count")
    require(
        result["stop_reason"]
        in (
            {"update_budget"}
            if n == 2400
            else {"validation_deterioration", "probe_joint_deterioration"}
        ),
        "unexpected training stop reason",
    )
    require(
        [e["step"] for e in updates] == list(range(1, n + 1))
        and [e["source_id"] for e in updates]
        == read(FROZEN / "manifest.json")["source_ids"]["train"][:n],
        "training events differ from the frozen prefix",
    )
    checkpoints = result["checkpoints"]
    require([c["step"] for c in checkpoints] == list(range(240, n + 1, 240)), "checkpoint gap")
    for row in checkpoints:
        path = TRAIN / row["relative_path"]
        verification = {
            path / "adapters.safetensors": row["adapter_sha256"],
            path / "adapter_config.json": row["adapter_config_sha256"],
            path / "optimizer.safetensors": row["optimizer_sha256"],
            path / "checkpoint.json": row["checkpoint_manifest_sha256"],
            TRAIN / f"probes-step-{row['step']:05d}.json": row["probe_quality"][
                "predictions_sha256"
            ],
        }
        verify_inputs(verification)
    best = min(checkpoints, key=checkpoint_quality_key)
    require(best == result["best_checkpoint"], "checkpoint selection disagrees with frozen rule")
    require(best["adapter_sha256"] != cfg["warm_start"]["weights_sha256"], "adapter is unchanged")
    persist(RUN / "selected-checkpoint.json", best)
    return str(TRAIN / best["relative_path"])


def execute(plan_sha):
    require(digest(PLAN) == plan_sha, "training plan changed")
    plan = read(PLAN)
    event(RUN, "sequence_started", pid=os.getpid(), launch_plan_sha256=plan_sha)
    adapter = None
    phase = "preflight"
    try:
        for phase, argv in plan["commands"]:
            require(digest(PLAN) == plan_sha, "training plan changed")
            verify_inputs(plan["locked_sha256"])
            argv = [adapter if arg == PICK else arg for arg in argv]
            with (RUN / f"{phase}-console.log").open("x") as log:
                with subprocess.Popen(
                    argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT
                ) as child:
                    event(RUN, "phase_started", phase=phase, pid=child.pid, command=argv)
                    status = child.wait()
            event(RUN, "phase_exited", phase=phase, exit_code=status)
            require(status == 0 or (phase == "demo" and status == 2), f"{phase} failed ({status})")
            if phase != "paired":
                watchdog = read_rows(RUN / f"{phase}-watchdog.jsonl")[-1]["final"]
                require(
                    watchdog["exit_code"] == status and watchdog["stop_reason"] is None,
                    f"{phase} watchdog reported a stop",
                )
            if phase == "training":
                adapter = verify_training()
                event(
                    RUN, "selected_adapter", path=adapter, **read(RUN / "selected-checkpoint.json")
                )
            elif phase == "demo":
                demo = read(RUN / "candidate-demo.json")
                selected = read(RUN / "selected-checkpoint.json")
                require(
                    demo["adapter_tensors_verified"] == 112
                    and demo["adapter"]["weights_sha256"] == selected["adapter_sha256"],
                    "fresh demo did not verify the selected adapter",
                )
            event(RUN, "phase_verified", phase=phase)
        verify_inputs(plan["locked_sha256"])
    except Exception as exc:
        event(RUN, "sequence_failed", phase=phase, error=f"{type(exc).__name__}: {exc}"[:2000])
        raise
    event(RUN, "sequence_completed", scores_sha256=digest(RUN / "paired-result.json"))


def launch():
    require(not (RUN / "training-launch.json").exists(), "the training sequence already launched")
    require(not TRAIN.exists(), "a training directory already exists")
    plan = make_plan()
    if PLAN.exists():
        require(read(PLAN) == json.loads(json.dumps(plan)), "existing training plan differs")
    else:
        persist(PLAN, plan)
    plan_sha = digest(PLAN)
    argv = [
        "rtk",
        "proxy",
        "/usr/bin/caffeinate",
        "-i",
        str(PYTHON),
        str(Path(__file__).resolve()),
        "--execute",
        plan_sha,
    ]
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with (RUN / "sequence-console.log").open("x") as log:
        child = subprocess.Popen(
            argv,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    launch_record = {
        "pid": child.pid,
        "utc": datetime.now(UTC).isoformat(),
        "command": argv,
        "plan_sha256": plan_sha,
    }
    persist(RUN / "training-launch.json", launch_record)
    print(json.dumps(launch_record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch", action="store_true")
    group.add_argument("--execute")
    args = parser.parse_args()
    if args.launch:
        launch()
    else:
        execute(args.execute)


if __name__ == "__main__":
    main()
