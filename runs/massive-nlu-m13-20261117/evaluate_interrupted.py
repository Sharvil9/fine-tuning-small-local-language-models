"""Evaluate the last selected durable M13 adapter after the training stop."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_massive_qlora import checkpoint_quality_key, digest, event, persist, require

RUN = Path(__file__).resolve().parent
TRAIN = RUN / "training"
PLAN = RUN / "evaluation-recovery-plan.json"
ORIGINAL_PLAN_SHA = "e1670750bb302ac37b04da691ba4945ec34cfb973610e2b3ff4dd92677a9d872"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(lock):
    for name, expected in lock.items():
        require(digest(ROOT / name) == expected, f"sealed evidence changed: {name}")


def prepare():
    original_path = RUN / "training-launch-plan.json"
    require(digest(original_path) == ORIGINAL_PLAN_SHA, "original plan changed")
    original = read(original_path)
    verify(original["locked_sha256"])
    sequence = rows(RUN / "events.jsonl")
    require(sequence[-1]["stage"] == "sequence_failed", "original sequence is not closed")
    watch = rows(RUN / "training-watchdog.jsonl")[-1]["final"]
    require(
        watch["exit_code"] == -9 and watch["stop_reason"] == "system memory free below 5 percent",
        "unexpected termination evidence",
    )
    records = rows(TRAIN / "events.jsonl")
    updates = [r for r in records if r["stage"] == "update"]
    order = read(RUN / "frozen/manifest.json")["source_ids"]["train"]
    require(
        len(updates) == 1621
        and [r["step"] for r in updates] == list(range(1, 1622))
        and [r["source_id"] for r in updates] == order[:1621],
        "recorded training prefix differs",
    )
    checkpoints = [r for r in records if r["stage"] == "checkpoint_saved"]
    require([r["step"] for r in checkpoints] == list(range(240, 1441, 240)), "checkpoint gap")
    verified = []
    for row in checkpoints:
        directory = TRAIN / row["relative_path"]
        stored = read(directory / "checkpoint.json")
        for field in stored:
            require(stored[field] == row[field], f"checkpoint event mismatch: {field}")
        stored["checkpoint_manifest_sha256"] = row["checkpoint_manifest_sha256"]
        lock = {
            directory / name: row[field]
            for name, field in (
                ("adapters.safetensors", "adapter_sha256"),
                ("adapter_config.json", "adapter_config_sha256"),
                ("optimizer.safetensors", "optimizer_sha256"),
                ("checkpoint.json", "checkpoint_manifest_sha256"),
            )
        }
        lock[TRAIN / f"probes-step-{row['step']:05d}.json"] = row["probe_quality"]["predictions_sha256"]
        verify(lock)
        verified.append(stored)
    best = min(verified, key=checkpoint_quality_key)
    require(best["step"] == 1440, "selection no longer agrees")
    persist(RUN / "selected-checkpoint.json", best)
    adapter = str(TRAIN / best["relative_path"])
    commands = [
        [phase, [adapter if arg == "@SELECTED@" else arg for arg in argv]]
        for phase, argv in original["commands"]
        if phase != "training"
    ]
    for phase, _ in commands:
        require(not (RUN / f"{phase}-console.log").exists(), f"{phase} already attempted")
    require(not (RUN / "candidate").exists(), "candidate predictions already exist")
    lock = original["locked_sha256"].copy()
    files = [
        original_path,
        RUN / "events.jsonl",
        RUN / "training-watchdog.jsonl",
        TRAIN / "events.jsonl",
        TRAIN / "configuration.json",
        RUN / "selected-checkpoint.json",
        Path(__file__),
        TRAIN / best["relative_path"] / "adapters.safetensors",
        TRAIN / best["relative_path"] / "adapter_config.json",
        TRAIN / best["relative_path"] / "checkpoint.json",
    ]
    lock.update({str(path): digest(path) for path in files})
    return {
        "objective": "Complete authorized evaluation of an interrupted M13 warm-start experiment",
        "training_status": "incomplete, stopped by resource watchdog",
        "recorded_updates": 1621,
        "durable_checkpoint_step": 1440,
        "unsaved_recorded_updates": 181,
        "selected_checkpoint": best,
        "selection": "unchanged registered probe-quality rule over all complete checkpoints",
        "commands": commands,
        "locked_sha256": lock,
        "recovery": "Inspect evaluation-recovery events, phase logs and watchdogs. "
        "Preserve partial predictions and the original training failure. No training recovery.",
    }


def execute(expected):
    require(digest(PLAN) == expected, "evaluation plan changed")
    plan = read(PLAN)
    log_dir = RUN / "evaluation-recovery"
    log_dir.mkdir(exist_ok=False)
    event(log_dir, "started", pid=os.getpid(), plan_sha256=expected)
    phase = "preflight"
    try:
        for phase, argv in plan["commands"]:
            verify(plan["locked_sha256"])
            with (RUN / f"{phase}-console.log").open("x") as log:
                with subprocess.Popen(
                    argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
                ) as child:
                    event(log_dir, "phase_started", phase=phase, pid=child.pid, command=argv)
                    status = child.wait()
            require(status == 0 or (phase == "demo" and status == 2), f"{phase} failed ({status})")
            if phase != "paired":
                watch = rows(RUN / f"{phase}-watchdog.jsonl")[-1]["final"]
                require(watch["exit_code"] == status and watch["stop_reason"] is None,
                        f"{phase} watchdog stopped")
            if phase == "demo":
                demo = read(RUN / "candidate-demo.json")
                require(
                    demo["adapter_tensors_verified"] == 112
                    and demo["adapter"]["weights_sha256"] == plan["selected_checkpoint"]["adapter_sha256"],
                    "demo adapter differs",
                )
            event(log_dir, "phase_verified", phase=phase, exit_code=status)
        verify(plan["locked_sha256"])
    except Exception as exc:
        event(log_dir, "failed", phase=phase, error=f"{type(exc).__name__}: {exc}")
        raise
    event(log_dir, "completed", scores_sha256=digest(RUN / "paired-result.json"))


def launch():
    require(not PLAN.exists(), "evaluation recovery already registered")
    plan = prepare()
    persist(PLAN, plan)
    argv = [
        "rtk", "proxy", "/usr/bin/caffeinate", "-i", str(ROOT / ".venv/bin/python"),
        str(Path(__file__).resolve()), digest(PLAN),
    ]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    with (RUN / "evaluation-recovery-console.log").open("x") as log:
        child = subprocess.Popen(
            argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    record = {"pid": child.pid, "command": argv, "plan_sha256": digest(PLAN),
              "utc": datetime.now(timezone.utc).isoformat()}
    persist(RUN / "evaluation-recovery-launch.json", record)
    print(json.dumps(record))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--launch":
        launch()
    else:
        execute(sys.argv[1])
