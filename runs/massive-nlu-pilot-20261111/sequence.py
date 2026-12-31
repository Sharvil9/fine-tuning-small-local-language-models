"""Run the one registered M12 sequence with file-backed watchdogs."""

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
LOCK = RUN / "launch-plan.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def event(stream, stage, **fields):
    row = {"utc": datetime.now(UTC).isoformat(), "stage": stage, **fields}
    stream.write(json.dumps(row, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def verify_inputs(plan, expected):
    require(sha(LOCK) == expected, "launch plan changed")
    for name, digest in plan["locked_sha256"].items():
        require(sha(ROOT / name) == digest, f"locked input changed: {name}")


def best_adapter():
    result = read(RUN / "pilot/result.json")
    require(
        result["status"] == "passed" and 600 <= result["completed_updates"] <= 960,
        "no completed authorized pilot",
    )
    checkpoint = result["best_checkpoint"]
    directory = (RUN / "pilot" / checkpoint["relative_path"]).resolve(strict=True)
    require(directory.is_relative_to(RUN / "pilot/checkpoints"), "checkpoint escaped pilot")
    for filename, digest in (
        ("adapters.safetensors", checkpoint["adapter_sha256"]),
        ("adapter_config.json", checkpoint["adapter_config_sha256"]),
        ("checkpoint.json", checkpoint["checkpoint_manifest_sha256"]),
    ):
        require(sha(directory / filename) == digest, f"best checkpoint changed: {filename}")
    return str(directory), checkpoint


def projected_pilot_seconds():
    smoke = read(RUN / "smoke/result.json")
    rows = [
        json.loads(line)
        for line in (RUN / "smoke/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    updates = [row["elapsed_seconds"] for row in rows if row["stage"] == "update"]
    require(len(updates) == 8 and min(updates) > 0, "missing smoke timings")
    training = sum(updates)
    overhead = max(0.0, smoke["elapsed_seconds"] - training)
    return training * (960 / len(updates)) + overhead * 5


def verify_stage(name, status, plan):
    if name in {"base_demo", "adapted_demo"}:
        raw = read(RUN / f"{name}.json")
        require(
            status in {0, 2}
            and raw["finish_reason"] in {"stop", "length"}
            and bool(raw["validation"]["valid"]) == (status == 0),
            "no recorded CLI result",
        )
        if name == "adapted_demo":
            require(raw["adapter_tensors_verified"] == 112, "adapter CLI reload unverified")
        return
    require(status == 0, f"{name} exited {status}")
    if name in {"base", "adapted"}:
        result = read(RUN / name / "summary.json")
        require(
            result["status"] == "completed" and result["case_count"] == plan["paired_count"],
            "incomplete benchmark",
        )
        if name == "adapted":
            require(result["adapter_tensors_verified"] == 112, "adapter reload unverified")
    elif name == "base_score":
        result = read(RUN / "base-metrics.json")
        require(result["base"]["case_count"] == plan["paired_count"], "incomplete baseline score")
    elif name == "smoke":
        result = read(RUN / "smoke/result.json")
        require(
            result["status"] == "passed"
            and result["completed_updates"] == 8
            and result["maximum_adapter_delta"] > 0,
            "smoke did not verify LoRA updates",
        )
    elif name == "pilot":
        best_adapter()
    elif name == "paired":
        result = read(RUN / "paired-result.json")
        require(
            result["paired_joint_exact"]["case_count"] == plan["paired_count"],
            "incomplete paired result",
        )


def run(expected):
    require(sha(LOCK) == expected, "unexpected launch-plan digest")
    plan = read(LOCK)
    verify_inputs(plan, expected)
    with (RUN / "sequence-events.jsonl").open("x", encoding="utf-8") as events:
        event(events, "started", pid=os.getpid(), lock_sha256=expected)
        name = "preflight"
        try:
            for name, argv in plan["commands"].items():
                verify_inputs(plan, expected)
                if name == "pilot":
                    projected = projected_pilot_seconds()
                    event(events, "smoke_projection", estimated_pilot_seconds=projected)
                    require(
                        projected <= plan["pilot_watchdog_seconds"],
                        "smoke projects beyond the registered pilot budget",
                    )
                if "@BEST_ADAPTER@" in argv:
                    adapter, checkpoint = best_adapter()
                    argv = [adapter if arg == "@BEST_ADAPTER@" else arg for arg in argv]
                    event(events, "selected_adapter", phase=name, checkpoint=checkpoint)
                with (RUN / f"{name}-console.log").open("x", encoding="utf-8") as log:
                    with subprocess.Popen(
                        argv,
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    ) as child:
                        event(events, "running", phase=name, pid=child.pid, argv=argv)
                        status = child.wait()
                event(events, "exited", phase=name, exit_code=status)
                verify_stage(name, status, plan)
                event(events, "verified", phase=name)
            verify_inputs(plan, expected)
        except Exception as exc:
            event(events, "failed", phase=name, error=f"{type(exc).__name__}: {exc}")
            raise
        event(events, "completed")


if __name__ == "__main__":
    run(sys.argv[1])
