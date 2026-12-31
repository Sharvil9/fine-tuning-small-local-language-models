"""Run the two frozen final-test conditions sequentially, then score offline."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_massive_final import MANIFEST, RUN, verify_manifest
from run_massive_qlora import digest, event, persist, require

EXPECTED = "7b11c19bbaf6a369f34740dd3a34243d25903db510bebfc38d2b59e8a0bae029"
PYTHON = str(ROOT / ".venv/bin/python")
PLAN = RUN / "launch-plan.json"


def commands():
    result = []
    for condition in ("base", "adapted"):
        argv = [
            "rtk", "proxy", PYTHON, "scripts/supervise_nlu_release.py",
            "--log", str(RUN / f"{condition}-watchdog.jsonl"),
            "--seconds", "10800", "--rss-gib", "16",
            "rtk", "proxy", PYTHON, "scripts/run_massive_final.py", "benchmark",
            "--condition", condition, "--manifest-sha256", EXPECTED,
        ]
        result.append((condition, argv))
    result.append(("score", [
        "rtk", "proxy", PYTHON, "scripts/run_massive_final.py",
        "score", "--manifest-sha256", EXPECTED,
    ]))
    return result


def execute(expected_plan):
    require(digest(PLAN) == expected_plan, "sequence launch plan changed")
    plan = json.loads(PLAN.read_text())
    require(digest(Path(__file__)) == plan["driver_sha256"], "driver changed")
    verify_manifest(EXPECTED)
    event(RUN, "sequence_started", pid=os.getpid(), manifest_sha256=EXPECTED)
    phase = "preflight"
    try:
        for phase, argv in plan["commands"]:
            verify_manifest(EXPECTED)
            with (RUN / f"{phase}-console.log").open("x") as log:
                with subprocess.Popen(
                    argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT
                ) as child:
                    event(RUN, "phase_started", phase=phase, pid=child.pid, command=argv)
                    status = child.wait()
            event(RUN, "phase_exited", phase=phase, exit_code=status)
            require(status == 0, f"{phase} failed ({status}); preserve and inspect before missing-only recovery")
            if phase != "score":
                summary = json.loads((RUN / phase / "summary.json").read_text())
                require(summary["case_count"] == 2974, "condition case count differs")
                require(summary["predictions_sha256"] == digest(RUN / phase / "predictions.jsonl"),
                        "condition output digest differs")
            event(RUN, "phase_verified", phase=phase)
    except Exception as exc:
        event(RUN, "sequence_failed", phase=phase, error=f"{type(exc).__name__}: {exc}")
        raise
    event(RUN, "sequence_completed", result_sha256=digest(RUN / "result.json"))


def launch():
    verify_manifest(EXPECTED)
    require(not PLAN.exists(), "final sequence is already registered")
    require(not (RUN / "base").exists() and not (RUN / "adapted").exists(),
            "prediction output already exists")
    plan = {
        "objective": "complete one-time paired final English MASSIVE test",
        "manifest_sha256": EXPECTED,
        "driver_sha256": digest(Path(__file__)),
        "commands": commands(),
        "recovery": "Inspect the active processes and all attempt/watchdog logs. "
        "Do not repeat this launcher. Resume only a failed condition's missing records "
        "with benchmark --resume and the same manifest, under a new watchdog log. "
        "Never replace saved failures or complete predictions.",
    }
    persist(PLAN, plan)
    argv = [
        "rtk", "proxy", "/usr/bin/caffeinate", "-i", PYTHON,
        str(Path(__file__).resolve()), digest(PLAN),
    ]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    with (RUN / "sequence-console.log").open("x") as log:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, env=env,
        )
    result = {"pid": child.pid, "utc": datetime.now(timezone.utc).isoformat(),
              "command": argv, "plan_sha256": digest(PLAN)}
    persist(RUN / "launch.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1] == "--launch":
        launch()
    else:
        execute(sys.argv[1])
