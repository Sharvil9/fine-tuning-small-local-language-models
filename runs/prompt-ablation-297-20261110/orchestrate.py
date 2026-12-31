"""One-shot M11 execution of the four locked cells and offline scoring."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import UTC, datetime

run_dir = Path(__file__).resolve().parent
plan_path = run_dir / "launch-plan.json"
plan_bytes = plan_path.read_bytes()
if hashlib.sha256(plan_bytes).hexdigest() != sys.argv[1]:
    raise SystemExit("Launch plan digest mismatch")
plan = json.loads(plan_bytes)
if hashlib.sha256((run_dir / "preregistration.json").read_bytes()).hexdigest() != plan["preregistration_sha256"]:
    raise SystemExit("Preregistration digest mismatch")

def event(handle, stage, **fields):
    value = {"utc": datetime.now(UTC).isoformat(), "stage": stage, **fields}
    handle.write(json.dumps(value, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())

with (run_dir / "sequence-events.jsonl").open("x", encoding="utf-8") as events:
    event(events, "started", pid=os.getpid())
    for name, argv in plan["commands"].items():
        with (run_dir / f"{name}-console.log").open("x", encoding="utf-8") as log:
            with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT) as child:
                event(events, "running", cell=name, pid=child.pid)
                status = child.wait()
        event(events, "exited", cell=name, exit_code=status)
        if status:
            event(events, "failed", cell=name, exit_code=status)
            raise SystemExit(status if status > 0 else 1)
    event(events, "completed")
