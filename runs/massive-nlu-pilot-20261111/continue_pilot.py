"""Continue M12 after the verified base and smoke phases."""

import json
import subprocess
import sys

from sequence import (
    ROOT,
    RUN,
    best_adapter,
    event,
    projected_pilot_seconds,
    read,
    require,
    sha,
    verify_stage,
)

plan_path = RUN / "pilot-launch-plan.json"
digest = sys.argv[1]
require(sha(plan_path) == digest, "pilot launch plan hash mismatch")
plan = read(plan_path)


def verify():
    require(sha(plan_path) == digest, "pilot launch plan changed")
    for filename, expected in plan["locked_sha256"].items():
        require(sha(ROOT / filename) == expected, f"locked input changed: {filename}")


verify()
history = [
    json.loads(line)
    for line in (RUN / "sequence-events.jsonl").read_text(encoding="utf-8").splitlines()
]
require(
    history[-1]["stage"] == "failed" and history[-1]["phase"] == "pilot",
    "unexpected preceding phase",
)
for phase in ("base", "base_score", "smoke"):
    require(
        any(row["stage"] == "verified" and row["phase"] == phase for row in history),
        f"preceding phase incomplete: {phase}",
    )
    verify_stage(phase, 0, plan)
require(not (RUN / "pilot").exists(), "pilot already exists")
require(
    projected_pilot_seconds() <= plan["pilot_watchdog_seconds"],
    "pilot projection exceeds the bounded budget",
)

with (RUN / "pilot-sequence-events.jsonl").open("x", encoding="utf-8") as events:
    phase = "preflight"
    try:
        for phase, argv in plan["commands"].items():
            verify()
            if "@BEST_ADAPTER@" in argv:
                adapter, checkpoint = best_adapter()
                argv = [adapter if arg == "@BEST_ADAPTER@" else arg for arg in argv]
                event(events, "selected_adapter", phase=phase, checkpoint=checkpoint)
            with (RUN / f"{phase}-console.log").open("x", encoding="utf-8") as log:
                with subprocess.Popen(
                    argv,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ) as child:
                    event(events, "running", phase=phase, pid=child.pid, argv=argv)
                    status = child.wait()
            event(events, "exited", phase=phase, exit_code=status)
            verify_stage(phase, status, plan)
            event(events, "verified", phase=phase)
        verify()
    except Exception as exc:
        event(events, "failed", phase=phase, error=f"{type(exc).__name__}: {exc}")
        raise
    event(events, "completed")
