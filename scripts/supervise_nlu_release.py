#!/usr/bin/env python3
"""Bound one release inference process using macOS pressure and swap telemetry."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

PRESSURE_SECONDS = 30
SWAP_GROWTH_BYTES = 1024**3
SAMPLE_SECONDS = 3


def command_output(*argv):
    return subprocess.run(
        ["rtk", "proxy", *argv], check=True, capture_output=True, text=True, timeout=5
    ).stdout


def parse_pressure(text):
    match = re.search(r"memorystatus_vm_pressure_level:\s*(\d+)", text)
    if not match or int(match[1]) not in {1, 2, 4}:
        raise ValueError("unrecognized macOS memory-pressure flag")
    return int(match[1])


def parse_swap(text):
    match = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT])", text)
    if not match:
        raise ValueError("unrecognized macOS swap-usage output")
    return int(float(match[1]) * 1024 ** ("KMGT".index(match[2]) + 1))


def parse_vm_stat(text):
    page_size = re.search(r"page size of (\d+) bytes", text)
    counters = {}
    for field in ("Pageouts", "Swapins", "Swapouts"):
        match = re.search(rf"(?m)^{field}:\s*(\d+)\.", text)
        if not match:
            raise ValueError(f"missing vm_stat counter {field}")
        counters[field.lower()] = int(match[1])
    if not page_size:
        raise ValueError("missing vm_stat page size")
    return {"page_size_bytes": int(page_size[1]), **counters}


def process_tree_rss(root_pid, text):
    processes = [tuple(map(int, line.split())) for line in text.splitlines() if line.strip()]
    descendants = {root_pid}
    while True:
        expanded = descendants | {pid for pid, parent, _ in processes if parent in descendants}
        if expanded == descendants:
            return 1024 * sum(rss for pid, _, rss in processes if pid in descendants)
        descendants = expanded


def sample_memory(root_pid):
    status = command_output("sysctl", "kern.memorystatus_vm_pressure_level", "vm.swapusage")
    free = command_output("memory_pressure", "-Q")
    free_match = re.search(r"free percentage:\s*(\d+)%", free)
    return {
        "process_rss_bytes": process_tree_rss(
            root_pid, command_output("ps", "-A", "-o", "pid=,ppid=,rss=")
        ),
        "pressure_level": parse_pressure(status),
        "swap_used_bytes": parse_swap(status),
        "system_free_percent": int(free_match[1]) if free_match else None,
        **parse_vm_stat(command_output("vm_stat")),
    }


class PressureGuard:
    """Require sustained pressure or pressure accompanied by rapid swap growth."""

    def __init__(self):
        self.critical_since = None
        self.pressured_samples = deque()

    def update(self, elapsed, level, swap_used):
        if level not in {1, 2, 4}:
            raise ValueError("unrecognized macOS memory-pressure flag")
        if level == 4:
            if self.critical_since is None:
                self.critical_since = elapsed
            if elapsed - self.critical_since >= PRESSURE_SECONDS:
                return "critical macOS memory pressure sustained for 30 seconds"
        else:
            self.critical_since = None
        if level == 1:
            self.pressured_samples.clear()
            return None
        self.pressured_samples.append((elapsed, swap_used))
        while (
            len(self.pressured_samples) > 1
            and self.pressured_samples[1][0] <= elapsed - PRESSURE_SECONDS
        ):
            self.pressured_samples.popleft()
        start, baseline = self.pressured_samples[0]
        if elapsed - start >= PRESSURE_SECONDS and swap_used - baseline >= SWAP_GROWTH_BYTES:
            return "macOS pressure with at least 1 GiB swap growth across 30 seconds"
        return None


def append(log, value):
    log.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    log.flush()
    os.fsync(log.fileno())


def stop_child(child):
    if child.poll() is not None:
        return child.returncode
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return child.wait()
    try:
        return child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        return child.wait()


def interrupted(signum, _frame):
    raise InterruptedError(f"supervisor received {signal.Signals(signum).name}")


class CalendarDeadline:
    """Stop on either clock's limit; fail closed on a material backward clock step."""

    def __init__(self, seconds, deadline_unix=None, calendar=None, monotonic=None):
        self.calendar = time.time if calendar is None else calendar
        self.monotonic = time.monotonic if monotonic is None else monotonic
        self.calendar_start = self.calendar()
        self.monotonic_start = self.monotonic()
        self.seconds = seconds
        self.deadline_unix = min(
            self.calendar_start + seconds,
            deadline_unix if deadline_unix is not None else self.calendar_start + seconds,
        )

    def sample(self):
        now = self.calendar()
        elapsed = self.monotonic() - self.monotonic_start
        calendar_elapsed = now - self.calendar_start
        reason = None
        if now >= self.deadline_unix:
            reason = "registered calendar deadline reached"
        elif elapsed >= self.seconds:
            reason = "monotonic time limit reached"
        elif calendar_elapsed - elapsed < -5:
            reason = "calendar clock regressed relative to monotonic time"
        return {"calendar_unix": now, "calendar_elapsed_seconds": calendar_elapsed,
                "elapsed_seconds": elapsed, "deadline_reason": reason}

    def assert_open(self):
        sample = self.sample()
        if sample["deadline_reason"]:
            raise TimeoutError(sample["deadline_reason"])
        return sample


def supervise(args):
    clock = CalendarDeadline(args.seconds, getattr(args, "deadline_unix", None))
    calendar_start = clock.calendar_start
    peak = 0
    reason = error = None
    child = None
    code = 1
    guard = PressureGuard()
    summary_path = args.log.with_name(args.log.name + ".summary.json")
    if args.log.exists() or summary_path.exists():
        raise ValueError("a new watchdog log is required")
    with args.log.open("x", encoding="utf-8") as log:
        try:
            clock.assert_open()
            child = subprocess.Popen(args.command, start_new_session=True)
            append(
                log,
                {
                    "stage": "started",
                    "pid": child.pid,
                    "command": args.command,
                    "seconds_limit": args.seconds,
                    "rss_limit_bytes": args.rss_gib * 1024**3,
                    "critical_pressure_seconds": PRESSURE_SECONDS,
                    "pressure_swap_growth_bytes": SWAP_GROWTH_BYTES,
                    "pressure_flags": {"normal": 1, "warning": 2, "critical": 4},
                    "system_free_percent_role": "telemetry only",
                    "calendar_start_unix": calendar_start,
                    "deadline_unix": clock.deadline_unix,
                    "clock_policy": "calendar deadline OR monotonic limit; backward discrepancy >5s stops",
                },
            )
            while child.poll() is None:
                timing = clock.sample()
                if timing["deadline_reason"]:
                    reason = timing["deadline_reason"]
                    break
                sample = sample_memory(child.pid)
                timing = clock.sample()
                elapsed = timing["elapsed_seconds"]
                peak = max(peak, sample["process_rss_bytes"])
                append(log, {"stage": "sample", **timing, **sample})
                if timing["deadline_reason"]:
                    reason = timing["deadline_reason"]
                elif sample["process_rss_bytes"] > args.rss_gib * 1024**3:
                    reason = "process tree RSS limit"
                else:
                    reason = guard.update(
                        elapsed, sample["pressure_level"], sample["swap_used_bytes"]
                    )
                if reason:
                    break
                time.sleep(SAMPLE_SECONDS)
            code = stop_child(child) if reason else child.wait()
        except (Exception, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"[:1000]
            reason = (
                "supervisor interrupted"
                if isinstance(exc, (InterruptedError, KeyboardInterrupt))
                else str(exc) if isinstance(exc, TimeoutError) else "monitoring failure"
            )
            if child is not None:
                code = stop_child(child)
        timing = clock.sample()
        if timing["deadline_reason"] and reason is None:
            reason = timing["deadline_reason"]
        summary = {
            "exit_code": code,
            "stop_reason": reason,
            "error": error,
            "peak_process_tree_rss_bytes": peak,
            "elapsed_seconds": timing["elapsed_seconds"],
            "calendar_elapsed_seconds": timing["calendar_elapsed_seconds"],
            "deadline_unix": clock.deadline_unix,
            "rss_note": "RSS is approximate and excludes some MLX/GPU allocations",
        }
        append(log, {"final": summary})
        pending = summary_path.with_name(summary_path.name + ".pending")
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.rename(summary_path)
    print(json.dumps(summary), flush=True)
    return 1 if reason or error or code < 0 else code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--rss-gib", type=int, default=16)
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or not 0 < args.seconds <= 10800 or args.rss_gib <= 0:
        parser.error("provide a command, a positive timeout up to 10800 seconds, and an RSS cap")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
