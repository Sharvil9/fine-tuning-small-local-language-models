"""Record time and process RSS while bounding a local model feasibility run."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path, required=True)
parser.add_argument("--seconds", type=int, default=600)
parser.add_argument("--rss-gib", type=int, default=16)
parser.add_argument("command", nargs=argparse.REMAINDER)
args = parser.parse_args()
if not args.command or args.log.exists():
    raise SystemExit("Command and new log are required")
start = time.monotonic()
peak = 0
with args.log.open("x") as log:
    child = subprocess.Popen(args.command, start_new_session=True)
    stop_reason = None
    try:
        while child.poll() is None:
            result = subprocess.run(["rtk", "proxy", "ps", "-A", "-o", "pid=,ppid=,rss="],
                                    check=True, capture_output=True, text=True)
            processes = [tuple(map(int, line.split())) for line in result.stdout.splitlines()
                         if len(line.split()) == 3]
            descendants = {child.pid}
            while True:
                grown = descendants | {pid for pid, parent, _ in processes if parent in descendants}
                if grown == descendants:
                    break
                descendants = grown
            rss = sum(size for pid, _, size in processes if pid in descendants) * 1024
            peak = max(peak, rss)
            pressure = subprocess.run(["rtk", "proxy", "memory_pressure", "-Q"], check=True,
                                      capture_output=True, text=True)
            match = re.search(r"free percentage:\s*(\d+)%", pressure.stdout)
            free_pct = int(match.group(1)) if match else None
            elapsed = time.monotonic() - start
            log.write(json.dumps({"elapsed_seconds": elapsed, "process_rss_bytes": rss,
                                  "system_free_percent": free_pct}) + "\n")
            log.flush()
            if elapsed > args.seconds:
                stop_reason = "wall time limit"
            elif rss > args.rss_gib * 1024**3:
                stop_reason = "process tree RSS limit"
            elif free_pct is not None and free_pct < 5:
                stop_reason = "system memory free below 5 percent"
            if stop_reason:
                os.killpg(child.pid, signal.SIGTERM)
                break
            time.sleep(3)
        try:
            code = child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        raise
    summary = {"exit_code": code, "stop_reason": stop_reason, "peak_process_tree_rss_bytes": peak,
               "elapsed_seconds": time.monotonic() - start,
               "rss_note": "RSS is approximate and is not total MLX or GPU allocation"}
    log.write(json.dumps({"final": summary}) + "\n")
print(json.dumps(summary), flush=True)
raise SystemExit(code if code >= 0 else 1)
