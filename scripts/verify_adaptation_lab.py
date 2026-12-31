#!/usr/bin/env python3
"""Explicit development demonstrations; writes evidence only when invoked."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from project01.adaptation_lab import DEMOS, VARIANTS


def request(url, payload=None):
    req = Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={} if payload is None else {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=10) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    pairs = [(text, ["base", "m13"]) for _, text in DEMOS]
    pairs += [(DEMOS[1][1], ["m12", "m13"]), (DEMOS[1][1], ["m13", "base"])]
    for index, (text, variants) in enumerate(pairs, 1):
        output = args.output / f"pair-{index:02}.json"
        pending = args.output / f"pair-{index:02}-pending.json"
        if output.exists():
            job = json.loads(output.read_text())
        else:
            if pending.exists():
                job_id = json.loads(pending.read_text())["id"]
            else:
                job_id = request(args.url + "/api/compare", {"text": text, "variants": variants})[
                    "id"
                ]
                with pending.open("x") as stream:
                    json.dump({"id": job_id, "text": text, "variants": variants}, stream, indent=2)
            deadline = time.monotonic() + 200
            while True:
                job = request(args.url + "/api/jobs/" + job_id)
                if job["status"] != "running":
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        "inspect active server and saved pending job; do not regenerate"
                    )
                time.sleep(0.3)
            with output.open("x") as stream:
                json.dump(job, stream, ensure_ascii=False, indent=2)
        assert job["text"] == text and job["status"] == "complete", job
        assert [c["variant"] for c in job["conditions"]] == variants
        a, b = [c["result"] for c in job["conditions"]]
        assert a["shared"] == b["shared"] and a["prompt_token_ids"] == b["prompt_token_ids"]
        assert a["worker_pid"] != b["worker_pid"]
        assert a["condition_finished_monotonic"] <= b["condition_started_monotonic"]
        for result in (a, b):
            adapted = result["variant"] != "base"
            assert result["worker_exit_code"] == 0
            assert result["adapter_tensors_verified"] == (112 if adapted else 0)
            assert (result["adapter"]["weights_sha256"] if adapted else None) == (
                VARIANTS[result["variant"]]["sha256"]
            )
            assert result["finish_reason"] != "generation_error"
        print(f"Pair {index:02}: verified {variants} in {job['elapsed_seconds']:.2f}s", flush=True)
    print("Ten development pairs verified, including M12 selection and base after M13.", flush=True)


if __name__ == "__main__":
    main()
