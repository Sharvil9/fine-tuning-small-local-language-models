"""Local, ephemeral comparisons using isolated instances of the frozen NLU runtime."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files

from project01 import intent_slots as nlu

FROZEN_RUNTIME = "5a6cd30e3aeeb4b291a91c30d3dc31cd7e16268a70bbc9f9aedbec507e422ec6"
LABELS_SHA = "fc60f3087c8d386180d31771767c79bc8b59cabe32fe407beef6b71fb2d57925"
CONFIG_SHA = "18724cfd83c78554cae932cdfb09fb7f286c0ff2d1780bb61b3259c97989e133"
VARIANTS = {
    "base": {"name": "Pretrained Gemma", "adapter": None, "sha256": None},
    "m12": {
        "name": "M12 · step 960",
        "adapter": "runs/massive-nlu-pilot-20261111/pilot/checkpoints/step-00960",
        "sha256": "74e0c33fdb6e75773627d6492967cfd0101ffd7d578316dca3f838261fccd715",
    },
    "m13": {
        "name": "M13 · step 1,440",
        "adapter": "runs/massive-nlu-m13-20261117/training/checkpoints/step-01440",
        "sha256": "dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90",
    },
}
DEMOS = [
    ("No slots", "hello there"),
    ("One field", "turn off the kitchen lights"),
    ("Spelled-out time", "set an alarm for seven tomorrow morning"),
    ("Numeric time", "set an alarm for 7:30 tomorrow morning"),
    ("Several fields", "remind me to call Alex tomorrow at 9 in the morning"),
    ("Descriptors", "play some relaxing jazz music"),
    ("Repeated fields", "set alarms for seven and eight tomorrow"),
    ("Ambiguous / unsupported", "start a timer for fifteen minutes, or maybe just cancel it"),
]
WORKER_TIMEOUT = 90
ACTIVE_WORKERS = set()
WORKERS_LOCK = threading.Lock()
BENCHMARK_SNAPSHOTS = ("m14.json", "m17.json", "m18.json")


def recorded_benchmarks() -> dict:
    experiments = []
    for name in BENCHMARK_SNAPSHOTS:
        path = files("project01").joinpath("lab", name)
        if path.is_file():
            experiments.extend(json.loads(path.read_text())["experiments"])
    return {"experiments": experiments}


def approved_adapter(variant: str) -> dict | None:
    spec = VARIANTS[variant]
    info = nlu._adapter_info(nlu.ROOT / spec["adapter"]) if spec["adapter"] else None
    if info and (info["weights_sha256"] != spec["sha256"] or info["config_sha256"] != CONFIG_SHA):
        raise ValueError("approved adapter identity mismatch")
    return info


def inspect_views(raw: str, text: str, labels: dict, finish: str) -> dict:
    strict = nlu.inspect_response(raw, text, labels, finish)
    diagnostic = {**strict, "fence_treated": False}
    if finish == "stop" and not strict["json_valid"]:
        match = nlu._JSON_FENCE.fullmatch(raw.strip())
        if match and not re.search(r"(?m)^[ \t]*```", match[1]):
            diagnostic = {
                **nlu.inspect_response(match[1], text, labels, finish),
                "fence_treated": True,
            }
    return {"strict": strict, "diagnostic": diagnostic}


def differences(left: dict, right: dict) -> dict:
    """Compare exact occurrences; neither side is an implicit reference."""
    a, b = left.get("parsed"), right.get("parsed")
    if a is None or b is None:
        return {"available": False, "reason": "Both outputs need the required JSON structure."}
    x, y = nlu._slot_multiset(a), nlu._slot_multiset(b)

    def occurrences(counter: Counter) -> list[dict]:
        return [{"name": name, "value": value} for name, value in counter.elements()]

    return {
        "available": True,
        "interpretation": "Unscored differences; additional fields do not establish correctness.",
        "same_intent": a["intent"] == b["intent"],
        "left_intent": a["intent"],
        "right_intent": b["intent"],
        "common": occurrences(x & y),
        "only_left": occurrences(x - y),
        "only_right": occurrences(y - x),
    }


def score_reference(text: str, reference: dict, result: dict, labels: dict) -> dict:
    row = {"source_id": "manual-reference", "utterance": text, **reference}
    pred = {"source_id": row["source_id"], **result}
    return {
        mode: nlu.score_predictions([row], [pred], labels, diagnostic_fence=diagnostic)[1][0]
        for mode, diagnostic in (("strict", False), ("diagnostic", True))
    }


def worker(variant: str) -> int:
    """stdin carries the command; stdout is a private pipe to the local server."""
    try:
        text = json.load(sys.stdin)["text"]
        labels = nlu.load_labels(nlu.DEFAULT_LABELS)
        started = time.monotonic()
        shared = nlu._base_config(nlu.DEFAULT_LABELS)
        if (
            shared["implementation_sha256"] != FROZEN_RUNTIME
            or shared["labels_sha256"] != LABELS_SHA
        ):
            raise ValueError("frozen inference implementation or vocabulary changed")
        if shared["versions"] != {"mlx": "0.32.2", "mlx-lm": "0.32.2", "transformers": "5.22.1"}:
            raise ValueError("runtime versions differ from the registered M14 configuration")
        adapter = approved_adapter(variant)
        verified = time.monotonic()
        mx, model, tokenizer, sampler, count = nlu._load_model(adapter)
        from mlx.utils import tree_flatten

        tensors = [
            k for k, _ in tree_flatten(model.parameters()) if k.endswith(("lora_a", "lora_b"))
        ]
        if len(tensors) != (112 if adapter else 0) or count != len(tensors):
            raise ValueError("unexpected adapter tensors in this isolated model condition")
        loaded = time.monotonic()
        tokens = nlu.prompt_tokens(tokenizer, text, labels)
        print(nlu.canonical_json({"event": "generating"}), flush=True)
        generated = nlu._generate(model, tokenizer, tokens, sampler)
        result = {
            "variant": variant,
            "worker_pid": os.getpid(),
            "shared": shared,
            "adapter": adapter,
            "adapter_tensors_verified": count,
            "prompt_token_ids": tokens,
            "prompt_sha256": hashlib.sha256(nlu.canonical_json(tokens).encode()).hexdigest(),
            "verification_seconds": verified - started,
            "load_seconds": loaded - verified,
            "peak_mlx_bytes": nlu._check_peak(mx),
            **generated,
            "views": inspect_views(generated["output"], text, labels, generated["finish_reason"]),
        }
        print(nlu.canonical_json({"event": "result", "record": result}), flush=True)
        return 0
    except Exception as exc:
        message = (
            str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else type(exc).__name__
        )
        print(nlu.canonical_json({"event": "error", "error": message[:300]}), flush=True)
        return 1


def run_isolated(variant: str, text: str, phase, timeout: float = WORKER_TIMEOUT) -> dict:
    """Wait for a child to exit before returning, including on error or timeout."""
    command = [
        "rtk",
        "proxy",
        sys.executable,
        "-m",
        "project01.adaptation_lab",
        "--worker",
        variant,
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    started = time.monotonic()
    result, error = None, None
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    ) as process:
        with WORKERS_LOCK:
            ACTIVE_WORKERS.add(process.pid)
        try:
            process.stdin.write(nlu.canonical_json({"text": text}).encode())
            process.stdin.close()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                pending = b""
                while selector.get_map():
                    if time.monotonic() - started > timeout:
                        raise TimeoutError(f"model condition exceeded {timeout:g} seconds")
                    for key, _ in selector.select(0.2):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        pending += chunk
                        if len(pending) > 1_000_000:
                            raise ValueError("unexpected worker response size")
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            event = json.loads(line)
                            if event["event"] == "generating":
                                phase("generating")
                            elif event["event"] == "result":
                                result = event["record"]
                            elif event["event"] == "error":
                                error = event["error"]
                process.wait(timeout=max(0.1, timeout - (time.monotonic() - started)))
            if process.returncode or result is None:
                raise ValueError(error or "model worker exited without a prediction")
            result["condition_seconds"] = time.monotonic() - started
            result["condition_started_monotonic"] = started
            result["condition_finished_monotonic"] = time.monotonic()
            result["worker_exit_code"] = process.returncode
            return result
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            with WORKERS_LOCK:
                ACTIVE_WORKERS.discard(process.pid)


class Comparisons:
    def __init__(self, labels: dict, runner=run_isolated):
        self.labels, self.runner = labels, runner
        self.busy, self.lock = threading.Lock(), threading.Lock()
        self.job = None

    def submit(self, body: dict) -> str:
        if not isinstance(body, dict) or set(body) - {"text", "variants", "reference"}:
            raise ValueError("expected text, approved variants and optional reference")
        text, variants = body.get("text"), body.get("variants", ["base", "m13"])
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 4096:
            raise ValueError("enter a nonempty command of at most 4096 UTF-8 bytes")
        if (
            not isinstance(variants, list)
            or not 1 <= len(variants) <= 2
            or any(not isinstance(v, str) or v not in VARIANTS for v in variants)
            or len(set(variants)) != len(variants)
        ):
            raise ValueError("select one or two distinct approved model IDs: base, m12, m13")
        reference = body.get("reference")
        if reference is not None:
            status = nlu.inspect_response(nlu.canonical_json(reference), text, self.labels)
            if not status["valid"]:
                raise ValueError("invalid user reference: " + "; ".join(status["errors"]))
        if not self.busy.acquire(blocking=False):
            raise BlockingIOError("a model comparison is already running")
        job = {
            "id": uuid.uuid4().hex,
            "status": "running",
            "text": text,
            "reference_source": "user-provided" if reference is not None else None,
            "conditions": [{"variant": v, "phase": "waiting"} for v in variants],
        }
        with self.lock:
            self.job = job
        threading.Thread(target=self._run, args=(job, reference), daemon=True).start()
        return job["id"]

    def _run(self, job: dict, reference: dict | None) -> None:
        started = time.monotonic()
        try:
            for condition in job["conditions"]:

                def phase(value, condition=condition):
                    with self.lock:
                        condition["phase"] = value

                phase("loading")
                try:
                    result = self.runner(condition["variant"], job["text"], phase)
                    if reference is not None:
                        result["reference_scores"] = score_reference(
                            job["text"], reference, result, self.labels
                        )
                    with self.lock:
                        if result["finish_reason"] == "generation_error":
                            condition.update(
                                result=result,
                                phase="error",
                                error=result.get("generation_error", "generation failed"),
                            )
                        else:
                            condition.update(result=result, phase="complete")
                except Exception as exc:
                    with self.lock:
                        condition.update(phase="error", error=str(exc)[:300])
            with self.lock:
                results = [c.get("result") for c in job["conditions"]]
                if len(results) == 2 and all(results):
                    a, b = results
                    if a["shared"] != b["shared"] or a["prompt_token_ids"] != b["prompt_token_ids"]:
                        job["error"] = "pair configuration or prompt-token mismatch; do not compare"
                    else:
                        job["differences"] = {
                            mode: differences(a["views"][mode], b["views"][mode])
                            for mode in ("strict", "diagnostic")
                        }
                job.update(
                    status="error"
                    if job.get("error") or any(c["phase"] == "error" for c in job["conditions"])
                    else "complete",
                    elapsed_seconds=time.monotonic() - started,
                )
        except Exception as exc:
            with self.lock:
                job.update(
                    status="error",
                    error=f"Comparison failed: {type(exc).__name__}",
                    elapsed_seconds=time.monotonic() - started,
                )
        finally:
            with self.lock:
                job["finished_at"] = time.monotonic()
            self.busy.release()

    def get(self, job_id: str) -> dict:
        with self.lock:
            if self.job and time.monotonic() - self.job.get("finished_at", time.monotonic()) > 900:
                self.job = None
            if not self.job or self.job["id"] != job_id:
                raise KeyError("comparison expired or replaced; inputs are not saved")
            return copy.deepcopy(self.job)


class LabHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send_body(self, status: int, body: bytes, media: str):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status: int, value: dict):
        self.send_body(
            status, nlu.canonical_json(value).encode(), "application/json; charset=utf-8"
        )

    def do_GET(self):
        assets = {
            "/": ("index.html", "text/html"),
            "/lab.css": ("lab.css", "text/css"),
            "/lab.js": ("lab.js", "text/javascript"),
        }
        if self.path in assets:
            name, media = assets[self.path]
            self.send_body(200, files("project01").joinpath("lab", name).read_bytes(), media)
        elif self.path == "/health":
            self.reply(
                200,
                {
                    "status": "ready",
                    "strategy": "fresh serial subprocesses",
                    "busy": self.server.comparisons.busy.locked(),
                    "model": nlu.MODEL_REPO,
                    "revision": nlu.MODEL_REVISION,
                },
            )
        elif self.path == "/api/config":
            self.reply(
                200,
                {
                    "variants": VARIANTS,
                    "demos": DEMOS,
                    "generation": nlu.GENERATION,
                    "prompt_version": nlu.PROMPT_VERSION,
                    "model": nlu.MODEL_REPO,
                    "revision": nlu.MODEL_REVISION,
                    "labels": self.server.comparisons.labels,
                },
            )
        elif self.path == "/api/benchmarks":
            self.reply(200, recorded_benchmarks())
        elif self.path.startswith("/api/jobs/"):
            try:
                self.reply(200, self.server.comparisons.get(self.path.removeprefix("/api/jobs/")))
            except KeyError:
                self.reply(404, {"error": "comparison_expired_or_replaced"})
        else:
            self.reply(404, {"error": "not_found"})

    def read_body(self) -> dict:
        host = self.headers.get("Host")
        if host not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }:
            raise ValueError("localhost Host required")
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + host:
            raise ValueError("same-origin requests required")
        length = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(length) != 1 or not length[0].isdigit():
            raise ValueError("one Content-Length required")
        if int(length[0]) > 16384:
            raise ValueError("request exceeds 16 KiB")
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            raise ValueError("application/json required")
        raw = self.rfile.read(int(length[0]))
        if len(raw) != int(length[0]):
            raise ValueError("incomplete request body")
        body = json.loads(
            raw.decode(), object_pairs_hook=nlu._unique_object, parse_constant=nlu._reject_constant
        )
        nlu.canonical_json(body).encode()
        return body

    def do_POST(self):
        if self.path not in {"/api/compare", "/predict"}:
            self.reply(404, {"error": "not_found"})
            return
        try:
            body = self.read_body()
            if self.path == "/predict":
                if not isinstance(body, dict) or set(body) != {"text"}:
                    raise ValueError("expected text only")
                body = {**body, "variants": ["m13"]}
            job_id = self.server.comparisons.submit(body)
            if self.path == "/api/compare":
                self.reply(202, {"id": job_id})
                return
            while (job := self.server.comparisons.get(job_id))["status"] == "running":
                time.sleep(0.1)
            condition = job["conditions"][0]
            if condition["phase"] == "error":
                self.reply(500, {"error": condition["error"]})
            else:
                view = condition["result"]["views"]["strict"]
                self.reply(
                    200 if view["valid"] else 422,
                    view["parsed"]
                    if view["valid"]
                    else {"error": "invalid_prediction", "details": view["errors"]},
                )
        except BlockingIOError:
            self.reply(409, {"error": "a comparison is already running"})
        except KeyError:
            self.reply(409, {"error": "comparison expired or replaced"})
        except (ValueError, UnicodeError, TimeoutError, RecursionError) as exc:
            self.reply(400, {"error": str(exc)[:300]})


class LabServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, comparisons: Comparisons):
        self.comparisons = comparisons
        super().__init__(address, LabHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    if nlu._sha256(nlu.DEFAULT_LABELS) != LABELS_SHA:
        raise ValueError("approved vocabulary mismatch")
    for variant in VARIANTS:
        approved_adapter(variant)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with LabServer(("127.0.0.1", args.port), Comparisons(labels)) as server:
        print(f"Adaptation Lab: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with WORKERS_LOCK:
                for pid in ACTIVE_WORKERS:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
