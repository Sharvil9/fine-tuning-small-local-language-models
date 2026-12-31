"""Serve the selected English MASSIVE adapter through a local HTTP interface."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from project01 import intent_slots

DEFAULT_ADAPTER = (
    intent_slots.ROOT / "runs/massive-nlu-m13-20261117/training/checkpoints/step-01440"
)
ADAPTER_SHA256 = "dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90"
MAX_BODY_BYTES = 65_536
REQUEST_TIMEOUT_SECONDS = 10


class PredictionError(Exception):
    def __init__(self, status: int, error: str, details: list[str] | None = None):
        super().__init__(error)
        self.status = status
        self.body = {"error": error}
        if details:
            self.body["details"] = details


class NLUModel:
    """Load once and reuse the same validated MLX model for sequential requests."""

    def __init__(self, adapter: Path = DEFAULT_ADAPTER, labels: Path = intent_slots.DEFAULT_LABELS):
        self.labels = intent_slots.load_labels(labels)
        base = intent_slots.verify_local_model()
        adapter_info = intent_slots._adapter_info(adapter)
        if adapter_info["weights_sha256"] != ADAPTER_SHA256:
            raise ValueError("serving requires the selected M13 step-1440 adapter")
        self.mx, self.model, self.tokenizer, self.sampler, tensors = intent_slots._load_model(
            adapter_info
        )
        if tensors != 112:
            raise ValueError("expected verification of all 112 saved adapter tensors")
        intent_slots._check_peak(self.mx)
        self.identity = {
            "status": "ready",
            "model": base["repo"],
            "revision": base["revision"],
            "adapter_sha256": adapter_info["weights_sha256"],
            "adapter_tensors_verified": tensors,
            "prompt_version": intent_slots.PROMPT_VERSION,
            "generation": dict(intent_slots.GENERATION),
        }

    def predict(self, text: str) -> dict:
        try:
            tokens = intent_slots.prompt_tokens(self.tokenizer, text, self.labels)
        except ValueError as exc:
            raise PredictionError(422, "input_exceeds_context_or_cannot_be_encoded") from exc
        generated = intent_slots._generate(self.model, self.tokenizer, tokens, self.sampler)
        if generated["finish_reason"] == "generation_error":
            raise PredictionError(500, "inference_failed")
        intent_slots._check_peak(self.mx)
        inspected = intent_slots.inspect_response(
            generated["output"], text, self.labels, generated["finish_reason"]
        )
        if not inspected["valid"]:
            raise PredictionError(422, "invalid_prediction", inspected["errors"])
        return inspected["parsed"]


class NLUHTTPServer(HTTPServer):
    def __init__(self, address: tuple[str, int], model: NLUModel):
        self.model = model
        super().__init__(address, NLURequestHandler)

    def handle_error(self, request, client_address):
        # Retain an operational signal without logging request bodies or traces.
        print('{"error":"request_connection_failed"}', file=sys.stderr, flush=True)


class NLURequestHandler(BaseHTTPRequestHandler):
    server: NLUHTTPServer

    def setup(self):
        super().setup()
        self.connection.settimeout(REQUEST_TIMEOUT_SECONDS)

    def log_message(self, format, *args):
        # HTTP access lines can contain user text in the request target.
        return

    def _json(self, status: int, value: Any):
        content = intent_slots.canonical_json(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/health":
            self._json(404, {"error": "not_found"})
            return
        self._json(200, self.server.model.identity)

    def _text(self) -> str:
        if self.headers.get("Transfer-Encoding"):
            raise PredictionError(400, "unsupported_transfer_encoding")
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            raise PredictionError(411, "content_length_required")
        if (
            len(lengths) != 1
            or len(lengths[0]) > 20
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
        ):
            raise PredictionError(400, "invalid_content_length")
        length = int(lengths[0])
        if length > MAX_BODY_BYTES:
            raise PredictionError(413, "request_body_too_large")
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise PredictionError(415, "application_json_required")
        try:
            body = self.rfile.read(length)
        except TimeoutError as exc:
            raise PredictionError(408, "request_body_timeout") from exc
        if len(body) != length:
            raise PredictionError(400, "incomplete_request_body")
        try:
            value = json.loads(body.decode("utf-8"), object_pairs_hook=intent_slots._unique_object)
        except (UnicodeDecodeError, ValueError) as exc:
            raise PredictionError(400, "invalid_json") from exc
        if (
            not isinstance(value, dict)
            or set(value) != {"text"}
            or not isinstance(value["text"], str)
            or not value["text"].strip()
        ):
            raise PredictionError(400, "expected_nonempty_text_string")
        try:
            value["text"].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise PredictionError(400, "invalid_text_unicode") from exc
        return value["text"]

    def do_POST(self):
        if self.path != "/predict":
            self._json(404, {"error": "not_found"})
            return
        try:
            prediction = self.server.model.predict(self._text())
        except PredictionError as exc:
            self._json(exc.status, exc.body)
        except Exception:
            self._json(500, {"error": "inference_failed"})
        else:
            self._json(200, prediction)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--labels", type=Path, default=intent_slots.DEFAULT_LABELS)
    args = parser.parse_args()
    try:
        model = NLUModel(args.adapter, args.labels)
        with NLUHTTPServer((args.host, args.port), model) as server:
            print(
                intent_slots.canonical_json(
                    {
                        "status": "ready",
                        "host": args.host,
                        "port": server.server_port,
                        "adapter_sha256": ADAPTER_SHA256,
                    }
                ),
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError, KeyError) as exc:
        print(f"NLU server startup failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
