"""Pinned, inference-only FunctionGemma boundary for the local M25 application."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import functiongemma_m24 as native  # noqa: E402

MODEL_ID = "google/functiongemma-270m-it"
REVISION = "39eccb091651513a5dfb56892d3714c1b5b8276c"
BASE_SHA = "af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b"
CONTRACT_SHA = "a3d214dcb8adc390c5c9804bb0fc8e395b9e3ffee6a241758a6fe5c020d5b6ac"
SOURCE_PINS = {
    "functiongemma_m24.py": "8ff04fa61f7c5521cb22806c257877dcb988753c3ed615246bd2decfea89f5c4",
    "functiongemma_m23.py": "a5c2e6269681a9ef017e48ef311b4ec333ebeaf308800fc27d42411a5d53cd4c",
    "functiongemma_m22.py": "eed3b737eed80a2e05493fa1dd829a23b57994b9b880a4295bed59a97e3c4f5d",
    "smoke_functiongemma_m22.py": "5c94076af02b3842691de312595cf005fd04070ff953e63a017511ee7c8ce17e",
}
VARIANTS = {
    "base": {"name": "Pretrained", "role": "Unadapted reference", "adapter": None, "sha256": None},
    "m23": {"name": "M23", "role": "Reference adapter", "adapter": "runs/functiongemma-m23/pilot/checkpoints/step-03000",
            "sha256": "ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86"},
    "m24": {"name": "M24", "role": "Diagnostic · unpromoted", "adapter": "runs/functiongemma-m24/pilot/checkpoints/step-02200",
            "sha256": "0d1a3631ce88db7465991061a304beed0139060ea4ce3c2c70c6d647937667a9"},
}
OPERATIONS = [x["function"]["name"] for x in native.TOOLS]
JUDGMENTS = {
    "fully_correct": "Fully correct",
    "equivalent": "Semantically equivalent despite different span boundaries",
    "arguments_wrong": "Correct operation but incorrect arguments",
    "missing_information": "Missing essential information",
    "unnecessary_clarification": "Unnecessary clarification",
    "incorrect_unsupported": "Incorrect unsupported outcome",
    "incorrect_function": "Incorrect function",
    "invalid_output": "Invalid output",
    "uncertain": "Uncertain or disputed reference",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a+") as stream:
        os.chmod(path, 0o600)
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BlockingIOError("Another local inference is active. Wait for it to finish.") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def inspect_prediction(result, text):
    parsed, error = native.native(result.get("raw", ""), result.get("finish", "error"))
    errors = ([error] if error else []) + native.validate(parsed, text)
    return parsed, list(dict.fromkeys(errors))


def check_interpretation(value, text, additions=False):
    if not isinstance(value, dict) or set(value) != {"operation", "arguments"}:
        raise ValueError("An interpretation needs operation and arguments.")
    if value["operation"] not in OPERATIONS or not isinstance(value["arguments"], dict):
        raise ValueError("Choose one of the five supported functions.")
    if any(not isinstance(k, str) or not isinstance(v, str) or len(v) > 4096 for k,v in value["arguments"].items()):
        raise ValueError("Argument values must be text.")
    errors = native.validate(value, text)
    blocking = [e for e in errors if not (additions and e == "ungrounded_value")]
    if blocking:
        raise ValueError("Interpretation: " + ", ".join(sorted(set(blocking))))
    return errors


def strict_match(text, reference, result):
    return bool(native.exact({"text": text, **reference}, result))


def worker(variant):
    """Read private input on stdin; emit progress and actual output on a private pipe."""
    def emit(value):
        print(json.dumps(value, allow_nan=False), flush=True)
    try:
        body = json.load(sys.stdin)
        text = body["text"]
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 4096:
            raise ValueError("Enter a command of at most 4096 UTF-8 bytes.")
        started = time.monotonic()
        with exclusive(ROOT / "runs/functiongemma-lab/model-worker.lock"):
            emit({"event": "phase", "phase": "verifying"})
            for name, pin in SOURCE_PINS.items():
                if sha(ROOT / "scripts" / name) != pin:
                    raise ValueError("Pinned inference source changed. Restore its recorded source revision.")
            contract={"tools":native.TOOLS,"developer":native.prior.DEVELOPER,"generation":native.GEN}
            if hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=CONTRACT_SHA:
                raise ValueError("The registered five-tool prompt or decoding contract changed.")
            if native.MODEL.name != REVISION or sha(native.MODEL / "model.safetensors") != BASE_SHA:
                raise ValueError("Pinned FunctionGemma base is missing or mismatched. Restore the local pinned assets.")
            spec = VARIANTS[variant]
            adapter = ROOT / spec["adapter"] if spec["adapter"] else None
            adapter_hash = sha(adapter / "adapters.safetensors") if adapter else None
            if adapter_hash != spec["sha256"]:
                raise ValueError(f"{spec['name']} adapter identity mismatch. Restore the pinned checkpoint.")
            verified = time.monotonic()
            emit({"event": "phase", "phase": "loading"})
            model, tokenizer = native.prior.load_model(adapter)
            loaded = time.monotonic()
            emit({"event": "phase", "phase": "generating"})
            prediction = native.prior.predict(model, tokenizer, {"source_id": "live-local-request", "text": text}, variant, adapter)
            parsed, errors = inspect_prediction(prediction, text)
            prediction.pop("source_id", None)
            prediction.pop("prompt_ids", None)
            result = {**prediction, "parsed": parsed, "validation_errors": errors,
                "structurally_valid": not errors, "model_id": variant, "model_name": spec["name"],
                "model_role": spec["role"], "base_model": MODEL_ID, "base_sha256": BASE_SHA,
                "adapter_tensors_verified": 84 if adapter else 0, "output_source": "live_inference",
                "contract_sha256":CONTRACT_SHA,
                "worker_pid": os.getpid(), "generated_at": time.time(),
                "timing": {"verification_seconds": verified-started, "loading_seconds": loaded-verified,
                    "generation_seconds": prediction["seconds"], "worker_seconds": time.monotonic()-started}}
            emit({"event": "result", "result": result})
        return 0
    except Exception as exc:
        message = str(exc) if isinstance(exc, (ValueError, FileNotFoundError, BlockingIOError)) else type(exc).__name__
        emit({"event": "error", "error": message[:500]})
        return 1
