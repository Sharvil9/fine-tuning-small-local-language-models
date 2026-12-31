"""Structured English MASSIVE intent classification and slot extraction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import quantiles
from typing import Any

PROMPT_VERSION = "massive-en-us-json-v1"
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/gemma-3-text-4b-it-4bit"
MODEL_MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
MODEL_REPO = "mlx-community/gemma-3-text-4b-it-4bit"
MODEL_REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"
MODEL_WEIGHTS_SHA256 = "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6"
MODEL_MANIFEST_SHA256 = "63fc36ed4e4b476fb2030ec4b618855a6983146f834e9aba03f07c5cb84e80ba"
DEFAULT_LABELS = ROOT / "data/processed/massive-nlu-v1/labels.json"
MEMORY_LIMIT = 16 * 1024**3
CONTEXT_LIMIT = 1024
GENERATION = {
    "seed": 42,
    "temperature": 0.0,
    "max_tokens": 192,
    "retries": 0,
    "add_generation_prompt": True,
    "truncation": False,
    "prefill_step_size": 2048,
    "max_kv_size": None,
    "kv_bits": None,
    "kv_group_size": 64,
    "quantized_kv_start": 5000,
}
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42
_JSON_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\Z", re.I | re.S)


def canonical_json(value: Any) -> str:
    """Use the same compact JSON representation for targets and CLI results."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"unsupported JSON constant {value}")


def _schema_error(value: Any) -> str | None:
    if not isinstance(value, dict) or set(value) != {"intent", "slots"}:
        return "expected an object with exactly intent and slots"
    if not isinstance(value["intent"], str) or not value["intent"].strip():
        return "intent must be a nonempty string"
    if not isinstance(value["slots"], list):
        return "slots must be an array"
    for slot in value["slots"]:
        if not isinstance(slot, dict) or set(slot) != {"name", "value"}:
            return "every slot must have exactly name and value"
        if not all(isinstance(slot[key], str) and slot[key].strip() for key in ("name", "value")):
            return "slot names and values must be nonempty strings"
    return None


def _grounding_errors(utterance: str, slots: list[dict]) -> int:
    """Count excess mentions, including repeated copies of a value."""
    copies = Counter(slot["value"] for slot in slots)
    return sum(max(0, n - utterance.count(value)) for value, n in copies.items())


def inspect_response(
    output: str,
    utterance: str,
    labels: dict[str, list[str]],
    finish_reason: str = "stop",
) -> dict:
    """Inspect one complete output without extracting fences or repairing content."""
    result: dict[str, Any] = {
        "json_valid": False,
        "schema_valid": False,
        "valid": False,
        "invalid_intent_labels": 0,
        "invalid_slot_labels": 0,
        "hallucinated_slots": 0,
        "parsed": None,
        "errors": [],
    }
    if finish_reason != "stop":
        result["errors"].append(f"unfinished generation ({finish_reason})")
        return result
    try:
        value = json.loads(
            output, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError) as exc:
        result["errors"].append(f"invalid JSON: {exc}")
        return result
    result["json_valid"] = True
    error = _schema_error(value)
    if error:
        result["errors"].append(error)
        return result
    try:
        canonical_json(value).encode("utf-8")
    except UnicodeEncodeError:
        result["errors"].append("response contains an invalid Unicode scalar")
        return result
    result["schema_valid"] = True
    result["parsed"] = value
    result["invalid_intent_labels"] = int(value["intent"] not in labels["intents"])
    result["invalid_slot_labels"] = sum(
        slot["name"] not in labels["slots"] for slot in value["slots"]
    )
    result["hallucinated_slots"] = _grounding_errors(utterance, value["slots"])
    for key, error in (
        ("invalid_intent_labels", "unsupported intent label"),
        ("invalid_slot_labels", "unsupported slot label"),
        ("hallucinated_slots", "slot value missing from the utterance or repeated too many times"),
    ):
        if result[key]:
            result["errors"].append(error)
    result["valid"] = not result["errors"]
    return result


def make_messages(
    utterance: str,
    labels: dict[str, list[str]],
    target: dict | None = None,
) -> list[dict[str, str]]:
    """Construct one fixed Gemma chat for inference or masked completion training."""
    if not isinstance(utterance, str) or not utterance.strip():
        raise ValueError("utterance must be nonempty text")
    intents = ", ".join(sorted(labels["intents"]))
    slots = ", ".join(sorted(labels["slots"]))
    prompt = (
        "Classify the English command with one intent and extract its slots. "
        'Return exactly one JSON object of the form {"intent":"label","slots":'
        '[{"name":"label","value":"text"}]}. Use the exact label spelling below. '
        "Copy each slot value verbatim from the command. Include each separate occurrence "
        "and use an empty array if there are no slots. Output JSON only.\n"
        f"Intent labels: {intents}\n"
        f"Slot labels: {slots}\n"
        f"Command: {canonical_json(utterance)}"
    )
    messages = [{"role": "user", "content": prompt}]
    if target is not None:
        serialized = canonical_json(target)
        status = inspect_response(serialized, utterance, labels)
        if not status["valid"]:
            raise ValueError("invalid gold target: " + "; ".join(status["errors"]))
        messages.append({"role": "assistant", "content": serialized})
    return messages


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _append(handle, value: Any) -> None:
    handle.write(canonical_json(value) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_labels(path: Path) -> dict[str, list[str]]:
    labels = _json(path)
    if not isinstance(labels, dict) or not {"intents", "slots"} <= set(labels):
        raise ValueError("expected intents and slots vocabulary lists")
    for kind in ("intents", "slots"):
        values = labels[kind]
        if (
            not isinstance(values, list)
            or not values
            or not all(
                isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_]+", value) for value in values
            )
        ):
            raise ValueError(f"invalid {kind} vocabulary")
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate {kind} labels")
    return {"intents": sorted(labels["intents"]), "slots": sorted(labels["slots"])}


def load_cohort(path: Path, labels: dict[str, list[str]]) -> list[dict]:
    rows = _jsonl(path)
    ids = [row["source_id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("benchmark requires nonempty unique case IDs")
    for row in rows:
        if row.get("partition", "dev") != "dev":
            raise ValueError("M12 benchmark requires the development partition")
        target = {"intent": row["intent"], "slots": row["slots"]}
        if make_messages(row["utterance"], labels, target) != row["messages"]:
            raise ValueError(f"prepared prompt or completion differs for {row['source_id']}")
    return rows


def verify_local_model() -> dict:
    """Verify all inference-visible files before loading the pinned local checkpoint."""
    if _sha256(MODEL_MANIFEST) != MODEL_MANIFEST_SHA256:
        raise ValueError("local Gemma provenance manifest changed")
    manifest = _json(MODEL_MANIFEST)
    if (
        manifest["repo"] != MODEL_REPO
        or manifest["revision"] != MODEL_REVISION
        or manifest["hub_verification"] != "passed"
        or manifest["expected_weights_sha256"] != MODEL_WEIGHTS_SHA256
        or Path(manifest["model_dir"]).resolve() != MODEL_DIR.resolve()
    ):
        raise ValueError("Gemma model identity does not match the pinned checkpoint")
    files = manifest["files"]
    actual = {
        str(path.relative_to(MODEL_DIR))
        for path in MODEL_DIR.rglob("*")
        if path.is_file() and path.relative_to(MODEL_DIR).parts[0] != ".cache"
    }
    if actual != set(files):
        raise ValueError("local Gemma artifact inventory changed")
    for name, metadata in files.items():
        path = MODEL_DIR / name
        if (
            not path.resolve().is_relative_to(MODEL_DIR.resolve())
            or path.stat().st_size != metadata["size"]
            or _sha256(path) != metadata["sha256"]
        ):
            raise ValueError(f"Gemma artifact hash mismatch: {name}")
    return {
        "repo": MODEL_REPO,
        "revision": MODEL_REVISION,
        "weights_sha256": MODEL_WEIGHTS_SHA256,
        "model_manifest_sha256": MODEL_MANIFEST_SHA256,
    }


def _adapter_info(adapter: Path | None) -> dict | None:
    if adapter is None:
        return None
    path = adapter.resolve(strict=True)
    if not path.is_relative_to(ROOT / "runs"):
        raise ValueError("adapter directory must be under this project's runs directory")
    return {
        "path": str(path),
        "weights_sha256": _sha256(path / "adapters.safetensors"),
        "config_sha256": _sha256(path / "adapter_config.json"),
    }


def _load_model(adapter: dict | None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    mx.set_memory_limit(MEMORY_LIMIT)
    mx.reset_peak_memory()
    mx.random.seed(GENERATION["seed"])
    model, tokenizer = load(
        str(MODEL_DIR),
        adapter_path=adapter["path"] if adapter else None,
        tokenizer_config={"local_files_only": True, "trust_remote_code": False},
        lazy=False,
        trust_remote_code=False,
    )
    model.eval()
    verified_tensors = 0
    if adapter:
        path = Path(adapter["path"])
        if _adapter_info(path) != adapter:
            raise ValueError("adapter changed while loading")
        saved = mx.load(str(path / "adapters.safetensors"))
        loaded = {
            name: tensor
            for name, tensor in tree_flatten(model.parameters())
            if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
        }
        if not saved or set(saved) != set(loaded):
            raise ValueError("loaded adapter tensor names differ from the saved adapter")
        for name, tensor in saved.items():
            actual = loaded[name]
            if (
                actual.shape != tensor.shape
                or actual.dtype != tensor.dtype
                or not bool(mx.all((actual == tensor) & mx.isfinite(tensor)).item())
            ):
                raise ValueError(f"loaded adapter tensor differs: {name}")
        verified_tensors = len(saved)
    sampler = make_sampler(temp=GENERATION["temperature"])
    return mx, model, tokenizer, sampler, verified_tensors


def prompt_tokens(tokenizer, utterance: str, labels: dict[str, list[str]]) -> list[int]:
    tokens = tokenizer.apply_chat_template(
        make_messages(utterance, labels),
        tokenize=True,
        add_generation_prompt=GENERATION["add_generation_prompt"],
        truncation=GENERATION["truncation"],
        return_dict=False,
    )
    if (
        not isinstance(tokens, list)
        or not tokens
        or not all(type(token) is int for token in tokens)
    ):
        raise ValueError("expected a nonempty vector of prompt token IDs")
    if len(tokens) + GENERATION["max_tokens"] > CONTEXT_LIMIT:
        raise ValueError("command exceeds the local context budget; no truncation applied")
    return tokens


def _generate(model, tokenizer, tokens: list[int], sampler) -> dict:
    from mlx_lm import stream_generate

    output = ""
    final = None
    started = time.monotonic()
    try:
        for final in stream_generate(
            model,
            tokenizer,
            tokens,
            sampler=sampler,
            **{
                key: GENERATION[key]
                for key in (
                    "max_tokens",
                    "prefill_step_size",
                    "max_kv_size",
                    "kv_bits",
                    "kv_group_size",
                    "quantized_kv_start",
                )
            },
        ):
            output += final.text
        if final is None or final.finish_reason not in {"stop", "length"}:
            raise ValueError("model stream has no recognized terminal finish reason")
    except Exception as exc:
        return {
            "output": output,
            "finish_reason": "generation_error",
            "generation_error": f"{type(exc).__name__}: {exc}"[:1000],
            "elapsed_seconds": time.monotonic() - started,
        }
    return {
        "output": output,
        "finish_reason": final.finish_reason,
        "generation_tokens": final.generation_tokens,
        "elapsed_seconds": time.monotonic() - started,
    }


def _base_config(labels_path: Path) -> dict:
    return {
        "prompt_version": PROMPT_VERSION,
        "generation": GENERATION,
        "context_limit": CONTEXT_LIMIT,
        "memory_limit_bytes": MEMORY_LIMIT,
        "labels_sha256": _sha256(labels_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "model": verify_local_model(),
        "versions": {
            name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "transformers")
        },
    }


def _check_peak(mx) -> int:
    peak = mx.get_peak_memory()
    if peak > MEMORY_LIMIT:
        raise ValueError("MLX peak exceeded the 16 GiB soft limit")
    return peak


def _predict(args: argparse.Namespace, labels: dict[str, list[str]]) -> int:
    if args.raw_record is not None and args.raw_record.exists():
        raise ValueError(f"raw record already exists: {args.raw_record}")
    config = _base_config(args.labels)
    adapter = _adapter_info(args.adapter)
    mx, model, tokenizer, sampler, count = _load_model(adapter)
    tokens = prompt_tokens(tokenizer, args.text, labels)
    generated = _generate(model, tokenizer, tokens, sampler)
    inspected = inspect_response(generated["output"], args.text, labels, generated["finish_reason"])
    peak = _check_peak(mx)
    if args.raw_record is not None:
        _write(
            args.raw_record,
            {
                "utc": _now(),
                "pid": os.getpid(),
                "shared": config,
                "adapter": adapter,
                "adapter_tensors_verified": count,
                "utterance": args.text,
                "prompt_token_ids": tokens,
                "peak_mlx_bytes": peak,
                **generated,
                "validation": inspected,
            },
        )
    if not inspected["valid"]:
        print(canonical_json({"errors": inspected["errors"], **generated}), file=sys.stderr)
        return 2
    print(canonical_json(inspected["parsed"]))
    return 0


def _benchmark(args: argparse.Namespace, labels: dict[str, list[str]]) -> int:
    rows = load_cohort(args.cohort, labels)
    config = _base_config(args.labels)
    config["cohort_sha256"] = _sha256(args.cohort)
    adapter = _adapter_info(args.adapter)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "config.json"
    prediction_path = run_dir / "predictions.jsonl"
    event_path = run_dir / "events.jsonl"
    _write(
        config_path,
        {
            "utc": _now(),
            "pid": os.getpid(),
            "argv": [sys.executable, *sys.argv],
            "expected_case_count": len(rows),
            "shared": config,
            "adapter": adapter,
        },
    )
    started = time.monotonic()
    counts: Counter[str] = Counter()
    adapter_tensors_verified = 0
    peak = None
    failure = None
    with (
        event_path.open("x", encoding="utf-8") as events,
        prediction_path.open("x", encoding="utf-8") as output,
    ):
        _append(events, {"stage": "started", "utc": _now(), "pid": os.getpid()})
        try:
            mx, model, tokenizer, sampler, adapter_tensors_verified = _load_model(adapter)
            _append(
                events,
                {
                    "stage": "model_loaded",
                    "utc": _now(),
                    "adapter_tensors_verified": adapter_tensors_verified,
                    "peak_mlx_bytes": _check_peak(mx),
                },
            )
            all_tokens = [prompt_tokens(tokenizer, row["utterance"], labels) for row in rows]
            for index, (row, tokens) in enumerate(zip(rows, all_tokens, strict=True), 1):
                generated = _generate(model, tokenizer, tokens, sampler)
                _append(
                    output,
                    {"source_id": row["source_id"], "prompt_token_ids": tokens, **generated},
                )
                counts[generated["finish_reason"]] += 1
                peak = _check_peak(mx)
                if generated["finish_reason"] == "generation_error":
                    raise ValueError(generated["generation_error"])
                if index % 20 == 0 or index == len(rows):
                    _append(
                        events,
                        {
                            "stage": "generation_progress",
                            "utc": _now(),
                            "completed": index,
                            "peak_mlx_bytes": peak,
                        },
                    )
                    print(f"{index}/{len(rows)} predictions", flush=True)
            if _sha256(args.cohort) != config["cohort_sha256"]:
                raise ValueError("cohort changed during benchmark")
            if (
                _sha256(args.labels) != config["labels_sha256"]
                or _adapter_info(args.adapter) != adapter
            ):
                raise ValueError("labels or adapter changed during benchmark")
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"[:1000]
        _append(events, {"stage": "finished", "utc": _now(), "error": failure})
    summary = {
        "status": "completed" if failure is None else "failed",
        "utc": _now(),
        "case_count": sum(counts.values()),
        "expected_case_count": len(rows),
        "finish_reason_counts": dict(counts),
        "config_sha256": _sha256(config_path),
        "predictions_sha256": _sha256(prediction_path),
        "events_sha256": _sha256(event_path),
        "adapter_tensors_verified": adapter_tensors_verified,
        "peak_mlx_bytes": peak,
        "elapsed_seconds": time.monotonic() - started,
        "error": failure,
    }
    _write(run_dir / "summary.json", summary)
    print(canonical_json(summary), flush=True)
    return 0 if failure is None else 1


def _slot_multiset(value: dict) -> Counter:
    return Counter((slot["name"], slot["value"]) for slot in value["slots"])


def score_predictions(
    rows: list[dict],
    predictions: list[dict],
    labels: dict[str, list[str]],
    *,
    diagnostic_fence: bool = False,
) -> tuple[dict, list[dict]]:
    """Score intent and slot quality over the complete frozen denominator."""
    if not rows or len(rows) != len(predictions):
        raise ValueError("expected a prediction for every case")
    assessments = []
    for row, prediction in zip(rows, predictions, strict=True):
        if row["source_id"] != prediction["source_id"]:
            raise ValueError("prediction order or IDs differ from the frozen cohort")
        output = prediction["output"]
        finish = prediction["finish_reason"]
        inspected = inspect_response(output, row["utterance"], labels, finish)
        fence_treated = False
        if diagnostic_fence and finish == "stop" and not inspected["json_valid"]:
            match = _JSON_FENCE.fullmatch(output.strip())
            if match and not re.search(r"(?m)^[ \t]*```", match[1]):
                fence_treated = True
                inspected = inspect_response(match[1], row["utterance"], labels, finish)
        parsed = inspected["parsed"]
        intent = (
            parsed["intent"]
            if parsed is not None and not inspected["invalid_intent_labels"]
            else None
        )
        gold_slots = _slot_multiset(row)
        predicted_slots = _slot_multiset(parsed) if parsed is not None else Counter()
        correct_slots = sum((gold_slots & predicted_slots).values())
        missing_slots = sum((gold_slots - predicted_slots).values())
        extra_slots = sum((predicted_slots - gold_slots).values())
        intent_correct = intent == row["intent"]
        assessments.append(
            {
                "source_id": row["source_id"],
                "finish_reason": finish,
                **inspected,
                "intent_prediction": intent,
                "intent_correct": intent_correct,
                "correct_slots": correct_slots,
                "missing_slots": missing_slots,
                "extra_slots": extra_slots,
                "joint_exact": bool(
                    inspected["valid"] and intent_correct and not missing_slots and not extra_slots
                ),
                "fence_treated": fence_treated,
            }
        )
    truth = Counter(row["intent"] for row in rows)
    predicted = Counter(case["intent_prediction"] for case in assessments)
    correct_intents = Counter(
        case["intent_prediction"] for case in assessments if case["intent_correct"]
    )
    macro_f1 = sum(
        2 * correct_intents[label] / (truth[label] + predicted[label]) for label in truth
    ) / len(truth)
    counts = {
        key: sum(case[key] for case in assessments)
        for key in (
            "intent_correct",
            "joint_exact",
            "correct_slots",
            "missing_slots",
            "extra_slots",
            "hallucinated_slots",
            "invalid_intent_labels",
            "invalid_slot_labels",
            "json_valid",
            "schema_valid",
            "valid",
            "fence_treated",
        )
    }
    n = len(rows)
    tp, fp, fn = (counts[key] for key in ("correct_slots", "extra_slots", "missing_slots"))
    return {
        "case_count": n,
        "intent_accuracy": counts["intent_correct"] / n,
        "intent_correct_count": counts["intent_correct"],
        "intent_macro_f1": macro_f1,
        "macro_f1_reference_present_intents": len(truth),
        "joint_exact": counts["joint_exact"] / n,
        "joint_exact_count": counts["joint_exact"],
        "slot_precision": tp / (tp + fp) if tp + fp else 0.0,
        "slot_recall": tp / (tp + fn) if tp + fn else 0.0,
        "slot_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "json_valid_rate": counts["json_valid"] / n,
        "schema_valid_rate": counts["schema_valid"] / n,
        "valid_rate": counts["valid"] / n,
        "correct_slots": tp,
        "missing_slots": fn,
        "extra_slots": fp,
        "hallucinated_slots": counts["hallucinated_slots"],
        "invalid_intent_labels": counts["invalid_intent_labels"],
        "invalid_slot_labels": counts["invalid_slot_labels"],
        "rows_treated": counts["fence_treated"],
        "finish_reason_counts": dict(Counter(case["finish_reason"] for case in assessments)),
    }, assessments


def _paired_joint(rows: list[dict], base: list[dict], adapted: list[dict]) -> dict:
    transitions = Counter(
        (left["joint_exact"], right["joint_exact"])
        for left, right in zip(base, adapted, strict=True)
    )
    groups: defaultdict[str, list[int]] = defaultdict(list)
    for row, left, right in zip(rows, base, adapted, strict=True):
        groups[row["intent"]].append(int(right["joint_exact"]) - int(left["joint_exact"]))
    ordered = [groups[label] for label in sorted(groups)]
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(rows)
    draws = [
        100 * sum(sum(rng.choices(group, k=len(group))) for group in ordered) / n
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    interval = quantiles(draws, n=40, method="inclusive")
    return {
        "case_count": n,
        "base_correct": transitions[True, True] + transitions[True, False],
        "adapted_correct": transitions[True, True] + transitions[False, True],
        "delta_pp": 100 * (transitions[False, True] - transitions[True, False]) / n,
        "ci95_pp": [interval[0], interval[-1]],
        "improved": transitions[False, True],
        "regressed": transitions[True, False],
        "both_correct": transitions[True, True],
        "both_incorrect": transitions[False, False],
        "bootstrap": {
            "method": "paired case resampling within gold-intent strata; inclusive percentile",
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "intent_strata": len(ordered),
        },
    }


def _read_benchmark(path: Path, rows: list[dict], shared: dict, *, adapted: bool) -> tuple:
    config = _json(path / "config.json")
    summary = _json(path / "summary.json")
    if config["shared"] != shared:
        raise ValueError(f"benchmark shared configuration changed: {path}")
    if (
        summary["status"] != "completed"
        or summary["case_count"] != len(rows)
        or config["expected_case_count"] != len(rows)
        or bool(config["adapter"]) != adapted
        or bool(summary["adapter_tensors_verified"]) != adapted
    ):
        raise ValueError(f"benchmark is incomplete or model condition differs: {path}")
    for name, key in (
        ("config.json", "config_sha256"),
        ("predictions.jsonl", "predictions_sha256"),
        ("events.jsonl", "events_sha256"),
    ):
        if _sha256(path / name) != summary[key]:
            raise ValueError(f"benchmark hash mismatch: {path / name}")
    if adapted and _adapter_info(Path(config["adapter"]["path"])) != config["adapter"]:
        raise ValueError("selected adapter changed after benchmark")
    predictions = _jsonl(path / "predictions.jsonl")
    if len(predictions) != len(rows):
        raise ValueError(f"prediction count differs from frozen cohort: {path}")
    for row, prediction in zip(rows, predictions, strict=True):
        tokens = prediction["prompt_token_ids"]
        if (
            row["source_id"] != prediction["source_id"]
            or not isinstance(prediction["output"], str)
            or prediction["finish_reason"] not in {"stop", "length"}
            or not isinstance(tokens, list)
            or not tokens
            or not all(type(token) is int for token in tokens)
        ):
            raise ValueError(f"invalid or misaligned prediction record: {path}")
    if (
        dict(Counter(row["finish_reason"] for row in predictions))
        != summary["finish_reason_counts"]
    ):
        raise ValueError(f"finish reason counts differ: {path}")
    return predictions, {
        "run_dir": str(path.resolve()),
        "summary_sha256": _sha256(path / "summary.json"),
        "config": config,
        "summary": summary,
    }


def _score(args: argparse.Namespace, labels: dict[str, list[str]]) -> int:
    rows = load_cohort(args.cohort, labels)
    shared = _base_config(args.labels)
    shared["cohort_sha256"] = _sha256(args.cohort)
    base_pred, base_run = _read_benchmark(args.base_run, rows, shared, adapted=False)
    base, base_cases = score_predictions(rows, base_pred, labels)
    base_fence, base_fence_cases = score_predictions(rows, base_pred, labels, diagnostic_fence=True)
    result = {
        "utc": _now(),
        "primary": "strict complete raw JSON, recognized labels, verbatim slot occurrences",
        "slot_comparison": "exact (name,value) multiset, preserving multiplicity",
        "slot_scoring": (
            "structural predictions contribute all slots, including invalid labels and "
            "ungrounded extras; unparseable/unfinished output predicts no slots"
        ),
        "intent_scoring": (
            "recognized intents in structurally valid completed responses; "
            "macro F1 over intents present in cohort references"
        ),
        "shared": shared,
        "base": base,
        "base_run": base_run,
        "fence_diagnostic": {
            "rule": "strip only one complete JSON or untagged Markdown fence from otherwise "
            "invalid JSON; diagnostic only",
            "base": base_fence,
        },
        "cases": [
            {
                "source_id": row["source_id"],
                "utterance": row["utterance"],
                "gold": {"intent": row["intent"], "slots": row["slots"]},
                "base": case,
                "base_fence_joint_exact": diagnostic["joint_exact"],
            }
            for row, case, diagnostic in zip(rows, base_cases, base_fence_cases, strict=True)
        ],
    }
    if args.adapted_run is not None:
        adapted_pred, adapted_run = _read_benchmark(args.adapted_run, rows, shared, adapted=True)
        if any(
            left["prompt_token_ids"] != right["prompt_token_ids"]
            for left, right in zip(base_pred, adapted_pred, strict=True)
        ):
            raise ValueError("paired prompt token vectors differ")
        adapted, adapted_cases = score_predictions(rows, adapted_pred, labels)
        adapted_fence, adapted_fence_cases = score_predictions(
            rows, adapted_pred, labels, diagnostic_fence=True
        )
        result["adapted"] = adapted
        result["adapted_run"] = adapted_run
        result["paired_joint_exact"] = _paired_joint(rows, base_cases, adapted_cases)
        result["fence_diagnostic"].update(
            adapted=adapted_fence,
            paired_joint_exact=_paired_joint(rows, base_fence_cases, adapted_fence_cases),
        )
        both = [
            (left, right)
            for left, right in zip(base_cases, adapted_cases, strict=True)
            if left["valid"] and right["valid"]
        ]
        result["both_primary_valid"] = {
            "case_count": len(both),
            "base_correct": sum(left["joint_exact"] for left, _ in both),
            "adapted_correct": sum(right["joint_exact"] for _, right in both),
        }
        for item, case, diagnostic in zip(
            result["cases"], adapted_cases, adapted_fence_cases, strict=True
        ):
            item["adapted"] = case
            item["adapted_fence_joint_exact"] = diagnostic["joint_exact"]
    _write(args.output, result)
    print(
        canonical_json(
            {key: result[key] for key in ("base", "adapted", "paired_joint_exact") if key in result}
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Generate and validate one command")
    predict.add_argument("--text", required=True)
    predict.add_argument("--raw-record", type=Path)
    bench = commands.add_parser("benchmark", help="Generate over a frozen development cohort")
    bench.add_argument("--cohort", type=Path, required=True)
    bench.add_argument("--run-dir", type=Path, required=True)
    score = commands.add_parser("score", help="Score saved benchmark predictions without inference")
    score.add_argument("--cohort", type=Path, required=True)
    score.add_argument("--base-run", type=Path, required=True)
    score.add_argument("--adapted-run", type=Path)
    score.add_argument("--output", type=Path, required=True)
    for command in (predict, bench, score):
        command.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    for command in (predict, bench):
        command.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    try:
        labels = load_labels(args.labels)
        return {"predict": _predict, "benchmark": _benchmark, "score": _score}[args.command](
            args, labels
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"NLU {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
