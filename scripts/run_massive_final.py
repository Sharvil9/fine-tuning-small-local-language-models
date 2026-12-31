#!/usr/bin/env python3
"""Freeze and execute the one-time English MASSIVE release evaluation."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from prepare_massive_nlu import PARQUET_REVISION, SOURCE_DIR, intent_vocabulary, read_shard
from run_massive_qlora import digest, persist, require
from score_massive_m13 import audited_scores

from project01.intent_slots import (
    DEFAULT_LABELS,
    MODEL_DIR,
    _adapter_info,
    _base_config,
    _check_peak,
    _generate,
    _load_model,
    _paired_joint,
    canonical_json,
    load_labels,
    make_messages,
    prompt_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/massive-nlu-final-20261119"
MANIFEST = RUN / "manifest.json"
ADAPTER = ROOT / "runs/massive-nlu-m13-20261117/training/checkpoints/step-01440"
ADAPTER_SHA = "dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90"
TEST_COUNT = 2974
GATE = ROOT / "evidence/m14-release-gate-20261119.md"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_rows(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for row in records:
            append(stream, row)


def register(test_sha):
    require(not MANIFEST.exists(), "final evaluation is already frozen")
    require(GATE.exists(), "the release gate report is required")
    require(read(RUN / "gate-approval.json")["passed"] is True, "release gate has not passed")
    test = SOURCE_DIR / "en-US/test/0000.parquet"
    require(digest(test) == test_sha, "test shard differs from the registered Hub digest")
    labels = load_labels(DEFAULT_LABELS)
    vocabulary = intent_vocabulary(SOURCE_DIR / "metadata/massive.py")
    cohort, schema = read_shard(test, "test", TEST_COUNT, vocabulary)
    ids = [row["source_id"] for row in cohort]
    require(len(set(ids)) == TEST_COUNT, "test IDs are not unique")
    for row in cohort:
        require(row["intent"] in labels["intents"], "test intent outside the fixed vocabulary")
        require(
            all(slot["name"] in labels["slots"] for slot in row["slots"]),
            "test slot outside the fixed vocabulary",
        )
        row["messages"] = make_messages(
            row["utterance"], labels, {"intent": row["intent"], "slots": row["slots"]}
        )
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        MODEL_DIR, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True}
    )
    vectors = [
        {
            "source_id": row["source_id"],
            "prompt_token_ids": prompt_tokens(tokenizer, row["utterance"], labels),
        }
        for row in cohort
    ]
    # All official rows are retained, including duplicate utterances.
    frozen = RUN / "frozen"
    frozen.mkdir()
    write_rows(frozen / "cases.jsonl", cohort)
    write_rows(frozen / "prompts.jsonl", vectors)
    adapter = _adapter_info(ADAPTER)
    require(adapter["weights_sha256"] == ADAPTER_SHA, "release adapter differs")
    lock_paths = [
        GATE,
        RUN / "gate-approval.json",
        RUN / "preregistration.json",
        test,
        SOURCE_DIR / "metadata/massive.py",
        DEFAULT_LABELS,
        frozen / "cases.jsonl",
        frozen / "prompts.jsonl",
        Path(__file__),
        ROOT / "scripts/prepare_massive_nlu.py",
        ROOT / "scripts/score_massive_m13.py",
        ROOT / "scripts/run_massive_qlora.py",
        ROOT / "scripts/run_qlora_smoke.py",
        ROOT / "scripts/supervise_nlu_release.py",
        ROOT / "src/project01/intent_slots.py",
        ROOT / "src/project01/nlu_server.py",
        RUN / "acquisition.json",
        RUN / "http-smoke.json",
        ADAPTER / "adapters.safetensors",
        ADAPTER / "adapter_config.json",
    ]
    manifest = {
        "utc": datetime.now(UTC).isoformat(),
        "purpose": "one-time final held-out evaluation, complete official English MASSIVE test",
        "case_count": TEST_COUNT,
        "dataset": {
            "repo": "AmazonScience/massive",
            "revision": PARQUET_REVISION,
            "file": "en-US/test/0000.parquet",
            "sha256": test_sha,
            "schema": schema,
        },
        "adapter": adapter,
        "shared": _base_config(DEFAULT_LABELS),
        "conditions": {"base": None, "adapted": adapter},
        "outputs": {condition: str(RUN / condition) for condition in ("base", "adapted")},
        "locked_sha256": {str(path.relative_to(ROOT)): digest(path) for path in lock_paths},
        "scoring": {
            "primary": "unchanged M12 strict JSON, valid labels and grounded exact slot multiset",
            "secondary": "unchanged M12 single complete JSON/untagged fence diagnostic",
            "intent_macro_f1": "macro over reference-present intents",
            "slot_f1": "micro exact labeled verbatim occurrences with multiplicity",
            "bootstrap": "10000 paired case resamples within gold-intent strata, seed 42",
            "denominator": "all 2974 source IDs, including duplicates and failed predictions",
            "leaderboard_equivalence": False,
        },
        "recovery": "Resume only missing atomic case records. Preserve attempt logs and failures. "
        "Never retry a saved prediction based on its correctness.",
    }
    persist(MANIFEST, manifest)
    print(
        json.dumps(
            {
                "manifest": str(MANIFEST),
                "sha256": digest(MANIFEST),
                "case_count": TEST_COUNT,
                "max_prompt_tokens": max(len(r["prompt_token_ids"]) for r in vectors),
            }
        )
    )


def verify_manifest(expected):
    require(digest(MANIFEST) == expected, "release manifest changed")
    manifest = read(MANIFEST)
    for name, sha in manifest["locked_sha256"].items():
        require(digest(ROOT / name) == sha, f"frozen input changed: {name}")
    require(manifest["shared"] == _base_config(DEFAULT_LABELS), "inference settings changed")
    return manifest


def completed_cases(directory, cohort, vectors, manifest_sha, condition):
    records = {}
    cases = directory / "cases"
    cases.mkdir(exist_ok=True)
    for path in cases.glob("*.json"):
        index = int(path.stem)
        require(0 <= index < TEST_COUNT and index not in records, "unexpected case file")
        row = read(path)
        require(
            row["index"] == index
            and row["manifest_sha256"] == manifest_sha
            and row["condition"] == condition
            and row["source_id"] == cohort[index]["source_id"]
            and row["prompt_token_ids"] == vectors[index]["prompt_token_ids"]
            and row["finish_reason"] in {"stop", "length", "generation_error"}
            and isinstance(row["output"], str),
            f"case record differs from the release freeze: {path}",
        )
        records[index] = row
    return records


def benchmark(condition, expected, resume):
    manifest = verify_manifest(expected)
    directory = RUN / condition
    if directory.exists():
        require(resume, "condition exists; use --resume only for missing cases")
        if (directory / "summary.json").exists():
            require(
                read(directory / "summary.json")["status"] != "completed",
                "condition is already complete",
            )
    else:
        require(not resume, "cannot resume a condition that has not started")
        directory.mkdir()
    cohort = rows(RUN / "frozen/cases.jsonl")
    vectors = rows(RUN / "frozen/prompts.jsonl")
    completed = completed_cases(directory, cohort, vectors, expected, condition)
    config = {
        "manifest_sha256": expected,
        "condition": condition,
        "shared": manifest["shared"],
        "adapter": manifest["conditions"][condition],
    }
    if (directory / "config.json").exists():
        require(read(directory / "config.json") == config, "condition configuration changed")
    else:
        persist(directory / "config.json", config)
    attempt_id = uuid.uuid4().hex
    attempt = directory / "attempts" / attempt_id
    attempt.mkdir(parents=True)
    pid = os.getpid()
    started = time.monotonic()
    with (
        (RUN / "model.lock").open("a") as lock,
        (attempt / "events.jsonl").open("x", encoding="utf-8") as events,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        append(
            events,
            {
                "stage": "started",
                "pid": pid,
                "utc": datetime.now(UTC).isoformat(),
                "already_completed": len(completed),
            },
        )
        failure = None
        loaded = 0
        peak = 0
        try:
            if len(completed) < TEST_COUNT:
                mx, model, tokenizer, sampler, loaded = _load_model(config["adapter"])
                require(
                    loaded == (112 if condition == "adapted" else 0), "loaded condition differs"
                )
                append(
                    events,
                    {
                        "stage": "model_loaded",
                        "adapter_tensors_verified": loaded,
                        "peak_mlx_bytes": _check_peak(mx),
                    },
                )
                labels = load_labels(DEFAULT_LABELS)
                require(
                    all(
                        prompt_tokens(tokenizer, r["utterance"], labels) == v["prompt_token_ids"]
                        for r, v in zip(cohort, vectors, strict=True)
                    ),
                    "loaded tokenizer differs from frozen prompt vectors",
                )
                for index, (row, vector) in enumerate(zip(cohort, vectors, strict=True)):
                    if index in completed:
                        continue
                    append(
                        events,
                        {"stage": "case_started", "index": index, "source_id": row["source_id"]},
                    )
                    generated = _generate(model, tokenizer, vector["prompt_token_ids"], sampler)
                    peak = _check_peak(mx)
                    record = {
                        "index": index,
                        "source_id": row["source_id"],
                        "manifest_sha256": expected,
                        "prompt_token_ids": vector["prompt_token_ids"],
                        "attempt_id": attempt_id,
                        "condition": condition,
                        "peak_mlx_bytes": peak,
                        **generated,
                    }
                    pending = attempt / f"case-{index:05d}.json"
                    persist(pending, record)
                    final = directory / "cases" / f"{index:05d}.json"
                    os.link(pending, final)
                    parent_fd = os.open(final.parent, os.O_RDONLY)
                    try:
                        os.fsync(parent_fd)
                    finally:
                        os.close(parent_fd)
                    append(
                        events,
                        {"stage": "case_saved", "index": index, "record_sha256": digest(final)},
                    )
                    completed[index] = record
                    if len(completed) % 25 == 0:
                        print(f"{condition} {len(completed)}/{TEST_COUNT}", flush=True)
                    if generated["finish_reason"] == "generation_error":
                        raise ValueError(
                            f"generation failed on case {index}; saved failure retained"
                        )
            verify_manifest(expected)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"[:1000]
        append(
            events,
            {
                "stage": "finished",
                "completed": len(completed),
                "error": failure,
                "elapsed_seconds": time.monotonic() - started,
                "peak_mlx_bytes": peak,
            },
        )
        persist(
            attempt / "summary.json",
            {
                "pid": pid,
                "status": "failed" if failure else "completed",
                "new_cases": sum(r["attempt_id"] == attempt_id for r in completed.values()),
                "completed": len(completed),
                "error": failure,
                "adapter_tensors_verified": loaded,
                "peak_mlx_bytes": peak,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        if failure:
            raise ValueError(failure)
        require(len(completed) == TEST_COUNT, "final condition is incomplete")
        ordered = [completed[index] for index in range(TEST_COUNT)]
        output = directory / "predictions.jsonl"
        if output.exists():
            require(rows(output) == ordered, "compiled predictions differ from atomic records")
        else:
            pending_predictions = attempt / "predictions.jsonl"
            write_rows(pending_predictions, ordered)
            os.link(pending_predictions, output)
        attempts = [read(path) for path in (directory / "attempts").glob("*/summary.json")]
        final_summary = attempt / "condition-summary.json"
        persist(
            final_summary,
            {
                "status": "completed",
                "case_count": TEST_COUNT,
                "manifest_sha256": expected,
                "predictions_sha256": digest(output),
                "config_sha256": digest(directory / "config.json"),
                "finish_reason_counts": dict(Counter(r["finish_reason"] for r in ordered)),
                "generation_tokens": sum(r.get("generation_tokens", 0) for r in ordered),
                "generation_seconds": sum(r["elapsed_seconds"] for r in ordered),
                "peak_mlx_bytes": max(
                    [a["peak_mlx_bytes"] for a in attempts]
                    + [record["peak_mlx_bytes"] for record in ordered]
                ),
                "attempts": attempts,
            },
        )
        os.link(final_summary, directory / "summary.json")
    print(f"{condition} complete", flush=True)


def score(expected):
    manifest = verify_manifest(expected)
    cohort = rows(RUN / "frozen/cases.jsonl")
    labels = load_labels(DEFAULT_LABELS)
    scores = {}
    predictions = {}
    for condition in ("base", "adapted"):
        directory = RUN / condition
        summary = read(directory / "summary.json")
        require(
            summary["status"] == "completed" and summary["case_count"] == TEST_COUNT,
            f"{condition} is incomplete",
        )
        require(
            summary["predictions_sha256"] == digest(directory / "predictions.jsonl")
            and summary["config_sha256"] == digest(directory / "config.json"),
            f"{condition} artifact changed",
        )
        predictions[condition] = rows(directory / "predictions.jsonl")
        scores[condition] = {
            "strict": audited_scores(cohort, predictions[condition], labels),
            "single_fence_diagnostic": audited_scores(
                cohort, predictions[condition], labels, diagnostic_fence=True
            ),
            "summary": summary,
        }
    require(
        all(
            a["prompt_token_ids"] == b["prompt_token_ids"]
            for a, b in zip(predictions["base"], predictions["adapted"], strict=True)
        ),
        "paired prompt tokens differ",
    )
    result = {
        "manifest_sha256": expected,
        "scoring": manifest["scoring"],
        **scores,
        "paired_joint_exact": _paired_joint(
            cohort, scores["base"]["strict"]["cases"], scores["adapted"]["strict"]["cases"]
        ),
        "single_fence_paired_joint_exact": _paired_joint(
            cohort,
            scores["base"]["single_fence_diagnostic"]["cases"],
            scores["adapted"]["single_fence_diagnostic"]["cases"],
        ),
    }
    persist(RUN / "result.json", result)
    print(canonical_json(result["paired_joint_exact"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("register")
    freeze.add_argument("--test-sha256", required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--condition", choices=("base", "adapted"), required=True)
    bench.add_argument("--manifest-sha256", required=True)
    bench.add_argument("--resume", action="store_true")
    scorer = commands.add_parser("score")
    scorer.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "register":
        register(args.test_sha256)
    elif args.command == "benchmark":
        benchmark(args.condition, args.manifest_sha256, args.resume)
    else:
        score(args.manifest_sha256)


if __name__ == "__main__":
    main()
