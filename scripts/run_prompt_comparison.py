#!/usr/bin/env python3
"""M17 bounded inference, frozen plans and missing-only recovery; never trains."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from freeze_massive_m13 import equivalent
from freeze_massive_pilot import rank
from run_massive_qlora import digest, persist, require
from score_massive_m13 import audited_scores

from project01 import intent_slots as nlu
from project01 import prompt_experiment as prompts

ROOT = nlu.ROOT
RUN = ROOT / "runs/m17-prompt-comparison"
ADAPTER = ROOT / "runs/massive-nlu-m13-20261117/training/checkpoints/step-01440"
CONDITIONS = {
    "A": (None, "original"),
    "B": (None, "enhanced"),
    "C": (ADAPTER, "original"),
    "D": (ADAPTER, "enhanced"),
}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def append(stream, value):
    stream.write(nlu.canonical_json(value) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_rows(path, values):
    with path.open("x") as stream:
        for value in values:
            append(stream, value)


def make_plan(phase, candidate=1):
    destination = RUN / ("development-v2" if phase == "development" and candidate == 2 else phase)
    destination.mkdir(exist_ok=False)
    require(phase in {"development", "comparison"}, "invalid phase")
    if phase == "comparison":
        decision = read(RUN / "development/selection.json")
        prompt_path = ROOT / decision["selected_prompt_path"]
        require(
            decision["selected_prompt_sha256"] == digest(prompt_path),
            "selected enhanced formulation changed",
        )
        source = RUN / "allocation/comparison.jsonl"
        cohort = rows(source)
    else:
        prompt_path = ROOT / f"configs/m17-enhanced-v{candidate}.json"
        source = RUN / "allocation/prompt-development.jsonl"
        available = rows(source)
        # Fixed selection before generation: longest, repeated and complexity coverage.
        selected = {}
        longest = max(available, key=lambda r: len(r["utterance"]))
        selected[longest["source_id"]] = longest
        for r in available:
            if len({s["name"] for s in r["slots"]}) < len(r["slots"]):
                selected[r["source_id"]] = r
        for bucket in range(3):
            for r in sorted(
                (r for r in available if min(2, len(r["slots"])) == bucket),
                key=lambda r: rank(r["source_id"], "m17-feasibility"),
            )[:2]:
                selected[r["source_id"]] = r
        for r in sorted(available, key=lambda r: rank(r["source_id"], "m17-feasibility-fill")):
            if len(selected) >= 12:
                break
            selected[r["source_id"]] = r
        cohort = list(selected.values())
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    spec = prompts.load_spec(prompt_path)
    training = {r["source_id"]: r for r in rows(ROOT / "data/processed/massive-nlu-v1/train.jsonl")}
    for shot in spec["demonstrations"]:
        require(
            all(
                training[shot["source_id"]][k] == shot[k] for k in ("utterance", "intent", "slots")
            ),
            "demonstration differs from training",
        )
        require(equivalent(shot) not in {equivalent(r) for r in cohort}, "demonstration overlap")
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        nlu.MODEL_DIR, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True}
    )
    write_rows(destination / "cases.jsonl", cohort)
    token_stats = {}
    for variant in ("original", "enhanced"):
        vectors = [
            {
                "source_id": r["source_id"],
                "prompt_token_ids": prompts.tokens(
                    tokenizer, r["utterance"], variant, labels, spec
                ),
            }
            for r in cohort
        ]
        write_rows(destination / f"{variant}-vectors.jsonl", vectors)
        lengths = sorted(len(v["prompt_token_ids"]) for v in vectors)
        token_stats[variant] = {
            "minimum": lengths[0],
            "maximum": lengths[-1],
            "mean": sum(lengths) / len(lengths),
        }
    # Also audit all 100 development lengths, without opening future cohorts.
    if phase == "development":
        all_lengths = {
            v: [len(prompts.tokens(tokenizer, r["utterance"], v, labels, spec)) for r in available]
            for v in ["original", "enhanced"]
        }
        persist(destination / "all-development-lengths.json", all_lengths)
    locked = [
        Path(__file__),
        ROOT / "scripts/score_massive_m13.py",
        ROOT / "scripts/supervise_nlu_release.py",
        Path(nlu.__file__),
        Path(prompts.__file__),
        prompt_path,
        nlu.DEFAULT_LABELS,
        RUN / "allocation/manifest.json",
        source,
        destination / "cases.jsonl",
        destination / "original-vectors.jsonl",
        destination / "enhanced-vectors.jsonl",
    ]
    original = nlu._base_config(nlu.DEFAULT_LABELS)
    adapter = nlu._adapter_info(ADAPTER)
    require(
        adapter["weights_sha256"]
        == "dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90",
        "M13 selected adapter differs",
    )
    plan = {
        "phase": phase,
        "case_count": len(cohort),
        "case_ids": [r["source_id"] for r in cohort],
        "original_runtime_shared": original,
        "generation": dict(nlu.GENERATION),
        "context_limit": prompts.CONTEXT_LIMIT,
        "completion_limit": 192,
        "truncation": False,
        "enhanced_prompt_path": str(prompt_path.relative_to(ROOT)),
        "enhanced_prompt_sha256": digest(prompt_path),
        "adapter": adapter,
        "conditions": {
            k: {"adapter": adapter if a else None, "prompt": p} for k, (a, p) in CONDITIONS.items()
        },
        "locked_sha256": {str(p.relative_to(ROOT)): digest(p) for p in locked},
        "prompt_tokens": token_stats,
        "primary": "C versus B, symmetric single-fence normalized joint match",
        "secondary": ["C versus A", "B versus A", "D versus C", "D versus B"],
        "bootstrap": "10000 paired case resamples within reference-intent strata, seed 42; "
        "equivalence groups are unique singleton sampling units",
        "denominator": "all frozen cases; invalid, unfinished and failed predictions "
        "remain failures",
        "metrics": "unchanged M14 strict and symmetric single-fence score_predictions; "
        "exact slot multiset requires schema-valid output, independent of intent; "
        "nonempty-reference joint uses all slot-bearing gold rows",
        "success_criteria": {
            "normalized_joint_delta_pp_at_least": 5,
            "joint_ci95_lower_above": 0,
            "nonempty_joint_delta_pp_at_least": 5,
            "intent_delta_pp_at_least": -2,
            "slot_micro_f1_delta_pp_at_least": 0,
        },
        "limits": {
            "condition_seconds": 10800,
            "rss_gib": 16,
            "mlx_soft_bytes": nlu.MEMORY_LIMIT,
            "pressure_guard": "existing supervise_nlu_release.py, unchanged",
        },
        "recovery": "Verify plan hash, source hashes, live PIDs and saved cases. Resume missing "
        "atomic predictions only in a fresh condition process. Retain every attempt "
        "and failure; never regenerate a saved case based on its output.",
    }
    persist(destination / "plan.json", plan)
    print(
        nlu.canonical_json(
            {
                "phase": phase,
                "plan_sha256": digest(destination / "plan.json"),
                "count": len(cohort),
                "prompt_tokens": token_stats,
            }
        ),
        flush=True,
    )


def verify(plan_path, expected):
    require(digest(plan_path) == expected, "plan hash changed")
    plan = read(plan_path)
    for name, sha in plan["locked_sha256"].items():
        require(digest(ROOT / name) == sha, f"locked source changed: {name}")
    require(
        nlu._base_config(nlu.DEFAULT_LABELS) == plan["original_runtime_shared"],
        "pinned runtime configuration changed",
    )
    require(nlu._adapter_info(ADAPTER) == plan["adapter"], "selected adapter changed")
    return plan


def saved_cases(directory, cohort, vectors, expected, condition):
    result = {}
    cases = directory / "cases"
    cases.mkdir(exist_ok=True)
    for path in cases.glob("*.json"):
        record = read(path)
        index = int(path.stem)
        require(0 <= index < len(cohort) and index not in result, "unexpected saved index")
        require(
            record["source_id"] == cohort[index]["source_id"]
            and record["prompt_token_ids"] == vectors[index]["prompt_token_ids"]
            and record["plan_sha256"] == expected
            and record["condition"] == condition
            and record["index"] == index
            and isinstance(record["output"], str),
            "saved prediction differs from frozen identity",
        )
        result[index] = record
    return result


def benchmark(plan_path, condition, expected, resume):
    plan = verify(plan_path, expected)
    base = plan_path.parent
    directory = base / condition
    if directory.exists():
        require(resume, "condition exists; missing-only recovery requires --resume")
    else:
        require(not resume, "cannot resume an unstarted condition")
        directory.mkdir()
    cohort = rows(base / "cases.jsonl")
    config = plan["conditions"][condition]
    vectors = rows(base / (config["prompt"] + "-vectors.jsonl"))
    completed = saved_cases(directory, cohort, vectors, expected, condition)
    if (directory / "summary.json").exists():
        require(len(completed) == len(cohort), "completed condition lost records")
        require(
            digest(directory / "predictions.jsonl")
            == read(directory / "summary.json")["predictions_sha256"],
            "completed journal changed",
        )
        print(condition + " already complete; no generation", flush=True)
        return
    attempt_id = uuid.uuid4().hex
    attempt = directory / "attempts" / attempt_id
    attempt.mkdir(parents=True)
    failure, loaded, peak = None, 0, 0
    start = time.monotonic()
    with (RUN / "model.lock").open("a") as lock, (attempt / "events.jsonl").open("x") as events:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        append(
            events,
            {
                "stage": "started",
                "pid": os.getpid(),
                "completed": len(completed),
                "plan_sha256": expected,
                "condition": condition,
            },
        )
        try:
            if len(completed) < len(cohort):
                mx, model, tokenizer, sampler, loaded = nlu._load_model(config["adapter"])
                from mlx.utils import tree_flatten

                actual = sum(
                    k.endswith(("lora_a", "lora_b")) for k, _ in tree_flatten(model.parameters())
                )
                require(
                    loaded == actual == (112 if config["adapter"] else 0),
                    "adapter isolation failed",
                )
                labels = nlu.load_labels(nlu.DEFAULT_LABELS)
                spec = prompts.load_spec(ROOT / plan["enhanced_prompt_path"])
                require(
                    all(
                        prompts.tokens(tokenizer, r["utterance"], config["prompt"], labels, spec)
                        == v["prompt_token_ids"]
                        for r, v in zip(cohort, vectors, strict=True)
                    ),
                    "loaded tokenizer vectors differ",
                )
                append(
                    events,
                    {
                        "stage": "model_loaded",
                        "adapter_tensors_verified": loaded,
                        "peak_mlx_bytes": nlu._check_peak(mx),
                    },
                )
                for index, (row, vector) in enumerate(zip(cohort, vectors, strict=True)):
                    if index in completed:
                        continue
                    append(
                        events,
                        {"stage": "case_started", "index": index, "source_id": row["source_id"]},
                    )
                    generated = nlu._generate(model, tokenizer, vector["prompt_token_ids"], sampler)
                    peak = nlu._check_peak(mx)
                    record = {
                        "index": index,
                        "condition": condition,
                        "source_id": row["source_id"],
                        "input_sha256": digest(base / "cases.jsonl"),
                        "plan_sha256": expected,
                        "attempt_id": attempt_id,
                        "prompt_token_ids": vector["prompt_token_ids"],
                        "prompt_tokens": len(vector["prompt_token_ids"]),
                        "peak_mlx_bytes": peak,
                        **generated,
                        "validation": nlu.inspect_response(
                            generated["output"],
                            row["utterance"],
                            labels,
                            generated["finish_reason"],
                        ),
                    }
                    pending = attempt / f"case-{index:05}.json"
                    persist(pending, record)
                    final = directory / "cases" / f"{index:05}.json"
                    os.link(pending, final)
                    parent = os.open(final.parent, os.O_RDONLY)
                    try:
                        os.fsync(parent)
                    finally:
                        os.close(parent)
                    append(events, {"stage": "case_saved", "index": index, "sha256": digest(final)})
                    completed[index] = record
                    if len(completed) % 25 == 0 or len(completed) == len(cohort):
                        print(f"{condition}: {len(completed)}/{len(cohort)} saved", flush=True)
                    if generated["finish_reason"] == "generation_error":
                        raise ValueError("generation failed; saved failure retained")
            verify(plan_path, expected)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"[:1000]
        summary = {
            "status": "failed" if failure else "completed",
            "error": failure,
            "completed": len(completed),
            "adapter_tensors_verified": loaded,
            "peak_mlx_bytes": peak,
            "elapsed_seconds": time.monotonic() - start,
            "pid": os.getpid(),
        }
        append(events, {"stage": "finished", **summary})
        persist(attempt / "summary.json", summary)
        require(not failure, failure)
        require(len(completed) == len(cohort), "condition incomplete")
        ordered = [completed[i] for i in range(len(cohort))]
        if (directory / "predictions.jsonl").exists():
            require(
                rows(directory / "predictions.jsonl") == ordered,
                "compiled journal differs from durable cases",
            )
        else:
            compiled = attempt / "predictions.jsonl"
            write_rows(compiled, ordered)
            os.link(compiled, directory / "predictions.jsonl")
        attempts = [read(p) for p in (directory / "attempts").glob("*/summary.json")]
        verified_counts = [a["adapter_tensors_verified"] for a in attempts]
        for ledger in (directory / "attempts").glob("*/events.jsonl"):
            for line in ledger.open():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    require(not line.endswith("\n"), "corrupt durable event line")
                    continue  # Preserve an interrupted, non-durable trailing write.
                if event.get("stage") == "model_loaded":
                    verified_counts.append(event["adapter_tensors_verified"])
        verified = max(verified_counts)
        require(verified == (112 if config["adapter"] else 0), "missing adapter-load evidence")
        peak = max(
            [r.get("peak_mlx_bytes", 0) for r in ordered] + [a["peak_mlx_bytes"] for a in attempts]
        )
        final_summary = attempt / "condition-summary.json"
        persist(
            final_summary,
            {
                **summary,
                "adapter_tensors_verified": verified,
                "peak_mlx_bytes": peak,
                "case_count": len(cohort),
                "plan_sha256": expected,
                "predictions_sha256": digest(directory / "predictions.jsonl"),
                "finish_reason_counts": dict(Counter(r["finish_reason"] for r in ordered)),
            },
        )
        os.link(final_summary, directory / "summary.json")


def extra_metrics(cohort, assessments):
    selected = [i for i, r in enumerate(cohort) if r["slots"]]
    return {
        "exact_slot_multiset_accuracy": sum(
            c["schema_valid"] and c["missing_slots"] == 0 and c["extra_slots"] == 0
            for c in assessments
        )
        / len(cohort),
        "nonempty_reference_count": len(selected),
        "nonempty_reference_joint_correct": sum(assessments[i]["joint_exact"] for i in selected),
        "nonempty_reference_joint_accuracy": sum(assessments[i]["joint_exact"] for i in selected)
        / len(selected)
        if selected
        else None,
    }


def score(plan_path, expected):
    plan = verify(plan_path, expected)
    cohort = rows(plan_path.parent / "cases.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    results = {}
    conditions = ["A", "B", "C", "D"] if plan["phase"] == "comparison" else ["B", "D"]
    for condition in conditions:
        directory = plan_path.parent / condition
        summary = read(directory / "summary.json")
        require(
            summary["status"] == "completed" and summary["case_count"] == len(cohort),
            "cannot score incomplete condition",
        )
        require(
            digest(directory / "predictions.jsonl") == summary["predictions_sha256"],
            "prediction journal changed",
        )
        predictions = rows(directory / "predictions.jsonl")
        results[condition] = {}
        for name, diagnostic in [("strict", False), ("normalized", True)]:
            result = audited_scores(cohort, predictions, labels, diagnostic_fence=diagnostic)
            result["metrics"].update(extra_metrics(cohort, result["cases"]))
            results[condition][name] = result
        results[condition]["operational"] = {
            "generation_tokens": sum(p.get("generation_tokens", 0) for p in predictions),
            "generation_seconds": sum(p["elapsed_seconds"] for p in predictions),
            "prompt_tokens": [p["prompt_tokens"] for p in predictions],
            **summary,
        }
    result = {"plan_sha256": expected, "case_count": len(cohort), "conditions": results}
    if plan["phase"] == "comparison":
        effects = {}
        for label, left, right in [
            ("primary_C_vs_B", "B", "C"),
            ("secondary_C_vs_A", "A", "C"),
            ("secondary_B_vs_A", "A", "B"),
            ("secondary_D_vs_C", "C", "D"),
            ("secondary_D_vs_B", "B", "D"),
        ]:
            effect = {}
            for mode in ["strict", "normalized"]:
                a, b = results[left][mode], results[right][mode]
                effect[mode] = nlu._paired_joint(cohort, a["cases"], b["cases"])
                idx = [i for i, r in enumerate(cohort) if r["slots"]]
                effect[mode]["nonempty_reference"] = nlu._paired_joint(
                    [cohort[i] for i in idx],
                    [a["cases"][i] for i in idx],
                    [b["cases"][i] for i in idx],
                )
            effects[label] = {"reference": left, "candidate": right, **effect}
        result["effects"] = effects
        primary = effects["primary_C_vs_B"]["normalized"]
        b, c = results["B"]["normalized"]["metrics"], results["C"]["normalized"]["metrics"]
        observed = {
            "normalized_joint_gain_pp": primary["delta_pp"],
            "ci95_lower_pp": primary["ci95_pp"][0],
            "nonempty_joint_gain_pp": primary["nonempty_reference"]["delta_pp"],
            "intent_delta_pp": 100
            * (c["intent_correct_count"] - b["intent_correct_count"])
            / len(cohort),
            "slot_micro_f1_delta_pp": 100 * (c["slot_f1"] - b["slot_f1"]),
        }
        result["primary_observed"] = observed
        result["primary_gates"] = dict(
            zip(
                observed,
                [
                    observed["normalized_joint_gain_pp"] >= 5,
                    observed["ci95_lower_pp"] > 0,
                    observed["nonempty_joint_gain_pp"] >= 5,
                    observed["intent_delta_pp"] >= -2,
                    observed["slot_micro_f1_delta_pp"] >= 0,
                ],
                strict=True,
            )
        )
        result["primary_superiority_established"] = all(result["primary_gates"].values())
    persist(plan_path.parent / "result.json", result)
    print(
        nlu.canonical_json(result.get("primary_observed", {"development_scored": True})), flush=True
    )


def sequence(plan_path, expected):
    plan = verify(plan_path, expected)
    conditions = ["A", "B", "C", "D"] if plan["phase"] == "comparison" else ["B", "D"]
    with (
        (RUN / "sequence.lock").open("a") as lock,
        (plan_path.parent / "sequence-events.jsonl").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for condition in conditions:
            directory = plan_path.parent / condition
            if (directory / "summary.json").exists():
                require(
                    read(directory / "summary.json")["status"] == "completed",
                    "inspect failed summary",
                )
                continue
            attempt = uuid.uuid4().hex
            command = [
                "rtk",
                "proxy",
                sys.executable,
                "scripts/supervise_nlu_release.py",
                "--log",
                str(plan_path.parent / f"{condition}-watchdog-{attempt}.jsonl"),
                "--seconds",
                "10800",
                "--rss-gib",
                "16",
                "rtk",
                "proxy",
                sys.executable,
                str(Path(__file__)),
                "benchmark",
                "--plan",
                str(plan_path),
                "--sha256",
                expected,
                "--condition",
                condition,
            ]
            if directory.exists():
                command.append("--resume")
            append(log, {"stage": "condition_started", "condition": condition, "command": command})
            code = subprocess.call(command)
            append(log, {"stage": "condition_finished", "condition": condition, "exit_code": code})
            require(
                code == 0,
                "supervised condition failed; inspect evidence before missing-only recovery",
            )
        if not (plan_path.parent / "result.json").exists():
            score(plan_path, expected)
        append(
            log,
            {
                "stage": "sequence_completed",
                "result_sha256": digest(plan_path.parent / "result.json"),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["plan-development", "plan-comparison", "benchmark", "score", "sequence"]
    )
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--candidate", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.command.startswith("plan-"):
        make_plan(args.command.removeprefix("plan-"), args.candidate)
    else:
        require(args.plan is not None and args.sha256 is not None, "frozen plan and hash required")
        if args.command == "benchmark":
            require(args.condition is not None, "condition required")
            benchmark(args.plan, args.condition, args.sha256, args.resume)
        elif args.command == "score":
            score(args.plan, args.sha256)
        else:
            sequence(args.plan, args.sha256)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    main()
