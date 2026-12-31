#!/usr/bin/env python3
"""Verify the interrupted M18 record offline and derive its explicitly fallback-only Lab view."""

from __future__ import annotations

import json
import statistics
from collections import Counter

from allocate_prompt_comparison import metadata
from recover_massive_m18_evaluation import EXPECTED
from run_massive_m18 import RUN, TEMPORAL, TRAINING, read, verify
from run_massive_qlora import digest, persist, require
from run_prompt_comparison import extra_metrics, rows
from score_massive_m13 import audited_scores

from project01 import intent_slots as nlu


def preserve(path, value):
    if path.exists():
        # JSON object keys are strings, including counters keyed by pressure flags.
        roundtripped = json.loads(json.dumps(value, allow_nan=False))
        require(
            read(path) == roundtripped, "derived evidence differs; preserve rather than overwrite"
        )
    else:
        persist(path, value)


def verify_and_build():
    plan = verify(EXPECTED)
    result = read(RUN / "paired-result.json")
    selected = read(RUN / "selected-checkpoint.json")
    assessment = read(RUN / "recovery-assessment.json")
    reload = read(RUN / "step400-load-verification.json")
    require(
        selected["fallback_to_M13"] and selected["selected_additional_updates"] == 0,
        "this report must not imply a newly trained selected model",
    )
    require(
        result["plan_sha256"] == EXPECTED
        and result["case_count"] == 478
        and result["selection_sha256"] == digest(RUN / "selected-checkpoint.json"),
        "paired result identity differs",
    )
    require(
        reload["adapter_tensors_verified"] == 112
        and reload["model_generation_performed"] is False
        and reload["adapter"]["weights_sha256"]
        == "0645e72b9a1d5b72bd9f70237764b332091defef7636d0ee2afea5414191f024",
        "rejected saved adapter lacks independent load-only verification",
    )
    cohort = rows(RUN / "frozen/comparison.jsonl")
    vectors = rows(RUN / "frozen/comparison-prompts.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    inputs = {}
    scores = {}
    cost = {}
    verified = 0
    for condition in ["reference", "candidate"]:
        directory = RUN / condition
        summary = read(directory / "summary.json")
        config = read(directory / "config.json")
        require(
            summary["case_count"] == 478
            and summary["status"] == "completed"
            and summary["adapter_tensors_verified"] == 112,
            "incomplete comparison condition",
        )
        require(
            config["adapter"] == plan["initial_adapter"] == selected["adapter"]
            and config["shared"] == plan["shared"],
            "fallback comparison identity differs",
        )
        require(
            summary["predictions_sha256"] == digest(directory / "predictions.jsonl"),
            "journal changed",
        )
        predictions = rows(directory / "predictions.jsonl")
        inputs[condition] = predictions
        require(
            len(predictions) == len(cohort) == len(vectors) == 478, "comparison denominator differs"
        )
        ledgers = {}
        for i, (record, row, vector) in enumerate(zip(predictions, cohort, vectors, strict=True)):
            path = directory / "cases" / f"{i:05d}.json"
            require(read(path) == record, "atomic record differs from journal")
            require(
                record["index"] == i
                and record["source_id"] == row["source_id"] == vector["source_id"]
                and record["prompt_token_ids"] == vector["prompt_token_ids"]
                and record["adapter_sha256"] == selected["adapter"]["weights_sha256"]
                and record["condition"] == condition
                and record["plan_sha256"] == EXPECTED,
                "paired frozen identity differs",
            )
            require(
                len(record["prompt_token_ids"]) + 192 <= 1024, "completion budget/context differs"
            )
            attempt = record["attempt_id"]
            if attempt not in ledgers:
                events = rows(directory / "attempts" / attempt / "events.jsonl")
                require(
                    any(
                        e.get("stage") == "model_loaded" and e["adapter_tensors_verified"] == 112
                        for e in events
                    ),
                    "missing independent model load evidence",
                )
                ledgers[attempt] = {
                    e["index"]: e["sha256"] for e in events if e.get("stage") == "case_saved"
                }
            require(ledgers[attempt][i] == digest(path), "atomic event hash differs")
            verified += 1
        scores[condition] = {}
        for mode, diagnostic in [("strict", False), ("diagnostic", True)]:
            reproduced = audited_scores(cohort, predictions, labels, diagnostic_fence=diagnostic)
            reproduced["metrics"].update(extra_metrics(cohort, reproduced["cases"]))
            for key in ["metrics", "cases", "by_slot_count", "slot_diagnostics"]:
                require(
                    reproduced[key] == result[condition][mode][key], "offline score replay differs"
                )
            scores[condition][mode] = reproduced
        watchdog_name = (
            "reference-watchdog.jsonl"
            if condition == "reference"
            else "candidate-recovery-watchdog.jsonl"
        )
        watch = rows(RUN / watchdog_name)
        final = watch[-1]["final"]
        require(
            final["exit_code"] == 0 and final["stop_reason"] is None, "evaluation watchdog failed"
        )
        cost[condition] = {
            "mean_prompt_tokens": statistics.mean(p["prompt_tokens"] for p in predictions),
            "mean_output_tokens": statistics.mean(p["generation_tokens"] for p in predictions),
            "median_generation_seconds": statistics.median(
                p["elapsed_seconds"] for p in predictions
            ),
            "mean_generation_seconds": statistics.mean(p["elapsed_seconds"] for p in predictions),
            "p95_generation_seconds": statistics.quantiles(
                [p["elapsed_seconds"] for p in predictions], n=100, method="inclusive"
            )[94],
            "peak_mlx_bytes": summary["peak_mlx_bytes"],
            "watchdog": final,
        }
    subsets = {
        "nonempty": [i for i, r in enumerate(cohort) if r["slots"]],
        "no_slot": [i for i, r in enumerate(cohort) if not r["slots"]],
        "single_slot": [i for i, r in enumerate(cohort) if len(r["slots"]) == 1],
        "multi_slot": [i for i, r in enumerate(cohort) if len(r["slots"]) > 1],
        "temporal": [
            i for i, r in enumerate(cohort) if any(s["name"] in TEMPORAL for s in r["slots"])
        ],
        "repeated": [
            i
            for i, r in enumerate(cohort)
            if len({s["name"] for s in r["slots"]}) < len(r["slots"])
        ],
    }
    for mode in ["strict", "diagnostic"]:
        a = scores["reference"][mode]["cases"]
        b = scores["candidate"][mode]["cases"]
        effect = nlu._paired_joint(cohort, a, b)
        saved = result[mode + "_paired"]
        require(all(saved[k] == v for k, v in effect.items()), "paired interval replay differs")
        for name, ids in subsets.items():
            require(
                saved[name]
                == nlu._paired_joint(
                    [cohort[i] for i in ids], [a[i] for i in ids], [b[i] for i in ids]
                ),
                "subgroup paired interval differs",
            )
    events = rows(TRAINING / "events.jsonl")
    updates = [e for e in events if e.get("stage") == "update"]
    train = rows(RUN / "frozen/train.jsonl")
    checkpoints = [e for e in events if e.get("stage") == "checkpoint_saved"]
    require(len(updates) == 600 and checkpoints[-1]["step"] == 400, "training boundary changed")
    watch = rows(RUN / "training-watchdog.jsonl")
    samples = [s for s in watch if s.get("stage") == "sample"]
    training = {
        "status": "resource-interrupted; incomplete",
        "recorded_updates": 600,
        "planned_max_updates": 2400,
        "recorded_prefix_fraction": 0.25,
        "last_durable_step": 400,
        "unrecoverable_updates": 200,
        "selected_additional_updates": 0,
        "resume_allowed": False,
        "spent_training_distribution": metadata(train[:600]),
        "last_durable_training_distribution": metadata(train[:400]),
        "token_weighted_loss_spent": sum(e["loss"] * e["supervised_tokens"] for e in updates)
        / sum(e["supervised_tokens"] for e in updates),
        "token_weighted_loss_durable_prefix": sum(
            e["loss"] * e["supervised_tokens"] for e in updates[:400]
        )
        / sum(e["supervised_tokens"] for e in updates[:400]),
        "supervised_tokens_spent": sum(e["supervised_tokens"] for e in updates),
        "optimizer_step_median_seconds": statistics.median(e["elapsed_seconds"] for e in updates),
        "optimizer_step_seconds_sum": sum(e["elapsed_seconds"] for e in updates),
        "gradient_norm_min": min(e["gradient_norm"] for e in updates),
        "gradient_norm_max": max(e["gradient_norm"] for e in updates),
        "updates_clipped": sum(e["gradient_norm"] > 1 for e in updates),
        "all_recorded_updates_finite": all(e["finite_gradients_and_state"] for e in updates),
        "peak_mlx_bytes": max(e.get("peak_mlx_bytes", 0) for e in events),
        "watchdog": watch[-1]["final"],
        "sampled_pressure_counts": dict(Counter(s["pressure_level"] for s in samples)),
        "max_sampled_swap_bytes": max(s["swap_used_bytes"] for s in samples),
        "checkpoints": checkpoints,
    }
    source_paths = [
        RUN / "plan.json",
        RUN / "frozen/manifest.json",
        RUN / "selected-checkpoint.json",
        RUN / "recovery-assessment.json",
        RUN / "selection-verification.json",
        RUN / "paired-result.json",
        TRAINING / "events.jsonl",
        TRAINING / "result.json",
        RUN / "step400-load-verification.json",
        RUN / "reference/predictions.jsonl",
        RUN / "candidate/predictions.jsonl",
        RUN / "post-interruption-base-integrity.json",
    ]
    hashes = {str(p.relative_to(nlu.ROOT)): digest(p) for p in source_paths}
    verification = {
        "plan_sha256": EXPECTED,
        "all_956_atomic_records_and_event_hashes_verified": verified == 956,
        "both_conditions_are_original_M13_fallback": True,
        "all_strict_and_diagnostic_scores_reproduced": True,
        "all_paired_and_subgroup_intervals_reproduced": True,
        "no_new_trained_model_independently_scored": True,
        "result_sha256": digest(RUN / "paired-result.json"),
    }
    preserve(RUN / "offline-verification.json", verification)
    evidence = {
        "training": training,
        "recovery": assessment,
        "selected": selected,
        "rejected_adapter_reload": reload,
        "comparison": {
            k: {
                mode: {key: v for key, v in result[k][mode].items() if key != "cases"}
                for mode in ["strict", "diagnostic"]
            }
            for k in ["reference", "candidate"]
        },
        "strict_paired": result["strict_paired"],
        "diagnostic_paired": result["diagnostic_paired"],
        "observed": result["observed"],
        "promotion_gates": result["promotion_gates"],
        "promotion_criteria_passed": result["promotion_criteria_passed"],
        "raw_outputs_changed": result["raw_outputs_changed"],
        "cost": cost,
        "sources_sha256": hashes,
        "interpretation": (
            "No new eligible adapter was selected. The paired result is an identity control "
            "for M13 fallback, not an independent test of step-400 training quality."
        ),
    }
    preserve(nlu.ROOT / "evidence/m18-results.json", evidence)
    titles = {
        "reference": "M13 · reference",
        "candidate": "M13 · selected fallback (0 new updates)",
    }
    examples = []
    seen = set()
    for i, (a, b) in enumerate(
        zip(
            scores["reference"]["strict"]["cases"],
            scores["candidate"]["strict"]["cases"],
            strict=True,
        )
    ):
        outcome = a["joint_exact"], b["joint_exact"]
        if outcome in seen:
            continue
        seen.add(outcome)
        row = cohort[i]
        examples.append(
            {
                "source_id": row["source_id"],
                "text": row["utterance"],
                "kind": (
                    "Both match"
                    if all(outcome)
                    else "Both differ"
                    if not any(outcome)
                    else "Different result"
                ),
                "reference": {k: row[k] for k in ["intent", "slots"]},
                "left_label": "Recorded M13 reference",
                "right_label": "Recorded unchanged M13 fallback",
                "base_raw": inputs["reference"][i]["output"],
                "adapted_raw": inputs["candidate"][i]["output"],
            }
        )
    payload = {
        "experiments": [
            {
                "id": "m18",
                "title": "M18 · Interrupted training / M13 fallback · strict",
                "registered": plan["registered_utc"][:10],
                "recorded": True,
                "case_count": 478,
                "normalized": False,
                "decision": (
                    "Training interrupted at 600 updates; last durable state 400. "
                    "No new eligible checkpoint. M13 fallback retained; trained-model "
                    "improvement is unverified. Do not promote."
                ),
                "conditions": {
                    title: {k: scores[condition]["strict"][k] for k in ["metrics", "by_slot_count"]}
                    for condition, title in titles.items()
                },
                "diagnostic_conditions": {
                    title: {
                        k: scores[condition]["diagnostic"][k] for k in ["metrics", "by_slot_count"]
                    }
                    for condition, title in titles.items()
                },
                "extra_metrics": [
                    ["Intent macro-F1", "intent_macro_f1"],
                    ["Slot precision", "slot_precision"],
                    ["Slot recall", "slot_recall"],
                    ["Exact slot multiset", "exact_slot_multiset_accuracy"],
                    ["Slot-bearing joint", "nonempty_reference_joint_accuracy"],
                ],
                "paired": {
                    "strict": {
                        **result["strict_paired"],
                        "label": "PRIMARY selected M13 fallback versus reference · strict",
                    },
                    "diagnostic": {
                        **result["diagnostic_paired"],
                        "label": "Supplemental symmetric single-fence",
                    },
                },
                "cost": {titles[k]: v for k, v in cost.items()},
                "experimental_adapter": {
                    "title": "Changed step-400 artifact · rejected / not promoted",
                    "status": (
                        "All 112 saved tensors reload in a fresh process. No new generation "
                        "or held-out quality measurement was performed for this ineligible "
                        "adapter. The live default remains M13."
                    ),
                    "adapter_sha256": reload["adapter"]["weights_sha256"],
                    "adapter_path": reload["adapter"]["path"],
                    "verified_tensors": 112,
                    "selected": False,
                    "generation_performed": False,
                },
                "selection_history": {
                    "case_count": 160,
                    "nonempty_count": 120,
                    "no_slot_count": 40,
                    "checkpoints": {
                        f"Step {c['step']}": {
                            "nonempty_correct": c["quality"]["nonempty_reference_joint_correct"],
                            "joint_correct": c["quality"]["joint_exact_count"],
                            "no_slot_correct": c["quality"]["no_slot_joint_correct"],
                            "validator_correct": c["quality"]["validator_correct"],
                            "validation_loss": c["validation_loss"],
                            "status": "Fallback retained"
                            if c["step"] == 0
                            else "Ineligible: no-slot guardrail"
                            + (" / validator" if c["step"] == 200 else ""),
                        }
                        for c in checkpoints
                    },
                },
                "examples": examples,
                "example_selection": (
                    "First case per available paired outcome in frozen order; "
                    "both conditions are the same M13 adapter."
                ),
                "sources_sha256": hashes,
                "limitations": [
                    (
                        "The changed trained adapter was not independently evaluated: "
                        "neither saved new checkpoint passed selection guards."
                    ),
                    (
                        "600 unique updates consumed (25% of 2400); only 400 durable. "
                        "The following 200 cannot be replayed. No training resume or "
                        "replacement ran."
                    ),
                    (
                        "Resource watchdog stop was reproduced from warning pressure "
                        "and swap growth. Underlying global-pressure cause and clock "
                        "gaps remain unknown."
                    ),
                    (
                        "Both comparison conditions are unchanged M13. Their difference "
                        "is not a measure of the effect of additional training."
                    ),
                    (
                        "160 selection cases include only 40 no-slot cases. Selection "
                        "results are not independent generalization evidence."
                    ),
                    (
                        "478 comparison cases retain every failure; strict and symmetric "
                        "single-fence scoring are separate. Ten-thousand paired draws "
                        "within reference-intent strata, seed42."
                    ),
                    (
                        "The original prompt, decoder, evaluator, M13 release, M14 and "
                        "M17 evidence remain preserved. No official-test measurements."
                    ),
                    "MASSIVE 1.1: Amazon Science, CC BY 4.0. Source annotations remain unchanged.",
                ],
            }
        ]
    }
    preserve(nlu.ROOT / "src/project01/lab/m18.json", payload)
    return verification


if __name__ == "__main__":
    print(json.dumps(verify_and_build(), indent=2))
