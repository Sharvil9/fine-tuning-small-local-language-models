#!/usr/bin/env python3
"""Verify complete M17 evidence offline and derive the recorded Lab snapshot."""

from __future__ import annotations

import json
import statistics

from run_massive_qlora import digest, persist, require
from run_prompt_comparison import ROOT, RUN, extra_metrics, rows
from score_massive_m13 import audited_scores

from project01 import intent_slots as nlu

OUTPUT = ROOT / "src/project01/lab/m17.json"
TITLES = {
    "A": "A · Base/original",
    "B": "B · Base/enhanced",
    "C": "C · M13/original",
    "D": "D · M13/enhanced",
}


def build():
    base = RUN / "comparison"
    registration = json.loads((ROOT / "evidence/m17-preregistration.json").read_text())
    expected = registration["sealed_plan_sha256"]
    require(digest(base / "plan.json") == expected, "sealed plan identity differs")
    plan = json.loads((base / "plan.json").read_text())
    for path, sha in plan["locked_sha256"].items():
        require(digest(ROOT / path) == sha, f"frozen source changed: {path}")
    result = json.loads((base / "result.json").read_text())
    require(
        result["plan_sha256"] == expected and result["case_count"] == 400, "result identity differs"
    )
    cohort = rows(base / "cases.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    predictions, condition_sources, costs = {}, {}, {}
    verified = 0
    rescored = {}
    for condition, title in TITLES.items():
        directory = base / condition
        summary = json.loads((directory / "summary.json").read_text())
        require(
            summary["status"] == "completed" and summary["case_count"] == 400,
            "condition incomplete",
        )
        require(
            summary["predictions_sha256"] == digest(directory / "predictions.jsonl"),
            "journal identity differs",
        )
        require(
            summary["adapter_tensors_verified"] == (112 if condition in "CD" else 0),
            "condition adapter proof differs",
        )
        predictions[condition] = rows(directory / "predictions.jsonl")
        prompt_kind = plan["conditions"][condition]["prompt"]
        vectors = rows(base / f"{prompt_kind}-vectors.jsonl")
        require(
            len(predictions[condition]) == len(cohort) == len(vectors) == 400, "denominator differs"
        )
        ledgers = {}
        for index, (record, row, vector) in enumerate(
            zip(predictions[condition], cohort, vectors, strict=True)
        ):
            atomic = directory / "cases" / f"{index:05}.json"
            require(json.loads(atomic.read_text()) == record, "atomic record differs from journal")
            require(
                record["source_id"] == row["source_id"] == vector["source_id"]
                and record["index"] == index
                and record["condition"] == condition
                and record["plan_sha256"] == expected
                and record["prompt_token_ids"] == vector["prompt_token_ids"],
                "input identity differs",
            )
            require(record["prompt_tokens"] + 192 <= 4096, "unexpected truncation/context issue")
            require(
                record["validation"]
                == nlu.inspect_response(
                    record["output"], row["utterance"], labels, record["finish_reason"]
                ),
                "stored validation differs",
            )
            attempt = record["attempt_id"]
            if attempt not in ledgers:
                events = directory / "attempts" / attempt / "events.jsonl"
                ledgers[attempt] = {
                    e["index"]: e["sha256"]
                    for line in events.read_text().splitlines()
                    if (e := json.loads(line)).get("stage") == "case_saved"
                }
            require(ledgers[attempt][index] == digest(atomic), "atomic record event hash differs")
            verified += 1
        rescored[condition] = {}
        for mode, diagnostic in [("strict", False), ("normalized", True)]:
            reproduced = audited_scores(
                cohort, predictions[condition], labels, diagnostic_fence=diagnostic
            )
            reproduced["metrics"].update(extra_metrics(cohort, reproduced["cases"]))
            require(reproduced == result["conditions"][condition][mode], "offline scores differ")
            rescored[condition][mode] = reproduced
        p = predictions[condition]
        costs[title] = {
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in p),
            "mean_output_tokens": statistics.mean(r.get("generation_tokens", 0) for r in p),
            "median_generation_seconds": statistics.median(r["elapsed_seconds"] for r in p),
            "peak_mlx_bytes": max(r["peak_mlx_bytes"] for r in p),
        }
        condition_sources[str((directory / "predictions.jsonl").relative_to(ROOT))] = digest(
            directory / "predictions.jsonl"
        )
    primary = nlu._paired_joint(
        cohort, rescored["B"]["normalized"]["cases"], rescored["C"]["normalized"]["cases"]
    )
    saved_primary = result["effects"]["primary_C_vs_B"]["normalized"]
    require(all(saved_primary[k] == v for k, v in primary.items()), "primary interval differs")
    verification = {
        "plan_sha256": expected,
        "all_1600_atomic_and_journal_records_verified": verified == 1600,
        "all_eight_score_sets_reproduced": True,
        "primary_10000_draw_interval_reproduced": True,
        "all_full_prompts_fit_with_completion_budget": True,
        "journal_sha256": condition_sources,
        "result_sha256": digest(base / "result.json"),
    }
    verify_path = base / "offline-verification.json"
    if verify_path.exists():
        require(json.loads(verify_path.read_text()) == verification, "verification record differs")
    else:
        persist(verify_path, verification)
    examples, seen = [], set()
    b_cases, c_cases = (result["conditions"][key]["normalized"]["cases"] for key in ["B", "C"])
    for index, (b, c) in enumerate(zip(b_cases, c_cases, strict=True)):
        outcome = b["joint_exact"], c["joint_exact"]
        if outcome in seen:
            continue
        seen.add(outcome)
        row = cohort[index]
        examples.append(
            {
                "source_id": row["source_id"],
                "text": row["utterance"],
                "kind": {
                    (False, True): "C correction over B",
                    (True, False): "C regression from B",
                    (True, True): "Both match",
                    (False, False): "Both differ",
                }[outcome],
                "reference": {k: row[k] for k in ["intent", "slots"]},
                "left_label": "Recorded B · pretrained/enhanced",
                "right_label": "Recorded C · M13/original",
                "base_raw": predictions["B"][index]["output"],
                "adapted_raw": predictions["C"][index]["output"],
            }
        )
    passed = sum(result["primary_gates"].values())
    observed = result["primary_observed"]
    decision = (
        f"Primary C versus B: {observed['normalized_joint_gain_pp']:+.2f} pp normalized "
        f"joint gain; {passed}/5 preregistered criteria passed. "
        + (
            "Quality superiority established under this design."
            if result["primary_superiority_established"]
            else "Quality superiority was not established under all registered criteria."
        )
    )
    paired = {
        key: {
            **value["normalized"],
            "label": ("PRIMARY " if key.startswith("primary") else "Secondary ")
            + value["candidate"]
            + " versus "
            + value["reference"]
            + " · normalized",
        }
        for key, value in result["effects"].items()
    }
    sources = {
        str((base / "plan.json").relative_to(ROOT)): expected,
        str((base / "result.json").relative_to(ROOT)): digest(base / "result.json"),
        str((base / "preregistration.json").relative_to(ROOT)): digest(
            base / "preregistration.json"
        ),
        **condition_sources,
    }
    payload = {
        "experiments": [
            {
                "id": "m17",
                "title": "M17 · Adaptation versus prompting",
                "registered": registration["registered_utc"][:10],
                "recorded": True,
                "case_count": 400,
                "normalized": True,
                "decision": decision,
                "conditions": {
                    title: {
                        k: result["conditions"][condition]["normalized"][k]
                        for k in ["metrics", "by_slot_count"]
                    }
                    for condition, title in TITLES.items()
                },
                "strict_conditions": {
                    title: {
                        k: result["conditions"][condition]["strict"][k]
                        for k in ["metrics", "by_slot_count"]
                    }
                    for condition, title in TITLES.items()
                },
                "extra_metrics": [
                    ["Intent macro-F1", "intent_macro_f1"],
                    ["Slot precision", "slot_precision"],
                    ["Slot recall", "slot_recall"],
                    ["Exact slot multiset", "exact_slot_multiset_accuracy"],
                    ["Joint on slot-bearing commands", "nonempty_reference_joint_accuracy"],
                ],
                "paired": paired,
                "cost": costs,
                "examples": examples,
                "example_selection": (
                    "First case per paired B/C normalized outcome in frozen order; illustrative."
                ),
                "sources_sha256": sources,
                "limitations": [
                    (
                        "400 internal development commands, 49 reference-present "
                        "intents; not official test or a real-world benchmark."
                    ),
                    (
                        "Two enhanced formulations were considered on the same 12 "
                        "prompt-development commands. This does not cover all "
                        "prompting strategies."
                    ),
                    (
                        "Enhanced v2 adds exactly 1,527 prompt tokens. All conditions "
                        "use the same decoding, 192 completion tokens and a "
                        "4,096-token guard, without truncation."
                    ),
                    (
                        "Strict and symmetric single-fence scoring are separate; "
                        "failures stay in every denominator."
                    ),
                    (
                        "Paired intervals: 10,000 draws within reference-intent "
                        "strata, seed 42; all equivalence groups singleton."
                    ),
                    (
                        "Future cohorts remain unconsumed: 160 checkpoint-selection "
                        "and 478 comparison commands."
                    ),
                    (
                        "No training, release-model change or official-test "
                        "regeneration occurred. M14 is preserved separately."
                    ),
                    "MASSIVE 1.1: Amazon Science, CC BY 4.0; original source annotations retained.",
                ],
            }
        ]
    }
    return payload


def main():
    payload = build()
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists():
        require(OUTPUT.read_text() == text, "recorded snapshot differs; do not silently overwrite")
    else:
        with OUTPUT.open("x") as stream:
            stream.write(text)
    print("M17 verified offline and recorded snapshot preserved: " + str(OUTPUT))


if __name__ == "__main__":
    main()
