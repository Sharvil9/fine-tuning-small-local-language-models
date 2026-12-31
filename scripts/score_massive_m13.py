#!/usr/bin/env python3
"""Compare two adapters with the unchanged M12 scoring functions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from run_massive_qlora import M12_ADAPTER_SHA, digest, persist, require

from project01.intent_slots import (
    _base_config,
    _paired_joint,
    _read_benchmark,
    load_cohort,
    load_labels,
    score_predictions,
)

LABELS = Path("data/processed/massive-nlu-v1/labels.json")
TARGETS = {
    "joint_exact_delta_pp": 8,
    "paired_interval_lower_pp_strictly_above": 0,
    "multi_slot_joint_exact_delta_pp": 10,
    "slot_f1_delta_pp": 8,
    "intent_accuracy_delta_pp": -2,
    "validator_acceptance_pct": 97,
}


def slot_diagnostics(rows, cases):
    counts = Counter(
        wrong_type_same_value=0,
        boundary_containment_same_type=0,
        unpaired_missing=0,
        unpaired_extra=0,
        repeated_label_cases=0,
        repeated_label_mismatch_cases=0,
        repeated_label_count_mismatch_cases=0,
    )
    for gold, case in zip(rows, cases, strict=True):
        expected = Counter((s["name"], s["value"]) for s in gold["slots"])
        actual = Counter((s["name"], s["value"]) for s in (case["parsed"] or {}).get("slots", []))
        missing, extra = expected - actual, actual - expected
        rules = (
            ("wrong_type_same_value", lambda a, b: a[0] != b[0] and a[1] == b[1]),
            (
                "boundary_containment_same_type",
                lambda a, b: a[0] == b[0] and (a[1] in b[1] or b[1] in a[1]),
            ),
        )
        for label, corresponds in rules:
            for expected_slot in sorted(missing.elements()):
                candidates = sorted(s for s in extra if extra[s] and corresponds(expected_slot, s))
                if candidates:
                    missing[expected_slot] -= 1
                    extra[candidates[0]] -= 1
                    counts[label] += 1
        counts["unpaired_missing"] += sum(missing.values())
        counts["unpaired_extra"] += sum(extra.values())
        gold_names = Counter(name for name, _ in expected.elements())
        pred_names = Counter(name for name, _ in actual.elements())
        repeated = {label for label, count in gold_names.items() if count > 1}
        counts["repeated_label_cases"] += bool(repeated)
        counts["repeated_label_count_mismatch_cases"] += any(
            gold_names[name] != pred_names[name] for name in repeated
        )
        counts["repeated_label_mismatch_cases"] += any(
            name in repeated for name, _ in (expected - actual) + (actual - expected)
        )
    return dict(counts)


def slot_groups(rows, cases):
    results = {}
    for minimum, label in enumerate(("no_slot", "single_slot", "multi_slot")):
        subset = [
            case["joint_exact"]
            for row, case in zip(rows, cases, strict=True)
            if min(2, len(row["slots"])) == minimum
        ]
        results[label] = {
            "case_count": len(subset),
            "joint_exact_count": sum(subset),
            "joint_exact": sum(subset) / len(subset) if subset else None,
        }
    return results


def gates(reference, candidate, paired):
    ref, new = reference["metrics"], candidate["metrics"]
    observed = {
        "joint_exact_delta_pp": paired["delta_pp"],
        "paired_interval_lower_pp_strictly_above": paired["ci95_pp"][0],
        "multi_slot_joint_exact_delta_pp": 100
        * (
            candidate["by_slot_count"]["multi_slot"]["joint_exact"]
            - reference["by_slot_count"]["multi_slot"]["joint_exact"]
        ),
        "slot_f1_delta_pp": 100 * (new["slot_f1"] - ref["slot_f1"]),
        "intent_accuracy_delta_pp": 100 * (new["intent_accuracy"] - ref["intent_accuracy"]),
        "validator_acceptance_pct": 100 * new["valid_rate"],
    }
    return {
        name: {
            "threshold": threshold,
            "comparison": ">" if name == "paired_interval_lower_pp_strictly_above" else ">=",
            "observed": observed[name],
            "passed": (
                observed[name] > threshold
                if name == "paired_interval_lower_pp_strictly_above"
                else observed[name] >= threshold - 1e-12
            ),
        }
        for name, threshold in TARGETS.items()
    }


def audited_scores(rows, predictions, labels, diagnostic_fence=False):
    metrics, cases = score_predictions(rows, predictions, labels, diagnostic_fence=diagnostic_fence)
    return {
        "metrics": metrics,
        "by_slot_count": slot_groups(rows, cases),
        "slot_diagnostics": slot_diagnostics(rows, cases),
        "cases": cases,
    }


def compare(cohort, reference, candidate=None, selected=None):
    labels = load_labels(LABELS)
    rows = load_cohort(cohort, labels)
    shared = {**_base_config(LABELS), "cohort_sha256": digest(cohort)}
    ref_rows, ref_run = _read_benchmark(reference, rows, shared, adapted=True)
    require(
        ref_run["config"]["adapter"]["weights_sha256"] == M12_ADAPTER_SHA
        and ref_run["summary"]["adapter_tensors_verified"] == 112,
        "reference is not verified M12 step 960",
    )
    ref_strict = audited_scores(rows, ref_rows, labels)
    ref_fence = audited_scores(rows, ref_rows, labels, diagnostic_fence=True)
    report = {
        "reference_run": ref_run,
        "reference": ref_strict,
        "single_fence_diagnostic": {"reference": ref_fence},
        "targets": TARGETS,
        "scoring": "M12 exact raw JSON; optional single complete fence is diagnostic only",
        "slot_diagnostics_method": "match exact occurrences first, then same-value wrong type, "
        "then same-type containing value boundary; diagnostic only",
    }
    if candidate is None:
        return report
    new_rows, new_run = _read_benchmark(candidate, rows, shared, adapted=True)
    require(
        new_run["config"]["adapter"]["weights_sha256"] == selected["adapter_sha256"]
        and new_run["config"]["adapter"]["config_sha256"] == selected["adapter_config_sha256"]
        and new_run["summary"]["adapter_tensors_verified"] == 112,
        "candidate is not the verified selected M13 adapter",
    )
    require(
        all(
            a["prompt_token_ids"] == b["prompt_token_ids"]
            for a, b in zip(ref_rows, new_rows, strict=True)
        ),
        "prompt tokens differ between adapters",
    )
    new_strict = audited_scores(rows, new_rows, labels)
    new_fence = audited_scores(rows, new_rows, labels, diagnostic_fence=True)
    paired = _paired_joint(rows, ref_strict["cases"], new_strict["cases"])
    outcomes = gates(ref_strict, new_strict, paired)
    report.update(
        candidate=new_strict,
        candidate_run=new_run,
        selected_checkpoint=selected,
        paired_joint_exact=paired,
        development_targets=outcomes,
        all_targets_passed=all(result["passed"] for result in outcomes.values()),
    )
    report["single_fence_diagnostic"].update(
        candidate=new_fence,
        paired_joint_exact=_paired_joint(rows, ref_fence["cases"], new_fence["cases"]),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--selected", type=Path, help="selected checkpoint JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.selected) != bool(args.candidate):
        parser.error("a candidate and selected checkpoint must be supplied together")
    selected = json.loads(args.selected.read_text()) if args.selected else None
    result = compare(args.cohort, args.reference, args.candidate, selected)
    persist(args.output, result)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest(args.output),
                "reference": result["reference"]["metrics"],
                "development_targets": result.get("development_targets"),
            }
        )
    )


if __name__ == "__main__":
    main()
