#!/usr/bin/env python3
"""Derive a compact recorded-only M14 view; never run inference or change scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "runs/massive-nlu-final-20261119/"
SOURCES = {
    RUN + "manifest.json": "7b11c19bbaf6a369f34740dd3a34243d25903db510bebfc38d2b59e8a0bae029",
    RUN + "result.json": "88e0b4ef161cfe28acef734e600f48ae97687ea89113eb3af6bec9de5162b96a",
    RUN
    + "base/predictions.jsonl": "20bf229c46566913018750990b6c46f093f390162b2ebac743ab51526b819cab",
    RUN + "adapted/predictions.jsonl": (
        "b13c0a1ccb3929205c8b7fd2cc1037d27132f67db21ce3d2b6d08713ce0056fc"
    ),
    RUN + "frozen/cases.jsonl": "80ada7f17002c3d1c405c789b6d8feb2e3b9aebe27565372e40e8615e747e48e",
}
OUTPUT = ROOT / "src/project01/lab/m14.json"


def build() -> dict:
    for name, expected in SOURCES.items():
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"historical source identity mismatch: {name}")
    result = json.loads((ROOT / (RUN + "result.json")).read_text())
    rows = {
        r["source_id"]: r for r in map(json.loads, (ROOT / (RUN + "frozen/cases.jsonl")).open())
    }
    predictions = {
        condition: {
            r["source_id"]: r
            for r in map(json.loads, (ROOT / (RUN + condition + "/predictions.jsonl")).open())
        }
        for condition in ("base", "adapted")
    }
    examples, seen = [], set()
    left = result["base"]["single_fence_diagnostic"]["cases"]
    right = result["adapted"]["single_fence_diagnostic"]["cases"]
    for a, b in zip(left, right, strict=True):
        assert a["source_id"] == b["source_id"]
        outcome = (a["joint_exact"], b["joint_exact"])
        if outcome in seen:
            continue
        seen.add(outcome)
        case_id = a["source_id"]
        row = rows[case_id]
        examples.append(
            {
                "source_id": case_id,
                "kind": {
                    (False, True): "Correction",
                    (True, False): "Regression",
                    (True, True): "Both match",
                    (False, False): "Both differ",
                }[outcome],
                "text": row["utterance"],
                "reference": {k: row[k] for k in ("intent", "slots")},
                "base_raw": predictions["base"][case_id]["output"],
                "adapted_raw": predictions["adapted"][case_id]["output"],
                "base_matches": a["joint_exact"],
                "adapted_matches": b["joint_exact"],
            }
        )
    return {
        "experiments": [
            {
                "id": "m14",
                "title": "M14 · English MASSIVE 1.1",
                "recorded": True,
                "completed": "2026-11-20",
                "case_count": 2974,
                "sources_sha256": SOURCES,
                "scoring": result["scoring"],
                "conditions": {
                    title: {
                        "metrics": result[condition][mode]["metrics"],
                        "by_slot_count": result[condition][mode]["by_slot_count"],
                    }
                    for title, condition, mode in (
                        ("Pretrained · strict", "base", "strict"),
                        ("Pretrained · single-fence", "base", "single_fence_diagnostic"),
                        ("M13 · strict", "adapted", "strict"),
                    )
                },
                "paired": {
                    "strict": result["paired_joint_exact"],
                    "single_fence": result["single_fence_paired_joint_exact"],
                },
                "examples": examples,
                "example_selection": (
                    "First case in original order per diagnostic paired outcome; illustrative."
                ),
                "limitations": [
                    (
                        "Recorded official-test results, not live inference. Final "
                        "evaluation is closed."
                    ),
                    (
                        "3 test texts exactly overlap selected training history; 4 after "
                        "punctuation normalization. All rows retained."
                    ),
                    (
                        "Invalid predictions remain in the 2,974-case denominator. No "
                        "official leaderboard equivalence."
                    ),
                    (
                        "M13 stopped at 1,621 updates; selected saved adapter contains "
                        "1,440 additional updates after M12's 960."
                    ),
                    (
                        "MASSIVE lacks a dedicated timer intent and unsupported-input "
                        "class. Valid JSON does not establish semantics."
                    ),
                    (
                        "Unparseable output predicts no slots; missing slots count, "
                        "extra slots inside unparsed text remain unobservable."
                    ),
                    (
                        "Bootstrap: 10,000 paired case resamples within 59 "
                        "reference-intent strata, seed 42; this corpus design only."
                    ),
                    (
                        "MASSIVE 1.1: Amazon Science, CC BY 4.0. Illustrative records "
                        "retain source IDs and annotations."
                    ),
                ],
            }
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if OUTPUT.read_text() != payload:
            raise ValueError("compact summary differs from preserved sources")
        print("M14 compact summary matches all five pinned sources")
    else:
        OUTPUT.parent.mkdir(exist_ok=True)
        with OUTPUT.open("x") as stream:
            stream.write(payload)
        print(OUTPUT)


if __name__ == "__main__":
    main()
