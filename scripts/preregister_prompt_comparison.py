#!/usr/bin/env python3
"""Seal the M17 comparison once, after development and before any comparison output."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from run_massive_qlora import digest, persist, require
from run_prompt_comparison import ROOT, RUN, make_plan, rows, write_rows

from project01 import intent_slots as nlu
from project01 import prompt_experiment as intervention


def main():
    require(not (RUN / "comparison").exists(), "comparison already registered; do not modify")
    selection = json.loads((RUN / "development/selection.json").read_text())
    prompt_path = ROOT / selection["selected_prompt_path"]
    require(
        selection["selected_prompt_sha256"] == digest(prompt_path),
        "development-selected formulation differs",
    )
    make_plan("comparison")
    directory = RUN / "comparison"
    draft = directory / "plan.json"
    os.link(draft, directory / "draft-plan.json")
    plan = json.loads(draft.read_text())
    cohort = rows(directory / "cases.jsonl")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    spec = intervention.load_spec(prompt_path)
    paths = []
    for kind in ["original", "enhanced"]:
        path = directory / f"{kind}-messages.jsonl"
        write_rows(
            path,
            [
                {
                    "source_id": r["source_id"],
                    "messages": intervention.messages(r["utterance"], kind, labels, spec),
                }
                for r in cohort
            ],
        )
        template = directory / f"{kind}-template.json"
        persist(template, intervention.messages("{{COMMAND}}", kind, labels, spec))
        paths.extend([path, template])
    registration = {
        "registered_utc": datetime.now(UTC).isoformat(),
        "purpose": "inference-only controlled test of existing adaptation "
        "versus stronger prompting",
        "allocation_manifest_sha256": digest(RUN / "allocation/manifest.json"),
        "cohort_sha256": digest(directory / "cases.jsonl"),
        "case_count": 400,
        "conditions": plan["conditions"],
        "model": plan["original_runtime_shared"]["model"],
        "generation": plan["generation"],
        "context_limit": plan["context_limit"],
        "completion_limit": 192,
        "truncation": False,
        "prompt_artifacts_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "selected_candidate": selection,
        "primary": "C versus B, normalized joint exact match",
        "secondary": ["C versus A", "B versus A", "D versus C", "D versus B"],
        "normalization": "unchanged symmetric nlu.score_predictions(diagnostic_fence=True), "
        "one complete JSON/untagged fence only; no content repair",
        "metrics": plan["metrics"],
        "denominator": plan["denominator"],
        "uncertainty": plan["bootstrap"],
        "success_criteria": plan["success_criteria"],
        "limitations": "One fixed enhanced formulation and six training demonstrations, not "
        "all possible prompting strategies. Internal dataset experiment, "
        "not an independent real-world benchmark.",
        "outcome_rule": "Report quality superiority only if all five primary criteria pass. "
        "Report operational cost and inconclusive or failed criteria separately.",
        "no_post_output_changes": True,
        "future_capacity": {"selection": 160, "comparison": 478},
    }
    registration_path = directory / "preregistration.json"
    persist(registration_path, registration)
    paths += [registration_path, Path(__file__), RUN / "development/selection.json"]
    plan["locked_sha256"].update({str(p.relative_to(ROOT)): digest(p) for p in paths})
    plan["preregistration_sha256"] = digest(registration_path)
    pending = directory / "sealed-plan.json"
    persist(pending, plan)
    os.replace(pending, draft)
    print(
        json.dumps(
            {
                "sealed_plan_sha256": digest(draft),
                "preregistration_sha256": digest(registration_path),
                "prompt_tokens": plan["prompt_tokens"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
