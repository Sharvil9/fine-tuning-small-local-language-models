#!/usr/bin/env python3
"""Freeze the remaining development capacity once for the bounded M17 experiment."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from freeze_massive_m13 import equivalent, proportional
from freeze_massive_pilot import coverage, deduplicate, rank, read_rows, sha

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/m17-prompt-comparison"
DATA = ROOT / "data/processed/massive-nlu-v1"


def metadata(rows):
    result = coverage(rows)
    result["slot_buckets"] = dict(Counter(str(min(2, len(r["slots"]))) for r in rows))
    result["temporal_rows"] = sum(
        any(
            s["name"] in {"date", "time", "timeofday", "general_frequency", "time_zone"}
            for s in r["slots"]
        )
        for r in rows
    )
    result["repeated_label_rows"] = sum(
        len({s["name"] for s in r["slots"]}) < len(r["slots"]) for r in rows
    )
    return result


def select(rows, n, purpose, quotas=None):
    """Singleton equivalence groups; proportional intent strata within slot quotas."""
    sizes = [sum(min(2, len(r["slots"])) == i for r in rows) for i in range(3)]
    quotas = quotas or proportional(sizes, n)
    selected = []
    for bucket, quota in enumerate(quotas):
        groups = defaultdict(list)
        for row in rows:
            if min(2, len(row["slots"])) == bucket:
                groups[row["intent"]].append(row)
        intents = sorted(groups)
        shares = proportional([len(groups[label]) for label in intents], quota)
        for intent, count in zip(intents, shares, strict=True):
            selected.extend(
                sorted(
                    groups[intent], key=lambda r: rank(r["source_id"], purpose + ":" + str(bucket))
                )[:count]
            )
    assert len(selected) == n
    return sorted(selected, key=lambda r: rank(r["source_id"], purpose + ":order"))


def main():
    destination = RUN / "allocation"
    if destination.exists():
        raise FileExistsError("allocation exists; verify it, never silently reallocate")
    train, dev = (read_rows(DATA / f"{name}.jsonl") for name in ("train", "valid"))
    sources = {
        str((DATA / f"{name}.jsonl").relative_to(ROOT)): sha(DATA / f"{name}.jsonl")
        for name in ("train", "valid")
    }
    exposed = []
    for folder in ("massive-nlu-pilot-20261111", "massive-nlu-m13-20261117"):
        base = ROOT / "runs" / folder / "frozen"
        manifest = json.loads((base / "manifest.json").read_text())
        sources[str((base / "manifest.json").relative_to(ROOT))] = sha(base / "manifest.json")
        for name, digest in manifest["artifacts"].items():
            assert sha(base / name) == digest
            exposed.extend(read_rows(base / name))
            sources[str((base / name).relative_to(ROOT))] = digest
    catalog_path = RUN / "official-test-equivalence-exclusions.json"
    catalog = json.loads(catalog_path.read_text())
    known = json.loads((RUN / "exposure-reconstruction.json").read_text())
    sources[str(catalog_path.relative_to(ROOT))] = sha(catalog_path)
    _, eligible_dev, exclusions = deduplicate(train, dev)
    exposed_keys = {equivalent(row) for row in exposed + train}
    dev_counts = Counter(equivalent(row) for row in eligible_dev)
    candidates = [
        r
        for r in eligible_dev
        if equivalent(r) not in exposed_keys and dev_counts[equivalent(r)] == 1
    ]
    test_keys = set(catalog["equivalence_sha256"])
    free_keys = {equivalent({"utterance": s}) for s in known["freeform_utterances"]}
    candidates = [
        r
        for r in candidates
        if hashlib.sha256(equivalent(r).encode()).hexdigest() not in test_keys
        and equivalent(r) not in free_keys
    ]
    assert len(candidates) == 1138
    assert len({equivalent(r) for r in candidates}) == len(candidates)
    comparison = select(candidates, 400, "m17-comparison")
    used = {r["source_id"] for r in comparison}
    remaining = [r for r in candidates if r["source_id"] not in used]
    development = select(remaining, 100, "m17-prompt-development")
    used |= {r["source_id"] for r in development}
    remaining = [r for r in candidates if r["source_id"] not in used]
    selection = select(remaining, 160, "m17-future-selection", [40, 60, 60])
    used |= {r["source_id"] for r in selection}
    reserved = sorted(
        (r for r in candidates if r["source_id"] not in used),
        key=lambda r: rank(r["source_id"], "m17-reserve"),
    )
    groups = {
        "prompt-development": development,
        "future-selection": selection,
        "comparison": comparison,
        "future-comparison": reserved,
    }
    all_ids = [r["source_id"] for group in groups.values() for r in group]
    assert len(set(all_ids)) == 1138 and len(reserved) == 478
    destination.mkdir()
    artifacts = {}
    for name, rows in groups.items():
        path = destination / f"{name}.jsonl"
        with path.open("x") as stream:
            for row in rows:
                # No prior generated prompt is needed in the new allocation.
                stream.write(
                    json.dumps(
                        {
                            k: row[k]
                            for k in ("source_id", "utterance", "intent", "slots", "partition")
                            if k in row
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
        artifacts[path.name] = sha(path)
    manifest = {
        "seed": 42,
        "eligible_count": 1138,
        "source_sha256": sources,
        "exposed_development_ids": sorted(
            {r["source_id"] for r in exposed} & {r["source_id"] for r in dev}
        ),
        "excluded_original_dev": exclusions["dev"],
        "official_test_equivalent_exclusions": catalog["excluded_development_ids"],
        "additional_freeform_exclusions": known["freeform_equivalent_exclusions"],
        "equivalence": "unchanged freeze_massive_m13.equivalent; all retained groups singleton",
        "sampling": "group-aware proportional slot-count quotas, then largest-remainder intent "
        "allocation within bucket, seed-42 hash order; future selection 40/60/60 slots",
        "eligible_distribution": metadata(candidates),
        "groups": {
            name: {"source_ids": [r["source_id"] for r in rows], "distribution": metadata(rows)}
            for name, rows in groups.items()
        },
        "artifacts": artifacts,
        "restriction": "Future-selection and future-comparison content is not used in M17 "
        "prompt development, generation or scoring after this allocation.",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "manifest_sha256": sha(destination / "manifest.json"),
                "groups": {k: v["distribution"] for k, v in manifest["groups"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
