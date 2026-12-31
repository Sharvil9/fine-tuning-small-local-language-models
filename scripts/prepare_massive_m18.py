#!/usr/bin/env python3
"""Freeze one authentic, unused extraction intervention and the M17 reserved cohorts."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from allocate_prompt_comparison import metadata
from freeze_massive_m13 import disjoint_pools, equivalent, proportional
from freeze_massive_pilot import audit_tokens, rank, read_rows
from run_massive_qlora import digest, persist, require

from project01 import intent_slots as nlu

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/massive-nlu-m18-20261229"
DATA = ROOT / "data/processed/massive-nlu-v1"
ALLOCATION = ROOT / "runs/m17-prompt-comparison/allocation"
ALLOCATION_SHA = "d3dedd3a3c50d57f53254cc77a68419b80c361aecbc097a2152ebc38152add1a"
EXCLUSIONS = ROOT / "configs/m18-training-exclusions.json"
COUNTS = (360, 960, 1080)
TEMPORAL = {"date", "time", "timeofday", "general_frequency", "time_zone"}


def bucket(row):
    return min(2, len(row["slots"]))


def features(row):
    slots = row["slots"]
    names = [s["name"] for s in slots]
    return {
        "temporal": bool(TEMPORAL & set(names)),
        "activity": "event_name" in names,
        "repeated": len(set(names)) < len(names),
        "long_span_proxy": any(len(s["value"].split()) >= 3 for s in slots),
    }


def priority(row, purpose):
    f = features(row)
    weight = 1 + f["repeated"] + 0.5 * f["temporal"] + 0.5 * f["activity"]
    weight += 0.25 * f["long_span_proxy"]
    # Fixed weighted sampling without replacement, no generated-model quality input.
    uniform = (int(rank(row["source_id"], purpose), 16) + 1) / (2**256 + 1)
    return -math.log(uniform) / weight, row["source_id"]


def select_training(pool):
    chosen = {}

    def add(row):
        chosen[row["source_id"]] = row

    for intent in sorted({r["intent"] for r in pool}):
        add(
            min((r for r in pool if r["intent"] == intent), key=lambda r: priority(r, "m18-intent"))
        )
    # Ensure at least three distinct source rows per available slot when possible.
    for label in sorted({s["name"] for r in pool for s in r["slots"]}):
        candidates = [r for r in pool if any(s["name"] == label for s in r["slots"])]
        wanted = min(3, len(candidates))
        present = sum(any(s["name"] == label for s in r["slots"]) for r in chosen.values())
        for row in sorted(candidates, key=lambda r: priority(r, "m18-slot-" + label)):
            if present >= wanted:
                break
            if row["source_id"] not in chosen:
                add(row)
                present += 1
    for kind, target in enumerate(COUNTS):
        available = [r for r in pool if bucket(r) == kind]
        intents = sorted({r["intent"] for r in available})
        existing = Counter(r["intent"] for r in chosen.values() if bucket(r) == kind)
        capacity = [sum(r["intent"] == i for r in available) - existing[i] for i in intents]
        remaining = target - sum(existing.values())
        require(remaining >= 0, "coverage seeds exceed the registered slot-count quota")
        shares = proportional(capacity, remaining)
        for intent, n in zip(intents, shares, strict=True):
            candidates = [
                r for r in available if r["intent"] == intent and r["source_id"] not in chosen
            ]
            for row in sorted(candidates, key=lambda r: priority(r, f"m18-fill-{kind}"))[:n]:
                add(row)
    result = sorted(chosen.values(), key=lambda r: rank(r["source_id"], "m18-train-order"))
    require(len(result) == sum(COUNTS), "training size differs")
    require(tuple(sum(bucket(r) == k for r in result) for k in range(3)) == COUNTS, "quota differs")
    require(max(Counter(r["intent"] for r in result).values()) <= 288, "intent exceeds 12% cap")
    return result


def build():
    require(digest(ALLOCATION / "manifest.json") == ALLOCATION_SHA, "M17 allocation changed")
    allocation = json.loads((ALLOCATION / "manifest.json").read_text())
    for name in ("train.jsonl", "valid.jsonl"):
        relative = str((DATA / name).relative_to(ROOT))
        require(
            digest(DATA / name) == allocation["source_sha256"][relative], "prepared source changed"
        )
    train, dev = (read_rows(DATA / name) for name in ("train.jsonl", "valid.jsonl"))
    by_id = {r["source_id"]: r for r in train + dev}
    optimized, evidence = [], {}
    for name, order_name in [
        ("massive-nlu-pilot-20261111/pilot", "train"),
        ("massive-nlu-pilot-20261111/smoke", "smoke"),
        ("massive-nlu-m13-20261117/training", "train"),
    ]:
        directory = ROOT / "runs" / name
        events = directory / "events.jsonl"
        updates = [e for e in read_rows(events) if e.get("stage") == "update"]
        order = read_rows(directory.parent / "frozen" / f"{order_name}.jsonl")
        ids = [e["source_id"] for e in updates]
        require(
            ids == [r["source_id"] for r in order[: len(ids)]], "historical consumed prefix differs"
        )
        require(len(ids) == len(set(ids)), "historical prefix repeats records")
        optimized.extend(ids)
        evidence[str(events.relative_to(ROOT))] = {"sha256": digest(events), "updates": len(ids)}
    require(len(optimized) == len(set(optimized)) == 2589, "optimized history differs")
    # M13 died between checkpoints. Its next unlogged update might have been in flight.
    prior_order = read_rows(ROOT / "runs/massive-nlu-m13-20261117/frozen/train.jsonl")
    ambiguous = prior_order[1621]["source_id"]
    excluded_ids = set(optimized) | {ambiguous}
    pool, _ = disjoint_pools(train, dev, [by_id[i] for i in excluded_ids])
    known = json.loads(EXCLUSIONS.read_text())["excluded_source_ids"]
    pool = [r for r in pool if r["source_id"] not in known]
    chosen = select_training(pool)
    require(not ({r["source_id"] for r in chosen} & excluded_ids), "consumed training reused")
    groups = {"train": chosen}
    for source, destination, n in [
        ("future-selection", "selection", 160),
        ("future-comparison", "comparison", 478),
    ]:
        path = ALLOCATION / f"{source}.jsonl"
        require(digest(path) == allocation["artifacts"][path.name], "reserved allocation changed")
        # Exact allocated membership/order. No comparison predictions or scores are read.
        reserved = read_rows(path)
        require(len(reserved) == n, "reserved cohort size differs")
        for row in reserved:
            require(
                all(row[k] == by_id[row["source_id"]][k] for k in ("utterance", "intent", "slots")),
                "reserved source changed",
            )
        groups[destination] = [by_id[r["source_id"]] for r in reserved]
    all_rows = [r for rows in groups.values() for r in rows]
    require(len({r["source_id"] for r in all_rows}) == len(all_rows), "cohort ID overlap")
    require(len({equivalent(r) for r in all_rows}) == len(all_rows), "equivalent cohort overlap")
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    for row in all_rows:
        require(
            row["messages"]
            == nlu.make_messages(
                row["utterance"], labels, {k: row[k] for k in ("intent", "slots")}
            ),
            "original prompt or human target differs",
        )
    summary = {
        "allocation_sha256": ALLOCATION_SHA,
        "optimized_records_excluded": len(optimized),
        "optimized_source_ids": optimized,
        "historical_update_evidence": evidence,
        "ambiguous_inflight_excluded": ambiguous,
        "known_quality_exclusions": known,
        "eligible_unused": metadata(pool),
        "distribution": {k: metadata(v) for k, v in groups.items()},
        "source_ids": {k: [r["source_id"] for r in v] for k, v in groups.items()},
        "features": {
            k: dict(Counter(f for r in v for f, yes in features(r).items() if yes))
            for k, v in groups.items()
        },
        "sampling": (
            "seed42 frozen hash order; 360/960/1080 slot quotas; all available intents and "
            "up to three distinct records per slot seeded, then proportional intent cells "
            "with bounded feature-weighted sampling; max intent 12%"
        ),
        "quality_scope": (
            "Source-aligned human targets, existing conflict/equivalence/cross-split "
            "exclusions, all recorded optimization and one ambiguous next record excluded, "
            "explicit quality exclusions and documented training-only spot review; "
            "not exhaustive semantic relabeling."
        ),
        "exclusion_config_sha256": digest(EXCLUSIONS),
    }
    # Source-only review: rare labels, repeated fields, temporal/activity and long spans.
    rare = {
        label for label, count in summary["distribution"]["train"]["slots"].items() if count <= 6
    }
    review = {r["source_id"]: r for r in chosen if any(s["name"] in rare for s in r["slots"])}
    for name in ("repeated", "temporal", "activity", "long_span_proxy"):
        for row in sorted(
            (r for r in chosen if features(r)[name]),
            key=lambda r: rank(r["source_id"], "m18-review-" + name),
        )[:8]:
            review[row["source_id"]] = row
    summary["training_spot_review"] = [
        {k: r[k] for k in ("source_id", "utterance", "intent", "slots")} for r in review.values()
    ]
    return groups, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    groups, summary = build()
    if not args.freeze:
        persist(RUN / "data-proposal.json", summary)
        print(
            json.dumps(
                {k: summary[k] for k in ("distribution", "features", "training_spot_review")},
                indent=2,
            )
        )
        return
    proposal = json.loads((RUN / "data-proposal.json").read_text())
    require(proposal == summary, "data proposal changed after review")
    review = json.loads((RUN / "training-review.json").read_text())
    require(
        review["proposal_sha256"] == digest(RUN / "data-proposal.json")
        and review["accepted_without_label_changes"],
        "training review is missing",
    )
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    audit = audit_tokens(groups, labels)
    require(
        max(audit["groups"][name]["full_max"] for name in ("train", "selection")) <= 704,
        "704 cap cannot preserve complete selected examples; stop",
    )
    audit["train_sequence_limit"] = 704
    output = RUN / "frozen"
    output.mkdir()
    artifacts = {}
    for name, group in groups.items():
        path = output / f"{name}.jsonl"
        with path.open("x") as stream:
            for row in group:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        artifacts[path.name] = digest(path)
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        nlu.MODEL_DIR, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True}
    )
    path = output / "comparison-prompts.jsonl"
    with path.open("x") as stream:
        for row in groups["comparison"]:
            stream.write(
                json.dumps(
                    {
                        "source_id": row["source_id"],
                        "prompt_token_ids": nlu.prompt_tokens(tokenizer, row["utterance"], labels),
                    }
                )
                + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())
    artifacts[path.name] = digest(path)
    manifest = {
        **summary,
        "token_audit": audit,
        "artifacts": artifacts,
        "training_review_sha256": digest(RUN / "training-review.json"),
        "official_test_accessed": False,
    }
    persist(output / "manifest.json", manifest)
    print(
        json.dumps(
            {"manifest_sha256": digest(output / "manifest.json"), "token_audit": audit}, indent=2
        )
    )


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    main()
