#!/usr/bin/env python3
"""Freeze unused MASSIVE train records and fresh development data for M13."""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from freeze_massive_pilot import (
    DATA,
    audit_tokens,
    coverage,
    deduplicate,
    key,
    rank,
    read_rows,
    sha,
    stratified,
)
from freeze_massive_pilot import (
    RUN as M12,
)

RUN = M12.parent / "massive-nlu-m13-20261117"
SEED = 42
TRAIN_COUNTS = (650, 910, 840)
PROBE_COUNTS = (23, 27, 30)
PAIR_COUNT = 500
M12_FREEZE = "4dfbcdbc84925f65fc77fdce226068de6f2b5214813c932edf7253381bcb7819"


def equivalent(row):
    # Collapse variants that only differ in case, spacing, or punctuation.
    return re.sub(r"[^\w]+", " ", key(row).replace("’", "'")).strip()


def disjoint_pools(train, dev, exposed):
    train_eligible, dev_eligible, _ = deduplicate(train, dev)
    exposed_keys = {equivalent(r) for r in exposed}
    shared_keys = {equivalent(r) for r in train} & {equivalent(r) for r in dev}
    results = []
    for rows in (train_eligible, dev_eligible):
        groups = defaultdict(list)
        for row in rows:
            groups[equivalent(row)].append(row)
        results.append(
            [
                entries[0]
                for name, entries in groups.items()
                if name not in exposed_keys and name not in shared_keys and len(entries) == 1
            ]
        )
    return results


def bucket(row):
    return min(2, len(row["slots"]))


def buckets(rows):
    return [[row for row in rows if bucket(row) == kind] for kind in range(3)]


def proportional(counts, n):
    if sum(counts) < n:
        raise ValueError("too few eligible development cases")
    total = sum(counts)
    slots = [n * count // total for count in counts]
    order = sorted(range(len(counts)), key=lambda i: (-(n * counts[i] % total), i))
    for i in order[: n - sum(slots)]:
        slots[i] += 1
    return slots


def training_rows(rows, counts=TRAIN_COUNTS):
    """Cover all available intents and slot types, then sample within each quota."""
    chosen = {}
    for intent in sorted({r["intent"] for r in rows}):
        row = min(
            (r for r in rows if r["intent"] == intent),
            key=lambda r: rank(r["source_id"], "m13-train-intent"),
        )
        chosen[row["source_id"]] = row
    desired = set(coverage(rows)["slots"])
    for label in sorted(desired - set(coverage(chosen.values())["slots"])):
        if label in coverage(chosen.values())["slots"]:
            continue
        row = min(
            (r for r in rows if any(s["name"] == label for s in r["slots"])),
            key=lambda r: rank(r["source_id"], f"m13-train-{label}"),
        )
        chosen[row["source_id"]] = row
    result = list(chosen.values())
    for kind, (available, target) in enumerate(zip(buckets(rows), counts, strict=True)):
        already = sum(bucket(r) == kind for r in result)
        if already > target:
            raise ValueError(f"coverage requirements exceed slot-count quota {kind}")
        remainder = [r for r in available if r["source_id"] not in chosen]
        if len(remainder) < target - already:
            raise ValueError(f"insufficient unused training data for quota {kind}")
        result.extend(
            sorted(remainder, key=lambda r: rank(r["source_id"], "m13-train-fill"))[
                : target - already
            ]
        )
    random.Random(SEED).shuffle(result)
    return result


def select_groups(train, dev):
    dev_buckets = buckets(dev)
    quotas = proportional([len(rows) for rows in dev_buckets], PAIR_COUNT)
    paired = [
        row
        for rows, quota in zip(dev_buckets, quotas, strict=True)
        for row in sorted(rows, key=lambda r: rank(r["source_id"], "m13-paired"))[:quota]
    ]
    reference_ids = {r["source_id"] for r in paired}
    remaining = [r for r in dev if r["source_id"] not in reference_ids]
    probes = [
        row
        for kind, (rows, quota) in enumerate(zip(buckets(remaining), PROBE_COUNTS, strict=True))
        for row in stratified(rows, quota, f"m13-probes-{kind}")
    ]
    paired.sort(key=lambda r: rank(r["source_id"], "m13-paired-order"))
    probes.sort(key=lambda r: rank(r["source_id"], "m13-probe-order"))
    return {"train": training_rows(train), "valid-probes": probes, "dev-paired": paired}


def main():
    output = RUN / "frozen"
    if output.exists():
        raise FileExistsError(output)
    previous = M12 / "frozen"
    manifest_path = previous / "manifest.json"
    if sha(manifest_path) != M12_FREEZE:
        raise ValueError("M12 freeze differs from the verified reference")
    old = json.loads(manifest_path.read_text())
    exposed = []
    for name, digest in old["artifacts"].items():
        path = previous / name
        if sha(path) != digest:
            raise ValueError(f"M12 exposure data changed: {path}")
        exposed.extend(read_rows(path))
    for name, digest in old["source_sha256"].items():
        if sha(Path(__file__).resolve().parents[1] / name) != digest:
            raise ValueError(f"MASSIVE source data changed: {name}")
    train, dev = disjoint_pools(
        read_rows(DATA / "train.jsonl"), read_rows(DATA / "valid.jsonl"), exposed
    )
    groups = select_groups(train, dev)
    all_rows = [row for rows in groups.values() for row in rows]
    if (
        len({r["source_id"] for r in all_rows}) != len(all_rows)
        or len({equivalent(r) for r in all_rows}) != len(all_rows)
        or {equivalent(r) for r in all_rows} & {equivalent(r) for r in exposed}
    ):
        raise ValueError("selected records overlap within M13 or with previous exposure")
    labels = json.loads((DATA / "labels.json").read_text())
    token_audit = audit_tokens(groups, labels)
    if token_audit["chat_template_sha256"] != old["token_audit"]["chat_template_sha256"]:
        raise ValueError("chat template differs from M12")
    max_training_tokens = max(
        token_audit["groups"][g]["full_max"] for g in ("train", "valid-probes")
    )
    token_audit["train_sequence_limit"] = max(704, 32 * ((max_training_tokens + 31) // 32))

    output.mkdir(parents=True)
    artifacts = {}
    for name, rows in groups.items():
        path = output / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        artifacts[path.name] = sha(path)
    manifest = {
        "seed": SEED,
        "m12_freeze_sha256": M12_FREEZE,
        "source_sha256": old["source_sha256"],
        "artifacts": artifacts,
        "sampling": {
            "excluded": "M12 train/smoke/loss/comparison exposure, M12 duplicate rules, "
            "conservative punctuation/case/whitespace equivalence and cross-split variants",
            "train": "all available intents/slot types then seeded hash-ranked slot-count quotas; "
            "seeded shuffle of selected rows",
            "dev_paired": "proportional slot-count quotas, seeded hash rank within each bucket",
            "valid_probes": "disjoint slot-count quotas, round-robin over intent within bucket",
        },
        "eligible": {"train": coverage(train), "dev": coverage(dev)},
        "coverage": {name: coverage(rows) for name, rows in groups.items()},
        "source_ids": {name: [r["source_id"] for r in rows] for name, rows in groups.items()},
        "M12_reused_examples": 0,
        "repeated_examples": 0,
        "token_audit": token_audit,
        "test_accessed": False,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(
        json.dumps({"manifest_sha256": sha(output / "manifest.json"), "token_audit": token_audit})
    )


if __name__ == "__main__":
    main()
