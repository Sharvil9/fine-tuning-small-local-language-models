#!/usr/bin/env python3
"""Select and token-audit the single MASSIVE English development pilot."""

from __future__ import annotations

import hashlib
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

from project01.intent_slots import make_messages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/massive-nlu-v1"
RUN = ROOT / "runs/massive-nlu-pilot-20261111"
MODEL = ROOT / "models/gemma-3-text-4b-it-4bit"
PILOT_COUNT = 960
PAIR_COUNT = 240
SMOKE_COUNT = 8
SEED = 42
MAX_NEW_TOKENS = 192


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rank(key, purpose):
    return hashlib.sha256(f"{SEED}:{purpose}:{key}".encode()).hexdigest()


def key(row):
    return " ".join(unicodedata.normalize("NFC", row["utterance"]).casefold().split())


def target(row):
    return row["intent"], tuple(sorted((s["name"], s["value"]) for s in row["slots"]))


def deduplicate(train, dev):
    grouped = []
    for rows in (train, dev):
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        grouped.append(groups)
    overlap = grouped[0].keys() & grouped[1].keys()
    outcomes = []
    report = {}
    for split, groups in zip(("train", "dev"), grouped, strict=True):
        reasons = defaultdict(list)
        keep = []
        for name, rows in groups.items():
            ordered = sorted(rows, key=lambda r: rank(r["source_id"], "duplicate"))
            if name in overlap:
                reasons["cross_split_utterance"].extend(r["source_id"] for r in ordered)
            elif len({target(r) for r in ordered}) > 1:
                reasons["conflicting_target"].extend(r["source_id"] for r in ordered)
            else:
                eligible = [r for r in ordered if r["eligible_for_pilot"]]
                reasons["preparation_ineligible"].extend(
                    r["source_id"] for r in ordered if not r["eligible_for_pilot"]
                )
                if eligible:
                    keep.append(eligible[0])
                    reasons["same_target_duplicate"].extend(r["source_id"] for r in eligible[1:])
        outcomes.append(keep)
        report[split] = {
            "input": sum(map(len, groups.values())),
            "eligible": len(keep),
            "excluded_ids_by_reason": {k: sorted(v) for k, v in reasons.items()},
        }
    return *outcomes, report


def stratified(rows, n, purpose):
    """Round-robin over intent, then 0, 1, or 2+ slots within each intent."""
    buckets = defaultdict(lambda: defaultdict(deque))
    for row in sorted(rows, key=lambda r: rank(r["source_id"], purpose)):
        buckets[row["intent"]][min(2, len(row["slots"]))].append(row)
    cycles = {}
    for intent, bins in buckets.items():
        order = sorted(bins, key=lambda b: rank(f"{intent}:{b}", purpose))
        cycles[intent] = deque(order)
    order = sorted(buckets, key=lambda intent: rank(intent, purpose))
    result = []
    while len(result) < n:
        before = len(result)
        for intent in order:
            cycle = cycles[intent]
            if not cycle:
                continue
            bucket = cycle.popleft()
            result.append(buckets[intent][bucket].popleft())
            if buckets[intent][bucket]:
                cycle.append(bucket)
            if len(result) == n:
                break
        if len(result) == before:
            raise ValueError(f"insufficient eligible rows for {purpose}")
    return result


def coverage(rows):
    return {
        "rows": len(rows),
        "intents": dict(sorted(Counter(r["intent"] for r in rows).items())),
        "slots": dict(sorted(Counter(s["name"] for r in rows for s in r["slots"]).items())),
        "slot_counts": dict(sorted(Counter(str(len(r["slots"])) for r in rows).items())),
    }


def audit_tokens(groups, labels):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        MODEL, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True}
    )
    result = {}
    for name, rows in groups.items():
        lengths = []
        for row in rows:
            answer = {"intent": row["intent"], "slots": row["slots"]}
            messages = make_messages(row["utterance"], labels, answer)
            if row["messages"] != messages:
                raise ValueError(f"prompt or target differs for {row['source_id']}")
            args = {"tokenize": True, "truncation": False, "return_dict": False}
            full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **args)
            prefix = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, **args)
            if not (0 < len(prefix) < len(full) and prefix == full[: len(prefix)]):
                raise ValueError(f"chat template mask mismatch for {row['source_id']}")
            lengths.append((len(prefix), len(full), len(full) - len(prefix)))
        result[name] = {
            "prompt_min": min(x[0] for x in lengths),
            "prompt_max": max(x[0] for x in lengths),
            "full_max": max(x[1] for x in lengths),
            "supervised_min": min(x[2] for x in lengths),
            "supervised_max": max(x[2] for x in lengths),
        }
    cap = 64 * ((max(x["full_max"] for x in result.values()) + 16 + 63) // 64)
    if cap > 1024 or max(x["prompt_max"] for x in result.values()) + MAX_NEW_TOKENS > 1024:
        raise ValueError("frozen prompts exceed the local generation guard")
    if max(x["supervised_max"] for x in result.values()) >= MAX_NEW_TOKENS:
        raise ValueError("canonical response exceeds the frozen completion budget")
    return {
        "truncation": False,
        "chat_template_sha256": hashlib.sha256(
            json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "train_sequence_limit": cap,
        "max_new_tokens": MAX_NEW_TOKENS,
        "groups": result,
    }


def main():
    output = RUN / "frozen"
    if output.exists():
        raise FileExistsError(output)
    labels_path = DATA / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    train_path, dev_path = DATA / "train.jsonl", DATA / "valid.jsonl"
    train, dev = read_rows(train_path), read_rows(dev_path)
    ids = [r["source_id"] for r in train + dev]
    if len(set(ids)) != len(ids) or len(labels["intents"]) != 60:
        raise ValueError("source IDs or intent vocabulary differ from expected MASSIVE")
    train, dev, exclusions = deduplicate(train, dev)
    eval_rows = stratified(dev, PAIR_COUNT, "paired-development")
    eval_ids = {r["source_id"] for r in eval_rows}
    dev_remainder = [r for r in dev if r["source_id"] not in eval_ids]
    probes = stratified(dev_remainder, 60, "checkpoint-development")
    if {r["intent"] for r in eval_rows} != {r["intent"] for r in dev}:
        raise ValueError("paired development sample does not cover eligible dev intents")

    chosen = stratified(train, 60, "training-intent-coverage")
    if {r["intent"] for r in chosen} != set(labels["intents"]):
        raise ValueError("training sample does not cover the 60 intents")
    selected = {r["source_id"] for r in chosen}
    represented = set(coverage(chosen)["slots"])
    for slot in sorted(set(coverage(train)["slots"]) - represented):
        if slot in represented:
            continue
        candidates = [
            r
            for r in train
            if r["source_id"] not in selected and any(s["name"] == slot for s in r["slots"])
        ]
        row = min(candidates, key=lambda r: rank(r["source_id"], "train-slot-" + slot))
        chosen.append(row)
        selected.add(row["source_id"])
        represented.update(s["name"] for s in row["slots"])
    rest = [r for r in train if r["source_id"] not in selected]
    chosen.extend(stratified(rest, PILOT_COUNT - len(chosen), "training-fill"))
    random.Random(SEED).shuffle(chosen)
    chosen_ids = {r["source_id"] for r in chosen}
    smoke = stratified([r for r in train if r["source_id"] not in chosen_ids], SMOKE_COUNT, "smoke")
    groups = {"train": chosen, "smoke": smoke, "valid-loss": probes, "dev-paired": eval_rows}
    distinct = [key(r) for rows in groups.values() for r in rows]
    if len(set(distinct)) != len(distinct) or len(chosen_ids) != PILOT_COUNT:
        raise ValueError("selection has duplicate utterances")
    token_audit = audit_tokens(groups, labels)

    output.mkdir(parents=True, exist_ok=False)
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
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (train_path, dev_path, labels_path, DATA / "manifest.json")
        },
        "artifacts": artifacts,
        "selection_exclusions": exclusions,
        "coverage": {k: coverage(v) for k, v in groups.items()},
        "token_audit": token_audit,
        "test_accessed": False,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(
        json.dumps(
            {
                "run": str(RUN),
                "groups": {
                    k: {
                        "rows": len(v),
                        "intents": len(coverage(v)["intents"]),
                        "slots": len(coverage(v)["slots"]),
                        "slot_counts": coverage(v)["slot_counts"],
                    }
                    for k, v in groups.items()
                },
                "token_audit": token_audit,
                "manifest_sha256": sha(output / "manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
