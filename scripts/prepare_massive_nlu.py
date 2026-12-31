#!/usr/bin/env python3
"""Prepare the pinned English MASSIVE 1.1 train and development shards."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from project01.intent_slots import make_messages

ROOT = Path(__file__).resolve().parents[1]
REPO = "AmazonScience/massive"
SOURCE_REVISION = "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"
PARQUET_REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"
SOURCE_DIR = ROOT / "data/raw/massive-1.1-en-us"
OUTPUT_DIR = ROOT / "data/processed/massive-nlu-v1"
INPUT_HASHES = {
    "en-US/train/0000.parquet": "9c8b3ce8a96ec3b0d4aee104d8778d9f6bacdbd18f2cea232f6d8333d24401b1",
    "en-US/validation/0000.parquet": (
        "cf22bf142963c86ee164c5bb1fe22c67c1261df5c52dfd7217ea87b977c7bb43"
    ),
    "metadata/README.md": "9a74b2298db2cb509eb39725612ef5d5b9eb99d59ef7c960ab01f58526051e3d",
    "metadata/LICENSE": "c2e6ea015269147de02117ebdd91f30ef09831251f5345fa8365273b1db1d435",
    "metadata/massive.py": "b6086578ec0bd3e29000ed4d73f2841dfba48cd8e5a91b00f92c87411df368ba",
    "metadata/CITATION.cff": "7432a8f5ed188ecb761e40a2295781d72a9de2b27dd5ba56adc6dcc21db81ad9",
}
SHARDS = {
    "train": ("en-US/train/0000.parquet", "train", 11514),
    "valid": ("en-US/validation/0000.parquet", "dev", 2033),
}
FIELDS = ("id", "locale", "partition", "intent", "utt", "annot_utt")
ANNOTATION = re.compile(r"\[([a-z][a-z_0-9]*) : ([^\[\]]+)\]")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_slots(utterance: str, annotated: str) -> tuple[list[dict], list[dict]]:
    """Remove source markup and require an exact, ordered reconstruction."""
    if not isinstance(utterance, str) or not utterance.strip():
        raise ValueError("utterance is missing or empty")
    if not isinstance(annotated, str) or not annotated:
        raise ValueError("annot_utt is missing or empty")
    slots, spans = [], []
    source_cursor, markup_cursor = 0, 0

    def align_literal(piece: str) -> None:
        nonlocal source_cursor
        if "[" in piece or "]" in piece:
            raise ValueError("malformed or nested annotation")
        if not utterance.startswith(piece, source_cursor):
            raise ValueError("annotated text does not reconstruct utterance")
        source_cursor += len(piece)

    for match in ANNOTATION.finditer(annotated):
        align_literal(annotated[markup_cursor : match.start()])
        name, value = match.groups()
        if not value.strip() or not utterance.startswith(value, source_cursor):
            raise ValueError("slot value is empty or does not match the source span")
        end = source_cursor + len(value)
        slots.append({"name": name, "value": utterance[source_cursor:end]})
        spans.append({"start": source_cursor, "end": end})
        source_cursor = end
        markup_cursor = match.end()
    align_literal(annotated[markup_cursor:])
    if source_cursor != len(utterance):
        raise ValueError("annotated text omits source text")
    return slots, spans


def intent_vocabulary(builder: Path) -> list[str]:
    """Read the pinned builder declaration as data, without executing it."""
    module = ast.parse(builder.read_text(encoding="utf-8"))
    values = [
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_INTENTS" for target in node.targets)
    ]
    if len(values) != 1 or len(values[0]) != 60 or len(set(values[0])) != 60:
        raise ValueError("pinned MASSIVE builder does not declare 60 unique intents")
    return values[0]


def read_shard(path: Path, partition: str, count: int, intents: list[str]) -> tuple[list, dict]:
    import pyarrow.parquet as parquet

    with path.open("rb") as stream:
        source = parquet.ParquetFile(stream)
        schema = source.schema_arrow
        features = json.loads((schema.metadata or {})[b"huggingface"])["info"]["features"]
        if features["intent"] != {"names": intents, "_type": "ClassLabel"}:
            raise ValueError("Parquet intent IDs differ from the pinned builder")
        for name in FIELDS:
            expected = "int64" if name == "intent" else "string"
            if str(schema.field(name).type) != expected:
                raise ValueError(f"unexpected Parquet field type for {name}")
        if source.metadata.num_rows != count:
            raise ValueError(f"unexpected {partition} row count")
        raw = source.read(columns=list(FIELDS)).to_pylist()
    rows = []
    for record in raw:
        identifier = record["id"]
        try:
            if not isinstance(identifier, str) or not re.fullmatch(r"[0-9]+", identifier):
                raise ValueError("invalid source ID")
            if record["locale"] != "en-US" or record["partition"] != partition:
                raise ValueError("unexpected source locale or partition")
            label_id = record["intent"]
            if type(label_id) is not int or not 0 <= label_id < len(intents):
                raise ValueError("invalid intent ID")
            slots, spans = extract_slots(record["utt"], record["annot_utt"])
        except ValueError as exc:
            raise ValueError(f"{partition}/{identifier}: {exc}") from exc
        rows.append(
            {
                "source_id": f"massive:en-US:{identifier}",
                "source_partition": partition,
                "locale": "en-US",
                "utterance": record["utt"],
                "intent": intents[label_id],
                "slots": slots,
                "slot_spans": spans,
            }
        )
    return rows, {field.name: str(field.type) for field in schema}


def flag_duplicates(rows: list[dict]) -> list[dict]:
    """Keep all source rows and flag exact-text conflicts/leakage for exclusion."""
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate stable source ID")
    by_utterance = defaultdict(list)
    for row in rows:
        row["eligible_for_pilot"] = True
        row["exclusion_reasons"] = []
        by_utterance[row["utterance"]].append(row)
    groups = []
    for utterance, group in sorted(by_utterance.items()):
        if len(group) < 2:
            continue
        group.sort(key=lambda row: int(row["source_id"].rsplit(":", 1)[1]))
        cross_split = len({row["source_partition"] for row in group}) > 1
        targets = {
            (row["intent"], tuple(sorted((slot["name"], slot["value"]) for slot in row["slots"])))
            for row in group
        }
        conflict = len(targets) > 1
        reasons = []
        if cross_split:
            reasons.append("exact_utterance_in_train_and_dev")
        if conflict:
            reasons.append("conflicting_targets_for_exact_utterance")
        for index, row in enumerate(group):
            if reasons:
                row["exclusion_reasons"] = reasons.copy()
            elif index:
                row["exclusion_reasons"] = ["duplicate_within_partition"]
            row["eligible_for_pilot"] = not row["exclusion_reasons"]
        groups.append(
            {
                "utterance_sha256": hashlib.sha256(utterance.encode("utf-8")).hexdigest(),
                "source_ids": [row["source_id"] for row in group],
                "cross_split": cross_split,
                "conflict": conflict,
            }
        )
    return groups


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def prepare(source: Path, output: Path) -> dict:
    from pyarrow import __version__ as arrow_version

    for name, expected in INPUT_HASHES.items():
        if sha256(source / name) != expected:
            raise ValueError(f"pinned MASSIVE input hash mismatch: {name}")
    intents = intent_vocabulary(source / "metadata/massive.py")
    splits, schemas = {}, {}
    for split, (name, partition, count) in SHARDS.items():
        splits[split], schemas[split] = read_shard(source / name, partition, count, intents)
    all_rows = [row for split in splits.values() for row in split]
    slot_vocab = sorted({slot["name"] for row in splits["train"] for slot in row["slots"]})
    if len(slot_vocab) != 55:
        raise ValueError("expected 55 slot labels in the official English train shard")
    labels = {"intents": sorted(intents), "slots": slot_vocab}
    groups = flag_duplicates(all_rows)
    for row in all_rows:
        target = {key: row[key] for key in ("intent", "slots")}
        row["messages"] = make_messages(row["utterance"], labels, target)

    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "labels.json", labels)
    for name, rows in splits.items():
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "dataset": REPO,
        "version": "MASSIVE 1.1",
        "locale": "en-US",
        "license": "CC-BY-4.0",
        "copyright": "Amazon.com Inc. or its affiliates",
        "source_card": f"https://huggingface.co/datasets/{REPO}/blob/{SOURCE_REVISION}/README.md",
        "source_revision": SOURCE_REVISION,
        "parquet_revision": PARQUET_REVISION,
        "download_method": "hf download with exact file allowlist and revision",
        "source_directory": str(source.relative_to(ROOT)),
        "input_sha256": INPUT_HASHES,
        "source_schema": schemas,
        "pyarrow_version": arrow_version,
        "source_id": "massive:en-US:<official id>",
        "slot_alignment": "Exact annot_utt markup removal with half-open source character spans",
        "test": "Official test shard not downloaded, read, prepared, or evaluated",
        "counts": {
            name: {
                "official_partition": SHARDS[name][1],
                "records": len(rows),
                "eligible_for_pilot": sum(row["eligible_for_pilot"] for row in rows),
                "intents_observed": len({row["intent"] for row in rows}),
                "intent_counts": dict(Counter(row["intent"] for row in rows)),
                "slot_count_distribution": dict(Counter(len(row["slots"]) for row in rows)),
                "repeated_slot_label_rows": sum(
                    len({slot["name"] for slot in row["slots"]}) < len(row["slots"]) for row in rows
                ),
                "exclusion_counts": dict(
                    Counter(reason for row in rows for reason in row["exclusion_reasons"])
                ),
            }
            for name, rows in splits.items()
        },
        "duplicate_policy": (
            "Exact source text. Flag all cross-split or conflicting-target rows; otherwise retain "
            "lowest numeric ID in each duplicate group. No original rows moved or deleted."
        ),
        "duplicate_groups": groups,
        "output_sha256": {
            name: sha256(output / name) for name in ("labels.json", "train.jsonl", "valid.jsonl")
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    if not source.is_relative_to(ROOT / "data/raw") or not output.is_relative_to(
        ROOT / "data/processed"
    ):
        parser.error("source and output must be inside the Project 01 data directories")
    if output.exists():
        parser.error("output directory already exists")
    manifest = prepare(source, output)
    print(json.dumps({"counts": manifest["counts"], "output_sha256": manifest["output_sha256"]}))


if __name__ == "__main__":
    main()
