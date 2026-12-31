"""Independently account for the Spider train split without reading held-out records."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from project01.data import _qualified_target_key, _target_key
from project01.sql_safety import execute_readonly_sql


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/processed/spider-v1"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/official_20261104/spider_data"))
    parser.add_argument("--prior-evidence", type=Path, default=Path("evidence/m01-validation.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; evidence must not be overwritten")

    manifest_path = args.prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior = json.loads(args.prior_evidence.read_text(encoding="utf-8"))
    manifest_hash = sha256_file(manifest_path)
    require(manifest_hash == prior["spider_manifest_sha256"], "manifest differs from M01 evidence")

    input_hashes = {}
    for name in ("train_spider.json", "tables.json", "dev.json"):
        digest = sha256_file(args.raw / name)
        require(digest == manifest["source_sha256"][name], f"source hash mismatch: {name}")
        input_hashes[name] = digest
    holdout_path = args.prepared / "frozen_test/cases.jsonl"
    holdout_hash = sha256_file(holdout_path)
    require(
        holdout_hash == manifest["output_sha256"]["frozen_test/cases.jsonl"],
        "holdout hash differs from frozen manifest",
    )
    # Holdout and raw dev are streamed only for checksums; their records are not parsed.
    raw = json.loads((args.raw / "train_spider.json").read_text(encoding="utf-8"))
    schemas = {
        row["db_id"]: row
        for row in json.loads((args.raw / "tables.json").read_text(encoding="utf-8"))
    }
    splits = {}
    split_hashes = {}
    retained = {}
    for split in ("train", "valid"):
        path = args.prepared / "training" / f"{split}.jsonl"
        digest = sha256_file(path)
        require(
            digest == manifest["output_sha256"][f"training/{split}.jsonl"], "split hash mismatch"
        )
        split_hashes[split] = digest
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        require(len(rows) == manifest["counts"][split], f"{split} count mismatch")
        for row in rows:
            source_id = row["source_id"]
            match = re.fullmatch(r"train_spider\.json:(\d+)", source_id)
            require(
                match is not None and source_id not in retained, "invalid or duplicate source id"
            )
            index = int(match.group(1))
            require(0 <= index < len(raw), "retained source index out of range")
            original = raw[index]
            require(
                all(row[key] == original[key] for key in ("db_id", "question", "query")),
                f"retained source content mismatch: {source_id}",
            )
            retained[source_id] = (split, row)
        splits[split] = rows

    groups = {name: {row["db_id"] for row in rows} for name, rows in splits.items()}
    for name, ids in groups.items():
        require(
            ids == set(manifest["database_ids"][name]), f"{name} database IDs differ from manifest"
        )
    require(not groups["train"] & groups["valid"], "database IDs overlap between train and valid")
    require(
        not {manifest["schema_sha256"][x] for x in groups["train"]}
        & {manifest["schema_sha256"][x] for x in groups["valid"]},
        "schema fingerprints overlap between train and valid",
    )

    removed = manifest["removed_training_records"]
    removed_ids = [f"{item['source']}:{item['index']}" for item in removed]
    require(len(removed_ids) == len(set(removed_ids)), "duplicate removed IDs")
    require(all(item["source"] == "train_spider.json" for item in removed), "wrong removed source")
    expected_ids = {f"train_spider.json:{index}" for index in range(len(raw))}
    require(not set(removed_ids) & set(retained), "removed and retained IDs overlap")
    require(set(retained) | set(removed_ids) == expected_ids, "source records are not conserved")

    by_input = {}
    for split, rows in splits.items():
        for row in rows:
            key = (row["db_id"], normalized_question(row["question"]))
            by_input.setdefault(key, []).append((split, row))
    pairs = []
    nonidentical = []
    for item in removed:
        index = item["index"]
        original = raw[index]
        require(
            item["record"] == original and item["reason"] == "duplicate", "removed record mismatch"
        )
        key = (original["db_id"], normalized_question(original["question"]))
        matches = by_input.get(key, [])
        require(len(matches) == 1, f"removed ID has {len(matches)} retained matches")
        split, kept = matches[0]
        exact = original["query"] == kept["query"]
        ast_equal = _target_key(original["query"]) == _target_key(kept["query"])
        qualified_equal = _qualified_target_key(
            original["query"], schemas[original["db_id"]]
        ) == _qualified_target_key(kept["query"], schemas[original["db_id"]])
        require(ast_equal or qualified_equal, f"SQL target mismatch for removed record {index}")
        pair = {
            "removed_source_id": f"train_spider.json:{index}",
            "retained_source_id": kept["source_id"],
            "retained_partition": split,
            "database_id": original["db_id"],
            "reason": item["reason"],
            "original_record_matches_manifest": True,
            "question_exact_match": original["question"] == kept["question"],
            "normalized_question_match": True,
            "removed_query_sha256": sha256_text(original["query"]),
            "retained_query_sha256": sha256_text(kept["query"]),
            "query_text_exact_match": exact,
            "target_ast_match": ast_equal,
            "schema_qualified_target_ast_match": qualified_equal,
        }
        pairs.append(pair)
        if not exact:
            nonidentical.append((original, kept, pair))

    require(
        _target_key("SELECT 'ABC'") != _target_key("SELECT 'abc'"),
        "SQL canonicalization folded case-sensitive literals",
    )
    for original, kept, pair in nonidentical:
        db = args.raw / "database" / original["db_id"] / f"{original['db_id']}.sqlite"
        expected_db_hash = manifest["database_sha256"][
            f"database/{original['db_id']}/{original['db_id']}.sqlite"
        ]
        before = sha256_file(db)
        require(before == expected_db_hash, "database differs from manifest before query")
        first = execute_readonly_sql(db, original["query"])
        second = execute_readonly_sql(db, kept["query"])
        require(not first.truncated and not second.truncated, "duplicate query result truncated")
        require(
            len(first.columns) == len(second.columns)
            and Counter(first.rows) == Counter(second.rows),
            "nonidentical duplicate queries returned different rows on source database",
        )
        require(sha256_file(db) == before, "database changed during duplicate query check")
        pair["source_database_execution"] = {
            "rows_each": len(first.rows),
            "same_row_multiset": True,
            "read_only_database_sha256_before_and_after": before,
            "limits": {"max_rows": 1000, "max_vm_steps": 1000000, "max_seconds": 5.0},
            "caveat": "equal results on one database do not prove equivalence for every database",
        }

    report = {
        "kind": "dataset_integrity_audit",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "argv": sys.argv,
        "runtime": {
            "python": sys.version.split()[0],
            "sqlglot": importlib.metadata.version("sqlglot"),
        },
        "provenance": {
            "manifest_sha256": manifest_hash,
            "prior_m01_manifest_hash_matches": True,
            "source_sha256": input_hashes,
            "split_sha256": split_hashes,
            "frozen_holdout_sha256": holdout_hash,
            "holdout_access": (
                "raw public-dev and frozen cases streamed for SHA-256 only; records not parsed"
            ),
        },
        "counts": {
            "source_training_records": len(raw),
            "retained_train": len(splits["train"]),
            "retained_valid": len(splits["valid"]),
            "excluded_training_records": len(removed),
            "train_database_ids": len(groups["train"]),
            "valid_database_ids": len(groups["valid"]),
            "database_id_overlap": len(groups["train"] & groups["valid"]),
            "query_text_exact_pairs": sum(pair["query_text_exact_match"] for pair in pairs),
            "query_text_nonidentical_pairs": len(nonidentical),
        },
        "source_id_partition_conservation": True,
        "train_valid_database_and_schema_disjoint": True,
        "sql_literal_case_preserved_probe": True,
        "excluded_records": pairs,
        "model_operations": "none",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, sort_keys=True, indent=2)
        handle.write("\n")
    print(
        json.dumps({"status": "passed", "counts": report["counts"], "evidence": str(args.output)})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
