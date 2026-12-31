"""Disposable hand-written fixtures test tooling, not Spider/model quality."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from project01.data import prepare_spider, serialize_schema


def schema(db_id: str) -> dict:
    return {
        "db_id": db_id,
        "table_names_original": ["items", "owners"],
        "column_names_original": [[-1, "*"], [0, "id"], [0, "owner_id"], [1, "id"]],
        "column_types": ["text", "number", "number", "number"],
        "primary_keys": [1, 3],
        "foreign_keys": [[2, 3]],
    }


@pytest.fixture()
def release(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    ids = ["alpha", "beta", "gamma", "heldout"]
    for db_id in ids:
        path = source / "database" / db_id / f"{db_id}.sqlite"
        path.parent.mkdir(parents=True)
        with sqlite3.connect(path) as connection:
            connection.execute(f'CREATE TABLE "{db_id}_items" (id INTEGER, owner_id INTEGER)')
            connection.execute("CREATE TABLE owners (id INTEGER)")
    records = [
        {
            "db_id": db_id,
            "question": f"Count items in {db_id}",
            "query": f"SELECT COUNT(*) FROM {db_id}_items",
        }
        for db_id in ids
    ]
    for name, value in {
        "tables.json": [
            {**schema(db_id), "table_names_original": [f"{db_id}_items", "owners"]} for db_id in ids
        ],
        "train_spider.json": records[:-1],
        "dev.json": records[-1:],
        "train_others.json": [{"this": "must never enter training"}],
    }.items():
        (source / name).write_text(json.dumps(value))
    return source


def rewrite(path: Path, transform) -> None:
    value = json.loads(path.read_text())
    transform(value)
    path.write_text(json.dumps(value))


def test_schema_preserves_original_names_types_and_keys() -> None:
    serialized = serialize_schema(schema("sample"))
    assert 'TABLE "items" ("id" number, "owner_id" number)' in serialized
    assert 'PRIMARY KEY "items"."id"' in serialized
    assert 'FOREIGN KEY "items"."owner_id" REFERENCES "owners"."id"' in serialized


def test_preparation_is_reproducible_and_test_is_isolated(release: Path, tmp_path: Path) -> None:
    first = prepare_spider(release, tmp_path / "one")
    second = prepare_spider(release, tmp_path / "two")
    assert first.pop("prepared_at_utc")
    assert second.pop("prepared_at_utc")
    assert first == second
    assert first["counts"] == {"train": 2, "valid": 1, "frozen_test": 1}
    groups = [set(values) for values in first["database_ids"].values()]
    assert all(
        not left & right for index, left in enumerate(groups) for right in groups[index + 1 :]
    )
    assert not (tmp_path / "one/training/test.jsonl").exists()
    assert set(first["source_sha256"]) == {"train_spider.json", "dev.json", "tables.json"}
    assert len(first["database_sha256"]) == 4
    for name, digest in first["output_sha256"].items():
        assert hashlib.sha256((tmp_path / "one" / name).read_bytes()).hexdigest() == digest
    row = json.loads((tmp_path / "one/training/train.jsonl").read_text().splitlines()[0])
    assert row["messages"][0]["role"] == "user"
    assert "SELECT COUNT(*)" not in row["messages"][0]["content"]
    assert row["messages"][1]["content"] == row["query"]


def test_duplicate_training_records_are_logged(release: Path, tmp_path: Path) -> None:
    rewrite(release / "train_spider.json", lambda rows: rows.append(dict(rows[0])))
    manifest = prepare_spider(release, tmp_path / "output")
    assert sum(manifest["counts"].values()) == 4
    assert manifest["removed_training_records"][0]["index"] == 3


def test_target_identity_ignores_whitespace_and_identifier_case(
    release: Path,
    tmp_path: Path,
) -> None:
    rewrite(
        release / "train_spider.json",
        lambda rows: rows.append({**rows[0], "query": "select count ( * ) from ALPHA_ITEMS"}),
    )
    manifest = prepare_spider(release, tmp_path / "output")
    assert len(manifest["removed_training_records"]) == 1


def test_output_cannot_modify_raw_release(release: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        prepare_spider(release, release / "processed")
    assert not (release / "processed").exists()


def test_equivalent_qualified_column_targets_are_logged_as_duplicates(
    release: Path,
    tmp_path: Path,
) -> None:
    def add_equivalent(rows):
        rows[0]["query"] = "SELECT alpha_items.owner_id FROM alpha_items"
        rows.append({**rows[0], "query": "SELECT owner_id FROM alpha_items"})

    rewrite(release / "train_spider.json", add_equivalent)
    manifest = prepare_spider(release, tmp_path / "output")
    assert len(manifest["removed_training_records"]) == 1


def test_literal_case_difference_remains_a_target_conflict(
    release: Path,
    tmp_path: Path,
) -> None:
    def add_conflict(rows):
        rows[0]["query"] = "SELECT 'A' FROM alpha_items"
        rows.append({**rows[0], "query": "SELECT 'a' FROM alpha_items"})

    rewrite(release / "train_spider.json", add_conflict)
    with pytest.raises(ValueError, match="conflicting"):
        prepare_spider(release, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_identical_training_schema_stays_in_the_same_partition(
    release: Path,
    tmp_path: Path,
) -> None:
    delta_db = release / "database/delta/delta.sqlite"
    delta_db.parent.mkdir()
    delta_db.write_bytes((release / "database/alpha/alpha.sqlite").read_bytes())
    rewrite(
        release / "tables.json",
        lambda rows: rows.append({**rows[0], "db_id": "delta"}),
    )
    rewrite(
        release / "train_spider.json",
        lambda rows: rows.append({**rows[0], "db_id": "delta", "question": "Count delta items"}),
    )
    manifest = prepare_spider(release, tmp_path / "output")
    for ids in manifest["database_ids"].values():
        assert ("alpha" in ids) == ("delta" in ids)


@pytest.mark.parametrize(
    "kind", ["conflict", "database_overlap", "schema_overlap", "traversal", "missing_db", "bad_key"]
)
def test_invalid_or_contaminated_release_fails_before_writing(
    release: Path,
    tmp_path: Path,
    kind: str,
) -> None:
    if kind == "conflict":
        rewrite(
            release / "train_spider.json",
            lambda rows: rows.append({**rows[0], "query": "SELECT id FROM items"}),
        )
    elif kind == "database_overlap":
        rewrite(release / "dev.json", lambda rows: rows[0].update(db_id="alpha"))
    elif kind == "schema_overlap":
        rewrite(
            release / "tables.json",
            lambda rows: rows[-1].update(table_names_original=rows[0]["table_names_original"]),
        )
    elif kind == "traversal":
        rewrite(release / "train_spider.json", lambda rows: rows[0].update(db_id="../alpha"))
    elif kind == "missing_db":
        (release / "database/alpha/alpha.sqlite").unlink()
    elif kind == "bad_key":
        rewrite(release / "tables.json", lambda rows: rows[0].update(foreign_keys=[[2, 99]]))
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_spider(release, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_generic_question_across_distinct_schemas_is_a_diagnostic(
    release: Path,
    tmp_path: Path,
) -> None:
    rewrite(release / "dev.json", lambda rows: rows[0].update(question="  COUNT items in ALPHA "))
    manifest = prepare_spider(release, tmp_path / "output")
    assert manifest["diagnostics"]["question_only_overlap_across_splits"] == 1


def test_database_symlink_escape_rejected(release: Path, tmp_path: Path) -> None:
    external = tmp_path / "external.sqlite"
    target = release / "database/alpha/alpha.sqlite"
    external.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(external)
    with pytest.raises(ValueError, match="escapes"):
        prepare_spider(release, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_source_json_symlink_escape_rejected(release: Path, tmp_path: Path) -> None:
    external = tmp_path / "external.json"
    target = release / "train_spider.json"
    external.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(external)
    with pytest.raises(ValueError, match="escapes"):
        prepare_spider(release, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_existing_output_is_never_overwritten(release: Path, tmp_path: Path) -> None:
    output = tmp_path / "output"
    prepare_spider(release, output)
    original = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_spider(release, output)
    assert (output / "manifest.json").read_bytes() == original
