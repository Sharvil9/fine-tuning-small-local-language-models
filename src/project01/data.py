"""Offline preparation of the official Spider 1.0 release; no model access."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from project01.sql_safety import validate_readonly_sql

SPIDER_SOURCE_URL = "https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view"
PROMPT_VERSION = "schema-only-v1"


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _question_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _target_key(sql: str) -> str:
    """Compare SQL ASTs without rewriting targets or folding literal values."""
    expression = sqlglot.parse_one(sql, read="sqlite")
    for node in expression.walk():
        node.comments = None
        node.meta.clear()
        if isinstance(node, exp.Identifier):
            node.set("this", node.name.casefold())
    return json.dumps(expression.dump(), sort_keys=True)


def _qualified_target_key(sql: str, schema: dict[str, Any]) -> str:
    """Resolve only apparent conflicts against the known schema, without execution."""
    types = schema["column_types"]
    mapping = {
        table_name: {
            name: types[index]
            for index, (table, name) in enumerate(schema["column_names_original"])
            if table == table_index
        }
        for table_index, table_name in enumerate(schema["table_names_original"])
    }
    expression = qualify(
        sqlglot.parse_one(sql, read="sqlite"),
        dialect="sqlite",
        schema=mapping,
        expand_stars=False,
        quote_identifiers=False,
        identify=False,
    )
    for node in expression.walk():
        node.comments = None
        node.meta.clear()
        if isinstance(node, exp.Identifier):
            node.set("this", node.name.casefold())
    return json.dumps(expression.dump(), sort_keys=True)


def _db_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"invalid database id: {value!r}")
    return value


def serialize_schema(schema: dict[str, Any]) -> str:
    """Serialize validated original identifiers and key relations, without rows."""
    _db_id(schema.get("db_id"))
    tables = schema.get("table_names_original")
    columns = schema.get("column_names_original")
    types = schema.get("column_types")
    if (
        not isinstance(tables, list)
        or not tables
        or not all(isinstance(name, str) and name.strip() for name in tables)
    ):
        raise ValueError("schema requires nonempty original table names")
    if len({name.casefold() for name in tables}) != len(tables):
        raise ValueError("duplicate table identifiers")
    if not isinstance(columns, list) or not isinstance(types, list) or len(columns) != len(types):
        raise ValueError("schema columns/types must be lists with matching lengths")
    if not columns or columns[0] != [-1, "*"]:
        raise ValueError("Spider schema requires the wildcard column at index zero")
    for index, column in enumerate(columns):
        if (
            not isinstance(column, list)
            or len(column) != 2
            or type(column[0]) is not int
            or not isinstance(column[1], str)
            or not column[1].strip()
            or (index > 0 and not 0 <= column[0] < len(tables))
            or not isinstance(types[index], str)
            or not types[index].strip()
        ):
            raise ValueError(f"invalid column/type at index {index}")
    for table_index in range(len(tables)):
        names = [column[1].casefold() for column in columns if column[0] == table_index]
        if not names or len(set(names)) != len(names):
            raise ValueError("empty table or duplicate column identifiers")

    def column_name(index: Any) -> str:
        if type(index) is not int or not 0 < index < len(columns):
            raise ValueError(f"invalid key column index: {index!r}")
        table_index, name = columns[index]
        return f"{_identifier(tables[table_index])}.{_identifier(name)}"

    primary_keys = schema.get("primary_keys")
    foreign_keys = schema.get("foreign_keys")
    if not isinstance(primary_keys, list) or not isinstance(foreign_keys, list):
        raise ValueError("schema requires primary_keys and foreign_keys lists")
    lines = []
    for table_index, table_name in enumerate(tables):
        table_columns = [
            f"{_identifier(column[1])} {types[index]}"
            for index, column in enumerate(columns)
            if column[0] == table_index
        ]
        lines.append(f"TABLE {_identifier(table_name)} ({', '.join(table_columns)})")
    for index in primary_keys:
        lines.append(f"PRIMARY KEY {column_name(index)}")
    for pair in foreign_keys:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("foreign key must contain two column indices")
        lines.append(f"FOREIGN KEY {column_name(pair[0])} REFERENCES {column_name(pair[1])}")
    return "\n".join(lines)


def make_prompt(question: str, schema_text: str) -> str:
    return (
        "Write exactly one read-only SQLite SELECT query that answers the question. "
        "Use only the supplied schema. Return SQL only, without explanation or Markdown.\n\n"
        f"Schema:\n{schema_text}\n\nQuestion:\n{question}"
    )


def prepare_spider(
    source_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.15,
    source_url: str = SPIDER_SOURCE_URL,
) -> dict[str, Any]:
    """Validate an extracted release and freeze deterministic database-grouped splits.

    Uses train_spider.json only (never train_others.json). Source dev becomes
    the frozen final comparison set. Any contamination/conflict fails before
    creating output; existing output is never overwritten. This performs no
    model inference or benchmark query execution.
    """
    source_dir = source_dir.resolve(strict=True)
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    if output_dir.resolve().is_relative_to(source_dir):
        raise ValueError("output must be outside the raw source release directory")
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between zero and one")
    raw_paths = {
        name: source_dir / name for name in ("train_spider.json", "dev.json", "tables.json")
    }
    if any(not path.resolve(strict=True).is_relative_to(source_dir) for path in raw_paths.values()):
        raise ValueError("source JSON path escapes the extracted release directory")
    source_hashes = {name: _sha256(path) for name, path in raw_paths.items()}
    raw = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in raw_paths.items()}
    if not all(isinstance(value, list) and value for value in raw.values()):
        raise ValueError("all three Spider files must contain nonempty JSON lists")
    schemas: dict[str, str] = {}
    schema_objects = {}
    for schema in raw["tables.json"]:
        if not isinstance(schema, dict):
            raise ValueError("schema must be an object")
        db_id = _db_id(schema.get("db_id"))
        if db_id in schemas:
            raise ValueError(f"duplicate schema for {db_id}")
        schemas[db_id] = serialize_schema(schema)
        schema_objects[db_id] = schema

    removed = []

    def records(name: str, *, deduplicate: bool) -> list[dict[str, Any]]:
        result = []
        targets: dict[tuple[str, str], str] = {}
        target_queries: dict[tuple[str, str], str] = {}
        for index, record in enumerate(raw[name]):
            if not isinstance(record, dict):
                raise ValueError(f"{name}:{index}: record must be an object")
            db_id = _db_id(record.get("db_id"))
            if db_id not in schemas:
                raise ValueError(f"{name}:{index}: unknown schema {db_id}")
            question, query = record.get("question"), record.get("query")
            if not all(isinstance(value, str) and value.strip() for value in (question, query)):
                raise ValueError(f"{name}:{index}: question/query must be nonempty text")
            try:
                canonical_sql = _target_key(validate_readonly_sql(query))
            except ValueError as exc:
                raise ValueError(f"{name}:{index}: invalid target: {exc}") from exc
            key = (_question_key(schemas[db_id]), _question_key(question))
            if key in targets and targets[key] != canonical_sql:
                try:
                    previous = _qualified_target_key(target_queries[key], schema_objects[db_id])
                    current = _qualified_target_key(query, schema_objects[db_id])
                except sqlglot.errors.SqlglotError as exc:
                    raise ValueError(f"{name}:{index}: unresolved conflicting targets") from exc
                if previous != current:
                    raise ValueError(f"{name}:{index}: conflicting targets for normalized question")
            if key in targets and deduplicate:
                removed.append(
                    {"source": name, "index": index, "reason": "duplicate", "record": record}
                )
                continue
            targets[key] = canonical_sql
            target_queries[key] = query
            result.append(
                {
                    "source_id": f"{name}:{index}",
                    "db_id": db_id,
                    "question": question,
                    "query": query,
                    "messages": [
                        {"role": "user", "content": make_prompt(question, schemas[db_id])},
                        {"role": "assistant", "content": query},
                    ],
                }
            )
        return result

    training = records("train_spider.json", deduplicate=True)
    final_test = records("dev.json", deduplicate=False)
    training_dbs = {record["db_id"] for record in training}
    test_dbs = {record["db_id"] for record in final_test}
    if training_dbs & test_dbs:
        raise ValueError("database overlap between training source and frozen test")
    schema_keys = {
        db_id: hashlib.sha256(_question_key(text).encode()).hexdigest()
        for db_id, text in schemas.items()
    }
    train_schema_keys = {schema_keys[db_id] for db_id in training_dbs}
    test_schema_keys = {schema_keys[db_id] for db_id in test_dbs}
    if train_schema_keys & test_schema_keys:
        raise ValueError("schema fingerprint overlap between training source and frozen test")
    if len(train_schema_keys) < 2:
        raise ValueError(
            "at least two distinct training schemas are required for grouped validation"
        )
    ordered_schemas = sorted(
        train_schema_keys, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest()
    )
    count = max(1, min(len(ordered_schemas) - 1, round(len(ordered_schemas) * validation_fraction)))
    validation_schemas = set(ordered_schemas[:count])
    validation_dbs = {db_id for db_id in training_dbs if schema_keys[db_id] in validation_schemas}
    splits = {
        "train": [record for record in training if record["db_id"] not in validation_dbs],
        "valid": [record for record in training if record["db_id"] in validation_dbs],
        "frozen_test": final_test,
    }
    seen_questions: dict[str, set[str]] = {}
    seen_inputs: dict[tuple[str, str], str] = {}
    for split, values in splits.items():
        for record in values:
            question = _question_key(record["question"])
            seen_questions.setdefault(question, set()).add(split)
            prompt_key = (schema_keys[record["db_id"]], question)
            previous = seen_inputs.setdefault(prompt_key, split)
            if previous != split:
                raise ValueError(f"normalized model input overlap between {previous} and {split}")

    database_root = (source_dir / "database").resolve(strict=True)
    if not database_root.is_relative_to(source_dir):
        raise ValueError("database directory escapes the extracted release directory")
    database_hashes = {}
    for db_id in sorted(training_dbs | test_dbs):
        database = (database_root / db_id / f"{db_id}.sqlite").resolve(strict=True)
        if not database.is_relative_to(database_root):
            raise ValueError(f"database path escapes source database directory: {db_id}")
        with database.open("rb") as handle:
            if handle.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"invalid SQLite header: {db_id}")
        database_hashes[f"database/{db_id}/{db_id}.sqlite"] = _sha256(database)
    outputs = {}
    for split, values in splits.items():
        relative = (
            f"training/{split}.jsonl" if split != "frozen_test" else "frozen_test/cases.jsonl"
        )
        outputs[relative] = b"".join(
            (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
            for record in values
        )
    manifest = {
        "format_version": 1,
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "dataset": "Spider 1.0",
        "license": "CC-BY-SA-4.0",
        "source_url": source_url,
        "source_sha256": source_hashes,
        "source_counts": {name: len(value) for name, value in raw.items()},
        "runtime": {"sqlglot": importlib.metadata.version("sqlglot")},
        "database_sha256": database_hashes,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "counts": {split: len(values) for split, values in splits.items()},
        "database_ids": {
            split: sorted({record["db_id"] for record in values})
            for split, values in splits.items()
        },
        "schema_sha256": schema_keys,
        "removed_training_records": removed,
        "output_sha256": {
            name: hashlib.sha256(value).hexdigest() for name, value in outputs.items()
        },
        "checks": {
            "database_disjoint": True,
            "schema_disjoint": True,
            "normalized_model_input_disjoint": True,
        },
        "diagnostics": {
            "question_only_overlap_across_splits": sum(
                len(splits) > 1 for splits in seen_questions.values()
            ),
        },
        "execution": "data preparation only; no model or benchmark SQL execution",
    }
    outputs["manifest.json"] = _json_bytes(manifest)
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, value in outputs.items():
        path = output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(value)
    return manifest
