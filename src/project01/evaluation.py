"""Paired execution scoring for caller-supplied cases and predictions.

This module does not load data, call a model, or decide whether a holdout may be
opened. Callers must enforce their experiment freeze and persist provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot

from project01.prediction_format import POLICY_ID, normalize_prediction
from project01.sql_safety import (
    MAX_VM_STEPS,
    QueryResult,
    UnsafeSQL,
    execute_readonly_sql,
    validate_readonly_sql,
)

_COMMON_KEYS = frozenset(
    {
        "base_model",
        "base_revision",
        "model_weights_sha256",
        "tokenizer_revision",
        "tokenizer_sha256",
        "dataset_sha256",
        "schema_serializer",
        "schema_serializer_sha256",
        "validator_sha256",
        "prompt_sha256",
        "scoring_policy",
        "chat_template_sha256",
        "decoding",
        "safety",
    }
)
_SAFETY_KEYS = frozenset({"max_rows", "max_vm_steps", "max_seconds", "max_result_bytes"})


class EvaluationError(ValueError):
    """The comparison cannot yield a defensible metric."""


@dataclass(frozen=True)
class PredictionRun:
    """Predictions and declared inference settings; ``adapter`` is None for base."""

    predictions: Mapping[str, str]
    shared: Mapping[str, Any]
    adapter: str | None
    finish_reasons: Mapping[str, str]


def _snapshot_shared(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or not _COMMON_KEYS.issubset(config):
        raise EvaluationError(f"shared configuration requires {sorted(_COMMON_KEYS)}")
    for name in _COMMON_KEYS - {"decoding", "safety"}:
        if not isinstance(config[name], str) or not config[name].strip():
            raise EvaluationError(f"shared configuration {name} must be nonempty text")
        if name.endswith("_sha256") and not re.fullmatch(r"[0-9a-f]{64}", config[name]):
            raise EvaluationError(f"shared configuration {name} must be a lowercase SHA-256")
    if config["scoring_policy"] != POLICY_ID:
        raise EvaluationError("unsupported prediction scoring policy")
    if not isinstance(config["decoding"], Mapping) or not config["decoding"]:
        raise EvaluationError("decoding settings must be a nonempty object")
    safety = config["safety"]
    if not isinstance(safety, Mapping) or set(safety) != _SAFETY_KEYS:
        raise EvaluationError(f"safety settings must contain exactly {sorted(_SAFETY_KEYS)}")
    for name, upper in (
        ("max_rows", 10000),
        ("max_vm_steps", MAX_VM_STEPS),
        ("max_result_bytes", 16777216),
    ):
        value = safety[name]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
            raise EvaluationError(f"invalid safety setting: {name}")
    seconds = safety["max_seconds"]
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or not 0 < seconds <= 30
    ):
        raise EvaluationError("invalid safety setting: max_seconds")
    try:
        # Snapshot settings so the comparison and report use the same immutable
        # JSON value, and reject NaN, Infinity and custom objects.
        value = json.loads(json.dumps(config, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise EvaluationError("shared configuration must be JSON data") from exc
    return value


def _same_rows(gold: QueryResult, candidate: QueryResult, *, ordered: bool) -> bool:
    if len(gold.columns) != len(candidate.columns):
        return False
    if ordered:
        return gold.rows == candidate.rows
    return Counter(gold.rows) == Counter(candidate.rows)


def _interval(groups: Sequence[Sequence[int]], samples: int, seed: int) -> tuple[float, float]:
    """Paired percentile bootstrap by database, preserving each database's case cluster."""
    rng = random.Random(seed)
    summaries = [(sum(group), len(group)) for group in groups]
    draws = []
    for _ in range(samples):
        sample = rng.choices(summaries, k=len(summaries))
        draws.append(100 * sum(value for value, _ in sample) / sum(n for _, n in sample))
    draws.sort()

    def percentile(fraction: float) -> float:
        index = fraction * (samples - 1)
        lower = math.floor(index)
        upper = math.ceil(index)
        return draws[lower] + (draws[upper] - draws[lower]) * (index - lower)

    return percentile(0.025), percentile(0.975)


def score_paired(
    cases: Sequence[Mapping[str, Any]],
    databases: Mapping[str, Path],
    base: PredictionRun,
    adapted: PredictionRun,
    *,
    bootstrap_samples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score paired SQL predictions on the same supplied cases.

    Execution is via the existing resource-capped read-only SQLite worker.
    Gold errors or truncated reference results abort the entire comparison.
    Invalid, failing or truncated predictions remain incorrect in the
    denominator. Predicted results/SQL are not included in the returned report.

    Settings and identities are caller-declared, not independently verified
    against generated artifacts. Inference provenance and held-out access must
    be validated by the caller before using these metrics for a real run.
    """
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise EvaluationError("cases must be a nonempty sequence")
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or not (100 <= bootstrap_samples <= 100000)
    ):
        raise EvaluationError("bootstrap_samples must be an integer from 100 to 100000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvaluationError("seed must be an integer")
    if not isinstance(base, PredictionRun) or not isinstance(adapted, PredictionRun):
        raise EvaluationError("base and adapted must be PredictionRun instances")
    if (
        base.adapter is not None
        or not isinstance(adapted.adapter, str)
        or not adapted.adapter.strip()
    ):
        raise EvaluationError("base must have no adapter and adapted must identify an adapter")
    common = _snapshot_shared(base.shared)
    adapted_common = _snapshot_shared(adapted.shared)
    if json.dumps(common, sort_keys=True) != json.dumps(adapted_common, sort_keys=True):
        raise EvaluationError("base and adapted shared configurations differ")
    if not isinstance(databases, Mapping):
        raise EvaluationError("databases must map database IDs to trusted paths")

    ids: list[str] = []
    for item in cases:
        if not isinstance(item, Mapping):
            raise EvaluationError("every case must be an object")
        for field in ("source_id", "db_id", "query"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise EvaluationError(f"every case requires nonempty {field}")
        ids.append(item["source_id"])
        db = databases.get(item["db_id"])
        if not isinstance(db, Path) or not db.is_file():
            raise EvaluationError(f"missing trusted database for {item['db_id']}")
    if len(set(ids)) != len(ids):
        raise EvaluationError("duplicate case IDs")
    for name, run in (("base", base), ("adapted", adapted)):
        if not isinstance(run.predictions, Mapping) or set(run.predictions) != set(ids):
            raise EvaluationError(f"{name} prediction IDs must exactly match case IDs")
        if not all(isinstance(value, str) for value in run.predictions.values()):
            raise EvaluationError(f"{name} predictions must be strings")
        if (not isinstance(run.finish_reasons, Mapping) or set(run.finish_reasons) != set(ids)
                or not all(isinstance(v, str) and v for v in run.finish_reasons.values())):
            raise EvaluationError(f"{name} finish reasons must identify every prediction")

    def database_hash(path: Path) -> str:
        # SQLite may consult a WAL independently of the main-file hash.
        # Reject it rather than claiming a snapshot from only the main file.
        path = path.resolve()
        if Path(str(path) + "-wal").exists():
            raise EvaluationError(f"database has a WAL sidecar: {path}")
        try:
            with path.open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise EvaluationError(f"cannot hash database: {path}") from exc

    db_ids = sorted({item["db_id"] for item in cases})
    database_hashes = {db_id: database_hash(databases[db_id]) for db_id in db_ids}

    # Verify every gold result before evaluating any predictions. Gold failures
    # invalidate the metric; none are silently omitted from the denominator.
    references = []
    for item in cases:
        try:
            sql = validate_readonly_sql(item["query"])
            ordered = sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
            gold = execute_readonly_sql(databases[item["db_id"]], sql, **common["safety"])
        except (UnsafeSQL, OSError, ValueError) as exc:
            raise EvaluationError(f"gold query failed for {item['source_id']}: {exc}") from exc
        if gold.truncated:
            raise EvaluationError(f"gold query truncated for {item['source_id']}")
        references.append((gold, ordered))

    def score_one(prediction: str, finish_reason: str, database: Path, gold: QueryResult,
                  ordered: bool) -> dict:
        if finish_reason != "stop":
            return {
                "validator_pass": False,
                "raw_format_accepted": False,
                "correct": False,
                "status": "generation_truncated_or_unfinished",
                "empty_match": False,
            }
        try:
            sql, raw_format = normalize_prediction(prediction)
        except (UnsafeSQL, ValueError):
            return {
                "validator_pass": False,
                "raw_format_accepted": False,
                "correct": False,
                "status": "invalid_sql",
                "empty_match": False,
            }
        try:
            result = execute_readonly_sql(database, sql, **common["safety"])
        except (UnsafeSQL, OSError, ValueError):
            return {
                "validator_pass": True,
                "raw_format_accepted": raw_format,
                "correct": False,
                "status": "execution_error",
                "empty_match": False,
            }
        correct = not result.truncated and _same_rows(gold, result, ordered=ordered)
        return {
            "validator_pass": True,
            "raw_format_accepted": raw_format,
            "correct": correct,
            "status": "truncated" if result.truncated else "scored",
            "empty_match": correct and not gold.rows and not result.rows,
        }

    rows = []
    for item, (gold, ordered) in zip(cases, references, strict=True):
        db = databases[item["db_id"]]
        rows.append(
            {
                "source_id": item["source_id"],
                "db_id": item["db_id"],
                "ordered": ordered,
                "base": score_one(base.predictions[item["source_id"]],
                                  base.finish_reasons[item["source_id"]], db, gold, ordered),
                "adapted": score_one(adapted.predictions[item["source_id"]],
                                     adapted.finish_reasons[item["source_id"]], db, gold, ordered),
            }
        )
    n = len(rows)
    if any(database_hash(databases[db_id]) != database_hashes[db_id] for db_id in db_ids):
        raise EvaluationError("database changed during paired scoring")
    base_correct = sum(row["base"]["correct"] for row in rows)
    adapted_correct = sum(row["adapted"]["correct"] for row in rows)
    differences = [int(row["adapted"]["correct"]) - int(row["base"]["correct"]) for row in rows]
    groups = [
        [
            difference
            for difference, row in zip(differences, rows, strict=True)
            if row["db_id"] == db_id
        ]
        for db_id in db_ids
    ]
    interval = list(_interval(groups, bootstrap_samples, seed)) if len(groups) >= 2 else None
    return {
        "metric": "single_database_execution_accuracy",
        "count": n,
        "base_correct": base_correct,
        "adapted_correct": adapted_correct,
        "base_accuracy": base_correct / n,
        "adapted_accuracy": adapted_correct / n,
        "base_validator_pass_rate": sum(row["base"]["validator_pass"] for row in rows) / n,
        "adapted_validator_pass_rate": sum(row["adapted"]["validator_pass"] for row in rows) / n,
        "base_raw_format_acceptance_rate": (
            sum(row["base"]["raw_format_accepted"] for row in rows) / n
        ),
        "adapted_raw_format_acceptance_rate": (
            sum(row["adapted"]["raw_format_accepted"] for row in rows) / n
        ),
        "scoring_policy": POLICY_ID,
        "delta_percentage_points": 100 * (adapted_correct - base_correct) / n,
        "paired_database_bootstrap_95_ci_percentage_points": interval,
        "bootstrap_database_groups": len(groups),
        "bootstrap_scheme": "paired database-cluster resampling, weighted by question count",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "adapted_wins": sum(value == 1 for value in differences),
        "adapted_losses": sum(value == -1 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "shared_configuration": common,
        "database_sha256": database_hashes,
        "adapter": adapted.adapter,
        "cases": rows,
        "limitations": [
            "Settings are caller-declared; prediction and dataset provenance are not verified.",
            "Callers must detect duplicate prediction IDs before constructing prediction mappings.",
            "Database hashes are checked before/after; transient changes are not ruled out.",
            "Single-database execution can reward coincidentally equal or empty results.",
            "Confidence interval resamples database clusters; unavailable with only one database.",
            "With few database clusters, bootstrap intervals may be unstable or poorly calibrated.",
            "Only top-level ORDER BY requires sequence equality; ties may be nondeterministic.",
            "This metric is not Spider Test Suite Accuracy.",
        ],
    }
