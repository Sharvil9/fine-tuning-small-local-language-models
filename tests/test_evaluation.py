import copy
import sqlite3
from pathlib import Path

import pytest

from project01.evaluation import EvaluationError, PredictionRun, _interval, score_paired


@pytest.fixture()
def database(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE city (id INTEGER, name TEXT)")
        connection.executemany(
            "INSERT INTO city VALUES (?, ?)",
            [(1, "A"), (2, "B"), (3, "B"), (4, None)],
        )
    return path


@pytest.fixture()
def shared() -> dict:
    return {
        "base_model": "owner/model",
        "base_revision": "base-revision",
        "model_weights_sha256": "d" * 64,
        "tokenizer_revision": "tokenizer-revision",
        "tokenizer_sha256": "e" * 64,
        "dataset_sha256": "a" * 64,
        "schema_serializer": "schema-only-v1",
        "schema_serializer_sha256": "f" * 64,
        "validator_sha256": "1" * 64,
        "prompt_sha256": "b" * 64,
        "scoring_policy": "single-fence-v1",
        "chat_template_sha256": "c" * 64,
        "decoding": {"temperature": 0, "max_tokens": 128},
        "safety": {
            "max_rows": 1000,
            "max_vm_steps": 1000000,
            "max_seconds": 5,
            "max_result_bytes": 1048576,
        },
    }


def _run(predictions: dict, shared: dict, adapter: str | None) -> PredictionRun:
    return PredictionRun(predictions=predictions, shared=copy.deepcopy(shared), adapter=adapter,
                         finish_reasons={key: "stop" for key in predictions})


def test_paired_normalization_is_identical_and_raw_metric_is_separate(
    database: Path, shared: dict
) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    report = score_paired(
        cases, {"fixture": database}, _run({"a": "```sqlite\nSELECT 1\n```"}, shared, None),
        _run({"a": "SELECT 1"}, shared, "adapter"), bootstrap_samples=100,
    )
    assert report["base_correct"] == report["adapted_correct"] == 1
    assert report["base_validator_pass_rate"] == report["adapted_validator_pass_rate"] == 1
    assert report["base_raw_format_acceptance_rate"] == 0
    assert report["adapted_raw_format_acceptance_rate"] == 1


def test_scoring_policy_must_match(database: Path, shared: dict) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    bad = copy.deepcopy(shared)
    bad["scoring_policy"] = "other"
    with pytest.raises(EvaluationError, match="unsupported prediction scoring policy"):
        score_paired(cases, {"fixture": database}, _run({"a": "SELECT 1"}, shared, None),
                     _run({"a": "SELECT 1"}, bad, "adapter"), bootstrap_samples=100)


def test_unfinished_generations_are_incorrect_and_finish_metadata_is_required(
    database: Path, shared: dict
) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    base = PredictionRun({"a": "SELECT 1"}, shared, None, {"a": "length"})
    adapted = _run({"a": "SELECT 1"}, shared, "adapter")
    report = score_paired(cases, {"fixture": database}, base, adapted, bootstrap_samples=100)
    assert report["base_correct"] == 0 and report["adapted_correct"] == 1
    assert report["cases"][0]["base"]["status"] == "generation_truncated_or_unfinished"
    for reasons in ({}, {"a": ""}, {"a": "stop", "extra": "stop"}):
        bad = PredictionRun({"a": "SELECT 1"}, shared, None, reasons)
        with pytest.raises(EvaluationError, match="finish reasons"):
            score_paired(cases, {"fixture": database}, bad, adapted, bootstrap_samples=100)


def test_paired_execution_order_duplicates_empty_and_failures(database: Path, shared: dict) -> None:
    cases = [
        {"source_id": "a", "db_id": "fixture", "query": "SELECT name FROM city"},
        {"source_id": "b", "db_id": "fixture", "query": "SELECT name FROM city ORDER BY id"},
        {"source_id": "c", "db_id": "fixture", "query": "SELECT id FROM city WHERE id = 999"},
        {"source_id": "d", "db_id": "fixture", "query": "SELECT id FROM city WHERE id = 1"},
    ]
    base = _run(
        {
            "a": "SELECT name FROM city ORDER BY id DESC",
            "b": "SELECT name FROM city ORDER BY id DESC",
            "c": "SELECT id FROM city WHERE id = 999",
            "d": "",
        },
        shared,
        None,
    )
    adapted = _run(
        {
            "a": "SELECT DISTINCT name FROM city",
            "b": "SELECT name FROM city ORDER BY id",
            "c": "SELECT id FROM city WHERE id = 999",
            "d": "SELECT missing_column FROM city",
        },
        shared,
        "adapter-sha",
    )
    report = score_paired(cases, {"fixture": database}, base, adapted, bootstrap_samples=200)

    assert report["count"] == 4
    assert report["base_correct"] == report["adapted_correct"] == 2
    assert report["base_validator_pass_rate"] == 0.75
    assert report["adapted_validator_pass_rate"] == 1.0
    assert report["adapted_wins"] == report["adapted_losses"] == 1
    assert report["delta_percentage_points"] == 0
    assert report["paired_database_bootstrap_95_ci_percentage_points"] is None
    assert report["cases"][0]["base"]["correct"]
    assert not report["cases"][0]["adapted"]["correct"]  # DISTINCT dropped a duplicate
    assert report["cases"][1]["ordered"] and report["cases"][1]["adapted"]["correct"]
    assert report["cases"][2]["base"]["empty_match"]
    assert report["cases"][2]["adapted"]["empty_match"]
    assert report["cases"][3]["base"]["status"] == "invalid_sql"
    assert report["cases"][3]["adapted"]["status"] == "execution_error"
    assert "predictions" not in report and "query" not in report["cases"][0]


def test_paired_scoring_accepts_bounded_high_vm_budget(database: Path, shared: dict) -> None:
    shared["safety"]["max_vm_steps"] = 50_000_000
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    predictions = {"a": "SELECT 1"}
    report = score_paired(
        cases,
        {"fixture": database},
        _run(predictions, shared, None),
        _run(predictions, shared, "adapter"),
        bootstrap_samples=100,
    )
    assert report["base_correct"] == report["adapted_correct"] == 1


def test_gold_errors_abort_instead_of_dropping_cases(database: Path, shared: dict) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT missing FROM city"}]
    run = {"a": "SELECT 1"}
    with pytest.raises(EvaluationError, match="gold query failed"):
        score_paired(
            cases,
            {"fixture": database},
            _run(run, shared, None),
            _run(run, shared, "adapter"),
            bootstrap_samples=100,
        )


def test_gold_truncation_aborts(database: Path, shared: dict) -> None:
    shared["safety"]["max_rows"] = 2
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT name FROM city"}]
    run = {"a": "SELECT 1"}
    with pytest.raises(EvaluationError, match="gold query truncated"):
        score_paired(
            cases,
            {"fixture": database},
            _run(run, shared, None),
            _run(run, shared, "adapter"),
            bootstrap_samples=100,
        )


def test_prediction_truncation_remains_in_denominator(database: Path, shared: dict) -> None:
    shared["safety"]["max_rows"] = 2
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT name FROM city WHERE id=1"}]
    base = _run({"a": "SELECT name FROM city"}, shared, None)
    adapted = _run({"a": "SELECT name FROM city WHERE id=1"}, shared, "adapter")
    report = score_paired(cases, {"fixture": database}, base, adapted, bootstrap_samples=100)
    assert report["count"] == 1 and report["base_correct"] == 0
    assert report["cases"][0]["base"]["status"] == "truncated"
    assert report["adapted_accuracy"] == 1


def test_configs_and_case_ids_must_match_before_execution(database: Path, shared: dict) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    base = _run({"a": "SELECT 1"}, shared, None)
    changed = copy.deepcopy(shared)
    changed["decoding"]["temperature"] = 0.1
    with pytest.raises(EvaluationError, match="shared configurations differ"):
        score_paired(cases, {"fixture": database}, base, _run({"a": "SELECT 1"}, changed, "a"))
    for predictions in ({}, {"a": "SELECT 1", "extra": "SELECT 2"}):
        with pytest.raises(EvaluationError, match="prediction IDs"):
            score_paired(cases, {"fixture": database}, base, _run(predictions, shared, "a"))
    with pytest.raises(EvaluationError, match="duplicate case IDs"):
        score_paired(
            cases + cases, {"fixture": database}, base, _run({"a": "SELECT 1"}, shared, "a")
        )
    with pytest.raises(EvaluationError, match="must identify an adapter"):
        score_paired(cases, {"fixture": database}, base, _run({"a": "SELECT 1"}, shared, None))


def test_configuration_must_include_all_fairness_and_safety_settings(
    database: Path, shared: dict
) -> None:
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    for field in ("tokenizer_revision", "prompt_sha256", "dataset_sha256"):
        changed = copy.deepcopy(shared)
        del changed[field]
        with pytest.raises(EvaluationError, match="shared configuration requires"):
            score_paired(
                cases,
                {"fixture": database},
                _run({"a": "SELECT 1"}, changed, None),
                _run({"a": "SELECT 1"}, changed, "adapter"),
            )
    changed = copy.deepcopy(shared)
    changed["safety"]["max_seconds"] = float("nan")
    with pytest.raises(EvaluationError, match="max_seconds"):
        score_paired(
            cases,
            {"fixture": database},
            _run({"a": "SELECT 1"}, changed, None),
            _run({"a": "SELECT 1"}, changed, "adapter"),
        )

    changed = copy.deepcopy(shared)
    changed["validator_sha256"] = "not-a-sha"
    with pytest.raises(EvaluationError, match="lowercase SHA-256"):
        score_paired(
            cases,
            {"fixture": database},
            _run({"a": "SELECT 1"}, changed, None),
            _run({"a": "SELECT 1"}, changed, "adapter"),
        )


def test_bootstrap_is_paired_seeded_and_in_percentage_points() -> None:
    values = [[1, 0, -1, 1], [1, 0, 1, -1]]
    assert _interval(values, 1000, 42) == _interval(values, 1000, 42)
    assert _interval([[1] * 5, [1] * 2], 100, 42) == (100.0, 100.0)
    assert _interval([[-1] * 5, [-1] * 2], 100, 42) == (-100.0, -100.0)


def test_database_bootstrap_weights_unequal_cluster_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    from project01 import evaluation

    class AlwaysBoth:
        def __init__(self, seed: int) -> None:
            pass

        def choices(self, population: list, *, k: int) -> list:
            assert k == 2
            return list(population)

    monkeypatch.setattr(evaluation.random, "Random", AlwaysBoth)
    # Two databases, 3 wins versus one loss: question-weighted gain is 50pp.
    assert _interval([[1, 1, 1], [-1]], 100, 42) == (50.0, 50.0)


def test_database_change_during_scoring_fails_closed(
    database: Path, shared: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from project01 import evaluation

    original = evaluation.execute_readonly_sql
    calls = 0

    def alter_after_gold(*args: object, **kwargs: object):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            with sqlite3.connect(database) as connection:
                connection.execute("INSERT INTO city VALUES (5, 'changed')")
        return result

    monkeypatch.setattr(evaluation, "execute_readonly_sql", alter_after_gold)
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT COUNT(*) FROM city"}]
    with pytest.raises(EvaluationError, match="database changed"):
        score_paired(
            cases,
            {"fixture": database},
            _run({"a": "SELECT 4"}, shared, None),
            _run({"a": "SELECT 4"}, shared, "adapter"),
            bootstrap_samples=100,
        )


def test_wal_sidecar_is_rejected(database: Path, shared: dict) -> None:
    Path(str(database) + "-wal").touch()
    cases = [{"source_id": "a", "db_id": "fixture", "query": "SELECT 1"}]
    with pytest.raises(EvaluationError, match="WAL sidecar"):
        score_paired(
            cases,
            {"fixture": database},
            _run({"a": "SELECT 1"}, shared, None),
            _run({"a": "SELECT 1"}, shared, "adapter"),
            bootstrap_samples=100,
        )
