import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from project01.gold_audit import audit_validation


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def audit_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Synthetic tooling fixture; never benchmark/model evidence."""
    prepared = tmp_path / "prepared"
    source = tmp_path / "raw"
    (prepared / "training").mkdir(parents=True)
    (source / "database" / "db1").mkdir(parents=True)
    for name in ("train_spider.json", "tables.json"):
        (source / name).write_text("[]\n", encoding="utf-8")
    database = source / "database/db1/db1.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE items (v INTEGER)")
        connection.executemany("INSERT INTO items VALUES (?)", [(1,), (2,)])
    rows = [
        {"source_id": "train_spider.json:1", "db_id": "db1", "query": "SELECT v FROM items"},
        {"source_id": "train_spider.json:2", "db_id": "db1", "query": "SELECT COUNT(*) FROM items"},
    ]
    valid = prepared / "training/valid.jsonl"
    valid.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "counts": {"valid": 2},
        "database_ids": {"valid": ["db1"]},
        "database_sha256": {"database/db1/db1.sqlite": digest(database)},
        "output_sha256": {"training/valid.jsonl": digest(valid)},
        "source_sha256": {
            name: digest(source / name) for name in ("train_spider.json", "tables.json")
        },
    }
    (prepared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return prepared, source


def test_audit_executes_only_reference_queries_and_records_provenance(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    output = tmp_path / "audit.json"
    before = digest(source / "database/db1/db1.sqlite")
    report = audit_validation(prepared, source, output, limit=2)
    assert report["status"] == "passed"
    assert report["counts"] == {"success": 2}
    assert digest(source / "database/db1/db1.sqlite") == before
    assert json.loads(output.read_text()) == report
    assert "SELECT" not in output.read_text()
    assert {r["source_id"] for r in report["selected"]} == {
        "train_spider.json:1",
        "train_spider.json:2",
    }


def test_prepared_tampering_records_failure_without_running_queries(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    (prepared / "training/valid.jsonl").write_text("{}\n")
    output = tmp_path / "failure.json"
    report = audit_validation(prepared, source, output)
    assert report["status"] == "failed"
    assert "validation data hash mismatch" in report["error"]
    assert "results" not in report
    assert json.loads(output.read_text()) == report


def test_database_tampering_fails_closed(audit_fixture: tuple[Path, Path], tmp_path: Path) -> None:
    prepared, source = audit_fixture
    with sqlite3.connect(source / "database/db1/db1.sqlite") as connection:
        connection.execute("INSERT INTO items VALUES (3)")
    report = audit_validation(prepared, source, tmp_path / "failure.json")
    assert report["status"] == "failed"
    assert "database hash mismatch" in report["error"]
    assert "results" not in report


def test_existing_evidence_is_not_overwritten(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    output = tmp_path / "existing.json"
    output.write_text("old evidence")
    with pytest.raises(FileExistsError):
        audit_validation(prepared, source, output)
    assert output.read_text() == "old evidence"


def test_validation_symlink_cannot_read_holdout(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    valid = prepared / "training/valid.jsonl"
    valid.unlink()
    holdout = prepared / "frozen_test/cases.jsonl"
    holdout.parent.mkdir()
    holdout.write_text("secret holdout\n")
    valid.symlink_to(holdout)
    report = audit_validation(prepared, source, tmp_path / "failure.json")
    assert report["status"] == "failed"
    assert "escapes the training" in report["error"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"limit": 1501},
        {"max_seconds": 15.1},
        {"max_seconds": float("nan")},
        {"max_seconds": True},
        {"total_seconds": 241},
        {"max_rows": 0},
        {"max_rows": 10001},
        {"max_rows": True},
        {"max_vm_steps": 50000001},
        {"max_result_bytes": 16777217},
    ],
)
def test_invalid_budgets_rejected(
    audit_fixture: tuple[Path, Path], tmp_path: Path, kwargs: dict
) -> None:
    prepared, source = audit_fixture
    with pytest.raises(ValueError):
        audit_validation(prepared, source, tmp_path / "failure.json", **kwargs)


def test_full_audit_budget_accepts_up_to_1500_and_240_seconds(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    result = audit_validation(
        prepared, source, tmp_path / "audit.json", limit=1500, total_seconds=240
    )
    assert result["status"] == "passed"
    assert result["counts"] == {"success": 2}
    assert result["arguments"]["finalization_reserve_seconds"] == 5.0


def test_deadline_accounts_for_every_unrun_case(
    audit_fixture: tuple[Path, Path], tmp_path: Path
) -> None:
    prepared, source = audit_fixture
    result = audit_validation(
        prepared, source, tmp_path / "audit.json", limit=2, total_seconds=0.000000001
    )
    assert result["status"] == "incomplete"
    assert result["counts"] == {"deadline": 2}
    assert len(result["results"]) == 2


def test_uniform_caps_are_recorded_and_used_for_every_query(
    audit_fixture: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import project01.gold_audit as audit_module

    prepared, source = audit_fixture
    actual_executor = audit_module.execute_readonly_sql
    calls = []

    def recording_executor(*args, **kwargs):
        calls.append(kwargs)
        return actual_executor(*args, **kwargs)

    monkeypatch.setattr(audit_module, "execute_readonly_sql", recording_executor)
    report = audit_validation(
        prepared,
        source,
        tmp_path / "audit.json",
        limit=2,
        total_seconds=240,
        max_rows=10000,
        max_vm_steps=50000000,
        max_result_bytes=8388608,
        max_seconds=15,
    )
    assert report["status"] == "passed"
    assert len(calls) == 2
    for call in calls:
        assert call["max_rows"] == report["arguments"]["max_rows"] == 10000
        assert call["max_vm_steps"] == report["arguments"]["max_vm_steps"] == 50000000
        assert call["max_result_bytes"] == report["arguments"]["max_result_bytes"] == 8388608
        assert call["max_seconds"] == report["arguments"]["max_seconds"] == 15
