import hashlib
import sqlite3
from pathlib import Path

import pytest

from project01.sql_safety import UnsafeSQL, execute_readonly_sql, validate_readonly_sql


@pytest.fixture()
def database(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.sqlite"

    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT, population INTEGER)"
        )
        connection.executemany(
            "INSERT INTO city (name, population) VALUES (?, ?)",
            [("A", 10), ("B", 20), ("C", 30)],
        )
    return path


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM city WHERE population > 10",
        "WITH biggest AS (SELECT MAX(population) AS p FROM city) SELECT p FROM biggest",
        f"{chr(96) * 3}sql\nSELECT COUNT(*) FROM city\n{chr(96) * 3}",
    ],
)
def test_accepts_single_readonly_query(sql: str) -> None:
    normalized = validate_readonly_sql(sql)

    assert normalized.upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DELETE FROM city",
        "DROP TABLE city",
        "PRAGMA journal_mode=WAL",
        "SELECT * FROM city; DELETE FROM city",
        "ATTACH DATABASE 'other.sqlite' AS other",
        "SELECT name INTO copied_city FROM city",
        "SELECT load_extension('/tmp/untrusted')",
        "SELECT readfile('/tmp/untrusted')",
        "SELECT * FROM pragma_table_info('city')",
        "SELECT hex(randomblob(1000000000))",
        "SELECT zeroblob(1000000000)",
        "SELECT 'unterminated",
    ],
)
def test_rejects_unsafe_or_multiple_sql(sql: str) -> None:
    with pytest.raises(UnsafeSQL):
        validate_readonly_sql(sql)


def test_executes_through_readonly_connection(database: Path) -> None:
    result = execute_readonly_sql(
        database,
        "SELECT name FROM city WHERE population >= 20 ORDER BY population",
    )

    assert result.columns == ("name",)
    assert result.rows == (("B",), ("C",))
    assert not result.truncated


def test_result_cap_marks_truncation(database: Path) -> None:
    result = execute_readonly_sql(database, "SELECT name FROM city ORDER BY id", max_rows=2)

    assert result.rows == (("A",), ("B",))
    assert result.truncated


def test_executor_never_writes_fixture(database: Path) -> None:
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    with pytest.raises(UnsafeSQL):
        execute_readonly_sql(database, "DELETE FROM city")

    result = execute_readonly_sql(database, "SELECT COUNT(*) FROM city")
    assert result.rows == ((3,),)
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    "filename", ["question?mark.sqlite", "hash#mark.sqlite", "percent%20.sqlite", "a space.sqlite"]
)
def test_uri_special_characters_do_not_create_other_files(database: Path, filename: str) -> None:
    renamed = database.with_name(filename)
    database.rename(renamed)
    before = {p.name for p in renamed.parent.iterdir()}
    result = execute_readonly_sql(renamed, "SELECT COUNT(*) FROM city")
    assert result.rows == ((3,),)
    assert {p.name for p in renamed.parent.iterdir()} == before


def test_tiny_vm_budget_is_enforced_even_for_short_query(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="interrupted"):
        execute_readonly_sql(database, "SELECT COUNT(*) FROM city", max_vm_steps=1)


def test_recursive_query_is_interrupted(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="interrupted"):
        execute_readonly_sql(
            database,
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n",
            max_vm_steps=1000,
        )


def test_named_cte_columns_keep_their_original_sqlite_meaning(database: Path) -> None:
    result = execute_readonly_sql(
        database,
        "WITH n(x) AS (SELECT 42) SELECT x FROM n",
    )
    assert result.rows == ((42,),)


def test_set_operations_and_analytics_functions_work(database: Path) -> None:
    result = execute_readonly_sql(
        database,
        "SELECT SUM(population) FROM city UNION ALL SELECT COUNT(*) FROM city",
    )
    assert result.rows == ((60,), (3,))


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("population = 10 OR population = 30", (("A",), ("C",))),
        ("population >= 20 AND population < 30", (("B",),)),
        ("population IN (10, 30)", (("A",), ("C",))),
        (
            "EXISTS (SELECT 1 FROM city AS other WHERE other.population > city.population)",
            (("A",), ("B",)),
        ),
        (
            "NOT EXISTS (SELECT 1 FROM city AS other WHERE other.population > city.population)",
            (("C",),),
        ),
    ],
)
def test_boolean_and_subquery_predicates_execute(
    database: Path, predicate: str, expected: tuple
) -> None:
    result = execute_readonly_sql(database, f"SELECT name FROM city WHERE {predicate} ORDER BY id")
    assert result.rows == expected


def test_worker_elapsed_time_is_enforced(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="elapsed-time"):
        execute_readonly_sql(database, "SELECT 1", max_seconds=0.001)


def test_sqlite_value_length_limit(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="too big"):
        execute_readonly_sql(
            database, "SELECT '" + "x" * 600 + "' || '" + "y" * 600 + "'", max_result_bytes=1000
        )


def test_total_result_bytes_are_bounded(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="total result byte limit"):
        execute_readonly_sql(
            database, "SELECT printf('%100s', name) FROM city", max_result_bytes=250
        )


def test_blob_results_roundtrip(database: Path) -> None:
    result = execute_readonly_sql(database, "SELECT CAST('data' AS BLOB)")
    assert result.rows == ((b"data",),)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_rows": 0},
        {"max_rows": True},
        {"max_vm_steps": 0.5},
        {"max_vm_steps": 50_000_001},
        {"max_seconds": float("nan")},
        {"max_seconds": float("inf")},
        {"max_seconds": -1},
        {"max_seconds": 31},
        {"max_result_bytes": 0},
    ],
)
def test_invalid_resource_limits_are_rejected(database: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        execute_readonly_sql(database, "SELECT 1", **kwargs)


def test_explicit_higher_vm_budget_is_accepted(database: Path) -> None:
    result = execute_readonly_sql(database, "SELECT COUNT(*) FROM city", max_vm_steps=50_000_000)
    assert result.rows == ((3,),)


def test_oversized_sql_rejected_before_worker(database: Path) -> None:
    with pytest.raises(UnsafeSQL, match="64 KiB"):
        execute_readonly_sql(database, "SELECT '" + "x" * 65536 + "'")
