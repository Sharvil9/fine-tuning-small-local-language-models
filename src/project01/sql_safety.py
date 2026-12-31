"""Strict, local-only SQLite validation and execution for generated SQL."""

from __future__ import annotations

import base64
import json
import math
import re
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp


class UnsafeSQL(ValueError):
    """Raised when a model output is outside the read-only query boundary."""


_CODE_FENCE = chr(96) * 3
_FENCE = re.compile(
    rf"^{re.escape(_CODE_FENCE)}(?:sql|sqlite)?\s*|\s*{re.escape(_CODE_FENCE)}$",
    re.IGNORECASE,
)
_DISALLOWED_NODES = tuple(
    node
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Create",
        "Drop",
        "Alter",
        "Command",
        "Pragma",
        "Attach",
        "Detach",
        "Transaction",
        "Commit",
        "Rollback",
        "Grant",
        "Revoke",
        "Merge",
        "Replace",
        "TruncateTable",
        "Into",
    )
    if (node := getattr(exp, name, None)) is not None
)
_ROOT_TYPES = tuple(
    node
    for name in ("Select", "Union", "Intersect", "Except")
    if (node := getattr(exp, name, None)) is not None
)

# Keep this deliberately smaller than SQLite's full function surface. In
# particular, extension loading, file/virtual-table helpers, and allocation
# helpers do not belong in a schema-grounded analytics query.
_FUNCTIONS = frozenset(
    "abs avg cast ceil ceiling char coalesce concat concat_ws count date datetime "
    "floor format glob group_concat hex if ifnull iif instr julianday length like "
    "likelihood likely lower ltrim max min nullif printf replace round rtrim "
    "sign strftime substr substring sum time total trim typeof unicode unixepoch "
    "unlikely upper case".split()
)
_MAX_SQL_BYTES = 65_536
MAX_VM_STEPS = 50_000_000
_SYNTAX_FUNCTIONS = (exp.And, exp.Or, exp.Exists)


@dataclass(frozen=True)
class QueryResult:
    """Structured result of a bounded, trusted-database query execution."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool


def strip_model_wrapper(sql: str) -> str:
    """Remove exactly a common Markdown fence; never try to extract prose."""

    candidate = sql.strip()
    if candidate.lower().startswith("sql:"):
        candidate = candidate[4:].lstrip()
    if candidate.startswith(_CODE_FENCE) and candidate.endswith(_CODE_FENCE):
        candidate = _FENCE.sub("", candidate).strip()
    return candidate


def validate_readonly_sql(sql: str) -> str:
    """Validate and return the original SQLite query or raise UnsafeSQL.

    The validator intentionally has a narrow contract. It permits a single
    SELECT or CTE/set-operation query; it does not try to be a general SQL
    sanitizer. The executor applies a separate SQLite authorizer as defense in
    depth.
    """

    candidate = strip_model_wrapper(sql)
    if not candidate:
        raise UnsafeSQL("empty SQL output")
    if len(candidate) > _MAX_SQL_BYTES or len(candidate.encode("utf-8")) > _MAX_SQL_BYTES:
        raise UnsafeSQL("SQL exceeds the 64 KiB input limit")

    try:
        expressions = sqlglot.parse(candidate, read="sqlite")
    except (sqlglot.errors.SqlglotError, RecursionError) as exc:
        raise UnsafeSQL(f"SQL parse failed: {exc}") from exc

    if len(expressions) != 1 or expressions[0] is None:
        raise UnsafeSQL("exactly one SQL statement is required")

    expression = expressions[0]
    if not isinstance(expression, _ROOT_TYPES):
        raise UnsafeSQL("only SELECT/CTE read queries are allowed")
    if any(isinstance(node, _DISALLOWED_NODES) for node in expression.walk()):
        raise UnsafeSQL("statement contains a non-read-only SQL operation")

    for node in expression.find_all(exp.Func):
        # SQLGlot represents these SQL predicates as Func subclasses even
        # though SQLite does not dispatch them through SQLITE_FUNCTION.
        # Exempt exact syntax types, never arbitrary function-name strings.
        if type(node) in _SYNTAX_FUNCTIONS:
            continue
        name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
        if name.lower() not in _FUNCTIONS:
            raise UnsafeSQL(f"function is outside the analytics allowlist: {name}")

    # Parsing establishes the boundary; do not transpile model SQL for execution.
    # SQLGlot's SQLite generator can silently drop named CTE output columns,
    # changing the query's meaning. Metrics must score the actual model output.
    return candidate.rstrip(";").strip()


def _readonly_authorizer(
    action_code: int,
    _argument1: str | None,
    _argument2: str | None,
    _database_name: str | None,
    _trigger_or_view: str | None,
) -> int:
    """Allow only the authorizer operations a plain SELECT needs."""

    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
    }
    if action_code == sqlite3.SQLITE_FUNCTION:
        return (
            sqlite3.SQLITE_OK if (_argument2 or "").lower() in _FUNCTIONS else sqlite3.SQLITE_DENY
        )
    recursive = getattr(sqlite3, "SQLITE_RECURSIVE", None)
    if recursive is not None:
        allowed.add(recursive)
    return sqlite3.SQLITE_OK if action_code in allowed else sqlite3.SQLITE_DENY


def execute_readonly_sql(
    database: Path,
    sql: str,
    *,
    max_rows: int = 1_000,
    max_vm_steps: int = 1_000_000,
    max_seconds: float = 5.0,
    max_result_bytes: int = 1_048_576,
) -> QueryResult:
    """Execute on a trusted SQLite file in a fresh, time-limited worker.

    database is an internally selected benchmark path, never an arbitrary
    model-supplied path. The worker has a 64 MiB SQLite heap limit, bounded
    values/results and VM steps; its parent enforces elapsed time. This is not
    an OS sandbox for an attacker-controlled database or a native SQLite bug.
    """

    for name, value, upper in (
        ("max_rows", max_rows, 10_000),
        ("max_vm_steps", max_vm_steps, MAX_VM_STEPS),
        ("max_result_bytes", max_result_bytes, 16_777_216),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
            raise ValueError(f"{name} must be an integer between 1 and {upper}")
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (float, int))
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= 30
    ):
        raise ValueError("max_seconds must be finite, positive, and at most 30")
    if not database.is_file():
        raise FileNotFoundError(database)

    canonical_sql = validate_readonly_sql(sql)
    job = {
        "database": str(database.resolve()),
        "sql": canonical_sql,
        "max_rows": max_rows,
        "max_vm_steps": max_vm_steps,
        "max_result_bytes": max_result_bytes,
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "project01.sql_worker"],
            input=json.dumps(job),
            text=True,
            capture_output=True,
            timeout=max_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise UnsafeSQL("query exceeded the worker elapsed-time limit") from exc
    if completed.returncode != 0:
        raise UnsafeSQL("SQLite worker failed within its resource limits")
    try:
        payload = json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise UnsafeSQL("SQLite worker returned invalid output") from exc
    if "error" in payload:
        raise UnsafeSQL(payload["error"])
    rows = tuple(
        tuple(base64.b64decode(v["bytes"]) if isinstance(v, dict) else v for v in row)
        for row in payload["rows"]
    )
    return QueryResult(tuple(payload["columns"]), rows, payload["truncated"])


def _execute_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Worker-only execution: no model work, network access, or writable DB URI."""

    database = Path(job["database"])
    connection_uri = database.as_uri() + "?mode=ro"
    connection = sqlite3.connect(connection_uri, uri=True)
    steps = 0
    # Divide the budget exactly so non-multiples of 1,000 never run past it.
    interval = math.gcd(1_000, job["max_vm_steps"])

    def progress() -> int:
        nonlocal steps
        steps += interval
        return int(steps >= job["max_vm_steps"])

    try:
        if hasattr(connection, "enable_load_extension"):
            connection.enable_load_extension(False)
        # These are trusted internal setup commands, before the authorizer.
        # The heap setting affects this fresh worker only. Memory temp storage
        # keeps sorts inside that SQLite heap budget rather than spilling disk.
        connection.execute("PRAGMA hard_heap_limit=67108864")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA query_only=ON")
        for category, limit in (
            (sqlite3.SQLITE_LIMIT_LENGTH, min(job["max_result_bytes"], 1_048_576)),
            (sqlite3.SQLITE_LIMIT_SQL_LENGTH, _MAX_SQL_BYTES),
            (sqlite3.SQLITE_LIMIT_COLUMN, 200),
            (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100),
            (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 50),
            (sqlite3.SQLITE_LIMIT_ATTACHED, 0),
        ):
            connection.setlimit(category, limit)
        connection.set_authorizer(_readonly_authorizer)
        connection.set_progress_handler(progress, interval)
        cursor = connection.execute(job["sql"])
        columns = tuple(column[0] for column in cursor.description or ())
        rows = []
        size = len(json.dumps(columns).encode("utf-8"))
        truncated = False
        for row in cursor:
            if len(rows) == job["max_rows"]:
                truncated = True
                break
            values = [
                {"bytes": base64.b64encode(v).decode("ascii")} if isinstance(v, bytes) else v
                for v in row
            ]
            size += len(json.dumps(values).encode("utf-8"))
            if size > job["max_result_bytes"]:
                raise UnsafeSQL("query exceeded the total result byte limit")
            rows.append(values)
        return {"columns": columns, "rows": rows, "truncated": truncated}
    except (sqlite3.DatabaseError, MemoryError, UnsafeSQL) as exc:
        return {"error": f"SQLite rejected read-only query: {exc}"}
    finally:
        connection.close()
