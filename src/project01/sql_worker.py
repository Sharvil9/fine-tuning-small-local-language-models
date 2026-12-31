"""Private fresh-process entrypoint for bounded SQLite evaluation."""

from __future__ import annotations

import json
import sys

from project01.sql_safety import _execute_worker

if __name__ == "__main__":
    try:
        result = _execute_worker(json.load(sys.stdin))
    except Exception as exc:
        result = {"error": f"SQLite worker failed: {type(exc).__name__}: {exc}"}
    print(json.dumps(result))
