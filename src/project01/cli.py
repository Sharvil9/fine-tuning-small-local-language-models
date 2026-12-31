"""Small foundation CLI; it does not load or call an LLM yet."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from project01.preflight import collect_preflight
from project01.sql_safety import UnsafeSQL, execute_readonly_sql, validate_readonly_sql


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _add_preflight_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "preflight",
        help="report local capability without downloading a model",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--output", type=Path, help="also save JSON; refuses to overwrite")
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="fail unless MLX GPU checks pass",
    )


def _add_validation_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "validate-sql",
        help="validate one read-only SQLite SELECT/CTE query",
    )
    parser.add_argument("--sql", required=True, help="model output to validate")


def _add_execution_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "execute-sql",
        help="safely execute a query against a trusted local SQLite file",
    )
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--sql", required=True)
    parser.add_argument("--max-rows", type=int, default=1_000)
    parser.add_argument("--max-vm-steps", type=int, default=1_000_000)
    parser.add_argument("--max-seconds", type=float, default=3.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="project01")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_preflight_parser(subparsers)
    _add_validation_parser(subparsers)
    _add_execution_parser(subparsers)
    data_parser = subparsers.add_parser(
        "prepare-data", help="audit and partition official Spider data"
    )
    data_parser.add_argument("--source", type=Path, required=True)
    data_parser.add_argument("--output", type=Path, required=True)
    data_parser.add_argument("--seed", type=int, default=42)
    data_parser.add_argument("--validation-fraction", type=float, default=0.15)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "preflight":
        facts = collect_preflight(_project_root())
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(facts, handle, sort_keys=True, indent=2)
                handle.write("\n")
        print(json.dumps(facts, sort_keys=True, indent=2))
        return 0 if not args.require_native or facts["native_mlx_ready"] else 2

    try:
        if args.command == "prepare-data":
            from project01.data import prepare_spider

            manifest = prepare_spider(
                args.source,
                args.output,
                seed=args.seed,
                validation_fraction=args.validation_fraction,
            )
            print(
                json.dumps(
                    {
                        "manifest": str(args.output / "manifest.json"),
                        "counts": manifest["counts"],
                        "checks": manifest["checks"],
                        "removed_duplicates": len(manifest["removed_training_records"]),
                    },
                    sort_keys=True,
                    indent=2,
                )
            )
            return 0
        if args.command == "validate-sql":
            print(json.dumps({"valid": True, "sql": validate_readonly_sql(args.sql)}))
            return 0
        if args.command == "execute-sql":
            result = execute_readonly_sql(
                args.database,
                args.sql,
                max_rows=args.max_rows,
                max_vm_steps=args.max_vm_steps,
                max_seconds=args.max_seconds,
            )
            print(
                json.dumps(
                    {
                        "columns": result.columns,
                        "rows": result.rows,
                        "truncated": result.truncated,
                    },
                    default=str,
                )
            )
            return 0
    except (UnsafeSQL, FileNotFoundError, ValueError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}))
        return 2

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
