#!/usr/bin/env python3
"""Score the four frozen M11 inference cells, without loading a model."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import sqlglot
from run_base_pilot import AUDIT, MANIFEST, VALID, persist
from run_frozen_cohort import (
    GENERATION,
    POLICY_SHA,
    REVISION,
    ROOT,
    SAFETY,
    build_databases,
    database_hash,
    sha,
)
from run_paired_cohort_evaluation import read_json, read_jsonl, runtime_versions

from project01.evaluation import PredictionRun, _interval, score_paired
from project01.prediction_format import POLICY_ID, normalize_prediction
from project01.sql_safety import UnsafeSQL, execute_readonly_sql

RUN = ROOT / "runs/prompt-ablation-297-20261110"
BASE_CONFIG = ROOT / "runs/base-cohort-210-20261109/config.json"
RESULTS_JSON = ROOT / "evidence/prompt-ablation-results-20261110.json"
RESULTS_MD = ROOT / "evidence/prompt-ablation-results-20261110.md"
ADAPTER_SHA = "0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93"
CELLS = {
    "A": {"model": "base", "prompt": "original"},
    "B": {"model": "base", "prompt": "revised"},
    "C": {"model": "adapter", "prompt": "original"},
    "D": {"model": "adapter", "prompt": "revised"},
}
CONTRASTS = {"D-C": ("C", "D"), "B-A": ("A", "B"), "D-B": ("B", "D"), "C-A": ("A", "C")}
BOOTSTRAP = {"samples": 10_000, "seed": 42}
THRESHOLDS = {
    "accuracy_gain_pp": 5,
    "cluster_ci_lower_gt_pp": 0,
    "join_gain_pp": 5,
    "max_nonjoin_loss_pp": 2,
    "max_regression_percent": 8,
    "min_validator_percent": 98,
    "min_raw_format_percent": 95,
    "min_completed_vs_control_delta": 0,
    "max_unfinished": 0,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def identity(rows: list[dict]) -> list[tuple[str, str]]:
    return [(r["source_id"], r["db_id"]) for r in rows]


def check_files(root: Path, files: dict[str, str]) -> None:
    for name, expected in files.items():
        relative = Path(name)
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            f"locked path escapes its directory: {name}",
        )
        path = (root / relative).resolve(strict=True)
        require(
            path.is_relative_to(root) and sha(path) == expected,
            f"locked artifact missing or changed: {name}",
        )


def read_inputs(run: Path, lock_sha: str) -> tuple[dict, dict, dict[str, Path]]:
    lock = run / "preregistration.json"
    require(sha(lock) == lock_sha, "preregistration does not match the pre-inference digest")
    prereg = read_json(lock)
    require(
        prereg["cells"] == CELLS
        and prereg["generation"] == GENERATION
        and prereg["bootstrap"] == BOOTSTRAP
        and prereg["thresholds"] == THRESHOLDS
        and prereg["base_revision"] == REVISION
        and prereg["adapter_sha256"] == ADAPTER_SHA,
        "preregistered conditions, thresholds, model or bootstrap differ",
    )
    shared = prereg["base_shared"]
    require(
        shared == read_json(BASE_CONFIG)["shared"]
        and shared["base_revision"] == REVISION
        and shared["decoding"] == GENERATION
        and shared["safety"] == SAFETY
        and shared["scoring_policy"] == POLICY_ID,
        "registered model, decoding or SQL policy differs",
    )
    project_files = prereg["project_files"]
    policy_files = {
        "src/project01/evaluation.py": shared["scorer_sha256"],
        "src/project01/prediction_format.py": shared["normalizer_sha256"],
        "src/project01/sql_safety.py": shared["validator_sha256"],
        "src/project01/sql_worker.py": shared["sql_worker_sha256"],
        "docs/scoring-policy-single-fence-v1.md": POLICY_SHA,
    }
    require(
        all(project_files.get(name) == digest for name, digest in policy_files.items())
        and str(Path(__file__).relative_to(ROOT)) in project_files
        and all(
            str(path.relative_to(ROOT)) in project_files
            for path in (VALID, MANIFEST, AUDIT, BASE_CONFIG)
        ),
        "registered scoring, normalization and source inputs must be hash-locked",
    )
    check_files(ROOT, project_files)
    require(
        {"cohort.json", "prompts-original.jsonl", "prompts-revised.jsonl"}
        <= prereg["artifacts"].keys(),
        "cohort and both prompt manifests must be hash-locked",
    )
    check_files(run, prereg["artifacts"])
    cohort = read_json(run / "cohort.json")
    cases = cohort["cases"]
    require(
        len(cases) == len({r["source_id"] for r in cases}) == 297
        and len({r["db_id"] for r in cases}) == 21
        and sum(row["gold_join"] for row in cases) == 130,
        "frozen case or cluster allocation differs",
    )
    valid = {r["source_id"]: r for r in read_jsonl(VALID)}
    audit = {r["source_id"]: r for r in read_json(AUDIT)["results"]}
    for row in cases:
        source = valid[row["source_id"]]
        gold = audit[row["source_id"]]
        require(
            all(row[key] == source[key] for key in ("db_id", "question", "query"))
            and gold["status"] == "success"
            and row["gold_empty"] is gold["empty"]
            and row["gold_join"]
            is bool(sqlglot.parse_one(row["query"], read="sqlite").find(sqlglot.exp.Join)),
            f"prepared gold, JOIN label or empty-result audit differs: {row['source_id']}",
        )
    dbs, before = build_databases(cases, read_json(MANIFEST))
    require(before == cohort["database_sha256"], "database snapshots differ from the frozen cohort")
    return prereg, cohort, dbs


def read_cells(run: Path, prereg: dict, lock_sha: str, cases: list[dict]) -> tuple[dict, dict]:
    rows_by_cell, provenance = {}, {}
    expected_ids = identity(cases)
    prompt_rows = {}
    for variant in ("original", "revised"):
        name = f"prompts-{variant}.jsonl"
        prompt_rows[variant] = read_jsonl(run / name)
        require(
            identity(prompt_rows[variant]) == expected_ids,
            f"prompt {variant} case order differs",
        )
    for cell, condition in CELLS.items():
        path = run / cell
        config = read_json(path / "config.json")
        summary = read_json(path / "summary.json")
        prompt_name = f"prompts-{condition['prompt']}.jsonl"
        expected_config = {
            "cell": cell,
            **condition,
            "preregistration_sha256": lock_sha,
            "cohort_sha256": prereg["artifacts"]["cohort.json"],
            "prompt_sha256": prereg["artifacts"][prompt_name],
            "base_revision": REVISION,
            "adapter_sha256": ADAPTER_SHA if condition["model"] == "adapter" else None,
            "generation": GENERATION,
            "shared": {
                **prereg["base_shared"],
                "prompt_sha256": prereg["artifacts"][prompt_name],
            },
            "versions": runtime_versions(),
            "batch_size": 1,
            "expected_case_count": len(cases),
            "script_sha256": prereg["project_files"]["scripts/run_prompt_ablation_cell.py"],
        }
        require(
            all(config.get(key) == val for key, val in expected_config.items()),
            f"cell {cell} does not match the frozen configuration",
        )
        hashes = {
            name: sha(path / name)
            for name in ("config.json", "predictions.jsonl", "events.jsonl", "summary.json")
        }
        require(
            summary["cell"] == cell
            and summary["status"] == "completed"
            and summary["case_count"] == summary["expected_case_count"] == len(cases)
            and summary["preregistration_sha256"] == lock_sha
            and summary["config_sha256"] == hashes["config.json"]
            and summary["predictions_sha256"] == hashes["predictions.jsonl"]
            and summary["events_sha256"] == hashes["events.jsonl"],
            f"cell {cell} is incomplete or artifact hashes do not match its summary",
        )
        events = read_jsonl(path / "events.jsonl")
        loaded = [event for event in events if event["stage"] == "model_loaded"]
        checked = [event for event in events if event["stage"] == "all_prompt_tokens_verified"]
        require(
            events[0]["stage"] == "started"
            and events[0]["pid"] == config["pid"]
            and len(loaded) == len(checked) == 1
            and loaded[0]["adapter_tensors_verified"]
            == (112 if condition["model"] == "adapter" else 0)
            and checked[0]["count"] == len(cases)
            and events[-1]["stage"] == "finished"
            and events[-1]["status"] == "completed",
            f"cell {cell} has no matching model/token runtime evidence",
        )
        rows = read_jsonl(path / "predictions.jsonl")
        require(
            identity(rows) == expected_ids
            and all(
                row["prompt_token_ids"] == prompt["prompt_token_ids"]
                and isinstance(row["output"], str)
                and isinstance(row["finish_reason"], str)
                and bool(row["finish_reason"])
                for row, prompt in zip(rows, prompt_rows[condition["prompt"]], strict=True)
            )
            and Counter(r["finish_reason"] for r in rows) == summary["finish_reason_counts"],
            f"cell {cell} raw predictions, prompt tokens or finish reasons differ",
        )
        rows_by_cell[cell] = rows
        provenance[cell] = {"hashes": hashes, "configuration": config, "summary": summary}
    return rows_by_cell, provenance


def registered_scores(
    cases: list[dict],
    dbs: dict[str, Path],
    prereg: dict,
    cells: dict,
) -> dict[str, dict]:
    scores = {}
    for label, (left, right) in (("C-A", ("A", "C")), ("D-B", ("B", "D"))):
        variant = CELLS[left]["prompt"]
        shared = {
            **prereg["base_shared"],
            "prompt_sha256": prereg["artifacts"][f"prompts-{variant}.jsonl"],
        }

        def predictions(cell: str, adapter: str | None, config: dict) -> PredictionRun:
            return PredictionRun(
                predictions={r["source_id"]: r["output"] for r in cells[cell]},
                shared=config,
                adapter=adapter,
                finish_reasons={r["source_id"]: r["finish_reason"] for r in cells[cell]},
            )

        scores[label] = score_paired(
            cases,
            dbs,
            predictions(left, None, shared),
            predictions(right, ADAPTER_SHA, shared),
            bootstrap_samples=BOOTSTRAP["samples"],
            seed=BOOTSTRAP["seed"],
        )
    return scores


def classify_failure(status: str, error: str) -> str:
    message = error.casefold()
    if status != "execution_error":
        return status
    if any(
        pattern in message
        for pattern in (
            "no such table",
            "no such column",
            "ambiguous column",
            "has no column",
        )
    ):
        return "sqlite_schema_binding"
    if any(
        pattern in message
        for pattern in (
            "misuse of aggregate",
            "wrong number of arguments",
            "group by",
        )
    ):
        return "sqlite_aggregate_or_argument_misuse"
    if any(pattern in message for pattern in ("limit", "interrupted", "resource", "memory")):
        return "sqlite_resource_limit"
    return "sqlite_other_execution_error"


def case_results(
    cases: list[dict],
    cells: dict,
    scores: dict[str, dict],
    dbs: dict[str, Path],
) -> list[dict]:
    output = []
    for index, case in enumerate(cases):
        results = {}
        for cell, pair, side in (
            ("A", "C-A", "base"),
            ("B", "D-B", "base"),
            ("C", "C-A", "adapted"),
            ("D", "D-B", "adapted"),
        ):
            row = cells[cell][index]
            outcome = scores[pair]["cases"][index][side]
            raw = row["output"]
            normalized, error = None, None
            if outcome["validator_pass"]:
                normalized, bare = normalize_prediction(raw)
                require(bare == outcome["raw_format_accepted"], "normalization replay differs")
            elif row["finish_reason"] == "stop":
                try:
                    normalize_prediction(raw)
                except (UnsafeSQL, ValueError) as exc:
                    error = str(exc)
                else:
                    raise ValueError("registered validator failure did not reproduce")
            status = outcome["status"]
            if status == "execution_error":
                require(normalized is not None, "execution error missing validated SQL")
                try:
                    execute_readonly_sql(dbs[case["db_id"]], normalized, **SAFETY)
                except (UnsafeSQL, OSError, ValueError) as exc:
                    error = str(exc)
                else:
                    # This second execution is diagnostic and cannot replace the score.
                    error = "diagnostic replay did not reproduce the registered execution error"
            failure = None
            if not outcome["correct"]:
                failure = classify_failure(
                    status if status != "scored" else "wrong_result", error or ""
                )
            results[cell] = {
                **outcome,
                "raw_output": raw,
                "finish_reason": row["finish_reason"],
                "normalized_sql": normalized,
                "failure_category": failure,
                "diagnostic_error": error,
            }
            require(
                not outcome["correct"] or outcome["empty_match"] == case["gold_empty"],
                f"reference-empty audit differs for {case['source_id']}",
            )
        transitions = {}
        for label, (left, right) in CONTRASTS.items():
            transitions[label] = {
                (False, True): "correction",
                (True, False): "regression",
                (True, True): "both_correct",
                (False, False): "both_incorrect",
            }[results[left]["correct"], results[right]["correct"]]
        output.append(
            {
                **{
                    k: case[k]
                    for k in ("source_id", "db_id", "question", "query", "gold_join", "gold_empty")
                },
                "conditions": results,
                "transitions": transitions,
            }
        )
    return output


def count_correct(rows: list[dict], cell: str) -> int:
    return sum(row["conditions"][cell]["correct"] for row in rows)


def metrics(rows: list[dict], cell: str) -> dict:
    outcomes = [r["conditions"][cell] for r in rows]
    flags = Counter(o["status"] for o in outcomes)
    nonempty = [row for row in rows if not row["gold_empty"]]
    join = [row for row in rows if row["gold_join"]]
    nonjoin = [row for row in rows if not row["gold_join"]]
    return {
        "n": len(rows),
        "correct": count_correct(rows, cell),
        "join_n": len(join),
        "join_correct": count_correct(join, cell),
        "nonjoin_n": len(nonjoin),
        "nonjoin_correct": count_correct(nonjoin, cell),
        "nonempty_n": len(nonempty),
        "nonempty_correct": count_correct(nonempty, cell),
        "raw_format_accepted": sum(o["raw_format_accepted"] for o in outcomes),
        "validator_pass": sum(o["validator_pass"] for o in outcomes),
        "completed_executions": flags["scored"],
        "sqlite_errors": flags["execution_error"],
        "unfinished": flags["generation_truncated_or_unfinished"],
        "empty_matches": sum(o["empty_match"] for o in outcomes),
        "failure_categories": dict(
            sorted(
                Counter(o["failure_category"] for o in outcomes if o["failure_category"]).items()
            )
        ),
        "finish_reasons": dict(sorted(Counter(o["finish_reason"] for o in outcomes).items())),
    }


def cluster_stats(rows: list[dict], deltas: list[int]) -> dict:
    groups: dict[str, list[int]] = {}
    for row, delta in zip(rows, deltas, strict=True):
        groups.setdefault(row["db_id"], []).append(delta)
    ordered = [groups[db] for db in sorted(groups)]
    require(len(ordered) >= 2, "database-cluster bootstrap needs at least two clusters")
    return {
        "n": len(rows),
        "clusters": len(ordered),
        "delta_pp": 100 * sum(deltas) / len(rows),
        "ci_pp": list(_interval(ordered, BOOTSTRAP["samples"], BOOTSTRAP["seed"])),
        "per_database_delta_pp": {
            db: 100 * sum(vals) / len(vals) for db, vals in sorted(groups.items())
        },
    }


def correctness_deltas(rows: list[dict], left: str, right: str) -> list[int]:
    return [
        int(r["conditions"][right]["correct"]) - int(r["conditions"][left]["correct"]) for r in rows
    ]


def comparisons(rows: list[dict], scores: dict[str, dict]) -> dict:
    result = {}
    for label, (left, right) in CONTRASTS.items():
        values = correctness_deltas(rows, left, right)
        join_values = [v for r, v in zip(rows, values, strict=True) if r["gold_join"]]
        nonjoin_values = [v for r, v in zip(rows, values, strict=True) if not r["gold_join"]]
        require(bool(join_values) and bool(nonjoin_values), "missing frozen gold subgroup")
        stat = cluster_stats(rows, values)
        stat.update(
            corrections=values.count(1),
            regressions=values.count(-1),
            ties=values.count(0),
            join_delta_pp=100 * sum(join_values) / len(join_values),
            nonjoin_delta_pp=100 * sum(nonjoin_values) / len(nonjoin_values),
        )
        if label in scores:
            registered = scores[label]
            require(
                stat["ci_pp"] == registered["paired_database_bootstrap_95_ci_percentage_points"]
                and stat["delta_pp"] == registered["delta_percentage_points"]
                and stat["corrections"] == registered["adapted_wins"]
                and stat["regressions"] == registered["adapted_losses"],
                f"{label} case and cluster comparisons disagree with registered score",
            )
        result[label] = stat
    interaction = [
        adapted - base
        for adapted, base in zip(
            correctness_deltas(rows, "C", "D"),
            correctness_deltas(rows, "A", "B"),
            strict=True,
        )
    ]
    result["(D-C)-(B-A)"] = cluster_stats(rows, interaction)
    return result


def gate_results(stats: dict, comparison: dict) -> dict[str, bool]:
    control, treatment = stats["C"], stats["D"]
    n = treatment["n"]
    return {
        "Execution gain ≥ +5 pp": 100 * (treatment["correct"] - control["correct"]) >= 5 * n,
        "95% database-cluster lower bound > 0 pp": comparison["ci_pp"][0] > 0,
        "Gold-JOIN gain ≥ +5 pp": 100 * (treatment["join_correct"] - control["join_correct"])
        >= 5 * treatment["join_n"],
        "Gold-non-JOIN loss ≤ 2 pp": 100
        * (treatment["nonjoin_correct"] - control["nonjoin_correct"])
        >= -2 * treatment["nonjoin_n"],
        "Regressions ≤ 8%": 100 * comparison["regressions"] <= 8 * n,
        "Normalized validator acceptance ≥ 98%": 100 * treatment["validator_pass"] >= 98 * n,
        "Raw-format acceptance ≥ 95%": 100 * treatment["raw_format_accepted"] >= 95 * n,
        "Completed executions ≥ C": treatment["completed_executions"]
        >= control["completed_executions"],
        "Zero unfinished generations": treatment["unfinished"] == 0,
    }


def query_changes(rows: list[dict]) -> dict:
    stats: Counter[str] = Counter()
    for row in rows:
        c, d = (row["conditions"][key] for key in ("C", "D"))
        if c["raw_output"] != d["raw_output"]:
            stats["raw_output_changed"] += 1
        original, revised = (item["normalized_sql"] for item in (c, d))
        if original is None or revised is None:
            continue
        original, revised = (
            sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite", normalize=True)
            for sql in (original, revised)
        )
        stats["both_accepted"] += 1
        if original != revised:
            stats["canonical_sql_changed"] += 1
            if c["correct"] != d["correct"]:
                stats["canonical_sql_changed_and_correctness_flipped"] += 1
    return dict(stats)


def ratio(count: int, n: int) -> str:
    return f"{count}/{n} ({100 * count / n:.2f}%)" if n else "n/a (empty subgroup)"


def gate_observations(stats: dict, primary: dict) -> list[str]:
    c, d = stats["C"], stats["D"]
    return [
        f"{primary['delta_pp']:+.2f} pp",
        f"{primary['ci_pp'][0]:+.2f} pp",
        f"{primary['join_delta_pp']:+.2f} pp",
        f"{primary['nonjoin_delta_pp']:+.2f} pp",
        ratio(primary["regressions"], d["n"]),
        ratio(d["validator_pass"], d["n"]),
        ratio(d["raw_format_accepted"], d["n"]),
        f"D {d['completed_executions']} / C {c['completed_executions']}",
        str(d["unfinished"]),
    ]


def render_report(result: dict, run: Path, result_sha: str) -> str:
    conditions, effects = result["metrics"], result["contrasts"]
    primary, base = effects["D-C"], effects["B-A"]
    interaction = effects["(D-C)-(B-A)"]
    lo, hi = primary["ci_pp"]
    i_lo, i_hi = interaction["ci_pp"]
    changes = result["primary_sql_changes"]
    successful = all(result["gates"].values())
    verdict = "PROCEED" if successful else "RECONSIDER"
    finished = "satisfied every preregistered gate" if successful else "was unsuccessful"
    n = primary["n"]
    out = [
        "# Project 01 M11 — Schema-binding prompt ablation results",
        "",
        f"**{verdict}.** The intervention {finished}. On the fixed adapter, "
        f"the revised prompt changed registered execution accuracy by "
        f"**{primary['delta_pp']:+.2f} pp** (paired database-cluster 95% interval "
        f"**[{lo:+.2f}, {hi:+.2f}] pp**, {primary['clusters']} clusters). "
        f"There were **{primary['corrections']} corrections** and "
        f"**{primary['regressions']}/{n} regressions**.",
        "",
        "## Setup and evidence",
        "",
        "**Case-held-out, schema-seen internal diagnostic evaluation.** All 297 cases "
        "came from 21 historically exposed validation databases. This design cannot "
        "establish gains on unseen schemas or an untouched test set.",
        "",
        f"- Pinned Gemma revision `{REVISION}` and step-1,100 adapter `{ADAPTER_SHA}`.",
        "- A is base/original, B base/revised, C adapter/original, D adapter/revised. "
        "Only the preregistered schema-binding instruction changes between prompt arms.",
        "- Greedy, seed 42, 256 new tokens, no retries, identical tokenizer and SQL caps. "
        "The `single-fence-v1` normalizer and scorer remain unchanged.",
        "- Registered `score_paired` scored A/C and B/D within identical prompt arms. "
        "Cross-prompt contrasts and interaction apply its existing `_interval` to paired "
        "case-level correctness differences. All 10,000 draws resample whole database "
        "clusters with replacement, preserving pairing and weighting by case count.",
        f"- Preregistration SHA-256 `{result['preregistration_sha256']}`. "
        f"Cohort SHA-256 `{result['cohort_sha256']}`.",
        f"- [Run artifacts](../{run.relative_to(ROOT)}/) and "
        f"[case-level JSON](prompt-ablation-results-20261110.json) "
        f"(SHA-256 `{result_sha}`).",
        "",
        "| Cell | Raw format | Validator | Completed SQL | SQLite errors | Execution accuracy "
        "| Nonempty-gold accuracy | Empty matches | JOIN accuracy | non-JOIN accuracy | "
        "Unfinished |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, s in conditions.items():
        total = s["n"]
        out.append(
            f"| {cell} | {ratio(s['raw_format_accepted'], total)} | "
            f"{ratio(s['validator_pass'], total)} | {ratio(s['completed_executions'], total)} | "
            f"{s['sqlite_errors']} | {ratio(s['correct'], total)} | "
            f"{ratio(s['nonempty_correct'], s['nonempty_n'])} | {s['empty_matches']} | "
            f"{ratio(s['join_correct'], s['join_n'])} | "
            f"{ratio(s['nonjoin_correct'], s['nonjoin_n'])} | {s['unfinished']} |"
        )
    out += [
        "",
        "Empty matches count in registered accuracy. Nonempty-gold accuracy excludes every "
        "empty gold reference on both sides. Invalid SQL, execution failures and unfinished "
        "outputs remain in the registered denominator.",
        "",
        "## Paired effects",
        "",
        "| Contrast | Delta pp | 95% cluster interval pp | JOIN delta pp | non-JOIN delta pp "
        "| Corrections | Regressions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in CONTRASTS:
        d = effects[label]
        out.append(
            f"| {label} | {d['delta_pp']:+.2f} | [{d['ci_pp'][0]:+.2f}, {d['ci_pp'][1]:+.2f}] | "
            f"{d['join_delta_pp']:+.2f} | {d['nonjoin_delta_pp']:+.2f} | "
            f"{d['corrections']} | {d['regressions']} |"
        )
    interaction_text = (
        "The descriptive interaction interval excludes zero."
        if i_lo > 0 or i_hi < 0
        else "The descriptive interaction interval includes zero."
    )
    out += [
        "",
        f"The prompt effect is {primary['delta_pp']:+.2f} pp on the adapter and "
        f"{base['delta_pp']:+.2f} pp on the base. The paired difference-in-differences "
        f"is **{interaction['delta_pp']:+.2f} pp** with interval [{i_lo:+.2f}, "
        f"{i_hi:+.2f}] pp. {interaction_text} This is a secondary diagnostic.",
        "",
        "## Per-database execution accuracy",
        "",
        "| Database | Cases | A | B | C | D | D−C pp | B−A pp | D−B pp | C−A pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for db, item in result["per_database"].items():
        values = " | ".join(ratio(item["correct"][cell], item["n"]) for cell in CELLS)
        deltas = " | ".join(
            f"{effects[label]['per_database_delta_pp'][db]:+.2f}" for label in CONTRASTS
        )
        out.append(f"| {db} | {item['n']} | {values} | {deltas} |")
    out += [
        "",
        "## Failure categories and SQL construction",
        "",
        "| Mutually exclusive failure category | A | B | C | D | D−C count |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    categories = sorted({k for v in conditions.values() for k in v["failure_categories"]})
    for category in categories:
        counts = [conditions[cell]["failure_categories"].get(category, 0) for cell in CELLS]
        out.append(
            f"| `{category}` | {' | '.join(map(str, counts))} | {counts[3] - counts[2]:+d} |"
        )
    out += [
        "",
        f"For C versus D, {changes.get('canonical_sql_changed', 0)} of "
        f"{changes.get('both_accepted', 0)} pairs accepted in both conditions had different "
        "case-normalized SQLite AST renderings. "
        f"{changes.get('canonical_sql_changed_and_correctness_flipped', 0)} of those changed "
        "registered correctness. This distinguishes changed SQL bodies from wrapper-only "
        "changes, without establishing semantic equivalence or attributing a reasoning cause.",
        "",
        "SQLite error categories describe diagnostics from bounded replay of the registered "
        "execution failures. Replay supplies error text and never overrides original scores. "
        "Wrong results may have multiple semantic causes.",
        "",
        "## Preregistered success gates",
        "",
        "| D versus C criterion | Observed | Status |",
        "|---|---:|---|",
    ]
    out += [
        f"| {label} | {measured} | {'PASS' if ok else 'FAIL'} |"
        for (label, ok), measured in zip(
            result["gates"].items(),
            gate_observations(conditions, primary),
            strict=True,
        )
    ]
    out += [
        "",
        "## Interpretation and next milestone",
        "",
        f"1. **Adapter accuracy.** Observed effect {primary['delta_pp']:+.2f} pp. "
        + (
            "All preregistered criteria passed."
            if successful
            else "The preregistered criteria did not all pass."
        ),
        f"2. **JOIN accuracy.** Observed effect {primary['join_delta_pp']:+.2f} pp.",
        f"3. **Non-JOIN accuracy.** Observed effect {primary['nonjoin_delta_pp']:+.2f} pp.",
        f"4. **Base prompt effect.** Observed effect {base['delta_pp']:+.2f} pp.",
        f"5. **Prompt × adapter.** {interaction_text} The estimate uses all four paired cells.",
        "6. **Construction versus formatting.** Compare the normalized-SQL change counts, "
        "execution transitions and raw-format metrics above. Format acceptance alone is "
        "insufficient evidence of better SQL.",
        "7. **Failure modes.** The signed changes in the category table describe shifts "
        "in scorer outcomes, with schema-binding errors separated from general wrong results.",
        f"8. **Success criteria.** {'All passed' if successful else 'At least one failed'}.",
        "9. **Generalization.** These cases cannot establish a prompt gain on unseen schemas. "
        "Single-database execution permits coincidental result matches, including empty matches. "
        "The 21-cluster intervals are internal diagnostics.",
        "",
        "Next action: review the four frozen results and the changed-query cases. "
        "Reserve a separate authorized evaluation before any further prompt tuning or "
        "generalization claim. Keep this cohort closed, public dev frozen, and training stopped.",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prereg-sha256", required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    require(run == RUN, "M11 scoring only accepts the frozen run directory")
    outputs = {
        "C-A": run / "registered-score-original.json",
        "D-B": run / "registered-score-revised.json",
    }
    require(
        not any(p.exists() for p in (*outputs.values(), RESULTS_JSON, RESULTS_MD)),
        "M11 scoring artifacts already exist",
    )
    prereg, cohort, dbs = read_inputs(run, args.prereg_sha256)
    cases = cohort["cases"]
    cells, provenance = read_cells(run, prereg, args.prereg_sha256, cases)
    scores = registered_scores(cases, dbs, prereg, cells)
    require(
        all(
            score["database_sha256"] == cohort["database_sha256"]
            and identity(score["cases"]) == identity(cases)
            for score in scores.values()
        ),
        "registered scoring disagrees with frozen database hashes or case order",
    )
    rows = case_results(cases, cells, scores, dbs)
    per_database = {}
    for db in sorted(dbs):
        subset = [row for row in rows if row["db_id"] == db]
        per_database[db] = {
            "n": len(subset),
            "correct": {cell: count_correct(subset, cell) for cell in CELLS},
        }
    stats = {cell: metrics(rows, cell) for cell in CELLS}
    effects = comparisons(rows, scores)
    gates = gate_results(stats, effects["D-C"])
    # Recheck after all read-only SQLite diagnostic replays, before publishing results.
    require(
        all(database_hash(path) == cohort["database_sha256"][db] for db, path in dbs.items()),
        "database snapshots changed during scoring",
    )
    require(sha(run / "preregistration.json") == args.prereg_sha256, "preregistration changed")
    check_files(run, prereg["artifacts"])
    check_files(ROOT, prereg["project_files"])
    for cell, metadata in provenance.items():
        check_files(run / cell, metadata["hashes"])
    result = {
        "experiment": "M11 schema-binding prompt ablation",
        "cohort_description": "Case-held-out, schema-seen internal diagnostic evaluation.",
        "preregistration_sha256": args.prereg_sha256,
        "cohort_sha256": prereg["artifacts"]["cohort.json"],
        "database_sha256": cohort["database_sha256"],
        "base_revision": REVISION,
        "adapter_sha256": ADAPTER_SHA,
        "scoring_policy": POLICY_ID,
        "scorer_sha256": prereg["base_shared"]["scorer_sha256"],
        "sqlglot_version": importlib.metadata.version("sqlglot"),
        "bootstrap": BOOTSTRAP,
        "thresholds": THRESHOLDS,
        "conditions": provenance,
        "metrics": stats,
        "contrasts": effects,
        "per_database": per_database,
        "primary_sql_changes": query_changes(rows),
        "gates": gates,
        "successful": all(gates.values()),
        "cases": rows,
    }
    for label, path in outputs.items():
        persist(path, scores[label])
    result["registered_score_artifacts"] = {
        label: {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}
        for label, path in outputs.items()
    }
    persist(RESULTS_JSON, result)
    result_sha = sha(RESULTS_JSON)
    with RESULTS_MD.open("x", encoding="utf-8") as out:
        out.write(render_report(result, run, result_sha))
    print(
        json.dumps(
            {
                "successful": result["successful"],
                "primary": effects["D-C"],
                "gates": gates,
                "results_sha256": result_sha,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
