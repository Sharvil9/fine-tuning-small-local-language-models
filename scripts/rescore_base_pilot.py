"""Apply the registered single-fence policy to the preserved 21 base outputs."""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import sqlglot
from run_base_pilot import (
    AUDIT,
    DATABASE_ROOT,
    EXPECTED,
    MANIFEST,
    SAFETY,
    VALID,
    database_hash,
    sha,
)

from project01.evaluation import _same_rows
from project01.prediction_format import POLICY_ID, normalize_prediction
from project01.sql_safety import UnsafeSQL, execute_readonly_sql, validate_readonly_sql

ROOT = Path("runs/base-pilot-20261106")
PREDICTIONS = ROOT / "predictions.jsonl"
POLICY = Path("docs/scoring-policy-single-fence-v1.md")
COHORT = Path("evidence/internal-val-stratified-210-v1.json")
OUTPUT = Path("evidence/base-pilot-single-fence-v1-20261107.json")

if OUTPUT.exists():
    raise ValueError("output already exists; preserve previous results")
for key, path in (("audit", AUDIT), ("manifest", MANIFEST), ("validation", VALID)):
    if sha(path) != EXPECTED[key]:
        raise ValueError(f"{key} hash mismatch")
cohort = json.loads(COHORT.read_text())
if cohort["policy"] != POLICY_ID or sha(POLICY) != cohort["policy_sha256"]:
    raise ValueError("pre-registered policy mismatch")
summary = json.loads((ROOT / "summary.json").read_text())
config = json.loads((ROOT / "config.json").read_text())
prediction_sha = sha(PREDICTIONS)
if (prediction_sha != summary["predictions_sha256"] or summary["pilot_count"] != 21
        or config["safety"] != SAFETY or config["generation"]["gold_sql_in_prompt"] is not False):
    raise ValueError("original prediction provenance mismatch")
predictions = [json.loads(x) for x in PREDICTIONS.read_text().splitlines()]
records = {x["source_id"]: x for x in (json.loads(line) for line in VALID.read_text().splitlines())}
ids = [r["source_id"] for r in predictions]
if (len(ids) != 21 or len(set(ids)) != 21
        or set(ids) != set(cohort["previously_observed_base_pilot_ids"])
        or ids != [r["source_id"] for r in config["cases"]]):
    raise ValueError("pilot IDs do not match frozen provenance")
manifest = json.loads(MANIFEST.read_text())
databases = {}
for row in predictions:
    record = records[row["source_id"]]
    if row["db_id"] != record["db_id"]:
        raise ValueError("prediction database differs from the frozen dataset")
    db_id = record["db_id"]
    rel = f"database/{db_id}/{db_id}.sqlite"
    db = (DATABASE_ROOT / rel).resolve(strict=True)
    digest = database_hash(db)
    if digest != manifest["database_sha256"][rel] or digest != config["database_sha256"][db_id]:
        raise ValueError(f"database hash mismatch: {db_id}")
    databases[db_id] = (db, digest)

# Reference errors always abort; first execute every original gold query under
# the registered caps. Prediction processing cannot change the denominator.
references = {}
for source_id in ids:
    record = records[source_id]
    sql = validate_readonly_sql(record["query"])
    ordered = sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
    result = execute_readonly_sql(databases[record["db_id"]][0], sql, **SAFETY)
    if result.truncated:
        raise ValueError(f"gold truncated for {source_id}")
    references[source_id] = (result, ordered)

results = []
for row in predictions:
    source_id, db_id = row["source_id"], row["db_id"]
    gold, ordered = references[source_id]
    result = {"source_id": source_id, "db_id": db_id, "raw_format_accepted": False,
              "validator_pass": False, "correct": False, "empty_match": False}
    if row.get("finish_reason") != "stop":
        result["status"] = "generation_truncated_or_unfinished"
    else:
        try:
            sql, bare = normalize_prediction(row["output"])
            result.update(raw_format_accepted=bare, validator_pass=True)
            try:
                returned = execute_readonly_sql(databases[db_id][0], sql, **SAFETY)
                result["status"] = "result_truncated" if returned.truncated else "scored"
                result["correct"] = not returned.truncated and _same_rows(
                    gold, returned, ordered=ordered
                )
                result["empty_match"] = result["correct"] and not gold.rows and not returned.rows
            except (UnsafeSQL, OSError, ValueError) as exc:
                result.update(status="execution_error", error=str(exc))
        except (UnsafeSQL, ValueError) as exc:
            result.update(status="invalid_sql", error=str(exc))
    results.append(result)

if sha(PREDICTIONS) != prediction_sha:
    raise ValueError("original predictions changed while scoring")
if any(database_hash(path) != digest for path, digest in databases.values()):
    raise ValueError("database changed while scoring")
score = {
    "recorded_at_utc": datetime.now(UTC).isoformat(), "policy": POLICY_ID,
    "policy_sha256": sha(POLICY), "cohort_sha256": sha(COHORT),
    "prediction_sha256": prediction_sha, "original_summary_sha256": sha(ROOT / "summary.json"),
    "normalizer_sha256": sha(Path("src/project01/prediction_format.py")),
    "case_count": len(results), "previously_observed_base_cases": 21,
    "raw_format_accepted": sum(x["raw_format_accepted"] for x in results),
    "normalized_validator_pass": sum(x["validator_pass"] for x in results),
    "correct": sum(x["correct"] for x in results),
    "accuracy": sum(x["correct"] for x in results) / len(results),
    "empty_matches": sum(x["empty_match"] for x in results),
    "status_counts": dict(Counter(x["status"] for x in results)),
    "cases": results, "gold_value_substitution": False, "database_hashes_unchanged": True,
    "limitations": ["21-case observed pilot; not the full 210-case cohort",
                    "single-database execution may reward coincidental or empty matches",
                    "not official Spider test-suite accuracy"],
}
with OUTPUT.open("x") as handle:
    json.dump(score, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps({k: score[k] for k in ("case_count", "raw_format_accepted",
      "normalized_validator_pass", "correct", "accuracy", "empty_matches", "status_counts")}))
