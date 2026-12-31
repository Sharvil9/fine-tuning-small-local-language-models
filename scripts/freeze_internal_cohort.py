"""Freeze the predeclared 210-case, database-balanced internal cohort."""

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from run_base_pilot import AUDIT, EXPECTED, MANIFEST, VALID, select_cases, sha

OUTPUT = Path("evidence/internal-val-stratified-210-v1.json")
POLICY = Path("docs/scoring-policy-single-fence-v1.md")

for key, path in (("audit", AUDIT), ("manifest", MANIFEST), ("validation", VALID)):
    if sha(path) != EXPECTED[key]:
        raise ValueError(f"{key} hash differs from registered source")
if OUTPUT.exists():
    raise ValueError("cohort file already exists")
audit = json.loads(AUDIT.read_text())
manifest = json.loads(MANIFEST.read_text())
records = [json.loads(line) for line in VALID.read_text().splitlines()]
old = select_cases(records, audit, manifest)
eligible = {r["source_id"] for r in audit["results"] if r["status"] == "success"}
dbs = sorted(manifest["database_ids"]["valid"])
selected = []
for db in dbs:
    options = [r for r in records if r["db_id"] == db and r["source_id"] in eligible]
    options.sort(key=lambda r: hashlib.sha256(f"42:{r['source_id']}".encode()).hexdigest())
    if len(options) < 10:
        raise ValueError(f"insufficient eligible records for {db}")
    selected.extend({"source_id": r["source_id"], "db_id": db} for r in options[:10])
assert len(dbs) == 21 and len(selected) == 210
assert len({r["source_id"] for r in selected}) == 210
assert {r["source_id"] for r in old}.issubset({r["source_id"] for r in selected})
payload = {
    "recorded_at_utc": datetime.now(UTC).isoformat(),
    "policy": "single-fence-v1",
    "policy_sha256": sha(POLICY),
    "selection": "10 eligible IDs per database by ascending SHA-256 of UTF-8 42:<source_id>",
    "database_count": len(dbs),
    "per_database_count": dict(sorted(Counter(r["db_id"] for r in selected).items())),
    "cases": selected,
    "case_count": len(selected),
    "eligible_population": 1293,
    "original_validation_count": 1295,
    "excluded_reference_ids": ["train_spider.json:4513", "train_spider.json:4514"],
    "previously_observed_base_pilot_ids": [r["source_id"] for r in old],
    "previously_observed_base_count": len(old),
    "remaining_cases_without_previous_base_predictions": 189,
    "input_sha256": {k: EXPECTED[k] for k in ("audit", "manifest", "validation")},
    "limitations": [
        "balanced by database; not an unbiased sample of validation questions",
        "21 pilot base outputs already observed; no prior predictions for the other 189",
    ],
}
with OUTPUT.open("x") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps({"output": str(OUTPUT), "sha256": sha(OUTPUT), "cases": len(selected)}))
