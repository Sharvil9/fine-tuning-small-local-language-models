# M02 — evaluation preparation, 2026-11-05–06

The prepared Spider split is unchanged. This work adds reference-query auditing,
paired execution-scoring code, and a token-length/prompt-mask audit without
accessing the final holdout or loading a model.

## Real validation reference audit

The first seeded full audit covers all 1,295 internal-validation
questions across 21 databases. Each database and input file was checked against
the prepared manifest before executing the original gold SQL through the
resource-capped read-only worker. Database hashes were checked again afterwards.

- 1,279 queries completed; 113 of those returned empty results.
- Two reference queries failed SQLite syntax: `train_spider.json:4513` and
  `train_spider.json:4514`. The independently diagnosed first case places
  `ORDER BY` before `INTERSECT`.
- Twelve results exceeded the 1,000-row cap and were marked truncated; two
  exceeded the VM-step budget. There were no total-deadline/timeouts.
- The audit did not inspect or execute final holdout cases.

The [full audit](../evidence/gold-validation-full-20261105.json) records each
case status and the [original 32-case audit](../evidence/gold-validation-20261105.json)
retains the first failure. A [separate diagnosis](../evidence/gold-validation-20261105-diagnosis.json)
records the SQLite error and an independently checked, plausible subquery
interpretation. Grouping and ties make author intent uncertain; the source
query has not been changed. The reference-scoring policy is now registered in
`SPEC.md`. Gold errors currently stop scoring; they are never
silently removed from a denominator or treated as correct.

### Uniform-cap recheck and registered diagnostic cohort

All 14 previously resource-limited references completed when retried under
the same fixed budgets: 10,000 rows, 50 million VM steps, 15 seconds per query,
and 8 MiB total returned data. The two malformed `INTERSECT` references remain
unscorable; neither was rewritten. The two formerly VM-limited cases contain a
non-aggregated selection under `GROUP BY`, so their SQLite output can be
arbitrary and must be disclosed as such.

A subsequent full recheck on 2026-11-06 examined all 1,295 validation
references under those same budgets: 1,293 completed, 2 had reference syntax
errors, 113 completed with empty results, and none timed out or truncated.
Elapsed time was 71.79 seconds on this machine. The [uniform-cap report](../evidence/gold-validation-uniform-20261106.json)
records each source ID, caps and input/code hashes; its SHA-256 is
`1d75a774055f25d5713f075e03def44521a10ca1752a9518c2e0cca72b914cf2`.
Its 1,293 successful source IDs constitute the fixed **internal-validation
diagnostic** cohort. Excluded cases are `train_spider.json:4513` and
`train_spider.json:4514`; publish the original denominator of 1,295 alongside
any diagnostic score. No training examples were removed by this recheck.

The actual full recheck command was:

```bash
rtk proxy .venv/bin/python -m project01.gold_audit --prepared-dir data/processed/spider-v1 --source-dir data/raw/official_20261104/spider_data --output evidence/gold-validation-uniform-20261106.json --seed 42 --limit 1295 --max-rows 10000 --max-vm-steps 50000000 --max-result-bytes 8388608 --max-seconds 15 --total-seconds 240
```

It returned exit status 1 and `status: incomplete` because of the two invalid
references. The evidence file is immutable; use a new output name to reproduce.

The [10-million-step diagnostic](../evidence/gold-resource-diagnosis-20261106.json)
and [50-million-step diagnostic](../evidence/gold-high-vm-diagnosis-20261106.json)
preserve the escalation history; [the identical-cap recheck](../evidence/gold-uniform-caps-20261106.json)
uses the public read-only executor. Earlier evidence and the exact original
audit-source snapshot remain intact. The final public-dev holdout was not
executed. Its primary acceptance score remains contingent on all 1,034 gold
references being scorable; do not apply validation exclusions to it.

An audit can be reproduced with a **new** evidence filename:

```bash
rtk proxy uv run --locked python -m project01.gold_audit --prepared-dir data/processed/spider-v1 --source-dir data/raw/official_20261104/spider_data --output evidence/new-gold-audit.json --seed 42 --limit 32
```

The command returns a nonzero status for this incomplete sample. To repeat the
full audit, use a new filename and add `--limit 1295 --total-seconds 240`; it
took 161.31 seconds on this machine with the initial smaller limits. To audit
the registered uniform caps, also specify `--max-rows 10000 --max-vm-steps
50000000 --max-result-bytes 8388608 --max-seconds 15`. Neither run reads the
frozen holdout.

## Implemented scoring and token checks

`project01.evaluation` contains a caller-supplied paired scoring core, exercised
with SQLite fixtures. Base and adapted declarations must match on common model,
tokenizer, prompt, dataset, decoding and safety settings; every case must have
both predictions. Invalid, failed and truncated predicted queries are counted
incorrect. Gold errors or truncation abort the comparison. Results are compared
as multisets unless the gold query has an outer `ORDER BY`; empty-result matches
are flagged. Database files are checked for changes and WAL use.

The confidence interval resamples whole database groups and recomputes the
question-weighted paired difference. Twenty final databases are a small number
of clusters, so precision is limited. Single-database execution accuracy is not
Spider Test Suite Accuracy; equal or empty results can be accidental, and strict
ordered comparison can penalize equivalent ordering among ties.

## Official Spider scorer compatibility and gold values

The [official test-suite scorer](https://github.com/taoyds/test-suite-sql-eval)
uses multiple test databases per original database, while this project's current
scorer uses one. Its result comparison allows column permutations; the local
scorer preserves column positions. The official code also defaults to removing
DISTINCT unless `--keep_distinct` is specified. Therefore the two measurements
are not directly interchangeable. The official test-suite database bundle and
its `sqlparse`/`nltk` dependencies are not installed here; each of the 166
extracted project database directories currently has just one SQLite file.

The upstream `--plug_value` flag substitutes literals from the gold SQL into
predicted SQL. **It will not be used for this project's primary value-predicting
task.** Gold SQL values are used to calculate/audit the scored case's reference
result, never to replace predicted values or populate that case's prompt.
Training labels and any fixed few-shot examples drawn from training contain
their own gold SQL, which is distinct from the scored case's answer. Any later
oracle-value score must be separately labeled as such.

The official source opens SQLite with a normal writable connection and fetches
results directly; its execution function also asserts when a gold query fails.
Do not run it unmodified on generated SQL under this project's read-only and
resource-cap requirements. A future test-suite integration must be validated
against a pinned scorer revision and suite databases, preserve safe bounded
execution, record whether it changes upstream semantics and disclose all flags.
No claim of a successful official test-suite evaluation is made. Source
inspection reference: upstream `master` at
`e97acc546ecbee8fa27fa8dbf025ef61493a876c` on 2026-11-06; the relevant
[execution code](https://github.com/taoyds/test-suite-sql-eval/blob/e97acc546ecbee8fa27fa8dbf025ef61493a876c/exec_eval.py)
was inspected, not run.

The local scoring policy, including resource budgets, handling unscorable gold
queries, confidence intervals and the preserved full holdout denominator, is
registered in `SPEC.md` and `configs/experiment.toml`. It was set without
examining any model predictions. The current paired scorer aborts on a failed
reference; a prediction-file/manifest verifier and full benchmark runner have
not yet been implemented.

The scorer is a **core**, not a complete benchmark runner. Its caller must
validate predictions, duplicates, model/config and dataset provenance at file
ingestion and enforce the holdout freeze. Its declarations alone cannot prove
which model generated a prediction. No scoring result from this checkout is a
model-quality result yet.

`project01.token_audit` accepts a caller-supplied tokenizer and checks the
MLX-LM 0.32.2 chat template's masked prompt, full-token prefix alignment,
nonempty completions and sequence lengths. It fails closed on overflow and
template issues. The installed trainer otherwise truncates overlong examples.
The audit has fixture coverage only: no Gemma tokenizer has been acquired or
run, and source-file provenance must be checked by its caller.

Before continuing to model work, the owner must accept Gemma terms and
authenticate locally. Then verify acquired artifacts, audit real token lengths,
complete an internal-validation baseline and establish the reference-error
policy's missing end-to-end enforcement before final evaluation.
