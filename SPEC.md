# Project 01 specification

**Current application: M25 FunctionGemma Adaptation Lab.** Localhost-only browser
comparison, read-only original predictions plus separate edited previews, and
private versioned human reviews. Live inference keeps the original five tools,
pinned BF16 FunctionGemma base, M23 reference and M24 diagnostic adapters, native
prompt and greedy decoding unchanged. Runs are isolated, supervised and serial.
Blind references precede reveal; later versions and exploratory feedback retain
post-prediction provenance. Strict primary exact match and explicit human-semantic
judgments are separate. Unresolved references/imports/agent verification are
identified rather than credited as prospective human evidence. All raw reviews,
private queue data and artifacts remain outside public source. No training,
time normalization or actions. [Guide](docs/functiongemma-lab.md),
[evidence](evidence/m25-results.md). Owner evaluation is not yet performed.

**Latest experiment: M24 complete, diagnostic only.** The five-tool reminder
contract, native prompts, decoding and strict scoring remain unchanged. A single
2,200-record continuation from M23 step 3,000 used fresh Adam and hard checkpoint
eligibility. No checkpoint qualified; final step 2,200 was selected only by the
predeclared diagnostic fallback. It is not a replacement release.

The fresh 500-case paired comparison contains 300 supported, 100 clarification
and 100 unsupported cases. M23 → M24 supported exact match 54.00% → 51.67%,
−2.33 pp [−7.67, +3.00]; clarification 1% → 98% on entirely constructed cases,
over-rejection 14.33% → 23%. The positive extraction-improvement requirement
failed. No independent human benchmark or action-level reliability is claimed.
[M24 report](evidence/m24-results.md) defines full metrics, failed gates, temporal
budget, preserved initialization correction and private artifact identities.
The new native CLI exposes pretrained/M23/M24 and labeled non-executing contrasts;
the historical MASSIVE Lab remains unchanged. M25 above is separately authorized;
no extra training run is authorized.

**Historical experiment: M23 complete.** One fresh-base BF16
FunctionGemma LoRA pass completed 3,574 unique records; selected step 3,000.
The original reminder functions retain their signatures, with native
`request_clarification(field=task|operation)` and `unsupported_request()` added.
All fields and supported/negative boundaries are fixed in
[the M23 contract](docs/m23-reminder.md). No scheduling, date resolution,
reminder modification or other effects are implemented or authorized.

Fresh comparison: 400 supported plus 100 unsupported plus 100 clarification
requests, disjoint source/normalized-text/unified families from training and
selection. M22/common versus M23/common supported exact match 56.50%→67.25%,
+10.75 pp, paired family interval [6.01,15.49]; primary checks pass. The 80%
supported and 85% clarification targets fail (clarification 0/100). Unsupported
raw activation 0/100 does not establish ambiguity reliability. Natural and
constructed negatives are reported separately. No independent human evaluation.
See [M23 results](evidence/m23-results.md) and machine-readable aggregates.
No second M23 run, extra epoch, M24 or release promotion is authorized.

M22 completed one private native FunctionGemma reminder pilot: draft_reminder,
find_reminders and preview_removal(task required except search; when optional),
all values verbatim, no effects. 1,500 fresh-base BF16 LoRA updates, max 332 tokens,
selected step 1,500; frozen 300-case strict complete match 63.00% vs 1.67% base.
Native-one-call-v1.1 rejects multiple calls; corrections and original artifacts
are preserved. CLI is review-only; validation does not imply correctness.
Unsupported handling is not reliable. Read [M22 results](evidence/m22-results.md).
Its historical artifacts remain frozen; M23 is a separately authorized experiment
and does not change the historical release.

M21 establishes independent public source publication and a FunctionGemma270M-first
future direction integrating Group A. The proposed service-request workflow and
native tool-call contract are investigation outputs, not an approved application.
At M21, BF16 artifact/tokenizer and static backend support were inspected;
genuine FunctionGemma model adaptation was subsequently verified in M22/M23.
Historical M13/M14 inference below remains frozen and usable.

**Current release task (M19).** Project 01 is a local English MASSIVE
intent classifier and slot extractor using Gemma 3 4B and the fixed M13
step-1,440 QLoRA adapter. Its prompt, JSON contract and exact slot multiset
metrics come from [M12](docs/m12-nlu.md). The adapter won the registered
[M13 development selection](docs/m13-nlu.md).

The local release completed on 2026-11-20. Both final conditions completed
all 2,974 official test records, and the CLI/HTTP interface ran with the
selected adapter. Strict joint match was 47.98% adapted versus 0.07% base,
with the single-fence base diagnostic at 9.52%. The
[final report](evidence/m14-final-results-20261120.md) defines the measured
scope, quality limits, source overlaps and evidence identities.

M19 prepares the professional local portfolio candidate: existing Adaptation
Lab, explicit model/benchmark lineage, demonstration/interview documentation
and isolated locked installation with real CLI/API/browser checks. Those checks
completed in M19: 26 targeted tests passed and four real development predictions
ran, without changing the runtime or historical benchmark snapshots. M13 remains
the reference; M18 was not promoted. Public distribution, arbitrary-machine
portability, new training and official-test evaluation are outside this release.

Input is one nonempty English command. Successful output contains exactly
`intent` and `slots`. Each slot has a recognized `name` and a verbatim
`value`. Repeated occurrences are retained, and no-slot commands use an
empty array. The CLI and localhost HTTP service share the original prompt,
tokenizer and greedy generation settings (seed 42, output cap 192 tokens).
Malformed, unfinished, invalid-label and ungrounded predictions produce
clear errors. HTTP serves sequential requests with one loaded adapter.

The final release evaluation compares the unadapted base with the fixed
adapter on all 2,974 official English MASSIVE test records. Preserve source
membership and all rows, including duplicates and failed outputs. Its
frozen manifest is `runs/massive-nlu-final-20261119/manifest.json`.
Strict joint match is primary, with the existing single-fence diagnostic
reported separately. Slot scoring uses exact labeled verbatim occurrences,
and macro-F1 uses reference-present intents. This metric is independently
defined and carries no MASSIVE leaderboard equivalence claim.

The M14 release remains frozen. M18 separately authorizes one bounded
M13-initialized extraction experiment with fresh Adam, at most 2,400 new
updates, registered selection on 160 cases and a sealed 478-case comparison.
It does not authorize a release replacement or official-test regeneration.
M18 subsequently stopped on its registered pressure/swap guard at 600 consumed
updates, with 400 durable. Its new checkpoints failed selection guardrails;
M13 remains selected. The experiment is closed without promotion or a training
resume; its fallback comparison is not a quality test of the rejected adapter.
Historical final predictions may resume only for missing atomic records with
frozen settings. Saved failures are retained.
Resource guards use sustained kernel pressure and swap growth, alongside
MLX/RSS/time limits. Free percentage is telemetry.

The SQL specification below records the previous Spider experiments.

Locked direction, revised 2026-11-04. Foundation and real data preparation are
verified; selected-model loading, adaptation and quality remain unverified.

## Task and architecture

Input: one analytics question and a database schema. Output: one read-only
SQLite SELECT/CTE/set query. Prompts include original table/column identifiers,
types, primary/foreign keys and the question, without database contents or gold
SQL. One serializer is shared by training, baseline and adapter inference.

Keep a lean Python package: data preparation, runtime preflight, SQL safety,
then model inference/training/evaluation. No services, retrieval layer, model
registry or general training platform are required. Keep Project 01 isolated.

Generated SQL is parsed and validated without transpiling it. Reject multiple
statements, DDL/DML, PRAGMA, ATTACH, SELECT INTO and functions outside the
analytics allowlist. Execute only against a trusted benchmark file through the
read-only worker, with elapsed-time, SQLite heap, value/result/row/VM limits.
Oversized, timed-out, unsafe and truncated outputs count as failures.

## Model and access

- Upstream: `google/gemma-3-4b-it`
- Verified upstream revision: `093f9f388b31de276ce2de164bdc2081324b9767`
- Conversion: `mlx-community/gemma-3-text-4b-it-4bit`
- Verified conversion revision: `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`
- Method: adapter-only QLoRA through MLX-LM 0.32.2; completion/prompt masking
- Exact expected weight size/hash and proposed settings: `configs/experiment.toml`

Both artifacts carry the Gemma license. Upstream is technically gated; the
conversion is public. The owner's acceptance/authentication gate applies to
both. No model assets or training jobs until the owner accepts the terms and
authenticates locally. Publisher conversion lineage is recorded as a claim;
local equivalence to BF16 upstream has not been established.

The 2.56 GB weights file is not a runtime-memory estimate. Actual model fit
requires measured loading/inference and a bounded smoke experiment. No model
resource or performance claims are established by backend arithmetic tests.

## Data and partition contract

Use the official Spider 1.0 release linked from the project site, with
acquisition/checksum evidence. Use `train_spider.json` only; exclude
`train_others.json` and official test files. Data are CC BY-SA 4.0; preserve
attribution and share-alike obligations for redistributed derived examples.

Validate schemas, references, target SQL, SQLite headers and raw hashes.
Deduplicate training inputs with equivalent targets; reject actual target
conflicts. Retain removal provenance and original SQL. Carve validation from
training by database/schema groups with seed 42 and a 0.15 group fraction.
Require disjoint database IDs, schema fingerprints and complete model inputs.
Repeated generic questions across distinct schemas are diagnostic, not leakage.

Freeze all 1,034 official public-dev cases for the project final comparison.
Do not call this Spider's official test set. Structural integrity checks may
inspect labels; final model predictions/failures must not guide training,
prompts or hyperparameters. Public benchmark pretraining contamination cannot
be excluded.

## Baseline and evaluation contract

Use the exact same pinned quantized IT model, serializer, tokenizer/chat
template, decoding, safety validator and scoring for base and adapter. The
baseline has no adapter. Select at most between zero-shot and one fixed
few-shot prompt (training examples only) on internal validation; freeze the
stronger prompt and settings before training. Do not compare against a weaker
prompt selected to make adaptation look better.

Primary metric: read-only execution accuracy on all 1,034 held-out cases.
Report validator pass rate, exact-match diagnostic, latency and failure slices
(joins, grouping/aggregation, nesting, value copying, invalid SQL). Keep failures
in the denominator. Scoring must preserve ordering when required; report
accidental matches on empty/degenerate results as a limitation.

Official Test Suite Accuracy is a separate optional metric requiring its
databases/scorer. Do not rename single-database execution accuracy or compare
it directly with the official leaderboard.

### Fixed reference, value, and failure policy (registered 2026-11-06)

- Each candidate is executed exactly as generated (after the existing wrapper
  stripping and safety validation). Do not insert, substitute, or repair gold
  SQL values in a prediction. For each scored case, its gold SQL and values are
  used only to compute or audit its reference result and never enter its prompt.
  Training labels, including fixed few-shot examples selected from training,
  may contain their own gold SQL, never the scored case's answer.
- Apply identical per-query caps to gold, base and adapter: 10,000 rows,
  50,000,000 SQLite VM steps, 15 seconds, 8 MiB total result data, 1 MiB SQLite
  value/row length and the existing 64 MiB SQLite heap limit. Both predictions
  preserve DISTINCT. The 15-second wall timeout is load-sensitive, so report
  timeouts rather than claiming bitwise determinism across machine load.
- Invalid, unsafe, failed or truncated candidate output counts as incorrect.
  A malformed, failed or truncated **reference** is unscorable, never treated
  as correct or silently dropped. Preserve every case ID, failure reason,
  denominator and source data.
- Internal-validation diagnostic scores may use a cohort filtered **only by a
  pre-prediction reference audit** under the fixed caps. Publish the cohort
  and excluded source IDs/reasons/hashes with the original denominator. Both
  model variants must use that same frozen cohort. These scores are not the
  final acceptance metric.
- The registered diagnostic cohort is the `source_id` of each `success` result
  in `evidence/gold-validation-uniform-20261106.json`, SHA-256
  `1d75a774055f25d5713f075e03def44521a10ca1752a9518c2e0cca72b914cf2`.
  It contains 1,293 of 1,295 validation cases; `train_spider.json:4513` and
  `train_spider.json:4514` are excluded as malformed SQLite references, not
  model failures. Full diagnostic comparisons use precisely this cohort. A
  pre-registered bounded subset may be used for a separately labeled pilot if
  both variants use the same frozen IDs and its selection is disclosed. The
  trained model's separate 5,695-example training split is unchanged.
- On the frozen public-dev holdout, the primary 1,034-case acceptance result
  is reportable only if every gold reference is scorable. Otherwise stop, report
  coverage and errors with no overall accuracy/acceptance claim; do not guess
  corrected gold SQL or change the denominator after seeing model outputs.
  The current scorer fails closed when a reference cannot execute.
- Apply the same SQL parser, validator, DB snapshot, column positions, limits,
  prompt and generation settings to both variants. Compare row multisets for
  unordered references and sequences when the gold has outer ORDER BY;
  flag empty-result matches and non-aggregated GROUP BY ambiguity. Confidence
  intervals use 10,000 database-cluster resamples with seed 42.

### Versioned prediction format for the next paired pilot (2026-11-07)

The registered `single-fence-v1` preprocessing and database-stratified
210-case pilot are described in `docs/scoring-policy-single-fence-v1.md`; its
frozen IDs are in `evidence/internal-val-stratified-210-v1.json`. This policy
is applied identically to both models and reports bare-SQL acceptance
separately. It supersedes the prior wrapper handling for new paired comparisons;
the original 21-case raw pilot and the 1,293-case eligible cohort are retained.

The official test-suite scorer uses multiple databases, permits column
permutations and has different DISTINCT handling. Its optional `--plug_value`
injects oracle values from gold SQL; this project will not use that flag for
the primary task. The upstream scorer opens writable SQLite connections, so it
must not be run on generated SQL until a separately verified read-only,
resource-bounded integration is available. Any future official or modified
test-suite results must identify code revision, suite databases, flags, safety
changes and whether gold values were substituted; they remain separate from the
local metric. See `docs/M02-evaluation-preparation.md` for sources.

## Registered acceptance criteria

1. Data provenance, deduplication and split integrity pass, without changing raw
   sources or using held-out cases for selection.
2. Base inference and a validation pilot run on the locked model/template.
3. Real QLoRA produces finite recorded loss and saved adapters; nonzero adapter
   deltas and unchanged frozen base weights are demonstrated.
4. A fresh process reloads the saved adapter and completes task inference.
5. Final paired execution accuracy improves by at least 5 percentage points,
   its paired 95% database-cluster bootstrap confidence interval is above zero,
   and validator
   pass rate is at least 95%. Report regressions and failed targets honestly.
6. A simple local model CLI, safety tests and reproduction records all work.

For the confidence interval, resample database IDs with replacement, keep all
paired cases in each sampled database, and recompute the question-weighted
accuracy difference. Fix the seed and resample count before the final evaluation.
The limited number of independent database groups limits interval precision.

Before training, verify license/auth, file checksums, token lengths, baseline,
and frozen prompt/data hashes. Never silently truncate schema or target tokens.
Then permit the proposed 10-step smoke, capped at 10 minutes and 16 GiB MLX peak
memory. Substantive training needs a measured time projection and a first-run
cap of 60 minutes. These are budgets, not observed model memory/time. Execute
model workloads sequentially. If acceptance fails, report the failed result;
do not tune on final holdout to manufacture success.
