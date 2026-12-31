# Project 01 independent engineering review — 2026-11-10 IST

The saved adapter demonstrates real QLoRA adaptation and much stronger SQL
format compliance. It provides no demonstrated execution-accuracy gain on the
frozen internal cohort. The planned experiment stopped after 40.087796% of
its records were logged, before either registered completion boundary.

## Scope and current state

Read the handoff, experiment review, README and PLAN, then checked the raw
artifacts. Git root is this checkout. Branch `master` is unborn with untracked
project files and no configured remote. There is no commit anchor for the
evidence. Process inspection found no live Project 01 model runner or watchdog.
The original training, resumed training, base cohort and paired evaluation
directories are present under `runs/`. README reflects the interrupted
experiment. PLAN still contains historical blocked and not-started entries.
The current handoff supersedes those entries for execution status.

The review ran CPU-only safetensors inspection, focused policy checks and
read-only SQLite replay on internal validation. It used the
[independent-verifier skill](<${HOME}/.agents/skills/codex-independent-verifier/SKILL.md>)
to separate direct checks from evidence of prior runtime operations. The
public-dev holdout, model execution and full test suite were outside this audit.

## Training integrity

- Rebuilt the order from `data/processed/spider-v1/training/train.jsonl` by
  lexically sorting IDs and applying `random.Random(42).shuffle`. The 5,695
  IDs are unique and both saved order files agree. The resumed log imports the
  original 1,800 update records unchanged apart from the provenance field and
  adds 483 new records. Steps 1–2,283 match the frozen prefix exactly, with
  zero duplicate or omitted IDs within that prefix. Exact coverage is
  **2,283 / 5,695 = 40.08779631255487%**. Logged token counts match the audited
  lengths and SQL supervision counts, with finite loss and gradient norm.
- Recomputed the token-weighted loss from all 21 per-probe records at each
  checkpoint and verified their IDs against `validation_probes.json`.
  Recomputed the registered deterioration counter. All 22 checkpoint sets
  at steps 100–2,200 have matching adapter, Adam, config and checkpoint manifest
  hashes. Imported checkpoints also match the originals. Step **1,100** has
  the lowest recorded validation loss, **0.3165557464652827**. Step **2,200**
  has loss **0.34437538444455956** and counter **2 of 3**. There is no later
  checkpoint or successful training result. The 83 later logged updates have
  no recoverable optimizer or adapter snapshot.
- At step 1,800, the original log records the checkpoint save immediately
  before `BrokenPipeError`. CPU inspection verified 226 finite Adam tensors,
  including step 1,800 and the float32 representation of 1e-5. The continuation
  uses byte-identical saved artifacts. Its `resume_state_verified` event
  records exact equality of all 112 adapter and 226 optimizer tensors after
  restore, and the probe loss reproduced exactly at 0.33696401323112535.
  The next logged update is step 1,801 on `train_spider.json:1698`. The runner
  code checks keys, shapes, dtypes and exact values before logging that event.
  This verifies the historical recovery through saved evidence. It does not
  establish a counterfactual bitwise match with uninterrupted Gemma training.
- CPU decoding of the selected adapter found 112 finite tensors and 3,506,176
  parameters. All 112 changed between steps 100 and 1,100, with a maximum
  absolute difference of 0.0044661723. The prior fresh evaluator, PID 2245
  versus training PID 26778, logged equality of the loaded tensors with the
  selected artifact and a 47.8125 maximum absolute logit shift. This is
  historical evidence of loadability, cross-checked against the artifact
  digest and the runner's equality guard. No fresh model load was needed here.

## Paired evaluation replay

Replayed `project01.evaluation.score_paired` from the two raw prediction files,
the frozen cohort and the read-only SQLite snapshots, using 10,000 bootstrap
draws and seed 42. The replay matched the saved core scorer fields and all
per-case outcomes. Checked all 210 unique source/database pairs in order,
exact prompt token vectors, both prediction digests and identical shared
generation configurations. The pinned revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e` and all ten files in the local
Gemma provenance manifest match their recorded hashes. The adapted config,
score, reload evidence and interruption record agree on the selected adapter.

The registered `single-fence-v1` policy accepts bare SQL or one complete
fence with an optional case-insensitive SQL or SQLite label. Raw-format
acceptance counts only bare SQL that passes the validator. The normalized
validator metric also counts valid SQL inside a permitted fence. Four
acceptance and eight rejection probes passed, including rejection of prose,
comments, multiple statements and unsafe SQL. The replay preserved gold
queries and used no value substitution. All 420 generations have recorded
finish reason `stop`. The scorer checks 21 database digests, rejects WAL
sidecars and keeps invalid, failed and result-truncated predictions in the
denominator.

| Metric | Base | Adapted |
|---|---:|---:|
| Registered execution accuracy, all cases | 120/210 (57.14%) | 119/210 (56.67%) |
| Nonempty matches, keeping the registered denominator | 108/210 (51.43%) | 107/210 (50.95%) |
| Accuracy restricted to nonempty gold results | 108/197 (54.82%) | 107/197 (54.31%) |
| Empty-result matches | 12 | 12 |
| Raw-format acceptance | 1/210 | 209/210 |
| Normalized validator acceptance | 209/210 | 209/210 |
| Completed execution under the caps | 185 | 180 |
| SQLite execution error | 23 | 29 |
| Invalid SQL | 1 | 1 |
| Result truncated | 1 | 0 |
| Executed result mismatch | 65 | 61 |

The reference replay verified 13 empty gold results. The second row removes
empty matches from the numerator while retaining all 210 cases. The third row
excludes all 13 empty-gold cases from both models, including failures on those
cases. Both are supplementary diagnostics. The registered metric remains
the first row.

There are **24 corrections, 25 regressions, 95 both correct and 66 both
incorrect**. The difference is −1/210 or **−0.47619 percentage points**.
An independent resampling calculation grouped per-case paired correctness
differences by sorted database ID. Each draw samples 21 database clusters
with replacement, keeping all ten paired cases per sampled database. The
mean of the sampled case differences gives a draw in percentage points.
Python `Random(42)`, 10,000 draws and linear interpolation of the 2.5th and
97.5th percentiles reproduced **[−7.142857, +5.714286] percentage points**.

Checkpoint-selection overlap is **0 of 21 probe IDs and 0 of 210 comparison
IDs**. This was checked against actual per-checkpoint loss entries. The
non-overlapping subset is therefore the entire original cohort and there
is no overlap subset score. The cohort is database-balanced and includes
21 cases previously observed in the base pilot. The comparison is sound
as a paired internal diagnostic. It uses 21 database clusters, capped
single-database execution and one selected checkpoint from an interrupted
run. Equal results can arise from semantically different queries. The
interval allows both gains and regressions. Generalization to the final
holdout and official Spider Test Suite Accuracy remain unverified.

## Signal 9

The continuation console names signal 9 and the watchdog records exit 137
with `stop_reason: null`. The final sample shows 44% system-free and
63,832,064 bytes process-tree RSS. The sampled continuation minimum was
24% free, peak RSS 2,553,577,472 bytes, and logged peak MLX allocation
10,127,788,564 bytes. These values provide no evidence of a configured
watchdog threshold firing. Sampling does not exclude transient pressure.
The original segment has a roughly 293-second monitoring gap.

Queried macOS unified logs for 09:34:20–09:35:35 IST on November 10 with
`/usr/bin/log show`, looking for PID 26778, supervisor PID 26773, memory
pressure, memorystatus, jetsam and SIGKILL. The PID-specific record shows
XPC connections invalidated at 09:34:57.506 and RunningBoard reporting
`termination reported by proc_exit` at 09:34:57.525. Other processes have
memory-management and kill entries in the window. None of the inspected
entries attributes this PID's exit to those events. The available diagnostic
report filename scan found a JetsamEvent dated November 8 and no matching
report for this incident. **Cause unknown.** The interruption audit's
`external_sigkill` label denotes a signal outside the configured stop path.
It does not identify the sender.

## Classification and evidence

| Category | Independent conclusion |
|---|---|
| Implemented | Quantized LoRA training, locked checkpoint selection, exact-boundary recovery and paired scoring. |
| Tested | Four acceptance and eight rejection checks, full offline SQL replay, independent bootstrap and CPU checkpoint checks in this audit. The earlier 160-test result remains historical. |
| Verified | Genuine QLoRA updates, intact and historically loadable selected adapter, exact recorded prefix, disjoint selection probes, format improvement and the paired execution result. |
| Incomplete | The planned pass and registered early stop. The durable training boundary is step 2,200. |
| Not verified | Cause of signal 9, gain in execution accuracy, generalization to the final holdout and official test-suite performance. |

| Key artifact | SHA-256 |
|---|---|
| `runs/main-training-resume-20261110/training_order.json` | `8cab4ad5ce76ce6d86505597d849599149e8077656224e91fb3b71c607ef9f78` |
| `runs/main-training-resume-20261110/events.jsonl` | `49b34778b3ffc69364c8a098dcb7ec40a789a5f0cc989b7b8930685dd7e342a2` |
| `checkpoints/step-01100/adapters.safetensors` in continuation | `0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93` |
| `checkpoints/step-02200/adapters.safetensors` in continuation | `aff05f36e279c390b1a95f84314f7d7a8b10da8bb4e7d2bbb584b863e6d21526` |
| `evidence/main-training-interruption-20261110.json` | `0424fd2aa581020608395375a6cd65bf51c74a5f8da69c37a9a6f34eb02ec395` |
| `evidence/internal-val-stratified-210-v1.json` | `84ba4aabeb42157e7b51bf417f5e0e7bc28a308cc3695d5b02cbeef655bd6ff5` |
| `runs/base-cohort-210-20261109/predictions.jsonl` | `42df528a2c15e8ebc0a6bc224868cf8a5ad4180f01f99ec9819f9beb8e644214` |
| `runs/paired-cohort-210-20261110/predictions.jsonl` | `cd8af7d3f6c61ab40ff351ce5ecaa5baddd59641d340dbe76cbc8afbb030c863` |
| `runs/paired-cohort-210-20261110/paired_score.json` | `1a289e3c57d9afbd3021d0c1a7544bb5298c4eb25abc616765ce2e9ed58b72d7` |

Project 01 is ready to present as a demonstrated local QLoRA adaptation
with an interrupted experiment and a measured format benefit. It is not
ready to present as a completed fine-tuning experiment or an execution
accuracy improvement. The next action is adviser review of that framing and
an explicit decision on whether to close the experiment or approve a separate
protocol with a preregistered success criterion and a durable update boundary.
The interrupted run and frozen holdout remain closed.

**CORRECT**
