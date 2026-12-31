# M18 — interrupted targeted extraction experiment

**Recommendation: DO NOT PROMOTE. Training is incomplete and must not resume.**
One genuine QLoRA trajectory completed 600 unique updates, then the registered
pressure/swap watchdog stopped it. Only step 400 is durable. Both newly saved
checkpoints failed selection guardrails, so the preselected fallback is the
unchanged M13 adapter. Its fresh 478-case comparison is an identity control,
not an independent quality measurement of the changed step-400 adapter.

## What executed

The owner-authorized experiment was registered before generation in commit
`0138294e2d4ea25d73468e13008e46c7c24d6667`. The original 478-case M13 reference
completed before training, with its quality sealed. Training loaded all 112
starting adapter tensors exactly and initialized Adam at step zero, checking
all 224 moment tensors were zero. Real forward, backward, clipping and optimizer
updates completed 600 times. Every logged loss, gradient, adapter and Adam
state passed finite checks. The consumed IDs are exactly the unique first
600 records of the frozen order, with no omissions or repetitions.

Training then stopped during the step-600 selection evaluation, before any
step-600 generated probe output or saved checkpoint. It did not reach the
2,400-update cap, the five-hour training cap, or the minimum 1,200 updates for
the registered semantic early-stopping rule. No training resume or replacement
experiment ran. There is one original model trajectory, despite chat/monitoring
interruptions. Historical Spider/M12/M13/M14/M17 evidence remains preserved.

The consumed 600 updates are **25.000%** of the planned 2,400 records. The last
durable 400 are **16.666667%**. The following **200 consumed updates have no
recoverable saved model state** and must never be replayed. The frozen recovery
predicate rejects continuation from 400; a terminal failed result also exists.
Only the already-selected durable fallback was used after the interruption.

## Data and realized configuration

[Data evidence](m18-data.json) and [preregistration](m18-preregistration.md)
preserve IDs, source hashes, exclusions, order, token audit and controls.
The sample excluded 2,589 previously optimized source IDs, one ambiguous next
M13 record, existing conflict/cross-split/equivalence groups and eight explicit
training-only quality exclusions. All human source targets remain unchanged.
A 62-record final training-only spot review was conducted; this is not an
exhaustive semantic guarantee for the full sample.

| Exposure | Records | No-slot / single / multiple | Intents / slots | Temporal / repeated |
| --- | ---: | --- | --- | --- |
| Planned additional training | 2,400 | 360 / 960 / 1,080 | 58 / 53 | 831 / 167 |
| Actually consumed prefix | 600 | 94 / 228 / 278 | 54 / 47 | 225 / 42 |
| Durable step-400 prefix | 400 | 59 / 148 / 193 | 52 / 44 | 155 / 24 |
| Selected additional exposure | **0** | Unchanged M13 fallback | — | — |

Planned quotas are exactly 15% / 40% / 45%; actual prefixes differ because the
frozen order is shuffled deterministically once. Planned coverage must not be
reported as achieved training coverage. M13 remains the release with its
previous 2,400 incorporated examples. The rejected step-400 artifact contains
400 additional unique examples; the selected fallback contains none of them.

The realized configuration is `training/configuration.json` under the run root:

| Setting | Value |
| --- | --- |
| Base | Pinned four-bit `mlx-community/gemma-3-text-4b-it-4bit` |
| Base revision | `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e` |
| Starting adapter | M13 step 1,440, `dc585c7c…2853b90` |
| Stack | MLX / MLX-LM 0.32.2, Transformers 5.22.1 |
| LoRA | Rank 8, MLX scale 8, dropout 0, no DoRA |
| Adapted parameters | Last 8 layers × 7 projections, 56 quantized modules, 112 tensors, 3,506,176 parameters |
| Adam | Fresh state, LR 1e-5, betas 0.9/0.999, epsilon 1e-8, bias correction false, no schedule |
| Batch / accumulation / clipping | 1 / 1 / global norm 1.0 |
| Checkpointing / masking | Activation checkpointing and completion-only loss enabled |
| Order | Frozen seed-42 order; no packing, padding, implicit shuffle or second pass |
| Sequence cap | 704; complete planned and executed maximum 682 tokens |
| Supervised completion | 12–79 tokens in consumed records; every update checks exact masking count |
| RNG | Seed 42 at initialization and before each update/probe; dropout 0 and greedy decoding; policy and observed keys saved |
| Selection/checkpoint schedule | Step zero and every 200 updates; separate 160 cases |
| Training/resource caps | 2,400 updates, 18,000 monotonic seconds, 16 GiB MLX soft and sampled RSS caps |

The unchanged original prompt, tokenizer/chat template, 1,024 inference guard,
192-token greedy output budget, zero retries and evaluator were retained.
All relevant generation parameters are frozen in `plan.json`. No target or
prompt was truncated. Post-interruption hashing confirmed every frozen base
file remained unchanged. No new checkpoint acquisition was necessary.

## Checkpoints and selection

Selection uses strict joint matches on all 120 slot-bearing examples, then
overall joint match, slot micro-F1 and earlier step. A new checkpoint must gain
at least one slot-bearing match and satisfy the intent, no-slot and validator
guardrails relative to step zero. These rules preceded training and stayed fixed.

| Additional step | Validation loss | Slot-bearing /120 | Joint /160 | No-slot /40 | Validator /160 | Eligible |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **0 / M13** | 0.145445 | 49 | 74 | 25 | 158 | **Fallback retained** |
| 200 | 0.144015 | 59 | 68 | 9 | 155 | No: no-slot and validator guards |
| 400 | 0.122903 | 58 | 79 | 21 | 157 | No: no-slot guard |
| 600 | Not durably measured | No complete probe | — | — | — | No checkpoint |

At step 400, nonempty selection accuracy increased by 7.50 points and overall
joint by 3.125 points, but no-slot accuracy declined by **10 points**, exceeding
the registered three-point allowance. Token loss improved without yielding an
eligible checkpoint. These selection results are not independent generalization
evidence. The intervention changes exposure, sampling and optimizer settings
together; it cannot isolate a sampling effect.

All three complete checkpoint sets retain adapter, Adam, observed RNG keys,
order/index, loss accumulators, elapsed budget and selection state, with atomic
publication and file/ledger-prefix hashes. Recovery independently replayed only
the complete 0/200/400 probes. Their durable best is step zero. Incomplete
step-600 work was preserved and not used to select a model.

The new step-400 artifact changed all **112 tensors**, maximum absolute delta
**0.0045113033** from M13. A separate fresh process loaded its actual model and
verified every saved tensor, again confirming all 112 changes. This was
**load-only**: no model forward, generation, optimizer update or new quality
measurement from the ineligible adapter. Its independent held-out quality is
**not verified**. See `step400-load-verification.json` and its pressure watchdog.

## Resource interruption

The termination cause is verified from the supervisor's samples and replay of
its unchanged `PressureGuard`: warning flag **2** persisted for **31.6318
seconds**, during which swap rose **1,158,152,192 bytes (1.078613 GiB)**. That
crossed the registered pressure-plus-swap threshold. The supervisor sent SIGTERM;
the wrapper exited −15 and the trainer recorded `InterruptedError: received
SIGTERM`. This was not a free-memory-percentage-only stop. The source of the
**global** pressure is unknown; neither hardware insufficiency nor an external
application is established as its cause.

| Training measurement | Observed |
| --- | ---: |
| Supervised monotonic time | 2,343.38 s / 39 min 3 s |
| Trainer monotonic time | 2,339.81 s |
| Calendar duration | 16,767.81 s / 4 h 39 min 28 s |
| Summed optimizer-step time | 1,344.23 s |
| Median optimizer step | 2.136 s |
| Peak MLX allocation | 4,504,522,714 B / 4.20 GiB |
| Peak sampled process-tree RSS | 3,156,967,424 B / 2.94 GiB |
| Maximum sampled system swap | 4,762,632,192 B / 4.44 GiB |
| Pressure samples | 707 normal, 57 warning |
| Pre-clip gradient norm range | 0.012574–21.637199 |
| Updates with pre-clip norm >1 | 445/600 |
| Supervised training tokens consumed | 16,564 |
| Token-weighted online training loss, 600 updates | 0.121588 |
| Token-weighted online training loss, durable first 400 | 0.132727 |

MLX allocation, approximate RSS and system swap measure different resources;
they must not be added or attributed entirely to this model. The large
calendar/monotonic gap is preserved without an established cause. The run
did not exhaust its registered monotonic budget. Actual loss/numerical checks
cover the executed prefix, not an unexecuted full pass.

## Independent comparison of the selected fallback

After the interruption assessment, step-zero M13 was sealed before opening
comparison quality. Normal pressure was observed for 30 seconds before the
evaluation-only recovery. A fresh process verified 112 M13 tensors and generated
all 478 candidate responses. Both conditions finished with 478 `stop` outputs.
They use the same weights, prompts, tokenizer and decoding, and their **raw
responses match on every case**. No newly trained checkpoint was substituted.

| Strict and symmetric single-fence metric | M13 reference | Selected M13 fallback |
| --- | ---: | ---: |
| Joint exact match | 232/478 (48.54%) | 232/478 (48.54%) |
| Slot-bearing joint | 135/324 (41.67%) | 135/324 (41.67%) |
| Intent accuracy / macro-F1 | 80.54% / 77.96% | 80.54% / 77.96% |
| Slot precision / recall / F1 | 59.23% / 62.59% / 60.86% | Same |
| Exact slot multiset | 278/478 (58.16%) | Same |
| No-slot / single-slot / multi-slot joint | 97/154 / 96/236 / 39/88 | Same |
| Temporal joint | 46/110 (41.82%) | Same |
| Repeated-label joint | 4/11 (36.36%) | Same |
| JSON / schema valid | 478/478 / 477/478 | Same |
| Full validator acceptance | 463/478 (96.86%) | Same |

Every case remains in the denominator. No response needed fence normalization,
so strict and diagnostic results coincide. Macro-F1 uses the 53 reference-present
intents. Slot scoring counts exact named verbatim occurrences with multiplicity:
276 correct, 165 missing and 190 extra occurrences. The existing diagnostic
identifies 40 same-value/wrong-type and 33 same-type containment-boundary pairs.
Five of 11 repeated-label cases have repeated-slot/count mismatches. There are
two unsupported-slot-label occurrences in one case, one schema-invalid case
and 13 grounding/repetition-failure cases; 15 outputs are rejected. Of the
463 accepted outputs, 231 are jointly incorrect. Validator acceptance still
does not establish semantic reliability.

The paired difference is **0.00 pp [0.00, 0.00]**, with **0 corrections and
0 regressions**, overall and in every registered subgroup. Intervals reproduce
10,000 paired case resamples within reference-intent strata, seed 42. They are
degenerate because these are identical model conditions. They do **not** bound
the effect of the additional training or establish equivalence of step 400.

| Strict promotion requirement | Selected fallback observation | Result |
| --- | ---: | --- |
| Overall joint gain ≥5 pp | 0.00 pp | Fail |
| Slot-bearing joint gain ≥7 pp | 0.00 pp | Fail |
| Overall paired lower endpoint >0 | 0.00 pp | Fail |
| Slot F1 gain ≥5 pp | 0.00 pp | Fail |
| Intent decline ≤2 pp | 0.00 pp | Pass |
| No-slot decline ≤3 pp | 0.00 pp | Pass |
| Validator acceptance ≥97% | 96.8619% | Fail |

Thus **five criteria fail**; no promotion is justified. These are results for
the selected fallback, not a failed independent test of the ineligible adapter.

Reference and fallback supervised inference took 472.93 and 475.86 seconds;
median generation was 0.961 and 0.962 seconds, mean output 21.569 tokens and
mean prompt 592.203 tokens. Both peaked at 3,580,468,476 MLX bytes (3.33 GiB)
and exited their watchdogs without a stop. Timing includes prefill/decoding;
the conditions are the same model, so differences carry no adaptation-speed claim.

## Evidence, execution commands and completion

Run root: `runs/massive-nlu-m18-20261229`. The creation date is retained;
registration is 2026-12-30 UTC. [Quantitative evidence](m18-results.json) includes
realized exposure, numerical/resource data, all metrics, paired intervals and
source hashes. `offline-verification.json` verifies all 956 atomic/journal/event
records, frozen prompt vectors, scores and paired subgroup intervals. The
recovery assessment proves the spent prefix and the inadmissible resume boundary.

| Artifact | SHA-256 |
| --- | --- |
| Registered plan | `19bae630aa4bfade241544753ee451c2f349a43e7d01e8ab8aa8e6b41bfcc398` |
| Frozen data manifest | `af72aa0a3a380c4d67ca0334c76a9c5a9e169d7c026944b55560eef5800d4df2` |
| Selected unchanged M13 adapter | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| Rejected step-400 adapter | `0645e72b9a1d5b72bd9f70237764b332091defef7636d0ee2afea5414191f024` |
| Step-400 checkpoint manifest | `054e5efa94e49e83e5496d5a814be24978f708b126d7ae3b9cad9f40a7a341b0` |
| Failed training result | `c87163fe17d6a779cfb221f3888e02fc826ee0e9167757659a7296af0666c0d3` |
| Training event ledger | `19c3a4dd83d28e0cfcf3dd7da139edc5b71906a57ee9a0240674b71f30b102c8` |
| Reference journal | `ae414542409c6ac6d2375c46374f886c82d1d46e736d3f2290f3180986b17b59` |
| Fresh fallback journal | `e6608ad5b76d5fac4b39c4865790b6f214cb0913e30969002fbf4ab066f77a9c` |
| Paired result | `fed9e6c20c6ef18d92aaca58e28ec8818c4cda5aa12d7b9c9327ccd0b192ded2` |

Actual main sequence, launched once; **do not repeat**:

```bash
rtk proxy /usr/bin/caffeinate -i .m15-validation/venv/bin/python \
  scripts/run_massive_m18.py sequence \
  --sha256 19bae630aa4bfade241544753ee451c2f349a43e7d01e8ab8aa8e6b41bfcc398
```

Actual one-time offline recovery and evaluation-only sequence:

```bash
rtk proxy .m15-validation/venv/bin/python scripts/recover_massive_m18_evaluation.py
rtk proxy /usr/bin/caffeinate -i .m15-validation/venv/bin/python \
  runs/massive-nlu-m18-20261229/evaluate_only.py
```

Absolute argv, PIDs, budgets, recovery instructions and file logs are preserved
in the original and evaluation-only launch plans. Neither launcher nor the
one-time recovery seal may be repeated. Offline verification/view derivation:

```bash
rtk proxy .m15-validation/venv/bin/python scripts/build_massive_m18_view.py
```

The Lab's recorded M18 view explicitly separates the rejected artifact and
selection history from the unchanged fallback comparison. Live variants remain
base/M12/M13; the rejected artifact is not activated for new inference under
the recovery rule allowing only eligible, preselected evaluation. M13 remains
the live default.
Final targeted checks, browser verification and the reviewed local completion
commit are recorded under the run root. No remote publication occurred.

Nine targeted Python tests passed: six preregistration checks and three final
Lab integration checks. New-source Ruff, JavaScript syntax/rendering, HTTP
snapshot equality and diff validation passed; the historical full suite was
not rerun. The browser verified the M18 fallback columns, separate single-fence
diagnostic, rejected-artifact identity and selection history, and preserved M17
display without generating predictions. Exact commands/results are in
`final-checks.json`; `browser-verification.json`, AX snapshots and
`recorded-m18-summary.jpg` preserve the browser evidence. An idempotent report
verification initially rejected integer-versus-string JSON counter keys; its
comparison was corrected and the repeat passed without rewriting saved
evidence. The failed check remains preserved separately.

**Implemented/tested:** frozen data/order, explicit configuration, guardrails,
full-state checkpoints, pressure supervision, recovery rejection and original
scoring. Six preregistration tests included an actual tiny Adam state/next-update
roundtrip; this was not another Gemma training experiment.

**Executed/verified:** 600 genuine quantized LoRA updates; 400 durable with
112 changed tensors; fresh load-only verification of the rejected artifact;
480 complete selection generations; 956 reference/fallback generations; all
scores/intervals reproduced offline; unchanged base files and release identity.

**Incomplete/not verified:** planned training pass, registered semantic stop,
independent quality of a newly trained adapter, exact Gemma recovery execution,
exhaustive annotation correctness, global-pressure cause and clock-gap cause.
The main quality hypothesis is inconclusive after the interruption.

The allocated 160 selection and 478 comparison records are now exposed; no
untouched comparison reserve remains from that allocation. Preserve the 1,800
unconsumed planned training rows and the 200 spent-but-unsaved rows distinctly.
Do not reuse the comparison to select another checkpoint or train again.
The exact next action is independent owner/adviser review of the resource stop
and incomplete experiment. No replacement run or automatic promotion is pending.
