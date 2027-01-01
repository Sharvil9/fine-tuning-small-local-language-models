# M23 — targeted FunctionGemma data improvement

**Verdict: CORRECT.** The single authorized experiment completed. On the fresh
400 supported requests, M23 improved strict complete match from M22's 226/400
(56.50%) to **269/400 (67.25%)**, +10.75 percentage points, paired 95% family
interval **[6.01, 15.49] pp**; 63 corrections and 20 regressions. Argument F1
improved from 65.80% to 75.56%. All four registered primary checks passed.
This is partial development success: the 80% supported target and 85%
clarification target failed. It is not an application release or promotion.

The selected adapter produced zero supported calls on the 100 unsupported
requests, with 98 valid explicit unsupported outcomes. However, it clarified
**0/100** clarification requests, proposing supported calls on 75 and passing
structural validation on 46 of those calls. Zero unsupported false activations
does not establish reliable ambiguity handling or operational safety.

## Data and failure analysis

All 111 saved M22 failures were classified without regenerating its evaluation.
Primary causes (one per case) were 33 task boundaries, 17 temporal boundaries,
22 missing temporal arguments, 14 wholly plausible reference-span differences,
2 missing tasks, 5 extra arguments, 5 ungrounded values, 4 other semantic-error
candidates, 8 wrong functions and 1 syntax/structure failure. Nonexclusive tags
and two potential annotation-defect flags are retained privately. These are
agent judgments, not independent human adjudication; 21 representative records
were inspected. Plausibility labels do not change any reference or score.

| Operation | M22 failures | Main intervention |
| --- | ---: | --- |
| Draft | 53 | Exact task/time boundaries, task-only requests, broader temporal forms |
| Search | 38 | More supervision, temporal-only and unfiltered search, avoid invented tasks |
| Removal preview | 20 | Ground selectors, preserve time, distinguish removal from draft |

The original 8,489 positive candidates yielded 7,958 eligible records after
486 original M22 exposed-family exclusions, 21 additional unified-family
exclusions and pre-prediction quarantine of 9 comma-terminated tasks and 15
obvious unannotated temporal spans. Original records remain unchanged. Reserving
whole fresh evaluation families withheld 520 positives, leaving 7,438 available
for training; 3,000 were selected and 4,438 remain (3,875 draft/300 search/263
removal). Two constructed text collisions were also excluded before freeze.

| Partition | Supported | Unsupported | Clarification | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 3,000: 1,100 draft / 1,000 search / 900 removal | 400 | 174 | 3,574 |
| Checkpoint selection | 100: 35 / 40 / 25 | 50 | 50 | 200 |
| Paired comparison | 400: 140 / 160 / 100 | 100 | 100 | 600 |

Training has 16.06% negative supervision: 3,000 natural supported records,
393 naturally sourced requests with project-specific negative annotations and
181 agent-constructed records; 699 M22 training IDs were reused. The natural
negative inventory contained 1,121 unsupported updates and 166 missing-task
requests. Each comparison negative class has 50 natural and 50 constructed
cases. Supported comparisons are natural TOPv2 training-source examples, not
the official test. There is no independent human evaluation. The private
`data/owner-review.json` provides a 30-record annotation sample; owner review
is not claimed.

Before predictions, source IDs, normalized text and unified masked/generator
families were separated across all three partitions and across natural and
constructed origins. All M22 selection/comparison families were barred from
training; fresh evaluation also excludes M22 training families. Independent
source-fidelity/disjointness evidence is `partition-integrity.json`. Official
TOPv2 eval/test text was used only for collision keys; labels were not consumed.
MASSIVE and Spider holdouts remained closed.

## Contract, configuration and actual training

The original three operations retain verbatim `task`/`when` arguments:
`draft_reminder(task, when?)`, `find_reminders(task?, when?)`, and
`preview_removal(task, when?)`. Task-only drafts and terse unfiltered searches
are valid. New outcomes are `request_clarification(field=task|operation)` and
`unsupported_request()`. [The contract](../docs/m23-reminder.md) defines the
boundaries. Dates are not resolved and no reminder or embedded task executes.

- Base: `google/functiongemma-270m-it`, BF16 revision
  `39eccb091651513a5dfb56892d3714c1b5b8276c`.
- MLX / MLX-LM 0.32.2, Transformers 5.22.1, NumPy 2.5.4 in the existing
  `.m15-validation/venv` environment. No model/framework replacement.
- Fresh base, fresh LoRA and fresh Adam; no M22 or smoke initialization.
  Rank 8, direct MLX scale 8, dropout 0, final six layers, seven projections
  per layer (`q/k/v/o`, `gate/up/down`). Exactly 84 F32 tensors / 632,832
  trainable parameters; 236 frozen base tensors / 268,098,176 parameters.
- Adam LR 5e-5, betas (0.9, 0.999), epsilon 1e-8, bias correction enabled,
  batch 1, L2 gradient clip 1.0, seed 42; activation checkpointing disabled.
- One fixed-order pass, 3,574 unique updates, maximum authorized 4,500 updates
  and 7,200 monotonic seconds. Every update atomically saves adapter, Adam,
  RNG and exact cursor; retain two rolling generations and all scheduled saves.
- Completion-only native tool-call masking; full-token maxima train 491,
  selection 459, comparison 531; sequence cap 531. Maximum supervised target
  70 tokens (training 51). Every observed supervised token count matched the
  frozen target. No sequence, schema or target truncation.
- Identical A/B/C common-contract prompt vectors. Greedy temperature 0,
  seed 42, 128 generated-token cap, no repetition penalty; added EOS tokens
  `<start_function_response>` and `<end_of_turn>`. Raw records retain the
  settings, prompt vectors, revision and adapter identity. B reached its cap
  twice; these outputs remain failures. C finished all 600 with `stop`.

`training-integrity.json` verifies all 3,574 completed updates match the exact
unique frozen order, all recorded losses/gradients are finite and all masks
match. All eight scheduled checkpoints have 84 changed LoRA tensors, Adam
counter equal to cursor and equality checks against all 236 frozen base tensors.
Chat interruption did not interrupt the detached process; no training was
resumed, replayed or restarted and no extra smoke updates ran.

The registered score used fractions:
`supported_JEM - 0.30*raw_unsupported_FA + 0.20*clarification_success - 0.10*supported_over_rejection`.
Ties use supported function accuracy, argument F1, then earlier step. Final
comparison performance did not enter checkpoint selection.

| Step | Selection supported /100 | Unsupported FA /50 | Clarified /50 | Over-rejected /100 | Score | Validation loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 28 | 1 | 4 | 30 | .260 | .237200 |
| 1,000 | 33 | 3 | 5 | 10 | .322 | .158151 |
| 1,500 | 66 | 3 | 2 | 0 | .650 | .114302 |
| 2,000 | 52 | 1 | 28 | 28 | .598 | .090720 |
| 2,500 | 68 | 1 | 1 | 0 | .678 | .140709 |
| **3,000** | **77** | **1** | **0** | **3** | **.761** | **.145350** |
| 3,500 | 71 | 1 | 11 | 3 | .745 | .101331 |
| 3,574 final | 63 | 1 | 28 | 18 | .718 | .086757 |

The formula reproducibly selects step 3,000, which incorporates only the first
3,000 records. Final step 3,574 is intact but is not the selected model. The
formula allowed a checkpoint with zero clarification success to win: it was
not a hard practical-threshold guard. Loss alone would select the final save.
Neither rule was changed after observing the comparison.

First/last 100-update mean losses were .662940 / .091323. Maximum preclip
gradient norm was 155.3983; all recorded values were finite. Median update time
including the atomic recovery save was .29224 seconds. Training including all
selection evaluations took 1,738.496 recorded monotonic seconds; supervisor
elapsed 1,743.022 seconds. Peak MLX allocation was 1,960,225,440 bytes (1.826 GiB),
sampled process-tree RSS 1,208,745,984 bytes (1.126 GiB; excludes some GPU memory).
All 560 sampled pressure readings were normal; sampled swap did not exceed
its initial 2,253,651,968 bytes and ended at 1,892,941,824. No resource stop.
**Calendar elapsed was 13,057.437 seconds**, materially different from monotonic
time and exceeding the nominal 7,200-second budget. The supervisor enforced
its bound against monotonic time; a two-hour calendar-time bound was not
enforced. The cause of the clock discrepancy is not established. These
measurements do not establish a 29-minute end-to-end wall-clock completion or
uninterrupted machine availability.

## Frozen paired evaluation

Strict `m23-native-v1` requires exactly one complete native call, the correct
function, exact argument set and full structural/grounding validation. No fence
repair, span normalization or arbitrary output repair is used. Invalid outputs
remain in denominators and are never credited as rejection or clarification.
Argument F1 uses exact task/when tuples on the 400 supported cases; canonical
clarification fields do not receive extraction credit. Raw false activation
counts a supported native call prefix even in malformed or multiple outputs;
validator acceptance is a separate metric.

| Condition | Supported exact /400 | Function /400 | Argument F1 | Native syntax | Full validator | Unsupported raw FA /100 | Exact unsupported /100 | Exact clarification /100 | Supported over-rejection /400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A pretrained, common | 4 (1.00%) | 187 (46.75%) | 9.15% | 457/600 | 222/600 | 49 | 0 | 22 | 115 |
| B M22, common | 226 (56.50%) | 371 (92.75%) | 65.80% | 579/600 | 384/600 | 68 | 2 | 0 | 18 |
| S pretrained, strengthened | 3 (0.75%) | 41 (10.25%) | 4.60% | 409/600 | 317/600 | 8 | 0 | 29 | 251 |
| O M22, original schema | 243 (60.75%) | 379 (94.75%) | 71.84% | 400/400 | 346/400 | — | — | — | 0 |
| **C M23, common** | **269 (67.25%)** | **374 (93.50%)** | **75.56%** | **600/600** | **524/600** | **0** | **98** | **0** | **15** |

M22 was never trained on the two new outcomes. Its common-schema change B−O
was −4.25 pp, paired interval [−8.57, +0.29]. O is a supported-only control;
negative behavior under O was not measured. Historical M22's 63% came from a
different 300-case cohort and is not this experiment's paired baseline.
S was one reasonable native-format prompt frozen before comparison access;
it harmed supported performance and over-rejected 62.75%. This does not prove
fine-tuning beats the strongest possible prompt or authorize prompt tuning here.

Principal paired C−B: +10.75 pp [6.01,15.49], 63 corrections/20 regressions.
Secondary C−A: +66.25 pp [59.29,72.49], 266/1; C−S: +66.50 pp
[59.47,72.73], 268/2. The bootstrap draws 218 whole supported masked families
with replacement, preserves each A/B/C example pair and uses a case-weighted
ratio in each draw; 10,000 draws, NumPy generator seed 42, percentile endpoints.
The independent CPU parser reproduced all five conditions' aggregate and
per-operation counts plus the principal interval without loading a model.

| Supported operation | B exact | C exact | C function |
| --- | ---: | ---: | ---: |
| Draft /140 | 68 (48.57%) | 77 (55.00%) | 127 (90.71%) |
| Search /160 | 85 (53.13%) | 115 (71.88%) | 156 (97.50%) |
| Removal /100 | 73 (73.00%) | 77 (77.00%) | 91 (91.00%) |

C argument precision/recall are 77.59% / 73.64% (419 TP, 121 FP, 150 FN).
Presence-aware task accuracy is 302/400 (75.50%); when accuracy 334/400 (83.50%).
On present fields only: task 250/340 (73.53%), when 169/229 (73.80%). These
field metrics can be correct despite a wrong function; complete match cannot.
Correctness among structurally accepted supported calls across **all 600**
requests is 269/386 (69.69%), versus B's 226/369 (61.25%); the denominator
includes inappropriate accepted calls from negative requests, not only true
supported inputs.

For natural/constructed unsupported cases respectively, C explicit success is
50/50 and 48/50; raw/accepted supported activations are zero in both groups.
The two remaining outputs are syntactically valid unknown functions, not
successful rejections. B raw activation is 49/50 natural and 19/50 constructed;
accepted activation is 22/100 overall versus C's 0/100. C clarification is 0/50
in each origin: 48 removal, 20 draft, 7 search calls and 25 unsupported outcomes
across the 100 cases. The bootstrap uses 27 unsupported families and 42
clarification families. Its zero-event [0,0] intervals reflect this finite
sample and are not population guarantees.

Representative private paired records show corrected task boundaries, restored
source spelling and successful task-plus-time extraction; regressions include
merging time into a task, adding a spurious temporal argument and changing
removal to draft. Full records remain in `private-paired-examples.json`.
Nonexclusive C supported-failure tags include 105 correct-operation/incorrect-
argument cases, 72 wrong task values, 35 wrong temporal values, 25 missing
temporal arguments and 26 wrong operations; tags overlap and do not sum to 131.

Median generation times A/B/S/O/C were .284/.315/.260/.295/.290 seconds.
These are per-request generation measurements, not process loading or total
CLI latency. Five real sequential A/B/C live requests also retain whole-condition
latency and raw/parsed output. They are unscored observations, not benchmark
additions. The ambiguous removal demo emits a grounded but inadequate selector
under M23, visibly illustrating the validator's semantic limitation.

## Evidence, commands and delivery boundary

All private paths below are relative to `runs/functiongemma-m23/`:
`manifest.json`, `evaluator-freeze.json`, `data/*-tokens.json`,
`partition-integrity.json`, `pilot/events.jsonl`, `pilot/checkpoints/`,
`training-integrity.json`, `predictions/{A,B,S,O,C}/comparison/`,
`paired-result.json`, `independent-score.json`, `state-verification.json`,
`final-artifact-verification.json`, `finish-events.jsonl` and
`live-demo-{0..4}-console.log`. Public [aggregate JSON](m23-results.json) contains
configurations, per-operation/origin results, intervals and artifact hashes,
but no dataset rows, gold records or raw dataset predictions.

| Artifact | SHA-256 |
| --- | --- |
| Base weights | `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b` |
| Frozen manifest | `e54a88f9616af5822681cd68e0c203629209232d5684d56e7723dd8f4bc4df8a` |
| Frozen training order/tokens | `7bed342272b861f427ec65742ac9c8d8d835d8cb65159b8e8731866f6950e44e` |
| Update ledger | `38deb1928fd1d7bd98b1938692469975b980a4fd82d21548b37a8f499aa92297` |
| Selected step 3,000 adapter | `ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86` |
| Final step 3,574 adapter | `120ca5447b1419eac3e15eb70013e51361304b6a3a60648747cd48da7a5756d9` |
| Unchanged M22 adapter | `533e1cf86d9c6e4345ece16dcd390e17630abd9d97b4a1c0f5d1ba8b60433f5c` |
| Final artifact verification | `849bf781dc4ef87a029b53784371a5ff6a270c7e1cab728469e8497878a19562` |

Implemented: data/taxonomy tools, explicit outcomes, frozen evaluation, bounded
trainer, independent scorer and live three-model CLI. Executed: exactly one
3,574-update pass, eight selection evaluations, A/B/S/C 600 predictions each,
O 400 supported predictions, offline paired scoring and five live triples.
Tested: 14 focused CPU tests across the changed conversion, family guards,
masking, parser, negative handling, recovery-ledger and independent scoring
paths; no historical full-suite rerun. Verified: frozen order, source/prompt/
generation hashes, 84 adapter tensors, unchanged M22 artifacts/base file,
236 base-tensor equality checks at each scheduled save, selected formula and
fresh-process adapter/170 Adam-state arrays/RNG/cursor restoration at step 3,000.
The latter executed **zero updates and zero predictions**; interrupted M23
optimizer continuation was not exercised. Live inference independently used
the saved selected adapter and produced changed outputs from pretrained/M22.

From the canonical checkout with existing private assets, the live entry point is:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m23.py "Remind me to mail the insurance form on Friday"
```

Omit the quoted request for interactive input. It displays raw native output,
parsed operation/arguments, structural errors, generation and whole-condition
latency and differences. Unlabeled outputs are not declared correct; no actions
execute. It needs the pinned local base, M22 adapter and M23 run manifest/result/
selected adapter. Source publication is not delivery of these private assets.

Executed commands (audit record only; do not repeat completed phases):

```sh
rtk proxy .m15-validation/venv/bin/python runs/functiongemma-m23/sequence.py
rtk proxy .m15-validation/venv/bin/python scripts/functiongemma_m23.py train
rtk proxy .m15-validation/venv/bin/python runs/functiongemma-m23/finish.py
rtk proxy .m15-validation/venv/bin/python scripts/score_functiongemma_m23.py
rtk proxy .m15-validation/venv/bin/python scripts/score_functiongemma_m23_independent.py
rtk proxy .m15-validation/venv/bin/python scripts/verify_functiongemma_m23_state.py
```

The sequence invoked training and the finish driver invoked scoring/state/demo
under sequential supervisors; these lines do not represent extra independent
runs. Exact argv, process IDs, exit codes and recovery plans are retained in
the private sequence/finish/watchdog evidence. Both persistent drivers and all
model workers exited; nothing remains to resume.

TOPv2 is the [Meta research release](https://ai.meta.com/blog/democratizing-conversational-ai-systems-through-new-data-sets-and-research/)
associated with the [original paper](https://arxiv.org/abs/2010.03546).
The bounded terms search did not recover an authoritative exact license text;
the official archive returned 403 and the acquired mirror shards lack local
terms. Conflicting secondary license labels are not treated as grants. No
substantive private-research prohibition was found; the established private
boundary was retained. No commercial-use or redistribution right is claimed.
All datasets, constructed records, model/adapter weights, optimizer/RNG state
and raw logs remain private; only reviewed source and aggregates are published
through the existing separate repository. Canonical history is not exported.

The primary gain is credible for this frozen development cohort. Remaining
limits are substantial: 131/400 supported failures, no reliable clarification,
no independent human annotation, residual inherited span inconsistencies,
one data/training configuration without causal component ablations, one prompted
baseline, unexplained calendar timing discrepancy and no action-level evaluation.
The next decision is independent review of whether to authorize focused
clarification/selector work; no further training, M24 or action integration is
authorized by this result. Preserve M22 and both M23 checkpoints.
