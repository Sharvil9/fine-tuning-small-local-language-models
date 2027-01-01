# M22 — completed FunctionGemma reminder specialization pilot

**PROCEED to independent engineering review.** The authorized single pilot,
paired comparison, offline reproduction and live CLI are complete. This is a
successful adaptation experiment, not a reliable reminder application: strict
complete accuracy is **63.00%**, below the owner's 80% objective. No further
training or application effects were authorized or performed. M13 remains the
historical MASSIVE release; this private FunctionGemma adapter is separate.

## Executed experiment and data

- Base: `google/functiongemma-270m-it`, BF16, 268,098,176 parameters/236 tensors.
  Revision `39eccb091651513a5dfb56892d3714c1b5b8276c`.
  Weight SHA-256 `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b`.
- LoRA: last 6 of 18 layers, all seven attention/MLP projections, rank 8,
  direct MLX scale 8 (not assumed alpha/r), dropout 0. **632,832 F32 parameters,
  84 tensors**. Original BF16 weights frozen.
- Adam: LR5e-5, betas [0.9, 0.999], epsilon 1e-8, bias correction enabled;
  batch 1, clipping L2=1.0, seed 42, complete native-call completion-only loss.
- One pass: **1,500 unique training records/1,500 optimizer updates**. Fresh
  base/adapter/Adam; no smoke weights used. Checkpoints every 250 updates retain
  adapter, Adam, RNG, cursor, order/manifest hashes. No second pass/pilot.
- Sequence cap **332**, the actual complete maximum. Train lengths 272–332,
  selection 275–318, comparison 277–326. No training or target truncation.
  Activation checkpointing disabled because measured short-sequence memory fit
  the 12  GiB MLX/RSS caps; no historical 704-token setting was inherited.
- Native developer message/tools/chat template; greedy temperature 0, seed 42,
  max 128 generated tokens; stop on model EOS plus native function-response start
  and end-of-turn. Prompts/token vectors/tools/config are identical per pair.
  All 600 comparison generations stopped normally; none reached the output cap.

The adviser ZIP was absent from targeted locations. Equivalent flat-tree
conversion uses the already pinned `WillHeld/top_v2` revision
`5e382a8497d4dd28842cc0bfa85387f965ac9d8d`: 17,840 reminder training-source rows.
Final candidates: **5,467 draft, 1,620 find, 1,402 removal = 8,489**. These differ from
adviser 5,006/1,405/1,304; this is not an exact prototype reproduction. The archive
and its row-level decisions were unavailable, so an exact delta reconciliation
is not possible. All current inclusion/exclusion rules and counts are recorded.

Conversion aligns **every token of the full parse** to original utterance
characters, then preserves verbatim TODO/DATE_TIME spans. Self pronouns are
implicit ownership; ordinary retrieval words and search “all” are allowed.
Nested structures, repeated fields, non-self ownership, unresolved references,
ambiguous/bulk removals and recurrence are conservatively excluded. All normalized
duplicate groups and train/heldout text collisions are excluded. Original
source annotations, including imperfect boundaries, are not repaired.

Seed 42 partitions are **1,500/100/300**, 50/25/25% per operation, with disjoint source
IDs, normalized texts and masked template families. Original eval/test **text
only** was read for collisions; their labels and all historical evaluations
remain reserved/closed. Practical template grouping does not prove that all
semantic near-duplicates or pretraining contamination are absent.

45 conversion examples were reviewed before generation. Expanding ordinary
retrieval words changed the v2 seeded review draw: 14 additional examples were
checked during the pilot, without changing any labels/membership/settings.
The final 45-case draw is excluded from partitions; the initial review overlaps
2 training records and **zero selection/comparison records**. This is agent review,
not independent human annotation. Full source records remain private.

[Meta's official research release](https://ai.meta.com/blog/democratizing-conversational-ai-systems-through-new-data-sets-and-research/)
and [Chen et al.(2020)](https://arxiv.org/abs/2010.03546) establish research
provenance. The original archive lookup returned 403; exact applicable license
text was not recovered by the bounded search. No substantive restriction on
this private research pilot was found; it proceeded under the owner's explicit
local-use instruction. **No specific verified license, commercial-use clearance
or redistribution right is claimed.** All raw/converted data and experimental
adapters remain private; original code publication does not relicense them.

## Recovery and training integrity

The prior failed smoke trajectory remains intact. Its steps 3–5 are invalid for
LoRA-only training. Exactly **one additional authorized fixture update** restored
valid step 02 and advanced Adam 2→3: 84 LoRA tensors changed, all 236 base tensors
remained equal, loss 0.368445, gradient L2=26.2543. Independent fresh-process reload
passed. A launch-only interpreter-path error consumed zero updates and is
preserved; no fixture update was replayed.

The production loader uses the corrected explicit freeze/LoRA-only guard for
fresh adapters and saved-adapter paths. Every training update asserts exactly
84 trainable tensor identities; all 236 base tensors are compared at each durable
checkpoint. The saved ledger independently verifies the **exact complete unique
prefix 1–1500** of the frozen 1,500-record order, no omissions/duplicates, all
supervised-token counts, finite losses/gradients and Adam counters at each save.
All 84 adapter tensors differ from initialization at every checkpoint. The
original BF16 weight-file hash is unchanged. The actual pilot did not require
interruption recovery; its recovery path was not independently exercised.

| Update | Selection joint /100 | Validation loss |
|---:|---:|---:|
| 250 | 41 | 0.183005 |
| 500 | 59 | 0.130960 |
| 750 | 54 | 0.112190 |
| 1000 | 64 | 0.096444 |
| 1250 | 74 | 0.093810 |
| 1500 | 77 | 0.071361 |

The registered rule selects maximum complete semantic exact match, then function
accuracy, argument F1 and earliest step. **Step 1,500 won (77/100)**. All six trained
candidates were retained. Base selection results are preserved separately;
comparison scores were not read for training decisions. The strongest genuinely
trained candidate was evaluated, rather than falling back to pretrained weights.

Selected/final adapter:
`runs/functiongemma-m22/pilot/checkpoints/step-1500/adapters.safetensors`

SHA-256:`533e1cf86d9c6e4345ece16dcd390e17630abd9d97b4a1c0f5d1ba8b60433f5c`.
AdamSHA-256:`2319cee071c9590978d14a521929dd83a2c8dfca92dc579150cc629b8c24cecd`.
Frozen manifestSHA-256:`5aa415cf9d276a8ffa147b1999ab40e1cd68b0f1537e8f7fb02727b0e3870c0e`.
Frozen training orderSHA-256:`1e405b5fb9ec883dffccc49a4aa50bfc12f6ab1eadd9e82ed835d910dec24e4e`.

Training elapsed**616.035s** including scheduled validation,
semantic generations and checkpointing. Median update**0.235s**;
first/last 50 mean losses**0.7543/0.1446**.
Peak MLX**1.395 GiB**; peak sampled process-tree RSS
**1.007 GiB**.
Main run pressure was normal at every sample, with no sampled swap growth or
supervisor stop. RSS excludes some GPU allocation; these measures are distinct.
A throughput projection was recorded after the persistent sequence began;
this is a procedural limitation, not a pre-run projection claim.

## Frozen 300-case paired comparison

This is a strict operation plus exact case-sensitive verbatim argument-set
metric, not official TOPv2 leaderboard accuracy or a human application benchmark.
All 300 cases remain in each denominator, including malformed responses. Some
semantically equivalent boundary/preposition variants fail exact match.

| Metric | Pretrained | Step 1,500 adapter |
|---|---:|---:|
| Complete semantic exact match |5/300 (**1.67%**) |189/300 (**63.00%**) |
| Function selection |209/300 (69.67%) |291/300 (97.00%) |
| Argument precision |16.09% |75.88% |
| Argument recall |11.34% |74.49% |
| Argument F1 |13.30% |75.18% |
| Native syntax acceptance |234/300 (78.00%) |299/300 (99.67%) |
| Structural/grounding acceptance |83/300 (27.67%) |262/300 (87.33%) |
| Incorrect extra argument tuples (FP) |292 |117 |
| Unrecovered gold argument tuples (FN) |438 |126 |
| Ungrounded argument values |174 |41 |
| Median generation latency, excluding load |0.293s |0.326s |

Gain **+61.33 pp**, 185 corrections/1 regression. Paired 95% interval**[53.19,67.94]pp**,
10,000 draws, NumPy default_rng(42). Resample the 142 masked template-family IDs with
replacement, retain paired cases within every sampled family, and recompute the
question-weighted difference. Independent parsing/CPU aggregation reproduced all
counts and the interval exactly. Among 233 cases native-parseable in both
conditions, complete matches rose **5→151**: the improvement exceeds formatting.
The comparison establishes gains under this native zero-shot configuration,
not superiority over the strongest possible prompted/few-shot baseline.

| Operation | Cases | Pretrained complete | Adapted complete |
|---|---:|---:|---:|
| draft_reminder |150 |1 (0.67%) |97 (64.67%) |
| find_reminders |75 |4 (5.33%) |37 (49.33%) |
| preview_removal |75 |0 (0.00%) |55 (73.33%) |

All four registered pilot criteria pass: gain ≥5 pp, positive interval lower bound,
native syntax regression ≤2 pp and per-operation regression ≤10 pp. **80% was not
achieved.** Of 111 adapted failures, 102 have the correct function but incomplete or
incorrect arguments. Overlapping diagnostics include 63 wrong task values,
37 wrong temporal values, 22 missing when fields, 2 missing task fields and 17 extra
field keys. Structural acceptance still admits 73 incorrect complete outputs.

## Scoring corrections, preserved transparently

The original sequence stopped on an offline-only helper bug: single-example
metrics attempted empty operation summaries. A separate corrected aggregation
entrypoint avoids that helper; it did not regenerate or alter any prediction.

Independent reproduction then detected regex backtracking across **two calls**
in one pretrained response (`train:79936`). Native-one-call-v1.1 explicitly
counts call markers, enforcing the registered exactly-one-call requirement.
Original aggregate output remains `paired-result-original-aggregation.json`;
raws/frozen manifest/executed source remain untouched. Base syntax 235→234,
function 210→209 and argument FP 293→292; complete 5/189, corrections/regressions,
interval and selected checkpoint are unchanged. Every checkpoint's selection
joint/tie-rule was rechecked. The authoritative offline scorer and live comparison
apply the correction; the original frozen helper is retained as executed.

## Live demonstration and limits

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m22.py
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m22.py "Delete the reminder to return the camera"
```

The first command prompts for arbitrary text; the second supplies it directly.
Both execute fresh sequential base/adapted inference, showing raw native output,
parsed fields, grounding/schema validation, missing scheduling information and
separate generation/whole-condition latency. These are unscored live inputs,
not cached predictions or independently labeled benchmark cases. No reminder
or embedded task is executed. On this machine each demo condition took about 3 s
including loading, versus roughly 0.2–0.3s generation for the short examples.

Four actual live pairs were saved. Both models interpreted the fern reminder.
For the camera removal request, pretrained output invented `delete_camera`;
the adapter returned grounded `return the camera`. For a lights command,
pretrained declined, while the adapter hallucinated `toggle_lightcase`; validation
blocked the unknown function. For Friday search, “Friday” versus “for Friday”
illustrates a boundary convention difference, not proof of a semantic failure.

On 12 separate **constructed, agent-authored** ambiguous/unsupported diagnostics,
structurally accepted supported calls increased **2→8** after adaptation:
unsupported requests 2/9→5/9, clarification cases 0/3→3/3. This is a failure signal,
not an independent human false-activation estimate. No negative/clarification
training was supplied. Non-parsing or rejection alone does not establish correct
clarification. Do not claim reliable rejection, operational safety or execution
readiness from this pilot.

## Evidence, commands and stopping boundary

- `evidence/m22-results.json`: executed configuration, all checkpoint hashes,
  compact paired/failure/resource statistics and private-evidence SHA inventory.
- `runs/functiongemma-m22/data-v2/manifest.json`: frozen data/tools/source/settings.
- `pilot/events.jsonl`, `pilot/checkpoints/`, `pilot/result.json`: actual training.
- `predictions/base/`, `predictions/adapted-1500/`: immutable raw case records.
- `continuation/`: plans/PIDs/logs, corrected recovery, integrity audit, scoring
  correction, original-source snapshots, live demos and terms/review limitations.
- `independent-score.json` and `diagnostics/`: offline reproduction/negative cases.

Executed main phases used the existing supervisor, serially:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/supervise_nlu_release.py --log runs/functiongemma-m22/continuation/training-watchdog.jsonl --seconds 7200 --rss-gib 12 rtk proxy .m15-validation/venv/bin/python scripts/functiongemma_m22.py train
rtk proxy .m15-validation/venv/bin/python scripts/score_functiongemma_m22.py
rtk proxy .m15-validation/venv/bin/python scripts/score_functiongemma_m22_independent.py
```

These are executed-command evidence, **not instructions to repeat training or
saved evaluation**. Exact baseline/adapted argv and PIDs are in sequence events.
Original driver stopped after its scoring error; a separate finish sequence ran
only the previously unexecuted live/diagnostic phases. Eleven focused tests pass,
including the discovered two-call regression; no historical/full suite reran.

**Implemented/executed/verified:** one genuine BF16 LoRA pass, frozen-base and
adapter-state guards, native masks, durable checkpoints, fresh-process selected
adapter evaluation, 600 paired predictions, independent offline metrics and live
CLI. **Not verified:** 80% target, human/real-world reliability, robust rejection,
strongest prompting comparison, actual pilot interruption recovery, commercial/
redistribution rights and off-device backup of excluded artifacts.

Canonical source history stays local; reviewed source/aggregate documentation
use the existing separate privacy-reviewed public repository. No dataset records,
experimental weights/adapter/optimizer or private logs are published. The original
MASSIVE snapshot tag is preserved. Final Git/ref/status verification is recorded
in `runs/functiongemma-m22/continuation/completion.json` after publication.

**Stop here for independent review.** The next useful decision is whether a
separately approved data revision should address verbatim task/temporal boundaries
and unsupported/clarification cases. No second experiment, real effects,
integration, model replacement or historical holdout access is authorized.
