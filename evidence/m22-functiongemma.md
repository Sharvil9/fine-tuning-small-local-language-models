# M22 — FunctionGemma reminder specialization: blocked smoke

**Verdict: CORRECT. Incomplete; no baseline, pilot, paired evaluation or live
FunctionGemma demonstration was completed.** This is an execution-failure record,
not an end-to-end specialization success. Historical M13 remains the release.

## What ran and what failed

The pinned local `google/functiongemma-270m-it` BF16 base loaded through the
existing project MLX/MLX-LM 0.32.2 environment. Base: 268,098,176 parameters,
236 BF16 tensors, revision `39eccb091651513a5dfb56892d3714c1b5b8276c`;
weight SHA-256 `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b`.
No replacement model, quantization or dependency installation was needed.

A first attempt failed before optimizer updates because MLX arrays do not have
`.copy()`. `mx.array(v)` corrected the snapshot. Its zero-update failure and
finite real forward evidence remain in `runs/functiongemma-m22/smoke-load-attempt1/`
and `smoke-attempt1-failure.json`. No smoke update was replayed.

The second attempt executed all **five authorized optimizer updates**, on five
separate authored technical fixtures, with one atomic checkpoint per update.
Steps 1–2 were LoRA-only. After step two the fresh `mlx_lm.load(adapter_path=...)`
restored adapter/Adam values but left the base trainable; the script omitted a
post-load freeze/assertion. Steps 3–5 consequently optimized base weights as well
as LoRA. Their 320-tensor saves include 236 unintended base tensors, versus 84
LoRA tensors at steps 1–2. A final trainable-change check raised
`KeyError: 'model.embed_tokens.weight'`; exit 1. There is no successful smoke
`result.json`. The earlier `step2-reload.json` checked value restoration but
missed this boundary and cannot establish correct training continuation.

| Update | Loss | Pre-clip gradient L2 | Update/checkpoint seconds | Status |
| --- | ---: | ---: | ---: | --- |
| 1 | 0.508980811 | 29.116714 | 3.982 | LoRA-only |
| 2 | 0.257357150 | 44.879623 | 0.303 | LoRA-only |
| 3 | 0.000088751 | 0.384863 | 4.250 | INVALID: base trainable |
| 4 | 4.118184566 | 526.251465 | 5.858 | INVALID: base trainable |
| 5 | 4.885648727 | 492.548279 | 4.031 | INVALID: base trainable |

The exact executed smoke configuration was batch 1, seed 42, completion-only loss,
last 6 of 18 layers, all seven attention/MLP projections, rank 8, MLX scale 8,
dropout 0; Adam LR5e-5, betas [0.9, 0.999], epsilon 1e-8, bias correction enabled,
L2 clipping 1.0. Intended trainables: 632,832 parameters/84 tensors. Source:
`scripts/smoke_functiongemma_m22.py`. Current source contains the correction;
it is not a verbatim snapshot of the failed executed script. No immutable exact
pre-correction script snapshot was saved. Logs, checkpoint bytes and commands
are preserved; do not claim full source-level replay reproducibility.

All five recorded losses/gradients were finite. The invalid phase's loss jump
and large gradient norms are not evidence about valid LoRA stability or task
learning. These are training fixtures, not validation results.

## Small correction and independently executed verification

The correction explicitly freezes the reloaded model, unfreezes only `lora_a`
and `lora_b`, and asserts the exact trainable-name set before every update and
after reload. No optimizer update has been executed with this correction.

A fresh separate process loaded the valid step-two artifact using
`scripts/verify_functiongemma_m22_step2.py`, with **zero gradients, zero optimizer
updates and zero generated predictions**. It verified:

- 84 saved LoRA tensors/632,832 parameters, all equal to loaded values;
- 42 nonzero LoRA-B matrices;
- All 236 base tensors exactly equal to the original in-memory BF16 base;
- Unchanged original model weight-file SHA-256;
- 170 Adam-state tensors exactly restored, optimizer step 2, RNG restored;
- Raw load initially exposes 320 trainable tensors, reproducing the issue;
- Corrected freeze leaves precisely 84 trainable tensors;
- Finite base/adapted logits, max absolute probe difference **1.5**.

This proves the step-two artifact is intact, loadable, affects logits, and can be
loaded with the corrected trainable boundary. It does **not** demonstrate a
corrected optimizer continuation, held-out performance or application quality.

Valid step2 adapter SHA-256:
`d0e48c2901c6791a0ca7042fe536e94e6d22d37862b827eb40f0ddf6982c4961`.
Adam: `3c4bef14c333b8b5432ddea2f23581e233b44ac51396e5c2792a012901a1a80a`.
RNG: `feddace183ae7f45bf5439ceb3948d6b0fa608418996c8de7a5d450a33106750`.
This is an engineering smoke checkpoint, **not a selected pilot adapter**.
Checkpoint 3–5 hashes and the complete step2 inventory are in the companion JSON.
Never initialize the pilot from any smoke checkpoint.

## Native template and masks

All five technical fixtures use native developer/tool declarations, the real
chat template and function-call markers. Prompt/full token pairs were
267/289, 264/281, 266/282, 267/290, 264/280; supervised completions 22, 17, 16, 23, 16.
Each prompt was an exact prefix of its full training sequence; the loss returned
those full supervised token counts, and independent decoding verified function
names, grounded argument text and complete call delimiters. No fixture was
truncated. This does not establish sequence feasibility for unprepared TOPv2
training data. No pilot sequence cap has been selected.

## Resources

Second smoke attempt: 28.038s supervisor elapsed, peak MLX 6,527,221,774 bytes (6.079 GiB); sampled process-tree RSS 2,981,183,488 bytes (2.776 GiB). Valid step2 cumulative peak MLX was 1.407 GiB. Warning pressure(flag 2) and system swap growth of 2.878 GiB were observed during the invalid phase; global swap does not prove exclusive attribution to this process. The watchdog did not stop the run because its sustained 30 s pressure rule was not reached. No safeguards were weakened.

Independent zero-update verification: 4.608s script/9.230s supervisor, peak MLX 1.273 GiB, sampled RSS 1.027 GiB; exit 0, no watchdog stop. RSS excludes some GPU allocations and is not interchangeable with MLX allocation. No long-run throughput projection is justified by the failed smoke.

## Dataset and experiment state

The adviser ZIP was not found in targeted Downloads/workspace/attachment
searches. Authorized equivalent conversion has not yet been implemented.
Pinned TOPv2 mirror: `WillHeld/top_v2`, revision
`5e382a8497d4dd28842cc0bfa85387f965ac9d8d`. Local training shard has 124,597 rows,
including exactly 17,840 reminder rows. Intent counts and all three shard
hashes/metadata counts are in the companion JSON and local
`runs/functiongemma-m22/dataset-acquisition.json`.

**Prepared training records: 0; frozen selection records: 0; frozen comparison
records: 0.** The reported adviser candidate counts 5,006/1,405/1,304 have not
been reproduced and are not project training counts. Original eval/test files
were acquired, but semantic labels remain uninspected/reserved. Reading their
file hashes or Parquet metadata is not label-based evaluation.

TOPv2 attribution: Chen et al. (2020), *Low-Resource Domain Adaptation for
Compositional Task-Oriented Semantic Parsing*; acquired from
[WillHeld/top_v2](https://huggingface.co/datasets/WillHeld/top_v2).
Applicable original usage terms remain **unverified**; the mirror card did not
establish them. The original download lookup failed. No affirmative license
permission is claimed. Raw/converted data are not published. Resolve terms
before dataset-dependent training/distribution decisions.

## Requested paired outcomes

| Measurement | Pretrained | Fine-tuned pilot |
| --- | --- | --- |
| Comparison cases generated |0|0|
| Complete semantic accuracy |Not measured|Not measured|
| Function selection, argument precision/recall/F1 |Not measured|Not measured|
| Syntax validity, missing/additional/ungrounded arguments |Not measured|Not measured|
| Corrections/regressions/paired interval |Not applicable|Not measured|
| Interactive reminder demonstration |Not implemented|Not implemented|

No successful or failing reminder predictions were generated to illustrate
application quality. Authored smoke targets are supervision, not predictions.
Do not run a FunctionGemma demo command: none exists. The existing MASSIVE Lab
remains the historical demonstration, not this new specialization.

## Execution commands and durable evidence

Executed second smoke under the existing supervisor:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/supervise_nlu_release.py --log runs/functiongemma-m22/smoke-watchdog-attempt2.jsonl --seconds 600 --rss-gib 16 rtk proxy .m15-validation/venv/bin/python scripts/smoke_functiongemma_m22.py
```

**Never repeat that command.** All five smoke updates have been consumed.
Executed independent verification:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/supervise_nlu_release.py --log runs/functiongemma-m22/step2-verification-watchdog.jsonl --seconds 120 --rss-gib 12 rtk proxy .m15-validation/venv/bin/python scripts/verify_functiongemma_m22_step2.py
```

It is complete; do not repeat it. Exact absolute argv/PIDs/plans are in the run
launch JSON files. Original groups 66648/67014 exited; verification group 67484
exited with watchdog exit 0. Inspect actual state on continuation.

Companion `evidence/m22-functiongemma.json` includes output values and local
artifact SHA-256 inventory. Referenced private logs, datasets and model states
are deliberately excluded from Git/publication. Preserve them locally, including
invalid checkpoints. Source updates use a reviewed local commit and the existing
independent privacy-reviewed publication mechanism; no canonical refs or model/
dataset artifacts may be pushed. Final commit/remote status is recorded in
`runs/functiongemma-m22/completion.json` after finalization.

## Classification and next action

- **Implemented:** native technical fixtures, atomic smoke adapter/Adam/RNG
  checkpoints, corrected explicit reload freeze/trainable guard, independent
  load-only verification.
- **Executed:** real BF16 FunctionGemma forward/backward/Adam on five fixtures;
  steps 1–2LoRA-only, steps 3–5 invalid scope; separate zero-update verification.
- **Tested/verified:** genuine initial LoRA adaptation, valid step-two artifact,
  native masks on five fixtures, fresh reload/Adam/RNG equality, changed finite
  logits and original base equality. Corrected guard exercised with the real
  loaded model. No unnecessary historical/full test suite reran.
- **Incomplete/not verified:** corrected optimizer continuation, dataset terms/
  conversion/partitions, long-run stability, baseline, pilot, selection, paired
  outcomes and live reminder comparison. No promotion or 80/90/95% claim.

**BLOCKER:** the brief's explicit maximum five smoke updates is exhausted before
corrected LoRA-only continuation was demonstrated. Its autonomous-correction
instruction does not authorize a sixth update beyond the explicit ceiling.
The smallest next authorization is **one additional update on a new separate
engineering fixture after valid step-two reload**, retaining Adam step 2 and verifying
base/trainable integrity before and after. Never replay fixtures 1–5 or use invalid
checkpoints 3–5. Once verified, resolve TOPv2 usage terms and freeze reviewed
partitions before the already conditionally authorized baseline/pilot. Do not
start a second pilot, expand tools or reopen historical holdouts.
