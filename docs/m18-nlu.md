# M18 — one bounded targeted extraction experiment

The owner supplied the M18 authorization after the completed M17 comparison.
M13/original beat the selected stronger pretrained prompt; remaining complete
slot extraction is the hypothesis. This authorizes one new trajectory, not a
second optimizer run, a framework change, official-test measurement or release
promotion. Preserve every earlier experiment and its frozen implementation.

## Data intervention

Use 2,400 unique authentic English MASSIVE training records: 360 no-slot (15%),
960 single-slot (40%) and 1,080 multi-slot (45%). Exclude all 2,589 source IDs
with recorded optimization in M12 pilot/smoke or interrupted M13, plus the next
ambiguous unlogged M13 source `massive:en-US:3569`. Existing exact-conflict,
cross-split and conservative punctuation/case/whitespace equivalence exclusions
leave 8,860 candidates. Eight explicit training-only quality exclusions leave
8,852. The first proposal and its review remain preserved. No labels are repaired.

Sampling seeds every available intent and up to three distinct examples per
available slot. It then fills the three quotas by proportional intent cells,
with bounded deterministic preference for repeated labels, temporal fields,
event_name and multiword-span proxies. Seed 42 defines all ranks and final
order. The maximum allowed intent share is 12%; realized maximum is 273/2,400
(11.375%). All 58 available intents and 53 available slot types are represented;
this is not coverage of all 60/55 ontology categories. The final sample has
831 temporal and 167 repeated-label commands, 371 commands with event_name,
and 484 multiword-span proxy commands. Proxies do not establish error labels.

A direct training-only spot review covered 62 final records, including rare
slots and fixed feature samples. Clear errors and conservative ambiguities
were excluded with reasons in `configs/m18-training-exclusions.json`. Original
data, targets and excluded records remain unchanged. This is not exhaustive
semantic certification of all 2,400 annotations. Dataset conventions and noise
remain limitations. No teacher or synthetic labels are used.

Reuse the exact M17 allocation: selection 160 (40/60/60 slot buckets) and
comparison 478 (154/236/88), with unchanged IDs, order and authentic targets.
Selection has 120 slot-bearing examples. Comparison has 324 slot-bearing
examples, 53 intents, 110 temporal and 11 repeated-label commands. It must not
influence training, selection or stopping. Generate the M13 comparison outputs
first, save them without scores, and do not open their quality until the new
checkpoint identity has been selected and sealed.

## Configuration and runtime

Initialize from M13 step 1,440, adapter SHA-256
`dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90`.
Keep the pinned four-bit Gemma revision, MLX/MLX-LM 0.32.2, original M14 task
prompt, tokenizer/chat template, greedy generation and exact evaluator.

Train the same last eight layers, 56 quantized modules, 112 LoRA tensors and
3,506,176 trainable parameters. Rank 8, MLX scale 8, dropout 0, no DoRA. Use
fresh Adam at step zero, LR 1e-5, betas 0.9/0.999, epsilon 1e-8, bias correction
false, no LR schedule, global gradient clipping 1.0, batch size 1, accumulation
1, activation checkpointing and completion-only masking. No packing, padding,
implicit shuffling, second pass or source replay. Consume the frozen order once,
with a cap of 2,400 updates. Every update logs its source before computation and
logs completion only after finite optimizer/model state has materialized.

The sequence cap stays 704. Real tokenizer checks found train full maximum
682, selection 662 and comparison 655 tokens; maximum supervised train
completion is 79 tokens. Prefix alignment and no truncation are checked again
in the actual trainer. Every training and validation loss checks the exact
supervised-token count. Inference retains the original 1,024-token guard and
192-token output budget; all frozen prompts fit. All generation settings are
recorded explicitly in the plan rather than passed through a project TOML.

Use seed 42 at initialization and reset it before every update and probe.
Dropout is zero and decoding is greedy. No stochastic state crosses these
units; order is already frozen and host Python/NumPy RNG is not used. Save the
observed MLX RNG keys and this reset policy with every checkpoint. Recovery
recreates the next unit's seed; it does not claim to restore an unsupported
opaque MLX global RNG position.

The practical training limit is 18,000 monotonic seconds, including step-zero
and scheduled selection work. Historical M13 median optimizer time is about
2.37 seconds; M17 C mean generation is about 2.35 seconds. A planning allowance
of 2,400 optimizer steps, 13 ×160 generations, a full optimizer-step-time proxy
for each validation forward, and 900 seconds overhead is about 16,400 seconds.
This is a projection, not a guarantee. Record the actual step-zero probe time
and updated projection before the first update. Enforce the cap regardless.
If the measured step-zero cost projects beyond the remaining approved budget,
stop before the first optimizer update and report it rather than increasing it.

Use the unchanged pressure-aware supervisor API with the explicit five-hour
M18 cap; its historical CLI and policy stay untouched. MLX soft and sampled
process-tree RSS limits are each 16 GiB. Stop on sustained critical pressure or
pressure with rapid swap growth; free-memory percentage is telemetry only.
Reference and candidate inference each have a separate 6,000-second cap.

## Checkpoint selection and stopping

Evaluate masked loss and strict semantic quality on all 160 selection records
at step zero and every 200 updates. Save all raw outputs, including invalid or
unfinished responses. Token loss is diagnostic and never selects a checkpoint.

Rank eligible saved checkpoints by: nonempty-reference joint correct count,
then overall joint correct count, then slot micro-F1, then earlier step.
Step zero is the unchanged M13 fallback. A new candidate must gain at least one
correct slot-bearing selection example over step zero and satisfy:

- Intent accuracy decline no more than two points relative to step zero.
- No-slot joint decline no more than three points (at most one of 40 cases).
- Full validator acceptance at least 97% and at most one additional rejected
  case relative to step zero.

A meaningful improvement adds at least one correct slot-bearing example to the
running best eligible checkpoint. Tiebreak improvements can change selection
but do not reset the meaningful-improvement counter. After at least 1,200
updates, stop when four consecutive scheduled evaluations have no meaningful
improvement. This includes earlier scheduled evaluations in the counter. Retain
M13 if no eligible new checkpoint improves its primary selection count.

Every atomic checkpoint contains adapter, Adam, observed RNG keys, next order
index/hash, selection/ranking/counter state, loss accumulators, elapsed budget,
probe identity and a hash of the recorded ledger prefix. Atomic rename and
directory fsync publish only complete checkpoints. Preserve best and all other
saved checkpoints. Independently replay selection from raw probes before
opening comparison scores.

Stop on nonfinite loss, gradient, adapter or Adam state; data/order/hash drift;
unexpected truncation; resource limits; early stopping or the update/time cap.
Do not launch another experiment to replace an interrupted or failed run.

## Recovery and independent comparison

Before launch save objective, prerequisites, frozen inputs, exact commands,
expected outputs, failure conditions and recovery instructions. Run detached
with caffeinate and file logs. Pause the Lab until all model workloads finish.

After interruption inspect actual PIDs, watchdog, durable checkpoint and every
update_started/completed event. Exact recovery is allowed only if all state
hashes verify, no terminal result exists, and both ledgers end exactly at that
checkpoint with no later or ambiguous started record. Restore adapter/Adam
exactly, use the registered unit seed policy and subtract actual prior supervised
elapsed time from the five-hour budget. Otherwise do not resume training.
Updates beyond durable state are spent exposure, not a saved release. Preserve
the interruption and evaluate only an eligible checkpoint already selected in
durable state after investigation. Never replay consumed records.

Load the sealed selected adapter in a fresh comparison process; verify all
112 tensors and the adapter hash, then generate the same frozen 478 prompts
with identical decoding. Retain every failure. Inference recovery fills only
missing atomic records; never regenerate saved wrong/invalid answers.

Report strict and symmetric single-fence diagnostics, complete slot and intent
metrics, no/single/multiple-slot groups, temporal/repeated-label groups, type,
boundary/missing/extra errors, paired corrections/regressions, costs and losses.
Intervals use the unchanged 10,000 paired resamples within reference-intent
strata, seed 42; all equivalence groups are singletons. Subgroups and diagnostic
intervals are supplemental, without multiplicity correction.

All seven **strict** comparison promotion criteria must pass: overall joint
gain ≥5 pp; slot-bearing joint gain ≥7 pp; overall paired interval lower
endpoint >0; slot micro-F1 gain ≥5 pp; intent decline ≤2 pp; no-slot decline
≤3 pp; validator acceptance ≥97%. Report the symmetric fence diagnostic
separately, with the same policy for both models. Failed criteria preserve
M13. Even a passing result is a recommendation for review, not automatic release
promotion. Exposure, sampling and optimizer settings change together; do not
claim that sampling alone caused the result.

Stop after this experiment, report, relevant experimental Lab integration,
targeted verification and reviewed local commit. No official-test measurements,
downstream actions, replacement experiment or silent promotion.
