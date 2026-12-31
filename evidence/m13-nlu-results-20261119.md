# M13 — MASSIVE scale-up results

**Verdict — PROCEED toward independent release review and final evaluation.**
The saved M13 adapter passed all six development targets. Training stopped
on the resource watchdog before the planned 2,400 updates. Evaluation of
the selected durable checkpoint completed successfully on 2026-11-19.
Deployment reliability and official-test quality remain unverified.

**Implemented and tested.** M13 reuses the MASSIVE preparation, Gemma prompt,
JSON contract, inference CLI and M12 metric functions. The trainer adds an
explicit step-960 warm start with fresh Adam state and generation quality
on separate checkpoint probes. The 18 targeted checks passed across
`tests/test_massive_m13.py`, `tests/test_massive_qlora.py` and
`tests/test_intent_slots.py`. Ruff passed for the changed source and tests.
The historical trainer source was saved before amendment. M12 artifacts,
Spider experiments and reserved test data retain their original roles.
[Registered protocol](../docs/m13-nlu.md)

**Frozen data.** The prepared English MASSIVE training partition supplied
2,400 previously unused records, with zero repetitions or M12 exposure.
The selection contains 650 no-slot, 910 single-slot and 840 multi-slot
commands (35% multi-slot), covering all 58 intents and 53 slot types
available after exclusions. The 500 fresh development comparisons contain
151 no-slot, 228 single-slot and 121 multi-slot cases, representing 51
reference intents. Selection follows the remaining development pool's
slot-count proportions. The separate 80 checkpoint probes contain 30
multi-slot cases. IDs and normalized command variants are disjoint across
these groups and the previous M12 exposures. All targets match their
original prepared human annotations. The tokenizer audit retained the
704-token training limit, with maximum training length 680 and no truncation.
[Freeze and complete source IDs](../runs/massive-nlu-m13-20261117/frozen/manifest.json)

**Trained.** The run began from immutable M12 step 960, with every one of
112 loaded adapter tensors checked against the saved values and Adam at
step zero. The pinned base remained Gemma revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`, weight SHA-256
`4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6`.
The configuration used batch size 1, rank 8, scale 8, dropout 0, seven
projections in each of the last eight layers, 3,506,176 trainable parameters,
activation checkpointing and completion masking. Adam used LR 3e-5,
betas 0.9/0.999, epsilon 1e-8, bias correction disabled, gradient clip 1.0
and seed 42. The watchdog cap was 17,700 seconds.
[Realized configuration](../runs/massive-nlu-m13-20261117/training/configuration.json)

The update log contains the exact unique prefix of **1,621/2,400 records
(67.541667%)**. All recorded losses and gradient norms are finite, and
every logged completion fits the token cap. Six checkpoint sets at steps
240 through 1,440 retain verified adapters, Adam states, manifests and
probe predictions. Their Adam update counters match their respective steps.
The final **181 logged updates have no saved model state**.
[Training ledger](../runs/massive-nlu-m13-20261117/training/events.jsonl)

The registered rule selected checkpoint 1,440 by strict joint probe match,
then multi-slot match, slot F1, intent accuracy, lower loss, and earliest
step. Its probe score was 32/80, including 8/30 multi-slot cases. All
112 tensors changed from M12, with maximum absolute difference
0.01389849279 and finite saved values. That artifact represents 1,440
additional records (60% of the planned training budget), including 521
multi-slot commands.
[Selected checkpoint](../runs/massive-nlu-m13-20261117/selected-checkpoint.json)

| Additional updates | Probe loss | Joint matches / 80 | Multi-slot matches / 30 |
| ---: | ---: | ---: | ---: |
| 0 | 0.177379 | 26 | 6 |
| 240 | 0.169718 | 19 | 3 |
| 480 | 0.165345 | 20 | 6 |
| 720 | 0.152107 | 27 | 4 |
| 960 | **0.151296** | 25 | 6 |
| 1,200 | 0.157018 | 24 | 6 |
| **1,440** | 0.165085 | **32** | **8** |

**Interruption and resource limits.** The watchdog recorded a system memory
free indicator of 5%, then 0%, sent SIGTERM and escalated to SIGKILL after
20 seconds. Its terminal row records exit −9 and
`system memory free below 5 percent`. The source of the global pressure
is unverified. Peak logged MLX allocation was 4,505,389,958 bytes (4.20 GiB),
and peak sampled process-tree RSS was 3,810,852,864 bytes (3.55 GiB).
These measure different resources. The planned update cap and registered
validation stop were not reached. There is no final trainer result file.
[Watchdog](../runs/massive-nlu-m13-20261117/training-watchdog.jsonl) ·
[Original failed sequence](../runs/massive-nlu-m13-20261117/events.jsonl)

The watchdog reports 6,188.31 monotonic seconds (1 h 43 min 8 s).
Calendar time from the first training event to the last update was
18 h 42 min 43 s, with large gaps between update timestamps. The records
do not establish the cause of those gaps. Logged optimizer-step durations
sum to 4,818.05 seconds. Token-weighted loss across the 1,621 recorded
updates was 0.145590 over 40,580 supervised tokens. Through the selected
1,440 updates it was 0.146670 over 36,138 tokens.

**Measured.** The step-960 reference completed and was scored before M13
training. After the interruption, an evaluation-only recovery applied the
registered selection rule to all complete checkpoints. A fresh process
verified all 112 selected tensors, then generated the 500 candidate outputs.
The two models have identical prompt-token sequences, base revision,
vocabularies and greedy decoding with seed 42, maximum 192 new tokens and
zero retries. All 1,000 predictions finished with `stop`. Offline replay
reproduced all scores and the confidence interval.
[Paired scores and per-case outcomes](../runs/massive-nlu-m13-20261117/paired-result.json)

| Metric | M12 step 960 | M13 selected step 1,440 |
| --- | ---: | ---: |
| Joint exact match | 139/500 (27.80%) | 227/500 (45.40%) |
| Intent accuracy | 67.60% | 79.20% |
| Intent macro-F1 | 67.50% | 74.94% |
| Slot precision | 45.74% | 60.42% |
| Slot recall | 43.82% | 62.35% |
| Slot micro-F1 | 44.76% | 61.37% |
| Multi-slot joint exact match | 15/121 (12.40%) | 48/121 (39.67%) |
| Single-slot joint exact match | 67/228 (29.39%) | 86/228 (37.72%) |
| No-slot joint exact match | 57/151 (37.75%) | 93/151 (61.59%) |
| JSON / schema valid | 500/500 | 500/500 |
| Full validator acceptance | 483/500 (96.60%) | 490/500 (98.00%) |
| Missing / extra slots | 282 / 261 | 189 / 205 |
| Hallucinated slots | 8 | 8 |
| Invalid intent / slot labels | 5 / 7 | 1 / 1 |
| Same-span wrong-type substitutions | 67 | 55 |
| Same-type containing-boundary substitutions | 31 | 29 |
| Repeated-label cases with incorrect count | 7/13 | 5/13 |

The boundary/type counts are diagnostic pairings of unmatched slot
occurrences. They do not modify scoring. Intent metrics retain all 500
cases, with macro-F1 over 51 reference intents. Slot precision and recall
count exact named occurrences with multiplicity. Joint match also requires
full validator acceptance. Every case remains in the denominator.

There were **125 corrections and 37 regressions**, with 102 pairs correct
under both adapters and 236 incorrect under both. The **+17.60 pp** joint
gain has a **95% paired interval of +13.20 to +22.00 pp**, using the
registered 10,000 case resamples within gold-intent strata and seed 42.
No output in either run required the optional single-fence treatment, so
strict and diagnostic results coincide. Raw output text changed on 339
pairs.

| Registered development target | Observed | Result |
| --- | ---: | --- |
| Joint match gain ≥ 8 pp | +17.60 pp | Pass |
| Paired interval lower endpoint > 0 | +13.20 pp | Pass |
| Multi-slot match gain ≥ 10 pp | +27.27 pp | Pass |
| Slot F1 gain ≥ 8 pp | +16.61 pp | Pass |
| Intent accuracy change ≥ −2 pp | +11.60 pp | Pass |
| Validator acceptance ≥ 97% | 98.00% | Pass |

On “when is the next train to b. street” (12284), M13 recovered the omitted
`transport_type: train` while retaining `place_name: b. street`. On “who
will be attending the meeting this friday” (7871), it shortened the correct
date value `this friday` to `friday`, causing a regression.

Reference and candidate inference took 939.70 and 1,020.46 seconds,
respectively. Both peaked at 3,580,452,092 bytes MLX allocation (3.33 GiB),
with about 2.87 GiB peak sampled process-tree RSS. Candidate evaluation's
lowest system-memory-free reading was 66%. A third fresh process loaded
the selected adapter and returned validated alarm JSON through the CLI.
[Reference summary](../runs/massive-nlu-m13-20261117/reference/summary.json) ·
[Candidate summary](../runs/massive-nlu-m13-20261117/candidate/summary.json) ·
[Fresh CLI record](../runs/massive-nlu-m13-20261117/candidate-demo.json)

**Commands and evidence.** The following historical commands produced the
detached training sequence and the evaluation recovery. Existing run
directories contain their outputs. Their plans preserve every phase argv.

```bash
rtk proxy env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_massive_m13.py --launch
rtk proxy env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python runs/massive-nlu-m13-20261117/evaluate_interrupted.py --launch
```

The initial training launcher stopped before training because a string
was passed to its path hash helper. The corrected invocation launched one
training run. The original training failure remains in its sequence logs.
The recovery executed only candidate generation, scoring and demonstration.
[Training plan](../runs/massive-nlu-m13-20261117/training-launch-plan.json) ·
[Evaluation recovery plan](../runs/massive-nlu-m13-20261117/evaluation-recovery-plan.json) ·
[Completed recovery events](../runs/massive-nlu-m13-20261117/evaluation-recovery/events.jsonl)

The following SHA-256 values identify the main artifacts. Paths beginning
with `training/` are relative to `runs/massive-nlu-m13-20261117/`.

| Artifact | SHA-256 |
| --- | --- |
| Frozen manifest | `53dfdb656fa79e33dd3df879dd1f93e2218e5ff1397a06dc3275efe5ef34a67a` |
| Training launch plan | `e1670750bb302ac37b04da691ba4945ec34cfb973610e2b3ff4dd92677a9d872` |
| Realized training configuration | `572a0cf8c7c096fdcf4686d256ddbfcfc495b259e21a58c86e244f2382486745` |
| Training event ledger | `58d1810c1452caef9c5f3f31062b0b5a2705676be814d4e34d46c879ecddf098` |
| `training/checkpoints/step-01440/adapters.safetensors` | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| `training/checkpoints/step-01440/checkpoint.json` | `757b89465dfc5f4af66e06f87c50eb1fa786711234e9afe36bccf55a6505971d` |
| Reference predictions | `b95f6cbf871ed81618d88cc3da294bfd5cea527341b0d59eaacb74985654aad3` |
| Candidate predictions | `432c8a10181b0af0bb0a16de4c05f24e1085ee0336615bc80ffd21763632d850` |
| Paired result | `191435550ac8a2ef3361ac46a269e476a46029b848cd9fba4f3803f39858c0ca` |
| Evaluation recovery plan | `2c6cee74627616a2cbad382fce415ba4313cbb3f6d7e914592d4a00837e77187` |

**Remaining weaknesses and next action.** The selected adapter still misses
273/500 complete commands, including 73/121 multi-slot commands. Hallucinated
slots remain at eight. This is one English development experiment with an
incomplete training budget. Changes in training exposure and slot sampling
occur together, so multi-slot sampling has no isolated causal estimate.
The frozen comparison is now exposed. Submit this candidate for independent
release review, then preregister final evaluation and local deployment
checks. Resolve the interrupted run's resource limitation before any future
training. Keep this run closed and preserve the official MASSIVE test for
that later release milestone.
