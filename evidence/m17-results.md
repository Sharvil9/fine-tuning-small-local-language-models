# M17 — adaptation versus stronger prompting

Completed 2026-12-29 UTC. **PROCEED to review of a bounded follow-up training
proposal.** No training is authorized or initiated by this result. M13 and its
original inference prompt remain the selected release configuration.

The existing adapter outperformed the selected defined, six-shot pretrained
prompt on the frozen 400-case internal cohort. All five preregistered primary
criteria passed. This establishes an advantage over this prompting alternative;
it does not establish superiority over every prompting strategy or production
readiness. The enhanced prompt harmed the adapter's extraction performance.

## Execution and integrity

The experiment was preregistered in source commit
`1183338865387ce67e3c4fc3e00090660efbe162` before comparison generation. See
[registration](m17-preregistration.md) and [allocation](m17-allocation.json).
The eligible development pool was 1,138 records: 100 prompt-development,
160 future selection, 400 comparison and 478 future comparison. The comparison
contains 122 no-slot, 185 single-slot and 93 multi-slot commands, 49 reference
intents, 95 temporal commands and 16 repeated-label commands. All equivalence
groups are singletons. Historical exposure and all training-equivalent commands
were excluded. The missing historical two-ID test-equivalence exclusion list
was reconstructed from source-only opaque keys before allocation; no test
predictions informed prompting. This warning remains documented.

Two formulations were considered on the same fixed twelve prompt-development
commands. All 100 development commands received tokenizer-only checks for the
first candidate; they were not all generated. V2 was selected using pretrained
development joint match, 3/12 versus 0/12. Its definitions cover the existing
60 intents and 55 slots; demonstrations are exact training records
162, 4293, 96, 721, 6742 and 308. No teacher or synthetic gold was used.

A/B/C/D ran serially in fresh processes, one attempt each, with 400 saved
predictions each, 1,600 `stop` finishes, zero missing, generation-error or
length-limited outputs. Base processes verified zero adapter tensors; adapted
processes verified all 112. No comparison prediction was regenerated. No
partial comparison scores were inspected to change the experiment. All full
prompts plus the 192-token completion budget fit the shared experimental
4,096-token guard; neither prompts nor answers were truncated. M14's original
guard and implementation remain unchanged.

The base is `mlx-community/gemma-3-text-4b-it-4bit`, revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`; adapter is M13
`runs/massive-nlu-m13-20261117/training/checkpoints/step-01440`, SHA-256
`dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90`.
MLX/MLX-LM 0.32.2 and Transformers 5.22.1 used the pinned tokenizer/template.
Every condition used seed 42, temperature 0, max_tokens 192, retries 0,
truncation false, add_generation_prompt true, prefill_step_size 2048,
max_kv_size null, kv_bits null, kv_group_size 64 and quantized_kv_start 5000.
The complete settings and frozen source/artifact hashes are in `comparison/plan.json`.

## Quality results

All values below are percentages. A = pretrained/original; B =
pretrained/enhanced v2; C = M13/original; D = M13/enhanced v2. Every headline
accuracy denominator is 400, including invalid outputs. Intent macro-F1 covers
the 49 reference-present intents. Slot precision/recall/F1 count exact
label/value occurrences as a multiset, over 408 gold slot occurrences; invalid
unparseable responses contribute missing gold slots. Exact slot multiset
accuracy ignores intent but requires schema-valid output. Slot-bearing joint
uses all 278 commands with at least one reference slot.

| Symmetric single-fence metric | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Joint exact match | 14.25 (57) | 22.50 (90) | **49.25 (197)** | 36.25 (145) |
| Intent accuracy | 64.25 | 70.50 | **82.25** | 77.00 |
| Intent macro-F1 | 64.75 | 67.88 | **82.28** | 73.50 |
| Slot precision | 23.75 | 33.00 | **62.09** | 61.88 |
| Slot recall | 31.37 | 32.60 | **64.22** | 33.82 |
| Slot micro-F1 | 27.03 | 32.80 | **63.13** | 43.74 |
| Exact slot multiset | 17.00 | 27.75 | **56.50** | 45.50 |
| Joint, slot-bearing /278 | 20.14 (56) | 18.71 (52) | **44.24 (123)** | 23.38 (65) |
| Joint, no slots /122 | 0.82 (1) | 31.15 (38) | 60.66 (74) | 65.57 (80) |
| Joint, single slot /185 | 26.49 (49) | 20.00 (37) | **48.65 (90)** | 25.41 (47) |
| Joint, multiple slots /93 | 7.53 (7) | 16.13 (15) | **35.48 (33)** | 19.35 (18) |
| JSON validity | 99.50 | 100.00 | 100.00 | 100.00 |
| Schema validity | 99.25 | 100.00 | 100.00 | 100.00 |
| Full validator acceptance | 71.50 | 94.75 | 98.25 | 98.50 |

Strict scoring uses unmodified raw JSON. The symmetric diagnostic removes only
one complete JSON/untagged fence, without commentary, nested fences or content
repairs. It treated 396/1/0/0 rows for A/B/C/D respectively. Strict and normalized
joint match are identical for B, C and D. Full strict metrics are preserved in
the result JSON, alongside all eight case-level score sets.

| Strict raw metric | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Joint exact match | 0.00 | 22.50 | 49.25 | 36.25 |
| Intent accuracy / macro-F1 | 0.75 / 0.93 | 70.25 / 67.72 | 82.25 / 82.28 | 77.00 / 73.50 |
| Slot precision / recall / F1 | 0 / 0 / 0 | 32.84 / 32.35 / 32.59 | 62.09 / 64.22 / 63.13 | 61.88 / 33.82 / 43.74 |
| Exact slot multiset | 0.00 | 27.75 | 56.50 | 45.50 |
| Joint, slot-bearing /278 | 0.00 | 18.71 | 44.24 | 23.38 |
| JSON validity | 1.00 | 99.75 | 100.00 | 100.00 |
| Full validator acceptance | 0.50 | 94.50 | 98.25 | 98.50 |

## Paired effects and decision

Intervals use 10,000 paired case resamples within reference-intent strata,
seed 42, inclusive percentiles. Each draw keeps the two conditions paired.
There are 49 strata overall and 43 on the 278 slot-bearing commands. Singleton
equivalence groups support case resampling. These intervals condition on this
corpus design; secondary intervals are nominal and not multiplicity-adjusted.

| Normalized contrast | Joint gain, pp [95% interval] | Corrections / regressions | Slot-bearing gain, pp [95% interval] |
| --- | --- | ---: | --- |
| **Primary C − B** | **+26.75 [21.75, 31.75]** | **132 / 25** | **+25.54 [19.42, 31.65]** |
| Secondary C − A | +35.00 [30.00, 40.00] | 155 / 15 | +24.10 [17.99, 30.22] |
| Secondary B − A | +8.25 [4.25, 12.25] | 59 / 26 | −1.44 [−5.76, 2.88] |
| Secondary D − C | −13.00 [−17.75, −8.25] | 37 / 89 | −20.86 [−26.62, −15.11] |
| Secondary D − B | +13.75 [9.75, 17.75] | 77 / 22 | +4.68 [0.36, 8.99] |

The five primary gates passed: joint gain +26.75 pp ≥5; interval lower
+21.75 >0; slot-bearing gain +25.54 ≥5; intent change +11.75 ≥−2;
slot micro-F1 change +30.33 ≥0. Of the 107 net additional correct commands,
71 (66.36%) are slot-bearing and 36 have no slots.

This is substantive extraction improvement. B and C already have identical
strict/normalized joint counts. As a **posthoc diagnostic only**, the 372
commands where both responses pass the full validator yield 88 versus 192
joint matches, 269 versus 305 correct intents and 106 versus 221 exact slot
multisets (B versus C). This output-dependent conditional subset does not
replace the preregistered 400-case result or provide an independent estimate.

## Failures and actionable limitations

Normalized JSON-invalid case counts A/B/C/D are 2/0/0/0; schema-invalid counts
are 3/0/0/0. Cases with unsupported intents are 2/12/1/6; cases with unsupported
slot labels are 99/6/0/0. Unsupported slot **occurrences** are 111/6/0/0.
Grounding/repetition failures occur in 18/5/6/0 cases. These categories overlap.
Validator rejection counts are 114/21/7/6; all remain in denominator 400.

C still fails 203/400 commands. Of those, 132 have a correct intent but fail
complete extraction. C misses 146 gold slot occurrences and adds 160 nonmatching
occurrences, with 43 same-value/wrong-type and 29 same-type containment-boundary
pairs under the existing diagnostic. It mismatches repeated labels in 6/16
commands, including four occurrence-count mismatches. Most frequent missing
labels are date and event_name (16 each), place_name and time (11 each), person
(10), relation (9) and media_type (8). These overlapping diagnostics describe
errors; they do not relabel annotations or establish causal interventions.

Enhanced prompting improves base joint match largely through no-slot commands:
B − A is +37 no-slot but −4 slot-bearing matches. For the adapter D − C is
+6 no-slot but −58 slot-bearing matches. D's missing slots rise from 146 to
270; recall falls from 64.22% to 33.82%, while precision stays near 62%.
This is consistent with extraction suppression; the experiment does not isolate
which definition, demonstration or recency instruction causes it.

C accepts 393 outputs, of which 196 are jointly wrong. Validator acceptance
therefore remains a format/vocabulary/grounding measurement, not operational
reliability. Multi-slot joint accuracy is only 33/93 (35.48%). Ontology limits,
annotation noise, lack of an unsupported-input class and unknown real-world
performance remain. Training history is the preserved interrupted M13 history;
M17 did not train or repair it. Forty-nine of 60 intents are represented here.
Only two enhanced candidates and twelve generated development commands were
considered. The comparison is now exposed and cannot serve as a fresh holdout.

## Observed inference cost

Generation timing includes prompt prefill and decoding, excluding fresh model
loading/verification. Sequential fixed ordering, caches, thermals and unrelated
host activity can confound latency; these are measured costs, not randomized
hardware causal estimates. RSS is sampled process-tree telemetry, excludes some
MLX/GPU allocations, and is not directly comparable to peak MLX allocation.

| Cost | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Mean prompt tokens | 592.2475 | 2119.2475 | 592.2475 | 2119.2475 |
| Mean generated tokens | 33.5875 | 22.2300 | 22.1900 | 17.2050 |
| Median generation seconds | 2.473 | 5.423 | 2.238 | 4.876 |
| Mean / p95 seconds | 2.659 / 4.024 | 5.591 / 7.676 | 2.352 / 3.291 | 4.682 / 6.075 |
| Supervised monotonic seconds | 1075.56 | 2252.36 | 952.34 | 1883.67 |
| Peak MLX GiB | 3.01 | 3.21 | 3.33 | 3.58 |
| Sampled peak RSS GiB | 2.86 | 1.14 | 2.89 | 2.91 |

Enhanced v2 adds exactly 1,527 tokens per command, about 3.58× total prompt
length. B's median generation is 2.19× A's; D's is 2.18× C's. C uses about
59% less median generation time than B, while its peak MLX allocation is higher.
The four supervised conditions total 6,163.93 seconds (102.73 minutes), excluding
development checks and postprocessing. All sampled pressure levels are normal
(1), sampled swap use is zero, and all watchdog exits are 0 with no stop reason.
Main-run calendar and monotonic totals differ only by milliseconds. Earlier
development calendar/monotonic gaps remain unexplained; no cause is inferred.

## Artifacts and verification

Run root: `runs/m17-prompt-comparison/`. Raw journal hashes:

| Artifact | SHA-256 |
| --- | --- |
| comparison/plan.json | `50b4eec790377c087a577c35c4faf5f09f56e44d4b3e4af876b25de838135e07` |
| comparison/preregistration.json | `4416ad3d296c572cebaa4bc28781626878aceac4d888cb7557dfd3a62cd796c6` |
| comparison/cases.jsonl | `0a2d48933fbd27af3178e02b860f62fafbc14071bfa0622a7e7f69c2fad12ca1` |
| comparison/A/predictions.jsonl | `439de66ff63d06fec1ef5e81d7168571a1760ab2cddb62e3ff6f89fd7277aac0` |
| comparison/B/predictions.jsonl | `8a638070aa56b5c1881d4265e046a7e4d2170cb24d390e61610a02ba27a4a24e` |
| comparison/C/predictions.jsonl | `2380eb14a05c890244bcec73f6808bc6f2abbd7035488b718f9719b4d32ec497` |
| comparison/D/predictions.jsonl | `050b5f9252c7a5a6a2e21820a855a31ccbc2ad775732e32294cf8f0bf256b7e6` |
| comparison/result.json | `61bc9e8076a3368ecd13bdf65cb38ac524e006dfe100e39033477878910b5734` |
| configs/m17-enhanced-v2.json (repository-relative) | `271e62773e142cc46a8b32f01be06ce3d7fbba1ab0b572773e3abe3d9dc42eda` |

`comparison/offline-verification.json` verifies all 1,600 atomic records against
journals, event hashes, frozen prompt vectors and stored validations, reproduces
all eight score sets and the primary interval. The additional offline replay
recorded in [quantitative evidence](m17-results.json) reproduces all ten named
strict/normalized paired effects and their ten slot-bearing intervals. Source
hashes and per-condition operational details are included there. No model was
loaded for either scoring replay.

Actual main command, launched once from the repository root; **do not repeat**:

```bash
rtk proxy /usr/bin/caffeinate -i .m15-validation/venv/bin/python \
  scripts/run_prompt_comparison.py sequence \
  --plan runs/m17-prompt-comparison/comparison/plan.json \
  --sha256 50b4eec790377c087a577c35c4faf5f09f56e44d4b3e4af876b25de838135e07
```

The launcher persisted absolute argv in `comparison-launch.json`; the command
above is its equivalent repository-relative spelling. Its terminal sequence
event records the result hash. Offline verification/snapshot command executed:

```bash
rtk proxy .m15-validation/venv/bin/python scripts/build_prompt_comparison_view.py
```

The Lab now offers M17 and the unchanged M14 snapshot in its recorded selector.
It shows four conditions, separate strict results, extraction denominators,
paired effects, cost and first-in-frozen-order examples of each B/C outcome.
Browser checks verified M17 metrics, strict expansion, negative intervals and
switching to preserved M14, without new predictions. AX snapshots and screenshots
are in the run root. The restored server uses process group 36780 on
`http://127.0.0.1:8766/`; inspect `server-relaunch.json` and actual processes
before managing it. Model workloads have ended; normal Lab requests may load
models on demand. Nine targeted Python tests passed, together with new-code
Ruff checks, JavaScript syntax, frontend rendering/selector fixtures and
`git diff --check`. No full historical suite or model generation was run for
these checks. Actual commands/outputs and the reviewed completion commit are
recorded in the run's `final-checks.json` and `completion.json` artifacts.

## Interpretation and next decision

1. **Adaptation versus stronger prompting:** C beats this B configuration on
   every primary criterion, with 132 corrections and 25 regressions.
2. **Slot-bearing improvement:** 52 → 123/278, +25.54 pp; 71 of the 107 net
   joint improvements require extraction. Remaining accuracy is 44.24%.
3. **Enhanced prompt on adapter:** harmful overall and on slot-bearing commands;
   do not replace the release prompt with it.
4. **Formatting/vocabulary explanation:** insufficient to explain the gain.
   B/C strict and normalized joint scores coincide; gains also remain within
   the conditional subset where both pass every validator check.
5. **Cost:** the enhanced prompt adds 1,527 tokens and roughly doubles median
   generation time in these runs. C is faster than B, with higher peak MLX use.
6. **Actionable weakness:** missing, mistyped, boundary and repeated slots,
   particularly complete multi-slot extraction; intent-only gains cannot
   resolve most correctly routed failures. No deterministic gold repairs.
7. **Further training:** evidence justifies proposing one bounded experiment
   on verified, previously unconsumed training records, retaining the original
   prompt/ontology and testing semantic extraction with no-slot/intent guards.
   Preregister data order, update cap, optimizer initialization, selection and
   stopping rules before execution. Do not blindly resume interrupted Adam
   state or infer that more exposure guarantees improvement. Use the still
   untouched 160 selection cases for the authorized selection protocol and open
   the 478 comparison reserve once after final configuration selection.

**Implemented:** frozen allocation, two prompt versions, registered runner,
incremental recovery, offline verifier and relevant recorded-view integration.
**Executed:** 48 prompt-development and 1,600 comparison predictions, serially.
**Tested/verified:** atomic/journal/vector identities, unchanged scorer replay,
paired intervals, model/adapter isolation, complete budgets and measured costs.
**Not established:** best possible prompting, improved production reliability,
real-world unsupported-input behavior or the benefit of further training.
**Remaining capacity:** 638 reserved cases (160 selection + 478 comparison).
M14 official test and historical Spider holdout remain closed. Stop at M17;
owner/adviser review and a separate M18 brief are the exact next action.
