# M24 — continued extraction and clarification adaptation

**Verdict: CORRECT. No model promotion.** One continued BF16 FunctionGemma LoRA
pass completed all 2,200 unique records. Clarification improved strongly on the
constructed comparison, but supported extraction improvement was not established
and over-rejection increased. No checkpoint met every registered eligibility
gate. The selected final step 2,200 is a **diagnostic fallback**, not an eligible
release candidate. Preserve M23 as the reference and retain every M24 checkpoint.

On the same fresh 300 supported requests, M23 scored 162/300 (54.00%) and M24
155/300 (51.67%): **−2.33 pp, paired 95% interval [−7.67,+3.00]**, 30 corrections/
37 regressions. This interval establishes neither supported improvement nor a
statistically resolved decline. The clarification gain is 97 pp [93,100], from
1/100 to 98/100; all 100 clarification cases are agent-constructed, not independent
human evaluation. M23's historical 67.25% used another cohort and is unchanged.

## Diagnostics and data

Saved M23 outputs were used without historical regeneration. Ten supported
failures and 12 clarification cases were inspected, along with the 40 record initial
annotation pack. Omissions, incorrect boundaries, altered task content and
task/time mislabeling were distinguished from potentially plausible article or
possessive boundaries. No reference was repaired or old score changed. One
reviewed old bulk-deletion clarification reference conflicted with the explicit
unsupported-bulk contract; ambiguous bulk negatives were quarantined for M24.

M23 comparison clarification failures covered 35 missing-creation-task,
50 missing/unresolved-removal-selector and 15 operation-conflict cases. M23's order
was already shuffled, with 10–26 clarification examples per 300 record window; the
final 300 records before selected step 3,000 had 10 clarification examples and no
operation-field examples. This is evidence of uneven exposure, not a causal
explanation of checkpoint fluctuations. M24 distributes all three subtypes
throughout its order; each 100 record block has 16–21 clarification examples.

| Partition | Draft | Search | Removal | Clarification | Unsupported | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 700 | 400 | 340 | 400 | 360 | 2,200 |
| Checkpoint selection | 55 | 25 | 20 | 60 | 60 | 220 |
| Frozen comparison | 160 | 85 | 55 | 100 | 100 | 500 |

The predeclared training budget was reduced from the proposed 2,400/600
clarification examples to 2,200/400. New authored frames contribute at most two
clarification contexts and one supported contrast, without an entity Cartesian
product. This was a construction-quality choice, not evidence that 400 is optimal
or that more useful independent data is impossible. Training has 1,291 natural
supported records, 326 natural requests with project-specific negative annotations,
527 new constructed records and 56 reused constructed records. Clarification is
358 new constructed/24 reused constructed/18 natural, with 157 creation, 140 removal and
103 conflict examples. Of all 2,200 records,766 were already in the starting M23
adapter's 3,000 record history; 1,043 were optimized in any prior training history.

Comparison supported cases are 240 natural/60 constructed; unsupported cases
50 natural/50 constructed. Clarification is entirely constructed: 60 creation,
30 removal, 10 conflict. Selection uses 70 natural supported/30 constructed supported,
60 constructed clarification, 32 natural/28 constructed unsupported. References were
authored and frozen before predictions. The private 40 record owner pack and
instructions remain available; no human review has been performed or claimed.

Family protection joins normalized exact text, operation-independent source-span
masks and explicit authored contrast parents. Task/time labels and target
operation do not separate otherwise matching families. Complete/missing and
cross-operation contrasts stay together. Training, selection and comparison are
disjoint by IDs, normalized text and connected families; fresh evaluation excludes
all previous M22/M23 training/evaluation exposure. Natural positive references
match the original converter's text, operation, arguments and source parse.
Seven ambiguous bulk/any negatives and three reserved-source text collisions
were excluded before prediction. Official TOPv2 eval/test **utterance-only** reads
supported collision filtering; labels were not consumed. MASSIVE/Spider stayed
closed. Lexical masks and authored parents do not prove semantic independence
of every paraphrase; residual natural annotation inconsistencies remain.

## Actual training and checkpoint selection

Base: `google/functiongemma-270m-it`, pinned BF16 revision
`39eccb091651513a5dfb56892d3714c1b5b8276c`. Initialize from the M23 step 3,000 adapter,
with **fresh Adam**, not M23 optimizer recovery. Rank 8/direct MLX scale 8/dropout 0,
final 6 layers and existing 7 projections per layer;84 F32 LoRA tensors/632,832 parameters,
236 frozen base tensors/268,098,176 parameters. Adam LR 2e-5, betas(.9,.999), eps 1e-8,
bias correction enabled, batch 1, clip 1, seed 42, completion-only; activation checkpointing
off. The deterministic interleaved pass consumes each 2,200 record exactly once;
the 2,400 maximum is a cap and does not authorize another 200 updates.

Full-token maxima:train 475/selection 458/comparison 461; cap 475. Maximum supervised
completion 41/34/34 respectively, within 128 generated tokens. Native tools-aware
prompt/completion prefix alignment and every recorded supervised-token count
matched; no target or essential tool-schema truncation. All three conditions
use the same five tools, developer prompt, prompt-token sequences, greedy 0,
seed 42,128 token limit, no repetition penalty and the existing two added EOS
tokens. MLX/MLX-LM 0.32.2, Transformers 5.22.1, NumPy 2.5.4, PyArrow 26.0.1.

There were two narrow source corrections, fully preserved as amendments:

- Before the first optimizer attempt, explicitly require a finite aggregate
  gradient norm as well as finite loss and individual gradients.
- The first training initialization then failed before Adam initialization or
  any consumed record. Its new raw-base integrity comparison had overlooked
  LoRA wrappers' `.linear.weight` names. Mapping only the 42 known wrapped
  projection weights to their original names fixed the comparison; all 236 base
  arrays then compared equal. The original failed console, source and manifests
  remain preserved. All 1,220 saved baseline/selection predictions were retained.
  AST checks verified inference, metrics and selection functions unchanged.

The corrected initialization continued the same experiment and retained its
original absolute deadline. It was not a second optimizer trajectory or a smoke
experiment. Stepzero saved the exact M23 adapter values and 170 Adam arrays; CPU
inspection verified all 168 moment arrays zero and counter 0. The single subsequent
trajectory completed updates 1–2,200 in exact frozen order, without interruption,
replay or omitted IDs. All recorded losses and gradient norms were finite.
At each scheduled save,84 LoRA tensors had changed and all 236 base arrays passed
equality checks. Final maximum absolute LoRA-tensor change from M23 was.00904639.

Hard eligibility:clarification>=70%, raw unsupported FA<=5%, supported over-rejection
<=5%, supported exact at least starting selection 61% minus 3 pp. Rank eligible
trained checkpoints by supported exact, argument F1, clarification, earliest step.
Stepzero is reference-only. If none qualifies, the diagnostic fallback maximizes
mean(supported exact, clarification exact, unsupported exact), with supported exact,
F1, earliest ties. The comparison did not influence this rule or selection.

| Step | Supported /100 | Clarification /60 | Raw unsupported FA /60 | Over-rejection /100 | Validation loss | Eligible |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 61 | 0 | 2 | 7 | .255794 | Reference |
| 350 | 50 | 34 | 1 | 23 | .131230 | No |
| 700 | 41 | 42 | 0 | 35 | .140317 | No |
| 1,050 | 50 | 41 | 1 | 20 | .117930 | No |
| 1,400 | 49 | 44 | 0 | 25 | .128522 | No |
| 1,750 | 58 | 48 | 2 | 10 | .096438 | No |
| 2,100 | 60 | 41 | 1 | 10 | .106145 | No |
| **2,200** | **50** | **55** | **1** | **22** | **.103643** | **Diagnostic fallback** |

Step 1,750 passes the supported-retention, clarification and false-activation gates
but fails over-rejection. No later comparison-based checkpoint substitution is
permitted. Selected/final 2,200 contains the whole M24 pass; its lineage is 5,200
optimizer updates over 4,434 unique records including the starting M23 history.

## Frozen paired results

Strict `m23-native-v1` remains unchanged:exactly one complete native call,
correct function, exact argument set and full validation. No fence repair,
boundary normalization or reference repair. Invalid outputs remain failures.
Argument F1 counts exact task/when tuples on supported inputs; joint exact also
requires correct routing and validation. Raw activation includes supported native
call prefixes in malformed outputs; validator-accepted calls are separate.

| Metric | A pretrained | B M23 step 3,000 | C M24 step 2,200 |
| --- | ---: | ---: | ---: |
| Supported strict complete /300 | 7 (2.33%) | 162 (54.00%) | 155 (51.67%) |
| Supported function /300 | 139 (46.33%) | 245 (81.67%) | 228 (76.00%) |
| Argument precision | 16.42% | 71.87% | 73.59% |
| Argument recall | 10.64% | 60.99% | 58.63% |
| Argument F1 | 12.91% | 65.98% | 65.26% |
| Correct clarification /100 | 7 | 1 | 98 |
| Unsupported raw activation /100 | 46 | 4 | 0 |
| Correct explicit unsupported /100 | 1 | 96 | 88 |
| Supported over-rejection /300 | 42 (14.00%) | 43 (14.33%) | 69 (23.00%) |
| Native syntax /500 | 291 (58.20%) | 495 (99.00%) | 499 (99.80%) |
| Full validator /500 | 108 (21.60%) | 430 (86.00%) | 454 (90.80%) |
| Median generation seconds | .360 | .254 | .274 |

Principal C−B supported:−2.33 pp [−7.67,+3.00],30 corrections/37 regressions.
Natural supported:128/240→126/240,−.83 pp [−6.67,+5.00],24/26 transitions.
Constructed supported:34/60→29/60,−8.33 pp [−21.67,+5.00],6/11 transitions.
Clarification:1→98/100,+97 pp [93,100],97 corrections/0 regressions.
Explicit unsupported:96→88/100,−8 pp [−14,−3],0 corrections/8 regressions. Reduced
raw activation therefore does not establish improved unsupported handling.
Natural/constructed explicit unsupported was 50/50→48/50 and 46/50→40/50;
the additional errors mostly request clarification rather than explicitly decline.

Bootstrap:10,000 whole connected-family draws with replacement, seed 42, keep paired
predictions together, case-weighted ratio, percentile endpoints. The supported
subset has 300 families with one supported case each, so this interval reduces to
paired case resampling for that subset. Clarification has 50 families for 100 cases;
unsupported 100 families. Independent CPU parsing reproduced all three conditions'
aggregate/per-operation counts and the principal interval without model loading.

| Supported operation | B exact | C exact |
| --- | ---: | ---: |
| Draft /160 | 72 (45.00%) | 65 (40.63%) |
| Search /85 | 53 (62.35%) | 58 (68.24%) |
| Removal /55 | 37 (67.27%) | 32 (58.18%) |

Clarification by subtype:B→C is 1→59/60 creation,0→29/30 removal,0→10/10 conflicts.
Raw supported calls on clarification fell 37→1/100; accepted calls 12→0/100.
On unsupported cases, raw calls 4→0 andaccepted 1→0. Supported exact 80% and
over-rejection 5% targets fail; clarification 85%, unsupportedFA5% and syntax 98%
targets pass. Selection eligibility and positive supported-improvement evidence
also fail, so promotion is false under the frozen rule.

C task presence-aware accuracy is 191/300 (63.67%), when 218/300 (72.67%); present-only
task 130/233 (55.79%), when 118/190 (62.11%). Fields may match despite a routing error;
these are not complete-interpretation scores. Argument counts:C248 TP/89 FP/175 FN,
versus B258/101/165. Increased precision came with lower recall.

Incorrect accepted **supported-call** rate is 66/228 (28.95%)B versus 35/190 (18.42%)C,
or 66/500 (13.20%)versus 35/500 (7.00%)of all inputs. The conditional denominator
includes supported calls on negative inputs. Separately, arithmetic from frozen
all-native validator/exact counts gives 171/430 (39.77%)versus 113/454 (24.89%)accepted
calls incorrect across all five outcomes, or 34.20% versus 22.60% of all inputs.
Validation therefore remains insufficient for semantic correctness. Overall
five-outcome exact rose 259→341/500, largely due to clarification; it must not
conceal the supported extraction tradeoff.

C has 73 correct-operation cases with incorrect arguments/validation and 72 wrong
operations on supported inputs. Nonexclusive tags include 62 missing tasks,
40 missing times,41 wrong task values,32 wrong time values,10 extra times and 6 extra
tasks. Missing-field counts also reflect wrong negative routing. Private paired
examples show recovered task/time splits and preserved temporal order, alongside
regressions from a valid removal into clarification, omitted task qualifiers and
case-sensitive time changes. No such case was excluded or regraded.

## Resource evidence and demonstration

The successful pass including step zero loss and scheduled selection took
1,339.882 s monotonic/1,339.882 s calendar. Supervisor elapsed 1,343.570 s; original
registered training window, including the zero-update correction,1,532.781 s,
within its unchanged 7,200 s deadline. Median optimizer-update-plus-atomic-save
time.310453 s; first/last 100 mean losses.073507/.044939. Maximum preclip norm 169.9258;
all values finite. Peak MLX1,916,808,684 bytes(1.785 GiB); sampled treeRSS
1,451,343,872 bytes(1.352 GiB, excludes some GPU memory).

Pressure samples:427 normal,1 critical,2 warning. The nonnormal samples occurred
around 10–23 s during startup/step zero evaluation, before optimizer updates.
Global swap start/max/end was 1,809,055,744/4,401,596,989/3,881,429,893 bytes;
its cause is not attributed. The registered sustained 30 s pressure/swap guard
did not trigger; it would be incorrect to claim all samples normal. There was
no resource stop. Calendar-deadline and backward-clock guards were tested with
injected clocks; a real sleeping child was terminated by the calendar deadline
(3 s polling). Hardware sleep was not deliberately induced during training.

All 1,500 comparison predictions and seven real pretrained/M23/M24 triples are
saved. C loaded its adapter in a fresh process, verified all 84 values, then
generated 500 cases. It changed 239/500 raw outputs versus M23 and 487 versus pretrained;
changed behavior does not itself establish improvement. The seven predeclared,
labeled demonstrations show missing-task and unresolved-removal clarification,
valid task-only/unfiltered search, explicit cancellation and negation. Both
adapters still mishandle the book-title demonstration containing temporal words.
These are agent-authored illustrations, not independent benchmark results.

From the canonical checkout with pinned local base/private adapters:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py --list-examples
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py --example 1
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py "Please show my existing reminder entries."
```

Omit arguments for interactive input. Raw native output, operation/arguments,
structural errors, model differences, generation and loading-inclusive latency
are visible. C is explicitly labeled `diagnostic_fallback_not_eligible`.
Arbitrary requests remain unscored. No reminder or embedded task executes.
The historical MASSIVE Lab remains unchanged; this reuses the native comparison
CLI rather than replacing its different task/renderer architecture.

## Evidence and execution classification

Implemented:data/order/family guards, hard selection and deadline corrections,
native three-model CLI. Executed:one 2,200 update trajectory, seven scheduled
selection evaluations, three 500 case comparisons, B's 220 case step zero reference,
21 live model outputs. Stepzero reused those saved B predictions, with no duplicate
generation. Tested:21 distinct focused CPU checks; no full historical suite.
Verified:84 changed adapter tensors,236 base equality checks, zero initial Adam
moments, exact unique order, all masks, artifact hashes, fresh adapter loading and
independent paired scoring. Incomplete:extraction/over-rejection targets and
promotion. Not verified:independent human performance, forced hardware sleep,
interrupted optimizer continuation or operational application reliability.

Private evidence root:`runs/functiongemma-m24/`:original/amended manifests,
`initialization-failure.json`,`initialization-correction.json`, original and
continuation events/consoles/watchdogs,`training-deadline.json`,`pilot/events.jsonl`,
`pilot/checkpoints/`,`training-integrity.json`,`paired-result.json`,
`independent-score.json`,`private-paired-examples.json`,`live-demo-*-console.log`,
and final`completion.json`. [Aggregate JSON](m24-results.json) contains counts,
configurations, resources and hashes without dataset rows or raw predictions.

| Artifact | SHA-256 |
| --- | --- |
| Base weights | `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b` |
| Starting M23 adapter | `ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86` |
| Executed amended manifest | `e13839a9ff25bb83967cb2aa303e5ce37dff034e802b5c6994fb213fc1a0139c` |
| Frozen train order/tokens | `867622b97e878df5fed240b6166b3746f659037756d3eb9dd0bb75795cb62e41` |
| Selected/final M24 adapter | `0d1a3631ce88db7465991061a304beed0139060ea4ce3c2c70c6d647937667a9` |
| Update ledger | `535ea477c359784dd8d8a6f9d7533e24cd8f7443009bca1d146f104def95d0f4` |
| Training integrity | `e9fa89cfa64ab2b5f6ee5c37bc8b2399acc3166f9095de304d2e6a5cb239f6fb` |
| Paired result | `316ffe5d6d84e0979d2d92fd41bd878de4b5e00a664ee62d87994e9ed180728f` |
| Independent score | `0caed3dccf9c83bcf3ce5769ef7e7d3f6747a981519c42077bcd7d95153fda60` |

Executed entry points, retained for audit rather than repetition:original
`sequence.py`; after its zero-update initialization failure,
`continue_after_initialization.py` invoked
`rtk proxy .m15-validation/venv/bin/python scripts/functiongemma_m24.py train --continue-initialization`
with the original explicit deadline. It then ran C comparison, offline scoring
and the seven labeled live examples. `verify_completed.py` performed CPU-only
post-run verification. Exact argv/PIDs/exits are in the private event files.
Neither driver nor any model process remains active; do not relaunch them.

All datasets, constructed corpus records, raw predictions, weights/adapters, Adam/RNG
states and logs remain private. Precise TOPv2 license text remains unresolved;
the established private-research boundary is retained, without a redistribution
or commercial-right claim. Reviewed source/aggregate publication uses the
existing independent repository; canonical private history and the historical
tag are preserved. Final commit/tree verification is recorded in completion.

**Next decision:** retain the M23 reference and M24 diagnostic artifact; review
false clarification of valid requests and independently adjudicate contrastive
references before authorizing any further model-development experiment. This
single run cannot identify which data, optimizer or learning-rate component
caused the tradeoff. No automatic extra epoch, additional run, M25, application
action or public deployment is authorized.
