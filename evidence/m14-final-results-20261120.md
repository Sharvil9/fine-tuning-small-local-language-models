# M14 — final English MASSIVE evaluation and local release

**Verdict — PROCEED with the completed local portfolio release.** The fixed
M13 step-1,440 adapter improved complete intent-and-slot extraction on the
official English MASSIVE test. The release gate, final paired evaluation,
CLI and local HTTP demonstration have executed. The measured error rates
define the product's current limits.

The protocol was registered on 2026-11-19, and evaluation completed on
2026-11-20. The run directory retains its registration date,
`runs/massive-nlu-final-20261119`. No further training was performed.

**Release gate and freeze.** The focused independent review reproduced M13,
verified the registered checkpoint winner and loading evidence, confirmed
zero comparison-ID overlap with training or checkpoint probes, checked the
recorded reservation of official test, and exercised evaluator edge cases.
The report's reservation finding covers available checkout evidence.
[Release gate](m14-release-gate-20261119.md)

The final protocol fixed pretrained Gemma versus the selected adapter,
the existing prompt/chat template, vocabulary, tokenizer and greedy
decoding before test generation. Generation uses seed 42, temperature 0,
192 new tokens, no retries and no truncation. The longest test prompt is
646 tokens within the 1,024-token inference guard. The test shard's pinned
Git blob identity and SHA-256 were verified before preparation. All
**2,974 official en-US test records** and original annotations were retained.
[Preregistration](../runs/massive-nlu-final-20261119/preregistration.json) ·
[Final manifest](../runs/massive-nlu-final-20261119/manifest.json) ·
[Acquisition](../runs/massive-nlu-final-20261119/acquisition.json)

Both conditions completed in one model attempt each, sequentially, with
**2,974 stop outputs per condition**, no generation errors and no saved
case regenerated. The adapted process verified all 112 loaded tensors.
One atomic record per case, attempt journals, compiled raw predictions and
hashes preserve progress and support missing-only recovery. Offline replay
verified all 5,948 case records against their journals, source IDs, frozen
prompt vectors and condition identities, then reproduced every metric and
both bootstrap intervals.
[Verification evidence](../runs/massive-nlu-final-20261119/offline-verification.json) ·
[Sequence events and actual commands](../runs/massive-nlu-final-20261119/events.jsonl)

**Final held-out results.** The primary rule requires complete bare JSON,
recognized labels, grounded slot values, the correct intent and the exact
multiset of named verbatim slot occurrences. Invalid outputs remain in the
2,974-case denominator. The registered single-fence diagnostic strips only
one complete JSON or untagged Markdown fence and is reported separately.
It treated 2,950 base responses and zero adapted responses.

| Metric | Pretrained, strict | Pretrained, fence diagnostic | M13 adapter, either rule |
| --- | ---: | ---: | ---: |
| Joint exact match | 2/2,974 (0.07%) | 283/2,974 (9.52%) | **1,427/2,974 (47.98%)** |
| Intent accuracy | 0.40% | 61.23% | **79.05%** |
| Intent macro-F1 | 0.54% | 62.51% | **75.77%** |
| Slot precision | 32.43% | 21.64% | **61.17%** |
| Slot recall | 0.43% | 31.37% | **61.46%** |
| Slot micro-F1 | 0.84% | 25.61% | **61.31%** |
| JSON valid | 24/2,974 (0.81%) | 2,955/2,974 (99.36%) | **2,974/2,974 (100%)** |
| Schema valid | 24/2,974 (0.81%) | 2,954/2,974 (99.33%) | **2,974/2,974 (100%)** |
| Full validator acceptance | 19/2,974 (0.64%) | 2,065/2,974 (69.44%) | **2,910/2,974 (97.85%)** |
| Correct slot occurrences | 12 | 883 | **1,730** |
| Missing slot occurrences | 2,803 | 1,932 | **1,085** |
| Extra slot occurrences | 25 | 3,197 | **1,098** |
| Hallucinated slot occurrences | 1 | 139 | **49** |
| Invalid intent labels | 0 | 24 | **4** |
| Invalid slot labels | 4 | 866 | **15** |

Unparseable output predicts no slots for scoring. Its missing slots are
counted, while additional slots and labels inside that unparsed text remain
unobservable to the scorer. Intent accuracy counts recognized intents in
structurally valid outputs, including outputs with other validation errors.
Macro-F1 uses the **59 reference-present intents**. Slot micro metrics count
exact labeled values with multiplicity. These metric definitions carry no
official MASSIVE leaderboard slot-evaluation equivalence claim.

| Joint exact subgroup | Cases | Base, strict | Base, fence diagnostic | Adapter |
| --- | ---: | ---: | ---: | ---: |
| No slots | 994 | 0 (0.00%) | 7 (0.70%) | **626 (62.98%)** |
| Single slot | 1,331 | 0 (0.00%) | 229 (17.21%) | **577 (43.35%)** |
| Multiple slots | 649 | 2 (0.31%) | 47 (7.24%) | **224 (34.51%)** |

Strict paired improvement is **+47.92 percentage points**, with **95%
interval +46.20 to +49.60**. There were 1,426 corrections, one regression,
one pair correct under both models and 1,546 incorrect under both.

The fence diagnostic still gives **+38.47 pp**, with **95% interval
+36.62 to +40.22**, comprising 1,215 corrections, 71 regressions, 212 pairs
correct under both and 1,476 incorrect under both. Each interval uses the
registered 10,000 paired case resamples within the 59 gold-intent strata,
seed 42, inclusive percentiles. The diagnostic supports a semantic gain
beyond the change in output formatting.
[Full case-level scores](../runs/massive-nlu-final-20261119/result.json)

The adapted predictions contain 259 diagnostic same-value wrong-type
substitutions and 161 same-type containing-boundary substitutions, versus
656 and 289 for the normalized base. These diagnostics pair unmatched slot
occurrences deterministically and do not alter exact scoring. Among 77
reference cases with repeated labels, the adapter has 36 exact repeated-slot
mismatches, including 35 with incorrect counts, versus 53 and 52 for the
normalized base.

**Performance and resource use.** Per-case generation timings include
prompt prefill and decoding. Throughput below uses summed generation
timers. Attempt duration also includes model loading, prompt verification
and final integrity checks.

| Measurement | Pretrained | Adapter |
| --- | ---: | ---: |
| Generation time, seconds | 7,249.27 | 4,908.64 |
| Attempt duration, seconds | 7,268.43 | 4,923.00 |
| Mean generation latency | 2.438 s | 1.651 s |
| Median generation latency | 2.298 s | 1.593 s |
| p95 generation latency | 3.770 s | 2.680 s |
| Maximum generation latency | 7.411 s | 4.483 s |
| Cases per generation second | 0.410 | 0.606 |
| Generated tokens | 103,048 | 63,549 |
| Generated tokens per second | 14.21 | 12.95 |
| Peak MLX allocation | 3,243,306,208 B (3.02 GiB) | 3,580,468,476 B (3.33 GiB) |
| Peak sampled process-tree RSS | 3,203,399,680 B (2.98 GiB) | 3,216,506,880 B (3.00 GiB) |

Request throughput depends on generated output length. MLX allocation and
RSS measure different resources and overlap. Both watchdogs exited zero
without a stop condition. All 2,328 base and 1,601 adapted pressure samples
reported normal kernel pressure. Swap usage decreased over each condition.
The timers are monotonic measurements. Recorded calendar durations were
8,018.31 seconds for base and 74,326.95 seconds for adapted. The difference
is preserved in the logs without assigning a cause.
[Base summary](../runs/massive-nlu-final-20261119/base/summary.json) ·
[Adapted summary](../runs/massive-nlu-final-20261119/adapted/summary.json)

**Working product.** The existing CLI supports the unadapted base, M12
step 960 and selected M13 step 1,440 through its adapter argument. The new
stdlib HTTP service loads M13 once, binds to localhost by default, serves
requests sequentially and returns validated JSON. Invalid predictions or
overlong input return HTTP 422. Malformed requests return HTTP 400, and
inference failures return a sanitized HTTP 500 error. Access logging
suppresses request input and raw model output.

From the repository root:

```bash
rtk proxy .venv/bin/python -m project01.intent_slots predict \
  --text 'set an alarm for seven tomorrow morning' \
  --adapter runs/massive-nlu-m13-20261117/training/checkpoints/step-01440
rtk proxy .venv/bin/python -m project01.nlu_server --port 8765
```

From another Terminal:

```bash
rtk proxy curl --silent http://127.0.0.1:8765/health
rtk proxy curl --silent -H 'Content-Type: application/json' \
  --data '{"text":"set an alarm for seven tomorrow morning"}' \
  http://127.0.0.1:8765/predict
```

The real HTTP smoke verified all 112 tensors, took 6.05 seconds to become
ready, and returned two HTTP 200 predictions in 2.54 and 1.95 seconds,
with 3,078,455,296 bytes sampled RSS after the requests. Health identity
remained the same across both requests. The smoke service was stopped
before final evaluation. These two request timings are demonstration
measurements. The larger latency distribution above comes from the full
evaluation runner.
[HTTP execution record](../runs/massive-nlu-final-20261119/http-smoke.json)

Twenty-one new targeted tests passed, comprising 12 serving checks, seven
pressure-monitor checks and two missing-case recovery checks. Ten focused
existing evaluator checks also passed with two unrelated checks deselected.
No historical full test suite was rerun.

**Resource-monitor correction.** The old M13 watchdog's 0%-free reading
establishes its trigger. Dangerous memory pressure remains unverified from
that reading alone. The release supervisor records free percentage as
telemetry and samples kernel pressure, swap usage and VM counters. It stops
on the time/RSS caps, 30 seconds of critical kernel pressure, or at least
1 GiB of swap growth across 30 seconds of warning/critical pressure.
Those duration and growth thresholds are project choices. Live inference
and fixture tests exercised the new monitor without a training job.
[Supervisor](../scripts/supervise_nlu_release.py) ·
[Apple pressure implementation](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_memorystatus_notify.c) ·
[Apple memory-pressure documentation](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus_notify.md)

**Identities and original artifacts.** The model is
`mlx-community/gemma-3-text-4b-it-4bit`, revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. Base weights SHA-256 is
`4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6`.
The runtime records MLX/MLX-LM 0.32.2 and Transformers 5.22.1.
The dataset is Amazon MASSIVE 1.1, CC BY 4.0, Parquet revision
`ed58ac423a2f4121720918bf5301577edce4ffd3`.
[Official dataset](https://huggingface.co/datasets/AmazonScience/massive)

| Artifact | SHA-256 |
| --- | --- |
| M13 step-1,440 adapter | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| Official test Parquet | `c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e` |
| Final manifest | `7b11c19bbaf6a369f34740dd3a34243d25903db510bebfc38d2b59e8a0bae029` |
| Original inference/scoring module | `fde5a1ba8b93ada045e81d494b3aee8e9740c3e9f646a96bed21aac01a60e2f1` |
| Final runner | `73bd9c2d9748684bfe99e91c784a1918f3611f9fa9798600806c0429da3f5af0` |
| Raw base predictions | `20bf229c46566913018750990b6c46f093f390162b2ebac743ab51526b819cab` |
| Raw adapted predictions | `b13c0a1ccb3929205c8b7fd2cc1037d27132f67db21ce3d2b6d08713ce0056fc` |
| Final case-level result | `88e0b4ef161cfe28acef734e600f48ae97687ea89113eb3af6bec9de5162b96a` |

[Raw base predictions](../runs/massive-nlu-final-20261119/base/predictions.jsonl) ·
[Raw adapted predictions](../runs/massive-nlu-final-20261119/adapted/predictions.jsonl) ·
[Exact launch commands](../runs/massive-nlu-final-20261119/launch-plan.json)

**Limitations and completion.** The adapter still fails 1,547 complete
commands, including 425 of 649 multi-slot cases. It produces 49
hallucinated slot occurrences, and full validation rejects 64 responses.
The product is an English classifier over the fixed MASSIVE label space.
The bootstrap describes this paired corpus design, and serving supports
one request at a time.

Test source IDs have zero intersection with earlier train/development
source IDs. Three test utterances exactly match the selected model's
training history, increasing to four with punctuation normalization.
Across all official train/development source data, the counts are 26 and
27. These source overlaps remain in the complete official evaluation,
with no exclusions or altered references.

Training provenance retains M12's completed 960 updates and M13's
interruption after 1,621 recorded updates. The evaluated adapter contains
the saved 1,440 additional M13 updates. The following 181 updates have no
saved model state. Final-test results supported no changes to the adapter,
prompt, decoder, scorer or product behavior.

The requested local engineering release is complete. Approve the portfolio
release with the stated quality limits and original evidence. The official
test is now exposed and this final evaluation is closed.
