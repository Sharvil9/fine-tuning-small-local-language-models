# M16 — Adaptation Lab execution evidence

**PROCEED to local M16 review.** The working comparison application has been
implemented and demonstrated on this Mac. No M17 experiment is authorized.
Starting source HEAD: `e0991e9f305a03302f4bab61e4d873c44b7bc1fe`.
M15's source archive was rechecked before editing and matched
`285a9b4c8540861e3e6d376c15fe67a4213bb23e352d34e6ac2c742e43474fcf`.
The reviewed M16 commit and final state are recorded in
`runs/m16-adaptation-lab/completion.json` after commit creation.

## Start and demonstrate

From `${PROJECT_ROOT}`:

```bash
rtk proxy uv run --locked project01-lab
```

Open `http://127.0.0.1:8766/`, choose an example or enter a command, and click
Compare models. Default: pretrained versus M13. Choose M12 on either side
for the earlier checkpoint. The server is currently running from the isolated
validation environment; inspect `server-relaunch.json` before starting another.
For a foreground launch, Ctrl-C stops the server and active worker.

Actual isolated setup and server commands:

```bash
rtk proxy env UV_PROJECT_ENVIRONMENT=.m15-validation/venv uv sync --locked --extra dev --extra data --offline
rtk proxy env PYTHONDONTWRITEBYTECODE=1 .m15-validation/venv/bin/project01-lab --port 8766
```

All setup reused local assets. No new dependency, model download, training,
framework migration, official-test inference, Spider holdout access or remote
publication occurred. The working `.venv` was retained.

## Implemented

- `src/project01/adaptation_lab.py`: a separate stdlib HTTP application, memory-only
  comparison jobs and sequential fresh subprocesses. `project01-lab` is a new
  console entry. Existing NLU runtime and `project01-serve` stay unchanged.
- `src/project01/lab/`: HTML/CSS/JavaScript interface with live results, optional
  manually supplied reference JSON, neutral exact-occurrence differences,
  recorded M14 benchmark and concise technical explanation.
- Strict inspection and single-fence diagnostics stay distinct. Raw text is
  unchanged. User-reference scoring calls the frozen evaluator; references
  never enter worker stdin or model prompts. Repeated label/value occurrences
  remain separate. No semantic-correctness claim is made without a reference.
- Model IDs are allowlisted as `base`, `m12`, `m13`; requests cannot supply paths.
  Each child exits before the next starts. Base loading explicitly verifies
  zero LoRA tensors; adapted loading verifies the 112 saved tensor values.
  Pair results require equal shared configuration and exact prompt-token IDs.
- A 90-second condition deadline kills and waits for the worker. Loading,
  generation, invalid output, busy and error states are displayed. Input/model
  changes clear prior UI results. Generation errors retain partial raw output
  and produce an error status; that branch was tested with a fixture.
- Localhost-only binding; same-origin POST checks; bounded request bodies; no
  access log, prompt history, external assets, telemetry or application actions.
  Normal use retains one job in server memory, replaced by the next, expired
  on access after 15 minutes, or removed on shutdown. Explicit verification
  scripts and browser checks separately save development evidence.
- `scripts/build_lab_benchmark.py`: reproducible compact extraction from five
  hash-pinned M14 sources, including recorded examples from each paired outcome.
  `--check` compares the committed summary with source derivation. An experiment
  array permits later registered summaries without rewriting historical M14.

## Executed — genuine local models

The explicit demonstration driver was launched once, detached, with file-backed
output and one saved request/job ID per pair:

```bash
rtk proxy env PYTHONDONTWRITEBYTECODE=1 .m15-validation/venv/bin/python scripts/verify_adaptation_lab.py --output runs/m16-adaptation-lab/development-pairs
```

**Ten pairs / 20 fresh condition processes completed.** The first eight cover
no-slot, single-slot, multi-slot, spelled-out/numeric times, descriptors,
repeated fields and ambiguous/unsupported input. The final two compare M12/M13
and reverse the order to M13/base. All twenty have distinct PIDs, exit zero and
finish `stop`. Each pair's configuration and prompt-token vectors match exactly;
its first process's terminal monotonic timestamp precedes the next start.
Base conditions report zero adapter tensors and `adapter: null`, including
base after M13; adapted conditions report 112 and the approved artifact hashes.
The final driver output is: “Ten development pairs verified, including M12
selection and base after M13.” This is development evidence, not a benchmark.

The recorded diagnostic interpretations below are **unscored**. No independent
references were supplied for these eight commands. A parsed structure does not
necessarily pass the vocabulary/grounding validator.

| Pair | Development command | Pretrained after fence diagnostic | M13 |
| --- | --- | --- | --- |
| 1 | hello there | `{"intent":"general_greet","slots":[]}` | `{"intent":"general_quirky","slots":[]}` |
| 2 | turn off the kitchen lights | `{"intent":"iot_hue_lightoff","slots":[{"name":"device_type","value":"lights"},{"name":"color_type","value":"kitchen"}]}` | `{"intent":"iot_hue_lightoff","slots":[{"name":"house_place","value":"kitchen"}]}` |
| 3 | set an alarm for seven tomorrow morning | `{"intent":"alarm_set","slots":[{"name":"time","value":"seven"},{"name":"date","value":"tomorrow"},{"name":"timeofday","value":"morning"}]}` | `{"intent":"alarm_set","slots":[{"name":"time","value":"tomorrow"},{"name":"timeofday","value":"morning"},{"name":"time","value":"seven"}]}` |
| 4 | set an alarm for 7:30 tomorrow morning | `{"intent":"alarm_set","slots":[{"name":"time","value":"7:30"},{"name":"date","value":"tomorrow"},{"name":"timeofday","value":"morning"}]}` | `{"intent":"alarm_set","slots":[{"name":"time","value":"7:30"},{"name":"date","value":"tomorrow"},{"name":"timeofday","value":"morning"}]}` |
| 5 | remind me to call Alex tomorrow at 9 in the morning | `{"intent":"alarm_set","slots":[{"name":"alarm_type","value":"call"},{"name":"time","value":"9 in the morning"},{"name":"date","value":"tomorrow"}]}` | `{"intent":"calendar_set","slots":[{"name":"event_name","value":"call"},{"name":"person","value":"Alex"},{"name":"date","value":"tomorrow"},{"name":"time","value":"9"},{"name":"timeofday","value":"morning"}]}` |
| 6 | play some relaxing jazz music | `{"intent":"play_music","slots":[{"name":"music_genre","value":"jazz"},{"name":"music_descriptor","value":"relaxing"}]}` | `{"intent":"play_music","slots":[{"name":"music_genre","value":"jazz"}]}` |
| 7 | set alarms for seven and eight tomorrow | `{"intent":"alarm_set","slots":[{"name":"time","value":"seven"},{"name":"time","value":"eight"},{"name":"date","value":"tomorrow"}]}` | `{"intent":"alarm_set","slots":[{"name":"time","value":"seven"},{"name":"time","value":"eight"},{"name":"date","value":"tomorrow"}]}` |
| 8 | start a timer for fifteen minutes, or maybe just cancel it | `{"intent":"alarm_remove","slots":[{"name":"duration","value":"fifteen minutes"}]}` | `{"intent":"alarm_set","slots":[{"name":"time","value":"fifteen minutes"},{"name":"time","value":"cancel"}]}` |

These outputs make both adaptation and limitations visible. M13 still emits
`time: tomorrow` on the spelled-out alarm input. The repeated-field case keeps
both times. In the music example M13 omits `relaxing`, which appears in the base
output. The unsupported timer/cancellation example produces a non-vocabulary
`duration` slot from the base and an implausible M13 interpretation. The UI
exposes these facts without arbitrary repairs or choosing a winner.

### Observed performance

Measured over the twenty driver conditions, excluding the separate browser
pair and compatibility request. Each generation timer includes prefill/decoding;
verification, load and complete condition timers measure separate scopes.
Small counts and different inputs prevent a general latency-comparison claim.

| Variant | Conditions | Median generation s | Median load s | Median verification s | Median condition s | Peak MLX bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 9 | 2.743 | 3.517 | 1.889 | 8.556 | 3,227,105,040 |
| m12 | 1 | 2.241 | 3.709 | 1.877 | 8.140 | 3,560,431,572 |
| m13 | 10 | 2.463 | 3.650 | 1.884 | 8.323 | 3,573,670,132 |

Pair wall times ranged **16.35–18.26 seconds**, including fresh-process overhead.
Normal UI requests do not save these metrics to disk; the verification driver
explicitly preserved them. Per-case records retain full tokens and raw outputs.

## Browser verified

The actual browser loaded all three views. A separate real comparison used
`turn off the hallway lights`, with a developer-entered expectation through the
optional user-reference mechanism: `iot_hue_lightoff` and `house_place: hallway`.
This manually supplied expectation is not independent benchmark truth.

The base returned fenced JSON with `device_type: lights` and `place_name: hallway`;
M13 returned raw JSON with `house_place: hallway`. Under the diagnostic view,
the base differed from that reference and M13 matched. In strict mode the base
was rejected for its fence. Pair time was **17.12 s**; generation was **3.14 s**
base and **2.32 s** M13. Visible identity details showed separate PIDs 9313/9319,
zero/112 adapter tensors and identical prompt-token digest
`8a817b0ab711d8a82f373881f888bc0c118c0be1b61218a9cc2b38631d8f16f0`.

A non-vocabulary reference produced a visible error before inference. Changing
the selected model cleared both prior predictions. Raw responses, strict errors,
manual-reference labels and historical metrics were inspected in the browser.
AX records are `browser-live.txt`, `browser-identities.txt`,
`browser-reference-error.txt`, `browser-strict.txt` and `browser-stale-clearing.txt`.
Screenshots: `live-comparison.jpg` and `benchmark.jpg` in the run directory.

The server was restarted once while idle to load the final generation-error
handling branch. The original and relaunch logs/PIDs remain separate. A real
`/predict` compatibility request on that final server returned HTTP200 in
**8.163 s** for `turn off the bedroom lights`, with `iot_hue_lightoff` and
`house_place: bedroom`. `/health` is ready with `busy: false`. The original
M14 service's twelve focused route tests also passed unchanged.

## Tested and packaged

- **25 targeted Python checks passed**: 13 Lab checks and 12 original HTTP checks.
  They cover model selection, serial ordering/busy handling, subprocess exit and
  timeout cleanup, exact raw preservation, normalization, repeated/type
  differences, reference rules, pairing failure, partial generation errors,
  HTTP constraints and recorded-source consistency.
- Node rendering fixtures passed for literal invalid/raw text, HTML-safe output,
  repeated fields, reference-only correctness labels and stale-result clearing.
  Actual browser behavior was checked separately above.
- Ruff checks passed for new Python source/tests; JavaScript syntax passed.
  `uv lock --check --offline` passed, with the dependency lock unchanged.
- Offline wheel build passed; the archive contains all four frontend/benchmark
  assets and the `project01-lab` console entry. Wheel SHA-256:
  `986063bea9d60dafe3157fce91fd3135f3273be64831029b4df7323d7f777ebb`.
- No full test suite or historical benchmark was rerun. Fixture checks establish
  implementation behavior; the model evidence above establishes real inference.

Commands and exit results are in `checks.json`, `final-checks.json` and
`wheel-verification.json` under `runs/m16-adaptation-lab/`.

## Preserved identities and limits

The following protected artifacts match their original M14 identities:

| Artifact | SHA-256 |
| --- | --- |
| `src/project01/intent_slots.py` | `fde5a1ba8b93ada045e81d494b3aee8e9740c3e9f646a96bed21aac01a60e2f1` |
| `src/project01/nlu_server.py` | `c4fc87b5defa382aebb8b03954c6413a6d5de8068b6f3a28ebd1de99d8cbe4f0` |
| `scripts/run_massive_final.py` | `73bd9c2d9748684bfe99e91c784a1918f3611f9fa9798600806c0429da3f5af0` |
| `scripts/prepare_massive_nlu.py` | `18a601e52ea0e36330e7a574308a044ace72c599d3dffa60bd25b8c16873da99` |
| `scripts/run_massive_qlora.py` | `a0345f102738d172c3ff6f80fdab4f80e1d26c9ea7aaed0bb1b7159419443de3` |
| `runs/massive-nlu-m13-20261117/training/checkpoints/step-01440/adapters.safetensors` | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| `runs/massive-nlu-m13-20261117/training/checkpoints/step-01440/adapter_config.json` | `18724cfd83c78554cae932cdfb09fb7f286c0ff2d1780bb61b3259c97989e133` |

The benchmark builder additionally checked the M14 manifest, complete result,
raw base/adapted journals and original case source hashes. Its compact snapshot
is `src/project01/lab/m14.json`, SHA-256 `4fb1cd44f20f4689ef400e314932fcad863e7a9bdd005c050c3788d6471e9570`.
M14 remains 2,974 cases, with original scoring, denominators, subgroup results,
corrections/regressions and overlap disclosure. No historical value was changed.

**Not verified:** an improved model or stronger prompted baseline, new held-out
performance, application-action reliability, arbitrary-checkout portability,
off-device recovery or public distribution. Fresh-process loading adds deliberate
overhead. The 90-second timeout is a local operational bound, not a generation
configuration change. Existing external-asset and absolute-provenance-path
requirements remain. Historical M13 training is still interrupted.

**Exact next action:** owner reviews and uses Adaptation Lab, then supplies the
M17 brief if further development is wanted. Stop here. No prompting experiment,
training, action integration, deployment or framework change is pending.
