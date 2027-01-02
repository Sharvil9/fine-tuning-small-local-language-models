# Public publication snapshot

This independent public history begins with a reviewed snapshot of an existing
locally developed project. Original private Git history is not included.
Original code is MIT; third-party material keeps its own terms. See
[publication notes](PUBLICATION-NOTES.md) and [notices](THIRD_PARTY_NOTICES.md).
Current experiment status and measured limitations are recorded in the README
and evidence reports. Source publication does not include datasets or trained
experimental adapters.

# Fine-Tuning Small Local Language Models

**M25 FunctionGemma Adaptation Lab is ready locally.** Compare real pretrained,
M23 reference and M24 unpromoted outputs; inspect/edit a non-executing reminder
preview; save blind references or clearly marked exploratory feedback privately.

```sh
rtk proxy .m15-validation/venv/bin/python scripts/run_functiongemma_lab.py --port 8770
```

Open **http://127.0.0.1:8770/**. Use the existing running instance if available.
Choose one, two or all three models. Human review starts with zero owner labels;
the private 48-input queue has no supplied gold answers. References, revisions,
raw outputs, judgments and separate edits persist in
`runs/functiongemma-lab/private/reviews.sqlite3`; exports are in its `exports/`
directory. Nothing is automatically sent to training or executed as an action.
[Operator guide and actual screenshots](docs/functiongemma-lab.md),
[M25 executed evidence](evidence/m25-results.md).

Verification completed 11 real predictions through the browser, restart/import
persistence, and 32 focused/legacy Lab checks. Agent verification is separate from
owner evaluation. No new model-quality or operational-safety claim is made.
M23/M24 identities and the registered native prompt/decoding remain unchanged.
No training, historical holdout generation or M26 occurred. Public source excludes
private adapters, queue inputs and reviews; the command needs the existing local
assets. The historical MASSIVE Lab remains available separately on port 8766.

![Actual FunctionGemma model disagreement](docs/images/m25-live-comparison.jpg)

**M24 continued training is complete; the new adapter is not promoted.** On a
fresh paired comparison, M23 → M24 supported exact match was **162/300 → 155/300
(54.00% → 51.67%)**, difference **−2.33 pp [−7.67, +3.00]**. Clarification rose
**1/100 → 98/100** on agent-constructed cases, while supported over-rejection
rose **14.33% → 23.00%**. Explicit unsupported accuracy also fell **96% → 88%**,
despite zero unsupported supported-call activations. No checkpoint passed all
hard selection gates; final step 2,200 is a labeled diagnostic fallback.

The single continued BF16 LoRA pass completed 2,200 unique records from M23 step
3,000 with fresh Adam. All base/masking/numerical guards passed after a preserved
zero-update initialization correction. The calendar deadline was retained.
M23 remains the native reference; the historical MASSIVE Lab still uses M13.
[M24 results](evidence/m24-results.md), [aggregate evidence](evidence/m24-results.json),
[registered contract and selection](docs/m24-reminder.md).

Try the live pretrained → M23 → M24 comparison with existing private assets:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py --list-examples
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py --example 1
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m24.py "Please show my existing reminder entries."
```

Omit arguments for interactive input. Raw outputs, parsed arguments, validation,
latency, differences and the diagnostic status are visible. Only the predeclared
agent-authored examples are scored; arbitrary input stays unscored. Seven live
triples ran, including a temporal book-title failure. No reminders or embedded
tasks execute. All training/evaluation records and adapters remain private.
The M24 model-development gate remains closed. M25 above adds only the separately
authorized application and private human-review workflow.

**FunctionGemma M23 completed — partial development success.** A fresh-base
BF16 LoRA pass consumed 3,574 unique records; semantic selection chose step
3,000. On 400 fresh family-separated supported requests, M23 reached **67.25%**
versus M22's **56.50%** under the identical five-tool contract: **+10.75 pp**,
paired 95% family interval **[6.01,15.49]**, 63 corrections/20 regressions.
Argument F1 increased from 65.80% to 75.56%. All primary improvement checks pass.

Practical readiness remains unmet: supported accuracy is below 80% and exact
clarification is **0/100**. Unsupported raw false activation was **0/100**, with
98 correct explicit unsupported outcomes, but 75 clarification requests still
produced supported calls (46 accepted by validation). Syntax was 600/600;
validation does not establish correctness. Negative cases mix natural and
agent-constructed examples, without independent human annotation. M23 is not
promoted to an application release. [Results/configuration](evidence/m23-results.md),
[aggregate evidence](evidence/m23-results.json), [contract](docs/m23-reminder.md).

Compare real pretrained → M22 → M23 outputs sequentially from the canonical
checkout with the existing pinned base and private M22/M23 assets:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m23.py "Remind me to mail the insurance form on Friday"
```

Omit the request for interactive input. The CLI shows raw native output, parsed
arguments, structural errors, model differences and generation/whole-condition
latency. Unlabeled requests remain unscored; no reminder or embedded task runs.
All five live comparison requests completed. Model artifacts and datasets are
not distributed with source. Stop for independent review; no further experiment
or M24 is running or automatically authorized. Historical M13 remains the
MASSIVE Lab model below, and M22 evidence remains unchanged.

**FunctionGemma M22 pilot completed:** a separate native reminder specialist
trained on 1,500 examples reached **63.00% strict complete match versus 1.67%**
pretrained on a frozen 300-case comparison (+61.33 pp; paired 95% CI [53.19, 67.94]).
The goal of 80% remains unmet, and unsupported/clarification diagnostics worsened.
This is a private experimental adapter, not a replacement for the historical
M13 release below. See [M22 results](evidence/m22-results.md).

Live native comparison from the canonical checkout with private pilot assets:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m22.py "Delete the reminder to return the camera"
```

It loads base then adapter sequentially and shows real raw/parsed output,
validation and latency. No reminder or embedded task is executed. Pilot datasets
and adapters are not distributed in the public source repository.

Project 01 specializes a local **Gemma 3 4B Instruct** model for English intent
classification and verbatim slot extraction. It demonstrates genuine 4-bit
QLoRA adaptation, paired evaluation and inspectable local inference on a 24 GB
Apple Silicon Mac.

**Adaptation Lab** compares pretrained and fine-tuned predictions side by side.
The selected model is **M13 step 1,440**, with the original task prompt. It is
an experimental NLU component: it proposes structured interpretations and
executes no actions. Validator acceptance does not establish semantic accuracy.

## Try the demonstration

From the repository root, after restoring the [required assets](#local-assets):

```bash
rtk proxy uv sync --locked --extra dev
rtk proxy uv run --locked project01-lab
```

Open [Adaptation Lab](http://127.0.0.1:8766/). Enter a command, keep **Pretrained
Gemma → M13**, and click **Compare models**. Try `turn off the hallway lights`.
Expect roughly 15–20 seconds for a pair on the recorded machine, including
fresh loading; this is an observation, not a deadline or performance guarantee.

- Structured fields, differences, raw output and model identities are visible.
- **Single-fence diagnostic** removes only one complete JSON/untagged Markdown
  fence. **Strict raw JSON** preserves the original acceptance rule.
- An optional expected interpretation is explicitly user-provided and never
  enters the model prompt. Without a reference, differences are unscored.
- **Recorded benchmark** shows saved M14, M17 and M18 evidence without inference.
  Recorded outputs never substitute for a live request.
- Verification, loading, generation (prefill plus decoding), whole-condition
  and pair timing have separate scopes. Each condition exits before the next.

Ctrl-C stops the foreground server and its worker. Do not start a duplicate if
port 8766 is already in use. Requests remain on localhost, normal use saves no
prompt history, and no downstream action is performed. The intended use is a
trusted local demonstration, not a multi-user service.

Follow the [two-minute demonstration script](docs/demonstration.md), including
an identified regression and a no-model-loading fallback route.

![Actual M19 local comparison: pretrained versus M13](docs/images/adaptation-lab.jpg)

Captured from real M19 inference against an explicitly user-provided development
expectation. This single demonstration is not a benchmark.

## What the model learned

The official-test result below belongs to **M13**, not to the unpromoted M18
experiment. Historical evaluations remain closed; these are preserved results.

| Evidence / cohort | Comparison | Joint exact match | Interpretation |
| --- | --- | --- | --- |
| M14: all 2,974 official English MASSIVE test records | Pretrained strict / pretrained single-fence / M13 | 0.07% / 9.52% / **47.98%** | Semantic gain remains after formatting normalization |
| M17: 400 separately frozen internal development commands | Pretrained enhanced six-shot / M13 original | 22.50% / **49.25%** | +26.75 pp, paired 95% interval [21.75, 31.75] |
| M17: same 400 commands | M13 enhanced / M13 original | 36.25% / **49.25%** | The enhanced prompt harmed the adapter |
| M18: 478 separately allocated development commands | M13 reference / selected M13 fallback | 48.54% / 48.54% | Identity control; no new model promoted |

M14 M13 intent accuracy is **79.05%**, slot micro-F1 **61.31%**, and multi-slot
joint match **34.51%** (224/649). Validator acceptance is **97.85%**, while joint
match is only 47.98%. The remaining extraction failures are material.
M17 compares one selected prompting alternative, not the best possible prompt.

Joint match requires the correct intent, exact multiset of labeled verbatim
slot occurrences, and full validation. Invalid outputs remain in denominators.
Slot F1 counts exact labeled occurrences with multiplicity. These are project
metrics, not an official MASSIVE leaderboard-equivalence claim. M14 intervals
use 10,000 paired case resamples within reference-intent strata, seed 42.
Three M14 test utterances exactly match selected training text (four after
punctuation normalization); all official records were retained and disclosed.

Evidence: [M14 final](evidence/m14-final-results-20261120.md),
[M17 stronger baseline](evidence/m17-results.md),
[M18 incomplete experiment](evidence/m18-results.md), and
[M19 release verification](evidence/m19-release.md).

## Architecture and adaptation

```mermaid
flowchart LR
    U[English command] --> P[Fixed prompt and Gemma tokenizer]
    P --> G[Frozen 4-bit Gemma + optional LoRA]
    G --> J[Greedy JSON generation]
    J --> V[Schema, vocabulary and grounding checks]
    V --> O[Structured prediction or visible error]
    O --> C[Optional reference comparison]
```

The base is `mlx-community/gemma-3-text-4b-it-4bit`, revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. MLX/MLX-LM 0.32.2 adapts seven
projections (`q/k/v/o/gate/up/down`) in each of the last eight transformer
layers: **56 modules, 112 tensors, 3,506,176 trainable parameters**. Rank is 8,
MLX scale 8, dropout 0. Base weights remain frozen. MLX scale directly multiplies
the LoRA update; do not equate it with another library's alpha convention.

M12 completed 960 updates. M13 warm-started its adapter with fresh Adam,
LR 3e-5, batch 1, clipping 1, seed 42, activation checkpointing and a 704-token
cap. Completion-only loss masks the prompt; complete answers remain supervised.
The selected M13 state adds 1,440 unique records to M12's 960. Its run stopped
after 1,621 recorded updates; the following 181 are absent from the saved model.
Checkpoint selection used separate development task metrics, not loss alone.

M18 attempted one fresh-Adam, LR 1e-5 extraction-focused extension. Its registered
pressure/swap guard stopped at 600 updates, with only 400 durable. Neither saved
new checkpoint passed selection guardrails. Its last 200 updates cannot be
replayed, and its changed adapter has no independent comparison-quality result.
The 160 selection and 478 comparison allocations are now exposed.

[Technical interview notes](docs/technical-notes.md) explain masking, leakage,
selection, failures and untested alternatives. The API's validator checks output
structure and grounding; temporal coherence, unsupported requests and application
policy are outside its contract.

## Local assets

Git contains source, tests, the lockfile, compact evidence and historical scripts.
It excludes downloaded weights, prepared data, adapters, environments and raw runs.
An ordinary clone **does not include a trained model or all benchmark evidence**.

| Required asset under the source root | Identity / recovery |
| --- | --- |
| `models/gemma-3-text-4b-it-4bit/` | Ten files from the pinned conversion; full hashes in [base provenance](evidence/gemma-model-provenance-20261106.json); weights SHA-256 `4992b5af…3f64ac6` |
| `data/processed/massive-nlu-v1/labels.json` | 60 intents / 55 slots; SHA-256 `fc60f308…2d57925`; restore or derive with the pinned preparer |
| `runs/massive-nlu-m13-20261117/training/checkpoints/step-01440/` | `adapters.safetensors` and `adapter_config.json`; adapter SHA-256 `dc585c7c…2853b90`; owner-held artifact, no public endpoint |
| Optional M12 variant | `runs/massive-nlu-pilot-20261111/pilot/checkpoints/step-00960/`; same two filenames |

The [release identity](evidence/m19-release-identity.json) records complete
hashes for the base, adapter, tokenizer/template, prompt, runtime, lockfile and
benchmark lineage. The [release/reproduction notes](docs/release.md) describe
asset placement, isolated installation and the publication checklist.

The frozen provenance verifies an original absolute model location. On this
Mac, an isolated source copy can link that existing model directory and copy the
small adapter files into its own `runs/` tree. Arbitrary-machine asset relocation
is not verified. Do not edit the frozen manifest to make a hash check pass.
Full training replay also requires ignored data/order/checkpoint/log artifacts;
M19 verifies installation and inference, not a clean-room training replay.

## CLI and HTTP

Use explicit adapter selection: **omitting `--adapter` runs the pretrained base**.

```bash
rtk proxy uv run --locked project01 predict \
  --text 'turn off the study lights' \
  --adapter runs/massive-nlu-m13-20261117/training/checkpoints/step-01440
```

For a resident adapter API, stop competing heavy model workloads first:

```bash
rtk proxy uv run --locked project01-serve --host 127.0.0.1 --port 8765
```

In another terminal:

```bash
rtk proxy curl --silent http://127.0.0.1:8765/health
rtk proxy curl --silent -H 'Content-Type: application/json' \
  --data '{"text":"turn off the bedroom lights"}' \
  http://127.0.0.1:8765/predict
```

Health exposes model identity and verifies 112 adapter tensors. `/predict`
returns structured JSON; malformed requests yield 400, invalid or overlong
predictions 422, inference failures 500. HTTP 200 means the output contract
passed, not that the interpretation is correct. Stop the resident API before
running a paired Lab comparison. The Lab also supports `/health` and `/predict`
using fresh-process M13 inference. All inference uses the original prompt
`massive-en-us-json-v1`, greedy decoding, seed 42, a 192-token completion cap,
no retries, and a 1,024-token guard that rejects rather than truncates.

## Reproduce and understand the limits

On native Apple Silicon macOS, install `uv` and the repository's `rtk` command
wrapper. Python >=3.11,<3.15 is declared; the verified environment is recorded in
M19 evidence. Locked versions include MLX/MLX-LM 0.32.2 and Transformers 5.22.1.
The `data` extra supplies PyArrow for preparation; ordinary inference does not
need the raw dataset. From an asset-complete source root:

```bash
rtk proxy uv sync --locked --extra dev
rtk proxy uv run --locked --extra dev python -m pytest -q tests/test_adaptation_lab.py tests/test_nlu_server.py
rtk proxy node tests/lab_rendering.cjs
```

Relevant tests use fixtures; real CLI/API/browser evidence is reported separately.
Historical source consistency tests require their external raw artifacts and
explicitly skip when unavailable. Do not rerun training or final evaluation as a
setup test. See [release notes](docs/release.md) for the actual isolated commands.

Recorded M13 generation median/p95 is 1.59/2.68 s on M14, peak MLX 3.33 GiB;
M13 training peak was about 4.20 GiB, median update 2.37 s. Fresh paired loading
adds overhead. These are observed workloads on a 24 GB Mac, not minimum hardware
or concurrent-service capacity guarantees. Long-running interruptions remain
part of the evidence. Same-disk M15 preservation is not an off-device backup.

Known failures include missing activity/entity slots, temporal label confusion,
boundary/count errors and read-versus-write intent confusion. The fixed MASSIVE
ontology has no dedicated timer intent or unsupported-input class. Real-world
reliability, autonomous action execution and smaller-model alternatives are
unverified. Model capability is established within the reported cohorts.

## Provenance, attribution and release boundary

Amazon MASSIVE 1.1 supplies human English annotations. Training/validation source
IDs, exclusions and deterministic orders are preserved; source labels were not
silently repaired. Dataset revision `ed58ac423a2f4121720918bf5301577edce4ffd3`;
source-card revision `ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740`.
MASSIVE is CC BY 4.0; credit Amazon Science, retain attribution and identify
format conversions. MASSIVE builds on SLURP; both papers are credited in the
release notes. [Official dataset](https://huggingface.co/datasets/AmazonScience/massive),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Gemma and derived model artifacts remain subject to its terms and prohibited-use
policy; a public conversion does not remove those conditions. The original
owner access gate is recorded. No model download is part of installation, and
no adapter redistribution is authorized here. [Gemma terms](https://gemma.ai/resources/terms/),
[use policy](https://gemma.ai/resources/prohibited-use/).

**M21 authorizes a public, privacy-reviewed source snapshot and MIT licensing
for original code.** The independent public history excludes canonical private
Git objects and model artifacts. Model/data conditions remain separate; see
[third-party notices](THIRD_PARTY_NOTICES.md). Publication verification is recorded
in M21 evidence. Deployment and trained-artifact distribution are not authorized.

M21's FunctionGemma investigation was followed by genuine BF16 LoRA reminder
specialization in M22 and M23. Their results above supersede its feasibility-only
status; the broader five-capability proposal remains unimplemented. See
[M21 publication](evidence/m21-a-publication.md) and the historical
[FunctionGemma investigation](evidence/m21-b-functiongemma.md). Reminder inference
is review-only and performs no external actions.

Earlier [Spider Text-to-SQL work](evidence/independent-engineering-review-20261110.md)
is preserved as an unsuccessful specialization: execution accuracy changed
from 80/210 to 79/210 despite large format gains. Its holdout stays frozen.
The historical proposal in `configs/experiment.toml` is not an NLU training
configuration. [Configuration lineage](configs/README.md),
[M15 preservation](evidence/m15-engineering-correction.md), and Git retain the
original instructions and evidence without making them the active workflow.
