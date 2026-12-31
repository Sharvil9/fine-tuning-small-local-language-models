# M19 — professional local portfolio release

**Verdict: PROCEED for local demonstration and independent owner review.**
The existing M13 model works through an isolated installation, CLI, resident
HTTP API and genuine browser comparison. No new model is promoted. Public
publication remains unapproved and has specific unresolved requirements.
Executed on 2026-12-30 UTC in the assigned Project 01 workspace.

## Release identity and scope

The project identity is **Fine-Tuning Small Local Language Models**, implemented
as Gemma 3 4B QLoRA specialization for English intent and verbatim slots.
The latest approved reference remains **M13 step 1,440**. M18 failed its
selection/promotion gates and did not replace it. Historical M14 official-test
results belong to this same M13 artifact; M17 is separate internal-development
prompting evidence, and M18 is an interrupted experiment with a fallback
identity comparison. None was rerun for M19.

Starting source commit: `836f865a2a6afd90002e253f2f593eed37d199c4` (clean).
The reviewed local completion commit is recorded after creation in
`runs/m19-portfolio-release/completion.json`. Proposed tag:
**`v0.1.0-local-nlu`**; no tag was created. No remote repository, push, public
release, deployment, model distribution, training or action integration occurred.

| Identity | Pinned value |
| --- | --- |
| Base | `mlx-community/gemma-3-text-4b-it-4bit` |
| Revision | `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e` |
| Base weights SHA-256 | `4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6` |
| M13 adapter SHA-256 | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| Adapter config SHA-256 | `18724cfd83c78554cae932cdfb09fb7f286c0ff2d1780bb61b3259c97989e133` |
| Tokenizer JSON SHA-256 | `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795` |
| Chat-template UTF-8 SHA-256 | `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4` |
| Prompt | `massive-en-us-json-v1`, original M14 task serializer |
| Inference/scorer module SHA-256 | `fde5a1ba8b93ada045e81d494b3aee8e9740c3e9f646a96bed21aac01a60e2f1` |
| Dependency lock SHA-256 | `1e3f3a592d2184a53fc89c5d594f32c1c3a3f974c9269eb57689f6ded458f39b` |
| M14 manifest SHA-256 | `7b11c19bbaf6a369f34740dd3a34243d25903db510bebfc38d2b59e8a0bae029` |

[Full identity and external inventory](m19-release-identity.json) includes all ten
base files, tokenizer config, labels, generation, inference, UI snapshots and
benchmark lineage. [Compact new execution evidence](m19-release.json) records
actual smokes, verification paths and hashes. The runtime, API, Lab, lock and
M14/M17/M18 snapshot bytes match both the starting source and isolated copy.
No product-code modification was needed after actual usability verification.

## Implemented documentation

The active README is rewritten around the demonstration, intended use, actual
architecture and results. It fixes misleading CLI usage by explicitly selecting
the adapter: omitting `--adapter` intentionally runs the base. Obsolete Spider
setup no longer dominates the active workflow; its source, reports, historical
configuration and unsuccessful 80/210 → 79/210 result remain preserved.

- [README](../README.md): one Lab launch path, explicit CLI/API commands,
  architecture, training, asset/setup boundaries, performance and limitations.
- [Two-minute demonstration](../docs/demonstration.md): live command and manually
  supplied expectation, measured differences, stronger prompted comparison,
  source-identified correction/regression, HTTP integration and recorded fallback.
- [Technical interview notes](../docs/technical-notes.md): QLoRA/parameter choices,
  masks, leakage controls, task selection versus loss, interpretation and failures.
- [Release/reproduction notes](../docs/release.md): asset placement, clean-copy
  boundary, official licensing/attribution sources and publication checklist.
- An actual M19 browser screenshot is included in README. It is a development
  demonstration against a developer expectation, not a benchmark case.

## Executed isolated setup

A reviewed staged-source tree **`914873944060fe5373a7525390a69f6f56961e68`** was
exported under `runs/m19-portfolio-release/source/`. A new `.venv` installed
56 packages, using cached locked dependencies with no model download:

```bash
rtk proxy uv sync --locked --extra dev --offline
```

Exit 0, 0.795 seconds. Python 3.14.7; MLX/MLX-LM 0.32.2; Transformers 5.22.1.
`isolated-environment.json` proves imports resolve inside the copied source
and its shared inference configuration equals the frozen M14 configuration.
This is a fresh editable source install, not an installed-wheel inference test.
Later changes to the candidate were documentation/evidence only; all tested
runtime and packaging-control bytes remain identical.

The ~2.60 GB decimal base asset inventory was rehashed and **not duplicated**.
Its isolated model directory links the existing verified original. Labels and
small M12/M13 adapter files were physically copied and checked byte for byte.
This is the permitted equivalent isolated source/environment check on the same
Mac. The absolute original-base-path binding is preserved: arbitrary-machine
model relocation and full clean-room historical training replay remain unverified.

The original idle Lab was deliberately paused before heavy checks. All model
work was serial: CLI → resident API → API cleanup → Lab base → Lab M13.
A pressure-aware supervisor capped the CLI/API sequence at 300 seconds and
16 GiB sampled RSS; it exited 0 with no stop reason. All sampled pressure was
normal. Peak sampled process-tree RSS was 3,238,428,672 bytes (3.02 GiB).
The Lab also used the existing supervisor and 90-second per-condition deadline.
No global-pressure or numerical failure was observed in these checks.

## Verified real inference

From the isolated source root, the actual CLI command included the raw record:

```bash
rtk proxy .venv/bin/project01 predict --text 'turn off the study lights' \
  --adapter runs/massive-nlu-m13-20261117/training/checkpoints/step-01440 \
  --raw-record ../cli-prediction.json
```

The launch environment set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and
`PYTHONDONTWRITEBYTECODE=1`. CLI exit 0, 112 tensor values verified, `stop`:

```json
{"intent":"iot_hue_lightoff","slots":[{"name":"house_place","value":"study"}]}
```

Whole process 10.833 seconds; generation including prefill/decoding 2.975
seconds; peak MLX 3,560,431,572 bytes (3.32 GiB). Raw output, tokens, full
configuration, artifact identities and finish reason are saved.

The resident API used `.venv/bin/project01-serve --host 127.0.0.1 --port 8765`.
Readiness took 5.893 seconds. Health verified 112 tensors, exact selected hash
and original decoder. An actual POST for `turn off the bedroom lights` returned
HTTP 200 in 2.021 seconds:

```json
{"intent":"iot_hue_lightoff","slots":[{"name":"house_place","value":"bedroom"}]}
```

The service was deliberately SIGTERM-cleaned after that request (exit −15),
and port8765 was verified closed before the Lab started. This is expected
cleanup, not an inference failure.

The isolated Lab used `.venv/bin/project01-lab --port 8766`. One real browser
pair entered `turn off the hallway lights` and an explicitly user-provided
`iot_hue_lightoff` / `house_place: hallway` expectation. It completed in **17.10
seconds**, with separate worker PIDs **53901 / 53930**, zero versus 112 adapter
tensors, identical settings and prompt-token digest:
`8a817b0ab711d8a82f373881f888bc0c118c0be1b61218a9cc2b38631d8f16f0`.

The base emitted one fenced JSON object with `device_type: lights` and
`place_name: hallway`. M13 emitted bare JSON with `house_place: hallway`.
Under the diagnostic view both pass the validator, but only M13 matches this
user reference. Strict mode rejects the base fence. Generation was **2.85 /
2.31 seconds**, whole conditions **8.80 / 8.30 seconds** (rounded visible UI
measurements). These are two development demonstrations, not quality/latency
estimates over a population. The app itself checks exact token-vector pairing;
M19 separately preserved the visible equal digests and identity panels.

Browser checks expanded unchanged raw outputs, identities/settings, strict
mode, recorded M17 primary/negative comparisons and reference annotations for
IDs `massive:en-US:12791` and `massive:en-US:7617`. Those examples are packaged
recorded outputs, not new generation. AX snapshots, screenshot and visible-text
pair record are in the M19 run. The isolated server was deliberately stopped
while idle; its supervisor-interrupted cleanup is not a failed model request.
The original app was restored, ready/idle, process group **54256**, on8766.
No resident model or isolated model worker remains active.

## Tested, packaged and reviewed

**26 targeted tests passed; one skipped** in the isolated source:

```bash
rtk proxy .venv/bin/python -m pytest -ra tests/test_adaptation_lab.py \
  tests/test_nlu_server.py --junitxml ../release-tests.xml
rtk proxy node tests/lab_rendering.cjs
rtk proxy node --check src/project01/lab/lab.js
rtk proxy uv lock --check --offline
rtk proxy uv build --wheel --offline --out-dir ../wheel
```

The skip is explicit: the historical M14 source-consistency check requires the
separately supplied large raw artifacts, intentionally absent from this copy.
Its existing verification evidence and unchanged compact snapshot are retained.
Rendering fixtures, JavaScript syntax, lock consistency and wheel build passed.
The wheel contains all six byte-identical Lab assets and four console entries;
SHA-256 `1276676dd816b8e146d18a05cc26e66ffa80ad5a2f35c9614c7d755e66a32bca`.
No full historical suite or historical benchmark was rerun. Fixture tests and
packaging are distinct from the four actual model predictions above.

The initial tracked-file review covered 184 files, with no file over10 MiB,
no unintended weight/environment file and zero high-specificity credential
pattern matches. Six historical scripts under `runs/` are intentionally tracked.
Twenty-seven files contain deliberate absolute user paths. There is no selected
project source-code license. This bounded scan is not proof that every possible
secret or private detail is absent. Raw assets and new run logs remain ignored;
the final explicit staged review checks additions separately.

Official Gemma terms/use policy, conversion card, MASSIVE card/CC BY4.0,
MASSIVE/SLURP citation guidance and MLX-LM MIT license were consulted on
2026-12-30. The [release notes](../docs/release.md#licenses-and-attribution-checked-for-m19)
link each primary source and distinguish source code, data and model conditions.
No blanket unrestricted redistribution claim or new source-license grant is made.

## Final readiness classification

| Dimension | Finding |
| --- | --- |
| Working local product | **Verified** CLI, resident API and genuine pretrained/M13 browser comparison |
| Model-quality evidence | **Established within preserved cohorts**, M14/M17; meaningful semantic gains and substantial remaining errors |
| Reproducibility | **Verified** isolated locked install and source-based inference on this Mac with shared verified assets |
| External inventory | **Recorded** ten base files, labels, M13 pair; optional M12 pair; raw experiment assets separate |
| Public publication | **Not approved / not ready** without owner licensing, privacy, artifact delivery/portability and distribution review |
| General semantic reliability | **Not established**; no unsupported-input class or action-level validation |

M14 M13 remains 47.98% joint, 61.31% slot F1 and 34.51% multi-slot joint;
M17 remains 49.25% versus 22.50% for the selected stronger base prompt, with
+26.75 pp [21.75,31.75]. These are historical results checked against their
reports/identities, not newly executed quality evaluations. M18 remains
incomplete and unpromoted; its same-model result proves no additional quality.

For the demonstration run `rtk proxy uv run --locked project01-lab` only if no
server already occupies8766, then follow [the timed script](../docs/demonstration.md).
The live app is currently available at http://127.0.0.1:8766/. The recorded M17
route works without model loading; committed reports are the fallback when
external labels are unavailable. Do not replace live inference with saved output.

**Exact next action:** independent owner/adviser review of the local candidate
and proposed tag/publication checklist. Stop here. No training, benchmark,
application integration, push, tag or distribution is pending automatically.
