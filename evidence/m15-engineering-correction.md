# M15 — Repository preservation and engineering correction

Verdict: **PROCEED to M16 direction/planning**, with the recovery and model-quality
limits below. M15 is complete, including the separate local correction commit.
Executed on 2026-12-29 UTC in `${PROJECT_ROOT}`.
This report makes no claim of improved model accuracy or new benchmark results.

## Source-control and preservation

The repository had an unborn `master`, no commits, no remotes and no nested
repositories found during the scoped inspection. Existing work was preserved
before implementation edits. The honest initial commit is
`a6dd74b5c16c76ebcee2fd615923389987350379` (`chore: preserve existing Project 01 implementation through M14`).
It contains 138 explicitly reviewed files, 4,874,458 staged bytes, including
six launch/recovery scripts that otherwise fell under `runs/`. Every staged
blob matched its preserved source hash. No staged file exceeded 10 MiB.
High-specificity credential-pattern checks found zero matches; this is a
bounded scan, not a guarantee that all possible private information is absent.
No historical dates, remotes or history were rewritten. Nothing was pushed.
Separate correction commit: `641c4267c958a0753c9744be442ab21744701f2a`
(`fix: align package and development configuration with MASSIVE NLU release`).
A final documentation-only commit records the two source snapshot identities
in this report, PLAN and HANDOFF. Final Git state and hashes are also recorded
in `runs/m15-engineering-correction/completion.json`.

Preservation directory: `.preservation/m15-20261229T100530Z/` (ignored).

- `source-through-m14.tar.gz`: 651,862 bytes; all 138 archived source members
  independently checked. SHA-256 `285a9b4c8540861e3e6d376c15fe67a4213bb23e352d34e6ac2c742e43474fcf`.
- Second copies of all regular pre-M15 `runs/` and `artifacts/` files,
  excluding bytecode caches: **12,333 files / 2,551,175,265 bytes**. Original
  and copy hashes were checked during preservation. This includes Spider,
  M12, M13 and M14 adapters, optimizer states, predictions, manifests and logs.
- Detailed local `inventory.json` records paths, sizes and hashes; SHA-256
  `baf6ffb774573a6cf0ac6bc3def81085e04f1551741ebce476eaf7a1d68257b1`.
  The tracked [compact inventory](m15-preservation.json) groups the files and
  records selected identities. Approximately 303 GiB was free before copying;
  322,935,984,128 bytes remained immediately after preservation.
- Base model and raw/prepared data were inventoried and retained in place,
  with no second copy. The working environment was retained. These copies
  are on the same disk and do not establish hardware-loss recovery.

## Implemented

- `pyproject.toml`: package `project01-local-nlu`, current NLU description;
  import namespace `project01` retained. `project01` routes to NLU,
  `project01-serve` to localhost serving, and `project01-sql` to historical SQL.
- Direct optional `data` dependency `pyarrow==26.0.1`; matching lock metadata.
  All **56 third-party locked package versions and existing artifact hashes**
  stayed unchanged. Resolution added PyArrow platform-wheel metadata and
  removed impossible `python_version < '0'` edges from pandas/tqdm/typer.
- `AGENTS.md` describes current NLU boundaries, freezes and local operating
  rules. Spider remains preserved historical work. `.gitignore` excludes
  local preservation, isolated validation and private environment files.
- README documents current console/setup commands, required external assets,
  semantic-validation limits and path portability constraints.
  `configs/README.md` identifies the historical TOML and realized NLU records.
  `configs/experiment.toml` retains its original bytes and historical settings.
- PLAN and HANDOFF identify M15, completed evidence and the M16 stop boundary.

## Executed and tested

An isolated environment was created at `.m15-validation/venv`; working `.venv`
Python/version and installed-package inventories matched before and after.
The isolated setup used the updated lock and completed with exit zero:

```bash
rtk proxy env UV_PROJECT_ENVIRONMENT=.m15-validation/venv uv sync --locked --extra dev --extra data
```

Initial offline lock resolution lacked cross-platform cache metadata; online
resolution succeeded. An offline isolated build then lacked cached `editables`.
Its failure logs were retained before the successful locked online setup.
No project dependency versions were upgraded. Build-system requirements keep
their existing ranges; the lock does not pin every isolated build dependency.

Imports and installed-entry-point assertions passed on Python 3.14.7:
MLX/MLX-LM 0.32.2, Transformers 5.22.1, PyArrow 26.0.1. NLU help, predict help,
server help and legacy SQL help exited zero. The legacy SQL command accepted
`SELECT 1` with `{"valid": true, "sql": "SELECT 1"}`.

Focused tests:

```bash
rtk proxy .m15-validation/venv/bin/python -m pytest -q tests/test_intent_slots.py tests/test_nlu_server.py tests/test_massive_nlu_prep.py
```

**33 passed**. Active-source Ruff checks passed for `intent_slots.py`,
`nlu_server.py`, and `prepare_massive_nlu.py`. A broader check also including
those tests found one pre-existing E501 at `tests/test_intent_slots.py:116`
(105 characters). It was retained unchanged and reported; full-repository
lint success is not claimed. No full test suite was rerun.

One genuine CLI prediction used an ordinary development command:

```bash
rtk proxy env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .m15-validation/venv/bin/project01 predict --text 'turn off the kitchen lights' --adapter runs/massive-nlu-m13-20261117/training/checkpoints/step-01440 --raw-record runs/m15-engineering-correction/cli-prediction.json
```

Exit zero; **112 loaded tensors verified**, valid raw JSON, `stop`,
24 generation tokens; 15.386 seconds process elapsed,
6.782 seconds recorded generation,
3,535,173,048 bytes peak MLX allocation. Output:

```json
{"intent":"iot_hue_lightoff","slots":[{"name":"house_place","value":"kitchen"}]}
```

A separate fresh process exercised the actual HTTP entry point:

```bash
rtk proxy env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .m15-validation/venv/bin/project01-serve --host 127.0.0.1 --port 8765
```

The smoke driver made actual urllib GET `/health` and POST `/predict` requests
on `127.0.0.1:8765` with the same development input. Health HTTP200 verified
112 tensors and the selected revision/hash. Readiness: 5.989 seconds;
prediction HTTP200: 2.445 seconds, same JSON as CLI.
The smoke server was deliberately terminated after the request (SIGTERM,
recorded exit -15); port 8765 was verified closed. This is planned cleanup,
not a failed model load. No model process remains from these checks.

## Verified preservation

All **131 original source files outside the seven intentional packaging/docs
edits** matched the pre-edit snapshot. This includes model code, prompt/scorer,
training scripts, tests, historical TOML and historical evidence. The CLI's
entire shared configuration and adapter identity equal the frozen M14 manifest;
HTTP generation and revision identities match too. Both independent fresh
loaders verified the selected 112 tensor values. Selected historical artifacts
were checked again against both original and second-copy hashes:

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `runs/massive-nlu-m13-20261117/training/checkpoints/step-01440/adapters.safetensors` | 14,038,406 | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| `runs/massive-nlu-m13-20261117/training/checkpoints/step-01440/adapter_config.json` | 321 | `18724cfd83c78554cae932cdfb09fb7f286c0ff2d1780bb61b3259c97989e133` |
| `runs/massive-nlu-final-20261119/manifest.json` | 6,024 | `7b11c19bbaf6a369f34740dd3a34243d25903db510bebfc38d2b59e8a0bae029` |
| `runs/massive-nlu-final-20261119/result.json` | 8,994,251 | `88e0b4ef161cfe28acef734e600f48ae97687ea89113eb3af6bec9de5162b96a` |
| `runs/massive-nlu-final-20261119/adapted/predictions.jsonl` | 13,693,562 | `b13c0a1ccb3929205c8b7fd2cc1037d27132f67db21ce3d2b6d08713ce0056fc` |
| `runs/massive-nlu-final-20261119/base/predictions.jsonl` | 13,816,849 | `20bf229c46566913018750990b6c46f093f390162b2ebac743ab51526b819cab` |

No training, optimizer continuation, new official-test prediction, public-dev
inspection or benchmark evaluation occurred. Historical metrics were retained.

## Evidence and limitations

Raw new execution evidence is under `runs/m15-engineering-correction/`, ignored
as run output. Commands, exit status, configuration, hashes and validation
assertions are retained there. Important records:

| Record | SHA-256 |
| --- | --- |
| `plan.json` | `cd1a084aa210d93e6a267139ee6fa111ef3c1c4d003a92ffb8fe396bb1cc1a08` |
| `setup.log` | `df4289737a8cb30edab4979c055bec54d16e0c72fef08793619b74f8a678659f` |
| `setup-result.json` | `1226b1fa6b22d15dd66554d9ac4b2bfc05c446330c59f234b39675cfb09a56e7` |
| `validation.json` | `34759206a341d4a86897a2c774c9616689d838ed557417206b620de9d627d350` |
| `cli-prediction.json` | `4de95246dffab5c0a0945f7e045e88db5d25fcdbbe1787b776c7c914268fd280` |
| `cli-result.json` | `2131523567a69d927f196b5e356e636868cd1aff9897001741d3970d6b74c485` |
| `http-smoke.json` | `68c02c5ecd24546abe56913270c1d2dca67d75f39e702edecfe8f57acb3fff65` |
| `preservation-verification.json` | `b21c948c6bd9cbf0c3db059d71adb62d5c90846414d2e6832e0c00e7c88a9597` |

**Verified:** local source preservation, honest Git snapshot, declared dependency
setup in a fresh environment, installed console routing, 33 targeted tests,
active-source lint, real CLI/HTTP adapter loading and prediction, and retained
selected historical identities.

**Not verified:** off-device backup, hardware-loss recovery, arbitrary-path
inference installation, clean-room replay of historical training, complete
repository lint, remote publication or application-level semantic reliability.
Frozen runtime provenance binds the model to the original absolute checkout
path; portable distribution requires a separately authorized provenance change.
Git alone cannot restore ignored models, labels, adapters, datasets or run
artifacts. The original `.venv` console metadata remains its old installation
until an intentional sync; the corrected installation was verified in isolation.
The known model extraction errors and interrupted M13 training remain unchanged.

**Exact next action:** review this M15 result and provide/confirm M16's development
direction. Stop here; no interface, new experiment, training, publication or
application integration is pending or started. Do not repeat preservation,
closed benchmarks, completed smoke predictions or consumed training updates.
