# Local portfolio release and reproduction

Candidate identity: **Fine-Tuning Small Local Language Models / Gemma NLU**.
Proposed tag: **`v0.1.0-local-nlu`**, subject to owner review. M19 does not create
the tag or publish anything. The package version remains 0.1.0.
The exact source commit is recorded after creation in
`runs/m19-portfolio-release/completion.json`; the tracked release report records
the source-tree identity used for verification.

## What source control can reproduce

The source includes CLI/API/Lab implementations, tests, lockfile, compact
recorded benchmarks and experiment reports. M15's first commit is an honest
snapshot, not reconstructed historical development. Source through M14 has a
same-disk preservation archive; this does not establish off-device recovery.

The release model is M13 step 1,440, adapter SHA-256
`dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90`.
[Complete release identity](../evidence/m19-release-identity.json) records all
base/tokenizer/prompt/adapter/runtime/lock and benchmark hashes. The runtime,
M14 prompt, decoder, evaluator and historical evidence remain frozen.

## Asset placement and recovery

Use the source-root-relative paths in README. Inference needs only ten pinned
base files (~2.60 GB decimal), the labels vocabulary and the two selected M13
adapter files (~14 MB). M12's two files are optional for that live variant.
No raw official-test data is required for inference or the recorded view.
Full experiment replays need the separately retained raw runs, order manifests,
prepared data and checkpoints; none is supplied by dependency installation.

The base source is [the MLX conversion](https://huggingface.co/mlx-community/gemma-3-text-4b-it-4bit),
revision `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. Its
[original Gemma model](https://huggingface.co/google/gemma-3-4b-it) is governed by
Gemma terms. Owner license acceptance and local authentication were recorded
before original acquisition. Do not redownload existing verified weights.
There is no published trained-adapter endpoint: restore the owner's exact
artifact, verify both file hashes, and retain its matching base identity.

The labels are SHA-256
`fc60f3087c8d386180d31771767c79bc8b59cabe32fe407beef6b71fb2d57925`.
To derive them, install `uv sync --locked --extra data` through `rtk proxy` and
run `rtk proxy uv run --locked --extra data python scripts/prepare_massive_nlu.py`
only when its output directory does not exist. The preparer verifies its six
allowlisted train/validation/metadata inputs using `PARQUET_REVISION`,
`SOURCE_REVISION` and `INPUT_HASHES` in source. Restore those exact files under
`data/raw/massive-1.1-en-us/`; no test shard is needed. Preparation is not
permission to regenerate a closed benchmark. Do not overwrite existing data.

## Isolated installation and inference verification

M19 uses a tracked-source snapshot under
`runs/m19-portfolio-release/source/` and a newly created `.venv` there. It has
no editable import link back to the original source. The base model directory
is a symlink to the verified original files; small M12/M13 adapter files and
labels are copied. The frozen manifest's absolute base-path check then remains
valid. Adapter files must be physically inside the copied source's `runs/`
tree because the loader checks resolved paths. Symlinking the entire original
`runs/` directory would violate that boundary.

This is a clean source/environment check with shared immutable model assets on
one Mac. It does not prove arbitrary-machine relocation. A future portable
release needs an explicit, reviewed provenance design; never silently replace
or bypass the historical manifest. Build-system requirements retain ranges,
so the dependency lock does not pin every isolated build dependency.

From the isolated source root, M19 uses:

```bash
rtk proxy uv sync --locked --extra dev --offline
rtk proxy env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/project01 predict \
  --text 'turn off the study lights' \
  --adapter runs/massive-nlu-m13-20261117/training/checkpoints/step-01440
rtk proxy env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/project01-serve --port 8765
```

The API check saves health and one real `turn off the bedroom lights` response,
then terminates the resident service and verifies its port is closed before
starting the isolated Lab on 8766:

```bash
rtk proxy env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/project01-lab --port 8766
```

One browser comparison uses `turn off the hallway lights`, base then M13, with
an explicit manually supplied expectation. It is a development demonstration,
not a new benchmark. Each condition verifies its artifact and the pair's exact
prompt-token equality. All new commands, stdout/stderr, exit codes, worker
identities, timers and outputs are saved under the M19 run root. The release
report distinguishes completed checks from any failed attempts.

Run only one heavy model workload at a time. The Lab's condition deadline is
90 seconds. Use Ctrl-C for foreground servers. Before stopping a detached
server, inspect its recorded PID/group and actual command; stop only that group.
No model remains loaded by an idle Lab server. Normal application requests do
not persist history; the explicitly invoked M19 verification does save records.

## Licenses and attribution checked for M19

Official sources were consulted on 2026-12-30 UTC. The converted checkpoint
identifies its license as Gemma. Google's terms cover derivatives and impose
redistribution conditions including providing terms, passing on use restrictions,
marking modified files and a notice for applicable distributions. This release
preparation does not authorize distributing adapters or weights.
[Gemma terms](https://gemma.ai/resources/terms/),
[prohibited-use policy](https://gemma.ai/resources/prohibited-use/).

MASSIVE is **CC BY 4.0**. Dataset-derived examples and format conversions should
credit Amazon Science, link the license and describe changes. Source labels
are preserved; conversion is to verbatim JSON intent/slot occurrences.
[Official MASSIVE card](https://huggingface.co/datasets/AmazonScience/massive),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Amazon's repository also requests citations to FitzGerald et al., *MASSIVE:
A 1M-Example Multilingual Natural Language Understanding Dataset with 51
Typologically-Diverse Languages* (2022), and Bastianelli et al., *SLURP:
A Spoken Language Understanding Resource Package* (2020).
[Official attribution guidance](https://github.com/alexa/massive#citation).

MLX-LM is MIT-licensed; distributing copies requires retaining its applicable
copyright and permission notices. That does not license Gemma weights or this
project's original source. [MLX-LM license](https://github.com/ml-explore/mlx-lm/blob/main/LICENSE).
The project has not selected/granted a source-code license. Public distribution
needs an owner decision and third-party review. No blanket “open source model”
or unrestricted redistribution claim is made.

## Publication checklist

- [ ] Owner approves the local candidate and its exact commit/tag proposal.
- [ ] Owner chooses a source-code license; review contributions and third-party
  source/notice obligations. No automatic license grant is added by M19.
- [ ] Decide source-only versus any separately distributed adapter bundle;
  satisfy current Gemma conditions and obtain explicit distribution approval.
- [ ] Review tracked compact examples for attribution and minimize local path,
  author/contact and machine metadata exposure. Historical evidence currently
  contains deliberate absolute owner-machine paths; do not silently rewrite it.
- [ ] Review all tracked files and history for private data and credentials.
  A bounded pattern scan is evidence, not proof of absence of every secret.
- [ ] Decide how an external user obtains verified labels/adapters and handles
  the current absolute-path provenance restriction; arbitrary-machine recovery
  and public self-service installation remain unverified.
- [ ] Establish an off-device backup for owner-held model/data/run artifacts.
- [ ] Review final docs, screenshot/example provenance and limitation statements.
- [ ] Separately authorize any tag creation, repository creation, push, release
  asset upload, hosted demo or deployment. None is authorized or performed here.

Local demonstration readiness is separate from public publication readiness.
No new experiment, application action integration or official-test evaluation
is required to show the existing result honestly.
