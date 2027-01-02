# Project 01 — operating rules

## Scope

This repository is **Project 01 only**: one small local language model adapted
to one narrowly bounded task. It is not a RAG system, a generic chatbot, or a
reusable MLOps platform.

## Working conventions

- Read and follow `${HOME}/.codex/RTK.md`. Prefix every shell command
  with `rtk`.
- Inspect before changing files; preserve experiments, manifests, logs, and
  source provenance. Do not rewrite evidence to make a run appear cleaner.
- Keep raw source data, model weights, adapters, and large run outputs out of
  Git. Record hashes, revisions, commands, seeds, and environment versions in
  the project evidence instead.
- Do not access, alter, merge, or depend on any other portfolio project.

## Current technical boundary

M25 is authorized for a local FunctionGemma comparison/preview/human-review app.
Preserve the historical MASSIVE Lab and all model/prompt/decoding/benchmark artifacts.
NO training, migration, historical holdout regeneration, M26 or reminder actions.
Keep blind pre-prediction references separate from exploratory corrections; preserve
reference revisions, alternatives, ambiguity, raw predictions and provenance privately.
Agent verification is explicitly labeled and excluded from owner human metrics.
Run inference sequentially with pinned identities and reuse existing Python/MLX paths.
Use the established separately reviewed public source publication workflow; no
private commands, feedback, datasets, weights or raw benchmark predictions in Git.

M24 is COMPLETE. Exactly 2,200 unique continued LoRA updates from M23step03000
with fresh Adam; no eligible checkpoint. Finalstep02200 is a diagnostic fallback,
SHA0d1a3631ce88db7465991061a304beed0139060ea4ce3c2c70c6d647937667a9.
Fresh supported exact54.00%→51.67%, paired[-7.67,+3.00]pp; constructed clarification
1%→98%, over-rejection14.33%→23%. No promotion. Read evidence/m24-results.md/json
and HANDOFF. Original zero-update initialization failure/corrections and all
M22/M23 histories are preserved. Calendar deadline was retained; real pass,
paired/independent scoring and7live triples completed. No model process remains.
Do not relaunch drivers, regenerate completed cases, use remaining cap headroom,
run a second pass/smoke, start another experiment or execute real actions. Exact next is owner/
independent review. Use established separate reviewed source publication only.

M21 is complete: independent public snapshot plus FunctionGemma270M-first
feasibility investigation. Preserve canonical Git and historical MASSIVE runtime;
public updates use the isolated exporter/repository, never canonical private refs.
M23 is COMPLETE: one fresh-base FunctionGemma BF16 LoRA pass,3574unique updates,
selectedstep03000, fresh family-separated A/B/S/O/C evaluation and liveCLI.
Primary supported improvement passed:56.50%→67.25%,+10.75pp[6.01,15.49]. Practical
targets failed: supported below80%, clarification0/100. Unsupported rawactivation
0/100 does not establish ambiguity reliability. Read evidence/m23-results.md/json.
M22 remains frozen historical reference. Never repeat M22 training/evaluation,
use its comparison/selection families for training or initialize M23 from its
adapter. No secondM23run/extraepoch, model migration or actual actions.
Read HANDOFF and actual processes before continuation. Completed persistent
sequence/finish drivers, training, saved predictions and live demos must not be
repeated on generic continue. Stop for independent review before new model work.
Use existing84LoRA/632832params frozen-base guards and memory supervisor. Keep
all datasets, synthetic records, trained weights, optimizer states and logs
private; only reviewed source/aggregate reports use the separate public exporter.

The historical released Lab task is English MASSIVE 1.1 intent classification and verbatim slot
extraction using Gemma 3 4B IT and its pinned 4-bit MLX text conversion,
`mlx-community/gemma-3-text-4b-it-4bit`, revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. The selected adapter is M13
`runs/massive-nlu-m13-20261117/training/checkpoints/step-01440`.
The `project01` command serves the NLU CLI; `project01-serve` serves localhost.
The `project01` Python import namespace is retained.

- Work locally on the 24 GB Apple Silicon Mac. Run heavy model workloads
  sequentially. Prefer Gemma, then DeepSeek, then Llama; do not use Qwen or
  migrate frameworks without an authorized requirement.
- Read HANDOFF.md first when continuing; inspect live processes and files.
  Keep recovery instructions and execution evidence durable before costly work.
- M19 is complete: professional documentation and isolated-source CLI/API/browser
  checks of M13 are recorded. Preserve frozen inference/scoring, identities and
  saved smokes; do not repeat them on a generic continue. Stop for owner review.
  Its original publication restriction was superseded by the M21 separate-source
  publication authorization. No new official-test evaluation, model-artifact
  distribution, tag change or downstream action is authorized. Preserve the
  published historical tag; see `docs/release.md` and the current handoff.
- M18 is closed after a resource stop at 600 consumed updates, with only step
  400 durable. Never resume/replay the 200 spent updates after that checkpoint
  or start a replacement run. No newly trained checkpoint passed selection
  guards; the sealed fallback remains M13. Its 478-case identity comparison is
  complete, with no new trained-model quality claim or automatic promotion.
  Keep original prompts/decoding/scoring, all artifacts and the M13 live default.
  The rejected step-400 artifact has load-only verification and recorded status;
  it is not activated for new evaluation. Stop after the M18 report/review.
  Further model work requires a separate explicit brief; no official-test or
  downstream action work is authorized.
- Preserve Spider, M12, M13 and M14 artifacts. The official MASSIVE test is
  exposed and final evaluation is closed. Keep the historical Spider holdout
  frozen. Never tune prompts, models or scoring using either holdout.
- Preserve the M14 prompt, decoding, scorer and implementation hashes. The
  service's structural/vocabulary/grounding validation does not establish
  semantic correctness or authorize application actions.

- The Gemma model is gated. Do **not** download it, its conversion, or start a
  training job until the owner has accepted the Gemma terms on Hugging Face and
  authenticated locally. Existing local acquisition and execution evidence
  records this project's completed access gate; do not repeat it without need.
  A public conversion does not remove those obligations.
- Never claim model inference, adapter training, metrics, memory use, or model
  loading without an artifact and execution record from this checkout.
- Base and adapted evaluation must use the same pinned base revision, task
  representation, prompt/chat template, decoding settings, validator, and
  frozen held-out cases.

## Historical Spider boundary

Spider Text-to-SQL is historical work, available via `project01-sql`.
`configs/experiment.toml` is its original proposal, not an active NLU or
MLX-LM configuration. Keep its settings and recorded failures intact.

- Its inference boundary is one read-only SQLite query. Reject multiple
  statements, DDL, DML, `PRAGMA`, `ATTACH`, and unsafe SQL; execute only through
  a read-only, resource-capped SQLite connection.

## Evidence bar

Code and unit tests establish implementation behavior only. Mark a milestone
verified only when its requested real-world operation has actually run. State
any missing license acceptance, download, hardware, or benchmark evidence
explicitly.
