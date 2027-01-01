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

M21 is complete: independent public snapshot plus FunctionGemma270M-first
feasibility investigation. Preserve canonical Git and historical MASSIVE runtime;
public updates use the isolated exporter/repository, never canonical private refs.
M22 is COMPLETE: corrected recovery, one fresh-base FunctionGemma BF16 LoRA
pilot 1,500, frozen paired 300, independent offline reproduction and live CLI.
Stop for independent review; no second pilot, continued training or historical
holdout access. Keep raw/converted TOPv2 data and all experimental adapters/
optimizer states private. Canonical MASSIVE M13 release remains unchanged.
Use scripts/compare_functiongemma_m22.py for live native comparison and
scripts/score_functiongemma_m22.py for corrected offline aggregation; original
frozen helper remains as-executed evidence. Read HANDOFF and m22-results.
Never repeat prior smoke, extra recovery update, completed training or saved
comparison predictions. Real-world reminder actions remain unauthorized.

The active task is English MASSIVE 1.1 intent classification and verbatim slot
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
  No training, new official-test evaluation, public distribution, remote push,
  tag creation or downstream action is authorized. The release tag is proposed
  only; see `docs/release.md` and the current handoff.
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
