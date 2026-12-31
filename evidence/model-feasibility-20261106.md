# Project 01: model feasibility evidence, 2026-11-06

This records a base-model diagnostic and **one training update**, not a full
training run or a public-dev result. The owner supplied the assumption that
Gemma terms had been accepted. Local `hf auth whoami` returned `user=Sharvil9`,
and an authenticated request to the pinned gated Google checkpoint returned
HTTP 200; these establish account access, not a separate observation of an
acceptance action.

## Checkpoint and tokenizer

The authorized conversion is `mlx-community/gemma-3-text-4b-it-4bit` at
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. The Hub verified all 10 remote
artifacts; `model.safetensors` SHA-256 is
`4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6`.
The Hub warned about local extra files under downloader `.cache`; these include
the retained partial download and do not belong to the model artifact list.
The original transfer stalled and was interrupted. The resumed transfer copied
its prefix and fetched individually range-checked remainder blocks; the final
full-file SHA and Hub verification passed. See the model provenance JSON and
range-resume log for exact files, hashes, and transfer evidence.

The real checkpoint tokenizer audited 5,695 training and 1,295 internal
validation examples with MLX-LM's prompt-mask semantics. There were zero
alignment mismatches, empty answer completions, or tokenization errors. At
1,024 tokens, 581 training and 100 validation examples overflow; the longest
training example is 2,899 tokens. IDs and length distributions are preserved
in `token-audit-20261106.json`. No records were filtered. On the smoke example,
the 139-token prompt is masked, and the six supervised tokens decode to
`SELECT Name FROM Products<end_of_turn>\n`.

## Base diagnostic

The frozen subset consisted of 21 of 1,293 registered eligible internal
validation cases, selected before prediction as one case per database by a
deterministic source-ID hash. It is not the full diagnostic cohort. The two
registered malformed references remain excluded; all 21 selected references
passed preflight. The public-dev final holdout was not used. Inference used
seed 42, greedy temperature 0, 256 maximum generated tokens, no retries,
the checkpoint chat template, and untruncated prompts. Reference values were
not substituted into predictions.

All 21 generations finished normally, but all 21 outputs had `sqlite` Markdown
fences and the registered raw-output validator rejected them. The resulting
single-database execution score is **0/21**, validator pass **0/21**; this is
neither a full-cohort result nor Spider official test-suite accuracy. No
post-processing or model-specific scoring change was introduced. The database
hashes were unchanged. Generation plus scoring took 34.31 seconds; peak MLX
allocation was 3,431,073,962 bytes. `runs/base-pilot-20261106/` preserves the
configuration, inputs, 21 predictions, preflight, tokenizer template and summary.

## Quantized LoRA feasibility

With MLX and MLX-LM 0.32.2, the exact local checkpoint was loaded, and LoRA was
injected into 56 4-bit `QuantizedLinear` modules in the last 8 layers. Rank 8,
scale 16, zero dropout, batch 1, seed 42, and Adam learning rate 0.0001 were
used for a single update on the shortest intact training record
`train_spider.json:5323` (145 total tokens). Forward loss was 5.7295151,
gradient L2 norm 239.9573; all checked gradients were finite. The optimizer
changed 56 of 112 trainable tensors, with maximum absolute change 0.00031623;
all 925 frozen tensors retained the same hashes. The adapter contained
3,506,176 trainable parameters. The post-update loss on this same six-token
target was 0.00003117; this sharp change is a numerical observation on one
example, not evidence of stable multi-step training or improved generalization.

The adapter was saved and loaded in a fresh process. Its reloaded logits were
identical to the saved trained logits (maximum absolute difference 0), while
the maximum absolute difference from the base logits was 14.0. Adapter
SHA-256: `7e57fb2c5ca31eb3f3cbaad5ff5286ae19ca8f6e43c8dcb66da4e6b0208874e2`.
The update section took 3.88 seconds and the complete smoke took 13.74 seconds.
Peak MLX allocation was 3,182,102,894 bytes; separately sampled process-tree RSS
peaked at 3,820,732,416 bytes. The MLX memory limit is a soft guideline and RSS
is not a measurement of all GPU/system allocation. The run, logs, saved adapter,
probe logits and reload evidence are in `runs/qlora-smoke-20261106/`.

## Readiness and commands

Actual MLX-LM model loading, quantized backward/update, adapter serialization
and fresh-process reload are verified. Full training at the proposed 1,024
tokens is **not ready**: it would truncate 681 examples across train and
internal validation. A sequence policy covering the actual lengths, and its
worst-case memory feasibility, need to be resolved before approving a full run.
The 0/21 fenced-output behavior and sharp one-example update also deserve
review before fixing the next comparison protocol and optimizer settings. Any
scoring or output normalization decision must be declared before a new paired
comparison and applied equally to both models.

Commands (all run from this checkout; the two model runs were wrapped by
`scripts/supervise_model_run.py` with memory and elapsed-time monitoring):

```sh
rtk proxy .venv/bin/python scripts/record_checkpoint.py
rtk proxy .venv/bin/python scripts/audit_local_tokenizer.py --model-dir models/gemma-3-text-4b-it-4bit --model-manifest evidence/gemma-model-provenance-20261106.json --prepared-dir data/processed/spider-v1 --output evidence/token-audit-20261106.json --max-seq-length 1024
rtk proxy .venv/bin/python scripts/supervise_model_run.py --log evidence/base-pilot-watchdog-20261106.jsonl --seconds 900 --rss-gib 16 rtk proxy .venv/bin/python scripts/run_base_pilot.py --model-dir models/gemma-3-text-4b-it-4bit --model-manifest evidence/gemma-model-provenance-20261106.json --run-dir runs/base-pilot-20261106
rtk proxy .venv/bin/python scripts/supervise_model_run.py --log evidence/qlora-smoke-watchdog-20261106.jsonl --seconds 600 --rss-gib 16 rtk proxy .venv/bin/python scripts/run_qlora_smoke.py --model-dir models/gemma-3-text-4b-it-4bit --model-manifest evidence/gemma-model-provenance-20261106.json --prepared-dir data/processed/spider-v1 --token-audit evidence/token-audit-20261106.json --run-dir runs/qlora-smoke-20261106
rtk proxy .venv/bin/pytest -q tests/test_qlora_smoke.py
```

The eight smoke-runner fixture tests and Ruff checks passed. These tests are
supplementary; the model execution above is evidenced by the run artifacts.
