# Project 01 main experiment review — 2026-11-10 IST

**The adapter changed model behavior and improved output format. The paired
internal evaluation found no execution-accuracy gain.** Training was
interrupted before a complete pass or registered early stop. This report
evaluates the best durable checkpoint, selected by validation loss alone.

| Status | Evidence |
|---|---|
| Implemented | Locked training and paired inference runners, exact checkpoint-boundary restoration, and an explicit interrupted-training evaluation gate. |
| Executed | 210 fresh base predictions, 2,283 logged optimizer updates across two training processes, fresh-process adapter reload, and 210 adapted predictions. |
| Tested | `rtk proxy .venv/bin/python -m pytest -q` passed all 160 tests. The recovery test compares the next Adam update after exact state reload with uninterrupted execution. |
| Verified | Unique frozen training prefix, intact tokens and supervised SQL masks, 22 saved checkpoints, exact resume state and validation loss, matching paired prompts and configuration, changed logits, and persisted paired scores. |
| Unverified | A completed one-pass experiment, a registered early stop, the source of signal 9, and final-holdout performance. |

## Locked experiment

The base is `mlx-community/gemma-3-text-4b-it-4bit` at revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. The installed MLX and MLX-LM
versions were both 0.32.2, with Transformers 5.22.1. The runner used explicit
MLX-LM calls rather than reading the historical experiment TOML.

- QLoRA on the last eight decoder layers, with q/k/v/o and up/down/gate
  projections targeted, rank 8, scale 8, dropout 0, and activation
  checkpointing. There are 56 adapted quantized modules, 112 trainable
  tensors, and 3,506,176 trainable parameters.
- Adam at 1e-5, betas 0.9/0.999, epsilon 1e-8, bias correction disabled,
  global gradient clipping at 1.0, batch and accumulation both 1.
- Seed 42. Lexically sorted source IDs shuffled once with Python
  `Random(42)`. Maximum one pass over 5,695 records. Full chats capped at
  3,072 tokens, with no truncation or padding. Mask the prompt while training
  on the SQL answer and turn ending. The audited train and internal
  validation maxima are 2,899 and 1,226 tokens.
- Save adapter and optimizer state every 100 updates. Evaluate the same
  21 validation-loss probes at those boundaries. These probes are outside
  the 210-case paired cohort. Stop after three consecutive checkpoints more
  than 5% above the best observed validation loss. MLX allocation and
  process-tree RSS limits are each 16 GiB. The watchdog also guards system
  memory pressure and monotonic elapsed time.
- Both evaluations use the same 210 cases across 21 databases, full schema
  prompts, exact prompt token IDs, base revision, tokenizer, greedy decoding
  (temperature 0, seed 42, 256 new tokens, no retries), SQLite safety limits,
  and registered `single-fence-v1` policy. Gold SQL values were used only to
  obtain reference results. Public dev remains frozen.

## Training outcome

The original run saved checkpoint 1,800 before a progress print failed with
`BrokenPipeError`. Its failed result and source snapshot are preserved.
The continuation used independent supervision and file-backed console output.
It restored all 112 adapter and 226 Adam tensors exactly, including step
1,800, and reproduced the saved validation loss of 0.33696401323112535
exactly. The next optimizer update consumed source `train_spider.json:1698`
at step 1,801. The continuation ended on signal 9, exit 137, after update
2,283 was logged. The watchdog recorded no configured stop trigger.

| Measurement | Value |
|---|---:|
| Logged unique records in exact frozen order | 2,283 / 5,695 |
| Supervised tokens | 81,769 |
| Token-weighted training loss | 0.247965 |
| Initial validation loss | 1.968421 |
| Best checkpoint / validation loss | 1,100 / 0.316556 |
| Last durable checkpoint / validation loss | 2,200 / 0.344375 |
| Deterioration count at last checkpoint | 2 / 3 |
| Checkpoints saved | 22 |
| Peak logged MLX allocation | 10,127,788,564 bytes |
| Peak sampled process-tree RSS, original / continuation | 1,859,600,384 / 2,553,577,472 bytes |
| Minimum sampled system-free percentage, original / continuation | 18% / 24% |

Losses and pre-clipping gradient norms were finite at every logged update.
The longest consumed input was 2,899 tokens. Between checkpoints 100 and
1,100, all 112 adapter tensors changed, with maximum absolute difference
0.00446617. In a fresh process all 112 loaded tensors exactly matched the
selected adapter. On the frozen probe, top token ID changed from 2717 to
12874, and max/mean absolute logit shifts were 47.8125/6.61004.

The original runner recorded 4,748.435 monotonic seconds. The continuation
watchdog recorded 993.472 seconds. Their sum is about 95.70 minutes of
recorded segment time using the two measurement scopes. The sum of per-update
timers was 5,300.759 seconds. The wall timestamps span about 18 hours from
original start to the last logged update, including gaps and downtime. The
original watchdog lost its final 293 seconds of coverage. The signal-9 source
is unverified. The 83 logged updates after checkpoint 2,200 have no saved
optimizer state, so recovery from that checkpoint would violate exactly-once
consumption.

## Frozen internal comparison

| Metric | Base | Checkpoint 1,100 |
|---|---:|---:|
| Normalized parse and validator pass | 209 / 210 | 209 / 210 |
| Completed SQL execution | 185 / 210 | 180 / 210 |
| Execution accuracy | 120 / 210 (57.14%) | 119 / 210 (56.67%) |
| Empty-result matches | 12 | 12 |
| Nonempty-result matches | 108 | 107 |
| Raw-format acceptance | 1 / 210 | 209 / 210 |
| Invalid SQL | 1 | 1 |
| SQLite execution errors | 23 | 29 |
| Result-cap truncation | 1 | 0 |
| Executed result mismatch | 65 | 61 |
| Generation truncation or unfinished | 0 | 0 |

The difference was −0.48 percentage points, with a paired database-cluster
bootstrap 95% interval of [−7.14, +5.71] points (10,000 resamples, seed 42).
There were 24 gains, 25 regressions, 95 cases both correct, and 66 both
incorrect. All raw outputs changed. All generations ended with `stop`.
The scorer counted 13 empty reference results and kept empty matches separate.
The cohort is database-balanced, with 21 previously observed base pilot
cases. The metric measures single-database execution under fixed caps.
Equivalent results can occur by coincidence. This is a limited internal
diagnostic, distinct from official Spider Test Suite Accuracy.

Base generation took 1,108.479 seconds, with 3,436,349,610 bytes peak MLX
allocation. Adapted generation took 654.676 seconds, with 3,580,967,170
bytes peak MLX allocation. The adapted watchdog recorded exit 0, 757.887
seconds total and 3,782,983,680 bytes peak sampled RSS. The evaluation
summary reports `status: passed` and `training_outcome: interrupted`.

## Commands and durable records

The following commands are historical execution evidence. Consult
[HANDOFF.md](../HANDOFF.md) before any new run.

```sh
rtk proxy .venv/bin/python scripts/supervise_model_run.py \
  --log evidence/base-cohort-210-watchdog-20261109.jsonl --seconds 1800 --rss-gib 16 \
  rtk proxy .venv/bin/python scripts/run_frozen_cohort.py \
  --model-dir models/gemma-3-text-4b-it-4bit \
  --model-manifest evidence/gemma-model-provenance-20261106.json \
  --prepared-dir data/processed/spider-v1 --token-audit evidence/token-audit-20261106.json \
  --cohort evidence/internal-val-stratified-210-v1.json \
  --gold-audit evidence/gold-validation-uniform-20261106.json \
  --run-dir runs/base-cohort-210-20261109

rtk proxy .venv/bin/python scripts/supervise_model_run.py \
  --log evidence/main-training-watchdog-20261109.jsonl --seconds 21600 --rss-gib 16 \
  rtk proxy .venv/bin/python scripts/run_main_training.py \
  --base-run runs/base-cohort-210-20261109 --run-dir runs/main-training-20261109
```

The exact continuation and paired evaluation argument arrays, PIDs, working
directory, and console paths are recorded in the
[continuation launch manifest](main-training-resume-launch-20261110.json)
and [evaluation launch manifest](paired-cohort-launch-20261110.json).
The continuation adds `--resume-run runs/main-training-20261109` and uses
a new output directory. The evaluator uses the explicit
`--interrupted-training-evidence` flag. Their console and watchdog logs
are preserved in `evidence/`. The original and continuation training
event logs contain the full loss history and checkpoint manifests.

| Artifact | SHA-256 |
|---|---|
| Base model weights | `4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6` |
| Frozen cohort | `84ba4aabeb42157e7b51bf417f5e0e7bc28a308cc3695d5b02cbeef655bd6ff5` |
| Frozen training order | `8cab4ad5ce76ce6d86505597d849599149e8077656224e91fb3b71c607ef9f78` |
| Original training config | `50360baf62de4f6240500442f25880c8ad4796b8f3cc5e71c402b80a15ea990d` |
| Continuation config | `fd426a1201e904e3bae052ed9e8919da2041813a951d277bf38bd987264bb988` |
| Continuation event log | `49b34778b3ffc69364c8a098dcb7ec40a789a5f0cc989b7b8930685dd7e342a2` |
| Interruption audit | `0424fd2aa581020608395375a6cd65bf51c74a5f8da69c37a9a6f34eb02ec395` |
| Selected adapter, step 1,100 | `0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93` |
| Last durable adapter, step 2,200 | `aff05f36e279c390b1a95f84314f7d7a8b10da8bb4e7d2bbb584b863e6d21526` |
| Last durable Adam state, step 2,200 | `6359a7452c1b1818736c3eee6fda74241b538d25af9f8f0a6cd421ae7254a562` |
| Base config | `d335a59ef6dc8e5125fa520288c5853bb26b74d9e8a7b98ea20aeed6cbac3388` |
| Base raw predictions | `42df528a2c15e8ebc0a6bc224868cf8a5ad4180f01f99ec9819f9beb8e644214` |
| Base score | `9904636c7ad9f08d81fdb260f57f9a59c186f9c77dfbfffb22e8098543194fe8` |
| Adapted config | `bebe444ae5bf8ae7711b6e3fef35f182131da5595e352b466e6a748bcd5acac5` |
| Adapted raw predictions | `cd8af7d3f6c61ab40ff351ce5ecaa5baddd59641d340dbe76cbc8afbb030c863` |
| Paired score | `1a289e3c57d9afbd3021d0c1a7544bb5298c4eb25abc616765ce2e9ed58b72d7` |

**Review gate:** The adapted checkpoint and paired evidence are ready for
independent review. Further training requires a decision on the interrupted
protocol and the missing optimizer state after step 2,200. The final holdout
remains frozen pending review.
