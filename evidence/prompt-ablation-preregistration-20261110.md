# Project 01 M11 preregistration — 2026-11-10

## Objective and cohort

Test whether one schema-binding instruction improves registered SQLite
execution accuracy for the fixed step-1,100 adapter. This is an
**inference-only, case-held-out, schema-seen internal diagnostic evaluation**.
All 21 databases appeared in the earlier internal work. No inference result
from this cohort exists when this registration is locked. No public-dev access
or new training is authorized.

The M10 procedure starts with 1,293 executable internal references, excludes
231 known exposed IDs, removes 145 matching same-database gold-SQL signatures,
retains the first SHA-256-ranked case per signature, and caps each database
at 20 cases. It yields 297 unique cases, 130 JOIN and 167 non-JOIN. The
JOIN label is presence of an explicit SQLGlot `exp.Join` node in the gold SQL.
The exact case IDs, SQL signatures, selection ranks, database hashes and
distribution are recorded in the locked `cohort.json`. Independence from
other schemas is outside the scope of this evaluation.

## Conditions and contrasts

| Cell | Model | Prompt |
|---|---|---|
| A | Pinned bare Gemma 3 4B text 4-bit | Original |
| B | Same bare model | Revised |
| C | Same base with step-1,100 QLoRA adapter | Original |
| D | Same base with step-1,100 QLoRA adapter | Revised |

Primary: **D − C**. Secondary: **B − A**, **D − B**, and **C − A**.
Report the exploratory interaction **(D − C) − (B − A)** on per-case
correctness with the same paired database-cluster bootstrap. An interaction
interval spanning zero leaves effect modification uncertain. A prompt
effect shared by both models does not establish an adapter-specific gain.

The sole intervention is the exact supplied sentence appended to the
instruction paragraph before the original blank line and schema.
The schema, question, output contract and chat wrapper are unchanged.
Tokenize the complete chat with the registered local tokenizer and
generation marker, without truncation. The frozen prompt-token files are
shared between A/C and B/D respectively.

## Scoring and uncertainty

Use the registered `single-fence-v1` normalizer, validator, read-only SQLite
worker and scoring rules, with no gold-value substitution. Use the existing
`score_paired` for A/C and B/D within identical prompts. Compute D/C and
B/A from their case outcomes and use the same registered `_interval` code
directly. This preserves the scorer's shared-configuration equality guard.
Resample whole database clusters retaining paired cases, weight by sampled
case count, 10,000 draws with Python `Random(42)), and use its 2.5/97.5
percentile endpoints. Report database deltas, subgroup denominators and
empty-result matches separately. Nonempty accuracy uses the fixed set of
nonempty gold references. Preserve all failures in the 297-case denominator.

Report raw-format and normalized acceptance, completed execution, SQLite
errors, result truncation, wrong result and unfinished generations separately.
Preserve the four unmodified raw outputs and their finish reasons, normalized
SQL where accepted, and paired correctness transitions. Categorize execution
errors using observed SQLite diagnostics and treat wrong-result categories as
outcome classes unless backed by a concrete query/schema example.

## Primary success gates (all required)

| Gate for D vs C | Registered requirement |
|---|---|
| Execution gain | At least +5 pp, at least 15 net matches of 297 |
| Uncertainty | Paired 95% cluster interval lower endpoint strictly above 0 pp |
| JOIN gain | At least +5 pp, at least 7 net matches of 130 |
| Non-JOIN loss | No greater than 2 pp, at most 3 net losses of 167 |
| Regressions | C correct and D incorrect on at most 8%, at most 23/297 |
| D normalized validator | At least 98%, at least 292/297 |
| D raw-format acceptance | At least 95%, at least 283/297 |
| D completed SQL executions | At least the C count |
| D unfinished generations | 0, including length, failure and interruption |

Any failed gate makes the intervention unsuccessful under this protocol.
Missing predictions or an invalid reference block a complete result. A
difference in formatting alone cannot pass the execution criteria. Do not
tune another instruction on this cohort.

## Execution controls and recovery

Serial A, B, C, D, batch one, with fresh local model processes, unchanged
greedy generation and fixed seed 42. Use 45 minutes per cell, a 16 GiB MLX
peak guard, the existing 16 GiB sampled RSS watchdog and system-free stop
below 5%. Keep no more than one model process active. Separate scoring is
bounded at 30 minutes and uses no model. Keep stdout/stderr in exclusive
per-cell files and detach the sequence from the chat. Persist each row
durably. A length stop is recorded and scored unfinished, without retries.
A generation error or resource/integrity failure stops the sequence and
leaves the original partial evidence intact. If interrupted, inspect actual
PIDs, sequence/watchdog logs, hashes and last durable row before any action.
No automatic or selective regeneration. Any technical recovery must be
documented as a separate attempt under the same lock, with prior outputs
preserved and a consistent policy across the affected condition.

The machine lock is `runs/prompt-ablation-297-20261110/preregistration.json`.
The launch plan binds its digest and contains exact commands. The Markdown
registration and machine lock are preserved after predictions begin.

## Verified inputs and exact templates

Model revision `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. Selected step **1,100** adapter SHA-256
`0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93`. Local model weights SHA-256
`4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6`.

The independent M10 selection reconstruction matched the saved cohort in exact
order. All 297 gold queries executed under the registered limits. There are
24 empty and 273 nonempty gold results. The tokenizer reproduced all 210
historical original prompt vectors. Original prompts span 114–1,104 tokens,
revised prompts 151–1,141. The maximum revised prompt plus the 256-token
completion budget is 1,397. Both variants use `truncation=false`.

| Frozen artifact in `runs/prompt-ablation-297-20261110` | SHA-256 |
|---|---|
| `cohort.json` | `01380413c7eed15b34a085fb0fc7598a66549a6243eb37cfb9a9009933b10e63` |
| `template-original.txt` | `6d0586096405ae14817ea14f2601a71a6c3ae48af52d69c22a928da455ae87e4` |
| `template-revised.txt` | `4e32ae6c12d9b84719faca834f1acee172e4e54d91c79fe3a179d7c375e46821` |
| `prompts-original.jsonl` | `5921b24356a5143f9413f021c4dcd0d71b6c902939197a396c946660d44683b7` |
| `prompts-revised.jsonl` | `e80045b90c3fda5a1f39a7f394f051a589f04757e3f7c834c78f45bcfe5eb65b` |
| `preflight.json` | `4ccf237e8d1bb8cba33317669d104eda35ff7b81261daed6e1914cb834720162` |

Ordered source-ID vector SHA-256 `0b66f5b4b4fb11a8c441a57680095003da3da8784fc0cae920a8e0fb85f4cdc6`.
Generation settings SHA-256 `c6660ecf177ce3d3ee5243678597e4c4d3951ea7bb5f2be51c2d860a2085e2ae` (sorted compact JSON).
Registered scorer SHA-256 `54c9819c6a8af8de01fe213f2777fb01bfaba92b2988bfe0a0eb0d73668e5857`.

Original template (`{schema}` and `{question}` are literal placeholders):

```text
Write exactly one read-only SQLite SELECT query that answers the question. Use only the supplied schema. Return SQL only, without explanation or Markdown.

Schema:
{schema}

Question:
{question}
```

Revised template:

```text
Write exactly one read-only SQLite SELECT query that answers the question. Use only the supplied schema. Return SQL only, without explanation or Markdown. Use only tables, columns, and join relationships supported by the supplied schema; include every necessary join path for the requested information, and do not introduce unsupported tables, columns, or relationships.

Schema:
{schema}

Question:
{question}
```

Exact generation configuration:

```json
{
  "seed": 42,
  "temperature": 0,
  "max_tokens": 256,
  "retries": 0,
  "add_generation_prompt": true,
  "truncation": false,
  "sampler": "mlx_lm.sample_utils.make_sampler(temp=0.0)",
  "draft_model": null,
  "logits_processors": null,
  "prompt_cache": null,
  "max_kv_size": null,
  "prefill_step_size": 2048,
  "kv_bits": null,
  "kv_group_size": 64,
  "quantized_kv_start": 5000,
  "gold_sql_in_prompt": false
}
```
