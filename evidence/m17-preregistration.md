# M17 — preregistered controlled prompting comparison

This registration precedes all comparison predictions. Main plan SHA-256:
`50b4eec790377c087a577c35c4faf5f09f56e44d4b3e4af876b25de838135e07`. Registration SHA-256:
`4416ad3d296c572cebaa4bc28781626878aceac4d888cb7557dfd3a62cd796c6`. Registered UTC: 2026-12-29T15:48:24.012930+00:00.
The initial registration is retained under `comparison/initial-registration/`.
A pre-generation amendment fixes only terminal journal/summary recovery; its
failed-then-passing offline regression is preserved. No prompt, cohort, decoding,
metric or threshold changed. There were zero comparison outputs at amendment.

## Allocation and prompt development

Existing exposure manifests account for 880 of 2,033 development IDs. Existing
conservative duplicate/equivalence rules leave 1,140; two test-equivalent IDs
leave **1,138**. The earlier two-ID exclusion manifest had not been persisted,
so a source-only opaque equivalence catalog was reconstructed from the pinned
M14 source, without reading official-test predictions. Recorded freeform
M15/M16 demonstrations add zero exclusions. All exclusions and reasons are
preserved in `evidence/m17-allocation.json` and the run allocation manifest.

Frozen groups: 100 prompt-development; 160 future checkpoint-selection;
400 M17 comparison; 478 future comparison. Remaining future groups are not
accessed for development or generation after allocation. Equivalence groups
are unique singletons. Allocation uses fixed seed-42 hash ordering and
proportional intent strata within slot quotas. The comparison is
122 no-slot / 185 single-slot / 93 multi-slot, covering 49 reference intents,
95 temporal commands and 16 repeated-label commands. Future selection has
40/60/60 slot buckets, 40 temporal and nine repeated-label commands.

Exactly two enhanced formulations were developed using only training labels
and the same 12 preselected prompt-development cases. Those cases cover the
longest command, repeated labels and extraction complexity. All 100 development
commands received tokenizer-only feasibility checks for candidate 1.
Candidate 1 remains `configs/m17-enhanced-v1.json`. Candidate 2 is selected at
`configs/m17-enhanced-v2.json`, SHA-256
`271e62773e142cc46a8b32f01be06ce3d7fbba1ab0b572773e3abe3d9dc42eda`.
It defines all 60 intents and 55 slots, includes six exact training records
(162, 4293, 96, 721, 6742, 308), emphasizes no-slot behavior and repeats the
output contract near the final command. No synthetic labels or teacher model.
The selected demonstrations cannot overlap eligible evaluation commands because
eligibility excluded all training-equivalent keys; exact source targets were
checked against training data. Annotation noise remains a limitation.

Selection used pretrained B development quality only: normalized joint match,
nonempty joint, slot F1, intent, prompt cost and earliest candidate as tie breaks.
Candidate 1 versus 2: joint 0/12 versus 3/12; nonempty 0/7 versus 1/7; slot F1
46.15% versus 47.06%; intent 10/12 versus 8/12. This small selection check does
not establish general quality. D development runs verified long-prefix adapter
inference and gave 4/12 versus 6/12 joint matches; they did not select the prompt.
All 48 development predictions finished with stop and normal supervisor exits.
Original source snapshots and outputs from both candidate phases are retained.

## Conditions and fixed inference

| ID | Model | Prompt |
| --- | --- | --- |
| A | Pretrained Gemma | Original massive-en-us-json-v1 |
| B | Pretrained Gemma | Selected defined six-shot v2 |
| C | M13 step 1,440 | Original massive-en-us-json-v1 |
| D | M13 step 1,440 | Selected defined six-shot v2 |

Base revision: `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`.
M13 adapter SHA-256:
`dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90`.
MLX/MLX-LM 0.32.2, Transformers 5.22.1 and the pinned tokenizer/chat template.
All conditions: seed 42, temperature 0, 192 new tokens, no retries, no truncation,
prefill step 2,048, unquantized/unbounded default KV cache, same stop tokens.

The experimental inference guard is **4,096 tokens for every condition**.
M14 remains unchanged at its old guard. Original M17 prompts are 586–604 tokens
(mean 592.2475); enhanced are 2113–2131 (mean 2119.2475), exactly **1,527** extra
prompt tokens. Every full prompt plus the entire completion budget fits.
Long-prefix inference was demonstrated on development data; 704 is a historical
training sequence cap, not an inference context limit. Complete rendered
message text, templates and token vectors are hash-frozen in `comparison/`.

## Outcomes and decision rule

Primary: **C versus B**, symmetric single-fence-normalized joint exact match.
Secondaries, explicitly labelled: C versus A; B versus A; D versus C; D versus B.

All five primary conditions must pass:

1. Normalized joint gain at least 5 percentage points.
2. Paired 95% lower confidence endpoint strictly above zero.
3. Joint gain on slot-bearing references at least 5 points.
4. Intent accuracy decline no greater than 2 points.
5. Nonnegative slot micro-F1 change.

Report strict and symmetric normalized metrics for all four conditions, intent
accuracy/macro-F1, exact slot precision/recall/micro-F1, exact slot multiset
accuracy independent of intent, nonempty-reference joint, slot-count slices,
validator acceptance, unsupported labels, failures, corrections/regressions,
token counts and generation costs. Exact-slot accuracy requires schema-valid
output, avoiding credit for an unparseable no-slot response. Nonempty joint
uses all 278 slot-bearing reference commands.

Uncertainty reuses the original paired procedure: 10,000 paired case resamples
within reference-intent strata, seed 42, inclusive percentiles. Pairing is kept
within each draw; equivalent-text groups are all singleton after exclusion.
Report intervals for primary and all named secondary joint effects, including
their slot-bearing subsets. These are corpus-design intervals, not a claim
about all possible tasks or prompting strategies.

The original strict evaluator and complete single JSON/untagged-fence diagnostic
apply identically to every condition. No content repairs, new labels, oracle
substitution or altered gold values. All 400 rows remain in each denominator;
invalid, unfinished and saved generation-error responses count as failures.
Quality superiority, cost differences and inconclusive/failed evidence remain
separate conclusions. Failure to establish superiority is an acceptable result.

## Execution and recovery controls

A → B → C → D run in separate processes, sequentially. The Lab is paused.
Each condition loads the pinned base fresh; unadapted models verify zero adapter
tensors and adapted models verify all 112 saved tensors. Each writes atomic
case records, raw journals, validation, tokens, timings, source identities and
attempt logs. Resume only missing records under the same sealed plan; never
replace an invalid or incorrect saved output. Preserve every failed attempt.
Terminal journal/summary recovery works without reloading or regenerating.

The unchanged pressure supervisor caps each condition at 10,800 monotonic
seconds and 16 GiB sampled process-tree RSS; MLX soft allocation cap is 16 GiB.
Sustained critical pressure or pressure with rapid swap growth stops the process.
Free percentage is telemetry. Calendar and monotonic durations are recorded
separately; unexplained gaps must not be assigned a cause without evidence.
The detached sequence uses caffeinate and file-backed logs, independent of chat.

Stop after comparison, offline evaluation, recorded-view integration and review.
Do not train, consume future cohorts, change the release model or start M18.
