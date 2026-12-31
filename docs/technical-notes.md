# Technical interview notes

## Why QLoRA?

The educational objective was genuine local LLM adaptation on a 24 GB Apple
Silicon Mac. The pinned four-bit Gemma base stays frozen; small floating-point
LoRA matrices receive gradients. MLX supports the model's actual quantized
linear operations; real optimizer updates, changed saved tensors and fresh
adapter loading establish feasibility. Installing a library alone would not.

Rank 8 and the last eight layers were bounded engineering choices. They were
not established as optimal by an ablation. The MLX scale is 8, dropout 0. Each
of eight layers adapts q/k/v/o attention and gate/up/down feed-forward
projections: 56 modules × two matrices = 112 tensors, 3,506,176 parameters.
The adapter needs the matching frozen base; it is not a standalone model.

## Why mask the prompt?

Only answer-token positions contribute to supervised cross-entropy. The prompt,
label list, command and chat delimiters provide context without rewarding the
model for reproducing the input. The code audits template boundaries, keeps
nonzero completion masks and rejects overlong examples rather than truncating
answers. M13's cap is 704; inference uses a separate 1,024 guard including its
192-token completion budget. Greedy output uses seed 42 and no retries.

## What is the data contract?

Human English MASSIVE 1.1 annotations define 60 intents and 55 slot labels.
Values are verbatim spans; repeated occurrences are preserved as a multiset.
Training IDs, hashes, deterministic order and duplicate/equivalence exclusions
are frozen. Selection probes and comparison cohorts are separate. Official
test was opened once after M14's gate and is now closed. Three exact selected-
training utterances occur in official test (four after punctuation filtering);
all test cases remain in the reported denominator. Annotation noise remains.

## Why did lower token loss not select the same model?

Next-token loss averages across syntax and labels as well as semantic content.
Joint exact match requires every requested field and the intent to be correct.
M13's lowest recorded probe loss was step 960, but task selection chose step
1,440. M18 step 400 lowered loss and increased slot-bearing selection matches,
but its no-slot decline violated the frozen guardrail. Neither result licenses
posthoc selection on the comparison cohort. Small probe sets are noisy.

## Why fine-tune instead of prompt?

M14's strict base score is dominated by Markdown formatting; its single-fence
comparison still shows a large semantic gap. M17 adds definitions and six true
training demonstrations, with two formulations considered on twelve generated
development commands. On a separate 400-case comparison, M13/original beats
that selected pretrained/enhanced alternative by 26.75 pp [21.75,31.75].
B and C strict/diagnostic joint counts coincide, so that contrast is not a
fence-removal effect. Enhanced prompting harms the adapter by 13 points.
This supports this adaptation/configuration, not a universal victory over
prompt engineering or a causal claim that data sampling alone caused gains.

## Where does it fail?

Missing activity/date/time/entity slots, incorrect span boundaries, wrong types
on the right text, repeated-count errors and incorrect intents remain. M14
multi-slot joint match is 224/649. MASSIVE has neither a dedicated timer intent
nor an unsupported-input class. More training cannot invent a missing ontology.
`time: tomorrow` can pass grounding while being semantically wrong. HTTP 200
and 97.85% validator acceptance must not be presented as 97.85% task accuracy.
No application actions, scheduling, clarification policy or confidence-based
abstention have been validated here.

## What happened to interrupted updates?

The selected adapter incorporates M12's 960 and M13's saved 1,440 unique updates.
M13 recorded another 181 without saved state; they are not in the release.
M18 consumed 600 new records, last durable 400, and stopped on sustained warning
pressure plus swap growth. Its new saved states failed selection, leaving M13
selected. The 200 spent unsaved records were not replayed. M18's fresh M13-versus-
M13 comparison is an identity control, not a quality test of the changed adapter.
The global-pressure and large clock-gap causes remain unknown. No replacement
training was launched to hide the failure.

## How does local inference run?

The CLI verifies file identities and all loaded adapter values. The resident
stdlib API serves sequentially on localhost. The Lab starts a fresh process for
each approved condition, verifies zero/112 adapter tensors for base/adapted,
requires identical prompt tokens and decoding, and waits for exit before the
next. Raw text and failures remain visible. References never enter prompts.
Local-only transport and no normal prompt history do not constitute a hardened
multi-user security guarantee. Fresh loading costs time; the benchmark's
generation timer covers prefill and decoding, not that loading overhead.

## What remains untested?

Optimal rank/layer choice, other model families, constrained decoding, a compact
encoder with intent and token-tagging heads, stronger prompting beyond M17's
selected alternative, application-specific ontology, out-of-distribution
reliability, unsupported-input rejection and independent real-world validation.
No claim is made that a 4B generative model is the fastest or best architecture
for this finite-label extraction task. Replaying full historical training on a
clean machine, arbitrary-path model relocation, off-device recovery and public
artifact distribution remain outside verified scope.
