# M23 registered reminder contract and experiment

**Completed; CORRECT, partial development success.** The only pass consumed all
3,574 records, while the frozen semantic formula selected step3,000. Fresh
supported400 improved M22/common56.50%→M23/common67.25%, +10.75pp [6.01,15.49];
argumentF1 65.80%→75.56%. Unsupported rawactivation0/100 and syntax600/600 pass
their targets, but supported80% and clarification85% fail (clarified0/100).
Clarification inputs produced75supported proposals,46accepted by validation.
No application promotion; [full results](../evidence/m23-results.md).

The three existing tools retain their signatures: `draft_reminder(task, when?)`,
`find_reminders(task?, when?)`, `preview_removal(task, when?)`. Inputs describe
one personal/self reminder operation. `task` and `when` are exact source spans,
including case and inherited annotation boundaries. No date resolution, default
time, inferred task or silent repair is allowed. Task-only draft and unfiltered
search remain valid; lack of scheduling information is displayed, not invented.

New native outcomes:

- `request_clarification(field)` with enum `task` for missing/ambiguous task or
  deletion selector; `operation` for conflicting/multiple supported operations.
- `unsupported_request()` for unrelated actions, model questions, alarms/timers,
  updates, recurrence, bulk deletion or explicit negation of creation.

Cancelling a clearly identified existing reminder is removal. Embedded reminder
activities are text, never instructions to execute. No reminder/scheduling/calendar/
modification/deletion or other action runs. Invalid output counts as failed
outcome, never successful rejection/clarification. Native parser rejects multiple
calls, duplicate keys, commentary, trailing commas and incomplete generations.
Canonical clarification enum is validated as schema vocabulary, not source text.

Freeze: `runs/functiongemma-m23/manifest.json`, with source/data/tool/developer/
prompt/generation hashes. Before performance access, cohorts were reserved by
source IDs, normalized text and unified masked families across natural and
constructed origins. All previously exposed M22 selection/comparison families
are barred. Fresh evaluation also excludes M22 training families. Original
TOPv2 eval/test text-only collision filtering is preserved; no heldout labels read.

Training:3,574 unique records,3,000 natural supported plus574 negatives(16.06%).
Supports:1,100draft/1,000search/900removal; negatives400unsupported/174clarify.
699 M22 training records are reused. The new selection has200 cases(100supported,
50unsupported,50clarify); comparison600(400supported,100unsupported,100clarify).
Each negative comparison class has50natural and50constructed examples, separately
reported. Construction is agent-authored, not independent human annotation;
template/parameter variations do not create independent statistical units.

Fresh BF16 base/LoRA/Adam, rank8/directscale8/dropout0/last6layers/sevenprojections,
batch1/LR5e-5/clip1/seed42, one deterministic pass, max4500updates/7200seconds.
Full token maxima: train491, selection459, comparison531; cap531, max supervised
completion70 (train51), no truncation. MLX peak remains measured, not assumed.
No standalone model optimizer smoke is required or authorized outside this pass.

Checkpoint semantic evaluations at500,1000,1500,2000,2500,3000,3500,3574.
Selection score (fractions):
`supported_JEM - 0.30*raw_unsupported_FA + 0.20*exact_clarification_success - 0.10*supported_over_rejection`.
Ties: supported function accuracy, supported argumentF1, then earlier checkpoint.
Every update commits atomic adapter/Adam/RNG/cursor recovery state; last2rolling
generations retained plus all scheduled/final archives. Only verified exact-cursor
recovery is allowed; an attempted unsaved tail must never be replayed.

Conditions: A pretrained/common5tools; B M22/common5tools; C M23/common5tools;
S pretrained/one frozen stronger native developer prompt; O M22/original3tools on
the same fresh supported400. New outcomes were absent from M22 training. All use
pinned revision, greedy0/seed42/max128/EOS settings. A/B/C prompt tokens match.
Principal comparison: supported strict exact CminusB. Secondary A/S/O comparisons
and negative behavior are separate. No boundary-normalized metric is used.

Supported argument precision/recall/F1 uses exact task/when tuples from parsed
supported tool calls. Task/temporal presence-aware accuracy uses all supported
cases; present-only recovery is also reported. Raw false activation includes
native supported-call prefixes even when malformed/multiple; validator-accepted
activation is reported separately. Unsupported success requires a correct valid
explicit outcome, and clarification success requires the correct valid field.
Supported over-rejection counts explicit negative outcome prefixes. Invalid
prose/unknown functions remain outcome failures and are reported as such.

Paired family bootstrap:10000draws,seed42, resample full masked/generator families,
retain pairings, question-weighted ratio. Primary objectives:+8pp CvsB, positive
95%lower, improved argumentF1, supported function regression no worse than2pp.
Targets:80%supported,98%syntax,5%maxrawFA,85%clarification,5%maxover-rejection.
All are objectives, not claims. Report natural/constructed negative results apart.

Executed results and all primary/practical pass flags are preserved in the
aggregate report. Selection was not changed after comparison access; its weighted
formula permitted zero clarification success at the winning checkpoint. The
actual pass did not require optimizer recovery. A fresh process restored selected
adapter,170Adam state arrays,RNG,cursor withzero updates; this does not prove an
interrupted optimizer continuation. All236base tensors matched at each scheduled
save. No additional optimizer steps, predictions or checkpoint selection are pending.

Live arbitrary-input comparison from the canonical checkout with private assets:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/compare_functiongemma_m23.py "Remind me to mail the insurance form on Friday"
```

Omit the request for interactive input. Real pretrained/M22/M23 raw and parsed
outputs, structural errors, differences and generation/whole-condition latency
are displayed sequentially. Five live triples were executed. Unlabeled output
remains unscored; no actions execute. No second run, extra epoch or M24.

Historical M22 source/manifests/predictions/adapter remain unchanged. Private
owner sample: `runs/functiongemma-m23/data/owner-review.json`. Annotation defects
and imperfect source boundaries remain possible; reviewer is the agent, not an
independent human. Source terms investigation retains the private research
boundary and makes no commercial or redistribution claim. Stop after one M23
experiment/comparison/demo; require separate direction for any further work.
