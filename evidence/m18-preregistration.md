# M18 preregistration — bounded targeted extraction

Registered UTC: 2026-12-30T03:13:53.224467+00:00. Plan SHA-256:
`19bae630aa4bfade241544753ee451c2f349a43e7d01e8ab8aa8e6b41bfcc398`. Data manifest SHA-256:
`af72aa0a3a380c4d67ca0334c76a9c5a9e169d7c026944b55560eef5800d4df2`. No M18 model generation or optimizer update preceded this registration.
The run folder retains its creation date, `runs/massive-nlu-m18-20261229`.

The owner's M18 brief authorizes one new trajectory from M13 step 1,440 with
fresh Adam. M17 is complete. The [protocol](../docs/m18-nlu.md) fixes data,
configuration, checkpoint eligibility/ranking, five-hour budget, early stopping,
exact recovery boundary and all seven strict promotion criteria.
[Machine registration](m18-preregistration.json) seals the complete plan and
[compact data evidence](m18-data.json) records distributions and exclusions.

Actual tokenizer maxima: train 682 / selection 662 / comparison 655 full tokens,
within their registered budgets; no truncation. All 3,038 target records pass
the unchanged validator. The source-aligned 2,400 additional training records
are 360 no-slot / 960 single-slot / 1,080 multi-slot, with 831 temporal and 167
repeated-label commands. The eight training-only quality exclusions and every
original record remain preserved. Spot review is not exhaustive label validation.

Initial optimizer state is fresh Adam, LR 1e-5, betas 0.9/0.999, epsilon 1e-8,
bias correction false; clip 1, batch/accumulation 1, rank/scale 8, dropout 0,
last eight layers/seven projections, activation checkpointing and completion
masking. The original M14 prompt, tokenizer, decoding and evaluator stay intact.

The unchanged starting adapter is step zero. Selection uses only the allocated
160 cases: strict slot-bearing joint count, overall joint count, slot micro-F1,
earlier checkpoint; predeclared intent/no-slot/validator guardrails apply.
A new eligible candidate must gain at least one slot-bearing match over step
zero. After 1,200 updates, four scheduled evaluations without a meaningful
primary improvement stop the run. Checks and atomic checkpoints occur every
200 updates. Maximum 2,400 unique updates; no second pass or replacement run.

The reserved 478-case M13 reference is generated first, without scores. Its
quality remains sealed until selection has been durably completed and replayed
from raw selection probes. Fresh-process candidate inference then uses identical
frozen prompts and decoding. All failures stay in each denominator. Strict is
primary; the original symmetric single-fence diagnostic is separate. Paired
intervals use 10,000 within-intent case resamples, seed 42.

Promotion requires all seven: overall joint +5 pp; slot-bearing joint +7 pp;
overall interval lower endpoint >0; slot F1 +5 pp; intent decline no more than
2 pp; no-slot decline no more than 3 pp; validator acceptance at least 97%.
Even passing criteria do not automatically replace the M13 release.

The planning estimate is 16479.54 seconds
including 13 selection evaluations and the stated validation/overhead proxies,
against a strict 18,000-second training cap. Step-zero probe timing updates this
estimate before any update; an infeasible projection stops before training.
The original pressure policy is reused through its API, preserving the
historical CLI's three-hour limit. Free-memory percentage never triggers a stop.

Six focused tests passed: semantic selection/guardrails, meaningful-improvement
stopping, ambiguous/consumed-tail rejection, comparison sealing and a real
two-parameter Adam save/reload/next-update equality check. This is functional
optimizer verification, not another Gemma training run. New-source Ruff and
diff validation passed. Actual commands and outputs: `preflight-checks.json`.

Before launch persist absolute argv, recovery instructions and process identity,
then commit the registered source. Do not repeat the launcher after interruption.
Exact training recovery requires no later update_started event, complete state
and ledger hashes, no terminal result, and the remaining runtime budget.
Otherwise preserve the interruption and use only a previously selected durable
checkpoint after investigation. Never replay spent records. No official-test
measurements, second experiment, downstream action work or silent promotion.
