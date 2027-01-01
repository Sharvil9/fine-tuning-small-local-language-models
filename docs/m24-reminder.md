# M24 registered continued adaptation

**Completed: CORRECT, no promotion.** All 2,200 updates completed. No checkpoint
passed every hard gate; final step 2,200 is the registered diagnostic fallback.
Fresh supported exact M23 → M24: 54.00% → 51.67%, −2.33 pp [−7.67, +3.00],
30 corrections/37 regressions. Constructed clarification rose 1% → 98%, while
supported over-rejection rose 14.33% → 23%. Keep M23 as reference. All model,
scoring and live demonstration phases are finished; no additional optimizer
updates are authorized. [Full results](../evidence/m24-results.md).

M24 continues M23 step 3,000 (SHA
`ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86`)
using the existing BF16 FunctionGemma revision, five native tools, prompt,
strict source-span scorer and greedy 128 token decoding. No M23 Adam state is
used. This is a new continued-adaptation experiment, not exact M23 recovery.

The frozen pass has 2,200 unique records:700 draft/400 search/340 removal,
400 clarification/360 unsupported. Clarification was reduced from the proposed 600
to limit repeated authored contexts; new frames contribute at most two
clarification contexts and one supported contrast, rather than entity products.
The actual clarification pool is 382 constructed/18 natural. Every 100 record block
contains 16–21 clarification cases. Trainable surface remains 84 LoRA tensors/
632,832 parameters, rank 8/directscale 8/dropout 0/final 6 layers/sevenprojections.
Fresh Adam: LR 2e-5, betas (0.9, 0.999), epsilon 1e-8, bias correction;
batch 1, clip 1, seed 42,
completion-only, activationcheckpointoff. Full-token cap 475, maximum target 41;
no truncation. Exactlyonepass, max 2,400 updates, no additional optimizer smoke.

Source IDs, normalized text, operation-independent source-span masks and explicit
authored contrast parents form connected families. Complete/missing-task and
cross-operation contrasts stay together. Fresh selection/evaluation excludes all
M22/M23 trained and exposed evaluation families; training may reuse prior training
only. Existing natural supported references remain byte-for-byte equivalent in
text/operation/arguments/source parse. Seven ambiguous any/all/bulk negative
records and three reserved-source text collisions were excluded before freeze.
Only official TOPv2 held-out text, never labels, was used for collision checks.

Selection 220:100 supported/60 clarification/60 unsupported. Comparison 500:
300 supported(240 natural/60 constructed),100 clarification(all constructed),
100 unsupported(50 natural/50 constructed). No human-independent benchmark claim.
The private 40 record owner pack includes instructions and is not yet human reviewed.

Stepzero evaluates starting M23 on selection. Checkpoints 350/700/1050/1400/
1750/2100/2200 are eligible only if clarification>=70%, raw unsupported FA<=5%,
supported over-rejection<=5%, and supported exact no worse than start minus 3 pp.
Rank eligible trained checkpoints by supported exact, argument F1, clarification,
earliest. If none qualify, diagnostic fallback maximizes the mean of supported,
clarification and unsupported exact; ties supported exact, F1, earliest. Stepzero
is a reference, never a newly trained candidate. Comparison scores do not enter
selection. Seven archives plus step zero and two rolling states retain adapter,
Adam, RNG, cursor and hashes; exact 84 trainables and 236 frozen base guards apply.

Resource supervision retains kernel pressure/swap/RSS checks. Training receives
a persisted absolute calendar deadline (launch+7200 s); both supervisor and trainer
check it, alongside monotonic bounds and a fail-closed backward-clock discrepancy
guard (>5 s). Sleep cannot reset this deadline. Deadline expiry is sampled by the
supervisor every 3 s and checked before every optimizer update and selection case.
Recovery cannot extend the original deadline or replay an attempted unsaved tail.

A pretrained/B M23/C selectedM24 share exact prompts and decoding on the fresh
cohort. Strict complete match remains primary; no boundary normalization.
Supported principal difference C−B uses paired whole-family 10000 resamples seed 42;
natural/constructed and negative/subtype outcomes are separate. Invalid outputs
are failures. Incorrect accepted-call rate is reported both conditional on
accepted supported calls and over all 500 inputs, with explicit denominators.

Promotion requires all practical targets (80% supported,85% clarification,
<=5% unsupportedFA,<=5% over-rejection,>=98% syntax), selection eligibility,
positive supported gain with a positive 95% lower endpoint and a positive natural
supported point gain. Partial gains never imply application reliability.

The CLI compares actual pretrained/M23/M24 outputs and exposes labeled,
predeclared demonstration contrasts in configs/m 24-demo-cases.json. These are
illustrations, not independent evaluation. Arbitrary inputs remain unscored.
The historical MASSIVE Lab and its frozen renderer/runtime stay unchanged.
No reminder, embedded task or external action executes.

Private manifests/data/outputs/recovery state: runs/functiongemma-m 24/. Precise
TOPv2 license text remains unresolved; retain the established private research
boundary, with no dataset/adapter redistribution or commercial-right claim.
Only reviewed source and aggregate evidence use the separate public repository.
Stop after this single experiment, paired comparison and demonstration. No M25.
