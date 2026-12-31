# M12 — English intent and slot extraction

Project 01's primary task is now one local Gemma 3 4B text model for
structured NLU. The Spider experiments, including M10 and M11, retain
their existing evidence. M12 starts from the pinned 4-bit Gemma revision
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`.

Use English `en-US` train and development from
[Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive)
(CC BY 4.0). Keep official test reserved. The source manifest records the
exact revisions, hashes, annotations, split counts and eligibility rules.
Canonical targets contain `intent` and an array of `slots`, each with
`name` and verbatim `value`. Preserve repeated occurrences. The same
prompt builder supplies training targets and local inference.

The bounded development pilot uses 960 unique training examples, an
independent eight-example training smoke, a 240-case stratified paired
development cohort, and separate development-loss examples for checkpoint
selection. The freeze records exclusions, sample order, hashes, coverage,
and measured token limits. The final model is the pilot checkpoint with
lowest measured loss on the frozen development-loss sample. The smoke and
pilot start separately from the same unadapted base.

Primary metric is strict joint exact match. It requires valid bare JSON,
the correct recognized intent, and an exact multiset of named verbatim
slots. Keep invalid and unfinished outputs in the denominator. The primary
pilot target is at least +5 percentage points in paired joint exact match
with a paired 95% interval above zero and no loss greater than two points
in intent accuracy or slot micro-F1. Intent macro-F1 uses intents represented
in the evaluation cohort. A separately labeled single-fence diagnostic
examines formatting sensitivity without affecting strict scores or CLI
validation. Keep all choices fixed before observing base predictions.

The handoff and run manifests provide executed commands, resource guards,
measured outcomes, and the next action.
