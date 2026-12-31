# Project 01 training approval proposal

This is a proposed run, not an execution record or authorization to start it.
The historical `configs/experiment.toml` contains the former 1,024-token
smoke proposal and an obsolete authentication status; it is not this proposal.

## Verified evidence

- A complete no-truncation tokenizer audit found 5,695 train records (maximum
  2,899 tokens) and 1,295 internal-validation records (maximum 1,226 tokens).
  A 2,048-token ceiling would exclude or truncate 82 train records. No train
  or validation record exceeds 3,072. The exact length histogram and each
  source ID are in `evidence/sequence-distribution-20261107.json`.
- Real 4-bit LoRA forward, backward and optimizer steps succeeded on intact
  1,858- and 2,899-token training examples. At 2,899 tokens the step took
  9.38 seconds, all gradients were finite, 56 adapter tensors changed, and
  peak MLX allocation was 10,085,376,328 bytes. These measurements were made
  at batch size one with checkpointing and the settings proposed below.
- A separate 10-update pilot used two intact train records in each of five
  length bins. The two examples above 2,048 tokens necessarily shared the
  `baseball_1` database; all 82 such train records use that database. It
  evaluated fixed train and validation-loss samples at steps 0, 5 and 10.
  Token-weighted loss moved from 1.82874 / 1.96842 to 0.88558 / 1.21291 to
  0.56356 / 0.92497, respectively. All monitored examples improved in this
  small sample, gradients and losses stayed finite, all 112 adapter tensors
  changed, and peak MLX allocation was 9,710,430,764 bytes. Total run time was
  117 seconds, including repeated loss evaluation. The maximum absolute logit
  shift of 25.5 is large; the pilot does not establish long-run stability or
  downstream SQL improvement.
- The pilot's preserved `configuration.json` includes `status: failed`: the
  runner wrote its failure-default report before starting the model. This is
  a pre-run sentinel, not its final outcome. The separately persisted
  `result.json` reports `passed`, the event log ends in `pilot_complete`, and
  the watchdog records exit code 0. The original files have not been edited.
- The original 21 base outputs remain unchanged. Under the independently
  registered `single-fence-v1` policy, 21/21 normalized responses passed the
  validator, 19/21 executed, 13/21 matched (including two empty matches),
  and 0/21 were valid bare-format responses. A 210-case internal evaluation
  cohort is fixed at ten eligible examples per database. It includes the
  previously observed 21 cases; the other 189 were not predicted in that
  pilot. No paired evaluation on 210 cases has been run. Pilot validation-loss
  rows are disjoint from those 210 cases.

## Proposed first experiment

1. Use the existing pinned checkpoint, tokenizer, prompts, 5,695-row train
   partition and database-disjoint internal-validation partition. A max length
   of 3,072 applies to the complete untruncated chat including SQL; reject a
   longer input and stop rather than truncate or skip it. Mask prompt tokens;
   ensure SQL and end-of-turn tokens contribute to loss. Batch size one and
   activation checkpointing are required by the measured configuration.
2. Start from the pinned base, not the 10-step pilot adapter. Use rank 8,
   scale 8, dropout 0, the last eight layers, Adam at 1e-5, global gradient
   clipping 1.0, and seed 42. Preserve the MLX 0.32.2 Adam defaults used in
   the pilot: betas (0.9, 0.999), epsilon 1e-8, and bias correction false.
   Freeze and hash the exact training order before execution; shuffle once
   deterministically with seed 42, with no replacement or silent exclusions.
3. For a reviewable first main experiment, cap training at **one pass or 5,695
   updates**, whichever occurs first. This is a proposed upper limit, not a
   prediction of stable convergence or completion. Preserve optimizer and
   adapter checkpoints at least every 100 updates, and evaluate the same
   preselected 21 internal-validation loss probes every 100 updates. Select
   the best checkpoint by their token-weighted validation loss, never by
   public-dev performance. Report the limited monitoring sample explicitly.
4. Stop on a non-finite loss, gradient or adapter parameter; input exceeding
   the limit; or failed provenance/integrity check. Also stop if validation
   loss is more than 5% above the best recorded validation loss for three
   consecutive checkpoints. This early-stop threshold is a proposed guard,
   not an empirically validated optimum. Record all stop reasons and keep all
   intermediate artifacts. The 16 GiB MLX allocation threshold is soft;
   retain external elapsed-time, process-tree RSS and system-pressure monitoring.
5. Before running the 210-case comparison, freeze and persist the identical
   base/adapted prompt/chat template, tokenizer, seed 42, greedy temperature
   0, 256-token generation limit, no retries, `single-fence-v1` policy,
   finish-reason treatment, SQLite caps and database hashes. Count all
   prediction failures; report raw-format acceptance, empty matches and the
   database-balanced cohort limitation. Do not substitute gold SQL values.
   The currently registered paired scorer requires per-case finish reasons;
   actual model-generation provenance and matching settings still need a
   run-specific manifest and verification. Public-dev remains frozen.

The sequence-length and short stability gates pass for the stated settings.
One epoch, sustained memory behavior, training duration, model accuracy and
overfitting remain unverified. In particular, the previous 10-update pilot
and 21-case loss monitor cannot prove a generalization gain. Approval should
apply to the concrete bounded proposal only; no main training is launched here.
