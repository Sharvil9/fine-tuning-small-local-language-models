# M13 — English MASSIVE warm-start protocol

Compare one local QLoRA warm start against immutable M12 step 960. Inspect
only the existing M12 outputs for error analysis. M12 missed 100 and added
100 slot occurrences, including 60 missing and 24 extra in 50 multi-slot
cases. A one-to-one diagnostic identified 15 wrong labels on the exact same
span and nine same-label boundary substitutions. Five of eight cases with
a repeated gold label had an incorrect count for a repeated label.

The freeze contains 2,400 unused training IDs (650 no-slot, 910 single-slot,
840 multi-slot) across all 58 intents and 53 slot types available in the
eligible unused training pool. Excluding the M12 exposures leaves fewer
than the full 60 intents and 55 slot types. M13 reuses zero records. Keep
source partitions and verbatim human spans. Filter the M12 duplicates and
punctuation, case, and whitespace variants before selection. The frozen
500-case comparison samples the remaining development data proportionally
by slot count (151 no-slot, 228 single-slot, 121 multi-slot). It covers
51 reference intents. Use a separate 80-case checkpoint probe set with
23 no-slot, 27 single-slot, and 30 multi-slot examples.
[Freeze manifest](../runs/massive-nlu-m13-20261117/frozen/manifest.json)

Before training, complete and score the fresh step-960 baseline. Preserve
the M12 prompt, tokenizer, generation settings, primary strict scorer, and
optional single-fence diagnostic. Score joint exact match as the exact
intent and multiset of labeled verbatim values with full validator acceptance.
Keep every case in the denominator. Use the same M12 paired bootstrap over
matched cases within reference-intent strata, 10,000 draws, seed 42.
Calculate slot-coverage, repeated-label, and boundary diagnostics separately.

Train a maximum of 2,400 additional Adam updates from M12 adapter weights
with optimizer step zero. Keep the pinned 4-bit Gemma base, the last eight
layers with rank 8, scale 8, dropout 0, batch size 1, learning rate 3e-5,
clipping at 1.0, seed 42, activation checkpointing, and completion masking.
The cap stays 704 tokens. The maximum untruncated train sequence is 680.
The M12 runtime extrapolation is about 3 h 22 min. Extra probe generations
and runtime variance are covered by a 4 h 55 min training watchdog. Keep
the existing 16 GiB peak-MLX and process-tree RSS guards and the watchdog's
5% minimum macOS memory-free indicator.

Evaluate generation and masked loss at update zero and every 240 updates.
Save adapter and Adam state at each 240-update boundary along with the
checkpoint score and hash of the probe prediction artifact. Select among
saved M13 checkpoints by strict joint exact count, then multi-slot joint
exact count, then slot micro-F1, then intent accuracy, then lower loss,
then earliest update. Report the update-zero comparison separately. Review
only the designated probes during training. At or after update 600, stop
when loss is greater than 105% of its previous best at three consecutive
checkpoints or when strict probe joint exact match is at least 10 percentage
points below its previous best at three consecutive checkpoints. Stop on
nonfinite state, truncation, data drift, or watchdog failure.

Fresh-process evaluation of the selected checkpoint uses the frozen 500
paired cases. All six development targets below apply together.

| Target | Threshold |
| --- | ---: |
| Strict joint exact match gain | ≥ 8 pp |
| Paired 95% interval lower endpoint | > 0 pp |
| Multi-slot joint exact gain | ≥ 10 pp |
| Slot micro-F1 gain | ≥ 8 pp |
| Intent accuracy change | ≥ −2 pp |
| Full validator acceptance | ≥ 97% |

The estimate applies to this English development cohort. M13 changes both
training exposure and slot-count distribution, so the comparison cannot
isolate the contribution of multi-slot sampling. The official test remains
reserved. Evaluate one bounded M13 run only.
