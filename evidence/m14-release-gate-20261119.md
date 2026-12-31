# M14 — focused release-candidate gate

**PASS — the inspected Project 01 evidence supports opening the authorized
final English MASSIVE evaluation after its configuration is frozen.**
This review used existing model-load records, saved predictions, source
code and small offline checks. It started no model process and acquired
or read no official test records.

| Consequential condition | Status | Inspected evidence |
| --- | --- | --- |
| Step 1,440 is the registered winning saved checkpoint and its artifact is intact | Verified | The registered joint-quality ordering reproduced step 1,440 over all six saved checkpoint score records. Adapter and checkpoint-manifest hashes match. |
| Selected adapter has loaded successfully | Verified from executed evidence | The candidate benchmark and separate CLI demo recorded verification of all 112 loaded tensors. Their PIDs were 33586 and 35741, and both referenced the selected adapter hash. The CLI demo returned validated JSON. |
| Reported M13 paired metrics reproduce | Verified | Offline replay of the unchanged scorer reproduced the complete paired-result object, including 139/500 → 227/500 joint matches, 125 corrections, 37 regressions and a +17.60 pp gain with interval +13.20 to +22.00. |
| The 500-case comparison was excluded from gradients and checkpoint selection | Verified | Its IDs have zero overlap with the frozen M12/M13 training and smoke IDs, zero overlap with both milestones' selection probes, and zero overlap with the actual M13 gradient-update IDs. All 500 source partitions are development. The selected checkpoint score comes from the separate 80 probes. |
| Official test was reserved in the inspected development record | Verified within the checkout evidence boundary | The existing raw MASSIVE inventory contained only English train and validation Parquet shards plus metadata. Prepared data contained train, valid, labels and its manifest. Both development freeze manifests record test access as false. Recorded acquisition allowlists and model commands use train/development inputs. No earlier test predictions or model-performance artifact was found in the relevant runs. |
| Repeated slots, no-slot cases, invalid labels and malformed output receive consistent treatment | Verified | Ten targeted evaluator tests passed, including strict malformed/duplicate-key/invalid-label handling, repeated multiset counts, grounding, and diagnostic-only fence handling. An explicit no-slot fixture yielded one accepted joint match with the complete one-case denominator. |
| Base and adapter inference support identical fixed settings | Verified | The M12 base and adapted shared configurations match exactly. M13 retains the same model revision, prompt version, label vocabulary, inference implementation and decoding. The source routes either optional adapter through the same tokenizer and generation functions. All 500 M13 pairs have matching prompt-token vectors. |

The targeted command was

```bash
rtk proxy env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider tests/test_intent_slots.py -k 'repeated or fence or strict_json or semantic'
```

It reported **10 passed, 2 deselected**. No comprehensive historical suite
was rerun. The offline M13 replay used the existing
`scripts/score_massive_m13.py` comparison and the preserved raw prediction
files. It also reproduced intent accuracy 67.60% → 79.20%, slot micro-F1
44.760936% → 61.372549%, multi-slot exact match 15/121 → 48/121 and full
validator acceptance 483/500 → 490/500. All six registered development
targets pass.

The strict metric requires completed bare JSON, the recognized intent,
full validator acceptance, and the exact multiset of named verbatim slot
values. Repeated occurrences retain multiplicity. Invalid or unfinished
responses remain in the case denominator. Unparseable responses contribute
no predicted slots, so their missing reference slots are counted. The
optional diagnostic removes only one complete JSON or untagged fence.
Both M13 outputs are already bare JSON, so its strict and diagnostic
results coincide.

The selected base revision is
`4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e`. Its weights have SHA-256
`4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6`.
Both inference conditions use the existing greedy configuration with
seed 42, temperature 0, maximum 192 new tokens, zero retries and no
truncation. The remaining generation parameters are saved in each
benchmark's `config.json`.

| Artifact | SHA-256 |
| --- | --- |
| M13 step-1,440 adapter | `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90` |
| Step-1,440 checkpoint manifest | `757b89465dfc5f4af66e06f87c50eb1fa786711234e9afe36bccf55a6505971d` |
| M13 paired-result JSON | `191435550ac8a2ef3361ac46a269e476a46029b848cd9fba4f3803f39858c0ca` |
| Inference and primary scoring implementation | `fde5a1ba8b93ada045e81d494b3aee8e9740c3e9f646a96bed21aac01a60e2f1` |

The test-reservation finding covers available Project 01 files, manifests
and recorded execution. It cannot establish unrecorded activity outside
this evidence. Fresh loading is supported by the existing candidate and
demo execution artifacts, and was not repeated for this audit. M13 training
remains interrupted at 1,621 logged updates, with only step 1,440 selected
and saved. The 181 later logged updates are outside the evaluated artifact.
The release gate establishes eligibility for the final comparison.
Held-out quality and serving reliability require the remaining M14
executions.

Evidence is under
`runs/massive-nlu-m13-20261117/`, especially
`selected-checkpoint.json`, `training/checkpoints/step-01440/`,
`reference/`, `candidate/`, `candidate-demo.json`,
`frozen/` and `paired-result.json`. Historical M12 input and load
records are under `runs/massive-nlu-pilot-20261111/`.
