# M25 — FunctionGemma interactive Adaptation Lab

**Implemented and verified as a local application. Independent owner evaluation
is awaiting input.** M23 remains the reference; M24 remains unpromoted. No training,
historical holdout generation, framework migration or reminder actions occurred.

Three views provide real serial pretrained/M23/M24 comparison, readable editable
previews, and private blind/exploratory review. Versioned SQLite and atomic JSONL
exports retain immutable command text, original predictions, reference revisions,
alternatives, ambiguity, identities, assessments and separate user edits. Imported
provenance is unverified; agent checks cannot become owner evidence. The 48-input
private queue has 40 new agent-authored inputs/20 contrastive families plus eight
historically exposed M24 owner-pack inputs. No gold answers were supplied with it.

Executed commands, from the canonical Project 01 checkout:

```sh
rtk proxy .m15-validation/venv/bin/python -m pytest tests/test_functiongemma_lab.py tests/test_adaptation_lab.py -q
# 32 passed: 17 M25 CPU checks + 15 historical Lab regression checks.
rtk proxy node --check src/project01/function_lab/lab.js
# Exit 0.
rtk proxy .m15-validation/venv/bin/python scripts/run_functiongemma_lab.py --port 8770 --verification --data-dir runs/functiongemma-lab/verification
# FunctionGemma Lab: http://127.0.0.1:8770
# Agent verification store; not owner evidence.
rtk proxy .m15-validation/venv/bin/python scripts/run_functiongemma_lab.py --port 8770
# Owner store ready; no model is promoted or executed as an action.
```

The browser submitted **five requests and 11 actual predictions**: pretrained 2,
M23 5 and M24 4. This exercised three-, two- and one-model choices; complete creation,
search, removal preview, missing task and unsupported input; all five preview
operations; blind reference-before-inference; explicit semantic equivalence;
post-prediction correction; persistence/reload; and export/import through the UI.
Two independent browser layouts (narrow/default and desktop) were inspected.
The browser console reported no errors. No saved response substituted for inference.

A genuine public-demo disagreement was retained: on “Please draft a reminder for
me on Thursday afternoon.” the base hallucinated `task=draft_reminder`
(`ungrounded_value`); M23 copied `on Thursday afternoon` into both task and time;
M24 requested task clarification. The reviewer recorded the intended clarification
and separate M23 draft correction. These are **agent verification annotations**,
not a human quality result. A separate blind check demonstrated strict failure
versus explicitly credited semantic equivalence for differing time-span boundaries.
The new blind command remains private.

Verified execution identity:

| Asset | Revision / SHA-256 |
| --- | --- |
| `google/functiongemma-270m-it` revision | `39eccb091651513a5dfb56892d3714c1b5b8276c` |
| Original BF16 base weights | `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b` |
| M23 `step-03000/adapters.safetensors` | `ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86` |
| M24 `step-02200/adapters.safetensors` | `0d1a3631ce88db7465991061a304beed0139060ea4ce3c2c70c6d647937667a9` |
| Five-tool developer/prompt/decoding contract digest | `a3d214dcb8adc390c5c9804bb0fc8e395b9e3ffee6a241758a6fe5c020d5b6ac` |
| Private five-review JSONL export | `de34e5acc93bf904558a60ee4c6c24a4e57256b04e95ccd979d6cde4c343de6c` |

Every actual adapter load verified 84 tensors; all 11 conditions recorded the pinned
revision, adapter identity, original decoding and actual prompt-token digest. Prompt
digests matched within comparisons, and recorded process start/finish times prove
sequential execution. The four original inference-source digests, base and both
adapters were rechecked unchanged. Frozen inference sources were not edited.

All 11 resource supervisors exited zero without stop/error. Maximum measured MLX
allocation was **775,667,958 bytes (0.722 GiB)**; maximum sampled process-tree RSS was
**1,378,353,152 bytes (1.284 GiB)**. RSS sampling is approximate. Loading took
**2.560–3.329 s**, median **2.653 s**; generation took **0.139–0.463 s**, median
**0.232 s**. Whole supervised condition time was **6.210–6.267 s**, median **6.222 s**;
the existing supervisor's sampling/finalization adds overhead. Generation latency
alone is not end-to-end latency. These small verification measurements are not a
throughput benchmark.

Restart verification preserved five records, two references, three agent judgments,
11 predictions and one separate correction. Reimporting the same JSONL returned
**0 added / 5 already present**. CPU checks independently exercised new-store imports,
conflict rollback, malformed versions, unresolved references, prior exposure,
reference history, failed-attempt denominators, resource-stop preservation,
cross-instance locking, Host/Origin restrictions and log privacy. An actual occupied
port launch exited 1 with “Address already in use” and the alternate-port guidance.
Historical MASSIVE `8766/health` remained ready/idle; its interface and source were
preserved, and no historical model generation was run.

Private detailed evidence:

- `runs/functiongemma-m25/plan.json`, `verification-plan.json`, launch/restart records.
- `runs/functiongemma-m25/verification.json`, `browser-verification-before-restart.json`,
  `frozen-identity-verification.json`, owner launch and final completion record.
- `runs/functiongemma-lab/verification/reviews.sqlite3`, its `exports/`, and resource
  telemetry under `runs/functiongemma-lab/runtime/`.
- Normal owner feedback: `runs/functiongemma-lab/private/reviews.sqlite3` and `exports/`.

Raw review records, queue inputs, predictions and models are excluded from public
source. [Aggregate JSON](m25-results.json) includes safe measurements and screenshot
hashes. Actual screenshots are in [the operator guide](../docs/functiongemma-lab.md).
The separate public snapshot uses reviewed source commits and its existing privacy
exporter; final commit/remote/tree evidence is retained privately in completion.json.

**Verified:** the app, pinned real inference, all five previews, annotation ordering,
separate correction, persistence, export/import and historical Lab availability.
**Tested:** 32 focused CPU/regression checks, JavaScript syntax and actual browser
operation. **Not verified:** independent owner reference quality, inter-rater
agreement, real-world reliability or any new quality improvement. There are zero
owner human records. Neither the constructed queue nor these checks establish an
untouched benchmark or operational safety. Alternatives and explicit semantic
assessments do not modify historical strict scoring. Known exposure tracking is
local and text-based, not an exhaustive paraphrase audit.

Stop here. The exact next action is for the owner to operate the Lab and author
blind references or clearly marked exploratory feedback. No M26, training or
external integration is authorized.
