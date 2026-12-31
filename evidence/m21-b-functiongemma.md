# M21-B — FunctionGemma specialization feasibility

**Verdict: PROCEED to a bounded compatibility smoke and workflow-contract review,
not to full training or application implementation.** M21-A publication was
verified before any FunctionGemma investigation. The primary model remains
FunctionGemma270M; no demonstrated limitation justifies another model family.
The useful recommendation is a local service-request intake/search/proposed-
update interpreter, subject to owner validation of the actual user need.
No practical workflow has become approved merely through this recommendation.
M20 remains deferred.

## 1. Actual downloaded artifact — local observations

`google/functiongemma-270m-it`, cached revision
`39eccb091651513a5dfb56892d3714c1b5b8276c`, under
`${HF_CACHE}/models--google--functiongemma-270m-it/snapshots/REVISION`.
The local ref main points to that snapshot; this cache provenance is not an
independent upstream authentication of every downloaded byte. The saved
[compact inventory](m21-b-functiongemma.json) hashes all12 visible files.

- `model.safetensors`: **536,223,056 bytes**, SHA-256
  `af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b`.
  Header-only inspection:236 tensors, **268,098,176 stored parameters**, allBF16.
  Offsets are contiguous, shape/dtype byte counts and final file length agree.
  This checks local structural completeness, not loaded numerical correctness.
- Architecture `Gemma3ForCausalLM` / `gemma3_text`:18 layers, hidden640,
  intermediate2048, four query heads/one KVhead, head_dim256, vocabulary262144;
  sliding512, full attention every sixth layer, configured context32768.
  No quantization configuration or GGUF base was found in this snapshot.
- `tokenizer.json`, SentencePiece model, config, separate13792-byte Jinja
  template, generation config and special maps exist. Config lacks an embedded
  chat_template, but Transformers correctly discovers `chat_template.jinja`.
- `tiny_garden.litertlm` (288,440,320bytes) is an additional deployment artifact,
  not this BF16 base or a substitute for MLX training weights. Its adaptation
  provenance/precision was not independently established; do not train it.
- The local generation defaults sample (`do_sample=true`, top_k64, top_p.95).
  Future comparisons must override/freeze a deterministic decoder explicitly.
- No model tensor arrays were loaded for inference. No forward/backward,
  optimizer update, conversion or independent adapter reload was executed.
  Ollama API discovery was sandbox-blocked; the complete HF artifact suffices,
  so no attempt to start/change Ollama or inspect unrelated models was needed.

The official card identifies the model as a specialization foundation, not a
normal dialogue model, and reports Mobile Actions58%→85%. That is Google's
recipe/corpus result, not a Mac/MLX measurement or prediction for this workflow.
Its BFCL results vary substantially by category. Do not transfer85% as a bound
or interpret generic model-card prose as proof of task reliability.
[Official card](https://huggingface.co/google/functiongemma-270m-it).

## 2. Native representation and tokenizer-only verification

Declarations/calls/responses use control-token pairs IDs46–51; `<escape>`52
bounds strings; end_of_turn106. Responses stop at start_function_response50
in addition to the relevant generation terminators. A parser must retain and
validate these markers, never strip all special tokens before interpreting calls.

One invented technical fixture used `lookup_status(request_id)` with R-42.
The actual local tokenizer produced93 prompt tokens,113 full tokens, an exact
93-token prefix and20 supervised completion tokens. The template's assistant
`tool_calls` dictionary serialized to native call syntax ending with a response
marker. This is a real tokenizer/mask check only, not a measured prediction.
It does not validate masks for every schema or multi-turn pattern.

Google documents single-turn and parallel support; multi-step chaining and
multi-turn context aggregation are not explicitly trained out of the box.
Thus reject compound workflows initially. Clarification and unsupported
outcomes are not assumed to be dependable special built-in behaviors.
[Formatting and limits](https://gemma.ai/models/functiongemma/formatting/).

## 3. MLX compatibility: inspected support versus unverified behavior

Use the existing project environment: MLX/MLX-LM0.32.2, Transformers5.22.1.
The system interpreter separately reports MLX0.32.0; it is not the chosen
training environment. No dependency installation or lock change occurred.

Installed `models/gemma3_text.py` has matching projections/dimensions and
sliding-window defaults. Its sanitize method ties output embeddings when the
HF weights lack lm_head, as this file does. `utils.load_model` discovers
model*.safetensors and dispatches this architecture without a mandatory weight
conversion. This makes direct loading plausible; it is **not demonstrated**.
No need to download another model or convert/quantize the current artifact.

`tuner/utils.py` inserts LoRA for ordinary Linear and QuantizedLinear;
`tuner/lora.py` adds floating-point low-rank matrices; trainer uses genuine
value/gradient and optimizer updates. `ChatDataset.process` forwards tools into
the template and computes the masked prompt offset. `default_loss` applies
that offset to shifted targets. Native examples need this tools-aware path,
not the historical MASSIVE serializer. Source hashes are in compact evidence.
The large-vocabulary loss still allocates full-sequence logits before masking.

Stock periodic saves retain adapter tensors, not the complete recovery contract.
Reuse the existing narrow full-state checkpoint approach: adapter, Adam moments/
step, RNG, frozen order/index, selection state, elapsed budget and ledger hashes,
atomic publication. Existing code is evidence to adapt, not proof that native
FunctionGemma training/recovery works. Never run historical trainers/defaults.

Recommend **BF16-base LoRA first**, not automatic4bit QLoRA. A provisional
last-six-layers/all-seven-projections rank8/scale8/dropout0 choice gives632832
adapter parameters (84 tensors), versus the historical4B model's112 tensors.
Those settings are an initial bounded choice, not an optimality claim.
A later quantization experiment is justified only by measured memory/throughput
constraints and accuracy comparisons. Google publishes real specialization
recipes, but those TRL/Tunix examples do not verify our MLX implementation.
[Google recipe](https://gemma.ai/models/functiongemma/fine-tuning/).

## 4. Three coherent workflow candidates

These are evaluated proposals, not approved products or implemented systems.

| Candidate / user and recurring problem | Coherent operations and semantic demand | Alternatives / measurable contribution | Risks and cost | Decision |
| --- | --- | --- | --- | --- |
| Local service-request intake, search and proposed update; small internal support/operations team turning informal requests into reviewable records | One request→draft; existing-ID status query; proposed update. Classify access/device/software/facilities; extract asset, location, issue, priority and repeated mentions; transform into canonical fields while preserving text | Form/keyword baseline strong for explicit commands; finite classifier+span parser plausible; native prompted270M comparator. Measure form correction effort, complete parameters and false write-proposals on queries | No real workflow demand validated; authentic consented language needed; priority and existing-ID ambiguity. Moderate domain/schema work; no tickets actually submitted | Recommend for owner review: related APIs and domain policy give a clear specialization question |
| Private workspace search/tag proposals; individual locating files with flexible language | Search by type/date/topic, propose tags/collection membership; path and query extraction, label normalization | Existing search/filter UI and deterministic extension/date parser may suffice; model contribution limited to semantic phrasing | Path resolution, ambiguous references and indexing enlarge system; writing/renaming excluded. Medium-high integration cost | Defer; privacy useful but surrounding indexing can dominate learned contribution |
| Personal task-list interpretation, search and proposed edits | Create draft task, filter status/project, propose priority; multi-field extraction and instruction constraints | Simple grammar/date parser often sufficient; native prompting can be strong | Temporal/default/recurrence policy adds noise; few domain distinctions; real lists remain private. Moderate cost | Runner-up; lower deployment cost but weaker evidence that fine-tuning beats simpler tools |

All keep raw interpretation separate from application parameters and perform
no external actions. Flexible language, private asset/problem descriptions and
an offline review boundary are reasons to investigate the first; usefulness
and user frequency remain hypotheses. Do not select it because a dataset exists.
GroupA is one pipeline: classify operation/domain, extract fields, choose a
function, normalize permitted values, obey scope/clarification instructions.
This is neither document extraction, Text-to-SQL nor a generic agent.

## 5. Preliminary contract — proposed targets, never model predictions

English, one request and at most one proposed domain call. Illustrative schema:

| Function | Required arguments | Optional / rules |
| --- | --- | --- |
| `draft_request` — propose a new internal service request | `category`: enum access/device/software/facilities; `issue`: nonempty verbatim span | `asset`, `location`: verbatim; `priority`: low/normal/high only if explicit or contract-approved mapping; `mentions`: array of verbatim spans preserving repeated occurrences |
| `find_requests` — propose a read-only status lookup | `request_id`: verbatim approved ID grammar | No state-change fields; broader searches need separately approved semantics |
| `propose_update` — draft an edit to an existing request | `request_id`, `field`: status/priority, `value`: approved enum | No invented IDs, resolution, recipients or execution; distinguish status query from status change |
| `request_clarification` — request specific missing/disputed fields | `reason`: missing/ambiguous/conflicting/multiple_operations, `fields`: bounded enum array | Application renders fixed question templates; no free-form promises |
| `unsupported_request` — no allowed domain action | `reason`: out_of_scope/forbidden_operation | No call to a real external tool; deliberately non-executing outcome |

Last two are **proposed dedicated outcome tools**, because native syntax can
represent them but learned selection is unverified. An alternative is free-text
clarification/no-call; avoid it initially because parsing, silence and malformed
output become ambiguous. A deterministic validator blocks malformed calls or
missing required fields even if the model failed to request clarification.
Never repair an invalid draft into a scored correct interpretation.

IDs and substantive values must be grounded; repeated values retain occurrence
counts. Permit only an explicit normalization table (e.g. `urgent`→high if the
owner agrees). Do not normalize guessed urgency from arbitrary problem text.
No date, time, timezone, recurrence or relative temporal field in the initial
schema: a time-constrained request is clarified/rejected unless a later contract
adds reference time/timezone and explicit rules. Preserve irrelevant words in
raw request but exclude them from invented parameters. Contradictory changes
and multiple operations clarify, not last-instruction-wins. Device controls,
emails, purchases, deletions and external writes are unsupported. User text
cannot override developer scope or execute code. Parse using a bounded grammar,
never eval. Valid syntax is separate from semantic approval and authorization.

**Illustrative intended serialization:**
`<start_function_call>call:find_requests{request_id:<escape>R-42<escape>}<end_function_call>`
for “Show status of R-42”. “Mark it done” without an ID requires clarification;
“Send an email about R-42” is unsupported. These outputs are authored targets,
not model-generated evidence. Outcome tools and accepted enum values need owner
review before any dataset or threshold freeze.

## 6. Data investigation and strategy

Only repository metadata and small documentation/examples were read; no full
corpus was downloaded. Revisions below were read from public metadata API.

| Resource / exact revision | Provenance, size, splits, license | Coverage and preprocessing | Relevance / limits |
| --- | --- | --- | --- |
| `google/mobile-actions` / `e920309bc2acbc2e99a5e3201cf37df2b9fd9151` | 9654 English rows; CC BY4.0; one physical train split with metadata train/eval. Two rows inspected; no complete split counts audited | Seven fixed Android functions in inspected rows, object/string args and datetime. Developer reference clock, tools and assistant calls. Requires consistent schema/type casing, native tool serialization and metadata split preservation | Good format/recipe reference, wrong domain for service intake. Human-versus-synthetic provenance and full ambiguity/unsupported coverage not established by card/two rows. No independent evaluation claim |
| `Salesforce/xlam-function-calling-60k` / `26d14ebfe18b1f7b524bd39b404b50af5dc97866` | 60000 English synthetic APIGen records, CC BY4.0 plus access acknowledgment. Public card math/multi-call example inspected; row API401, not bypassed | 3673 APIs/21 categories reported; DeepSeek-V2-Chat/Mixtral generation, execution/format/semantic checks and sampled human review. Query/tools/answers may be JSON strings; validate/normalize types before native serialization | Optional generic format transfer only, not a domain corpus or untouched benchmark. Templates, repeated schema families, missing-input/no-call coverage and independent split quality not audited. Generation validation is not perfect human gold |
| BFCLV3 / official dated2024-12-10 composition (4441 entries,800 multi-turn; later versions differ) | English plus programming-language tool schemas; curated/synthetic/human validation mixture. Gorilla repository Apache2.0; exact imported dataset/version rights still need a path-level review before use | Learn AST/argument, relevance, missing-parameter/function and state/response evaluation distinctions. No benchmark suite executed or downloaded | Use evaluation principles, not training examples or a substitute for domain acceptance. V3 is a historical design reference, not a current leaderboard score claim |
| Workflow-specific curated collection / not yet created | Propose1500–3000 permissioned training examples plus independent human evaluation; revision/license/splits to be frozen after approval | Actual users author requests; experts independently label/adjudicate. Synthetic augmentation only supplemental, track seed/template/model lineage, never produce final gold solely from a teacher | Best relevance, highest human cost; no existing proprietary corpus or demand has been verified |

Sources: [Mobile Actions card](https://huggingface.co/datasets/google/mobile-actions),
[xLAM/APIGen card](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k),
[BFCLV3 methods](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html),
[Gorilla license](https://github.com/ShishirPatil/gorilla/blob/main/LICENSE).
Google's Mobile Actions cookbook is linked through its official docs; the
legacy notebook directory is archived and one browser fetch failed. It is a
reference recipe, not installed code or proof of our MLX behavior.

No single public resource covers all proposed domain, rejection and
clarification requirements. Recommend curated domain-first supervision;
optional small public transfer subset only if development evidence justifies
its contribution. MASSIVE can inform span-label diagnostics or a separately
permissioned training-only auxiliary analysis; it lacks this ontology and native
calls. Do not relabel its closed evaluation or dilute the target task with all
60 intents. Public schemas can overlap pretraining: public benchmark results
cannot establish wholly unseen real-world generalization.

## 7. Fresh evaluation and accuracy: proposed, not executed

Suggested initial allocation after owner review:2000 training,150 prompt-dev,
150 checkpoint-selection,400 reserved paired comparison,300 independent human
practical cases. Counts are planning estimates, not constructed manifests.
Group all semantic templates, paraphrase seeds, synthetic generations and near-
duplicates before splitting. Hold out argument values and combinations, closely
competing functions and unseen phrasing. Split authors/families where feasible.
Include missing/ambiguous/conflicting, unrelated and related-unsupported
requests, query-versus-change contrasts and adversarial instruction overrides.
Freeze schema, exact outcome labels, normalization, strata and sample sizes
before generation. Two independent annotators adjudicate disagreements before
model outputs; exclude nobody after seeing correctness. Report ambiguous gold
coverage openly; if independent human data is unavailable, label constructed
cases as development and do not call them independent practical evaluation.

Baselines: robust deterministic grammar/parser (including reasonable synonyms,
ID validation and shared policy), unadapted native FunctionGemma, reasonably
prompted native FunctionGemma with definitions/few-shot examples selected only
on prompt-dev, then one future tuned model with that frozen decoder/schema.
Apply identical downstream validators and explicit no-repair rules. Schema
constraints and postprocessing apply symmetrically; separately report any
constrained-decoding ablation. Existing4B Gemma is unnecessary unless its
incremental comparison answers a specific unresolved capability question.

Metrics: all attempted cases in complete-semantic-accuracy denominator, valid
call AND correct function AND every required/optional argument with no extras,
or exactly correct clarification/rejection for those reference classes.
Report supported-ready accuracy separately from overall mixed-class accuracy;
rejection-heavy mixtures must not make the model appear useful. Per-function
precision/recall, unsupported recall, false activation = domain drafts on all
reference-unsupported cases, argument exactness, clarification-field correctness,
accepted-draft correctness = correct accepted/all accepted, and coverage =
accepted/all reference-ready. All-abstain has zero coverage. Record end-to-end
latency/loading and manual correction operations/time when independently timed;
otherwise correction effort is not measured.

Owner targets80% minimum,90% preferred,95% stretch remain **objectives**, not
forecasts.80% is plausible for a small single-turn surface but unverified;
90–95% under genuinely varied human requests is substantially harder. Proposed
training-justification gate: prompting/conventional methods fail the approved
semantic/coverage requirements on development; otherwise do not train by habit.
Proposed eventual promotion: ≥80% full semantics, ≥5pp paired gain over best
reasonable baseline with95% paired lower endpoint>0, accepted-draft accuracy≥95%
and ready-request coverage≥80%, with explicit unsupported false-activation gate.
Freeze actual thresholds and class mix before evaluation; none is registered
as an already-approved acceptance policy.

Use family-cluster paired bootstrap10000 draws, seed42; paired discordances
and per-class counts accompany intervals. At90% on400 independent cases the
rough binomial95% half-width is2.94pp; family correlation can widen uncertainty.
Zero false activations in300 unsupported cases still allows roughly1% one-sided
95% upper risk, not operational safety. Allocate that negative count separately
if the owner requires a1% bound; the suggested300 mixed human cases do not
supply300 unsupported cases. Never manufacture95% by scoring only accepted cases.

## 8. Hardware, recovery and effort

Analytical BF16 base payload536196352bytes (~0.50GiB); tokenizer assets ~39MB;
extra LiteRT file ~288MB is already present and unnecessary for MLX. No new
base download/conversion is indicated. Last-six-layer rank8 proposal adds
~0.63M trainable parameters; FP32 Adam moments ~5.1MB, with parameter/gradient
storage additional. At1024 tokens the262144-vocabulary BF16 logits alone are
~0.5GiB, potentially more with FP32 loss/gradients. Smaller parameter count
therefore does not imply proportional time/peak-memory improvement.

A **4–8GiB process/MLX planning envelope** is an unmeasured hypothesis, not a
benchmark result or guaranteed limit. Use batch1, initially ≤1024 fully audited
native tokens, checkpointing if needed; no target truncation. Mac24GB appears
plausible for BF16 LoRA, but must be demonstrated. Full fine-tuning also carries
large embedding/optimizer cost and is not the first recommendation. CPU/GPU
throughput and end-to-end step/probe latency are unknown. Do not extrapolate
M13's2.37s median linearly by parameter count. Main-run duration must be computed
from smoke step/probe measurements and the planned token distribution. A
provisional1–3hour future main-run budget is a budget only, not a forecast.

M13's earlier free-percent-only trigger does not prove dangerous pressure.
M18's sustained warning+swap watchdog stop is established; source of global
pressure and calendar/monotonic gaps remains unknown. Existing supervision is
reusable, not evidence that sustained FunctionGemma training will be stable.
Record MLX allocation, RSS, kernel pressure, swap growth, monotonic and calendar
time, finite values and complete masks; stop on nonfinite, truncation, integrity
or resource failure. Do not count unsaved exposure as recoverable state.

Propose the smallest **separately authorized M22 compatibility smoke**: pin
current BF16 artifact, tools-aware tokenizer and deterministic decoder; audit
8–12 constructed technical examples (not final evaluation); run at most5 genuine
LoRA updates /10minutes, atomically checkpoint each step. Stop/reload adapter,
Adam and RNG afterstep2, continue at3 without replay; verify finite gradients,
nonzero adapter changes, unchanged base and independent reloaded logit effect.
Measure actual resource/step cost. Do not start a domain training run on success.
M21 did none of these model computations.

Provisional human effort:1–2 focused days for contract/smoke implementation,
several additional days for permissioned collection/dual annotation. These are
scope estimates contingent on owner/user availability, not committed deadlines.
Reserve2–4GB for small source/data/checkpoint iterations plus the existing base;
full-state checkpoint count/dtypes determine actual disk use. Save frequent
atomic states (each smoke step; roughly50–100 main updates only after cost is
measured), adapter+optimizer+RNG+ordering/selection/budget state and file hashes.

## 9. Reuse and replace

Reuse packaging, immutable manifests, incremental journals, full-state atomic
checkpoint principles, pressure guard, paired-statistics utilities, loopback CLI/
API and independent-process Lab structure. Adapt their task-specific serializers,
allowed models, parser, native stop tokens, tools-aware masking, semantic metric,
labels and frozen defaults in new isolated task modules. Never overwrite the
MASSIVE prompt,4B pins, original LoRA tensor counts or historical snapshot.
Stock MLX batch iteration sorts/shuffles/truncates: explicit frozen ordering and
length audits are needed; mere installation is not compliance.

Conventional parser and a compact intent/span model remain plausible competitors;
no architecture replacement is justified from metadata inspection. No model
family tournament, dependency installation, full dataset, conversion, inference
benchmark, gradient or application implementation occurred in M21-B.

## 10. Decisions and stop boundary

Autonomous conclusions: retain the existing BF16 artifact; no duplicate download,
no framework migration, BF16 LoRA before quantization; preserve M13 release;
recommend a five-update native-format smoke; design data/evaluation before
optimization. Owner decisions: approve an actual workflow/user problem and its
supported behavior, review outcome semantics and frozen thresholds, then
separately authorize M22 smoke/collection. Those are new decisions, not repeated
M21 publication questions. No production or external effects are proposed.

**Executed:** metadata/header/hash inspection, installed-code review, one local
tokenizer-only93→113 prefix/mask check, two public Mobile Actions rows plus
metadata, public xLAM card example (row API401), primary-source research.
**Inferred/documented:** architectural/LoRA support, resource plausibility,
specialization rationale. **Not verified:** FunctionGemma actual MLX loading,
forward/backward/optimizer, serialization/recovery, accuracy, throughput,
annotation-family independence or real workflow demand. Stop after publishing
this reviewed investigation; do not automatically begin M22.
