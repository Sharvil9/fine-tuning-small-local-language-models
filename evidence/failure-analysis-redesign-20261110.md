# Project 01 M10 — Text-to-SQL failure analysis and experiment redesign

## 1. Executive findings

**CORRECT.** The adapter learned the requested output form: bare validated SQL
rose from **1/210 to 209/210**. The registered scorer already accepts a
single SQL fence, so that change cannot improve the primary score by itself.
The 49 correctness flips all involved changes to the SQL body. The adapter
gained **12 net matches on references without an explicit JOIN** and lost
**13 on references with one**. It removed unnecessary relations in some cases
and dropped or misbound required relationships in others. The resulting
execution comparison is **120/210 vs 119/210**, with uncertainty spanning a
meaningful gain and loss.

The proposed next experiment is a fixed-checkpoint, inference-only prompt
comparison. It tests whether one explicit schema-binding instruction reduces
relationship and scope errors. It requires no continuation or retraining.

## 2. Verified experiment context

Used the verified findings in the independent engineering review and checked
the inputs needed here. No live Project 01 training or inference process was
found. Both raw prediction files, paired score, prompt manifest, shared
configuration, frozen cohort, internal validation, gold audit, training input
and selected checkpoint matched their recorded hashes. All 21 database
snapshots matched. The configured normalizer, validator, SQL worker, schema
serializer and scorer matched their run digests. Both prediction streams
matched the exact 210 case/database pairs, original prepared gold references,
and prompt token vectors. All outputs finished with `stop`. Both runs used
temperature 0, seed 42, 256 new tokens, no retries and the same schema-only
prompt and SQLite caps. There was no gold-value substitution.

Gemma revision `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e` and step
**1,100** adapter identity agree across the run and checkpoint records. The
later interruption left **2,283** recorded updates and no completed pass.
Only the first **1,100** updates informed the adapter under analysis.
Checkpoint-load and optimizer provenance are documented in the prior audit.

| Input or output | SHA-256 |
|---|---|
| `runs/base-cohort-210-20261109/predictions.jsonl` | `42df528a2c15e8ebc0a6bc224868cf8a5ad4180f01f99ec9819f9beb8e644214` |
| `runs/paired-cohort-210-20261110/predictions.jsonl` | `cd8af7d3f6c61ab40ff351ce5ecaa5baddd59641d340dbe76cbc8afbb030c863` |
| `runs/paired-cohort-210-20261110/paired_score.json` | `1a289e3c57d9afbd3021d0c1a7544bb5298c4eb25abc616765ce2e9ed58b72d7` |
| `evidence/internal-val-stratified-210-v1.json` | `84ba4aabeb42157e7b51bf417f5e0e7bc28a308cc3695d5b02cbeef655bd6ff5` |
| `evidence/gold-validation-uniform-20261106.json` | `1d75a774055f25d5713f075e03def44521a10ca1752a9518c2e0cca72b914cf2` |
| `data/processed/spider-v1/training/train.jsonl` | `b8c45efc0d5e1f3e244ec52c672bde0870c64d2863b6e3222d3f4132e339e755` |
| `runs/main-training-resume-20261110/checkpoints/step-01100/adapters.safetensors` | `0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93` |
| `evidence/failure-analysis-cases-20261110.json` | `aa353083fab1b5096a593efcb729e9751b5d1742277f07c98214a83460b85b1a` |

## 3. Paired outcome transition matrix

| Base | Adapter correct | Adapter incorrect |
|---|---:|---:|
| Correct | 95 preserved successes | 25 regressions |
| Incorrect | 24 corrections | 66 persistent failures |

| Registered metric | Base | Adapter |
|---|---:|---:|
| Raw-format acceptance | 1/210 | 209/210 |
| Normalized SQL-validator acceptance | 209/210 | 209/210 |
| Completed SQL executions within caps | 185/210 | 180/210 |
| SQLite execution errors | 23 | 29 |
| Invalid SQL | 1 | 1 |
| Result-cap truncations | 1 | 0 |
| Wrong result after completed execution | 65 | 61 |
| Execution accuracy, all cases | 120/210 (57.14%) | 119/210 (56.67%) |
| Empty-result matches | 12 | 12 |

Re-ran the registered `normalize_prediction` on all 420 saved outputs,
with identical acceptance flags to the original scores. Under
`single-fence-v1` a complete bare query or one complete permitted fence can
reach validation. Commentary, nested fences, comments and multiple statements
are rejected. Parsing and the safety check do not bind columns to the schema.
An accepted query can still fail SQLite or return a wrong result. SQLite
replay of all **49 flips** reproduced their saved outcomes, using the same
read-only worker, caps, gold ordering rule and row comparator. The previously
independently reproduced all-cohort score and 95% paired database-cluster
interval of **−7.14 to +5.71 pp** remain authoritative.

## 4. All 24 corrections

The suffixes below identify `train_spider.json:<ID>`. The
[case JSON](failure-analysis-cases-20261110.json) includes exact questions,
schema excerpts, gold and original raw SQL, normalized SQL, flags, replay
errors and row counts. A null normalized field means validation rejected the
body. Confidence concerns the observed change and its contribution, not the
model's reasoning. Medium-confidence cases have a snapshot-dependent
success or reference ambiguity.

| ID | Database | Primary mechanism | Confidence | Observed change |
|---|---|---|---|---|
| 4838 | `aircraft` | Aggregation / grouping | HIGH | Both join match winners to pilots under 30. The base ranks individual rounds, whereas the adapter groups by pilot and ranks by win count before LIMIT 1. |
| 6951 | `architecture` | Schema binding | HIGH | Base projects T2.name although its aliases are T1 and T3. Adapter reads mill.name directly and keeps the location exclusion, removing both the invalid binding and unnecessary architect join. |
| 137 | `bike_1` | Schema binding | HIGH | Humidity and visibility are weather columns, absent from status. Adapter switches to weather and counts qualifying rows rather than distinct status times. |
| 147 | `bike_1` | Aggregation / grouping | MEDIUM | The base self-join compares individual pressure readings. Adapter ranks zip groups by average pressure as requested. AVG(zip_code) is a numeric proxy for the group key on this snapshot rather than a direct projection of the code. |
| 176 | `bike_1` | Ordering / top-k | HIGH | Adapter directly orders weather rows by gust speed and limits to three. Base groups by date, adds a self-join and filters by gust values from a subquery, with no final gust ordering. |
| 148 | `bike_1` | Aggregation / grouping | HIGH | Adapter groups weather by zip and ranks AVG(pressure). Base ranks individual pressure rows, answering a different minimum. |
| 1489 | `college_2` | Predicate / literal | HIGH | At least one Biology salary requires the minimum threshold. Base uses MAX and adds teaching/course joins that can discard or multiply instructors; adapter uses MIN and reads instructor alone. |
| 6445 | `cre_Docs_and_Epenses` | Schema binding | HIGH | Documents.Document_ID is out of scope when only Documents_with_Expenses is in FROM. Adapter counts rows of the actual table, matching the gold multiplicity. |
| 6071 | `customers_and_addresses` | Projection | MEDIUM | Base SELECT * includes product_id. Adapter returns product_details only and matches the snapshot despite omitting gold DISTINCT, which could matter with duplicate details. |
| 1497 | `debate` | Schema binding | HIGH | Base uses T1.Party and T1.Age without declaring T1. Adapter orders people by Age and returns Party from the first row as gold does. |
| 4515 | `document_management` | Aggregation / grouping | HIGH | Base filters individual documents by access_count. Adapter groups by document type and applies the threshold to SUM(access_count) in HAVING. |
| 4520 | `document_management` | Set / negation | HIGH | An inner join to sections followed by a NULL section ID filter does not preserve documents without matches. Adapter excludes document codes present in document_sections as the gold query does. |
| 4529 | `document_management` | Predicate / literal | HIGH | Base searches document_structure_description for CV. Adapter searches document_name and drops the structure join, applying the predicate to the requested entity. |
| 1280 | `game_injury` | Schema binding | HIGH | Base references undeclared T1 and joins the injury record ID rather than game_id. Adapter declares aliases and connects game.id to injury_accident.game_id while preserving the player filter. |
| 3861 | `insurance_policies` | Projection | HIGH | Base emits three columns and joins settlements. Adapter selects only the two claim dates from Claims while keeping the above-average claim filter. |
| 2143 | `local_govt_in_alabama` | Ordering / top-k | MEDIUM | Adapter adds the missing alphabetical ORDER BY. It also adds DISTINCT absent from gold; the matching snapshot does not establish equivalence if service type codes repeat. |
| 2147 | `local_govt_in_alabama` | SQL syntax | MEDIUM | Base fenced body contains malformed SELECT COUNT * FROM Events and references an unjoined participant bridge. Adapter is executable but ranks event counts, omitting participant relations in gold. The returned service matches this snapshot; the counting objective differs. |
| 2149 | `local_govt_in_alabama` | Set / negation | HIGH | Base returns events containing the named participant. Adapter applies NOT IN to the corresponding event IDs, matching the intended exclusion on this snapshot and the gold EXCEPT result. |
| 2658 | `local_govt_mdm` | Set / negation | MEDIUM | Base joins Council_Tax then excludes IDs already in that same table. Adapter matches gold by subtracting Parking_Fines IDs. The question says parking taxes, so the verified correction is against the recorded reference. |
| 5261 | `music_2` | Schema binding | HIGH | Type belongs to Vocals, not Band. Adapter fixes the binding and groups by vocal Type rather than bandmate. It executes and returns the same empty result as gold, leaving positive-result behavior untested here. |
| 5527 | `products_gen_characteristics` | Duplicate handling | HIGH | Adapter adds DISTINCT to characteristic_name as requested and as gold does. The base returns repeated names. |
| 4031 | `student_1` | Projection | HIGH | Base projects teachers.LastName through a classroom join. Adapter returns list.LastName for students in classroom 111, matching the requested entity. |
| 4077 | `student_1` | Join / relationship path | MEDIUM | Adapter links students and teachers on classroom instead of surname. Its exclusion tests FirstName twice, lacks DISTINCT and differs from gold EXCEPT. The registered result matches, but the residual predicate is not generally equivalent. |
| 5375 | `tracking_software_problems` | Schema binding | HIGH | date_problem_reported belongs to Problems, not Problem_Log. Adapter applies the date filter directly on Problems and removes the unnecessary join. |

**Example — correction 137.** The question asks for days with humidity above
50 and visibility above 8. Both columns are in `weather`. The base uses
`FROM status WHERE mean_humidity > 50 AND mean_visibility_miles > 8`, which
SQLite rejects. The adapter uses the same thresholds on `weather` and
counts its qualifying rows. This is a schema-binding repair.

## 5. All 25 regressions

| ID | Database | Primary mechanism | Confidence | Observed change |
|---|---|---|---|---|
| 4831 | `aircraft` | Schema binding | HIGH | The adapter inserts Aircraft_aircraft, absent from the schema. SQLite rejects the query before the otherwise retained anti-membership can return the empty gold result. |
| 6952 | `architecture` | Join / relationship path | HIGH | Base obtains nationality from architect through a subquery on mill.architect_id. Adapter removes that relationship and refers to undeclared T1.nationality; nationality belongs to architect, not mill. |
| 210 | `bike_1` | Set / negation | HIGH | Base constrains both ends of each trip then counts. Adapter INTERSECTs two scalar counts of separate trip populations, which tests equality of counts rather than intersecting qualifying trips. |
| 1408 | `college_2` | Aggregation / grouping | HIGH | Adapter ranks department rows with a bare ORDER BY count(*) and no grouping or aggregate select. SQLite rejects it. Base groups joined student rows by department; gold obtains the population directly from student. |
| 6130 | `customers_and_addresses` | Aggregation / grouping | HIGH | Adapter drops order_items and the per-product grouping, then uses an invalid bare ORDER BY count(*). Base counts joined order items per product. |
| 1504 | `debate` | Schema binding | HIGH | Adapter uses debate_people as T1 and projects/groups T1.Name; Name belongs to people T2. Base binds Name to people and groups affirmative appearances by person ID. |
| 1505 | `debate` | Aggregation / grouping | HIGH | Base groups negative appearances by person and applies HAVING COUNT(*) >= 2. Adapter compares the Negative person ID with 2 and drops the frequency threshold. |
| 4523 | `document_management` | Join / relationship path | HIGH | Adapter removes Functional_Areas and compares the bridge code to the display label Acknowledgement. Base joins the lookup and tests functional_area_description before averaging access_count. |
| 1292 | `game_injury` | Schema binding | HIGH | Adapter uses injury_accident.Date and stadium.Player via T1 and T3, although Date belongs to game and Player to injury_accident. SQLite first rejects T1.Date; the stadium join is unnecessary. |
| 1282 | `game_injury` | Join / relationship path | HIGH | Adapter skips game and joins stadium directly to nonexistent injury_accident.stadium_id. The schema and base/gold path link injury_accident.game_id to game.id then game.stadium_id to stadium.id. |
| 3924 | `hospital_1` | Schema binding | HIGH | Adapter sorts by Stay.Stay, absent from Stay, and adds Undergoes, which could omit stays without procedures. Base uses StayStart and returns the patient of room 111. |
| 3914 | `hospital_1` | Predicate / literal | HIGH | Adapter preserves the physician–affiliation–department path but drops PrimaryAffiliation, adding secondary affiliations. |
| 3865 | `insurance_policies` | Join / relationship path | HIGH | Adapter matches settlement claim_id against Claims.policy_id instead of Claims.claim_id and reverses output columns. Either change can spoil the comparison. |
| 2140 | `local_govt_in_alabama` | Schema binding | HIGH | Adapter joins both tables but T1 points to Participants_in_Events, which lacks participant_type_code. Base projects that code from Participants. |
| 2648 | `local_govt_mdm` | Join / relationship path | HIGH | Adapter drops CMI_Cross_References and reads master_customer_id from Business_Rates, where it does not exist. Base links rates to CMI records and projects the requested customer ID despite the clipped question. |
| 318 | `product_catalog` | Join / relationship path | HIGH | Adapter joins catalog_entry_id to catalog_id before ranking, restricting the candidate rows differently from gold. The base also joins Catalogs, via catalog_level_number, but its max-price filter returns the gold result on this snapshot. |
| 322 | `product_catalog` | Predicate / literal | HIGH | Base uses IS NOT NULL. Adapter uses != NULL, which evaluates to UNKNOWN for every row in SQLite. AVG and MIN both return NULL over the resulting empty input. |
| 333 | `product_catalog` | Join / relationship path | HIGH | Adapter drops the attribute-value table and substitutes attribute_data_type and attribute_id tests for attribute_value = 0. Base uses the attribute_id relationship and tests the value on the related row. |
| 321 | `product_catalog` | Predicate / literal | HIGH | Same SQL mechanism as case 322 on the same database. The adapter's != NULL predicate discards all rows; the base's IS NOT NULL allows non-null prices to contribute to AVG/MIN. |
| 5551 | `products_gen_characteristics` | Join / relationship path | HIGH | Base resolves the label white via Ref_Colors.color_description. Adapter drops the lookup and compares the label to Products.color_code, a different field. |
| 5588 | `products_gen_characteristics` | Schema binding | HIGH | Adapter reads unit_of_measure from Ref_Colors rather than Ref_Product_Categories and loses the white filter. Base resolves color via its lookup and tests unit through the category table. |
| 5552 | `products_gen_characteristics` | Join / relationship path | HIGH | Adapter adds Product_Characteristics and Characteristics joins that are unrelated to the yellow filter or output. This changes which products appear or their multiplicity; base uses only the color lookup. |
| 4079 | `student_1` | Predicate / literal | HIGH | Base retains classroom linkage and an exclusion that matches this snapshot. Adapter joins surnames and tests equality to the entire teacher name in FirstName, reversing the exclusion and changing the relationship. |
| 5392 | `tracking_software_problems` | Projection | HIGH | Adapter ranks counts by product_id but emits ID and count instead of product_name. Base joins Product to return the requested name. |
| 5366 | `tracking_software_problems` | Aggregation / grouping | HIGH | Adapter groups by individual problem_id and outputs that ID rather than a count. Base groups problems by product and returns the count and name. |

**Example — regression 1282.** The requested stadium ranks by injuries.
The base joins `stadium.id = game.stadium_id`, then
`game.id = injury_accident.game_id`. The adapter drops `game` and uses
`stadium.id = injury_accident.stadium_id`. SQLite reports that the latter
column does not exist. The shorter query loses the required relationship.

**Example — regressions 321 and 322.** The base checks
`price_in_euros IS NOT NULL`. The adapter uses
`price_in_euros != null`. Replay returns the correct average/minimum
`(492.86333333333334, 159.84)` for the base and `(NULL, NULL)` for the
adapter. These are two similar prompts on one database with one mechanism.

## 6. Empty-result analysis

All 13 empty gold cases were matched by at least one model. The **11 shared**
matches are `6465, 5253, 5194, 5243, 5252, 5189, 5239, 4063, 4064, 5394, 1643`.
The base's exact 12 are those 11 **plus 4831**. The adapter's exact 12 are
those 11 **plus 5261**. These sets are different. The base-only case is a
regression from an invented table and the adapted-only case is a correction
from a repaired column binding. The latter returns no rows, which limits
what the match says about positive-result vocal-type queries.

Each model gains 12/210 = **5.71 pp** from empty matches. They account for
**10.00%** of base matches and **10.08%** of adapter matches. Removing them
only from the numerator gives **108/210 (51.43%)** and **107/210 (50.95%)**.
Excluding all 13 empty-gold cases from both sides gives **108/197 (54.82%)**
and **107/197 (54.31%)**. Those are supplementary diagnostics. The net
difference remains one fewer adapted match. The nonempty transitions are
23 corrections, 24 regressions, 84 shared successes and 66 shared failures.

## 7. SQL structure and failure categories

| Primary category | Corrections | Regressions |
|---|---:|---:|
| Schema binding | 7 | 6 |
| Aggregation / grouping | 4 | 4 |
| Join / relationship path | 1 | 9 |
| Ordering / top-k | 2 | 0 |
| Set / negation | 3 | 1 |
| Predicate / literal | 2 | 4 |
| Projection | 3 | 1 |
| SQL syntax | 1 | 0 |
| Duplicate handling | 1 | 0 |

Primary labels count each flip once. Secondary mechanisms are stored in the
JSON. **15 of 25 regressions** primarily concern schema binding or a join
path. Eleven regressions turned previously correct SQL into SQLite errors.
The other 14 executed and returned the wrong result. Among corrections, seven
fixed SQLite errors, one fixed a syntax rejection and 16 repaired an executed
mismatch. Across all cases, 19 previously executing queries became SQLite
errors, and 13 went from SQLite error to completed execution. Validator
acceptance alone does not show that schema use improved.

| Gold structure, post-hoc diagnostic | Cases | Base correct | Adapter correct | Corrections / regressions |
|---|---:|---:|---:|---:|
| At least one explicit JOIN AST node | 87 | 47 | 34 | 6 / 19 |
| No explicit JOIN AST node | 123 | 73 | 85 | 18 / 6 |
| JOIN plus aggregate (subset of first row) | 39 | 21 | 13 | 3 / 11 |

The SQLGlot SQLite AST census counts explicit joins, not every possible
relationship expressed through a subquery or set operation. Among 209
validator-accepted queries per side, base/adapted had **107/79** with joins,
**142/100** total join nodes, **28/16** with two or more joins, **44/35**
multi-SELECT without a set operation, **2/9** set-operation queries, and
**95/100** aggregate queries. Among the 208 mutually accepted pairs,
51 had fewer adapter joins, 14 more, and 143 the same count. The count
fell for 11/23 mutually accepted corrections and 8/25 regressions, and
rose for three regressions. The adapter is less join-heavy overall, but
the direction alone is insufficient. Dropping the extraneous structure
join helps 4529. Dropping the color lookup hurts 5551. Adding irrelevant
characteristics joins hurts 5552.

All 210 raw outputs differ. Five mutually accepted pairs have identical
normalized SQL strings and 41 have the same case-normalized SQLite AST
rendering. Rendering equality is a textual structural check, not a general
semantic equivalence test. None of the 49 flips has an identical accepted
body. The structural changes go beyond presentation, with benefits and
costs on different query families.

## 8. Training data and target construction

`src/project01/data.py` produces a single user message with the instruction
to return exactly one bare read-only SQLite query, a full table/column/type
schema, primary and foreign keys, and the natural-language question.
It includes no table contents. Example `train_spider.json:0` asks how many
heads are older than 56 and supervises
`SELECT count(*) FROM head WHERE age  >  56` directly.
All **5,695/5,695** assistant messages equal their prepared gold SQL and
pass the bare-SQL validator. Formatting is consistent at the output boundary.
There is ordinary variation in whitespace, casing, aliases and SQL idiom.

The runner verifies that the untruncated prompt template is an exact prefix
of the full chat and that the audited target span is intact.
MLX-LM `default_loss` shifts token targets by one and masks target positions
before that prefix, supervising the SQL completion and its turn ending.
It computes token cross-entropy against the reference string. There is no
schema-binding check, execution reward or result-equivalence term in the
training loss. The supervised target and evaluation task align at the
input/output interface. The objective rewards matching a particular SQL
string, while evaluation accepts equivalent results under the caps.

| SQLite AST feature, overlapping counts | All train (5,695) | Updates 1–1,100 | 24 correction references | 25 regression references |
|---|---:|---:|---:|---:|
| At least one JOIN | 2,201 | 421 | 6 | 19 |
| At least two JOINs | 617 | 113 | 2 | 5 |
| Aggregate | 2,667 | 516 | 10 | 14 |
| JOIN plus aggregate | 984 | 190 | 3 | 11 |
| WHERE | 2,799 | 528 | 13 | 11 |
| GROUP BY | 1,441 | 281 | 6 | 10 |
| HAVING | 340 | 73 | 1 | 1 |
| DISTINCT | 554 | 112 | 3 | 2 |
| ORDER BY | 1,343 | 254 | 8 | 8 |
| LIMIT | 878 | 174 | 7 | 7 |
| Multiple SELECTs without a set op | 405 | 72 | 3 | 1 |
| Set operation | 410 | 74 | 3 | 0 |
| LIKE | 131 | 28 | 1 | 0 |
| IS / IS NOT AST test | 0 | 0 | 0 | 0 |

The counts include clauses at any depth. Multiple SELECTs without set
operations is a transparent proxy for nesting, not a complexity grade.
Broad join and aggregation examples are present. Join-plus-aggregate occurs
in **17.27%** of the selected checkpoint's training prefix and **44%**
of regression references, versus **12.5%** of correction references.
This suggests a concentration of regressions on harder relational cases.
The full cohort's join-plus-aggregate share is **39/210 (18.57%)**,
near the training prefix share. These counts do not show that particular
schema-linking skills or relationship paths were adequately taught.

The lack of explicit `IS` tests is real, but the gold SQL for 321/322
does not need such a test because AVG and MIN already ignore NULL inputs.
The adapter introduced the bad condition. Those two cases do not justify
a broad data-coverage explanation. Conversely, joins, set operations and
nested SELECTs are present in hundreds of training targets. Their presence
does not establish generalization to unseen schema bindings.

## 9. Dominant failure mechanism

**Demonstrated:** format compliance rose, normalization neutralized the fence
difference in the primary metric, and changes to SQL construction traded
off gains against regressions. Required join paths and identifier binding
are the largest actionable regression group. SQL validity and executability
are distinct gates. Adding or dropping relations can change row membership,
multiplicity or executability even when the query looks simpler.

**Strongly supported hypothesis:** a consistent SQL-only target boundary
provided a simpler learning signal than mapping every novel schema and
question to the right relations. The observed adapter also favors fewer
joins. This is useful when it removes detours, harmful when it removes
relations required for filters, projections or counts. The direction is
supported by actual AST changes and replays, while its optimization cause
is inferred.

**Weak hypotheses:** rare pattern coverage, rank or capacity limits, and
insufficient updates may contribute. The census and one selected checkpoint
do not isolate any of them. Lower checkpoint-selection loss measures closer
reference-token prediction on those probes. It cannot establish higher
execution accuracy. The interruption does not establish that more updates
would fix the regressions.

## 10. Limitations and unresolved questions

This is a post-hoc analysis of correctness flips, so category frequencies
apply to those 49 cases and do not estimate failure prevalence in the
population. Per-case classifications have one primary mechanism with
secondary labels for interacting defects. They describe the SQL and outcome.
Some snapshot matches have residual differences. For example, 2147 ranks
event counts instead of participant counts, 4077 uses a repeated first-name
test instead of the gold exclusion, and 6071 omits DISTINCT. Case 2658 uses
the recorded Parking_Fines reference even though the question says parking
taxes. Such cases retain the registered score. The benchmark also permits
equivalent results by coincidence, and ordering ties can depend on the
snapshot. The prior interval uses only 21 database clusters. Neither
unseen-schema performance beyond these databases nor training causality
can be established here.

## 11. Recommended next experiment

**Question and hypothesis.** Does one explicit schema-binding instruction
recover execution accuracy for the fixed step-1,100 adapter by reducing
missing joins and out-of-scope identifiers? The effect should be visible
on references with JOINs and as fewer SQLite binding errors, with bare SQL
compliance retained.

**Intervention.** In a separate authorized run, insert exactly the following
sentence at the end of the existing instruction paragraph before the schema:

> Before writing SQL, check each table and qualified column against the supplied schema, and keep the joins needed to connect the requested fields and filters.

Leave the rest of the prompt and schema bytes identical. Compare two prompt
conditions on the same cases for each of two fixed models. A is the original
prompt. B adds the sentence. Use the pinned bare base and the same base
with the step-1,100 adapter in both conditions. The primary contrast is
**adapter B minus adapter A**. Base B minus base A measures the same
intervention without adaptation. The base/adapter contrasts within A and B
show whether either model benefits more. This varies one prompt instruction.
There is no change to training data, targets, weights, rank, loss or
checkpoint selection. Keep greedy decoding, token cap, policy, SQL caps,
base revision, tokenizer and worker identical. Prompt tokens must match
between models within each condition, with the exact deliberate A/B
instruction delta recorded.

**Cohort allocation.** Of 1,295 internal rows, 1,293 have scorable
references. The 210 comparison and 21 loss probes account for 231 exposed
IDs. The 21 earlier base pilot predictions are within the 210, and the
pilot loss probes are within the 21. That leaves **1,062 case IDs** across
all 21 validation databases. All 21 databases have prior model exposure
and remain disjoint from the 119 training databases. A fresh case list
cannot create fresh database evidence here.

Before any new inference, inventory any later exposures. Exclude the 231
known IDs and any additional exposed IDs, then exclude same-database
gold SQL signatures matching exposed cases. A signature is SQLGlot SQLite
rendering with normalized identifier case, with stripped SQL as a conservative
fallback for parse errors. Among remaining candidates retain one case per
signature using ascending SHA-256 of `m10-prompt-v1:<source_id>`, then cap
at 20 per database in that same order. Current inventory gives **145**
exclusions by exposed signature, **474** remaining signature representatives,
and **297** cases across **21 databases** after capping, with **130** gold
JOIN cases. Group sizes range from 3 to 20. Signature matching is a
conservative duplicate check with residual paraphrase and semantic overlap.
Freeze the 297 IDs, database IDs, case order, signatures and manifest hashes
before inference. Keep other internal rows unused for this experiment.
Use the old 210 and 21 probes as design evidence only. Neither a new
development split nor checkpoint selection is needed for a single fixed
prompt intervention. For a later database-independent claim, reserve whole
databases with no development exposure before any tuning. This internal pool
cannot supply that claim. The 1,034-case public-dev holdout remains frozen.

**Execution and durability.** Future training budget is **zero**. For the
four evaluation cells, run serially on the 24 GB Mac at batch one. The
historical internal prompts fit below the 1,226-token complete-chat validation
maximum before adding the sentence. Audit actual lengths before launch.
Require no truncation and prompt plus 256 completion tokens at most 3,072.
Use separate run IDs, file-backed stdout/stderr, and supervision detached
from chat. Guard 16 GiB MLX peak, 16 GiB process-tree RSS and stop below
5% system-free, retaining the existing caveat that RSS is sampled and is
not unified allocation. Budget **45 minutes per cell, 3 hours total**,
including inference and arm-level validation, with scoring offline under
the same caps. Historical generation rates imply roughly 83 minutes of
generation for four cells of 297 before prompt effects and overhead.
Terminate on nonfinite values, generation error, input/hash drift, memory
trigger or timeout. There is no loss-based early stop. Commit each raw
case durably with its finish reason, exact token IDs and immutable cell/case
key. Finalize and hash each completed cell before scoring. On interruption
verify watchdog status and hashes, keep durable rows and run only missing
case keys in a fresh file-backed segment. Preserve partial results and any
failed attempts. Record raw predictions, prompts, input/code hashes,
run argv, PIDs, timings, memory and stop reasons, and paired per-case scores.

## 12. Quantitative success criteria

Register these gates before the first new prediction. The primary test is
paired execution accuracy for adapter B vs adapter A across all 297 cases.

| Gate | Proposed threshold |
|---|---|
| Minimum meaningful gain | **At least +5.0 pp** on all cases (at least 15 net matches for 297). |
| Uncertainty | Lower endpoint **above 0 pp** on a 95% paired database-cluster percentile interval, 10,000 draws, seed 42. Sample entire database clusters with replacement and weight by sampled case count. |
| Targeted gain | At least **+5.0 pp** on the predeclared 130 gold-JOIN cases (at least 7 net matches). Report binding-error counts in both arms. |
| Regressions | At most **8%** of all cases flip correct→incorrect (at most 23 of 297). No more than **2 pp** accuracy loss on the 167 non-JOIN cases (at most 3 net losses). |
| SQL integrity | **At least 98%** normalized validator acceptance (at least 292/297), completed execution count at least adapter A, raw-format acceptance at least **95%**, and zero unfinished generations. Keep failures in the denominator. |

Five points is large enough to matter relative to the previous one-case
difference and small enough to represent a practical repair of recurring
schema-linking errors. The cluster interval can be wide with 21 databases.
A positive point estimate with an interval crossing zero is inconclusive.
Any failed gate means the proposed success claim is unsupported. A
nonpositive primary or JOIN estimate contradicts the directional prediction.
Report raw and normalized acceptance, completed execution, execution
accuracy, nonempty-gold accuracy with its fixed denominator, empty matches,
corrections, regressions and cluster intervals for each registered contrast.
If both fixed models improve similarly, report a prompt benefit. An
adaptation-specific accuracy gain requires separate supporting paired
evidence versus base under B. These are proposal thresholds and do not
authorize a run.

## 13. Final recommendation

Review and preregister the single schema-binding prompt experiment on the
reserved internal cases. Keep the interrupted training run closed. Treat
the prior adapter as a verified adaptation with a large format improvement
and mixed execution behavior. There is no evidence yet that more epochs,
a larger rank or a new model would address the identified failures.

**CORRECT**
