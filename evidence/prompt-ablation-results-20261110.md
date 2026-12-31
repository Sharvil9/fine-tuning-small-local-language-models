# Project 01 M11 — Schema-binding prompt ablation results

**RECONSIDER.** The intervention was unsuccessful. On the fixed adapter, the revised prompt changed registered execution accuracy by **-8.42 pp** (paired database-cluster 95% interval **[-13.09, -3.80] pp**, 21 clusters). There were **10 corrections** and **35/297 regressions**.

## Setup and evidence

**Case-held-out, schema-seen internal diagnostic evaluation.** All 297 cases came from 21 historically exposed validation databases. This design cannot establish gains on unseen schemas or an untouched test set.

- Pinned Gemma revision `4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e` and step-1,100 adapter `0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93`.
- A is base/original, B base/revised, C adapter/original, D adapter/revised. Only the preregistered schema-binding instruction changes between prompt arms.
- Greedy, seed 42, 256 new tokens, no retries, identical tokenizer and SQL caps. The `single-fence-v1` normalizer and scorer remain unchanged.
- Registered `score_paired` scored A/C and B/D within identical prompt arms. Cross-prompt contrasts and interaction apply its existing `_interval` to paired case-level correctness differences. All 10,000 draws resample whole database clusters with replacement, preserving pairing and weighting by case count.
- Preregistration SHA-256 `024a5ae09d13edf1e4fae29f3b2933d7deafc0c7ad9195a5d6e45bae0ee6b35c`. Cohort SHA-256 `01380413c7eed15b34a085fb0fc7598a66549a6243eb37cfb9a9009933b10e63`.
- [Run artifacts](../runs/prompt-ablation-297-20261110/) and [case-level JSON](prompt-ablation-results-20261110.json) (SHA-256 `0183686b062b59ff7d78f02b09885050b02dca6bd79a4d5f3fae6cde6d00d8ba`).

| Cell | Raw format | Validator | Completed SQL | SQLite errors | Execution accuracy | Nonempty-gold accuracy | Empty matches | JOIN accuracy | non-JOIN accuracy | Unfinished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 8/297 (2.69%) | 296/297 (99.66%) | 263/297 (88.55%) | 32 | 182/297 (61.28%) | 165/273 (60.44%) | 17 | 62/130 (47.69%) | 120/167 (71.86%) | 0 |
| B | 8/297 (2.69%) | 294/297 (98.99%) | 267/297 (89.90%) | 26 | 178/297 (59.93%) | 159/273 (58.24%) | 19 | 73/130 (56.15%) | 105/167 (62.87%) | 1 |
| C | 296/297 (99.66%) | 296/297 (99.66%) | 261/297 (87.88%) | 35 | 180/297 (60.61%) | 159/273 (58.24%) | 21 | 63/130 (48.46%) | 117/167 (70.06%) | 0 |
| D | 295/297 (99.33%) | 295/297 (99.33%) | 255/297 (85.86%) | 40 | 155/297 (52.19%) | 135/273 (49.45%) | 20 | 61/130 (46.92%) | 94/167 (56.29%) | 0 |

Empty matches count in registered accuracy. Nonempty-gold accuracy excludes every empty gold reference on both sides. Invalid SQL, execution failures and unfinished outputs remain in the registered denominator.

## Paired effects

| Contrast | Delta pp | 95% cluster interval pp | JOIN delta pp | non-JOIN delta pp | Corrections | Regressions |
|---|---:|---:|---:|---:|---:|---:|
| D-C | -8.42 | [-13.09, -3.80] | -1.54 | -13.77 | 10 | 35 |
| B-A | -1.35 | [-5.92, +3.30] | +8.46 | -8.98 | 26 | 30 |
| D-B | -7.74 | [-16.06, +0.00] | -9.23 | -6.59 | 25 | 48 |
| C-A | -0.67 | [-5.12, +3.40] | +0.77 | -1.80 | 28 | 30 |

The prompt effect is -8.42 pp on the adapter and -1.35 pp on the base. The paired difference-in-differences is **-7.07 pp** with interval [-13.56, -0.69] pp. The descriptive interaction interval excludes zero. This is a secondary diagnostic.

## Per-database execution accuracy

| Database | Cases | A | B | C | D | D−C pp | B−A pp | D−B pp | C−A pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| activity_1 | 20 | 9/20 (45.00%) | 5/20 (25.00%) | 8/20 (40.00%) | 5/20 (25.00%) | -15.00 | -20.00 | +0.00 | -5.00 |
| aircraft | 12 | 7/12 (58.33%) | 8/12 (66.67%) | 7/12 (58.33%) | 7/12 (58.33%) | +0.00 | +8.33 | -8.33 | +0.00 |
| apartment_rentals | 20 | 15/20 (75.00%) | 15/20 (75.00%) | 15/20 (75.00%) | 11/20 (55.00%) | -20.00 | +0.00 | -20.00 | +0.00 |
| architecture | 6 | 4/6 (66.67%) | 5/6 (83.33%) | 3/6 (50.00%) | 2/6 (33.33%) | -16.67 | +16.67 | -50.00 | -16.67 |
| bike_1 | 20 | 10/20 (50.00%) | 9/20 (45.00%) | 11/20 (55.00%) | 6/20 (30.00%) | -25.00 | -5.00 | -15.00 | +5.00 |
| college_2 | 20 | 10/20 (50.00%) | 11/20 (55.00%) | 12/20 (60.00%) | 11/20 (55.00%) | -5.00 | +5.00 | +0.00 | +10.00 |
| cre_Docs_and_Epenses | 20 | 15/20 (75.00%) | 16/20 (80.00%) | 12/20 (60.00%) | 13/20 (65.00%) | +5.00 | +5.00 | -15.00 | -15.00 |
| customers_and_addresses | 20 | 9/20 (45.00%) | 8/20 (40.00%) | 11/20 (55.00%) | 10/20 (50.00%) | -5.00 | -5.00 | +10.00 | +10.00 |
| debate | 4 | 4/4 (100.00%) | 3/4 (75.00%) | 4/4 (100.00%) | 4/4 (100.00%) | +0.00 | -25.00 | +25.00 | +0.00 |
| document_management | 13 | 8/13 (61.54%) | 5/13 (38.46%) | 9/13 (69.23%) | 9/13 (69.23%) | +0.00 | -23.08 | +30.77 | +7.69 |
| game_injury | 7 | 3/7 (42.86%) | 5/7 (71.43%) | 3/7 (42.86%) | 3/7 (42.86%) | +0.00 | +28.57 | -28.57 | +0.00 |
| hospital_1 | 20 | 10/20 (50.00%) | 11/20 (55.00%) | 11/20 (55.00%) | 11/20 (55.00%) | +0.00 | +5.00 | +0.00 | +5.00 |
| insurance_policies | 13 | 11/13 (84.62%) | 9/13 (69.23%) | 10/13 (76.92%) | 11/13 (84.62%) | +7.69 | -15.38 | +15.38 | -7.69 |
| local_govt_in_alabama | 4 | 3/4 (75.00%) | 3/4 (75.00%) | 2/4 (50.00%) | 1/4 (25.00%) | -25.00 | +0.00 | -50.00 | -25.00 |
| local_govt_mdm | 3 | 0/3 (0.00%) | 1/3 (33.33%) | 1/3 (33.33%) | 1/3 (33.33%) | +0.00 | +33.33 | +0.00 | +33.33 |
| music_2 | 20 | 15/20 (75.00%) | 15/20 (75.00%) | 17/20 (85.00%) | 17/20 (85.00%) | +0.00 | +0.00 | +10.00 | +10.00 |
| product_catalog | 12 | 6/12 (50.00%) | 6/12 (50.00%) | 6/12 (50.00%) | 3/12 (25.00%) | -25.00 | +0.00 | -25.00 | +0.00 |
| products_gen_characteristics | 20 | 14/20 (70.00%) | 16/20 (80.00%) | 12/20 (60.00%) | 8/20 (40.00%) | -20.00 | +10.00 | -40.00 | -10.00 |
| student_1 | 20 | 13/20 (65.00%) | 11/20 (55.00%) | 13/20 (65.00%) | 11/20 (55.00%) | -10.00 | -10.00 | +0.00 | +0.00 |
| tracking_software_problems | 14 | 9/14 (64.29%) | 9/14 (64.29%) | 6/14 (42.86%) | 5/14 (35.71%) | -7.14 | +0.00 | -28.57 | -21.43 |
| wedding | 9 | 7/9 (77.78%) | 7/9 (77.78%) | 7/9 (77.78%) | 6/9 (66.67%) | -11.11 | +0.00 | -11.11 | +0.00 |

## Failure categories and SQL construction

| Mutually exclusive failure category | A | B | C | D | D−C count |
|---|---:|---:|---:|---:|---:|
| `generation_truncated_or_unfinished` | 0 | 1 | 0 | 0 | +0 |
| `invalid_sql` | 1 | 2 | 1 | 2 | +1 |
| `sqlite_aggregate_or_argument_misuse` | 0 | 3 | 0 | 1 | +1 |
| `sqlite_other_execution_error` | 0 | 2 | 0 | 1 | +1 |
| `sqlite_schema_binding` | 32 | 21 | 35 | 38 | +3 |
| `truncated` | 1 | 1 | 0 | 0 | +0 |
| `wrong_result` | 81 | 89 | 81 | 100 | +19 |

For C versus D, 139 of 295 pairs accepted in both conditions had different case-normalized SQLite AST renderings. 45 of those changed registered correctness. This distinguishes changed SQL bodies from wrapper-only changes, without establishing semantic equivalence or attributing a reasoning cause.

SQLite error categories describe diagnostics from bounded replay of the registered execution failures. Replay supplies error text and never overrides original scores. Wrong results may have multiple semantic causes.

### Concrete changes in the SQL body

Across the 295 mutually accepted C/D pairs, D used more explicit JOIN
nodes in **84**, fewer in **3**, and the same count in **208**, based on
SQLGlot's SQLite AST. **21 of 35 regressions** added joins, including
**16 of the 26 non-JOIN-reference regressions**. Seven of the ten
corrections also added joins. These counts describe a shift in query
construction. Join count alone does not establish necessity.

- **Correction `train_spider.json:6438` (`cre_Docs_and_Epenses`).** The
  question asks for project details for the document named King Book.
  C filters `Projects` by `document_name`, which belongs to `Documents`.
  D joins `Projects.project_id` to `Documents.project_id` and filters
  the document column, matching the recorded result.
- **Regression `train_spider.json:109` (`bike_1`, non-JOIN).** The
  question asks for dates with maximum temperature above 85. C matches
  the gold query directly from `weather`. D adds `trip`, joins
  `trip.start_date` to `weather.date`, and projects the trip date.
  The resulting row set differs from the weather-only reference.
- **Regression `train_spider.json:6464` (`cre_Docs_and_Epenses`,
  non-JOIN).** C excludes document IDs with expenses before counting.
  D uses `EXCEPT` on two scalar counts. That compares the counts
  rather than excluding documents and returns the wrong result.

The revision changed SQL construction and did not improve it overall.
The largest increase was in executable wrong results (81 to 100).
Schema-binding failures rose from 35 to 38 on the adapter while falling
from 32 to 21 on the base. Stable raw-format acceptance and zero D
unfinished generations rule out formatting or length stops as the
explanation for the primary accuracy loss.

## Preregistered success gates

| D versus C criterion | Observed | Status |
|---|---:|---|
| Execution gain ≥ +5 pp | -8.42 pp | FAIL |
| 95% database-cluster lower bound > 0 pp | -13.09 pp | FAIL |
| Gold-JOIN gain ≥ +5 pp | -1.54 pp | FAIL |
| Gold-non-JOIN loss ≤ 2 pp | -13.77 pp | FAIL |
| Regressions ≤ 8% | 35/297 (11.78%) | FAIL |
| Normalized validator acceptance ≥ 98% | 295/297 (99.33%) | PASS |
| Raw-format acceptance ≥ 95% | 295/297 (99.33%) | PASS |
| Completed executions ≥ C | D 255 / C 261 | FAIL |
| Zero unfinished generations | 0 | PASS |

## Interpretation and next milestone

1. **Adapter accuracy.** Observed effect -8.42 pp. The preregistered criteria did not all pass.
2. **JOIN accuracy.** Observed effect -1.54 pp.
3. **Non-JOIN accuracy.** Observed effect -13.77 pp.
4. **Base prompt effect.** Observed effect -1.35 pp.
5. **Prompt × adapter.** The descriptive interaction interval excludes zero. The estimate uses all four paired cells.
6. **Construction versus formatting.** Compare the normalized-SQL change counts, execution transitions and raw-format metrics above. Format acceptance alone is insufficient evidence of better SQL.
7. **Failure modes.** The signed changes in the category table describe shifts in scorer outcomes, with schema-binding errors separated from general wrong results.
8. **Success criteria.** At least one failed.
9. **Generalization.** These cases cannot establish a prompt gain on unseen schemas. Single-database execution permits coincidental result matches, including empty matches. The 21-cluster intervals are internal diagnostics.

Next action: review the four frozen results and the changed-query cases. Reserve a separate authorized evaluation before any further prompt tuning or generalization claim. Keep this cohort closed, public dev frozen, and training stopped.

## Independent result verification

Rechecked all **1,188 raw outputs and finish reasons** against the result
JSON and matched every prompt-token vector to its frozen file. Recomputed
the four paired contrasts and exploratory interaction using a separate
database-cluster resampling calculation with the registered seed, draw
count, pairing and percentile interpolation. All endpoints matched
exactly. A, C and D each ended with 297 `stop` records. B preserved
296 `stop` records and one `length` record in its denominator. All
four cells and offline scoring exited zero without a watchdog trigger.
The sequence took about 65 minutes 49 seconds, including scoring.
Maximum recorded MLX allocation was 3,599,480,976 bytes (D).
No model process remains active.

| Raw prediction artifact under the run directory | SHA-256 |
|---|---|
| `A/predictions.jsonl` | `50a267e81cfd2ce0499d86ea2c8cdc0a5eef5133d751d1331244b889b27ef0ef` |
| `B/predictions.jsonl` | `3d7d649ba9ff142b1a370a19259a47ef5ebc57f4d5d7d700f7dd3d200ee4ac7f` |
| `C/predictions.jsonl` | `7b407b35f4a6798e67f773bf2fb66c4985ccb50fdbdd76628db0a81e60502db2` |
| `D/predictions.jsonl` | `910bb76dcacff6d72f4b8a3c98e36e2ff9537c593db55662838f8c3b773ec3cf` |
