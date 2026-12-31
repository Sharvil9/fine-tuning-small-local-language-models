# Internal paired scoring: single-fence-v1

Registered 2026-11-07, before rescoring the preserved base outputs or making
new paired predictions. The original raw 21-case pilot and its evidence remain
unchanged. The original 1,293-case eligible internal diagnostic cohort and its
two pre-audited malformed-reference exclusions remain unchanged.

For a bounded paired comparison, use the separately frozen 210-case subset in
`evidence/internal-val-stratified-210-v1.json`. For each of the 21 validation
databases, select the ten registered eligible IDs with the smallest SHA-256 of
UTF-8 `42:<source_id>`; order by database ID then hash. This is a balanced
database-stratified sample, not an unbiased sample of questions from the full
cohort. It extends the previous one-per-database diagnostic: those 21 base
outputs have already been observed, while the other 189 have no predictions
from that pilot. Both variants must use the exact frozen IDs; do not use the
public-dev holdout or silently drop failures.

For each complete model response, allow either (a) bare SQL or (b) one complete
Markdown fence whose opening line is exactly triple backticks with an optional
`sql` or `sqlite` language label, case-insensitive, followed by a newline and
whose closing line contains only triple backticks and optional whitespace.
Whitespace outside the output and around the SQL body may be removed. The
fence must contain only the candidate SQL and cannot contain a nested fence.
Reject prose before or after it, mixed or multiple fences, `SQL:` prefixes,
SQL comments, empty content and multiple statements. Reject invalid or unsafe
SQL through the existing read-only SQL validator; execute accepted candidates
only through the existing resource-capped read-only worker. Do not rewrite SQL,
substitute gold values, or repair errors. If the output is cut off by the
generation limit, count it incorrect before attempting normalization.

The primary diagnostic under this policy is normalized single-database
execution accuracy. Also report raw-format acceptance, which requires the
original complete output to be an unwrapped valid SQL statement under this
same validator; fenced output is not raw-format accepted. Separately preserve
the old pilot's original raw-path outcome, whose existing wrapper implementation
incorrectly parses the `sqlite` tag. Keep invalid, unsafe and execution-failed
predictions in the denominator; retain empty-result matches as a diagnostic.
Use the already registered gold-reference caps, ordering, DISTINCT and
result-comparison policies, without gold-value substitution. Gold failures
abort rather than changing the denominator. No result is official Spider test
suite accuracy.

Base and adapted predictions must share this policy identifier, cohort, prompt,
chat template, pinned base, tokenizer, decoding, parser, safety limits and DB
snapshots. Fix those settings before generating the paired comparison. The
original public-dev freeze and final-denominator requirements still apply.
