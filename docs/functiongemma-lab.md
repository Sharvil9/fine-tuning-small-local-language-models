# FunctionGemma Adaptation Lab

Run from the source checkout with the existing pinned base, M23 and M24 adapters:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/run_functiongemma_lab.py --port 8770
```

Open **http://127.0.0.1:8770/**. The package declares
`project01-function-lab`; the wrapper above uses the already verified environment
without reinstalling it.
No dependencies were added. Public source excludes the private adapters and review
queue; it does not supply a ready-to-download trained model.

**Live comparison** accepts arbitrary commands and runs one, two or all three
selected models sequentially in fresh supervised processes. Cards show the native
function, verbatim arguments, exact structural errors, raw output, load and generation
latency, and expandable pinned identity/prompt/decoding evidence. A valid call is
not necessarily a correct interpretation. M23 is the reference; M24 is unpromoted.
Unsaved live results remain in session memory and disappear on server restart.
Use **Use as exploratory review** to retain them privately.

**Reminder preview** displays drafts, search filters, removal selectors,
clarification questions and unsupported outcomes. Model values remain read-only;
the editable draft and saved edit history are separate. Corrections may supply new
information, which is explicitly flagged. Time text is never resolved to a date
or timezone. No reminders, activities or external actions execute.

**Human review** supports two workflows:

1. **Blind:** enter a new command or choose a queue item, choose the intended
   function/fields yourself, mark ambiguity/confidence and acceptable alternatives,
   then save the reference **before** revealing predictions. An unresolved reference
   can be saved without forcing a primary answer. Select the models and reveal.
2. **Exploratory:** inspect predictions first, then save a reference, assessments
   and separate draft corrections. Every reference is marked post-prediction.

There is no preselected model-derived reference or correctness judgment. Later
reference edits append revisions. Each assessment names the reference revision
against which it was made. Previously attempted models are not rerun within a
review; select an untested model or create a separate review. The first durable
attempt remains the metric input. Failed attempts remain failures, not successes
selected from retries. If a server stops mid-job, inspect the saved interrupted
attempt rather than silently regenerating an answer.

The local queue contains **48 inputs without supplied gold answers**: 40 newly
agent-authored inputs in 20 contrastive families and eight explicitly exposed
M24 owner-pack inputs. It is development material, not independent human data.
The owner can add commands without a fixed record limit. New agent authorship
does not prove semantic disjointness from every past corpus.

Private storage and recovery:

| Material | Local path |
| --- | --- |
| Owner records, reference revisions, raw predictions, assessments and edits | `runs/functiongemma-lab/private/reviews.sqlite3` |
| Owner JSONL exports | `runs/functiongemma-lab/private/exports/reviews-<id>.jsonl` |
| Private queue, no supplied gold labels | `runs/functiongemma-lab/review-queue.json` |
| Agent verification records and exports | `runs/functiongemma-lab/verification/` |
| Resource-only worker telemetry | `runs/functiongemma-lab/runtime/` |
| Current application PID and private verification evidence | `runs/functiongemma-m25/` |

Use **Export reviews** to create an atomic, hashed version-1 JSONL file, then
download it if desired. **Import review file** preserves IDs/history; identical
records are idempotent and conflicting IDs are rejected without overwriting.
New imports are explicitly unverified and excluded from prospective owner metrics.
An offline import is available with the server stopped for that store:

```sh
rtk proxy .m15-validation/venv/bin/python scripts/run_functiongemma_lab.py --import-reviews /absolute/path/to/reviews.jsonl
```

Back up a stopped store's directory or a completed JSONL export; do not copy only
the SQLite file while its WAL is active. Reviews never enter training automatically.
Owner commands and feedback must stay out of source publication. Browser actions
and inference run locally; ordinary HTTP logs contain no command text. Localhost
is not an encrypted multiuser service or protection against other programs running
as the same OS user.

The summary starts at zero owner records. Strict accuracy uses the sealed primary
reference and the original native exact scorer. Acceptable alternatives do not
silently alter strict scoring. Human-semantic accuracy requires an explicit
fully-correct or equivalent judgment; uncertain judgments and unresolved/disputed
references are shown separately. Function accuracy uses resolved first attempts;
task/time error counts apply to supported references. Clarification and unsupported
rates use their respective reference subsets. Prospective, exploratory,
known-prior-exposure and imported groups remain separate, as do agent verification
and human records. Exposure detection uses local case/whitespace-normalized text
hashes and supplied historical markers, not an exhaustive paraphrase detector.
Historical M23/M24 results are displayed separately with their different cohorts.

Inference uses the unchanged five-tool prompt, greedy decoding, seed 42 and
128-token generation cap. Source/base/adapter hashes are verified before loading;
the prompt-token hash must agree across comparison conditions. M25 instances share
a nonblocking inference lock, and workers have a second lock. Each condition is
limited to 90 seconds and 12 GiB process-tree RSS, with the existing macOS pressure
supervisor. Stop conditions preserve references/completed outputs. Resource logs
are approximate telemetry, not application-level safety evidence. Do not run the
historical Lab's heavy inference concurrently.

The server binds `127.0.0.1` and checks local Host/Origin. For an occupied port,
use the existing instance or choose `--port 8771`; distinct simultaneous servers
need distinct private directories with `--data-dir runs/functiongemma-lab/<name>`.
After interruption, read HANDOFF and the current PID/port/store before launching.
No trained model is kept resident between requests.

M25 browser verification used real inference, but **independent owner evaluation
has not happened**. See [execution evidence](../evidence/m25-results.md). Begin a
blind review with your own reference to create that evidence. No M26 is authorized.

![Actual three-model disagreement](images/m25-live-comparison.jpg)

![Original model output and separate edited preview](images/m25-reminder-preview.jpg)

![Private review workflow, agent verification only](images/m25-human-review.jpg)
