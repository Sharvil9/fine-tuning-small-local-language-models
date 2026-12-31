"""Record untruncated token lengths for every prepared train/validation row."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from mlx_lm.utils import load_tokenizer

MODEL = Path("models/gemma-3-text-4b-it-4bit").resolve()
PREPARED = Path("data/processed/spider-v1")
PROVENANCE = Path("evidence/gemma-model-provenance-20261106.json")
OUT = Path("evidence/sequence-distribution-20261107.json")
REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if OUT.exists():
    raise SystemExit("Output exists; preserve prior evidence")
model = json.loads(PROVENANCE.read_text())
if (model["repo"] != "mlx-community/gemma-3-text-4b-it-4bit"
        or model["revision"] != REVISION or model["hub_verification"] != "passed"
        or Path(model["model_dir"]).resolve() != MODEL):
    raise ValueError("unverified model provenance")
names = ["config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
         "added_tokens.json", "special_tokens_map.json"]
for name in names:
    if sha(MODEL / name) != model["files"][name]["sha256"]:
        raise ValueError("model tokenizer hash mismatch")
dataset_manifest = PREPARED / "manifest.json"
manifest = json.loads(dataset_manifest.read_text())
tokenizer = load_tokenizer(MODEL, tokenizer_config_extra={"local_files_only": True,
                                                          "trust_remote_code": False})
output = {"model_manifest_sha256": sha(PROVENANCE),
          "dataset_manifest_sha256": sha(dataset_manifest),
          "method": "full chat template, no truncation; prompt is generation prefix",
          "splits": {}}
for split in ("train", "valid"):
    relative = f"training/{split}.jsonl"
    path = PREPARED / relative
    if sha(path) != manifest["output_sha256"][relative]:
        raise ValueError("prepared dataset hash mismatch")
    rows = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            messages = row["messages"]
            if (not row["source_id"].startswith("train_spider.json:") or len(messages) != 2
                    or messages[0]["role"] != "user" or messages[1]["role"] != "assistant"
                    or not messages[1]["content"].strip()):
                raise ValueError("unexpected row")
            full = tokenizer.apply_chat_template(messages, tools=None, return_dict=False,
                                                 truncation=False)
            prefix = tokenizer.apply_chat_template(messages[:-1], tools=None,
                add_generation_prompt=True, return_dict=False, truncation=False)
            empty = tokenizer.apply_chat_template([messages[0], {**messages[1], "content": ""}],
                                                   tools=None, return_dict=False, truncation=False)
            if full[:len(prefix)] != prefix or len(prefix) >= len(full) or full == empty:
                raise ValueError(f"answer mask error: {row['source_id']}")
            rows.append({"source_id": row["source_id"], "db_id": row["db_id"],
                         "full_tokens": len(full), "prompt_tokens": len(prefix),
                         "supervised_tokens": len(full) - len(prefix)})
    if len(rows) != manifest["counts"][split] or len({x["source_id"] for x in rows}) != len(rows):
        raise ValueError("record count or IDs mismatch")
    counts = Counter(x["full_tokens"] for x in rows)
    output["splits"][split] = {"input_sha256": sha(path), "count": len(rows),
        "minimum_tokens": min(counts), "maximum_tokens": max(counts),
        "max_examples": [r["source_id"] for r in rows if r["full_tokens"] == max(counts)],
        "above_limit_counts": {str(n): sum(x["full_tokens"] > n for x in rows)
                               for n in (1024, 2048, 3072)},
        "exact_length_frequency": dict(sorted(counts.items())), "records": rows}
with OUT.open("x") as handle:
    json.dump(output, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps({k: {x: v[x] for x in ("count", "minimum_tokens", "maximum_tokens",
                                         "max_examples", "above_limit_counts")}
                  for k, v in output["splits"].items()}, indent=2))
