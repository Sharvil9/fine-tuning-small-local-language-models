#!/usr/bin/env python3
"""Reproduce the M10 reservation and audit both M11 prompts without model loading."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from run_base_pilot import AUDIT, PREPARED, VALID, append, database_hash, now, persist, sha
from run_frozen_cohort import (
    COHORT_SHA,
    GENERATION,
    POLICY_SHA,
    ROOT,
    SAFETY,
    build_databases,
    checked_cases,
    preflight_references,
    prompt_tokens,
)
from run_qlora_smoke import REPO, REVISION, WEIGHTS_SHA, read_json, require, verify_inputs

from project01.data import _question_key, make_prompt
from project01.prediction_format import POLICY_ID

RUN = ROOT / "runs/prompt-ablation-297-20261110"
BASE_RUN = ROOT / "runs/base-cohort-210-20261109"
PAIR_RUN = ROOT / "runs/paired-cohort-210-20261110"
TRAIN_RUN = ROOT / "runs/main-training-resume-20261110"
MODEL_DIR = ROOT / "models/gemma-3-text-4b-it-4bit"
MODEL_MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
TOKEN_AUDIT = ROOT / "evidence/token-audit-20261106.json"
OLD_COHORT = ROOT / "evidence/internal-val-stratified-210-v1.json"
INTERRUPTION = ROOT / "evidence/main-training-interruption-20261110.json"
ADAPTER_SHA = "0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93"
ID_SHA = "0b66f5b4b4fb11a8c441a57680095003da3da8784fc0cae920a8e0fb85f4cdc6"
LABEL = "Case-held-out, schema-seen internal diagnostic evaluation."
SENTENCE = (
    "Use only tables, columns, and join relationships supported by the supplied schema; "
    "include every necessary join path for the requested information, and do not introduce "
    "unsupported tables, columns, or relationships."
)
MARKER = "\n\nSchema:\n"
MAX_CONTEXT = 3072


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def digest_bytes(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def keys(rows: list[dict]) -> list[tuple[str, str]]:
    return [(row["source_id"], row["db_id"]) for row in rows]


def input_check(old_cases: list[dict]) -> tuple[dict, dict, Path, dict, dict]:
    """Check prior recorded identities without rerunning the old experiment."""
    provenance = verify_inputs(MODEL_DIR, MODEL_MANIFEST, PREPARED, TOKEN_AUDIT)
    evidence = read_json(INTERRUPTION)
    checkpoint = evidence["best_checkpoint"]
    require(
        checkpoint["step"] == 1100
        and checkpoint["relative_path"] == "checkpoints/step-01100"
        and checkpoint["adapter_sha256"] == ADAPTER_SHA,
        "selected adapter changed",
    )
    adapter_dir = TRAIN_RUN / checkpoint["relative_path"]
    for filename, key in {
        "checkpoint.json": "checkpoint_manifest_sha256",
        "adapter_config.json": "adapter_config_sha256",
        "adapters.safetensors": "adapter_sha256",
    }.items():
        require(sha(adapter_dir / filename) == checkpoint[key], f"{filename} hash differs")
    require(
        read_json(adapter_dir / "checkpoint.json")["step"] == 1100,
        "checkpoint step differs",
    )
    paired = read_json(PAIR_RUN / "config.json")
    require(
        paired["best_checkpoint"] == checkpoint
        and paired["training_result_sha256"] == sha(INTERRUPTION)
        and paired["cohort_sha256"] == COHORT_SHA
        and paired["training_outcome"] == "interrupted",
        "previous paired run has different provenance",
    )
    base = read_json(BASE_RUN / "config.json")
    shared = base["shared"]
    require(
        paired["shared"] == shared
        and shared["base_model"] == REPO
        and shared["base_revision"] == shared["tokenizer_revision"] == REVISION
        and shared["model_weights_sha256"] == WEIGHTS_SHA
        and shared["scoring_policy"] == POLICY_ID
        and shared["scoring_policy_sha256"] == POLICY_SHA
        and shared["dataset_sha256"] == provenance["dataset_manifest_sha256"]
        and shared["decoding"] == base["generation"] == GENERATION
        and shared["safety"] == SAFETY,
        "registered inference/scoring config changed",
    )
    code = {
        "schema_serializer_sha256": ROOT / "src/project01/data.py",
        "validator_sha256": ROOT / "src/project01/sql_safety.py",
        "normalizer_sha256": ROOT / "src/project01/prediction_format.py",
        "scorer_sha256": ROOT / "src/project01/evaluation.py",
        "sql_worker_sha256": ROOT / "src/project01/sql_worker.py",
    }
    for key, path in code.items():
        require(sha(path) == shared[key], f"registered implementation changed: {path.name}")
    versions = {
        name: importlib.metadata.version(name)
        for name in ("mlx", "mlx-lm", "transformers", "sqlglot")
    }
    require(versions == base["versions"] == paired["versions"], "locked runtime versions differ")
    source_hashes = {
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            PREPARED / "manifest.json",
            VALID,
            AUDIT,
            MODEL_MANIFEST,
            TOKEN_AUDIT,
            OLD_COHORT,
            INTERRUPTION,
            *code.values(),
        )
    }
    for directory, expected_predictions in (
        (BASE_RUN, "42df528a2c15e8ebc0a6bc224868cf8a5ad4180f01f99ec9819f9beb8e644214"),
        (PAIR_RUN, "cd8af7d3f6c61ab40ff351ce5ecaa5baddd59641d340dbe76cbc8afbb030c863"),
    ):
        summary = read_json(directory / "summary.json")
        prediction_path = directory / "predictions.jsonl"
        require(
            summary["status"] == "passed"
            and sha(directory / "config.json") == summary["config_sha256"]
            and sha(prediction_path) == summary["predictions_sha256"] == expected_predictions
            and keys(jsonl(prediction_path)) == keys(old_cases),
            f"prior evidence changed: {directory.name}",
        )
        source_hashes[str(prediction_path.relative_to(ROOT))] = expected_predictions
        source_hashes[str((directory / "config.json").relative_to(ROOT))] = summary["config_sha256"]
    require(
        sha(PAIR_RUN / "paired_score.json")
        == read_json(PAIR_RUN / "summary.json")["paired_score_sha256"]
        == "1a289e3c57d9afbd3021d0c1a7544bb5298c4eb25abc616765ce2e9ed58b72d7",
        "prior paired scores changed",
    )
    return base, source_hashes, adapter_dir, checkpoint, provenance


def exposed_ids(old_cases: list[dict], internal_ids: set[str]) -> tuple[set[str], dict]:
    """Account for every known local run and reject unreviewed exposures."""
    run_names = {
        "base-cohort-210-20261109",
        "base-pilot-20261106",
        "long-sequence-2048-20261107",
        "long-sequence-3072-20261107",
        "main-training-20261109",
        "main-training-resume-20261110",
        "multistep-pilot-20261107",
        "paired-cohort-210-20261110",
        "qlora-smoke-20261106",
    }
    require(
        {p.name for p in (ROOT / "runs").iterdir() if p.is_dir()} == run_names,
        "local run inventory changed; review case exposures before selecting M11",
    )
    comparison_ids = {source for source, _ in keys(old_cases)}
    pilot = ROOT / "runs/base-pilot-20261106"
    require(
        sha(pilot / "predictions.jsonl") == read_json(pilot / "summary.json")["predictions_sha256"],
        "base pilot predictions changed",
    )
    pilot_ids = {source for source, _ in keys(jsonl(pilot / "predictions.jsonl"))}
    original = ROOT / "runs/main-training-20261109"
    probe_ids = set(read_json(TRAIN_RUN / "validation_probes.json")["source_ids"])
    probes = [
        original / "validation_probes.json",
        TRAIN_RUN / "validation_probes.json",
    ]
    for path in probes:
        require(
            set(read_json(path)["source_ids"]) == probe_ids
            and sha(path)
            == read_json(path.parent / "configuration.json")["validation_probes_sha256"],
            f"validation probe manifest mismatch: {path}",
        )
    selection = ROOT / "runs/multistep-pilot-20261107/selection.json"
    pilot_validation = {source for source, _ in keys(read_json(selection)["validation"])}
    require(
        len(pilot_ids) == 21
        and pilot_ids <= comparison_ids
        and len(probe_ids) == 21
        and pilot_validation <= probe_ids
        and not (comparison_ids & probe_ids),
        "documented pilot/probe overlap changed",
    )
    for name in (
        "long-sequence-2048-20261107",
        "long-sequence-3072-20261107",
        "qlora-smoke-20261106",
    ):
        sample = read_json(ROOT / "runs" / name / "result.json")["sample"]
        require(sample["source_id"] not in internal_ids, f"{name} touched internal validation")
    exposed = comparison_ids | probe_ids | pilot_ids | pilot_validation
    require(len(exposed) == 231 and exposed <= internal_ids, "exposed ID set differs from M10")
    return exposed, {
        "historical_comparison_cases": sorted(comparison_ids),
        "historical_loss_probe_cases": sorted(probe_ids),
        "base_pilot_within_comparison": sorted(pilot_ids),
        "multistep_pilot_within_loss_probes": sorted(pilot_validation),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (pilot / "predictions.jsonl", selection, *probes)
        },
    }


def signature(row: dict) -> tuple[str, str]:
    sql = row["query"]
    try:
        sql = sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite", normalize=True)
    except sqlglot.errors.ParseError:
        sql = sql.strip()
    return row["db_id"], sql


def ordering_key(row: dict) -> str:
    return digest_bytes("m10-prompt-v1:" + row["source_id"])


def select_cohort(rows: list[dict], old_cases: list[dict]) -> tuple[list[dict], dict, dict]:
    ids = {row["source_id"] for row in rows}
    require(len(rows) == len(ids) == 1295, "internal-validation identity differs")
    audit = read_json(AUDIT)["results"]
    gold = {row["source_id"]: row for row in audit}
    require(len(audit) == len(gold) == len(ids) and set(gold) == ids, "gold audit IDs differ")
    exposed, inventory = exposed_ids(old_cases, ids)
    seen = {signature(row) for row in rows if row["source_id"] in exposed}
    invalid = {key for key, row in gold.items() if row["status"] != "success"}
    require(len(invalid) == 2 and not invalid & exposed, "eligible population differs")
    candidates = sorted(
        (row for row in rows if row["source_id"] not in exposed | invalid), key=ordering_key
    )
    exclusions = {"exposed_signature": [], "duplicate_signature": [], "database_cap": []}
    counts: Counter[str] = Counter()
    chosen = []
    representatives: set[tuple[str, str]] = set()
    for row in candidates:
        key = signature(row)
        source, db = row["source_id"], row["db_id"]
        if key in seen:
            exclusions["exposed_signature"].append(source)
        elif key in representatives:
            exclusions["duplicate_signature"].append(source)
        else:
            representatives.add(key)
            if counts[db] >= 20:
                exclusions["database_cap"].append(source)
            else:
                chosen.append(row)
                counts[db] += 1
    selection_hash = digest_bytes(
        json.dumps([row["source_id"] for row in chosen], separators=(",", ":"))
    )
    require(
        len(candidates) == 1062
        and len(exclusions["exposed_signature"]) == 145
        and len(representatives) == 474
        and len(chosen) == 297
        and len(counts) == 21
        and selection_hash == ID_SHA,
        "M10 reservation did not reproduce exactly",
    )
    return (
        chosen,
        gold,
        {
            "method": (
                "Exclude exposed IDs and unsuccessful gold; exclude exposed "
                "(database, normalized SQL) signatures; retain first per signature by "
                "ascending SHA-256(m10-prompt-v1:<source_id>); "
                "retain first 20 per database in that order."
            ),
            "signature": (
                "SQLGlot sqlite AST rendered as sqlite with normalize=True; "
                "stripped SQL on ParseError"
            ),
            "validation_count": len(rows),
            "eligible_count": len(rows) - len(invalid),
            "exposed_id_count": len(exposed),
            "unexposed_eligible_count": len(candidates),
            "unexposed_signature_representatives": len(representatives),
            "exposed_source_ids": sorted(exposed),
            "non_scorable_source_ids": sorted(invalid),
            "exposure_inventory": inventory,
            "excluded_source_ids_by_stage": exclusions,
            "excluded_count_by_stage": {k: len(v) for k, v in exclusions.items()},
            "ordered_ids_sha256": selection_hash,
            "database_counts": dict(sorted(counts.items())),
        },
    )


def revised(text: str) -> str:
    require(text.count(MARKER) == 1, "original prompt does not have one schema boundary")
    return text.replace(MARKER, " " + SENTENCE + MARKER, 1)


def prepare_prompts(chosen: list[dict], manifest: dict, base: dict) -> tuple[dict, dict, dict]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        MODEL_DIR.resolve(strict=True),
        tokenizer_config_extra={"local_files_only": True, "trust_remote_code": False},
        eos_token_ids=read_json(MODEL_DIR / "config.json").get("eos_token_id"),
    )
    template_sha = digest_bytes(
        json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False)
    )
    require(template_sha == base["shared"]["chat_template_sha256"], "pinned chat template differs")
    prior = jsonl(BASE_RUN / "prompts.jsonl")
    observed = jsonl(BASE_RUN / "predictions.jsonl")
    require(
        sha(BASE_RUN / "prompts.jsonl") == base["shared"]["prompt_sha256"]
        and keys(prior) == keys(observed),
        "prior prompt artifact differs",
    )
    for row, saved in zip(prior, observed, strict=True):
        require(
            prompt_tokens(tokenizer, row["messages"][0]) == saved["prompt_token_ids"],
            f"tokenizer did not reproduce original {row['source_id']}",
        )
    templates = {"original": make_prompt("{question}", "{schema}")}
    templates["revised"] = revised(templates["original"])
    prompts: dict[str, list[dict]] = {"original": [], "revised": []}
    for row in chosen:
        message = row["messages"][0]
        source, db = row["source_id"], row["db_id"]
        content = message["content"]
        end = "\n\nQuestion:\n" + row["question"]
        require(
            message["role"] == "user" and content.endswith(end) and content.count(MARKER) == 1,
            f"question or schema boundary differs: {source}",
        )
        schema = content[: -len(end)].split(MARKER, 1)[1]
        require(
            digest_bytes(_question_key(schema)) == manifest["schema_sha256"][db]
            and content == make_prompt(row["question"], schema),
            f"registered schema or prompt serializer differs: {source}",
        )
        updated = revised(content)
        require(
            updated.replace(" " + SENTENCE + MARKER, MARKER, 1) == content,
            f"revised prompt has additional changes: {source}",
        )
        for variant, rendered in (("original", content), ("revised", updated)):
            msg = {"role": "user", "content": rendered}
            tokens = prompt_tokens(tokenizer, msg)
            untokenized = tokenizer.apply_chat_template(
                [msg], add_generation_prompt=True, tokenize=False, truncation=False
            )
            require(
                rendered in untokenized
                and tokens == tokenizer.encode(untokenized, add_special_tokens=False)
                and len(tokens) + GENERATION["max_tokens"] <= MAX_CONTEXT,
                f"prompt content/encoding or context budget differs: {variant}/{source}",
            )
            prompts[variant].append(
                {
                    "source_id": source,
                    "db_id": db,
                    "messages": [msg],
                    "prompt_token_ids": tokens,
                    "prompt_tokens": len(tokens),
                }
            )
    token_audit = {
        variant: {
            "count": len(rows),
            "min_prompt_tokens": min(row["prompt_tokens"] for row in rows),
            "max_prompt_tokens": max(row["prompt_tokens"] for row in rows),
            "max_prompt_plus_completion_budget": max(
                row["prompt_tokens"] + GENERATION["max_tokens"] for row in rows
            ),
        }
        for variant, rows in prompts.items()
    }
    return (
        templates,
        prompts,
        {
            "chat_template_sha256": template_sha,
            "historical_original_vectors_matched": len(prior),
            "truncation": False,
            "context_budget": MAX_CONTEXT,
            "variants": token_audit,
        },
    )


def main() -> None:
    require(not RUN.exists(), "M11 run path already exists; refuse to overwrite")
    old_cases, manifest, _ = checked_cases(PREPARED, OLD_COHORT, AUDIT)
    base, input_hashes, adapter_dir, checkpoint, provenance = input_check(old_cases)
    selected, gold, selection = select_cohort(jsonl(VALID), old_cases)
    historical_dbs = {row["db_id"] for row in old_cases}
    require(
        {row["db_id"] for row in selected}
        == historical_dbs
        == set(manifest["database_ids"]["valid"])
        and not historical_dbs.intersection(manifest["database_ids"]["train"]),
        "M11 schema-seen scope differs",
    )
    cases = [
        {
            **{key: row[key] for key in ("source_id", "db_id", "query", "question")},
            "gold_join": sqlglot.parse_one(row["query"], read="sqlite").find(sqlglot.exp.Join)
            is not None,
            "gold_empty": gold[row["source_id"]]["empty"],
            "gold_signature_sha256": digest_bytes(
                json.dumps(signature(row), separators=(",", ":"))
            ),
            "selection_key_sha256": ordering_key(row),
        }
        for row in selected
    ]
    require(sum(row["gold_join"] for row in cases) == 130, "gold JOIN count differs")
    templates, prompts, token_audit = prepare_prompts(selected, manifest, base)
    print(
        "M10 IDs reproduced and both prompt variants tokenized. Verifying selected gold SQL.",
        flush=True,
    )
    dbs, db_hashes = build_databases(cases, manifest)
    references, reference_preflight = preflight_references(cases, dbs)
    for row, (result, ordered) in zip(cases, references, strict=True):
        require(
            (not result.rows) == row["gold_empty"],
            f"gold empty-result status differs from uniform audit: {row['source_id']}",
        )
        row["gold_row_count"] = len(result.rows)
        row["gold_ordered"] = ordered
    require(
        {db: database_hash(path) for db, path in dbs.items()} == db_hashes,
        "database snapshot changed in gold preflight",
    )
    RUN.mkdir()
    persist(
        RUN / "cohort.json",
        {
            "label": LABEL,
            "limitation": "Historically exposed databases; no database-level holdout claim.",
            "join_rule": "At least one sqlglot.exp.Join anywhere in the SQLite gold AST.",
            "database_sha256": db_hashes,
            "selection": selection,
            "cases": cases,
        },
    )
    for variant, template in templates.items():
        with (RUN / f"template-{variant}.txt").open("x", encoding="utf-8") as handle:
            handle.write(template)
            handle.flush()
            os.fsync(handle.fileno())
        with (RUN / f"prompts-{variant}.jsonl").open("x", encoding="utf-8") as handle:
            for row in prompts[variant]:
                append(handle, row)
    artifacts = {
        name: sha(RUN / name)
        for name in (
            "cohort.json",
            "template-original.txt",
            "template-revised.txt",
            "prompts-original.jsonl",
            "prompts-revised.jsonl",
        )
    }
    persist(
        RUN / "preflight.json",
        {
            "status": "passed",
            "checked_utc": now(),
            "label": LABEL,
            "argv": [sys.executable, *sys.argv],
            "artifacts_sha256": artifacts,
            "input_sha256": input_hashes,
            "script_sha256": sha(Path(__file__)),
            "model_dir": str(MODEL_DIR),
            "model_manifest": str(MODEL_MANIFEST),
            "model": {"repo": REPO, "revision": REVISION, "weights_sha256": WEIGHTS_SHA},
            "model_provenance": provenance,
            "adapter_dir": str(adapter_dir),
            "best_checkpoint": checkpoint,
            "base_shared": base["shared"],
            "generation": GENERATION,
            "generation_sha256": digest_bytes(
                json.dumps(GENERATION, sort_keys=True, separators=(",", ":"))
            ),
            "runtime_versions": base["versions"],
            "sentence": SENTENCE,
            "sentence_placement": "One space then the sentence at the end of the instructions.",
            "token_audit": token_audit,
            "gold_preflight": reference_preflight,
            "database_counts": selection["database_counts"],
            "database_sha256": db_hashes,
            "ordered_ids_sha256": selection["ordered_ids_sha256"],
            "cohort_count": len(cases),
            "gold_join_count": sum(row["gold_join"] for row in cases),
            "gold_nonjoin_count": sum(not row["gold_join"] for row in cases),
            "gold_empty_count": sum(row["gold_empty"] for row in cases),
            "model_weights_loaded": False,
            "public_dev_accessed": False,
        },
    )
    print(f"Model-free preflight passed: {RUN / 'preflight.json'}", flush=True)


if __name__ == "__main__":
    main()
