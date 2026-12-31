#!/usr/bin/env python3
"""Run a small, preselected, prompt-masked MLX-LM stability pilot.

This is not a full training run. Its 10 training examples and disjoint
21-database validation-loss probes are selected and saved before model use.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

from run_qlora_smoke import digest, event, require, verify_inputs, write_json

MEMORY_LIMIT = 16 * 1024**3
SEQUENCE_LIMIT = 3072
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0}
BINS = ((1, 256), (257, 512), (513, 1024), (1025, 2048), (2049, 3072))
COHORT_SHA = "84ba4aabeb42157e7b51bf417f5e0e7bc28a308cc3695d5b02cbeef655bd6ff5"
GOLD_SHA = "1d75a774055f25d5713f075e03def44521a10ca1752a9518c2e0cca72b914cf2"


def rank(prefix, source_id):
    return hashlib.sha256(f"{prefix}:{source_id}".encode()).hexdigest()


def choose_train(rows):
    """Two per length bin, preferring distinct DBs where the data allow."""
    picked, used = [], set()
    for low, high in BINS:
        candidates = sorted(
            (r for r in rows if low <= r["token_count"] <= high),
            key=lambda r: rank("pilot-train-42", r["source_id"]),
        )
        local = []
        for item in candidates:
            if item["db_id"] not in used:
                used.add(item["db_id"])
                local.append(item)
                if len(local) == 2:
                    break
        if len(local) < 2:
            existing_ids = {item["source_id"] for item in local}
            for item in candidates:
                if item["source_id"] not in existing_ids:
                    local.append(item)
                    existing_ids.add(item["source_id"])
                    used.add(item["db_id"])
                    if len(local) == 2:
                        break
        require(len(local) == 2, f"not enough records in length bin {low}-{high}")
        picked.append(local)
    # Interleave bins so both halves contain short and long examples.
    return [
        picked[bin_index][round_index] for round_index in range(2) for bin_index in range(len(BINS))
    ]


def choose_validation(rows, eligible, paired_ids):
    """One eligible validation-loss record per DB, outside the paired cohort."""
    db_ids = sorted({row["db_id"] for row in rows})
    require(len(db_ids) == 21, "unexpected validation database count")
    chosen = []
    for db_id in db_ids:
        candidates = [
            row
            for row in rows
            if row["db_id"] == db_id
            and row["source_id"] in eligible
            and row["source_id"] not in paired_ids
        ]
        require(candidates, f"no distinct validation-loss probe for {db_id}")
        chosen.append(min(candidates, key=lambda row: rank("pilot-valid-42", row["source_id"])))
    return chosen


def records(path, tokenizer, expected_count):
    result, seen = [], set()
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            source = row["source_id"]
            require(
                source.startswith("train_spider.json:") and source not in seen,
                "invalid or duplicate source ID",
            )
            seen.add(source)
            require(
                len(row["messages"]) == 2
                and row["messages"][0]["role"] == "user"
                and row["messages"][1]["role"] == "assistant"
                and row.get("tools") is None,
                "unexpected record format",
            )
            full = tokenizer.apply_chat_template(row["messages"], tools=None, return_dict=False)
            require(len(full) <= SEQUENCE_LIMIT, "full example exceeds sequence policy")
            result.append(
                {
                    "source_id": source,
                    "db_id": row["db_id"],
                    "token_count": len(full),
                    "record": row,
                }
            )
    require(len(result) == expected_count, "dataset record count mismatch")
    return result


def encoded(tokenizer, item):
    from mlx_lm.tuner.datasets import ChatDataset

    row = item["record"]
    full, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
    prefix = tokenizer.apply_chat_template(
        row["messages"][:-1], tools=None, add_generation_prompt=True, return_dict=False
    )
    empty = tokenizer.apply_chat_template(
        [row["messages"][0], {**row["messages"][1], "content": ""}], tools=None, return_dict=False
    )
    require(
        len(full) == item["token_count"] <= SEQUENCE_LIMIT
        and offset == len(prefix)
        and list(full[:offset]) == list(prefix)
        and len(full) > offset
        and full != empty,
        "mask misalignment, empty SQL, or truncation",
    )
    return list(full), offset


def public_item(item):
    return {key: item[key] for key in ("source_id", "db_id", "token_count")}


def run(args, run_dir):
    started = time.monotonic()
    report = {
        "status": "failed",
        "sequence_limit": SEQUENCE_LIMIT,
        "seed": 42,
        "batch_size": 1,
        "optimizer": "Adam",
        "learning_rate": 0.00001,
        "gradient_clip_global_norm": 1.0,
        "num_layers": 8,
        "lora": LORA,
        "gradient_checkpointing": True,
        "train_updates": 10,
        "memory_limit_bytes": MEMORY_LIMIT,
        "memory_limit_note": "MLX memory limit is a soft guideline, not a hard cap",
    }
    try:
        provenance = verify_inputs(
            args.model_dir, args.model_manifest, args.prepared_dir, args.token_audit
        )
        audit = json.loads(args.token_audit.read_text())
        for split in ("train", "validation"):
            require(
                audit[split]["total_token_lengths"]["max"] <= SEQUENCE_LIMIT,
                f"{split} exceeds proposed sequence policy",
            )
        long_probe = json.loads(args.length_evidence.read_text())
        require(
            long_probe.get("status") == "passed"
            and long_probe.get("sequence_limit") == SEQUENCE_LIMIT
            and long_probe.get("batch_size") == 1
            and long_probe.get("num_layers") == 8
            and long_probe.get("gradient_checkpointing") is True
            and long_probe.get("gradient_clip_norm") == 1.0
            and long_probe.get("learning_rate") == 0.00001
            and long_probe.get("lora") == LORA
            and long_probe["sample"]["total_tokens"] == audit["train"]["total_token_lengths"]["max"]
            and long_probe["sample"]["untruncated"] is True
            and long_probe["training"]["all_gradients_finite"] is True
            and long_probe["training"]["changed_tensors"] > 0
            and long_probe["provenance"]["model_manifest_sha256"]
            == provenance["model_manifest_sha256"]
            and long_probe["provenance"]["token_audit_sha256"] == provenance["token_audit_sha256"],
            "matching successful longest-sequence training evidence is required",
        )
        require(digest(args.paired_cohort) == COHORT_SHA, "paired cohort hash mismatch")
        require(digest(args.gold_audit) == GOLD_SHA, "gold audit hash mismatch")
        dataset_manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
        valid_path = args.prepared_dir / "training/valid.jsonl"
        require(
            digest(valid_path) == dataset_manifest["output_sha256"]["training/valid.jsonl"],
            "validation hash mismatch",
        )
        cohort = json.loads(args.paired_cohort.read_text())
        paired_ids = {x["source_id"] for x in cohort["cases"]}
        require(len(paired_ids) == 210, "paired cohort size mismatch")
        gold = json.loads(args.gold_audit.read_text())
        eligible = {x["source_id"] for x in gold["results"] if x["status"] == "success"}
        require(len(eligible) == 1293 and paired_ids <= eligible, "eligible cohort mismatch")
        report["provenance"] = provenance | {
            "valid_sha256": digest(valid_path),
            "paired_cohort_sha256": digest(args.paired_cohort),
            "gold_audit_sha256": digest(args.gold_audit),
            "length_evidence_sha256": digest(args.length_evidence),
        }
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from mlx_lm.utils import load_tokenizer

        tokenizer = load_tokenizer(
            args.model_dir,
            tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
        )
        train_rows = records(
            Path(provenance["train_path"]), tokenizer, dataset_manifest["counts"]["train"]
        )
        valid_rows = records(valid_path, tokenizer, dataset_manifest["counts"]["valid"])
        train = choose_train(train_rows)
        valid = choose_validation(valid_rows, eligible, paired_ids)
        train_data = [(item, *encoded(tokenizer, item)) for item in train]
        valid_data = [(item, *encoded(tokenizer, item)) for item in valid]
        require(
            not ({item["source_id"] for item in valid} & paired_ids),
            "validation probes overlap paired comparison",
        )
        selection = {
            "train": [public_item(x) for x in train],
            "validation": [public_item(x) for x in valid],
            "training_selection": "two per fixed length bin by SHA-256, preferring distinct DBs",
            "validation_selection": "one eligible per DB by SHA-256, outside paired cohort",
            "exclusions_from_pilot_only": "all records not selected; dataset unchanged",
        }
        write_json(run_dir / "selection.json", selection)
        write_json(run_dir / "configuration.json", report)
        event(run_dir, "selection_frozen", training=len(train), validation=len(valid))

        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import numpy as np
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from mlx_lm.tuner.lora import LoRALinear
        from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
        from mlx_lm.tuner.utils import linear_to_lora_layers

        report["versions"] = {
            name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "transformers")
        }
        require(report["versions"]["mlx-lm"] == "0.32.2", "unexpected mlx-lm version")
        mx.random.seed(42)
        mx.set_memory_limit(MEMORY_LIMIT)
        mx.reset_peak_memory()
        model, _ = load(str(args.model_dir.resolve()), trust_remote_code=False)
        model.freeze()
        linear_to_lora_layers(model, 8, dict(LORA))
        grad_checkpoint(model.layers[0])
        modules = [
            name
            for name, module in model.named_modules()
            if isinstance(module, LoRALinear)
            and isinstance(module.linear, nn.QuantizedLinear)
            and module.linear.bits == 4
        ]
        require(modules, "no 4-bit adapter modules")
        initial = {
            name: np.array(value, copy=True)
            for name, value in tree_flatten(model.trainable_parameters())
        }
        require(initial, "no trainable adapter parameters")
        model.eval()
        first_prompt = train_data[0][1][: train_data[0][2]]
        base_logits = model(mx.array([first_prompt]))[0, -1, :].astype(mx.float32)
        mx.eval(base_logits)
        require(bool(mx.all(mx.isfinite(base_logits)).item()), "base logits are nonfinite")
        event(
            run_dir,
            "model_loaded",
            quantized_adapter_modules=len(modules),
            peak_mlx_bytes=mx.get_peak_memory(),
        )
        optimizer = optim.Adam(learning_rate=0.00001)
        loss_and_grad = nn.value_and_grad(model, default_loss)

        def evaluate(step):
            model.eval()
            results = {}
            for split, data in (("train", train_data), ("validation", valid_data)):
                per_row = []
                for item, full, offset in data:
                    loss, count = default_loss(
                        model, mx.array([full]), mx.array([[offset, len(full)]])
                    )
                    mx.eval(loss, count)
                    number, tokens = float(loss.item()), int(count.item())
                    require(
                        math.isfinite(number) and tokens == len(full) - offset > 0,
                        "nonfinite evaluation loss or incorrect loss mask",
                    )
                    per_row.append(
                        {
                            "source_id": item["source_id"],
                            "loss": number,
                            "supervised_tokens": tokens,
                        }
                    )
                total_tokens = sum(row["supervised_tokens"] for row in per_row)
                results[split] = {
                    "rows": per_row,
                    "token_weighted_mean": sum(
                        row["loss"] * row["supervised_tokens"] for row in per_row
                    )
                    / total_tokens,
                    "example_mean": sum(row["loss"] for row in per_row) / len(per_row),
                }
            peak = mx.get_peak_memory()
            require(peak <= MEMORY_LIMIT, "MLX peak exceeded soft limit")
            event(
                run_dir,
                "loss_checkpoint",
                step=step,
                train_loss=results["train"]["token_weighted_mean"],
                validation_loss=results["validation"]["token_weighted_mean"],
                peak_mlx_bytes=peak,
            )
            return results

        report["loss_checkpoints"] = {"0": evaluate(0)}
        update_records = []
        for step, (item, full, offset) in enumerate(train_data, 1):
            model.train()
            t0 = time.monotonic()
            (loss, count), grads = loss_and_grad(
                model, mx.array([full]), mx.array([[offset, len(full)]])
            )
            mx.eval(loss, count, grads)
            loss_value = float(loss.item())
            require(
                math.isfinite(loss_value) and int(count.item()) == len(full) - offset > 0,
                "invalid training loss or loss mask",
            )
            values = dict(tree_flatten(grads))
            require(
                values and all(bool(mx.all(mx.isfinite(x)).item()) for x in values.values()),
                "nonfinite gradient",
            )
            clipped, norm = optim.clip_grad_norm(grads, max_norm=1.0)
            mx.eval(clipped, norm)
            norm_value = float(norm.item())
            require(math.isfinite(norm_value) and norm_value > 0, "invalid gradient norm")
            optimizer.update(model, clipped)
            mx.eval(model.state, optimizer.state)
            require(
                all(
                    bool(mx.all(mx.isfinite(value)).item())
                    for _, value in tree_flatten(model.trainable_parameters())
                ),
                "nonfinite adapter parameter",
            )
            peak = mx.get_peak_memory()
            require(peak <= MEMORY_LIMIT, "MLX peak exceeded soft limit")
            record = {
                "step": step,
                "source_id": item["source_id"],
                "tokens": len(full),
                "supervised_tokens": int(count.item()),
                "loss": loss_value,
                "gradient_norm_before_clip": norm_value,
                "clip_scale": min(1.0, 1.0 / (norm_value + 1e-6)),
                "elapsed_seconds": time.monotonic() - t0,
                "peak_mlx_bytes": peak,
            }
            update_records.append(record)
            event(run_dir, "update", **record)
            if step in (5, 10):
                report["loss_checkpoints"][str(step)] = evaluate(step)
        report["updates"] = update_records
        updated = dict(tree_flatten(model.trainable_parameters()))
        deltas = {
            name: float(
                np.max(
                    np.abs(np.asarray(value).astype(np.float32) - initial[name].astype(np.float32))
                )
            )
            for name, value in updated.items()
        }
        require(
            deltas and all(math.isfinite(v) for v in deltas.values()) and max(deltas.values()) > 0,
            "adapter did not update",
        )
        model.eval()
        trained_logits = model(mx.array([first_prompt]))[0, -1, :].astype(mx.float32)
        mx.eval(trained_logits)
        require(bool(mx.all(mx.isfinite(trained_logits)).item()), "updated logits nonfinite")
        effect = float(mx.max(mx.abs(trained_logits - base_logits)).item())
        require(math.isfinite(effect) and effect > 0, "updated adapter has no logit effect")
        adapter = run_dir / "adapter"
        adapter.mkdir()
        mx.save_safetensors(str(adapter / "adapters.safetensors"), updated)
        write_json(
            adapter / "adapter_config.json",
            {"fine_tune_type": "lora", "num_layers": 8, "lora_parameters": LORA},
        )
        report["adapter"] = {
            "sha256": digest(adapter / "adapters.safetensors"),
            "trainable_parameter_count": sum(x.size for x in updated.values()),
            "changed_tensors": sum(v > 0 for v in deltas.values()),
            "trainable_tensors": len(deltas),
            "max_abs_parameter_delta": max(deltas.values()),
            "base_logit_max_abs_diff": effect,
        }
        report["peak_mlx_bytes"] = mx.get_peak_memory()
        # Original pinned files and input hashes are rechecked after the pilot.
        verify_inputs(args.model_dir, args.model_manifest, args.prepared_dir, args.token_audit)
        require(digest(valid_path) == report["provenance"]["valid_sha256"], "validation changed")
        report["status"] = "passed"
        event(run_dir, "pilot_complete", peak_mlx_bytes=report["peak_mlx_bytes"])
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        event(run_dir, "failed", error_type=type(exc).__name__)
    report["total_elapsed_seconds"] = time.monotonic() - started
    write_json(run_dir / "result.json", report)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--token-audit", type=Path, required=True)
    parser.add_argument("--paired-cohort", type=Path, required=True)
    parser.add_argument("--gold-audit", type=Path, required=True)
    parser.add_argument("--length-evidence", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    event(args.run_dir, "started", pid=os.getpid())
    return run(args, args.run_dir)


if __name__ == "__main__":
    sys.exit(main())
