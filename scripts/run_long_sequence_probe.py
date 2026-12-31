#!/usr/bin/env python3
"""One bounded, intact-example long-sequence MLX-LM optimizer probe."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

from run_qlora_smoke import event, require, verify_inputs, write_json

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/gemma-3-text-4b-it-4bit"
MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
PREPARED = ROOT / "data/processed/spider-v1"
TOKEN_AUDIT = ROOT / "evidence/token-audit-20261106.json"
LIMIT = 16 * 1024**3
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0}


def choose(tokenizer, path, limit, expected_count):
    """Select longest complete prepared train example that fits, ID tie-break."""
    best = None
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            source = row["source_id"]
            require(source.startswith("train_spider.json:") and source not in seen,
                    "unexpected or duplicate training source ID")
            seen.add(source)
            messages = row["messages"]
            require(len(messages) == 2 and messages[0]["role"] == "user"
                    and messages[1]["role"] == "assistant" and row.get("tools") is None,
                    "unexpected training message shape")
            tokens = tokenizer.apply_chat_template(messages, tools=None, return_dict=False)
            key = (len(tokens), source)
            if len(tokens) <= limit and (best is None or key > best[0]):
                best = (key, row, list(tokens))
    require(len(seen) == expected_count and best is not None, "training record count mismatch")
    _, row, tokens = best
    prefix = tokenizer.apply_chat_template(row["messages"][:-1], tools=None,
                                           add_generation_prompt=True, return_dict=False)
    empty = tokenizer.apply_chat_template([row["messages"][0],
        {**row["messages"][1], "content": ""}], tools=None, return_dict=False)
    require(0 < len(prefix) < len(tokens) <= limit and tokens[:len(prefix)] == list(prefix),
            "prompt alignment or sequence length failure")
    require(tokens != list(empty) and row["messages"][1]["content"].strip(),
            "assistant answer absent")
    return row, tokens, list(prefix)


def run(args):
    from mlx_lm.utils import load_tokenizer

    started = time.monotonic()
    evidence = {"status": "failed", "seed": 42, "sequence_limit": args.max_seq_length,
                "batch_size": 1, "updates": 1, "learning_rate": 1e-5, "lora": LORA,
                "num_layers": 8, "gradient_checkpointing": True, "gradient_clip_norm": 1.0,
                "memory_limit_bytes": LIMIT,
                "memory_limit_note": "MLX setting is soft; external watchdog monitors RSS"}
    try:
        provenance = verify_inputs(MODEL, MANIFEST, PREPARED, TOKEN_AUDIT)
        evidence["provenance"] = provenance
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        tokenizer = load_tokenizer(MODEL, tokenizer_config_extra={"trust_remote_code": False,
                                                                   "local_files_only": True})
        row, full, prefix = choose(tokenizer, Path(provenance["train_path"]),
                                   args.max_seq_length, provenance["train_count"])
        from mlx_lm.tuner.datasets import ChatDataset

        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        require(list(tokens) == full and offset == len(prefix), "dataset mask mismatch")
        evidence["sample"] = {"source_id": row["source_id"], "database_id": row["db_id"],
                              "total_tokens": len(full), "prompt_tokens": offset,
                              "supervised_tokens": len(full) - offset, "untruncated": True,
                              "selection": "longest complete train example at or below limit"}
        event(args.run_dir, "sample_selected", **evidence["sample"])

        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import numpy as np
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
        from mlx_lm.tuner.utils import linear_to_lora_layers

        evidence["versions"] = {n: importlib.metadata.version(n)
                                for n in ("mlx", "mlx-lm", "transformers")}
        mx.random.seed(42)
        mx.set_memory_limit(LIMIT)
        mx.reset_peak_memory()
        model, _ = load(str(MODEL), trust_remote_code=False)
        model.freeze()
        linear_to_lora_layers(model, 8, dict(LORA))
        grad_checkpoint(model.layers[0])
        model.train()
        before = {k: np.array(v, copy=True) for k, v in tree_flatten(model.trainable_parameters())}
        require(before, "no trainable parameters")
        batch = mx.array([full])
        lengths = mx.array([[offset, len(full)]])
        event(args.run_dir, "forward_backward_started", peak_mlx_bytes=mx.get_peak_memory())
        step = time.monotonic()
        (loss, ntoks), gradients = nn.value_and_grad(model, default_loss)(model, batch, lengths)
        mx.eval(loss, ntoks, gradients)
        loss_value = float(loss.item())
        require(math.isfinite(loss_value) and int(ntoks.item()) == len(full) - offset,
                "non-finite loss or supervised token count mismatch")
        values = dict(tree_flatten(gradients))
        require(set(values) == set(before), "gradient and trainable parameter mismatch")
        require(all(bool(mx.all(mx.isfinite(g)).item()) for g in values.values()),
                "non-finite gradient")
        clipped, norm = optim.clip_grad_norm(gradients, max_norm=1.0)
        mx.eval(norm, clipped)
        norm_value = float(norm.item())
        require(math.isfinite(norm_value) and norm_value > 0, "non-finite or zero gradient norm")
        peak = mx.get_peak_memory()
        require(peak <= LIMIT, "MLX memory peak exceeded soft 16 GiB threshold")
        event(args.run_dir, "forward_backward_completed", loss=loss_value,
              supervised_tokens=int(ntoks.item()), gradient_norm=norm_value, peak_mlx_bytes=peak)
        optimizer = optim.Adam(learning_rate=1e-5)
        optimizer.update(model, clipped)
        mx.eval(model.state, optimizer.state)
        after = dict(tree_flatten(model.trainable_parameters()))
        deltas = {k: float(np.max(np.abs(np.asarray(v).astype(np.float32)
                                        - before[k].astype(np.float32))))
                  for k, v in after.items()}
        require(all(math.isfinite(d) for d in deltas.values()) and max(deltas.values()) > 0,
                "no finite trainable update")
        peak = mx.get_peak_memory()
        require(peak <= LIMIT, "MLX memory peak exceeded soft 16 GiB threshold")
        evidence["training"] = {"loss_before": loss_value, "gradient_norm_before_clip": norm_value,
                                "gradient_clip_formula": "min(1/(norm+1e-6), 1)",
                                "trainable_tensors": len(deltas),
                                "changed_tensors": sum(d > 0 for d in deltas.values()),
                                "maximum_parameter_delta": max(deltas.values()),
                                "forward_backward_update_seconds": time.monotonic() - step,
                                "peak_mlx_bytes": peak, "all_gradients_finite": True}
        event(args.run_dir, "optimizer_update_completed", **evidence["training"])
        evidence["status"] = "passed"
    except Exception as exc:
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        event(args.run_dir, "failed", error=evidence["error"])
    evidence["total_elapsed_seconds"] = time.monotonic() - started
    write_json(args.run_dir / "result.json", evidence)
    event(args.run_dir, "finalized", status=evidence["status"])
    print(json.dumps(evidence, indent=2), flush=True)
    return 0 if evidence["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seq-length", type=int, required=True, choices=(2048, 3072))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    event(args.run_dir, "started", pid=os.getpid())
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
