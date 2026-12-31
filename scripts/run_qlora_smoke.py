#!/usr/bin/env python3
"""One real, prompt-masked MLX-LM LoRA update on an intact training row.

This is a feasibility probe, not a training run or a dataset filter. All inputs
are local and provenance-bound. Every run directory must be new.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = "mlx-community/gemma-3-text-4b-it-4bit"
REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"
WEIGHTS_SHA = "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6"
MEMORY_LIMIT = 16 * 1024**3
LORA = {"rank": 8, "scale": 16.0, "dropout": 0.0}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(model_dir: Path, model_manifest: Path, prepared: Path, audit_path: Path):
    model_dir = model_dir.resolve(strict=True)
    require(model_dir.is_dir(), "model path must be an existing local directory")
    manifest = read_json(model_manifest)
    require(manifest.get("repo") == REPO and manifest.get("revision") == REVISION,
            "model repository or revision mismatch")
    require(manifest.get("hub_verification") == "passed", "hub verification missing")
    require(Path(manifest["model_dir"]).resolve(strict=True) == model_dir, "model path mismatch")
    require(manifest.get("expected_weights_sha256") == WEIGHTS_SHA, "weight hash mismatch")
    files = manifest.get("files")
    require(isinstance(files, dict) and files, "model artifact manifest is empty")
    # Hub local-dir download metadata under .cache is not model material.
    # Every other file visible to the loader must be provenance-bound.
    actual = {str(p.relative_to(model_dir)) for p in model_dir.rglob("*")
              if p.is_file() and p.relative_to(model_dir).parts[0] != ".cache"}
    require(actual == set(files), "model artifact inventory differs from manifest")
    for name, details in files.items():
        path = model_dir / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                "invalid artifact path")
        require(path.is_file() and path.stat().st_size == details["size"]
                and digest(path) == details["sha256"], "model artifact verification failed")
    require(any(x["sha256"] == WEIGHTS_SHA for x in files.values()), "pinned weights missing")
    require("config.json" in files and "tokenizer_config.json" in files,
            "model/tokenizer config missing")
    require(any(Path(name).name in {"tokenizer.json", "tokenizer.model"} for name in files),
            "tokenizer artifact missing")
    dataset_manifest = prepared / "manifest.json"
    data_manifest = read_json(dataset_manifest)
    train = prepared / "training" / "train.jsonl"
    train_sha = digest(train)
    require(train_sha == data_manifest["output_sha256"]["training/train.jsonl"],
            "training data hash mismatch")
    audit = read_json(audit_path)
    require(audit.get("status") == "completed" and audit.get("max_seq_length") == 1024,
            "token audit incomplete")
    require(audit.get("model_manifest_sha256") == digest(model_manifest), "audit model mismatch")
    require(audit.get("dataset_manifest_sha256") == digest(dataset_manifest),
            "audit dataset manifest mismatch")
    require(audit.get("dataset_files", {}).get("training/train.jsonl") == train_sha,
            "audit train file mismatch")
    require(audit.get("dataset_files", {}).get("training/valid.jsonl")
            == data_manifest["output_sha256"]["training/valid.jsonl"],
            "audit validation manifest mismatch")
    for split in ("train", "validation"):
        info = audit[split]
        expected = data_manifest["counts"]["train" if split == "train" else "valid"]
        require(info["record_count"] == expected == info["tokenized_count"] and expected > 0,
                "audit count mismatch")
        for key in ("alignment_mismatch_count", "empty_completion_count", "error_count"):
            require(info[key] == 0, f"token audit {split} {key} is nonzero")
    return {"model_dir": str(model_dir), "model_manifest_sha256": digest(model_manifest),
            "dataset_manifest_sha256": digest(dataset_manifest), "train_sha256": train_sha,
            "token_audit_sha256": digest(audit_path), "train_path": str(train),
            "train_count": data_manifest["counts"]["train"],
            "global_train_overflow_count": audit["train"]["overflow_count"]}


def select_sample(tokenizer, train_path: Path, count: int):
    """Choose the shortest untruncated train record; source ID breaks ties."""
    chosen = None
    seen = set()
    with train_path.open() as handle:
        for line in handle:
            row = json.loads(line)
            source = row.get("source_id", "")
            require(re.fullmatch(r"train_spider\.json:\d+", source) and source not in seen,
                    "invalid or duplicate training source ID")
            seen.add(source)
            messages = row["messages"]
            require(len(messages) == 2 and messages[0]["role"] == "user"
                    and messages[1]["role"] == "assistant" and row.get("tools") is None,
                    "invalid training messages")
            full = tokenizer.apply_chat_template(messages, tools=None, return_dict=False)
            key = (len(full), source)
            if chosen is None or key < chosen[0]:
                chosen = (key, row, full)
    require(len(seen) == count and chosen is not None, "training record count mismatch")
    _, row, full = chosen
    prefix = tokenizer.apply_chat_template(row["messages"][:-1], tools=None,
                                           add_generation_prompt=True, return_dict=False)
    empty = tokenizer.apply_chat_template([row["messages"][0],
        {**row["messages"][1], "content": ""}], tools=None, return_dict=False)
    require(0 < len(prefix) < len(full) <= 512 and list(full[:len(prefix)]) == list(prefix),
            "short sample is too long, empty, or prompt misaligned")
    require(full != empty and bool(row["messages"][1]["content"].strip()),
            "assistant SQL content does not contribute tokens")
    return row, list(full), list(prefix)


def write_json(path: Path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def event(run_dir: Path, stage: str, **details):
    with (run_dir / "events.jsonl").open("a") as handle:
        handle.write(json.dumps({"stage": stage, "time": time.time(), **details},
                                sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def peak(mx):
    n = mx.get_peak_memory()
    require(n <= MEMORY_LIMIT, "MLX peak exceeded 16 GiB soft limit")
    return n


def reload_probe(run_dir: Path, model_dir: Path):
    # A new interpreter, a fresh base-model load, and the saved adapter.
    import mlx.core as mx
    from mlx_lm import load

    mx.set_memory_limit(MEMORY_LIMIT)
    mx.reset_peak_memory()
    model, _ = load(str(model_dir), adapter_path=str(run_dir / "adapter"),
                    trust_remote_code=False)
    model.eval()
    prompt = read_json(run_dir / "probe.json")["prompt_tokens"]
    logits = model(mx.array([prompt]))[0, -1, :].astype(mx.float32)
    expected = mx.load(str(run_dir / "probe_logits.safetensors"))
    mx.eval(logits)
    require(bool(mx.all(mx.isfinite(logits)).item()), "reloaded logits are non-finite")
    reload_diff = float(mx.max(mx.abs(logits - expected["trained"])).item())
    base_diff = float(mx.max(mx.abs(logits - expected["base"])).item())
    require(math.isfinite(reload_diff) and reload_diff <= 1e-4,
            "reloaded logits differ from trained logits")
    require(math.isfinite(base_diff) and base_diff > 0, "reloaded adapter has no logit effect")
    write_json(run_dir / "reload.json", {"status": "passed", "trained_max_abs_diff": reload_diff,
        "base_max_abs_diff": base_diff, "peak_mlx_bytes": peak(mx), "pid": os.getpid()})


def run(args, run_dir: Path):
    start = time.monotonic()
    evidence = {"status": "failed", "seed": 42, "updates": 1, "batch_size": 1,
                "learning_rate": 0.0001, "num_layers": 8, "lora": LORA,
                "memory_limit_bytes": MEMORY_LIMIT,
                "memory_limit_note": "MLX memory limit is a soft guideline, not a hard cap",
                "sample_policy": "shortest intact training record, source ID tie-break; smoke only"}
    try:
        evidence["provenance"] = verify_inputs(args.model_dir, args.model_manifest,
                                                args.prepared_dir, args.token_audit)
        event(run_dir, "inputs_verified")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import numpy as np
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from mlx_lm.tuner.datasets import ChatDataset
        from mlx_lm.tuner.trainer import default_loss
        from mlx_lm.tuner.utils import linear_to_lora_layers

        evidence["versions"] = {name: importlib.metadata.version(name)
                                for name in ("mlx", "mlx-lm", "transformers")}
        require(evidence["versions"]["mlx-lm"] == "0.32.2", "unexpected mlx-lm version")
        mx.random.seed(42)
        mx.set_memory_limit(MEMORY_LIMIT)
        mx.reset_peak_memory()
        model, tokenizer = load(evidence["provenance"]["model_dir"], trust_remote_code=False)
        model.eval()
        event(run_dir, "model_loaded", peak_mlx_bytes=peak(mx))
        row, full, prompt = select_sample(tokenizer, Path(evidence["provenance"]["train_path"]),
                                          evidence["provenance"]["train_count"])
        tokens, offset = ChatDataset([row], tokenizer, mask_prompt=True).process(row)
        require(list(tokens) == full and offset == len(prompt), "MLX dataset mask mismatch")
        evidence["sample"] = {"source_id": row["source_id"], "total_tokens": len(full),
                              "prompt_tokens": offset, "untruncated": True}
        write_json(run_dir / "probe.json", {"prompt_tokens": prompt})
        base = model(mx.array([prompt]))[0, -1, :].astype(mx.float32)
        mx.eval(base)
        require(bool(mx.all(mx.isfinite(base)).item()), "base logits are non-finite")
        event(run_dir, "base_logits", peak_mlx_bytes=peak(mx))
        model.freeze()
        linear_to_lora_layers(model, 8, dict(LORA))
        from mlx_lm.tuner.lora import LoRALinear

        quantized_adapters = [name for name, module in model.named_modules()
                              if isinstance(module, LoRALinear)
                              and isinstance(module.linear, nn.QuantizedLinear)
                              and module.linear.bits == 4]
        require(quantized_adapters, "no LoRA adapters target 4-bit quantized linear layers")
        trainable = dict(tree_flatten(model.trainable_parameters()))
        require(trainable and all(name.endswith(("lora_a", "lora_b")) for name in trainable),
                "unexpected trainable parameter set")
        before = {name: np.array(value, copy=True) for name, value in trainable.items()}
        # The frozen arrays in the injected model must be byte-identical after update.
        frozen = {n: v for n, v in tree_flatten(model.parameters()) if n not in trainable}
        def tensor_hashes(values):
            # NumPy cannot expose MLX bfloat16 buffers. This conversion is exact.
            return {name: hashlib.sha256(np.asarray(
                value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
            ).tobytes()).hexdigest()
                    for name, value in values.items()}
        frozen_before = tensor_hashes(frozen)
        evidence["trainable"] = {"names": sorted(trainable),
                                 "parameter_count": sum(x.size for x in trainable.values()),
                                 "tensor_count": len(trainable),
                                 "four_bit_adapter_modules": quantized_adapters}
        model.train()
        batch = mx.array([full])
        lengths = mx.array([[offset, len(full)]])
        train_start = time.monotonic()
        (loss, ntoks), gradients = nn.value_and_grad(model, default_loss)(model, batch, lengths)
        mx.eval(loss, ntoks, gradients)
        loss_value = float(loss.item())
        gradient_values = dict(tree_flatten(gradients))
        require(math.isfinite(loss_value) and int(ntoks.item()) == len(full) - offset > 0,
                "invalid loss or supervised-token count")
        require(set(gradient_values) == set(trainable), "gradient parameter mismatch")
        require(all(bool(mx.all(mx.isfinite(g)).item()) for g in gradient_values.values()),
                "non-finite gradient")
        gradient_norm = math.sqrt(sum(float(mx.sum(g.astype(mx.float32) ** 2).item())
                                      for g in gradient_values.values()))
        require(math.isfinite(gradient_norm) and gradient_norm > 0, "zero/non-finite gradient")
        event(run_dir, "forward_backward", loss=loss_value, supervised_tokens=int(ntoks.item()),
              gradient_l2=gradient_norm, peak_mlx_bytes=peak(mx))
        optimizer = optim.Adam(learning_rate=0.0001)
        optimizer.update(model, gradients)
        mx.eval(model.state, optimizer.state)
        updated = dict(tree_flatten(model.trainable_parameters()))
        deltas = {name: float(np.max(np.abs(np.asarray(value).astype(np.float32)
                                           - before[name].astype(np.float32))))
                  for name, value in updated.items()}
        require(all(math.isfinite(v) for v in deltas.values()) and max(deltas.values()) > 0,
                "adapter parameters did not change finitely")
        require(frozen_before == tensor_hashes({n: v for n, v in tree_flatten(model.parameters())
                                               if n not in updated}), "frozen parameters changed")
        evidence["training"] = {"loss_before": loss_value, "supervised_tokens": int(ntoks.item()),
            "gradient_l2": gradient_norm, "parameter_max_abs_deltas": deltas,
            "frozen_parameter_tensors_unchanged": len(frozen_before),
            "elapsed_seconds": time.monotonic() - train_start}
        model.eval()
        trained = model(mx.array([prompt]))[0, -1, :].astype(mx.float32)
        post_loss, _ = default_loss(model, batch, lengths)
        mx.eval(trained, post_loss)
        after_loss = float(post_loss.item())
        effect = float(mx.max(mx.abs(trained - base)).item())
        require(math.isfinite(after_loss) and bool(mx.all(mx.isfinite(trained)).item())
                and math.isfinite(effect) and effect > 0, "invalid post-update loss or logits")
        evidence["training"].update(loss_after=after_loss, base_logit_max_abs_diff=effect)
        adapter_dir = run_dir / "adapter"
        adapter_dir.mkdir()
        mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), updated)
        write_json(adapter_dir / "adapter_config.json", {"fine_tune_type": "lora",
            "num_layers": 8, "lora_parameters": LORA})
        mx.save_safetensors(str(run_dir / "probe_logits.safetensors"),
                            {"base": base, "trained": trained})
        event(run_dir, "update_and_adapter_saved", peak_mlx_bytes=peak(mx))
        evidence["adapter_sha256"] = digest(adapter_dir / "adapters.safetensors")
        evidence["peak_mlx_bytes"] = peak(mx)
        # Release the first model before the fresh interpreter loads the checkpoint.
        del model, tokenizer, trainable, before, frozen, updated, gradients, gradient_values
        del base, trained, loss, post_loss, optimizer, batch, lengths
        gc.collect()
        mx.clear_cache()
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--reload-probe", "--run-dir",
             str(run_dir.resolve()), "--model-dir", evidence["provenance"]["model_dir"]],
            check=False, timeout=300, capture_output=True, text=True,
        )
        require(child.returncode == 0, f"fresh-process reload failed (exit {child.returncode}): "
                + child.stderr[-1000:])
        evidence["reload"] = read_json(run_dir / "reload.json")
        require(evidence["reload"]["pid"] != os.getpid(), "reload did not use a new process")
        evidence["peak_mlx_bytes"] = max(evidence["peak_mlx_bytes"],
                                         evidence["reload"]["peak_mlx_bytes"])
        # Rehash all model artifacts and the train data after the completed update.
        verify_inputs(args.model_dir, args.model_manifest, args.prepared_dir, args.token_audit)
        event(run_dir, "fresh_reload_verified", **evidence["reload"])
        evidence["status"] = "passed"
    except Exception as exc:
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        event(run_dir, "failed", error_type=type(exc).__name__)
    evidence["total_elapsed_seconds"] = time.monotonic() - start
    write_json(run_dir / "result.json", evidence)
    event(run_dir, "finalized", status=evidence["status"])
    return 0 if evidence["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--token-audit", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reload-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reload_probe:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        reload_probe(args.run_dir, args.model_dir)
        return 0
    if not all((args.model_manifest, args.prepared_dir, args.token_audit)):
        parser.error("--model-manifest, --prepared-dir and --token-audit are required")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "events.jsonl").touch(exist_ok=False)
    event(args.run_dir, "started", pid=os.getpid())
    return run(args, args.run_dir)


if __name__ == "__main__":
    sys.exit(main())
