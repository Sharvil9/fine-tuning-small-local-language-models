#!/usr/bin/env python3
"""Train the bounded English MASSIVE pilot on the pinned local 4-bit Gemma."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

from run_qlora_smoke import MEMORY_LIMIT, REPO, REVISION, WEIGHTS_SHA, digest, event, require

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/gemma-3-text-4b-it-4bit"
MODEL_MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
SEED = 42
NUM_LAYERS = 8
CLIP_NORM = 1.0
CHECKPOINT_INTERVAL = 120
LORA = {
    "rank": 8,
    "scale": 8.0,
    "dropout": 0.0,
    "keys": [
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.gate_proj",
        "self_attn.o_proj",
        "self_attn.v_proj",
        "self_attn.k_proj",
        "self_attn.q_proj",
    ],
}
ADAM = {"learning_rate": 3e-5, "betas": [0.9, 0.999], "eps": 1e-8, "bias_correction": False}
VERSIONS = {"mlx": "0.32.2", "mlx-lm": "0.32.2", "transformers": "5.22.1"}


def verify_model() -> dict[str, str]:
    """Hash the previously acquired local checkpoint without loading a model."""
    manifest = json.loads(MODEL_MANIFEST.read_text())
    require(
        manifest["repo"] == REPO
        and manifest["revision"] == REVISION
        and manifest["hub_verification"] == "passed"
        and Path(manifest["model_dir"]).resolve() == MODEL_DIR
        and manifest["files"]["model.safetensors"]["sha256"] == WEIGHTS_SHA,
        "pinned Gemma provenance mismatch",
    )
    paths = {
        str(path.relative_to(MODEL_DIR))
        for path in MODEL_DIR.rglob("*")
        if path.is_file() and path.relative_to(MODEL_DIR).parts[0] != ".cache"
    }
    require(paths == set(manifest["files"]), "local Gemma inventory changed")
    verified = {}
    for name, entry in manifest["files"].items():
        path = (MODEL_DIR / name).resolve(strict=True)
        require(path.is_relative_to(MODEL_DIR), f"model file escaped checkpoint: {name}")
        actual = digest(path)
        require(
            path.stat().st_size == entry["size"] and actual == entry["sha256"],
            f"local Gemma hash/size mismatch: {name}",
        )
        verified[str(path)] = actual
    return verified


def read_records(path: Path, partition: str) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [row.get("source_id") for row in rows]
    require(
        rows
        and all(isinstance(source, str) and source for source in ids)
        and len(set(ids)) == len(ids),
        f"empty dataset or invalid/duplicate source IDs: {path}",
    )
    require(
        all(
            row.get("source_partition") == partition and row.get("locale") == "en-US"
            for row in rows
        ),
        f"expected only English MASSIVE {partition} records: {path}",
    )
    return rows


def encode_record(row, tokenizer, cap=None):
    source = row["source_id"]
    messages = row["messages"]
    require(
        len(messages) == 2
        and [m["role"] for m in messages] == ["user", "assistant"]
        and all(isinstance(m["content"], str) and m["content"].strip() for m in messages),
        f"expected one user prompt and one JSON target: {source}",
    )
    require(
        json.loads(messages[1]["content"]) == {"intent": row["intent"], "slots": row["slots"]},
        f"target differs from prepared intent/slots: {source}",
    )
    settings = {"tools": None, "tokenize": True, "truncation": False, "return_dict": False}
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **settings)
    prefix = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, **settings)
    require(
        0 < len(prefix) < len(full) and full[: len(prefix)] == prefix,
        f"empty or misaligned completion: {source}",
    )
    require(cap is None or len(full) <= cap, f"untruncated record exceeds {cap}: {source}")
    return source, full, len(prefix)


def lengths(records):
    return {
        "count": len(records),
        "min_full_tokens": min(len(tokens) for _, tokens, _ in records),
        "max_full_tokens": max(len(tokens) for _, tokens, _ in records),
        "max_prompt_tokens": max(offset for _, _, offset in records),
        "max_completion_tokens": max(len(tokens) - offset for _, tokens, offset in records),
        "truncation": False,
    }


def persist(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_checkpoint(run_dir, step, loss, model, optimizer, mx, tree_flatten):
    relative = Path("checkpoints") / f"step-{step:05d}"
    final = run_dir / relative
    pending = final.with_name(f".{final.name}.pending")
    pending.mkdir(parents=True)
    weights = pending / "adapters.safetensors"
    adam = pending / "optimizer.safetensors"
    config = pending / "adapter_config.json"
    mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(adam), dict(tree_flatten(optimizer.state)))
    for path in (weights, adam):
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    persist(config, {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA})
    metadata = {
        "step": step,
        "relative_path": str(relative),
        "validation_loss": loss,
        "adapter_sha256": digest(weights),
        "adapter_config_sha256": digest(config),
        "optimizer_sha256": digest(adam),
    }
    checkpoint = pending / "checkpoint.json"
    persist(checkpoint, metadata)
    metadata["checkpoint_manifest_sha256"] = digest(checkpoint)
    require(not final.exists(), "checkpoint already exists")
    pending.rename(final)
    return metadata


def stop(signum, _frame):
    raise InterruptedError(f"received {signal.Signals(signum).name}")


def train_model(args, model_hashes, config, training, validation):
    from mlx import core as mx
    from mlx import nn
    from mlx import optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    run_dir = args.run_dir
    started = time.monotonic()
    report = {
        "status": "failed",
        "completed_updates": 0,
        "checkpoints": [],
        "configuration_sha256": digest(run_dir / "configuration.json"),
    }

    def memory():
        peak = mx.get_peak_memory()
        require(peak <= MEMORY_LIMIT, "MLX peak exceeded the 16 GiB soft limit")
        return {"peak_mlx_bytes": peak, "active_mlx_bytes": mx.get_active_memory()}

    def finite(tree):
        checks = [mx.all(mx.isfinite(value)) for _, value in tree_flatten(tree)]
        mx.eval(*checks)
        return all(bool(check.item()) for check in checks)

    def batch(tokens, offset):
        return (
            mx.array([tokens], dtype=mx.int32),
            mx.array([[offset, len(tokens)]], dtype=mx.int32),
        )

    try:
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(MEMORY_LIMIT)
        mx.reset_peak_memory()
        mx.random.seed(SEED)
        model, _ = load(
            str(MODEL_DIR),
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
            adapter_path=None,
            lazy=False,
            revision=REVISION,
            trust_remote_code=False,
        )
        model.freeze()
        linear_to_lora_layers(model, NUM_LAYERS, dict(LORA), use_dora=False)
        grad_checkpoint(model.layers[0])
        expected_modules = {
            f"language_model.model.layers.{layer}.{key}"
            for layer in range(len(model.layers) - NUM_LAYERS, len(model.layers))
            for key in LORA["keys"]
        }
        actual = {
            name
            for name, module in model.named_modules()
            if isinstance(module, LoRALinear)
            and isinstance(module.linear, nn.QuantizedLinear)
            and module.linear.bits == 4
        }
        require(actual == expected_modules, "4-bit LoRA module coverage mismatch")
        initial = dict(tree_flatten(model.trainable_parameters()))
        require(
            initial.keys()
            == {f"{name}.{key}" for name in expected_modules for key in ("lora_a", "lora_b")},
            "unexpected trainable parameter names",
        )
        mx.eval(initial)
        report["trainable_parameters"] = sum(value.size for value in initial.values())
        report["trainable_tensors"] = len(initial)
        report["quantized_adapter_modules"] = len(actual)
        event(
            run_dir,
            "model_loaded",
            pid=os.getpid(),
            trainable_parameters=report["trainable_parameters"],
            trainable_tensors=len(initial),
            **memory(),
        )
        optimizer = optim.Adam(**ADAM)
        optimizer.init(model.trainable_parameters())
        loss_and_grad = nn.value_and_grad(model, default_loss)

        def evaluate(step):
            model.eval()
            loss_sum = supervised = 0
            for source, tokens, offset in validation:
                loss, count = default_loss(model, *batch(tokens, offset))
                mx.eval(loss, count)
                value, n = float(loss.item()), int(count.item())
                require(
                    math.isfinite(value) and n == len(tokens) - offset > 0,
                    f"nonfinite validation loss or invalid completion mask: {source}",
                )
                loss_sum += value * n
                supervised += n
                memory()
            value = loss_sum / supervised
            event(
                run_dir,
                "validation_loss",
                step=step,
                loss=value,
                supervised_tokens=supervised,
                **memory(),
            )
            model.train()
            return value

        baseline = evaluate(0)
        report["initial_validation_loss"] = baseline
        best_loss = baseline
        consecutive = 0
        stop_reason = "update_budget"
        total_loss = total_tokens = interval_loss = interval_tokens = 0
        for step, (source, tokens, offset) in enumerate(training, 1):
            before = time.monotonic()
            (loss, count), grad = loss_and_grad(model, *batch(tokens, offset))
            mx.eval(loss, count, grad)
            value, supervised = float(loss.item()), int(count.item())
            require(
                math.isfinite(value) and supervised == len(tokens) - offset and finite(grad),
                f"nonfinite loss/gradient or invalid completion mask at step {step}",
            )
            clipped, norm = optim.clip_grad_norm(grad, max_norm=CLIP_NORM)
            mx.eval(clipped, norm)
            norm_value = float(norm.item())
            require(math.isfinite(norm_value) and finite(clipped), f"nonfinite clip at step {step}")
            memory()
            optimizer.update(model, clipped)
            mx.eval(model.trainable_parameters(), optimizer.state)
            require(
                int(optimizer.step.item()) == step
                and finite(model.trainable_parameters())
                and finite(optimizer.state),
                f"nonfinite adapter or optimizer state at step {step}",
            )
            report["completed_updates"] = step
            event(
                run_dir,
                "update",
                step=step,
                source_id=source,
                loss=value,
                supervised_tokens=supervised,
                tokens=len(tokens),
                gradient_norm=norm_value,
                elapsed_seconds=time.monotonic() - before,
                **memory(),
            )
            total_loss += value * supervised
            total_tokens += supervised
            interval_loss += value * supervised
            interval_tokens += supervised
            del grad, clipped, norm, loss, count
            if step % CHECKPOINT_INTERVAL and step != args.steps:
                continue
            require(
                digest(args.train) == config["train_sha256"]
                and digest(args.valid) == config["valid_sha256"],
                "training/validation inputs changed",
            )
            val_loss = evaluate(step)
            consecutive = consecutive + 1 if val_loss > best_loss * 1.05 else 0
            best_loss = min(best_loss, val_loss)
            checkpoint = save_checkpoint(
                run_dir, step, val_loss, model, optimizer, mx, tree_flatten
            )
            report["checkpoints"].append(checkpoint)
            report["final_checkpoint"] = checkpoint
            best = min(report["checkpoints"], key=lambda row: row["validation_loss"])
            report["best_checkpoint"] = best
            event(
                run_dir,
                "checkpoint_saved",
                **checkpoint,
                best_step=best["step"],
                interval_training_loss=interval_loss / interval_tokens,
                consecutive_deteriorations=consecutive,
                **memory(),
            )
            interval_loss = interval_tokens = 0
            if step >= 600 and consecutive >= 3 and step < args.steps:
                stop_reason = "validation_deterioration"
                break

        final = dict(tree_flatten(model.trainable_parameters()))
        deltas = {
            name: mx.max(mx.abs(value.astype(mx.float32) - initial[name].astype(mx.float32)))
            for name, value in final.items()
        }
        mx.eval(deltas)
        changes = [float(delta.item()) for delta in deltas.values()]
        require(
            all(math.isfinite(v) for v in changes) and max(changes) > 0,
            "adapter update not demonstrated",
        )
        require(verify_model() == model_hashes, "frozen local Gemma files changed")
        report.update(
            status="passed",
            stop_reason=stop_reason,
            training_loss_token_weighted=total_loss / total_tokens,
            total_supervised_tokens=total_tokens,
            changed_adapter_tensors=sum(value > 0 for value in changes),
            maximum_adapter_delta=max(changes),
            **memory(),
        )
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:1000]}
        report["peak_mlx_bytes"] = mx.get_peak_memory()
        event(
            run_dir, "failed", completed_updates=report["completed_updates"], error=report["error"]
        )

    report["elapsed_seconds"] = time.monotonic() - started
    report["events_sha256"] = digest(run_dir / "events.jsonl")
    persist(run_dir / "result.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--valid", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--train-sha256")
    parser.add_argument("--valid-sha256")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.train = args.train.resolve(strict=True)
    args.valid = args.valid.resolve(strict=True)
    for path in (args.train, args.valid):
        relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else None
        require(
            relative is not None
            and not any(part.lower() in {"test", "frozen_test"} for part in relative.parts)
            and not path.name.lower().startswith(("test.", "test-", "test_")),
            "input must be a non-test file in Project 01",
        )
    require(
        args.max_seq_length is None or args.max_seq_length >= 2,
        "invalid maximum sequence length",
    )
    train_sha, valid_sha = digest(args.train), digest(args.valid)
    if not args.audit_only:
        require(
            args.run_dir is not None and args.steps is not None, "missing run directory or steps"
        )
        require(
            args.steps == 8 or 600 <= args.steps <= 1200, "use 8 smoke or 600–1200 pilot updates"
        )
        require(args.max_seq_length is not None, "pin --max-seq-length from the tokenizer audit")
        require(
            train_sha == args.train_sha256 and valid_sha == args.valid_sha256,
            "pin the exact frozen training and validation file hashes",
        )
        args.run_dir = args.run_dir.resolve()
        require(
            args.run_dir.is_relative_to(ROOT / "runs") and args.run_dir != ROOT / "runs",
            "training run directory must be under this project's runs directory",
        )
        require(not args.run_dir.exists(), "training run directory already exists")

    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    require(versions == VERSIONS, "MLX runtime versions differ from the verified setup")
    hashes = verify_model()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(
        MODEL_DIR,
        tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
    )
    train_rows = read_records(args.train, "train")
    valid_rows = read_records(args.valid, "dev")
    require(
        not ({r["source_id"] for r in train_rows} & {r["source_id"] for r in valid_rows}),
        "training and validation overlap by source ID",
    )
    if args.steps is not None:
        require(0 < args.steps <= len(train_rows), "training would exceed the unique frozen rows")
        train_rows = train_rows[: args.steps]
    training = [encode_record(row, tokenizer, args.max_seq_length) for row in train_rows]
    validation = [encode_record(row, tokenizer, args.max_seq_length) for row in valid_rows]
    config = {
        "task": "massive-en-US-intent-slots",
        "versions": versions,
        "base_model": REPO,
        "base_revision": REVISION,
        "base_weight_sha256": WEIGHTS_SHA,
        "model_manifest_sha256": digest(MODEL_MANIFEST),
        "fresh_pretrained_base": True,
        "train_path": str(args.train),
        "valid_path": str(args.valid),
        "train_sha256": train_sha,
        "valid_sha256": valid_sha,
        "train": lengths(training),
        "valid": lengths(validation),
        "max_seq_length": args.max_seq_length,
        "command_argv": [sys.executable, *sys.argv],
        "script_sha256": digest(Path(__file__)),
    }
    if args.audit_only:
        print(json.dumps(config, indent=2, sort_keys=True))
        return 0

    args.run_dir.mkdir(parents=True)
    config.update(
        steps=args.steps,
        seed=SEED,
        batch_size=1,
        gradient_checkpointing=True,
        completion_masking=True,
        optimizer={"name": "Adam", **ADAM},
        gradient_clip_norm=CLIP_NORM,
        num_layers=NUM_LAYERS,
        lora=LORA,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        validation_early_stop={"after_updates": 600, "above_best_fraction": 0.05, "consecutive": 3},
        mlx_peak_limit_bytes=MEMORY_LIMIT,
    )
    persist(args.run_dir / "configuration.json", config)
    event(args.run_dir, "started", pid=os.getpid(), planned_updates=args.steps)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    result = train_model(args, hashes, config, training, validation)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
