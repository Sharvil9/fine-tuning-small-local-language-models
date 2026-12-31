#!/usr/bin/env python3
"""The single M18 QLoRA trajectory, with semantic selection and fail-closed recovery."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import signal
import time

from prepare_massive_m18 import RUN
from run_massive_m18 import ADAM, INIT, INIT_SHA, TRAINING, append, read, verify
from run_massive_qlora import LORA, digest, encode_record, persist, require, verify_model
from run_prompt_comparison import extra_metrics, rows
from score_massive_m13 import audited_scores

from project01 import intent_slots as nlu


def quality_key(entry):
    q = entry["quality"]
    return (
        -q["nonempty_reference_joint_correct"],
        -q["joint_exact_count"],
        -q["slot_f1"],
        entry["step"],
    )


def eligible(quality, baseline):
    return (
        quality["nonempty_reference_joint_correct"]
        >= baseline["nonempty_reference_joint_correct"] + 1
        and quality["intent_correct_count"] >= baseline["intent_correct_count"] - 0.02 * 160
        and quality["no_slot_joint_correct"] >= baseline["no_slot_joint_correct"] - 0.03 * 40
        and quality["validator_correct"]
        >= max(math.ceil(0.97 * 160), baseline["validator_correct"] - 1)
    )


def advance_selection(state, entry):
    if entry["step"] == 0:
        entry = {**entry, "eligible": True}
        return {
            "entries": [entry],
            "baseline": entry["quality"],
            "best": entry,
            "no_meaningful_improvement": 0,
        }
    entry = {**entry, "eligible": eligible(entry["quality"], state["baseline"])}
    entries = state["entries"] + [entry]
    best = min((e for e in entries if e["eligible"]), key=quality_key)
    improved = (
        best["quality"]["nonempty_reference_joint_correct"]
        > state["best"]["quality"]["nonempty_reference_joint_correct"]
    )
    return {
        "entries": entries,
        "baseline": state["baseline"],
        "best": best,
        "no_meaningful_improvement": 0 if improved else state["no_meaningful_improvement"] + 1,
    }


def early_stop(step, state):
    return step >= 1200 and state["no_meaningful_improvement"] >= 4


def recovery_prefix(events, order, checkpoint_step):
    started = [e for e in events if e.get("stage") == "update_started"]
    updates = [e for e in events if e.get("stage") == "update"]
    expected = order[:checkpoint_step]
    require(
        [e["step"] for e in started] == list(range(1, checkpoint_step + 1)),
        "a later or ambiguous update_started exists; never replay it",
    )
    require(
        [e["step"] for e in updates] == list(range(1, checkpoint_step + 1)),
        "completed ledger does not end exactly at the durable checkpoint",
    )
    require(
        [e["source_id"] for e in updates] == expected
        and [e["source_id"] for e in started] == expected,
        "training ledger is not the exact unique frozen prefix",
    )
    require(len(set(expected)) == checkpoint_step, "order repeats source IDs")


def restore(model, optimizer, directory, step, mx, tree_flatten, tree_unflatten):
    manifest = read(directory / "checkpoint.json")
    for name, sha in manifest["artifacts"].items():
        require(digest(directory / name) == sha, "durable checkpoint artifact changed")
    adapter = mx.load(str(directory / "adapters.safetensors"))
    adam = mx.load(str(directory / "optimizer.safetensors"))
    current = dict(tree_flatten(model.trainable_parameters()))
    initialized = dict(tree_flatten(optimizer.state))
    for loaded, wanted in [(adapter, current), (adam, initialized)]:
        require(loaded.keys() == wanted.keys(), "restored tensor names differ")
        require(
            all(
                v.shape == wanted[k].shape and v.dtype == wanted[k].dtype for k, v in loaded.items()
            ),
            "restored shape/dtype differs",
        )
    require(int(adam["step"].item()) == step, "restored Adam step differs")
    require(
        bool(mx.all(adam["learning_rate"] == initialized["learning_rate"]).item()),
        "restored Adam learning rate differs",
    )
    model.update(tree_unflatten(list(adapter.items())))
    optimizer.state = tree_unflatten(list(adam.items()))
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    for loaded, wanted in [
        (dict(tree_flatten(model.trainable_parameters())), adapter),
        (dict(tree_flatten(optimizer.state)), adam),
    ]:
        require(
            all(bool(mx.all((loaded[k] == v) & mx.isfinite(v)).item()) for k, v in wanted.items()),
            "restored tensors are not exactly equal/finite",
        )
    state = read(directory / "state.json")
    ledger = (TRAINING / "events.jsonl").read_bytes()[: state["update_ledger_bytes_at_checkpoint"]]
    import hashlib

    require(
        hashlib.sha256(ledger).hexdigest() == state["update_ledger_sha256_at_checkpoint"],
        "historical training ledger prefix changed",
    )
    require(state["rng_policy"] == "unit_seed_42_dropout_0_greedy", "RNG recovery policy differs")
    # Each next update/probe is explicitly reseeded. No stochastic state crosses a unit.
    # The observed previous RNG keys are preserved, but are not falsely claimed as restored.
    mx.random.seed(42)
    return state


def train(expected, resume_step=None):
    plan = verify(expected)
    configuration = plan["training"]
    require(
        configuration["optimizer_parameters"] == ADAM and configuration["lora_parameters"] == LORA,
        "registered training settings differ",
    )
    if resume_step is None:
        require(not TRAINING.exists(), "training already exists; no second experiment")
        TRAINING.mkdir()
        persist(
            TRAINING / "configuration.json",
            {"plan_sha256": expected, **configuration, "initial_adapter": plan["initial_adapter"]},
        )
    else:
        require(
            not (TRAINING / "result.json").exists(),
            "terminal training result exists; do not resume",
        )
    log = TRAINING / "events.jsonl"
    attempt_id = str(time.time_ns())
    started = time.monotonic()
    prior_elapsed = 0
    step = 0
    report = {
        "status": "failed",
        "plan_sha256": expected,
        "completed_updates": 0,
        "attempt_id": attempt_id,
    }
    state = None
    from mlx import core as mx
    from mlx import nn
    from mlx import optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    def memory():
        peak = mx.get_peak_memory()
        require(peak <= 16 * 1024**3, "MLX memory limit exceeded")
        return {"peak_mlx_bytes": peak, "active_mlx_bytes": mx.get_active_memory()}

    def finite(tree):
        checks = [mx.all(mx.isfinite(v)) for _, v in tree_flatten(tree)]
        mx.eval(*checks)
        return all(bool(v.item()) for v in checks)

    def batch(tokens, offset):
        return mx.array([tokens], dtype=mx.int32), mx.array([[offset, len(tokens)]], dtype=mx.int32)

    try:
        with (RUN / "model.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            append(
                log,
                {
                    "stage": "training_attempt_started",
                    "pid": os.getpid(),
                    "attempt_id": attempt_id,
                    "resume_step": resume_step,
                },
            )
            mx.set_default_device(mx.gpu)
            mx, model, tokenizer, sampler, loaded = nlu._load_model(None)
            require(loaded == 0, "unadapted base unexpectedly has an adapter")
            model.freeze()
            linear_to_lora_layers(model, 8, dict(LORA), use_dora=False)
            grad_checkpoint(model.layers[0])
            modules = {
                name
                for name, module in model.named_modules()
                if isinstance(module, LoRALinear)
                and isinstance(module.linear, nn.QuantizedLinear)
                and module.linear.bits == 4
            }
            wanted = {
                f"language_model.model.layers.{layer}.{key}"
                for layer in range(len(model.layers) - 8, len(model.layers))
                for key in LORA["keys"]
            }
            require(
                modules == wanted and len(modules) == 56,
                "registered quantized module coverage differs",
            )
            saved = mx.load(str(INIT / "adapters.safetensors"))
            current = dict(tree_flatten(model.trainable_parameters()))
            require(
                current.keys() == saved.keys() and len(saved) == 112,
                "trainable adapter membership differs",
            )
            model.load_weights(list(saved.items()), strict=False)
            initial = dict(tree_flatten(model.trainable_parameters()))
            mx.eval(initial)
            require(
                all(
                    bool(mx.all((initial[k] == v) & mx.isfinite(v)).item())
                    for k, v in saved.items()
                ),
                "M13 warm-start tensors differ",
            )
            require(
                sum(v.size for v in initial.values()) == 3506176,
                "trainable parameter count differs",
            )
            optimizer = optim.Adam(**ADAM)
            optimizer.init(model.trainable_parameters())
            require(int(optimizer.step.item()) == 0, "Adam must start fresh")
            moments = [v for k, v in tree_flatten(optimizer.state) if k.endswith((".m", ".v"))]
            require(
                len(moments) == 224 and all(bool(mx.all(v == 0).item()) for v in moments),
                "fresh Adam moments are not zero",
            )
            append(
                log,
                {
                    "stage": "warm_start_verified",
                    "adapter_sha256": INIT_SHA,
                    "adapter_tensors": 112,
                    "trainable_parameters": 3506176,
                    "optimizer_step": 0,
                    "optimizer": ADAM,
                    **memory(),
                },
            )
            training_rows = rows(RUN / "frozen/train.jsonl")
            selection_rows = rows(RUN / "frozen/selection.jsonl")
            training = [encode_record(r, tokenizer, 704) for r in training_rows]
            validation = [encode_record(r, tokenizer, 704) for r in selection_rows]
            order = [r["source_id"] for r in training_rows]
            require(
                len(order) == len(set(order)) == 2400, "training order is not 2400 unique records"
            )
            labels = nlu.load_labels(nlu.DEFAULT_LABELS)
            require(
                all(
                    nlu.prompt_tokens(tokenizer, row["utterance"], labels) == tokens[:offset]
                    for row, (_, tokens, offset) in zip(selection_rows, validation, strict=True)
                ),
                "selection train/inference prompt masking differs",
            )
            loss_and_grad = nn.value_and_grad(model, default_loss)
            totals = {
                "loss_sum": 0.0,
                "supervised_tokens": 0,
                "interval_loss_sum": 0.0,
                "interval_tokens": 0,
            }
            if resume_step is not None:
                directory = TRAINING / "checkpoints" / f"step-{resume_step:05d}"
                checkpoint = read(directory / "checkpoint.json")
                require(
                    checkpoint["plan_sha256"] == expected,
                    "checkpoint belongs to another experiment",
                )
                recovery_prefix(rows(log), order, resume_step)
                state = restore(
                    model, optimizer, directory, resume_step, mx, tree_flatten, tree_unflatten
                )
                require(
                    state["order_sha256"] == digest(RUN / "frozen/train.jsonl"),
                    "restored order differs",
                )
                watchdogs = list(RUN.glob("training*-watchdog.jsonl.summary.json"))
                require(watchdogs, "prior elapsed runtime is unavailable; no resume")
                prior_elapsed = sum(read(p)["elapsed_seconds"] for p in watchdogs)
                require(
                    prior_elapsed >= state["elapsed_seconds"] - 10,
                    "prior time budget cannot be reconciled",
                )
                totals = state["totals"]
                step = resume_step
                append(
                    log,
                    {
                        "stage": "exact_checkpoint_restored",
                        "step": step,
                        "adapter_and_adam_exact": True,
                        "rng_policy": state["rng_policy"],
                        "prior_elapsed_seconds": prior_elapsed,
                    },
                )
            else:
                state = {"selection": None, "totals": totals}

            def evaluate(update):
                before = time.monotonic()
                model.eval()
                mx.random.seed(42)
                directory = TRAINING / "probes" / f"step-{update:05d}"
                directory.mkdir(parents=True)
                loss_sum = ntokens = 0
                for source, tokens, offset in validation:
                    loss, count = default_loss(model, *batch(tokens, offset))
                    mx.eval(loss, count)
                    value, n = float(loss.item()), int(count.item())
                    require(
                        math.isfinite(value) and n == len(tokens) - offset > 0,
                        f"validation mask/loss failure: {source}",
                    )
                    loss_sum += value * n
                    ntokens += n
                    memory()
                predictions = []
                for source, tokens, offset in validation:
                    mx.random.seed(42)
                    generated = nlu._generate(model, tokenizer, tokens[:offset], sampler)
                    record = {"source_id": source, **generated}
                    append(directory / "predictions.jsonl", record)
                    predictions.append(record)
                    memory()
                    require(
                        generated["finish_reason"] != "generation_error",
                        "selection generation error retained; stop",
                    )
                scored = audited_scores(selection_rows, predictions, labels)
                scored["metrics"].update(extra_metrics(selection_rows, scored["cases"]))
                q = {
                    **scored["metrics"],
                    "no_slot_joint_correct": scored["by_slot_count"]["no_slot"][
                        "joint_exact_count"
                    ],
                    "validator_correct": sum(x["valid"] for x in scored["cases"]),
                }
                value = loss_sum / ntokens
                persist(
                    directory / "summary.json",
                    {
                        "step": update,
                        "validation_loss": value,
                        "quality": q,
                        "predictions_sha256": digest(directory / "predictions.jsonl"),
                        "elapsed_seconds": time.monotonic() - before,
                    },
                )
                append(
                    log,
                    {
                        "stage": "selection_evaluated",
                        "step": update,
                        "validation_loss": value,
                        "quality": q,
                        "elapsed_seconds": time.monotonic() - before,
                        **memory(),
                    },
                )
                model.train()
                return value, q, directory

            def checkpoint(update, loss, q, probe_dir):
                nonlocal state
                relative = f"checkpoints/step-{update:05d}"
                final = TRAINING / relative
                pending = final.with_name("." + final.name + ".pending")
                pending.mkdir(parents=True)
                mx.eval(model.trainable_parameters(), optimizer.state)
                require(
                    finite(model.trainable_parameters()) and finite(optimizer.state),
                    "nonfinite checkpoint state",
                )
                mx.save_safetensors(
                    str(pending / "adapters.safetensors"),
                    dict(tree_flatten(model.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(pending / "optimizer.safetensors"), dict(tree_flatten(optimizer.state))
                )
                mx.save_safetensors(
                    str(pending / "rng.safetensors"),
                    {str(i): v for i, v in enumerate(mx.random.state)},
                )
                for name in ("adapters.safetensors", "optimizer.safetensors", "rng.safetensors"):
                    with (pending / name).open("rb") as stream:
                        os.fsync(stream.fileno())
                persist(
                    pending / "adapter_config.json",
                    {"fine_tune_type": "lora", "num_layers": 8, "lora_parameters": LORA},
                )
                deltas = [
                    mx.max(mx.abs(v.astype(mx.float32) - initial[k].astype(mx.float32)))
                    for k, v in tree_flatten(model.trainable_parameters())
                ]
                mx.eval(*deltas)
                deltas = [float(x.item()) for x in deltas]
                require(
                    all(math.isfinite(x) for x in deltas) and (update == 0 or max(deltas) > 0),
                    "adapter did not change finitely",
                )
                entry = {
                    "step": update,
                    "relative_path": relative,
                    "adapter_sha256": digest(pending / "adapters.safetensors"),
                    "quality": q,
                    "validation_loss": loss,
                    "changed_adapter_tensors": sum(x > 0 for x in deltas),
                    "max_adapter_delta_from_M13": max(deltas),
                }
                selection = advance_selection(state["selection"], entry)
                elapsed = prior_elapsed + time.monotonic() - started
                state = {
                    "next_index": update,
                    "order_sha256": digest(RUN / "frozen/train.jsonl"),
                    "plan_sha256": expected,
                    "selection": selection,
                    "totals": dict(totals),
                    "elapsed_seconds": elapsed,
                    "rng_policy": "unit_seed_42_dropout_0_greedy",
                    "python_and_numpy_rng": "not used; order already frozen",
                    "update_ledger_sha256_at_checkpoint": digest(log),
                    "update_ledger_bytes_at_checkpoint": log.stat().st_size,
                    "probe_summary_sha256": digest(probe_dir / "summary.json"),
                }
                persist(pending / "state.json", state)
                artifacts = {p.name: digest(p) for p in pending.iterdir() if p.is_file()}
                persist(
                    pending / "checkpoint.json",
                    {
                        "plan_sha256": expected,
                        "step": update,
                        "artifacts": artifacts,
                        "optimizer_step": int(optimizer.step.item()),
                        "entry": entry,
                    },
                )
                require(not final.exists(), "checkpoint already exists")
                pending.rename(final)
                fd = os.open(final.parent, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
                append(
                    log,
                    {
                        "stage": "checkpoint_saved",
                        **entry,
                        "checkpoint_sha256": digest(final / "checkpoint.json"),
                        "best_step": selection["best"]["step"],
                        "no_meaningful_improvement": selection["no_meaningful_improvement"],
                        "elapsed_training_seconds": elapsed,
                        **memory(),
                    },
                )
                print(
                    f"M18 checkpoint {update}: nonempty "
                    f"{q['nonempty_reference_joint_correct']}/120; "
                    f"joint {q['joint_exact_count']}/160; best {selection['best']['step']}",
                    flush=True,
                )

            if resume_step is None:
                value, q, directory = evaluate(0)
                checkpoint(0, value, q, directory)
                median_step = plan["runtime_projection"]["historical_M13_median_optimizer_seconds"]
                projected_remaining = (
                    2400 * median_step
                    + 12 * read(directory / "summary.json")["elapsed_seconds"]
                    + 900
                )
                append(
                    log,
                    {
                        "stage": "budget_projection",
                        "historical_optimizer_median_seconds": median_step,
                        "observed_selection_seconds": read(directory / "summary.json")[
                            "elapsed_seconds"
                        ],
                        "projected_remaining_seconds": projected_remaining,
                        "registered_limit_seconds": 18000,
                    },
                )
                require(
                    projected_remaining + time.monotonic() - started <= 18000,
                    "measured probe cost cannot support the approved run; stop before updates",
                )
            reason = "update_budget"
            for update in range(step + 1, 2401):
                require(
                    prior_elapsed + time.monotonic() - started < 18000,
                    "registered training time budget reached",
                )
                source, tokens, offset = training[update - 1]
                require(source == order[update - 1], "training order drift")
                append(log, {"stage": "update_started", "step": update, "source_id": source})
                mx.random.seed(42)
                model.train()
                before = time.monotonic()
                (loss, count), grad = loss_and_grad(model, *batch(tokens, offset))
                mx.eval(loss, count, grad)
                value, n = float(loss.item()), int(count.item())
                require(
                    math.isfinite(value) and n == len(tokens) - offset > 0 and finite(grad),
                    "nonfinite training loss/gradient or incorrect completion mask",
                )
                clipped, norm = optim.clip_grad_norm(grad, max_norm=1.0)
                mx.eval(clipped, norm)
                norm_value = float(norm.item())
                require(math.isfinite(norm_value) and finite(clipped), "nonfinite clipped gradient")
                memory()
                optimizer.update(model, clipped)
                mx.eval(model.trainable_parameters(), optimizer.state)
                require(
                    int(optimizer.step.item()) == update
                    and finite(model.trainable_parameters())
                    and finite(optimizer.state),
                    "optimizer step/nonfinite state failure",
                )
                totals["loss_sum"] += value * n
                totals["supervised_tokens"] += n
                totals["interval_loss_sum"] += value * n
                totals["interval_tokens"] += n
                step = update
                report["completed_updates"] = step
                append(
                    log,
                    {
                        "stage": "update",
                        "step": step,
                        "source_id": source,
                        "loss": value,
                        "supervised_tokens": n,
                        "tokens": len(tokens),
                        "gradient_norm": norm_value,
                        "elapsed_seconds": time.monotonic() - before,
                        "finite_gradients_and_state": True,
                        **memory(),
                    },
                )
                del grad, clipped, norm, loss, count
                if step % 25 == 0:
                    print(f"M18 {step}/2400 updates", flush=True)
                if step % 200:
                    continue
                verify(expected)
                value, q, directory = evaluate(step)
                interval = totals["interval_loss_sum"] / totals["interval_tokens"]
                totals["interval_loss_sum"] = 0.0
                totals["interval_tokens"] = 0
                checkpoint(step, value, q, directory)
                append(log, {"stage": "interval_training_loss", "step": step, "loss": interval})
                if early_stop(step, state["selection"]):
                    reason = "registered_semantic_early_stop"
                    break
            require(
                verify_model() == plan["verified_base_files_sha256"], "frozen base files changed"
            )
            best = state["selection"]["best"]
            selected_path = INIT if best["step"] == 0 else TRAINING / best["relative_path"]
            selected = {
                "plan_sha256": expected,
                "selected_additional_updates": best["step"],
                "adapter": nlu._adapter_info(selected_path),
                "selected_quality": best["quality"],
                "selection_state_checkpoint": state["selection"]["entries"][-1]["relative_path"],
                "fallback_to_M13": best["step"] == 0,
                "selection_rule": plan["selection"],
            }
            persist(RUN / "selected-checkpoint.json", selected)
            report.update(
                status="completed",
                stop_reason=reason,
                completed_updates=step,
                selected_additional_updates=best["step"],
                last_durable_update=state["next_index"],
                selection=state["selection"],
                training_loss_token_weighted=totals["loss_sum"] / totals["supervised_tokens"],
                total_supervised_tokens=totals["supervised_tokens"],
                **memory(),
            )
    except Exception as exc:
        report.update(
            error=f"{type(exc).__name__}: {exc}",
            completed_updates=step,
            last_durable_update=state.get("next_index") if state else None,
        )
        append(log, {"stage": "training_failed", **report})
    report["elapsed_seconds"] = prior_elapsed + time.monotonic() - started
    report["events_sha256"] = digest(log)
    persist(TRAINING / "result.json", report)
    return 0 if report["status"] == "completed" else 1


def interrupted(signum, _frame):
    raise InterruptedError(f"received {signal.Signals(signum).name}; preserve the durable boundary")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sha256", required=True)
    p.add_argument("--resume-step", type=int)
    a = p.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return train(a.sha256, a.resume_step)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    raise SystemExit(main())
