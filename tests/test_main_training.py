"""Data and stopping guards for the approved one-pass runner."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_main_training import (  # noqa: E402
    ADAM,
    LORA,
    NUM_LAYERS,
    ORIGINAL_SOURCE,
    digest,
    early_stopping,
    encode_record,
    frozen_order,
    import_resume_history,
    restore_training_state,
    resume_history,
)


def test_frozen_order_is_unique_seeded_and_independent_of_input_order():
    source_ids = [f"train_spider.json:{index}" for index in range(5695)]
    ordered = frozen_order(source_ids)
    assert set(ordered) == set(source_ids)
    assert len(ordered) == len(source_ids)
    assert ordered != source_ids
    assert frozen_order(reversed(source_ids)) == ordered
    with pytest.raises(ValueError, match="unique full pass"):
        frozen_order(source_ids[:-1] + [source_ids[0]])


def test_early_stopping_requires_consecutive_strict_deterioration_from_best():
    best, consecutive = early_stopping(1.0, 1.050001, 0)
    assert (best, consecutive) == (1.0, 1)
    best, consecutive = early_stopping(best, 1.05, consecutive)
    assert (best, consecutive) == (1.0, 0)
    best, consecutive = early_stopping(best, 0.9, consecutive)
    assert (best, consecutive) == (0.9, 0)
    for loss in (0.96, 0.97, 0.98):
        best, consecutive = early_stopping(best, loss, consecutive)
    assert (best, consecutive) == (0.9, 3)
    with pytest.raises(ValueError, match="nonfinite"):
        early_stopping(best, float("nan"), consecutive)


class FixtureTokenizer:
    def __init__(self, prompt_length):
        self.prompt_length = prompt_length

    def apply_chat_template(self, messages, *, add_generation_prompt, **settings):
        assert settings == {
            "tools": None,
            "tokenize": True,
            "truncation": False,
            "return_dict": False,
        }
        prefix = list(range(self.prompt_length))
        if add_generation_prompt:
            return prefix
        return prefix + ([88, 89] if messages[1]["content"] else []) + [90]


def test_encoding_keeps_complete_schema_prefix_and_sql_targets_or_fails():
    row = {
        "source_id": "train_spider.json:17",
        "db_id": "test",
        "messages": [
            {"role": "user", "content": "schema and question"},
            {"role": "assistant", "content": "SELECT 1"},
        ],
    }
    audit = {"db_id": "test", "full_tokens": 3072, "prompt_tokens": 3069, "supervised_tokens": 3}
    source, tokens, offset = encode_record(row, FixtureTokenizer(3069), audit)
    assert source == row["source_id"] and offset == 3069
    assert tokens[:offset] == list(range(3069)) and tokens[offset:] == [88, 89, 90]
    with pytest.raises(ValueError, match="excess length"):
        encode_record(row, FixtureTokenizer(3070), audit)
    with pytest.raises(ValueError, match="differs from approved audit"):
        encode_record(row, FixtureTokenizer(3068), audit)


@pytest.fixture
def recoverable_run(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    checkpoint = source / "checkpoints/step-00100"
    checkpoint.mkdir(parents=True)

    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    for name in ("adapters.safetensors", "optimizer.safetensors"):
        (checkpoint / name).write_bytes(b"hash-only fixture, not model evidence")
    write(
        checkpoint / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": NUM_LAYERS,
            "lora_parameters": LORA,
        },
    )
    saved = {"step": 100, "relative_path": "checkpoints/step-00100", "validation_loss": 1.1}
    for key, name in (
        ("adapter_sha256", "adapters.safetensors"),
        ("optimizer_sha256", "optimizer.safetensors"),
        ("adapter_config_sha256", "adapter_config.json"),
    ):
        saved[key] = digest(checkpoint / name)
    write(checkpoint / "checkpoint.json", saved)
    saved["checkpoint_manifest_sha256"] = digest(checkpoint / "checkpoint.json")
    training = [(f"train_spider.json:{i}", [1, 2], 1) for i in range(200)]
    write(source / "training_order.json", {"source_ids": [row[0] for row in training]})
    write(source / "validation_probes.json", {"source_ids": ["probe"]})
    config = {
        "script_sha256": digest(ORIGINAL_SOURCE),
        "base_run": {"identity": "fixed"},
        "optimizer": {"name": "Adam", **ADAM},
        "training_order_sha256": digest(source / "training_order.json"),
        "validation_probes_sha256": digest(source / "validation_probes.json"),
    }
    write(source / "configuration.json", config)
    error = {"type": "BrokenPipeError", "message": "[Errno 32] Broken pipe"}
    history = [
        {"stage": "started", "pid": 1, "time": 1},
        {"stage": "validation_loss", "step": 0, "loss": 1.0, "time": 2},
    ]
    history.extend(
        {
            "stage": "update",
            "step": i + 1,
            "source_id": row[0],
            "tokens": 2,
            "supervised_tokens": 1,
            "loss": 1.0,
            "gradient_norm": 0.1,
            "peak_mlx_bytes": 100,
            "time": i + 3,
        }
        for i, row in enumerate(training[:100])
    )
    history.extend(
        [
            {"stage": "validation_loss", "step": 100, "loss": 1.1, "time": 103},
            {"stage": "checkpoint_saved", **saved, "consecutive_deterioration": 1, "time": 104},
            {"stage": "failed", "error": error, "completed_updates": 100, "time": 105},
        ]
    )
    (source / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    result = {
        "status": "failed",
        "stop_reason": "guard_or_runtime_failure",
        "error": error,
        "configuration_sha256": digest(source / "configuration.json"),
        "event_log_sha256": digest(source / "events.jsonl"),
        "base_run": config["base_run"],
        "training_order_sha256": config["training_order_sha256"],
        "checkpoints": [saved],
        "final_checkpoint": saved,
        "best_checkpoint": saved,
        "completed_updates": 100,
        "last_attempted_step": 100,
        "initial_validation_loss": 1.0,
    }
    write(source / "result.json", result)
    return source, config, training, history, result


def test_resume_preserves_exact_history_and_does_not_replay_updates(recoverable_run, tmp_path):
    source, config, training, _, _ = recoverable_run
    recovered = resume_history(source, config, training)
    assert recovered["step"] == 100 and recovered["consecutive"] == 1
    assert recovered["best"] == 1.0
    assert training[recovered["step"]][0] == "train_spider.json:100"
    before = digest(source / "events.jsonl")
    target = tmp_path / "new"
    target.mkdir()
    (target / "events.jsonl").write_text('{"stage":"started","pid":2}\n')
    import_resume_history(recovered, target)
    entries = [json.loads(line) for line in (target / "events.jsonl").read_text().splitlines()]
    assert entries[0] == {"stage": "started", "pid": 2}
    updates = [row for row in entries if row["stage"] == "update"]
    assert len(updates) == 100 and all(row["imported_from"] == str(source) for row in updates)
    assert before == digest(source / "events.jsonl")
    for file, expected in recovered["checkpoint_files"].items():
        assert digest(target / file.relative_to(source)) == expected


@pytest.mark.parametrize("mutation", ["config", "failure", "duplicate", "unsaved", "artifact"])
def test_resume_rejects_incompatible_or_uncheckpointed_history(recoverable_run, mutation):
    source, config, training, history, result = recoverable_run
    config = copy.deepcopy(config)
    if mutation == "config":
        config["optimizer"]["learning_rate"] = 2e-5
    elif mutation == "failure":
        result["error"]["type"] = "ValueError"
    elif mutation == "duplicate":
        history[3]["source_id"] = history[2]["source_id"]
    elif mutation == "unsaved":
        result["last_attempted_step"] = 101
    else:
        (source / "checkpoints/step-00100/optimizer.safetensors").write_bytes(b"changed")
    (source / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    result["event_log_sha256"] = digest(source / "events.jsonl")
    (source / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        resume_history(source, config, training)


def test_real_adam_save_restore_matches_uninterrupted_next_update(tmp_path):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    with mx.stream(mx.cpu):
        mx.random.seed(42)
        model = nn.Linear(2, 2)
        optimizer = optim.Adam(**ADAM)
        optimizer.init(model.trainable_parameters())
        gradients = {
            key: mx.ones_like(value) * 0.25 for key, value in model.trainable_parameters().items()
        }
        for _ in range(5):
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state)
        mx.save_safetensors(
            str(tmp_path / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))
        )
        mx.save_safetensors(
            str(tmp_path / "optimizer.safetensors"), dict(tree_flatten(optimizer.state))
        )
        fresh = nn.Linear(2, 2)
        fresh_optimizer = optim.Adam(**ADAM)
        fresh_optimizer.init(fresh.trainable_parameters())
        proof = restore_training_state(
            fresh, fresh_optimizer, tmp_path, 5, mx, tree_flatten, tree_unflatten
        )
        assert proof["optimizer_step"] == 5 and proof["exact_tensor_equality"]
        optimizer.update(model, gradients)
        fresh_optimizer.update(fresh, gradients)
        mx.eval(model.parameters(), fresh.parameters(), optimizer.state, fresh_optimizer.state)
        assert int(fresh_optimizer.step.item()) == 6
        for expected, restored in (
            (model.parameters(), fresh.parameters()),
            (optimizer.state, fresh_optimizer.state),
        ):
            expected, restored = dict(tree_flatten(expected)), dict(tree_flatten(restored))
            assert expected.keys() == restored.keys()
            assert all(
                bool(mx.all(value == restored[key]).item()) for key, value in expected.items()
            )
        with pytest.raises(ValueError, match="step or learning rate"):
            restore_training_state(
                fresh, fresh_optimizer, tmp_path, 6, mx, tree_flatten, tree_unflatten
            )
