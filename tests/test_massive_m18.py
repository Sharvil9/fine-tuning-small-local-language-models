"""M18 selection, seal and exactly-once recovery invariants; no Gemma training."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_massive_m18 as run  # noqa: E402
import train_massive_m18 as train  # noqa: E402


def quality(**changes):
    return {
        "nonempty_reference_joint_correct": 48,
        "joint_exact_count": 72,
        "slot_f1": 0.60,
        "intent_correct_count": 128,
        "no_slot_joint_correct": 24,
        "validator_correct": 159,
        **changes,
    }


def entry(step, **changes):
    return {"step": step, "quality": quality(**changes)}


def test_format_only_gain_cannot_replace_start_and_guardrails_reject_regressions():
    baseline = quality()
    assert not train.eligible(quality(joint_exact_count=76, slot_f1=0.70), baseline)
    assert train.eligible(quality(nonempty_reference_joint_correct=49), baseline)
    for key, value in [
        ("intent_correct_count", 124),
        ("no_slot_joint_correct", 22),
        ("validator_correct", 157),
    ]:
        assert not train.eligible(
            quality(nonempty_reference_joint_correct=60, **{key: value}), baseline
        )


def test_tiebreaks_select_but_do_not_reset_meaningful_improvement_counter():
    state = train.advance_selection(None, entry(0))
    state = train.advance_selection(
        state, entry(200, nonempty_reference_joint_correct=49, joint_exact_count=73)
    )
    assert state["best"]["step"] == 200 and state["no_meaningful_improvement"] == 0
    for step in [400, 600, 800, 1000]:
        state = train.advance_selection(
            state, entry(step, nonempty_reference_joint_correct=49, joint_exact_count=74)
        )
    assert state["best"]["step"] == 400  # earliest exact tie wins
    assert state["no_meaningful_improvement"] == 4
    assert not train.early_stop(1000, state)
    state = train.advance_selection(
        state, entry(1200, nonempty_reference_joint_correct=49, joint_exact_count=74)
    )
    assert train.early_stop(1200, state)
    state = train.advance_selection(
        state, entry(1400, nonempty_reference_joint_correct=50, joint_exact_count=75)
    )
    assert state["no_meaningful_improvement"] == 0 and not train.early_stop(1400, state)


@pytest.mark.parametrize(
    "tail",
    [
        {"stage": "update_started", "step": 3, "source_id": "c"},
        {"stage": "update", "step": 3, "source_id": "c"},
    ],
)
def test_any_consumed_or_ambiguous_tail_forbids_checkpoint_replay(tail):
    events = [
        {"stage": stage, "step": step, "source_id": source}
        for step, source in enumerate(["a", "b"], 1)
        for stage in ["update_started", "update"]
    ]
    train.recovery_prefix(events, ["a", "b", "c"], 2)
    with pytest.raises(ValueError):
        train.recovery_prefix(events + [tail], ["a", "b", "c"], 2)
    with pytest.raises(ValueError):
        train.recovery_prefix(events, ["b", "a", "c"], 2)


def test_no_comparison_data_is_opened_without_sealed_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUN", tmp_path)
    monkeypatch.setattr(run, "verify", lambda _: {})

    def forbidden(_):
        raise AssertionError("comparison data opened before selection")

    monkeypatch.setattr(run, "rows", forbidden)
    with pytest.raises(FileNotFoundError):
        run.score("fixture-sha")


def test_actual_small_adam_state_roundtrip_preserves_next_update(monkeypatch, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    from mlx import optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    model = nn.Linear(2, 1, bias=False)
    model.weight = mx.array([[0.25, -0.5]])
    optimizer = optim.Adam(**run.ADAM)
    optimizer.init(model.trainable_parameters())
    gradients = {"weight": mx.array([[0.1, -0.2]])}
    for _ in range(3):
        optimizer.update(model, gradients)
    mx.eval(model.trainable_parameters(), optimizer.state)
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    mx.save_safetensors(
        str(directory / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    mx.save_safetensors(
        str(directory / "optimizer.safetensors"), dict(tree_flatten(optimizer.state))
    )
    ledger = b'{"stage":"fixture"}\n'
    (tmp_path / "events.jsonl").write_bytes(ledger)
    state = {
        "rng_policy": "unit_seed_42_dropout_0_greedy",
        "update_ledger_bytes_at_checkpoint": len(ledger),
        "update_ledger_sha256_at_checkpoint": hashlib.sha256(ledger).hexdigest(),
    }
    (directory / "state.json").write_text(json.dumps(state))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    (directory / "checkpoint.json").write_text(json.dumps({"artifacts": files}))
    optimizer.update(model, gradients)
    mx.eval(model.trainable_parameters(), optimizer.state)
    expected = dict(tree_flatten(model.trainable_parameters()))
    restored = nn.Linear(2, 1, bias=False)
    fresh = optim.Adam(**run.ADAM)
    fresh.init(restored.trainable_parameters())
    monkeypatch.setattr(train, "TRAINING", tmp_path)
    train.restore(restored, fresh, directory, 3, mx, tree_flatten, tree_unflatten)
    fresh.update(restored, gradients)
    mx.eval(restored.trainable_parameters(), fresh.state)
    actual = dict(tree_flatten(restored.trainable_parameters()))
    assert all(bool(mx.all(actual[k] == v).item()) for k, v in expected.items())
    assert int(fresh.step.item()) == 4
