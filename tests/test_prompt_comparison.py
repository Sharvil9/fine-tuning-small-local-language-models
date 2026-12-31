import importlib.util
import json
import sys

import pytest

from project01 import intent_slots as nlu
from project01 import prompt_experiment as intervention

sys.path.insert(0, str(nlu.ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "m17_runner", nlu.ROOT / "scripts/run_prompt_comparison.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_original_prompt_is_unchanged_and_six_shots_have_provenance():
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    prompt = intervention.load_spec()
    assert intervention.messages("hello", "original", labels) == nlu.make_messages("hello", labels)
    messages = intervention.messages("hello", "enhanced", labels, prompt)
    assert len(messages) == 13
    assert [m["role"] for m in messages] == ["user", "assistant"] * 6 + ["user"]
    assert all(row["source_id"].startswith("massive:en-US:") for row in prompt["demonstrations"])
    assert "hello" in messages[-1]["content"]
    assert "Intent definitions:" in messages[0]["content"]


def test_context_guard_rejects_without_truncating():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["truncation"] is False
            return [1] * intervention.CONTEXT_LIMIT

    with pytest.raises(ValueError, match="no truncation"):
        intervention.tokens(
            Tokenizer(),
            "hello",
            "enhanced",
            nlu.load_labels(nlu.DEFAULT_LABELS),
            intervention.load_spec(),
        )


def test_existing_invalid_saved_output_is_not_repaired_or_dropped(tmp_path):
    (tmp_path / "cases").mkdir()
    record = {
        "index": 0,
        "source_id": "x",
        "condition": "B",
        "plan_sha256": "p",
        "prompt_token_ids": [1, 2],
        "output": "invalid raw response",
    }
    path = tmp_path / "cases/00000.json"
    path.write_text(json.dumps(record))
    cohort = [{"source_id": "x"}]
    vectors = [{"prompt_token_ids": [1, 2]}]
    assert runner.saved_cases(tmp_path, cohort, vectors, "p", "B")[0]["output"] == record["output"]
    with pytest.raises(ValueError):
        runner.saved_cases(tmp_path, cohort, [{"prompt_token_ids": [2]}], "p", "B")


def test_exact_empty_slots_require_structurally_valid_output():
    rows = [
        {"source_id": "a", "utterance": "hello", "intent": "i", "slots": []},
        {
            "source_id": "b",
            "utterance": "tomorrow",
            "intent": "i",
            "slots": [{"name": "date", "value": "tomorrow"}],
        },
    ]
    predictions = [
        {"source_id": "a", "output": "not JSON", "finish_reason": "stop"},
        {"source_id": "b", "output": '{"intent":"i","slots":[]}', "finish_reason": "stop"},
    ]
    _, cases = nlu.score_predictions(rows, predictions, {"intents": ["i"], "slots": ["date"]})
    extra = runner.extra_metrics(rows, cases)
    assert extra["exact_slot_multiset_accuracy"] == 0
    assert extra["nonempty_reference_count"] == 1
    assert extra["nonempty_reference_joint_accuracy"] == 0


def test_allocation_manifest_ids_are_disjoint_and_future_reserve_intact():
    path = runner.RUN / "allocation/manifest.json"
    if not path.exists():
        pytest.skip("requires local frozen allocation manifest")
    allocation = json.loads(path.read_text())
    groups = {key: set(value["source_ids"]) for key, value in allocation["groups"].items()}
    assert sorted(map(len, groups.values())) == [100, 160, 400, 478]
    assert len(set.union(*groups.values())) == 1138
    assert not set.union(*groups.values()) & set(allocation["exposed_development_ids"])
    assert allocation["groups"]["comparison"]["distribution"]["slot_buckets"] == {
        "0": 122,
        "1": 185,
        "2": 93,
    }


@pytest.mark.parametrize("condition,expected_tensors", [("A", 0), ("C", 112)])
def test_recover_after_compiled_journal_without_regeneration(
    tmp_path, monkeypatch, condition, expected_tensors
):
    phase = tmp_path / "comparison"
    folder = phase / condition
    (folder / "cases").mkdir(parents=True)
    (folder / "attempts/old").mkdir(parents=True)
    record = {
        "index": 0,
        "source_id": "x",
        "condition": condition,
        "plan_sha256": "p",
        "prompt_token_ids": [1, 2],
        "output": "invalid raw response",
        "finish_reason": "stop",
        "prompt_tokens": 2,
        "peak_mlx_bytes": 10,
        "attempt_id": "old",
        "elapsed_seconds": 1,
    }
    (folder / "cases/00000.json").write_text(json.dumps(record))
    journal = json.dumps(record) + "\n"
    (folder / "predictions.jsonl").write_text(journal)
    (folder / "attempts/old/summary.json").write_text(
        json.dumps({"adapter_tensors_verified": expected_tensors, "peak_mlx_bytes": 10})
    )
    (phase / "cases.jsonl").write_text(json.dumps({"source_id": "x"}) + "\n")
    (phase / "original-vectors.jsonl").write_text(json.dumps({"prompt_token_ids": [1, 2]}) + "\n")
    plan = {
        "conditions": {
            condition: {
                "adapter": {"weights_sha256": "fixture"} if expected_tensors else None,
                "prompt": "original",
            }
        }
    }
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "verify", lambda *_: plan)
    monkeypatch.setattr(nlu, "_load_model", lambda *_: pytest.fail("must not regenerate"))
    runner.benchmark(phase / "plan.json", condition, "p", True)
    assert (folder / "predictions.jsonl").read_text() == journal
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["adapter_tensors_verified"] == expected_tensors
    assert summary["peak_mlx_bytes"] == 10
