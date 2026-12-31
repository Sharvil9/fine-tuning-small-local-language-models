"""MASSIVE training input and completion-mask guards."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_massive_qlora import encode_record, read_records  # noqa: E402


class FixtureTokenizer:
    def __init__(self, full=(1, 2, 3, 4, 5)):
        self.full = list(full)

    def apply_chat_template(self, messages, *, add_generation_prompt, **settings):
        assert settings["truncation"] is False
        assert len(messages) == (1 if add_generation_prompt else 2)
        return [1, 2, 3] if add_generation_prompt else self.full


def test_repeated_slots_contribute_to_an_untruncated_completion():
    target = {
        "intent": "lists_createoradd",
        "slots": [{"name": "list_item", "value": "milk"}] * 2,
    }
    row = {
        "source_id": "massive:en-US:1",
        **target,
        "messages": [
            {"role": "user", "content": "add milk and milk"},
            {"role": "assistant", "content": json.dumps(target)},
        ],
    }
    assert encode_record(row, FixtureTokenizer(), 5) == (row["source_id"], [1, 2, 3, 4, 5], 3)
    with pytest.raises(ValueError, match="untruncated record exceeds 4"):
        encode_record(row, FixtureTokenizer(), 4)
    with pytest.raises(ValueError, match="misaligned completion"):
        encode_record(row, FixtureTokenizer((1, 3, 2, 4, 5)), 5)
    row["messages"][1]["content"] = json.dumps({**target, "slots": target["slots"][:1]})
    with pytest.raises(ValueError, match="target differs"):
        encode_record(row, FixtureTokenizer(), 5)


def test_training_rejects_wrong_source_partition_and_duplicate_ids(tmp_path):
    path = tmp_path / "input.jsonl"
    row = {"source_id": "massive:en-US:1", "source_partition": "dev", "locale": "en-US"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert read_records(path, "dev") == [row]
    with pytest.raises(ValueError, match="expected only English MASSIVE train"):
        read_records(path, "train")
    path.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate source IDs"):
        read_records(path, "dev")
