"""Fake tokenizers test audit behavior; no model or benchmark metrics are used."""

import json

import pytest

from project01.token_audit import audit_token_lengths


def record(index: int = 0, *, user: str = "xy", answer: str = "z") -> dict:
    return {
        "source_id": f"train_spider.json:{index}",
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
    }


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, return_dict, add_generation_prompt=False):
        assert tools is None
        assert return_dict is False
        user = messages[0]["content"]
        prefix = [1, *(ord(char) for char in user), 2]
        if len(messages) == 1:
            assert add_generation_prompt
            return prefix
        assert not add_generation_prompt
        return [*prefix, *(ord(char) for char in messages[1]["content"]), 3]


def test_exact_length_allowed_and_nearest_rank_percentiles() -> None:
    report = audit_token_lengths(
        FakeTokenizer(), [record(0, user="a"), record(1, user="abcd")], max_seq_length=8
    )
    assert report["ready_for_training"] is True
    assert report["record_count"] == report["tokenized_count"] == 2
    assert report["total_token_lengths"] == {"p50": 5, "p95": 8, "p99": 8, "max": 8}
    assert report["prompt_token_lengths"]["max"] == 6
    assert report["prompt_character_lengths"] == {"p50": 1, "p95": 4, "p99": 4, "max": 4}
    assert report["overflow_count"] == report["alignment_mismatch_count"] == 0


def test_overflow_detected_without_truncating() -> None:
    report = audit_token_lengths(FakeTokenizer(), [record()], max_seq_length=5)
    assert report["overflow_source_ids"] == ["train_spider.json:0"]
    assert report["total_token_lengths"]["max"] == 6
    assert report["ready_for_training"] is False


def test_prompt_must_be_prefix_of_full_input() -> None:
    class Misaligned(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            output = super().apply_chat_template(messages, **kwargs)
            return output if len(messages) == 1 else [99, *output]

    report = audit_token_lengths(Misaligned(), [record()], max_seq_length=100)
    assert report["alignment_mismatch_source_ids"] == ["train_spider.json:0"]
    assert not report["ready_for_training"]


def test_inference_prompt_must_match_training_mask_offset() -> None:
    class NonDeterministic(FakeTokenizer):
        calls = 0

        def apply_chat_template(self, messages, **kwargs):
            output = super().apply_chat_template(messages, **kwargs)
            if len(messages) == 1:
                self.calls += 1
                if self.calls == 2:
                    return [*output, 42]
            return output

    report = audit_token_lengths(NonDeterministic(), [record()], max_seq_length=100)
    assert report["alignment_mismatch_count"] == 1
    assert not report["ready_for_training"]


def test_template_that_discards_target_is_rejected() -> None:
    class DropsAssistant(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if len(messages) == 2:
                messages = [messages[0], {**messages[1], "content": ""}]
            return super().apply_chat_template(messages, **kwargs)

    report = audit_token_lengths(DropsAssistant(), [record()], max_seq_length=100)
    assert report["empty_completion_count"] == 1
    assert not report["ready_for_training"]


def test_no_completion_tokens_is_rejected() -> None:
    class EmptyContinuation(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            output = super().apply_chat_template(messages, **kwargs)
            return output if len(messages) == 1 else output[:4]

    report = audit_token_lengths(EmptyContinuation(), [record()], max_seq_length=100)
    assert report["empty_completion_count"] == 1
    assert not report["ready_for_training"]


def test_tokenizer_error_fails_closed_without_leaking_input() -> None:
    class Fails(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            raise RuntimeError(messages[0]["content"])

    report = audit_token_lengths(Fails(), [record(user="private text")], max_seq_length=100)
    assert report["error_count"] == 1
    assert report["errors"] == [{"source_id": "train_spider.json:0", "error_type": "RuntimeError"}]
    assert "private text" not in json.dumps(report)
    assert not report["ready_for_training"]


def test_malformed_or_empty_input_never_reports_ready() -> None:
    assert not audit_token_lengths(FakeTokenizer(), [], max_seq_length=10)["ready_for_training"]
    malformed = {"source_id": "train_spider.json:1", "messages": []}
    report = audit_token_lengths(FakeTokenizer(), [malformed], max_seq_length=10)
    assert report["error_count"] == 1
    assert not report["ready_for_training"]


@pytest.mark.parametrize("limit", [0, -1, True, 3.1, None])
def test_invalid_limits_fail(limit) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        audit_token_lengths(FakeTokenizer(), [record()], max_seq_length=limit)


def test_frozen_or_unknown_source_and_duplicate_ids_rejected() -> None:
    row = record()
    with pytest.raises(ValueError, match="only prepared train_spider"):
        audit_token_lengths(FakeTokenizer(), [{**row, "source_id": "dev.json:0"}], 100)
    with pytest.raises(ValueError, match="duplicate source_id"):
        audit_token_lengths(FakeTokenizer(), [row, row], 100)


def test_non_tokenized_or_batched_template_output_rejected() -> None:
    class Invalid(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return [[1, 2]]

    report = audit_token_lengths(Invalid(), [record()], max_seq_length=100)
    assert report["error_count"] == 1
    assert not report["ready_for_training"]


def test_process_matches_installed_mlx_lm_chat_dataset() -> None:
    datasets = pytest.importorskip("mlx_lm.tuner.datasets")
    tokenizer = FakeTokenizer()
    row = record()
    dataset = datasets.ChatDataset([row], tokenizer, chat_key="messages", mask_prompt=True)
    full, offset = dataset.process(row)
    report = audit_token_lengths(tokenizer, [row], max_seq_length=100)
    assert report["total_token_lengths"]["max"] == len(full)
    assert report["prompt_token_lengths"]["max"] == offset
    assert report["ready_for_training"]
