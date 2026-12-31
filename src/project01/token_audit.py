"""Offline, dependency-injected token-length and prompt-mask audit.

The caller must supply an already-authorized, locally loaded tokenizer. This
module does not load, acquire, or authenticate for any model or tokenizer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any


def _percentiles(lengths: list[int]) -> dict[str, int | None]:
    """Return nearest-rank p50/p95/p99; empty sets have no quantiles."""
    if not lengths:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(lengths)
    return {
        f"p{percent}": ordered[math.ceil(percent * len(ordered) / 100) - 1]
        for percent in (50, 95, 99)
    } | {"max": ordered[-1]}


def _tokens(value: Any) -> list[int]:
    """Require an unbatched list of integer tokens; never guess at shape."""
    if not isinstance(value, (list, tuple)) or any(type(token) is not int for token in value):
        raise ValueError("chat template must return an unbatched list of integer token IDs")
    return list(value)


def audit_token_lengths(
    tokenizer: Any,
    records: Iterable[dict[str, Any]],
    max_seq_length: int,
) -> dict[str, Any]:
    """Audit prepared train/internal-validation records using MLX-LM chat semantics.

    MLX-LM 0.32.2 ChatDataset.process renders the complete messages with
    ``tools=None, return_dict=False`` and calculates the masked prompt offset
    by rendering messages except the final assistant using
    ``add_generation_prompt=True``. We repeat that inference prompt call to
    detect nondeterministic templates, verify it is a prefix of the full input,
    and ensure the assistant content contributes tokens. No truncation is
    requested or applied in the audit.

    Only source IDs from train_spider.json are permitted, which covers the
    training and internal-validation partitions while rejecting public dev.
    The returned report contains IDs and lengths, never record text or tokens.
    ``ready_for_training`` is false for any problem or an empty input.
    """
    if type(max_seq_length) is not int or max_seq_length < 1:
        raise ValueError("max_seq_length must be a positive integer")
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise TypeError("tokenizer must provide apply_chat_template")

    lengths: list[int] = []
    prompt_lengths: list[int] = []
    prompt_characters: list[int] = []
    overflowing: list[str] = []
    misaligned: list[str] = []
    empty_completions: list[str] = []
    errors: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    count = 0

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each record must be an object with a source_id")
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not re.fullmatch(r"train_spider\.json:\d+", source_id):
            raise ValueError("only prepared train_spider.json records may be audited")
        if source_id in seen_ids:
            raise ValueError(f"duplicate source_id: {source_id}")
        seen_ids.add(source_id)
        count += 1

        try:
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) != 2:
                raise ValueError("expected exactly a user message and an assistant message")
            if not all(isinstance(message, dict) for message in messages):
                raise ValueError("chat messages must be objects")
            user, assistant = messages
            if user.get("role") != "user" or assistant.get("role") != "assistant":
                raise ValueError("expected user then assistant roles")
            if not all(
                isinstance(message.get("content"), str) and message["content"].strip()
                for message in messages
            ):
                raise ValueError("user and assistant content must be nonempty")
            if record.get("tools") is not None:
                raise ValueError("tool-call data is outside this experiment")
            prompt_characters.append(len(user["content"]))

            # This matches mlx_lm.tuner.datasets.ChatDataset.process(mask_prompt=True).
            full = _tokens(tokenizer.apply_chat_template(messages, tools=None, return_dict=False))
            mask_prefix = _tokens(
                tokenizer.apply_chat_template(
                    messages[:-1], tools=None, add_generation_prompt=True, return_dict=False
                )
            )
            offset = len(mask_prefix)
            inference_prefix = _tokens(
                tokenizer.apply_chat_template(
                    messages[:-1], tools=None, add_generation_prompt=True, return_dict=False
                )
            )
            empty_messages = [user, {**assistant, "content": ""}]
            empty_full = _tokens(
                tokenizer.apply_chat_template(empty_messages, tools=None, return_dict=False)
            )

            lengths.append(len(full))
            prompt_lengths.append(len(inference_prefix))
            if len(full) > max_seq_length:
                overflowing.append(source_id)
            if (
                offset != len(inference_prefix)
                or mask_prefix != inference_prefix
                or full[:offset] != inference_prefix
            ):
                misaligned.append(source_id)
            # Reject an empty continuation or a template that silently drops
            # assistant content while adding only terminal/special tokens.
            if offset >= len(full) or full == empty_full:
                empty_completions.append(source_id)
        except Exception as exc:
            # Preserve error type only: third-party errors can echo private text.
            errors.append({"source_id": source_id, "error_type": type(exc).__name__})

    return {
        "format_version": 1,
        "method": "mlx-lm-0.32.2-chat-mask-prompt",
        "percentile_method": "nearest-rank",
        "max_seq_length": max_seq_length,
        "record_count": count,
        "tokenized_count": len(lengths),
        "total_token_lengths": _percentiles(lengths),
        "prompt_token_lengths": _percentiles(prompt_lengths),
        "prompt_character_lengths": _percentiles(prompt_characters),
        "overflow_count": len(overflowing),
        "overflow_source_ids": overflowing,
        "alignment_mismatch_count": len(misaligned),
        "alignment_mismatch_source_ids": misaligned,
        "empty_completion_count": len(empty_completions),
        "empty_completion_source_ids": empty_completions,
        "error_count": len(errors),
        "errors": errors,
        "ready_for_training": bool(count)
        and not (overflowing or misaligned or empty_completions or errors),
    }
