"""Protect one-time test predictions when the final evaluation is interrupted."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_massive_final as final  # noqa: E402


def test_resume_retains_saved_failure_and_generates_only_missing_case(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "RUN", tmp_path)
    monkeypatch.setattr(final, "TEST_COUNT", 2)
    monkeypatch.setattr(
        final, "verify_manifest", lambda _: {"shared": {}, "conditions": {"base": None}}
    )
    monkeypatch.setattr(final, "load_labels", lambda _: {})
    monkeypatch.setattr(final, "_load_model", lambda _: (None, None, None, None, 0))
    monkeypatch.setattr(final, "_check_peak", lambda _: 3)
    monkeypatch.setattr(final, "prompt_tokens", lambda _, text, labels: [1 if text == "a" else 2])
    (tmp_path / "frozen").mkdir()
    cohort = [{"source_id": "one", "utterance": "a"}, {"source_id": "two", "utterance": "b"}]
    vectors = [
        {"source_id": row["source_id"], "prompt_token_ids": [i]} for i, row in enumerate(cohort, 1)
    ]
    final.write_rows(tmp_path / "frozen/cases.jsonl", cohort)
    final.write_rows(tmp_path / "frozen/prompts.jsonl", vectors)
    calls = []

    def fail_first(*args):
        calls.append(args[2])
        return {
            "output": "",
            "finish_reason": "generation_error",
            "generation_error": "fixture failure",
            "elapsed_seconds": 0.01,
        }

    monkeypatch.setattr(final, "_generate", fail_first)
    with pytest.raises(ValueError, match="saved failure retained"):
        final.benchmark("base", "freeze", False)
    saved = tmp_path / "base/cases/00000.json"
    before = saved.read_bytes()
    assert len(calls) == 1

    def succeed(*args):
        calls.append(args[2])
        return {"output": "{}", "finish_reason": "stop", "elapsed_seconds": 0.01}

    monkeypatch.setattr(final, "_generate", succeed)
    final.benchmark("base", "freeze", True)
    assert calls == [[1], [2]]
    assert saved.read_bytes() == before
    summary = final.read(tmp_path / "base/summary.json")
    assert summary["finish_reason_counts"] == {"generation_error": 1, "stop": 1}
    with pytest.raises(ValueError, match="already complete"):
        final.benchmark("base", "freeze", True)


def test_resume_rejects_changed_prompt_or_condition(tmp_path):
    (tmp_path / "cases").mkdir()
    record = {
        "index": 0,
        "source_id": "one",
        "manifest_sha256": "freeze",
        "condition": "base",
        "prompt_token_ids": [1],
        "finish_reason": "stop",
        "output": "{}",
    }
    path = tmp_path / "cases/00000.json"
    path.write_text(json.dumps(record))
    cohort = [{"source_id": "one"}]
    vectors = [{"prompt_token_ids": [1]}]
    assert len(final.completed_cases(tmp_path, cohort, vectors, "freeze", "base")) == 1
    with pytest.raises(ValueError, match="case record differs"):
        final.completed_cases(tmp_path, cohort, vectors, "freeze", "adapted")
    with pytest.raises(ValueError, match="case record differs"):
        final.completed_cases(tmp_path, cohort, [{"prompt_token_ids": [2]}], "freeze", "base")
