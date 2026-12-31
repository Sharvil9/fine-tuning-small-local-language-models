"""Fixture-only tests for smoke-run guards; these never load a model."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "run_qlora_smoke", Path(__file__).resolve().parents[1] / "scripts" / "run_qlora_smoke.py"
)
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


def dump(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("model.safetensors", "config.json", "tokenizer_config.json", "tokenizer.json"):
        (model / name).write_text(name)
    weights_sha = smoke.digest(model / "model.safetensors")
    monkeypatch.setattr(smoke, "WEIGHTS_SHA", weights_sha)
    model_manifest = tmp_path / "model-manifest.json"
    dump(model_manifest, {"repo": smoke.REPO, "revision": smoke.REVISION,
        "model_dir": str(model), "hub_verification": "passed",
        "expected_weights_sha256": weights_sha,
        "files": {p.name: {"sha256": smoke.digest(p), "size": p.stat().st_size}
                  for p in model.iterdir()}})
    prepared = tmp_path / "prepared"
    (prepared / "training").mkdir(parents=True)
    train = prepared / "training" / "train.jsonl"
    rows = [{"source_id": f"train_spider.json:{n}", "messages": [
        {"role": "user", "content": user}, {"role": "assistant", "content": "select 1"}]}
        for n, user in [(1, "long"), (2, "x"), (0, "x")]]
    train.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dataset_manifest = prepared / "manifest.json"
    dump(dataset_manifest, {"counts": {"train": 3, "valid": 2}, "output_sha256": {
        "training/train.jsonl": smoke.digest(train), "training/valid.jsonl": "a" * 64}})
    audit = tmp_path / "audit.json"
    def entry(count):
        return {"record_count": count, "tokenized_count": count, "overflow_count": 1,
                "alignment_mismatch_count": 0, "empty_completion_count": 0, "error_count": 0}
    dump(audit, {"status": "completed", "max_seq_length": 1024,
        "model_manifest_sha256": smoke.digest(model_manifest),
        "dataset_manifest_sha256": smoke.digest(dataset_manifest),
        "dataset_files": {"training/train.jsonl": smoke.digest(train),
                          "training/valid.jsonl": "a" * 64},
        "train": entry(3), "validation": entry(2)})
    return model, model_manifest, prepared, audit


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, return_dict, add_generation_prompt=False):
        assert tools is None and not return_dict
        prefix = [7] * (len(messages[0]["content"]) + 1)
        if add_generation_prompt:
            return prefix
        return prefix + ([8] if messages[1]["content"] else []) + [9]


def test_provenance_and_overflow_are_checked(inputs):
    result = smoke.verify_inputs(*inputs)
    assert result["train_count"] == 3
    assert result["global_train_overflow_count"] == 1


def test_artifact_tampering_or_extra_file_fails(inputs):
    model, *_ = inputs
    (model / "config.json").write_text("changed")
    with pytest.raises(ValueError, match="artifact verification"):
        smoke.verify_inputs(*inputs)


def test_hub_cache_metadata_is_excluded_but_other_extra_files_fail(inputs):
    model, *_ = inputs
    (model / ".cache" / "huggingface").mkdir(parents=True)
    (model / ".cache" / "huggingface" / "metadata").write_text("download metadata")
    smoke.verify_inputs(*inputs)
    (model / "extra.json").write_text("untracked")
    with pytest.raises(ValueError, match="inventory"):
        smoke.verify_inputs(*inputs)


def test_audit_mismatch_or_errors_fail(inputs):
    *_, audit = inputs
    report = json.loads(audit.read_text())
    report["train"]["alignment_mismatch_count"] = 1
    dump(audit, report)
    with pytest.raises(ValueError, match="alignment_mismatch"):
        smoke.verify_inputs(*inputs)
    report["train"]["alignment_mismatch_count"] = 0
    report["model_manifest_sha256"] = "0" * 64
    dump(audit, report)
    with pytest.raises(ValueError, match="audit model mismatch"):
        smoke.verify_inputs(*inputs)


def test_train_data_tampering_fails(inputs):
    _, _, prepared, _ = inputs
    with (prepared / "training" / "train.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="training data hash mismatch"):
        smoke.verify_inputs(*inputs)


def test_shortest_training_record_is_intact_and_ties_deterministic(inputs):
    _, _, prepared, _ = inputs
    row, tokens, prefix = smoke.select_sample(FakeTokenizer(),
                                               prepared / "training" / "train.jsonl", 3)
    assert row["source_id"] == "train_spider.json:0"
    assert tokens == prefix + [8, 9]


def test_misaligned_or_empty_completion_fails(inputs):
    class Misaligned(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            return [1] + result if kwargs.get("add_generation_prompt") else result

    _, _, prepared, _ = inputs
    with pytest.raises(ValueError, match="misaligned"):
        smoke.select_sample(Misaligned(), prepared / "training" / "train.jsonl", 3)


def test_duplicate_training_id_fails(inputs):
    _, _, prepared, _ = inputs
    path = prepared / "training" / "train.jsonl"
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        smoke.select_sample(FakeTokenizer(), path, 4)
