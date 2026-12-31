import json

import pytest

from project01.intent_slots import (
    _paired_joint,
    canonical_json,
    inspect_response,
    load_cohort,
    make_messages,
    score_predictions,
)

LABELS = {"intents": ["alarm_set", "music_play"], "slots": ["time", "song"]}


def test_shared_prompt_preserves_literal_completion():
    utterance = 'Set an alarm for seven and say "bonjour".'
    target = {"intent": "alarm_set", "slots": [{"name": "time", "value": "seven"}]}
    messages = make_messages(utterance, LABELS, target)
    assert messages[:1] == make_messages(utterance, LABELS)
    assert messages[0]["content"].endswith(canonical_json(utterance))
    assert messages[1] == {"role": "assistant", "content": canonical_json(target)}


@pytest.mark.parametrize(
    ("raw", "json_valid", "schema_valid", "error"),
    [
        ('{"intent":"alarm_set","intent":"music_play","slots":[]}', False, False, "duplicate"),
        ('{"intent":"alarm_set","slots":[],"explain":"why"}', True, False, "exactly"),
        ('{"intent":"music_play","slots":[{"name":"song","value":NaN}]}', False, False, "NaN"),
        ('{"intent":"ALARM_SET","slots":[]}', True, True, "unsupported intent"),
        (
            '{"intent":"alarm_set","slots":[{"name":"location","value":"seven"}]}',
            True,
            True,
            "unsupported slot",
        ),
        (
            '{"intent":"alarm_set","slots":[{"name":"time","value":"7"}]}',
            True,
            True,
            "missing from",
        ),
        (
            '{"intent":"alarm_set","slots":[{"name":"time","value":"\\ud800"}]}',
            True,
            False,
            "Unicode",
        ),
    ],
)
def test_strict_json_and_verbatim_labels(raw, json_valid, schema_valid, error):
    status = inspect_response(raw, "set an alarm for seven", LABELS)
    assert not status["valid"]
    assert status["json_valid"] is json_valid
    assert status["schema_valid"] is schema_valid
    assert error in status["errors"][0]


def test_repeated_slots_are_grounded_and_compared_as_a_multiset():
    utterance = "set an alarm for seven then seven"
    slot = {"name": "time", "value": "seven"}
    two = {"intent": "alarm_set", "slots": [slot, slot]}
    one = {"intent": "alarm_set", "slots": [slot]}
    assert inspect_response(canonical_json(two), utterance, LABELS)["valid"]
    assert not inspect_response(canonical_json(two), "set an alarm for seven", LABELS)["valid"]
    metrics, cases = score_predictions(
        [{"source_id": "1", "utterance": utterance, **two}],
        [{"source_id": "1", "output": canonical_json(one), "finish_reason": "stop"}],
        LABELS,
    )
    assert not cases[0]["joint_exact"]
    assert metrics["intent_accuracy"] == metrics["intent_macro_f1"] == 1.0
    assert metrics["macro_f1_reference_present_intents"] == 1
    assert metrics["slot_precision"] == 1.0
    assert metrics["slot_recall"] == 0.5
    assert metrics["missing_slots"] == 1


def test_fence_diagnostic_does_not_change_raw_contract():
    row = {"source_id": "1", "utterance": "set an alarm", "intent": "alarm_set", "slots": []}
    raw = '```json\n{"intent":"alarm_set","slots":[]}\n```'
    prediction = {"source_id": "1", "output": raw, "finish_reason": "stop"}
    strict, strict_cases = score_predictions([row], [prediction], LABELS)
    diagnostic, diagnostic_cases = score_predictions(
        [row], [prediction], LABELS, diagnostic_fence=True
    )
    assert strict["joint_exact_count"] == 0
    assert diagnostic["rows_treated"] == diagnostic["joint_exact_count"] == 1
    assert _paired_joint([row], strict_cases, diagnostic_cases)["ci95_pp"] == [100, 100]
    prediction["output"] = raw + "\n" + raw
    assert score_predictions([row], [prediction], LABELS, diagnostic_fence=True)[0][
        "rows_treated"
    ] == 0
    prediction["output"] = raw
    prediction["finish_reason"] = "length"
    assert score_predictions([row], [prediction], LABELS, diagnostic_fence=True)[0][
        "joint_exact_count"
    ] == 0


def test_semantic_metrics_count_ungrounded_extras_and_invalid_labels():
    target = {"intent": "alarm_set", "slots": [{"name": "time", "value": "seven"}]}
    bad = {
        "intent": "alarm_set",
        "slots": [*target["slots"], {"name": "minute", "value": "forty"}],
    }
    metrics, _ = score_predictions(
        [{"source_id": "1", "utterance": "set alarm seven", **target}],
        [{"source_id": "1", "output": canonical_json(bad), "finish_reason": "stop"}],
        LABELS,
    )
    assert metrics["schema_valid_rate"] == 1.0
    assert metrics["valid_rate"] == metrics["joint_exact"] == 0.0
    assert metrics["invalid_slot_labels"] == metrics["extra_slots"] == metrics["hallucinated_slots"] == 1
    assert metrics["slot_precision"] == 0.5
    assert metrics["slot_recall"] == 1.0


def test_benchmark_requires_frozen_development_messages(tmp_path):
    row = {"source_id": "1", "utterance": "set an alarm", "intent": "alarm_set", "slots": []}
    row["messages"] = make_messages(row["utterance"], LABELS, {"intent": "alarm_set", "slots": []})
    path = tmp_path / "cohort.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert load_cohort(path, LABELS) == [row]
    row["partition"] = "test"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="development partition"):
        load_cohort(path, LABELS)
