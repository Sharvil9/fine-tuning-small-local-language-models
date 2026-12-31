"""Focused tests for exact MASSIVE markup reconstruction and pilot eligibility."""

import pytest

from scripts.prepare_massive_nlu import extract_slots, flag_duplicates


def test_source_alignment_keeps_repeated_values_and_occurrences():
    utterance = "tell me weather in Québec and Québec"
    slots, spans = extract_slots(
        utterance, "tell me weather in [place_name : Québec] and [place_name : Québec]"
    )
    assert slots == [{"name": "place_name", "value": "Québec"}] * 2
    assert spans[0]["end"] <= spans[1]["start"]
    assert [utterance[span["start"] : span["end"]] for span in spans] == ["Québec", "Québec"]
    assert extract_slots("turn the lights off", "turn the lights off") == ([], [])


@pytest.mark.parametrize(
    ("utterance", "annotation"),
    [
        ("wake me at seven", "wake me at [time : Seven]"),
        ("wake me at seven", "wake me [time : seven]"),
        ("wake me at seven", "wake me at [time : seven"),
        ("wake me at seven", "wake me at [time : [time : seven]]"),
        ("wake me at seven", "wake me at [time : ]"),
        ("wake me at seven", None),
    ],
)
def test_alignment_fails_on_malformed_or_changed_source(utterance, annotation):
    with pytest.raises(ValueError):
        extract_slots(utterance, annotation)


def test_duplicate_policy_preserves_membership_and_conflicts():
    def row(number, split, text, intent):
        return {
            "source_id": f"massive:en-US:{number}",
            "source_partition": split,
            "utterance": text,
            "intent": intent,
            "slots": [],
        }

    rows = [
        row(10, "train", "alarm", "alarm_set"),
        row(2, "train", "alarm", "alarm_set"),
        row(5, "train", "hello", "general_greet"),
        row(6, "dev", "hello", "general_quirky"),
        row(7, "dev", "weather", "weather_query"),
    ]
    source = [(item["source_id"], item["source_partition"]) for item in rows]
    groups = flag_duplicates(rows)
    assert [(item["source_id"], item["source_partition"]) for item in rows] == source
    assert [item["eligible_for_pilot"] for item in rows] == [False, True, False, False, True]
    assert rows[0]["exclusion_reasons"] == ["duplicate_within_partition"]
    conflict_reasons = [
        "exact_utterance_in_train_and_dev",
        "conflicting_targets_for_exact_utterance",
    ]
    assert rows[2]["exclusion_reasons"] == rows[3]["exclusion_reasons"] == conflict_reasons
    assert sum(group["conflict"] for group in groups) == 1


def test_duplicate_stable_id_is_an_error():
    rows = [
        {"source_id": "massive:en-US:7", "utterance": "hello"},
        {"source_id": "massive:en-US:7", "utterance": "world"},
    ]
    with pytest.raises(ValueError, match="duplicate stable source ID"):
        flag_duplicates(rows)
