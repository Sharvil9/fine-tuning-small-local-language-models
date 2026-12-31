"""Verify the amended exposure, checkpoint and reporting rules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from freeze_massive_m13 import disjoint_pools, proportional  # noqa: E402
from run_massive_qlora import checkpoint_quality_key  # noqa: E402
from score_massive_m13 import gates, slot_diagnostics  # noqa: E402


def test_disjoint_pools_exclude_source_and_prior_punctuation_variants():
    def row(id_, text):
        return {
            "source_id": id_,
            "utterance": text,
            "intent": "alarm_set",
            "slots": [],
            "eligible_for_pilot": True,
        }

    train = [row("t1", "Set alarm."), row("t2", "turn on lights"), row("t3", "play jazz")]
    dev = [
        row("d1", "set alarm"),
        row("d2", " play   music!"),
        row("d3", "weather tomorrow"),
    ]
    kept_train, kept_dev = disjoint_pools(train, dev, [row("old", "Play music")])
    assert [r["source_id"] for r in kept_train] == ["t2", "t3"]
    assert [r["source_id"] for r in kept_dev] == ["d3"]
    assert proportional([23, 19, 8], 20) == [9, 8, 3]


def test_checkpoint_prefers_joint_then_multi_slot_then_earliest():
    def checkpoint(step, joint, multi, loss=0.4):
        return {
            "step": step,
            "validation_loss": loss,
            "probe_quality": {
                "joint_exact_count": joint,
                "multi_slot_joint_exact_count": multi,
                "slot_f1": 0.5,
                "intent_accuracy": 0.7,
            },
        }

    old = checkpoint(240, 28, 17, 0.1)
    next_ = checkpoint(480, 30, 12)
    selected = checkpoint(720, 30, 13)
    later = checkpoint(960, 30, 13)
    assert min([later, old, next_, selected], key=checkpoint_quality_key) == selected


def test_slot_diagnostics_do_not_reuse_one_prediction_for_repeats():
    def slot(name, value):
        return {"name": name, "value": value}

    gold = [{"slots": [slot("time", "five"), slot("time", "five"), slot("place", "new york")]}]
    pred = [{"parsed": {"slots": [slot("date", "five"), slot("place", "york")]}}]
    diagnostic = slot_diagnostics(gold, pred)
    assert diagnostic["wrong_type_same_value"] == 1
    assert diagnostic["unpaired_missing"] == 1
    assert diagnostic["boundary_containment_same_type"] == 1
    assert diagnostic["repeated_label_count_mismatch_cases"] == 1
    assert diagnostic["unpaired_extra"] == 0


def test_all_development_gates_apply_and_zero_interval_endpoint_fails():
    def scores(multi, f1, intent, accepted):
        return {
            "metrics": {"slot_f1": f1, "intent_accuracy": intent, "valid_rate": accepted},
            "by_slot_count": {"multi_slot": {"joint_exact": multi}},
        }

    old = scores(0.2, 0.5, 0.8, 0.98)
    new = scores(0.3, 0.58, 0.78, 0.97)
    observed = gates(old, new, {"delta_pp": 8, "ci95_pp": [0, 12]})
    assert len(observed) == 6
    assert [name for name, result in observed.items() if not result["passed"]] == [
        "paired_interval_lower_pp_strictly_above"
    ]
