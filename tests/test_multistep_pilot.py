"""Guards for preselecting a loss pilot without accessing the held-out cohort."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_multistep_pilot import BINS, choose_train, choose_validation  # noqa: E402


def test_length_bins_allow_repeated_database_when_required():
    rows = []
    for bin_number, (low, _) in enumerate(BINS):
        for n in range(3):
            rows.append({"source_id": f"train_spider.json:{bin_number * 10 + n}",
                         "db_id": "long_only" if bin_number == 4 else f"db_{bin_number}_{n}",
                         "token_count": low})
    selected = choose_train(rows)
    assert len(selected) == len({row["source_id"] for row in selected}) == 10
    assert all(sum(low <= row["token_count"] <= high for row in selected) == 2
               for low, high in BINS)
    assert sum(row["db_id"] == "long_only" for row in selected) == 2
    assert selected == choose_train(list(reversed(rows)))


def test_validation_loss_probes_exclude_paired_ids():
    rows = [{"source_id": f"train_spider.json:{i * 10 + j}", "db_id": f"db{i}"}
            for i in range(21) for j in range(3)]
    eligible = {row["source_id"] for row in rows}
    paired = {row["source_id"] for row in rows if int(row["source_id"].split(":")[1]) % 10 == 0}
    chosen = choose_validation(rows, eligible, paired)
    assert len(chosen) == len({row["db_id"] for row in chosen}) == 21
    assert not ({row["source_id"] for row in chosen} & paired)
    with pytest.raises(ValueError, match="no distinct"):
        choose_validation(rows, eligible, eligible)
