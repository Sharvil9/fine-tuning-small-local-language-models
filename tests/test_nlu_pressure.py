"""Pressure-aware release supervision uses sustained signals and swap change."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import supervise_nlu_release  # noqa: E402
from supervise_nlu_release import (  # noqa: E402
    SWAP_GROWTH_BYTES,
    PressureGuard,
    parse_pressure,
    parse_swap,
    parse_vm_stat,
    process_tree_rss,
)


def test_macos_telemetry_parsers():
    output = (
        "kern.memorystatus_vm_pressure_level: 1\n"
        "vm.swapusage: total = 3072.00M  used = 1711.00M  free = 1361.00M  (encrypted)"
    )
    assert parse_pressure(output) == 1
    assert parse_swap(output) == 1711 * 1024**2
    assert parse_swap("used = 1.50G") == int(1.5 * 1024**3)
    assert parse_vm_stat(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pageouts: 42.\nSwapins: 18.\nSwapouts: 19.\n"
    ) == {"page_size_bytes": 16384, "pageouts": 42, "swapins": 18, "swapouts": 19}
    with pytest.raises(ValueError, match="unrecognized"):
        parse_pressure("kern.memorystatus_vm_pressure_level: 3")
    with pytest.raises(ValueError, match="unrecognized"):
        parse_swap("unavailable")


def test_rss_includes_descendants_only():
    assert process_tree_rss(100, "100 1 10\n101 100 20\n102 101 30\n200 1 90") == 60 * 1024


def test_normal_pressure_does_not_stop_for_existing_or_growing_swap():
    guard = PressureGuard()
    assert guard.update(0, 1, 2 * SWAP_GROWTH_BYTES) is None
    assert guard.update(40, 1, 4 * SWAP_GROWTH_BYTES) is None


def test_critical_pressure_must_be_continuous_for_thirty_seconds():
    guard = PressureGuard()
    assert guard.update(0, 4, 0) is None
    assert guard.update(29, 4, 0) is None
    assert "critical" in guard.update(30, 4, 0)
    assert guard.update(31, 1, 0) is None
    assert guard.update(50, 4, 0) is None
    assert guard.update(70, 4, 0) is None


def test_warning_requires_material_swap_growth_and_resets_after_normal():
    guard = PressureGuard()
    assert guard.update(0, 2, 3 * SWAP_GROWTH_BYTES) is None
    assert guard.update(29, 2, 5 * SWAP_GROWTH_BYTES) is None
    assert "swap growth" in guard.update(30, 2, 5 * SWAP_GROWTH_BYTES)
    assert guard.update(31, 1, 5 * SWAP_GROWTH_BYTES) is None
    assert guard.update(32, 2, 5 * SWAP_GROWTH_BYTES) is None
    assert guard.update(61, 2, 6 * SWAP_GROWTH_BYTES) is None


def test_slow_swap_growth_uses_a_rolling_window():
    guard = PressureGuard()
    for elapsed in range(0, 301, 3):
        assert guard.update(elapsed, 2, int(elapsed / 300 * SWAP_GROWTH_BYTES)) is None


def test_completed_child_gets_durable_terminal_summary_despite_zero_free_percent(
    tmp_path, monkeypatch
):
    class Child:
        pid = 12345

        def __init__(self):
            self.polls = iter([None, 0])

        def poll(self):
            return next(self.polls)

        def wait(self):
            return 0

    monkeypatch.setattr(supervise_nlu_release.subprocess, "Popen", lambda *a, **kw: Child())
    monkeypatch.setattr(supervise_nlu_release.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        supervise_nlu_release,
        "sample_memory",
        lambda _: {
            "process_rss_bytes": 1024,
            "pressure_level": 1,
            "swap_used_bytes": 2 * SWAP_GROWTH_BYTES,
            "system_free_percent": 0,
        },
    )
    log = tmp_path / "watchdog.jsonl"
    args = SimpleNamespace(log=log, seconds=10800, rss_gib=16, command=["fixture"])
    assert supervise_nlu_release.supervise(args) == 0
    terminal = json.loads(log.read_text().splitlines()[-1])["final"]
    assert terminal["exit_code"] == 0 and terminal["stop_reason"] is None
    assert json.loads((tmp_path / "watchdog.jsonl.summary.json").read_text()) == terminal
    assert not (tmp_path / "watchdog.jsonl.summary.json.pending").exists()
