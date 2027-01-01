"""M24 deadline regression checks; no model loading or optimizer updates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from supervise_nlu_release import CalendarDeadline


def test_sleep_expires_calendar_deadline_even_with_no_monotonic_advance():
    state = [1000., 10.]
    clock = CalendarDeadline(60, calendar=lambda: state[0], monotonic=lambda: state[1])
    state[:] = [1061., 10.5]
    assert clock.sample()["deadline_reason"] == "registered calendar deadline reached"


def test_backward_clock_change_fails_closed():
    state = [1000., 10.]
    clock = CalendarDeadline(60, calendar=lambda: state[0], monotonic=lambda: state[1])
    state[:] = [900., 11.]
    assert "regressed" in clock.sample()["deadline_reason"]


def test_existing_registered_deadline_is_never_extended_after_restart():
    state = [1059., 10.]
    clock = CalendarDeadline(60, 1060., calendar=lambda: state[0], monotonic=lambda: state[1])
    assert clock.deadline_unix == 1060.
    state[0] = 1060.
    assert clock.sample()["deadline_reason"]


def test_monotonic_bound_also_stops_a_slow_calendar_clock():
    state = [1000., 10.]
    clock = CalendarDeadline(60, calendar=lambda: state[0], monotonic=lambda: state[1])
    state[:] = [1059., 70.]
    assert clock.sample()["deadline_reason"] == "monotonic time limit reached"
