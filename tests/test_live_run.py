"""The live models' shared parts (`view_models/live_run.py`)."""

import numpy as np
import pytest

from vib_tutorial.view_models.live_run import EnergyRow, LiveRun, SineDrive, after, balance
from vib_tutorial.view_models.record import SampleBuffer


def test_since_change_is_what_came_after_it():
    # The sample at the change was stepped before it, so it isn't in: on every page alike.
    run = LiveRun()
    run.record = SampleBuffer(1, 16)
    t = np.arange(8) * 0.5
    run.record.extend(t, t[:, None])
    run.changed_at = 1.5
    ts, ys = run.since_change()
    np.testing.assert_array_equal(ts, [2.0, 2.5, 3.0, 3.5])
    np.testing.assert_array_equal(ys[:, 0], ts)
    assert after(run.record, -1.0)[0].size == 8 and after(run.record, 3.5)[0].size == 0


def test_a_sine_drives_phase_is_carried_and_measured_against():
    """#574 N10–N11: the phase carried through a change of frequency and a sweep; `at_drive` fits each column
    against it over the last whole periods since the change, a sweep's included."""
    sine = SineDrive()
    first = sine.run(0.01, 2.0, 50)
    assert first[-1] == pytest.approx(2 * np.pi * 2.0 * 0.5) and sine.phase == first[-1]
    swept = sine.run(0.01, np.linspace(2.0, 3.0, 400), 400)
    assert swept[0] - first[-1] == pytest.approx(2 * np.pi * 2.0 * 0.01)  # no jump
    run = LiveRun()
    run.record = SampleBuffer(2, 1024)
    run.changed_at = 0.0
    t = 0.01 * np.arange(1, 451)
    phase = np.concatenate([first, swept])
    X = 0.3 - 0.4j
    run.record.extend(t, np.column_stack([np.real(X * np.exp(1j * phase)), phase]))
    whole = int((phase[-1] - phase[0]) / (2 * np.pi))
    assert run.drive_periods() == whole
    fit = run.at_drive(slice(0, 1), 4)
    assert fit is not None and fit[1] == 4 and fit[0][0] == pytest.approx(X)
    run.changed_at = t[-3]
    assert run.drive_periods() == 0 and run.at_drive(slice(0, 1), 4) is None


def test_balance_closes_the_books_and_says_how_closely():
    t = np.array([0.0, 1.0])
    stored, put_in, taken_out, changes = (np.array(a) for a in ([0.0, 2.0], [0.0, 3.0], [0.0, 0.5], [0.0, -0.5]))
    rows = (EnergyRow("Put in", 3.0, "force"), EnergyRow("Stored now", 2.0, "energy.stored"))
    view = balance(t, stored, put_in, taken_out, changes, rows, "what was put in, less what was taken out")
    assert view.residual == pytest.approx(0.0)
    assert view.text.startswith("Stored now 2 J: what was put in, less what was taken out. It closes to 0")
    off = balance(t, stored + 0.003, put_in, taken_out, changes, rows, "story")
    assert off.residual == pytest.approx(-0.003)
    assert "(0.001 of the largest term)" in off.text


def test_a_drags_changes_share_one_mark_and_a_reset_clears_them():
    # Changes within MARK_GAP of the last mark move it on (a drag); a later one is a mark of its own. A change from
    # `at` counts from then if that's later; clear_run empties the marks in place (a stepper's list, as LiveMass's).
    run = LiveRun()
    run.record, run.changed_at, run.edits = SampleBuffer(1, 4), 0.0, []
    marks = run.edits
    for t in (1.0, 1.1, 1.2, 2.0):
        run.t = t
        run.mark_change()
    assert run.edits == [1.2, 2.0] and run.changed_at == 2.0
    run.mark_change(at=3.5)
    assert run.changed_at == 3.5 and run.edits == [1.2, 2.0]  # marked now (t = 2), merged with the last
    run.record.extend(np.array([0.0]), np.zeros((1, 1)))
    run.clear_run()
    assert run.edits is marks and not marks and run.changed_at == 0.0 and run.record.size == 0
