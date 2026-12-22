"""The rotor live (`view_models/live_rotor.py`) and the Jeffcott page's panels (`view_models/jeffcott.py`), #478
Phase 5: the disk's forces sum to m a, a tap lands the whirl modes on the Campbell diagram, a run-up builds the
Bode plot against the steady response, a live change keeps the disk's momentum, balancing by hand cancels the
unbalance in one plane and two, and each panel's data. The trials (`course/jeffcott_trials.py`) run as their notes
say."""

from __future__ import annotations

import math

import numpy as np
import pytest
from helpers import degrees_apart

from vib_tutorial.core.rotor import RotorSystem
from vib_tutorial.core.rotor_modes import whirl_modes
from vib_tutorial.core.rotor_simulator import RPM
from vib_tutorial.core.rotor_sweep import phase_degrees
from vib_tutorial.course.jeffcott_trials import PROBLEMS, STAYS, TRIALS, TWO_PLANES
from vib_tutorial.view_models import jeffcott as view
from vib_tutorial.view_models.free_body import ArrowScale
from vib_tutorial.view_models.live_rotor import COL, LiveRotor


def trial(name: str):
    return next(t for t in TRIALS if t.name == name)


def live(t, rpm: float | None = None) -> LiveRotor:
    lr = LiveRotor(t.system(), 0.0)
    lr.set_ramp(t.ramp)
    lr.set_speed(t.running_rpm() if rpm is None else rpm)
    return lr


@pytest.fixture(scope="module")
def run_up() -> LiveRotor:
    """The classic rotor run up to 3000 rpm and held (the first trial)."""
    lr = live(trial("Through the critical"))
    lr.advance(18.0)
    return lr


def test_the_disks_forces_sum_to_its_mass_times_its_acceleration(run_up):
    _, y = run_up.record.window(0.5)
    m = run_up.system.disc_mass
    for row in y[5:-5:40]:
        parts = sum(row[COL[f"{f}_x"]] + 1j * row[COL[f"{f}_y"]] for f in view.SYMBOLS)
        net = row[COL["net_x"]] + 1j * row[COL["net_y"]]
        assert parts == pytest.approx(net, rel=1e-9, abs=1e-9)
    t, y = run_up.record.window(0.2)
    z = y[:, COL["xD"]] + 1j * y[:, COL["yD"]]
    a = np.gradient(np.gradient(z, t), t)
    net = y[:, COL["net_x"]] + 1j * y[:, COL["net_y"]]
    mid = slice(10, -10)
    assert np.max(np.abs(m * a[mid] - net[mid])) < 0.02 * np.max(np.abs(net[mid]))


def test_a_run_up_builds_the_bode_plot_on_the_steady_response(run_up):
    r = view.response(run_up, 1, "x", 3750.0, True)
    assert len(r.traces) == 1 and not r.traces[0].stale
    tr = r.traces[0]
    a = np.abs(tr.vector)
    assert tr.rpm[np.argmax(a)] == pytest.approx(1584, rel=0.05)  # the critical, a little past it at 200 rpm/s
    assert r.criticals[0] == pytest.approx(1584, abs=1)
    assert a.max() == pytest.approx(0.217e-3, rel=0.05)  # the steady peak's 0.217 mm
    assert phase_degrees(tr.vector)[-1] == pytest.approx(-176, abs=2)  # nearly opposite the heavy spot
    assert "3000 rpm" in view.readout(run_up) and "176° behind the heavy spot" in view.readout(run_up)


def test_above_the_critical_it_centers_itself():
    t = trial("It centers itself")
    lr = live(t)
    lr.advance(30.0)
    assert view.readout(lr).startswith("The rotor turns at 4800 rpm. The disk whirls 22.8 µm")


def test_a_tap_lands_the_whirl_modes_and_the_tilting_mode_splits():
    t = trial("Tap it at speed")
    lr = live(t, 0.0)
    lr.advance(0.5)
    lr.tap()
    lr.advance(1.2)
    for rpm in (3000.0, 6000.0):
        lr.set_speed(rpm)
        lr.advance(16.0)
        lr.tap()
        lr.advance(1.2)
    c = view.campbell(lr, t.top(), True)
    landed = {(round(r), round(h, 1) * (1 if f else -1)) for r, h, f in zip(c.rpm, c.hz, c.forward)}
    for rpm, hz in ((0, 360.5), (0, -360.5), (6000, 464.8), (6000, -289.0), (6000, 29.1), (6000, -28.7)):
        assert (rpm, hz) in landed
    modes = whirl_modes(t.system(), 6000 / RPM)
    assert modes.freq_hz[-2:] == pytest.approx([289.1, 464.8], abs=0.1)
    assert c.branches_hz.shape[0] == c.branches_rpm.size and 0 < c.size.max() <= 1


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("An overhung disk", (1284,)),
        ("Supports stiffer one way", (1365, 1668)),
        ("A shaft with its own mass", (1589, 6582)),
    ],
)
def test_each_trials_criticals_are_its_notes(name, expected):
    t = trial(name)
    assert view.criticals(t.system(), t.top()) == pytest.approx(expected, abs=1)
    for c in expected:
        assert str(c) in t.note


def test_a_mass_change_keeps_the_disks_momentum():
    lr = LiveRotor(RotorSystem(), 0.0)
    lr.hand(5.0 + 0j)
    lr.advance(0.05)
    lr.hand(0j)
    lr.advance(0.002)
    before = lr.sim.state.copy()
    n, m = lr.system.n_dof, lr.system.disc_mass
    lr.set_system(lr.system.with_(disc_mass=2 * m))
    assert lr.sim.state[n + 1] == pytest.approx(before[n + 1] / 2)
    assert lr.edits and lr.sweeps[0].stale and not lr.sweeps[-1].stale


def test_the_free_body_diagram_and_the_drawing(run_up):
    fb = view.free_body(run_up, ArrowScale(1.0))
    assert [a.name for a in fb.arrows] == [
        "unbalance",
        "shaft",
    ]  # the bearings damp it, through the shaft; no gravity, no hand
    assert fb.net is not None and fb.outline is not None
    assert len(view.free_body(run_up, hidden=True).outline.circles) == 1  # balancing blind: no heavy spot
    b = view.body(run_up)
    assert b.q.shape == (run_up.system.n_dof,) and len(b.trails) == 4 and b.rpm == pytest.approx(3000, abs=1)
    assert b.peak == pytest.approx(max(np.hypot(tr[:, 0], tr[:, 1]).max() for tr in b.trails))
    back = view.body(run_up, at=run_up.t - 0.5)  # scrubbed back: q from the record, its own revolutions
    assert back.q[1] == pytest.approx(run_up.value("xD", view._row(run_up, run_up.t - 0.5)))
    assert view.free_body(run_up, at=run_up.t - 0.5).net is not None
    push = view.hand_force(run_up.system, view.SWING + 0j)  # a full drag holds the disk HAND_REACH off
    assert push.real == pytest.approx(27.5e3 * view.HAND_REACH, rel=0.02) and push.imag == 0
    s = view.strip(run_up)
    assert s.t.size == s.x.size == s.rpm.size


def test_balancing_by_hand_in_one_plane():
    t = trial("Balance it by hand")
    lr = live(t)
    lr.advance(10.0)
    log = view.BalanceLog()
    assert view.balancing(log).influence.startswith("Read it as found")
    found = log.measure(lr)
    assert found is not None and abs(found.readings[0]) == pytest.approx(46.6e-6, rel=0.01)
    lr.set_system(lr.system.with_(weights=(20e-6 + 0j,)))
    lr.advance(3.0)
    assert log.measure(lr) is not None
    v = view.balancing(log)
    assert v.add is not None and abs(v.add[0]) == pytest.approx(35e-6, rel=0.01)  # the hidden 35 g·mm, opposite
    assert degrees_apart(math.degrees(math.atan2(v.add[0].imag, v.add[0].real)), 310) <= 1
    lr.set_system(view.corrected(lr.system, log, v.add))
    lr.advance(3.0)
    last = log.measure(lr)
    assert last is not None and abs(last.readings[0]) < 0.003 * abs(found.readings[0])
    assert [r.label for r in view.balancing(log).rows] == ["As found", "Run 2", "Run 3"]


def test_balancing_by_hand_in_two_planes():
    from vib_tutorial.core.rotor import PlaneWeight

    t = trial("Two planes")
    lr = live(t)
    lr.advance(10.0)
    L = lr.system.length
    log = view.BalanceLog(planes=tuple(z * L for z in TWO_PLANES), probes=((0, "x"), (3, "x")))
    found = log.measure(lr)
    assert found is not None
    for z in TWO_PLANES:
        lr.set_system(lr.system.with_(plane_weights=(PlaneWeight(z * L, 20e-6),)))
        lr.advance(3.0)
        assert log.measure(lr) is not None
    assert view.balancing(log).correction.startswith("Take the trial weights off")
    add = log.correction()
    assert add is not None
    lr.set_system(view.corrected(lr.system, log, add))
    assert len(lr.system.plane_weights) == 2
    lr.advance(3.0)
    last = log.measure(lr)
    assert last is not None
    for a, b in zip(last.readings, found.readings):
        assert abs(a) < 0.01 * abs(b)


def test_a_reading_waits_for_a_steady_speed():
    lr = LiveRotor(RotorSystem(), 0.0)
    lr.set_speed(1500.0)
    lr.advance(2.0)  # still ramping
    assert view.BalanceLog().measure(lr) is None


def test_the_boxes_edit_the_picked_part():
    s = RotorSystem()
    assert view.element_names(s) == list(view.ELEMENTS)
    for e in range(len(view.ELEMENTS)):
        for i, box in enumerate(view.element_boxes(s, e)):
            assert box.low <= box.value <= box.high
            changed = view.edited(s, e, i, box.value * 1.5 if box.value else 1.0)
            assert view.element_boxes(changed, e)[i].value == pytest.approx(box.value * 1.5 if box.value else 1.0)
    b = view.edited(s, 3, 2, 300.0).bearing_b
    assert b.cx == b.cy == 300.0


def test_the_problems_that_stay():
    assert {p.key for p in PROBLEMS} == set(STAYS)
    assert 5 <= len(TRIALS) <= 8
