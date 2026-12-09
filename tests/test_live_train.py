"""The drive train live (`view_models/live_train.py`) and the Torsional page's panels (`view_models/torsional.py`),
#478 Phase 5: the record's bands, the interference diagram built from the run against the steady response, a
live change, the hand, the books, and each panel's data."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core import torsional as tor
from vib_tutorial.core.torsional_startup import COMPRESSOR_START, Motor, MotorKind
from vib_tutorial.course import style
from vib_tutorial.view_models import torsional as view
from vib_tutorial.view_models.live_train import DRIVE, LiveTrain

FRAME = 1 / 60


def run(live: LiveTrain, until: float) -> None:
    while live.t < until - 1e-9:
        live.advance(min(FRAME, until - live.t))


@pytest.fixture(scope="module")
def fan_dwell() -> LiveTrain:
    """The motor and fan held at 1400 rpm (the drive's): settled, a few seconds measured."""
    live = LiveTrain(tor.FAN, rpm=1400.0)
    run(live, 14.0)
    return live


def test_a_row_every_millisecond_with_each_links_band():
    live = LiveTrain(tor.COMPRESSOR, dataclasses.replace(DRIVE, breakdown=6000.0), 600.0, rpm=1300.0)
    run(live, 0.5)
    t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
    assert np.allclose(np.diff(t[1:-1]), 1e-3, atol=live.sim.h)  # a row a millisecond (the first the start's,
    # the last the open millisecond's latest step)
    c = live.col
    for i in range(live.train.n - 1):
        assert np.all(y[:, c[f"low{i}"]] <= y[:, c[f"link{i}"]]) and np.all(y[:, c[f"link{i}"]] <= y[:, c[f"high{i}"]])
    mesh = live.train.meshes[0]
    band = y[-100:-1, c[f"high{mesh}"]] - y[-100:-1, c[f"low{mesh}"]]  # the last row: one step so far
    assert band.min() > 0  # the tooth-pass, kilohertz, fills each millisecond's band
    assert np.allclose(y[:, c["twist0"]], 0.0)  # twists are the motor's


def test_a_dwell_lands_the_steady_swing(fan_dwell):
    live = fan_dwell
    point = live.tracker.points[-1]
    assert point.steady
    theory = tor.forced_response(live.sim.damped(point.rpm), np.array([point.rpm])).torque[0, 0, 0]
    assert point.swing[0, 0] == pytest.approx(theory, rel=0.002)


@pytest.mark.slow
def test_a_slow_run_up_traces_the_critical():
    """The coupling's 2× meets its 52.3 Hz mode at 1569 rpm (the trial's prediction): run up through it, the
    traced swing peaks there, just after."""
    live = LiveTrain(tor.FAN, rpm=1400.0)
    run(live, 9.0)
    live.set_speed(1750.0)
    run(live, 12.0)
    tr = view.traces(live, 0)[0]
    peak = tr.rpm[np.argmax(tr.swing)]
    # a little late: run up at 200 rpm/s, the swing takes its time to build (a dwell finds it exactly)
    assert peak == pytest.approx(60 * tor.modes(tor.FAN)[0].freq_hz / 2.0, rel=0.02) and peak > 1569


def test_a_live_change_carries_on_and_a_new_shape_does_not():
    live = LiveTrain(tor.FAN, rpm=900.0)
    run(live, 2.0)
    t = live.t
    fan = live.train.discs[1]
    assert live.set_train(live.train.with_disc(1, dataclasses.replace(fan, inertia=12.0)))
    assert live.t == t and live.edits[-1] == pytest.approx(t) and live.tracker._n == 0
    assert not live.set_train(tor.FAN.inserted(1))
    assert not live.set_motor(dataclasses.replace(DRIVE, kind=MotorKind.INDUCTION), 300.0)
    assert live.set_motor(dataclasses.replace(DRIVE, breakdown=2000.0), 300.0) and live.motor.breakdown == 2000.0


def test_other_orders_start_the_points_again():
    live = LiveTrain(tor.FAN, rpm=900.0)
    run(live, 1.0)
    assert live.tracker.points
    exc = tor.Excitation(1, ((3.0, 50.0),), "Blades")
    assert live.set_train(live.train.with_(excitation=exc))
    assert live.tracker.points == [] and live.tracker.orders.tolist() == [3.0]


def test_the_hand_is_a_change_and_its_work_is_booked():
    live = LiveTrain(tor.FAN, rpm=900.0)
    run(live, 3.0)
    edits = len(live.edits)
    live.hand(1, -1500.0)
    assert live.held and len(live.edits) == edits + 1
    run(live, 3.05)
    live.hand(1, 0.0)
    run(live, 3.5)
    ev = live.energy_view()
    assert ev is not None
    hand = next(r for r in ev.rows if r.name == "Put in by your hand")
    assert hand.value < 0  # held against the turning
    assert abs(ev.residual) < 1e-6 * max(abs(r.value) for r in ev.rows)


def test_the_books_close_through_a_synchronous_start():
    live = LiveTrain(tor.COMPRESSOR, COMPRESSOR_START.motor, COMPRESSOR_START.load)
    run(live, 1.0)
    ev = live.energy_view()
    assert ev is not None and abs(ev.residual) < 1e-4 * max(abs(r.value) for r in ev.rows)
    for r in ev.rows:
        style.role(r.role)


# ----------------------------------------------------------------- the panels
def test_the_drawing(fan_dwell):
    scale = view.TwistScale()
    d = view.drawing(fan_dwell, scale)
    assert len(d.disks) == 2 and len(d.links) == 1
    assert d.disks[0].mark == 0.0 and 0 < abs(d.disks[1].mark) <= view.TWIST_ROOM + 1e-9
    assert d.links[0].share == 1.0 and d.links[0].torque > 0  # the coupling carries the fan's load
    for disk in d.disks:
        style.role(disk.role)
    x, y, r = view.layout(tor.COMPRESSOR)
    assert y[2] < y[1] and x[2] == x[1] and y[2] == pytest.approx(y[1] - r[1] - r[2])  # the pinion under the gear


@pytest.mark.parametrize("disc", [0, 1])
def test_the_free_body_adds_up_to_j_times_its_acceleration(fan_dwell, disc):
    live = fan_dwell
    sim = live.sim
    n = sim.n
    z = sim.z
    accel = np.linalg.solve(sim._m, sim._u - sim._c @ z[n:] - sim._k @ z[:n])
    fb = view.free_body(live, disc)
    assert fb.net.value == pytest.approx(sim.train.discs[disc].inertia * accel[disc], rel=1e-6, abs=1e-6)
    names = [a.name for a in fb.arrows]
    assert ("motor" in names) == (disc == 0) and ("load" in names) == (disc == 1)
    for a in (*fb.arrows, fb.net):
        style.role(a.role)
        assert "<" not in a.label


def test_the_interference_diagram_and_the_response(fan_dwell):
    cv = view.criticals(fan_dwell, 0, 3600.0, show_theory=False)
    assert cv.theory is None and cv.traces[0].label.startswith("Misalignment") and cv.traces[0].rpm.size
    assert np.allclose(cv.traces[0].hz, 2.0 * cv.traces[0].rpm / 60.0)
    cv = view.criticals(fan_dwell, 0, 3600.0, show_theory=True)
    assert cv.theory is not None
    assert any(abs(rpm - 1569.1) < 1 and label.startswith("Misalignment") for rpm, _, label in cv.theory.crossings)
    rpm = np.array([1400.0, 1569.0])
    steady = view.steady_response(fan_dwell.sim, rpm)
    rv = view.response(fan_dwell, 0, rpm, steady)
    assert rv.theory.shape == (1, 2) and rv.theory[0, 1] > rv.theory[0, 0]


def test_the_modes_with_the_gears_rigid():
    shapes = view.mode_shapes(tor.COMPRESSOR)
    assert [s.rigid_hz is None for s in shapes] == [False, False, True]  # the mesh's own mode goes
    for s in shapes[:2]:
        assert s.rigid_hz == pytest.approx(s.hz, rel=1e-3)
    assert all(s.rigid_hz is None for s in view.mode_shapes(tor.FAN))


def test_holzer_by_hand():
    log = view.HolzerLog()
    f = tor.modes(tor.FAN)[0].freq_hz
    assert log.walk(tor.FAN, f).share == pytest.approx(0.0, abs=1e-9)
    assert log.walk(tor.FAN, 1e-3).share == pytest.approx(1.0, abs=1e-6)  # slowly: it all turns together
    hv = view.holzer_view(tor.FAN, log, 100.0, show_theory=False)
    assert len(hv.points) == 2 and hv.hz.size == 0
    hv = view.holzer_view(tor.FAN, log, 100.0, show_theory=True)
    assert hv.modes_hz == pytest.approx((f,)) and np.any(np.diff(np.sign(hv.share)) != 0)


def test_the_strip_and_the_readout(fan_dwell):
    sv = view.strip(fan_dwell, 0, 2.0)
    assert sv.t.size and np.all(sv.low <= sv.high) and sv.rpm[-1] == pytest.approx(fan_dwell.sim.rpm)
    text = view.readout(fan_dwell, 0)
    assert "the drive set to 1400 rpm" in text and "The coupling carries" in text
    assert "e+" not in text and math.isfinite(fan_dwell.sim.rpm)


def test_a_motor_switched_on_from_rest():
    live = LiveTrain(tor.FAN, Motor(MotorKind.INDUCTION, 50.0, 2, 1600.0, 0.2, transient=1500.0), 300.0)
    run(live, 0.2)
    assert "drive" not in view.readout(live, 0) and live.sim.rpm > 0
