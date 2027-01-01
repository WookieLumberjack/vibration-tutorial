"""Active control's view model (`view_models/active_control.py`): the state resolved on a chain, a tap's ring landing
on the Damping tab with the exact curves beside it, the locus at the gain set and the gains visited, a dwell
landing on the Response tab, and every trial's numbers worked out again."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.active_control import (
    Controller,
    closed_loop,
    frf,
    oscillating_poles,
    tmd_for,
    tracked_damping,
)
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.course.active_control_trials import MACHINE, OPENING, TRIALS, UNIFORM
from vib_tutorial.view_models import active_control as v
from vib_tutorial.view_models import recorder as rec
from vib_tutorial.view_models.live_control import (
    Disturbance,
    damping_point,
    response_measurement,
    ring_ready,
    steady_response,
)


def trial(name: str) -> v.ControlState:
    return next(t for t in TRIALS if t.name.startswith(name))


def says(t: v.ControlState, *texts: str) -> None:
    for text in texts:
        assert text in t.note, (t.name, text)


def started(t: v.ControlState, system: ChainSystem | None = None):
    """The trial set up and going as the page does: tapped once with a tap."""
    system = t.chain() or system or ChainSystem.uniform()
    s = v.resolve(t, system)
    live = v.live(s, system)
    if s.kind == v.TAP:
        live.tap()
    return s, live


def zetas(system: ChainSystem, ctrl: Controller | None) -> list[tuple[float, float]]:
    return [(p.freq_hz, 100 * p.zeta) for p in oscillating_poles(closed_loop(system, ctrl)[0])]


def test_the_opening_resolves_on_the_chain_it_follows():
    four = ChainSystem.uniform()
    s = v.resolve(OPENING, four)
    assert (s.sensor, s.actuator, s.mass, s.out) == (3, 3, 3, 3)
    assert s.hz == pytest.approx(round(float(four.modes()[0][0]), 3))
    assert v.resolve(s, four) == s
    live = v.live(s, four)
    assert live.t == 0 and not live.z.any() and not live.tapped
    dv = v.damping_view(live, v.Landed())
    assert not dv.now.x.size and not dv.exact and "Tap the chain" in dv.note
    assert "Collocated at m4" in v.readout(live)
    six = ChainSystem.uniform(6)
    assert v.resolve(OPENING, six).actuator == 5


def test_a_tap_lands_its_poles_and_the_exact_curves_show():
    s, live = started(trial("Velocity feedback"))
    landed = v.Landed()
    while not ring_ready(live):
        live.advance(0.5)
    point = damping_point(live)
    assert point is not None
    landed.land(point)
    dv = v.damping_view(live, landed)
    assert len(dv.exact) == 4 and dv.now.x.tolist() == [20.0] * 4
    exact = tracked_damping(UNIFORM, Controller(3, 3, 0.0), dv.exact[0].x)
    assert np.allclose(dv.exact[0].y, 100 * exact[:, 0], equal_nan=True)
    assert sorted(dv.now.y) == pytest.approx(sorted(z for _, z in zetas(UNIFORM, v.control(s).controller())), abs=0.1)
    assert "1 gain measured" in dv.note
    # another gain: a second point; the same gain again replaces the first
    live.set_control(v.control(v.resolve(v.ControlState("", "", gain=40.0), UNIFORM)))
    live.tap()
    while not ring_ready(live):
        live.advance(0.5)
    landed.land(damping_point(live))
    assert len(v.damping_view(live, landed).now.x) == 7  # mode 1 overdamped at 40 N·s/m: three poles ring
    # a new chain: the old points move to "earlier"
    live.set_system(_heavier(UNIFORM))
    dv = v.damping_view(live, landed)
    assert not dv.now.x.size and dv.earlier.x.size == 7 and not dv.exact


def _heavier(system: ChainSystem) -> ChainSystem:
    masses = system.masses.copy()
    masses[0] = 2.0
    return ChainSystem(masses, system.stiffness, system.damping)


def test_the_locus_at_the_gain_set_and_the_gains_visited():
    _, live = started(trial("Velocity feedback"))
    lv = v.locus_view(live, (5.0, 20.0), whole=False)
    assert lv.stable and lv.now.x.size == 4 and lv.open.x.size == 4 and lv.trail.x.size == 8
    assert lv.path.x.size == lv.path_gains.size and lv.path_gains.max() == pytest.approx(v.LOCUS_GAINS[-1])
    _, apart = started(trial("Sensor and actuator apart"))
    lv = v.locus_view(apart, (20.0,), whole=True)
    assert not lv.stable and lv.whole and "unstable" in lv.note
    off = v.live(v.resolve(v.ControlState("", "", on=False), UNIFORM), UNIFORM)
    assert "off" in v.locus_view(off, (), False).note


def test_a_dwell_lands_on_the_response_tab_against_the_exact_curves():
    s, live = started(trial("Active against"))
    recorder = rec.Recorder()
    out = s.out
    assert not v.response_view(live, recorder, out).exact
    landed = None
    while landed is None and live.t < 400.0:
        live.advance(1.0)
        m = response_measurement(live, out)
        if m is not None and m.steady:
            landed = recorder.land(m, v.response_key(live, out))
    assert landed is not None
    rv = v.response_view(live, recorder, out)
    assert [name for _, name in rv.exact] == ["no control", "the absorber"]  # the loop's off
    exact = abs(steady_response(UNIFORM, None, live.tmd, live.disturbance, out, np.array([s.hz]))[0])
    assert rv.now.y[0] == pytest.approx(exact, rel=0.02)
    assert rv.label == "|X4/F| (receptance)" and rv.units == "m/N"
    freqs = v.sweep_frequencies(live)
    assert len(freqs) == v.SWEEP_POINTS and min(freqs) < 1.105 < max(freqs)


def test_the_chain_picture_free_body_and_trace():
    _, live = started(trial("Sensor and actuator apart"))
    while live.t < 4.0:
        live.advance(1.0)
    d = v.chain_picture(live)
    assert (d.sensor, d.actuator) == (0, 3) and abs(d.force) <= 5.0 * (1 + 1e-12)
    assert d.force_scale == pytest.approx(6.0) and d.absorber is None
    back = v.chain_picture(live, at=0.5)
    assert abs(back.force) < 5.0
    tv = v.trace(live, 3)
    assert tv.limit == 5.0 and tv.force_top == pytest.approx(5.0) and tv.sensor.x.size  # m1's shown beside m4's
    assert "u" in {a.symbol for a in v.free_body(live).arrows}
    _, hung = started(trial("Active against"))
    hung.advance(2.0)
    assert v.chain_picture(hung).absorber is not None and "TMD" in {a.symbol for a in v.free_body(hung).arrows}


def test_the_velocity_trials():
    t = trial("Velocity feedback")
    assert t.system().same_as(UNIFORM) and t.gain == 20.0 and t.kind == v.TAP
    open_ = zetas(UNIFORM, None)
    tip = zetas(UNIFORM, Controller(3, 3, 20.0))
    assert round(open_[0][1], 2) == 1.74 and round(tip[0][1], 1) == 71.9
    says(t, "1.74 %", "71.9 %")
    t = trial("Position instead")
    pos = zetas(UNIFORM, Controller(3, 3, 40.0, 0.0, v.POSITION))
    assert round(pos[0][0], 3) == 1.280 and round(pos[0][1], 2) == 1.52
    says(t, "1.105", "1.280 Hz", "1.74 to 1.52 %")
    # about as slowly: mode 1's decay rate ζω hardly moves (at 400 N/m it doubles, as the note says)
    decay = [z * f for f, z in (open_[0], pos[0])]
    assert decay[1] == pytest.approx(decay[0], rel=0.02)
    stiff = zetas(UNIFORM, Controller(3, 3, 400.0, 0.0, v.POSITION))
    assert stiff[0][1] * stiff[0][0] > 1.9 * decay[0]
    t = trial("A high gain")
    high = zetas(UNIFORM, Controller(3, 3, 200.0))
    assert [round(f, 3) for f, _ in high] == [2.435, 4.499, 5.881]
    assert [round(z, 2) for _, z in high] == [6.62, 7.96, 9.44]
    g = np.geomspace(1.0, 1000.0, 600)
    z = tracked_damping(UNIFORM, Controller(3, 3, 0.0), g)
    assert g[np.isnan(z[:, 0])][0] == pytest.approx(26, abs=0.5)
    says(t, "26 N·s/m", "2.435, 4.499 and 5.881 Hz", "6.62, 7.96 and 9.44 %")


def test_the_trials_that_spill_lag_and_pin():
    t = trial("Sensor and actuator apart")
    apart = zetas(UNIFORM, Controller(0, 3, 20.0))
    assert round(apart[1][1], 1) == -10.3 and round(apart[1][0], 3) == 3.194
    says(t, "−10.3 %", "6.1 N·s/m", "3.183 Hz", "5 N", "1.5 s", "54 mm")
    _, live = started(t)
    first = None
    while live.t < 200.0:
        live.advance(2.0)
        if first is None and live.saturated:
            r = live.record
            u = np.abs(r.y[: r.size, live.columns["force"]])
            first = float(r.t[: r.size][np.argmax(u >= 5.0 * (1 - 1e-9))])
    assert first == pytest.approx(1.5, abs=0.05)
    t_, y = live.since_change()
    tail = t_ > t_[-1] - 10.0
    tip = y[tail, 3]
    up = np.flatnonzero(np.diff(np.sign(tip)) > 0)
    assert 1 / np.diff(t_[tail][up]).mean() == pytest.approx(3.183, abs=0.01)  # mode 2's own frequency
    assert np.abs(tip).max() == pytest.approx(0.054, abs=0.0005)

    t = trial("Actuator lag")
    lag = zetas(UNIFORM, Controller(3, 3, 100.0, 0.02))
    assert round(lag[-1][0], 3) == 8.621 and round(lag[-1][1], 2) == -0.63
    says(t, "20 ms", "96 N·s/m", "200", "8.621 Hz", "−0.63 %", "8.5 Hz")
    _, live = started(t)
    while live.t < 200.0:
        live.advance(2.0)
    t_, y = live.since_change()
    tail = t_ > t_[-1] - 10.0
    tip = y[tail, 3]
    up = np.flatnonzero(np.diff(np.sign(tip)) > 0)
    assert 1 / np.diff(t_[tail][up]).mean() == pytest.approx(8.5, abs=0.05)  # it never dies away
    assert np.abs(tip).max() > 1e-3

    t = trial("A hard tap")
    says(t, "0.05 N", "1 N", "0.05 m/s", "1.5 s", "1.7 mm", "0.1 mm")
    _, live = started(t)
    free = v.live(v.resolve(v.ControlState("", ""), UNIFORM), UNIFORM)
    free.tap()
    live.advance(10.0)
    free.advance(10.0)

    def swing(run, at: float) -> float:
        tt, yy = run.since_change()
        near = (tt > at - 0.5) & (tt < at + 0.5)
        return float(np.abs(yy[near, 3]).max())

    tt, yy = live.since_change()
    pinned = np.flatnonzero(np.abs(yy[:, live.columns["force"]]) >= 0.05 * (1 - 1e-9))
    assert tt[pinned[-1]] == pytest.approx(1.5, abs=0.05)
    assert swing(live, 1.0) == pytest.approx(0.0017, abs=0.00005)
    assert swing(free, 1.0) == pytest.approx(0.0001, abs=0.00001)


def test_the_absorber_and_skyhook_trials():
    t = trial("Active against")
    tmd = tmd_for(UNIFORM, 3, 0.05)
    assert round(tmd[1], 3) == 0.116
    f = np.geomspace(0.3, 12.0, 8000)

    def peak(ctrl, absorber=None) -> float:
        A, B, C = closed_loop(UNIFORM, ctrl, absorber)
        return float(np.abs(frf(A, B, C, 3, 3, f)).max())

    assert round(peak(None), 3) == 0.257
    assert round(peak(None, tmd), 3) == 0.051
    assert round(peak(Controller(3, 3, 2.3)), 3) == 0.051
    assert peak(Controller(3, 3, 23.0)) < 0.2 * peak(Controller(3, 3, 2.3))
    says(t, "5 %", "116 g", "0.257", "0.051 m/N", "2.3 N·s/m")

    t = trial("Skyhook")
    assert t.system().same_as(MACHINE) and t.kind == v.FLOOR
    fn = math.sqrt(400.0) / (2 * math.pi)
    floor = Disturbance(kind=v.FLOOR)
    r = np.geomspace(0.1, 10.0, 20001)

    def response(system, ctrl, ratios):
        return np.abs(steady_response(system, ctrl, None, floor, 0, np.asarray(ratios) * fn))

    stiff = ChainSystem(np.array([1.0]), np.array([400.0]), np.array([20.0]))
    sky = Controller(0, 0, 20.0)
    assert round(float(response(MACHINE, None, r).max()), 1) == 5.1
    assert round(float(response(MACHINE, None, [5.0])[0]), 4) == 0.0589
    assert round(float(response(stiff, None, [5.0])[0]), 3) == 0.208
    assert round(float(response(MACHINE, sky, r).max()), 2) == 1.05
    assert round(float(response(MACHINE, sky, [5.0])[0]), 4) == 0.0572
    assert round(5 * fn, 1) == 15.9 and round(5 * fn, 3) == t.hz
    says(t, "0.1", "5.1", "15.9 Hz", "0.0589", "20 N·s/m", "0.208", "0.5", "1.05", "0.0572")


def test_every_trial_and_problem_survives_the_state():
    for t in TRIALS:
        s = v.resolve(t, t.chain() or UNIFORM)
        assert v.resolve(s, t.chain() or UNIFORM) == s, t.name
        assert t.tab in (v.TAB_DAMPING, v.TAB_LOCUS, v.TAB_RESPONSE)
    assert 5 <= len(TRIALS) <= 8
