"""Active control's live run (`view_models/live_control.py`): the steps against the closed loop's exact response, a
tap's ring landing the closed loop's poles (collocated, pinned, spilling over, lagging, fed back by position), the
dwell against the exact receptance and transmissibility, the actuator's limit holding an unstable loop to a limit
cycle, and the live changes' rules."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg

from vib_tutorial.core.active_control import POSITION, Controller, closed_loop, oscillating_poles, tmd_for
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.view_models.live_control import (
    FLOOR,
    SINE,
    TAP,
    Control,
    Disturbance,
    LiveControl,
    damping_point,
    free_body,
    response_measurement,
    ring_ready,
    steady_response,
)

CHAIN = ChainSystem.uniform(4)  # 1 kg, 400 N/m, 2 N·s/m: the page's


def exact(live: LiveControl, out: int, f: np.ndarray) -> np.ndarray:
    """The run's exact steady response at mass `out`, the loop as it's set."""
    ctrl = live.control.controller() if live.control.on else None
    return steady_response(live.system, ctrl, live.tmd, live.disturbance, out, f)


def rung(control: Control) -> LiveControl:
    live = LiveControl(CHAIN, control)
    live.tap(3)
    while not ring_ready(live):
        live.advance(0.25)
    return live


def test_a_tap_rings_down_as_the_closed_loop_does_exactly():
    control = Control(gain=20.0, lag=0.02)
    live = LiveControl(CHAIN, control)
    live.tap(3)
    assert live.v[3] == pytest.approx(0.05)  # J/m
    z0 = live.z.copy()
    live.advance(1.0)
    A = closed_loop(CHAIN, control.controller())[0]
    assert np.abs(scipy.linalg.expm(A * live.t) @ z0 - live.z).max() < 1e-12
    assert live.h <= 1.0 / (40 * 6.0)


@pytest.mark.parametrize(
    "control",
    [
        Control(gain=0.0),  # the chain's own
        Control(gain=20.0),  # the first trial
        Control(gain=200.0),  # m4 pinned: three modes of the chain with m4 fixed, mode 1 overdamped
        Control(sensor=0, actuator=3, gain=20.0, limit=50.0),  # spillover: mode 2 grows
        Control(gain=100.0, lag=0.02, limit=5.0),  # lag: a pole past 8 Hz grows
        Control(gain=400.0, law=POSITION),  # position: stiffer, the damping hardly changed
    ],
)
def test_a_taps_ring_lands_the_closed_loops_poles(control):
    live = rung(control)
    point = damping_point(live)
    exact = oscillating_poles(closed_loop(CHAIN, control.controller())[0])
    assert point is not None and point.gain == control.gain
    assert point.freq_hz == pytest.approx([p.freq_hz for p in exact], abs=1e-3)
    assert point.zeta == pytest.approx([p.zeta for p in exact], abs=1e-3)
    assert point.key == live.key() and point.key.control.gain == 0.0  # the gain is the point's axis


def test_no_point_without_a_tap_since_the_last_change():
    live = rung(Control(gain=20.0))
    assert damping_point(live) is not None
    live.set_control(Control(gain=30.0))
    assert not ring_ready(live) and damping_point(live) is None


@pytest.mark.parametrize("kind", [SINE, FLOOR])
def test_a_dwell_lands_the_exact_receptance_or_transmissibility(kind):
    live = LiveControl(CHAIN, Control(gain=5.0), Disturbance(kind=kind, mass=3, freq=1.5))
    measured = None
    while live.t < 100.0:
        live.advance(0.25)
        measured = response_measurement(live, 3)
        if measured is not None and measured.steady:
            break
    assert measured is not None and measured.steady
    want = exact(live, 3, np.array([1.5]))[0]
    assert abs(measured.response - want) < 2e-3 * abs(want)
    assert response_measurement(LiveControl(CHAIN), 3) is None  # a tap has no drive


def test_velocity_feedback_against_a_shaking_floor_is_a_skyhook_damper():
    """With the floor moving, feeding back m1's absolute velocity is a damper from m1 to the sky: the chain with
    a grounded damper g on m1, the floor moving only through k1 and c1."""
    g = 40.0
    live = LiveControl(CHAIN, Control(sensor=0, actuator=0, gain=g), Disturbance(kind=FLOOR, freq=1.0))
    f = np.array([0.5, 1.1, 3.0])
    M, C, K = CHAIN.matrices()
    C = C.copy()
    C[0, 0] += g
    w = 2 * np.pi * f
    direct = [np.linalg.solve(K - wk**2 * M + 1j * wk * C, np.eye(4)[0])[3] * (400.0 + 1j * wk * 2.0) for wk in w]
    assert exact(live, 3, f) == pytest.approx(direct, rel=1e-9)


def test_the_actuators_limit_holds_an_unstable_loop_to_a_limit_cycle():
    live = LiveControl(CHAIN, Control(sensor=0, actuator=3, gain=20.0, limit=2.0))
    assert not live.stable()
    live.tap(3)
    while live.t < 60.0:
        live.advance(1.0)
    t, y = live.since_change()
    force = y[:, live.columns["force"]]
    assert np.abs(force).max() == pytest.approx(2.0)  # it pushes its limit, never more
    tip = y[:, 3]
    last, before = tip[t > 55.0], tip[(t > 50.0) & (t <= 55.0)]
    assert np.abs(last).max() == pytest.approx(np.abs(before).max(), rel=0.02)  # steady: a limit cycle
    assert np.abs(last).max() < 0.05


def test_a_heavier_mass_keeps_its_momentum_and_the_change_is_marked():
    live = LiveControl(CHAIN, Control(gain=5.0))
    live.tap(2)
    live.advance(0.3)
    p = live.v * CHAIN.masses
    x = live.x.copy()
    heavier = ChainSystem(np.array([1.0, 1.0, 2.0, 1.0]), CHAIN.stiffness, CHAIN.damping)
    live.set_system(heavier)
    assert live.v * heavier.masses == pytest.approx(p)
    assert live.x == pytest.approx(x)
    assert live.changed_at == live.t and live.edits[-1] == live.t
    with pytest.raises(ValueError):
        live.set_system(ChainSystem.uniform(5))


def test_the_lags_states_come_and_go_and_the_chain_carries_on():
    live = LiveControl(CHAIN, Control(gain=20.0))
    live.tap(3)
    live.advance(0.2)
    x, v = live.x.copy(), live.v.copy()
    live.set_control(Control(gain=20.0, lag=0.01))
    assert live.z.size == 10 and live.x == pytest.approx(x) and live.v == pytest.approx(v)
    assert live.z[8:] == pytest.approx([0.0, 0.0])  # added at zero
    live.advance(0.2)
    lags = live.z[8:].copy()
    assert np.abs(lags).max() > 0
    live.set_control(Control(gain=30.0, lag=0.01))
    assert live.z[8:] == pytest.approx(lags)  # a gain change keeps them
    live.set_control(Control(gain=30.0))
    assert live.z.size == 8


def test_with_the_loop_off_the_actuator_pushes_nothing_but_the_lags_still_follow_the_sensor():
    live = LiveControl(CHAIN, Control(gain=20.0, lag=0.01, on=False))
    live.tap(3)
    live.advance(0.5)
    _, y = live.since_change()
    assert np.all(y[:, live.columns["force"]] == 0.0)
    assert np.abs(live.z[8:]).max() > 0
    asked = float(live.z[9])
    live.set_control(Control(gain=20.0, lag=0.01))
    live.advance(live.h)
    assert live.force == pytest.approx(asked, rel=0.05)  # on again from what the lags hold


def test_an_absorber_hangs_on_the_actuators_mass_moving_with_it():
    live = LiveControl(CHAIN, Control(gain=2.3))
    live.tap(3)
    live.advance(0.4)
    x, v = live.x.copy(), live.v.copy()
    live.set_absorber(0.05)
    assert live.tmd == tmd_for(CHAIN, 3, 0.05)
    assert live.tmd[1] == pytest.approx(0.116, abs=5e-4)
    assert live.absorber_x == pytest.approx(x[3]) and live.v == pytest.approx(v)
    live.advance(0.5)
    _, y = live.since_change()
    assert np.abs(y[:, live.columns["absorber"]] - y[:, 3]).max() > 0  # it swings on its own
    live.set_absorber(None)
    assert live.tmd is None and live.z.size == 8


def test_a_change_of_frequency_keeps_the_drives_phase():
    live = LiveControl(CHAIN, Control(gain=5.0), Disturbance(kind=SINE, freq=1.0))
    live.advance(1.3)
    phase = live.sine.phase
    live.set_disturbance(Disturbance(kind=SINE, freq=2.0))
    assert live.sine.phase == phase
    live.advance(live.h)
    assert live.sine.phase == pytest.approx(phase + 2 * math.pi * 2.0 * live.h)


def test_the_free_body_sums_to_the_actuators_mass_times_its_acceleration():
    for disturbance in (Disturbance(kind=TAP), Disturbance(kind=SINE, mass=3, freq=1.2), Disturbance(kind=FLOOR)):
        live = LiveControl(CHAIN, Control(sensor=0, actuator=3, gain=10.0, limit=1.0), disturbance)
        live.set_absorber(0.05)
        live.tap(3)
        live.advance(0.73)
        z = live.z
        w = 0.0 if disturbance.kind == TAP else live._w  # the disturbance's input now
        rate = live.lp.A @ z + live.lp.b * live.force + live.d * w
        body = free_body(live)
        m4 = float(CHAIN.masses[3])
        assert body.net.value == pytest.approx(m4 * rate[5 + 3], abs=1e-9)
        assert {a.name for a in body.arrows} >= {"springs", "dampers", "actuator", "absorber"}


def test_a_controller_measures_what_the_law_says():
    """The closed loop's poles for a position loop are the chain's with a spring g to the ground at the actuator."""
    g = 400.0
    stiffer = Controller(3, 3, g, 0.0, POSITION)
    M, _, K = CHAIN.matrices()
    K = K.copy()
    K[3, 3] += g
    lam = scipy.linalg.eigvals(K, M)
    assert sorted(p.freq_hz for p in oscillating_poles(closed_loop(CHAIN, stiffer)[0])) == pytest.approx(
        sorted(np.sqrt(lam.real) / (2 * np.pi)), abs=0.02
    )


def test_a_hard_tap_lands_the_ring_once_the_actuator_lets_go():
    control = Control(gain=20.0, limit=0.05)  # the tap asks for 1 N: pinned for its first 1.5 s
    live = LiveControl(CHAIN, control)
    live.tap(3)
    live.advance(0.5)
    assert live.saturated and not ring_ready(live) and damping_point(live) is None
    live = rung(control)
    point = damping_point(live)
    exact = oscillating_poles(closed_loop(CHAIN, control.controller())[0])
    assert point is not None and not live.saturated
    assert point.freq_hz == pytest.approx([p.freq_hz for p in exact], abs=1e-3)
    assert point.zeta == pytest.approx([p.zeta for p in exact], abs=1e-3)
