"""The live Duffing oscillator (`view_models/live_duffing.py`): what the reader builds from it matches the theory,
and its live changes keep the physics."""

import math

import numpy as np
import pytest

from vib_tutorial.core.duffing import (
    Duffing,
    Sweep,
    amplitudes,
    floquet_growth,
    measured_jump,
    parametric_amplitudes,
    response_curve,
)
from vib_tutorial.view_models import live_duffing as ld

FN = math.sqrt(400.0) / (2 * math.pi)  # the default spring's natural frequency (Hz)


def run(live: ld.LiveDuffing, seconds: float, chunk: float = 0.25):
    """Step on `seconds`, a chunk at a time; the last steady point and Ince–Strutt point seen."""
    landed = pumped = None
    for _ in range(round(seconds / chunk)):
        live.advance(chunk)
        landed = ld.steady(live) or landed
        pumped = pumped or ld.pump_point(live)
    return landed, pumped


def books(live: ld.LiveDuffing):
    n = live.record.size
    view = ld.energy_view(live.record.t[:n], live.record.y[:n])
    assert view is not None
    return view


def closes(live: ld.LiveDuffing, within: float = 1e-3) -> None:
    view = books(live)
    assert abs(view.residual) <= within * max(abs(r.value) for r in view.rows), view.text


def test_a_dwell_lands_both_branches_on_harmonic_balance():
    live = ld.LiveDuffing(excitation=ld.Excitation(freq_hz=4.0))
    a, stable = amplitudes(Duffing(), 4.0)
    assert stable.tolist() == [True, False, True]
    dwell = ld.Dwell()
    lower, _ = run(live, 40.0)
    assert lower is not None and lower.amplitude == pytest.approx(a[0], rel=2e-3)
    dwell.land(lower)
    live.start_on(float(a[-1]))  # a hand sets it going on the upper branch: it stays there
    upper, _ = run(live, 40.0)
    # harmonic balance keeps one harmonic: up there, with 3X at 1.7 % of 1X, it's 0.8 % high
    assert upper is not None and upper.amplitude == pytest.approx(a[-1], rel=1e-2)
    dwell.land(upper)
    dwell.land(upper)  # the same branch again: in its place
    assert [p.amplitude for p in dwell.current(ld._key(live))] == [lower.amplitude, upper.amplitude]
    closes(live)  # the hand's start booked


def test_a_sweep_jumps_just_past_each_fold():
    live = ld.LiveDuffing(excitation=ld.Excitation(freq_hz=2.0))
    live.sweep(Sweep.UP_DOWN, 2.0, 6.0, 120.0)
    assert ld.steady(live) is None
    run(live, 240.0, chunk=1.0)
    up_fold, down_fold = sorted(f.freq_hz for f in response_curve(Duffing(), 6.0).folds)[::-1]
    up, down = measured_jump(live.cycles, "up"), measured_jump(live.cycles, "down")
    assert up is not None and up_fold < up < up_fold + 0.25  # the sweep overruns the fold a little
    assert down is not None and down_fold - 0.15 < down < down_fold
    assert not live.sweeping and live.excitation.freq_hz == pytest.approx(2.0)
    assert live.changed_at == pytest.approx(live.t, abs=1.0)  # the sweep's end starts a held state
    closes(live)


@pytest.mark.parametrize("ratio, depth", [(2.0, 0.3), (1.9, 0.3), (2.0, 0.6), (1.0, 0.9)])
def test_a_pumped_rest_that_grows_lands_floquets_rate(ratio, depth):
    live = ld.LiveDuffing(ld.Params(cubic=0.0), ld.Excitation(ld.PUMP, pump=depth, freq_hz=ratio * FN))
    _, point = run(live, 40.0)
    expected = floquet_growth(Duffing().zeta, np.array([ratio]), np.array([depth]))[0, 0]
    assert point is not None and point.grows
    assert point.ratio == pytest.approx(ratio) and point.depth == depth
    assert point.rate == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("ratio", [1.8, 2.4])
def test_a_pumped_rest_outside_the_tongue_stays(ratio):
    live = ld.LiveDuffing(ld.Params(cubic=0.0), ld.Excitation(ld.PUMP, pump=0.3, freq_hz=ratio * FN))
    _, point = run(live, 25.0)
    assert point is not None and not point.grows and math.isnan(point.rate)


def test_a_hardening_spring_stops_the_pumped_swing_on_its_branch():
    live = ld.LiveDuffing(excitation=ld.Excitation(ld.PUMP, pump=0.3, freq_hz=2.0 * FN))
    landed, point = run(live, 60.0)
    assert point is not None and point.grows
    a, stable = parametric_amplitudes(Duffing(force=0.0, pump=0.3), 2.0 * FN)
    assert landed is not None and landed.half
    assert landed.amplitude == pytest.approx(a[stable & (a > 0)][0], rel=5e-3)
    closes(live)


def test_a_pluck_traces_the_backbone():
    live = ld.LiveDuffing(excitation=ld.Excitation(ld.FREE))
    live.hold(0.05)
    live.let_go()
    run(live, 10.0)
    bone = ld.backbone(live)
    assert bone is not None and bone.amplitude.size > 20
    assert bone.amplitude[0] > 2 * bone.amplitude[-1]  # dying away ...
    assert bone.freq_hz[0] > bone.freq_hz[-1]  # ... and slowing: a hardening spring
    assert bone.freq_hz == pytest.approx(Duffing().backbone_hz(bone.amplitude), rel=5e-3)
    assert ld.harmonics(live) is None and ld.steady(live) is None
    closes(live)


def test_harmonics_show_the_cubic():
    linear = ld.LiveDuffing(ld.Params(cubic=0.0), ld.Excitation(freq_hz=3.0))
    run(linear, 30.0)
    h = ld.harmonics(linear)
    assert h is not None and h.periods == ld.HARMONIC_PERIODS
    one = h.amplitudes[h.orders.index(1.0)]
    assert np.delete(h.amplitudes, h.orders.index(1.0)).max() < 1e-6 * one
    hard = ld.LiveDuffing(excitation=ld.Excitation(freq_hz=3.0))
    run(hard, 30.0)
    h = ld.harmonics(hard)
    assert h is not None
    third = h.amplitudes[h.orders.index(3.0)] / h.amplitudes[h.orders.index(1.0)]
    assert 1e-3 < third < 0.1  # odd harmonics: the spring's force is odd in x ...
    assert h.amplitudes[h.orders.index(2.0)] < 1e-6 * h.amplitudes[h.orders.index(1.0)]  # ... so no even ones


def test_live_changes_keep_the_motion_and_book_their_energy():
    live = ld.LiveDuffing(excitation=ld.Excitation(freq_hz=3.5))
    run(live, 5.0)
    x, v, t = live.x, live.v, live.t
    live.set_params(ld.Params(mass=2.0))  # heavier: captured at rest, the momentum kept
    assert (live.x, live.v, live.t) == (x, pytest.approx(v / 2), t)
    assert live.capture_loss == pytest.approx(0.25 * v * v)
    assert live.edits[-1] == t and live.changed_at == t
    run(live, 2.0)
    x, v = live.x, live.v
    live.set_params(ld.Params(mass=0.5, stiffness=300.0, cubic=-1e4))  # lighter, keeping v; a softening spring
    assert (live.x, live.v) == (x, v)
    assert live.carried_off == pytest.approx(0.5 * 1.5 * v * v)
    assert live.spring_work == pytest.approx(
        ld.Params(mass=0.5, stiffness=300.0, cubic=-1e4).potential(x) - ld.Params(mass=2.0).potential(x)
    )
    run(live, 3.0)
    live.hold(0.03)
    live.hold(0.02)
    assert live.advance(1.0) == 0  # held: the clock stops
    live.let_go()
    run(live, 3.0)
    closes(live)
    live.set_excitation(ld.Excitation(freq_hz=4.0))  # the phase runs on: no jump in the force
    assert live.force_now == pytest.approx(2.0 * math.cos(live.phase))


def test_the_free_body_adds_up_and_a_hand_holds_it_still():
    live = ld.LiveDuffing(excitation=ld.Excitation(ld.PUMP))
    run(live, 2.0)
    body = ld.free_body(live)
    p = live.params
    expected = live.force_now - p.damping * live.v - p.stiffness * live.x - p.cubic * live.x**3 + live.pump_force
    assert body.net.value == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert [a.name for a in body.arrows] == ["spring", "cubic", "pump", "damper", "drive"]
    live.hold(0.02)
    held = ld.free_body(live)
    assert [a.name for a in held.arrows][-1] == "hand" and held.net.value == pytest.approx(0.0, abs=1e-12)


def test_over_the_hilltop_it_runs_away_and_a_hand_brings_it_back():
    soft = ld.Params(cubic=-4e4)
    live = ld.LiveDuffing(soft, ld.Excitation(ld.FREE))
    escape = math.sqrt(400.0 / 4e4)
    live.hold(1.05 * escape)
    live.let_go()
    run(live, 3.0)
    assert live.escaped and live.advance(0.5) == 0
    live.hold(0.01)
    assert not live.escaped
    live.let_go()
    assert live.advance(0.5) > 0
