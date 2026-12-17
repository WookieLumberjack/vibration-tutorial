"""Self-excited's live model (`view_models/live_self.py`): each point a run lands against the closed forms, the live
changes' rules and the books closing, for each of its four bodies (no Qt)."""

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core.self_excited import PARKINSON, Galloping, Viv, galloping_branches
from vib_tutorial.view_models import live_self as ls
from vib_tutorial.view_models.live_self import BELT, GALLOP, VIV, WING


def tapped(p: ls.Params, tap: float | None = None) -> ls.LiveSelf:
    """At rest, then tapped: held a little off rest and let go."""
    live = ls.LiveSelf(p)
    live.hold(p.rest + (0.5 * ls.TAP_LIMIT * p.scale if tap is None else tap))
    live.let_go()
    return live


def until(live: ls.LiveSelf, measure, longest: float = 600.0, step: float = 0.5):
    while live.t < longest:
        live.advance(step)
        point = measure(live)
        if point is not None:
            return point
    raise AssertionError(f"nothing landed in {longest} s")


def books(live: ls.LiveSelf) -> ls.EnergyView:
    view = ls.energy_view(live.record.t[: live.record.size], live.record.y[: live.record.size])
    assert view is not None
    return view


def closes(live: ls.LiveSelf, share: float = 1e-4) -> None:
    view = books(live)
    largest = max(abs(r.value) for r in view.rows)
    assert abs(view.residual) <= share * largest, view.text


@pytest.mark.parametrize("speed", [0.1, 0.18, 0.3])
def test_a_tap_on_the_belt_rings_at_its_linear_zeta(speed):
    p = dataclasses.replace(ls.defaults(BELT), speed=speed)
    point = until(tapped(p), ls.onset_point)
    belt = p.belt()
    assert point.freq_hz[0] == pytest.approx(p.natural_hz, rel=1e-3)  # |s| = ω_n, damped or growing
    assert point.zeta[0] == pytest.approx(belt.zeta, abs=2e-4)
    assert (point.zeta[0] < 0) == (speed < belt.onset)


def test_the_belts_onset_is_where_its_damping_vanishes():
    belt = ls.defaults(BELT).belt()
    at = dataclasses.replace(belt, speed=belt.onset)
    assert at.zeta == pytest.approx(0.0, abs=1e-12)
    assert belt.onset == pytest.approx(0.204, abs=5e-4)


@pytest.mark.parametrize("speed, stuck", [(0.02, 0.4), (0.1, 0.05)])
def test_a_slow_belt_sticks_and_slips_and_its_books_close(speed, stuck):
    p = dataclasses.replace(ls.defaults(BELT), speed=speed)
    live = tapped(p)
    point = until(live, ls.amplitude_point)
    assert point.amplitude > 0
    y = live.record.y[: live.record.size]
    late = y[-2000:]
    assert late[:, ls.COL["stuck"]].mean() > stuck  # a share of each cycle riding the belt
    riding = late[:, ls.COL["stuck"]] > 0
    assert late[riding, ls.COL["v"]] == pytest.approx(speed)
    hold = p.belt().normal * p.static
    assert np.all(np.abs(p.stiffness * late[riding, ls.COL["x"]] + p.damping * speed) <= hold * (1 + 1e-9))
    closes(live)


def test_a_fast_belt_damps_a_tap_back_to_rest():
    p = dataclasses.replace(ls.defaults(BELT), speed=0.3)
    point = until(tapped(p), ls.amplitude_point)
    assert point.amplitude == 0 and math.isnan(point.freq_hz)


def test_a_tap_on_the_square_section_rings_at_den_hartogs_zeta():
    p = ls.defaults(GALLOP)
    point = until(tapped(p), ls.onset_point)
    wind = 0.5 * ls.AIR_DENSITY * p.speed * p.side * PARKINSON[0]  # the wind's negative damping (N·s/m)
    zeta = (p.damping - wind) / (2 * math.sqrt(p.stiffness * p.mass))
    assert point.zeta[0] == pytest.approx(zeta, abs=2e-5)
    assert point.freq_hz[0] == pytest.approx(p.natural_hz, rel=1e-3)
    onset = Galloping(p.side, p.mass, p.natural_hz, p.zeta, ls.AIR_DENSITY).onset
    assert 2 * p.damping / (ls.AIR_DENSITY * p.side * PARKINSON[0]) == pytest.approx(onset)


def test_galloping_settles_on_either_stable_swing():
    """At 6 m/s the averaged branches have two stable swings: a small start grows to the smaller, a large pluck
    settles on the larger."""
    p = ls.defaults(GALLOP)
    g = Galloping(p.side, p.mass, p.natural_hz, p.zeta, ls.AIR_DENSITY)
    stable = sorted(float(b.amplitude[0]) for b in galloping_branches(g, np.array([p.speed])) if b.stable)
    small = until(tapped(p, 0.005), ls.amplitude_point, 2000.0, 2.0)
    large = until(tapped(p, 0.15), ls.amplitude_point, 2000.0, 2.0)
    assert small.amplitude == pytest.approx(stable[0], rel=0.05)  # averaging's one-harmonic error
    assert large.amplitude == pytest.approx(stable[1], rel=0.01)


@pytest.mark.parametrize("reduced", [5.5, 9.0])
def test_the_cylinder_locks_in_as_the_old_sweep_did(reduced):
    p = ls.defaults(VIV)
    p = dataclasses.replace(p, speed=reduced * p.natural_hz * p.diameter)
    live = ls.LiveSelf(p)
    point = until(live, ls.amplitude_point)
    old = Viv(p.diameter, p.mass, p.natural_hz, p.zeta, reduced)
    amplitude, ratio = old.sweep(np.array([reduced]))
    assert point.ratio(p) == pytest.approx(float(ratio[0]), rel=0.02)
    assert point.amplitude / p.diameter == pytest.approx(float(amplitude[0]), rel=0.05)
    assert ls.onset_point(live) is None  # its wake never rests
    closes(live)


def test_a_light_cylinder_locks_in_over_a_wider_band():
    heavy = ls.defaults(VIV)
    mass = 4.0
    mt = mass + heavy.added_mass
    light = dataclasses.replace(heavy, mass=mass, stiffness=mt * ls.TWO_PI**2, damping=2 * 0.005 * mt * ls.TWO_PI)
    assert light.natural_hz == pytest.approx(heavy.natural_hz)
    swing = []
    for p in (heavy, light):
        p = dataclasses.replace(p, speed=7.0 * p.natural_hz * p.diameter)
        swing.append(until(ls.LiveSelf(p), ls.amplitude_point).amplitude / p.diameter)
    assert swing[0] < 0.05 < 0.15 < swing[1]  # at U_r = 7 the heavy one has let go, the light one hasn't


@pytest.mark.parametrize("speed", [10.0, 18.0])
def test_a_tap_on_the_wing_rings_its_two_modes(speed):
    p = dataclasses.replace(ls.defaults(WING), speed=speed)
    point = until(tapped(p, 0.002), ls.onset_point)
    poles = p.flutter().poles(speed)
    up = sorted((s for s in poles if s.imag > 0), key=abs)
    assert point.freq_hz == pytest.approx([abs(s) / ls.TWO_PI for s in up], rel=1e-3)
    assert point.zeta == pytest.approx([-s.real / abs(s) for s in up], abs=2e-4)


def test_past_flutter_the_wing_settles_on_a_limit_cycle():
    p = ls.defaults(WING)
    assert p.flutter().flutter_speed() == pytest.approx(20.7, abs=0.05)
    p = dataclasses.replace(p, speed=25.0)
    live = tapped(p, 0.002)
    point = until(live, ls.amplitude_point)
    assert 0.01 < point.amplitude < 0.1
    theta = live.record.y[: live.record.size, ls.COL["a"]]
    assert 0.1 < np.abs(theta[-500:]).max() < 0.3  # the hardening pitch spring holds it
    closes(live)


@pytest.mark.parametrize("body", ls.BODIES)
def test_live_changes_keep_momentum_and_book_their_jumps(body):
    p = ls.defaults(body)
    if body == BELT:
        p = dataclasses.replace(p, speed=0.3)  # sliding throughout: no sticking to carry it
    live = tapped(p, 0.2 * p.scale) if body != VIV else ls.LiveSelf(p)
    live.advance(1.3)
    heavier = dataclasses.replace(p, mass=1.5 * p.mass)
    if body == WING:
        before = np.array([[p.mass, p.unbalance], [p.unbalance, p.inertia]]) @ [live.v, live.w]
        live.set_params(heavier)
        after = np.array([[heavier.mass, heavier.unbalance], [heavier.unbalance, heavier.inertia]]) @ [live.v, live.w]
        assert after == pytest.approx(before)
    else:
        momentum = p.moving_mass * live.v
        live.set_params(heavier)
        assert heavier.moving_mass * live.v == pytest.approx(momentum)
    assert live.capture_loss > 0
    live.advance(0.7)
    x = live.x
    stiffer = dataclasses.replace(heavier, stiffness=1.2 * heavier.stiffness, speed=1.1 * heavier.speed)
    before = live.spring_work
    live.set_params(stiffer)
    assert live.spring_work - before == pytest.approx(0.5 * 0.2 * heavier.stiffness * x * x)
    live.advance(0.7)
    live.set_params(dataclasses.replace(stiffer, mass=p.mass))
    assert live.carried_off > 0
    live.advance(1.0)
    closes(live)
    assert len(live.edits) == (3 if body == VIV else 4)  # a tap's let-go is marked too


def test_a_stuck_block_rides_a_new_belt_speed_and_the_belt_books_it():
    p = dataclasses.replace(ls.defaults(BELT), speed=0.02)
    live = tapped(p)
    until(live, ls.amplitude_point)
    while not live.stuck:
        live.advance(0.01)
    live.set_params(dataclasses.replace(p, speed=0.03))
    assert live.v == 0.03
    live.advance(2.0)
    closes(live)


def test_a_hold_stops_the_clock_and_books_the_hand():
    p = ls.defaults(GALLOP)
    live = ls.LiveSelf(p)
    live.hold(0.02)
    assert live.advance(1.0) == 0 and live.t == 0
    live.let_go()
    live.advance(1.0)
    assert live.released == pytest.approx(0.5 * p.stiffness * 0.02**2)
    closes(live)


def test_a_new_body_starts_again_at_rest():
    live = tapped(ls.defaults(BELT))
    live.advance(1.0)
    live.set_params(ls.defaults(WING))
    assert live.t == 0 and live.record.size == 0 and live.x == 0


def test_landed_keeps_both_swings_at_a_speed():
    landed = ls.Landed()
    key = ls._key(ls.defaults(GALLOP))
    landed.land_amplitude(ls.AmplitudePoint(6.0, 0.05, 2.0, key))
    landed.land_amplitude(ls.AmplitudePoint(6.0, 0.128, 2.0, key))
    landed.land_amplitude(ls.AmplitudePoint(6.0, 0.051, 2.0, key))  # replaces the first
    assert sorted(p.amplitude for p in landed.amplitudes) == [0.051, 0.128]
    landed.land_onset(ls.OnsetPoint(6.0, (2.0,), (-0.003,), key))
    landed.land_onset(ls.OnsetPoint(6.0, (2.0,), (-0.0029,), key))
    assert len(landed.onsets) == 1
    landed.clear()
    assert not landed.onsets and not landed.amplitudes


@pytest.mark.parametrize("body", ls.BODIES)
def test_the_free_body_adds_up(body):
    p = ls.defaults(body)
    live = tapped(p, 0.2 * p.scale) if body != VIV else ls.LiveSelf(p)
    live.advance(0.9)
    fb = ls.free_body(live)
    assert fb.net.value == pytest.approx(math.fsum(a.value for a in fb.arrows))
    live.hold(live.x)
    held = ls.free_body(live)
    assert held.net.value == pytest.approx(0.0, abs=1e-12)
