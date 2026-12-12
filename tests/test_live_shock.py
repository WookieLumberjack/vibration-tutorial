"""Shock and earthquakes' live run (`view_models/live_shock.py`): the row's peaks against `core/shock.srs`, the
reached bound, the building against `core/shock.chain_response`, the row on a floor, the live changes, a ground
motion."""

import numpy as np
import pytest

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.seismic import Design, building, on_bearings
from vib_tutorial.core.shock import Pulse, Record, Shape, chain_response, srs
from vib_tutorial.view_models.live_shock import LiveShock, Shot, row

CHAIN = ChainSystem.uniform(3)


def run_to(live: LiveShock, seconds: float) -> LiveShock:
    while live.t < seconds:
        live.advance(min(1.0, seconds - live.t))
    return live


def test_it_waits_at_rest_and_a_pulse_builds_the_srs_live():
    shot = Shot(Pulse(Shape.HALF_SINE, 10.0, 0.1))
    live = LiveShock(CHAIN, row(shot))
    run_to(live, 0.5)
    assert not live.s.any() and live.rec is None and not live.peaks.maximax.any()
    live.fire(shot)
    assert live.edits == [live.t] and live.h <= 1.0 / (20 * live.freqs.max())
    t0 = live.t
    run_to(live, t0 + 0.05)  # half way through the pulse: nothing reached yet
    assert not live.peaks.reached.any() and live.peaks.maximax.any()
    run_to(live, t0 + 12.0)
    assert live.peaks.reached.all()
    exact = srs(live.rec, live.freqs, live.zeta)
    assert live.peaks.maximax == pytest.approx(exact.maximax, rel=2e-3)
    assert live.peaks.primary == pytest.approx(exact.primary.max(axis=0), rel=2e-3)
    assert live.peaks.residual == pytest.approx(exact.residual.max(axis=0), rel=2e-3)
    soft, stiff = live.peaks.maximax[0], live.peaks.maximax[-1]
    assert soft < 0.5 * 10 * 9.80665 and stiff == pytest.approx(10 * 9.80665, rel=0.02)  # an impulse; the pulse itself
    assert live.peaks.when[-1] == pytest.approx(0.05, abs=0.005)  # the stiff one follows the pulse's top


def test_a_reached_peak_never_grows():
    live = LiveShock(CHAIN, row(Shot()))
    live.fire(Shot(Pulse(Shape.TERMINAL_PEAK, 10.0, 0.1)))
    seen = np.zeros(live.m, dtype=bool)
    held = np.zeros(live.m)
    for _ in range(80):
        live.advance(0.1)
        now = live.peaks.reached & ~seen
        held[now] = live.peaks.maximax[now]
        assert live.peaks.maximax[seen] == pytest.approx(held[seen])
        seen |= live.peaks.reached


def test_the_building_on_the_table_is_the_chain_on_its_base():
    shot = Shot(Pulse(Shape.HALF_SINE, 2.0, 0.2))
    live = LiveShock(CHAIN, row(shot))
    live.fire(shot)
    rec = live.rec
    assert rec is not None
    t0 = live.t
    run_to(live, t0 + 4.0)
    a = np.concatenate([rec.a, np.zeros(round(4.0 * rec.fs) - rec.a.size)])
    exact = chain_response(CHAIN, a, rec.fs)
    assert live.peaks.floor == pytest.approx(np.abs(exact.displacement).max(axis=0), rel=2e-3)
    drift = np.diff(exact.displacement, prepend=0.0, axis=1)
    assert live.peaks.drift == pytest.approx(np.abs(drift).max(axis=0), rel=2e-3)
    assert live.peaks.shear == pytest.approx(live.peaks.drift * CHAIN.stiffness)


def test_the_row_on_a_floor_takes_the_floors_shock():
    """A component on the top mass: the row stepped on the floor's absolute acceleration, the SRS of that record."""
    shot = Shot(Pulse(Shape.HALF_SINE, 2.0, 0.2))
    live = LiveShock(CHAIN, row(shot), mount=2)
    live.fire(shot)
    rec = live.rec
    assert rec is not None
    run_to(live, live.t + 40.0)
    a = np.concatenate([rec.a, np.zeros(round(40.0 * rec.fs) - rec.a.size)])
    floor = Record(shot.pulse, rec.fs, chain_response(CHAIN, a, rec.fs).acceleration[:, 2], None)
    exact = srs(floor, live.freqs, live.zeta)
    assert live.peaks.maximax == pytest.approx(exact.maximax, rel=5e-3)
    modes = CHAIN.modes()[0]
    near = np.argmin(np.abs(live.freqs - modes[0]))
    assert live.peaks.maximax[near] > 3 * live.peaks.maximax[0]  # the floor's ring: the row near its mode answers
    assert live.peaks.reached.all()


def test_the_live_changes():
    live = LiveShock(CHAIN, row(Shot()))
    live.fire(Shot(Pulse(Shape.HALF_SINE, 10.0, 0.1)))
    run_to(live, 0.3)
    before = live.peaks.maximax.copy()
    q = live.swings
    f = live.freqs.copy()
    f[3] *= 1.2
    live.set_row(f)
    assert live.swings == pytest.approx(q) and live.peaks.maximax[3] == 0.0
    assert np.delete(live.peaks.maximax, 3) == pytest.approx(np.delete(before, 3))
    live.set_row(f, zeta=0.02)
    assert live.zeta == 0.02 and not live.peaks.maximax.any()
    z = live.floors
    stiffer = ChainSystem(CHAIN.masses, CHAIN.stiffness * [2.0, 1.0, 1.0], CHAIN.damping)
    live.set_building(stiffer)
    assert live.floors == pytest.approx(z) and live.edits[-1] == live.t
    v = live.s[2 + 3 : 2 + 6] + live.s[1]
    heavier = ChainSystem(CHAIN.masses * [1.0, 2.0, 1.0], stiffer.stiffness, CHAIN.damping)
    live.set_building(heavier)
    v_new = live.s[2 + 3 : 2 + 6] + live.s[1]
    assert v_new[1] == pytest.approx(v[1] / 2.0) and v_new[0] == pytest.approx(v[0])  # momentum kept, absolute
    live.set_building(ChainSystem.uniform(4))  # another building: at rest on the table
    assert live.n == 4 and not live.floors.any() and live.m == 12
    live.set_mount(3)
    assert live.mount == 3 and not live.swings.any()
    live.reset()
    assert live.t == 0 and live.rec is None and not live.s.any() and not live.edits


def test_a_ground_motion_shakes_the_building():
    shot = Shot(quake=True, design=Design(0.3))
    tall = building(5)
    live = LiveShock(tall, row(shot))
    assert live.freqs[0] == pytest.approx(0.25) and live.freqs[-1] == pytest.approx(12.0)
    live.fire(shot)
    rec = live.rec
    assert rec is not None and rec.fs == 100.0 and live.h <= rec.h
    run_to(live, 30.0)
    assert np.abs(live.record.y[: live.record.size, 0]).max() == pytest.approx(np.abs(rec.a).max(), rel=1e-6)
    exact = srs(rec, live.freqs, live.zeta)
    assert live.peaks.maximax == pytest.approx(exact.maximax, rel=1e-2)
    assert live.peaks.base_shear > 0 and live.peaks.floor[-1] == live.peaks.floor.max()


def test_bearings_under_the_building_cut_its_base_shear():
    """The Base isolation trial's building, live under one ground motion: the story above the bearings carries far
    less than the fixed building's first story, and drifts far less."""
    shot = Shot(quake=True, design=Design(0.3))
    fixed = building(5)
    isolated = on_bearings(fixed)
    assert isolated.n == 6 and 1.0 / isolated.modes()[0][0] == pytest.approx(2.94, abs=0.01)  # the trial's T_b
    rigid = 2 * np.pi * np.sqrt(isolated.masses.sum() / isolated.stiffness[0])
    assert rigid == pytest.approx(2.81, abs=0.01)  # as one rigid block, a little less
    runs = []
    for b in (fixed, isolated):
        live = LiveShock(b, row(shot))
        live.fire(shot)
        runs.append(run_to(live, 30.0).peaks)
    assert runs[1].shear[1] < 0.3 * runs[0].shear[0] and runs[1].drift[1] < 0.3 * runs[0].drift[0]
    assert runs[1].floor[0] > 3 * runs[0].floor[0]  # the bearings take the motion
