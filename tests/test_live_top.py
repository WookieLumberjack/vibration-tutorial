"""The top live (#478 Phase 5, Gyroscope): a push's impulse and work, a spin-up, a live change keeping L, the
books closing through them in the cup and on a table, and the panels worked out from it (the potential with
what the top has now, the precession built by dwelling, the free-body diagram adding up to m·a)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core.gyroscope import RPM, Launch, Motion, Shape, Top, steady_precession
from vib_tutorial.core.sliding_top import RoundTop
from vib_tutorial.view_models import gyroscope as vm
from vib_tutorial.view_models.live_top import AXIS, MOMENTUM, PUSH_TIME, LiveTop

FRAME = 1 / 60
TOP = Top()


def run(live: LiveTop, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def closes(live: LiveTop) -> float:
    view = live.energy_view()
    assert view is not None
    return abs(view.residual) / max(abs(r.value) for r in view.rows)


def steady(spin_rpm: float = 1500.0, tilt: float = 30.0, top: Top = TOP) -> Motion:
    return Motion.launched(top, spin_rpm * RPM, math.radians(tilt), Launch.SLOW)


def test_a_push_moves_l_by_its_impulse_and_books_its_work():
    live = LiveTop(steady())
    run(live, 0.5)
    Lz = float(live.last()[MOMENTUM][2])  # gravity's moment is horizontal: it keeps L·ẑ
    live.push((0.0, 0.0, 0.004))
    assert live.held and live.edits == [pytest.approx(0.5, abs=0.02)]
    assert live.changed_at == pytest.approx(0.5 + PUSH_TIME, abs=0.02)
    run(live, 0.5)
    assert not live.held
    assert float(live.last()[MOMENTUM][2]) - Lz == pytest.approx(0.004 * PUSH_TIME, rel=1e-9)
    assert closes(live) < 1e-5


def test_a_push_across_a_steady_precession_sets_it_nodding():
    live = LiveTop(steady())
    run(live, 1.0)
    tilts = np.degrees(np.arccos(live.since_change()[1][:, 2]))
    assert np.ptp(tilts) < 0.05  # steady: the tilt holds
    e3 = live.last()[AXIS]
    live.push(0.1 * np.cross(e3, [0.0, 0.0, 1.0]))  # across the plane of the axis: it tips the axis
    run(live, 1.5)
    _, y = live.since_change()
    assert np.ptp(np.degrees(np.arccos(y[:, 2]))) > 0.5  # it nods
    assert closes(live) < 1e-5


def test_spinning_it_up_by_the_rim_raises_its_spin_and_books_the_work():
    live = LiveTop(steady())
    run(live, 0.3)
    live.spin(0.01)
    run(live, 1.0)
    live.spin(0.0)
    run(live, 0.3)
    row = live.last()
    spin = float(row[MOMENTUM] @ row[AXIS]) / TOP.polar / RPM
    assert spin > 1500 + 100 and len(live.edits) == 2  # the hand on, and off
    view = live.energy_view()
    assert view is not None and view.rows[1].value > 1.0  # the hand put in over a joule
    assert closes(live) < 1e-5


def test_a_heavier_top_keeps_l_and_precesses_faster_right_there():
    live = LiveTop(steady())
    run(live, 2.0)
    before = vm.measured_precession(*_stretch(live))
    L = live.last()[MOMENTUM].copy()
    assert live.set_top(dataclasses.replace(TOP, mass=2 * TOP.mass))
    assert np.allclose(live.last()[MOMENTUM], L)
    run(live, 2.0)
    after = vm.measured_precession(*_stretch(live))
    assert after > 1.5 * before  # mgl doubles; I₃ω₃ = L·e₃ held: about twice as fast (it nods too)
    assert closes(live) < 1e-5


def test_gravity_off_leaves_it_wobbling_freely_with_l_fixed():
    live = LiveTop(steady())
    run(live, 0.5)
    assert live.set_top(dataclasses.replace(TOP, gravity=0.0))
    L = live.last()[MOMENTUM].copy()
    run(live, 1.0)
    assert np.allclose(live.last()[MOMENTUM], L, atol=1e-12)
    assert closes(live) < 1e-6


def test_a_change_the_motion_cant_carry_asks_for_a_new_let_go():
    live = LiveTop(steady())
    assert not live.set_top(dataclasses.replace(TOP, shape=Shape.SQUARE))
    table = RoundTop.disc(TOP, 0.01, 0.3)
    assert not live.set_top(TOP, table)
    on = LiveTop(Motion(TOP, 1000 * RPM, math.radians(10)), table)
    assert not on.set_top(TOP, RoundTop.disc(TOP, 0.012, 0.3))  # the tip's radius
    assert not on.set_top(TOP)


def test_on_a_table_the_books_close_through_a_push_a_spin_and_a_change():
    table = RoundTop.disc(TOP, 0.01, 0.3)
    live = LiveTop(Motion(TOP, 1000 * RPM, math.radians(10)), table)
    run(live, 0.3)
    live.push((0.0, 0.002, 0.0))
    run(live, 0.3)
    live.spin(0.005)
    run(live, 0.3)
    live.spin(0.0)
    heavier = RoundTop.disc(dataclasses.replace(TOP, mass=1.0), 0.01, 0.2)
    assert live.set_top(dataclasses.replace(TOP, mass=1.0), heavier)
    run(live, 0.5)
    assert live.stopped == "" and closes(live) < 1e-5
    view = live.energy_view()
    assert view is not None and view.rows[3].value < 0  # friction took some out


def _stretch(live: LiveTop) -> tuple[np.ndarray, np.ndarray]:
    t, y = live.since_change()
    return t, y[:, AXIS]


def test_dwelling_lands_the_steady_rate_as_a_point():
    log = vm.PrecessionLog()
    live = LiveTop(steady())
    run(live, vm.DWELL - 0.5)
    assert log.offer(live, TOP.polar) is None  # not yet
    run(live, 1.0)
    point = log.offer(live, TOP.polar)
    slow, _ = steady_precession(TOP, 1500 * RPM, math.radians(30))
    assert point is not None and point.rate == pytest.approx(slow, rel=1e-3) and point.spin == pytest.approx(1500)
    run(live, 0.5)
    log.offer(live, TOP.polar)
    assert len(log.points) == 1  # the same stretch: its point moved
    live.set_top(dataclasses.replace(TOP, mass=0.6))
    run(live, vm.DWELL + 0.2)
    log.offer(live, TOP.polar)
    assert len(log.points) == 2
    view = vm.precession_view(TOP, 30.0, log.points, 3000.0)
    i = int(np.argmin(np.abs(view.spin - 1500)))
    assert view.slow[i] == pytest.approx(slow, rel=0.05)


def test_the_potential_has_the_momenta_it_has_now():
    rest = Motion(TOP, 1500 * RPM, math.radians(30))
    live = LiveTop(rest)
    row = live.last()
    view = vm.potential_view(TOP, row[MOMENTUM], row[AXIS], live.sim.energy())
    upper, lower = (math.degrees(a) for a in rest.turning())
    assert view.now == pytest.approx(30.0)
    assert sorted(view.turns) == [pytest.approx(upper, abs=1e-6), pytest.approx(lower, abs=1e-6)]
    held = LiveTop(steady())
    row = held.last()
    view = vm.potential_view(TOP, row[MOMENTUM], row[AXIS], held.sim.energy())
    assert view.U.min() == pytest.approx(view.level, abs=1e-6 * abs(view.level))  # steady: at the well's floor


def test_the_free_body_adds_up_to_m_a():
    live = LiveTop(steady())
    run(live, 0.4)
    fb = vm.free_body(live)
    (weight, pivot), net = fb.arrows, fb.net
    assert weight.value == pytest.approx(TOP.mass * TOP.gravity)
    # steady precession: G goes round a level circle, so the cup holds up the weight, and pushes it round
    R = vm.cup_reaction(TOP, live.last()[MOMENTUM], live.last()[AXIS], np.zeros(3))
    assert R[2] == pytest.approx(TOP.mass * TOP.gravity, rel=1e-4)
    h, _ = vm._plane(live.last()[AXIS])
    assert pivot.value == pytest.approx(math.hypot(float(R @ h), R[2]), rel=1e-9)
    assert net.value == pytest.approx(math.hypot(float(R @ h), R[2] - TOP.mass * TOP.gravity), rel=1e-9)
    assert [a.name for a in fb.aside] == ["gravity's moment", "pivot across", "hand"]
    table = RoundTop.disc(TOP, 0.01, 0.3)
    on = LiveTop(Motion(TOP, 1000 * RPM, math.radians(10)), table)
    run(on, 0.3)
    fb = vm.free_body(on)
    assert [a.name for a in fb.arrows] == ["weight", "normal", "friction"]
    assert fb.outline is not None and fb.outline.circles
