"""The disc on the block live (#478 Phase 4, Deriving the equations): a pluck, the live changes' rules, the floor
sticking and letting go, and the energy balance closing through all of them."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core.disc_block import DiscBlock, Shape
from vib_tutorial.view_models.live_disc_block import COL, LiveDiscBlock, energy_view

FRAME = 1 / 60


def run(live: LiveDiscBlock, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def closes(live: LiveDiscBlock) -> float:
    n = live.record.size
    view = energy_view(live.record.t[:n], live.record.y[:n])
    assert view is not None
    scale = max(abs(r.value) for r in view.rows)
    return abs(view.residual) / scale


def test_held_the_clock_stops_and_let_go_it_runs():
    live = LiveDiscBlock(DiscBlock(friction=0.0))
    live.hold(0.02, -0.01)
    assert live.advance(1.0) == 0 and live.t == 0 and live.books["released"] > 0
    live.let_go()
    run(live, 1.0)
    y = live.record.y[: live.record.size]
    assert y[0, COL["x"]] == pytest.approx(0.02, rel=3e-3) and closes(live) < 1e-9


def test_let_go_where_the_floor_can_hold_it_the_block_stays():
    live = LiveDiscBlock(DiscBlock(friction=0.3))
    live.hold(0.004, 0.0)  # the wall spring's 1.6 N against μN = 8.8 N
    live.let_go()
    run(live, 1.0)
    assert live.stuck and live.x == 0.004 and abs(live.floor_force) == pytest.approx(1.6)


def test_a_spring_change_keeps_the_motion_and_books_its_work():
    live = LiveDiscBlock(DiscBlock(friction=0.0))
    live.hold(0.02, 0.01)
    live.let_go()
    run(live, 0.3)
    z = live.z.copy()
    live.set_system(dataclasses.replace(live.system, k1=600.0, k2=300.0))
    assert np.array_equal(live.z, z)
    assert live.books["spring_work"] == pytest.approx(0.5 * 200 * z[0] ** 2 + 0.5 * 100 * z[1] ** 2)
    run(live, 0.5)
    assert closes(live) < 1e-9 and live.edits == [pytest.approx(0.3, abs=FRAME)]


def test_a_heavier_piece_captures_at_rest_keeping_the_momenta():
    live = LiveDiscBlock(DiscBlock(friction=0.0))
    live.hold(0.02, -0.02)
    live.let_go()
    run(live, 0.4)
    old = live.system
    M_old = old.matrices()[0]
    p_before = M_old @ live.z[2:]
    live.set_system(dataclasses.replace(old, shape=Shape.RING))  # more spin: it catches up at rest
    assert live.system.matrices()[0] @ live.z[2:] == pytest.approx(p_before)
    assert live.books["capture_loss"] > 0 and live.books["carried_off"] == 0
    live.set_system(dataclasses.replace(live.system, block=1.0))  # lighter: a piece leaves at the block's speed
    assert live.books["carried_off"] > 0
    run(live, 0.5)
    assert closes(live) < 1e-9


def test_the_radius_changes_nothing_but_the_turn():
    live = LiveDiscBlock(DiscBlock(friction=0.0))
    live.hold(0.0, 0.02)
    live.let_go()
    run(live, 0.25)
    z, turn = live.z.copy(), live.angle
    live.set_system(dataclasses.replace(live.system, radius=0.2))
    assert np.array_equal(live.z, z) and live.angle == pytest.approx(turn / 2)
    assert all(v == 0 for v in live.books.values() if v != live.books["released"])


def test_friction_sticks_and_slips_and_the_books_close():
    live = LiveDiscBlock(DiscBlock(friction=0.03))
    live.hold(0.03, -0.02)
    live.let_go()
    run(live, 4.0)
    y = live.record.y[: live.record.size]
    assert y[:, COL["stuck"]].any() and not y[:, COL["stuck"]].all()
    assert y[-1, COL["heat"]] > 0 and closes(live) < 1e-9
    live.set_system(dataclasses.replace(live.system, friction=0.0))  # the floor oiled as it runs: it slides on
    run(live, 1.0)
    assert not live.stuck and closes(live) < 1e-9


def test_the_contact_force_is_what_the_spin_takes():
    live = LiveDiscBlock(DiscBlock(friction=0.0))
    live.hold(0.0, 0.02)
    live.let_go()
    run(live, 0.1)
    _, s_ddot = live.accelerations()
    assert live.contact() == pytest.approx(-live.system.spin * s_ddot)
    live.set_system(dataclasses.replace(live.system, shape=Shape.SLIDER))
    assert live.contact() == 0.0


def test_reset_clears_the_run_and_keeps_the_system():
    p = DiscBlock(k1=500.0)
    live = LiveDiscBlock(p)
    live.hold(0.01, 0.0)
    live.let_go()
    run(live, 0.5)
    live.reset()
    assert live.t == 0 and live.record.size == 0 and live.system == p and not any(live.books.values())
    assert np.array_equal(live.z, np.zeros(4))
