"""The double pendulum live (#478 Phase 4, Deriving the equations' second system): a pluck against
`double_pendulum.swing`, the ghost keeping with small swings, the twin parting in chaos, a live change keeping the
momenta, the joints' dampers, and the energy balance closing."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core.double_pendulum import Divergence, DoublePendulum, momenta, swing
from vib_tutorial.view_models.live_double_pendulum import COL, LiveDoublePendulum, energy_view

FRAME = 1 / 60


def run(live: LiveDoublePendulum, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def recorded(live: LiveDoublePendulum) -> tuple[np.ndarray, np.ndarray]:
    n = live.record.size
    return live.record.t[:n], live.record.y[:n]


def closes(live: LiveDoublePendulum) -> float:
    view = energy_view(*recorded(live))
    assert view is not None
    return abs(view.residual) / max(abs(r.value) for r in view.rows)


def test_a_pluck_is_the_whole_equations_swing():
    live = LiveDoublePendulum()
    live.hold(1.0, 1.5)
    assert live.advance(1.0) == 0 and live.t == 0
    live.let_go()
    run(live, 3.0)
    t, y = recorded(live)
    ref = swing(live.pendulum, (1.0, 1.5), duration=3.0, fs=1 / (t[1] - t[0]))
    i = np.searchsorted(ref.t, t[-1])
    assert np.max(np.abs(y[: i - 1, COL["th1"]] - ref.whole[1:i, 0])) < 1e-6
    assert closes(live) < 1e-8


def test_small_swings_keep_with_the_ghost_and_the_twin():
    live = LiveDoublePendulum()
    live.hold(0.02, 0.03)
    live.let_go()
    run(live, 5.0)
    _, y = recorded(live)
    assert np.max(np.abs(y[:, COL["th2"]] - y[:, COL["ghost2"]])) < 2e-3 * 0.03 * 10
    assert live.apart() < 1e-5


def test_in_chaos_the_twin_parts_exponentially():
    live = LiveDoublePendulum()
    live.hold(2.0, 2.5)
    live.let_go()
    run(live, 12.0)
    t, y = recorded(live)
    apart = np.abs(np.angle(np.exp(1j * (y[:, [COL["th1"], COL["th2"]]] - y[:, [COL["twin1"], COL["twin2"]]]))))
    doubling = Divergence(t, apart.sum(axis=1)).doubling_time()
    assert doubling < 1.0 and live.apart() > 0.1
    assert closes(live) < 1e-6  # RK4 at its steps: the energy holds this well through chaos


def test_a_live_change_keeps_the_angles_and_momenta():
    live = LiveDoublePendulum()
    live.hold(0.5, 0.2)
    live.let_go()
    run(live, 0.7)
    z = live.z.copy()
    before = momenta(live.pendulum, *z)
    live.set_pendulum(dataclasses.replace(live.pendulum, lower=2.0, upper_length=0.4))
    assert np.array_equal(live.z[:2], z[:2]) and momenta(live.pendulum, *live.z) == pytest.approx(before)
    assert live.changes != 0
    run(live, 1.0)
    assert closes(live) < 1e-8


def test_the_joints_dampers_take_it_out():
    p = DoublePendulum(pivot_damping=0.05, elbow_damping=0.02)
    live = LiveDoublePendulum(p)
    live.hold(0.6, 0.9)
    live.let_go()
    run(live, 6.0)
    _, y = recorded(live)
    assert y[-1, COL["dissipated"]] > 0.1 * live.released and closes(live) < 1e-8
    # the ghost decays alongside: its damping is the same C
    assert abs(y[-1, COL["ghost1"]]) < 0.6 and math.isfinite(y[-1, COL["ghost1"]])
