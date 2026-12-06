"""The rigid body live (#478 Phase 4, 3D rigid body): a start, a change keeping L (a skater pulling her arms in),
a kick's impulse and work, and the energy balance closing through all of them."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core.rigid_body import Body, Torque
from vib_tutorial.view_models.live_rigid_body import COL, KICK_TIME, MOMENTUM, LiveRigidBody, energy_view, start_rate

FRAME = 1 / 60


def run(live: LiveRigidBody, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def closes(live: LiveRigidBody) -> float:
    n = live.record.size
    view = energy_view(live.record.t[:n], live.record.y[:n])
    assert view is not None
    return abs(view.residual) / max(abs(r.value) for r in view.rows)


def test_a_start_spins_it_as_asked():
    live = LiveRigidBody()
    live.start(2, 6.0, 0.0, (10.0, 20.0, 30.0))
    B = live.B
    _, P = live.body.principal()
    assert np.allclose(live.omega(), 6.0 * B @ P[:, 2]) and live.record.size == 1
    run(live, 1.0)
    assert live.t == pytest.approx(1.0, abs=0.01) and closes(live) < 1e-9


def test_pulling_the_point_mass_in_keeps_l_and_spins_it_faster():
    out = Body(point=0.5, offset=(0.15, 0.0, 0.0))
    live = LiveRigidBody(out)
    live.start(2, 4.0, 0.0)  # about principal axis 3, z, with the point mass out along x
    run(live, 0.5)
    L, rate = live.L.copy(), float(np.linalg.norm(live.omega()))
    live.set_body(dataclasses.replace(out, offset=(0.02, 0.0, 0.0)))  # pulled in toward the center
    assert np.array_equal(live.L, L)
    assert float(np.linalg.norm(live.omega())) > 1.2 * rate  # the skater's arms in
    assert live.changes > 0 and live.edits == [pytest.approx(0.5, abs=FRAME)]
    run(live, 1.0)
    assert np.allclose(live.L, L, atol=1e-12) and closes(live) < 1e-9


@pytest.mark.parametrize("held", [Torque.SPACE, Torque.BODY])
def test_a_kick_changes_l_by_its_impulse_and_books_its_work(held):
    live = LiveRigidBody()
    live.start(2, 3.0, 0.0)
    run(live, 0.3)
    L = live.L.copy()
    J = np.array([0.0, 0.002, 0.0])
    B = live.B
    live.kick(J, held)
    run(live, 2 * KICK_TIME + 0.2)
    dL = live.L - L
    if held is Torque.SPACE:
        assert dL == pytest.approx(J, abs=1e-12)  # held in space: exactly its impulse
    else:  # held in the body, it turns a little with it over the kick: nearly B J
        assert np.linalg.norm(dL - B @ J) < 0.1 * np.linalg.norm(J)
    n = live.record.size
    y = live.record.y[:n]
    assert y[-1, COL["work"]] != 0 and closes(live) < 1e-8


def test_from_rest_a_kick_spins_it_up():
    live = LiveRigidBody()
    live.start(0, 0.0, 0.0)
    live.kick((0.0, 0.0, 0.01))
    run(live, 0.5)
    y = live.record.y[: live.record.size]
    assert np.allclose(y[-1, MOMENTUM], (0.0, 0.0, 0.01), atol=1e-12)
    assert y[-1, COL["kinetic"]] == pytest.approx(y[-1, COL["work"]], rel=1e-9)  # all of it the kick's


def test_start_rate_tips_toward_the_next_axis():
    body = Body()
    _, P = body.principal()
    w = start_rate(body, 1, 5.0, 90.0)
    assert np.allclose(w, 5.0 * P[:, 2])


def test_the_spin_and_components_from_the_record_are_omega_from_L():
    # ω = B I⁻¹ Bᵀ L in space, I⁻¹ Bᵀ L in the body, the Components tab's ω in the body's axes the latter.
    from vib_tutorial.core import rotation
    from vib_tutorial.view_models import rigid_body as view
    from vib_tutorial.view_models.components import SHOW_W
    from vib_tutorial.view_models.rigid_body import Axes

    live = LiveRigidBody()
    live.start(0, 2.0, 5.0)
    live.advance(0.5)
    y = live.record.y[: live.record.size]
    q, L = y[:, 0:4], y[:, MOMENTUM]
    B = rotation.matrix(q)
    I_inv = np.linalg.inv(live.body.inertia())
    in_body = np.einsum("ij,nkj,nk->ni", I_inv, B, L)
    np.testing.assert_allclose(view.spin_in_body(live.body, q, L), in_body, atol=1e-12)
    np.testing.assert_allclose(view.spin_in_space(live.body, q, L), np.einsum("nij,nj->ni", B, in_body), atol=1e-12)
    w = view.components(live.body, SHOW_W, Axes.BODY, view.body_rows(q), L, 0 * L)
    np.testing.assert_allclose(w, in_body, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(view.directions(in_body), axis=1), 1.0)
