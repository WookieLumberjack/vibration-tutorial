"""Fluid–structure's live model (`view_models/live_fluid.py`): each point a run lands against the closed forms, the
live changes' rules, the surface, the free body and the books closing."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from vib_tutorial.core.added_mass import AIR, WATER
from vib_tutorial.core.sloshing import damper_response
from vib_tutorial.view_models import live_fluid as lf


def plucked(p: lf.Params, what: str = "body", value: float = 0.01, seconds: float = 4.0) -> lf.LiveFluid:
    live = lf.LiveFluid(p)
    live.hold(what, value)
    live.let_go()
    live.advance(seconds)
    return live


def closes(live: lf.LiveFluid, share: float = 1e-3) -> None:
    view = lf.energy_view(*live.record.window(1e9))
    assert view is not None
    assert abs(view.residual) < share * max(abs(r.value) for r in view.rows)


@pytest.mark.parametrize(("ratio", "fluid"), [(math.inf, WATER), (2.0, WATER), (1.2, WATER), (math.inf, AIR)])
def test_a_plucked_cylinder_rings_at_its_wet_frequency_and_lands_its_added_mass(ratio, fluid):
    p = lf.Params(gap_ratio=ratio, fluid=fluid)
    live = plucked(p)
    point = lf.added_point(live)
    assert point is not None
    assert point.natural_hz == pytest.approx(p.wet_hz, rel=1e-6)
    assert point.coefficient == pytest.approx(p.coefficient, rel=1e-4)  # Fritz's (R_o² + R²)/(R_o² − R²); 1 open
    assert point.added == pytest.approx(p.added, rel=1e-4)  # air's 10 g a meter too
    assert (point.gap_ratio, point.fluid) == (ratio, fluid)
    closes(live)


def test_the_cylinder_runs_as_its_equation_says():
    """The FOH steps against an ODE solver: m + m_a on the spring, driven, from a moving start."""
    p = lf.Params()
    M, w = p.mass + p.added, lf.TWO_PI * 1.8
    sol = solve_ivp(
        lambda t, y: [y[1], (np.cos(w * t) - p.stiffness * y[0] - p.damping * y[1]) / M],
        (0.0, 1.0),
        [0.0, 0.05],
        rtol=1e-12,
        atol=1e-14,
    )
    live = lf.LiveFluid(p, lf.Excitation(lf.DRIVE, 1.0, 1.8))
    live.z = np.array([0.0, 0.05])
    live.advance(1.0)
    assert live.t == pytest.approx(1.0)
    assert live.z == pytest.approx(sol.y[:, -1], abs=1e-6)


def test_the_fluids_force_on_the_cylinder_is_its_added_mass_times_its_acceleration():
    p = lf.Params(gap_ratio=1.5)
    live = lf.LiveFluid(p, lf.Excitation(lf.DRIVE, 1.0, 1.7))
    live.advance(2.0)
    t, y = live.record.window(1e9)
    accel = np.gradient(y[:, lf.COL["v"]], t)
    inner = slice(5, -5)
    fluid = y[inner, lf.COL["fluid"]]
    assert fluid == pytest.approx(-p.added * accel[inner], abs=2e-3 * np.abs(fluid).max())  # differenced: to 0.2 %
    body = lf.free_body(live)
    names = [a.name for a in body.arrows]
    assert names == ["spring", "damper", "fluid", "drive"]
    assert body.net.value == pytest.approx(math.fsum(a.value for a in body.arrows))
    accel_now = body.net.value / p.mass  # the cylinder's own mass, the fluid's push among its forces
    fluid = next(a for a in body.arrows if a.name == "fluid")
    assert fluid.value == pytest.approx(-p.added * accel_now, rel=1e-9)


@pytest.mark.parametrize("depth", [0.1, 0.4, 1.5])
def test_a_held_tanks_surface_pulled_and_let_go_sloshes_at_its_first_mode(depth):
    p = lf.Params(body=lf.TANK_HELD, depth=depth)
    live = plucked(p, "surface", 0.02, 25.0)
    point = lf.slosh_point(live)
    assert point is not None and point.natural_hz == pytest.approx(p.slosh_hz(), rel=1e-6)
    assert point.ratio == pytest.approx(depth / p.length)
    closes(live)


def test_the_surface_is_the_modes_heights_and_a_pull_sets_the_first():
    p = lf.Params(body=lf.TANK_HELD)
    live = lf.LiveFluid(p)
    live.hold("surface", 0.03)
    assert live.wall == pytest.approx(0.03) and live.heights == pytest.approx([0.03, 0.0, 0.0])
    x, eta = lf.surface(p, live.heights)
    assert (x[0], x[-1]) == (0.0, p.length)
    assert eta[-1] == pytest.approx(0.03) and eta[0] == pytest.approx(-0.03) and eta[len(eta) // 2] == pytest.approx(0)
    assert live.books["released"] > 0  # the hand's work, the water's potential energy


def test_a_shallow_tanks_first_mode_tilts_the_surface_as_its_mass_moves():
    """Shallow water: nearly all of it sloshes, m₁ ≈ 8/π² of it, and the wall rises 4h/L for each meter it moves."""
    p = lf.Params(body=lf.TANK_HELD, depth=0.02)
    s = lf.system(p)
    q = np.zeros(s.n)
    q[0] = 0.01
    assert lf.wave_heights(p, s, q)[0] == pytest.approx(4 * p.depth / p.length * 0.01, rel=0.01)


@pytest.mark.parametrize("freq", [0.40, 0.46, 0.52])
def test_the_structure_driven_with_its_tank_dwells_onto_the_damped_response(freq):
    p = lf.Params(body=lf.TANK_ON)
    live = lf.LiveFluid(p, lf.Excitation(lf.DRIVE, 500.0, freq))
    point = None
    while point is None and live.t < 300:
        live.advance(1.0)
        point = lf.dwell(live)
    assert point is not None and point.freq_hz == freq
    assert point.ratio == pytest.approx(abs(damper_response(p.structure(), p.damper(), np.array([freq]))[0]), rel=2e-3)
    closes(live)


def test_an_empty_tank_leaves_the_bare_structure():
    p = lf.Params(body=lf.TANK_ON, depth=0.0)
    assert lf.system(p).n == 1
    live = plucked(p, "body", 0.01, 12.0)
    r = lf.ring(live)
    assert r is not None and r.natural_hz == pytest.approx(p.structure_hz, rel=1e-6)
    assert r.zeta == pytest.approx(p.structure_zeta, rel=1e-4)


def test_a_change_of_added_mass_mid_swing_keeps_its_momentum_growing_and_its_speed_shrinking():
    live = lf.LiveFluid(lf.Params(), lf.Excitation(lf.DRIVE, 1.0, 1.8))
    live.advance(3.0)
    x, v = live.x, live.v
    M0 = live.params.mass + live.params.added
    live.set_params(replace(live.params, gap_ratio=1.5))  # the pipe closes round it: more fluid to push
    M1 = live.params.mass + live.params.added
    assert live.x == x and live.v == pytest.approx(v * M0 / M1) and live.books["capture_loss"] > 0
    assert live.edits[-1] == live.t
    live.advance(2.0)
    v = live.v
    live.set_params(replace(live.params, gap_ratio=math.inf, stiffness=2e4))  # open again, and a stiffer spring
    assert live.v == v and live.books["carried_off"] > 0 and live.books["spring_work"] != 0
    live.advance(2.0)
    closes(live)


def test_refilling_the_tank_mid_run_keeps_its_surface_and_the_structures_motion():
    live = lf.LiveFluid(lf.Params(body=lf.TANK_ON), lf.Excitation(lf.DRIVE, 500.0, 0.46))
    live.advance(20.0)
    x, v, heights, M0 = live.x, live.v, live.heights.copy(), float(live.system.M[0, 0])
    live.set_params(replace(live.params, depth=0.6))  # more water that doesn't slosh rides on the structure
    M1 = float(live.system.M[0, 0])
    assert M1 > M0 and live.x == x and live.v == pytest.approx(v * M0 / M1) and live.heights == pytest.approx(heights)
    assert live.books["refill"] != 0
    live.advance(10.0)
    live.set_params(replace(live.params, structure_mass=12000.0))
    live.advance(10.0)
    closes(live)


def test_a_new_body_starts_again_at_rest():
    live = plucked(lf.Params(), "body", 0.01, 1.0)
    live.set_params(replace(live.params, body=lf.TANK_HELD))
    assert live.t == 0 and live.record.size == 0 and not np.any(live.z)


def test_held_the_clock_stops_and_driven_rings_dont_land():
    live = lf.LiveFluid(lf.Params(), lf.Excitation(lf.DRIVE, 1.0, 1.8))
    live.advance(5.0)
    assert lf.ring(live) is None and lf.added_point(live) is None
    live.hold("body", 0.01)
    assert live.advance(1.0) == 0 and lf.ring(live) is None
    body = lf.free_body(live)
    assert body.arrows[-1].name == "hand" and body.net.value == pytest.approx(0.0, abs=1e-12)
