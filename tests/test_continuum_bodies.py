"""The Continuous systems page's live bodies (`core/continuum_bodies.py`): each against an independent solution."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.integrate

from vib_tutorial.core import continuum_bodies as cb
from vib_tutorial.core.beams_plates import Plate
from vib_tutorial.core.continuum import (
    ENDS,
    PRESETS,
    SCHEMES,
    Continuum,
    End,
    FEModel,
    Kind,
    Scheme,
    dispersion,
    string_dispersion,
)
from vib_tutorial.core.continuum_waves import WAVE_PRESETS, WaveRun, pulse, pulse_slope

STRING = Continuum(Kind.STRING, 1.0, End.FIXED, End.FIXED, tension=100.0, line_density=0.01)
BEAM = PRESETS[4].continuum  # pinned–pinned, 1 m


def amplitudes(body, f: float, periods: int = 3, after: float = 400.0) -> np.ndarray:
    """The outputs' complex amplitude at f over a few periods, long after the start (the free motion gone)."""
    t = (after + np.linspace(0.0, periods, 32 * periods + 1)) / f
    out = body.outputs_many(t)
    return np.trapezoid(out * np.exp(-2j * math.pi * f * t)[:, None], t, axis=0)


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.name)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_meshs_modes_are_the_continuum_modules(preset, scheme):
    mesh = cb.Mesh(preset.continuum, cb.MeshSpec(preset.elements, scheme))
    body = cb.mesh_body(mesh, 0.0)
    assert isinstance(body, cb.ModalBody)
    expected = FEModel(preset.continuum, preset.elements, scheme).modes()[0]
    np.testing.assert_allclose(np.sort(body.omega) / cb.TWO_PI, np.sort(expected), rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize(
    ("kind", "left", "right"),
    [(k, a, b) for k in Kind for a in ENDS[k] for b in ENDS[k]],
)
def test_the_continuums_shapes_are_orthonormal_and_its_frequencies_exact(kind, left, right):
    c = Continuum(kind, 0.8, left, right)
    _, shapes, rigid = cb.unit_shapes(kind, left, right)
    w = cb.trapezoid_weights(shapes.shape[1])
    gram = (shapes[:40] * w) @ shapes[:40].T
    np.testing.assert_allclose(gram, np.eye(40), atol=2e-3)
    omega = cb.continuum_omega(c)
    assert np.all(omega[:rigid] == 0) and rigid == c.rigid_modes
    np.testing.assert_allclose(omega[rigid : rigid + 10] / cb.TWO_PI, c.exact_hz(10), rtol=1e-12)


def test_a_plucked_string_comes_back_after_a_period_mirrored_after_half():
    body = cb.continuum_body(STRING, 0.0)
    u0 = 0.005 * cb.static_shape(STRING, 0.3)
    body.start(0.0, *cb.continuum_coords(body, STRING, u0, 0 * u0, 0.0))
    period = 2 * STRING.length / STRING.speed
    assert np.max(np.abs(body.outputs(period)[0] - u0)) < 0.005 * 0.005  # the kink's truncation
    assert np.max(np.abs(body.outputs(period / 2)[0] + u0[::-1])) < 0.005 * 0.005


def test_a_mode_with_a_drive_is_the_ode_solved():
    """One damped mode under Im(p Y e^{iθ}), from a start, against an ODE solver."""
    w, z, big, p, y = 30.0, 0.05, 41.0, 2.0 + 0.5j, 0.3
    body = cb.ModalBody(np.array([w]), np.array([z]), np.eye(1))
    body.start(0.0, np.array([0.1]), np.array([-0.4]))
    body.set_drive(0.0, cb.Forcing(y, big, np.array([p])), 0.7)

    def rhs(t, s):
        force = (p * y * np.exp(1j * (0.7 + big * t))).imag
        return [s[1], force - 2 * z * w * s[1] - w * w * s[0]]

    ts = np.linspace(0, 2.0, 41)
    ref = scipy.integrate.solve_ivp(rhs, (0, 2.0), [0.1, -0.4], t_eval=ts, rtol=1e-11, atol=1e-13).y
    q, v = body.coords_many(ts)
    np.testing.assert_allclose(q[:, 0], ref[0], atol=1e-8)
    np.testing.assert_allclose(v[:, 0], ref[1], atol=1e-7)


def test_a_rigid_mode_drifts_and_a_resonance_stays_finite():
    body = cb.ModalBody(np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.eye(2))
    body.start(0.0, np.array([1.0, 0.0]), np.array([0.5, 0.0]))
    q, _ = body.coords(2.0)
    assert q[0] == pytest.approx(2.0)
    body.set_drive(2.0, cb.Forcing(1.0, 10.0, np.array([0.0, 1.0 + 0j])), 0.0)
    assert np.all(np.isfinite(body.coords(3.0)[0]))


def test_the_complex_body_is_the_modal_one_where_the_damping_is_modal():
    mesh = cb.Mesh(STRING, cb.MeshSpec(8))
    modal = cb.mesh_body(mesh, 0.02)
    assert isinstance(modal, cb.ModalBody)
    vecs = modal.phi[:, mesh.a].T
    m = mesh.m
    c = m @ vecs @ np.diag(2 * modal.zeta * modal.omega) @ vecs.T @ m
    complex_ = cb.ComplexBody(mesh.k, m, c, mesh.ta.T, mesh.ty)
    x0 = np.sin(np.linspace(0, 3, mesh.a.size))
    modal.start(0.0, vecs.T @ m @ x0, 0 * x0)
    complex_.start(0.0, x0, 0 * x0)
    for body, forcing in ((modal, cb.mesh_forcing(modal, mesh, 1e-3, 900.0)), (complex_, None)):
        if forcing is None:
            forcing = cb.Forcing(1e-3, 900.0, mesh.support_force(900.0).astype(complex), True)
        body.set_drive(0.01, forcing, 0.2)
    for t in (0.005, 0.02, 0.05):
        np.testing.assert_allclose(modal.outputs(t)[0], complex_.outputs(t)[0], atol=1e-12)


@pytest.mark.parametrize("index", [1, 2])  # a matched end, a joint
def test_the_waveguide_and_the_mesh_are_the_waves_tabs(index, monkeypatch):
    """Against `continuum_waves.WaveRun` (the Waves tab's run, which steps the mesh by expm), at whole steps."""
    wp = WAVE_PRESETS[index]
    run = WaveRun(wp.continuum, wp.elements, wp.waves)
    monkeypatch.setattr(cb, "CELLS", 1920)  # WaveRun's cells a crossing, so the steps line up
    w = wp.waves
    spec = cb.MeshSpec(wp.elements, w.scheme, joint_at=w.step_at, joint_ratio=w.step_ratio, matched=bool(w.dashpot))
    guide = cb.Waveguide(wp.continuum, spec)
    length = wp.continuum.length
    u0 = pulse(guide.x, w.at * length, w.width * length)
    v0 = -guide.speed * pulse_slope(guide.x, w.at * length, w.width * length)
    guide.start(0.0, u0, v0)
    run.advance(300)
    guide.steps(run.t)
    xr, ur = run.exact()
    np.testing.assert_allclose(np.interp(xr, guide.x, guide.displacement()), ur, atol=1e-3)
    mesh = cb.Mesh(wp.continuum, spec)
    body = cb.mesh_body(mesh, 0.0)
    nodes = mesh.nodes  # the pulse at the nodes, as WaveRun starts its mesh (it's all on the near side)
    x = pulse(nodes, w.at * length, w.width * length)
    v = -wp.continuum.speed * pulse_slope(nodes, w.at * length, w.width * length)
    body.start(0.0, *cb.mesh_coords(body, mesh, x, v))
    np.testing.assert_allclose(body.outputs(run.t)[0], run.mesh()[1], atol=1e-6)


def test_a_shaken_waveguide_end_moves_with_the_shaker():
    guide = cb.Waveguide(STRING, cb.MeshSpec(20, matched=True))
    guide.set_drive(0.0, cb.Forcing(1e-3, 600.0, np.zeros(1, dtype=complex), True), 0.0)
    guide.steps(0.0123)
    assert guide.displacement()[0] == pytest.approx(1e-3 * math.sin(600.0 * guide.t), abs=1e-9)


def test_a_wavenumber_is_read_off_any_mix_of_waves():
    x = np.linspace(0, 1, 41)
    kappa = 7.3
    a = (0.3 + 0.2j) * np.exp(1j * kappa * x) + (1.1 - 0.4j) * np.exp(-1j * kappa * x)
    assert cb.wavenumber(a, x[1], 3).kappa == pytest.approx(kappa, rel=1e-10)
    assert cb.wavenumber(a, x[1], 3, stride=3).kappa == pytest.approx(kappa, rel=1e-10)
    near = a + (0.5 - 0.1j) * np.exp(-kappa * x) + 0.2 * np.exp(kappa * (x - 1))  # a beam's near fields
    found = cb.wavenumber(near, x[1], 5)
    assert found.travels and found.kappa == pytest.approx(kappa, rel=1e-8)
    dying = (-1.0) ** np.arange(x.size) * np.exp(-0.4 * np.arange(x.size))  # past a cut-off
    found = cb.wavenumber(dying.astype(complex), x[1], 3)
    assert not found.travels and found.kappa == pytest.approx(math.pi / x[1])
    assert cb.wavenumber(np.zeros(9), 0.1) is None and cb.wavenumber(a[:3], x[1]) is None


@pytest.mark.parametrize("scheme", [Scheme.LUMPED, Scheme.CONSISTENT])
@pytest.mark.parametrize("f", [60.0, 330.0, 560.0, 700.0])
def test_a_driven_strings_wavenumbers_are_the_dispersion_curves(scheme, f):
    """Shaken at f, each body's steady pattern is a wave of its own dispersion's κ: the continuum's ω/c, the
    mesh's from its curve, and none past the mesh's cut-off."""
    mesh = cb.Mesh(STRING, cb.MeshSpec(20, scheme))
    omega = cb.TWO_PI * f
    cont = cb.continuum_body(STRING, 0.02)
    cont.set_drive(0.0, cb.continuum_forcing(cont, STRING, 1e-3, omega), 0.0)
    body = cb.mesh_body(mesh, 0.02)
    body.set_drive(0.0, cb.mesh_forcing(body, mesh, 1e-3, omega), 0.0)
    found = cb.wavenumber(amplitudes(cont, f), 1 / (cb.S_POINTS - 1), 3, stride=8)
    assert found.travels and found.kappa == pytest.approx(omega / STRING.speed, rel=2e-3)
    found = cb.wavenumber(amplitudes(body, f), mesh.h, 3)
    top = float(string_dispersion(STRING, mesh.h, scheme, math.pi / mesh.h))
    if omega > top:
        assert not found.travels
    else:
        kappa = np.linspace(1e-6, math.pi / mesh.h, 200001)
        expected = kappa[np.argmin(np.abs(string_dispersion(STRING, mesh.h, scheme, kappa) - omega))]
        assert found.travels and found.kappa == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("scheme", [Scheme.LUMPED, Scheme.CONSISTENT])
@pytest.mark.parametrize("f", [300.0, 2000.0])
def test_a_driven_beams_wavenumbers_are_its_dispersion_curves(scheme, f):
    mesh = cb.Mesh(BEAM, cb.MeshSpec(12, scheme))
    omega = cb.TWO_PI * f
    cont = cb.continuum_body(BEAM, 0.02)
    cont.set_drive(0.0, cb.continuum_forcing(cont, BEAM, 1e-3, omega), 0.0)
    kappa = math.sqrt(omega / BEAM.speed)
    stride = max(1, round(0.6 / kappa * (cb.S_POINTS - 1)))
    found = cb.wavenumber(amplitudes(cont, f), 1 / (cb.S_POINTS - 1), 5, stride)
    assert found.travels and found.kappa == pytest.approx(kappa, rel=2e-3)
    body = cb.mesh_body(mesh, 0.02)
    body.set_drive(0.0, cb.mesh_forcing(body, mesh, 1e-3, omega), 0.0)
    found = cb.wavenumber(amplitudes(body, f)[::2], mesh.h, 5)
    grid = np.linspace(1e-4, math.pi / mesh.h, 20001)
    expected = grid[np.argmin(np.abs(dispersion(BEAM, mesh.h, scheme, grid)[:, 0] - omega))]
    assert found.travels and found.kappa == pytest.approx(expected, rel=2e-3)


def test_two_masses_a_cell_have_a_gap_where_no_wave_travels():
    spec = cb.MeshSpec(40, cell_ratio=3.0)
    mesh = cb.Mesh(STRING, spec)
    q = np.array([math.pi / (2 * mesh.h)])
    acoustic_top, optical_bottom = cb.diatomic_dispersion(STRING, mesh.h, 3.0, q)[0] / cb.TWO_PI
    assert acoustic_top < optical_bottom
    for f, travels in ((0.6 * acoustic_top, True), (0.5 * (acoustic_top + optical_bottom), False)):
        body = cb.mesh_body(mesh, 0.02)
        body.set_drive(0.0, cb.mesh_forcing(body, mesh, 1e-3, cb.TWO_PI * f), 0.0)
        found = cb.wavenumber(amplitudes(body, f)[::2], 2 * mesh.h, 3)
        assert found.travels is travels
        if travels:
            grid = np.linspace(1e-6, math.pi / (2 * mesh.h), 20001)
            lower = cb.diatomic_dispersion(STRING, mesh.h, 3.0, grid)[:, 0]
            assert found.kappa == pytest.approx(grid[np.argmin(np.abs(lower - cb.TWO_PI * f))], rel=1e-3)


@pytest.mark.parametrize(("left", "right"), [(a, b) for a in (End.FIXED, End.FREE) for b in (End.FIXED, End.FREE)])
def test_a_strings_held_shape_is_its_static_deflection(left, right):
    s = cb.s_grid()
    u = cb.string_static(s, 0.3, left, right, np.ones_like(s), np.ones_like(s))
    assert np.interp(0.3, s, u) == pytest.approx(1.0)
    if left is End.FIXED:
        assert u[0] == pytest.approx(0.0, abs=1e-12)
    if right is End.FIXED:
        assert u[-1] == pytest.approx(0.0, abs=1e-12)
    slope = np.gradient(u, s)
    if left is End.FREE and right is End.FIXED:
        assert np.all(np.abs(slope[s < 0.29]) < 1e-9)  # nothing to the left of the hand pulls
    if left is End.FREE and right is End.FREE:
        assert u @ cb.trapezoid_weights(s.size) == pytest.approx(0.0, abs=1e-12)  # balanced: no net push
    if left is End.FIXED and right is End.FIXED:
        np.testing.assert_allclose(u, np.where(s < 0.3, s / 0.3, (1 - s) / 0.7), atol=1e-12)


@pytest.mark.parametrize("left", [End.CLAMPED, End.PINNED])
@pytest.mark.parametrize("right", [End.CLAMPED, End.PINNED, End.FREE])
def test_a_shaken_beams_support_shape_meets_its_ends(left, right):
    c = Continuum(Kind.BEAM, 1.0, left, right)
    s = cb.support_shape(c)
    sg = cb.s_grid()
    d1 = np.gradient(s, sg)
    assert s[0] == pytest.approx(1.0)
    if left is End.CLAMPED:
        assert d1[0] == pytest.approx(0.0, abs=1e-2)
    if right is not End.FREE:
        assert s[-1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("circular", [False, True])
def test_a_plates_modes_are_orthonormal_and_a_held_point_is_where_the_hand_is(circular):
    plate = Plate(0.5, 0.3, 0.003, circular=circular)
    body = cb.plate_body(plate, 0.02)
    grid = cb.plate_grid(plate)
    w = np.where(grid.inside.ravel(), plate.surface_mass * cb.plate_cell(plate, grid), 0.0)
    gram = (body.phi[:12] * w) @ body.phi[:12].T
    np.testing.assert_allclose(gram, np.eye(12), atol=0.08 if circular else 1e-9)  # a circle on a square grid
    at = (0.1, 0.05) if circular else (0.2, 0.1)
    shape = cb.plate_static(body, grid, *at)
    i, j = int(np.argmin(np.abs(grid.y - at[1]))), int(np.argmin(np.abs(grid.x - at[0])))
    assert shape.reshape(grid.shape)[i, j] == pytest.approx(1.0)
    if not circular:
        assert np.all(shape.reshape(grid.shape)[:, 0] == pytest.approx(0.0, abs=1e-12))
