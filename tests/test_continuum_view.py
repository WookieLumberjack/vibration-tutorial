"""Continuous systems' view model (#478 Phase 4): the state made one the run can take, its texts and each panel
against the core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.beams_plates import Plate
from vib_tutorial.core.continuum import Continuum, End, FEModel, Kind, Scheme, errors
from vib_tutorial.view_models import continuum as view
from vib_tutorial.view_models.continuum import ContinuumState, Masses, Medium, Start


def test_the_state_is_made_one_the_run_can_take():
    s = view.coerced(ContinuumState("", "", medium=Medium.BEAM, matched=True, joint=True, masses=Masses.TWO))
    assert (s.left, s.right, s.matched, s.joint, s.masses) == (End.CLAMPED, End.CLAMPED, False, False, Masses.LUMPED)
    s = view.coerced(ContinuumState("", "", matched=True))
    assert s.right is End.FREE and view.setup(s).mesh.matched
    s = view.coerced(ContinuumState("", "", masses=Masses.TWO, joint=True, matched=True, thick=True))
    assert not (s.joint or s.matched or s.thick) and view.setup(s).mesh.cell_ratio == 3.0
    s = view.coerced(ContinuumState("", "", medium=Medium.STRING, left=End.CLAMPED, right=End.PINNED))
    assert (s.left, s.right) == (End.FIXED, End.FIXED)
    assert isinstance(view.medium(ContinuumState("", "", medium=Medium.CIRCLE)), Plate)


def test_the_texts_quote_the_medium_and_its_mesh():
    s = ContinuumState("", "")
    assert view.info(s) == "c = 106.8 m/s, Z = 0.684 N·s/m; the first mode at 82.41 Hz."
    assert "629.5 Hz on the mesh" in view.mesh_text(s)
    lo, hi = view.gap_hz(view.medium(s), 0.648 / 12, 3.0)
    assert "a gap from 363.5 Hz to 629.5 Hz" in view.mesh_text(s.with_(masses=Masses.TWO))
    h = 0.648 / 12
    k, light, heavy = 73 / h, 6.4e-3 * h / 2, 1.5 * 6.4e-3 * h  # the cells keep the string's mass, 3 to 1
    assert lo == pytest.approx(math.sqrt(2 * k / heavy) / (2 * math.pi), rel=1e-9)  # the light beads still
    assert hi == pytest.approx(math.sqrt(2 * k / light) / (2 * math.pi), rel=1e-9)  # the heavy ones still
    assert "no modes" in view.info(s.with_(matched=True))
    assert "√(D/ρh) = 4.696" in view.info(ContinuumState("", "", medium=Medium.RECT, length=0.6))


def test_a_setup_sets_off_at_rest_plucked_or_tapped():
    s = ContinuumState("", "")
    assert not np.any(view.live(s).continuum_fields()[0])
    plucked = view.live(s.with_(start=Start.PLUCK, start_at=0.25))
    u = plucked.continuum_fields()[0]
    assert np.max(u) == pytest.approx(view.start_size(s), rel=3e-3) and plucked.edits == [0.0]  # its modes
    tapped = view.live(s.with_(start=Start.TAP))
    u, v = tapped.continuum_fields()
    assert not np.any(u) and np.max(v) == pytest.approx(view.tap_speed(s), rel=1e-3)
    plate = view.live(ContinuumState("", "", medium=Medium.RECT, length=0.6, start=Start.PLUCK))
    plate_state = s.with_(medium=Medium.RECT, length=0.6)
    px, py = plate.drive_point()
    assert plate.grid is not None
    held = plate.plate_shape()[np.argmin(abs(plate.grid.y - py)), np.argmin(abs(plate.grid.x - px))]
    assert held == pytest.approx(view.start_size(plate_state), rel=1e-6)  # pulled there, by the drive's point


def test_the_bodies_are_the_runs():
    run = view.live(ContinuumState("", "", start=Start.PLUCK))
    run.advance(0.003)
    b = view.body_view(run)
    _, u = run.continuum_shape()
    np.testing.assert_array_equal(b.u, u)
    assert b.nodes.size == 13 and not b.heavy.any() and not b.axial and b.peak > 0
    two = view.body_view(view.live(ContinuumState("", "", masses=Masses.TWO)))
    assert two.heavy[1::2].all() and not two.heavy[::2].any()
    bar = view.body_view(view.live(ContinuumState("", "", medium=Medium.BAR, length=1.0, left=End.FIXED)))
    assert bar.axial
    rest, now = view.sections(bar, 1.0)
    np.testing.assert_array_equal(rest, now)
    circle = view.plate_view(view.live(ContinuumState("", "", medium=Medium.CIRCLE, length=0.2, start=Start.PLUCK)))
    assert np.isnan(circle.u[0, 0]) and np.isfinite(circle.u[circle.u.shape[0] // 2, circle.u.shape[1] // 2])


def test_the_dispersion_view_draws_the_theory_only_when_asked():
    s = ContinuumState("", "", shake=True)
    run = view.live(s)
    assert view.dispersion_view(s, run, False).curves == ()
    v = view.dispersion_view(s, run, True)
    cont, mesh = v.curves
    assert np.allclose(cont.y[1:] / cont.x[1:], 106.8 / (2 * math.pi), rtol=1e-3)
    assert mesh.y.max() == pytest.approx(629.5, abs=0.05) and v.cut_off == pytest.approx(math.pi / 0.054)
    beam = ContinuumState("", "", **{**_ruler(), "masses": Masses.CONSISTENT})
    names = [c.name for c in view.dispersion_view(beam, view.live(beam), True).curves]
    assert names == ["Continuum", "Mesh", "Mesh, second branch"]
    two = ContinuumState("", "", masses=Masses.TWO)
    v = view.dispersion_view(two, view.live(two), True)
    assert len(v.curves) == 3 and v.cut_off == pytest.approx(math.pi / (2 * 0.054))


def _ruler() -> dict:
    from vib_tutorial.course.continuum_trials import RULER

    return dict(RULER)


def test_the_error_view_is_the_cores():
    s = ContinuumState("", "", mode=6)
    v = view.error_view(s)
    c = view.medium(s)
    assert isinstance(c, Continuum)
    for curve, scheme in zip(v.curves, (Scheme.LUMPED, Scheme.CONSISTENT, Scheme.MIXED)):
        np.testing.assert_allclose(curve.y, 100 * errors(FEModel(c, 12, scheme))[1])
    assert v.chosen == 6 and v.curves[0].y[5] == pytest.approx(-9.97, abs=0.01)
    assert "N<sup>−4</sup>" in v.note
    assert view.error_view(s.with_(masses=Masses.TWO)).curves == ()


def test_the_density_view_counts_the_modes():
    s = ContinuumState("", "")
    v = view.density_view(s)
    assert v.continuum.y[-1] == np.sum((82.41 * np.arange(1, 400)) <= v.top)  # every multiple of f₁
    assert v.mesh is not None and v.mesh.y[-1] == 11
    assert v.asymptote.y[-1] == pytest.approx(2 * 0.648 * v.top / 106.8, rel=1e-3)
    plate = view.density_view(ContinuumState("", "", medium=Medium.RECT, length=0.6))
    assert plate.mesh is None and "0.0256 modes per hertz" in plate.note
    beam = view.density_view(ContinuumState("", "", **_ruler()))
    assert beam.continuum.y[-1] < beam.asymptote.y[-1] + 2 and "√f" in beam.note
    assert Kind.BEAM is view.medium(ContinuumState("", "", **_ruler())).kind
