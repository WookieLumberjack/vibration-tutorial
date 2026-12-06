"""Continuous systems (#478 Phase 4), live: the page opens at rest on its string and the beads that copy it, a drag
plucks both and a click taps them, shaking the left end lands the Dispersion plot's points and dragging the
frequency tries another, the medium and the mesh change as they run, the grips change the length and move the
joint, a plate runs from above, and predictions come after play."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.continuum import End  # noqa: E402
from vib_tutorial.course import continuum_trials  # noqa: E402
from vib_tutorial.gui import continuum  # noqa: E402
from vib_tutorial.view_models import continuum as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("continuum_page")
    p = w.continuum_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.body.grab()  # laid out: the bodies have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(continuum_trials.TRIALS) if t.name.startswith(name))


def until_landed(page, most: float = 60.0) -> None:
    waited = 0.0
    while waited < most and not all(w.landed for w in page.live.windows.values()):
        page.step(2.0)
        waited += 2.0


def test_it_opens_at_rest_on_its_string_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.live.held is None
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Medium", "Mesh", "Drive", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Dispersion", "Mesh error", "Modes per hertz", "Theory"]
    assert page.practice_state() == view.ContinuumState("", "")
    assert 5 <= len(continuum_trials.TRIALS) <= 8
    assert page.side.isHidden() and page.modulus.isHidden() and page.thick.isHidden() and page.cell_ratio.isHidden()
    assert "82.41 Hz" in page.info.text() and "629.5 Hz" in page.mesh_info.text()


def test_a_drag_plucks_both_bodies_and_a_click_taps_them(page, app):
    body = page.body
    at = body.point(0.3)
    drag(body, at, at + QtCore.QPointF(0.0, 0.5), app)
    assert page.running and page.live.held is None and page.live.edits
    u = page.live.continuum_fields()[0]
    assert np.max(np.abs(u)) > 0
    nodes, w = page.live.mesh_shape()
    np.testing.assert_allclose(w, np.interp(nodes, page.live.continuum_shape()[0], u), atol=1e-4 * np.max(np.abs(u)))
    page.reset()
    assert page.live.t == 0 and not np.any(page.live.continuum_fields()[0])
    drag(body, body.point(0.5), body.point(0.5), app, steps=1)  # pressed and let go where it was: a tap
    assert page.running and np.any(page.live.continuum_fields()[1])  # moving, not yet moved
    assert not np.any(page.live.continuum_fields()[0])


def test_shaking_lands_points_on_the_dispersion_plot_and_the_line_drags_the_frequency(page, app):
    page.load_trial(trial("Building the dispersion"))
    assert page.running and page.state.shake and page.tabs.currentIndex() == view.TAB_DISPERSION
    until_landed(page)
    points = page.live.recorder.points
    assert {p.body for p in points} == {"continuum", "mesh"} and all(p.freq_hz == 200.0 for p in points)
    c = next(p for p in points if p.body == "continuum")
    assert c.kappa == pytest.approx(2 * np.pi * 200.0 / 106.8, rel=5e-3)
    panel = page.dispersion
    assert sum(m.isVisible() for m in panel.marks) == 2
    page._on_freq_dragged(400.0)  # as the line's drag does
    assert page.freq.value() == 400.0 and page.live.drive.freq_hz == 400.0
    until_landed(page)
    assert {p.freq_hz for p in page.live.recorder.points} == {200.0, 400.0}
    assert not any(c.isVisible() for c in panel.curves)  # no theory until asked
    panel.theory.setChecked(True)
    app.processEvents()
    assert page.practice_state().theory and sum(c.isVisible() for c in panel.curves) == 2


def test_past_the_cut_off_the_mesh_carries_no_wave(page):
    page.load_trial(trial("Past the cut-off"))
    until_landed(page)
    mesh = next(p for p in page.live.recorder.points if p.body == "mesh")
    assert not mesh.travels
    shown = view.dispersion_view(page.state, page.live, False).points
    assert any(m.hollow and m.role == view.MESH_ROLE for m in shown)  # drawn hollow
    assert sum(m.isVisible() for m in page.dispersion.marks) == len(shown)


def test_live_changes_carry_on_from_the_shape(page):
    page.load_trial(trial("A string in beads"))
    page.step(0.3)
    before = page.live.continuum_fields()[0].copy()
    page.elements.setValue(24)  # a new mesh leaves the continuum alone
    np.testing.assert_allclose(page.live.continuum_fields()[0], before)
    assert page.live.mesh.nodes.size == 25 and page.running
    page.tension.setValue(146.0)  # stiffer: the shape kept
    np.testing.assert_allclose(page.live.continuum_fields()[0], before, atol=1e-9)
    page.medium.setCurrentIndex(view.MEDIA.index(view.Medium.BEAM))  # a new kind: at rest, its ends its own
    s = page.practice_state()
    assert s.left is End.CLAMPED and s.right is End.CLAMPED and not page.modulus.isHidden()
    assert not np.any(page.live.continuum_fields()[0])


def test_the_grips_change_the_length_and_move_the_joint(page, app):
    page.load_trial(trial("A joint and a matched end"))
    page.step(0.1)
    body = page.body
    at = body.grip_point("length")
    drag(body, at, at + QtCore.QPointF(-0.1 * page.state.length, 0.0), app)
    assert page.length.value() == pytest.approx(0.9 * 0.648, rel=0.02)
    assert page.live.setup.medium.length == pytest.approx(page.length.value())
    page.step(0.05)  # a frame: the body drawn at its new length
    at = body.grip_point("joint")
    drag(body, at, QtCore.QPointF(0.3 * page.state.length, 0.0), app)
    assert page.state.joint_at == pytest.approx(0.3, abs=0.02) and page.live.setup.mesh.joint_at == page.state.joint_at


def test_a_matched_end_and_two_masses_a_cell_exclude_each_other(page):
    page.right_end.setCurrentIndex(continuum.MATCHED)
    s = page.practice_state()
    assert s.matched and s.right is End.FREE and page.live.setup.mesh.matched
    page.masses.setCurrentIndex(view.MASSES.index(view.Masses.TWO))
    s = page.practice_state()
    assert s.masses is view.Masses.TWO and not s.matched and page.right_end.currentIndex() != continuum.MATCHED
    assert not page.cell_ratio.isHidden() and page.joint.isHidden()


def test_a_plate_runs_from_above(page, app):
    page.load_trial(trial("A plate's nodal lines"))
    assert page.bodies.currentWidget() is page.plate and page.elements.isEnabled() is False
    assert page.shake.text() == "Push the plate"
    page.step(10.0)
    u = page.live.plate_shape()
    assert np.nanmax(np.abs(u)) > 0
    page._run(False)
    plate = page.plate
    drag(plate, plate.point(0.2, 0.2), plate.point(0.2, 0.25), app)
    assert page.live.held is None and page.running


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("A string in beads"))
    page.damping.setValue(5.0)  # the reader handles it ...
    page.step(continuum.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("Building the dispersion")
    box.combo.pick(continuum_trials.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_the_tabs_draw_their_panels(page, app):
    page.load_trial(trial("A ruler"))
    page.tabs.setCurrentIndex(view.TAB_ERRORS)
    app.processEvents()
    assert page.error_panel.lines[0].xData.size == 8 and "N<sup>−4</sup>" in page.error_panel.note.text()
    page.tabs.setCurrentIndex(view.TAB_DENSITY)
    app.processEvents()
    assert page.density_panel.cont.xData.size > 4 and "√f" in page.density_panel.note.text()
