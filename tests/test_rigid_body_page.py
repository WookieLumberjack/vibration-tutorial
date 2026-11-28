"""3D rigid body (#478 Phase 4), live: the body tumbling, changed and kicked as it turns. The grips, the point mass
and a kick dragged on the body, the frame turned onto the principal axes, the Components tab in every frame, the
energy closing, the Orientation tab's four forms and its stepping three ways, a fast spin kept to the frame's
budget, predictions after play, and Defaults putting it back."""

from __future__ import annotations

import dataclasses
import math
import os
import time

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core import rotation  # noqa: E402
from vib_tutorial.core.rigid_body import Shape  # noqa: E402
from vib_tutorial.gui import rigid_body as page_module  # noqa: E402
from vib_tutorial.view_models import live_rigid_body as lrb  # noqa: E402
from vib_tutorial.view_models import rigid_body as view  # noqa: E402
from vib_tutorial.view_models.components import SHOW_I, SHOWS  # noqa: E402

TRIALS = page_module.TRIALS


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("rigid_body_page")
    p = w.rigid_body_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.view.grab()  # laid out: its grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(TRIALS) if t.name.startswith(name))


def test_it_opens_still_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w.title() for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert boxes == ["Body", "Point mass", "Let go", "Kick", "Show", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Principal axes", "Components", "Energy", "Orientation", "Theory"]  # four, by the user's call
    assert page.practice_state() == view.RigidTrial("", "")
    assert 5 <= len(TRIALS) <= 8


def test_the_nudge_shows_on_the_view(page):
    page.principal_box.setChecked(False)
    page.spin_axis.setCurrentIndex(0)
    page.nudge.setValue(1.0)
    v = page.view
    assert v.nudged == 0 and v.principal_labels[0].isVisible() and not v.principal_labels[1].isVisible()
    assert "1° off principal axis 1 (dashed), toward axis 2" in page.readout.text()
    page.nudge.setValue(0.0)
    assert v.nudged is None and not any(label.isVisible() for label in v.principal_labels)


@pytest.mark.parametrize("name", ["a", "b", "c", "mass"])
def test_a_grip_changes_the_body_as_it_turns_keeping_l(page, app, name):
    page.load_trial(trial("Spun about the greatest"))
    page.step(0.3)
    page._run(False)
    box = page._box(name)
    before, L = box.value(), page.live.L.copy()
    at = page.view.press_point(name)
    out = at * 1.4 if name != "mass" else at + QtCore.QPointF(0.0, 0.05)
    drag(page.view, at, out, app)
    assert box.value() > before, name
    assert np.allclose(page.live.L, L) and page.live.body == view.body_of(page.practice_state())
    assert page.live.changes != 0 and page.live.edits


def test_dragging_the_point_mass_moves_it_and_the_axes(page, app):
    page.load_trial(trial("An off-center mass"))
    page._run(False)
    _, before = page.body.principal()
    at = page.view.press_point("point")
    drag(page.view, at, at + QtCore.QPointF(-0.05, 0.03), app)
    s = page.practice_state()
    assert (s.point_x, s.point_y) != (0.10, 0.08)
    _, after = page.body.principal()
    assert not np.allclose(after, before)


def test_a_drag_across_the_body_kicks_it(page, app):
    page.load_setup(dict(rate=0.0, nudge=0.0))
    assert np.allclose(page.live.L, 0.0)
    at = page.view.press_point("body")
    drag(page.view, at, at + QtCore.QPointF(0.08, 0.0), app)
    page.step(0.2)
    assert page.running and np.linalg.norm(page.live.L) > 1e-4


def test_the_kick_button_changes_l_by_its_impulse(page):
    page.load_trial(trial("Spun about the greatest"))
    page.step(0.2)
    page.kick_axis.setCurrentIndex(2)
    page.kick_size.setValue(0.025)
    L = page.live.L.copy()
    page.kick()
    page.step(0.5)
    assert page.live.L - L == pytest.approx([0.0, 0.0, 0.025], abs=1e-12)
    page.tabs.setCurrentIndex(view.TAB_ENERGY)
    page._draw_energy(False)
    n = page.live.record.size
    e = lrb.energy_view(page.live.record.t[:n], page.live.record.y[:n])
    assert e is not None and abs(e.residual) < 1e-9 * max(abs(r.value) for r in e.rows)
    assert "kicks" in page.energy.ledger.text()


def test_turning_the_frame_onto_the_principal_axes(page, app):
    page.load_trial(trial("An off-center mass"))
    assert page.tabs.currentIndex() == view.TAB_AXES
    assert "18.2° from the nearest" in page.axes_note.text() and "−1.846" in page.tensor_text.text()
    fv = page.frame_view
    fv.grab()
    _, P = page.body.principal()
    page._on_frame_dragged(np.array([1.0, 0.0, 0.0]), P[:, 0] + np.array([0.0, 0.02, 0.0]))  # near, not on
    assert "No products of inertia" in page.axes_note.text()  # it clicked on
    page.reset_frame()
    at = fv.tip_point(0)
    drag(fv, at, at + QtCore.QPointF(0.0, 0.05), app)
    assert not np.allclose(page.R, np.eye(3))


def test_the_components_in_every_frame(page):
    page.load_trial(trial("An off-center mass"))
    page.tabs.setCurrentIndex(view.TAB_COMPONENTS)
    for _ in range(4):
        page.step(0.25)
    page._run(False)
    for show in range(len(SHOWS)):
        for frame in range(len(view.FRAMES)):
            page.components.show_box.setCurrentIndex(show)
            page.components.frame_box.setCurrentIndex(frame)
            drawn = [item for item in page.components.items if item.yData is not None and len(item.yData)]
            assert len(drawn) == (6 if show == SHOW_I else 3)
            snap = page.snapshot_now()
            assert snap is not None and snap.mismatch < 1e-3, (show, frame)
    page.components.show_box.setCurrentIndex(SHOW_I)
    page.components.frame_box.setCurrentIndex(view.FRAMES.index(view.Axes.PRINCIPAL))
    assert all(np.abs(item.yData).max() < 1e-12 for item in page.components.items[3:])
    entries = [id(sample) for sample, _ in page.components.legend.items]
    page._draw_components()
    assert [id(sample) for sample, _ in page.components.legend.items] == entries


@pytest.mark.parametrize("shape", list(Shape))
def test_each_shape_draws(page, shape):
    page.shape.setCurrentIndex(view.SHAPES.index(shape))
    page._run(True)
    page.step(0.1)
    faces = [face for face in page.view.faces if face.isVisible()]
    if shape is Shape.CUBOID:
        assert 1 <= len(faces) <= 3
    elif shape is Shape.CYLINDER:
        assert faces and len(page.view.outline.xData) > 10
    else:
        assert not faces and page.view.ball.isVisible()
        assert not page.side_b.isVisibleTo(page) and not page.side_c.isVisibleTo(page)


def test_a_fast_spin_keeps_to_the_frame_budget(page):
    """A strong kick (1 N·m·s about the body's x: ~240 rad/s, ~16,000 steps a second) mustn't freeze the window: a
    late frame steps no more than the budget allows, drops the rest, and the readout says it's playing slower."""
    page.load_setup(dict(spin_axis=0, rate=0.0, nudge=0.0, kick_axis=3, kick_size=1.0, kicked=True))
    page.step(0.1)
    assert np.linalg.norm(page.live.sim.body_rate()) > 200
    for _ in range(5):
        began = time.perf_counter()
        page._tick(0.5)
        assert time.perf_counter() - began < 0.25
        assert page.live.dropped > 0
    assert "Playing at" in page.readout.text()


def test_the_orientation_four_ways_and_the_lock(page):
    page.load_setup(dict(rate=0.0, nudge=0.0, pose_phi=40.0, tab=view.TAB_ORIENTATION))
    page._run(False)
    text = page.orient_text.text()
    assert "Locked" in text and "θ = 0°" in text
    before = rotation.matrix(page.live.q)
    page.pose[0].setValue(30.0)
    page.pose[2].setValue(10.0)  # φ + ψ still 40°
    assert np.allclose(rotation.matrix(page.live.q), before), "locked: only φ + ψ counts"
    page.load_trial(trial("Euler's rates"))
    assert page.speed.currentData() == 0.1
    page.step(0.1)
    page._run(False)
    text = page.orient_text.text()
    for part in ("Rotation matrix", "Euler's angles", "1/sin θ", "Quaternion", "Homogeneous transform"):
        assert part in text, part
    page.point.setValue(0.3)
    page.offset[0].setValue(100.0)
    page._draw_orientation()
    assert "T(p, 1) in space" in page.orient_text.text()


def test_paths_and_stepping_three_ways(page):
    page.load_trial(trial("Spun about the greatest"))
    page.step(2.0)
    v = page.view
    shown = {}
    for mode in range(len(view.PATHS)):
        page.path_box.setCurrentIndex(mode)
        shown[mode] = tuple(item.xData is not None and len(item.xData) > 0 for item in (v.trail, v.polhode))
    assert shown == {
        view.PATH_SPACE: (True, False),
        view.PATH_BODY: (False, True),
        view.PATH_BOTH: (True, True),
        view.PATH_NONE: (False, False),
    }
    page.load_trial(trial("Step it three ways"))
    assert page.tabs.currentIndex() == view.TAB_ORIENTATION and page.drift is not None
    assert "0.047° off" in page.drift_note.text() and "13° off" in page.drift_note.text()
    page.rate.setValue(5.0)
    assert page.drift is None, "a new start clears it"
    page.pose[1].setValue(0.0)
    page.step_three()
    assert "met the lock" in page.drift_note.text()


def test_pulling_the_point_mass_in_spins_it_up(page):
    page.load_trial(trial("Pull the point mass in"))
    page.step(0.5)
    page.offset[0].setValue(0.0)  # in to the center, as its drag would
    assert float(np.linalg.norm(page.live.omega())) == pytest.approx(4.0 * 18.33 / 10.83, rel=1e-3)
    page.step(0.5)
    n = page.live.record.size
    e = lrb.energy_view(page.live.record.t[:n], page.live.record.y[:n])
    assert e is not None and e.changes[-1] > 0.1


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Spun about the middle"))
    page.mass.setValue(2.0)  # the reader handles it ...
    page.step(page_module.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("Pull the point mass in")
    box.combo.pick(TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_defaults(page, main_window):
    page.load_trial(trial("A kick from rest"))
    page.step(0.5)
    main_window.restore_defaults()
    assert dataclasses.replace(page.practice_state(), tab=0) == dataclasses.replace(view.RigidTrial("", ""), tab=0)
    assert math.isclose(page.live.t, 0.0)
