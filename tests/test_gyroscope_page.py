"""Gyroscope, rebuilt live (#478 Phase 5): the top runs as it's handled, pushed by the end of its axis and spun up
by its rim, its mass, size and gravity changed as it runs with its angular momentum kept, its precession built a
point per steady run, and predictions come after play."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from vib_tutorial.core.gyroscope import RPM  # noqa: E402
from vib_tutorial.core.sliding_top import Event  # noqa: E402
from vib_tutorial.course import gyroscope_trials as course  # noqa: E402
from vib_tutorial.view_models.live_top import AXIS, MOMENTUM  # noqa: E402

Left, NoButton = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("gyroscope_page")
    p = w.gyroscope_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.view.grab()  # laid out: its grips have their places on screen
    return p


def trial(name: str) -> int:
    return [t.name for t in course.TRIALS].index(name)


def _send(view, kind, at: QtCore.QPointF, button, buttons, app) -> None:
    vb = view.getPlotItem().getViewBox()
    vp = view.viewport()
    local = view.mapFromScene(vb.mapViewToScene(at))
    ev = QtGui.QMouseEvent(
        kind, QtCore.QPointF(local), QtCore.QPointF(vp.mapToGlobal(local)), button, buttons,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )  # fmt: skip
    QtWidgets.QApplication.sendEvent(vp, ev)
    app.processEvents()


def _spin(page) -> float:
    row = page.live.last()
    return float(row[MOMENTUM] @ row[AXIS]) / page.live.motion.top.polar / RPM


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Top", "Let go", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Path", "Precession", "Potential", "Theory"]
    assert 5 <= len(course.TRIALS) <= 8
    assert page.trials.after_play


def test_a_push_on_the_axis_nods_a_steady_top(page, app):
    page.load_trial(trial("Steady precession"))
    page.step(0.5)
    assert "holds at 30°" in page.readout.text()
    v = page.view
    at = v.press_point("end")
    drag(v, at, at + QtCore.QPointF(0.0, 0.3 * v.reach), app)  # up the screen: across the axis
    edits = len(page.live.edits)
    assert edits >= 1 and page.running
    page.step(0.5)
    assert "nods between" in page.readout.text() and len(page.live.edits) == edits
    assert "your hand" in page.readout.text().lower() or page.live.energy_view() is not None


def test_holding_the_rim_spins_it_up_and_against_it_down(page, app):
    page.load_trial(trial("Spun slowly"))  # 600 rpm
    page.step(0.2)
    v = page.view
    before = _spin(page)
    at = v.press_point("rim")
    way = v._spin_dir
    ex, ey = v._axes()
    along = QtCore.QPointF(float(way @ ex), float(way @ ey))
    size = math.hypot(along.x(), along.y())
    assert size > 0.1, "the rim moves across the screen at the grip"
    end = at + along * (0.2 * v.reach / size)
    _send(v, QtCore.QEvent.Type.MouseButtonPress, at, Left, Left, app)
    _send(v, QtCore.QEvent.Type.MouseMove, end, NoButton, Left, app)
    assert page.live.held
    page.step(0.5)
    _send(v, QtCore.QEvent.Type.MouseButtonRelease, end, Left, NoButton, app)
    assert not page.live.held
    assert _spin(page) == pytest.approx(before + 0.5 * 500.0, rel=0.02)  # SPIN_RATE rpm a second, for 0.5 s
    page.step(0.3)
    assert "Put in by your hand" in [r.name for r in page.live.energy_view().rows]


def test_a_live_change_carries_on_and_a_new_shape_lets_it_go_again(page):
    page.load_trial(trial("Steady precession"))
    page.step(1.0)
    t, L = page.live.t, page.live.last()[MOMENTUM].copy()
    page.mass.setValue(1.0)  # twice as heavy: L kept, so it precesses faster, there and then
    assert page.live.t == t and page.live.motion.top.mass == 1.0
    assert np.allclose(page.live.last()[MOMENTUM], L)
    assert page.live.edits and page.live.edits[-1] == pytest.approx(t)
    page.gravity.setValue(0.0)
    assert page.live.t == t and page.live.motion.top.gravity == 0.0
    page.shape.setCurrentIndex(1)  # a square: let go again
    assert page.live.t == 0.0


def test_a_steady_run_lands_its_precession_as_a_point(page):
    page.load_trial(trial("Steady precession"))
    page.tabs.setCurrentIndex(course.TAB_PRECESSION)
    for _ in range(8):
        page.step(0.5)
    assert len(page.log.points) == 1
    point = page.log.points[0]
    assert point.spin == pytest.approx(1500.0, rel=1e-6) and point.rate == pytest.approx(2.39, abs=0.01)
    assert not page.slow_item.xData is not None or len(page.slow_item.xData) == 0
    page.show_theory.setChecked(True)
    assert len(page.slow_item.xData) > 10
    page.clear_points()
    assert page.log.points == []


def test_on_a_table(page, app):
    """The table's settings show their own controls, the Precession tab off; a top too slow to stand stops where
    its rim reaches the table; back in the cup its own controls come back."""
    page.load_trial(trial("A tippe top spun fast"))
    app.processEvents()
    assert page.practice_state().round_top.inverts
    assert not page.tabs.isTabEnabled(course.TAB_PRECESSION) and page.body_form.isRowVisible(page.ratio)
    assert not page.body_form.isRowVisible(page.top_height) and not page.release_form.isRowVisible(page.launch)
    for tab in (course.TAB_POTENTIAL, course.TAB_PATH):
        page.tabs.setCurrentIndex(tab)
        for _ in range(3):
            page.step(0.3)
    assert "Jellett's J" in page.readout.text()
    page.friction.setValue(0.2)  # changes as it runs
    assert page.live.t > 0.5
    page.load_setup(dict(setting=course.Setting.TABLE, height=0.02, tip_radius=0.01, spin_rpm=100.0, tilt=20.0))
    for _ in range(20):
        page.step(0.3)
    assert page.live.sim.event is Event.RIM and "Stopped at" in page.readout.text()
    page.load_trial(0)
    assert page.tabs.isTabEnabled(course.TAB_PRECESSION) and page.release_form.isRowVisible(page.launch)
    assert page.body_form.isRowVisible(page.top_height) and not page.body_form.isRowVisible(page.friction)


def test_the_tilt_is_decimated_not_thinned(page):
    page.load_trial(0)
    for _ in range(240):
        page.loop._call(page.loop._tick, 1 / 60)
    item = page.tilt_item
    assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak" and item.opts["clipToView"]
