"""Torsional vibration, rebuilt live (#478 Phase 5): the train runs up and dwells as the drive is set, a disk is
twisted by hand and let go, J and k change as it runs with each disk's momentum kept, the interference diagram is
built a point at a time from the run, Holzer's walk is taken by hand, and predictions come after play."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from vib_tutorial.core.torsional_startup import MotorKind  # noqa: E402
from vib_tutorial.course import torsional_trials as course  # noqa: E402

Left, NoButton = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("torsional_page")
    p = w.torsional_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.view.grab()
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


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Drive train", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Criticals", "Modes", "Theory"]
    assert 5 <= len(course.TRIALS) <= 8
    assert page.trials.after_play


def test_a_disk_twisted_by_hand_and_let_go_rings(page, app):
    page.load_trial(trial("Twist it by hand"))
    page.step(8.0)  # up to its 1480 rpm
    edits = len(page.live.edits)
    v = page.view
    fan = QtCore.QPointF(float(v._x[1]), float(v._y[1]))
    _send(v, QtCore.QEvent.Type.MouseButtonPress, fan, Left, Left, app)
    assert page.element.currentIndex() == 2  # pressed, the fan is picked
    _send(v, QtCore.QEvent.Type.MouseMove, fan + QtCore.QPointF(0.0, -0.2), NoButton, Left, app)
    assert page.live.held and page.live.sim.hand_disc == 1 and page.live.sim.hand_torque < 0
    page.step(0.05)
    _send(v, QtCore.QEvent.Type.MouseButtonRelease, fan + QtCore.QPointF(0.0, -0.2), Left, NoButton, app)
    assert not page.live.held and len(page.live.edits) == edits + 1  # held and let go: one mark (MARK_GAP)
    page.step(0.3)
    hand = next(r for r in page.live.energy_view().rows if r.name == "Put in by your hand")
    assert hand.value != 0


def test_a_live_change_carries_on_and_a_new_shape_starts_again(page):
    page.load_trial(trial("A softer coupling, as it runs"))
    page.step(2.0)
    t = page.live.t
    assert page.box_a_label.text() == "Stiffness k:"
    page.box_a.setValue(90.0)  # kN·m/rad, as it runs
    assert page.live.t == t and page.live.train.links[0].stiffness == pytest.approx(9e4)
    assert page.live.edits[-1] == pytest.approx(t)
    assert page.practice_state().train.links[0].stiffness == pytest.approx(9e4)
    page.element.setCurrentIndex(0)  # the motor's disk
    assert page.box_a_label.text() == "Inertia J:" and page.add_button.isEnabled()
    page.add_disc()
    assert page.live.t == 0.0 and page.live.train.n == 3
    page.remove_disc()
    assert page.live.train.n == 2


def test_the_drive_is_set_as_it_runs_and_another_motor_starts_again(page):
    page.load_trial(trial("Run up through a critical"))
    page.step(2.0)
    t = page.live.t
    page.set_speed.setValue(900.0)
    assert page.live.t == t and page.live.sim.set_rpm == 900.0
    page.motor.setCurrentIndex(course.MOTOR_KINDS.index(MotorKind.INDUCTION))
    assert page.live.t == 0.0 and page.live.motor.kind is MotorKind.INDUCTION
    assert not page.form.isRowVisible(page.set_speed)


def test_a_run_builds_the_interference_diagram(page):
    page.load_trial(trial("Run up through a critical"))
    page.tabs.setCurrentIndex(course.TAB_CRITICALS)
    for _ in range(10):
        page.step(1.0)
    assert len(page.live.tracker.points) > 100
    xs, _ = page.traced[0].getData()
    assert len(xs) > 100
    page.show_theory.setChecked(True)
    assert page.theory_items and page.response_curves[0].xData is not None
    page.show_theory.setChecked(False)
    assert not page.theory_items
    page.clear_points()
    assert page.live.tracker.points == []


def test_holzer_by_hand(page):
    page.tabs.setCurrentIndex(course.TAB_MODES)
    page.holzer_hz.setValue(52.3)
    page.walk()
    assert "about zero, a mode" in page.holzer_note.text()
    page.holzer_hz.setValue(30.0)
    page.walk()
    assert "not a mode yet" in page.holzer_note.text() and len(page.holzer_log.points) == 2
    page.holzer_curve_box.setChecked(True)
    assert len(page.holzer_curve.xData) > 100
    assert "52.3 Hz" in page.mode_list.text()


def test_the_strip_is_decimated(page):
    page.load_trial(0)
    for _ in range(120):
        page.loop._call(page.loop._tick, 1 / 60)
    item = page.strip_line
    assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak" and item.opts["clipToView"]
