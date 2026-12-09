"""The Jeffcott rotor, rebuilt live (#478 Phase 5): it runs up through its critical as the speed is set, the disk
is pushed by hand and let go, tapped to build the Campbell diagram, m, a/L, U, the shaft and the bearings change
as it runs with the disk's momentum kept, the Bode plot builds from the run, balancing is done by hand, and
predictions come after play."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from vib_tutorial.course import jeffcott_trials as course  # noqa: E402
from vib_tutorial.gui.jeffcott_view import BEARING_B, DISK  # noqa: E402

Left, NoButton = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("rotor_page")
    p = w.rotor_page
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


def _station(view, i: int) -> QtCore.QPointF:
    x, y = view._screen(view._here[i])
    return QtCore.QPointF(float(x), float(y))


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Rotor", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Response", "Campbell", "Balancing", "Theory"]
    assert 5 <= len(course.TRIALS) <= 8
    assert page.trials.after_play
    assert "26.4 Hz" in page.info.text() and "80" not in page.info.text()  # the bearings' damped modes left out


def test_a_run_up_builds_the_bode_plot(page):
    page.load_trial(trial("Through the critical"))
    page.step(10.0)
    xs, _ = page.bode_points[0][0].getData()
    assert len(xs) > 100 and max(xs) > 1584
    page.show_theory.setChecked(True)
    assert page.campbell_theory.isChecked() and page.critical_lines
    assert page.critical_lines[0].value() == pytest.approx(1584, abs=1)
    page.show_polar.setChecked(True)
    assert page.amplitude.isHidden() and not page.polar.isHidden()
    page.clear_points()
    assert not any(len(s.sweep) for s in page.live.sweeps)


def test_the_disk_pushed_by_hand_and_let_go_rings(page, app):
    page.load_trial(trial("It centers itself"))
    page.step(1.0)
    v = page.view
    disk = _station(v, 1)
    _send(v, QtCore.QEvent.Type.MouseButtonPress, disk, Left, Left, app)
    assert page.element.currentIndex() == DISK and v.held
    _send(v, QtCore.QEvent.Type.MouseMove, disk + QtCore.QPointF(0.0, 0.2), NoButton, Left, app)
    assert page.live.held and abs(page.live.sim.hand) > 0
    page.step(0.05)
    _send(v, QtCore.QEvent.Type.MouseButtonRelease, disk + QtCore.QPointF(0.0, 0.2), Left, NoButton, app)
    assert not page.live.held and page.live.sim.hand == 0
    assert page.live.ringing


def test_a_bearing_pressed_is_picked(page, app):
    v = page.view
    at = _station(v, 3)
    _send(v, QtCore.QEvent.Type.MouseButtonPress, at, Left, Left, app)
    _send(v, QtCore.QEvent.Type.MouseButtonRelease, at, Left, NoButton, app)
    assert page.element.currentIndex() == BEARING_B and page.box_labels[0].text() == "Stiffness kₓ:"


def test_a_live_change_carries_on_with_its_momentum(page):
    page.load_trial(trial("Through the critical"))
    page.step(2.0)
    t = page.live.t
    page.element.setCurrentIndex(DISK)
    page.boxes[0].setValue(2.0)  # kg, as it runs
    assert page.live.t == t and page.live.system.disc_mass == 2.0
    assert page.live.edits[-1] == pytest.approx(t)
    assert page.practice_state().system().disc_mass == 2.0
    page.preset.setCurrentIndex(course.PRESETS.index(course.OVERHUNG))
    assert page.live.t == 0.0 and page.set_speed.value() == 1000.0


def test_a_tap_lands_on_the_campbell_diagram(page):
    page.load_trial(trial("Tap it at speed"))
    page.step(18.0)  # up to 3000 rpm and held
    page.tap()
    page.step(1.2)
    assert any(abs(p.rpm - 3000) < 5 for p in page.live.rings)
    xs, _ = page.ring_points.getData()
    assert len(xs) == len(page.live.rings)
    page.show_theory.setChecked(True)
    assert page.branches
    page.clear_rings()
    assert not page.live.rings


def test_balancing_by_hand(page):
    page.load_trial(trial("Balance it by hand"))
    assert len(page.boxes) == 3 and not page.form.isRowVisible(page.boxes[2])  # the unbalance hidden
    assert not page.view.show_heavy
    page.step(10.0)
    page.read_balance()
    page.trial_weight.setValue(20.0)
    page.stick_weight()
    page.step(3.0)
    page.read_balance()
    assert page.correct_button.isEnabled() and "310°" in page.balance_note.text()
    page.put_correction()
    page.step(3.0)
    page.read_balance()
    last = page.log.runs[-1].readings[0]
    assert abs(last) < 0.003 * abs(page.log.runs[0].readings[0])
    page.start_over()
    assert not page.log.runs and not page.live.system.weights


def test_two_plane_balancing_shows_the_plane_box(page):
    page.load_trial(trial("Two planes"))
    assert page.balance_form.isRowVisible(page.trial_plane)
    assert len(page.log.planes) == 2


def test_a_reading_before_it_holds_its_speed_waits(page):
    page.load_trial(trial("Balance it by hand"))
    page.step(1.0)
    page.read_balance()
    assert "Not yet" in page.balance_status.text() and not page.log.runs


def test_the_strip_is_decimated(page):
    page.load_trial(0)
    for _ in range(120):
        page.loop._call(page.loop._tick, 1 / 60)
    item = page.strip_x
    assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak" and item.opts["clipToView"]
