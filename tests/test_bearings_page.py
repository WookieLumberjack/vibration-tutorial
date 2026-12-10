"""Bearings, rebuilt live (#478 Phase 5): the Jeffcott rotor in its bearings, journal A watched: held at speeds to
land its locus, changed as it runs, pushed by hand, shaken to land a magnetic bearing's dynamic stiffness, landed on
its backup bearing and started again from rest, and predictions after play."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")
QtTest = pytest.importorskip("PySide6.QtTest")

from vib_tutorial.course import bearings_trials as course  # noqa: E402
from vib_tutorial.view_models import bearings as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("bearings_page")
    p = w.bearings_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    return p


def trial(name: str) -> int:
    return [t.name for t in course.TRIALS].index(name)


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.run_button.text() == "Start"
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Rotor", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Fluid film", "Magnetic", "Theory"]
    assert page.trials.after_play
    assert page.live.trip == course.TRIP


def test_a_held_speed_lands_a_locus_point_on_the_theorys_curve(page):
    page.load_trial(trial("Off center, sideways"))
    assert page.running
    page.step(4.0)  # up to 1000 rpm at 500 rpm/s, then held
    x, y = page.points.getData()
    assert len(x) == 1
    tx, ty = view.theory_locus(400)
    assert np.hypot(tx - x[0], ty - y[0]).min() < 0.01
    assert "ε = 0.478" in page.film_note.text() and "kN/m" in page.coefficients.text()
    assert page.theory_locus.getData()[0] is None or len(page.theory_locus.getData()[0]) == 0
    page.show_theory.setChecked(True)
    assert len(page.theory_locus.getData()[0]) == view.LOCUS_POINTS
    assert page.show_theory_m.isChecked()
    page.clear_points()
    assert len(page.points.getData()[0]) == 0


def test_a_box_changes_the_bearings_as_it_runs_and_old_points_go_pale(page):
    page.load_trial(trial("Off center, sideways"))
    page.step(4.0)
    page.element.setCurrentIndex(1)  # the bearings
    assert page.box_labels[2].text() == "Clearance c:"
    page.boxes[3].setValue(10.0)  # thinner oil
    film = page.system.bearing_a.film
    assert film is not None and film.viscosity == pytest.approx(0.01) and page.live.edits
    assert page.live.loci[0].stale
    page.step(2.0)
    fv = view.fluid_film(page.live, False)
    assert fv.stale.tolist() == [True, False] and np.hypot(fv.x[1], fv.y[1]) > np.hypot(fv.x[0], fv.y[0])
    assert page.practice_state().system() == page.system  # Defaults would put these bearings back


def test_the_journal_pushed_by_hand(page, app):
    page.load_trial(trial("Off center, sideways"))
    page.step(3.0)
    view_box = page.view.getPlotItem().getViewBox()
    here = page.view._here

    def at(x, y):
        return page.view.mapFromScene(view_box.mapViewToScene(QtCore.QPointF(x, y)))

    QtTest.QTest.mousePress(page.view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=at(*here))
    assert page.view.held
    QtTest.QTest.mouseMove(page.view.viewport(), at(here[0] + 0.3, here[1]))
    app.processEvents()
    assert page.live.held and page.live.sim.hand.real > 0
    assert "hand" in [a.name for a in view.free_body(page.live).arrows]
    QtTest.QTest.mouseRelease(page.view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=at(here[0] + 0.3, here[1]))
    assert not page.view.held and not page.live.held


def test_magnets_hold_the_journal_and_the_shaker_lands_a_point(page):
    page.load_trial(trial("A slow amplifier"))
    assert page.tabs.currentIndex() == course.TAB_MAGNET and page.shaking.isChecked()
    assert page.live.shaking
    page.step(1.0)
    hz, k = page.k_points.getData()
    assert list(10**hz) == pytest.approx([100.0]) and k[0] == pytest.approx(58_815, rel=5e-3)  # a log axis
    assert page.band_lines[1].isVisible()
    page.shake_hz.setValue(300.0)
    page.step(1.0)
    assert len(page.live.stiffness) == 2
    assert page.practice_state().shake_hz == 300.0 and page.practice_state().shaking


def test_too_little_gain_lands_it_and_start_runs_it_again_from_rest(page):
    page.load_trial(trial("Too little gain"))
    page.step(3.0)  # stops at the landing
    assert page.live.landed and not page.running and page.run_button.text() == "Start"
    assert page.readout.text().startswith("Landed")
    page.run_button.click()  # Start: from rest
    assert page.running and not page.live.tripped and page.live.t == 0.0


def test_another_rotor_switches_the_bearings_boxes_and_tab(page):
    page.element.setCurrentIndex(1)
    assert page.box_labels[0].text() == "Length L:"
    page.preset.setCurrentIndex(course.PRESETS.index(course.MAGNETIC))
    assert page.system.bearing_a.magnet is not None
    assert page.box_labels[0].text() == "Gain kₚ:" and page.form.isRowVisible(page.boxes[4])
    assert page.tabs.currentIndex() == course.TAB_MAGNET
    page.element.setCurrentIndex(0)
    assert not page.form.isRowVisible(page.boxes[2])


def test_a_spec_problem_sets_the_page_up(page):
    q = next(p for p in course.PROBLEMS if p.key == "below-whip").question(0)
    assert q.setup is not None
    page.load_setup(q.setup)
    assert page.running and q.goal is not None
    assert not all(r.met for r in q.goal(page.practice_state()))
    page.load_setup(q.design or {})
    assert all(r.met for r in q.goal(page.practice_state()))
    page.step(0.5)
    assert np.isfinite(page.live.last()).all()
