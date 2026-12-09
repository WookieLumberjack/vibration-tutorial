"""Rotor stability, rebuilt live (#478 Phase 5): the Jeffcott page's rotor, tapped at held speeds to land how damped
its whirl is, changed as it runs (internal damping, the seal, the bearings, the ring), tripped once its whirl grows
past 10 mm and started again from rest, its spectra stacked in a waterfall, and predictions after play."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.course import stability_trials as course  # noqa: E402
from vib_tutorial.gui.jeffcott_view import BEARING_B, SHAFT  # noqa: E402
from vib_tutorial.view_models import jeffcott  # noqa: E402
from vib_tutorial.view_models import stability as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("stability_page")
    p = w.stability_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    return p


def trial(name: str) -> int:
    return [t.name for t in course.TRIALS].index(name)


def held_tap(page, rpm: float, settle: float = 6.0) -> None:
    page.set_speed.setValue(rpm)
    page.step(settle)
    page.tap()
    page.step(1.2)


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.run_button.text() == "Start"
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Rotor", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Stability", "Waterfall", "Theory"]
    assert 5 <= len(course.TRIALS) <= 8
    assert page.trials.after_play
    assert page.live.trip == course.TRIP and page.live.waterfall is not None


def test_taps_at_held_speeds_land_on_the_theorys_curve(page):
    page.load_trial(trial("Internal damping"))
    for rpm in (1000.0, 2000.0):
        held_tap(page, rpm)
    rpm, zeta = page.points.getData()
    assert list(rpm) == pytest.approx([1000.0, 2000.0]) and list(zeta) == pytest.approx([0.075, 0.025], abs=1e-3)
    assert not page.modes and not page.onset_lines
    page.show_theory.setChecked(True)
    assert page.modes and page.onset_lines[0].value() == pytest.approx(2526, abs=2)
    assert "2526 rpm" in page.stability_note.text()
    page.clear_points()
    assert page.points.getData()[0].size == 0


def test_a_tap_while_the_speed_ramps_lands_nothing(page):
    page.load_trial(trial("Internal damping"))
    page.step(2.0)  # still running up to 2000 rpm
    page.tap()
    page.step(1.2)
    assert not page.live.decays


def test_a_box_changes_the_rotor_as_it_runs_and_old_points_go_pale(page):
    page.load_trial(trial("Internal damping"))
    held_tap(page, 1000.0)
    page.element.setCurrentIndex(1)  # the shaft
    assert page.box_labels[1].text().startswith("Internal damping")
    page.boxes[1].setValue(100.0)
    assert page.system.internal_damping == 100.0 and page.live.edits
    page.step(1.0)
    held_tap(page, 1000.0, 1.0)
    sv = view.stability(page.live, 4000.0, False)
    assert sv.stale.tolist() == [True, False] and sv.zeta[1] > sv.zeta[0]
    assert page.practice_state().system() == page.system  # Defaults would put this rotor back


def test_the_drawing_picks_the_parts(page):
    page._on_picked(SHAFT)
    assert page.element.currentText() == "Shaft"
    page._on_picked(BEARING_B)
    assert page.element.currentText() == "Bearings"


def test_a_seal_trial_shows_the_seals_boxes_and_the_cross_coupled_push(page):
    page.load_trial(trial("Pushed along its whirl"))
    assert page.element.currentText() == "Seal"
    assert page.boxes[2].value() == pytest.approx(2.0)  # kN/m
    page.step(2.0)
    assert "cross" in [a.name for a in jeffcott.free_body(page.live).arrows]
    page.boxes[2].setValue(3.0)
    assert page.system.seal is not None and page.system.seal.kxy == pytest.approx(3000.0)


def test_past_its_onset_it_trips_and_start_runs_it_again_from_rest(page):
    page.load_trial(trial("A seal's swirl"))
    held_tap(page, 1000.0, 6.0)  # a point to keep
    page.set_speed.setValue(4000.0)
    page.step(60.0)  # stops at the trip
    assert page.live.tripped and not page.running and page.run_button.text() == "Start"
    assert page.readout.text().startswith("Tripped at")
    assert page.scrub.shown
    page.run_button.click()  # Start: from rest, the points kept
    assert page.running and not page.live.tripped and page.live.t == 0.0
    assert len(page.live.decays) == 1


def test_another_rotor_with_a_ring_offers_the_ring(page):
    page.preset.setCurrentIndex(course.PRESETS.index(course.FULL_RUB))
    names = [page.element.itemText(i) for i in range(page.element.count())]
    assert names == list(view.ELEMENTS)
    page.element.setCurrentIndex(4)
    assert page.box_labels[0].text() == "Clearance:" and page.boxes[0].value() == pytest.approx(30.0)
    page.preset.setCurrentIndex(course.PRESETS.index(course.CLASSIC))
    assert page.element.count() == len(view.ELEMENTS) - 1 and page.element.currentIndex() == 0


def test_an_oil_film_has_no_bearing_boxes(page):
    page.load_trial(trial("Oil whirl, then whip"))
    page.element.setCurrentIndex(2)
    assert not any(page.form.isRowVisible(b) for b in page.boxes)
    assert "journal bearings" in page.info.text()


def test_the_waterfall_stacks_the_runs_spectra(page):
    page.load_trial(trial("Full rub"))
    assert page.tabs.currentIndex() == course.TAB_WATERFALL
    page.step(8.0)
    shown = [line for line in page.lines if line.isVisible()]
    assert len(shown) >= 10
    x, _ = page.one_x.getData()
    assert x[-1] * 60 == pytest.approx(page.live.rpm, abs=200)  # its block's middle, the speed ramping on
    assert "backward" in page.waterfall_note.text()
    page.log_scale.setChecked(False)
    assert page.practice_state().log is False


def test_a_problem_sets_the_page_up(page):
    setup = {"preset": course.SWIRL, "cx": 200.0}
    page.load_setup(setup)
    assert page.running and page.preset.currentText() == course.SWIRL
    assert page.system.bearing_a.cx == 200.0
    page.step(0.5)
    assert np.isfinite(page.live.last()).all()
