"""Machinery diagnostics, rebuilt live (#478 Phase 5): one machine run as it's watched: a trial loaded and run, a
fault switched on as it runs (the change marked, the spectra from it), the casing knocked on the drawing, the
envelope's band dragged, a run-up building its maps, a shaft fault carried on, a trip and Start from rest, a spec
problem, and predictions after play."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")
QtTest = pytest.importorskip("PySide6.QtTest")

from vib_tutorial.core.diagnostics import BearingFault, GearFault  # noqa: E402
from vib_tutorial.course import diagnostics_trials as course  # noqa: E402
from vib_tutorial.view_models import diagnostics as view  # noqa: E402
from vib_tutorial.view_models.live_machine import ShaftFault  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("diagnostics_page")
    p = w.diagnostics_page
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
    assert [b.title() for b in boxes] == ["Machine", "Run-up", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Run-up", "Gear && bearing", "Shaft", "Theory"]
    assert page.trials.after_play and page.live.trip == course.TRIP


def test_a_trial_runs_and_the_tab_reads_its_defect(page):
    page.load_trial(trial("Outer race defect"))
    assert page.running and page.tabs.currentIndex() == course.TAB_GEAR
    page.step(5.0)
    x, _y = page.env_item.getData()
    assert x is not None and x.size and x.max() <= view.ENVELOPE_TOP_HZ
    assert page.defect_lines[0].isVisible() and page.defect_lines[0].value() == pytest.approx(107.36, abs=0.01)
    assert "BPFO" in page.gear_note.text() and page.band_region.getRegion() == pytest.approx((2550.0, 3450.0))
    t, _a = page.strip_item.getData()
    assert t[-1] - t[0] == pytest.approx(view.STRIP_S, abs=1e-3)


def test_a_fault_switched_on_as_it_runs_is_marked_and_read_from_the_change(page):
    page.load_trial(trial("A healthy gearbox"))
    page.step(2.0)
    page.gear.setCurrentIndex(course.GEAR_FAULTS.index(GearFault.ECCENTRIC))
    assert page.live.casing.gear is GearFault.ECCENTRIC and page.live.edits == [page.live.t]
    assert page.live.changed_at == page.live.t
    assert page.live.sim.t > 0 and page.live.rpm == pytest.approx(1797.0)  # the run carries on
    page.view_box.setCurrentIndex(course.VIEW_MESH)
    assert page.gear_note.text().startswith("Filling")
    page.step(1.0)
    f, a = page.side_dots.getData()
    assert f.size == 13 and min(10 ** a[5], 10 ** a[7]) > 0.05  # sidebands at ± 1X (a log axis)
    page.view_box.setCurrentIndex(course.VIEW_CEPSTRUM)
    assert page.cep_plot.isVisibleTo(page) and not page.spec_plot.isVisibleTo(page)


def test_pressing_the_casing_knocks_it(page, app):
    page.load_trial(trial("A healthy gearbox"))
    page.step(1.0)
    vb = page.view.getPlotItem().getViewBox()
    at = page.view.mapFromScene(vb.mapViewToScene(QtCore.QPointF(-1.0, -1.0)))  # inside the casing
    QtTest.QTest.mouseClick(page.view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=at)
    assert page.live.knocks == [page.live.t] and page.live.edits[-1] == page.live.t
    assert view.body(page.live).knock == 1.0
    page.knock_button.click()
    assert len(page.live.knocks) == 2


def test_the_band_boxes_and_the_dragged_band_are_one(page):
    page.load_trial(trial("Outer race defect"))
    page.low.setValue(1000.0)
    assert page.band_region.getRegion()[0] == pytest.approx(1000.0)
    page.band_region.setRegion((2000.0, 2600.0))  # as a drag ends
    page._on_band_dragged()
    s = page.practice_state()
    assert (s.low, s.high) == (2000.0, 2600.0) and (page.low.value(), page.high.value()) == (2000.0, 2600.0)


def test_run_up_builds_the_maps_and_tracks(page):
    page.load_trial(trial("A run-up through a resonance"))
    assert page.tabs.currentIndex() == course.TAB_RUNUP and page.live.queued == (4200.0, 20.0)
    page.step(8.0)
    assert page.live.queued is None and page.rpm.value() == 4200.0  # the box heads where the run-up does
    for bar, image in zip(page.map_bars, (page.freq_image, page.order_image)):
        assert bar.levels() == (-view.MAP_DB, 0.0) and tuple(image.getLevels()) == (-view.MAP_DB, 0.0)
        assert float(image.image.max()) == 0.0  # the peak at the top of the bar
    rpm, _one = page.tracks[0].getData()
    assert rpm.size and rpm.max() > 1500.0 and page.now_lines[0].value() == pytest.approx(page.live.rpm)
    page.run_to.setValue(1000.0)
    page.run_s.setValue(5.0)
    page.run_up_button.click()
    assert page.live.set_rpm == pytest.approx(1000.0) and page.rpm.value() == 1000.0
    assert page.live.run_record().t.size == 0  # a new run-up's record


def test_a_shaft_fault_changed_as_it_runs_carries_the_motion_on(page):
    page.load_trial(trial("A healthy gearbox"))
    page.step(1.0)
    before = page.live.sim.state.copy()
    page.shaft.setCurrentIndex(course.SHAFT_FAULTS.index(ShaftFault.MORTON))
    assert page.live.fault is ShaftFault.MORTON and page.live.system.morton is not None
    assert page.live.sim.state == pytest.approx(before) and page.live.edits
    page.tabs.setCurrentIndex(course.TAB_SHAFT)
    page.step(1.0)
    x, _y = page.orbit_item.getData()
    assert x.size and np.isfinite(x).all() and "1X at the disk" in page.shaft_note.text()


def test_a_trip_stops_it_and_start_runs_it_again_from_rest(page):
    page.load_trial(trial("Newkirk, then Morton"))
    page.step(30.0)
    assert page.live.tripped and not page.running and page.readout.text().startswith("Tripped")
    page.run_button.click()
    assert page.running and not page.live.tripped and page.live.t == 0.0


def test_predictions_come_after_play(page):
    page.load_trial(trial("A healthy gearbox"))
    assert not page.trials.played
    page.noise.setValue(0.5)
    page.step(2.5)
    assert page.trials.played


def test_a_spec_problem_sets_the_page_up(page):
    q = next(p for p in course.PROBLEMS if p.key == "band-spec").question(0)
    assert q.setup is not None
    page.load_setup(q.setup)
    assert page.running and q.goal is not None and page.live.casing.bearing_fault is BearingFault.OUTER
    assert not all(r.met for r in q.goal(page.practice_state()))
    page.load_setup(q.design or {})
    assert all(r.met for r in q.goal(page.practice_state()))
    page.step(0.5)
    assert np.isfinite(page.live.last()).all()
