"""Test planning (#478 Phase 5), live: the chain running under its operating force, the ODS built as it runs. It
opens at rest on the Simulation page's chain; a trial sets it going; a click on a mass's sensor spot places the
sensors by hand; the handles change m, k and c as it runs (this page's chain only); the operating point changes the
drive live; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.test_planning import Method  # noqa: E402
from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import test_planning as page_module  # noqa: E402
from vib_tutorial.view_models import planning as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("planning_page")
    p = w.planning_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the chain, its handles and its sensor spots have their places
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def click(view_, at, app) -> None:
    drag(view_, at, at, app)


def test_it_opens_at_rest_on_the_chain_it_follows_with_things_to_try_after_the_controls(page, main_window):
    assert not page.running and page.live.t == 0 and not page.live.z.any()
    assert page.live.system.n == main_window.sim_page.sim.system.n
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The sensors", "The operating point", "The picked element", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Placement", "ODS", "Theory"]
    s = page.practice_state()
    assert (s.method, s.force, s.reference) == (Method.EFI, 3, 3)
    assert "Waiting for a whole period" in page.readout.text()


def test_a_trial_runs_and_the_ods_settles(page):
    page.load_trial(trial("An ODS at mode 2"))
    assert page.running and page.live.system.n == 8 and page.tabs.currentIndex() == view.TAB_ODS
    page.step(3.0)
    assert "Building" in page.readout.text()
    page.step(200.0)
    assert page.readout.text().startswith("Settled.") and "MAC 0.999 with mode 2" in page.readout.text()
    assert page.spectrum_dots.xData is not None and len(page.spectrum_dots.xData) == 8


def test_a_click_on_a_sensor_spot_places_the_sensors_by_hand(page, app):
    page.load_trial(trial("Three sensors"))
    page.step(1.0)
    assert page.plan.sensors == (1, 4, 7)
    click(page.chain_view, page.chain_view.sensor_spot(0), app)
    assert page.plan.sensors == (0, 1, 4, 7) and page.plan.method is Method.HAND
    assert page.method.currentIndex() == view.METHODS.index(Method.HAND) and not page.count.isEnabled()
    click(page.chain_view, page.chain_view.sensor_spot(4), app)
    assert page.plan.sensors == (0, 1, 7) and page.practice_state().hand == (0, 1, 7)
    assert "Fisher information" in page.summary.text()


def test_the_handles_change_the_chain_as_it_runs_and_not_the_simulation_pages(page, app, main_window):
    page.load_trial(trial("Between two modes"))
    page.step(5.0)
    sim = main_window.sim_page.sim.system
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        page.step(0.5)
        before = box.value()
        edits = len(page.live.edits)
        at = page.chain_view.spot(name, 2)
        drag(page.chain_view, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 2 and box.value() > before, name
        assert len(page.live.edits) > edits
    assert page.live.system.masses[2] == page.element_m.value() and not page.readout.text().startswith("Settled")
    assert main_window.sim_page.sim.system is sim


def test_the_operating_point_changes_the_drive_live(page):
    page.load_trial(trial("Between two modes"))
    page.step(5.0)
    page.at_mode.setCurrentIndex(2)
    assert page.live.drive.freq == pytest.approx(2.755, abs=5e-4) and page.live.edits
    page.force.setValue(4)
    page.reference.setValue(1)
    assert page.live.drive.mass == 3 and page.live.reference == 0
    page.step(100.0)
    assert "force on mass 4" in page.readout.text() and "The reference, mass 1" in page.readout.text()
    page.count.setValue(2)
    page.tabs.setCurrentIndex(view.TAB_PLACEMENT)  # drawn when it shows
    assert "needs a sensor per target" in page.summary.text()


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("Between two modes"))
    page.element_m.setValue(1.5)
    page.step(page.PLAYED_AFTER + 1.0)
    box = page.trials
    assert box.played
    asked = trial("Sensors bunched")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.plan.sensors == (0, 1, 2)


def test_reset_defaults_and_a_new_chain(page, main_window):
    page.load_trial(trial("Move the force"))
    page.step(5.0)
    page.reset()
    assert page.live.t == 0 and not page.running
    main_window.restore_defaults()
    assert page.trials.combo.chosen() is None and page.practice_state().method is Method.EFI
    main_window.sim_page.params.dof.setValue(5)
    assert page.live.n == 5 and page.element.count() == 5 and page.force.maximum() == 5 and not page.running
