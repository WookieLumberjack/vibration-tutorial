"""Shock and earthquakes (#478 Phase 5), live: a shot fired on a shaking table under a row of oscillators and a
building. It opens at rest, nothing fired; Start or Fire fires the shot; a trial fires it at once; the row's mount,
its Q, the building's floors and bearings change as it runs; a floor's handle changes its story's stiffness; a
click picks a reed; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import shock as page_module  # noqa: E402
from vib_tutorial.view_models import shock as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("shock_page")
    p = w.shock_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.table_view.grab()  # laid out: the table and its handles have their places
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.live.rec is None
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The shot", "The row", "The building", "Things to try", "Challenge"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Spectrum", "Building", "Design", "Theory"]
    s = page.practice_state()
    assert (s.shape.value, s.peak, s.duration, s.q, s.mount) == ("Half-sine", 10.0, 100.0, 10.0, 0)
    assert page.readout.text().startswith("Waiting for a shot")


def test_start_fires_the_shot_and_the_spectrum_builds(page):
    page.run_button.click()
    assert page.running and page.live.rec is not None
    page.step(0.05)
    assert page.readout.text().startswith("The shot is on the table")
    page.step(0.6)
    assert page.readout.text().startswith("Every peak reached") and "1.65 ×" in page.readout.text()
    assert len(page.dots_reached.xData) == 12 and page.srs_item.xData is not None


def test_handling_it_as_it_runs(page, app):
    page.load_trial(trial("Half-sine"))
    page.step(0.3)
    page.mount.setCurrentIndex(4)  # onto the last floor
    assert page.live.mount == 3 and page.live.edits
    page.q.setValue(25.0)
    assert page.live.zeta == pytest.approx(0.02)
    page.bearings.setChecked(True)
    assert page.live.n == 5
    page.bearings.setChecked(False)
    k = page.live.building.stiffness[1]
    at = page.table_view.spot("floor", 1)
    drag(page.table_view, at, at + type(at)(0.4, 0.0), app)  # floor 2 to the right: its story stiffer
    assert page.live.building.stiffness[1] > 1.5 * k and page.system.stiffness[1] == page.live.building.stiffness[1]
    tip = page.table_view.spot("reed", 9)
    drag(page.table_view, tip, tip, app)
    assert page.state.picked == 9
    page.fire_button.click()
    assert page.live.t - page.live.changed_at == pytest.approx(0.0)


def test_an_earthquake_and_the_tabs(page):
    page.load_trial(trial("Base isolation"))
    assert page.running and page.input.currentText() == "Earthquake" and not page.peak.isEnabled()
    assert page.tabs.currentIndex() == view.TAB_BUILDING and page.live.n == 6
    page.step(25.0)
    assert "The run's" in page.building_note.text() and len(page.shear_bars.opts["height"]) == 6
    page.tabs.setCurrentIndex(view.TAB_DESIGN)
    assert "By CQC" in page.design_note.text()
    page.tabs.setCurrentIndex(view.TAB_SPECTRUM)
    page.tripartite.setChecked(True)
    assert "Δv" in page.spectrum_note.text()


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.live.rec is not None and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("Half-sine"))
    page.q.setValue(20.0)
    page.step(page.PLAYED_AFTER + 0.5)
    box = page.trials
    assert box.played
    asked = trial("Light damping")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.zeta == pytest.approx(0.01)


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("A component on the last mass"))
    page.step(1.0)
    page.reset()
    assert page.live.t == 0 and not page.running and page.live.rec is None
    main_window.restore_defaults()
    s = page.practice_state()
    assert page.trials.combo.chosen() is None and (s.mount, s.q, s.quake) == (0, 10.0, False)
