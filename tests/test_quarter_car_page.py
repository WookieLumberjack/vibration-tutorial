"""Quarter-car (#478 Phase 5), live: a car driven over a road laid as it goes. It opens at rest; Start drives; a
trial drives at once; the car changes as it drives, in the boxes and by its grips; Half car swaps the body; a bump
is laid ahead; the PSD builds; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import quarter_car as page_module  # noqa: E402
from vib_tutorial.view_models import quarter_car as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("quarter_car_page")
    p = w.quarter_car_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.car_view.grab()  # laid out: the grips have their places
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The road", "The car", "Things to try", "Challenge"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["PSDs", "Trade-off", "Half car", "Theory"]
    s = page.practice_state()
    assert (s.grade, s.kmh, s.sprung, s.spring, s.damper, s.half) == ("C", 72.0, 300.0, 20.0, 1500.0, False)
    assert page.readout.text().startswith("Counting from the last change")


def test_start_drives_and_the_psd_builds(page):
    page.run_button.click()
    assert page.running
    page.step(12.0)
    assert page.live.t == pytest.approx(12.0, abs=0.01)
    assert page.readout.text().startswith("Over the last") and "RMS" in page.readout.text()
    assert page.built_item.xData is not None and "blocks averaged" in page.psd_note.text()
    page.theory.setChecked(True)
    assert page.exact_item.xData is not None and "exact PSD's area" in page.psd_note.text()


def test_the_grips_and_the_boxes_change_it_as_it_drives(page, app):
    page.load_trial(trial("A car on an average road"))
    page.step(2.0)
    for name, box in (("sprung", page.sprung), ("spring", page.spring), ("damper", page.damper)):
        before = box.value()
        at = page.car_view.press_point(name)
        drag(page.car_view, at, at + type(at)(0.0, 0.3), app)  # up: heavier, stiffer
        assert box.value() > 1.3 * before, name
    assert page.live.car.sprung == pytest.approx(page.sprung.value())
    assert page.live.car.spring == pytest.approx(1e3 * page.spring.value())
    assert page.live.car.damper == pytest.approx(page.damper.value())
    assert page.live.edits and page.live.t > 0  # it drove on through them
    page.tyre.setValue(300.0)
    assert page.live.car.tyre == pytest.approx(300e3)


def test_half_car_a_bump_and_the_tabs(page):
    page.load_trial(trial("Half a car"))
    assert page.running and page.live.n == 4 and page.tabs.currentIndex() == view.TAB_HALF
    page.step(3.0)
    assert "body pitches" in page.half_note.text() and page.rear_trace.xData is not None
    page.index.setValue(1.4)
    assert page.live.half is not None and page.live.half.index == pytest.approx(1.4)
    page.half.setChecked(False)
    assert page.live.n == 2 and page.live.half is None
    page.bump_button.click()
    page.step(1.0)
    page.tabs.setCurrentIndex(view.TAB_TRADE)
    assert "comfort is best at" in page.trade_note.text()


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("A car on an average road"))
    page.kmh.setValue(90.0)
    page.step(page.PLAYED_AFTER + 0.5)
    box = page.trials
    assert box.played
    asked = trial("A heavier wheel")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.car.unsprung == pytest.approx(60.0)


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Rougher and faster"))
    page.step(1.0)
    page.reset()
    assert page.live.t == 0 and not page.running
    main_window.restore_defaults()
    s = page.practice_state()
    assert page.trials.combo.chosen() is None and (s.grade, s.kmh, s.half) == ("C", 72.0, False)
