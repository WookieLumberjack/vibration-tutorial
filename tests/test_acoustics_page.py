"""Vibro-acoustics (#478 Phase 5), live: a panel in a wall, driven by a shaker or by sound, its σ, TL and loss
factors built point by point. It opens at rest; Start runs; a point lands once the start-up has died away and
its sound follows off the GUI thread; a sweep steps through the bands; the shaker is dragged on the panel; the
panel changes as it runs; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import vibroacoustics as page_module  # noqa: E402
from vib_tutorial.view_models import acoustics as view  # noqa: E402
from vib_tutorial.view_models.live_acoustics import Kind  # noqa: E402

LANDS = 160.0  # s of the page's clock: enough for a point to land (223 periods at two a second, and the fit's)


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("acoustics_page")
    p = w.acoustics_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The drive", "The panel, 600 × 400 mm", "Things to try", "Challenge"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Radiation", "Transmission", "SEA", "Theory"]
    s = page.practice_state()
    assert (s.kind, s.freq, s.thickness, s.material, s.loss) == (Kind.SHAKER, 500.0, 3.0, "Steel", 0.01)
    assert page.readout.text().startswith("Settling at 500 Hz") and not page.angle.isEnabled()


def test_a_point_lands_and_its_sound_follows(page):
    page.run_button.click()
    page.step(LANDS)
    live = page.live
    assert live.landed and len(live.recorder.points) == 1
    assert page.readout.text().startswith("Landed at 500 Hz")
    assert page.sigma_now.xData is not None and len(page.sigma_now.xData) == 1
    page.slicer.wait()
    assert page.field is not None and page.field[1] == 500.0
    assert page.slice_view.caption.textItem.toPlainText() == "The sound at 500 Hz"
    page.tabs.setCurrentIndex(view.TAB_SEA)
    assert len(page.in_item.xData) == 1 and "small leak" in page.sea_note.text()
    page.freq.setValue(800.0)  # a new frequency: measured again, the last point's sound kept meanwhile
    assert not live.landed and live.edits
    assert "the last point's" in page.slice_view.caption.textItem.toPlainText()
    page.step(LANDS)
    assert len(live.recorder.points) == 2


def test_the_shaker_dragged_and_the_panel_changed_as_it_runs(page):
    page.load_trial(trial("A shaker on a steel panel"))
    page.sweep_button.setChecked(False)  # the sweep stopped: the reader drives
    assert page.sweep is None
    page.step(1.0)
    page.panel_view.moved.emit(0.3, 0.2)  # the + dragged to the middle
    assert (page.at_x.value(), page.at_y.value()) == (0.5, 0.5)
    assert page.live.drive.at == (0.5, 0.5) and page.live.edits
    page.panel_view.moved.emit(-1.0, 9.0)  # off the panel: held in from the edges
    assert (page.at_x.value(), page.at_y.value()) == (view_edge := page_module.EDGE, 1 - view_edge)
    t = page.live.t
    page.thickness.setValue(4.0)  # thicker, as it runs: the run carries on
    assert page.live.panel.thickness == pytest.approx(0.004) and page.live.t == t
    page.kind.setCurrentIndex(1)  # sound: the angle on, the shaker's point off
    assert page.live.drive.kind is Kind.SOUND and page.angle.isEnabled() and not page.at_x.isEnabled()
    page.tabs.setCurrentIndex(view.TAB_TRANSMISSION)
    page.step(LANDS)
    assert len(page.tl_now.xData) == 1 and "TL =" in page.transmission_note.text()


def test_a_sweep_steps_through_the_bands(page):
    page.load_trial(trial("A shaker on a steel panel"))
    assert page.sweep is not None and page.freq.value() == pytest.approx(view.SWEEP[0], abs=0.05)
    page.step(3 * LANDS)
    landed = page.live.recorder.points
    assert len(landed) >= 2 and page.freq.value() > view.SWEEP[1] - 0.05
    assert [p.freq_hz for p in landed] == pytest.approx([round(f, 1) for f in view.SWEEP[: len(landed)]])
    page.freq.setValue(2000.0)  # the reader took the frequency over: the sweep stops
    assert page.sweep is None and not page.sweep_button.isChecked()
    page.clear_points()
    assert not page.live.recorder.points


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
            assert page.live.panel == view.panel(page.practice_state()), t.name
    page.load_trial(trial("A corner mode"))
    page.loss.setValue(0.02)
    page.step(page.PLAYED_AFTER + 0.5)
    box = page.trials
    assert box.played
    asked = trial("Coincidence at an angle")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.drive.angle == 60.0


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("A corner mode"))
    page.step(LANDS)
    assert page.live.recorder.points
    page.reset()
    assert page.live.t == 0 and not page.running and page.field is None
    assert page.live.recorder.points  # the points kept
    main_window.restore_defaults()
    s = page.practice_state()
    assert page.trials.combo.chosen() is None and (s.freq, s.at_x, s.kind) == (500.0, 0.35, Kind.SHAKER)
