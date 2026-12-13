"""Fatigue (#478 Phase 5), live: a bracket on a randomly shaken base, its root's stress counted by rainflow as it
runs. It opens at rest; Start runs; a trial runs at once; the bracket changes as it runs, in the boxes and by its
grips; the tabs build from the run; the scrub shows the bracket as it was; predictions come after play; and
Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import fatigue as page_module  # noqa: E402
from vib_tutorial.view_models import fatigue as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("fatigue_page")
    p = w.fatigue_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the grips have their places
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The shaking", "The bracket", "Things to try", "Challenge"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Rainflow", "Ranges", "Damage", "Theory"]
    s = page.practice_state()
    assert (s.level, s.arm, s.payload, s.k_arm, s.k_mount, s.zeta, s.b) == (0.02, 2.0, 1.0, 400.0, 40.0, 2.0, 3.0)
    assert page.readout.text().startswith("Counting from the last change")


def test_start_runs_and_the_tabs_build(page):
    page.run_button.click()
    assert page.running
    page.step(5.0)
    assert page.live.t == pytest.approx(5.0, abs=0.01)
    assert page.readout.text().startswith("Over the last") and "cycles counted" in page.readout.text()
    assert page.damage_item.xData is not None and "an hour" in page.damage_note.text()
    page.tabs.setCurrentIndex(view.TAB_RANGES)
    assert page.counted_item.xData is not None and "cycles counted" in page.ranges_note.text()
    page.tabs.setCurrentIndex(view.TAB_RAINFLOW)
    page.step(0.05)
    assert page.rf_path.xData is not None and "reversals read" in page.rf_note.text()


def test_the_grips_and_the_boxes_change_it_as_it_runs(page, app):
    page.load_trial(trial("A bracket on a shaken base"))
    page.step(1.0)
    for (name, i), box in (
        (("mass", 1), page.payload),
        (("stiffness", 1), page.k_mount),
        (("damping", 0), page.zeta),
    ):
        before = box.value()
        at = page.chain_view.spot(name, i)
        drag(page.chain_view, at, at + QtCore.QPointF(0.0, 0.15), app)  # up: heavier, stiffer, more damping
        assert box.value() > 1.3 * before, name
    b = page.live.bracket
    assert b.payload == pytest.approx(page.payload.value())
    assert b.k_mount == pytest.approx(1e3 * page.k_mount.value())
    assert b.zeta == pytest.approx(page.zeta.value() / 100)
    assert page.live.edits and page.live.t > 0  # it ran on through them
    page.step(0.5)
    assert 0 < page.live.counted_for() < 1.0  # counting from the last change
    page.b.setValue(5.0)  # another curve: the count carries on
    assert page.live.curve.b == 5.0 and page.live.counted_for() > 0.4


def test_the_scrub_shows_the_bracket_as_it_was(page):
    page.load_trial(trial("A bracket on a shaken base"))
    page.step(1.0)
    page.run_button.click()  # Pause
    assert not page.running and page.scrub.shown
    t = page.live.t - 0.1
    page.scrub.scrubbed.emit(t)
    assert "paused at" in page.clock.text()


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("A bracket on a shaken base"))
    page.level.setValue(0.03)
    page.step(page.PLAYED_AFTER + 0.5)
    box = page.trials
    assert box.played
    asked = trial("A stiff mount")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.bracket.k_mount == pytest.approx(4e6)


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Twice the RMS"))
    page.step(1.0)
    page.reset()
    assert page.live.t == 0 and not page.running and page.live.cycles() == 0
    main_window.restore_defaults()
    s = page.practice_state()
    assert page.trials.combo.chosen() is None and (s.level, s.k_mount) == (0.02, 40.0)
