"""Duffing & Mathieu, rebuilt live (#478): the mass runs as it's handled (a pluck, the grips, the boxes mid-run with
its momentum kept), the response is built by dwelling and sweeping, the Ince–Strutt chart point by point, the forces
are drawn beside it, and predictions come after play."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

from vib_tutorial.course.duffing_trials import TRIALS, UPPER_MM
from vib_tutorial.view_models import duffing as view
from vib_tutorial.view_models.live_duffing import FREE, PUMP

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("duffing_page")
    p = w.duffing_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.body.grab()  # laid out: its grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x, _ = item.getData()
    return 0 if x is None else len(x)


def test_it_opens_at_rest_with_things_to_try_after_its_boxes(page):
    assert not page.running and page.live.t == 0 and page.live.x == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Oscillator", "What acts on it", "Things to try"]
    assert page.tabs.count() == 4 and page.tabs.tabText(0) == "Response"
    assert page.force.isVisible() and not page.pump.isVisible()  # driven: F, not μ
    page.mode.setCurrentIndex(view.MODES.index(PUMP))
    assert page.pump.isVisible() and not page.force.isVisible() and page.live.excitation.mode == PUMP
    page.mode.setCurrentIndex(view.MODES.index(FREE))
    assert not page.sweep.isEnabled()


def test_a_held_frequency_lands_both_branches(page):
    page.load_trial(trial("Two stable"))  # a hand puts it on the upper branch at 4 Hz
    assert page.running
    page.step(40.0)
    assert [round(1e3 * p.amplitude, 1) for p in page.dwell.points] == [UPPER_MM]
    page.reset()
    page.run_button.click()  # from rest: the lower branch
    page.step(40.0)
    assert sorted(round(1e3 * p.amplitude, 1) for p in page.dwell.points) == [8.8, UPPER_MM]
    assert points(page.points_item) == 2 and "landed" in page.readout.text()


def test_a_sweep_lands_its_cycles_by_leg_and_the_frequency_follows(page):
    page.load_trial(trial("Hardening"))
    assert page.live.sweeping and page.sweep.currentText() == "Up, then down"
    page.step(130.0)
    assert points(page.up_item) > 100 and page.freq.value() == pytest.approx(page.live.freq_hz, abs=1e-3)
    page.step(120.0)
    assert points(page.down_item) > 100 and not page.live.sweeping and page.sweep.currentText() == "Hold"
    assert "Measured: the jump at" in page.readout.text()
    page.theory.setChecked(True)
    assert page.stable_item.isVisible() and points(page.stable_item) and points(page.jump_item)
    page.freq.setValue(4.0)  # typed: held there
    assert not page.live.sweeping and page.live.freq_hz == 4.0


def test_a_pluck_lands_the_backbone(page, app):
    page.mode.setCurrentIndex(view.MODES.index(FREE))
    body = page.body
    at = body.body_point()
    drag(body, at, at + type(at)(0.3, 0.0), app)  # the mass pulled out and let go
    assert page.running and page.live.held is None and page.live.x > 0.01
    assert page.live.released > 0  # the hand's work, booked
    page.step(5.0)
    assert points(page.bone_item) > 5 and "swings since the pluck" in page.response_note.text()
    page.theory.setChecked(True)  # nothing drives it: the backbone still reaches past the swings
    _, a = page.backbone_item.getData()
    assert np.nanmax(a) > page.bone_item.getData()[1].max()


def test_the_grips_and_boxes_change_it_as_it_runs(page, app):
    page.load_trial(trial("Two stable"))
    page.step(1.0)
    body, t = page.body, page.live.t
    for name, box in (("mass", page.mass), ("stiffness", page.stiffness)):
        before = box.value()
        at = body.press_point(name)
        drag(body, at, at + type(at)(0.0, 0.3), app)
        assert box.value() == pytest.approx(view.GRIPS[name].dragged(before, 0.3), rel=0.05), name
    assert page.live.params.mass == page.mass.value() and page.live.t == t and page.running
    v = page.live.v
    page.cubic.setValue(-2e4)  # the spring softened mid-run: the motion carries on
    assert page.live.v == v and page.live.params.cubic == -2e4 and page.live.edits[-1] == t
    assert page.live.spring_work != 0


def test_the_forces_beside_it_add_up(page):
    page.load_trial(trial("Pump a hardening"))
    page.step(15.0)
    body = page.forces._body
    assert [a.name for a in body.arrows] == ["spring", "cubic", "pump", "damper", "drive"]
    assert body.net.value == pytest.approx(sum(a.value for a in body.arrows))


def test_a_pump_from_rest_lands_its_ince_strutt_point(page, app):
    page.load_trial(trial("Pump a linear"))
    assert page.tabs.currentIndex() == view.TAB_CHART and page.running
    page.step(30.0)
    assert page.live.escaped and "grew without bound" in page.readout.text()
    assert len(page.pumped) == 1 and page.pumped[0].grows and points(page.grew_item) == 1
    page.theory.setChecked(True)
    page.chart_worker.wait()
    app.processEvents()
    assert page.chart_image.isVisible() and page._chart_zeta == pytest.approx(0.025)


def test_chaos_lands_no_point(page):
    page.load_trial(trial("Chaos"))
    assert page.tabs.currentIndex() == view.TAB_PHASE
    page.step(60.0)
    assert not page.dwell.points and points(page.section_item) > 40


def test_predictions_come_after_play(page):
    box = page.trials
    asked = trial("Pluck")
    box.combo.pick(TRIALS[asked].name)  # before any play: it runs at once
    assert box.asking is None and page.running
    page.load_trial(trial("Two stable"))
    page.damping.setValue(1.2)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    unasked = trial("Pump a hardening")
    box.combo.pick(TRIALS[unasked].name)
    assert box.asking == unasked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None
