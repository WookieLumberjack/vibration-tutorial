"""Numerical integration (#478 Phase 4), live: the page opens at rest on its oscillator, two schemes step it beside
the true motion (the strobe), dragging the step lands the spectral plots' points, a run past its limit blows up and
a pluck starts it again, a live change of k keeps Δt in seconds, the schemes are picked as it runs, and predictions
come after play."""

from __future__ import annotations

import math
import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.integration import Scheme, spectral  # noqa: E402
from vib_tutorial.course import integration_trials  # noqa: E402
from vib_tutorial.gui import integration  # noqa: E402
from vib_tutorial.view_models import integration as view  # noqa: E402
from vib_tutorial.view_models.live_integration import period  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("integration_page")
    p = w.integration_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    for body in p.bodies:
        body.grab()  # laid out: the masses and their grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(integration_trials.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_on_its_oscillator_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.live.x == pytest.approx(0.01)
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Oscillator", "Force", "Stepping", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Spectral radius", "Period error", "Numerical damping", "Theory"]
    assert page.practice_state() == view.IntegrationTrial("", "")
    assert 5 <= len(integration_trials.TRIALS) <= 8
    assert page.alpha.isHidden()  # no HHT-α picked
    assert "A: Central difference" in page.captions[0].text()


def test_each_mass_jumps_once_a_step_and_waits_for_the_next(page):
    page._run(True)
    page.step(0.5)
    h = page.live.h
    b = page.live.steps[0]
    assert b.size == int(0.5 / h) and page.live.record.size > 5 * b.size  # the truth sampled far finer
    tv = view.time_view(page.live)
    assert [item.xData.size for item in page.dots] == [d.t.size for d in tv.dots]
    run = page.live.runs[0]
    x, wait = float(run.x[0]), run.t + h - page.live.t
    page.step(0.5 * wait)  # less than the rest of this step: the mass waits
    assert float(run.x[0]) == x and page.live.x != pytest.approx(x)
    page.step(wait)
    assert float(run.x[0]) != x


def test_dragging_the_step_lands_a_point_at_each_dt(page, app):
    page.load_trial(trial("Ten steps"))
    page.step(1.5)
    assert {round(p.ratio, 6) for p in page.recorder.points} == {0.1}
    panel = page.panels[page.tabs.currentIndex()]
    line = panel.step
    assert line.data_value() == pytest.approx(0.1)
    page._on_step_dragged(0.2)  # as the line's drag does
    assert page.per_period.value() == pytest.approx(5.0) and page.live.h == pytest.approx(period(page.live.model) / 5)
    page.step(2.5)
    central = sorted((p.ratio, p.measured.period_error) for p in page.recorder.points if p.scheme is Scheme.CENTRAL)
    assert [r for r, _ in central] == pytest.approx([0.1, 0.2])
    assert central[1][1] == pytest.approx(spectral(Scheme.CENTRAL, 2 * math.pi * 0.2).period_error, rel=1e-3)
    assert panel.points[0].xData.size == 2
    assert panel.curves[0].xData is None or panel.curves[0].xData.size == 0  # no theory until asked
    panel.theory.setChecked(True)
    app.processEvents()
    assert page.practice_state().theory and all(p.theory.isChecked() for p in page.panels)
    assert panel.curves[0].xData.size > 100


def test_past_its_limit_a_run_blows_up_and_a_pluck_starts_it_again(page, app):
    page.load_trial(trial("Central difference's limit"))
    page.step(1.5)
    assert page.live.runs[0] is None and "blew up" in page.captions[0].text()
    assert page.bodies[0].block.isVisible() is False and page.bodies[1].block.isVisible()
    body = page.bodies[1]
    at = body.body_point()
    drag(body, at, at + QtCore.QPointF(0.15, 0.0), app)
    assert page.live.runs[0] is not None and page.live.blew_at[0] is None and page.running
    page.step(0.1)
    assert page.bodies[0].block.isVisible() and "blew up" not in page.captions[0].text()


def test_a_stiffer_spring_keeps_the_step_in_seconds(page):
    page._run(True)
    page.step(0.3)
    h = page.live.h
    page.stiffness.setValue(1600.0)  # twice the frequency: half the steps a period
    assert page.live.h == h and page.per_period.value() == pytest.approx(5.0)
    assert page.live.edits and page.practice_state().step() == pytest.approx(h, rel=1e-3)


def test_the_grips_change_m_k_and_c_as_it_runs(page, app):
    page._run(True)
    page.step(0.2)
    body = page.bodies[0]
    for name, box in (("mass", page.mass), ("stiffness", page.stiffness), ("damping", page.damping)):
        before = box.value()
        at = body.press_point(name)
        drag(body, at, at + QtCore.QPointF(0.0, 0.4), app)
        assert box.value() != before, name
    assert page.live.model == page.practice_state().model() and page.running


def test_a_scheme_picked_as_it_runs_starts_from_the_truth(page):
    page._run(True)
    page.step(0.4)
    page.scheme_b.setCurrentIndex(list(integration.SCHEMES).index(Scheme.HHT))
    assert page.live.schemes == (Scheme.CENTRAL, Scheme.HHT) and not page.alpha.isHidden()
    assert page.live.run_x(1) == pytest.approx(page.live.true_state(page.live.t)[0, :1])
    page.alpha.setValue(-0.3)
    assert page.live.alpha == -0.3 and page.practice_state().scheme_b is Scheme.HHT


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Ten steps"))
    page.damping.setValue(0.5)  # the reader handles it ...
    page.step(integration.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("One step")
    box.combo.pick(integration_trials.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_reset_goes_back_to_the_trials_start(page, main_window):
    page.load_trial(trial("The exact update"))
    page.step(0.5)
    page.reset()
    assert not page.running and page.live.t == 0 and page.live.x == 0 and page.recorder.points == []
    page.load_trial(trial("Ten steps"))
    page.step(1.5)
    page.reset()
    assert page.live.x == pytest.approx(0.01) and page.recorder.points  # the points kept
