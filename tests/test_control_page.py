"""Active control (#478 Phase 5), live: the chain running with its loop. It opens at rest on the Simulation page's
chain; a trial sets it going (and taps it); a click on a mass taps it, on a spot moves the sensor or the actuator;
the handles change m, k and c as it runs (this page's chain only); a tap's ring lands on the Damping tab, a dwell
on the Response tab; a pole dragged on the locus sets the gain; predictions come after play; Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import active_control as page_module  # noqa: E402
from vib_tutorial.view_models import active_control as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("active_control_page")
    p = w.active_control_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the chain, its handles and its spots have their places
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
    titles = [b.title() for b in boxes]
    assert titles[:4] == ["The loop", "The disturbance", "The picked element", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Damping", "Root locus", "Response", "Theory"]
    s = page.practice_state()
    assert (s.sensor, s.actuator, s.gain, s.kind) == (3, 3, 20.0, view.TAP)
    assert "Tap the chain" in page.damping_note.text()


def test_a_trial_runs_and_its_tap_lands_on_the_damping_tab(page):
    page.load_trial(trial("Velocity feedback"))
    assert page.running and page.live.tapped and page.tabs.currentIndex() == view.TAB_DAMPING
    page.step(6.0)
    assert len(page.landed.points) == 1 and page.landed.points[0].gain == 20.0
    assert len(page.damping_now.xData) == 4 and page.damping_curves[0].xData is not None
    assert "1 gain measured" in page.damping_note.text()
    page.gain.setValue(40.0)  # a change mid-run: the next tap lands at the new gain
    page.tap()
    page.step(6.0)
    assert sorted({p.gain for p in page.landed.points}) == [20.0, 40.0]


def test_a_click_taps_a_mass_and_the_spots_move_the_sensor_and_actuator(page, app):
    page.load_trial(trial("Velocity feedback"))
    page.step(8.0)
    v = page.chain_view
    v.grab()
    click(v, v.spot("sensor", 0), app)
    assert page.sensor.value() == 1 and page.live.control.sensor == 0
    click(v, v.spot("actuator", 1), app)
    assert page.actuator.value() == 2 and page.live.control.actuator == 1
    edits = len(page.live.edits)
    before = page.live.v[2]
    v.grab()
    click(v, _centre(v, 2), app)  # the mass's middle: a tap
    assert page.live.tapped and page.live.v[2] != before and page.element.currentIndex() == 2
    assert len(page.live.edits) >= edits


def _centre(v, i: int) -> QtCore.QPointF:
    return QtCore.QPointF(float(v._centers[i]), 0.0)


def test_the_handles_change_the_chain_as_it_runs_and_not_the_simulation_pages(page, app, main_window):
    page.load_trial(trial("Velocity feedback"))
    page.step(2.0)
    sim = main_window.sim_page.sim.system
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        page.step(0.5)
        before = box.value()
        edits = len(page.live.edits)
        at = page.chain_view.spot(name, 2)
        drag(page.chain_view, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 2 and box.value() > before, name
        assert len(page.live.edits) > edits
    assert page.live.system.masses[2] == page.element_m.value()
    assert main_window.sim_page.sim.system is sim


def test_a_dwell_lands_on_the_response_tab_and_a_sweep_steps_on(page):
    page.load_trial(trial("Active against"))
    assert page.tabs.currentIndex() == view.TAB_RESPONSE and page.live.tmd is not None and not page.on.isChecked()
    page.step(200.0)
    assert page.recorder.points and page.response_now.xData is not None
    assert [page.response_legend.items[i][1].text for i in range(len(page.response_legend.items))] == [
        "no control",
        "the absorber",
    ]
    page.sweep_button.setChecked(True)
    assert page.sweep is not None
    first = page.freq.value()
    page.step(120.0)
    assert page.sweep is not None and page.freq.value() != first  # it stepped on as points landed
    page.sweep_button.setChecked(False)
    assert page.sweep is None


def test_the_locus_follows_the_gain_and_the_trail(page):
    page.load_trial(trial("Velocity feedback"))
    page.tabs.setCurrentIndex(view.TAB_LOCUS)
    shown = [d for d in page.locus_now if d.isVisible()]
    assert len(shown) == 4 and all(d.param == pytest.approx(20.0) for d in shown)
    page.gain.setValue(60.0)
    assert page._trail == [20.0, 60.0] and len(page.locus_trail.xData) == 9  # mode 1 overdamped at 60: two real poles
    page.whole.setChecked(True)
    assert page.locus_path.xData is not None and len(page.locus_path.xData) > 100
    page.on.setChecked(False)
    assert not any(d.isVisible() for d in page.locus_now) and "off" in page.locus_note.text()


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("Velocity feedback"))
    page.gain.setValue(30.0)
    page.step(page.PLAYED_AFTER + 1.0)
    box = page.trials
    assert box.played
    asked = trial("Position instead")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.control.law == view.POSITION


def test_reset_defaults_and_a_new_chain(page, main_window):
    page.load_trial(trial("Skyhook"))
    assert page.live.n == 1 and main_window.sim_page.sim.system.n == 1  # its chain through the window
    page.step(5.0)
    page.reset()
    assert page.live.t == 0 and not page.running
    main_window.restore_defaults()
    assert page.trials.combo.chosen() is None and page.practice_state().kind == view.TAP
    main_window.sim_page.params.dof.setValue(5)
    assert page.live.n == 5 and page.element.count() == 5 and page.sensor.maximum() == 5 and not page.running
    assert page.live.control.actuator == 4
