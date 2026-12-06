"""Random vibration (#478 Phase 4), live: the chain shaken as it runs, its response's RMS, PSD and statistics
counted against the exact ones. It opens at rest on the Simulation page's chain; a trial starts it settled; the
chain's handles and boxes change it as it runs (this page's copy only); the band's edges and the analyzer change
what's counted, not the run; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.random_vibration import Input, Quantity  # noqa: E402
from vib_tutorial.gui import random_vibration  # noqa: E402
from vib_tutorial.view_models import random_vibration as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("random_page")
    p = w.random_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the chain and its handles have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(random_vibration.TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x = item.getData()[0]
    return 0 if x is None else len(x)


def test_it_opens_at_rest_on_the_chain_with_things_to_try_after_the_controls(page, main_window):
    assert not page.running and page.live.t == 0 and not page.live.x.any()
    assert page.live.system.same_as(main_window.sim_page.sim.system)
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The chain", "The input", "The response", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["PSD", "Statistics", "Miles", "Theory"]
    s = page.practice_state()
    assert (s.kind, s.level, s.f_lo, s.f_hi, s.quantity, s.index) == (
        Input.BASE,
        0.01,
        0.5,
        10.0,
        Quantity.ACCELERATION,
        3,
    )
    assert page.level.suffix() == " g²/Hz" and not page.mass.isVisible()
    assert points(page.estimate_item) == 0 and points(page.exact_item) > 0  # the exact PSD, no block yet
    assert "exact RMS is 0.907 g" in page.readout.text()


def test_it_counts_toward_the_exact_as_it_runs(page):
    page.load_trial(trial("Coarse lines"))  # short blocks: some land soon
    assert page.running and page.live.energy() > 0  # started, settled
    page.step(60.0)
    live = page.live
    assert live.blocks > 3 and points(page.estimate_item) > 0
    assert live.rms() == pytest.approx(live.prediction.rms, rel=0.35)
    assert "blocks averaged" in page.psd_note.text()
    assert points(page.rms_item) == len(live.rms_history) > 100
    assert points(page.response_item) > 0
    assert page.trials.note.text()


def test_the_handles_change_m_k_and_c_as_it_runs(page, app):
    page._run(True)
    page.step(5.0)
    view_ = page.chain_view
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        before = box.value()
        jumps = len(page.live.jumps)
        at = view_.spot(name, 1)
        drag(view_, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 1 and box.value() > before, name
        assert len(page.live.jumps) > jumps and page.live.t > 0  # carried on, the change booked
    s = page.live.system
    assert s.masses[1] == page.element_m.value() and s.stiffness[1] == page.element_k.value()
    assert s.damping[1] == page.element_c.value()
    sim = page.window().sim_page.sim.system  # this page's chain only
    assert sim.masses[1] == 1.0 and sim.stiffness[1] == 400.0


def test_a_box_changes_the_chain_and_a_click_picks_the_element(page, app):
    page._run(True)
    page.step(5.0)
    x = page.live.x.copy()
    page.element.setCurrentIndex(0)
    page.element_k.setValue(800.0)
    assert page.live.system.stiffness[0] == 800.0 and np.array_equal(page.live.x, x)  # the stretch kept
    assert page.live.jumps[-1].energy > 0
    at = QtCore.QPointF(page.chain_view._centers[2], 0.0)
    drag(page.chain_view, at, at, app, steps=1)
    assert page.element.currentIndex() == 2 and page.element_k.value() == 400.0


def test_the_input_and_response_change_what_is_counted_not_the_run(page):
    page._run(True)
    page.step(20.0)
    t, x = page.live.t, page.live.x.copy()
    page.quantity.setCurrentIndex(view.QUANTITIES.index(Quantity.SPRING))
    assert page.index.currentText() == "k4" and page.live.t == t and np.array_equal(page.live.x, x)
    assert page.live.statistics().steps == 0 and "N" in page.readout.text()
    page.kind.setCurrentIndex(view.INPUTS.index(Input.FORCE_ONE))  # a force: its own level, the band from 0 Hz
    assert page.level.value() == 1.0 and page.level.suffix() == " N²/Hz" and page.mass.isVisible()
    assert page.live.input.kind is Input.FORCE_ONE and page.live.t == t
    page.f_lo.setValue(20.0)  # over the top: put back
    assert page.f_lo.value() == page.live.input.f_lo < page.f_hi.value()
    page.block.setCurrentIndex(0)
    assert page.live.block == view.BLOCKS[0]


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Base shake"))
    page.element_m.setValue(1.5)  # the reader handles it ...
    page.step(random_vibration.PLAYED_AFTER + 0.5)  # ... and watches
    assert box.played
    asked = trial("Force on the last mass")
    box.combo.pick(random_vibration.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.input.kind is Input.FORCE_ONE


def test_the_tabs_draw_their_panels(page):
    page.load_trial(trial("The largest peak"))
    page.stretch.setCurrentIndex(0)  # 10 s stretches: some close soon
    page.step(40.0)
    assert page.tabs.currentIndex() == view.TAB_STATISTICS
    assert points(page.hist_item) > 0 and points(page.rice_item) > 0
    assert "on average over" in page.largest.text() and page.stats_table.rowCount() >= 8
    page.tabs.setCurrentIndex(view.TAB_MILES)
    assert page.miles_table.rowCount() == 4 and "Miles' equation" in page.miles_note.text()


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Narrow band"))
    page.element_k.setValue(500.0)
    page.step(2.0)
    page.reset()
    assert page.live.t == 0 and not page.running and not page.live.x.any()
    main_window.restore_defaults()
    s = page.practice_state()
    assert (s.f_lo, s.f_hi, s.tab) == (0.5, 10.0, view.TAB_MILES)  # the tab the reader is on stays
    assert page.live.system.same_as(main_window.sim_page.sim.system) and page.trials.combo.chosen() is None


def test_a_new_chain_from_the_simulation_page_sets_it_up_again(page, main_window):
    main_window.sim_page.params.dof.setValue(3)
    assert page.live.system.n == 3 and page.mass.count() == 3 and page.element.count() == 3
    assert page.index.currentText() == "m3" and not page.running
    main_window.sim_page.params.dof.setValue(4)
