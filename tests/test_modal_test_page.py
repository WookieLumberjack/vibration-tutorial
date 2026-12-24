"""The Virtual modal test (#478 Phase 5), live: the chain struck or shaken as it runs, its FRFs measured block by
block and its modes extracted. It opens at rest on the Simulation page's chain; a trial sets it going; the chain's
handles and boxes change it as it runs (this page's copy only), and the test starts again; the processing
reprocesses without measuring again; a blow inside a block rejects it; LSCF's poles are picked on the diagram;
predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.identification import Stability  # noqa: E402
from vib_tutorial.core.measurement import Estimator, Window  # noqa: E402
from vib_tutorial.gui import modal_test  # noqa: E402
from vib_tutorial.view_models import modal_test as view  # noqa: E402
from vib_tutorial.view_models.live_modal_test import Exciter  # noqa: E402


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("test_page")
    p = w.test_page
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the chain and its handles have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(modal_test.TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x = item.getData()[0]
    return 0 if x is None else len(x)


def finish(page) -> None:
    for _ in range(100):
        if page.live.done:
            return
        page.step(50.0)
    raise AssertionError("the averages never came in")


def test_it_opens_at_rest_on_the_chain_with_things_to_try_after_the_controls(page, main_window):
    assert not page.running and page.live.t == 0 and not page.live.z.any()
    assert page.live.system.same_as(main_window.sim_page.sim.system)
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The chain", "The test", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Measurement", "Modes", "Stabilization", "Theory"]
    s = page.practice_state()
    assert (s.exciter, s.at, s.sensors, s.block, s.averages, s.window) == (
        Exciter.HAMMER,
        3,
        (),
        4096,
        5,
        Window.FORCE_EXPONENTIAL,
    )
    assert [b.isChecked() for b in page.sensor_boxes] == [True] * 4
    assert points(page.frf_estimate) == 0 and points(page.frf_exact) > 0  # the exact FRF, no block yet
    assert "7.9, 65, 150, 230 lines" in page.info.text()


def test_it_measures_then_extracts_the_modes(page):
    page.block.setCurrentIndex(view.BLOCKS.index(1024))
    page._run(True)
    page.step(60.0)  # a block is 51 s
    assert page.live.blocks and points(page.frf_estimate) > 0 and points(page.strip_response) > 0
    finish(page)
    assert "All 5 blocks in" in page.readout.text() and points(page.frf_fit) > 0
    page.tabs.setCurrentIndex(view.TAB_MODES)
    assert page.table.rowCount() == 4 and page.table.item(0, 2).text() == "1.105"
    page.tabs.setCurrentIndex(view.TAB_STABILIZATION)
    assert len(page.stab_points[Stability.STABLE].data) > 20 and points(page.stab_used) == 4


def test_the_poles_are_picked_on_the_diagram(page):
    page.block.setCurrentIndex(view.BLOCKS.index(1024))
    page._run(True)
    finish(page)
    page.tabs.setCurrentIndex(view.TAB_STABILIZATION)
    page.clear_poles()
    assert points(page.stab_used) == 0 and page._modes_view().count == 0
    spot = page.stab_points[Stability.STABLE].points()[0]
    page._on_pole_clicked(None, [spot])
    assert points(page.stab_used) == 1 and page._modes_view().count == 1 and "picked by hand" in page.stab_note.text()
    page._on_pole_clicked(None, [spot])  # again: dropped
    assert points(page.stab_used) == 0
    page.auto_poles()
    assert points(page.stab_used) == 4


def test_processing_reprocesses_and_the_test_measures_again(page):
    page.block.setCurrentIndex(view.BLOCKS.index(512))
    page._run(True)
    finish(page)
    blocks = list(page.live.blocks)
    before = page.frf_estimate.getData()[1].copy()
    page.force_noise.setValue(20.0)
    page.estimator.setCurrentIndex(view.ESTIMATORS.index(Estimator.H2))
    assert page.live.blocks == blocks and not np.array_equal(page.frf_estimate.getData()[1], before)
    page.exciter.setCurrentIndex(view.EXCITERS.index(Exciter.RANDOM))  # the test itself: measured again
    assert page.live.blocks == [] and page.practice_state().window is Window.HANN
    assert not page.tip.isEnabled() and not page.hit_button.isEnabled()


def test_a_second_blow_inside_a_block_rejects_it(page):
    page.block.setCurrentIndex(view.BLOCKS.index(512))
    page._run(True)
    page.step(5.0)
    page.hit()
    page.step(2.0)
    assert page.live.rejected == 1 and "rejected" in page.readout.text()


def test_the_handles_change_the_chain_as_it_runs_and_the_test_starts_again(page, app):
    page._run(True)
    page.step(5.0)
    view_ = page.chain_view
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        page.step(1.0)
        before = box.value()
        edits = len(page.live.edits)
        at = view_.spot(name, 1)
        drag(view_, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 1 and box.value() > before, name
        assert len(page.live.edits) > edits and page.live.t > 0 and page.live.blocks == []
    s = page.live.system
    assert s.masses[1] == page.element_m.value() and s.stiffness[1] == page.element_k.value()
    sim = page.window().sim_page.sim.system  # this page's chain only
    assert sim.masses[1] == 1.0 and sim.stiffness[1] == 400.0


def test_the_accelerometers_and_friction(page):
    page.sensor_boxes[0].setChecked(False)
    assert page.live.sensors == (1, 2, 3) and page.practice_state().sensors == (1, 2, 3)
    for box in page.sensor_boxes[1:3]:
        box.setChecked(False)
    page.sensor_boxes[3].setChecked(False)  # the last one stays
    assert page.sensor_boxes[3].isChecked() and page.live.sensors == (3,)
    page.friction.setValue(0.5)
    assert page.live.nonlinear and page.live.system.friction.tolist() == [0.5] * 4
    page._run(True)
    page.step(3.0)
    assert "friction" in [name for name, _ in page.forces.rows()] or len(page.forces.rows()) == 5
    page.friction.setValue(0.2)  # changed as it runs, then off: the box's, not the first value's
    assert page.live.system.friction.tolist() == [0.2] * 4
    page.friction.setValue(0.0)
    assert not page.live.nonlinear and page.practice_state().friction == 0.0


def test_every_trial_sets_it_going_and_predictions_come_after_play(page):
    box = page.trials
    for i, t in enumerate(modal_test.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
    page.load_trial(trial("Burst random"))
    page.element_m.setValue(1.5)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 0.5)  # ... and watches
    assert box.played
    asked = trial("A short block")
    box.combo.pick(modal_test.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.test.block == 256


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Two accelerometers"))
    page.step(2.0)
    page.reset()
    assert page.live.t == 0 and not page.running and not page.live.z.any()
    main_window.restore_defaults()
    s = page.practice_state()
    assert s.sensors == () and s.block == 4096 and page.trials.combo.chosen() is None
    assert page.live.system.same_as(main_window.sim_page.sim.system)


def test_a_new_chain_from_the_simulation_page_sets_it_up_again(page, main_window):
    main_window.sim_page.params.dof.setValue(3)
    assert page.live.n == 3 and len(page.sensor_boxes) == 3 and page.at.count() == 3 and not page.running
    assert page.at.currentText() == "m3"
    main_window.sim_page.params.dof.setValue(4)
    assert page.live.n == 4 and len(page.sensor_boxes) == 4
