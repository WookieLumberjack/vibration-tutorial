"""Operational modal analysis (#478 Phase 5), live: the chain shaken by forces nobody measures, its singular values
built block by block from the accelerometers alone, and its modes found by EFDD and SSI. It opens at rest on the
Simulation page's chain; a trial sets it going; the chain's handles and boxes change it as it runs (this page's
copy only), and the record starts again; the block and noise reprocess without recording again; peaks are picked
on s₁ and poles on the diagram; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.identification import Stability  # noqa: E402
from vib_tutorial.gui import oma  # noqa: E402
from vib_tutorial.view_models import oma as view  # noqa: E402
from vib_tutorial.view_models.live_oma import BLOCKS  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("oma_page")
    p = w.oma_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.chain_view.grab()  # laid out: the chain and its handles have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(oma.TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x = item.getData()[0]
    return 0 if x is None else len(x)


def finish(page) -> None:
    page.step(page.live.settling + page.live.ambient.duration + 20.0)
    assert page.live.done


def short(page, seconds: float = 900.0) -> None:
    """A shorter record, blocks of 1024: a test's run, quicker."""
    page.duration.setValue(seconds)
    page.block.setCurrentIndex(BLOCKS.index(1024))


def test_it_opens_at_rest_on_the_chain_with_things_to_try_after_the_controls(page, main_window):
    assert not page.running and page.live.t == 0 and not page.live.z.any()
    assert page.live.system.same_as(main_window.sim_page.sim.system)
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The chain", "The test", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Spectrum", "Modes", "Stabilization", "Theory"]
    s = page.practice_state()
    assert (s.forces, s.sensors, s.block, s.duration, s.noise) == (0, (), 4096, 3600.0, 2.0)
    assert page.forces.count() == 5 and [b.isChecked() for b in page.sensor_boxes] == [True] * 4
    assert points(page.sv_first) == 0 and "settling" in page.readout.text()
    assert "7.9, 65, 150, 230 lines" in page.info.text() and "34 half-overlapping blocks" in page.info.text()
    assert "f" in [symbol for symbol, _ in page.free_body.rows()]  # drawn, never recorded
    assert "never the forces" in page.strip_plot.getPlotItem().titleLabel.text


def test_the_spectrum_builds_block_by_block_then_both_methods_find_the_modes(page):
    short(page)
    page._run(True)
    page.step(page.live.settling + 120.0)  # a block of 1024 is 51 s; half-overlapping, two are in by 102 s
    first = page.live.spectra()
    assert first is not None and 1 < first.blocks < page.live.blocks_wanted()
    assert points(page.sv_first) > 0 and "of 34 blocks averaged" in page.sv_note.text()
    finish(page)
    assert "The record is in" in page.readout.text()
    page.tabs.setCurrentIndex(view.TAB_MODES)
    assert page.table.rowCount() >= 4 and page.table.item(0, 3).text().startswith("1.1")
    assert page.table.item(0, 5).text().startswith("1.1")  # SSI, run once the record's in
    page.tabs.setCurrentIndex(view.TAB_STABILIZATION)
    assert len(page.stab_points[Stability.STABLE].data) > 20 and points(page.stab_used) >= 3


def test_fit_now_runs_ssi_on_the_record_so_far(page):
    page._run(True)
    page.step(page.live.settling + 600.0)
    page.tabs.setCurrentIndex(view.TAB_STABILIZATION)
    assert page._ssi is None and "Fit now" in page.stab_note.text()
    page.fit_now()
    assert page._ssi is not None and points(page.stab_used) > 0 and "on 6" in page.stab_note.text()
    page.step(100.0)
    assert page._ssi is not None, "kept while the record goes on"
    page.record_again()
    assert page._ssi is None


def test_peaks_and_poles_are_picked_by_hand(page):
    short(page)
    page._run(True)
    finish(page)
    a = page._analysis_now()
    found = len(a.modes)
    page._peaks = tuple(m.peak_hz for m in a.modes[1:])  # mode 1's peak dropped
    page._draw_tab()
    assert len(page._analysis_now().modes) == found - 1
    page.auto_pick()
    assert page._peaks is None and len(page._analysis_now().modes) == found
    page.tabs.setCurrentIndex(view.TAB_STABILIZATION)
    used = points(page.stab_used)
    pole = page._ssi.poles[0]
    spots = [p for item in page.stab_points.values() for p in item.points()]
    spot = next(p for p in spots if tuple(p.data()) == pole)
    page._on_pole_clicked(None, [spot])  # a pole used: dropped
    assert points(page.stab_used) == used - 1
    page.auto_pick()
    assert points(page.stab_used) == used


def test_processing_reprocesses_and_the_test_records_again(page):
    short(page, 600.0)
    page._run(True)
    finish(page)
    held = page.live.y.copy()
    before = page.sv_first.getData()[1].copy()
    page.noise.setValue(50.0)
    page.block.setCurrentIndex(BLOCKS.index(512))
    assert np.array_equal(page.live.y, held) and page.live.done
    assert not np.array_equal(page.sv_first.getData()[1][: before.size // 2], before[: before.size // 2])
    page.forces.setCurrentIndex(3)  # the forces themselves: recorded again
    assert page.live.y.shape[0] == 0 and page.live.forced == [2]
    assert not page.corner.isEnabled() and not page.machine_force.isEnabled()
    page.machine_hz.setValue(2.0)
    page.element.setCurrentIndex(0)
    assert page.machine_force.isEnabled() and "F" in [symbol for symbol, _ in page.free_body.rows()]


def test_the_handles_change_the_chain_as_it_runs_and_the_record_starts_again(page, app):
    page._run(True)
    page.step(page.live.settling + 50.0)
    assert page.live.y.shape[0] > 0
    view_ = page.chain_view
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        page.step(1.0)
        before = box.value()
        edits = len(page.live.edits)
        at = view_.spot(name, 1)
        drag(view_, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 1 and box.value() > before, name
        assert len(page.live.edits) > edits and page.live.t > 0 and page.live.y.shape[0] == 0
    s = page.live.system
    assert s.masses[1] == page.element_m.value() and s.stiffness[1] == page.element_k.value()
    sim = page.window().sim_page.sim.system  # this page's chain only
    assert sim.masses[1] == 1.0 and sim.stiffness[1] == 400.0


def test_the_accelerometers(page):
    page.sensor_boxes[0].setChecked(False)
    assert page.live.sensors == (1, 2, 3) and page.practice_state().sensors == (1, 2, 3)
    for box in page.sensor_boxes[1:3]:
        box.setChecked(False)
    page.sensor_boxes[3].setChecked(False)  # the last one stays
    assert page.sensor_boxes[3].isChecked() and page.live.sensors == (3,)
    page._run(True)
    page.step(page.live.settling + 5.0)
    assert len([i for i in page.strip_items if points(i)]) == 1


def test_every_trial_sets_it_going_and_predictions_come_after_play(page):
    box = page.trials
    for i, t in enumerate(oma.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
    page.load_trial(trial("A short record"))
    page.element_m.setValue(1.5)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 1.0)  # ... and watches
    assert box.played
    asked = trial("A machine running")
    box.combo.pick(oma.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.ambient.machine_hz == pytest.approx(2.144)


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Forces at m3"))
    page.step(20.0)
    page.reset()
    assert page.live.t == 0 and not page.running and not page.live.z.any()
    main_window.restore_defaults()
    s = page.practice_state()
    assert s.sensors == () and s.block == 4096 and s.forces == 0 and page.trials.combo.chosen() is None
    assert page.live.system.same_as(main_window.sim_page.sim.system)


def test_a_new_chain_from_the_simulation_page_sets_it_up_again(page, main_window):
    main_window.sim_page.params.dof.setValue(3)
    assert page.live.n == 3 and len(page.sensor_boxes) == 3 and page.forces.count() == 4 and not page.running
    main_window.sim_page.params.dof.setValue(4)
    assert page.live.n == 4 and len(page.sensor_boxes) == 4
