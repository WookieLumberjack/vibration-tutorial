"""Variability & localization (#478 Phase 5), live: the bladed disk running under its engine-order force. It opens
at rest, tuned, at the engine order's resonance; a trial sets it going; the handles change a blade's stiffness and
the coupling as it runs; Roll draws another pattern; the drive sweeps; the Scatter tab's chains are drawn on the
worker; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import variability as page_module  # noqa: E402
from vib_tutorial.view_models import variability as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("variability_page")
    p = w.variability_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.ring_view.grab()  # laid out: the ring and its handles have their places
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_tuned_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and not page.live.z.any()
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The ring", "The drive", "The picked blade", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Scatter", "Ring modes", "Forced", "Theory"]
    s = page.practice_state()
    assert (s.blades, s.engine_order, s.hz, s.pattern) == (12, 3, 16.692, ())
    assert "Waiting for a whole period" in page.readout.text()


def test_a_trial_runs_and_the_response_settles(page):
    page.load_trial(trial("Mistune one blade"))
    assert page.running and page.tabs.currentIndex() == view.TAB_FORCED and page.blade_k.value() == -5.0
    page.step(2.0)
    assert page.readout.text().startswith("Building")
    page.step(40.0)
    assert page.readout.text().startswith("Settled.") and "Blade 2 answers 1.45 times" in page.readout.text()
    assert len(page.blade_bars.opts["height"]) == 12 and page.sweep_items[0].xData is not None


def test_the_handles_change_a_blade_and_the_coupling_as_it_runs(page, app):
    page.load_trial(trial("A tuned bladed disk"))
    page.step(5.0)
    edits = len(page.live.edits)
    at = page.ring_view.spot("blade", 3)
    drag(page.ring_view, at, at * 1.03, app)  # outward along blade 4: stiffer
    assert page.blade.value() == 4 and page.blade_k.value() > 0
    assert page.live.deltas[3] == pytest.approx(page.blade_k.value() / 100) and len(page.live.edits) > edits
    assert len(page.practice_state().pattern) == 12
    before = page.coupling.value()
    at = page.ring_view.spot("coupling", 0)
    drag(page.ring_view, at, at * 0.95, app)  # inward: weaker
    assert page.coupling.value() < before and page.live.ring.coupling == pytest.approx(page.coupling.value() / 100)
    page.step(0.5)
    assert not page.readout.text().startswith("Settled")
    click = page.ring_view.blade_point(7)
    drag(page.ring_view, click, click, app)
    assert page.blade.value() == 8


def test_the_ring_and_the_drive_change_live(page):
    page.load_trial(trial("A tuned bladed disk"))
    page.step(3.0)
    page.mistuning.setValue(2.0)
    d = page.live.deltas.copy()
    assert d.std() > 0 and page.live.edits
    page.roll.click()
    assert not (page.live.deltas == d).all() and page.practice_state().seed == 2
    page.eo.setValue(2)
    assert page.live.drive.engine_order == 2 and page.freq.value() == round(view.engine_hz(page.live.ring, 2), 3)
    page.sweep.setChecked(True)
    assert page.live.drive.sweep == view.SWEEP_RATE
    page.step(10.0)
    assert "sweeping, now" in page.readout.text()
    page.blades.setValue(8)
    assert page.live.n == 8 and page.blade.maximum() == 8 and page.eo.maximum() == 4


def test_the_scatter_tabs_chains_are_drawn_on_the_worker(page, main_window):
    """A scatter or the count changed: the chains are drawn on the worker, the band keeping the last meanwhile; a new
    chain draws them now."""
    page.tabs.setCurrentIndex(view.TAB_SCATTER)
    page.worker.wait()
    mc, table = page.mc, page.chains_table.text()
    assert mc is not None and "200 chains" in table and page.hist_items
    page.count.setValue(1000)
    assert page.worker.busy and page.mc is mc and page.chains_table.text() == table
    page.worker.wait()
    assert page.mc.freqs.shape[0] == 1000 and "1000 chains" in page.chains_table.text()
    mc = page.mc
    main_window.sim_page.params.dof.setValue(5)  # a new chain, through the Simulation page: now
    assert not page.worker.busy and page.mc is not mc and page.mc.freqs.shape[1] == 5
    assert page.live.n == 12  # the ring isn't the chain


def test_every_trial_runs_and_predictions_come_after_play(page):
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab, t.name
            assert page.trials.note.text() == markup(t.note), t.name
    page.load_trial(trial("A tuned bladed disk"))
    page.coupling.setValue(3.0)
    page.step(page.PLAYED_AFTER + 1.0)
    box = page.trials
    assert box.played
    asked = trial("Weak coupling")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.ring.coupling == 0.005


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Mistune one blade"))
    page.step(5.0)
    page.reset()
    assert page.live.t == 0 and not page.running
    main_window.restore_defaults()
    s = page.practice_state()
    assert page.trials.combo.chosen() is None and (s.coupling, s.pattern, s.hz) == (5.0, (), 16.692)
    assert QtCore.QPointF(page.ring_view.spot("blade", 0)).y() > 0  # blade 1 at the top
