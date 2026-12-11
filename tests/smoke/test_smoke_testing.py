"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Testing group's pages (the Virtual modal test's are `tests/test_modal_test_page.py`, OMA's `tests/test_oma_page.py`, Model updating's `tests/test_updating_page.py`): Test planning, Variability & localization."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_test_planning_controls(app, main_window):
    """Sensors placed every way, by hand from the check boxes, the frequency snapped to a mode, and every tab."""
    from vib_tutorial.gui import test_planning as tp

    w = main_window
    page = w.planning_page
    w.pages.setCurrentWidget(page)
    page.load_trial(0)
    assert list(page.placement.sensors + 1) == [2, 5, 8] and "10.5 %" in page.shapes_readout.text()
    page.tabs.setCurrentIndex(tp.TAB_PLACEMENT)
    assert "drops" in page.steps_view.toPlainText() and "m6" in page.steps_view.toPlainText()
    # fewer sensors than targets: EfI keeps one a target; by hand, two can't tell three modes apart
    page.count.setValue(2)
    assert page.placement.sensors.size == 3 and "needs a sensor per target" in page.shapes_readout.text()
    page.method.setCurrentIndex(tp.METHODS.index(tp.Method.HAND))
    assert not page.hand_row.isHidden() and not page.count.isEnabled()
    for i, box in enumerate(page.hand):
        box.setChecked(i in (0, 7))
    assert list(page.placement.sensors) == [0, 7] and "singular" in page.shapes_readout.text()
    page.hand[3].setChecked(True)
    assert "Fisher information" in page.shapes_readout.text()
    page.tabs.setCurrentIndex(tp.TAB_NOISE)
    assert "Worst auto-MAC" in page.noise_view.toPlainText() and "m1, m4, m8" in page.noise_view.toPlainText()
    page.tabs.setCurrentIndex(tp.TAB_PLACEMENT)
    assert "no steps" in page.steps_note.text()
    # the operating point
    page.tabs.setCurrentIndex(tp.TAB_ODS)
    page.at_mode.setCurrentIndex(2)
    assert page.freq.value() == pytest.approx(round(float(page.hz[1]), 3)) and page.at_mode.currentIndex() == 0
    assert "MAC 0.999 with mode 2" in page.ods_readout.text() and "mode 2 leads" in page.parts_note.text()
    page.reference.setValue(1)
    page.force.setValue(4)
    assert "The reference, mass 1, moves" in page.ods_readout.text() and "force on mass 4" in page.ods_readout.text()
    # a smaller chain from the Simulation page
    w.sim_page.params.dof.setValue(4)
    assert page.system.n == 4 and page.hand[5].isHidden() and page.force.maximum() == 4
    page.load_trial(0)
    assert page.system.n == 8
    w.pages.setCurrentWidget(w.sim_page)


def test_variability_chains_are_drawn_on_the_worker(main_window, app):
    """A scatter or the count changed: the chains are drawn on the worker, the band keeping the last meanwhile; the
    histogram follows when they're in; a new chain draws them now."""
    from vib_tutorial.gui.variability import TAB_HISTOGRAM

    w = main_window
    p = w.variability_page
    w.pages.setCurrentWidget(p)
    p.tabs.setCurrentIndex(TAB_HISTOGRAM)
    app.processEvents()
    mc, readout = p.mc, p.readout.text()
    p.count.setValue(1000)
    assert p.worker.busy and p.mc is mc and p.readout.text() == readout
    p.worker.wait()
    assert p.mc.freqs.shape[0] == 1000 and "1000 chains" in p.readout.text() and p.hist_items
    mc = p.mc
    p.dof.setValue(p.dof.value() + 1)  # a new chain, through the Simulation page: now
    assert not p.worker.busy and p.mc is not mc and p.mc.freqs.shape[1] == p.dof.value()
