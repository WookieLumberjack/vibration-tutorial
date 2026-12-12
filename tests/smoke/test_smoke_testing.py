"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Testing group's pages (the Virtual modal test's are `tests/test_modal_test_page.py`, OMA's `tests/test_oma_page.py`, Model updating's `tests/test_updating_page.py`, Test planning's `tests/test_planning_page.py`): Variability & localization."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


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
