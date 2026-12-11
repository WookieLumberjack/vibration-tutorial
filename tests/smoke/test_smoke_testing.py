"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Testing group's pages (the Virtual modal test's are `tests/test_modal_test_page.py`, OMA's `tests/test_oma_page.py`): Model updating, Test planning, Variability & localization."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from helpers import pick_trial  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_model_updating_page(app):
    """The model updating page measures the Simulation page's chain, correlates its own model with errors in it,
    re-correlates without measuring again when the model or the sensors change, runs each trial, and follows the
    chain's size."""
    from vib_tutorial.core.model_updating import Kind, Source
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.model_updating import TRIALS

    w = MainWindow()
    w.show()
    p = w.updating_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    p.recompute()
    assert w.pages.tabText(w.pages.currentIndex()) == "Model updating"
    assert p.source.currentData() is Source.HAMMER and len(p.sensors) == 4 and len(p.error_rows) == 4
    assert p.error_rows[2][2].value() == pytest.approx(1.3)  # the first trial: k3 30 % too stiff
    assert "found 3 of the structure's 4 modes" in p.test_info.text()
    assert p.table.rowCount() == 3 and "3 pairs" in p.readout.text() and "+4.09 %" in p.readout.text()

    test = p.test
    p.error_rows[2][2].setValue(1.0)
    p.recompute()
    assert p.test is test and max(abs(x.error) for x in p.corr.pairs) < 0.003
    p.sensors[1].setChecked(False)
    p.recompute()
    assert p.test is test and p.corr.test.sensors.sum() == 3 and p.corr.comac.size == 3
    p.again.click()
    assert p.test is not test and p.seed == 2
    for tab in (p.shape_tab, p.auto_tab, p.comac_tab):
        p.tabs.setCurrentWidget(tab)
        app.processEvents()
    p.table.selectRow(1)
    assert "Test mode 2" in p.shape_note.text()

    for t in TRIALS:
        pick_trial(p, t.name)
        p.recompute()
        assert p.trials.note.text() == t.note and p.corr.pairs
    pick_trial(p, "Two sensors")
    p.recompute()
    assert p.source.currentData() is Source.EXACT and [b.isChecked() for b in p.sensors] == [True, False, False, True]
    assert "test modes 2 and 4. At 2 sensors" in p.auto_note.text()
    p.clear_errors.click()
    p.recompute()
    assert all(box.value() == 1.0 for row in p.error_rows for box in row[1:])

    pick_trial(p, "Update: find the stiff spring")
    p.recompute()
    assert p.update_result is None  # worked out only while its tab shows
    p.tabs.setCurrentWidget(p.update_tab)
    u = p.update_result
    assert u is not None and "k3, 1.300 → <b>1.023</b>" in p.update_note.text()
    p.apply_update.click()
    assert p.error_rows[2][2].value() == pytest.approx(1.023, abs=0.001) and p.update_result is not u
    assert max(abs(x.error) for x in p.corr.pairs) < 0.01
    pick_trial(p, "Update: masses too, not unique")
    p.recompute()
    assert p.update_kind[Kind.MASS].isChecked() and "1 of the 8 directions" in p.update_note.text()
    p.regularization.setValue(1.0)
    assert p.update_result.history  # worked out again for the new setting
    p.tabs.setCurrentWidget(p.sens_tab)
    assert len(p.sens_plot.labels) == 4 * 8

    p.dof.setValue(6)
    app.processEvents()
    p.recompute()
    assert (
        w.sim_page.sim.system.n == 6
        and len(p.sensors) == 6
        and len(p.error_rows) == 6
        and len(p.corr.result.modes) == 6
    )
    for b in p.sensors:
        b.setChecked(False)
    p.recompute()
    assert "No sensors" in p.readout.text()
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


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
