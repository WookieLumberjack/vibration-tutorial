"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Environments group's pages: Shock spectrum, Vibro-acoustics & SEA."""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from helpers import pick_trial  # noqa: E402

from vib_tutorial.course import maths  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_shock_page(app):
    """The shock spectrum page follows the chain, sets its pulse from it, records again only when the pulse changes,
    picks an oscillator from the spectrum, runs each trial, and follows the chain's size."""
    from vib_tutorial.core.shock import Response, Shape
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.shock import TRIALS

    w = MainWindow()
    w.show()
    p = w.shock_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    p.recompute()
    assert w.pages.tabText(w.pages.currentIndex()) == "Shock spectrum"
    assert p.shape.currentData() is Shape.HALF_SINE and p.duration.value() == pytest.approx(100.0)
    assert not p.mass.isVisibleTo(p) and not p.noise.isVisibleTo(p)
    assert "16.5 g at 8.3 Hz (f T = 0.83)" in p.readout.text() and "1.65 × the record's peak 10 g" in p.readout.text()
    assert p.f_pick.value() == pytest.approx(8.3, abs=0.01) and "16.5 g" in p.osc_note.text()

    rec = p.record
    p.q.setValue(50.0)
    p.recompute()
    assert p.record is rec and "17.4 g" in p.readout.text()
    p.f_pick.setValue(1.0)
    assert p.pick_line.value() == pytest.approx(0.0) and "f = 1 Hz" in p.osc_note.text()
    p.pick_line.setValue(math.log10(20.0))
    assert p.f_pick.value() == pytest.approx(20.0)
    for a, b in ((True, False), (False, True), (True, True)):
        p.split_time.setChecked(a)
        p.split_sign.setChecked(b)
    assert len(p.srs_legend.items) == 5  # four parts and the maximax
    p.duration.setValue(50.0)
    p.recompute()
    assert p.record is not rec and p.record.duration == pytest.approx(0.05)

    for t in TRIALS:
        pick_trial(p, t.name)
        p.recompute()
        assert p.trials.note.text() == maths.markup(t.note) and p.spectrum is not None and "Maximax" in p.readout.text()
    pick_trial(p, "A component on the last mass")
    p.recompute()
    assert p.mass.isVisibleTo(p) and p.mass.currentText() == "m4" and "3.32 ×" in p.readout.text()
    assert p.f_pick.value() == pytest.approx(w.sim_page.modal.modes[0].fn_hz, abs=1e-3)
    pick_trial(p, "Zero shift")
    p.recompute()
    assert p.offset.value() == pytest.approx(1.0) and p.again.isEnabled()
    rec = p.record
    p.again.click()
    assert p.seed == 2 and p.record is not rec

    # the chain's peaks: worked out only when the tab shows, kept while only the output or response changes
    pick_trial(p, "Half-sine")
    p.tabs.setCurrentWidget(p.osc_tab)
    p.recompute()
    assert p.chain is None and p.lazy.is_stale(p.chain_tab)
    p.tabs.setCurrentWidget(p.chain_tab)
    cp = p.chain
    assert cp is not None and p.chain_table.rowCount() == 4 and p.output.currentText() == "m4"
    assert p.chain_table.item(3, 0).text() == "9.14" and "(+1 %)" in p.chain_table.item(3, 3).text()
    assert len(p.peaks_legend.items) == 4 and len(p.history_legend.items) == 5
    p.response.setCurrentIndex(p.response.findData(Response.SPRING))
    assert p.chain is cp and p.output.currentText() == "k4" and p.chain_table.verticalHeaderItem(0).text() == "k1"
    p.output.setCurrentIndex(0)
    assert "k1 (N)" in p.history_plot.getPlotItem().getAxis("left").labelText
    p.q.setValue(20.0)
    p.recompute()
    assert p.chain is cp  # the Q is the page's spectrum's; the chain takes each mode's own
    p.tabs.setCurrentWidget(p.tri_tab)
    assert "6.24 m/s" in p.tri_note.text()
    p.tabs.setCurrentWidget(p.shapes_tab)
    assert "Q = 20" in p.shapes_note.text() and len(p.compare_legend.items) == 6
    p.same_dv.setChecked(True)
    assert "the same Δv" in p.shapes_note.text()

    # a synthesis: the knee instead of the duration, the target drawn, other delays
    pick_trial(p, "Wavelets to a spectrum")
    p.recompute()
    assert p.knee.isVisibleTo(p) and not p.duration.isVisibleTo(p) and p.peak_label.text() == "Plateau:"
    assert p.again.text() == "New delays" and p.again.isEnabled() and not p.noise.isVisibleTo(p)
    assert p.knee.value() == pytest.approx(5.0) and p.f_pick.value() == pytest.approx(5.0)
    assert "28 wavelets" in p.readout.text() and "f / knee" in p.readout.text()
    assert any("Target" in label.text for _, label in p.srs_legend.items)
    rec = p.record
    p.again.click()
    assert p.record is not rec and not np.allclose(p.record.synthesis.delay, rec.synthesis.delay)
    pick_trial(p, "Modes combined")
    p.recompute()
    assert p.tabs.currentWidget() is p.chain_tab and p.chain is not None

    p.dof.setValue(6)
    app.processEvents()
    p.recompute()
    assert w.sim_page.sim.system.n == 6 and p.mass.count() == 6 and p.readout.text().count(" Hz ") >= 6
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


def test_vibroacoustics_slow_tabs_work_on_their_workers(main_window, app):
    """A panel control changed: the Radiation, Driven panel and SEA tabs work out on their workers (0.15–0.3 s),
    the plots keeping the last meanwhile; a tab picked draws now; the mode set kept is the panel's showing."""
    from vib_tutorial.gui.vibroacoustics import TAB_DRIVEN, TAB_RADIATION, TAB_SEA
    from vib_tutorial.view_models.vibroacoustics import modes_for

    w = main_window
    p = w.acoustics_page
    w.pages.setCurrentWidget(p)
    p.tabs.setCurrentIndex(TAB_RADIATION)
    app.processEvents()
    radiation = p.workers[p.radiation_tab]
    note = p.radiation_note.text()
    p.side_a.setValue(0.8)
    assert radiation.busy and p.radiation_note.text() == note
    radiation.wait()
    assert p.radiation_note.text() != note
    assert p.modes is not None and p.modes.freq.size == modes_for(p.plate, p.f_top).freq.size

    p.thickness.setValue(4.0)  # radiation on its worker, for this panel …
    assert radiation.busy
    p.tabs.setCurrentIndex(TAB_DRIVEN)  # … the driven panel now …
    assert not p.workers[p.driven_tab].busy and "infinite plate" in p.driven_note.text()
    p.side_b.setValue(0.6)  # … and a new panel, the radiation's work for the last one still to come
    for worker in p.workers.values():
        worker.wait()
    assert p.modes is not None and p.modes.freq.size == modes_for(p.plate, p.f_top).freq.size

    p.volume.setValue(p.volume.value() * 1.5)
    p.tabs.setCurrentIndex(TAB_SEA)
    assert not p.workers[p.sea_tab].busy and p.sea_note.text()
    p.tabs.setCurrentIndex(TAB_RADIATION)  # stale since the panel changed: drawn now
    assert not radiation.busy and f"{p.modes.freq.size} modes below" in p.radiation_note.text()


def test_shock_and_model_updating_work_out_on_their_workers(main_window, app):
    """A control changed: the Shock page's record and spectrum, and Model updating's correlation, on their workers
    once the controls settle, the page keeping its plots and readout meanwhile (#409 P-14)."""
    w = main_window
    shock = w.shock_page
    w.pages.setCurrentWidget(shock)
    app.processEvents()
    shock.recompute()
    spectrum, readout = shock.spectrum, shock.readout.text()
    shock.peak.setValue(shock.peak.value() * 2)
    assert shock.worker.busy and shock.spectrum is spectrum and shock.readout.text() == readout
    shock.worker.wait()
    assert shock.spectrum is not spectrum and shock.readout.text() != readout

    updating = w.updating_page
    w.pages.setCurrentWidget(updating)
    app.processEvents()
    updating.recompute()
    corr, test = updating.corr, updating.test
    updating.error_rows[0][2].setValue(1.3)  # the first spring 30 % stiff in the model
    assert updating.worker.busy and updating.corr is corr
    updating.worker.wait()
    assert updating.corr is not corr and updating.test is test  # correlated again, not measured again
