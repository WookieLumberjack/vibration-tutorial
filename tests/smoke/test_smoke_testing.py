"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Testing group's pages: Virtual modal test, Model updating, OMA, Test planning, Variability & localization."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from helpers import pick_trial  # noqa: E402
from PySide6 import QtCore  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_modal_test_page(app):
    from vib_tutorial.core import Excitation, Window
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.test_page
    assert p.acq is None  # nothing is measured until the page is shown
    w.show()
    w.pages.setCurrentWidget(p)
    assert p.acq is not None and p.test_setup.fs_auto.isChecked()
    while not p.acq.done:
        p._measure_some()
    assert p.progress.text().startswith("10 / 10")
    assert p.test_setup.taper.currentData() is Window.FORCE_EXPONENTIAL  # picked for the impact test
    first = p.acq

    # Noise and processing reuse the same measurement.
    p.test_setup.force_noise.setValue(5.0)
    p.test_setup.taper.setCurrentIndex(list(Window).index(Window.RECTANGULAR))
    assert p.acq is first
    # Test settings measure again; the excitation picks its usual window.
    p.test_setup.excitation.setCurrentIndex(list(Excitation).index(Excitation.RANDOM))
    assert p.acq is not first and p.test_setup.taper.currentData() is Window.HANN
    assert p.test_setup.overlap.isVisibleTo(p) and not p.test_setup.tip.isVisibleTo(p)

    # Fewer averages are processed at once, from the data already measured.
    while not p.acq.done:
        p._measure_some()
    p.test_setup.averages.setValue(3)
    assert p.estimator.estimate().count == 3

    p.test_setup.excitation.setCurrentIndex(list(Excitation).index(Excitation.STEPPED_SINE))
    p.test_setup.points.setValue(12)
    while not p.acq.done:
        p._measure_some()
    assert p.progress.text().startswith("12 / 12") and not p.test_setup.taper.isEnabled()
    assert "Points\nin it" in p.check.toPlainText()  # the header, over two lines
    # Samples as dots, the fitted sine drawn smoothly through them.
    sig = p.signals
    assert sig.f_curve.opts["symbol"] == "o" and sig.f_curve.opts["pen"] is None
    assert sig.f_fit.getData()[0].size > sig.f_curve.getData()[0].size

    # The chain changes on the Simulation page: the test follows, with fs re-chosen.
    fs = p.test_setup.fs.value()
    w.sim_page.params.dof.setValue(6)
    assert p.acq.n == 6 and p.output.count() == 6 and p.test_setup.fs.value() > fs
    p.output.setCurrentIndex(0)
    p.test_setup.anti_alias.setChecked(False)
    assert not p.acq.settings.anti_alias
    w.close()


def test_modal_test_with_friction_holds_one_level_for_comparison(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.test_page
    p.seed = 1
    w.pages.setCurrentWidget(p)
    for row in w.sim_page.params.rows:
        row[4].setValue(0.5)
    assert "Friction on m1, m2, m3, m4" in p.check.toPlainText()
    legend = p.frf_view.mag.legend
    labels = lambda: [label.text for _, label in legend.items]  # noqa: E731
    assert p.test_setup.force_level_info.text() == "100 N peak"
    p.hold.setChecked(True)  # nothing finished yet: nothing to hold
    assert not p.hold.isChecked() and p.held is None
    while not p.acq.done:
        p._measure_some()
    assert "Exact, without friction" in labels()
    p.hold.setChecked(True)
    first = p.estimate.H[:, 3].copy()
    p.test_setup.force_level.setValue(1000.0)
    assert p.test_setup.force_level_info.text() == "1000 N peak" and p.acq.settings.force_level == 10.0
    while not p.acq.done:
        p._measure_some()
    assert "Held: impact hammer, force level 100%" in labels()
    held = p.frf_view.held_curves[0].getData()[1]
    assert held.size and 10 ** np.nanmax(held) == pytest.approx(np.abs(first[1:]).max())  # log axis
    # Friction: the stronger hit gives a taller first peak.
    assert np.abs(p.estimate.H[:, 3]).max() > 1.5 * np.abs(first).max()
    # Measuring another quantity hides the held curve; letting go of it clears it.
    p.test_setup.response.setCurrentIndex(1)
    while not p.acq.done:
        p._measure_some()
    hidden = p.frf_view.held_curves[0].getData()[0]
    assert hidden is None or hidden.size == 0
    p.hold.setChecked(False)
    assert p.held is None
    w.close()


def test_modal_test_playback_draws_each_record_as_it_is_recorded(app):
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.modal_test import SPEEDS, save_playback

    def size(curve):
        x = curve.getData()[0]
        return 0 if x is None else x.size

    def measured(view):
        # no curve yet if the page's first record outlasted its first frame's budget (a slow runner)
        return size(view.measured[0]) if view.measured else 0

    try:
        _modal_test_playback(MainWindow, size, measured)
    finally:
        save_playback(SPEEDS[0][0])  # back to Instant for the other tests, whatever failed


def _modal_test_playback(MainWindow, size, measured):
    w = MainWindow()
    w.show()
    p = w.test_page
    w.pages.setCurrentWidget(p)
    assert p.speed.currentData() is None  # instant by default
    p.speed.setCurrentIndex(p.speed.findText("10×"))
    p.restart()
    # One hit recorded; its time plots are drawn from the start, the FRF waits for it.
    assert p.acq.progress[0] == 1 and p._shown is not None
    full = p._live.t.size
    assert size(p.signals.f_curve) < full and measured(p.frf_view) == 0
    assert "recording 1" in p.progress.text()
    p._shown = 0.5 * p._live.t[-1]
    p._measure_some()
    assert full // 3 < size(p.signals.f_curve) < full
    p._shown = p._live.t[-1]  # the record is complete: spectrum and FRF follow
    p._measure_some()
    assert p._shown is None and size(p.signals.f_curve) == full and measured(p.frf_view) > 0
    # Instant finishes the rest at once.
    p.speed.setCurrentIndex(0)
    while not p.acq.done:
        p._measure_some()
    assert p.progress.text().startswith("10 / 10") and not p.running

    # The choice is remembered for the next launch.
    p.speed.setCurrentIndex(p.speed.findText("3×"))
    w.close()
    w = MainWindow()
    assert w.test_page.speed.currentText() == "3×"
    w.close()


def test_modal_extraction_on_the_test_page(app):
    import numpy as np
    from PySide6 import QtTest

    from vib_tutorial.core import Excitation, Window
    from vib_tutorial.core.identification import Method, auto_select
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.test_page
    # Fixed random signals and noise: with fresh ones, about 1 run in 8 fits an
    # extra mode inside the 0.5-4 Hz band below.
    p.seed = 0
    w.pages.setCurrentWidget(p)
    assert "complete" in p.results.notes.text()  # nothing extracted while measuring
    p.test_setup.excitation.setCurrentIndex(list(Excitation).index(Excitation.PERIODIC_RANDOM))
    while not p.acq.done:
        p._measure_some()
    # LSCF by default, poles picked automatically: all four modes.
    assert p.extract.current is Method.LSCF and len(p.poles) == 4
    assert p.results.table.rowCount() == 4 and p.results.table.item(3, 7).text() == "1.000"
    assert p.frf_view.fit_curves[0].getData()[0] is not None

    # Clicking a selected pole (through its ring) removes it; clicking it again brings it back.
    p.tabs.setCurrentWidget(p.stab_plot)
    app.processEvents()

    def click(order, i):
        sp = p.stab_plot
        at = QtCore.QPointF(abs(p.stab.pole(order, i)) / (2 * np.pi), order)
        pos = sp.mapFromScene(sp.getViewBox().mapViewToScene(at))
        QtTest.QTest.mouseClick(sp.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pos)
        app.processEvents()

    order, i = p.poles[1]
    click(order, i)
    assert len(p.poles) == 3 and p.results.table.item(1, 2).text() == "missed"
    click(order, i)
    assert len(p.poles) == 4
    # A new noise level keeps the hand-picked poles (found again by frequency).
    p.test_setup.response_noise.setValue(0.5)
    assert len(p.poles) == 4 and p.picked is not None
    # Clear, then build the model up one pole at a time.
    p.extract.clear.click()
    assert p.poles == [] and p.frf_view.fit_curves[0].getData()[0] is None
    first = auto_select(p.stab)[0]
    click(*first)
    assert p.poles == [first] and len(p.ident.modes) == 1
    p.extract.auto.click()
    assert p.picked is None

    # The fit band follows the draggable region and limits the modes found.
    p.frf_view.fit_band_changed.emit(0.5, 4.0)
    assert p.extract.band == (0.5, 4.0)
    assert {int(p.results.table.item(r, 0).text()) for r in range(p.results.table.rowCount())} == {1, 2}

    for m in (Method.PEAK, Method.CIRCLE):
        p.extract.method.setCurrentIndex(list(Method).index(m))
        assert p.stab is None and p.ident.method is m and p.ident.modes
    assert not p.extract.order.isVisibleTo(p)

    # The exponential-window correction is offered only with that window.
    assert not p.extract.correct.isVisibleTo(p)
    p.test_setup.excitation.setCurrentIndex(list(Excitation).index(Excitation.IMPACT))
    p.test_setup.exp_end.setValue(5.0)
    while not p.acq.done:
        p._measure_some()
    assert p.test_setup.taper.currentData() is Window.FORCE_EXPONENTIAL and p.extract.correct.isVisibleTo(p)
    assert "moved" in p.results.notes.text()

    # Accelerometers: a new measurement of the accelerance, fitted as receptance after dividing by -w^2.
    from vib_tutorial.core import Response

    p.test_setup.excitation.setCurrentIndex(list(Excitation).index(Excitation.PERIODIC_RANDOM))
    p.test_setup.response.setCurrentIndex(list(Response).index(Response.ACCELERATION))
    while not p.acq.done:
        p._measure_some()
    assert p.acq.settings.response is Response.ACCELERATION and p.estimate.response is Response.ACCELERATION
    assert "accelerance" in p.frf_view.mag.titleLabel.text and "a4" in p.signals.response.getAxis("left").labelText
    assert "−ω²" in p.results.notes.text() and "acceleration measured" in p.check.toHtml()
    p.frf_view.fit_band_changed.emit(0.0, p.acq.settings.band)
    p.extract.method.setCurrentIndex(list(Method).index(Method.LSCF))
    rows = [p.results.table.item(r, 0).text() for r in range(p.results.table.rowCount())]
    assert rows == ["1", "2", "3", "4"]
    w.close()


def test_modal_test_draws_the_describing_function_for_a_stepped_sine(app):
    from vib_tutorial.core import Excitation
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.test_page
    p.seed = 1
    w.pages.setCurrentWidget(p)
    legend = p.frf_view.mag.legend
    labels = lambda: [label.text for _, label in legend.items]  # noqa: E731

    def first_frequency():
        while p.acq.progress[0] < 1:
            p._measure_some()

    p.test_setup.excitation.setCurrentIndex(p.test_setup.excitation.findData(Excitation.STEPPED_SINE))
    first_frequency()
    assert not any(t.startswith("Describing function") for t in labels())  # no friction
    for row in w.sim_page.params.rows:
        row[4].setValue(0.5)
    first_frequency()
    assert "Describing function at 10 N" in labels()
    p.test_setup.force_level.setValue(30.0)
    first_frequency()
    assert "Describing function at 3 N" in labels()
    p.test_setup.excitation.setCurrentIndex(p.test_setup.excitation.findData(Excitation.IMPACT))  # no single amplitude
    first_frequency()
    assert not any(t.startswith("Describing function") for t in labels())
    w.close()


def test_oma_page(app):
    """The operational modal analysis page follows the chain, finds its modes from the ambient record, picks
    and drops peaks (and SSI's poles) by clicking, reprocesses without recording again, runs each trial, crosses
    out a machine's harmonic, compares the methods with a hammer test, and survives a theme switch."""
    from PySide6.QtCore import QPointF

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.oma_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert w.pages.tabText(w.pages.currentIndex()) == "Operational modal analysis"
    assert p.record is not None and p.dof.value() == 4 and p.input.count() == 5
    assert p.readout.text().startswith("FDD + EFDD found: mode 1 ") and "mode 4" in p.readout.text()
    assert "2,000 periods of mode 1" in p.daq_info.text() and p.block.currentData() == 2048
    assert p.results.table.rowCount() == 4 and p.mode_pick.count() == 4

    record = p.record
    p.noise.setValue(10.0)
    p.recompute()
    assert p.record is record  # processing only: the same record
    p.new_record.click()
    assert p.record is not record and p.seed == 2
    record, fdd = p.record, p.fdd  # a control: processed again on the worker, the plots keeping the last meanwhile
    p.noise.setValue(20.0)
    assert p.worker.busy and p.fdd is fdd
    p.worker.wait()
    assert p.record is record and p.fdd is not fdd, "the same record, processed again"
    # A chain of another size, and the method switched before it's processed: the last chain's modes aren't
    # compared with its (they were: a ValueError, shapes of 4 against 5)
    p.dof.setValue(5)
    p.method.setCurrentIndex(1 - p.method.currentIndex())
    p.method.setCurrentIndex(1 - p.method.currentIndex())
    p.worker.wait()
    assert p.results.table.rowCount() == 5
    p.dof.setValue(4)
    p.worker.wait()
    record = p.record

    # click on mode 1's peak: dropped; click there again: picked again
    vb = p.sv.getPlotItem().getViewBox()

    class Click:
        def __init__(self, x):
            lo, hi = vb.viewRange()[1]
            self.at = vb.mapViewToScene(QPointF(x, 0.5 * (lo + hi)))

        def scenePos(self):
            return self.at

    first = p.fdd.freqs[p.modes[0].line]
    p._on_sv_click(Click(first))
    assert len(p.modes) == 3 and p.peaks is not None
    p._on_sv_click(Click(first))
    assert len(p.modes) == 4
    p.auto_peaks.click()
    assert p.peaks is None

    for name in p.trials.combo.names:
        pick_trial(p, name)
        p.recompute()
        assert p.trials.note.text()
    pick_trial(p, "Forces at m3 only")
    p.recompute()
    assert p.input.currentText() == "m3" and "missed: mode 2" in p.results.notes.text()

    p.tabs.setCurrentWidget(p.efdd_tab)
    p.mode_pick.setCurrentIndex(1)
    assert p.selected == 1 and "Bell of" in p.efdd_note.text()

    # SSI, its stabilization diagram (click a pole to drop it, again to take it back), the machine
    pick_trial(p, "SSI on close, damped modes")
    p.recompute()
    assert p.method.currentText() == "SSI-cov" and p.rows.isVisible() and not p.mac_min.isVisible()
    assert p.readout.text().startswith("SSI-cov found: mode 1") and "mode 4" in p.readout.text()
    order, i = p.ssi_poles[0]
    p._on_pole_clicked(order, i)
    assert len(p.ssi) == 3 and p.ssi_picked is not None
    p._on_pole_clicked(order, i)
    assert len(p.ssi) == 4
    p.auto_peaks.click()
    assert p.ssi_picked is None
    p.tabs.setCurrentWidget(p.methods_tab)
    assert p.methods.rowCount() == 4 and p._hammer is not None
    assert p.methods.item(0, 4).text().startswith("1.1")  # the hammer test's mode 1
    pick_trial(p, "A machine near a mode")
    p.recompute()
    assert p.machine_hz.value() > 0 and p.method.currentText() == "FDD + EFDD"
    assert "<b>Harmonic</b> at" in p.readout.text() and "mode 2" not in p.readout.text()
    p.method.setCurrentText("SSI-cov")
    assert "mode 2" in p.readout.text()  # SSI fits mode 2 beside the sine

    w.sim_page.params.dof.setValue(3)  # the chain changes: the page follows
    app.processEvents()
    p.recompute()
    assert p.system.n == 3 and p.input.count() == 4 and p.record.y.shape[1] == 3
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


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
