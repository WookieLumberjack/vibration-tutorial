"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Nonlinear and flow group's pages: Duffing & Mathieu, Fluid–structure."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_duffing_page(app):
    """The Duffing page runs a sweep and draws it, starts the mass on a branch, pauses when a softening spring's mass
    escapes, and keeps going across a theme switch (what it draws and prints: test_view_models.py)."""
    from vib_tutorial.core.duffing import Sweep
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.duffing_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert not p.running and not p.loop.timer.isActive() and p.run_button.text() == "Start"  # at rest until started
    p.run_button.click()
    assert (
        p.running and p.loop.timer.isActive() and p.sim.drive.mode is Sweep.UP_DOWN and p.run_button.text() == "Pause"
    )
    p.loop.timer.stop()
    assert p.preset.currentText() == "Hardening spring: the jump" and p.frame_context() == p.preset.currentText()
    assert "3.64 and 4.45 Hz" in p.readout.text()
    for _ in range(12):  # a minute up the sweep (the whole sweep's readings: test_view_models.py)
        p.step(5.0)
    assert len(p.up_item.data) > 20 and not len(p.down_item.data) and len(p.now_item.data) == 1
    assert p.x_item.getData()[0].size <= 2 * 1200 + 2 and p.orbit_item.getData()[0].size > 0
    assert "Sweeping up" in p.drive_state.text() and "t = 60" in p.drive_state.text()
    # Its live plots' ranges hold the data but don't follow it every frame; the response's curves are held (#316 E7).
    from PySide6 import QtWidgets as Qw

    shown = (p.strip_y.shown, *(r.shown for r in p.phase_ranges))
    xs = p.x_item.getData()[1]
    assert shown[0][0] <= xs.min() and xs.max() <= shown[0][1]
    p.step(0.05)
    assert (p.strip_y.shown, *(r.shown for r in p.phase_ranges)) == shown
    assert p.stable_item.curve.cacheMode() == Qw.QGraphicsItem.CacheMode.DeviceCoordinateCache

    w.set_theme("Dark")
    p.step(1.0)
    w.set_theme("Light")

    p.preset.setCurrentText("Two stable states")
    assert p.sim.drive.mode is Sweep.HOLD and p.freq.value() == pytest.approx(4.0)
    assert all(b.isEnabled() for b in p.branch_buttons)
    p.start_on_branch(2)
    for _ in range(20):
        p.step(1.0)
    assert p.record.cycles[-1].amplitude == pytest.approx(0.0583, rel=0.02)  # stays on the upper branch
    assert len(p.record.section) >= 60 and np.ptp(np.array(p.record.section[-10:]), axis=0).max() < 1e-3  # one dot
    p.freq.setValue(5.0)  # outside the band: one amplitude
    assert not p.branch_buttons[1].isEnabled() and p.branch_buttons[0].isEnabled()

    p.preset.setCurrentText("Escape from the well")
    while p.running:
        p.step(5.0)
    assert p.sim.escaped and "ran away" in p.readout.text() and p.run_button.text() == "Resume"
    p.reset()
    assert (
        not p.running and not p.sim.escaped and p.sim.t == 0 and not p.record.cycles and p.run_button.text() == "Start"
    )

    p.stiffness.setValue(500.0)  # an edit: Custom, the points cleared, the curve redrawn
    assert p.preset.currentText() == "Custom" and p.sim.osc.stiffness == 500.0
    p.stiffness.setValue(0.0)  # a softening spring with nothing to soften: kept as it was
    assert p.sim.osc.stiffness == 500.0 and "keeps the last" in p.osc_info.text()
    w.close()


def test_mathieu_on_the_duffing_page(app):
    """Pumped, the page draws the half-harmonic branches and measures the ½X swing, its branch buttons start the
    pump's swings, the Ince–Strutt chart shows the tongues and a click pumps there, and a linear spring's swing
    grows until the page pauses."""
    from PySide6.QtCore import QPointF

    from vib_tutorial.core.duffing import Sweep
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.duffing_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    p.loop.timer.stop()
    assert w.pages.tabText(w.pages.currentIndex()) == "Duffing && Mathieu"

    p.preset.setCurrentText("Parametric resonance, hardening")
    assert p.pumped_only and p.sim.drive.mode is Sweep.HOLD
    names = [label.text for _, label in p.legend.items]
    assert "Pumped, ½X" in names and "Sweeping up" not in names
    assert [b.isEnabled() for b in p.branch_buttons] == [True, False, True]  # rest, the swing
    for _ in range(30):
        p.step(2.0)
    assert p.record.cycles[-1].half == pytest.approx(0.0275, rel=0.02)
    assert len(p.half_items["hold"].data) > 50 and not len(p.hold_item.data)
    p.start_on_branch(0)  # back to rest: unstable, so the noise grows again
    assert p.sim.x == 0 and p.sim.v == 0

    p.tabs.setCurrentWidget(p.chart_tab)
    assert p.chart_image.image is not None and p.chart_image.image.shape == (186, 61)
    assert "rest is unstable" in p.chart_note.text()
    vb = p.chart.getPlotItem().getViewBox()

    class Click:
        def scenePos(self):
            return vb.mapViewToScene(QPointF(1.0, 0.8))

    p._on_chart_click(Click())  # the second tongue, at the natural frequency
    assert p.pump.value() == pytest.approx(0.8) and p.freq.value() == pytest.approx(3.183, abs=1e-3)
    assert p.preset.currentText() == "Custom" and "rest is unstable" in p.chart_note.text()
    p.damping.setValue(4.0)  # more damping lifts the tongue off the pump
    assert "rest is stable" in p.chart_note.text()

    p.preset.setCurrentText("Parametric resonance")
    while p.running:
        p.step(5.0)
    assert p.sim.escaped and "without bound" in p.readout.text() and "km" in p.readout.text()

    p.preset.setCurrentText("Parametric sweep: the jump")
    assert p.sim.drive.mode is Sweep.DOWN_UP and p.sim.drive.leg == "down" and p.freq.value() == 8.0
    w.set_theme("Dark")
    p.step(1.0)
    w.close()


def test_fluid_plates_modes_work_on_their_worker(main_window, app):
    """A plate control changed with the Plate tab showing: its modes (0.3 s for a new plate) on the worker, the
    tab keeping its note and dots meanwhile; the tab picked after a change works them out now (#409 P-13)."""
    from vib_tutorial.gui.fluid_structure import TAB_BODY, TAB_PLATE

    w = main_window
    p = w.fluid_page
    w.pages.setCurrentWidget(p)
    p.tabs.setCurrentIndex(TAB_PLATE)
    app.processEvents()
    note = p.plate_note.text()
    p.side_a.setValue(p.side_a.value() * 1.3)
    assert p.plate_worker.busy and p.modes is None and p.plate_note.text() == note
    p.plate_worker.wait()
    assert p.modes is not None and p.plate_note.text() != note
    p.tabs.setCurrentIndex(TAB_BODY)
    p.side_b.setValue(p.side_b.value() * 1.2)  # hidden: nothing asked for until it shows
    assert not p.plate_worker.busy and p.modes is None
    p.tabs.setCurrentIndex(TAB_PLATE)
    assert p.modes is not None and not p.plate_worker.busy


def test_duffings_chart_works_out_on_its_worker_after_the_damping_changes(main_window, app):
    """The Ince–Strutt chart (~0.1 s) on the worker after the damping's change, the chart keeping the last
    meanwhile; picking its tab works it out now (#409 P-18)."""
    w = main_window
    p = w.duffing_page
    w.pages.setCurrentWidget(p)
    p.tabs.setCurrentWidget(p.chart_tab)
    app.processEvents()
    assert p._chart_zeta == p.sim.osc.zeta and not p.chart_worker.busy
    p.damping.setValue(p.damping.value() * 1.5)
    assert p.chart_worker.busy
    p.chart_worker.wait()
    assert p._chart_zeta == p.sim.osc.zeta and not p.chart_worker.busy
    p.tabs.setCurrentIndex(0)
    p.damping.setValue(p.damping.value() * 1.5)  # hidden: nothing asked for
    assert not p.chart_worker.busy
    p.tabs.setCurrentWidget(p.chart_tab)  # picked: now
    assert p._chart_zeta == p.sim.osc.zeta and not p.chart_worker.busy
