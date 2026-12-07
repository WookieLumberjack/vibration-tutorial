"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Rotating machines group's pages: Gyroscope, Torsional vibration, Jeffcott rotor, Rotor builder."""

import math
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.view_models.components import SHOWS  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_rotor_page(app):
    from vib_tutorial.core.rotor import Bearing, RotorSystem
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.course.style import colors
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    # The page opens with its analysis on its way from the worker; work it out here instead.
    assert p.campbell is None and "working them out" in p.crit_label.text()
    p._refresh_analysis()
    w.sim_page.params.dof.setValue(3)  # the chain's edits leave the rotor alone
    assert p.sim.system == RotorSystem()

    # It ramps toward the target and the plots fill.
    p.set_target_rpm(1500.0)
    assert p.sim.target == pytest.approx(1500.0 / RPM)
    for _ in range(40):
        p.step(0.05)
    assert 0 < p.sim.omega <= p.sim.target and p.history.size > 0
    assert p.orbits.trails[1].getData()[0].size > 0
    assert "rpm" in p.readout.text()
    assert "1,584 rpm" in p.crit_label.text() and "forward" in p.crit_label.text()
    assert not p.orbits.plots[2].isVisible()  # midspan is the disk

    # A run-up and coast-down, tracked once per revolution onto the Bode and polar plots.
    p.ramp.setValue(5000.0)
    p.sweep_from.setValue(1200.0)
    p.sweep_to.setValue(2000.0)
    p.start_sweep()
    assert p.tabs.current_page() is p.bode.parentWidget() and not p.ramp.isEnabled()
    assert p.sweep_button.text() == "Stop sweep"
    for _ in range(100):
        if p.run_up is None:
            break
        p.step(0.05)
    assert p.run_up is None and len(p.sweeps) == 2 and p.ramp.isEnabled()
    assert p.target_rpm.value() == pytest.approx(1200.0) and p.sim.omega == pytest.approx(1200.0 / RPM)
    assert p.sweep_plots.curves[0].amp.getData()[0].size > 3
    summary = p.sweep_summary.text()
    assert "Run-up 5,000 rpm/s" in summary and "Coast-down 5,000 rpm/s" in summary and "1,590 rpm" in summary
    # Another station and direction redraw the same sweeps.
    p.probe_station.setCurrentIndex(0)
    p.probe_direction.setCurrentIndex(2)
    assert "bearing a, orbit" in p.sweep_summary.text()
    assert p.polar.steady.getData()[0].size > 0 and p.polar.mark_labels
    # Held, a second sweep adds to the first; taking over the speed stops it, its legs so far kept.
    p.start_sweep()
    for _ in range(30):
        if len(p.sweeps) == 3:
            break
        p.step(0.02)
    assert p.run_up is not None and len(p.sweeps) == 3
    p.set_target_rpm(1500.0)
    assert p.run_up is None and len(p.sweeps) == 3 and p.sim.target == pytest.approx(1500.0 / RPM)
    assert p.target_rpm.value() == 1500.0
    # Not held, a new sweep replaces them; Clear takes them all off.
    p.hold_sweeps.setChecked(False)
    p.start_sweep()
    assert p.sweeps == [] and len(p.sweep_plots.curves) == 0
    p.step(0.05)
    p.clear_sweeps()
    assert p.run_up is None and not p.sweeps and "sweep" not in p.sweep_status.text()
    p.ramp.setValue(500.0)

    # Off center, anisotropic, different bearings: the panels describe it and the analysis follows.
    p.editor.position.setValue(0.3)
    p.editor.isotropic.setChecked(False)
    p.editor.bearing_rows[0][1].setValue(8e4)
    p.editor.same_bearings.setChecked(False)
    p.editor.bearing_rows[1][0].setValue(3e4)
    s = p.sim.system
    assert s.position == 0.3 and s.bearing_a.ky == 8e4 and s.bearing_b.kx == 3e4 and s.bearing_b.ky == 8e4
    assert p.orbits.plots[2].isVisible()
    p._refresh_analysis()
    assert len(p.campbell.criticals) >= 2
    p.tap()
    for _ in range(5):
        p.step(0.05)
    assert np.isfinite(p.sim.state).all()

    # The matrices at the current speed.
    p.tabs.show_page(p.matrices)
    html = p.matrices.toHtml()
    assert "Ω G" in html and "backward" in html

    # Dragging the speed line on the Campbell diagram sets the target.
    p.campbell_plot.speed_dragged.emit(2500.0)
    assert p.target_rpm.value() == 2500.0 and p.speed_slider.value() == 2500

    # Themes reach the view, and set_system round-trips through the panels.
    w.set_theme("Dark")
    assert p.view.shaft.opts["pen"].color().name() == colors.structure
    bearing = Bearing(kx=2e4, ky=8e4, cx=20.0, cy=20.0)
    system = RotorSystem(
        position=0.4,
        bearing_a=bearing,
        bearing_b=bearing,
        unbalance=5e-5,
        bow=30e-6,
        bow_angle=math.radians(45.0),
        skew=math.radians(0.2),
        skew_angle=math.radians(-90.0),
    )
    p.set_system(system)
    assert p.sim.system == system and not p.editor.isotropic.isChecked() and p.editor.same_bearings.isChecked()
    p.reset()
    assert p.sim.t == 0.0 and p.history.size == 0
    assert p.sim.q[1] == pytest.approx(30e-6 * math.cos(math.radians(45.0)))  # at rest in its bowed shape
    p._refresh_analysis()
    assert abs(p._steady_vectors[0, 1, 0]) == pytest.approx(30e-6, rel=1e-2)  # the slow-roll runout
    w.set_theme("Light")

    # Gravity: the rotor rests sagged and whirls about the sag; unticking Static sag draws the vibration.
    p.set_system(RotorSystem())
    assert not p.show_sag.isEnabled()
    p.editor.gravity.setChecked(True)
    assert p.sim.system.gravity == pytest.approx(9.81) and p.show_sag.isEnabled()
    assert "Static sag at rest: disk 378 µm" in p.editor.shaft_note.text()
    p.reset()
    sag = p.sim.system.static_deflection()
    np.testing.assert_allclose(p.sim.q, sag)
    p.ramp.setValue(5000.0)
    p.set_target_rpm(1200.0)
    for _ in range(30):
        p.step(0.05)
    disc = p.orbits.trails[1].getData()
    assert np.mean(disc[1]) == pytest.approx(sag[5], rel=0.05)  # below the center
    p.show_sag.setChecked(False)
    disc = p.orbits.trails[1].getData()
    assert abs(np.mean(disc[1])) < 0.1 * abs(sag[5])
    assert "about its sag" in p.readout.text()
    p.editor.gravity.setChecked(False)
    assert not p.show_sag.isEnabled()

    # Balancing: a hidden unbalance, found in four measured steps and canceled by one weight.
    p.set_system(RotorSystem())
    b = p.balancing
    b._rng = np.random.default_rng(3)
    b.new_mystery()
    hidden_u = p.sim.system.mass_unbalance
    assert p.editor.unbalance.text() == "hidden" and not p.editor.unbalance.isEnabled() and not p.view.show_heavy
    p.tabs.show_page(p.matrices)
    p._refresh_matrices()
    assert "hidden" in p.matrices.toPlainText() and f"{abs(hidden_u) * 1e6:.4g} g·mm" not in p.matrices.toPlainText()
    p.tabs.show_page(b)
    p.ramp.setValue(5000.0)
    for _i, button in enumerate(b.step_buttons):
        assert button.isEnabled()
        button.click()
        assert p.measurement is not None and not button.isEnabled()
        for _ in range(400):
            p.step(0.05)
            if p.measurement is None:
                break
        assert p.measurement is None
    assert len(p.sim.system.weights) == 1  # the trial is off, the correction on
    assert p.sim.system.mass_unbalance == pytest.approx(0.0, abs=0.02 * abs(hidden_u))
    assert abs(b.reading("verify")) < 0.02 * abs(b.reading("found"))
    assert "Correction" in b.results.text() and "Check" in b.results.text()
    b.station.setCurrentIndex(1)  # the readings are kept at every station: switch the probe after
    assert abs(b.reading("verify")) < 0.02 * abs(b.reading("found"))
    p.reveal_unbalance()
    assert p.editor.unbalance.isEnabled() and p.editor.unbalance.value() == pytest.approx(abs(hidden_u) * 1e6, abs=0.05)
    assert p.view.show_heavy and b.show_heavy.isChecked()
    b.remove_weights()
    assert p.sim.system.weights == () and b.reading("found") is None
    # Two planes on the disk's faces: a hidden unbalance and skew, canceled at every speed in five steps.
    p.set_system(RotorSystem(position=0.3))
    b.mode.setCurrentIndex(1)
    assert len(b.step_buttons) == 5 and b.station2.isVisible() == b.station.isVisible()
    b.new_mystery()
    hidden = p.sim.system
    assert hidden.skew > 0 and p.editor.skew.text() == "hidden" and not p.editor.skew.isEnabled()
    p.tabs.show_page(p.matrices)
    p._refresh_matrices()
    assert "skew τ (hidden)" in p.matrices.toPlainText()
    p.tabs.show_page(b)
    for button in b.step_buttons:
        button.click()
        for _ in range(400):
            p.step(0.05)
            if p.measurement is None:
                break
        assert p.measurement is None
    s = p.sim.system
    assert s.weights == () and len(s.plane_weights) == 2 and all(w.disc for w in s.plane_weights)
    assert abs(s.mass_unbalance) < 0.02 * abs(hidden.mass_unbalance)
    # The faces are close, cond(α) ≈ 28, so the measured readings' small errors grow in the couple.
    assert abs(s.couple_unbalance) < 0.05 * abs(hidden.couple_unbalance)
    slow = b.readings("slow")
    assert np.all(np.abs(b.readings("verify") - slow) < 0.03 * np.abs(b.readings("found") - slow))
    assert "influence matrix" in b.results.text().lower() and "W<sub>c2</sub>" in b.results.text()
    p.reveal_unbalance()
    assert p.editor.skew.isEnabled() and p.editor.skew.value() == pytest.approx(math.degrees(hidden.skew), abs=1e-3)
    # The planes changed: the trial runs no longer apply.
    b.mode.setCurrentIndex(2)
    assert b.reading("trial") is None and b.reading("found") is not None
    assert not b._buttons["verify"].isEnabled()
    b.remove_weights()
    assert p.sim.system.plane_weights == ()
    b.mode.setCurrentIndex(0)

    # Taking over the speed cancels a measurement.
    b.step_buttons[1].click()
    p.set_target_rpm(700.0)
    assert p.measurement is None and b.step_buttons[1].isEnabled()

    # Stability: internal damping makes it unstable above an onset speed, marked on the Campbell
    # diagram and the stability map; past it a tap grows at the natural frequency until it pauses.
    p.set_system(RotorSystem())
    assert "stable up to 10,000 rpm" in p.crit_label.text() and not p.campbell_plot.onset_line.isVisible()
    p.editor.internal_damping.setValue(20.0)
    p._refresh_analysis()
    assert p.sim.system.internal_damping == 20.0
    assert "unstable above 3,910 rpm" in p.crit_label.text() and "3,910 rpm" in p.stability_note.text()
    assert p.campbell_plot.onset_line.isVisible() and p.campbell_plot.unstable.getData()[0].size > 0
    assert p.stability_map.onset_line.value() == pytest.approx(3910, abs=5)
    p.measure.setCurrentIndex(1)
    assert "Log decrement" in p.stability_map.plot.getAxis("left").labelText
    p.tabs.show_page(p.spectrum.parentWidget())
    p.ramp.setValue(20_000.0)
    p.set_target_rpm(5000.0)
    p.running = True
    for _ in range(20):
        p.step(0.05)
    p.tap()
    for _ in range(200):
        p.step(0.05)
        if p.rubbed:
            break
    assert p.rubbed and not p.running and p.run_button.text() == "Resume" and "Paused" in p.readout.text()
    assert "unstable" in p.readout.text() and "heavy spot leads" not in p.readout.text()
    freqs, amps = p.spectrum.curve.getData()
    assert freqs.size and 20 < freqs[np.argmax(amps)] < 35  # forward, at the natural frequency
    p.reset()
    assert not p.rubbed
    # The cross-coupling goes through the panels and round-trips.
    p.editor.bearing_rows[0][5].setValue(1.5e4)
    assert p.sim.system.bearing_a.kxy == 1.5e4 and p.sim.system.bearing_b.kxy == 1.5e4  # B same as A
    system = RotorSystem(bearing_a=Bearing(kxy=-2e3), bearing_b=Bearing(kxy=5e3), internal_damping=7.5)
    p.set_system(system)
    assert p.sim.system == system
    p.tabs.show_page(p.matrices)
    assert "Ω H" in p.matrices.toHtml()


def test_rotor_presets_speed_range_and_overhung_disc(app):
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.rotor import CUSTOM

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    # The defaults are the classic preset.
    assert p.preset_name() == "Classic Jeffcott rotor" and "1584 rpm" in p.trials.note.text()

    # Each preset loads its rotor, speed range and target, from rest, and the panels show it exactly.
    for preset in p.presets:
        p.load_preset(preset.name)
        p._refresh_analysis()
        assert p.preset_name() == preset.name
        assert p.top_rpm == preset.top_rpm and p.speed_slider.maximum() == int(preset.top_rpm)
        assert p.sim.target == pytest.approx(preset.target_rpm / RPM) and p.sim.t == 0.0
        assert p.campbell.omega[-1] == pytest.approx(preset.top_rpm / RPM)
        for _ in range(5):
            p.step(0.02)

    # The overhung rotor: the disk past bearing B, drawn beyond it; one forward critical.
    p.load_preset("Overhung rotor")
    p._refresh_analysis()
    assert p.sim.system.overhung and "3EI/(c²(L + c))" in p.editor.shaft_note.text()
    assert "1,284 rpm" in p.crit_label.text()
    disc, bearing_b = p.view._z(p.sim.system.a), p.view._z(p.sim.system.length)
    assert disc > bearing_b and disc == pytest.approx(2.0)  # the overhang's end is the shaft's end
    p.tabs.show_page(p.matrices)
    assert "overhang" in p.matrices.toHtml()
    # Editing a parameter makes it the user's own rotor.
    p.editor.disc_mass.setValue(2.0)
    assert p.preset_name() == CUSTOM

    # The position steps over the bearings, and a typed value on one is moved off it.
    p.set_system(RotorSystem(position=0.95))
    p.editor.position.stepBy(1)
    assert p.editor.position.value() == pytest.approx(1.05) and p.sim.system.position == pytest.approx(1.05)
    p.editor.position.setValue(0.0)
    assert p.sim.system.position == pytest.approx(0.02)

    # The speed range: the controls and the analysis follow it, and a target above it comes down.
    p.set_target_rpm(8000.0)
    p.top_speed.setValue(4000.0)
    p._refresh_analysis()
    assert p.target_rpm.value() == 4000.0 and p.sim.target == pytest.approx(4000.0 / RPM)
    assert p.sweep_to.maximum() == 4000.0 and p.campbell.omega[-1] == pytest.approx(4000.0 / RPM)
    p.top_speed.setValue(30_000.0)
    p._refresh_analysis()
    assert p.speed_slider.maximum() == 30_000 and "up to 30,000 rpm" in p.crit_label.text()
    # The order lines are drawn on request.
    assert not p.campbell_plot.orders[2.0].isVisible()
    p.order_boxes[2.0].setChecked(True)
    p.order_boxes[0.5].setChecked(True)
    assert p.campbell_plot.orders[2.0].isVisible() and p.campbell_plot.order_labels[0.5].isVisible()
    x, y = p.campbell_plot.orders[0.5].getData()
    assert x[-1] == 30_000.0 and y[-1] == pytest.approx(0.5 * 30_000.0 / 60.0)

    # The swirl ratio goes through the panel (B follows A) and onto the stability note.
    p.editor.bearing_rows[0][6].setValue(0.5)
    assert p.sim.system.bearing_a.swirl == 0.5 == p.sim.system.bearing_b.swirl
    p._refresh_analysis()
    assert "swirl λ = 0.5" in p.stability_note.text() and "unstable above" in p.stability_note.text()


def test_rotor_waterfall(app):
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    p.load_preset("Overhung rotor")
    p._refresh_analysis()
    plot = p.waterfall_tab.plot
    p.tabs.show_page(plot.parentWidget())
    assert "No run-up" in p.waterfall_tab.note.text()
    # Repeated taps through a run-up: a cascade of spectra, one per half block, at rising speeds.
    p.ramp.setValue(1000.0)
    p.repeat_taps.setChecked(True)
    p.set_target_rpm(2000.0)
    while p.sim.omega < p.sim.target:
        p.step(0.05)
    blocks = p.waterfall_tab.waterfall.latest_ramp(up=True)
    shown = [line for line in plot.lines if line.isVisible()]
    assert len(blocks) >= 6 and len(shown) == len(blocks)
    assert f"{len(blocks)} full spectra of the disk orbit" in p.waterfall_tab.note.text()
    assert "Tap the disk every" not in p.waterfall_tab.note.text()  # already ticked
    speeds = [b.omega * RPM for b in blocks]
    assert speeds == sorted(speeds) and plot.plot.getAxis("left").labelText == "Spin speed"
    x, y = plot.sync.getData()
    assert x == pytest.approx(np.array(speeds) / 60.0) and y == pytest.approx(speeds)
    assert plot.forward.getData()[0].size and plot.backward.getData()[0].size
    # Unticked, the marks go; against time every block is drawn.
    p.waterfall_tab.marks.setChecked(False)
    assert not plot.sync.getData()[0].size and not plot.forward.getData()[0].size
    p.waterfall_tab.against.setCurrentIndex(2)
    assert plot.plot.getAxis("left").labelText == "Time"
    assert sum(line.isVisible() for line in plot.lines) == len(p.waterfall_tab.waterfall.blocks)
    p.waterfall_tab.scale.setCurrentIndex(1)
    w.set_theme("Dark")
    # New blocks are drawn as they come; a new rotor, block length or Reset starts again.
    n = len(p.waterfall_tab.waterfall.blocks)
    for _ in range(10):
        p.step(0.05)
    assert len(p.waterfall_tab.waterfall.blocks) > n
    assert sum(line.isVisible() for line in plot.lines) == len(p.waterfall_tab.waterfall.blocks)
    p.waterfall_tab.block.setValue(0.25)
    assert not p.waterfall_tab.waterfall.blocks and p.waterfall_tab.waterfall.block == 0.25
    p.step(0.5)
    assert p.waterfall_tab.waterfall.blocks
    p.editor.disc_mass.setValue(2.0)
    assert not p.waterfall_tab.waterfall.blocks and p.waterfall_tab.waterfall.system.disc_mass == 2.0
    p.step(0.5)
    p.reset()
    assert not p.waterfall_tab.waterfall.blocks and "first 0.25 s block" in p.waterfall_tab.note.text()


def test_rotor_shaft_mass(app):
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    p._refresh_analysis()
    assert not p.editor.elements.isEnabled() and not p.campbell_plot.reference[0:1]
    p.set_target_rpm(1500.0)
    p.step(0.2)
    # Ticked: the shaft has mass, the stations keep their motion and the massless model is drawn dashed.
    p.editor.shaft_mass.setChecked(True)
    p._refresh_analysis()
    s = p.sim.system
    assert s.density == 7850.0 and s.n_dof > 8 and p.sim.q.size == s.n_dof
    assert p.editor.elements.isEnabled() and "Shaft 0.308 kg" in p.editor.shaft_note.text()
    assert any(line.isVisible() for line in p.campbell_plot.reference)
    assert "With a massless shaft (the Jeffcott model, dashed): 1,584 rpm" in p.crit_label.text()
    assert "1,458 rpm" in p.crit_label.text()
    p.step(0.2)
    p.tabs.show_page(p.matrices)
    p._refresh_matrices()
    html = p.matrices.toHtml()
    text = p.matrices.toPlainText()
    assert "ξ" in html and "Craig–Bampton" in text and f"A is {2 * s.n_dof} × {2 * s.n_dof}" in text
    assert f"modal coordinates ξ, {s.modes_kept} in each plane" in text
    p.editor.mass_matrix.setCurrentIndex(1)
    assert p.sim.system.lumped
    p.editor.elements.setValue(4)
    assert p.sim.system.nodes.size == 5
    w.set_theme("Dark")
    # The preset, and back to a massless shaft: whatever the mesh, the classic preset again.
    p.load_preset("Long shaft, with its mass")
    assert (
        p.editor.shaft_mass.isChecked() and p.editor.elements.value() == 8 and p.editor.mass_matrix.currentIndex() == 0
    )
    p.step(0.2)
    p.load_preset("Classic Jeffcott rotor")
    assert not p.editor.shaft_mass.isChecked() and p.sim.q.size == 8
    p.editor.elements.setValue(12)
    assert p.preset_name() == "Classic Jeffcott rotor"
    p._refresh_analysis()
    assert not any(line.isVisible() for line in p.campbell_plot.reference)
    p.set_system(RotorSystem(density=2700.0, elements=6, lumped=True))
    assert (
        p.editor.density.value() == 2700.0
        and p.editor.elements.value() == 6
        and p.editor.mass_matrix.currentIndex() == 1
    )


def test_rotor_asymmetric_shaft(app):
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    p.load_preset("Two-pole rotor (asymmetric shaft)")
    p._refresh_analysis()
    s = p.sim.system
    assert s.asymmetry == pytest.approx(0.15) and p.editor.asymmetry.value() == pytest.approx(15.0)
    assert "Asymmetric: EI" in p.editor.shaft_note.text()
    assert "unstable from 1,527 to 1,631 rpm" in p.crit_label.text()
    assert "1,491 rpm" in p.crit_label.text() and "1,665 rpm" in p.crit_label.text()
    assert p.campbell_plot.end_line.isVisible() and p.stability_map.end_line.isVisible()
    assert p.stability_map.end_line.value() == pytest.approx(1631, abs=1)
    # The Bode plot tracks 2X: gravity's steady state peaks at the gravity critical.
    p.probe_direction.setCurrentIndex(2)
    p.probe_order.setCurrentIndex(1)
    p.sweep_from.setValue(700.0)
    p.sweep_to.setValue(850.0)
    assert "2X amplitude" in p.bode.amp.getAxis("left").labelText
    text = p.sweep_summary.text()
    assert "peak 447 µm at 785 rpm" in text and "critical speed 1,491 rpm" in text and "gravity critical" in text
    p.ramp.setValue(2000.0)
    p.start_sweep()
    for _ in range(400):
        if p.run_up is None:
            break
        p.step(0.05)
    assert p.run_up is None and len(p.sweeps) == 2 and len(p.sweeps[0].vectors2) == len(p.sweeps[0])
    assert "2X peak" in p.sweep_summary.text()
    # The 3D view draws the stiff axis; the readout drops the heavy spot's lag, which 2X swamps.
    assert p.view.stiff_axis.getData()[0].size == 2
    assert "heavy spot leads" not in p.readout.text()
    # The asymmetry chart fills in while the stability tab shows it.
    p.tabs.show_page(p.spectrum.parentWidget())
    p.measure.setCurrentIndex(2)
    assert p.stability_stack.currentWidget() is p.asymmetry_plot and p.asym_chart is not None
    chart = p.asym_chart
    for _ in range(5):
        p._draw()
    assert chart._next > 0 and "Working it out" in p.stability_note.text()
    p.editor.asymmetry.setValue(10.0)  # only the asymmetry: the same chart
    p._refresh_analysis()
    p._draw()
    assert p.asym_chart is chart and p.asymmetry_plot.here[1] == pytest.approx(0.1)
    chart.run()
    p._draw()
    assert p.asymmetry_plot.drawn == chart.growth.size and "Working it out" not in p.stability_note.text()
    p.editor.disc_mass.setValue(1.2)  # a new rotor: a new chart
    p._refresh_analysis()
    assert p.asym_chart is not chart
    w.set_theme("Dark")
    p.measure.setCurrentIndex(0)
    assert p.stability_stack.currentWidget() is p.stability_map
    # The matrices tab shows the turning stiffness.
    p.tabs.show_page(p.matrices)
    p._refresh_matrices()
    text = p.matrices.toPlainText()
    assert "ΔK(φ)" in text and "Floquet" in text
    p.set_system(RotorSystem())
    p._refresh_analysis()
    p._draw()
    assert p.editor.asymmetry.value() == 0.0 and not len(p.view.stiff_axis.getData()[0])
    assert p.probe_order.currentIndex() == 1
    assert "nothing drives 2X on a round shaft" in p.sweep_summary.text()


def test_rotor_cracked_shaft(app):
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    p.load_preset("Cracked shaft (breathing crack)")
    p._refresh_analysis()
    s = p.sim.system
    assert p.preset_name() == "Cracked shaft (breathing crack)"
    assert (
        s.crack.depth == pytest.approx(0.4)
        and s.crack.breathing
        and p.editor.crack_depth.value() == pytest.approx(40.0)
    )
    assert "Crack 40% deep" in p.editor.shaft_note.text() and "opened by the weight" in p.editor.shaft_note.text()
    assert "1,562 rpm" in p.crit_label.text() and "1,574 rpm" in p.crit_label.text()
    # The Bode plot tracks 3X: the weight drives it most near a third of the critical speed.
    p.probe_direction.setCurrentIndex(2)
    p.probe_order.setCurrentIndex(2)
    p.sweep_from.setValue(450.0)
    p.sweep_to.setValue(600.0)
    assert "3X amplitude" in p.bode.amp.getAxis("left").labelText
    text = p.sweep_summary.text()
    assert "peak 18.6 µm at 522 rpm" in text and "a third of the critical speed 1,562 rpm" in text
    p.ramp.setValue(2000.0)
    p.start_sweep()
    for _ in range(400):
        if p.run_up is None:
            break
        p.step(0.05)
    assert p.run_up is None and len(p.sweeps) == 2 and len(p.sweeps[0].vectors3) == len(p.sweeps[0])
    assert "3X peak" in p.sweep_summary.text()
    # The 3D view draws the crack; the spectrum marks +2X and +3X.
    p._draw()
    assert p.view.crack_mark.getData()[0].size == 2
    assert "heavy spot leads" not in p.readout.text()
    p.tabs.show_page(p.spectrum.parentWidget())
    p._draw_spectrum()
    assert all(line.isVisible() for line in p.spectrum.sync)
    w.set_theme("Dark")
    # The matrices tab explains the crack.
    p.tabs.show_page(p.matrices)
    p._refresh_matrices()
    text = p.matrices.toPlainText()
    assert "The crack" in text and "It breathes" in text and "Floquet" in text
    # Held open: a softened asymmetric shaft, no 3X.
    p.editor.crack_breathing.setChecked(False)
    p._refresh_analysis()
    assert not p.sim.system.crack.breathing and p.sim.system.spacing == 2
    assert "nothing drives 3X on an asymmetric shaft" in p.sweep_summary.text()
    # A vertical rotor: nothing opens a breathing crack.
    p.editor.crack_breathing.setChecked(True)
    p.editor.gravity.setChecked(False)
    p._refresh_analysis()
    assert not p.sim.system.periodic and "but shut" in p.editor.shaft_note.text()
    # A crack is kept inside the shaft, and depth 0 takes it away.
    p.editor.crack_position.setValue(1.5)
    assert p.sim.system.crack.position < 1.0
    p.editor.crack_depth.setValue(0.0)
    assert p.sim.system.crack is None and not p.editor.crack_angle.isEnabled()
    p.set_system(RotorSystem())
    p._refresh_analysis()
    p._draw()
    assert not len(p.view.crack_mark.getData()[0])


def test_rotor_hidden_tabs_draw_when_shown(app, monkeypatch):
    """The Balancing and bearing tabs draw only while they show: a preset loaded meanwhile is drawn when
    the tab shows, once, while the state they keep (the load box, the buttons) follows at once."""
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.rotor_balance import BalancingPanel
    from vib_tutorial.gui.rotor_bearing import BearingPanel

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    drawn = []
    for cls, name in ((BearingPanel, "_draw_locus"), (BalancingPanel, "_draw_curves")):
        draw = getattr(cls, name)
        monkeypatch.setattr(cls, name, lambda self, *a, draw=draw, name=name: (drawn.append(name), draw(self, *a)))
    p.load_preset("Journal bearings (oil whip)")
    p._refresh_analysis()
    s = p.sim.system
    assert not drawn and p.bearing_panel.drawing.stale and p.balancing.drawing.stale
    assert p.bearing_panel.load.value() == pytest.approx(abs(s.bearing_loads[0]), abs=0.01)
    p.tabs.show_page(p.bearing_panel)
    assert (
        drawn == ["_draw_locus"] and not p.bearing_panel.drawing.stale and "At rest" in p.bearing_panel.readout.text()
    )
    p.tabs.show_page(p.balancing)
    assert drawn == ["_draw_locus", "_draw_curves"] and not p.balancing.drawing.stale
    p.tabs.show_page(p.bearing_panel)  # nothing changed meanwhile
    assert drawn == ["_draw_locus", "_draw_curves"] and p.tabs.current_page() is p.bearing_panel
    # Another group in front: the bearing tab is still its own group's current one, so not isHidden().
    p.tabs.show_page(p.campbell_plot.parentWidget())
    assert not p.bearing_panel.isHidden() and p.tabs.current_page() is not p.bearing_panel
    p.load_preset("Classic Jeffcott rotor")
    p._refresh_analysis()
    assert drawn == ["_draw_locus", "_draw_curves"] and p.bearing_panel.drawing.stale
    p.tabs.show_page(p.bearing_panel)
    assert drawn[-1] == "_draw_locus" and not p.bearing_panel.drawing.stale
    w.close()


def test_rotor_fluid_film_bearing(app):
    from vib_tutorial.core.fluid_bearing import JournalBearing
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    panel = p.bearing_panel
    p.tabs.show_page(panel)
    app.processEvents()
    assert panel.bearing() == JournalBearing()
    assert "At rest" in panel.readout.text() and "21,3" in panel.readout.text()  # stable over the range
    assert not panel.unstable_path.getData()[0].size
    # At speed: the readings follow the rotor, the dot moves off the bottom, the speed line is drawn.
    p.set_target_rpm(3000.0)
    while p.sim.omega < p.sim.target:
        p.step(0.5)
    p._draw()
    assert "At 3,000 rpm" in panel.readout.text() and "= 0.50: the swirl ratio λ" in panel.readout.text()
    x, y = panel.dot.getData()
    assert x[0] > 0.0 and -1.0 < y[0] < 0.0
    assert panel.speed_lines[0].value() == pytest.approx(3000.0)
    # A looser bearing on a wider range: a rigid rotor whirls inside it, drawn red on the locus.
    panel.set_bearing(JournalBearing(clearance=60e-6))
    p.set_top_rpm(20_000.0)
    assert panel.unstable_path.getData()[0].size and "whirls unstably" in panel.readout.text()
    # Against S(L/D)²: log scales, dashed negative parts, the speed line at log10(S(L/D)²).
    panel.against.setCurrentIndex(1)
    assert panel.k_plot.ctrl.logXCheck.isChecked()
    s = panel.bearing().sommerfeld(3000.0 / 60.0 * 2.0 * 3.141592653589793) * 0.5**2
    assert panel.speed_lines[1].value() == pytest.approx(math.log10(s))
    pos, neg = panel.k_curves[2]  # k_yx: negative throughout
    assert np.isnan(pos.getData()[1]).all() and np.isfinite(neg.getData()[1]).all()
    panel.against.setCurrentIndex(0)
    assert not panel.k_plot.ctrl.logXCheck.isChecked()
    # A long bearing is flagged.
    panel.length.setValue(20.0)
    assert "L<sub>b</sub>/D<sub>b</sub> = 2" in panel.note.text()
    w.set_theme("Dark")


def test_rotor_on_oil_film_bearings(app):
    from vib_tutorial.core.fluid_bearing import JournalBearing
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.rotor import CUSTOM
    from vib_tutorial.gui.rotor_editor import FILMS, SPRINGS

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    panel = p.bearing_panel
    # The preset runs on the tab's bearing, each journal under its share of the weight.
    p.load_preset("Journal bearings (oil whip)")
    p._refresh_analysis()
    s = p.sim.system
    assert s.films and p.editor.supports.currentIndex() == FILMS and p.preset_name() == "Journal bearings (oil whip)"
    assert s.whole_films and p.editor.nonlinear_film.isChecked() and p.editor.nonlinear_film.isEnabled()
    row = p.editor.bearing_rows[0]
    assert row[4].isEnabled() and not any(row[c].isEnabled() for c in (0, 1, 2, 3, 5, 6))
    assert panel.loads == s.bearing_loads and not panel.load.isEnabled() and panel.which.isVisibleTo(panel)
    assert panel.load.value() == pytest.approx(abs(s.bearing_loads[0]), abs=0.01)
    assert panel.onset is not None and round(panel.onset.omega * RPM) == 3576
    p.tabs.show_page(panel)
    p._draw()
    assert "goes unstable at <b>3,576 rpm</b>" in panel.readout.text()
    assert "oil-film bearings" in p._stability_note()
    p.tabs.show_page(p.matrices)
    assert "The oil films" in p.matrices.toHtml()
    # Changing the bearing on the tab changes the rotor's (and makes it the user's own rotor).
    panel.clearance.setValue(20.0)
    assert p.sim.system.bearing_a.film.clearance == pytest.approx(20e-6)
    assert p.preset_name() == CUSTOM
    panel.set_bearing(JournalBearing())
    assert p.preset_name() == "Journal bearings (oil whip)"
    # A frame's budget caps how far a slow simulation advances: the page falls behind instead.
    p._budget.cost = 1.0  # s of computing per simulated s
    t0 = p.sim.t
    p.step(0.1, budget=0.004)
    assert 0.0 < p.sim.t - t0 <= 0.004 + 1e-3
    # Linearized, past the onset the whirl grows until a journal reaches its clearance, and the page pauses.
    p.editor.nonlinear_film.setChecked(False)
    assert not p.sim.system.whole_films and p.sim.system.films
    p.reset()
    p.running = True
    p.ramp.setValue(5000.0)
    p.set_target_rpm(5000.0)
    for _ in range(400):
        p.step(0.1)
        if not p.running:
            break
    assert p.rubbed and p.touched is not None and p.touched[1] == pytest.approx(15e-6)
    assert "reached the wall of its bearing" in p.readout.text() and "Nonlinear film" in p.readout.text()
    # A turning shaft keeps the films linear.
    p.editor.nonlinear_film.setChecked(True)
    p.editor.asymmetry.setValue(5.0)
    assert not p.editor.nonlinear_film.isEnabled() and not p.sim.system.whole_films
    p.editor.asymmetry.setValue(0.0)
    assert p.editor.nonlinear_film.isEnabled() and p.sim.system.whole_films
    # Unticked, the rotor is back on its springs and the tab has its own load again.
    p.editor.supports.setCurrentIndex(SPRINGS)
    assert not p.sim.system.films and panel.loads is None and panel.load.isEnabled()
    assert not p.editor.nonlinear_film.isEnabled() and not p.editor.nonlinear_film.isVisibleTo(p)
    assert all(row[c].isEnabled() for c in (0, 2, 4, 5, 6))  # (k_y and c_y follow k_x and c_x: isotropic)
    w.set_theme("Dark")


def test_rotor_on_magnetic_bearings(app):
    from dataclasses import replace

    from vib_tutorial.core.magnetic_bearing import MagneticBearing
    from vib_tutorial.core.rotor import XA, XB, YA, YB
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.course.rotor_notes import matrices_html
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.rotor import CUSTOM
    from vib_tutorial.gui.rotor_editor import MAGNETS, SPRINGS

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    p.running = False
    panel = p.magnet_panel
    assert panel.bearing() == MagneticBearing() and panel.system is None
    assert panel.note.text() == ""  # a tab not showing draws when it shows
    p.tabs.show_page(panel)
    assert "Choose <i>Magnetic bearings</i>" in panel.note.text()
    p.tabs.setCurrentIndex(0)  # hidden again while the preset loads
    # The preset floats on the tab's bearing (its amplifier slowed), the journals held at the center.
    p.load_preset("Magnetic bearings")
    p._refresh_analysis()
    s = p.sim.system
    assert s.magnets and p.editor.supports.currentIndex() == MAGNETS and p.preset_name() == "Magnetic bearings"
    assert panel.bearing() == s.bearing_a.magnet and panel.amplifier.value() == 400.0
    assert not p.editor.nonlinear_film.isVisibleTo(p)
    row = p.editor.bearing_rows[0]
    assert row[4].isEnabled() and not any(row[c].isEnabled() for c in (0, 1, 2, 3, 5, 6))
    assert abs(p.sim.q[[XA, YA, XB, YB]]).max() < 1e-12 and p.sim.control.size == s.n_control
    assert panel.onset is not None and round(panel.onset.omega * RPM) == 8894
    p.tabs.show_page(panel)
    p._draw()
    text = panel.readout.text()
    assert "goes unstable at <b>8,894 rpm</b>" in text and "0.61 A at B" in text and "61% of the bias" in text
    assert "It damps from 15.7 to 739.2 Hz" in text
    assert len(panel.mode_lines[0]) == len(panel.mode_lines[1]) >= 6  # the rotor's modes at rest
    assert sum(b.isVisible() for b in panel.bands) == 4  # below and above the band, on both plots
    assert "magnetic bearings" in p._stability_note()
    html = matrices_html(p.sim.system, p.sim.omega)
    assert "The magnetic bearings" in html and "F<sub>c</sub>" in html and "journals at the center" in html
    assert "the journals at (0, 0) µm vertically" in html
    # Changing the bearing on the tab changes the rotor's (and makes it the user's own rotor).
    panel.amplifier.setValue(1000.0)
    assert p.sim.system.bearing_a.magnet.amplifier_hz == 1000.0 and p.preset_name() == CUSTOM
    p._refresh_analysis()
    assert panel.onset is None and "stays stable up to 20,000 rpm" in panel.readout.text()
    panel.set_bearing(replace(MagneticBearing(), amplifier_hz=400.0))
    assert p.preset_name() == "Magnetic bearings"
    # Too weak a magnet: flagged on the tab.
    panel.kp.setValue(900.0)
    assert "the magnets outpull the controller" in panel.readout.text()
    panel.kp.setValue(MagneticBearing().kp)
    # Past the onset the forward tilting mode grows until a journal lands on its backup bearing, and the page pauses.
    p._refresh_analysis()
    p.reset()
    p.running = True
    p.ramp.setValue(5000.0)
    p.set_target_rpm(12_000.0)
    p.tap()
    for _ in range(600):
        p.step(0.1)
        if not p.running:
            break
    assert p.rubbed and p.touched is not None and p.touched[1] == pytest.approx(0.5e-3)
    assert "landed on its backup bearing" in p.readout.text()
    # Back on springs: the tab forgets the rotor.
    p.editor.supports.setCurrentIndex(SPRINGS)
    assert not p.sim.system.magnets and panel.system is None and p.sim.control.size == 0
    assert all(row[c].isEnabled() for c in (0, 2, 4, 5, 6))
    w.set_theme("Dark")


def test_rotor_rub(app):
    from vib_tutorial.core.rotor import Stator
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.rotor import CUSTOM, PUSH
    from vib_tutorial.gui.rotor_editor import FILMS

    w = MainWindow()
    p = w.rotor_page
    w.pages.setCurrentWidget(p)
    p.loop.timer.stop()
    panel = p.rub_panel
    assert p.sim.system.stator is None and not panel.clearance.isEnabled()
    # Ticking the ring puts it on the rotor (the user's own rotor), drawn round the disk.
    panel.enabled.setChecked(True)
    assert p.sim.system.stator == Stator() and p.preset_name() == CUSTOM
    assert "At rest it has 200 µm to the ring" in panel.readout.text() and "227 Hz" in panel.readout.text()
    panel.friction.setValue(0.2)
    assert p.sim.system.stator.friction == 0.2
    # A turning shaft, or the oil films' whole force, can't have one.
    p.editor.asymmetry.setValue(10.0)
    assert p.sim.system.stator is None and not panel.enabled.isEnabled()
    p.editor.asymmetry.setValue(0.0)
    assert p.sim.system.stator is not None
    p.editor.supports.setCurrentIndex(FILMS)
    assert p.editor.nonlinear_film.isChecked() and p.sim.system.stator is None
    p.editor.nonlinear_film.setChecked(False)
    assert p.sim.system.stator is not None and p.sim.system.films
    # The preset: rubbing under the sag; the push plotted while the tab shows.
    p.load_preset("Partial rub (½X)")
    assert panel.enabled.isChecked() and panel.clearance.value() == 385.0 and p.preset_name() == "Partial rub (½X)"
    assert "sags 378 µm" in panel.readout.text() and "leaving 7.06 µm" in panel.readout.text()
    p.tabs.show_page(panel)
    p._catch_up_tab()
    while p.sim.t < 6.0:
        p.step(0.25)
    t, hist = p.history.window(p.time_window.value())
    assert hist[:, PUSH].max() > 0.0
    assert panel.curve.xData is not None and panel.curve.xData.size == t.size
    assert "In contact" in panel.contact.text()
    # Drawn cheaply (#409 P-3): the pixel columns' peaks, not 12,000 points, and the y range held while it fits.
    item = panel.plot.getPlotItem()
    assert item.clipToViewMode() and item.downsampleMode()[1] and item.downsampleMode()[2] == "peak"
    y_range = panel.plot.viewRange()[1]
    assert y_range[1] >= hist[:, PUSH].max() and not item.getViewBox().autoRangeEnabled()[1]
    p.step(0.05)
    assert panel.plot.viewRange()[1] == y_range
    assert "rubbing the stator ring" in p.readout.text()
    assert p.view.ring is not None and p.view.stator_ring.xData.size and p.orbits.ring.xData.size
    p.show_sag.setChecked(False)  # drawn about the sag: the ring moves up by it
    p._draw()
    assert p.view.ring[1] > 300e-6
    assert not panel.spiral.isVisibleTo(panel)  # no thermal bow
    # Off again: nothing drawn.
    panel.enabled.setChecked(False)
    p._draw()
    assert p.view.ring is None and (p.orbits.ring.xData is None or not p.orbits.ring.xData.size)
    # The Newkirk preset: the spiral is recorded once the speed settles, and grows.
    p.load_preset("Newkirk effect (thermal bow)")
    assert panel.thermal_gain.value() == 120.0 and panel.stiffness.value() == 20.0 and p.sim.thermal
    assert panel.spiral.isVisibleTo(panel)
    while p.sim.t < 2.0:
        p.step(0.25)
    assert p._spiral == ([], [])  # still ramping
    while p.sim.t < 12.0:
        p.step(0.25)
    vectors, bows = (np.array(a) for a in p._spiral)
    assert len(vectors) > 30 and abs(vectors[-1]) > abs(vectors[0]) and abs(bows[-1]) > 1e-6
    p._draw()
    assert panel.vector_curve.xData.size == len(vectors) and "thermal bow" in panel.spiral_note.text()
    p.set_target_rpm(1400.0)
    p.step(0.05)
    assert p._spiral == ([], [])  # a new speed starts it afresh
    p.reset()
    assert p.sim.thermal_bow == 0
    panel.thermal_gain.setValue(0.0)
    assert not p.sim.thermal and not panel.spiral.isVisibleTo(panel)
    w.set_theme("Dark")


def test_rotor_plots_paint_once_per_frame(app):
    """The orbits rescale and the strip charts scroll every frame: each paints once per frame, not twice
    (a range applied at the start of the paint marked the items dirty again, and a narrower tick label
    re-laid the orbits out). And the Bode plot, whose marker stands still at a steady speed, doesn't
    repaint."""

    import pyqtgraph as pg

    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui.main_window import MainWindow

    class Paints(QtCore.QObject):
        n = 0

        def eventFilter(self, obj, event):
            if event.type() == QtCore.QEvent.Type.Paint:
                self.n += 1
            return False

    def run(seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    w = MainWindow()
    w.resize(1700, 900)
    w.show()
    page = w.rotor_page
    w.pages.setCurrentWidget(page)
    page._refresh_analysis()
    page.tabs.show_page(page.bode.parentWidget())
    page.sim.omega = page.sim.target = page.target_rpm.value() / RPM  # at speed: the marker stands still
    page.run_button.click()  # it waits at rest for Start
    run(1.0)
    # Building the page also handed the analysis to the worker, which can take seconds to spawn (Windows):
    # let its result arrive (and redraw the Bode plot) before counting.
    end = time.perf_counter() + 60.0
    while (page._job is not None or page._analysis_timer.isActive()) and time.perf_counter() < end:
        run(0.05)
    run(0.2)
    views = {type(v).__name__: v for v in page.findChildren(pg.GraphicsView) if v.isVisible()}
    counts = {name: Paints() for name in ("OrbitPlots", "TimePlots", "BodePlots")}
    for name, c in counts.items():
        views[name].viewport().installEventFilter(c)
    frames = Paints()
    page.loop.timer.timeout.connect(lambda: setattr(frames, "n", frames.n + 1))
    run(1.5)
    page.loop.timer.stop()
    assert frames.n > 10
    for name in ("OrbitPlots", "TimePlots"):
        assert counts[name].n <= frames.n + 1, name
    assert counts["BodePlots"].n == 0
    w.close()


def test_rotor_draws_a_turning_shafts_sag_from_its_grid(app, monkeypatch):
    """A cracked shaft's static sag is a harmonic balance (~40 ms): a frame at a new speed takes it from the
    grid _set_sag worked out with the rotor, close to the exact one, instead of working it out again."""
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui import rotor as rotor_page

    p = rotor_page.RotorPage()
    p.load_preset("Cracked shaft (breathing crack)")
    system = p.sim.system
    assert system.periodic and system.sag_varies
    for rpm in (437.0, 1523.0, 2988.0):
        exact = system.static_deflection(rpm / RPM)
        assert np.abs(p._static_sag(rpm / RPM) - exact).max() < 1e-3 * np.abs(exact).max()
    solves = []
    real = RotorSystem.static_deflection
    monkeypatch.setattr(RotorSystem, "static_deflection", lambda s, w=0.0: solves.append(w) or real(s, w))
    p.show_sag.setChecked(False)  # drawn about the sag: the orbits and the ring both need it
    for rpm in (437.0, 1523.0, 2988.0):
        p.sim.omega = rpm / RPM
        p._draw()
    assert solves == []


def test_rotor_checks_growth_only_against_its_own_onset(app, monkeypatch):
    """Until a new rotor's analysis arrives the last one's onset is still on the page: the readout's check of
    whether the whirl grows (a turning shaft's Hill modes, ~12 ms a frame for the cracked one) waits for it."""
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.gui import rotor as rotor_page

    p = rotor_page.RotorPage()
    p.load_preset("Two-pole rotor (asymmetric shaft)")
    p._refresh_analysis()
    assert p.onset is not None  # unstable between its two criticals
    calls = []
    real = rotor_page.least_damped
    monkeypatch.setattr(rotor_page, "least_damped", lambda s, w: calls.append(w) or real(s, w))
    p.sim.omega = (p.onset.omega + 1.0 / RPM) if math.isfinite(p.onset.end) else p.onset.omega
    p._draw()
    assert calls  # its own onset: checked

    p.load_preset("Cracked shaft (breathing crack)")  # its analysis is on its way: the two-pole's onset stays
    assert p.onset is not None and p._job is not None
    calls.clear()
    p.sim.omega = 3000.0 / RPM
    p._draw()
    assert calls == []
    p._refresh_analysis()
    assert p.onset is None  # the cracked shaft has none up to its top speed


def test_rotor_view_turns_the_rotor_with_the_ground_when_paused(app):
    """Dragging the rotor's 3D view turns everything in it: the shaft, the disk and the stations as well as the
    supports and the axes, also while the rotor is paused or at rest and the page draws no frames."""
    from PySide6 import QtCore, QtGui

    from vib_tutorial.gui import rotor as rotor_page

    p = rotor_page.RotorPage()
    p.load_preset("Classic Jeffcott rotor")
    assert not p.running
    for _ in range(60):  # let the view's gain settle, as frames would
        p._draw()
    view = p.view
    before = [np.array(c.getData()) for c in (view.shaft, view.stations)]

    def mouse(kind, x):
        pos = QtCore.QPointF(x, 100.0)
        left = QtCore.Qt.MouseButton.LeftButton
        return QtGui.QMouseEvent(kind, pos, pos, left, left, QtCore.Qt.KeyboardModifier.NoModifier)

    view.mousePressEvent(mouse(QtCore.QEvent.Type.MouseButtonPress, 100.0))
    view.mouseMoveEvent(mouse(QtCore.QEvent.Type.MouseMove, 160.0))  # 0.6 rad of yaw
    turned = [np.array(c.getData()) for c in (view.shaft, view.stations)]
    assert all(t.shape == b.shape and np.abs(t - b).max() > 1e-3 for t, b in zip(turned, before))
    p._draw()  # what a frame would draw from the new angle: the same
    for t, c in zip(turned, (view.shaft, view.stations)):
        np.testing.assert_allclose(np.array(c.getData()), t, atol=1e-3 * np.abs(t).max())


def test_rotor_analysis_runs_in_the_worker(app, monkeypatch):
    """The page opens with its analysis on its way from the worker process, and a parameter change hands
    it another; the page shows each when it's done, and a change while one runs supersedes it."""

    from vib_tutorial.core.rotor_analysis import analyse
    from vib_tutorial.gui import rotor as rotor_page

    p = rotor_page.RotorPage()

    def wait():
        end = time.perf_counter() + 60.0
        while p._job is not None and time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.01)
        assert p._job is None

    def settle():
        p._analysis_timer.stop()
        p._start_analysis()
        wait()

    assert p._job is not None and p.campbell is None
    wait()
    assert p.campbell is not None
    assert p.campbell.criticals == analyse(p.sim.system, p.top_rpm).campbell.criticals
    assert "1,584 rpm" in p.crit_label.text()

    p.editor.gravity.setChecked(not p.editor.gravity.isChecked())
    shown = p.campbell
    settle()
    assert p.campbell is not shown
    expected = analyse(p.sim.system, p.top_rpm)
    assert p.campbell.criticals == expected.campbell.criticals
    assert np.allclose(p._steady_vectors, expected.steady_orders[0], rtol=1e-12, atol=1e-18)

    # Superseded: the worker drops the old job, and the page shows the rotor it has now.
    monkeypatch.setattr(rotor_page, "RESTART_S", 0.0)
    p.editor.unbalance.setValue(p.editor.unbalance.value() * 2.0)
    p._analysis_timer.stop()
    p._start_analysis()
    first = p._job[2]
    p.editor.gravity.toggle()
    settle()
    assert rotor_page.WORKER.lost(first)
    assert p.campbell.criticals == analyse(p.sim.system, p.top_rpm).campbell.criticals


def test_torsional_page(app):
    """The torsional page loads each preset's criticals and response, edits the train (a disk, a shaft made a
    mesh and back, a disk added and removed, the excitation), picks elements by clicking the drawing, switches
    log scales, and survives a theme switch."""
    from PySide6.QtCore import QPointF

    from vib_tutorial.core.torsional import Mesh, Shaft
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.torsional_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert w.pages.tabText(w.pages.currentIndex()) == "Torsional vibration"
    assert p.preset_name() == "Motor and fan: two inertias" and p.frame_context() == p.preset_name()
    assert "Misalignment 2× meets mode 1 (52.3 Hz) at 1569 rpm" in p.readout.text()
    assert "6.0 % above" in p.readout.text() and not p.log_scales.isChecked()
    assert "Coupling: ±72.1 N·m at 1480 rpm" in p.response_note.text()

    p.load_preset("Geared compressor")
    assert p.log_scales.isChecked() and "Tooth pass (Gear mesh) meets mode 3 (2688 Hz) at 1344 rpm" in p.readout.text()
    assert p.response_link.currentText() == "High-speed coupling"  # the slowest mode's
    assert "38.92, 83.09, 2688 Hz, the same" in p.check.text() and "1 mode lost" in p.check.text()
    p.log_scales.setChecked(False)
    p.log_scales.setChecked(True)

    p.load_preset("Diesel generator set")
    assert "No torsional critical within ±10 % of 1500 rpm" in p.readout.text()
    assert "6 faster modes no order reaches" in p.readout.text()
    assert p.response_link.currentText() == "Flexible coupling"

    # edit the fan's coupling: Custom, and the mode moves as sqrt(k)
    p.load_preset("Motor and fan: two inertias")
    p.select(1)
    assert p.train_editor.editor.currentIndex() == 1 and p.train_editor.shaft_stiffness.value() == pytest.approx(180.0)
    p.train_editor.shaft_stiffness.setValue(120.0)
    assert p.preset_name() == "Custom" and p.train.links[0].stiffness == pytest.approx(1.2e5)
    assert "No torsional critical within ±10 %" in p.readout.text()
    f = p._modes[0].freq_hz
    p.train_editor.to_mesh.click()  # the same referred stiffness: the same mode
    assert isinstance(p.train.links[0], Mesh) and p.train_editor.editor.currentIndex() == 2
    assert p._modes[0].freq_hz == pytest.approx(f, rel=1e-9)
    p.train_editor.teeth_out.setValue(80)  # a 2:1 reduction: the fan's inertia counts a quarter
    assert p.train.speeds[1] == pytest.approx(0.5) and len(p._modes) == 1
    p.train_editor.to_shaft.click()
    assert isinstance(p.train.links[0], Shaft)

    p.select(2)  # the fan
    p.train_editor.add_button.click()
    assert p.train.n == 3 and p.selected == 4 and p.train_editor.element.count() == 5
    p.train_editor.remove_button.click()
    assert p.train.n == 2 and not p.train_editor.remove_button.isEnabled()

    p.train_editor.excite_disc.setCurrentIndex(0)  # None: no sources
    assert p.train.excitation is None and "No excitation" in p.response_note.text()
    p.train_editor.excite_disc.setCurrentIndex(1)  # on the motor, a fresh 1×
    assert p.train.excitation.disc == 0 and p.train.excitation.harmonics == ((1.0, 100.0),)

    p.tabs.setCurrentWidget(p.drawing_tab)
    app.processEvents()
    vb = p.drawing.getPlotItem().getViewBox()
    spots, _ = p._layout()

    class Click:
        def __init__(self, x, y):
            self.at = vb.mapViewToScene(QPointF(x, y))

        def scenePos(self):
            return self.at

    p._on_drawing_click(Click(*spots[1][:2]))
    assert p.selected == 2 and p.train_editor.editor.currentIndex() == 0
    p._on_drawing_click(Click(0.5 * (spots[0][0] + spots[1][0]), spots[0][1]))
    assert p.selected == 1

    w.set_theme("Dark")
    p.tabs.setCurrentWidget(p.shapes_tab)
    w.set_theme("Light")
    w.close()


def test_torsional_start_up(app):
    """The torsional page's start-ups: the fan's induction motor and the compressor's synchronous one run to the
    end with their peaks read out, pause and resume, the diesel set has no motor until one is picked, and
    editing the train or the motor starts afresh."""
    from vib_tutorial.core.torsional_startup import MotorKind
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.torsional_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert p.startup_view.sim is not None and not p.running and p.views.currentWidget() is p.criticals_tab
    assert (
        "At rest" in p.startup_view.startup_status.text()
        and "mode 1 (52.3 Hz) is 5 % from it" in p.startup_view.startup_info.text()
    )
    assert p.pause_button.text() == "Start"
    p.pause_button.click()
    assert p.running and p.views.currentWidget() is p.startup_tab and p.pause_button.text() == "Pause"
    p.startup_view.step(0.5)
    assert p.startup_view.sim.t == pytest.approx(0.5) and p.startup_view._k == round(0.5 / p.startup_view.sim.h)
    p.pause_button.click()
    assert not p.running and p.pause_button.text() == "Resume"
    p.startup_view.step(10.0)  # a test steps it whether it plays or not: to the end, and no further
    assert p.startup_view.sim.done and p.pause_button.text() == "Start"  # from rest again
    assert "Done." in p.startup_view.startup_status.text()
    assert (
        "<b>Coupling: 6 kN·m at 0.068 s (38 rpm), 10.3× its running 580 N·m</b>" in p.startup_view.startup_note.text()
    )
    # Two points a pixel column at most (each curve's min and max), keeping every extreme: every step of a ringing
    # curve took 41 ms a frame to paint at 2× on a Mac.
    width = int(p.startup_view.startup_torque.getPlotItem().vb.width())
    j = p.startup_view.startup_link.currentIndex()
    for curve, y in (
        (p.startup_view.link_curve, p.startup_view._links[j]),
        (p.startup_view.motor_curve, p.startup_view._motor),
        (p.startup_view.speed_curve, p.startup_view._rpm),
    ):
        assert curve.xData.size <= 2 * width + 6 < p.startup_view._k
        assert (curve.yData.max(), curve.yData.min()) == (y[: p.startup_view._k].max(), y[: p.startup_view._k].min())

    p.load_preset("Geared compressor")
    assert p.startup_view.motor_kind.currentText() == "Synchronous" and p.startup_view._k == 0 and not p.running
    assert "meets mode 2 (83.1 Hz) at 254 rpm, mode 1 (38.9 Hz) at 916 rpm" in p.startup_view.startup_info.text()
    assert len(p.startup_view._marks) == 2  # the two crossings' speeds
    p.start()
    p.startup_view.step(3.0)
    assert len(p.startup_view._marks) == 4 and p.startup_view.sim.field_on  # and when the run passed them
    assert "in step, the field on. Done." in p.startup_view.startup_status.text()
    assert "<b>Low-speed coupling: 11.3 kN·m" in p.startup_view.startup_note.text()
    p.startup_view.startup_link.setCurrentText("High-speed coupling")
    assert np.abs(p.startup_view.link_curve.yData).max() == pytest.approx(p.startup_view.sim.peaks[2])

    p.start()
    p.startup_view.step(0.2)
    p.select(3)  # the mesh: a stiffer one starts the run again from rest, still playing
    p.train_editor.mesh_stiffness.setValue(3000.0)
    assert p.preset_name() == "Custom" and p.running and p.startup_view.sim.t == 0.0 and p.startup_view._k == 0
    p.startup_view.breakdown.setValue(7000.0)
    assert p.startup_view.startup.motor.breakdown == 7000.0 and p.startup_view.sim.t == 0.0

    p.load_preset("Diesel generator set")
    assert (
        p.startup_view.sim is None
        and not p.pause_button.isEnabled()
        and "engine drives this train" in p.startup_view.startup_info.text()
    )
    p.start()
    assert not p.running
    p.startup_view.motor_kind.setCurrentIndex(1)  # the last motor's numbers, made an induction motor
    assert (
        p.startup_view.startup.motor.kind is MotorKind.INDUCTION
        and p.startup_view.sim is not None
        and p.pause_button.isEnabled()
    )
    assert p.preset_name() == "Custom"
    p.start()
    p.startup_view.step(0.1)
    assert p.startup_view._k > 0
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


def test_gyroscope_components(main_window, app):
    """The Components tab plots every quantity in every frame, for a top in its cup and on a table: a vector's
    three components and its size, the tensor's six numbers; and says what to look for."""
    import numpy as np

    from vib_tutorial.gui import gyroscope as g

    w = main_window
    page = w.gyroscope_page
    w.pages.setCurrentWidget(page)
    for setup in (dict(tilt=30.0), dict(setting=g.Setting.TABLE, spin_rpm=1200.0, tilt=10.0)):
        page.load_setup(setup)
        page.tabs.setCurrentIndex(g.TAB_COMPONENTS)
        page._draw_components()
        assert "Start the top" in page.components.note.text()
        for _ in range(3):
            page.step(0.3)
        for show in range(len(SHOWS)):
            for frame in range(len(g.FRAMES)):
                page.components.show_box.setCurrentIndex(show)
                page.components.frame_box.setCurrentIndex(frame)
                drawn = [item for item in page.components.items if item.yData is not None and len(item.yData)]
                assert len(drawn) == (6 if show == g.SHOW_I else 3), (setup, show, frame)
                assert all(np.isfinite(item.yData).all() for item in drawn)
                sized = page.components.size_item.yData is not None and len(page.components.size_item.yData) > 0
                assert sized == (show != g.SHOW_I), "a vector's size, dashed"
                assert len(page.components.legend.items) == (6 if show == g.SHOW_I else 4)
                assert page.components.note.text()
        page.components.show_box.setCurrentIndex(g.SHOW_I)
        page.components.frame_box.setCurrentIndex(g.FRAMES.index(g.Frame.BODY))
        assert all(np.ptp(item.yData) < 1e-12 for item in page.components.items), "constant in the body's axes"


def test_gyroscope_snapshot(main_window, app):
    """The Components tab's snapshot: empty before a run; the latest instant while it runs, in every frame, its
    line at that time; once paused, the instant the line is dragged to; and on a table too."""
    from vib_tutorial.gui import gyroscope as g

    w = main_window
    page = w.gyroscope_page
    w.pages.setCurrentWidget(page)
    for setup in (dict(tilt=30.0), dict(setting=g.Setting.TABLE, spin_rpm=1200.0, tilt=10.0)):
        page.load_setup(setup)
        page.tabs.setCurrentIndex(g.TAB_COMPONENTS)
        page.running = False
        page.restart()
        assert page.snapshot_now() is None and not page.components.snapshot.text()
        page.running = True
        for _ in range(3):
            page.step(0.3)
        page._on_pause(False)
        for frame in range(len(g.FRAMES)):
            page.components.frame_box.setCurrentIndex(frame)
            snap = page.snapshot_now()
            assert snap is not None and snap.kind is g.FRAMES[frame]
            assert snap.t == pytest.approx(page.sim.t, abs=0.01), "the latest"
            assert page.components.time_line.value() == pytest.approx(snap.t)
            assert f"At t = {snap.t:.3f} s" in page.components.snapshot.text()
            assert snap.mismatch < 2e-2, (setup, frame, snap.mismatch)
        page.components.time_line.setValue(0.4)
        page.components._on_dragged()  # as a drag does
        assert page.snapshot_now().t == pytest.approx(0.4, abs=0.01), "dragged to"
        assert "At t = 0.4" in page.components.snapshot.text()


def test_gyroscope_frame_axes_drawn(main_window, app):
    """The 3D view's Axes box: none, the body's e₁ e₂, the axis frame's e₁′ e₂′, or both, each from the disk's
    center; the body's e₁ along the mark, the axis frame's e₁′ level, and e₃ named only with some drawn."""
    import numpy as np

    from vib_tutorial.gui import gyroscope_view as g

    w = main_window
    page = w.gyroscope_page
    w.pages.setCurrentWidget(page)
    page.load_setup(dict(tilt=30.0))
    page.step(0.3)
    view = page.view
    drawn = {}
    for shown in range(len(g.AXES_SHOWN)):
        page.axes_shown.setCurrentIndex(shown)
        drawn[shown] = [item.xData is not None and len(item.xData) == 2 for item in view.frame_lines]
        assert view.frame_labels[4].isVisible() == (shown != g.AXES_NONE)
    assert drawn == {
        g.AXES_NONE: [False] * 4,
        g.AXES_BODY: [True, True, False, False],
        g.AXES_HELD: [False, False, True, True],
        g.AXES_BOTH: [True] * 4,
    }
    axis, mark = (np.asarray(v, dtype=float) for v in view._last[:2])
    G = page.motion.top.height * axis
    length = 0.75 * view.reach
    for k, direction in ((0, mark), (2, np.cross([0.0, 0.0, 1.0], axis) / np.linalg.norm(axis[:2]))):
        x, y = view.project(np.array([G, G + length * direction]))
        line = view.frame_lines[k]
        assert np.allclose(line.xData, x) and np.allclose(line.yData, y), k


def test_gyroscope_on_a_table(app):
    """The table's settings show their own controls and tabs, run and draw, stop where the model can't follow,
    and going back to the cup brings its own back; then an asymmetric top's."""
    from vib_tutorial.core.sliding_top import Event
    from vib_tutorial.gui import gyroscope as g
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.sim_page.loop.enabled = False
    w.show()
    page = w.gyroscope_page
    w.pages.setCurrentWidget(page)
    page.load_setup(dict(setting=g.Setting.TIPPE, mass=0.02, radius=0.015, spin_rpm=1200.0, tilt=5.0))
    assert page.practice_state().round_top.inverts
    assert not page.tabs.isTabEnabled(g.TAB_PRECESSION) and page.body_form.isRowVisible(page.ratio)
    assert not page.body_form.isRowVisible(page.top_height) and not page.release_form.isRowVisible(page.launch)
    for tab in (g.TAB_POTENTIAL, g.TAB_PATH, g.TAB_CHECK):
        page.tabs.setCurrentIndex(tab)
        for _ in range(3):
            page.step(0.3)
        app.processEvents()
    page._draw_ledger()
    assert "Jellett's J held to" in page.check_note.text() and page.slides.size > 100
    # a disk too slow to stand: its rim reaches the table, and the run stops there
    page.load_setup(dict(setting=g.Setting.TABLE, height=0.02, tip_radius=0.01, spin_rpm=100.0, tilt=20.0))
    for _ in range(20):
        page.step(0.3)
    assert page.sim.event is Event.RIM and "Stopped at" in page.readout.text()
    page.load_trial(0)
    assert page.tabs.isTabEnabled(g.TAB_PRECESSION) and page.release_form.isRowVisible(page.launch)
    assert page.body_form.isRowVisible(page.top_height) and not page.body_form.isRowVisible(page.friction)
    page.step(0.1)
    # an asymmetric top (the same window: every one a test builds is kept): the closed forms' tabs off, the Chaos
    # tab and Jacobi's check on; no rectangle on a table
    names = [t.name for t in g.TRIALS]
    page.load_trial(names.index("No gravity: spun about the middle axis"))
    assert not page.tabs.isTabEnabled(g.TAB_POTENTIAL) and not page.tabs.isTabEnabled(g.TAB_PRECESSION)
    assert page.body_form.isRowVisible(page.breadth) and not page.turn_lines[0].isVisible()
    for _ in range(10):
        page.step(0.1)
    page._draw_check()
    assert "Euler–Poinsot" in page.check_note.text() and "Jacobi" in page.readout.text()
    page.load_trial(names.index("Gravity and the middle axis: chaos"))
    for _ in range(25):
        page.step(0.25)
    page._draw_chaos()
    assert page.section.size > 20 and page.apart.y[page.apart.size - 1, 0] > 1e-3
    page.load_setup(dict(setting=g.Setting.TABLE, shape=g.Shape.RECTANGLE))
    assert page.practice_state().shape is g.Shape.DISC and not page.tabs.isTabEnabled(g.TAB_CHAOS)
    page.load_trial(0)
    assert page.tabs.isTabEnabled(g.TAB_POTENTIAL) and not page.body_form.isRowVisible(page.breadth)
    w.close()


def test_rotor_builder_by_hand(app, main_window):
    """Build a rotor with the side view's tools, edit it from the left, drag, undo and redo, and read its
    matrices."""
    import numpy as np

    from vib_tutorial.core.rotor_builder import DISC_LIBRARY, BearingKind, Theory
    from vib_tutorial.gui import rotor_builder as rb

    w = main_window
    page = w.rotor_builder_page
    w.pages.setCurrentWidget(page)
    c = page.canvas

    def use(tool):
        page.tool_buttons.button(rb.TOOLS.index(tool)).click()

    def at(z, y=0.0):
        return np.array([z, y])

    page.tabs.setCurrentIndex(rb.TAB_ASSEMBLY)
    page.clear_button.click()
    assert len(page.rotor.sections) == 1 and page.result is not None and page.result.rigid == 8
    use(rb.Tool.SELECT)
    c.press(at(0.25))
    c.release()
    assert c.selection == ("section", 0) and page.props.current() is page.props.section
    page.props.add_section.click()
    assert page.rotor.length == pytest.approx(1.0)
    use(rb.Tool.BEARING)
    c.press(at(0.0, -0.01))
    c.press(at(1.0, -0.01))
    use(rb.Tool.DISC)
    c.press(at(0.5))
    use(rb.Tool.SEAL)
    c.press(at(0.75))
    use(rb.Tool.SPLIT)
    c.press(at(0.25))
    r = page.rotor
    assert (len(r.sections), len(r.bearings), len(r.discs), len(r.seals)) == (3, 2, 1, 1)
    assert [b.z for b in r.bearings] == [0.0, 1.0] and r.discs[0].name == DISC_LIBRARY[0].name
    assert page.result is not None and page.result.rigid == 0 and page.table.rowCount() > 0
    assert "section 2's share" in page.assembly_note.text()  # the split's new half
    # a disk from the library, then dragged; undo puts it back
    use(rb.Tool.SELECT)
    c.press(at(0.5, 0.05))
    c.release()
    assert c.selection == ("disc", 0) and page.props.current() is page.props.disc
    page.props.library.setCurrentIndex(2)
    assert page.rotor.discs[0].name == DISC_LIBRARY[1].name
    c.press(at(0.5, 0.05))
    c.drag_to(at(0.7, 0.05))
    c.release()
    assert page.rotor.discs[0].z == pytest.approx(0.7)
    page.undo()
    assert page.rotor.discs[0].z == pytest.approx(0.5)
    page.redo()
    assert page.rotor.discs[0].z == pytest.approx(0.7)
    # a bearing turned into an oil film: its matrices on the Element tab
    c.press(at(0.0, -0.05))
    c.release()
    assert c.selection == ("bearing", 0) and page.props.current() is page.props.bearing
    page.props.bearing_kind.setCurrentIndex(rb.BEARING_KINDS.index(BearingKind.FILM))
    b = page.rotor.bearings[0]
    assert b.kind is BearingKind.FILM and b.film.diameter == pytest.approx(0.05)
    page.rpm.setValue(3000.0)
    assert page.result is not None and page.result.omega == pytest.approx(3000 * rb.RPM)
    page.tabs.setCurrentIndex(rb.TAB_ELEMENT)
    assert "Bearing 1" in page.element_view.toPlainText() and "ε" in page.element_view.toPlainText()
    page.matrix.setCurrentIndex(rb.MATRICES.index(rb.Matrix.G))
    page.tabs.setCurrentIndex(rb.TAB_ASSEMBLY)
    assert "Gyroscopic" in page.assembly_note.text()
    # a section's diameter, then the beams' theory
    c.press(at(0.4))
    c.release()
    assert c.selection == ("section", 1)
    before = page.result.hz[0]
    page.props.outer.setValue(80.0)
    page.props.outer.editingFinished.emit()
    assert page.rotor.sections[1].outer == pytest.approx(0.08) and page.result.hz[0] != before
    page.theory.setCurrentIndex(rb.THEORIES.index(Theory.RAYLEIGH))
    assert page.rotor.theory is Theory.RAYLEIGH
    # delete the seal; a rotor with an oil film and one bearing can't be worked out
    c.press(at(0.75, 0.03))
    c.release()
    assert c.selection == ("seal", 0)
    page.props.remove.click()
    assert not page.rotor.seals
    c.press(at(1.0, -0.05))
    c.release()
    page.props.remove.click()
    assert page.result is None and "two bearings" in page.readout.text()
    page.tabs.setCurrentIndex(rb.TAB_WHIRL)
    w.set_theme("Dark")
    page.step(0.1)
    page.load_trial(0)
    # the sweeps: worked out when their tab shows, again after a change
    page.load_trial(next(i for i, t in enumerate(rb.TRIALS) if t.name == "Campbell diagram: the overhung fan"))
    assert page.sweep_result is not None and "4091 rpm backward" in page.campbell_note.text()
    page.top_rpm.setValue(6000.0)  # a control: swept on the worker, the tab keeping its curves meanwhile
    assert page.sweep_result is None and page.campbell_note.text() == rb.WORKING
    page.sweeper.wait()
    assert page.sweep_result is not None and "4091 rpm" in page.campbell_note.text()
    assert "9507" not in page.campbell_note.text()
    page.tabs.setCurrentIndex(rb.TAB_UNBALANCE)
    page.responder.wait()
    assert page.response is not None and "peaks at" in page.unbalance_note.text()
    page.probe.setValue(1)  # the free end, on the left bearing
    assert "node 1 " in page.unbalance_note.text()
    c.press(at(0.8, 0.1))
    c.release()
    assert c.selection == ("disc", 0)
    page.props.unbalance.setValue(0.0)
    page.props.unbalance.editingFinished.emit()
    page.responder.wait()
    assert page.rotor.discs[0].unbalance == 0 and page.response is not None and "No disk" in page.unbalance_note.text()
    page.swing.setCurrentIndex(rb.SWINGS.index(rb.Swing.UNBALANCE))
    page.tabs.setCurrentIndex(rb.TAB_WHIRL)
    assert "No disk has an unbalance" in page.whirl_note.text()
    page.undo()
    assert page.rotor.discs[0].unbalance > 0 and "steady response" in page.whirl_note.text()
    page.step(0.1)
    page.internal.setValue(100.0)
    page.internal.editingFinished.emit()
    assert page.rotor.internal == pytest.approx(1e-4)
    page.tabs.setCurrentIndex(rb.TAB_STABILITY)
    page.sweeper.wait()
    assert "δ" in page.stability_note.text()
    page.step(0.1)
    w.pages.setCurrentWidget(w.sim_page)  # hidden, the page's frame loop stops
    assert not page.loop.timer.isActive()


def test_the_gyroscopes_time_plots_are_decimated_not_thinned(main_window, app):
    """The tilt and Check plots get every sample, drawn as each pixel column's extremes (thinning dropped the nods'
    peaks), the Check plot's ranges held while the run fits them (#409 P-15)."""
    from vib_tutorial.gui import gyroscope as g

    w = main_window
    p = w.gyroscope_page
    w.pages.setCurrentWidget(p)
    p.loop.enabled = False
    p.load_trial(0)
    p.tabs.setCurrentIndex(g.TAB_CHECK)
    for _ in range(240):
        p.loop._call(p.loop._tick, 1 / 60)
    for item in (p.tilt_item, p.energy_item):
        assert item.opts["autoDownsample"] and item.opts["downsampleMethod"] == "peak" and item.opts["clipToView"]
    x, _ = p.energy_item.getOriginalDataset()
    assert len(x) == p.history.size  # every sample, not every k-th
    shown = p.check_range.shown
    p.loop._call(p.loop._tick, 1 / 60)
    assert p.check_range.shown == shown  # a frame that fits leaves the range alone
