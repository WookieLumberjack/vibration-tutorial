"""The Simulation & modal analysis page: the chain simulated in real time beside its modes.

The page owns its chain (`ParameterPanel`), the force (`ForcePanel`), the `Simulator` and the `History` the strip
chart and the energy panel draw from; the main window passes its chain on to the pages that follow it
(`chain_changed`) and sets the chain the other pages ask for through `params`.

Working on it: each frame (`_tick`, from its `FrameLoop`) starts the steps to the frame's simulated time
(`_start`, at most `FRAME_BUDGET` of work at the measured cost of a step) and records them at the next
(`_collect`), keeping every `_store_stride`-th sample. `practice_state`/`load_setup` read and set it as a
`SimTrial`, as Defaults and the Practice window do for every page.

What each panel shows is worked out Qt-free in `view_models/simulation.py` (#478 items 7 and 9: the modes, the table
and its note, the FRF, the strip chart's curves and rows, the energy bars); the controls that say how the page shows
the chain are bound to `SimTrial`'s fields (`bindings`), so Defaults round-trips them. Its trials, problems and notes
are `sim_trials`'s, Qt-free.

The Damping tab (`damping_tab.DampingTab`, its model `view_models/damper_sweep.py`) lands a point for each value
the picked damper takes while it shows (`_land`; a value typed digit by digit lands once, `TYPING_S`), worked out in
a `Recompute` (a new chain's sweep takes 0.05–0.3 s); a trial or Defaults starts its record afresh
(`_restart_damping`). `tests/test_simulation_view.py` checks the landing and Defaults. A frame's steps are capped to
the compute budget, so a test that wants a set stretch of simulated time calls `sim.advance` itself, not `_tick`. `tests/smoke/test_smoke_modes.py` checks the frame budget, the stride and the trials;
`tests/test_simulation_view.py` the view model; `tests/test_practice.py` the problems in `sim_trials`.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core import (
    ChainSystem,
    ForceController,
    ForceKind,
    ForceSettings,
    Simulator,
    drag_shape,
    element_forces,
    friction_zeta,
    kinetic_energy,
    modal_analysis,
    modal_coordinate_map,
    potential_energy,
)
from ..core.presets import Preset, without_absorber
from ..core.stepping import Budget
from ..course.sim_trials import COUPLING_TIP, NOTES_HTML, PROBLEMS, TRIALS
from ..course.style import role
from ..view_models import damper_sweep as ds
from ..view_models import simulation as vm
from ..view_models.record import History
from ..view_models.simulation import COORDS, SPEEDS, Method, SimTrial
from . import theming, weak
from .animation import ChainView
from .bindings import Bindings
from .damping_tab import DampingTab
from .energy import EnergyPanel
from .frame_loop import FrameLoop
from .layouts import ColumnScroll, FlowLayout, group, wrapped
from .lesson import TrialBox, theory
from .panels import ForcePanel, ParameterPanel, SimControls, spin
from .plots import FrfPlot, ModalTable, ModeShapePlot, PhasorPanel, TimeHistoryPlot
from .recompute import Recompute
from .scrub import Scrub
from .tab_groups import Deferred, tucked_away
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "SimulationPage"]

PROBE_STEPS = 200  # steps in a frame while the cost of a step isn't known yet (a new system)

MODE_ANIMATION_HZ = 0.5  # visual rate for the animated mode-shape plot
TYPING_S = 0.4  # s: a chain change this soon after the last replaces it in the Damping tab's landing (a value typed)

METHOD_TIP = (
    "<p><b>Classical:</b> solve the undamped problem Kφ = ω²Mφ for N real mode shapes, "
    "then estimate each mode's damping from φᵀCφ. Exact only for proportional damping.</p>"
    "<p><b>State-space:</b> rewrite the N second-order equations as 2N first-order ones, "
    "ż = Az with z = [x, ẋ], and solve the full damped eigenproblem Aψ = λψ. This gives "
    "2N eigenvalues: complex-conjugate pairs λ, λ* for oscillatory modes (and real ones for "
    "overdamped motion), with complex mode shapes. Exact for any damping.</p>"
)
RELEASE_TIP_COMMON = (
    "<p><b>Free vibration from a mode shape.</b></p>"
    "<p>Switches off the applied force, puts the masses into the mode selected in the table "
    "above (the first row if none is selected), then lets go.</p>"
)
RELEASE_TIP = {
    Method.CLASSICAL: RELEASE_TIP_COMMON + "<p>The masses start at rest in the real (undamped) shape.</p>"
    "<p>With <b>proportional</b> damping only that mode responds: every mass oscillates "
    "at the mode's damped frequency f<sub>d</sub>, keeping the same shape while the motion "
    "decays at the rate set by ζ.</p>"
    "<p>With <b>non-proportional</b> damping the real shape is not an exact "
    "mode, so other modes are excited too and the shape drifts as it decays.</p>",
    Method.STATE_SPACE: RELEASE_TIP_COMMON
    + "<p>The motion of one eigenvalue pair is x(t) = Re(ψ e<sup>λt</sup>), so the masses "
    "start at displacement Re(ψ) <i>with velocity</i> Re(λψ). That excites only this "
    "eigenvalue pair, even with non-proportional damping: the masses keep their relative "
    "amplitudes and phase lags while the motion decays.</p>"
    "<p>λ and its conjugate λ* give the same real motion, so releasing either one does "
    "the same thing. A real eigenvalue releases a non-oscillatory decay.</p>",
}
COORDS_TIP_COMMON = (
    "<p><b>Physical coordinates:</b> the displacement x<sub>i</sub> of each mass.</p>"
    "<p><b>Modal coordinates:</b> the same motion split into one curve per mode, "
    "in mode colors. Each curve is that mode's share of the displacement of the mass it "
    "moves most (where its shape is 1), so its size compares directly with x. "
    "The past motion is projected onto the modes of the current parameters. While the "
    "ground moves, the modes split the motion relative to it, x − x<sub>g</sub>.</p>"
)
COORDS_TIP = {
    Method.CLASSICAL: COORDS_TIP_COMMON + "<p><b>Classical:</b> q = Φ<sup>T</sup>Mx with the real mode shapes, and "
    "x = Σ φ<sub>r</sub> q<sub>r</sub> exactly. With <b>proportional</b> damping each "
    "q<sub>r</sub> is an independent damped oscillator: release a mode and only its curve "
    "moves. With <b>non-proportional</b> damping the damping couples them, so the other "
    "curves pick up motion too.</p>",
    Method.STATE_SPACE: COORDS_TIP_COMMON + "<p><b>State-space:</b> η = V<sup>−1</sup>z with the complex eigenvectors "
    "V = [ψ; λψ], using velocities as well as displacements. A conjugate pair adds "
    "2 Re(ψη) to x, so its curve is 2 Re(η); a real root's curve is η. These decouple "
    "for <i>any</i> damping: release a complex mode and only its curve moves.</p>",
}
ENERGY_COORDS_TIP = (
    "<p><b>Energy:</b> the energy bars beside the animation as time histories. "
    "Kinetic energy T, potential energy V and the stored energy T + V; the energy given "
    "by a release or a parameter edit E<sub>0</sub>, the work done by the force (or the moving "
    "ground) W and "
    "the energy dissipated by the dampers D and by friction D<sub>f</sub>, all since the last "
    "reset. At every instant</p>"
    "<p>&nbsp;&nbsp;E<sub>0</sub> + W = T + V + D + D<sub>f</sub>.</p>"
    "<p>Release a mode: T and V swap twice per cycle while T + V decays and D rises to "
    "E<sub>0</sub>. Drive at resonance: W and D climb together once T + V has built up.</p>"
)
FORCES_COORDS_TIP = (
    "<p><b>Element forces:</b> the tension in each spring and damper, in the colors of "
    "their rows under <i>System parameters</i>. Element i joins mass i−1 to mass i "
    "(element 1 joins mass 1 to the ground).</p>"
    "<p>&nbsp;&nbsp;spring: k<sub>i</sub>(x<sub>i</sub> − x<sub>i−1</sub>), "
    "damper: c<sub>i</sub>(ẋ<sub>i</sub> − ẋ<sub>i−1</sub>)</p>"
    "<p>Positive is tension: the element is stretched (or stretching) and pulls its two "
    "masses together. <i>Spring + damper</i> is the total force the element carries; "
    "for element 1 that is the force on the ground. With ground motion, element 1 stretches "
    "by x<sub>1</sub> − x<sub>g</sub>.</p>"
    "<p>Apply a step force at the last mass: once the motion settles, every spring carries "
    "the full force and the dampers carry none. While it vibrates, each element also carries "
    "the inertia force of the masses beyond it. The damper force leads the spring force "
    "by a quarter cycle.</p>"
)
COMPARE_TIP = (
    "<p>Also draws, thin and dashed, the frequency response of the chain with its last mass "
    "removed. When the last mass is a vibration absorber or tuned mass damper (see "
    "<i>System parameters → Preset</i>), this is the structure before it was added.</p>"
    "<p>An undamped absorber puts an antiresonance at its own frequency √(k/m), where the "
    "mass it hangs on stands still, and splits the old resonance into two peaks. A tuned "
    "mass damper's damper flattens those two peaks.</p>"
)
FRICTION_FRF_TIP = (
    "<p>Friction is nonlinear, so the chain has no single frequency response: its force stays "
    "the same as the motion grows, so it matters most for small motions.</p>"
    "<p>The dash-dot curves keep only the first harmonic of each friction force, a square wave "
    "against the velocity of size F<sub>f</sub>: its fundamental is a damper "
    "c<sub>eq</sub> = 4F<sub>f</sub>/πωX that weakens as the amplitude X grows. The chain is "
    "solved at each frequency with these dampers, at the amplitude set on the Excitation panel "
    "(a force, or a ground motion). A mass that friction holds still through the whole cycle "
    "leaves a gap.</p>"
    "<p>Raise the amplitude and the curves approach the linear ones; lower it and friction "
    "flattens the peaks. It's an approximation: good while every mass slides through the cycle, "
    "rougher near sticking, where the real motion stick-slips. Compare a harmonic drive on the "
    "simulation, or the stepped sine on the Virtual modal test.</p>"
)
RELEASE_FIT_TIP = (
    "<p>While <i>Auto-scale animation and plots</i> is on, the plot window is also "
    "fitted to this mode (Simulation \u2192 Fit window cycles).</p>"
)


class SimulationPage(QtWidgets.QWidget):
    """The chain's real-time simulation, its modes and its frequency response (see the module's docstring)."""

    chain_changed = QtCore.Signal(object, object)  # (ChainSystem, ModalResult): a new chain or new modes
    follows_chain = False  # it owns the chain the others follow

    def __init__(self) -> None:
        super().__init__()

        system = ChainSystem.uniform(4)
        self.force = ForceController(ForceSettings(target=system.n - 1))
        self.sim = Simulator(system, self.force)
        self.history = History(system.n)
        self.modal = modal_analysis(system)
        self.method = Method.CLASSICAL
        self.entries = vm.mode_entries(self.modal, self.method)
        # Drawn while the page shows, else when it next does. Qt asks the filter installed last first, so the modal
        # views catch up first: their modes reach the force panel, which asks for the FRF then, once.
        self._frf_view = Deferred(self, self._draw_frf)  # the FRF plot
        self._chain_view = Deferred(self, self._draw_chain)  # the chain drawn
        self._modal_views = Deferred(self, self._draw_modal_views)  # the table and mode plots
        self.running = True
        self._energy_scale = 0.0  # J at full bar height; follows the plot window while auto-scaling
        self._ground_velocity = 0.0  # m/s over the last step, for the motion relative to the ground
        self._force_active = False  # to notice a chirp or pulse ending by itself

        # --- left: inputs
        self.params = ParameterPanel(system)
        self.force_panel = ForcePanel(self.force)
        self.controls = SimControls()
        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Sets up the chain and the controls to show one idea, and says what to look "
            "for. The Theory tab (F1) lists them all.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(weak.slot(self, lambda self, i: self.apply_trial(TRIALS[i])))
        self.trials.show_note(
            "New here? Press <b>Space</b> to switch the force on, or pick one of these. Then read the "
            "<i>Theory</i> tab (F1)."
        )
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (self.params, self.force_panel, self.controls, self.trials):  # Things to try after the chain
            lv.addWidget(w)
        lv.addStretch(1)
        left_scroll = ColumnScroll(left)

        # --- center: animation + time histories
        self.chain = ChainView()
        self.energy = EnergyPanel()
        self.time_plot = TimeHistoryPlot()
        self._marks_from = 0.0  # s: the history holds no trace before this, so no change before it is marked
        self.scrub = Scrub(self.time_plot.x_plot, self.time_plot.f_plot)  # paused: back through the record
        self.coords_combo = QtWidgets.QComboBox()
        self.coords_combo.addItem("Physical: mass displacements x", "physical")
        self.coords_combo.addItem("Modal: one curve per mode", "modal")
        self.coords_combo.addItem("Energy: T, V, work and dissipation", "energy")
        self.coords_combo.addItem("Element forces: springs and dampers", "forces")
        self.element_combo = QtWidgets.QComboBox()
        for text, key, _ in vm.ELEMENT_FORCES:
            self.element_combo.addItem(text, key)
        self.element_combo.setToolTip(FORCES_COORDS_TIP)
        self.element_combo.setVisible(False)
        coords_label = QtWidgets.QLabel("Plot coordinates:")
        coords_label.setBuddy(self.coords_combo)
        self.element_combo.setAccessibleName("Element forces of")
        self._modal_map = np.zeros((0, 0))  # states -> modal coordinates, set with the modes
        plot_box = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(plot_box)
        pv.setContentsMargins(0, 0, 0, 0)
        coords_row = QtWidgets.QHBoxLayout()
        coords_row.setContentsMargins(6, 0, 0, 0)
        coords_row.addWidget(coords_label)
        coords_row.addWidget(self.coords_combo)
        coords_row.addWidget(self.element_combo)
        coords_row.addStretch(1)
        pv.addLayout(coords_row)
        pv.addWidget(self.time_plot, 1)
        self._coords_widgets = (coords_label, self.coords_combo)
        top = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        top.addWidget(self.chain)
        top.addWidget(self.energy)
        top.setStretchFactor(0, 1)
        top.setSizes([480, 270])
        center = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        center.addWidget(top)
        center.addWidget(plot_box)
        center.setSizes([300, 450])

        # --- right: modal reference
        self.method_combo = QtWidgets.QComboBox()
        for m in Method:
            self.method_combo.addItem(m.value, m)
        self.method_combo.setToolTip(METHOD_TIP)
        # Cut short with "…" when the pane is narrow, rather than set its width (the list shows it all).
        self.method_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.method_combo.setMinimumContentsLength(16)
        method_label = QtWidgets.QLabel("Method:")
        method_label.setToolTip(METHOD_TIP)
        method_label.setBuddy(self.method_combo)
        self.table = ModalTable()
        self.mode_plot = ModeShapePlot()
        self.phasor_plot = PhasorPanel()
        self.phasor_plot.setToolTip(
            "<p>The selected mode shape ψ in the complex plane: one arrow per mass "
            "(mass colors), length = amplitude, angle = phase.</p>"
            "<p>With <i>Animate mode shapes</i> on, the arrows rotate as ψe<sup>iω<sub>d</sub>t</sup> "
            "(counterclockwise for Im λ &gt; 0, clockwise for its conjugate λ*). The circles on "
            "the real axis are the real parts, i.e. the masses' displacements.</p>"
            "<p>All arrows on one line (0° or 180° apart): a real mode, a standing wave. "
            "Arrows at other angles: the masses peak at different times.</p>"
        )
        self.phasor_plot.setMinimumWidth(180)
        self.modal_note = wrapped()
        self.modal_note.setToolTip(COUPLING_TIP)
        self.modal_note.linkActivated.connect(weak.slot(self, lambda self, _: self.tabs.setCurrentWidget(self.theory)))
        self.animate_modes = QtWidgets.QCheckBox("Animate mode shapes")
        self.release_amp = spin(0.001, 1000.0, 20.0, 3, " mm")
        amp_tip = (
            "<p>Starting displacement of the mass that moves most when a mode is released. "
            "The other masses are scaled by the mode shape.</p>"
            "<p>Without friction the system is linear, so this changes the size of the motion but "
            "not how fast it decays; the decay rate is set by the mode's damping ratio ζ. To watch "
            "a well-damped mode, slow the simulation down (Simulation → Speed).</p>"
            "<p>With friction it does matter: friction takes a fixed amplitude out per cycle, so a "
            "small release dies out sooner. The table's <i>ζ friction</i> column is worked out at "
            "this amplitude.</p>"
        )
        self.release_amp.setToolTip(amp_tip)
        self.release_amp.valueChanged.connect(self._refresh_table)
        amp_label = QtWidgets.QLabel("Initial displacement:")
        amp_label.setToolTip(amp_tip)
        self.release_button = release = QtWidgets.QPushButton("Release selected mode")
        release.clicked.connect(self._release_mode)
        modal_tab = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(modal_tab)
        method_row = QtWidgets.QHBoxLayout()
        method_row.addWidget(method_label)
        method_row.addWidget(self.method_combo, 1)
        mv.addLayout(method_row)
        mv.addWidget(self.table)
        mv.addWidget(self.modal_note)
        plots_row = QtWidgets.QHBoxLayout()
        plots_row.addWidget(self.mode_plot, 3)
        plots_row.addWidget(self.phasor_plot, 2)
        mv.addLayout(plots_row, 1)
        row = FlowLayout()
        row.add(self.animate_modes, group(amp_label, self.release_amp, release))
        mv.addLayout(row)

        self.frf_plot = FrfPlot()
        self.frf_compare = QtWidgets.QCheckBox("Compare with the chain without its last mass (dashed)")
        self.frf_compare.setToolTip(COMPARE_TIP)
        frf_tab = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(frf_tab)
        fv.setContentsMargins(0, 4, 0, 0)
        fv.addWidget(self.frf_compare)
        self.frf_friction_note = QtWidgets.QLabel(
            "With friction the response depends on the input's size. Dash-dot: an approximate response "
            "at the Excitation panel's amplitude (describing function); a gap marks a mass that sticks."
        )
        self.frf_friction_note.setWordWrap(True)
        self.frf_friction_note.setToolTip(FRICTION_FRF_TIP)
        theming.mute(self.frf_friction_note)
        fv.addWidget(self.frf_friction_note)
        fv.addWidget(self.frf_plot, 1)
        self.theory = theory(NOTES_HTML)
        self.tabs: QtWidgets.QTabWidget = QtWidgets.QTabWidget()
        tabs = self.tabs
        tabs.addTab(modal_tab, "Modal analysis")
        self.frf_tab = frf_tab
        tabs.addTab(frf_tab, "Frequency response")
        # The Damping tab: a point lands for each value the picked damper takes while it shows (`_land`).
        self.damping = DampingTab()
        self.damping.set_dampers(system.n)
        self.damper_record = ds.DamperRecord()
        self._landing: list[tuple[float, ChainSystem]] = []  # (when, chain) not landed yet
        self._damping_work = Recompute(self._on_damping_done, self, delay_ms=int(1000 * TYPING_S) + 50)
        self._damping_view = Deferred(self.damping, self._request_damping)  # drawn while it shows
        tabs.addTab(self.damping, "Damping")
        tabs.addTab(self.theory, "Theory")

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(center)
        splitter.addWidget(tabs)
        splitter.setSizes([400, 750, 550])
        page = QtWidgets.QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.addWidget(splitter)

        # How the page shows the chain, bound to the state's fields: read back by practice_state, so Defaults puts
        # them back (the chain and the force are the panels' own).
        self.bindings = b = Bindings(SimTrial, self)
        b.bind("coords", self.coords_combo, choices=COORDS)
        b.bind("by_mode", self.energy.view, choices=(False, True))
        b.bind("speed", self.controls.speed, choices=SPEEDS)
        b.bind("window", self.controls.time_window)
        b.bind("state_space", self.method_combo, choices=(False, True))
        b.bind("amplitude", self.release_amp)
        b.bind("animate", self.animate_modes)
        b.bind("swept", self.damping.damper)
        b.bind("curves", self.damping.curves)

        # --- wiring
        self.params.changed.connect(self._on_system_changed)
        self.params.preset_chosen.connect(self._on_preset)
        self.frf_compare.toggled.connect(self._on_force_changed)
        self.force_panel.settings_changed.connect(self._on_force_changed)
        self.controls.run_toggled.connect(self._on_run_toggled)
        self.controls.reset_clicked.connect(self._reset)
        self.controls.auto_scale.toggled.connect(self._on_auto_scale)
        self.animate_modes.toggled.connect(self._on_animate_toggled)
        self.table.itemSelectionChanged.connect(self._on_mode_selected)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self.coords_combo.currentIndexChanged.connect(self._set_plot_curves)
        self.element_combo.currentIndexChanged.connect(self._set_plot_curves)
        self.chain.mass_grabbed.connect(self._on_mass_grabbed)
        self.chain.mass_dragged.connect(self._on_mass_dragged)
        self.chain.mass_released.connect(self._on_mass_released)
        self.damping.damper.currentIndexChanged.connect(self._redraw_damping)
        self.damping.curves.toggled.connect(self._redraw_damping)
        self.damping.clear.clicked.connect(self._clear_points)

        self._apply_dof(system.n)
        self._refresh_modal()
        for view in (self._modal_views, self._chain_view, self._frf_view):  # the first, now: not yet in a window,
            view.stale = False  # the page counts as hidden
            view.draw()

        self._clock = QtCore.QElapsedTimer()
        self._clock.start()
        self._last_wall = 0.0
        self._sim_target = 0.0
        self.budget = Budget()  # s of computing per simulator step (with the history it feeds)
        self._started: tuple[float, bool] | None = None  # (when, ground motion?) of the advance in flight
        self._carry = 0  # steps since the last sample stored in the history
        # Like the Substructuring tabs, the simulation runs only while its page shows: the loop stops on
        # the other pages. `_tick` keeps its own clock (the mode animation's phase), and tests call it.
        self.loop = FrameLoop(self, "Simulation", self._on_frame, self._runs, self._sim_t)

    def apply_theme(self) -> None:
        for w in (
            self.chain,
            self.time_plot,
            self.mode_plot,
            self.phasor_plot.plot,
            self.frf_plot,
            self.params,
            self.energy,
            self.damping,
        ):
            w.apply_theme()
        self.scrub.apply_theme()
        self.force_panel.refresh()
        self._refresh_modal_views()  # mode colors: table, shapes, time and FRF curves

    def transport(self) -> Transport:
        """The run bar drives the simulation's Pause/Resume, Reset and speed (its force, Space, is the Start)."""
        c = self.controls
        return Transport(c.run, c.reset, c.speed, label="Space switches the force on and off", space=False)

    def practice_state(self) -> SimTrial:
        """The page's chain and force, and how it shows them, as a trial: what a practice spec checks and Defaults
        puts back."""
        tab = self.tabs.currentWidget()
        shown = self.bindings.read(SimTrial("", "", frf_tab=tab is self.frf_tab, damping_tab=tab is self.damping))
        return vm.state_of(self.sim.system, self.force.settings, shown)

    def _on_system_changed(self, system: ChainSystem) -> None:
        self._collect()  # the steps in flight belong to the old system
        n_changed = system.n != self.sim.system.n
        self.sim.set_system(system)
        self.budget.forget()  # friction, or a new size, changes the cost: measure it afresh
        # The modes first: a new size redraws the FRF (through the force panel), which needs this system's.
        modal = modal_analysis(system)
        self.modal = modal
        if n_changed:
            self._apply_dof(system.n)
        else:
            self._chain_view.request()
        self._mark_changes()
        self._refresh_modal(modal)
        self.damping.set_dampers(system.n)
        if self._damping_shows():
            self._land(system)
        else:
            self._damping_view.request()  # the chain as it is, when the tab next shows

    def _mark_changes(self) -> None:
        """Mark the live changes on the strip chart, those the history still holds the trace either side of."""
        self.time_plot.set_marks([t for t in self.sim.edits if t > self._marks_from])

    def _on_preset(self, preset: Preset) -> None:
        """The preset's system is loaded; set its excitation and start from rest."""
        self.force_panel.load(preset.force)
        self._reset()
        self.frf_compare.setChecked(preset.absorber)
        if preset.absorber:
            self.tabs.setCurrentWidget(self.frf_tab)

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` (SimTrial's fields) says."""
        self.apply_trial(SimTrial("", "", **setup))

    def apply_trial(self, t: SimTrial) -> None:
        """Set the page up as a trial (or a practice problem's setup) says, and run it."""
        self.trials.show_note(t.note)
        self.force.switch_off()
        if t.preset:
            preset = vm.preset(t)
            assert preset is not None, "a trial with a preset's name"
            self.params.load_preset(next(p for p in self.params.presets if p.name == preset.name))
        else:
            system = vm.chain(t)
            self.params.set_system(system)
            self.force_panel.load(vm.force_settings(t, system.n))
            self.frf_compare.setChecked(False)
            tab = self.frf_tab if t.frf_tab else self.damping if t.damping_tab else None
            self.tabs.setCurrentIndex(0 if tab is None else self.tabs.indexOf(tab))
        if t.tune:
            self.force_panel.tune.activated.emit(t.tune)
        self.bindings.write(t)  # quietly: then what they show, once
        self._restart_damping(land=t.damping_tab)
        self.energy.refresh_view()
        self._on_method_changed()
        self._reset()
        if t.release is not None:
            self.table.selectRow(t.release)
            self._release_mode()
        elif t.apply:
            self.force_panel.button.click()
        if not self.running:
            self.controls.run.click()

    # ------------------------------------------------------------------ the Damping tab

    def _damping_shows(self) -> bool:
        return not tucked_away(self.damping)

    def _land(self, system: ChainSystem) -> None:
        """Land the chain's damper value on the Damping tab (off the GUI thread): a change soon after the last
        replaces it, so a value typed digit by digit lands once."""
        now = time.monotonic()
        if self._landing and now - self._landing[-1][0] < TYPING_S:
            self._landing.pop()
        self._landing.append((now, copy.deepcopy(system)))
        self._request_damping()

    def _damping_job(self) -> Callable[[], tuple[ds.DamperRecord, ds.DampingView, int]]:
        """The Damping tab's work for the page as it is: a pure function of copies, for the worker."""
        record, system = self.damper_record, copy.deepcopy(self.sim.system)
        landing = tuple(s for _, s in self._landing)
        element, curves = self.damping.damper.currentIndex(), self.damping.curves.isChecked()

        def job() -> tuple[ds.DamperRecord, ds.DampingView, int]:
            return (*ds.update(record, landing, system, element, curves), len(landing))

        return job

    def _redraw_damping(self, *_: object) -> None:
        self._damping_view.request()

    def _request_damping(self) -> None:
        self._damping_work.request(self._damping_job())

    def _on_damping_done(self, result: tuple[ds.DamperRecord, ds.DampingView, int]) -> None:
        record, view, landed = result
        self.damper_record = record
        del self._landing[:landed]
        self.damping.set_view(view)

    def _restart_damping(self, land: bool) -> None:
        """A new record for the picked damper (a trial, Defaults): with the chain's value landed if `land`, drawn
        at once."""
        self._landing = [(0.0, copy.deepcopy(self.sim.system))] if land else []
        self.damper_record = ds.DamperRecord(self.damping.damper.currentIndex())
        if self._damping_shows():
            self._damping_work.now(self._damping_job())
        else:
            self._damping_view.request()

    def _clear_points(self) -> None:
        self._landing = []
        self.damper_record = ds.DamperRecord(self.damping.damper.currentIndex())
        self._redraw_damping()

    def _apply_dof(self, n: int) -> None:
        self.history.reset(n)
        self._marks_from = self.sim.t  # a new size starts the trace afresh: no before to mark
        self._carry = 0
        self._sim_target = self.sim.t
        self._chain_view.request()
        self.force_panel.set_dof(n)

    def _draw_chain(self) -> None:
        self.chain.set_masses(self.sim.system.masses)

    def _refresh_modal(self, modal=None) -> None:
        self.modal = modal if modal is not None else modal_analysis(self.sim.system)
        self.chain_changed.emit(self.sim.system, self.modal)  # to the pages that follow the chain
        self._refresh_modal_views()

    def _on_method_changed(self) -> None:
        self.method = self.method_combo.currentData()
        self._refresh_modal_views()

    def _refresh_modal_views(self) -> None:
        """The current modal result's modes by the method picked, drawn now if the page shows, else when it next
        does: a trial on another page sends its chain through here (#409 P-7, P-11), and the page was redrawing
        its table and mode plots unseen, 20–70 ms each time (its chain and FRF too: `_draw_chain`, `_draw_frf`)."""
        self.entries = vm.mode_entries(self.modal, self.method)
        self._modal_views.request()

    def _draw_modal_views(self) -> None:
        state_space = self.method is Method.STATE_SPACE
        self._refresh_table()
        self.mode_plot.set_entries(self.entries, show_envelope=state_space)
        self.phasor_plot.setVisible(state_space)
        self.phasor_plot.set_entries(self.entries)
        self._on_mode_selected()
        self.force_panel.set_modes(self.entries)
        self.controls.set_modes(self.entries)
        self.release_button.setToolTip(RELEASE_TIP[self.method] + RELEASE_FIT_TIP)
        for w in self._coords_widgets:
            w.setToolTip(COORDS_TIP[self.method] + ENERGY_COORDS_TIP + FORCES_COORDS_TIP)
        self._modal_map = modal_coordinate_map(self.sim.system, self.modal, complex_modes=state_space)
        self._set_plot_curves()
        self.modal_note.setText(vm.modal_note(self.sim.system, self.modal, self.method))
        self._on_force_changed()

    def _refresh_table(self) -> None:
        system = self.sim.system
        zf = friction_zeta(system, self.modal, self.release_amp.value() * 1e-3) if system.friction.any() else None
        self.table.set_view(vm.table_view(self.modal, self.method, zf))

    def _on_mode_selected(self) -> None:
        r = self.table.currentRow() if self.table.selectedItems() else None
        self.mode_plot.set_highlight(r)
        self.phasor_plot.set_highlight(r)

    def _on_animate_toggled(self, on: bool) -> None:
        if not on:
            self._animate_modes(0.0)  # the shapes back at rest

    def _animate_modes(self, theta: float) -> None:
        self.mode_plot.animate(theta)
        if self.phasor_plot.isVisible():
            self.phasor_plot.animate(theta)

    @property
    def coords(self) -> str:
        """The strip chart's coordinates picked (`view_models.simulation.COORDS`)."""
        return COORDS[self.coords_combo.currentIndex()]

    def _plot_values(
        self, x: np.ndarray, v: np.ndarray, f: np.ndarray, e: np.ndarray, s_el: np.ndarray, g: np.ndarray
    ) -> Callable[[slice | np.ndarray], np.ndarray]:
        """The strip chart's rows from the record's window (`view_models.simulation.plot_rows`)."""
        return vm.plot_rows(self.coords, self.element_combo.currentIndex(), self._modal_map, x, v, f, e, s_el, g)

    def _set_plot_curves(self) -> None:
        """Mass displacements, modal coordinates of the selected method, energies, or element forces."""
        coords = self.coords
        self.element_combo.setVisible(coords == "Element forces")
        view = vm.plot_curves(coords, self.element_combo.currentIndex(), self.sim.system.n, self.entries)
        if not view.curves:
            self.time_plot.set_dof(self.sim.system.n)
            return
        curves = [(name, role(color)) for name, color in view.curves]
        if view.units is None:
            self.time_plot.set_curves(view.title, curves)
        else:
            self.time_plot.set_curves(view.title, curves, units=view.units, min_span=view.min_span)

    def _on_force_changed(self) -> None:
        s = self.force.settings
        system = self.sim.system
        self.frf_compare.setEnabled(system.n > 1)
        self.frf_friction_note.setVisible(bool(system.friction.any()))
        self._frf_view.request()
        self.time_plot.set_input(s.base)

    def _draw_frf(self) -> None:
        """The FRF for the chain, target and force: now if the page shows, else when it next does (a chain sent
        from another page's trial redrew it unseen, 10–30 ms; #409 P-11)."""
        s = self.force.settings
        system = self.sim.system
        reference = without_absorber(system) if self.frf_compare.isChecked() else None
        amplitude = s.base_amplitude if s.base else s.amplitude
        self.frf_plot.set_view(
            vm.frf_view(system, self.modal, s.target, base=s.base, reference=reference, friction_amplitude=amplitude)
        )
        self._set_drive()

    def _set_drive(self) -> None:
        """Mark the drive frequency: the harmonic's, or where a running chirp has swept to."""
        self.frf_plot.set_drive(vm.drive_hz(self.force.settings, self.force.on, self.force.frequency()))

    def _on_auto_scale(self, on: bool) -> None:
        self.chain.auto_scale = on
        self.time_plot.set_auto_range(on)

    def _on_run_toggled(self, running: bool) -> None:
        self.running = running
        self._sim_target = self.sim.t

    def _reset(self) -> None:
        self.scrub.hide()
        self.sim.reset()  # drops the steps in flight
        self._started = None
        self.history.reset(self.sim.system.n)
        self._marks_from = 0.0
        self.time_plot.set_marks([])
        self._carry = 0
        self._sim_target = 0.0
        self._ground_velocity = 0.0
        self.force_panel.refresh()

    def _release_mode(self) -> None:
        r = self.table.currentRow()
        if not (0 <= r < len(self.entries)) or not self.table.selectedItems():
            r = 0
            self.table.selectRow(0)
        self.force.switch_off()
        self.force_panel.refresh()
        entry = self.entries[r]
        n = self.sim.system.n
        z0 = vm.release_state(entry, self.release_amp.value())
        self.sim.set_state(z0[:n], z0[n:])
        if self.controls.auto_scale.isChecked() and entry.freq_hz > 0:
            self.controls.fit_to_mode(entry.key)

    def _on_mass_grabbed(self, _: int) -> None:
        self.scrub.hide()  # back to now: the mass is moved from where the chain is
        self.force.switch_off()
        self.force_panel.refresh()

    def _on_mass_dragged(self, i: int, x: float) -> None:
        """Hold mass i at x (m) with the rest of the chain in static balance and at rest.

        With friction the other masses stay where friction holds them, so the shape
        depends on the path the mass was dragged along.
        """
        xg = self.sim.ground  # a ground motion stops, but only once time runs again
        now = self.sim.displacement - xg
        self.sim.set_displacement(xg + drag_shape(self.sim.system, now, i, x - xg))

    def _on_mass_released(self, _: int) -> None:
        self._sim_target = self.sim.t  # time stood still while the mass was held

    def _update_energy(self, es: np.ndarray) -> None:
        """Show the energy now; the stored energy in recent samples es sets the bar scale."""
        sim = self.sim
        if self.controls.auto_scale.isChecked() and es.size:
            self._energy_scale = float((es[:, 0] + es[:, 1]).max())
        ledger = (sim.energy_added, sim.work, sim.dissipated, sim.friction_loss)
        state = vm.energy_state(
            sim.system, self.modal, sim.displacement, sim.velocity, sim.ground, self._ground_velocity, ledger
        )
        self.energy.bars.set_state(state, self._energy_scale)

    def _runs(self) -> bool:
        return True  # paused or not, the page moves: the modes swing, a held mass shows its force

    def _sim_t(self) -> float:
        return self.sim.t

    def _on_frame(self, _dt: float) -> None:
        self._tick()

    def _tick(self) -> None:
        now = self._clock.elapsed() / 1000.0
        dt = min(now - self._last_wall, 0.1)  # don't jump after a stall
        self._last_wall = now
        # Like the Substructuring tabs, the simulation runs only while its page shows.
        if not self.isVisibleTo(self.window()):
            return

        # Steps that run in Rust (friction) start at the end of a frame, beside its drawing, and are
        # recorded at the next; if they aren't done by then, it doesn't wait. The others run here.
        if self._started is not None and self.sim.ready:
            self._collect()
        held = self.chain.held
        steps = self.running and held is None
        if steps:
            self._sim_target += dt * self.controls.speed_factor
            if self._started is None and not self.sim.steps_aside:
                self._start()
                self._collect()
        if self._started is not None:
            return  # nothing new to show (and the state isn't there yet)
        if self.force.active != self._force_active:  # e.g. a chirp reached its end
            self._force_active = self.force.active
            self.force_panel.refresh()

        window = self.controls.time_window.value()
        t, x, v, f, e, s_el, g = self.history.window(window)
        peak = float(np.abs(x[-min(len(x), 20_000) :]).max()) if x.size else 0.0
        if self.running or held is not None or not t.size:
            self.scrub.hide()
        elif not self.scrub.shown:
            self.scrub.show(float(t[-1]), float(t[0]))
        if self.scrub.t is not None and t.size:  # paused and scrubbed: the chain as the record had it then
            i = min(int(np.searchsorted(t, self.scrub.t)), t.size - 1)
            s = self.force.settings
            force = 0.0 if s.base else float(f[i])
            self.chain.update_state(x[i], peak, force, s.target, abs(s.amplitude), ground=float(g[i, 0]))
        elif held is None:
            s = self.force.settings
            force = 0.0 if s.base else self.force.value()  # a moving ground shows as the wall
            self.chain.update_state(
                self.sim.displacement, peak, force, s.target, abs(s.amplitude), ground=self.sim.ground
            )
        else:  # the arrow shows the force holding the mass: the springs' pull on it, reversed
            hold = float(self.sim.system.matrices()[2][held] @ (self.sim.displacement - self.sim.ground))
            self.chain.update_state(self.sim.displacement, peak, hold, held, abs(hold), ground=self.sim.ground)
        start = self.history.offset + self.history.size - t.size
        self.time_plot.update_data(t, self._plot_values(x, v, f, e, s_el, g), window, start)
        if self.energy.isVisible():
            self._update_energy(e[-min(len(e), 20_000) :])
        if self.force.settings.kind is ForceKind.CHIRP:
            self._set_drive()
        if self.animate_modes.isChecked():
            self._animate_modes(2 * math.pi * MODE_ANIMATION_HZ * now)
        self.controls.time_label.setText(vm.clock_text(self.sim.t, self.sim.step_size(), self.scrub.t))
        if steps and self._started is None:
            self._start()  # last, so that its steps run while this frame paints

    def _start(self) -> None:
        """Start the simulator's steps toward `_sim_target`; the next frame's `_collect` records them."""
        speed = self.controls.speed_factor
        # If the simulator can't keep up (very stiff system), drop the backlog.
        self._sim_target = min(self._sim_target, self.sim.t + 0.25 * speed + 0.05)
        # And take no more steps than FRAME_BUDGET allows at the cost seen so far: a slow
        # simulation then falls behind real time (the overlay's sim speed) instead of stalling the frames.
        steps = self.budget.allows(PROBE_STEPS)
        self._sim_target = min(self._sim_target, self.sim.t + max(1.0, steps) * self.sim.step_size())
        if self._sim_target - self.sim.t < 0.5 * self.sim.step_size():
            return  # not a step's worth yet
        began = time.perf_counter()
        base = self.force.settings.base  # what the samples' input is, whatever the panel does meanwhile
        self.sim.start(self._sim_target - self.sim.t)
        self._started = (time.perf_counter() - began, base)

    def _store_stride(self) -> int:
        """Steps between the samples the history keeps (`view_models.simulation.store_stride`)."""
        return vm.store_stride(self.sim.step_size(), self.sim.fastest_hz(), self.force.settings)

    def _collect(self) -> None:
        """Record the steps `_start` began in the history (waiting for them if they aren't done)."""
        if self._started is None:
            return
        spent, base = self._started
        self._started = None
        waits = not self.sim.ready
        began = time.perf_counter()
        ts, xs, vs, fs = self.sim.collect()
        steps = ts.size
        vg = self.sim.ground_velocity
        if vg.size:
            self._ground_velocity = float(vg[-1])
        # Keep every stride-th sample, continuing the stride across advances.
        stride = self._store_stride()
        pick = np.arange((stride - self._carry - 1) % stride, steps, stride)
        self._carry = (steps - 1 - pick[-1]) if pick.size else self._carry + steps
        ts, xs, vs, fs, vg, ledger = ts[pick], xs[pick], vs[pick], fs[pick], vg[pick], self.sim.ledger[pick]
        system = self.sim.system
        # With ground motion fs is x_g; the springs and dampers see the motion relative to it.
        xg = fs if base else np.zeros_like(fs)
        xr, vr = xs - xg[:, None], vs - vg[:, None]
        kinetic = kinetic_energy(system, vs).sum(axis=1)
        potential = potential_energy(system, xr).sum(axis=1)
        energy = np.column_stack([kinetic, potential, ledger])
        forces = np.hstack(element_forces(system, xr, vr))
        self.history.extend(ts, xs, vs, fs, energy, forces, np.column_stack([xg, vg]))
        if steps and not waits:  # a dearer step counts at once, a cheaper one gradually
            # This thread's work and the steps' (where they run beside it): the slower sets the pace.
            self.budget.spent(max(spent + time.perf_counter() - began, self.sim.steps_time), steps)
