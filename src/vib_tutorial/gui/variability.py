"""Variability & localization page (#478 Phase 5): the chain with scattered properties, and a bladed disk running
live under an engine-order force, its blades' stiffnesses changed as it runs.

The ring is the chain closed on itself: twelve blades, each a mass on its spring to the disk, joined to their
neighbors by the coupling springs (`view_models/live_ring.LiveRing`). It runs under a force on every blade, its
phase stepping 2πE/N, dwelling at one frequency or sweeping up through the band; a blade's spring and the coupling
change as it runs, on their handles and in the boxes. Left: the ring (blades, coupling, mistuning and Roll, the
engine order), the drive (its frequency, or a sweep), the picked blade and its stiffness, then the Things to try
(their predictions asked once the reader has handled it). Center: the ring, the run's controls, the picked
blade's displacement and its free body, each blade's response over the tuned ring's, and the readout. Right: the
Scatter tab (the Simulation page's chain with every property scattered: the receptance's band, each mode's spread
by Monte Carlo and to first order), the Ring modes (tuned against this ring's, how many blades each moves), the
Forced response over the band (this ring's and the amplification against mistuning) and the Theory.

What the page shows is `view_models/variability.py`'s and `live_ring.py`'s; its trials, problems, tips and notes
are `course/variability_trials.py`'s (no Qt). The controls are bound to the state (`VariabilityState`) by
`bindings.Bindings`, a hand-set pattern kept from the grips and the blade's box; so Defaults round-trips.

Working on it: the scattered chains (`core.variability.monte_carlo`, 85 ms for the default 200, 0.85 s for 2,000)
are worked out on a `Recompute` worker when a scatter or the count changes (`_draw_chains(now=False)`), and now
for a trial, a new chain or the page showing. `tests/test_variability_page.py` (the page live: the drive, the
grips, Roll, the trials, Defaults, the worker), `test_live_ring.py` (the Qt-free run), `test_variability_view.py`,
`test_readiness.py`.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.model import ChainSystem
from ..core.variability import MonteCarlo
from ..course.style import colors, role
from ..course.variability_trials import (
    BLADES_TIP,
    FORCED_TIP,
    FORCES_TIP,
    FRF_TIP,
    HIST_TIP,
    MODES_TIP,
    NOTES_HTML,
    OPENING,
    PROBLEMS,
    RING_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..view_models import variability as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.text import number as sig
from ..view_models.variability import MAX_BLADES, MAX_SWING, SPEEDS, VariabilityState
from . import chain_page, coalesce, settle_plots
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll
from .lesson import Form, TrialBox, mark, marker, note_label, plot, readout_label, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .recompute import Recompute
from .ring_view import RingView
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "VariabilityPage"]

DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
GRIPS = {
    "blade": Grip("blade", 0.5, 2.0, per=5.0),  # the blade's stiffness factor 1 + δ: 2 % for 0.1 display units
    "coupling": Grip("coupling", 0.0005, 1.0, per=0.4),  # k_c / k
}
SCATTER_FIELDS = ("mass", "stiffness", "damping", "count")


class VariabilityPage(QtWidgets.QWidget, LivePage):
    """The ring, its drive and the picked blade on the left; the ring, its free body, the trace and the blades'
    responses in the center; the Scatter, Ring modes, Forced and Theory tabs on the right."""

    PLAYED_AFTER = 10.0  # s of run: long enough for the response to settle after a change
    STEP = 0.25

    dof_requested = QtCore.Signal(int)
    edit_parameters = QtCore.Signal()
    system_requested = QtCore.Signal(object)

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._loading = False
        self._dirty = True  # the scattered chains, drawn when the page shows
        self._drawn: tuple | None = None
        self._chain = ChainSystem.uniform(4)
        self.mc: MonteCarlo | None = None
        self._mc_chain: ChainSystem | None = None  # the chain `mc` was worked out for
        self._worked_for: ChainSystem | None = None  # the chain the worker is working out
        self.bindings = Bindings(VariabilityState, self)
        self.state = view.resolve(OPENING)
        self.live = view.live(self.state)
        self.gain = 0.0

        # --- left: the ring, the drive, the picked blade, the Things to try
        ring = Form("The ring")
        self.blades = ring.number("Blades:", 2, MAX_BLADES, 12, 0, "", TIPS["blades"])
        self.coupling = ring.number("Coupling:", 0.05, 100.0, 5.0, 2, " %", TIPS["coupling"])
        self.mistuning = ring.number("Mistuning:", 0.0, 20.0, 0.0, 2, " %", TIPS["mistuning"])
        self.roll = QtWidgets.QPushButton("Roll another pattern")
        self.roll.setToolTip(TIPS["roll"])
        self.roll.clicked.connect(self._on_roll)
        ring.row(self.roll)
        self.eo = ring.number("Engine order:", 0, MAX_BLADES // 2, 3, 0, "", TIPS["eo"])

        drive = Form("The drive")
        self.freq = drive.number("Frequency:", 0.1, 100.0, 16.692, 3, " Hz", TIPS["hz"])
        self.sweep = QtWidgets.QCheckBox("Sweep through the band")
        self.sweep.setToolTip(TIPS["sweep"])
        drive.row(self.sweep)

        picked = Form("The picked blade")
        self.blade = picked.number("Blade:", 1, MAX_BLADES, 1, 0, "", TIPS["blade"])
        self.blade_k = picked.number("Its stiffness:", -50.0, 100.0, 0.0, 2, " %", TIPS["blade_k"])
        self.blade.valueChanged.connect(self._on_blade_picked)
        self.blade_k.valueChanged.connect(self._on_blade_k)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Scatter and rings to come back to, the ring set running at once. Once you've handled it, some ask you "
            "to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (ring, drive, picked, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the ring and its free body, the run, the trace, the blades' responses, the readout
        self.ring_view = RingView()
        self.ring_view.setToolTip(RING_TIP)
        self.ring_view.setMinimumHeight(240)
        self.ring_view.grip_taken.connect(self._on_grip_taken)
        self.ring_view.grip_moved.connect(self._on_grip_moved)
        self.ring_view.picked.connect(self._on_picked)
        self.arrows_scale = ArrowScale(room=1.0)
        self.free_body = FreeBodyView(name="The forces on the picked blade", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the ring as it is.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Displacement", "m", "Time (s)", None, height=100)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        self.trace_item = pg.PlotDataItem()
        self.trace_plot.addItem(self.trace_item)
        self.tuned_lines = [pg.InfiniteLine(angle=0), pg.InfiniteLine(angle=0)]
        for line in self.tuned_lines:
            self.trace_plot.addItem(line, ignoreBounds=True)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        decimate(self.trace_plot)

        self.blades_plot = plot("Response / tuned", None, "Blade", None, height=130)
        self.blades_plot.setToolTip(BLADES_TIP)
        self.blades_plot.setMouseEnabled(x=False, y=False)
        self.blade_bars = pg.BarGraphItem(x=[], height=[], width=0.7)
        self.blades_plot.addItem(self.blade_bars)
        self.tuned_line = pg.InfiniteLine(pos=1.0, angle=0)
        self.bound_line = pg.InfiniteLine(angle=0)
        for line in (self.tuned_line, self.bound_line):
            self.blades_plot.addItem(line, ignoreBounds=True)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        motion = QtWidgets.QHBoxLayout()
        motion.addWidget(self.trace_plot, 3)
        motion.addWidget(self.free_body, 2)
        cv.addWidget(self.ring_view, 4)
        cv.addLayout(row)
        cv.addLayout(motion, 2)
        cv.addWidget(self.blades_plot, 2)
        cv.addWidget(self.readout)

        # --- right: the scattered chains
        chain = Form("The chain")
        self.dof = chain_page.dof_box(self)
        chain.add("Masses:", self.dof, chain_page.DOF_TIP)
        chain.row(
            chain_page.edit_link(
                self, "Its nominal masses, springs and dampers are edited on the <a href='#sim'>Simulation page</a>."
            )
        )
        sc = Form("Scatter (CoV)")
        self.cov_m = sc.number("Masses:", 0.0, 30.0, 0.0, 1, " %", TIPS["cov"])
        self.cov_k = sc.number("Springs:", 0.0, 30.0, 5.0, 1, " %", TIPS["cov"])
        self.cov_c = sc.number("Dampers:", 0.0, 100.0, 0.0, 1, " %", TIPS["cov"])
        self.count = sc.number("Chains drawn:", 20, 2000, 200, 0, "", TIPS["count"])
        self.frf_plot = plot("|Receptance|", "m/N", "Frequency", "Hz", log_x=True, log_y=True, height=200)
        self.frf_plot.setToolTip(FRF_TIP)
        add_legend(self.frf_plot.getPlotItem(), offset=(-10, 10))
        self.band_low, self.band_high = pg.PlotDataItem(), pg.PlotDataItem()
        self.band_fill = pg.FillBetweenItem(self.band_low, self.band_high)
        self.sample_items = [pg.PlotDataItem() for _ in range(5)]
        self.nominal_item = pg.PlotDataItem(name="nominal")
        for item in (self.band_fill, self.band_low, self.band_high, *self.sample_items, self.nominal_item):
            self.frf_plot.addItem(item)
        self.chains_table = readout_label()
        self.hist_plot = plot("Chains (density)", None, "Frequency deviation", "%", height=180)
        self.hist_plot.setToolTip(HIST_TIP)
        add_legend(self.hist_plot.getPlotItem(), offset=(-10, 10))
        self.hist_items: list[pg.PlotDataItem] = []
        self.hist_note = note_label()
        scatter = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(scatter)
        for w in (chain, sc, self.frf_plot, self.chains_table, self.hist_plot, self.hist_note):
            sv.addWidget(w)

        # --- right: the ring's modes
        modes_form = Form("The mode drawn")
        self.mode = modes_form.number("Mode:", 1, MAX_BLADES, 1, 0, "", TIPS["mode"])
        self.shape_plot = plot("Blade amplitude", None, "Blade", None, height=150)
        self.shape_tuned = pg.BarGraphItem(x=[], height=[], width=0.8)
        self.shape_mis = pg.BarGraphItem(x=[], height=[], width=0.5)
        self.shape_plot.addItem(self.shape_tuned)
        self.shape_plot.addItem(self.shape_mis)
        self.pn_plot = plot("Blades moving", None, "Mode frequency", "Hz", height=150)
        add_legend(self.pn_plot.getPlotItem(), offset=(-10, 10))
        self.pn_tuned = marker(9, name="tuned")
        self.pn_mis = marker(9, "s", name="this ring")
        self.pn_now = marker(15)
        for item in (self.pn_tuned, self.pn_mis, self.pn_now):
            self.pn_plot.addItem(item)
        for p in (self.shape_plot, self.pn_plot):
            p.setToolTip(MODES_TIP)
        self.modes_note = note_label()
        modes = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(modes)
        for w in (modes_form, self.shape_plot, self.pn_plot, self.modes_note):
            mv.addWidget(w)

        # --- right: the forced response over the band
        self.sweep_plot = plot("Blade amplitude", "m/N", "Frequency", "Hz", height=160)
        self.sweep_items: list[pg.PlotDataItem] = []
        self.sweep_tuned = pg.PlotDataItem()
        self.sweep_plot.addItem(self.sweep_tuned)
        self.sweep_now = pg.InfiniteLine(angle=90)
        self.sweep_plot.addItem(self.sweep_now, ignoreBounds=True)
        self.amp_plot = plot("Worst blade / tuned", None, "Mistuning", "%", log_x=True, height=160)
        add_legend(self.amp_plot.getPlotItem(), offset=(10, 10))
        self.amp_mean = pg.PlotDataItem(name="mean", symbol="o", symbolSize=5)
        self.amp_top = pg.PlotDataItem(name="worst pattern", symbol="t", symbolSize=6)
        self.amp_now = marker(14, name="this ring")
        self.amp_bound = pg.InfiniteLine(angle=0)
        for item in (self.amp_bound, self.amp_mean, self.amp_top, self.amp_now):
            self.amp_plot.addItem(item)
        for p in (self.sweep_plot, self.amp_plot):
            p.setToolTip(FORCED_TIP)
        self.forced_note = note_label()
        forced = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(forced)
        for w in (self.sweep_plot, self.amp_plot, self.forced_note):
            fv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(scatter), "Scatter")
        self.tabs.addTab(ColumnScroll(modes), "Ring modes")
        self.tabs.addTab(ColumnScroll(forced), "Forced")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._on_tab)

        three_panes(self, left, centre, self.tabs, sizes=(290, 690, 620))

        b = self.bindings
        b.bind("speed", self.speed, choices=SPEEDS)
        for name, widget in (
            ("mass", self.cov_m),
            ("stiffness", self.cov_k),
            ("damping", self.cov_c),
            ("count", self.count),
            ("blades", self.blades),
            ("coupling", self.coupling),
            ("mistuning", self.mistuning),
            ("engine_order", self.eo),
            ("hz", self.freq),
            ("sweep", self.sweep),
            ("mode", self.mode),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)

        self.worker = Recompute(self._on_chains, self)  # the scattered chains off the GUI thread
        self.loop = FrameLoop(self, "Variability", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the chain (the Scatter tab's)
    @property
    def system(self) -> ChainSystem:
        return self._chain

    def set_system(self, system: ChainSystem, result=None) -> None:
        """A chain from the window (the Simulation page's): the Scatter tab's, drawn now if the page shows."""
        if self._loading:
            return
        self._chain = system
        chain_page.show_count(self.dof, system.n)
        self._dirty = True
        if self.isVisible():
            self._draw_chains()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self._draw_chains()

    # ------------------------------------------------------------- the state
    def _read(self) -> VariabilityState:
        """The controls as a state (the chain left out)."""
        state = self.bindings.read(self.state)
        return replace(state, pattern=self.state.pattern, seed=self.state.seed, blade=int(self.blade.value()) - 1)

    def practice_state(self) -> VariabilityState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read(), name="", note="", predict=None).with_system(self._chain)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: VariabilityState) -> None:
        """A Thing to try: its chain through the window, set up as it says, and set going."""
        self._take_chain(t)
        self._setup(t, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = VariabilityState("", "", **setup)
        self._take_chain(t)
        self._setup(t, start=False)

    def _take_chain(self, t: VariabilityState) -> None:
        system = t.chain()
        if system is None:
            return
        self._loading = True
        try:
            chain_page.hand_over(self, system)
        finally:
            self._loading = False
        self._chain = system
        chain_page.show_count(self.dof, system.n)

    def _setup(self, t: VariabilityState, start: bool) -> None:
        """Set up as `t` says, at rest or going: a new ring."""
        resolved = view.resolve(t)
        self._loading = True
        self.eo.setMaximum(resolved.blades // 2)
        for box in (self.blade, self.mode):
            box.setMaximum(resolved.blades)
        self.bindings.write(resolved)
        set_quietly(self.blade, resolved.blade + 1)
        self._loading = False
        self.state = resolved
        self.live = view.live(resolved)
        self.arrows_scale = ArrowScale(room=1.0)
        self.gain = 0.0
        self._handled_at = None
        self._drawn = None
        self._show_blade()
        self._stop()
        if start:
            self._run(True)
        self._draw_chains()
        self.redraw()

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        if field in ("speed", "tab"):
            return  # the tab draws itself (`_on_tab`)
        if field in SCATTER_FIELDS:
            self._draw_chains(now=False)
            return
        if field == "mode":
            self._draw_tab()
            return
        self._handled()
        state = self._read()
        if field == "blades":
            self._setup(replace(state, pattern=(), hz=None), start=self.running)
            return
        if field == "mistuning":
            state = replace(state, pattern=())
        if field == "engine_order":
            state = replace(state, hz=None)  # to the new order's tuned resonance
        self._apply(state)

    def _apply(self, state: VariabilityState) -> None:
        """The settings changed as the ring runs: the ring and the drive changed where they differ."""
        resolved = view.resolve(state)
        if resolved.hz != self.freq.value():
            set_quietly(self.freq, resolved.hz)
        self.state = resolved
        view.configure(self.live, resolved)
        self._show_blade()
        self.redraw()

    def _on_roll(self) -> None:
        self._handled()
        self._apply(view.rolled(self._read()))

    def _on_blade_picked(self, *_: object) -> None:
        if self._loading:
            return
        self.state = replace(self.state, blade=int(self.blade.value()) - 1)
        self._show_blade()
        self._draw_moving()

    def _show_blade(self) -> None:
        j = int(self.blade.value()) - 1
        set_quietly(self.blade_k, float(100 * view.deltas(self.state)[j]))

    def _on_blade_k(self, *_: object) -> None:
        if self._loading:
            return
        self._handled()
        self._apply(view.with_blade(self._read(), int(self.blade.value()) - 1, self.blade_k.value()))

    def _on_picked(self, j: int) -> None:
        self.blade.setValue(j + 1)

    def _on_grip_taken(self, name: str, j: int) -> None:
        if name == "blade":
            self.blade.setValue(j + 1)
            self._grip_start = 1.0 + float(view.deltas(self.state)[j])
        else:
            self._grip_start = self.coupling.value() / 100

    def _on_grip_moved(self, name: str, j: int, distance: float) -> None:
        value = GRIPS[name].dragged(self._grip_start, distance)
        if name == "blade":
            set_quietly(self.blade_k, 100 * (value - 1))
            self._on_blade_k()
        else:
            set_quietly(self.coupling, 100 * value)
            self._handled()
            self._apply(self._read())

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, the ring as it is, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self.gain = 0.0
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{self.live.n} blades, {sig(self.live.drive.freq, 4)} Hz, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self.ring_view.show_picture(view.ring_picture(self.live, self.gain, self.state.blade, at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.ring_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.trace_item.setPen(pg.mkPen(c.strong, width=2))
        for line in self.tuned_lines:
            line.setPen(pg.mkPen(c.fit, width=1.5, style=DASH))
        self.blade_bars.setOpts(brush=pg.mkBrush(c.force), pen=None)
        self.tuned_line.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.bound_line.setPen(pg.mkPen(c.grey, width=1.5, style=DOT))
        self.nominal_item.setPen(pg.mkPen(c.strong, width=2.5))
        for item in (self.band_low, self.band_high):
            item.setPen(pg.mkPen(c.mass[0], width=1))
        fill = pg.mkColor(c.mass[0])
        fill.setAlpha(60)
        self.band_fill.setBrush(pg.mkBrush(fill))
        for item in self.sample_items:
            item.setPen(pg.mkPen(c.grey, width=1))
        self.shape_tuned.setOpts(pen=pg.mkPen(c.grey, width=1.5), brush=pg.mkBrush(0, 0, 0, 0))
        self.shape_mis.setOpts(brush=pg.mkBrush(c.mass[0]), pen=None)
        mark(self.pn_tuned, c.grey)
        mark(self.pn_mis, c.mass[0], filled=True)
        mark(self.pn_now, c.force)
        self.sweep_tuned.setPen(pg.mkPen(c.strong, width=2.5, style=DASH))
        self.sweep_now.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        for item, color in ((self.amp_mean, c.mass[0]), (self.amp_top, c.grey)):
            item.setPen(pg.mkPen(color, width=2))
            item.setSymbolBrush(pg.mkBrush(color))
            item.setSymbolPen(None)
        mark(self.amp_now, c.force, filled=True)
        self.amp_bound.setPen(pg.mkPen(c.grey, width=1.5, style=DOT))
        if self.mc is not None and self._mc_chain is self._chain:
            self._show_chains()
        else:
            self._dirty = True  # worked out again for the chain there is, when the page shows
        self.redraw()

    @coalesce.coalesced(covers=("_draw_tab",))
    def redraw(self) -> None:
        """Everything the ring shows, at once (a setup, a change, a theme)."""
        self._drawn = None
        self.trace_y.reset()
        self._draw_moving()
        self._draw_tab()
        settle_plots(self)

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()
        if self.tabs.currentIndex() == view.TAB_FORCED:
            self.sweep_now.setPos(self.live.drive.freq)
        if self._news() != self._drawn:
            self._draw_tab()

    def _news(self) -> tuple:
        """What the ring's tabs are drawn from: the ring, its pattern, the engine order, the mode, the tab."""
        return (
            self.live.ring,
            self.live.deltas.tobytes(),
            self.live.drive.engine_order,
            int(self.mode.value()),
            self.tabs.currentIndex(),
        )

    def _gain(self) -> float:
        """Display units a meter, so the largest swing lately is MAX_SWING: it shrinks at once, grows slowly."""
        t, y = self.live.record.window(view.TRACE_S)
        peak = float(np.max(np.abs(y[:, : self.live.n]))) if t.size else 0.0
        if peak <= 0:
            return self.gain
        gain = MAX_SWING / peak
        self.gain = gain if self.gain <= 0 or gain < self.gain else self.gain + 0.03 * (gain - self.gain)
        return self.gain

    def _draw_moving(self) -> None:
        """The ring, the free body, the trace, the blades' responses, the clock and the readout."""
        live = self.live
        j = self.state.blade
        self.ring_view.show_picture(view.ring_picture(live, self._gain(), j))
        self.free_body.show(view.free_body(live, j, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, j)
        self.trace_item.setData(*tv.picked)
        self.trace_plot.setXRange(*tv.span, padding=0)
        for line, sign in zip(self.tuned_lines, (1, -1), strict=True):
            line.setVisible(tv.tuned > 0)
            line.setPos(sign * tv.tuned)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        self.marks.draw(list(live.edits), tv.span[0])
        bv = view.blades_view(live)
        self.blade_bars.setOpts(x=bv.bars.x, height=bv.bars.y, width=0.7)
        self.bound_line.setPos(bv.bound)
        n = live.n
        self.blades_plot.setXRange(0.4, n + 0.6, padding=0)
        self.blades_plot.setYRange(
            0, max(bv.bound, float(np.max(bv.bars.y)) if not bv.empty else 0.0) * 1.08, padding=0
        )
        self.readout.setText(view.readout(live, bv))

    def _on_tab(self, _index: int) -> None:
        if self.tabs.currentIndex() == view.TAB_SCATTER and self._dirty:
            self._draw_chains()
        self._draw_tab()

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_MODES:
            self._draw_modes()
        elif i == view.TAB_FORCED:
            self._draw_forced()

    def _draw_modes(self) -> None:
        mv = view.modes_view(self.live.ring, self.live.deltas, int(self.mode.value()))
        self.shape_tuned.setOpts(x=mv.tuned.x, height=mv.tuned.y)
        self.shape_mis.setOpts(x=mv.mistuned.x, height=mv.mistuned.y)
        self.shape_plot.setXRange(0.4, mv.n + 0.6, padding=0)
        self.shape_plot.setYRange(-1.1, 1.1, padding=0)
        self.pn_tuned.setData(*mv.pn_tuned)
        self.pn_mis.setData(*mv.pn_mistuned)
        self.pn_now.setData(*mv.now)
        self.pn_plot.setYRange(0, mv.n + 0.5, padding=0)
        self.modes_note.setText(mv.note)

    def _draw_forced(self) -> None:
        fv = view.forced_view(self.live.ring, self.live.deltas, self.live.drive.engine_order)
        p = self.sweep_plot
        while len(self.sweep_items) < len(fv.blades):
            item = pg.PlotDataItem()
            p.addItem(item)
            self.sweep_items.append(item)
        pen = pg.mkPen(colors.mass[0], width=1)
        for j, item in enumerate(self.sweep_items):
            if j < len(fv.blades):
                item.setData(*fv.blades[j])
                item.setPen(pen)
            else:
                item.setData([], [])
        self.sweep_tuned.setData(*fv.tuned)
        self.sweep_now.setPos(self.live.drive.freq)
        p.setXRange(float(fv.f[0]), float(fv.f[-1]), padding=0)
        self.amp_mean.setData(*fv.mean)
        self.amp_top.setData(*fv.top)
        self.amp_now.setData(fv.now.x, fv.now.y)
        self.amp_bound.setPos(fv.bound)
        self.amp_plot.setYRange(0.9, fv.bound + 0.15, padding=0)
        self.forced_note.setText(fv.note)

    # ------------------------------------------------------------- the Scatter tab
    def _draw_chains(self, now: bool = True) -> None:
        """The scattered chains (`monte_carlo`, a pure function of the chain and the scatter) worked out on the
        worker, or now (a trial, a new chain, the page showing: the reader waits for those); `_on_chains` draws
        them. Only while the page shows: it's drawn when it does."""
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        s = self._read()
        f = view.frf_grid(self._chain)
        self._worked_for = self._chain
        job = functools.partial(view.chains, self._chain, view.scatter(s), int(s.count), f)
        if now:
            self.worker.now(job)
        else:
            self.worker.request(job)

    def _on_chains(self, worked: tuple[np.ndarray, MonteCarlo]) -> None:
        self._f, self.mc = worked
        self._mc_chain = self._worked_for
        self._show_chains()

    def _show_chains(self) -> None:
        assert self.mc is not None, "drawn once worked out"
        f = self._f
        cv = view.chains_view(self._chain, view.scatter(self._read()), f, self.mc)
        self.band_low.setData(*cv.low)
        self.band_high.setData(*cv.high)
        for i, item in enumerate(self.sample_items):
            if i < len(cv.samples):
                item.setData(*cv.samples[i])
            else:
                item.setData([], [])
        self.nominal_item.setData(*cv.nominal)
        self.frf_plot.setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)
        self.chains_table.setText(cv.table)
        for item in self.hist_items:
            self.hist_plot.removeItem(item)
        self.hist_items = []
        legend = self.hist_plot.getPlotItem().legend
        legend.clear()
        for h in cv.histograms:
            color = role(h.role)
            item = pg.PlotDataItem(*h.steps, stepMode="center", pen=pg.mkPen(color, width=1.5))
            self.hist_plot.addItem(item)
            legend.addItem(item, h.name)
            self.hist_items.append(item)
            if h.normal.x.size:
                curve = pg.PlotDataItem(*h.normal, pen=pg.mkPen(color, width=1.5, style=DASH))
                self.hist_plot.addItem(curve)
                self.hist_items.append(curve)
        self.hist_plot.setXRange(-cv.span, cv.span, padding=0)
        self.hist_plot.enableAutoRange(axis="y")
        self.hist_note.setText(cv.note)
        settle_plots(self)
