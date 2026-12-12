"""Shock and earthquakes page (#478 Phase 5): a short base motion fired on a shaking table under a row of oscillators
and a building, run live.

The table carries twelve oscillators, their frequencies spread over the shot's band, and the Simulation page's chain
stood up as a building (`view_models/live_shock.LiveShock`). Fired, a pulse (its shape, peak and duration) or an
earthquake matched to a design spectrum shakes the table; each oscillator's largest absolute acceleration is a dot
on the shock response spectrum, solid once no later swing can pass it. The row stands on the table or on a floor
(a component mounted there); a floor's handle changes its story's stiffness as it runs; the building goes on
bearings. Left: the shot, the row, the building, then the Things to try (their predictions asked once the reader
has handled it) and the challenges (the specs, checked live). Center: the table and the picked oscillator's free body, the run's controls, its trace and the
spectrum built live, and the readout. Right: the Spectrum tab (the shot's whole spectrum, primary and residual,
four-way paper), the Building (the modes from the spectrum combined, against the run's story shears), the Design
(a code's spectrum, the records matched to it, the building's modes on it) and the Theory.

What the page shows is `view_models/shock.py`'s and `live_shock.py`'s; its trials, problems, tips and notes are
`course/shock_trials.py`'s (no Qt). The controls are bound to the state (`ShockState`) by `bindings.Bindings`; the
input, the mount and the picked oscillator are hand-set; so Defaults round-trips.

Working on it: `tests/test_shock_page.py` (the page live: firing, the mount, the grips, the trials, Defaults),
`test_live_shock.py` (the Qt-free run), `test_shock_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.model import ChainSystem
from ..core.seismic import GROUNDS, RECORDS, Rule
from ..core.shock import CLASSICAL
from ..course.shock_trials import (
    BUILDING_TIP,
    DESIGN_TIP,
    DOTS_TIP,
    FORCES_TIP,
    NOTES_HTML,
    OPENING,
    PROBLEMS,
    SPECTRUM_TIP,
    TABLE_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..course.style import colors
from ..view_models import shock as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.shock import INPUTS, SPEEDS, ShockState
from ..view_models.text import number as sig
from . import chain_page, coalesce, settle_plots
from .bindings import Bindings
from .challenge import ChallengeBox
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll
from .lesson import Form, TrialBox, combo, mark, marker, note_label, plot, readout_label, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .scrub import Scrub
from .table_view import TableView
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "ShockPage"]

DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
STORY = Grip("story", 0.05, 20.0, per=0.5)  # a story's stiffness factor: e times every 0.5 display units sideways


class ShockPage(QtWidgets.QWidget, LivePage):
    """The shot, the row and the building on the left; the table, its free body, the trace and the spectrum built
    live in the center; the Spectrum, Building, Design and Theory tabs on the right."""

    PLAYED_AFTER = 1.0  # s of run after a change: a shot's spectrum is built by then
    STEP = 0.02

    dof_requested = QtCore.Signal(int)
    edit_parameters = QtCore.Signal()
    system_requested = QtCore.Signal(object)

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self._handled_at: float | None = None
        self._loading = False
        self._story_start = 1.0
        self._story_chain: ChainSystem | None = None  # the chain a story's drag began from
        self._drawn: tuple | None = None
        self._chain = ChainSystem.uniform(4)
        self.bindings = Bindings(ShockState, self)
        self.state = view.resolve(OPENING, self._chain)
        self.live = view.live(self.state, self._chain)

        # --- left: the shot, the row, the building, the Things to try
        shot = Form("The shot")
        self.input = combo(INPUTS, TIPS["input"])
        shot.add("Input:", self.input)
        self.input.currentIndexChanged.connect(self._on_input)
        self.peak = shot.number("Peak:", 0.1, 1000.0, 10.0, 2, " g", TIPS["peak"])
        self.duration = shot.number("Duration:", 0.1, 2000.0, 100.0, 2, " ms", TIPS["duration"])
        self.fire_button = QtWidgets.QPushButton("Fire")
        self.fire_button.setToolTip(TIPS["fire"])
        self.fire_button.clicked.connect(self._on_fire)
        shot.row(self.fire_button)

        oscillators = Form("The row")
        self.q = oscillators.number("Q:", 1.0, 200.0, 10.0, 1, "", TIPS["q"])
        self.mount = combo(("The table",), TIPS["mount"])
        oscillators.add("Mounted on:", self.mount)
        self.mount.currentIndexChanged.connect(self._on_mount)

        building = Form("The building")
        self.dof = chain_page.dof_box(self)
        building.add("Floors:", self.dof, chain_page.DOF_TIP)
        self.bearings = QtWidgets.QCheckBox("On bearings")
        self.bearings.setToolTip(TIPS["bearings"])
        building.row(self.bearings)
        building.row(
            chain_page.edit_link(
                self, "Its floors, stories and dampers are the <a href='#sim'>Simulation page</a>'s chain."
            )
        )

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Shots to come back to, fired at once. Once you've handled the table, some ask you to predict what "
            "you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (shot, oscillators, building, self.trials, self.challenge):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the table and the free body, the run, the trace, the spectrum built live, the readout
        self.table_view = view_widget = TableView()
        view_widget.setToolTip(TABLE_TIP)
        view_widget.setMinimumHeight(240)
        view_widget.grip_taken.connect(self._on_grip_taken)
        view_widget.grip_moved.connect(self._on_grip_moved)
        view_widget.grip_released.connect(self._on_grip_released)
        view_widget.picked.connect(self._on_picked)
        self.arrows_scale = ArrowScale(room=1.0)
        self.free_body = FreeBodyView(name="The forces on the picked oscillator", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, nothing fired, the table as it is.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Acceleration", "g", "Time since the shot (s)", None, height=110)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        self.table_trace = pg.PlotDataItem()
        self.picked_trace = pg.PlotDataItem()
        for item in (self.table_trace, self.picked_trace):
            self.trace_plot.addItem(item)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        decimate(self.trace_plot)

        self.dots_plot = plot("Peak acceleration", "g", "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.dots_plot.setToolTip(DOTS_TIP)
        self.dots_plot.setMouseEnabled(x=False, y=False)
        self.dots_reached = marker(9, name="reached")
        self.dots_rising = marker(9, name="still rising")
        self.dots_picked = marker(16)
        self.mode_lines: list[pg.InfiniteLine] = []
        for item in (self.dots_reached, self.dots_rising, self.dots_picked):
            self.dots_plot.addItem(item)
        add_legend(self.dots_plot.getPlotItem(), offset=(10, 10))
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(view_widget, 3)
        body.addWidget(self.free_body, 2)
        cv.addLayout(body, 4)
        cv.addLayout(row)
        cv.addWidget(self.trace_plot, 2)
        cv.addWidget(self.dots_plot, 2)
        cv.addWidget(self.readout)

        # --- right: the Spectrum tab
        self.split = QtWidgets.QCheckBox("Primary and residual")
        self.split.setToolTip(TIPS["split"])
        self.tripartite = QtWidgets.QCheckBox("Four-way paper")
        self.tripartite.setToolTip(TIPS["tripartite"])
        self.spectrum_plot = plot("Peak acceleration", "g", "Frequency", "Hz", log_x=True, log_y=True, height=260)
        self.spectrum_plot.setToolTip(SPECTRUM_TIP)
        add_legend(self.spectrum_plot.getPlotItem(), offset=(10, 10))
        self.srs_item = pg.PlotDataItem(name="maximax")
        self.primary_item = pg.PlotDataItem(name="primary")
        self.residual_item = pg.PlotDataItem(name="residual")
        self.peak_line = pg.InfiniteLine(angle=0)
        self.impulse_item = pg.PlotDataItem()
        self.spectrum_dots = marker(8)
        for item in (self.impulse_item, self.srs_item, self.primary_item, self.residual_item, self.spectrum_dots):
            self.spectrum_plot.addItem(item)
        self.spectrum_plot.addItem(self.peak_line, ignoreBounds=True)
        self.spectrum_note = note_label()
        spectrum = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(spectrum)
        for w in (self.split, self.tripartite, self.spectrum_plot, self.spectrum_note):
            sv.addWidget(w)

        # --- right: the Building tab
        rules = Form("The modes combined")
        self.rule = combo(tuple(r.value for r in Rule), TIPS["rule"])
        rules.add("Rule:", self.rule)
        self.shear_plot = plot("Story shear", "N", "Story", None, height=220)
        self.shear_plot.setToolTip(BUILDING_TIP)
        add_legend(self.shear_plot.getPlotItem(), offset=(-10, 10))
        self.shear_bars = pg.BarGraphItem(x=[], height=[], width=0.6, name="the run")
        self.shear_rule = pg.PlotDataItem(name="from the spectrum", symbol="o", symbolSize=7)
        for item in (self.shear_bars, self.shear_rule):
            self.shear_plot.addItem(item)
        self.modes_table = readout_label()
        self.building_note = note_label()
        building_tab = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(building_tab)
        for w in (rules, self.shear_plot, self.modes_table, self.building_note):
            bv.addWidget(w)

        # --- right: the Design tab
        code = Form("The design spectrum")
        self.pga = code.number("a<sub>g</sub>:", 0.05, 1.0, 0.3, 2, " g", TIPS["pga"])
        self.ground = combo(GROUNDS, TIPS["ground"])
        code.add("Ground:", self.ground)
        self.zeta_design = code.number("ζ:", 1.0, 30.0, 5.0, 1, " %", TIPS["zeta_design"])
        self.record = code.number("Record:", 1, RECORDS, 1, 0, "", TIPS["record"])
        self.design_plot = plot("S<sub>a</sub>", "g", "Period", "s", height=240)
        self.design_plot.setToolTip(DESIGN_TIP)
        add_legend(self.design_plot.getPlotItem(), offset=(-10, 10))
        self.target_item = pg.PlotDataItem(name="design")
        self.mean_item = pg.PlotDataItem(name="records' mean")
        self.modes_item = marker(10, name="the building's modes")
        for item in (self.target_item, self.mean_item, self.modes_item):
            self.design_plot.addItem(item)
        self.design_note = note_label()
        design = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(design)
        for w in (code, self.design_plot, self.design_note):
            dv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(spectrum), "Spectrum")
        self.tabs.addTab(ColumnScroll(building_tab), "Building")
        self.tabs.addTab(ColumnScroll(design), "Design")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._on_tab)

        three_panes(self, left, centre, self.tabs, sizes=(290, 690, 620))

        b = self.bindings
        b.bind("speed", self.speed, choices=SPEEDS)
        b.bind("rule", self.rule, choices=tuple(Rule))
        for name, widget in (
            ("peak", self.peak),
            ("duration", self.duration),
            ("q", self.q),
            ("bearings", self.bearings),
            ("pga", self.pga),
            ("ground", self.ground),
            ("zeta_design", self.zeta_design),
            ("record", self.record),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)
        self.split.toggled.connect(self._on_view_option)
        self.tripartite.toggled.connect(self._on_view_option)

        self.loop = FrameLoop(self, "Shock", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the chain (the building)
    @property
    def system(self) -> ChainSystem:
        return self._chain

    def set_system(self, system: ChainSystem, result=None) -> None:
        """A chain from the window (the Simulation page's): the building, changed as it runs."""
        if self._loading:
            return
        self._chain = system
        chain_page.show_count(self.dof, system.n)
        self._fill_mounts(system.n)
        self._apply(self._read())

    # ------------------------------------------------------------- the state
    def _read(self) -> ShockState:
        """The controls as a state (the chain left out)."""
        state = self.bindings.read(self.state)
        i = self.input.currentIndex()
        quake = i == len(CLASSICAL)
        return replace(
            state,
            shape=self.state.shape if quake else CLASSICAL[i],
            quake=quake,
            mount=max(self.mount.currentIndex(), 0),
            picked=self.state.picked,
            masses=(),
            springs=(),
            dampers=(),
        )

    def practice_state(self) -> ShockState:
        """The building and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read(), name="", note="", predict=None).with_system(self._chain)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: ShockState) -> None:
        """A Thing to try: its building through the window, set up as it says, and fired."""
        self._take_chain(t)
        self._setup(t, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its building through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = ShockState("", "", **setup)
        self._take_chain(t)
        self._setup(t, start=False)

    def _take_chain(self, t: ShockState) -> None:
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

    def _fill_mounts(self, n: int) -> None:
        keep = self.mount.currentIndex()
        self.mount.blockSignals(True)
        self.mount.clear()
        self.mount.addItems(["The table", *(f"Floor {k}" for k in range(1, n + 1))])
        self.mount.setCurrentIndex(min(max(keep, 0), n))
        self.mount.blockSignals(False)

    def _setup(self, t: ShockState, start: bool) -> None:
        """Set up as `t` says, at rest, or fired and going: a new run."""
        resolved = replace(view.resolve(t, self._chain), masses=(), springs=(), dampers=())
        self._loading = True
        self._fill_mounts(view.building(resolved, self._chain).n)
        self.bindings.write(resolved)
        set_quietly(self.input, len(CLASSICAL) if resolved.quake else CLASSICAL.index(resolved.shape))
        set_quietly(self.mount, resolved.mount)
        self._show_input(resolved.quake)
        self._loading = False
        self.state = resolved
        self.live = view.live(resolved, self._chain)
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._drawn = None
        self._stop()
        if start:
            view.fire(self.live, resolved)
            self._run(True)
        self.redraw()

    def _show_input(self, quake: bool) -> None:
        for box in (self.peak, self.duration):
            box.setEnabled(not quake)

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        if field in ("speed", "tab"):
            return  # the tab draws itself (`_on_tab`)
        if field == "rule":
            self._draw_tab()
            return
        self._handled()
        self._apply(self._read())

    def _on_input(self, *_: object) -> None:
        if self._loading:
            return
        self._handled()
        state = self._read()
        self._show_input(state.quake)
        if not state.quake:
            state = replace(state, duration=None)  # a pulse's duration from the building again
        self._apply(state)

    def _on_mount(self, *_: object) -> None:
        if self._loading:
            return
        self._handled()
        self._apply(self._read())

    def _on_view_option(self, *_: object) -> None:
        self._drawn = None
        self._draw_tab()

    def _apply(self, state: ShockState) -> None:
        """The settings changed as the table runs: the building, the row and its mount changed where they differ;
        the shot as it was until the next one's fired."""
        resolved = replace(view.resolve(state, self._chain), masses=(), springs=(), dampers=())
        if resolved.duration != self.duration.value():
            set_quietly(self.duration, resolved.duration)
        self.state = resolved
        view.configure(self.live, resolved, self._chain)
        self._drawn = None
        self.redraw()

    def _on_fire(self) -> None:
        """The shot on the table now, and the table running."""
        self._handled()
        self.state = replace(view.resolve(self._read(), self._chain), masses=(), springs=(), dampers=())
        view.fire(self.live, self.state)
        self.arrows_scale = ArrowScale(room=1.0)
        if not self.running:
            self._run(True)
        self.redraw()

    def _on_picked(self, j: int) -> None:
        self.state = replace(self.state, picked=j)
        self.arrows_scale = ArrowScale(room=1.0)
        self._draw_moving()

    def _on_grip_taken(self, name: str, i: int) -> None:
        self._story_chain = self._chain
        self._story_start = 1.0

    def _on_grip_moved(self, name: str, i: int, distance: float) -> None:
        base = self._story_chain
        assert base is not None, "moved once taken"
        factor = STORY.dragged(self._story_start, distance)
        k = base.stiffness.copy()
        k[i] *= factor
        self._chain = ChainSystem(base.masses.copy(), k, base.damping.copy())
        self._handled()
        self._apply(self._read())

    def _on_grip_released(self, name: str, i: int) -> None:
        """The drag's chain through the window, so the Simulation page and the pages after it follow."""
        self._story_chain = None
        chain = self._chain
        self._loading = True
        try:
            chain_page.hand_over(self, chain)
        finally:
            self._loading = False

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _resumed(self) -> None:
        if self.live.rec is None:  # nothing fired yet: Start fires the shot
            view.fire(self.live, self.state)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, nothing fired, the table as it is, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{self.live.n} floors, {self.live.m} oscillators, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self.table_view.show_picture(view.table_picture(self.live, self.state.picked, at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.table_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.table_trace.setPen(pg.mkPen(c.grey, width=1.5))
        self.picked_trace.setPen(pg.mkPen(c.mass[1], width=2))
        mark(self.dots_reached, c.mass[1], filled=True)
        mark(self.dots_rising, c.mass[1])
        mark(self.dots_picked, c.strong)
        for line in self.mode_lines:
            line.setPen(pg.mkPen(c.mass[0], width=1.2, style=DOT))
        self.srs_item.setPen(pg.mkPen(c.strong, width=2.5))
        self.primary_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.residual_item.setPen(pg.mkPen(c.mass[2], width=1.5, style=DASH))
        self.peak_line.setPen(pg.mkPen(c.grey, width=1.5, style=DASH))
        self.impulse_item.setPen(pg.mkPen(c.grey, width=1.5, style=DASH))
        mark(self.spectrum_dots, c.mass[1], filled=True)
        self.shear_bars.setOpts(brush=pg.mkBrush(c.force), pen=None)
        self.shear_rule.setPen(pg.mkPen(c.strong, width=2))
        self.shear_rule.setSymbolBrush(pg.mkBrush(c.strong))
        self.shear_rule.setSymbolPen(None)
        self.target_item.setPen(pg.mkPen(c.strong, width=2.5))
        self.mean_item.setPen(pg.mkPen(c.mass[0], width=1.5, style=DASH))
        mark(self.modes_item, c.force, filled=True)
        self._drawn = None
        self.redraw()

    @coalesce.coalesced(covers=("_draw_tab",))
    def redraw(self) -> None:
        """Everything the table shows, at once (a setup, a change, a theme)."""
        self._drawn = None
        self.trace_y.reset()
        self._draw_moving()
        self._draw_tab()
        settle_plots(self)

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()
        if self._news() != self._drawn:
            self._draw_tab()

    def _news(self) -> tuple:
        """What the tabs are drawn from: the shot, the building, the row, whether the peaks are in, the tab."""
        live = self.live
        return (
            id(live.rec),
            live.building,
            live.freqs.tobytes(),
            live.zeta,
            bool(live.peaks.reached.all()),
            self.tabs.currentIndex(),
        )

    def _draw_moving(self) -> None:
        """The table, the free body, the trace, the spectrum's dots, the clock and the readout."""
        live = self.live
        j = min(self.state.picked, live.m - 1)
        self.table_view.show_picture(view.table_picture(live, j))
        self.free_body.show(view.free_body(live, j, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, j)
        self.table_trace.setData(*tv.table)
        self.picked_trace.setData(*tv.picked)
        self.trace_plot.setXRange(*tv.span, padding=0)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        self.marks.draw([t - live.changed_at for t in live.edits], tv.span[0])
        d = view.dots(live, j)
        self.dots_reached.setData(*d.reached)
        self.dots_rising.setData(*d.rising)
        self.dots_picked.setData(*d.picked)
        self._draw_modes(d.modes)
        f = live.freqs
        self.dots_plot.setXRange(math.log10(f[0] / 1.3), math.log10(f[-1] * 1.3), padding=0)
        self.readout.setText(view.readout(live, j))

    def _draw_modes(self, modes: tuple[float, ...]) -> None:
        while len(self.mode_lines) < len(modes):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(colors.mass[0], width=1.2, style=DOT))
            self.dots_plot.addItem(line, ignoreBounds=True)
            self.mode_lines.append(line)
        for i, line in enumerate(self.mode_lines):
            line.setVisible(i < len(modes))
            if i < len(modes):
                line.setPos(math.log10(modes[i]))

    def _on_tab(self, _index: int) -> None:
        self._draw_tab()

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_SPECTRUM:
            self._draw_spectrum()
        elif i == view.TAB_BUILDING:
            self._draw_building()
        elif i == view.TAB_DESIGN:
            self._draw_design()

    def _draw_spectrum(self) -> None:
        sv = view.spectrum_view(self.live)
        items = (self.srs_item, self.primary_item, self.residual_item, self.impulse_item, self.spectrum_dots)
        if sv is None:
            for item in items:
                item.setData([], [])
            self.peak_line.hide()
            self.spectrum_note.setText("Fire a shot to see its whole spectrum.")
            return
        four_way = self.tripartite.isChecked()
        split = self.split.isChecked() and not four_way
        if four_way:
            self.spectrum_plot.setLabel("left", "Pseudo-velocity", units="m/s")
            self.srs_item.setData(*sv.pseudo_velocity)
            for item in (self.impulse_item, self.spectrum_dots):
                item.setData([], [])
            self.peak_line.hide()
        else:
            self.spectrum_plot.setLabel("left", "Peak acceleration", units="g")
            self.srs_item.setData(*sv.maximax)
            self.impulse_item.setData(*sv.impulse)
            self.peak_line.show()
            self.peak_line.setPos(math.log10(sv.peak))
            self.spectrum_dots.setData(*view.dots(self.live, self.state.picked).reached)
        self.primary_item.setData(*(sv.primary if split else ([], [])))
        self.residual_item.setData(*(sv.residual if split else ([], [])))
        x = sv.maximax.x
        self.spectrum_plot.setXRange(math.log10(x[0]), math.log10(x[-1]), padding=0)
        top = sv.pseudo_velocity.y if four_way else sv.maximax.y
        lo = float(np.min(top[top > 0])) if np.any(top > 0) else 1e-3
        self.spectrum_plot.setYRange(math.log10(lo / 2), math.log10(float(np.max(top)) * 2), padding=0)
        self.spectrum_note.setText(sv.note)

    def _draw_building(self) -> None:
        bv = view.building_view(self.live, self._rule())
        if bv is None:
            self.shear_bars.setOpts(x=[], height=[])
            self.shear_rule.setData([], [])
            self.modes_table.setText("")
            self.building_note.setText("Fire a shot to see the building's peaks.")
            return
        self.shear_bars.setOpts(x=bv.run.x, height=bv.run.y, width=0.6)
        self.shear_rule.setData(*bv.rule)
        n = bv.run.x.size
        self.shear_plot.setXRange(0.4, n + 0.6, padding=0)
        self.shear_plot.setYRange(0, max(float(np.max(bv.run.y)), float(np.max(bv.rule.y))) * 1.1, padding=0)
        self.modes_table.setText(bv.table)
        self.building_note.setText(bv.note)

    def _rule(self) -> Rule:
        return tuple(Rule)[max(self.rule.currentIndex(), 0)]

    def _draw_design(self) -> None:
        dv = view.design_view(self._read(), self._chain)
        self.target_item.setData(*dv.target)
        self.mean_item.setData(*dv.mean)
        self.modes_item.setData(*dv.modes)
        self.design_plot.setXRange(0.0, 4.0, padding=0)
        self.design_plot.enableAutoRange(axis="y")
        self.design_note.setText(dv.note)
