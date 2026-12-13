"""Fatigue page (#478 Phase 5): a bracket on a randomly shaken base, live, its root's stress counted by rainflow as
it runs and its damage added up by Miner's rule, against the spectral estimates.

The bracket (a mass on its root's spring, its payload on a mount) is shaken at its base by band-limited random
acceleration and stepped exactly (`view_models/live_fatigue.LiveFatigue`, on Random vibration's run). Left: the
shaking's level, the bracket (its mass, the payload, the root's and the mount's stiffness, the damping), then the
Things to try (their predictions asked once the reader has handled it) and the challenge. Center: the bracket
drawn shaking, with grips on every mass, spring and damper, and its free body beside it; the run's controls; the
root's stress; the readout of what's been counted since the last change. Right: the Rainflow tab (the count as it
goes), Ranges (the counted ranges against Rayleigh's and Dirlik's, and where the damage comes from), Damage (the
S–N curve and its controls, the counted cycles against it, Miner's sum against the estimates) and the Theory.

What the page shows is `view_models/fatigue.py`'s; its trials, problems, tips and notes are
`course/fatigue_trials.py`'s (no Qt). The controls are bound to the state (`FatigueState`) by `bindings.Bindings`,
so Defaults round-trips.

Working on it: `tests/test_fatigue_page.py` (the page live: a trial, the grips, the tabs, the scrub, Defaults),
`test_live_fatigue.py` (the Qt-free run), `test_fatigue_view.py` (the panels, each trial's note), `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.fatigue_trials import (
    CHAIN_TIP,
    DAMAGE_TIP,
    FORCES_TIP,
    NOTES_HTML,
    OPENING,
    PROBLEMS,
    RAINFLOW_TIP,
    RANGES_TIP,
    SN_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..course.style import colors
from ..view_models import fatigue as view
from ..view_models.fatigue import SPEEDS, FatigueState
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.text import number as sig
from . import coalesce, settle_plots
from .bindings import Bindings
from .challenge import ChallengeBox
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll
from .lesson import Form, TrialBox, mark, marker, note_label, plot, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .random_chain_view import RandomChainView
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "FatiguePage"]

DASH, DOT = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
TAB_EVERY = 10  # frames between redraws of the Ranges and Damage tabs while it runs
# what each grip sets (the boxes' fields): e times every `per` display units dragged, within the box's range
GRIPS = {
    "arm": Grip("arm", 0.2, 20.0, per=0.4),
    "payload": Grip("payload", 0.1, 20.0, per=0.4),
    "k_arm": Grip("k_arm", 20.0, 5000.0, per=0.3),
    "k_mount": Grip("k_mount", 2.0, 5000.0, per=0.3),
    "zeta": Grip("zeta", 0.5, 20.0, per=0.3),
}
HANDLES = {("mass", 0): "arm", ("mass", 1): "payload", ("stiffness", 0): "k_arm", ("stiffness", 1): "k_mount"}


def _field(name: str, i: int) -> str:
    """The state's field a chain grip sets (both dampers set the one damping ratio)."""
    return "zeta" if name == "damping" else HANDLES[(name, i)]


class FatiguePage(QtWidgets.QWidget, LivePage):
    """The shaking and the bracket on the left; the bracket shaking, its free body, the stress and the readout in
    the center; the Rainflow, Ranges, Damage and Theory tabs on the right."""

    PLAYED_AFTER = 3.0
    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self._handled_at: float | None = None
        self._loading = False
        self._grip_start = 0.0
        self._frames = 0  # since the Ranges or Damage tab was last drawn
        self._read = -1  # the reversals read when the Rainflow tab was last drawn
        self.bindings = Bindings(FatigueState, self)
        self.state = OPENING
        self.live = view.live(OPENING)
        self.arrows_scale = ArrowScale(room=1.0)

        # --- left: the shaking, the bracket, the Things to try, the challenge
        shakebox = Form("The shaking")
        self.level = shakebox.number("Level:", 0.001, 1.0, 0.02, 3, " g²/Hz", TIPS["level"])
        band = note_label()
        band.setText("Flat from 10 to 250 Hz, at the bracket's base.")
        shakebox.row(band)

        bracketbox = Form("The bracket")
        self.arm = bracketbox.number("Bracket:", 0.2, 20.0, 2.0, 2, " kg", TIPS["arm"])
        self.payload = bracketbox.number("Payload:", 0.1, 20.0, 1.0, 2, " kg", TIPS["payload"])
        self.k_arm = bracketbox.number("Root:", 20.0, 5000.0, 400.0, 0, " kN/m", TIPS["k_arm"])
        self.k_mount = bracketbox.number("Mount:", 2.0, 5000.0, 40.0, 1, " kN/m", TIPS["k_mount"])
        self.zeta = bracketbox.number("Damping:", 0.5, 20.0, 2.0, 1, " %", TIPS["zeta"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, started at once. Once you've handled the bracket, some ask you to predict "
            "what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (shakebox, bracketbox, self.trials, self.challenge):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the bracket and its free body, the run, the stress, the readout
        self.chain_view = RandomChainView()
        self.chain_view.setAccessibleName("The bracket and its payload, shaken as it runs")
        self.chain_view.setToolTip(CHAIN_TIP)
        self.chain_view.setMinimumHeight(150)
        self.chain_view.grip_taken.connect(self._on_grip_taken)
        self.chain_view.grip_moved.connect(self._on_grip_moved)
        self.chain_view.set_masses(self.live.random.system.masses)
        self.chain_view.watch("spring", 0)
        self.free_body = FreeBodyView(name="The forces on the bracket", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the count emptied, the bracket as it is.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Root stress", "MPa", "Time", "s", height=140)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        self.stress_item = pg.PlotDataItem()
        self.trace_plot.addItem(self.stress_item)
        self.sigma_lines = [pg.InfiniteLine(angle=0, movable=False) for _ in range(2)]
        for line in self.sigma_lines:
            self.trace_plot.addItem(line)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        decimate(self.trace_plot)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.chain_view, 3)
        body.addWidget(self.free_body, 2)
        cv.addLayout(body, 4)
        cv.addLayout(row)
        cv.addWidget(self.trace_plot, 3)
        cv.addWidget(self.readout)

        # --- right: the Rainflow tab
        self.rf_plot = plot("Stress", "MPa", "Reversal", None, height=300)
        self.rf_plot.setToolTip(RAINFLOW_TIP)
        self.rf_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.rf_plot.getPlotItem(), offset=(-10, 10))
        self.rf_path = pg.PlotDataItem(symbol="o", symbolSize=5, name="reversals read")
        self.rf_full = pg.PlotDataItem(connect="pairs", name="a full cycle counted")
        self.rf_half = pg.PlotDataItem(connect="pairs", name="half a cycle")
        self.rf_open = marker(13, name="still on the stack")
        for item in (self.rf_path, self.rf_full, self.rf_half, self.rf_open):
            self.rf_plot.addItem(item)
        self.rf_note = LiveLabel(wrap=True)
        rf_tab = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(rf_tab)
        rv.addWidget(self.rf_plot)
        rv.addWidget(self.rf_note)

        # --- right: the Ranges tab
        self.ranges_plot = plot("Density (per MPa)", None, "Stress range", "MPa", height=190)
        self.ranges_plot.setToolTip(RANGES_TIP)
        add_legend(self.ranges_plot.getPlotItem(), offset=(-10, 10))
        self.counted_item = pg.PlotDataItem(stepMode="center", name="counted")
        self.rayleigh_item = pg.PlotDataItem(name="Rayleigh (narrow band)")
        self.dirlik_item = pg.PlotDataItem(name="Dirlik")
        for item in (self.counted_item, self.rayleigh_item, self.dirlik_item):
            self.ranges_plot.addItem(item)
        self.weighted_plot = plot("Share of the damage (per MPa)", None, "Stress range", "MPa", height=190)
        self.weighted_plot.setToolTip(RANGES_TIP)
        self.counted_w = pg.PlotDataItem(stepMode="center")
        self.rayleigh_w = pg.PlotDataItem()
        self.dirlik_w = pg.PlotDataItem()
        for item in (self.counted_w, self.rayleigh_w, self.dirlik_w):
            self.weighted_plot.addItem(item)
        self.weighted_plot.setXLink(self.ranges_plot)
        self.ranges_note = note_label()
        ranges_tab = QtWidgets.QWidget()
        gv = QtWidgets.QVBoxLayout(ranges_tab)
        for w in (self.ranges_plot, self.weighted_plot, self.ranges_note):
            gv.addWidget(w)

        # --- right: the Damage tab
        detail = Form("The detail's S–N curve")
        self.b = detail.number("Slope b:", 2.0, 12.0, 3.0, 1, "", TIPS["b"])
        self.s_ref = detail.number("Range at 2 million:", 10.0, 500.0, 80.0, 0, " MPa", TIPS["s_ref"])
        self.sn_plot = plot("Stress range", "MPa", "Cycles", None, log_x=True, log_y=True, height=190)
        self.sn_plot.setToolTip(SN_TIP)
        add_legend(self.sn_plot.getPlotItem(), offset=(-10, 10))
        self.sn_item = pg.PlotDataItem(name="S–N curve")
        self.spectrum_item = pg.PlotDataItem(name="counted, at least this range")
        self.ref_item = marker(9)
        for item in (self.sn_item, self.spectrum_item, self.ref_item):
            self.sn_plot.addItem(item)
        self.damage_plot = plot("Miner's sum", None, "Time counted", "s", height=170)
        self.damage_plot.setToolTip(DAMAGE_TIP)
        add_legend(self.damage_plot.getPlotItem(), offset=(10, 10))
        self.damage_item = pg.PlotDataItem(name="counted")
        self.dirlik_line = pg.PlotDataItem(name="Dirlik")
        self.narrow_line = pg.PlotDataItem(name="narrow band")
        for item in (self.narrow_line, self.dirlik_line, self.damage_item):
            self.damage_plot.addItem(item)
        self.damage_note = note_label()
        damage_tab = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(damage_tab)
        for w in (detail, self.sn_plot, self.damage_plot, self.damage_note):
            dv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(rf_tab), "Rainflow")
        self.tabs.addTab(ColumnScroll(ranges_tab), "Ranges")
        self.tabs.addTab(ColumnScroll(damage_tab), "Damage")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._on_tab)

        three_panes(self, left, centre, self.tabs, sizes=(280, 700, 620))

        b = self.bindings
        b.bind("speed", self.speed, choices=SPEEDS)
        for name, widget in (
            ("level", self.level),
            ("arm", self.arm),
            ("payload", self.payload),
            ("k_arm", self.k_arm),
            ("k_mount", self.k_mount),
            ("zeta", self.zeta),
            ("b", self.b),
            ("s_ref", self.s_ref),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Fatigue", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def _read_state(self) -> FatigueState:
        return self.bindings.read(self.state)

    def practice_state(self) -> FatigueState:
        """The page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read_state(), name="", note="", predict=None)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: FatigueState) -> None:
        """A Thing to try: set up as it says, and running."""
        self._setup(t, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): set up as it says, at rest."""
        self.trials.combo.unpick()
        self._setup(FatigueState("", "", **setup), start=False)

    def _setup(self, t: FatigueState, start: bool) -> None:
        """Set up as `t` says: a new run from rest, waiting or going."""
        self._loading = True
        self.bindings.write(t)
        self._loading = False
        self.state = t
        self.live = view.live(t)
        self.chain_view.set_masses(self.live.random.system.masses)
        self.arrows_scale.reset()
        self._handled_at = None
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        self.state = self._read_state()
        if field in ("speed", "tab"):
            self._draw_tab()
            return
        self._handled()
        view.configure(self.live, self.state)
        self.chain_view.set_masses(self.live.random.system.masses)
        self.redraw()

    def _box(self, field: str) -> QtWidgets.QDoubleSpinBox:
        return {
            "arm": self.arm,
            "payload": self.payload,
            "k_arm": self.k_arm,
            "k_mount": self.k_mount,
            "zeta": self.zeta,
        }[field]

    def _on_grip_taken(self, name: str, i: int) -> None:
        self._grip_start = self._box(_field(name, i)).value()

    def _on_grip_moved(self, name: str, i: int, distance: float) -> None:
        field = _field(name, i)
        self._box(field).setValue(GRIPS[field].dragged(self._grip_start, distance))  # through the box: live

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, the count emptied, the bracket as it is, waiting."""
        self.live.reset()
        self.arrows_scale.reset()
        self.trace_y.reset()
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{sig(self._speed())}×, tab {self.tabs.currentIndex()}"

    def _show_scrub(self) -> None:
        tr = self.live.random.trace
        if tr.size > 1:
            end = float(tr.t[tr.size - 1])
            first, last = view.trace(self.live).span
            self.scrub.show(end, max(float(tr.t[0]), end - (last - first)))

    def _on_scrubbed(self, t: float) -> None:
        d = view.picture_at(self.live, t)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale, d.ground)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.stress_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        for line in self.sigma_lines:
            line.setPen(pg.mkPen(c.fit, width=1.2, style=DASH))
        self.rf_path.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.rf_path.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.rf_path.setSymbolPen(None)
        self.rf_full.setPen(pg.mkPen(c.force, width=2.5))
        self.rf_half.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        mark(self.rf_open, c.strong)
        self.counted_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.counted_w.setPen(pg.mkPen(c.mass[0], width=2))
        self.rayleigh_item.setPen(pg.mkPen(c.mass[2], width=1.5, style=DOT))
        self.rayleigh_w.setPen(pg.mkPen(c.mass[2], width=1.5, style=DOT))
        self.dirlik_item.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.dirlik_w.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.sn_item.setPen(pg.mkPen(c.strong, width=2))
        self.spectrum_item.setPen(pg.mkPen(c.mass[0], width=2))
        mark(self.ref_item, c.strong, filled=True)
        self.damage_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.dirlik_line.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.narrow_line.setPen(pg.mkPen(c.mass[2], width=1.5, style=DOT))
        self.redraw()

    @coalesce.coalesced(covers=("_draw_tab",))
    def redraw(self) -> None:
        """Everything the page shows, at once (a setup, a change, a theme)."""
        self.trace_y.reset()
        self._draw_moving()
        self._draw_tab()
        settle_plots(self)

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()
        self._frames += 1
        tab = self.tabs.currentIndex()
        if tab == view.TAB_RAINFLOW and self.live.rainflow.read != self._read:
            self._draw_tab()
        elif tab in (view.TAB_RANGES, view.TAB_DAMAGE) and (not frame or self._frames >= TAB_EVERY):
            self._draw_tab()

    def _draw_moving(self) -> None:
        """The bracket, the free body, the stress, the clock and the readout."""
        live = self.live
        d = view.chain_drawing(live)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale, d.ground)
        self.free_body.show(view.free_body(live, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live)
        self.stress_item.setData(*tv.stress)
        for line, k in zip(self.sigma_lines, (1, -1), strict=True):
            line.setValue(k * tv.sigma)
        self.trace_plot.setXRange(*tv.span, padding=0)
        self.trace_y.fit(-3.5 * tv.sigma, 3.5 * tv.sigma)
        self.marks.draw(list(live.edits), tv.span[0])
        self.readout.setText(view.readout(live))

    def _on_tab(self, _index: int) -> None:
        self._draw_tab()

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._frames = 0
        i = self.tabs.currentIndex()
        if i == view.TAB_RAINFLOW:
            self._draw_rainflow()
        elif i == view.TAB_RANGES:
            self._draw_ranges()
        elif i == view.TAB_DAMAGE:
            self._draw_damage()

    def _draw_rainflow(self) -> None:
        self._read = self.live.rainflow.read
        rv = view.rainflow_view(self.live)
        self.rf_path.setData(*rv.reversals)
        self.rf_open.setData(*rv.open)
        for item, segments in ((self.rf_full, rv.full), (self.rf_half, rv.half)):
            if segments:
                xs = np.array([[a, c] for a, _, c, _ in segments]).ravel()
                ys = np.array([[b, d] for _, b, _, d in segments]).ravel()
                item.setData(xs, ys)
            else:
                item.setData([], [])
        self.rf_plot.setXRange(*rv.span, padding=0.02)
        if rv.reversals.y.size:
            top = max(3.5 * self.live.prediction().rates.sigma, float(np.max(np.abs(rv.reversals.y))))
            self.rf_plot.setYRange(-top, top, padding=0.05)
        self.rf_note.setText(rv.note)

    def _draw_ranges(self) -> None:
        gv = view.ranges_view(self.live)
        self.counted_item.setData(*gv.counted)
        self.rayleigh_item.setData(*gv.rayleigh)
        self.dirlik_item.setData(*gv.dirlik)
        self.counted_w.setData(*gv.counted_damage)
        self.rayleigh_w.setData(*gv.rayleigh_damage)
        self.dirlik_w.setData(*gv.dirlik_damage)
        self.ranges_plot.setXRange(0.0, float(gv.dirlik.x[-1]), padding=0)
        self.ranges_note.setText(gv.note)

    def _draw_damage(self) -> None:
        dv = view.damage_view(self.live)
        self.sn_item.setData(*dv.sn)
        self.spectrum_item.setData(*dv.spectrum)
        self.ref_item.setData(*dv.reference)
        self.damage_item.setData(*dv.counted)
        self.dirlik_line.setData(*dv.dirlik)
        self.narrow_line.setData(*dv.narrow)
        xs = [float(np.min(dv.sn.x)), float(np.max(dv.sn.x))]
        if dv.spectrum.x.size:
            xs += [float(dv.spectrum.x[0]), float(dv.spectrum.x[-1])]
        lo, hi = max(min(xs), 0.5), max(xs)
        self.sn_plot.setXRange(math.log10(lo), math.log10(hi), padding=0.02)
        self.damage_plot.setXRange(0.0, float(dv.narrow.x[-1]), padding=0.02)
        top = max(float(dv.narrow.y[-1]), float(np.max(dv.counted.y)) if dv.counted.y.size else 0.0)
        self.damage_plot.setYRange(0.0, top if top > 0 else 1e-6, padding=0.05)
        self.damage_note.setText(dv.note)
