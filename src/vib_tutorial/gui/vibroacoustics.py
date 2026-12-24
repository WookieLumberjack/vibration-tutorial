"""Vibro-acoustics page (#478 Phase 5): a panel in a wall, live, driven by a shaker or by sound from the next room,
its radiation efficiency, transmission loss and loss factors built point by point by dwelling.

The panel (Continuous systems' simply supported plate, 600 × 400 mm, by its modes) is stepped exactly
(`view_models/live_acoustics.LiveAcoustics`); a point lands at each drive frequency once the start-up has died
away. Left: the drive (a shaker or sound, its frequency, the shaker's point, the sound's angle, a stepped sweep),
the panel (thickness, material, loss factor), changed as it runs, then the Things to try (their predictions asked
once the reader has handled it) and the challenge. Center: the panel from the room with the shaker to drag, a
slice out into the room with the sound that landed, the forces on the panel, the run's controls, the measured
velocity settling, and the readout. Right: the Radiation tab (σ against Maidanik's and the infinite plate's, and
the wavenumbers), Transmission (the TL against the mass law, the infinite panel at the angle and field
incidence), SEA (η<sub>rad</sub> against ρcσ/ωm″ and η, the shaker's power in and the sound out against SEA's
band averages) and the Theory.

The run's speed is in drive periods: 1× is two a second, so a point lands in the same time at any frequency.
What the page shows is `view_models/acoustics.py`'s; its trials, problems, tips and notes are
`course/acoustics_trials.py`'s (no Qt). The controls are bound to the state (`AcousticsState`) by
`bindings.Bindings`, so Defaults round-trips.

Working on it: `tests/test_acoustics_page.py` (the page live: a point landing, a sweep, the shaker dragged, the
tabs, Defaults), `test_live_acoustics.py` (the Qt-free run), `test_acoustics_view.py` (the panels, each trial's
note), `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.acoustics_trials import (
    ETA_TIP,
    FORCES_TIP,
    NOTES_HTML,
    OPENING,
    PANEL_TIP,
    POWER_TIP,
    PROBLEMS,
    SIGMA_TIP,
    SLICE_TIP,
    TIPS,
    TL_TIP,
    TRACE_TIP,
    TRIALS,
    WAVES_TIP,
)
from ..course.style import colors
from ..view_models import acoustics as view
from ..view_models.acoustics import MATERIAL_NAMES, SPEEDS, SWEEP, AcousticsState
from ..view_models.free_body import ArrowScale
from ..view_models.live_acoustics import Kind, pace
from ..view_models.recorder import Sweep
from ..view_models.text import number as sig
from . import coalesce, settle_plots
from .acoustics_view import PanelView, SliceView
from .bindings import Bindings
from .challenge import ChallengeBox
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FlowLayout
from .lesson import ActionToggle, Form, TrialBox, combo, mark, marker, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .recompute import Recompute
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "VibroAcousticsPage"]

DASH, DOT = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
KINDS = tuple(Kind)
EDGE = 0.05  # the shaker stays this fraction of a side in from the edges


class VibroAcousticsPage(QtWidgets.QWidget, LivePage):
    """The drive and the panel on the left; the panel, the sound, the forces, the measurement in the center; the
    Radiation, Transmission, SEA and Theory tabs on the right."""

    PLAYED_AFTER = 3.0
    STEP = 0.5  # s of the page's clock: the run samples itself, so a test's step needn't be fine
    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self._handled_at: float | None = None
        self._loading = False
        self._sweeping_now = False  # the sweep, not the reader, is setting the frequency
        self._was_landed = False
        self._page_t = 0.0  # the page's clock (s at 1×): the budget, a test's step and "played" count on it
        self.sweep: Sweep | None = None
        self.bindings = Bindings(AcousticsState, self)
        self.state = OPENING
        self.live = view.live(OPENING)
        self.envelope = view.Envelope()
        self.field: tuple[np.ndarray, float] | None = None  # the last landed point's sound, and its frequency
        self._field_for = 0  # the run the sound being worked out is for
        self.slicer = Recompute(self._on_slice, self, delay_ms=0)
        self.arrows_scale = ArrowScale(room=1.0)

        # --- left: the drive, the panel, the Things to try, the challenge
        drivebox = Form("The drive")
        self.kind = combo([k.value for k in KINDS], TIPS["kind"])
        drivebox.add("Drive:", self.kind, TIPS["kind"])
        self.freq = drivebox.number("Frequency:", 50.0, 8000.0, 500.0, 1, " Hz", TIPS["freq"])
        self.angle = drivebox.number("Sound's angle:", 0.0, 80.0, 0.0, 0, "°", TIPS["angle"])
        self.at_x = drivebox.number("Shaker at x:", EDGE, 1 - EDGE, 0.35, 2, " a", TIPS["at"])
        self.at_y = drivebox.number("Shaker at y:", EDGE, 1 - EDGE, 0.33, 2, " b", TIPS["at"])
        self.sweep_button = ActionToggle("Sweep", "Sweeping: click to stop")
        self.sweep_button.setToolTip(TIPS["sweep"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Take every landed point off the tabs.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        buttons = FlowLayout()
        buttons.add(self.sweep_button, self.clear_button)
        drivebox.row(buttons)

        panelbox = Form("The panel, 600 × 400 mm")
        self.thickness = panelbox.number("Thickness:", 0.5, 20.0, 3.0, 1, " mm", TIPS["thickness"])
        self.material = combo(MATERIAL_NAMES, TIPS["material"])
        panelbox.add("Material:", self.material, TIPS["material"])
        self.loss = panelbox.number("Loss factor η:", 0.001, 0.3, 0.01, 3, "", TIPS["loss"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, started at once. Once you've handled the panel, some ask you to predict "
            "what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (drivebox, panelbox, self.trials, self.challenge):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the panel, the slice, the forces, the run, the measurement, the readout
        self.panel_view = PanelView(PANEL_TIP)
        self.panel_view.setMinimumHeight(170)
        self.panel_view.moved.connect(self._on_shaker_moved)
        self.slice_view = SliceView(SLICE_TIP)
        self.free_body = FreeBodyView(name="The forces on the panel", tip=FORCES_TIP, vertical=True)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.speed.setToolTip("<p>Drive periods a second, over two: 1× is two periods a second.</p>")
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip(
            "<p>Back to rest at t = 0, the panel and the drive as they are; the points kept.</p>"
        )
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Velocity", "m/s", "Time", "s", height=120)  # SI, so its prefix reads right
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        self.amplitude_item = pg.PlotDataItem()
        self.trace_plot.addItem(self.amplitude_item)
        self.settle_line = pg.InfiniteLine(angle=90, movable=False)
        self.trace_plot.addItem(self.settle_line)
        self.marks = ChangeMarks(self.trace_plot)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.panel_view, 3)
        body.addWidget(self.free_body, 2)
        cv.addLayout(body, 3)
        cv.addWidget(self.slice_view, 3)
        cv.addLayout(row)
        cv.addWidget(self.trace_plot, 2)
        cv.addWidget(self.readout)

        # --- right: the Radiation tab
        self.sigma_plot = plot("Radiation efficiency σ", None, "Frequency", "Hz", log_x=True, log_y=True, height=220)
        self.sigma_plot.setToolTip(SIGMA_TIP)
        add_legend(self.sigma_plot.getPlotItem(), offset=(-10, -10))
        self.sigma_now = marker(9, name="landed")
        self.sigma_before = marker(7, name="earlier")
        self.maidanik_item = pg.PlotDataItem(name="Maidanik's band average")
        self.wave_item = pg.PlotDataItem(name="infinite plate")
        for item in (self.maidanik_item, self.wave_item, self.sigma_before, self.sigma_now):
            self.sigma_plot.addItem(item)
        self.fc_line = pg.InfiniteLine(angle=90, movable=False)
        self.sigma_drive = pg.InfiniteLine(angle=90, movable=False)
        for line in (self.fc_line, self.sigma_drive):
            self.sigma_plot.addItem(line)
        self.waves_plot = plot("Wavenumber", "rad/m", "Frequency", "Hz", log_x=True, log_y=True, height=170)
        self.waves_plot.setToolTip(WAVES_TIP)
        add_legend(self.waves_plot.getPlotItem(), offset=(10, 10))
        self.kb_item = pg.PlotDataItem(name="bending, k<sub>b</sub>")
        self.k_item = pg.PlotDataItem(name="sound, k")
        for item in (self.kb_item, self.k_item):
            self.waves_plot.addItem(item)
        self.waves_drive = pg.InfiniteLine(angle=90, movable=False)
        self.waves_plot.addItem(self.waves_drive)
        self.waves_plot.setXLink(self.sigma_plot)
        self.radiation_note = note_label()
        radiation_tab = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(radiation_tab)
        for w in (self.sigma_plot, self.waves_plot, self.radiation_note):
            rv.addWidget(w)

        # --- right: the Transmission tab
        self.tl_plot = plot("Transmission loss", "dB", "Frequency", "Hz", log_x=True, height=300)
        self.tl_plot.setToolTip(TL_TIP)
        add_legend(self.tl_plot.getPlotItem(), offset=(10, 10))
        self.tl_now = marker(9, name="landed, this angle")
        self.tl_before = marker(7, name="earlier")
        self.mass_item = pg.PlotDataItem(name="mass law, straight on")
        self.oblique_item = pg.PlotDataItem(name="infinite panel, this angle")
        self.field_item = pg.PlotDataItem(name="field incidence")
        for item in (self.mass_item, self.oblique_item, self.field_item, self.tl_before, self.tl_now):
            self.tl_plot.addItem(item)
        self.tl_drive = pg.InfiniteLine(angle=90, movable=False)
        self.tl_hit = pg.InfiniteLine(angle=90, movable=False)  # the angle's coincidence, f_c/sin²θ
        for line in (self.tl_drive, self.tl_hit):
            self.tl_plot.addItem(line)
        self.transmission_note = note_label()
        transmission_tab = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(transmission_tab)
        for w in (self.tl_plot, self.transmission_note):
            tv.addWidget(w)

        # --- right: the SEA tab
        self.eta_plot = plot("Loss factor", None, "Frequency", "Hz", log_x=True, log_y=True, height=190)
        self.eta_plot.setToolTip(ETA_TIP)
        add_legend(self.eta_plot.getPlotItem(), offset=(-10, 10))
        self.eta_now = marker(9, name="η<sub>rad</sub> landed")
        self.eta_before = marker(7, name="earlier")
        self.eta_rad_item = pg.PlotDataItem(name="ρcσ/ωm″")
        self.eta_item = pg.PlotDataItem(name="the panel's η")
        for item in (self.eta_item, self.eta_rad_item, self.eta_before, self.eta_now):
            self.eta_plot.addItem(item)
        self.power_plot = plot("Power", "W", "Frequency", "Hz", log_x=True, log_y=True, height=190)
        self.power_plot.setToolTip(POWER_TIP)
        add_legend(self.power_plot.getPlotItem(), offset=(-10, -10))
        self.in_item = marker(9, name="the shaker's, in")
        self.out_item = marker(9, "t", name="sound, out")
        self.p_inf_item = pg.PlotDataItem(name="SEA: in")
        self.w_sea_item = pg.PlotDataItem(name="SEA: out")
        for item in (self.p_inf_item, self.w_sea_item, self.in_item, self.out_item):
            self.power_plot.addItem(item)
        self.power_plot.setXLink(self.eta_plot)
        self.sea_note = note_label()
        sea_tab = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(sea_tab)
        for w in (self.eta_plot, self.power_plot, self.sea_note):
            sv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(radiation_tab), "Radiation")
        self.tabs.addTab(ColumnScroll(transmission_tab), "Transmission")
        self.tabs.addTab(ColumnScroll(sea_tab), "SEA")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._on_tab)

        three_panes(self, left, centre, self.tabs, sizes=(280, 700, 620))

        b = self.bindings
        b.bind("speed", self.speed, choices=SPEEDS)
        b.bind("kind", self.kind, choices=KINDS)
        b.bind("material", self.material, choices=MATERIAL_NAMES)
        for name, widget in (
            ("freq", self.freq),
            ("angle", self.angle),
            ("at_x", self.at_x),
            ("at_y", self.at_y),
            ("sweep", self.sweep_button),
            ("thickness", self.thickness),
            ("loss", self.loss),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Vibro-acoustics", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def _read_state(self) -> AcousticsState:
        return self.bindings.read(self.state)

    def practice_state(self) -> AcousticsState:
        """The page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read_state(), name="", note="", predict=None)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: AcousticsState) -> None:
        """A Thing to try: set up as it says, and running."""
        self._setup(t, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): set up as it says, at rest."""
        self.trials.combo.unpick()
        self._setup(AcousticsState("", "", **setup), start=False)

    def _setup(self, t: AcousticsState, start: bool) -> None:
        """Set up as `t` says: a new run from rest, no points yet, waiting or going (a sweep from its start)."""
        self.sweep = Sweep(SWEEP) if t.sweep else None
        if self.sweep is not None:
            t = replace(t, freq=SWEEP[0])
        self._loading = True
        self.bindings.write(t)
        self._loading = False
        self.state = self._read_state()
        self.live = view.live(self.state)
        self._restarted()
        self._handled_at = None
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _restarted(self) -> None:
        """A run from t = 0: the clock, the trace, the sound and the scales from scratch."""
        self._page_t = 0.0
        self.field = None
        self._field_for += 1
        self._was_landed = False
        self.envelope.clear()
        self.arrows_scale.reset()
        self.slice_view.reset()
        self.panel_view.scale.reset()
        self._enable()

    def _enable(self) -> None:
        shaker = self.state.kind is Kind.SHAKER
        for box in (self.at_x, self.at_y):
            box.setEnabled(shaker)
        self.angle.setEnabled(not shaker)

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self._page_t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        self.state = self._read_state()
        if field in ("speed", "tab"):
            self._draw_tab()
            return
        self._handled()
        if field == "sweep":
            self._on_sweep(self.state.sweep)
            return
        if field == "freq" and self.sweep is not None and not self._sweeping_now:
            self._stop_sweep()  # the reader took the frequency over
        view.configure(self.live, self.state)
        self._was_landed = self.live.landed
        self._enable()
        self.redraw()

    def _on_shaker_moved(self, x: float, y: float) -> None:
        a, b = self.live.plate.a, self.live.plate.b
        set_quietly(self.at_x, min(max(x / a, EDGE), 1 - EDGE))
        set_quietly(self.at_y, min(max(y / b, EDGE), 1 - EDGE))
        self._on_field("at_x")

    def clear_points(self) -> None:
        self.live.recorder.clear()
        self._draw_tab()

    # ------------------------------------------------------------- the sweep
    def _on_sweep(self, on: bool) -> None:
        if not on:
            self.sweep = None
            return
        self.sweep = Sweep(SWEEP)
        self._sweep_to(SWEEP[0])
        if not self.running:
            self._run(True)

    def _sweep_to(self, f: float) -> None:
        self._sweeping_now = True
        self.freq.setValue(round(f, 1))  # through the box: the drive changes as the reader's would
        self._sweeping_now = False

    def _stop_sweep(self) -> None:
        self.sweep = None
        set_quietly(self.sweep_button, False)
        self.state = self._read_state()

    # ------------------------------------------------------------- the run
    def _advance(self, duration: float) -> None:
        self.live.advance(duration * pace(self.live.panel, self.live.drive))
        self._page_t += duration

    def _run_t(self) -> float:
        return self._page_t

    def _measure(self) -> None:
        live = self.live
        self.envelope.sample(live)
        if live.landed and not self._was_landed:
            self._was_landed = True
            self._draw_tab()
            job, run, f = live.slice_job(), self._field_for, live.landed_hz
            self.slicer.request(lambda: (run, f, job()))
            if self.sweep is not None:
                after = self.sweep.landed()  # not `f`: the request above reads it when it runs
                if after is None:
                    self._stop_sweep()
                else:
                    self._sweep_to(after)
        self._was_landed = live.landed

    def _on_slice(self, result: tuple[int, float, np.ndarray]) -> None:
        """The landed point's sound, worked out off the GUI thread: drawn, if it's still this run's."""
        run, f, field = result
        if run == self._field_for:
            self.field = (field, f)
            self.slice_view.show(self._slice())

    def _slice(self) -> view.SliceDrawing:
        return view.slice_drawing(self.live, *(self.field or (None, 0.0)))

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()

    def reset(self) -> None:
        """Back to rest at t = 0, the panel and the drive as they are, waiting; the points kept."""
        self.live.reset()
        self._restarted()
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{sig(self._speed())}×, {sig(self.live.drive.freq_hz)} Hz, tab {self.tabs.currentIndex()}"

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.panel_view.apply_theme()
        self.slice_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.amplitude_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.settle_line.setPen(pg.mkPen(c.faint, width=1.2, style=DASH))
        mark(self.sigma_now, c.mass[0], filled=True)
        mark(self.sigma_before, c.grey)
        self.maidanik_item.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.wave_item.setPen(pg.mkPen(c.mass[2], width=1.5, style=DOT))
        self.fc_line.setPen(pg.mkPen(c.faint, width=1.2))
        self.tl_hit.setPen(pg.mkPen(c.faint, width=1.2))
        for line in (self.sigma_drive, self.waves_drive, self.tl_drive):
            line.setPen(pg.mkPen(c.force, width=1.2, style=DASH))
        self.kb_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.k_item.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        mark(self.tl_now, c.mass[0], filled=True)
        mark(self.tl_before, c.grey)
        self.mass_item.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.oblique_item.setPen(pg.mkPen(c.mass[2], width=1.5))
        self.field_item.setPen(pg.mkPen(c.grey, width=1.5, style=DOT))
        mark(self.eta_now, c.mass[0], filled=True)
        mark(self.eta_before, c.grey)
        self.eta_rad_item.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.eta_item.setPen(pg.mkPen(c.energy["dissipated"], width=1.5))
        mark(self.in_item, c.force, filled=True)
        mark(self.out_item, c.mass[0], filled=True)
        self.p_inf_item.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        self.w_sea_item.setPen(pg.mkPen(c.mass[0], width=1.5, style=DASH))
        self.redraw()

    @coalesce.coalesced(covers=("_draw_tab",))
    def redraw(self) -> None:
        """Everything the page shows, at once (a setup, a change, a theme)."""
        self._draw_moving()
        self._draw_tab()
        settle_plots(self)

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()

    def _draw_moving(self) -> None:
        """The panel, the slice, the forces, the clock, the trace and the readout."""
        live = self.live
        self.panel_view.show(view.panel_drawing(live))
        self.slice_view.show(self._slice())
        self.free_body.show(view.free_body(live, self.arrows_scale, self._page_t))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, self.envelope)
        v = 1e-3 * tv.amplitude.y  # the view's mm/s, plotted in m/s
        self.amplitude_item.setData(tv.amplitude.x, v)
        self.trace_plot.setXRange(*tv.span, padding=0)
        top = float(v.max()) if v.size else 0.0
        self.trace_plot.setYRange(0.0, top * 1.1 if top > 0 else 1e-3, padding=0)
        self.settle_line.setVisible(tv.settled_at is not None)
        if tv.settled_at is not None:
            self.settle_line.setValue(tv.settled_at)
        self.marks.draw(list(live.edits), tv.span[0])
        self.readout.setText(view.readout(live))

    def _on_tab(self, _index: int) -> None:
        self._draw_tab()

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == view.TAB_RADIATION:
            self._draw_radiation()
        elif i == view.TAB_TRANSMISSION:
            self._draw_transmission()
        elif i == view.TAB_SEA:
            self._draw_sea()

    def _draw_radiation(self) -> None:
        rv = view.radiation_view(self.live)
        self.sigma_now.setData(*rv.current)
        self.sigma_before.setData(*rv.earlier)
        self.maidanik_item.setData(*rv.maidanik)
        self.wave_item.setData(*rv.infinite)
        self.fc_line.setValue(math.log10(rv.fc))
        self.sigma_drive.setValue(math.log10(rv.drive))
        self.kb_item.setData(*rv.k_bending)
        self.k_item.setData(*rv.k_sound)
        self.waves_drive.setValue(math.log10(rv.drive))
        self.sigma_plot.setXRange(math.log10(view.F_LOW), math.log10(view.F_TOP), padding=0)
        self.sigma_plot.setYRange(-4.0, 1.0, padding=0)
        self.radiation_note.setText(rv.note)

    def _draw_transmission(self) -> None:
        tv = view.transmission_view(self.live)
        self.tl_now.setData(*tv.current)
        self.tl_before.setData(*tv.earlier)
        self.mass_item.setData(*tv.mass_law)
        self.oblique_item.setData(*tv.infinite)
        self.field_item.setData(*tv.field)
        self.tl_drive.setValue(math.log10(tv.drive))
        self.tl_hit.setVisible(tv.coincidence is not None)
        if tv.coincidence is not None:
            self.tl_hit.setValue(math.log10(tv.coincidence))
        self.tl_plot.setXRange(math.log10(view.F_LOW), math.log10(view.F_TOP), padding=0)
        self.tl_plot.setYRange(0.0, 80.0, padding=0)
        self.transmission_note.setText(tv.note)

    def _draw_sea(self) -> None:
        sv = view.sea_view(self.live)
        self.eta_now.setData(*sv.eta_current)
        self.eta_before.setData(*sv.eta_earlier)
        self.eta_rad_item.setData(*sv.eta_rad)
        self.eta_item.setData([view.F_LOW, view.F_TOP], [sv.eta, sv.eta])
        self.in_item.setData(*sv.power_in)
        self.out_item.setData(*sv.radiated)
        self.p_inf_item.setData([view.F_LOW, view.F_TOP], [sv.p_infinite, sv.p_infinite])
        self.w_sea_item.setData(*sv.radiated_sea)
        self.eta_plot.setXRange(math.log10(view.F_LOW), math.log10(view.F_TOP), padding=0)
        self.sea_note.setText(sv.note)
