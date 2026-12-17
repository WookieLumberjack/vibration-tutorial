"""Duffing & Mathieu page (#478): a mass on a spring that stiffens or softens as it stretches, free, driven or with
its spring pumped, running live and changed as it runs.

The oscillator is stepped as it runs (`view_models/live_duffing.LiveDuffing`), not worked out in advance. Left: the
oscillator (m, k, k₃, c), what acts on it (free, a force F or a pump μ, at f, and a sweep), then the Things to try
(setups to go back to; their predictions are asked once the reader has handled the oscillator). Center: the mass on
its spring (`live_body.LiveMassView`: pluck it, or drag its grips to change m, k and c as it runs, the momentum kept)
with the forces on it beside it (the spring's kx and k₃x³ apart, the pump's, the damper's, the drive's), the run's
controls, its displacement against time, which keeps what came before a change with the change marked, and the
readout. Right: the Response the reader builds (a point lands each time a held swing settles, a sweep's drive cycles
by leg, a pluck's swings on the backbone; harmonic balance's curves on request), the Phase plane with the Poincaré
section and the harmonics, the Ince–Strutt chart (a point for each pump setting tried from rest; Floquet's chart on
request; click it to pump there), and the Theory.

What the page shows is `view_models/duffing.py`'s; its trials, problems, tips and notes are `duffing_trials.py`'s (no
Qt). The controls are bound to the state (`DuffingTrial`) by `bindings.Bindings`, so Defaults round-trips by
construction.

Working on it: `tests/test_duffing_page.py` (the page live: a dwell landing both branches, a sweep, a pluck on the
backbone, a pump's point, grips, predictions after play), `test_live_duffing.py` and `test_duffing_view.py` (the
Qt-free parts), `test_readiness.py`.
"""

from __future__ import annotations

import functools

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.duffing import Sweep
from ..core.stepping import Budget
from ..course.duffing_trials import NOTES_HTML, PROBLEMS, TIPS, TRIALS
from ..course.style import colors
from ..view_models import duffing as view
from ..view_models import live_duffing as ld
from ..view_models.duffing import (
    CHART_DEPTHS,
    CHART_RATIOS,
    GROWTH_TOP,
    LEGEND,
    MODE_NAMES,
    MODES,
    SWEEP_NAMES,
    SWEEPS,
    TAB_CHART,
    TAB_PHASE,
    DuffingTrial,
)
from ..view_models.free_body import ArrowScale
from ..view_models.live_duffing import COL, FREE, PUMP, Dwell, Landed, LiveDuffing, PumpPoint
from ..view_models.text import fmt
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FlowLayout
from .lesson import Dot, Form, LiveLabel, TrialBox, combo, note_label, plot, set_quietly, theory, three_panes
from .live_body import MAX_DRAG, LiveMassView
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate
from .recompute import Recompute
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "DuffingPage"]

STRIP_SECONDS = 20.0  # the displacement plot's window
PEAK_SECONDS = 4.0  # the drawing's magnification follows the swing this recent
MEASURE_EVERY = 0.2  # s of run between looks for a landed point
SPEEDS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
PLUCK_REACH = 0.12  # m: a pluck's full pull, from rest (past a softening spring's hilltop)
STRIP_TIP = (
    "<p>The mass's displacement, the last 20 s. A dashed line marks a change: the motion carries on through it. "
    "Paused, drag the line at the end back to see the mass then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the mass now: the spring's linear kx and its cubic k₃x³ apart (the cubic is what makes it "
    "nonlinear), the pump's μk cos φ x when the spring is pumped, the damper's cẋ, the drive's force, your hand's "
    "while you hold it, and (dashed) their sum, mẍ.</p>"
)
RESPONSE_TIP = (
    "<p>The amplitude against the frequency, built by hand. Hold a frequency until the swing settles and its point "
    "lands (filled; hollow, from before a change of the spring); a sweep's drive cycles land small dots, by "
    "direction, so its jumps show; a pluck's swings land theirs as it dies away, on the backbone. Pumped, the "
    "amplitude is the half harmonic's, ½X.</p><p><i>Show the theory</i> draws harmonic balance's curves: stable "
    "(solid), unstable (dashed: the middle branch), the backbone (dotted), the spring without its cubic (gray), and "
    "the jumps from the folds (thin).</p>"
)
PHASE_TIP = (
    "<p>The phase plane: the velocity against the displacement since the last change, the last few cycles. The dots "
    "are the Poincaré section, the state once a drive cycle: one dot for a steady swing at the drive's frequency, "
    "two for a swing at half of it, a cloud that never settles for chaos. Under it, the steady swing's harmonics: "
    "a cubic spring's response has 3X in it.</p>"
)
CHART_TIP = (
    "<p>The Ince–Strutt chart: the pump's frequency over the natural frequency against its depth μ. Each pump "
    "setting started from rest lands a point once it's known: filled where rest grew, hollow where it stayed. The "
    "ring is the pump now; click the chart to pump there, from rest.</p><p><i>Show the theory</i> draws Floquet's "
    "chart behind them, at this damping: how fast the linear spring's swing grows (colored) inside the tongues, "
    "which reach down toward Ω = 2ω<sub>n</sub>/n, and harmonic balance's first tongue (dashed).</p>"
)


class DuffingBody(LiveMassView):
    """The Single oscillator's live mass, its spring labeled with k₃ too, and a pluck that reaches past a softening
    spring's hilltop."""

    def show_cubic(self, stiffness: float, cubic: float) -> None:
        self.k_label.setText(f"k = {fmt(stiffness, 'N/m', largest='M', smallest='m')}\nk₃ = {sig(cubic)} N/m³")

    def start_pluck(self, x: float) -> None:
        self.gain = min(self.gain, MAX_DRAG / PLUCK_REACH, 0.7 * MAX_DRAG / max(abs(x), 1e-9))


class DuffingPage(QtWidgets.QWidget, LivePage):
    """The oscillator's controls on the left, the live mass and its plots in the center, the tabs on the right."""

    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = LiveDuffing()
        self.dwell = Dwell()
        self.pumped: list[PumpPoint] = []
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._measured_at = -1.0
        self._budget = Budget()
        self._landed: Landed | None = None  # the last point landed
        self._pumped_from: float | None = None  # the change the last pump point was measured from
        self._swept_from = 0.0  # the last sweep's start: its drive cycles are drawn
        self._legend: tuple[str, ...] = ()
        self._chart_zeta: float | None = None  # the damping ratio the chart shows (or is being worked out for)
        self.bindings = Bindings(DuffingTrial, self)

        # --- left: the oscillator, what acts on it, then the Things to try
        box = Form("Oscillator")
        self.mass = box.number("Mass m:", 0.05, 50.0, 1.0, 3, " kg", TIPS["mass"])
        self.stiffness = box.number("Stiffness k:", 0.0, 1e4, 400.0, 1, " N/m", TIPS["stiffness"])
        self.cubic = box.number("Cubic k₃:", -1e6, 1e6, 1e5, 1, " N/m³", TIPS["cubic"])
        self.damping = box.number("Damping c:", 0.0, 100.0, 1.0, 3, " N·s/m", TIPS["damping"])
        self.info = note_label()
        box.row(self.info)

        acts = Form("What acts on it")
        self.mode = combo(MODE_NAMES, TIPS["mode"])
        acts.add("Mode:", self.mode, TIPS["mode"])
        self.force = acts.number("Force F:", 0.0, 1e4, 2.0, 3, " N", TIPS["force"])
        self.pump = acts.number("Pump μ:", 0.0, 1.0, 0.3, 3, "", TIPS["pump"])
        self.freq = acts.number("Frequency f:", 0.01, 100.0, 3.0, 3, " Hz", TIPS["freq"])
        self.sweep = combo(SWEEP_NAMES, TIPS["sweep"])
        acts.add("Sweep:", self.sweep, TIPS["sweep"])
        self.acts_box = acts

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the "
            "oscillator, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(box)
        lv.addWidget(acts)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the mass and its forces, the run, the displacement, the readout
        self.body = DuffingBody()
        self.body.setMinimumHeight(200)
        self.body.grabbed.connect(self._on_grabbed)
        self.body.pulled.connect(self._on_pulled)
        self.body.let_go.connect(self._on_let_go)
        self.body.grip_taken.connect(self._on_grip_taken)
        self.body.grip_moved.connect(self._on_grip_moved)
        self.forces = FreeBodyView(tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0; the landed points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Displacement x", "m", "Time", "s", height=150)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        self.x_item = pg.PlotDataItem()
        self.strip.addItem(self.x_item)
        decimate(self.strip)
        self.marks = ChangeMarks(self.strip)
        self.scrub = Scrub(self.strip)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.body, 3)
        top.addWidget(self.forces, 2)
        cv.addLayout(top, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Response, Phase plane, Ince–Strutt, Theory
        response = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(response)
        self.theory = QtWidgets.QCheckBox("Show the theory")
        self.theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Forget the landed points, the sweep's dots and the chart's points.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        buttons = FlowLayout()
        buttons.add(self.theory, self.clear_button)
        rv.addLayout(buttons)
        self.response = plot("Amplitude", "m", "Frequency", "Hz", height=220)
        self.response.setToolTip(RESPONSE_TIP)
        self.response.setMouseEnabled(x=False, y=False)
        self.response.enableAutoRange(x=False, y=False)
        self.legend = add_legend(self.response.getPlotItem(), offset=(-10, 10))
        self.linear_item = pg.PlotDataItem()
        self.backbone_item = pg.PlotDataItem()
        self.unstable_item = pg.PlotDataItem(connect="finite")
        self.stable_item = pg.PlotDataItem(connect="finite")
        self.jump_item = pg.PlotDataItem(connect="pairs")
        self.up_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.down_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.bone_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=5)
        self.earlier_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=7)
        self.points_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.items = {
            "linear": self.linear_item,
            "backbone": self.backbone_item,
            "unstable": self.unstable_item,
            "stable": self.stable_item,
            "up": self.up_item,
            "down": self.down_item,
            "bone": self.bone_item,
            "earlier": self.earlier_item,
            "points": self.points_item,
        }
        for item in (*self.items.values(), self.jump_item):
            self.response.addItem(item)
        self.response_now = Dot(10)
        self.response.addItem(self.response_now, ignoreBounds=True)
        self.response_note = note_label()
        rv.addWidget(self.response, 1)
        rv.addWidget(self.response_note)

        phase = QtWidgets.QWidget()
        hv = QtWidgets.QVBoxLayout(phase)
        self.phase_plot = plot("Velocity", "m/s", "Displacement", "m", height=200)
        self.phase_plot.setToolTip(PHASE_TIP)
        self.phase_plot.setMouseEnabled(x=False, y=False)
        self.path_item = pg.PlotDataItem()
        self.section_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.phase_plot.addItem(self.path_item)
        self.phase_plot.addItem(self.section_item)
        self.phase_now = Dot(10)
        self.phase_plot.addItem(self.phase_now, ignoreBounds=True)
        self.phase_note = note_label()
        hv.addWidget(self.phase_plot, 1)
        hv.addWidget(self.phase_note)

        chart = QtWidgets.QWidget()
        chv = QtWidgets.QVBoxLayout(chart)
        self.chart = plot("Pump depth μ", None, "Pump frequency / natural frequency", None, height=200)
        self.chart.setToolTip(CHART_TIP)
        self.chart.setMouseEnabled(x=False, y=False)
        self.chart_image = pg.ImageItem()
        self.chart_zero = pg.IsocurveItem(level=0.0)
        self.chart_zero.setParentItem(self.chart_image)
        self.chart_hb = pg.PlotDataItem(connect="finite")
        self.grew_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.stayed_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.chart_now = pg.PlotDataItem(pen=None, symbol="o", symbolSize=14)
        for item in (self.chart_image, self.chart_hb, self.grew_item, self.stayed_item, self.chart_now):
            self.chart.addItem(item)
        self.chart.setXRange(CHART_RATIOS[0], CHART_RATIOS[-1], padding=0)
        self.chart.setYRange(CHART_DEPTHS[0], CHART_DEPTHS[-1], padding=0)
        self.chart.scene().sigMouseClicked.connect(self._on_chart_click)
        self.chart_note = note_label()
        chv.addWidget(self.chart, 1)
        chv.addWidget(self.chart_note)
        self.chart_worker = Recompute(self._on_chart, self)  # Floquet's chart, ~0.1 s, off the GUI thread

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(response, "Response")
        self.tabs.addTab(phase, "Phase plane")
        self.tabs.addTab(chart, "Ince–Strutt")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        self.bindings.bind("mode", self.mode, choices=MODES)
        self.bindings.bind("sweep", self.sweep, choices=SWEEPS)
        for field, widget in (
            ("mass", self.mass),
            ("stiffness", self.stiffness),
            ("cubic", self.cubic),
            ("damping", self.damping),
            ("force", self.force),
            ("pump", self.pump),
            ("freq_hz", self.freq),
            ("theory", self.theory),
            ("tab", self.tabs),
        ):
            self.bindings.bind(field, widget)
        self.bindings.write(DuffingTrial("", ""))
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Duffing & Mathieu", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._push_params()
        self._push_excitation()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> DuffingTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(DuffingTrial("", ""))

    def frame_context(self) -> str:
        """For the frame log (frame_stats): what acts on it, and whether it's sweeping."""
        return f"{self.live.excitation.mode}{', sweeping' if self.live.sweeping else ''}"

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(DuffingTrial("", "", **setup))

    def apply_trial(self, t: DuffingTrial) -> None:
        """A setup: the oscillator as it says, the run from rest, then started its way (a hand on the upper branch, a
        pluck, a sweep, or the drive or pump from rest)."""
        self.bindings.write(t)
        self.dwell.clear()
        self.pumped.clear()
        self._push_params()
        self._push_excitation()
        self.reset()
        self._handled_at = None
        self.trials.show_note(t.note)
        if t.upper:
            a, stable = view.steady_states(t, t.freq_hz)
            self.live.start_on(float(a[stable].max()))
        elif t.pluck_mm:
            x = 1e-3 * t.pluck_mm
            self.body.start_pluck(x)
            self.live.hold(x)
            self.live.let_go()
        if t.sweep is not Sweep.HOLD:
            self._start_sweep(t.sweep)
        if t.upper or t.pluck_mm or t.mode != FREE:
            self._run(True)
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in ("mass", "stiffness", "cubic", "damping"):
            self._handled()
            self._push_params()
        elif field in ("mode", "force", "pump", "freq_hz"):
            self._handled()
            self._push_excitation()
        elif field == "sweep":
            self._handled()
            self._start_sweep()
        elif field == "theory":
            self._draw_response()
            self._draw_chart()
        elif field == "tab":
            self._draw_tab()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _push_params(self) -> None:
        """The live oscillator to the boxes: a live change (the motion kept)."""
        state = self.practice_state()
        self.live.set_params(state.params())
        self.body.set_values(state.mass, state.stiffness, state.damping)
        self.body.show_cubic(state.stiffness, state.cubic)
        self.info.setText(view.info(state))
        self._draw_response()
        self._draw_chart()
        if not self.running:
            self._draw_live()  # running, the next frame draws it

    def _push_excitation(self) -> None:
        """What acts on it to the boxes: F only when driven, μ only when pumped, no sweep when free."""
        state = self.practice_state()
        for widget, shown in ((self.force, state.mode == ld.DRIVE), (self.pump, state.mode == PUMP)):
            widget.setVisible(shown)
            self.acts_box.label(widget).setVisible(shown)
        self.sweep.setEnabled(state.mode != FREE)
        self.live.set_excitation(state.excitation())
        if not self.live.sweeping and self.sweep.currentIndex() != 0:
            set_quietly(self.sweep, 0)  # the reader took the frequency over
        self.info.setText(view.info(state))
        self._draw_response()
        self._draw_chart()
        if not self.running:
            self._draw_live()

    def _start_sweep(self, sweep: Sweep | None = None) -> None:
        """Sweep as the box says (or `sweep`, a trial's), across the plot's frequencies."""
        state = self.practice_state()
        sweep = state.sweep if sweep is None else sweep
        if state.mode == FREE:
            set_quietly(self.sweep, 0)
            return
        set_quietly(self.sweep, SWEEPS.index(sweep))
        lo, hi = view.span(state)
        self.live.sweep(sweep, lo, hi, view.SWEEP_TIME)
        self._swept_from = self.live.t
        self._follow_sweep()
        if sweep is not Sweep.HOLD and not self.running:
            self._run(True)

    def _follow_sweep(self) -> None:
        """The frequency box at the sweep's frequency, and the sweep's box back to Hold once it's over."""
        set_quietly(self.freq, round(self.live.freq_hz, 3))
        if not self.live.sweeping and self.sweep.currentIndex() != 0:
            set_quietly(self.sweep, 0)

    def _box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {"mass": self.mass, "stiffness": self.stiffness, "damping": self.damping}[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._box(name).value()

    def _on_grip_moved(self, name: str, distance: float) -> None:
        set_quietly(self._box(name), view.GRIPS[name].dragged(self._grip_start, distance))
        self._handled()
        self._push_params()

    def _on_grabbed(self) -> None:
        self.scrub.hide()
        self._handled()
        self.body.start_pluck(self.live.x)
        self.live.hold(self.live.x)

    def _on_pulled(self, x: float) -> None:
        self.live.hold(x)
        self._draw_body()

    def _on_let_go(self) -> None:
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

    def _on_chart_click(self, event) -> None:
        """Pump where the chart was clicked, from rest."""
        vb = self.chart.getPlotItem().getViewBox()
        pos = vb.mapSceneToView(event.scenePos())
        r, mu = pos.x(), pos.y()
        p = self.live.params
        if p.stiffness <= 0 or not (CHART_RATIOS[0] <= r <= CHART_RATIOS[-1] and 0 <= mu <= CHART_DEPTHS[-1]):
            return
        set_quietly(self.mode, MODES.index(PUMP))
        set_quietly(self.pump, round(mu, 3))
        set_quietly(self.freq, round(r * p.natural_hz, 3))
        self._handled()
        self.live.hold(0.0)
        self._push_excitation()
        self.live.let_go()
        if not self.running:
            self._run(True)

    # ------------------------------------------------------------- the run
    def _held(self) -> bool:
        """Held by the hand, or run away: the clock has stopped, so a test's step stops there."""
        return self.live.held is not None or self.live.escaped

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def reset(self) -> None:
        """Back to rest at t = 0, waiting for Start; the landed points kept."""
        self.live.reset()
        self.arrows.reset()
        self._measured_at = -1.0
        self._swept_from = 0.0
        self._pumped_from = None
        self._landed = None
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._follow_sweep()
        self._draw_response()
        self._draw_live()

    def _measure(self) -> None:
        """Every MEASURE_EVERY s of run: land a settled swing's point, and a pump's from rest."""
        live = self.live
        if live.held is not None or live.t - self._measured_at < MEASURE_EVERY:
            return
        self._measured_at = live.t
        if live.sweeping or self.sweep.currentIndex() != 0:
            self._follow_sweep()
        point = ld.steady(live)
        if point is not None and point != self._landed:
            self._landed = self.dwell.land(point)
        q = ld.pump_point(live)
        if q is not None and self._pumped_from != live.changed_at:
            self._pumped_from = live.changed_at
            self.pumped.append(q)
            self._draw_chart()
        self._draw_response()

    def clear_points(self) -> None:
        self.dwell.clear()
        self.pumped.clear()
        self.live.cycles.clear()
        self._landed = None
        self._draw_response()
        self._draw_chart()

    # ------------------------------------------------------------- the response, built by hand
    def _key(self) -> tuple:
        return ld._key(self.live)

    @coalesce.coalesced
    def _draw_response(self, *_: object) -> None:
        live, state = self.live, self.practice_state()
        key = self._key()
        cycles = [c for c in live.cycles if c.t > self._swept_from]
        v = view.response_view(
            state, self.dwell.current(key), self.dwell.earlier(key), cycles, ld.backbone(live), live.freq_hz
        )
        for name in ("points", "earlier", "up", "down", "bone"):
            self.items[name].setData(*getattr(v, name))
        th = v.theory
        for name, curve in (
            ("stable", th.stable if th else None),
            ("unstable", th.unstable if th else None),
            ("backbone", th.backbone if th else None),
            ("linear", th.linear if th else None),
        ):
            item = self.items[name]
            item.setVisible(curve is not None)
            if curve is not None:
                item.setData(*curve)
        self.jump_item.setVisible(th is not None)
        if th is not None:
            self.jump_item.setData(*th.jumps)
        self.response_now.setData(*v.now)
        self.response.setXRange(*v.x_span, padding=0)
        self.response.setYRange(*v.y_span, padding=0)
        self.response.setLabel("left", v.y_label, units="m")
        if v.legend != self._legend:
            self._legend = v.legend
            self.legend.clear()
            for name in v.legend:
                self.legend.addItem(self.items[name], LEGEND[name])
        self.response_note.setText(v.note)

    # ------------------------------------------------------------- the Ince–Strutt chart
    @coalesce.coalesced
    def _draw_chart(self, *_: object) -> None:
        state, live = self.practice_state(), self.live
        v = view.chart_view(state, self.pumped, live.freq_hz)
        self.grew_item.setData(*v.grew)
        self.stayed_item.setData(*v.stayed)
        self.chart_now.setData(*v.now)
        self.chart_note.setText(v.note)
        shown = state.theory and state.stiffness > 0
        for item in (self.chart_image, self.chart_hb):
            item.setVisible(shown)
        self._work_out_chart()

    def _work_out_chart(self, now: bool = False) -> None:
        """Floquet's chart at the damping now, if it shows (~0.1 s): on the worker after a change, the chart keeping
        the last meanwhile; `now` when its tab is picked."""
        state = self.practice_state()
        if not (state.theory and state.stiffness > 0 and self.tabs.currentIndex() == TAB_CHART):
            return
        zeta = state.oscillator().zeta
        if zeta != self._chart_zeta:
            self._chart_zeta = zeta
            job = functools.partial(view.chart, zeta)
            if now:
                self.chart_worker.now(job)
            else:
                self.chart_worker.request(job)

    def _on_chart(self, c: view.Chart) -> None:
        if c.zeta != self._chart_zeta:
            return  # for a damping since changed: its own is coming
        self.chart_image.setImage(c.growth, levels=(-0.05, GROWTH_TOP), autoLevels=False)
        self.chart_image.setRect(QtCore.QRectF(*c.rect))
        self.chart_zero.setData(c.growth)
        self.chart_hb.setData(*c.tongue)

    # ------------------------------------------------------------- scrubbing
    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        ts = r.t[: r.size]
        x, v = (float(np.interp(t, ts, r.y[: r.size, COL[c]])) for c in ("x", "v"))
        recent = r.y[: r.size, COL["x"]][(ts >= t - PEAK_SECONDS) & (ts <= t)]
        self.body.fit(max(float(np.abs(recent).max()) if recent.size else 0.0, abs(x)), at_once=True)
        self.body.show(x)
        self.phase_now.setPos(x, v)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.body.apply_theme()
        self.forces.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        self.x_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.stable_item.setPen(pg.mkPen(c.strong, width=1.5))
        self.unstable_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.backbone_item.setPen(pg.mkPen(c.grey, width=1.5, style=QtCore.Qt.PenStyle.DotLine))
        self.linear_item.setPen(pg.mkPen(c.faint, width=1))
        self.jump_item.setPen(pg.mkPen(c.strong, width=1))
        for item, color in ((self.up_item, c.mass[0]), (self.down_item, c.mass[1]), (self.bone_item, c.mass[2])):
            item.setSymbolPen(None)
            item.setSymbolBrush(pg.mkBrush(color))
        self.points_item.setSymbolPen(pg.mkPen(c.background, width=1))
        self.points_item.setSymbolBrush(pg.mkBrush(c.force))
        self.earlier_item.setSymbolPen(pg.mkPen(c.grey, width=1))
        self.earlier_item.setSymbolBrush(None)
        self.path_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.section_item.setSymbolPen(None)
        self.section_item.setSymbolBrush(pg.mkBrush(c.force))
        for dot in (self.response_now, self.phase_now):
            dot.setPen(pg.mkPen(c.background, width=1.5))
            dot.setBrush(pg.mkBrush(c.mass[0]))
        self.chart_image.setLookupTable(self._chart_lut())
        self.chart_zero.setPen(pg.mkPen(c.force, width=1.5))
        self.chart_hb.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.grew_item.setSymbolPen(pg.mkPen(c.background, width=1))
        self.grew_item.setSymbolBrush(pg.mkBrush(c.strong))
        self.stayed_item.setSymbolPen(pg.mkPen(c.strong, width=1.5))
        self.stayed_item.setSymbolBrush(None)
        self.chart_now.setSymbolPen(pg.mkPen(c.strong, width=2))
        self.chart_now.setSymbolBrush(None)
        self._draw_response()
        self._draw_chart()
        self._draw_tab()

    def _chart_lut(self) -> np.ndarray:
        """Blank where the swing dies away, shading up to the force's color as it grows faster."""
        back = np.array(pg.mkColor(colors.background).getRgb()[:3], dtype=float)
        hot = np.array(pg.mkColor(colors.force).getRgb()[:3], dtype=float)
        n = 256
        zero = round(n * 0.05 / (GROWTH_TOP + 0.05))  # the levels run from -0.05 to GROWTH_TOP
        w = np.clip((np.arange(n) - zero) / (n - 1 - zero), 0.0, 1.0)[:, None]
        w = np.where(w > 0, 0.25 + 0.75 * w, 0.0)  # a step at zero, so the faintest growth shows
        return (back * (1 - w) + hot * w).astype(np.ubyte)

    @coalesce.coalesced(covers=("_draw_live",))
    def _draw_tab(self, *_: object) -> None:
        if self.tabs.currentIndex() == TAB_CHART:
            self._draw_chart()
            self._work_out_chart(now=True)
        self._draw_live()

    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the mass and its forces, the displacement, the readout, and the phase plane when it shows."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        end = live.t
        self.x_item.setData(t, y[:, COL["x"]])
        self.strip.setXRange(max(0.0, end - STRIP_SECONDS), max(end, STRIP_SECONDS), padding=0)
        self.marks.draw(live.edits, end - STRIP_SECONDS)
        recent = y[t >= end - PEAK_SECONDS, COL["x"]] if t.size else np.empty(0)
        peak = float(np.abs(recent).max()) if recent.size else 0.0
        if live.held is not None:
            peak = max(peak, abs(live.held))
        self.body.fit(peak)
        self._draw_body()
        self.clock.setText(f"t = {sig(end, 4)} s")
        self.readout.setText(
            view.readout(
                self.practice_state(),
                end,
                live.freq_hz,
                live.sweeping,
                [c for c in live.cycles if c.t > self._swept_from],
                self._landed if self._landed is not None and self._landed.key == self._key() else None,
                live.escaped,
                live.held is not None,
            )
        )
        if self.tabs.currentIndex() == TAB_PHASE:
            self._draw_phase()

    def _draw_body(self) -> None:
        live = self.live
        self.body.show(None if live.escaped else live.x)
        self.forces.show(ld.free_body(live, self.arrows))
        self.phase_now.setPos(live.x, live.v)

    def _draw_phase(self) -> None:
        live = self.live
        fn = view.natural_hz(live.params)
        f = live.freq_hz if live.excitation.mode != FREE else fn
        t, y = live.record.window(view.PHASE_CYCLES / max(f, 1e-3))
        keep = t > live.changed_at
        v = view.phase_view(
            y[keep, COL["x"]], y[keep, COL["v"]], view.section(live.cycles, live.changed_at), ld.harmonics(live)
        )
        self.path_item.setData(*v.path)
        self.section_item.setData(*v.section)
        self.phase_note.setText(v.note)

    def _drawn_after_step(self) -> None:
        self._draw_response()
        if self.tabs.currentIndex() == TAB_CHART:
            self._draw_chart()
