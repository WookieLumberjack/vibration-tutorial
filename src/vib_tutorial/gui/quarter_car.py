"""Quarter-car page (#478 Phase 5): a car driven over a rough road, live, and the conflict between comfort, grip
and travel.

The car drives over a road laid as it goes, to an ISO 8608 class, stepped exactly (`view_models/live_car.LiveCar`):
the quarter car (a body on the suspension over a wheel on its tire) or, switched as it drives, half a car (the
body bouncing and pitching over two wheels, the rear on the front's road a moment later). Left: the road (its
class, the speed, a bump), the car (its body, wheel, spring, damper and tire, and Half car), then the Things to try
(their predictions asked once the reader has handled it) and the challenge. Center: the car drawn driving, with
grips on the body, the wheel, the spring and the damper, and the body's free body beside it; the run's controls;
the trace of the road, the wheel and the body; the readout of what's been counted since the last change. Right:
the PSDs tab (an output's PSD built by driving, the exact one on request), the Trade-off (comfort against grip
over dampers, worked out, with the drive's point), the Half car (the wheelbase's filter, the body's modes) and the
Theory.

What the page shows is `view_models/quarter_car.py`'s; its trials, problems, tips and notes are
`course/quarter_car_trials.py`'s (no Qt). The controls are bound to the state (`CarState`) by `bindings.Bindings`,
so Defaults round-trips.

Working on it: `tests/test_quarter_car_page.py` (the page live: a trial, the grips, the switch, a bump, Defaults),
`test_live_car.py` (the Qt-free run), `test_quarter_car_view.py` (the panels, each trial's note against the run),
`test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.quarter_car import CLASS_NAMES
from ..course.quarter_car_trials import (
    CAR_TIP,
    FORCES_TIP,
    HALF_TIP,
    NOTES_HTML,
    OPENING,
    PROBLEMS,
    PSD_TIP,
    TIPS,
    TRACE_TIP,
    TRADE_TIP,
    TRIALS,
)
from ..course.style import colors
from ..view_models import quarter_car as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_car import CHANNELS
from ..view_models.quarter_car import SPEEDS, SWING, CarState
from ..view_models.text import number as sig
from . import coalesce, settle_plots
from .bindings import Bindings
from .car_view import CarView
from .challenge import ChallengeBox
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll
from .lesson import Form, TrialBox, combo, mark, marker, note_label, plot, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "QuarterCarPage"]

DOT = QtCore.Qt.PenStyle.DotLine
# what each grip sets: e times every `per` display units dragged, within its box's range
GRIPS = {
    "sprung": Grip("sprung", 50.0, 2000.0, per=0.5),
    "unsprung": Grip("unsprung", 10.0, 200.0, per=0.5),
    "spring": Grip("spring", 2.0, 200.0, per=0.4),
    "damper": Grip("damper", 50.0, 20000.0, per=0.4),
}


class QuarterCarPage(QtWidgets.QWidget, LivePage):
    """The road and the car on the left; the car driving, its body's free body, the trace and the readout in the
    center; the PSDs, Trade-off, Half car and Theory tabs on the right."""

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
        self._drawn: tuple | None = None
        self.bindings = Bindings(CarState, self)
        self.state = OPENING
        self.live = view.live(OPENING)
        self.gain_scale = ArrowScale(room=SWING / 0.8)
        self.arrows_scale = ArrowScale(room=1.0)

        # --- left: the road, the car, the Things to try, the challenge
        roadbox = Form("The road")
        self.grade = combo(tuple(f"Class {g}" for g in CLASS_NAMES), TIPS["grade"])
        roadbox.add("Class:", self.grade)
        self.kmh = roadbox.number("Speed:", 5.0, 200.0, 72.0, 0, " km/h", TIPS["kmh"])
        self.bump_button = QtWidgets.QPushButton("Lay a bump")
        self.bump_button.setToolTip(TIPS["bump"])
        self.bump_button.clicked.connect(self._on_bump)
        roadbox.row(self.bump_button)

        carbox = Form("The car")
        self.sprung = carbox.number("Body:", 50.0, 2000.0, 300.0, 0, " kg", TIPS["sprung"])
        self.unsprung = carbox.number("Wheel:", 10.0, 200.0, 40.0, 0, " kg", TIPS["unsprung"])
        self.spring = carbox.number("Spring:", 2.0, 200.0, 20.0, 1, " kN/m", TIPS["spring"])
        self.damper = carbox.number("Damper:", 0.0, 20000.0, 1500.0, 0, " N·s/m", TIPS["damper"])
        self.tyre = carbox.number("Tire:", 50.0, 1000.0, 200.0, 0, " kN/m", TIPS["tyre"])
        self.half = QtWidgets.QCheckBox("Half car")
        self.half.setToolTip(TIPS["half"])
        carbox.row(self.half)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Drives to come back to, started at once. Once you've handled the car, some ask you to predict what "
            "you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (roadbox, carbox, self.trials, self.challenge):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the car and its body's free body, the run, the trace, the readout
        self.car_view = CarView()
        self.car_view.setToolTip(CAR_TIP)
        self.car_view.setMinimumHeight(230)
        self.car_view.grip_taken.connect(self._on_grip_taken)
        self.car_view.grip_moved.connect(self._on_grip_moved)
        self.car_view.grip_released.connect(self._on_grip_released)
        self.free_body = FreeBodyView(name="The forces on the body", tip=FORCES_TIP, vertical=True)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to the start of the same road, at rest, the car as it is.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Height", "mm", "Time", "s", height=150)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        add_legend(self.trace_plot.getPlotItem(), offset=(10, 10))
        self.road_trace = pg.PlotDataItem(name="road")
        self.wheel_trace = pg.PlotDataItem(name="wheel")
        self.rear_trace = pg.PlotDataItem(name="rear wheel")
        self.body_trace = pg.PlotDataItem(name="body")
        for item in (self.road_trace, self.wheel_trace, self.rear_trace, self.body_trace):
            self.trace_plot.addItem(item)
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
        body.addWidget(self.car_view, 3)
        body.addWidget(self.free_body, 2)
        cv.addLayout(body, 4)
        cv.addLayout(row)
        cv.addWidget(self.trace_plot, 3)
        cv.addWidget(self.readout)

        # --- right: the PSDs tab
        psdbox = Form("The PSD")
        self.channel = combo(CHANNELS, TIPS["channel"])
        psdbox.add("Output:", self.channel)
        self.theory = QtWidgets.QCheckBox("Exact PSD")
        self.theory.setToolTip(TIPS["theory"])
        psdbox.row(self.theory)
        self.psd_plot = plot("PSD", "", "Frequency", "Hz", log_x=True, log_y=True, height=280)
        self.psd_plot.setToolTip(PSD_TIP)
        add_legend(self.psd_plot.getPlotItem(), offset=(-10, 10))
        self.built_item = pg.PlotDataItem(name="the drive's")
        self.exact_item = pg.PlotDataItem(name="exact")
        for item in (self.exact_item, self.built_item):
            self.psd_plot.addItem(item)
        self.mode_lines: list[pg.InfiniteLine] = []
        self.psd_note = note_label()
        psd = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(psd)
        for w in (psdbox, self.psd_plot, self.psd_note):
            pv.addWidget(w)

        # --- right: the Trade-off tab
        self.trade_plot = plot("Body's RMS acceleration", "m/s²", "Tire load's RMS", "% of static", height=300)
        self.trade_plot.setToolTip(TRADE_TIP)
        add_legend(self.trade_plot.getPlotItem(), offset=(-10, 10))
        self.trade_curves: list[pg.PlotDataItem] = []
        for factor in view.SPRING_FACTORS:
            item = pg.PlotDataItem(name=f"{'½' if factor == 0.5 else sig(factor)} × the spring")
            self.trade_plot.addItem(item)
            self.trade_curves.append(item)
        self.trade_now = marker(12, name="this car")
        self.trade_drive = marker(14, name="the drive's")
        for item in (self.trade_now, self.trade_drive):
            self.trade_plot.addItem(item)
        self.trade_note = note_label()
        trade = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(trade)
        for w in (self.trade_plot, self.trade_note):
            tv.addWidget(w)

        # --- right: the Half car tab
        halfbox = Form("The half car")
        self.index = halfbox.number("Dynamic index:", 0.5, 2.0, 1.0, 2, "", TIPS["index"])
        self.rear = halfbox.number("Rear spring:", 0.5, 2.0, 1.2, 2, " × front", TIPS["rear"])
        self.half_plot = plot("Share of the road", "", "Frequency", "Hz", height=240)
        self.half_plot.setToolTip(HALF_TIP)
        add_legend(self.half_plot.getPlotItem(), offset=(-10, 10))
        self.bounce_item = pg.PlotDataItem(name="to bounce")
        self.pitch_item = pg.PlotDataItem(name="to pitch")
        for item in (self.bounce_item, self.pitch_item):
            self.half_plot.addItem(item)
        self.half_lines = [pg.InfiniteLine(angle=90) for _ in range(2)]
        for line in self.half_lines:
            self.half_plot.addItem(line, ignoreBounds=True)
        self.half_note = note_label()
        half_tab = QtWidgets.QWidget()
        hv = QtWidgets.QVBoxLayout(half_tab)
        for w in (halfbox, self.half_plot, self.half_note):
            hv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(psd), "PSDs")
        self.tabs.addTab(ColumnScroll(trade), "Trade-off")
        self.tabs.addTab(ColumnScroll(half_tab), "Half car")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._on_tab)

        three_panes(self, left, centre, self.tabs, sizes=(280, 700, 620))

        b = self.bindings
        b.bind("grade", self.grade, choices=CLASS_NAMES)
        b.bind("speed", self.speed, choices=SPEEDS)
        for name, widget in (
            ("kmh", self.kmh),
            ("sprung", self.sprung),
            ("unsprung", self.unsprung),
            ("spring", self.spring),
            ("damper", self.damper),
            ("tyre", self.tyre),
            ("half", self.half),
            ("index", self.index),
            ("rear", self.rear),
            ("channel", self.channel),
            ("theory", self.theory),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Quarter-car", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def _read(self) -> CarState:
        return replace(self.bindings.read(self.state), bump=0.0)

    def practice_state(self) -> CarState:
        """The page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read(), name="", note="", predict=None)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: CarState) -> None:
        """A Thing to try: set up as it says, and driving."""
        self._setup(t, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): set up as it says, at rest."""
        self.trials.combo.unpick()
        self._setup(CarState("", "", **setup), start=False)

    def _setup(self, t: CarState, start: bool) -> None:
        """Set up as `t` says: a new drive from the start of the road, at rest, or going (a bump laid, if any)."""
        self._loading = True
        self.bindings.write(t)
        self._loading = False
        self.state = replace(t, bump=0.0)
        self.live = view.live(t)
        self.gain_scale.reset()
        self.arrows_scale.reset()
        self._handled_at = None
        self._stop()
        if start:
            if t.bump:
                self.live.bump(t.bump)
            self._run(True)
        self.redraw()

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        self.state = self._read()
        if field in ("speed", "tab", "channel", "theory"):
            self._drawn = None
            self._draw_tab()
            return
        self._handled()
        view.configure(self.live, self.state)
        self._drawn = None
        self.redraw()

    def _on_bump(self) -> None:
        self._handled()
        self.live.bump()
        if not self.running:
            self._run(True)

    def _grip_box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {"sprung": self.sprung, "unsprung": self.unsprung, "spring": self.spring, "damper": self.damper}[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._grip_box(name).value()

    def _on_grip_moved(self, name: str, distance: float) -> None:
        box = self._grip_box(name)
        box.setValue(GRIPS[name].dragged(self._grip_start, distance))  # through the box: the change is live

    def _on_grip_released(self, name: str) -> None:
        pass

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to the start of the same road, at rest, the car as it is, waiting."""
        self.live.reset()
        self.gain_scale.reset()
        self.arrows_scale.reset()
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{'half' if self.live.half is not None else 'quarter'} car, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self.car_view.show_picture(view.car_picture(self.live, self._gain(t), at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    def _gain(self, at: float | None = None) -> float:
        return self.gain_scale.update(self.live.t if at is None else at, view.peak(self.live, at))

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.car_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.road_trace.setPen(pg.mkPen(c.structure, width=1.5))
        self.wheel_trace.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.rear_trace.setPen(pg.mkPen(c.mass[2], width=1.5))
        self.body_trace.setPen(pg.mkPen(c.mass[0], width=2.5))
        self.built_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.exact_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        for line in self.mode_lines:
            line.setPen(pg.mkPen(c.grey, width=1, style=DOT))
        for k, item in enumerate(self.trade_curves):
            item.setPen(pg.mkPen(c.mass[k % len(c.mass)], width=2))
        mark(self.trade_now, c.strong, filled=True)
        mark(self.trade_drive, c.force)
        self.bounce_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.pitch_item.setPen(pg.mkPen(c.mass[2], width=2))
        for line in self.half_lines:
            line.setPen(pg.mkPen(c.grey, width=1, style=DOT))
        self._drawn = None
        self.redraw()

    @coalesce.coalesced(covers=("_draw_tab",))
    def redraw(self) -> None:
        """Everything the page shows, at once (a setup, a change, a theme)."""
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
        """What the tabs are drawn from: the PSD's blocks, whether the drive's point is in, the car, the tab."""
        live = self.live
        return (
            live.blocks(),
            int(live.counted() // 2.0),
            live.car,
            live.half,
            live.speed,
            live.grade,
            self.tabs.currentIndex(),
        )

    def _draw_moving(self) -> None:
        """The car, the free body, the trace, the clock and the readout."""
        live = self.live
        self.car_view.show_picture(view.car_picture(live, self._gain()))
        self.free_body.show(view.free_body(live, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live)
        self.road_trace.setData(*tv.road)
        self.wheel_trace.setData(*tv.wheel)
        self.rear_trace.setData(*tv.rear)
        self.body_trace.setData(*tv.body)
        self.trace_plot.setXRange(*tv.span, padding=0)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        self.marks.draw(list(live.edits), tv.span[0])
        self.readout.setText(view.readout(live))

    def _on_tab(self, _index: int) -> None:
        self._draw_tab()

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_PSD:
            self._draw_psd()
        elif i == view.TAB_TRADE:
            self._draw_trade()
        elif i == view.TAB_HALF:
            self._draw_half()

    def _draw_psd(self) -> None:
        pv = view.psd_view(self.live, self.state.channel, self.state.theory)
        self.psd_plot.setLabel("left", f"{pv.title}'s PSD", units=pv.unit)
        self.built_item.setData(*pv.built)
        self.exact_item.setData(*pv.theory)
        while len(self.mode_lines) < len(pv.modes):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(colors.grey, width=1, style=DOT))
            self.psd_plot.addItem(line, ignoreBounds=True)
            self.mode_lines.append(line)
        for k, line in enumerate(self.mode_lines):
            line.setVisible(k < len(pv.modes))
            if k < len(pv.modes):
                line.setPos(math.log10(pv.modes[k]))
        self.psd_plot.setXRange(math.log10(view.PSD_BAND[0]), math.log10(view.PSD_BAND[1]), padding=0)
        ys = [c.y[c.y > 0] for c in (pv.built, pv.theory) if c.y.size]
        ys = [y for y in ys if y.size]
        if ys:
            top = max(float(np.max(y)) for y in ys)
            self.psd_plot.setYRange(math.log10(top) - 6, math.log10(top) + 0.5, padding=0)
        self.psd_note.setText(pv.note)

    def _draw_trade(self) -> None:
        tv = view.trade_view(self.state, self.live)
        for item, curve in zip(self.trade_curves, tv.curves, strict=True):
            item.setData(*curve)
        self.trade_now.setData(*tv.now)
        self.trade_drive.setData(*tv.drive)
        self.trade_plot.setXRange(0.0, min(80.0, 1.2 * max(float(np.max(c.x)) for c in tv.curves)), padding=0)
        self.trade_plot.setYRange(0.0, min(5 * float(tv.now.y[0]), max(float(np.max(c.y)) for c in tv.curves)))
        self.trade_note.setText(tv.note)

    def _draw_half(self) -> None:
        hv = view.half_view(self.state, self.live)
        self.bounce_item.setData(*hv.bounce)
        self.pitch_item.setData(*hv.pitch)
        for line, f in zip(self.half_lines, hv.modes, strict=True):
            line.setPos(f)
        self.half_plot.setXRange(0.0, float(hv.bounce.x[-1]), padding=0)
        self.half_plot.setYRange(0.0, 1.05, padding=0)
        self.half_note.setText(hv.note)
