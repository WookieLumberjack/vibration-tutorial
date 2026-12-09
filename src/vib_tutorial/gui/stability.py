"""Rotor stability page (#478 Phase 5, live): the Jeffcott page's rotor, where the whirl grows by itself: the
shaft's internal damping, a seal's cross-coupling and swirl, oil whirl and whip, a shaft stiffer one way, and rub.

Left: the rotor (a preset; the speed it heads for; the part picked, the disk, the shaft, the bearings, the seal
or the ring, and its boxes), then the Things to try. Center: the rotor whirling in 3D (`jeffcott_view
.JeffcottView`: press the disk and drag to push it; press a bearing or the shaft to pick it) beside the disk cut
free, seen end on (`free_body_view.FreeBodyView`, the cross-coupled push and the ring's among its forces), the
run with its Tap, the disk's whirl against time with each change marked, and what it's doing now. Right:
Stability (each tap's ζ against the speed it rang at; the modes' ζ and the onset asked for), Waterfall (the
disk's full spectra from the run) and the Theory.

The model is `view_models/live_rotor.LiveRotor`, the Jeffcott page's, with its waterfall fed and its trip set
(`stability_trials.TRIP`): past its onset a whirl grows until the run trips, and Start then runs it again from
rest. Each panel is `view_models/stability.py`'s, the body, the forces and the strip `view_models/jeffcott.py`'s.
The trials, problems and notes are `course/stability_trials.py`'s.

Working on it: `tests/test_stability_page.py` drives it (a trial, a live change, a tap landing its ζ, the trip,
the waterfall); `tests/test_live_stability.py` the model and the panels.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.rotor import RotorSystem
from ..core.stepping import Budget
from ..course.stability_trials import NOTES_HTML as NOTES_HTML
from ..course.stability_trials import PLAYBACK, PRESETS, TAB_STABILITY, TAB_WATERFALL, TRIP, StabilityTrial
from ..course.stability_trials import PROBLEMS as PROBLEMS
from ..course.stability_trials import TRIALS as TRIALS
from ..course.style import colors
from ..view_models import jeffcott as body_view
from ..view_models import stability as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_rotor import LiveRotor
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .jeffcott_view import BEARING_A, BEARING_B, DISK, SHAFT, JeffcottView
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

PRACTICE_SETUP = StabilityTrial  # what a practice problem's setup and the page's practice_state are

STRIP_SECONDS = 5.0
STRIP_POINTS = 2500
TEXT_EVERY = 6  # frames between the readout's rewrites
PICKED = {DISK: 0, SHAFT: 1, BEARING_A: 2, BEARING_B: 2}  # the drawing's parts, as `stability.ELEMENTS`
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine

TIPS = {
    "preset": "<p>A rotor: the classic Jeffcott rotor; with its bearings' oil swirling round at half the speed; "
    "upright in plain journal bearings; a two-pole rotor, its shaft stiffer one way; a seal ring the sagging disk "
    "brushes; a tight ring it rubs all round. Changing it starts again, held until Start.</p>",
    "speed": "<p>The speed the rotor heads for. Change it as it runs to run up, hold or coast down.</p>",
    "element": "<p>The part to change: the disk, the shaft, the bearings, the seal at the disk, or the ring round "
    "it. Or press the disk, the shaft or a bearing in the drawing.</p>",
    "tap": "<p>Hit the disk sharply: it rings. Held at one speed for a second, how fast the ring died away (or "
    "grew) lands on the Stability tab.</p>",
    "theory": "<p>Draw what the model predicts: each lightly damped whirl mode's damping ratio against the speed, "
    "forward solid and backward dashed, and the onset, where the first goes negative.</p>",
    "clear": "<p>Forget the measured points.</p>",
    "log": "<p>Draw the spectra on a log scale, 60 dB below the tallest line, so a small whirl shows beside a "
    "large one; or linear, each line's height its amplitude.</p>",
}
STABILITY_TIP = (
    "<p>How damped the disk's least damped whirl is, against the speed, built by hand: hold a speed, tap the disk, "
    "and a second later its ring's damping ratio ζ lands here, forward whirls filled and backward ones hollow. "
    "Below zero the whirl grew. Points on a rotor since changed are paler; the vertical line is the speed now. "
    "<i>Show the theory</i> adds every lightly damped mode's ζ and the onset.</p>"
)
WATERFALL_TIP = (
    "<p>The disk's full spectrum, half a second at a time, stacked up the plot as the run goes: forward whirl to "
    "the right, backward to the left. Each line rises from the time it was taken. The solid line is 1X, the speed, "
    "where the unbalance drives; the dashed one ½X. A whirl that grows by itself stays at its own frequency while "
    "1X moves.</p>"
)
STRIP_TIP = (
    "<p>The disk's whirl as a probe reads it, sideways (x) and up and down (y), each change marked. A whirl that "
    "grows by itself swells here before the run trips.</p>"
)
FORCES_TIP = (
    "<p>The disk cut free, seen end on, the shaft turning counterclockwise: the unbalance's pull, out through the "
    "heavy spot (the dot), the shaft's spring, pulling the disk back toward the bearings' axis (the small circle), "
    "the cross-coupled push, at right angles to the displacement and along the forward whirl, any damping, the "
    "ring's push and your own. They add up to m a. The cross-coupled push does work on the whirl each turn; the "
    "damping takes work out.</p>"
)


class StabilityPage(QtWidgets.QWidget, LivePage):
    """The rotor's controls on the left, the whirling rotor and its forces in the center, the tabs on the right."""

    STEP = 0.02
    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self._loaded: StabilityTrial = first  # the setup the rotor came from (its fields the boxes don't show)
        self.system: RotorSystem = first.system()
        self.live = LiveRotor(self.system, 0.0)
        self.live.trip = TRIP
        self.live.watch_spectra()
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._frames = 0
        self._budget = Budget()
        self._theory: tuple[object, view.StabilityView] | None = None  # kept with the rotor and speeds it's for
        self._decays_drawn: tuple[int, bool] = (-1, False)  # the decays landed and whether one rang, when drawn
        self._blocks_drawn = -1  # the waterfall's blocks, when drawn
        self.bindings = Bindings(StabilityTrial, self)

        # --- left: the rotor, then the Things to try
        form = Form("Rotor")
        self.form = form.form
        self.preset = combo(PRESETS, TIPS["preset"])
        form.add("Rotor:", self.preset, TIPS["preset"])
        self.set_speed = form.number("Speed:", 0.0, 20000.0, 1000.0, 0, " rpm", TIPS["speed"])
        self.element = combo(view.element_names(self.system), TIPS["element"])
        form.add("Picked:", self.element, TIPS["element"])
        self.boxes = []
        self.box_labels = []
        for _ in range(3):
            box = form.number("Value:", 0.0, 1e7, 1.0, 2, "", "")
            self.boxes.append(box)
            self.box_labels.append(form.label(box))
        self.info = note_label()
        form.row(self.info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one way a rotor whirls by itself. Once you've handled the "
            "rotor, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(form)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the rotor and the disk's forces, the run, the strip, what it's doing
        self.view = JeffcottView()
        self.view.setMinimumHeight(220)
        self.view.picked.connect(self._on_picked)
        self.view.pushed.connect(self._on_pushed)
        self.view.let_go.connect(self._on_let_go)
        self.forces = FreeBodyView(name="The forces on the disk", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip(
            "<p>Start the rotor again from rest, held until started; your points are kept.</p>"
        )
        self.reset_button.clicked.connect(self.reset)
        self.tap_button = QtWidgets.QPushButton("Tap the disk")
        self.tap_button.setToolTip(TIPS["tap"])
        self.tap_button.clicked.connect(self.tap)
        row.add(self.tap_button)

        self.strip = plot("Disk's whirl", "µm", "Time", "s", height=130)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        add_legend(self.strip.getPlotItem(), offset=(10, 10))
        self.strip_x = pg.PlotDataItem(name="x")
        self.strip_y = pg.PlotDataItem(name="y")
        for item in (self.strip_x, self.strip_y):
            self.strip.addItem(item)
        decimate(self.strip)
        self.marks = ChangeMarks(self.strip)
        self.scrub = Scrub(self.strip)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        pair = QtWidgets.QHBoxLayout()
        pair.addWidget(self.view, 3)
        pair.addWidget(self.forces, 2)
        cv.addLayout(pair, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Stability, Waterfall, Theory
        self.show_theory = QtWidgets.QCheckBox("Show the theory")
        self.show_theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip(TIPS["clear"])
        self.clear_button.clicked.connect(self.clear_points)
        self.zeta_plot = plot("Damping ratio ζ", "", "Speed", "rpm", height=300)
        self.zeta_plot.setToolTip(STABILITY_TIP)
        self.zeta_plot.getAxis("left").enableAutoSIPrefix(False)
        self.zero_line = pg.InfiniteLine(angle=0, pos=0.0)
        self.now_line = pg.InfiniteLine(angle=90)
        self.points = pg.ScatterPlotItem()
        self.modes: list[pg.PlotDataItem] = []
        self.onset_lines: list[pg.InfiniteLine] = []
        self.zeta_plot.addItem(self.points)
        for line in (self.zero_line, self.now_line):
            self.zeta_plot.addItem(line, ignoreBounds=True)
        self.stability_note = note_label()
        stability_tab = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(stability_tab)
        top = FlowLayout()
        top.add(self.show_theory, self.clear_button)
        sv.addLayout(top)
        sv.addWidget(self.zeta_plot, 1)
        sv.addWidget(self.stability_note)

        self.log_scale = QtWidgets.QCheckBox("Log scale")
        self.log_scale.setToolTip(TIPS["log"])
        self.cascade = plot("Time", "s", "Whirl frequency (− backward, + forward)", "Hz", height=300)
        self.cascade.setToolTip(WATERFALL_TIP)
        self.cascade.setMouseEnabled(x=False, y=False)
        self.axis_line = pg.InfiniteLine(angle=90, pos=0.0)
        self.cascade.addItem(self.axis_line, ignoreBounds=True)
        self.lines: list[pg.PlotCurveItem] = []
        self.one_x = pg.PlotDataItem()
        self.half_x = pg.PlotDataItem()
        for z, item in enumerate((self.one_x, self.half_x)):
            item.setZValue(view.WATERFALL_LINES + 10 + z)
            self.cascade.addItem(item)
        self.waterfall_note = note_label()
        waterfall_tab = QtWidgets.QWidget()
        wv = QtWidgets.QVBoxLayout(waterfall_tab)
        wtop = FlowLayout()
        wtop.add(self.log_scale)
        wv.addLayout(wtop)
        wv.addWidget(self.cascade, 1)
        wv.addWidget(self.waterfall_note)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(stability_tab, "Stability")
        self.tabs.addTab(waterfall_tab, "Waterfall")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 500))

        self.bindings.bind("preset", self.preset, choices=PRESETS)
        self.bindings.bind("target_rpm", self.set_speed)
        self.bindings.bind("element", self.element)
        self.bindings.bind("theory", self.show_theory)
        self.bindings.bind("log", self.log_scale)
        self.bindings.bind("playback", self.speed)
        self.bindings.bind("tab", self.tabs)
        self.bindings.changed.connect(self._on_field)
        for box in self.boxes:
            box.valueChanged.connect(self._on_box)

        self.loop = FrameLoop(self, "Rotor stability", self._tick, self._runs, self._sim_t)
        self._apply(first)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> StabilityTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        state = self.bindings.read(dataclasses.replace(self._loaded, name="", note="", predict=None, rotor=None))
        own = state.system()
        return dataclasses.replace(state, rotor=None if self.system == own else self.system)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(StabilityTrial(**setup))

    def apply_trial(self, t: StabilityTrial) -> None:
        """A setup: the rotor as it says, started and running."""
        self._apply(t)
        self.trials.show_note(t.note)
        self._run(True)

    def _apply(self, t: StabilityTrial) -> None:
        self._loaded = t
        self.system = t.system()
        self._set_elements()
        self.bindings.write(dataclasses.replace(t, target_rpm=t.running_rpm()))
        self._handled_at = None
        self._show_boxes()
        self._start()

    def _state(self) -> StabilityTrial:
        return self.practice_state()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in ("tab", "playback", "theory", "log"):
            self._draw_tab()
            return
        if field == "element":
            self._show_boxes()
            self.arrows.reset()
            return
        self._handled()
        state = self._state()
        if field == "target_rpm":
            self.live.set_speed(state.running_rpm())
            self._draw_all()
            return
        if field == "preset":
            fresh = StabilityTrial(preset=state.preset)
            keep = {f: getattr(state, f) for f in ("tab", "theory", "log")}
            self._loaded = dataclasses.replace(fresh, **keep, playback=state.playback)
            self.system = fresh.system()
            self._set_elements()
            self.bindings.write(dataclasses.replace(self._loaded, target_rpm=fresh.running_rpm()))
            self._show_boxes()
            self._start()

    def _set_elements(self) -> None:
        """The parts that can be picked, for the rotor now (the ring only when it has one)."""
        names = view.element_names(self.system)
        if [self.element.itemText(i) for i in range(self.element.count())] == names:
            return
        keep = self.element.currentIndex()
        self.element.blockSignals(True)
        self.element.clear()
        self.element.addItems(names)
        self.element.setCurrentIndex(keep if 0 <= keep < len(names) else 0)
        self.element.blockSignals(False)

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_picked(self, part: int) -> None:
        self.element.setCurrentIndex(PICKED[part])

    def _on_box(self, _value: float) -> None:
        which = self.boxes.index(self.sender())  # type: ignore[arg-type]
        self._handled()
        self._set_system(view.edited(self.system, self.element.currentIndex(), which, self.boxes[which].value()))

    def _set_system(self, system: RotorSystem) -> None:
        """A change as it runs: the motion carries on."""
        if system == self.system:
            return
        self.system = system
        self.live.set_system(system)
        self.view.set_system(system)
        self._draw_all()

    def _on_pushed(self, dx: float, dy: float) -> None:
        self._handled()
        self.live.hand(body_view.hand_force(self.system, complex(dx, dy)))

    def _on_let_go(self) -> None:
        self.live.hand(0j)
        self._draw_all()

    def _advance(self, duration: float) -> None:
        """On by `duration` s; a slice under half the simulator's step rounds to none, so it takes one whole step
        (else a test's `step` would ask for the same remainder for ever)."""
        if not self.live.advance(duration) and not self.live.tripped:
            self.live.advance(self.live.sim.step_size())

    def _held(self) -> bool:
        """A grip held, or the run tripped: a test's step stops there."""
        return self.view.held or self.live.tripped

    def tap(self) -> None:
        self._handled()
        self.live.tap()

    def clear_points(self) -> None:
        self.live.clear_rings()
        self._draw_stability()

    # ------------------------------------------------------------- the boxes
    def _show_boxes(self) -> None:
        element = max(self.element.currentIndex(), 0)
        specs = view.element_boxes(self.system, element)
        for i, (box, label) in enumerate(zip(self.boxes, self.box_labels)):
            shown = i < len(specs)
            self.form.setRowVisible(box, shown)
            if not shown:
                continue
            spec = specs[i]
            box.blockSignals(True)
            box.setDecimals(spec.decimals)
            box.setRange(spec.low, spec.high)
            box.setSuffix(spec.unit)
            box.setValue(spec.value)
            box.setToolTip(spec.tip)
            box.blockSignals(False)
            label.setText(spec.label)
            label.setToolTip(spec.tip)
            box.setAccessibleName(spec.label.rstrip(":"))
        self.form.setRowVisible(self.info, not specs)
        self.info.setText(
            "Plain journal bearings: their oil film's stiffness and damping come from the speed and the load, "
            "not from boxes (the Bearings page, later, opens them up)."
            if not specs
            else ""
        )

    # ------------------------------------------------------------- the run
    def _start(self) -> None:
        """From rest as the controls say (running if it was; held there if not)."""
        state = self._state()
        self.live.set_ramp(state.ramp)
        self.live.start(self.system, 0.0)
        self.live.set_speed(state.running_rpm())
        self.view.set_system(self.system)
        self.view.show_heavy = True
        self.arrows.reset()
        self._draw_all()
        self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _resumed(self) -> None:
        if self.live.tripped:  # tripped: Start runs it again from rest, the points kept
            self._restart()

    def reset(self) -> None:
        """From rest again, held there until started; the points kept."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        self._restart()

    def _restart(self) -> None:
        sweeps, decays = list(self.live.sweeps), list(self.live.decays)
        self._start()
        self.live.sweeps[:0] = sweeps
        self.live.decays[:0] = decays
        self._draw_tab()

    def frame_context(self) -> str:
        return f"{self.preset.currentText()}, {sig(self.live.rpm, 4)} rpm"

    def _on_scrubbed(self, t: float) -> None:
        self._draw_body(t)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.forces.apply_theme()
        self.marks.apply_theme()
        self.strip_x.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.strip_y.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.zero_line.setPen(pg.mkPen(c.muted, width=1))
        self.now_line.setPen(pg.mkPen(c.strong, width=1, style=DOT))
        self.axis_line.setPen(pg.mkPen(c.faint, width=1))
        self.one_x.setPen(pg.mkPen(c.force, width=2))
        self.half_x.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        for line in self.lines:
            line.setPen(pg.mkPen(c.strong, width=1))
            line.setBrush(pg.mkBrush(c.background))
        self._theory = None
        self._decays_drawn = (-1, False)
        self._blocks_drawn = -1
        self._draw_all()

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_body(self, at: float | None = None) -> None:
        b = body_view.body(self.live, at)
        self.view.update_state(b.q, b.phase, list(b.trails), b.peak)
        self.forces.show(body_view.free_body(self.live, self.arrows, at))

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the rotor and its forces, the strip, the clock and the readout, and the tab showing's
        points; a trip stops the run."""
        self._frames += 1
        if self.live.tripped and self.running:  # stopped as a machine's protection would: Start runs it afresh
            self.running = False
            self.run_button.rest()
            self._show_scrub()
        self._draw_body()
        self._draw_strip()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        every = not frame or self._frames % TEXT_EVERY == 0
        if every:
            self.readout.setText(view.readout(self.live))
        if not tab:
            return
        i = self.tabs.currentIndex()
        if i == TAB_STABILITY:
            self.now_line.setPos(self.live.rpm)
            if (len(self.live.decays), self.live.ringing) != self._decays_drawn:
                self._draw_stability()
        elif i == TAB_WATERFALL and self._blocks() != self._blocks_drawn:
            self._draw_waterfall()

    def _blocks(self) -> int:
        wf = self.live.waterfall
        return len(wf.blocks) if wf is not None else 0

    def _draw_strip(self) -> None:
        sv = body_view.strip(self.live, STRIP_SECONDS)
        k = thin(sv.t.size, STRIP_POINTS)
        self.strip_x.setData(sv.t[k], sv.x[k])
        self.strip_y.setData(sv.t[k], sv.y[k])
        end = max(float(sv.t[-1]) if sv.t.size else 0.0, STRIP_SECONDS)
        self.strip.setXRange(end - STRIP_SECONDS, end, padding=0)
        self.marks.draw(self.live.edits, end - STRIP_SECONDS)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_STABILITY:
            self._draw_stability()
        elif i == TAB_WATERFALL:
            self._draw_waterfall()

    def _top_rpm(self) -> float:
        return self._state().top()

    def _draw_stability(self) -> None:
        c = colors
        top = self._top_rpm()
        theory_on = self.show_theory.isChecked()
        key = (self.system, top)
        fresh = theory_on and (self._theory is None or self._theory[0] != key)
        sv = view.stability(self.live, top, fresh)
        if fresh:
            self._theory = (key, sv)
        self._decays_drawn = (len(self.live.decays), self.live.ringing)
        known = self._theory[1] if theory_on and self._theory is not None else None

        forward = sv.hz >= 0
        brushes = [
            pg.mkBrush(None) if not f else pg.mkBrush(c.muted if old else c.mass[0])
            for f, old in zip(forward, sv.stale)
        ]
        pens = [pg.mkPen(c.muted if old else (c.mass[0] if f else c.mass[1]), width=1.5) for f, old in zip(forward, sv.stale)]  # fmt: skip
        self.points.setData(sv.rpm, sv.zeta, size=9, brush=brushes, pen=pens)

        for item in self.modes:
            self.zeta_plot.removeItem(item)
        self.modes = []
        for line in self.onset_lines:
            self.zeta_plot.removeItem(line)
        self.onset_lines = []
        lows, highs = [float(sv.zeta.min())] if sv.zeta.size else [], [float(sv.zeta.max())] if sv.zeta.size else []
        if known is not None and known.theory_rpm.size:
            for j in range(known.theory_zeta.shape[1]):
                z = known.theory_zeta[:, j]
                fwd = known.theory_forward[:, j]
                for keep, color, style in ((fwd, c.mass[0], QtCore.Qt.PenStyle.SolidLine), (~fwd, c.mass[1], DASH)):
                    y = np.where(keep, z, np.nan)
                    if not np.isfinite(y).any():
                        continue
                    item = pg.PlotDataItem(known.theory_rpm, y, connect="finite", pen=pg.mkPen(color, width=1.5, style=style))  # fmt: skip
                    self.zeta_plot.addItem(item)
                    self.modes.append(item)
            if np.isfinite(known.theory_zeta).any():
                lows.append(float(np.nanmin(known.theory_zeta)))
                highs.append(float(np.nanmax(known.theory_zeta)))
            for at in (known.onset, known.stable_again):
                if at is not None:
                    line = pg.InfiniteLine(angle=90, pos=at, pen=pg.mkPen(c.force, width=1.5, style=DOT))
                    self.zeta_plot.addItem(line, ignoreBounds=True)
                    self.onset_lines.append(line)
        low = max(min([-0.05, *lows]) * 1.1, -view.SHOWN_ZETA)
        high = min(max([0.15, *highs]) * 1.1, view.SHOWN_ZETA)
        self.zeta_plot.getPlotItem().setXRange(0.0, top, padding=0.02)
        self.zeta_plot.getPlotItem().setYRange(low, high, padding=0.02)
        self.stability_note.setText(self._stability_text(sv, known))

    def _stability_text(self, sv: view.StabilityView, known: view.StabilityView | None) -> str:
        if self.live.ringing:
            return "It's ringing: hold the speed a second and how fast it dies away lands here."
        n = sv.rpm.size
        text = (
            f"{n} point{'s' if n != 1 else ''} landed. Tap the disk at a steady speed: a second later how damped "
            "its whirl is lands at that speed."
            if n
            else "Tap the disk at a steady speed: a second later how damped its whirl is lands at that speed."
        )
        if known is not None:
            if known.onset is None:
                text += f" The theory finds no onset below {sig(known.top_rpm, 4)} rpm."
            else:
                text += f" The theory's onset: {sig(known.onset, 4)} rpm"
                text += f", stable again from {sig(known.stable_again, 4)} rpm." if known.stable_again else "."
        return text

    def _pool(self, n: int) -> None:
        c = colors
        while len(self.lines) < n:
            line = pg.PlotCurveItem()
            line.setPen(pg.mkPen(c.strong, width=1))
            line.setBrush(pg.mkBrush(c.background))
            self.cascade.addItem(line)
            self.lines.append(line)

    def _draw_waterfall(self) -> None:
        wv = view.waterfall(self.live, self._top_rpm(), self.log_scale.isChecked())
        self._blocks_drawn = self._blocks()
        n = wv.t.size
        self._pool(n)
        if not n:
            for line in self.lines:
                line.setVisible(False)
            self.one_x.setData([], [])
            self.half_x.setData([], [])
            self.cascade.getPlotItem().setXRange(-wv.reach, wv.reach, padding=0)
            self.waterfall_note.setText("Run it: a spectrum of the disk's whirl stacks up here each half second.")
            return
        span = float(wv.t[-1] - wv.t[0])
        spacing = span / (n - 1) if n > 1 else 0.0
        scale = max(0.2 * span, 2.5 * spacing) or 0.5
        for i, line in enumerate(self.lines):
            line.setVisible(i < n)
            if i < n:
                # The earliest line is in front: it hides those behind (above) it.
                line.setData(wv.hz, wv.t[i] + scale * wv.heights[i], fillLevel=float(wv.t[i]))
                line.setZValue(n - i)
        self.one_x.setData(wv.one_x, wv.t)
        self.half_x.setData(wv.one_x / 2, wv.t)
        self.cascade.getPlotItem().setXRange(-wv.reach, wv.reach, padding=0)
        self.cascade.getPlotItem().setYRange(float(wv.t[0]), float(wv.t[-1]) + scale, padding=0.02)
        text = f"{n} spectr{'a' if n != 1 else 'um'}, the latest {sig(span + 0.5, 3)} s of the run."
        if wv.tallest is not None:
            f, amp = wv.tallest
            side = "forward" if f >= 0 else "backward"
            text += f" The tallest line: {sig(amp, 3)} µm at {sig(abs(f), 3)} Hz, {side}."
        self.waterfall_note.setText(text)
