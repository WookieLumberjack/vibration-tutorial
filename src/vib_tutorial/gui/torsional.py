"""Torsional vibration page (#478 Phase 5, live): a drive train run up, held at a speed, twisted by hand and
changed as it runs; where its twisting resonates, and how to keep the running speed clear.

Left: the train (a preset; its motor, a drive set to a speed or a motor on the line; the disk or shaft picked and
its two boxes, add and remove; the excitation's order picked and its amplitude), then the Things to try. Center:
the train turning (`torsional_view.TrainView`: drag a disk to twist it) beside the picked disk cut free
(`free_body_view.FreeBodyView`, end on: the torques on it as arcs), the run, the picked shaft's torque against
time with each change marked, and what it's doing now. Right: Criticals (the interference diagram built from the
run, each order's swing measured where it ran, with the theory and the steady response asked for), Modes (the
shapes, the gears made rigid, Holzer's walk by hand) and the Theory.

The model is `view_models/live_train.LiveTrain` (core/torsional_run.py's TrainSimulator), stepped as it runs; each
panel is `view_models/torsional.py`'s. J, k and damping change it as it runs (each disk's angular momentum kept);
the drive's speed ramps there; a disk added or removed, another preset or another kind of motor starts it again,
held until Start. The trials, problems and notes are `course/torsional_trials.py`'s.

Working on it: `tests/test_torsional_page.py` drives it (a trial, a live change, the hand, a dwell's point, Holzer);
`tests/test_live_train.py` the model.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.stepping import Budget
from ..core.torsional import PRESETS, DriveTrain, modes
from ..course.style import colors
from ..course.torsional_trials import (
    MARGIN,
    MOTOR_KINDS,
    MOTOR_NAMES,
    PLAYBACK,
    TAB_CRITICALS,
    TAB_MODES,
    TorsionalTrial,
)
from ..course.torsional_trials import NOTES_HTML as NOTES_HTML
from ..course.torsional_trials import PROBLEMS as PROBLEMS
from ..course.torsional_trials import TRIALS as TRIALS
from ..view_models import torsional as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_train import LiveTrain
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .torsional_view import TrainView
from .transport import Transport

STRIP_SECONDS = 5.0
STRIP_POINTS = 2500
TEXT_EVERY = 6  # frames between the readout's rewrites
RESPONSE_SPEEDS = 240  # the steady response's speeds
HOLZER_TOP = 1.3  # the Holzer curve runs to this times the highest mode it shows

TIPS = {
    "preset": "<p>A drive train: a motor and a fan on a coupling; a motor driving a compressor through a gearbox; a "
    "six-cylinder diesel and its generator. Changing it starts again, held until Start.</p>",
    "motor": "<p>What turns the train: a drive (a variable-frequency supply) that runs it up to the speed set and "
    "holds it there; an induction motor switched straight on to the line; or a synchronous motor started on its "
    "cage, pulled into step by its field. Changing it starts again.</p>",
    "speed": "<p>The speed the drive runs the motor at; it ramps there at 200 rpm a second. Change it as it runs to "
    "run up, dwell or coast down.</p>",
    "element": "<p>The disk or shaft to change: or press it in the drawing.</p>",
    "add": "<p>Add a copy of the picked disk after it, on a copy of its shaft. It starts again.</p>",
    "remove": "<p>Take the picked disk away with its shaft. It starts again.</p>",
    "order": "<p>One of the excitation's orders: a torque on that disk pulsing that many times a turn (a "
    "misaligned coupling's 2×, an engine's firing).</p>",
    "amplitude": "<p>The picked order's torque amplitude. It changes as it runs.</p>",
    "theory": "<p>Draw the train's modes (flat lines), the orders (lines through the origin) and where they cross, "
    "and the steady response the measured points should lie on.</p>",
}
INTERFERENCE_TIP = (
    "<p>The interference (Campbell) diagram, built as it runs: each point an order's swing in the picked shaft, "
    "measured at the speed it ran and the order's frequency there, larger the bigger the swing. The band is "
    f"±{sig(MARGIN, 2)} % round the running speed, the line the speed now. <i>Show the theory</i> adds the modes "
    "(flat: they don't change with speed), the orders' lines and where they cross: the critical speeds.</p>"
)
RESPONSE_TIP = (
    "<p>The picked shaft's swing at each order against the motor's speed: your measured points, and with the "
    "theory, the steady response, the motor and the load counted as the dampers they are.</p>"
)
STRIP_TIP = (
    "<p>The picked shaft's torque as it runs, each millisecond's highest and lowest shaded (a tooth-pass's "
    "kilohertz fills the band) and the line through their middle, each change marked.</p>"
)
SHAPES_TIP = (
    "<p>Each mode's swing at each disk, referred to the motor's shaft (θ / speed ratio, so the whole train turning "
    "would be flat), largest +1. A shaft the curve crosses zero over holds a node, and twists.</p>"
)
HOLZER_TIP = (
    "<p>Holzer's walk: swing the motor's disk by 1 at a frequency, and walk out along the train, each disk adding "
    "J ω² θ to the torque the next shaft carries, which twists it. What's left past the last disk, over the whole "
    "train's J ω², is plotted: it's zero at a natural frequency. Walk at a few frequencies and close in on a zero; "
    "<i>Show the curve</i> draws the whole of it.</p>"
)
FORCES_TIP = (
    "<p>The picked disk cut free, seen end on: the torques on it as arcs (the shafts' either side, the motor's or "
    "the load's, the pulsing torque, its damper's, your hand's), which add up to J θ̈.</p>"
)


class TorsionalPage(QtWidgets.QWidget, LivePage):
    """The train's controls on the left, the turning train and its torque in the center, the tabs on the right."""

    STEP = 0.02
    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self.train: DriveTrain = first.drive_train()
        self.live = LiveTrain(self.train, first.drive_motor(), first.load, first.rpm)
        self.running = False
        self.twist = view.TwistScale()
        self.arcs = ArrowScale(room=1.0)
        self.holzer_log = view.HolzerLog()
        self._handled_at: float | None = None
        self._frames = 0
        self._budget = Budget()
        self._response: tuple[object, np.ndarray, np.ndarray] | None = None  # (key, speeds, steady)
        self.bindings = Bindings(TorsionalTrial, self)

        # --- left: the train, then the Things to try
        form = Form("Drive train")
        self.form = form.form
        self.preset = combo([p.name for p in PRESETS], TIPS["preset"])
        form.add("Train:", self.preset, TIPS["preset"])
        self.motor = combo([MOTOR_NAMES[k] for k in MOTOR_KINDS], TIPS["motor"])
        form.add("Motor:", self.motor, TIPS["motor"])
        self.set_speed = form.number("Speed:", 0.0, 6000.0, 1480.0, 0, " rpm", TIPS["speed"])
        self.element = combo([], TIPS["element"])
        form.add("Picked:", self.element, TIPS["element"])
        self.box_a = form.number("Inertia J:", 0.0, 1e7, 1.0, 4, "", "")
        self.box_a_label = form.label(self.box_a)
        self.box_b = form.number("Damping:", 0.0, 1e7, 0.0, 2, "", "")
        self.box_b_label = form.label(self.box_b)
        self.add_button = QtWidgets.QPushButton("Add a disk")
        self.add_button.setToolTip(TIPS["add"])
        self.add_button.clicked.connect(self.add_disc)
        self.remove_button = QtWidgets.QPushButton("Remove it")
        self.remove_button.setToolTip(TIPS["remove"])
        self.remove_button.clicked.connect(self.remove_disc)
        buttons = FlowLayout()
        buttons.add(self.add_button, self.remove_button)
        form.form.addRow(buttons)
        self.order = combo([], TIPS["order"])
        form.add("Order:", self.order, TIPS["order"])
        self.amplitude = form.number("Amplitude:", 0.0, 1e6, 50.0, 1, " N·m", TIPS["amplitude"])
        self.info = note_label()
        form.row(self.info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the train, "
            "some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(form)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the train and the picked disk's torques, the run, the strip, what it's doing
        self.view = TrainView()
        self.view.setMinimumHeight(200)
        self.view.picked.connect(self._on_picked)
        self.view.twisted.connect(self._on_twisted)
        self.view.let_go.connect(self._on_let_go)
        self.forces = FreeBodyView(name="The torques on the picked disk", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip(
            "<p>Start the train again from rest, held until started; your points are kept.</p>"
        )
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Torque", "N·m", "Time", "s", height=130)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        self.strip_high = pg.PlotDataItem()
        self.strip_low = pg.PlotDataItem()
        self.strip_band = pg.FillBetweenItem(self.strip_high, self.strip_low)
        self.strip_line = pg.PlotDataItem()
        for item in (self.strip_band, self.strip_high, self.strip_low, self.strip_line):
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

        # --- right: Criticals, Modes, Theory
        self.interference = plot("Frequency", "Hz", "Motor speed", "rpm", height=230)
        self.interference.setToolTip(INTERFERENCE_TIP)
        add_legend(self.interference.getPlotItem(), offset=(10, 10))
        self.band = pg.LinearRegionItem(movable=False)
        self.band.setZValue(-10)
        self.now_line = pg.InfiniteLine(angle=90)
        self.interference.addItem(self.band)
        self.interference.addItem(self.now_line, ignoreBounds=True)
        self.traced: list[pg.ScatterPlotItem] = []
        self.theory_items: list[pg.GraphicsObject] = []
        self.show_theory = QtWidgets.QCheckBox("Show the theory")
        self.show_theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Forget the measured points.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        self.response = plot("Swing", "N·m", "Motor speed", "rpm", height=170, log_ready=True)
        self.response.setLogMode(x=False, y=True)
        self.response.setToolTip(RESPONSE_TIP)
        self.response_points: list[pg.PlotDataItem] = []
        self.response_curves: list[pg.PlotDataItem] = []
        self.criticals_note = note_label()
        criticals_tab = QtWidgets.QWidget()
        kv = QtWidgets.QVBoxLayout(criticals_tab)
        top = FlowLayout()
        top.add(self.show_theory, self.clear_button)
        kv.addLayout(top)
        kv.addWidget(self.interference, 3)
        kv.addWidget(self.response, 2)
        kv.addWidget(self.criticals_note)

        self.shapes = plot("Swing (referred)", None, "Disk", None, height=170)
        self.shapes.setToolTip(SHAPES_TIP)
        self.shapes.setMouseEnabled(x=False, y=False)
        self.shapes.getAxis("bottom").setTickSpacing(1, 1)
        add_legend(self.shapes.getPlotItem(), offset=(10, 10))
        self.mode_list = note_label()
        self.holzer_hz = QtWidgets.QDoubleSpinBox()
        self.holzer_hz.setRange(0.1, 1e5)
        self.holzer_hz.setDecimals(1)
        self.holzer_hz.setValue(40.0)
        self.holzer_hz.setSuffix(" Hz")
        self.holzer_hz.setAccessibleName("Holzer's frequency")
        self.holzer_hz.setToolTip(HOLZER_TIP)
        self.walk_button = QtWidgets.QPushButton("Walk the train")
        self.walk_button.setToolTip(HOLZER_TIP)
        self.walk_button.clicked.connect(self.walk)
        self.holzer_curve_box = QtWidgets.QCheckBox("Show the curve")
        self.holzer_curve_box.setToolTip(HOLZER_TIP)
        self.holzer_curve_box.toggled.connect(self._draw_holzer)
        self.holzer = plot("Left over", None, "Frequency", "Hz", height=150)
        self.holzer.setToolTip(HOLZER_TIP)
        self.holzer_curve = pg.PlotDataItem()
        self.holzer_points = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8)
        self.holzer_zero = pg.InfiniteLine(angle=0, pos=0.0)
        for item in (self.holzer_zero, self.holzer_curve, self.holzer_points):
            self.holzer.addItem(item)
        self.holzer_note = note_label()
        modes_tab = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(modes_tab)
        mv.addWidget(self.shapes, 2)
        mv.addWidget(self.mode_list)
        walk = FlowLayout()
        walk.add(self.holzer_hz, self.walk_button, self.holzer_curve_box)
        mv.addLayout(walk)
        mv.addWidget(self.holzer, 2)
        mv.addWidget(self.holzer_note)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(criticals_tab, "Criticals")
        self.tabs.addTab(modes_tab, "Modes")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 500))

        self.bindings.bind("preset", self.preset, choices=tuple(p.name for p in PRESETS))
        self.bindings.bind("motor", self.motor, choices=MOTOR_KINDS)
        self.bindings.bind("rpm", self.set_speed)
        self.bindings.bind("playback", self.speed)
        self.bindings.bind("tab", self.tabs)
        self.bindings.bind("theory", self.show_theory)
        self.bindings.changed.connect(self._on_field)
        for box, which in ((self.box_a, 0), (self.box_b, 1)):
            box.valueChanged.connect(self._on_box_a if which == 0 else self._on_box_b)
        self.element.currentIndexChanged.connect(self._on_element)
        self.order.currentIndexChanged.connect(self._on_order)
        self.amplitude.valueChanged.connect(self._on_amplitude)

        self.loop = FrameLoop(self, "Torsional", self._tick, self._runs, self._sim_t)
        self._apply(first)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> TorsionalTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        base = TorsionalTrial(element=self.element.currentIndex(), harmonic=max(self.order.currentIndex(), 0))
        state = self.bindings.read(base)
        own = next(p.train for p in PRESETS if p.name == state.preset)
        return dataclasses.replace(state, train=None if self.train == own else self.train)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(TorsionalTrial(**setup))

    def apply_trial(self, t: TorsionalTrial) -> None:
        """A setup: the train as it says, started and running."""
        self._apply(t)
        self.trials.show_note(t.note)
        self._run(True)

    def _apply(self, t: TorsionalTrial) -> None:
        self.bindings.write(t)
        self.train = t.drive_train()
        self._handled_at = None
        self._fill_lists(t.element, t.harmonic)
        self._start()

    # ------------------------------------------------------------- what the reader changes
    def _state(self) -> TorsionalTrial:
        return self.practice_state()

    def _on_field(self, field: str) -> None:
        if field in ("tab", "playback"):
            self._draw_tab()
            return
        if field == "theory":
            self._draw_criticals()
            return
        self._handled()
        state = self._state()
        if field == "rpm":
            self.live.set_speed(state.rpm)
            self._draw_all()
            return
        if field == "preset":
            self.train = next(p.train for p in PRESETS if p.name == state.preset)
            self._fill_lists(1, 0)
        self._start()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_picked(self, element: int) -> None:
        self.element.setCurrentIndex(element)

    def _on_element(self, _index: int) -> None:
        self._show_boxes()
        self.view.select(self.element.currentIndex())
        self.arcs.reset()
        self._draw_all()

    def _on_box_a(self, value: float) -> None:
        self._edit(0, value)

    def _on_box_b(self, value: float) -> None:
        self._edit(1, value)

    def _edit(self, which: int, value: float) -> None:
        self._handled()
        self._set_train(view.edited(self.train, self.element.currentIndex(), which, value))

    def _on_order(self, _index: int) -> None:
        self._show_amplitude()

    def _on_amplitude(self, value: float) -> None:
        if self.order.currentIndex() < 0:
            return
        self._handled()
        self._set_train(view.with_amplitude(self.train, self.order.currentIndex(), value))

    def _set_train(self, train: DriveTrain) -> None:
        """A change as it runs; a new shape starts again."""
        if train == self.train:
            return
        self.train = train
        if not self.live.set_train(train):
            self._start()
            return
        self._show_info()
        self._draw_all()

    def add_disc(self) -> None:
        i = self.element.currentIndex() // 2
        self._handled()
        self.train = self.train.inserted(i)
        self._fill_lists(2 * (i + 1), self.order.currentIndex())
        self._start()

    def remove_disc(self) -> None:
        i = self.element.currentIndex() // 2
        if not view.can_remove(self.train, i):
            return
        self._handled()
        self.train = self.train.removed(i)
        self._fill_lists(max(0, 2 * i - 2), 0)
        self._start()

    def _on_twisted(self, disc: int, drag: float) -> None:
        self._handled()
        self.live.hand(disc, view.hand_torque(self.live.motor.breakdown, drag))

    def _on_let_go(self) -> None:
        self.live.hand(self.live.sim.hand_disc, 0.0)
        self._draw_all()

    def clear_points(self) -> None:
        self.live.tracker.clear()
        self._draw_criticals()

    def walk(self) -> None:
        """Holzer's walk at the frequency in the box."""
        self.holzer_log.walk(self.train, self.holzer_hz.value())
        self._draw_holzer()

    # ------------------------------------------------------------- the lists and boxes
    def _fill_lists(self, element: int, harmonic: int) -> None:
        for w in (self.element, self.order):
            w.blockSignals(True)
        self.element.clear()
        self.element.addItems(view.element_names(self.train))
        self.element.setCurrentIndex(min(element, self.element.count() - 1))
        self.order.clear()
        self.order.addItems(view.order_names(self.train))
        self.order.setCurrentIndex(min(harmonic, self.order.count() - 1))
        for w in (self.element, self.order):
            w.blockSignals(False)
        self._show_boxes()
        self._show_amplitude()

    def _show_boxes(self) -> None:
        element = self.element.currentIndex()
        if element < 0:
            return
        for box, label, spec in zip(
            (self.box_a, self.box_b), (self.box_a_label, self.box_b_label), view.element_boxes(self.train, element)
        ):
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
        disc = element % 2 == 0
        self.add_button.setEnabled(disc and view.can_add(self.train))
        self.remove_button.setEnabled(disc and view.can_remove(self.train, element // 2))

    def _show_amplitude(self) -> None:
        exc = self.train.excitation
        k = self.order.currentIndex()
        on = exc is not None and k >= 0
        self.form.setRowVisible(self.amplitude, on)
        self.form.setRowVisible(self.order, on)
        if on:
            assert exc is not None, "checked"
            self.amplitude.blockSignals(True)
            self.amplitude.setValue(exc.harmonics[k][1])
            self.amplitude.blockSignals(False)

    # ------------------------------------------------------------- the run
    def _start(self) -> None:
        """From rest as the controls say (running if it was; held there if not)."""
        state = self._state()
        self.form.setRowVisible(self.set_speed, state.motor.name == "DRIVE")
        self.live.start(self.train, state.drive_motor(), state.load, state.rpm)
        self.view.set_train(self.train, self.element.currentIndex())
        self.twist.reset()
        self.arcs.reset()
        self._response = None
        self._show_info()
        self._draw_all()
        self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def reset(self) -> None:
        """From rest again, held there until started; the points kept."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        points = list(self.live.tracker.points)
        self._start()
        self.live.tracker.points.extend(points)
        self._draw_criticals()

    def frame_context(self) -> str:
        return f"{self.preset.currentText()}, {sig(self.live.sim.rpm, 4)} rpm"

    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        i = min(int(np.searchsorted(r.t[: r.size], t)), r.size - 1)
        row = r.y[i]
        self.view.draw(view.drawing(self.live, self.twist, row))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    def _picked_link(self) -> int:
        """The shaft the strip and the Criticals show: the picked one, or the picked disk's (its far one, the last
        disk's near one)."""
        element = max(self.element.currentIndex(), 0)
        return min(element // 2, self.train.n - 2) if element % 2 == 0 else element // 2

    def _picked_disc(self) -> int:
        """The disk the free-body diagram cuts free: the picked one, or the picked shaft's near one."""
        return max(self.element.currentIndex(), 0) // 2

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.forces.apply_theme()
        self.marks.apply_theme()
        self.strip_line.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.strip_high.setPen(pg.mkPen(c.mass[0], width=0.5))
        self.strip_low.setPen(pg.mkPen(c.mass[0], width=0.5))
        fill = pg.mkColor(c.mass[0])
        fill.setAlpha(70)
        self.strip_band.setBrush(pg.mkBrush(fill))
        self.band.setBrush(pg.mkBrush(*c.band_shade))
        for line in self.band.lines:
            line.setPen(pg.mkPen(None))
        self.now_line.setPen(pg.mkPen(c.strong, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.holzer_curve.setPen(pg.mkPen(c.mass[0], width=2))
        self.holzer_points.setSymbolBrush(pg.mkBrush(c.strong))
        self.holzer_points.setSymbolPen(pg.mkPen(None))
        self.holzer_zero.setPen(pg.mkPen(c.muted, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self._draw_all()

    def _show_info(self) -> None:
        ms = [m for m in modes(self.train) if m.freq_hz > 1e-6]
        text = ", ".join(f"{sig(m.freq_hz, 4)} Hz" for m in ms[:4])
        self.info.setText(f"Modes: {text}{', …' if len(ms) > 4 else ''}.")

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the train and its torques, the strip, the clock and the readout, and the Criticals tab's
        line and points."""
        self._frames += 1
        live = self.live
        self.view.draw(view.drawing(live, self.twist))
        self.forces.show(view.free_body(live, self._picked_disc(), self.arcs))
        self._draw_strip()
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        if not frame or self._frames % TEXT_EVERY == 0:
            self.readout.setText(view.readout(live, self._picked_link()))
        if tab and self.tabs.currentIndex() == TAB_CRITICALS:
            self.now_line.setPos(live.sim.rpm)
            if not frame or self._frames % TEXT_EVERY == 0:
                self._draw_traced()

    def _draw_strip(self) -> None:
        sv = view.strip(self.live, self._picked_link(), STRIP_SECONDS)
        k = thin(sv.t.size, STRIP_POINTS)
        self.strip_high.setData(sv.t[k], sv.high[k])
        self.strip_low.setData(sv.t[k], sv.low[k])
        self.strip_line.setData(sv.t[k], 0.5 * (sv.high[k] + sv.low[k]))  # the band's middle: no aliasing
        end = max(float(sv.t[-1]) if sv.t.size else 0.0, STRIP_SECONDS)
        self.strip.setXRange(end - STRIP_SECONDS, end, padding=0)
        self.marks.draw(self.live.edits, end - STRIP_SECONDS)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_CRITICALS:
            self._draw_criticals()
        elif i == TAB_MODES:
            self._draw_modes()
            self._draw_holzer()

    def _top_rpm(self) -> float:
        return self._state().top_rpm()

    def _draw_criticals(self) -> None:
        c = colors
        plot_item = self.interference.getPlotItem()
        for item in self.theory_items:
            self.interference.removeItem(item)
        self.theory_items = []
        top = self._top_rpm()
        running = self._state().running_rpm()
        self.band.setRegion((running * (1 - MARGIN / 100), running * (1 + MARGIN / 100)))
        cv = view.criticals(self.live, self._picked_link(), top, self.show_theory.isChecked())
        if cv.theory is not None:
            for j, hz in enumerate(cv.theory.modes_hz):
                if 0 < hz <= cv.top_hz:
                    line = pg.InfiniteLine(angle=0, pos=hz, pen=pg.mkPen(c.mode[j % len(c.mode)], width=1.5))
                    self.interference.addItem(line)
                    self.theory_items.append(line)
            for _label, order in cv.theory.lines:
                item = pg.PlotDataItem(
                    [0.0, top],
                    [0.0, order * top / 60.0],
                    pen=pg.mkPen(c.muted, width=1, style=QtCore.Qt.PenStyle.DashLine),
                )
                self.interference.addItem(item)
                self.theory_items.append(item)
            at = [(r, h) for r, h, _ in cv.theory.crossings if h <= cv.top_hz]
            cross = pg.PlotDataItem(
                [r for r, _ in at],
                [h for _, h in at],
                pen=None,
                symbol="x",
                symbolSize=10,
                symbolPen=pg.mkPen(c.strong, width=2),
            )
            self.interference.addItem(cross)
            self.theory_items.append(cross)
        plot_item.setXRange(0.0, top, padding=0.02)
        plot_item.setYRange(0.0, cv.top_hz, padding=0.02)
        self._draw_traced()

    def _draw_traced(self) -> None:
        c = colors
        link = self._picked_link()
        traces = view.traces(self.live, link)
        while len(self.traced) < len(traces):
            k = len(self.traced)
            item = pg.ScatterPlotItem(name=traces[k].label)
            self.interference.addItem(item)
            self.traced.append(item)
            points = pg.PlotDataItem(pen=None, symbol="o", symbolSize=5, name=None)
            curve = pg.PlotDataItem()
            self.response.addItem(curve)
            self.response.addItem(points)
            self.response_points.append(points)
            self.response_curves.append(curve)
        top = max((float(tr.swing.max()) for tr in traces if tr.swing.size), default=0.0)
        for k, item in enumerate(self.traced):
            if k >= len(traces) or not traces[k].rpm.size:
                item.setData([], [])
                self.response_points[k].setData([], [])
                continue
            tr = traces[k]
            color = c.mass[k % len(c.mass)]
            sizes = 2.0 + 9.0 * np.sqrt(tr.swing / top) if top > 0 else 2.0
            item.setData(tr.rpm, tr.hz, size=sizes, brush=pg.mkBrush(color), pen=pg.mkPen(None))
            keep = tr.swing > 0
            self.response_points[k].setData(tr.rpm[keep], tr.swing[keep])
            self.response_points[k].setSymbolBrush(pg.mkBrush(color))
            self.response_points[k].setSymbolPen(pg.mkPen(None))
        self._draw_response(traces)
        n = sum(tr.rpm.size for tr in traces)
        self.criticals_note.setText(
            f"{n} point{'s' if n != 1 else ''} measured in the {self.train.links[link].name.lower()}: run up, coast "
            "down or dwell to add more. Each point is an order's swing where it ran."
        )

    def _draw_response(self, traces) -> None:
        c = colors
        if not self.show_theory.isChecked():
            for curve in self.response_curves:
                curve.setData([], [])
            return
        key = (self.train, self.live.motor, self.live.sim.load, round(self.live.sim.set_rpm, 3))
        if self._response is None or self._response[0] != key:
            rpm = np.linspace(self._top_rpm() / RESPONSE_SPEEDS, self._top_rpm(), RESPONSE_SPEEDS)
            self._response = (key, rpm, view.steady_response(self.live.sim, rpm))
        _, rpm, steady = self._response
        rv = view.response(self.live, self._picked_link(), rpm, steady)
        for k, curve in enumerate(self.response_curves):
            if k < rv.theory.shape[0]:
                y = rv.theory[k]
                keep = y > 0
                curve.setData(rv.rpm[keep], y[keep])
                curve.setPen(pg.mkPen(c.mass[k % len(c.mass)], width=1.5))
            else:
                curve.setData([], [])

    def _draw_modes(self) -> None:
        c = colors
        self.shapes.clear()
        shapes = view.mode_shapes(self.train)
        x = np.arange(1, self.train.n + 1)
        lines = []
        for j, ms in enumerate(s for s in shapes if s.hz > 1e-6):
            if j >= 6:
                break
            self.shapes.plot(
                x,
                ms.shape,
                pen=pg.mkPen(c.mode[j % len(c.mode)], width=2),
                symbol="o",
                symbolSize=6,
                symbolBrush=pg.mkBrush(c.mode[j % len(c.mode)]),
                name=f"{sig(ms.hz, 4)} Hz",
            )
            rigid = (
                f", {sig(ms.rigid_hz, 4)} Hz with the gears rigid"
                if ms.rigid_hz is not None
                else (", gone with the gears rigid" if self.train.meshes else "")
            )
            lines.append(f"{sig(ms.hz, 4)} Hz, ζ = {sig(ms.zeta, 2)}{rigid}")
        self.shapes.addItem(pg.InfiniteLine(angle=0, pos=0.0, pen=pg.mkPen(c.muted, width=1)))
        self.mode_list.setText("The modes: " + "; ".join(lines) + "." if lines else "")

    def _draw_holzer(self) -> None:
        ms = [m.freq_hz for m in modes(self.train) if m.freq_hz > 1e-6]
        shown = [f for f in ms if f <= max(ms[0], 1.0) * 6.0] if ms else []
        top = HOLZER_TOP * (shown[-1] if shown else 100.0)
        hv = view.holzer_view(self.train, self.holzer_log, top, self.holzer_curve_box.isChecked())
        self.holzer_curve.setData(hv.hz, np.clip(hv.share, -2.0, 2.0))
        points = [p for p in hv.points if p.hz <= top]
        self.holzer_points.setData([p.hz for p in points], [float(np.clip(p.share, -2.0, 2.0)) for p in points])
        self.holzer.getPlotItem().setXRange(0.0, top, padding=0.02)
        self.holzer.getPlotItem().setYRange(-2.0, 2.0, padding=0.02)
        if hv.points:
            p = hv.points[-1]
            self.holzer_note.setText(
                f"At {sig(p.hz, 4)} Hz, {sig(p.share, 3)} of the train's J ω² is left over past the last disk: "
                + ("about zero, a mode." if abs(p.share) < 0.01 else "not a mode yet; try another frequency.")
            )
        else:
            self.holzer_note.setText(
                "Walk the train at a frequency: what's left over past the last disk is zero at a natural frequency."
            )
