"""Jeffcott rotor page (#478 Phase 5, live): a disk on a spinning shaft, run up through its critical speed, pushed
and tapped by hand, changed as it runs and balanced; why a spinning shaft has critical speeds, what unbalance does
through them, and how to balance it.

Left: the rotor (a preset; the speed it heads for; the part picked, the disk, the shaft or a bearing, and its
boxes), then the Things to try. Center: the rotor whirling in 3D (`jeffcott_view.JeffcottView`: press the disk and
drag to push it; press a bearing or the shaft to pick it) beside the disk cut free, seen end on
(`free_body_view.FreeBodyView`), the run with its Tap, the disk's whirl against time with each change marked, and
what it's doing now. Right: Response (the Bode plot built from the run, a revolution a point, or the polar plot;
the steady response and the criticals asked for), Campbell (built by tapping at speeds; the branches asked for),
Balancing (readings, trial weights and the correction, in one plane or two) and the Theory.

The model is `view_models/live_rotor.LiveRotor` (core/rotor_simulator.py's RotorSimulator), stepped as it runs;
each panel is `view_models/jeffcott.py`'s. m, a/L, U, the shaft and the bearings change it as it runs (the disk's
momentum kept); the speed ramps to the one set; another preset starts it again, held until Start. The trials,
problems and notes are `course/jeffcott_trials.py`'s.

Working on it: `tests/test_jeffcott_page.py` drives it (a trial, a live change, the hand, a tap, balancing);
`tests/test_live_rotor.py` the model and the panels.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.rotor import PlaneWeight, RotorSystem
from ..core.stepping import Budget
from ..course.jeffcott_trials import NOTES_HTML as NOTES_HTML
from ..course.jeffcott_trials import (
    PLAYBACK,
    PRESETS,
    TAB_BALANCING,
    TAB_CAMPBELL,
    TAB_RESPONSE,
    TWO_PLANES,
    JeffcottTrial,
)
from ..course.jeffcott_trials import PROBLEMS as PROBLEMS
from ..course.jeffcott_trials import TRIALS as TRIALS
from ..course.style import colors
from ..view_models import jeffcott as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_rotor import LiveRotor
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .jeffcott_view import JeffcottView
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

PRACTICE_SETUP = JeffcottTrial  # what a practice problem's setup and the page's practice_state are

STRIP_SECONDS = 5.0
STRIP_POINTS = 2500
TEXT_EVERY = 6  # frames between the readout's and the Bode plot's rewrites
STATION_NAMES = ("Bearing A", "Disk", "Midspan", "Bearing B")
PROBES = ("x", "y")
PROBE_NAMES = ("x, sideways", "y, up and down")
PLANES = (1, 2)
PLANE_NAMES = ("One plane, the disk", "Two planes, near the bearings")

TIPS = {
    "preset": "<p>A rotor: the classic Jeffcott rotor, a disk at the middle of a slender shaft; the disk off "
    "center, where it tilts as it whirls; supports stiffer one way than the other; a large disk overhung past a "
    "bearing; a long shaft as heavy as its disk. Changing it starts again, held until Start.</p>",
    "speed": "<p>The speed the rotor heads for, at 200 rpm a second. Change it as it runs to run up, dwell or "
    "coast down.</p>",
    "element": "<p>The part to change: the disk, the shaft or a bearing. Or press it in the drawing.</p>",
    "tap": "<p>Hit the disk sharply, a little off center: it rings at its whirl frequencies, forward and "
    "backward, its tilting ones too. Held at one speed for a second, the ring lands its frequencies on the "
    "Campbell tab.</p>",
    "station": "<p>Where the probe reads the shaft: at a bearing, the disk or midspan.</p>",
    "probe": "<p>Which way the probe reads: sideways (x) or up and down (y). A probe reads the 1X's projection on "
    "its axis; on round supports the two read the same size, 90° apart.</p>",
    "theory": "<p>Draw what the model predicts: on the Response tab the steady 1X response and the critical "
    "speeds; on the Campbell tab the whirl modes' frequencies against speed (forward solid, backward dashed) and "
    "where the 1X line meets them.</p>",
    "polar": "<p>Show the 1X as a polar plot: each revolution's vector, its length the amplitude and its angle "
    "the phase, a loop through each critical.</p>",
    "clear": "<p>Forget the measured points.</p>",
    "planes": "<p>Balance in one plane (the disk's, read at the disk), or in two planes near the bearings, read "
    "at both bearings: a skewed disk's couple needs two.</p>",
    "weight": "<p>The trial weight: its mass times its radius (g·mm), and where it goes, in degrees from the "
    "keyphasor mark the way the shaft turns.</p>",
    "read": "<p>Read the probes now: the 1X averaged over the last 10 revolutions, at a steady speed.</p>",
    "stick": "<p>Stick the trial weight on in the plane picked, as it runs: any trial weight in another plane "
    "comes off.</p>",
    "correct": "<p>Take the trial weights off and put the correction the readings call for on.</p>",
    "again": "<p>Forget the readings and take every weight back off, to the rotor as found.</p>",
}
BODE_TIP = (
    "<p>The 1X at the picked station and probe against speed, a revolution a point as it runs: its amplitude, and "
    "its phase, the angle the vibration peaks at measured from the keyphasor mark (a lag is negative). Points on "
    "a rotor since changed are paler. <i>Show the theory</i> adds the steady response and the critical speeds.</p>"
)
POLAR_TIP = (
    "<p>The 1X as a vector each revolution: amplitude out from the center, phase round it. A run through a "
    "critical draws a loop, its widest point at the critical.</p>"
)
CAMPBELL_TIP = (
    "<p>The Campbell diagram, built by hand: tap the disk at a steady speed and, a second later, what it rang at "
    "lands here, forward whirls filled and backward ones hollow, larger the stronger. The dashed line is 1X, where "
    "the unbalance drives it; the vertical line the speed now. <i>Show the theory</i> adds the whirl modes' "
    "branches and where 1X meets them: the critical speeds.</p>"
)
STRIP_TIP = (
    "<p>The disk's whirl as a probe reads it, sideways (x) and up and down (y), each change marked. The two are "
    "90° apart on round supports: the disk circles.</p>"
)
FORCES_TIP = (
    "<p>The disk cut free, seen end on, the shaft turning counterclockwise: the unbalance's pull, out through the "
    "heavy spot (the dot), the shaft's spring, pulling the disk back toward the bearings' axis (the small circle), "
    "any damping and your push. They add up to m a. Through a critical the shaft's pull swings round from behind "
    "the heavy spot to opposite it.</p>"
)


class JeffcottPage(QtWidgets.QWidget, LivePage):
    """The rotor's controls on the left, the whirling rotor and its forces in the center, the tabs on the right."""

    STEP = 0.02
    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self._loaded: JeffcottTrial = first  # the setup the rotor came from (its hidden unbalance, its fields)
        self.system: RotorSystem = first.system()
        self.live = LiveRotor(self.system, 0.0)
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self.log = view.BalanceLog()
        self._handled_at: float | None = None
        self._frames = 0
        self._budget = Budget()
        # Each plot's theory, kept with what it was worked out for (the rotor, the station and probe, the speeds).
        self._response_theory: tuple[object, view.ResponseView] | None = None
        self._campbell_theory: tuple[object, view.CampbellView] | None = None
        self._rings_drawn: tuple[int, bool] = (-1, False)  # the rings landed and whether one rang, when drawn
        self.bindings = Bindings(JeffcottTrial, self)

        # --- left: the rotor, then the Things to try
        form = Form("Rotor")
        self.form = form.form
        self.preset = combo(PRESETS, TIPS["preset"])
        form.add("Rotor:", self.preset, TIPS["preset"])
        self.set_speed = form.number("Speed:", 0.0, 20000.0, 1000.0, 0, " rpm", TIPS["speed"])
        self.element = combo(list(view.ELEMENTS), TIPS["element"])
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
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the rotor, "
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

        # --- right: Response, Campbell, Balancing, Theory
        self.station = combo(STATION_NAMES, TIPS["station"])
        self.station.setAccessibleName("Station")
        self.probe = combo(PROBE_NAMES, TIPS["probe"])
        self.probe.setAccessibleName("Probe")
        for pick in (self.station, self.probe):
            pick.setMinimumContentsLength(9)  # in a flow layout: not shrunk to nothing
        self.show_theory = QtWidgets.QCheckBox("Show the theory")
        self.show_theory.setToolTip(TIPS["theory"])
        self.show_polar = QtWidgets.QCheckBox("Polar")
        self.show_polar.setToolTip(TIPS["polar"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip(TIPS["clear"])
        self.clear_button.clicked.connect(self.clear_points)
        self.amplitude = plot("Amplitude", "µm", "Speed", "rpm", height=170)
        self.amplitude.setToolTip(BODE_TIP)
        self.phase = plot("Phase", "°", "Speed", "rpm", height=130)
        self.phase.setToolTip(BODE_TIP)
        self.phase.setXLink(self.amplitude)
        self.polar = plot("Vertical", "µm", "Horizontal", "µm", height=260)
        self.polar.setToolTip(POLAR_TIP)
        self.polar.setAspectLocked(True)
        self.bode_points: list[tuple[pg.PlotDataItem, ...]] = []
        self.bode_theory = (pg.PlotDataItem(), pg.PlotDataItem(), pg.PlotDataItem())
        for plot_widget, item in zip((self.amplitude, self.phase, self.polar), self.bode_theory):
            plot_widget.addItem(item)
        self.critical_lines: list[pg.InfiniteLine] = []
        self.response_note = note_label()
        response_tab = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(response_tab)
        top = FlowLayout()
        top.add(self.station, self.probe, self.show_theory, self.show_polar, self.clear_button)
        rv.addLayout(top)
        rv.addWidget(self.amplitude, 3)
        rv.addWidget(self.phase, 2)
        rv.addWidget(self.polar, 3)
        rv.addWidget(self.response_note)

        self.campbell_theory = QtWidgets.QCheckBox("Show the theory")
        self.campbell_theory.setToolTip(TIPS["theory"])
        self.campbell_theory.toggled.connect(self.show_theory.setChecked)
        self.show_theory.toggled.connect(self.campbell_theory.setChecked)
        self.clear_rings_button = QtWidgets.QPushButton("Clear points")
        self.clear_rings_button.setToolTip(TIPS["clear"])
        self.clear_rings_button.clicked.connect(self.clear_rings)
        self.campbell = plot("Whirl frequency", "Hz", "Speed", "rpm", height=300)
        self.campbell.setToolTip(CAMPBELL_TIP)
        self.one_x = pg.PlotDataItem()
        self.now_line = pg.InfiniteLine(angle=90)
        self.ring_points = pg.ScatterPlotItem()
        self.branches: list[pg.PlotDataItem] = []
        self.crossings = pg.PlotDataItem(pen=None, symbol="x", symbolSize=10)
        for item in (self.one_x, self.ring_points, self.crossings):
            self.campbell.addItem(item)
        self.campbell.addItem(self.now_line, ignoreBounds=True)
        self.campbell_note = note_label()
        campbell_tab = QtWidgets.QWidget()
        cbv = QtWidgets.QVBoxLayout(campbell_tab)
        ctop = FlowLayout()
        ctop.add(self.campbell_theory, self.clear_rings_button)
        cbv.addLayout(ctop)
        cbv.addWidget(self.campbell, 1)
        cbv.addWidget(self.campbell_note)

        balance = Form("Balancing")
        self.balance_form = balance.form
        self.planes = combo(PLANE_NAMES, TIPS["planes"])
        balance.add("Planes:", self.planes, TIPS["planes"])
        self.trial_weight = balance.number("Trial weight:", 0.0, 1e4, 20.0, 1, " g·mm", TIPS["weight"])
        self.trial_angle = balance.number("At:", 0.0, 359.0, 0.0, 0, "° from the mark", TIPS["weight"])
        self.trial_angle.setWrapping(True)
        self.trial_plane = combo(["Plane 1, near A", "Plane 2, near B"], TIPS["stick"])
        balance.add("In:", self.trial_plane, TIPS["stick"])
        self.read_button = QtWidgets.QPushButton("Read it")
        self.read_button.setToolTip(TIPS["read"])
        self.read_button.clicked.connect(self.read_balance)
        self.stick_button = QtWidgets.QPushButton("Stick it on")
        self.stick_button.setToolTip(TIPS["stick"])
        self.stick_button.clicked.connect(self.stick_weight)
        self.correct_button = QtWidgets.QPushButton("Put the correction on")
        self.correct_button.setToolTip(TIPS["correct"])
        self.correct_button.clicked.connect(self.put_correction)
        self.again_button = QtWidgets.QPushButton("Start over")
        self.again_button.setToolTip(TIPS["again"])
        self.again_button.clicked.connect(self.start_over)
        actions = FlowLayout()
        actions.add(self.read_button, self.stick_button, self.correct_button, self.again_button)
        balance.row(actions)
        self.balance_table = note_label()
        self.balance_status = note_label()
        self.balance_note = note_label()
        balancing_tab = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(balancing_tab)
        bv.addWidget(balance)
        bv.addWidget(self.balance_table)
        bv.addWidget(self.balance_status)
        bv.addWidget(self.balance_note)
        bv.addStretch(1)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(response_tab, "Response")
        self.tabs.addTab(campbell_tab, "Campbell")
        self.tabs.addTab(balancing_tab, "Balancing")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 500))

        self.bindings.bind("preset", self.preset, choices=PRESETS)
        self.bindings.bind("target_rpm", self.set_speed)
        self.bindings.bind("element", self.element)
        self.bindings.bind("station", self.station)
        self.bindings.bind("direction", self.probe, choices=PROBES)
        self.bindings.bind("theory", self.show_theory)
        self.bindings.bind("polar", self.show_polar)
        self.bindings.bind("planes", self.planes, choices=PLANES)
        self.bindings.bind("playback", self.speed)
        self.bindings.bind("tab", self.tabs)
        self.bindings.changed.connect(self._on_field)
        for box in self.boxes:
            box.valueChanged.connect(self._on_box)

        self.loop = FrameLoop(self, "Jeffcott", self._tick, self._runs, self._sim_t)
        self._apply(first)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    @property
    def hidden(self) -> bool:
        """The unbalance hidden, for balancing blind: a trial set where it is."""
        return self._loaded.unbalance_angle is not None

    def practice_state(self) -> JeffcottTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        state = self.bindings.read(dataclasses.replace(self._loaded, name="", note="", predict=None, rotor=None))
        own = state.system()
        return dataclasses.replace(state, rotor=None if self.system == own else self.system)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(JeffcottTrial(**setup))

    def apply_trial(self, t: JeffcottTrial) -> None:
        """A setup: the rotor as it says, started and running."""
        self._apply(t)
        self.trials.show_note(t.note)
        self._run(True)

    def _apply(self, t: JeffcottTrial) -> None:
        self._loaded = t
        self.bindings.write(dataclasses.replace(t, target_rpm=t.running_rpm()))
        self.system = t.system()
        self._handled_at = None
        self.log = self._new_log(t.planes)
        self._show_boxes()
        self._start()

    def _state(self) -> JeffcottTrial:
        return self.practice_state()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in ("tab", "playback", "station", "direction", "theory", "polar"):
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
        if field == "planes":
            self.log = self._new_log(state.planes)
            self._draw_balancing()
            return
        if field == "preset":
            fresh = JeffcottTrial(preset=state.preset)
            keep = {f: getattr(state, f) for f in ("element", "station", "direction", "tab", "theory", "polar")}
            self._loaded = dataclasses.replace(fresh, **keep, playback=state.playback)
            self.bindings.write(dataclasses.replace(self._loaded, target_rpm=fresh.running_rpm()))
            self.system = fresh.system()
            self.log = self._new_log(self._loaded.planes)
            self._show_boxes()
            self._start()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_picked(self, element: int) -> None:
        self.element.setCurrentIndex(element)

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
        self._show_info()
        self._draw_all()

    def _on_pushed(self, dx: float, dy: float) -> None:
        self._handled()
        self.live.hand(view.hand_force(self.system, complex(dx, dy)))

    def _on_let_go(self) -> None:
        self.live.hand(0j)
        self._draw_all()

    def _held(self) -> bool:
        return self.view.held

    def tap(self) -> None:
        self._handled()
        self.live.tap()

    def clear_points(self) -> None:
        self.live.clear_sweeps()
        self._draw_response()

    def clear_rings(self) -> None:
        self.live.clear_rings()
        self._draw_campbell()

    # ------------------------------------------------------------- balancing
    def _new_log(self, planes: int) -> view.BalanceLog:
        if planes == 1:
            return view.BalanceLog()
        return view.BalanceLog(tuple(z * self.system.length for z in TWO_PLANES), ((0, "x"), (3, "x")))

    def read_balance(self) -> None:
        self._handled()
        missed = self.log.measure(self.live) is None
        self.balance_status.setText("Not yet: hold a steady speed for 10 revolutions, then read it." if missed else "")
        self._draw_balancing()

    def stick_weight(self) -> None:
        """The trial weight on in the plane picked, any other trial weight off."""
        self._handled()
        found = self.log.runs[0].weights if self.log.runs else self.log.weights(self.system)
        plane = self.trial_plane.currentIndex() if len(self.log.planes) > 1 else 0
        w = self.trial_weight.value() * 1e-6 * complex(math.cos(math.radians(self.trial_angle.value())),
                                                       math.sin(math.radians(self.trial_angle.value())))  # fmt: skip
        add = tuple(w if i == plane else 0j for i in range(len(self.log.planes)))
        self._set_system(self._with_planes(found, add))

    def _with_planes(self, found: tuple[complex, ...], add: tuple[complex, ...]) -> RotorSystem:
        """The rotor with each of the log's planes holding what it held as found and `add`."""
        s = self.system
        planes = self.log.planes
        weights = [] if None in planes else list(s.weights)
        plane_weights = [p for p in s.plane_weights if all(z is None or abs(p.z - z) > 1e-9 for z in planes)]
        for z, w0, w in zip(planes, found, add):
            if not w0 + w:
                continue
            if z is None:
                weights.append(w0 + w)
            else:
                plane_weights.append(PlaneWeight(z, w0 + w))
        return s.with_(weights=tuple(weights), plane_weights=tuple(plane_weights))

    def put_correction(self) -> None:
        add = self.log.correction()
        if add is None:
            return
        self._handled()
        self._set_system(view.corrected(self.system, self.log, add))
        self.balance_status.setText("The correction is on: read it again.")

    def start_over(self) -> None:
        found = self.log.runs[0].weights if self.log.runs else self.log.weights(self.system)
        self._set_system(self._with_planes(found, tuple(0j for _ in found)))
        self.log = self._new_log(len(self.log.planes))
        self.balance_status.setText("")
        self._draw_balancing()

    # ------------------------------------------------------------- the boxes
    def _show_boxes(self) -> None:
        element = max(self.element.currentIndex(), 0)
        specs = view.element_boxes(self.system, element, self.hidden)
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

    # ------------------------------------------------------------- the run
    def _start(self) -> None:
        """From rest as the controls say (running if it was; held there if not)."""
        state = self._state()
        self.live.set_ramp(state.ramp)
        self.live.start(self.system, 0.0)
        self.live.set_speed(state.running_rpm())
        self.view.set_system(self.system)
        self.view.show_heavy = not self.hidden
        self.arrows.reset()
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
        sweeps, rings = list(self.live.sweeps), list(self.live.rings)
        self._start()
        self.live.sweeps[:0] = sweeps
        self.live.rings[:0] = rings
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
        self.now_line.setPen(pg.mkPen(c.strong, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.one_x.setPen(pg.mkPen(c.muted, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.crossings.setSymbolPen(pg.mkPen(c.strong, width=2))
        for item in self.bode_theory:
            item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self._response_theory = self._campbell_theory = None
        self._draw_all()

    def _show_info(self) -> None:
        text = ", ".join(f"{sig(f, 3)} Hz" for f in view.rest_hz(self.system))
        self.info.setText(f"At rest it rings at {text}.")

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_body(self, at: float | None = None) -> None:
        b = view.body(self.live, at)
        self.view.update_state(b.q, b.phase, list(b.trails), b.peak)
        self.forces.show(view.free_body(self.live, self.arrows, at, self.hidden))

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the rotor and its forces, the strip, the clock and the readout, and the tab showing's
        points."""
        self._frames += 1
        self._draw_body()
        self._draw_strip()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        every = not frame or self._frames % TEXT_EVERY == 0
        if every:
            self.readout.setText(view.readout(self.live, self.hidden))
        if not tab:
            return
        i = self.tabs.currentIndex()
        if i == TAB_RESPONSE and every:
            self._draw_response()
        elif i == TAB_CAMPBELL:
            self.now_line.setPos(self.live.rpm)
            if (len(self.live.rings), self.live.ringing) != self._rings_drawn:
                self._draw_campbell()

    def _draw_strip(self) -> None:
        sv = view.strip(self.live, STRIP_SECONDS)
        k = thin(sv.t.size, STRIP_POINTS)
        self.strip_x.setData(sv.t[k], sv.x[k])
        self.strip_y.setData(sv.t[k], sv.y[k])
        end = max(float(sv.t[-1]) if sv.t.size else 0.0, STRIP_SECONDS)
        self.strip.setXRange(end - STRIP_SECONDS, end, padding=0)
        self.marks.draw(self.live.edits, end - STRIP_SECONDS)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_RESPONSE:
            self._draw_response()
        elif i == TAB_CAMPBELL:
            self._draw_campbell()
        elif i == TAB_BALANCING:
            self._draw_balancing()

    def _top_rpm(self) -> float:
        return self._state().top()

    def _draw_response(self) -> None:
        c = colors
        polar = self.show_polar.isChecked()
        for w in (self.amplitude, self.phase):
            w.setVisible(not polar)
        self.polar.setVisible(polar)
        top = self._top_rpm()
        station, direction = self.station.currentIndex(), PROBES[self.probe.currentIndex()]
        theory_on = self.show_theory.isChecked()
        key = (self.system, station, direction, top)
        fresh = theory_on and (self._response_theory is None or self._response_theory[0] != key)
        rv = view.response(self.live, station, direction, top, fresh)
        if fresh:
            self._response_theory = (key, rv)
        known = self._response_theory[1] if theory_on and self._response_theory is not None else None
        theory_rpm = known.theory_rpm if known is not None else np.empty(0)
        theory = known.theory if known is not None else np.empty(0, dtype=complex)
        crit = known.criticals if known is not None else ()
        while len(self.bode_points) < len(rv.traces):
            items = tuple(pg.PlotDataItem(pen=None, symbol="o", symbolSize=4) for _ in range(3))
            for w, item in zip((self.amplitude, self.phase, self.polar), items):
                w.addItem(item)
            self.bode_points.append(items)
        for k, items in enumerate(self.bode_points):
            if k >= len(rv.traces):
                for item in items:
                    item.setData([], [])
                continue
            tr = rv.traces[k]
            color = pg.mkColor(c.muted if tr.stale else c.mass[0])
            amp, ph = rv.amplitude(tr.vector), rv.phase(tr.vector)
            items[0].setData(tr.rpm, amp)
            items[1].setData(tr.rpm, ph)
            items[2].setData(tr.vector.real * 1e6, tr.vector.imag * 1e6)
            for item in items:
                item.setSymbolBrush(pg.mkBrush(color))
                item.setSymbolPen(pg.mkPen(None))
        if theory_on and np.size(theory):
            self.bode_theory[0].setData(theory_rpm, rv.amplitude(theory))
            self.bode_theory[1].setData(theory_rpm, rv.phase(theory))
            self.bode_theory[2].setData(theory.real * 1e6, theory.imag * 1e6)
        else:
            for item in self.bode_theory:
                item.setData([], [])
        for line in self.critical_lines:
            self.amplitude.removeItem(line)
        self.critical_lines = []
        for r in crit:
            line = pg.InfiniteLine(angle=90, pos=r, pen=pg.mkPen(c.strong, width=1, style=QtCore.Qt.PenStyle.DotLine))
            self.amplitude.addItem(line, ignoreBounds=True)
            self.critical_lines.append(line)
        self.amplitude.getPlotItem().setXRange(0.0, top, padding=0.02)
        n = sum(tr.rpm.size for tr in rv.traces)
        self.response_note.setText(
            f"{n} revolution{'s' if n != 1 else ''} measured at the {STATION_NAMES[station].lower()}: run up, coast "
            "down or dwell to add more."
        )

    def _draw_campbell(self) -> None:
        c = colors
        top = self._top_rpm()
        theory_on = self.show_theory.isChecked()
        key = (self.system, top)
        fresh = theory_on and (self._campbell_theory is None or self._campbell_theory[0] != key)
        cv = view.campbell(self.live, top, fresh)
        if fresh:
            self._campbell_theory = (key, cv)
        self._rings_drawn = (len(self.live.rings), self.live.ringing)
        theory_view = self._campbell_theory[1] if theory_on and self._campbell_theory is not None else cv
        self.one_x.setData([0.0, top], [0.0, top / 60.0])
        brushes = [pg.mkBrush(c.mass[0]) if f else pg.mkBrush(None) for f in cv.forward]
        pens = [pg.mkPen(c.mass[0] if f else c.mass[1], width=1.5) for f in cv.forward]
        sizes = 5.0 + 7.0 * np.sqrt(cv.size)
        self.ring_points.setData(cv.rpm, cv.hz, size=sizes, brush=brushes, pen=pens)
        for item in self.branches:
            self.campbell.removeItem(item)
        self.branches = []
        hz_top = top / 60.0 * 1.2
        if theory_on and theory_view.branches_rpm.size:
            for j in range(theory_view.branches_hz.shape[1]):
                f = theory_view.branches_hz[:, j]
                fwd = theory_view.branches_forward[:, j]
                for keep, color, style in (
                    (fwd, c.mass[0], QtCore.Qt.PenStyle.SolidLine),
                    (~fwd, c.mass[1], QtCore.Qt.PenStyle.DashLine),
                ):
                    y = np.where(keep, f, np.nan)
                    item = pg.PlotDataItem(theory_view.branches_rpm, y, connect="finite",
                                           pen=pg.mkPen(color, width=1.5, style=style))  # fmt: skip
                    self.campbell.addItem(item)
                    self.branches.append(item)
            self.crossings.setData(list(theory_view.criticals), [r / 60.0 for r in theory_view.criticals])
        else:
            self.crossings.setData([], [])
        if cv.hz.size:
            hz_top = max(hz_top, float(cv.hz.max()) * 1.1)
        self.campbell.getPlotItem().setXRange(0.0, top, padding=0.02)
        self.campbell.getPlotItem().setYRange(0.0, hz_top, padding=0.02)
        n = cv.rpm.size
        if self.live.ringing:
            self.campbell_note.setText("It's ringing: hold the speed a second and what it rings at lands here.")
            return
        self.campbell_note.setText(
            f"{n} frequenc{'ies' if n != 1 else 'y'} landed. Tap the disk at a steady speed: a second later what it "
            "rang at lands at that speed."
            if n
            else "Tap the disk at a steady speed: a second later what it rang at lands at that speed."
        )

    def _draw_balancing(self) -> None:
        self.balance_form.setRowVisible(self.trial_plane, len(self.log.planes) > 1)
        bv = view.balancing(self.log)
        rows = "".join(
            f"<tr><td>{r.label}</td><td>{r.weights}</td><td>{r.rpm}</td><td>{r.readings}</td></tr>" for r in bv.rows
        )
        head = "<tr><th>Run</th><th>Weights</th><th>Speed</th><th>Reading</th></tr>"
        self.balance_table.setText(f"<table cellspacing='4'>{head}{rows}</table>" if rows else "")
        self.correct_button.setEnabled(bv.add is not None)
        self.balance_note.setText(bv.influence + (" " + bv.correction if bv.correction else ""))
