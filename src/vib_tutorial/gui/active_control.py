"""Active control page (#478 Phase 5): the chain running live with a feedback loop on it, tapped, driven or shaken by
the floor, its gain, sensor, actuator and lag changed as it runs.

Self-excited vibration showed a force in phase with the velocity feeding the motion; here the reader makes that
force and chooses its sign. The chain is the Simulation page's, followed when it changes there; on this page it
runs live with its loop (`view_models/live_control.LiveControl`), m, k and c changed as it runs on its handles and
in the boxes (this page's copy only). Left: the loop (where it measures and pushes, what it feeds back, the gain,
the lags, the actuator's limit, on or off), the disturbance (a tap, a sine on a mass, the floor), the picked
element, then the Things to try (their predictions asked once the reader has handled it) and the spec. Center: the
chain, its sensor (the diamond above a mass) and actuator (the triangle under one, its push the arrow), the
absorber; the run's controls and Tap; the watched mass's and the sensor's displacements and the actuator's push;
the actuator's mass's free body; the readout. Right: Damping (each tap's poles landed against the gain, each mode's
exact ζ beside them), Root locus (the poles at the gain set, the gains visited, the whole locus; drag a pole along
it), Response (the receptance or the transmissibility by dwelling or sweeping, against the exact curves) and the
Theory.

What the page shows is `view_models/active_control.py`'s and `live_control.py`'s; its trials, problems, tips and
notes are `course/active_control_trials.py`'s (no Qt). The controls are bound to the state (`ControlState`) by
`bindings.Bindings`, the masses' boxes kept 1-based by hand; the chain is read from the run, so Defaults
round-trips.

Working on it: `tests/test_control_page.py` (the page live: taps landing points, the spots on the chain, the
grips, a dwell, a pole dragged, the trials and Defaults), `test_live_control.py` (the Qt-free run),
`test_control_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..course.active_control_trials import (
    CHAIN_TIP,
    DAMPING_TIP,
    FORCES_TIP,
    LOCUS_TIP,
    NOTES_HTML,
    OPENING,
    PROBLEMS,
    RESPONSE_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..course.style import MAX_DOF, colors, role
from ..view_models import active_control as view
from ..view_models import recorder as rec
from ..view_models.active_control import FLOOR, KINDS, LAWS, SPEEDS, TAP, ControlState
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_control import damping_point, response_measurement, ring_ready
from ..view_models.text import fmt
from ..view_models.text import number as sig
from . import chain_page, coalesce
from .animation import MASS_WIDTH, MAX_SWING, SPACING
from .bindings import Bindings
from .challenge import ChallengeBox
from .drag import DragDot
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FlowLayout, wrapped
from .lesson import ActionToggle, Form, TrialBox, combo, marker, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .random_chain_view import RandomChainView
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "ActiveControlPage"]

DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
SPOT_R = 0.07  # a sensor's or actuator's spot's reach, in view units
MEASURE_EVERY = 0.25  # s of run between dwell measurements
ABSORBER = 0.16  # the absorber's side, in view units
POLES_SHOWN = 12  # the most poles the locus drags (a chain of 8 with an absorber and two lags has 11 oscillating)


class ControlChainView(RandomChainView):
    """The chain running, its handles, a sensor spot above each mass (a diamond, filled at the sensor) and an
    actuator spot under each (a triangle, filled at the actuator, its push drawn from it), and the absorber set on
    its mass. A click on
    a spot signals `sensor_moved(i)` or `actuator_moved(i)`; a click on a mass, `tapped(i)`."""

    sensor_moved = QtCore.Signal(int)
    actuator_moved = QtCore.Signal(int)
    tapped = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self.sensor_on = pg.PlotDataItem(pen=None, symbol="d", symbolSize=13)
        self.sensor_off = pg.PlotDataItem(pen=None, symbol="d", symbolSize=11)
        self.actuator_on = pg.PlotDataItem(pen=None, symbol="t1", symbolSize=13)
        self.actuator_off = pg.PlotDataItem(pen=None, symbol="t1", symbolSize=11)
        self.absorber_link = pg.PlotDataItem()
        self.absorber_box = QtWidgets.QGraphicsRectItem()
        self._sensor = self._actuator = 0
        self._absorber: float | None = None
        self._limited = False
        self._loop_spots: dict[str, list[tuple[float, float]]] = {"sensor": [], "actuator": []}
        super().__init__(parent)
        for item in (self.sensor_off, self.sensor_on, self.actuator_off, self.actuator_on, self.absorber_link):
            self.addItem(item)
            item.setZValue(9)
        self.addItem(self.absorber_box)
        self.absorber_box.setZValue(9)
        self.setAccessibleName("The chain with its loop: the sensor, the actuator and its push")

    def apply_theme(self) -> None:
        super().apply_theme()
        self.sensor_on.setSymbolBrush(pg.mkBrush(colors.strong))
        self.sensor_on.setSymbolPen(pg.mkPen(colors.background, width=1))
        self.sensor_off.setSymbolBrush(None)
        self.sensor_off.setSymbolPen(pg.mkPen(colors.grey, width=1))
        self.actuator_on.setSymbolBrush(pg.mkBrush(colors.force))
        self.actuator_on.setSymbolPen(pg.mkPen(colors.background, width=1))
        self.actuator_off.setSymbolBrush(None)
        self.actuator_off.setSymbolPen(pg.mkPen(colors.grey, width=1))
        self.absorber_link.setPen(pg.mkPen(colors.structure, width=1.5))
        self.absorber_box.setPen(pg.mkPen(colors.structure, width=1.5))
        self.absorber_box.setBrush(pg.mkBrush(colors.background))

    def set_loop(self, sensor: int, actuator: int, absorber: float | None, limited: bool) -> None:
        self._sensor, self._actuator, self._absorber, self._limited = sensor, actuator, absorber, limited

    def update_state(self, x, peak, force, force_target, force_scale, ground=0.0) -> None:
        super().update_state(x, peak, force, force_target, force_scale, ground)
        if self._force_text.isVisible():  # the push drawn from the actuator's triangle, under its mass
            xc = float(self._centers[force_target])
            y = -self._height(force_target) / 2 - 0.09
            tip = xc + np.sign(force) * 0.45 * SPACING * min(1.0, abs(force) / force_scale)
            self._force_shaft.setData([xc, tip], [y, y])
            self._force_head.setPos(tip, y)
            self._force_text.setAnchor((0.5, 0.0))
            self._force_text.setPos(xc, y - 0.07)
            self._force_text.setText(f"u = {sig(force, plus=True)} N" + (" (its limit)" if self._limited else ""))
        self._loop_spots = {
            "sensor": [(float(c), self._height(i) / 2 + 0.09) for i, c in enumerate(self._centers)],
            "actuator": [(float(c), -self._height(i) / 2 - 0.09) for i, c in enumerate(self._centers)],
        }
        for name, on_item, off_item, at in (
            ("sensor", self.sensor_on, self.sensor_off, self._sensor),
            ("actuator", self.actuator_on, self.actuator_off, self._actuator),
        ):
            spots = self._loop_spots[name]
            on = [at] if at < len(spots) else []
            off = [i for i in range(len(spots)) if i not in on]
            on_item.setData([spots[i][0] for i in on], [spots[i][1] for i in on])
            off_item.setData([spots[i][0] for i in off], [spots[i][1] for i in off])
        a = self._actuator
        hung = self._absorber is not None and a < len(self._centers)
        self.absorber_box.setVisible(hung)
        self.absorber_link.setVisible(hung)
        if hung:
            assert self._absorber is not None, "hung"
            xc = (a + 1) * SPACING + self.gain * self._absorber
            base = self._height(a) / 2 + 0.18  # set on its mass, as a tuned mass damper on a roof
            self.absorber_box.setRect(QtCore.QRectF(xc - ABSORBER / 2, base, ABSORBER, ABSORBER))
            mass_x = float(self._centers[a]) + MASS_WIDTH / 4
            self.absorber_link.setData([mass_x, xc], [self._height(a) / 2, base])

    def spot(self, name: str, i: int) -> QtCore.QPointF:
        """Where a handle or a loop's spot is, in view coordinates (tests click them)."""
        if name in self._loop_spots:
            x, y = self._loop_spots[name][i]
            return QtCore.QPointF(x, y)
        return super().spot(name, i)

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        for name, spots in self._loop_spots.items():
            for i, (x, y) in enumerate(spots):
                if (pos.x() - x) ** 2 + (pos.y() - y) ** 2 <= SPOT_R**2:
                    return (name, i)
        return super().grab_at(pos)

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        if isinstance(what, tuple) and what[0] in self._loop_spots:
            return
        super()._take(what, pos)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        if isinstance(what, tuple) and what[0] in self._loop_spots:
            return
        super()._pull(pos)

    def _let_go(self, what: object) -> None:
        if isinstance(what, tuple) and what[0] == "sensor":
            self.sensor_moved.emit(what[1])
            return
        if isinstance(what, tuple) and what[0] == "actuator":
            self.actuator_moved.emit(what[1])
            return
        if isinstance(what, tuple) and what[0] == "pick":
            self.tapped.emit(what[1])
        super()._let_go(what)


class ActiveControlPage(QtWidgets.QWidget, LivePage):
    """The loop, the disturbance and the picked element on the left; the chain, its traces and its free body in
    the center; the Damping, Root locus, Response and Theory tabs on the right."""

    PLAYED_AFTER = 3.0
    STEP = 0.05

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
        self._measured_at = -1.0
        self._landed_at = -1.0  # the tap (its change's time) whose ring has landed
        self._trail: list[float] = []
        self._trail_key: object = None
        self._locus_drawn: object = None
        self.landed = view.Landed()
        self.recorder = rec.Recorder()
        self.sweep: rec.Sweep | None = None
        self.bindings = Bindings(ControlState, self)
        system = ChainSystem.uniform()
        self.state = view.resolve(OPENING, system)
        self.live = view.live(self.state, system)

        # --- left: the loop, the disturbance, the element, the Things to try, the spec
        loop = Form("The loop")
        self.dof = chain_page.dof_box(self)
        loop.add("Masses:", self.dof, chain_page.DOF_TIP)
        self.sensor = loop.number("Sensor on mass:", 1, MAX_DOF, 4, 0, "", TIPS["sensor"])
        self.actuator = loop.number("Actuator on mass:", 1, MAX_DOF, 4, 0, "", TIPS["actuator"])
        self.law = combo(["velocity", "displacement"], TIPS["law"])
        loop.add("Feeds back:", self.law, TIPS["law"])
        self.gain = loop.number("Gain g:", 0.0, 50000.0, 20.0, 2, " N·s/m", TIPS["gain"])
        self.lag = loop.number("Lags τ:", 0.0, 500.0, 0.0, 1, " ms", TIPS["lag"])
        self.limit = loop.number("Actuator's limit:", 0.0, 1e4, 0.0, 3, " N", TIPS["limit"])
        self.limit.setSpecialValueText("none")
        self.on = QtWidgets.QCheckBox("Loop on")
        self.on.setToolTip(TIPS["on"])
        loop.row(self.on)

        source = Form("The disturbance")
        self.kind = combo(["a tap", "a sine force", "the floor shaking"], TIPS["kind"])
        source.add("Disturbed by:", self.kind, TIPS["kind"])
        self.mass = source.number("On mass:", 1, MAX_DOF, 4, 0, "", TIPS["mass"])
        self.freq = source.number("Frequency:", 0.001, 1e3, 1.0, 3, " Hz", TIPS["hz"])

        element = Form("The picked element")
        self.element = combo([], TIPS["element"])
        element.add("Element:", self.element, TIPS["element"])
        self.element_m = element.number("Its mass m:", GRIPS["mass"].low, GRIPS["mass"].high, 1.0, 3, " kg")
        self.element_k = element.number(
            "Its spring k:", GRIPS["stiffness"].low, GRIPS["stiffness"].high, 400, 1, " N/m"
        )
        self.element_c = element.number("Its damper c:", 0.0, GRIPS["damping"].high, 2.0, 3, " N·s/m")
        for number, tip in (
            (self.element_m, "element_m"),
            (self.element_k, "element_k"),
            (self.element_c, "element_c"),
        ):
            number.setToolTip(TIPS[tip])
            element.label(number).setToolTip(TIPS[tip])
            number.valueChanged.connect(self._on_element_value)
        self.element.currentIndexChanged.connect(self._show_element)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Loops to come back to, each set running (and tapped, when a tap disturbs it). Once you've handled "
            "the loop, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (loop, source, element, self.trials, self.challenge):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the chain, the run, the traces and the free body, the readout
        self.chain_view = ControlChainView()
        self.chain_view.setToolTip(CHAIN_TIP)
        self.chain_view.setMinimumHeight(130)
        self.chain_view.auto_scale = False
        self.chain_view.grip_taken.connect(self._on_grip_taken)
        self.chain_view.grip_moved.connect(self._on_grip_moved)
        self.chain_view.picked.connect(self._on_picked)
        self.chain_view.tapped.connect(self.tap)
        self.chain_view.sensor_moved.connect(self._on_sensor_moved)
        self.chain_view.actuator_moved.connect(self._on_actuator_moved)
        self.arrows_scale = ArrowScale(room=1.0)
        self.free_body = FreeBodyView(name="The forces on the actuator's mass", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the chain and the loop as they are.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.tap_button = QtWidgets.QPushButton("Tap")
        self.tap_button.setToolTip("<p>A hammer's tap on the disturbance's mass (or click a mass).</p>")
        self.tap_button.clicked.connect(self._on_tap_button)
        row.add(self.tap_button)

        self.trace_plot = plot("Displacement", "m", "", None, height=90)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        add_legend(self.trace_plot.getPlotItem(), offset=(10, 5))
        self.trace_watched = pg.PlotDataItem(name="watched mass")
        self.trace_sensor = pg.PlotDataItem(name="sensor's mass")
        self.trace_plot.addItem(self.trace_sensor)
        self.trace_plot.addItem(self.trace_watched)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.force_plot = plot("Push u", "N", "Time (s)", None, height=80)
        self.force_plot.setToolTip(TRACE_TIP)
        self.force_plot.setMouseEnabled(x=False, y=False)
        self.force_plot.enableAutoRange(x=False)
        self.force_plot.setXLink(self.trace_plot)
        self.force_item = pg.PlotDataItem()
        self.limit_lines = [pg.InfiniteLine(angle=0, movable=False) for _ in range(2)]
        self.force_plot.addItem(self.force_item)
        for line in self.limit_lines:
            self.force_plot.addItem(line, ignoreBounds=True)
        self.force_y = SteadyRange(self.force_plot, "y")
        decimate(self.trace_plot, self.force_plot)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        traces = QtWidgets.QVBoxLayout()
        traces.addWidget(self.trace_plot, 3)
        traces.addWidget(self.force_plot, 2)
        motion = QtWidgets.QHBoxLayout()
        motion.addLayout(traces, 3)
        motion.addWidget(self.free_body, 2)
        cv.addWidget(self.chain_view, 3)
        cv.addLayout(row)
        cv.addLayout(motion, 4)
        cv.addWidget(self.readout)

        # --- right: Damping
        damping = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(damping)
        self.clear_taps = QtWidgets.QPushButton("Clear points")
        self.clear_taps.setToolTip("<p>Forget the taps' points.</p>")
        self.clear_taps.clicked.connect(self.clear_damping)
        self.damping_plot = plot("Damping ratio ζ (%)", None, "Gain g", None, log_x=True, height=240)
        self.damping_plot.setToolTip(DAMPING_TIP)
        self.damping_plot.setMouseEnabled(x=False, y=False)
        self.damping_legend = add_legend(self.damping_plot.getPlotItem(), offset=(-10, 10))
        self.damping_now = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8)
        self.damping_earlier = pg.PlotDataItem(pen=None, symbol="o", symbolSize=6)
        self.damping_curves: list[pg.PlotDataItem] = []
        self.gain_line = pg.InfiniteLine(angle=90)
        self.zero_line = pg.InfiniteLine(angle=0, pos=0)
        for item in (self.damping_earlier, self.damping_now):
            self.damping_plot.addItem(item)
            item.setZValue(5)
        self.damping_plot.addItem(self.gain_line, ignoreBounds=True)
        self.damping_plot.addItem(self.zero_line, ignoreBounds=True)
        self.damping_note = wrapped(muted=True)
        dv.addWidget(self.clear_taps, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        dv.addWidget(self.damping_plot, 1)
        dv.addWidget(self.damping_note)

        # --- right: Root locus
        locus = QtWidgets.QWidget()
        lov = QtWidgets.QVBoxLayout(locus)
        self.whole = QtWidgets.QCheckBox("Show the whole locus")
        self.whole.setToolTip(TIPS["whole"])
        self.whole.toggled.connect(self._draw_locus)
        self.locus_plot = plot("Im λ / 2π", "Hz", "Re λ", "1/s", height=240)
        self.locus_plot.setToolTip(LOCUS_TIP)
        self.locus_plot.setMouseEnabled(x=False, y=False)
        self.locus_path = marker(3)
        self.locus_trail = marker(5)
        self.locus_open = marker(10)
        self.locus_axis = pg.InfiniteLine(angle=90, pos=0)
        self.locus_now = [
            DragDot("<p>Drag the pole along its path to set the gain.</p>", size=12) for _ in range(POLES_SHOWN)
        ]
        for item in (self.locus_axis, self.locus_path, self.locus_trail, self.locus_open, *self.locus_now):
            self.locus_plot.addItem(item)
        for dot in self.locus_now:
            dot.dragged.connect(self._on_locus_dragged)
        self.locus_note = wrapped(muted=True)
        lov.addWidget(self.whole)
        lov.addWidget(self.locus_plot, 1)
        lov.addWidget(self.locus_note)

        # --- right: Response
        response = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(response)
        response_form = Form("The response")
        self.out = response_form.number("Response of mass:", 1, MAX_DOF, 4, 0, "", TIPS["out"])
        self.absorber = QtWidgets.QCheckBox("Hang a tuned mass damper")
        self.absorber.setToolTip(TIPS["absorber"])
        response_form.row(self.absorber)
        self.ratio = response_form.number("Its mass ratio:", 0.005, 0.5, 0.05, 3, "", TIPS["ratio"])
        self.sweep_button = ActionToggle("Sweep", "Sweeping: click to stop")
        self.sweep_button.setToolTip(
            "<p>Step the drive's frequency across the modes, dwelling at each until its point lands. Press again "
            "to stop.</p>"
        )
        self.sweep_button.toggled.connect(self._on_sweep)
        self.clear_dwells = QtWidgets.QPushButton("Clear points")
        self.clear_dwells.setToolTip("<p>Forget the measured points.</p>")
        self.clear_dwells.clicked.connect(self.clear_response)
        buttons = FlowLayout()
        buttons.add(self.sweep_button, self.clear_dwells)
        self.response_plot = plot("|X/F|", "m/N", "Frequency", "Hz", log_x=True, log_y=True, height=220)
        self.response_plot.setToolTip(RESPONSE_TIP)
        self.response_plot.setMouseEnabled(x=False, y=False)
        self.response_legend = add_legend(self.response_plot.getPlotItem(), offset=(-10, 10))
        self.response_now = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8)
        self.response_earlier = pg.PlotDataItem(pen=None, symbol="o", symbolSize=6)
        self.response_curves = [pg.PlotDataItem() for _ in range(3)]
        for item in (*self.response_curves, self.response_earlier, self.response_now):
            self.response_plot.addItem(item)
        self.drive_line = pg.InfiniteLine(angle=90)
        self.response_plot.addItem(self.drive_line, ignoreBounds=True)
        self.response_note = wrapped(muted=True)
        rv.addWidget(response_form)
        rv.addLayout(buttons)
        rv.addWidget(self.response_plot, 1)
        rv.addWidget(self.response_note)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(damping, "Damping")
        self.tabs.addTab(locus, "Root locus")
        self.tabs.addTab(ColumnScroll(response), "Response")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(290, 720, 590))

        b = self.bindings
        b.bind("law", self.law, choices=LAWS)
        b.bind("kind", self.kind, choices=KINDS)
        b.bind("speed", self.speed, choices=SPEEDS)
        for name, widget in (
            ("gain", self.gain),
            ("lag_ms", self.lag),
            ("limit", self.limit),
            ("on", self.on),
            ("hz", self.freq),
            ("absorber", self.absorber),
            ("ratio", self.ratio),
            ("tab", self.tabs),
        ):
            b.bind(name, widget)
        b.changed.connect(self._on_field)
        for box in (self.sensor, self.actuator, self.mass, self.out):
            box.valueChanged.connect(self._on_masses)

        self.loop = FrameLoop(self, "Active control", self._tick, self._runs, self._sim_t)
        self._setup(OPENING, system, start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the chain
    @property
    def system(self) -> ChainSystem:
        return self.live.system

    def set_system(self, system: ChainSystem, result: ModalResult | None = None) -> None:
        """A chain from the window (the Simulation page's): the page set up for it as the trial showing says (or as
        it opens), at rest."""
        if self._loading:
            return
        if system.n == self.live.n and self._own_change(system):
            return
        chosen = self.trials.combo.chosen()
        state = TRIALS[chosen] if chosen is not None else replace(self._read(), sensor=-1, actuator=-1, mass=-1, out=-1)
        self._setup(state.with_system(None), system, start=False)

    def _own_change(self, system: ChainSystem) -> bool:
        s = self.live.system
        return (
            np.array_equal(system.masses, s.masses)
            and np.array_equal(system.stiffness, s.stiffness)
            and np.array_equal(system.damping, s.damping)
        )

    # ------------------------------------------------------------- the state
    def _read(self) -> ControlState:
        """The controls as a state (the chain left out)."""
        return replace(
            self.bindings.read(self.state),
            sensor=int(self.sensor.value()) - 1,
            actuator=int(self.actuator.value()) - 1,
            mass=int(self.mass.value()) - 1,
            out=int(self.out.value()) - 1,
        )

    def practice_state(self) -> ControlState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read(), name="", note="", predict=None).with_system(self.live.system)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: ControlState) -> None:
        """A Thing to try: its chain through the window, set up as it says, set going (and tapped, with a tap)."""
        system = t.chain()
        if system is not None:
            self._hand_over(system)
        self._setup(t, system or self.live.system, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = ControlState("", "", **setup)
        system = t.chain()
        if system is not None:
            self._hand_over(system)
        self._setup(t, system or self.live.system, start=False)

    def _hand_over(self, system: ChainSystem) -> None:
        self._loading = True
        try:
            chain_page.hand_over(self, system)
        finally:
            self._loading = False

    def _setup(self, t: ControlState, system: ChainSystem, start: bool) -> None:
        """Set up as `t` says on `system`, at rest or going."""
        resolved = view.resolve(t, system)
        self._loading = True
        n = system.n
        for box in (self.sensor, self.actuator, self.mass, self.out):
            box.setMaximum(n)
        self.bindings.write(resolved)
        for box, value in (
            (self.sensor, resolved.sensor),
            (self.actuator, resolved.actuator),
            (self.mass, resolved.mass),
            (self.out, resolved.out),
        ):
            set_quietly(box, value + 1)
        self._fill_lists(n)
        self._loading = False
        self.state = resolved
        self.live = view.live(resolved, system)
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._landed_at = -1.0
        self._measured_at = -1.0
        self._trail, self._trail_key = [], None
        self._stop_sweep()
        self.chain_view.set_masses(system.masses)
        chain_page.show_count(self.dof, n)
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
            if resolved.kind == TAP:
                self.live.tap()
        self.redraw()

    def _fill_lists(self, n: int) -> None:
        if self.element.count() != n:
            current = self.element.currentIndex()
            self.element.blockSignals(True)
            self.element.clear()
            self.element.addItems([f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)])
            self.element.setCurrentIndex(current if 0 <= current < n else 0)
            self.element.blockSignals(False)

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        if field in ("tab", "speed"):
            self._draw_tab()
            return
        self._handled()
        self._apply(self._read())

    def _on_masses(self, *_: object) -> None:
        if not self._loading:
            self._handled()
            self._apply(self._read())

    def _on_sensor_moved(self, i: int) -> None:
        self.sensor.setValue(i + 1)

    def _on_actuator_moved(self, i: int) -> None:
        self.actuator.setValue(i + 1)

    def _apply(self, state: ControlState) -> None:
        """The settings changed as the chain runs."""
        resolved = view.resolve(state, self.live.system)
        before = self.live.key()
        self.state = resolved
        view.configure(self.live, resolved)
        if self.live.key() != before and self.sweep is not None and not self._sweeping:
            self._stop_sweep()
        self._show_fields()
        self.redraw()

    _sweeping = False  # the sweep, not the reader, is moving the frequency

    def _show_fields(self) -> None:
        s = self.state
        self.gain.setSuffix(" " + view.gain_unit(s.law))
        tap = s.kind == TAP
        self.freq.setEnabled(not tap)
        self.mass.setEnabled(s.kind != FLOOR)
        self.ratio.setEnabled(s.absorber)
        self.sweep_button.setEnabled(not tap)

    def tap(self, mass: int | None = None) -> None:
        """A tap on `mass` (the disturbance's by default): the run set going if it waits."""
        self._handled()
        self.live.tap(mass)
        self._landed_at = -1.0
        if not self.running:
            self._run(True)
        self._draw_moving()

    def _on_tap_button(self) -> None:
        self.tap()

    # ------------------------------------------------------------- the picked element
    def _element_boxes(self) -> dict[str, QtWidgets.QDoubleSpinBox]:
        return {"mass": self.element_m, "stiffness": self.element_k, "damping": self.element_c}

    def _show_element(self, *_: object) -> None:
        i = self.element.currentIndex()
        if i < 0:
            return
        s = self.live.system
        for box, value in zip(self._element_boxes().values(), (s.masses[i], s.stiffness[i], s.damping[i]), strict=True):
            set_quietly(box, float(value))

    def _on_element_value(self, *_: object) -> None:
        if self._loading:
            return
        i = self.element.currentIndex()
        s = self.live.system
        masses, springs, dampers = s.masses.copy(), s.stiffness.copy(), s.damping.copy()
        masses[i], springs[i], dampers[i] = self.element_m.value(), self.element_k.value(), self.element_c.value()
        system = ChainSystem(masses, springs, dampers)
        self._handled()
        self.live.set_system(system)  # this page's own: the Simulation page's chain isn't changed
        self._stop_sweep()
        self.chain_view.set_masses(system.masses)
        self.redraw()

    def _on_picked(self, i: int) -> None:
        self.element.setCurrentIndex(i)

    def _on_grip_taken(self, name: str, i: int) -> None:
        self.element.setCurrentIndex(i)
        self._grip_start = self._element_boxes()[name].value()

    def _on_grip_moved(self, name: str, i: int, distance: float) -> None:
        set_quietly(self._element_boxes()[name], GRIPS[name].dragged(self._grip_start, distance))
        self._on_element_value()

    # ------------------------------------------------------------- the locus
    def _on_locus_dragged(self, gain: float) -> None:
        if self.gain.value() != round(gain, self.gain.decimals()):
            self.gain.setValue(gain)  # the loop follows, the dots with it
        else:
            self._locus_drawn = None
            self._draw_locus()

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, the chain and the loop as they are, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._landed_at = self._measured_at = -1.0
        if self.sweep is not None:
            self.sweep = rec.Sweep(self.sweep.freqs)
            self._set_sweep_frequency()
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{self.state.kind}, g {sig(self.state.gain, 3)}, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self._draw_chain(view.chain_picture(self.live, at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    def _measure(self) -> None:
        """Land a tap's ring once it's long enough, and a dwell's point once it's steady (and step a sweep on)."""
        live = self.live
        if live.tapped and self._landed_at != live.changed_at and ring_ready(live):
            point = damping_point(live)
            self._landed_at = live.changed_at
            if point is not None:
                self.landed.land(point)
                if self.tabs.currentIndex() == view.TAB_DAMPING:
                    self._draw_damping()
        if live.t - self._measured_at < MEASURE_EVERY:
            return
        self._measured_at = live.t
        out = int(self.out.value()) - 1
        m = response_measurement(live, out)
        if m is None or not m.steady or self.recorder.land(m, view.response_key(live, out)) is None:
            return
        if self.tabs.currentIndex() == view.TAB_RESPONSE:
            self._draw_response()
        if self.sweep is not None:
            if self.sweep.landed() is None:
                self._stop_sweep()
            else:
                self._set_sweep_frequency()

    # ------------------------------------------------------------- the sweep
    def _on_sweep(self, on: bool) -> None:
        if not on:
            self.sweep = None
            return
        self._handled()
        self.sweep = rec.Sweep(view.sweep_frequencies(self.live))
        self._set_sweep_frequency()
        if not self.running:
            self._run(True)

    def _set_sweep_frequency(self) -> None:
        assert self.sweep is not None, "a sweep sets the frequency"
        f = self.sweep.frequency
        if f is None:
            return
        self._sweeping = True
        try:
            self.freq.setValue(round(f, 3))  # through the binding: the drive follows
        finally:
            self._sweeping = False

    def _stop_sweep(self) -> None:
        self.sweep = None
        set_quietly(self.sweep_button, False)

    def clear_damping(self) -> None:
        self.landed.clear()
        self._draw_damping()

    def clear_response(self) -> None:
        self.recorder.clear()
        self._draw_response()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.trace_watched.setPen(pg.mkPen(c.mass[0], width=2))
        self.trace_sensor.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.force_item.setPen(pg.mkPen(c.force, width=1.5))
        for line in self.limit_lines:
            line.setPen(pg.mkPen(c.grey, width=1, style=DOT))
        for item in (self.damping_now, self.response_now):
            item.setSymbolBrush(pg.mkBrush(c.strong))
            item.setSymbolPen(pg.mkPen(c.background, width=1))
        for item in (self.damping_earlier, self.response_earlier):
            item.setSymbolBrush(pg.mkBrush(c.faint))
            item.setSymbolPen(None)
        self.gain_line.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        self.zero_line.setPen(pg.mkPen(c.grey, width=1))
        self.drive_line.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        self.locus_axis.setPen(pg.mkPen(c.grey, width=1))
        self.locus_path.setSymbolBrush(pg.mkBrush(c.faint))
        self.locus_path.setSymbolPen(None)
        self.locus_trail.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.locus_trail.setSymbolPen(None)
        self.locus_open.setSymbolBrush(None)
        self.locus_open.setSymbolPen(pg.mkPen(c.strong, width=1.5))
        for dot in self.locus_now:
            dot.apply_theme()
        self._locus_drawn = None
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self.trace_y.reset()
        self.force_y.reset()
        self._draw_moving()
        self._draw_tab()

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()

    def _draw_chain(self, d: view.ChainPicture) -> None:
        v = self.chain_view
        gain = MAX_SWING / max(d.peak, 1e-6)
        v.gain = gain if v.gain <= 0 or gain < v.gain else v.gain + 0.03 * (gain - v.gain)
        v.set_loop(d.sensor, d.actuator, d.absorber, d.saturated)
        v.update_state(d.x, d.peak, d.force, d.actuator, d.force_scale, d.floor)

    def _draw_moving(self) -> None:
        """The chain, the free body, the traces, the clock and the readout."""
        live = self.live
        self._draw_chain(view.chain_picture(live))
        self.free_body.show(view.free_body(live, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, int(self.out.value()) - 1)
        self.trace_watched.setData(*tv.watched)
        self.trace_sensor.setData(*tv.sensor)
        self.force_item.setData(*tv.force)
        self.trace_plot.setXRange(*tv.span, padding=0)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        limited = math.isfinite(tv.limit)
        for line, sign in zip(self.limit_lines, (1, -1), strict=True):
            line.setVisible(limited)
            if limited:
                line.setValue(sign * tv.limit)
        top = max(tv.force_top, tv.limit if limited else 0.0)
        if top > 0:
            self.force_y.fit(-1.1 * top, 1.1 * top)
        self.marks.draw(list(live.edits), tv.span[0])
        self.readout.setText(view.readout(live))
        if self.tabs.currentIndex() == view.TAB_LOCUS:
            self._draw_locus()

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == view.TAB_DAMPING:
            self._draw_damping()
        elif i == view.TAB_LOCUS:
            self._locus_drawn = None
            self._draw_locus()
        elif i == view.TAB_RESPONSE:
            self._draw_response()

    def _draw_damping(self) -> None:
        dv = view.damping_view(self.live, self.landed)
        self.damping_now.setData(*dv.now)
        self.damping_earlier.setData(*dv.earlier)
        while len(self.damping_curves) < len(dv.exact):
            item = pg.PlotDataItem()
            self.damping_plot.addItem(item)
            self.damping_curves.append(item)
        self.damping_legend.clear()
        for r, item in enumerate(self.damping_curves):
            if r < len(dv.exact):
                item.setData(dv.exact[r].x, dv.exact[r].y, connect="finite")
                item.setPen(pg.mkPen(role(f"mode.{r % view.COLORS}"), width=1.5))
                self.damping_legend.addItem(item, f"mode {r + 1}")
            else:
                item.setData([], [])
        self.gain_line.setValue(math.log10(dv.gain))
        self.damping_plot.setXRange(math.log10(dv.x_range[0]), math.log10(dv.x_range[1]), padding=0)
        self.damping_plot.setYRange(*dv.y_range, padding=0)
        self.damping_plot.setLabel("bottom", f"Gain g ({dv.unit})")
        self.damping_note.setText(dv.note)

    def _locus_key(self) -> tuple:
        live = self.live
        key = live.key()
        if key != self._trail_key:
            self._trail_key, self._trail = key, []
        gain = live.control.gain
        if not self._trail or self._trail[-1] != gain:
            self._trail.append(gain)
        return (live.key(with_gain=True), tuple(self._trail), self.whole.isChecked())

    def _draw_locus(self, *_: object) -> None:
        key = self._locus_key()
        if key == self._locus_drawn:
            return
        self._locus_drawn = key
        lv = view.locus_view(self.live, tuple(self._trail), self.whole.isChecked())
        if lv.whole:
            self.locus_path.setData(*lv.path)
        else:
            self.locus_path.setData([], [])
        self.locus_trail.setData(*lv.trail)
        self.locus_open.setData(*lv.open)
        now = lv.now
        on = self.live.control.on
        for j, dot in enumerate(self.locus_now):
            shown = on and j < now.x.size
            dot.setVisible(shown)
            if shown:
                dot.set_path(lv.path.x, lv.path.y, lv.path_gains)
                dot.place(float(now.x[j]), float(now.y[j]), self.live.control.gain)
        self.locus_plot.setXRange(*lv.x_range, padding=0.05)
        self.locus_plot.setYRange(*lv.y_range, padding=0.02)
        self.locus_note.setText(lv.note)

    def _draw_response(self) -> None:
        out = int(self.out.value()) - 1
        rv = view.response_view(self.live, self.recorder, out)
        self.response_now.setData(*rv.now)
        self.response_earlier.setData(*rv.earlier)
        self.response_legend.clear()
        styles = (("strong", DASH), ("mass.0", QtCore.Qt.PenStyle.SolidLine), ("mass.1", DOT))
        for i, item in enumerate(self.response_curves):
            if i < len(rv.exact):
                curve, name = rv.exact[i]
                color, style = styles[i]
                item.setData(*curve)
                item.setPen(pg.mkPen(role(color), width=1.5, style=style))
                self.response_legend.addItem(item, name)
            else:
                item.setData([], [])
        self.drive_line.setValue(math.log10(max(rv.hz, 1e-6)))
        self.response_plot.setXRange(math.log10(rv.x_range[0]), math.log10(rv.x_range[1]), padding=0)
        self.response_plot.setLabel("left", rv.label, units=rv.units)
        sweeping = f" Sweeping: {fmt(rv.hz, 'Hz')}." if self.sweep is not None else ""
        self.response_note.setText(rv.note + sweeping)
