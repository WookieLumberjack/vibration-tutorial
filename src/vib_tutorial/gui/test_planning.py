"""Test planning page (#478 Phase 5): where to put a test's sensors, and what the chain does at one frequency, its
operational deflection shape (ODS) built live as the chain runs.

The chain is the Simulation page's, followed when it changes there; it runs live under a sine force on one mass
(`view_models/live_planning.LivePlanning`), and its m, k and c change as it runs, on its handles and in the boxes.
Left: the sensors (how many target modes, how many sensors, how they're placed: effective independence, EfI
weighted by the driving-point residue, evenly spaced, or by hand, a click on a mass's sensor spot), the operating
point (the mass the force is on, its frequency, the reference sensor), the picked element, then the Things to try
(their predictions asked once the reader has handled it). Center: the chain with its sensors and the reference,
the picked mass's free body, the run's controls, the picked mass's and the reference's displacements, the ODS built
so far beside the mode most like it, and the readout. Right: the Placement (the target modes with the sensors on
them, EfI's eliminations, the placement against the methods', its auto-MAC), the ODS (every mass's response over
frequency with the live ODS's dots at the drive, each mode's share) and the Theory.

What the page shows is `view_models/planning.py`'s and `live_planning.py`'s; its trials, problems, tips and notes
are `course/planning_trials.py`'s (no Qt). The controls are bound to the state (`PlanningState`) by
`bindings.Bindings`, the hand-placed sensors kept from the chain's clicks; the chain is read from the run, so
Defaults round-trips.

Working on it: `tests/test_planning_page.py` (the page live: the drive, the grips, the sensors' clicks, the trials,
Defaults), `test_live_planning.py` (the Qt-free run), `test_planning_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..core.test_planning import Method
from ..course.planning_trials import (
    AUTO_TIP,
    CHAIN_TIP,
    COMPARE_TIP,
    FORCES_TIP,
    NOTES_HTML,
    ODS_TIP,
    OPENING,
    PARTS_TIP,
    PROBLEMS,
    SHAPES_TIP,
    SPECTRUM_TIP,
    STEPS_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..course.style import MAX_DOF, colors, role
from ..view_models import planning as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.planning import METHODS, SPEEDS, PlanningState, Table
from ..view_models.text import fixed
from ..view_models.text import number as sig
from . import chain_page, coalesce, plot_patches
from .animation import MAX_SWING
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FitColumns, wrapped
from .lesson import Form, TrialBox, combo, mark, marker, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .random_chain_view import RandomChainView
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "TestPlanningPage"]

DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
SPOT_R = 0.06  # a sensor spot's reach, in view units


class PlanningChainView(RandomChainView):
    """The chain running, its handles, and a sensor spot above each mass: filled where there's a sensor, a hollow
    square where there could be; a click on one signals `sensor_toggled(i)`. The reference is ringed."""

    sensor_toggled = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self.on_marks = pg.PlotDataItem(pen=None, symbol="s", symbolSize=10)
        self.off_marks = pg.PlotDataItem(pen=None, symbol="s", symbolSize=10)
        self.reference_mark = pg.PlotDataItem(pen=None, symbol="o", symbolSize=18)
        self._sensors: tuple[int, ...] = ()
        self._reference = 0
        self._sensor_spots: list[tuple[float, float]] = []
        super().__init__(parent)
        for item in (self.off_marks, self.on_marks, self.reference_mark):
            self.addItem(item)
            item.setZValue(9)
        self.setAccessibleName("The chain under its operating force, its sensors marked")

    def apply_theme(self) -> None:
        super().apply_theme()
        self.on_marks.setSymbolBrush(pg.mkBrush(colors.strong))
        self.on_marks.setSymbolPen(pg.mkPen(colors.background, width=1))
        self.off_marks.setSymbolBrush(None)
        self.off_marks.setSymbolPen(pg.mkPen(colors.grey, width=1))
        self.reference_mark.setSymbolBrush(None)
        self.reference_mark.setSymbolPen(pg.mkPen(colors.strong, width=2))

    def set_sensors(self, sensors: tuple[int, ...], reference: int) -> None:
        self._sensors, self._reference = sensors, reference

    def update_state(self, x, peak, force, force_target, force_scale, ground=0.0) -> None:
        super().update_state(x, peak, force, force_target, force_scale, ground)
        self._sensor_spots = [(float(c), self._height(i) / 2 + 0.08) for i, c in enumerate(self._centers)]
        on = [i for i in self._sensors if i < len(self._sensor_spots)]
        off = [i for i in range(len(self._sensor_spots)) if i not in on]
        for item, which in ((self.on_marks, on), (self.off_marks, off)):
            item.setData([self._sensor_spots[i][0] for i in which], [self._sensor_spots[i][1] for i in which])
        r = self._reference
        if r < len(self._sensor_spots):
            self.reference_mark.setData([self._sensor_spots[r][0]], [self._sensor_spots[r][1]])

    def sensor_spot(self, i: int) -> QtCore.QPointF:
        """Where mass i's sensor spot is, in view coordinates (tests click it)."""
        x, y = self._sensor_spots[i]
        return QtCore.QPointF(x, y)

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        for i, (x, y) in enumerate(self._sensor_spots):
            if (pos.x() - x) ** 2 + (pos.y() - y) ** 2 <= SPOT_R**2:
                return ("sensor", i)
        return super().grab_at(pos)

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        if isinstance(what, tuple) and what[0] == "sensor":
            return
        super()._take(what, pos)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        if isinstance(what, tuple) and what[0] == "sensor":
            return
        super()._pull(pos)

    def _let_go(self, what: object) -> None:
        if isinstance(what, tuple) and what[0] == "sensor":
            self.sensor_toggled.emit(what[1])
            return
        super()._let_go(what)


def _table(widget: QtWidgets.QTableWidget, t: Table) -> None:
    widget.setColumnCount(len(t.head))
    widget.setHorizontalHeaderLabels(list(t.head))
    widget.setRowCount(len(t.rows))
    for r, row in enumerate(t.rows):
        for c, cell in enumerate(row):
            item = QtWidgets.QTableWidgetItem(cell.text.replace("<sup>", "^").replace("</sup>", ""))
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if cell.role:
                item.setForeground(pg.mkColor(role(cell.role)))
            if cell.bold:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            widget.setItem(r, c, item)


def _new_table(name: str, tip: str) -> QtWidgets.QTableWidget:
    table = QtWidgets.QTableWidget(0, 0)
    table.setToolTip(tip)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
    table.setAccessibleName(name)
    table.setMinimumHeight(140)
    FitColumns(table)
    return table


class TestPlanningPage(QtWidgets.QWidget, LivePage):
    """The sensors, the operating point and the picked element on the left; the chain, its free body, the trace and
    the ODS in the center; the Placement, ODS and Theory tabs on the right."""

    __test__ = False  # pytest: not a test class
    PLAYED_AFTER = 15.0  # s of run: long enough for an ODS to build after a change
    STEP = 0.5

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
        self._drawn: tuple | None = None
        self._spectrum_key: tuple | None = None
        self.bindings = Bindings(PlanningState, self)
        system = ChainSystem.uniform()
        self.state = view.resolve(OPENING, system)
        self.plan = view.plan(self.state, system)
        self.live = view.live(self.state, system, self.plan)

        # --- left: the sensors, the operating point, the element, the Things to try
        sensors = Form("The sensors")
        self.dof = chain_page.dof_box(self)
        sensors.add("Masses:", self.dof, chain_page.DOF_TIP)
        self.targets = sensors.number("Target modes:", 1, MAX_DOF, 3, 0, "", TIPS["targets"])
        self.count = sensors.number("Sensors:", 1, MAX_DOF, 3, 0, "", TIPS["sensors"])
        self.method = combo([m.value for m in METHODS], TIPS["method"])
        self.method.setMinimumContentsLength(14)
        sensors.add("Placed by:", self.method, TIPS["method"])
        self.targets_info = note_label()
        sensors.row(self.targets_info)

        operating = Form("The operating point")
        self.force = operating.number("Force on mass:", 1, MAX_DOF, 4, 0, "", TIPS["force"])
        self.freq = operating.number("Frequency:", 0.001, 1e3, 1.0, 3, " Hz", TIPS["hz"])
        self.at_mode = combo(["Pick a mode…"], TIPS["at_mode"])
        operating.add("At mode:", self.at_mode, TIPS["at_mode"])
        self.reference = operating.number("Reference on mass:", 1, MAX_DOF, 4, 0, "", TIPS["reference"])
        self.at_mode.currentIndexChanged.connect(self._on_at_mode)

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
        self.element.currentIndexChanged.connect(self._on_element_picked)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Placements and operating points to come back to, each set running at once. Once you've watched an "
            "ODS build, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (sensors, operating, element, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the chain and its free body, the run, the trace, the ODS, the readout
        self.chain_view = PlanningChainView()
        self.chain_view.setToolTip(CHAIN_TIP)
        self.chain_view.setMinimumHeight(110)
        self.chain_view.auto_scale = False
        self.chain_view.grip_taken.connect(self._on_grip_taken)
        self.chain_view.grip_moved.connect(self._on_grip_moved)
        self.chain_view.picked.connect(self._on_picked)
        self.chain_view.sensor_toggled.connect(self._on_sensor_toggled)
        self.arrows_scale = ArrowScale(room=1.0)
        self.free_body = FreeBodyView(name="The forces on the picked mass", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the chain as it is.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.trace_plot = plot("Displacement", "m", "Time (s)", None, height=100)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        add_legend(self.trace_plot.getPlotItem(), offset=(10, 5))
        self.trace_picked = pg.PlotDataItem(name="picked mass")
        self.trace_reference = pg.PlotDataItem(name="reference")
        self.trace_plot.addItem(self.trace_reference)
        self.trace_plot.addItem(self.trace_picked)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        decimate(self.trace_plot)

        self.ods_plot = plot("ODS (largest 1)", None, "Mass", None, height=140)
        self.ods_plot.setToolTip(ODS_TIP)
        self.ods_plot.setMouseEnabled(x=False, y=False)
        self.ods_legend = add_legend(self.ods_plot.getPlotItem(), offset=(10, 10))
        self.ods_item = pg.PlotDataItem(name="ODS", symbol="o", symbolSize=7)
        self.ods_quad = pg.PlotDataItem(name="a quarter cycle on")
        self.ods_mode = pg.PlotDataItem(name="the mode most like it")
        self.ods_measured = pg.PlotDataItem(pen=None, symbol="d", symbolSize=11)
        self.ods_ref = marker(16, "s")
        self.ods_force = marker(14, "t1")
        for item in (self.ods_mode, self.ods_quad, self.ods_item, self.ods_measured, self.ods_ref, self.ods_force):
            self.ods_plot.addItem(item)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        motion = QtWidgets.QHBoxLayout()
        motion.addWidget(self.trace_plot, 3)
        motion.addWidget(self.free_body, 2)
        cv.addWidget(self.chain_view, 2)
        cv.addLayout(row)
        cv.addLayout(motion, 2)
        cv.addWidget(self.ods_plot, 3)
        cv.addWidget(self.readout)

        # --- right: the placement
        placement = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(placement)
        self.shapes_plot = plot("Mode (largest 1)", None, "Mass", None, height=170)
        self.shapes_plot.setToolTip(SHAPES_TIP)
        self.shapes_plot.setMouseEnabled(x=False, y=False)
        self.shapes_legend = add_legend(self.shapes_plot.getPlotItem(), offset=(10, 10))
        self.mode_items: list[pg.PlotDataItem] = []
        self.sensor_dots: list[pg.PlotDataItem] = []
        self.sensor_lines: list[pg.InfiniteLine] = []
        self.summary = wrapped()
        self.summary.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.steps_note = wrapped(muted=True)
        self.steps_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.steps_table = _new_table("Effective independence's eliminations, step by step", STEPS_TIP)
        self.compare_note = wrapped(muted=True)
        self.compare_table = _new_table("This placement against the methods'", COMPARE_TIP)
        self.auto_table = _new_table("The target modes' auto-MAC at the sensors", AUTO_TIP)
        for w in (
            self.shapes_plot,
            self.summary,
            self.steps_note,
            self.steps_table,
            self.compare_note,
            self.compare_table,
            self.auto_table,
        ):
            pv.addWidget(w)

        # --- right: the ODS over frequency
        spectrum = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(spectrum)
        self.spectrum_plot = plot("|X| per N", "m/N", "Frequency", "Hz", log_x=True, log_y=True, height=220)
        self.spectrum_plot.setToolTip(SPECTRUM_TIP)
        self.spectrum_plot.setMouseEnabled(x=False, y=False)
        plot_patches.hold_still(self.spectrum_plot)  # its curves stay put while the ODS's dots climb onto them
        self.spectrum_curves: list[pg.PlotDataItem] = []
        self.spectrum_dots = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8)
        self.spectrum_plot.addItem(self.spectrum_dots)
        self.spectrum_dots.setZValue(5)
        self.freq_line = pg.InfiniteLine(angle=90)
        self.spectrum_plot.addItem(self.freq_line, ignoreBounds=True)
        self.parts_plot = plot("Share (of the ODS's largest)", None, "Mode", None, height=160)
        self.parts_plot.setToolTip(PARTS_TIP)
        self.parts_plot.setMouseEnabled(x=False, y=False)
        self.parts_bars = pg.BarGraphItem(x=[], height=[], width=0.6)
        self.parts_plot.addItem(self.parts_bars)
        self.parts_note = wrapped(muted=True)
        self.parts_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        for w in (self.spectrum_plot, self.parts_plot, self.parts_note):
            sv.addWidget(w)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(placement), "Placement")
        self.tabs.addTab(ColumnScroll(spectrum), "ODS")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(290, 720, 590))

        b = self.bindings
        b.bind("method", self.method, choices=METHODS)
        b.bind("speed", self.speed, choices=SPEEDS)
        for name, widget in (("targets", self.targets), ("sensors", self.count), ("hz", self.freq), ("tab", self.tabs)):
            b.bind(name, widget)
        b.changed.connect(self._on_field)
        for box in (self.force, self.reference):
            box.valueChanged.connect(self._on_operating)

        self.loop = FrameLoop(self, "Test planning", self._tick, self._runs, self._sim_t)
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
        trial = TRIALS[chosen] if chosen is not None else OPENING
        state = replace(self._read(), method=trial.method, hand=trial.hand) if chosen is None else trial
        self._setup(state.with_system(None), system, start=False)

    def _own_change(self, system: ChainSystem) -> bool:
        """Whether `system` is the chain this page is running (a grip of its own coming back through the window)."""
        s = self.live.system
        return (
            np.array_equal(system.masses, s.masses)
            and np.array_equal(system.stiffness, s.stiffness)
            and np.array_equal(system.damping, s.damping)
        )

    # ------------------------------------------------------------- the state
    def _read(self) -> PlanningState:
        """The controls as a state (the chain left out)."""
        state = self.bindings.read(self.state)
        return replace(
            state,
            hand=self.state.hand,
            force=int(self.force.value()) - 1,
            reference=int(self.reference.value()) - 1,
        )

    def practice_state(self) -> PlanningState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self._read(), name="", note="", predict=None).with_system(self.live.system)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: PlanningState) -> None:
        """A Thing to try: its chain through the window, set up as it says, and set going."""
        system = t.chain()
        if system is not None:
            self._hand_over(system)
        self._setup(t, system or self.live.system, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = PlanningState("", "", **setup)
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

    def _setup(self, t: PlanningState, system: ChainSystem, start: bool) -> None:
        """Set up as `t` says on `system`, at rest or going."""
        resolved = view.resolve(t, system)
        self._loading = True
        n = system.n
        for box in (self.targets, self.count, self.force, self.reference):
            box.setMaximum(n)
        self.bindings.write(resolved)
        set_quietly(self.force, resolved.force + 1)
        set_quietly(self.reference, resolved.reference + 1)
        self._fill_lists(n)
        self._loading = False
        self.state = resolved
        self.plan = view.plan(resolved, system)
        self.live = view.live(resolved, system, self.plan)
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._drawn = None
        self._spectrum_key = None
        self.chain_view.set_masses(system.masses)
        chain_page.show_count(self.dof, n)
        self._fill_modes()
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _fill_lists(self, n: int) -> None:
        if self.element.count() != n:
            current = self.element.currentIndex()
            self.element.blockSignals(True)
            self.element.clear()
            self.element.addItems([f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)])
            self.element.setCurrentIndex(current if 0 <= current < n else 0)
            self.element.blockSignals(False)

    def _fill_modes(self) -> None:
        self.at_mode.blockSignals(True)
        self.at_mode.clear()
        self.at_mode.addItem("Pick a mode…")
        self.at_mode.addItems([f"Mode {r + 1} ({sig(f, 4)} Hz)" for r, f in enumerate(self.plan.hz)])
        self.at_mode.blockSignals(False)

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

    def _on_operating(self, *_: object) -> None:
        if not self._loading:
            self._handled()
            self._apply(self._read())

    def _on_sensor_toggled(self, i: int) -> None:
        self._handled()
        state = view.toggled(self._read(), self.plan, i)
        self._loading = True
        self.bindings.write(replace(self._read(), method=state.method, sensors=state.sensors))
        self._loading = False
        self._apply(state)

    def _apply(self, state: PlanningState) -> None:
        """The settings changed as the chain runs: the sensors placed again, the drive changed if it differs."""
        resolved = view.resolve(state, self.live.system)
        self.state = resolved
        self.plan = view.plan(resolved, self.live.system)
        view.configure(self.live, resolved, self.plan)
        self._show_fields()
        self.redraw()

    def _on_at_mode(self, index: int) -> None:
        if index <= 0:
            return
        set_quietly(self.at_mode, 0)
        self.freq.setValue(round(float(self.plan.hz[index - 1]), 3))

    def _show_fields(self) -> None:
        p = self.plan
        self.count.setEnabled(p.method is not Method.HAND)
        self.targets_info.setText(view.info(p))
        self.chain_view.set_sensors(p.sensors, self.live.reference)

    # ------------------------------------------------------------- the picked element
    def _element_boxes(self) -> dict[str, QtWidgets.QDoubleSpinBox]:
        return {"mass": self.element_m, "stiffness": self.element_k, "damping": self.element_c}

    def _on_element_picked(self, *_: object) -> None:
        self._show_element()
        self._draw_moving()

    def _show_element(self) -> None:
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
        self.plan = view.plan(self.state, system)
        self.chain_view.set_masses(system.masses)
        self._fill_modes()
        self._show_fields()
        self.redraw()

    def _on_picked(self, i: int) -> None:
        self.element.setCurrentIndex(i)

    def _on_grip_taken(self, name: str, i: int) -> None:
        self.element.setCurrentIndex(i)
        self._grip_start = self._element_boxes()[name].value()

    def _on_grip_moved(self, name: str, i: int, distance: float) -> None:
        set_quietly(self._element_boxes()[name], GRIPS[name].dragged(self._grip_start, distance))
        self._on_element_value()

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, the chain as it is, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"{sig(self.live.drive.freq, 4)} Hz, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self._draw_chain(view.chain_picture(self.live, at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.trace_reference.setPen(pg.mkPen(c.strong, width=2))
        self.ods_item.setPen(pg.mkPen(c.strong, width=2))
        self.ods_item.setSymbolBrush(pg.mkBrush(c.strong))
        self.ods_item.setSymbolPen(None)
        self.ods_quad.setPen(pg.mkPen(c.grey, width=1.5, style=DOT))
        self.ods_mode.setPen(pg.mkPen(c.fit, width=2, style=DASH))
        self.ods_measured.setSymbolBrush(None)
        self.ods_measured.setSymbolPen(pg.mkPen(c.force, width=2))
        mark(self.ods_ref, c.strong)
        mark(self.ods_force, c.force, filled=True)
        self.freq_line.setPen(pg.mkPen(c.force, width=1.5, style=DASH))
        self.parts_bars.setOpts(brush=pg.mkBrush(c.mode[0]), pen=None)
        self._spectrum_key = None
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self._drawn = None
        self.trace_y.reset()
        self._draw_moving()
        self._draw_tab()

    def _draw_live(self, frame: bool = False) -> None:
        self._draw_moving()
        if self.tabs.currentIndex() == view.TAB_ODS:
            self._draw_dots()
        if self._news() != self._drawn:
            self._draw_tab()

    def _news(self) -> tuple:
        """What the tabs are drawn from: the plan, the chain, the drive, the tab."""
        s = self.live.system
        return (
            id(self.plan),
            s.masses.tobytes() + s.stiffness.tobytes() + s.damping.tobytes(),
            self.live.drive,
            self.tabs.currentIndex(),
        )

    def _draw_chain(self, d: view.ChainPicture) -> None:
        v = self.chain_view
        gain = MAX_SWING / max(d.peak, 1e-6)
        v.gain = gain if v.gain <= 0 or gain < v.gain else v.gain + 0.03 * (gain - v.gain)
        v.update_state(d.x, d.peak, d.force, d.driven, d.force_scale)

    def _draw_moving(self) -> None:
        """The chain, the free body, the trace, the ODS built so far, the clock and the readout."""
        live = self.live
        element = self.element.currentIndex()
        self._draw_chain(view.chain_picture(live))
        self.free_body.show(view.free_body(live, element, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, element)
        self.trace_picked.setData(*tv.picked)
        self.trace_reference.setData(*tv.reference)
        self.trace_picked.setPen(pg.mkPen(role(f"mass.{max(element, 0) % view.COLORS}"), width=2))
        self.trace_plot.setXRange(*tv.span, padding=0)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        self.marks.draw(list(live.edits), tv.span[0])
        ov = view.ods_view(live, self.plan)
        self._draw_ods(ov)
        self.readout.setText(view.readout(live, ov))

    def _draw_ods(self, ov: view.OdsView) -> None:
        n = self.live.n
        idx = np.arange(n + 1)
        self.ods_item.setData(*ov.ods)
        self.ods_quad.setData(*ov.quarter)
        self.ods_mode.setData(*ov.mode_shape)
        self.ods_measured.setData(*ov.measured)
        legend = self.ods_legend
        legend.clear()
        if ov.empty:
            self.ods_ref.setData([], [])
            self.ods_force.setData([], [])
        else:
            legend.addItem(self.ods_item, f"ODS at {sig(self.live.drive.freq, 4)} Hz")
            legend.addItem(self.ods_quad, "a quarter cycle on")
            legend.addItem(self.ods_mode, f"mode {ov.mode + 1} (MAC {fixed(ov.macs[ov.mode], 3)})")
            self.ods_ref.setData([ov.reference + 1], [ov.ods.y[ov.reference + 1]])
            self.ods_force.setData([ov.driven + 1], [ov.ods.y[ov.driven + 1]])
        span = max(1.1, 1.1 * float(np.max(np.abs(ov.quarter.y)))) if not ov.empty else 1.1
        self.ods_plot.setXRange(0, n, padding=0.03)
        self.ods_plot.setYRange(-span, span, padding=0)
        self.ods_plot.getAxis("bottom").setTicks([[(i, "ground" if i == 0 else f"m{i}") for i in idx]])

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_PLACEMENT:
            self._draw_placement()
        elif i == view.TAB_ODS:
            self._draw_spectrum()

    def _draw_placement(self) -> None:
        pv = view.placement_view(self.plan)
        p = self.shapes_plot
        while len(self.mode_items) < MAX_DOF:
            item, dots = pg.PlotDataItem(), marker(13)
            p.addItem(item)
            p.addItem(dots)
            self.mode_items.append(item)
            self.sensor_dots.append(dots)
        self.shapes_legend.clear()
        for r, (item, dots) in enumerate(zip(self.mode_items, self.sensor_dots, strict=True)):
            if r < len(pv.modes):
                line = pv.modes[r]
                color = role(line.role)
                item.setData(*line.curve)
                item.setPen(pg.mkPen(color, width=2))
                dots.setData(*line.sensors)
                mark(dots, color)
                self.shapes_legend.addItem(item, line.name)
            else:
                item.setData([], [])
                dots.setData([], [])
        for old in self.sensor_lines:
            p.removeItem(old)
        self.sensor_lines = []
        for s in pv.sensors:
            line_ = pg.InfiniteLine(pos=float(s + 1), angle=90, pen=pg.mkPen(colors.grey, width=1))
            p.addItem(line_, ignoreBounds=True)
            self.sensor_lines.append(line_)
        p.setXRange(0, pv.n, padding=0.03)
        p.setYRange(-1.1, 1.1, padding=0)
        p.getAxis("bottom").setTicks([[(i, "ground" if i == 0 else f"m{i}") for i in range(pv.n + 1)]])
        self.summary.setText(pv.summary)
        self.steps_note.setText(pv.steps_note)
        _table(self.steps_table, pv.steps)
        self.steps_table.setVisible(bool(pv.steps.rows))
        self.compare_note.setText(pv.compare_note)
        _table(self.compare_table, pv.compare)
        _table(self.auto_table, pv.auto_mac)
        self.auto_table.setVisible(bool(pv.auto_mac.rows))

    def _draw_spectrum(self) -> None:
        key = (self._news()[1], self.live.drive.mass, id(self.plan))
        p = self.spectrum_plot
        if key != self._spectrum_key:  # the curves only change with the chain or the driven mass
            self._spectrum_key = key
            curves = view.spectrum_curves(self.live, self.plan)
            while len(self.spectrum_curves) < len(curves):
                curve = pg.PlotDataItem()
                p.addItem(curve)
                self.spectrum_curves.append(curve)
            for i, curve in enumerate(self.spectrum_curves):
                if i < len(curves):
                    c, name = curves[i]
                    curve.setData(*c)
                    curve.setPen(pg.mkPen(role(name), width=1.5))
                else:
                    curve.setData([], [])
            x = curves[0][0].x
            p.setXRange(math.log10(x[0]), math.log10(x[-1]), padding=0)
        self.freq_line.setPos(math.log10(self.live.drive.freq))
        sv = view.parts_view(self.live)
        self.parts_bars.setOpts(x=sv.parts.x, height=sv.parts.y, width=0.6)
        n = self.live.n
        self.parts_plot.setXRange(0.4, n + 0.6, padding=0)
        self.parts_plot.getAxis("bottom").setTicks([[(r + 1, str(r + 1)) for r in range(n)]])
        self.parts_note.setText(sv.note)
        self._draw_dots()

    def _draw_dots(self) -> None:
        dots = view.spectrum_dots(self.live)
        n = self.live.n
        if dots.x.size:
            brushes = [pg.mkBrush(role(f"mass.{i % view.COLORS}")) for i in range(n)]
            self.spectrum_dots.setData(dots.x, dots.y, symbolBrush=brushes, symbolPen=pg.mkPen(colors.background))
        else:
            self.spectrum_dots.setData([], [])
