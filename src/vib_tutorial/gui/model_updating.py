"""Model updating page (#478 Phase 5): the tested chain and its model side by side, driven live at a measured mode's
frequency, the model handled as it runs and updated a Gauss–Newton step a press.

The structure is the Simulation page's chain, followed when it changes there; it's the thing tested, and isn't
changed here. The model is the structure with errors in it, this page's own: m, k and c of the model change as it
runs, on its handles and in the boxes (`view_models/live_updating.LiveUpdating`). Both chains are driven on m1 at the
picked test mode's frequency: the structure on its resonance, the model ahead or behind it. Left: the test (how it's
measured, the sensors, the mode driven), the model's picked element, what an *Update* fits (the kinds of parameter,
the regularization), then the Things to try (their predictions asked once the reader has handled it). Center: the two
chains, the model's picked mass's free body, the run's controls (*Update*, *Measure again*), the picked mass's
displacement in both, and the readout of the model's response against the structure's. Right: the Correlation (the
MAC of test against model shapes, the pairs, their frequency errors), the Sensors (the test's auto-MAC and the
COMAC), the Updating (each parameter's factor press by press, the residual, the singular values, the
sensitivities) and the Theory. A hammer test is measured on the page's worker (`gui/recompute.py`).

What the page shows is `view_models/updating.py`'s and `live_updating.py`'s; its trials, problems, tips and notes are
`course/updating_trials.py`'s (no Qt). The controls are bound to the state (`UpdatingState`) by `bindings.Bindings`,
but for the sensors' and the kinds' boxes, read and written by hand; the structure and the model's errors are read
from the run, so Defaults round-trips.

Working on it: `tests/test_updating_page.py` (the page live: the drive, the grips, Update, measuring, the trials,
Defaults), `test_live_updating.py` (the Qt-free run), `test_updating_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..core.model_updating import Kind, Test, measure
from ..course.style import colors, role
from ..course.updating_trials import (
    AUTO_TIP,
    CHAINS_TIP,
    COMAC_TIP,
    COST_TIP,
    ERROR_TIP,
    FACTOR_TIP,
    FORCES_TIP,
    MAC_TIP,
    NOTES_HTML,
    OPENING,
    PAIRS_TIP,
    PROBLEMS,
    SENSITIVITY_TIP,
    TIPS,
    TRACE_TIP,
    TRIALS,
)
from ..view_models import updating as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.text import number as sig
from ..view_models.updating import HEADERS, KINDS, SOURCES, SPEEDS, MacMatrix, UpdatingState
from . import chain_page, coalesce
from .animation import MAX_SWING, ChainView
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FitColumns, FlowLayout, group, wrapped
from .lesson import Form, TrialBox, combo, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .modal_extraction import MacPlot
from .modal_test import ModalChainView
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .recompute import Recompute
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "ModelUpdatingPage"]

DOT = QtCore.Qt.PenStyle.DotLine
DASH = QtCore.Qt.PenStyle.DashLine
STYLES = {"k": QtCore.Qt.PenStyle.SolidLine, "m": DASH, "c": DOT}
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
KIND_NAMES = {Kind.SPRING: "springs", Kind.MASS: "masses", Kind.DAMPER: "dampers"}


def _measured(system: ChainSystem, source, sensors: np.ndarray, seed: int) -> Test:
    """A test measured: a pure function, for the worker."""
    return measure(system, source, sensors, seed)


class TestedChainView(ChainView):
    """The structure as tested: drawn moving, its sensors marked, not to be handled."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self.sensor_marks = pg.PlotDataItem(pen=None, symbol="s", symbolSize=9)
        self._sensors: tuple[int, ...] = ()
        super().__init__(parent, draggable=False)
        self.addItem(self.sensor_marks)
        self.sensor_marks.setZValue(9)
        self.setAccessibleName("The structure, as tested")

    def apply_theme(self) -> None:
        super().apply_theme()
        self.sensor_marks.setSymbolBrush(pg.mkBrush(colors.strong))
        self.sensor_marks.setSymbolPen(pg.mkPen(colors.background, width=1))

    def set_sensors(self, sensors: tuple[int, ...]) -> None:
        self._sensors = sensors

    def update_state(self, x, peak, force, force_target, force_scale, ground=0.0) -> None:
        super().update_state(x, peak, force, force_target, force_scale, ground)
        on = [i for i in self._sensors if i < len(self._centers)]
        self.sensor_marks.setData([float(self._centers[i]) for i in on], [self._height(i) / 2 + 0.06 for i in on])


def _titled(title: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
    box = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(box)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    label = QtWidgets.QLabel(title)
    v.addWidget(label)
    v.addWidget(widget, 1)
    return box


class ModelUpdatingPage(QtWidgets.QWidget, LivePage):
    """The test, the model and the updating on the left; the two chains, the free body and the trace in the center;
    the Correlation, Sensors, Updating and Theory tabs on the right."""

    PLAYED_AFTER = 20.0  # s of run: long enough for the model's response to settle after a change
    STEP = 0.5  # s: a test's step's slice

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
        self._drawn: tuple | None = None  # what the tabs were last drawn from
        self.seed = view.SEED
        self.bindings = Bindings(UpdatingState, self)
        self.worker = Recompute(self._on_measured, self)
        start = view.resolve(OPENING, ChainSystem.uniform())
        self.live = view.live(start)

        # --- left: the test, the model, the updating, the Things to try
        test = Form("The test")
        self.dof = chain_page.dof_box(self)
        test.add("Masses:", self.dof, chain_page.DOF_TIP)
        self.source = combo([s.value for s in SOURCES], TIPS["source"])
        self.source.setMinimumContentsLength(12)
        test.add("Measured by:", self.source, TIPS["source"])
        self.sensor_row = FlowLayout()
        self.sensor_boxes: list[QtWidgets.QCheckBox] = []
        sensors = QtWidgets.QWidget()
        sensors.setLayout(self.sensor_row)
        sensors.setToolTip(TIPS["sensors"])
        test.add("Sensors:", sensors, TIPS["sensors"])
        self.mode = QtWidgets.QSpinBox()
        self.mode.setRange(1, 1)
        test.add("Driven at test mode:", self.mode, TIPS["mode"])
        self.info = note_label()
        test.row(self.info)

        model = Form("The model")
        self.element = combo([], TIPS["element"])
        model.add("Element:", self.element, TIPS["element"])
        self.element_m = model.number("Its mass m:", GRIPS["mass"].low, GRIPS["mass"].high, 1.0, 3, " kg")
        self.element_k = model.number("Its spring k:", GRIPS["stiffness"].low, GRIPS["stiffness"].high, 400, 1, " N/m")
        self.element_c = model.number("Its damper c:", 0.0, GRIPS["damping"].high, 2.0, 3, " N·s/m")
        for number, tip in (
            (self.element_m, "element_m"),
            (self.element_k, "element_k"),
            (self.element_c, "element_c"),
        ):
            number.setToolTip(TIPS[tip])
            model.label(number).setToolTip(TIPS[tip])
            number.valueChanged.connect(self._on_element_value)
        self.element.currentIndexChanged.connect(self._on_element_picked)
        self.factors = note_label()
        model.row(self.factors)

        upd = Form("The updating")
        self.kind_boxes = {k: QtWidgets.QCheckBox(KIND_NAMES[k]) for k in KINDS}
        for k, box in self.kind_boxes.items():
            box.setToolTip(TIPS["kinds"])
            box.setAccessibleName(f"Update the {KIND_NAMES[k]}")
            box.toggled.connect(self._on_kinds)
        upd.add("Update the:", group(*self.kind_boxes.values()), TIPS["kinds"])
        self.regularization = upd.number("Regularization λ:", 0.0, 1e3, 0.0, 2, "", TIPS["regularization"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Errors to come back to, each set going at once. Once you've watched the model against the "
            "structure, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (test, model, upd, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the two chains and the free body, the run, the trace, the readout
        self.structure_view = TestedChainView()
        self.model_view = ModalChainView()
        self.model_view.setAccessibleName("The model, to handle as it runs")
        for v in (self.structure_view, self.model_view):
            v.setToolTip(CHAINS_TIP)
            v.setMinimumHeight(90)
            v.auto_scale = False  # both drawn to one scale, set from both
        self.model_view.grip_taken.connect(self._on_grip_taken)
        self.model_view.grip_moved.connect(self._on_grip_moved)
        self.model_view.picked.connect(self._on_picked)
        chains = QtWidgets.QVBoxLayout()
        chains.addWidget(_titled("The structure, as tested", self.structure_view), 1)
        chains.addWidget(_titled("The model", self.model_view), 1)
        self.arrows_scale = ArrowScale(room=1.0)
        self.free_body = FreeBodyView(name="The forces on the model's picked mass", tip=FORCES_TIP)
        body = QtWidgets.QHBoxLayout()
        body.addLayout(chains, 2)
        body.addWidget(self.free_body, 1)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.speed.setToolTip("<p>Simulated seconds per second. The model's response settles in about a minute.</p>")
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the model as it is.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.update_button = QtWidgets.QPushButton("Update")
        self.update_button.setToolTip(TIPS["update"])
        self.update_button.clicked.connect(self.update_step)
        self.again_button = QtWidgets.QPushButton("Measure again")
        self.again_button.setToolTip(TIPS["again"])
        self.again_button.clicked.connect(self.measure_again)
        row.add(self.update_button, self.again_button)

        self.trace_plot = plot("Displacement", "m", "Time (s)", None, height=120)
        self.trace_plot.setToolTip(TRACE_TIP)
        self.trace_plot.setMouseEnabled(x=False, y=False)
        self.trace_plot.enableAutoRange(x=False)
        add_legend(self.trace_plot.getPlotItem(), offset=(10, 5))
        self.trace_structure = pg.PlotDataItem(name="structure")
        self.trace_model = pg.PlotDataItem(name="model")
        self.trace_plot.addItem(self.trace_structure)
        self.trace_plot.addItem(self.trace_model)
        self.trace_y = SteadyRange(self.trace_plot, "y")
        self.marks = ChangeMarks(self.trace_plot)
        self.scrub = Scrub(self.trace_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addLayout(body, 3)
        cv.addLayout(row)
        cv.addWidget(self.trace_plot, 2)
        cv.addWidget(self.readout)

        # --- right: the correlation
        corr = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(corr)
        self.mac_plot = MacPlot()
        self.mac_plot.setLabel("bottom", "Model mode")
        self.mac_plot.setLabel("left", "Test mode")
        self.mac_plot.setTitle("MAC: test against model shapes", size="9pt")
        self.mac_plot.setToolTip(MAC_TIP)
        self.mac_plot.setMinimumHeight(220)
        self.pair_boxes: list[pg.PlotDataItem] = []
        self.table = QtWidgets.QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        self.table.setToolTip(PAIRS_TIP)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAccessibleName("The test's modes, the model modes they pair with, and their errors")
        FitColumns(self.table)
        self.error_plot = plot("Frequency error", "%", "Test mode", None, height=150)
        self.error_plot.setToolTip(ERROR_TIP)
        self.error_plot.setMouseEnabled(x=False, y=False)
        self.error_bars: pg.BarGraphItem | None = None
        self.zero_line = pg.InfiniteLine(0.0, angle=0)
        self.error_plot.addItem(self.zero_line, ignoreBounds=True)
        self.corr_note = wrapped(muted=True)
        rv.addWidget(self.mac_plot, 3)
        rv.addWidget(self.table, 2)
        rv.addWidget(self.error_plot, 2)
        rv.addWidget(self.corr_note)

        # --- right: the sensors
        sens = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(sens)
        self.auto_plot = MacPlot()
        self.auto_plot.setLabel("bottom", "Test mode")
        self.auto_plot.setLabel("left", "Test mode")
        self.auto_plot.setTitle("Auto-MAC: the test's shapes against each other", size="9pt")
        self.auto_plot.setToolTip(AUTO_TIP)
        self.auto_plot.setMinimumHeight(220)
        self.auto_note = wrapped(muted=True)
        self.comac_plot = plot("COMAC", None, "Sensor", None, height=180)
        self.comac_plot.setToolTip(COMAC_TIP)
        self.comac_plot.setMouseEnabled(x=False, y=False)
        self.comac_bars: pg.BarGraphItem | None = None
        self.comac_note = wrapped(muted=True)
        sv.addWidget(self.auto_plot, 3)
        sv.addWidget(self.auto_note)
        sv.addWidget(self.comac_plot, 2)
        sv.addWidget(self.comac_note)

        # --- right: the updating
        updating = QtWidgets.QWidget()
        uv = QtWidgets.QVBoxLayout(updating)
        self.fit_shapes = QtWidgets.QCheckBox("the shapes")
        self.fit_damping = QtWidgets.QCheckBox("the damping ratios")
        for box in (self.fit_shapes, self.fit_damping):
            box.setToolTip(TIPS["fit"])
        fit = FlowLayout()
        fit.add(QtWidgets.QLabel("Fit the frequencies and:"), self.fit_shapes, self.fit_damping)
        self.factor_plot = plot("Model over structure", None, "Press", None, height=200)
        self.factor_plot.setToolTip(FACTOR_TIP)
        self.factor_plot.setMouseEnabled(x=False, y=False)
        self.factor_legend = add_legend(self.factor_plot.getPlotItem(), offset=(-10, 10))
        self.factor_items: list[pg.PlotDataItem] = []
        self.truth_line = pg.InfiniteLine(1.0, angle=0)
        self.factor_plot.addItem(self.truth_line, ignoreBounds=True)
        self.cost_plot = plot("‖Residual‖", None, "Press", None, log_y=True, height=120)
        self.cost_plot.setToolTip(COST_TIP)
        self.cost_plot.setMouseEnabled(x=False, y=False)
        self.cost_curve = pg.PlotDataItem(symbol="o", symbolSize=5)
        self.cost_plot.addItem(self.cost_curve)
        self.sens_plot = MacPlot()
        self.sens_plot.setLabel("bottom", "Parameter")
        self.sens_plot.setLabel("left", "Model mode")
        self.sens_plot.setTitle("Sensitivity ∂ln f/∂ln p", size="9pt")
        self.sens_plot.setToolTip(SENSITIVITY_TIP)
        self.sens_plot.setMinimumHeight(180)
        self.update_note = wrapped(muted=True)
        self.update_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        uv.addLayout(fit)
        uv.addWidget(self.factor_plot, 3)
        uv.addWidget(self.cost_plot, 2)
        uv.addWidget(self.sens_plot, 3)
        uv.addWidget(self.update_note)

        decimate(self.trace_plot)
        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(corr), "Correlation")
        self.tabs.addTab(ColumnScroll(sens), "Sensors")
        self.tabs.addTab(ColumnScroll(updating), "Updating")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(300, 680, 620))

        b = self.bindings
        b.bind("source", self.source, choices=SOURCES)
        b.bind("speed", self.speed, choices=SPEEDS)
        for field, widget in (
            ("mode", self.mode),
            ("regularization", self.regularization),
            ("shapes", self.fit_shapes),
            ("damping", self.fit_damping),
            ("tab", self.tabs),
        ):
            b.bind(field, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Model updating", self._tick, self._runs, self._sim_t)
        self._setup(start, ChainSystem.uniform(), start=False, test=self.live.test)
        self.apply_theme()

    # ------------------------------------------------------------- the chain
    @property
    def system(self) -> ChainSystem:
        return self.live.structure

    def set_system(self, system: ChainSystem, result: ModalResult | None = None) -> None:
        """A chain from the window (the Simulation page's): the page set up for it, as the trial showing says (or
        as it opens), measured with the first seed, at rest."""
        chosen = self.trials.combo.chosen()
        trial = TRIALS[chosen] if chosen is not None else OPENING
        self._setup(trial.with_system(None) if trial.chain() is None else trial, system, start=False)

    # ------------------------------------------------------------- the state
    def practice_state(self) -> UpdatingState:
        """The structure, the test, the model's errors and the page's settings, as a setup: what a practice spec
        checks, and Defaults puts back."""
        state = self.bindings.read(OPENING).with_system(self.live.structure)
        return replace(
            state,
            changes=(),
            sensors=self._sensors_ticked(),
            kinds=self._kinds_ticked(),
            **view.errors_fields(self.live.errors),
        )

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: UpdatingState) -> None:
        """A Thing to try on the chain the page has (or its own): set up as it says, measured with the first seed,
        and set going."""
        self._setup(t, t.chain() or self.live.structure, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = UpdatingState("", "", **setup)
        system = t.chain()
        if system is not None:
            chain_page.hand_over(self, system)
        self._setup(t, system or self.live.structure, start=False)

    def _setup(self, t: UpdatingState, system: ChainSystem, start: bool, test: Test | None = None) -> None:
        """Set up as `t` says on `system`, measured now (`test`: measured already), at rest or going."""
        resolved = view.resolve(t, system)
        self.seed = view.SEED
        self._loading = True
        self._fill_lists(system.n)
        self.bindings.write(resolved)
        self._tick_sensors(resolved.sensors)
        for k, box in self.kind_boxes.items():
            set_quietly(box, k in resolved.kinds)
        self._loading = False
        self.worker.now(lambda: None)  # anything pending is stale now
        self.live = view.live(resolved, test or view.measured(resolved, self.seed))
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._drawn = None
        self.structure_view.set_masses(self.live.structure.masses)
        self.model_view.set_masses(self.live.model.masses)
        chain_page.show_count(self.dof, system.n)
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _fill_lists(self, n: int) -> None:
        """The mass lists for a chain of n."""
        names = [f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)]
        if self.element.count() != n:
            current = self.element.currentIndex()
            self.element.blockSignals(True)
            self.element.clear()
            self.element.addItems(names)
            self.element.setCurrentIndex(current if 0 <= current < n else 0)
            self.element.blockSignals(False)
        if len(self.sensor_boxes) != n:
            while self.sensor_boxes:
                old = self.sensor_boxes.pop()
                self.sensor_row.takeAt(self.sensor_row.count() - 1)
                old.deleteLater()
            for i in range(n):
                check = QtWidgets.QCheckBox(f"m{i + 1}")
                check.setChecked(True)
                check.setToolTip(TIPS["sensors"])
                check.setAccessibleName(f"A sensor on m{i + 1}")
                check.toggled.connect(self._on_sensor)
                self.sensor_row.addWidget(check)
                self.sensor_boxes.append(check)

    def _sensors_ticked(self) -> tuple[int, ...]:
        ticked = tuple(i for i, box in enumerate(self.sensor_boxes) if box.isChecked())
        return () if len(ticked) == len(self.sensor_boxes) else ticked

    def _tick_sensors(self, sensors: tuple[int, ...]) -> None:
        for i, box in enumerate(self.sensor_boxes):
            set_quietly(box, not sensors or i in sensors)

    def _kinds_ticked(self) -> tuple[Kind, ...]:
        return tuple(k for k, box in self.kind_boxes.items() if box.isChecked())

    def _mask(self) -> np.ndarray:
        return np.array([box.isChecked() for box in self.sensor_boxes], dtype=bool)

    # ------------------------------------------------------------- what the reader changes
    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_sensor(self, *_: object) -> None:
        if self._loading:
            return
        if not any(box.isChecked() for box in self.sensor_boxes):  # one at least: the last one stays
            box = self.sender()
            if isinstance(box, QtWidgets.QCheckBox):
                set_quietly(box, True)
            return
        self._handled()
        self.live.set_test(self.live.test.with_sensors(self._mask()))  # read at other sensors: nothing measured
        self._show_fields()
        self.redraw()

    def _on_kinds(self, *_: object) -> None:
        if not self._loading:
            self._on_field("kinds")

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        if field in ("tab", "speed"):
            self._draw_tab()
            return
        self._handled()
        if field == "source":
            self.seed = view.SEED
            self._measure_later()
            return
        view.configure(self.live, view.resolve(self.practice_state(), self.live.structure))
        self._show_fields()
        self.redraw()

    def _measure_later(self) -> None:
        """The structure measured again on the worker (a hammer test takes a while); the run goes on meanwhile."""
        source = SOURCES[self.source.currentIndex()]
        self.worker.request(functools.partial(_measured, self.live.structure, source, self._mask(), self.seed))

    def _on_measured(self, test: Test | None) -> None:
        if test is None:  # the stale request `_setup` drops
            return
        self.live.set_test(test)
        self._show_fields()
        self.redraw()

    def measure_again(self) -> None:
        """The same structure measured again, with other noise."""
        self._handled()
        self.seed += 1
        self._measure_later()

    def update_step(self) -> None:
        """One Gauss–Newton step, applied to the model as it runs."""
        self._handled()
        self.live.update_step()
        self.model_view.set_masses(self.live.model.masses)
        self._show_element()
        self._show_fields()
        self.redraw()

    def _show_fields(self) -> None:
        live = self.live
        self.mode.blockSignals(True)
        self.mode.setMaximum(max(1, len(live.test.modes)))
        self.mode.setValue(live.drive.mode + 1)
        self.mode.blockSignals(False)
        self.structure_view.set_sensors(tuple(int(i) for i in np.flatnonzero(live.test.sensors)))
        self.info.setText(view.info(live))
        e = live.errors
        off = [
            f"{name}{i + 1} × {sig(f, 3)}"
            for name, a in (("m", e.mass), ("k", e.stiffness), ("c", e.damping))
            for i, f in enumerate(a)
            if abs(f - 1.0) > 1e-9
        ]
        self.factors.setText(
            "Against the structure: " + (", ".join(off) if off else "no error") + " (only this page can know)."
        )
        self.update_button.setEnabled(bool(self._kinds_ticked()))

    # ------------------------------------------------------------- the model's element
    def _element_boxes(self) -> dict[str, QtWidgets.QDoubleSpinBox]:
        return {"mass": self.element_m, "stiffness": self.element_k, "damping": self.element_c}

    def _on_element_picked(self, *_: object) -> None:
        self._show_element()
        self._draw_moving()

    def _show_element(self) -> None:
        i = self.element.currentIndex()
        if i < 0:
            return
        s = self.live.model
        for box, value in zip(self._element_boxes().values(), (s.masses[i], s.stiffness[i], s.damping[i]), strict=True):
            set_quietly(box, float(value))

    def _on_element_value(self, *_: object) -> None:
        if self._loading:
            return
        i = self.element.currentIndex()
        s = self.live.model
        masses, springs, dampers = s.masses.copy(), s.stiffness.copy(), s.damping.copy()
        masses[i], springs[i], dampers[i] = self.element_m.value(), self.element_k.value(), self.element_c.value()
        self._handled()
        self.live.set_model(ChainSystem(masses, springs, dampers))
        self.model_view.set_masses(self.live.model.masses)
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
        """Back to rest at t = 0, the model as it is, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"test mode {self.mode.value()}, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        self._draw_chains(view.chain_views(self.live, at=t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        for v in (self.structure_view, self.model_view):
            v.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        for p in (self.mac_plot, self.auto_plot, self.sens_plot):
            p.apply_theme()
        self.trace_structure.setPen(pg.mkPen(c.strong, width=2))
        self.zero_line.setPen(pg.mkPen(c.faint, width=1))
        self.truth_line.setPen(pg.mkPen(c.faint, width=1))
        self.cost_curve.setPen(pg.mkPen(c.strong, width=2))
        self.cost_curve.setSymbolBrush(pg.mkBrush(c.strong))
        self.cost_curve.setSymbolPen(None)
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
        if self._news() != self._drawn:
            self._draw_tab()

    def _news(self) -> tuple:
        """What the tabs are drawn from: the test, the model, the updating's presses and settings, the tab."""
        live = self.live
        e = live.errors
        return (
            id(live.test),
            e.mass.tobytes() + e.stiffness.tobytes() + e.damping.tobytes(),
            len(live.history),
            live.updating,
            self.tabs.currentIndex(),
        )

    def _draw_chains(self, d: view.ChainViews) -> None:
        gain = MAX_SWING / max(d.peak, 1e-6)  # both drawn to the larger chain's recent peak
        for v, picture in ((self.structure_view, d.structure), (self.model_view, d.model)):
            v.gain = gain if v.gain <= 0 or gain < v.gain else v.gain + 0.03 * (gain - v.gain)
            v.update_state(picture.x, d.peak, picture.force, 0, picture.force_scale)

    def _draw_moving(self) -> None:
        """The two chains, the free body, the trace, the clock and the readout."""
        live = self.live
        element = self.element.currentIndex()
        self._draw_chains(view.chain_views(live))
        self.free_body.show(view.free_body(live, element, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.trace(live, element)
        self.trace_structure.setData(*tv.structure)
        self.trace_model.setData(*tv.model)
        self.trace_model.setPen(pg.mkPen(role(f"mass.{max(element, 0) % view.MODE_COLORS}"), width=2))
        self.trace_plot.setXRange(*tv.span, padding=0)
        if tv.top > 0:
            self.trace_y.fit(-tv.top, tv.top)
        self.marks.draw(list(live.edits), tv.span[0])
        self.readout.setText(view.readout(live))

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_CORRELATION:
            self._draw_correlation()
        elif i == view.TAB_SENSORS:
            self._draw_sensors()
        elif i == view.TAB_UPDATING:
            self._draw_updating()

    @staticmethod
    def _matrix(plot_: MacPlot, m: MacMatrix, text: np.ndarray | None = None, fmt: str = "{:.2f}") -> None:
        plot_.set_matrix(m.values, list(m.rows), list(m.columns), text=text, fmt=fmt)

    def _bars(self, p: pg.PlotWidget, old: pg.BarGraphItem | None, x, y, roles) -> pg.BarGraphItem:
        if old is not None:
            p.removeItem(old)
        bars = pg.BarGraphItem(x=x, height=y, width=0.6, brushes=[pg.mkBrush(role(r)) for r in roles], pen=None)
        p.addItem(bars)
        return bars

    def _draw_correlation(self) -> None:
        cv = view.correlation_view(self.live)
        self._matrix(self.mac_plot, cv.mac)
        for item in self.pair_boxes:
            self.mac_plot.removeItem(item)
        self.pair_boxes = []
        for r, c in cv.mac.boxes:
            box = pg.PlotDataItem([c, c + 1, c + 1, c, c], [r, r, r + 1, r + 1, r], pen=pg.mkPen(colors.force, width=2))
            self.mac_plot.addItem(box)
            self.pair_boxes.append(box)
        self.table.setRowCount(len(cv.rows))
        for r, row in enumerate(cv.rows):
            for c, (text, name, tip) in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if name:
                    item.setForeground(pg.mkColor(role(name)))
                if tip:
                    item.setToolTip(tip)
                self.table.setItem(r, c, item)
        self.error_bars = self._bars(self.error_plot, self.error_bars, cv.errors.x, cv.errors.y, cv.roles)
        span = max(1.0, 1.2 * float(np.max(np.abs(cv.errors.y)))) if cv.errors.y.size else 1.0
        found = len(cv.mac.rows)
        self.error_plot.setRange(xRange=(0.4, max(found, 1) + 0.6), yRange=(-span, span), padding=0)
        self.error_plot.getAxis("bottom").setTicks([[(i + 1, f"T{i + 1}") for i in range(found)]])
        self.corr_note.setText(cv.note)

    def _draw_sensors(self) -> None:
        sv = view.sensors_view(self.live)
        self._matrix(self.auto_plot, sv.auto)
        self.auto_note.setText(sv.auto_note)
        self.comac_bars = self._bars(self.comac_plot, self.comac_bars, sv.comac.x, sv.comac.y, sv.roles)
        low = min(0.8, float(np.min(sv.comac.y)) - 0.02) if sv.comac.y.size else 0.8
        self.comac_plot.setRange(xRange=(0.4, self.live.n + 0.6), yRange=(low, 1.005), padding=0)
        self.comac_plot.getAxis("bottom").setTicks([[(int(x), f"m{int(x)}") for x in sv.comac.x]])
        self.comac_note.setText(sv.comac_note)

    def _draw_updating(self) -> None:
        uv = view.updating_view(self.live)
        p = self.factor_plot
        for item in self.factor_items:
            p.removeItem(item)
        self.factor_legend.clear()
        self.factor_items = []
        for line in uv.factors:
            item = pg.PlotDataItem(*line.curve, pen=pg.mkPen(role(line.role), width=2, style=STYLES[line.kind]))
            p.addItem(item)
            self.factor_legend.addItem(item, line.name)
            self.factor_items.append(item)
        presses = max(1, uv.cost.x.size - 1)
        if uv.factors:
            ys = np.concatenate([line.curve.y for line in uv.factors])
            lo, hi = min(float(ys.min()), 1.0), max(float(ys.max()), 1.0)
            pad = 0.08 * (hi - lo) + 0.02
            p.setRange(xRange=(0, presses), yRange=(lo - pad, hi + pad), padding=0)
        self.cost_curve.setData(uv.cost.x, np.maximum(uv.cost.y, 1e-12) if uv.cost.y.size else uv.cost.y)
        self.cost_plot.setXRange(0, presses, padding=0)
        ticks = [[(k, str(k)) for k in range(presses + 1)]]
        for q in (p, self.cost_plot):
            q.getAxis("bottom").setTicks(ticks)
        self._matrix(self.sens_plot, uv.sensitivity, text=uv.sensitivity_text, fmt="{:+.2f}")
        self.update_note.setText(uv.note)
