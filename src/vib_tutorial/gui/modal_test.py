"""Virtual modal test page (#478 Phase 5): the chain struck or shaken live, its FRFs measured block by block from
the force and the accelerometers, and its modes extracted from them, against the exact ones.

The chain is the Simulation page's, followed when it changes there; on this page it's tested as it runs
(`view_models/live_modal_test.LiveModalTest`): the hammer strikes (or the shaker drives) a mass, the accelerometers
ride on theirs, and m, k and c change as it runs, on the chain's handles and in the boxes, this page's copy only
(the test starts again on the new chain). Left: the chain's picked element and its friction, the test (the
exciter, where it acts, the hammer's blow, the accelerometers, the block and the averages), then the Things to try
(their predictions asked once the reader has handled it). Center: the chain beside the struck mass's free body,
the run's controls (Hit strikes now: a second blow inside a block rejects it; Measure again empties the average),
the force and the response as they run, and what the test is doing. Right: the Measurement (the block filling, the
FRF so far against the exact one, its phase and the coherence, under the processing: the window, the estimator
and each channel's noise, all of which reprocess the blocks in without measuring again), the Modes (extracted
once the averages are in: peak picking, the circle fit or LSCF, with complex modes or real ones, against the exact
ones, the MAC and each shape's MPC, and the picked mode's shape in the complex plane), the
Stabilization diagram (LSCF's poles, picked by a click) and the Theory.

What the page shows is `view_models/modal_test.py`'s and `live_modal_test.py`'s; its trials, problems, tips and
notes are `course/modal_test_trials.py`'s (no Qt). The controls are bound to the state (`ModalTestState`) by
`bindings.Bindings`, but for the accelerometers' boxes, read and written by hand; the chain is read from the run,
so Defaults round-trips.

Working on it: `tests/test_modal_test_page.py` (the page live: a hit, the live changes, the trials, Defaults, the
poles picked), `test_live_modal_test.py` (the Qt-free run), `test_modal_test_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.identification import Method, Stability
from ..core.measurement import Window
from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..course.modal_test_trials import (
    BLOCK_TIP,
    CHAIN_TIP,
    FRF_TIP,
    METHOD_TIPS,
    NOTES_HTML,
    PROBLEMS,
    SHAPE_TIP,
    STRIP_TIP,
    TIPS,
    TRIALS,
)
from ..course.style import colors, role
from ..view_models import modal_test as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_modal_test import BLOCKS, Exciter
from ..view_models.modal_test import (
    ESTIMATORS,
    EXCITERS,
    HEADERS,
    METHODS,
    SPEEDS,
    WINDOWS,
    ModalTestState,
    ModesView,
)
from ..view_models.text import number as sig
from . import chain_page, coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FitColumns, FlowLayout, group, wrapped
from .lesson import Form, TrialBox, combo, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .modal_extraction import MacPlot
from .notes_view import NotesBrowser
from .panels import spin
from .plots import SteadyRange, decimate
from .random_chain_view import RandomChainView
from .scrub import Scrub
from .theming import add_legend, mute
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "ModalTestPage"]

OPENING = ModalTestState("", "")
BLOCK_EVERY = 0.2  # s (real) between redraws of the block filling
HOLD_FRAMES = 0.25  # s (real): a blow's arrow stays this long on the chain, however fast it runs
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
FORCES_TIP = (
    "<p>The forces on the struck (or shaken) mass now, a row each: the spring and the damper below it and above, "
    "the hammer's or the shaker's force, and friction's. The dashed row is their sum, m·ẍ. Slow the run to 1× to "
    "catch a blow.</p>"
)
STAB_TIP = (
    "<p>LSCF's poles at every model order: gray where a pole is new, orange where its frequency held from the "
    "order below, dark where its damping held too. The poles used are ringed. <b>Click</b> a pole to use it or drop "
    "it; the fitted FRF and the Modes tab follow.</p>"
)
HEADER_TIPS = (
    "Exact mode number; 'extra' is an identified mode that matches none (a noise or computational pole)",
    "The exact natural frequency |λ|/2π (Hz)",
    "The identified one (Hz)",
    "Its error",
    "The exact damping ratio −Re λ/|λ|",
    "The identified one",
    "Its error. Damping is always the hardest to measure.",
    "The modal assurance criterion between the identified and exact shapes at the accelerometers: 1, the same",
    "The modal phase collinearity of the identified shape: 1 when its entries lie on one line in the complex plane "
    "(a real mode), less the more they spread",
)


class ModalChainView(RandomChainView):
    """The chain under test, its accelerometers marked on their masses."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self.sensor_marks = pg.PlotDataItem(pen=None, symbol="s", symbolSize=9)
        self._sensors: tuple[int, ...] = ()
        super().__init__(parent)
        self.addItem(self.sensor_marks)
        self.sensor_marks.setZValue(9)
        self.setAccessibleName("The chain under test")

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


class ModalTestPage(QtWidgets.QWidget, LivePage):
    """The chain's element and the test on the left; the chain, its free body and the run in the center; the
    Measurement, Modes, Stabilization and Theory tabs on the right."""

    PLAYED_AFTER = 10.0  # s of run: a test needs a block or two to show what changed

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
        self._blocks = -1  # the run's block count when the Measurement tab was last drawn
        self._block_at = 0.0  # time.perf_counter() the block filling was last drawn
        self._modes: ModesView | None = None
        self._modes_key: tuple | None = None
        self._picked: tuple[tuple[int, float], ...] | None = None  # LSCF's poles picked by hand: (order, Hz)
        self.bindings = Bindings(ModalTestState, self)
        start = view.resolve(OPENING, ChainSystem.uniform())
        self.live = view.live(start)

        # --- left: the chain, the test, the Things to try
        chain = Form("The chain")
        self.dof = chain_page.dof_box(self)
        chain.add("Masses:", self.dof, chain_page.DOF_TIP)
        self.element = combo([], TIPS["element"])
        chain.add("Element:", self.element, TIPS["element"])
        self.element_m = chain.number("Its mass m:", GRIPS["mass"].low, GRIPS["mass"].high, 1.0, 3, " kg")
        self.element_k = chain.number("Its spring k:", GRIPS["stiffness"].low, GRIPS["stiffness"].high, 400, 1, " N/m")
        self.element_c = chain.number("Its damper c:", 0.0, GRIPS["damping"].high, 2.0, 3, " N·s/m")
        for box, tip in ((self.element_m, "element_m"), (self.element_k, "element_k"), (self.element_c, "element_c")):
            box.setToolTip(TIPS[tip])
            chain.label(box).setToolTip(TIPS[tip])
            box.valueChanged.connect(self._on_element_value)
        self.element.currentIndexChanged.connect(self._show_element)
        self.friction = chain.number("Friction:", 0.0, 100.0, 0.0, 2, " N", TIPS["friction"])

        test = Form("The test")
        self.exciter = combo([e.value for e in EXCITERS], TIPS["exciter"])
        test.add("Exciter:", self.exciter, TIPS["exciter"])
        self.at = combo([], TIPS["at"])
        test.add("On mass:", self.at, TIPS["at"])
        self.tip = test.number("Blow lasts:", 1.0, 500.0, 50.0, 0, " ms", TIPS["tip"])
        self.blow = test.number("Force:", 0.1, 1e5, 100.0, 1, " N", TIPS["blow"])
        self.sensor_row = FlowLayout()
        self.sensor_boxes: list[QtWidgets.QCheckBox] = []
        sensors = QtWidgets.QWidget()
        sensors.setLayout(self.sensor_row)
        sensors.setToolTip(TIPS["sensors"])
        test.add("Accelerometers:", sensors, TIPS["sensors"])
        self.block = combo([str(b) for b in BLOCKS], TIPS["block"])
        test.add("Block:", self.block, TIPS["block"])
        self.averages = QtWidgets.QSpinBox()
        self.averages.setRange(1, 50)
        self.averages.setKeyboardTracking(False)
        test.add("Averages:", self.averages, TIPS["averages"])
        self.info = note_label()
        test.row(self.info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each set going at once. Once you've run a test, some ask you to predict "
            "what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (chain, test, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the chain and its free body, the run, the strip, the readout
        self.chain_view = ModalChainView()
        self.chain_view.setToolTip(CHAIN_TIP)
        self.chain_view.setMinimumHeight(120)
        self.chain_view.grip_taken.connect(self._on_grip_taken)
        self.chain_view.grip_moved.connect(self._on_grip_moved)
        self.chain_view.picked.connect(self._on_picked)
        self.arrows_scale = ArrowScale(room=1.0)
        self.forces = FreeBodyView(name="The forces on the struck mass", tip=FORCES_TIP)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.chain_view, 3)
        body.addWidget(self.forces, 2)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.speed.setToolTip(
            "<p>Simulated seconds per second. A block lasts minutes on a lightly damped chain: run it fast to "
            "watch the average build; slow it to 1× to see a blow.</p>"
        )
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, nothing measured.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.hit_button = QtWidgets.QPushButton("Hit")
        self.hit_button.setToolTip(
            "<p>Strike the mass now. The hammer strikes on its own once each block is full and the ring has died; "
            "a blow of yours inside a block is a double hit, and the block is thrown away.</p>"
        )
        self.hit_button.clicked.connect(self.hit)
        self.again_button = QtWidgets.QPushButton("Measure again")
        self.again_button.setToolTip("<p>Empty the average and measure again, the chain ringing on.</p>")
        self.again_button.clicked.connect(self.measure_again)
        row.add(self.hit_button, self.again_button)

        self.force_plot = plot("Force", "N", "Time (s)", None, height=70)
        self.response_plot = plot("Acceleration", "m/s²", "Time (s)", None, height=90)
        for p, tip in ((self.force_plot, STRIP_TIP), (self.response_plot, STRIP_TIP)):
            p.setToolTip(tip)
            p.setMouseEnabled(x=False, y=False)
            p.enableAutoRange(x=False)
        self.force_plot.getAxis("bottom").setStyle(showValues=False)
        self.force_plot.setLabel("bottom", "")
        self.response_plot.setXLink(self.force_plot)
        self.strip_force = pg.PlotDataItem()
        self.strip_response = pg.PlotDataItem()
        self.force_plot.addItem(self.strip_force)
        self.response_plot.addItem(self.strip_response)
        self.force_y = SteadyRange(self.force_plot, "y")
        self.response_y = SteadyRange(self.response_plot, "y")
        self.marks = ChangeMarks(self.force_plot, self.response_plot)
        self.scrub = Scrub(self.force_plot, self.response_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addLayout(body, 3)
        cv.addLayout(row)
        cv.addWidget(self.force_plot, 2)
        cv.addWidget(self.response_plot, 3)
        cv.addWidget(self.readout)

        # --- right: the measurement
        meas = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(meas)
        self.shown = combo([], TIPS["shown"])
        self.shown.setAccessibleName("Show the response of")
        self.shown.setMinimumContentsLength(3)
        self.window_box = combo([w.value for w in WINDOWS], TIPS["window"])
        self.window_box.setAccessibleName("Window")
        self.window_box.setMinimumContentsLength(16)
        self.exp_end = spin(1.0, 100.0, 100.0, 0, " %")
        self.exp_end.setToolTip(TIPS["window"])
        self.exp_end.setAccessibleName("The exponential window at the block's end")
        self.estimator = combo([e.value for e in ESTIMATORS], TIPS["estimator"])
        self.estimator.setAccessibleName("Estimator")
        self.estimator.setMinimumContentsLength(14)
        self.force_noise = spin(0.0, 50.0, 0.0, 1, " %")
        self.force_noise.setToolTip(TIPS["noise"])
        self.force_noise.setAccessibleName("Noise on the force")
        self.response_noise = spin(0.0, 50.0, 0.0, 1, " %")
        self.response_noise.setToolTip(TIPS["noise"])
        self.response_noise.setAccessibleName("Noise on the responses")
        processing = FlowLayout()
        self.exp_group = group("to", self.exp_end, "at the end")
        processing.add(
            group("Show:", self.shown),
            group("Window:", self.window_box),
            self.exp_group,
            group("Estimator:", self.estimator),
            group("Noise, force:", self.force_noise),
            group("responses:", self.response_noise),
        )
        mv.addLayout(processing)
        self.block_plot = plot("Block", None, "Time in the block (s)", None, height=90)
        self.block_plot.setToolTip(BLOCK_TIP)
        self.block_plot.setMouseEnabled(x=False, y=False)
        self.block_force = pg.PlotDataItem()
        self.block_response = pg.PlotDataItem()
        self.block_window = pg.PlotDataItem()
        for item in (self.block_window, self.block_force, self.block_response):
            self.block_plot.addItem(item)
        self.block_plot.hideAxis("left")
        self.frf_plot = plot("|A|", "m/s²/N", "Frequency", "Hz", log_y=True, height=150)
        self.frf_plot.setToolTip(FRF_TIP)
        self.frf_plot.setMouseEnabled(x=False, y=False)
        self.frf_legend = add_legend(self.frf_plot.getPlotItem(), offset=(-10, 10))
        self.frf_exact = pg.PlotDataItem(name="exact")
        self.frf_estimate = pg.PlotDataItem(name="measured")
        self.frf_fit = pg.PlotDataItem(name="the modes' fit")
        for item in (self.frf_exact, self.frf_estimate, self.frf_fit):
            self.frf_plot.addItem(item)
        self.mode_lines: list[pg.InfiniteLine] = []
        self.phase_plot = plot("Phase", "°", "Frequency", "Hz", height=70)
        self.coherence_plot = plot("Coherence", None, "Frequency", "Hz", height=70)
        self.phase_exact = pg.PlotDataItem()
        self.phase_estimate = pg.PlotDataItem()
        self.coherence_item = pg.PlotDataItem()
        self.phase_plot.addItem(self.phase_exact)
        self.phase_plot.addItem(self.phase_estimate)
        self.coherence_plot.addItem(self.coherence_item)
        for p in (self.phase_plot, self.coherence_plot):
            p.setToolTip(FRF_TIP)
            p.setMouseEnabled(x=False, y=False)
            p.setXLink(self.frf_plot)
        self.coherence_plot.setYRange(0.0, 1.05, padding=0)
        self.phase_plot.setYRange(-185.0, 185.0, padding=0)
        decimate(self.frf_plot, self.phase_plot, self.coherence_plot, self.block_plot)
        self.frf_note = LiveLabel(wrap=True)
        mute(self.frf_note)
        mv.addWidget(self.block_plot, 2)
        mv.addWidget(self.frf_plot, 4)
        mv.addWidget(self.phase_plot, 2)
        mv.addWidget(self.coherence_plot, 2)
        mv.addWidget(self.frf_note)

        # --- right: the modes
        modes = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(modes)
        self.method = combo([m.value for m in METHODS], TIPS["method"])
        self.method.setAccessibleName("Method")
        self.method.setMinimumContentsLength(22)
        for i, m in enumerate(METHODS):
            self.method.setItemData(i, METHOD_TIPS[m], QtCore.Qt.ItemDataRole.ToolTipRole)
        self.order = QtWidgets.QSpinBox()
        self.order.setRange(4, 80)
        self.order.setKeyboardTracking(False)
        self.order.setToolTip(TIPS["order"])
        self.order.setAccessibleName("Highest model order")
        self.correct = QtWidgets.QCheckBox("Remove the window's damping")
        self.correct.setToolTip(TIPS["correct"])
        extraction = FlowLayout()
        self.order_group = group("Highest order:", self.order)
        self.real = QtWidgets.QCheckBox("Real modes")
        self.real.setToolTip(TIPS["real"])
        extraction.add(group("Method:", self.method), self.order_group, self.correct, self.real)
        dv.addLayout(extraction)
        self.table = QtWidgets.QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        for c, tip in enumerate(HEADER_TIPS):
            item = self.table.horizontalHeaderItem(c)
            if item is not None:
                item.setToolTip(tip)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAccessibleName("The modes found against the exact ones")
        FitColumns(self.table)
        self.modes_note = wrapped(muted=True)
        self.modes_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.mac = MacPlot()
        self.shape = QtWidgets.QSpinBox()
        self.shape.setRange(1, 1)
        self.shape.setToolTip(TIPS["shape"])
        self.shape.setAccessibleName("The identified mode whose shape is drawn")
        self.shape_plot = plot("Imaginary", None, "Real", None, height=200)
        self.shape_plot.setToolTip(SHAPE_TIP)
        self.shape_plot.setAspectLocked(True)
        self.shape_plot.setMouseEnabled(x=False, y=False)
        self.shape_line = pg.PlotDataItem()
        self.shape_exact = pg.PlotDataItem(pen=None, symbol="o", symbolSize=11)
        self.shape_found = pg.PlotDataItem(pen=None, symbol="o", symbolSize=6)
        for item in (self.shape_line, self.shape_exact, self.shape_found):
            self.shape_plot.addItem(item)
        shape_box = QtWidgets.QVBoxLayout()
        shape_box.addWidget(group("Shape of mode:", self.shape))
        shape_box.addWidget(self.shape_plot, 1)
        pictures = QtWidgets.QHBoxLayout()
        pictures.addLayout(shape_box, 1)
        pictures.addWidget(self.mac, 1)
        dv.addWidget(self.table, 3)
        dv.addWidget(self.modes_note)
        dv.addLayout(pictures, 3)

        # --- right: the stabilization diagram
        stab = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(stab)
        self.stab_plot = plot("Model order", None, "Frequency", "Hz", height=260)
        self.stab_plot.setToolTip(STAB_TIP)
        self.stab_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.stab_plot.getPlotItem(), offset=(-10, 10))
        self.stab_indicator = pg.PlotDataItem()
        self.stab_plot.addItem(self.stab_indicator)
        names = {Stability.NEW: "new", Stability.FREQUENCY: "f held", Stability.STABLE: "f and ζ held"}
        self.stab_points = {
            st: pg.ScatterPlotItem(size=7, name=names[st], symbol="o" if st is not Stability.FREQUENCY else "x")
            for st in Stability
        }
        for item in self.stab_points.values():
            self.stab_plot.addItem(item)
            item.sigClicked.connect(self._on_pole_clicked)
        self.stab_used = pg.ScatterPlotItem(size=14, symbol="o", brush=None, name="used")
        self.stab_plot.addItem(self.stab_used)
        self.stab_lines: list[pg.InfiniteLine] = []
        self.auto_button = QtWidgets.QPushButton("Pick automatically")
        self.auto_button.setToolTip("<p>One pole from each column that stays stable over five orders or more.</p>")
        self.auto_button.clicked.connect(self.auto_poles)
        self.clear_button = QtWidgets.QPushButton("Clear the poles")
        self.clear_button.setToolTip("<p>Use none, then click poles to add them one at a time.</p>")
        self.clear_button.clicked.connect(self.clear_poles)
        poles = FlowLayout()
        poles.add(self.auto_button, self.clear_button)
        self.stab_note = wrapped(muted=True)
        bv.addWidget(self.stab_plot, 1)
        bv.addLayout(poles)
        bv.addWidget(self.stab_note)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(meas), "Measurement")
        self.tabs.addTab(modes, "Modes")
        self.tabs.addTab(stab, "Stabilization")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(300, 680, 620))

        b = self.bindings
        b.bind("exciter", self.exciter, choices=EXCITERS)
        b.bind("block", self.block, choices=BLOCKS)
        b.bind("window", self.window_box, choices=WINDOWS)
        b.bind("estimator", self.estimator, choices=ESTIMATORS)
        b.bind("method", self.method, choices=METHODS)
        b.bind("speed", self.speed, choices=SPEEDS)
        for field, widget in (
            ("at", self.at),
            ("tip", self.tip),
            ("blow", self.blow),
            ("averages", self.averages),
            ("exp_end", self.exp_end),
            ("force_noise", self.force_noise),
            ("response_noise", self.response_noise),
            ("shown", self.shown),
            ("order", self.order),
            ("correct", self.correct),
            ("real", self.real),
            ("shape", self.shape),
            ("friction", self.friction),
            ("tab", self.tabs),
        ):
            b.bind(field, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Virtual modal test", self._tick, self._runs, self._sim_t)
        self._setup(start, ChainSystem.uniform(), start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the chain
    @property
    def system(self) -> ChainSystem:
        return self.live.system

    def set_system(self, system: ChainSystem, result: ModalResult | None = None) -> None:
        """A chain from the window (the Simulation page's): the page set up for it, as the trial showing says (or
        as it opens), at rest."""
        chosen = self.trials.combo.chosen()
        trial = TRIALS[chosen] if chosen is not None else OPENING
        self._setup(trial.with_system(None) if trial.chain() is None else trial, system, start=False)

    # ------------------------------------------------------------- the state
    def practice_state(self) -> ModalTestState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        state = self.bindings.read(OPENING).with_system(self.live.system)
        return replace(state, sensors=self._sensors_ticked())

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: ModalTestState) -> None:
        """A Thing to try on the chain the page has (or its own, this page's alone, as a live change is): set up as
        it says, and set going."""
        self._setup(t, t.chain() or self._frictionless(), start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = ModalTestState("", "", **setup)
        system = t.chain()
        if system is not None:
            chain_page.hand_over(self, system)
        self._setup(t, system or self._frictionless(), start=False)

    def _frictionless(self) -> ChainSystem:
        s = self.live.system
        return ChainSystem(s.masses, s.stiffness, s.damping)

    def _setup(self, t: ModalTestState, system: ChainSystem, start: bool) -> None:
        resolved = view.resolve(t, system)
        self._loading = True
        self._fill_lists(system.n)
        self.bindings.write(resolved)
        self._tick_sensors(resolved.sensors, system.n)
        self._loading = False
        self.live = view.live(resolved)
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._picked = None
        self._modes, self._modes_key = None, None
        self.chain_view.set_masses(self.live.system.masses)
        chain_page.show_count(self.dof, system.n)
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _fill_lists(self, n: int) -> None:
        """The mass lists for a chain of n."""
        self.shape.blockSignals(True)
        self.shape.setMaximum(n)  # a mode a mass at most; the plot clips to those found
        self.shape.blockSignals(False)
        for box, names in (
            (self.at, [f"m{i + 1}" for i in range(n)]),
            (self.shown, [f"m{i + 1}" for i in range(n)]),
            (self.element, [f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)]),
        ):
            if box.count() == n:
                continue
            current = box.currentIndex()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            box.setCurrentIndex(current if 0 <= current < n else n - 1)
            box.blockSignals(False)
        if len(self.sensor_boxes) != n:
            while self.sensor_boxes:
                old = self.sensor_boxes.pop()
                self.sensor_row.takeAt(self.sensor_row.count() - 1)
                old.deleteLater()
            for i in range(n):
                check = QtWidgets.QCheckBox(f"m{i + 1}")
                check.setChecked(True)
                check.setToolTip(TIPS["sensors"])
                check.setAccessibleName(f"An accelerometer on m{i + 1}")
                check.toggled.connect(self._on_sensor)
                self.sensor_row.addWidget(check)
                self.sensor_boxes.append(check)

    def _sensors_ticked(self) -> tuple[int, ...]:
        ticked = tuple(i for i, box in enumerate(self.sensor_boxes) if box.isChecked())
        return () if len(ticked) == len(self.sensor_boxes) else ticked

    def _tick_sensors(self, sensors: tuple[int, ...], n: int) -> None:
        for i, box in enumerate(self.sensor_boxes):
            set_quietly(box, not sensors or i in sensors)

    # ------------------------------------------------------------- what the reader changes
    def _on_sensor(self, *_: object) -> None:
        if self._loading:
            return
        if not any(box.isChecked() for box in self.sensor_boxes):  # one at least: the last one stays
            box = self.sender()
            if isinstance(box, QtWidgets.QCheckBox):
                set_quietly(box, True)
            return
        self._on_field("sensors")

    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        if field in ("tab", "speed"):
            self._draw_tab()
            return
        if field == "shape":  # only the picture
            if self.tabs.currentIndex() == view.TAB_MODES:
                self._draw_shape(self._modes_view())
            return
        own = self.practice_state()
        system = own.system()  # the run's chain, its friction the box's: on, changed or off
        state = view.resolve(own, system)
        if field in ("exciter", "sensors"):  # the exciter's usual window; a response that's measured
            if field == "exciter":
                state = view.resolve(replace(state, window=None, exp_end=100.0), system)
            self._loading = True
            self.bindings.write(state)
            self._loading = False
        if field == "method":
            self._picked = None
        view.configure(self.live, state)
        self.chain_view.set_masses(self.live.system.masses)
        self._handled()
        self._show_fields()
        self.redraw()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _show_fields(self) -> None:
        exciter = EXCITERS[self.exciter.currentIndex()]
        hammer = exciter is Exciter.HAMMER
        for w in (self.tip, self.hit_button):
            w.setEnabled(hammer)
        self.exp_group.setVisible(WINDOWS[self.window_box.currentIndex()] is Window.FORCE_EXPONENTIAL)
        self.order_group.setVisible(METHODS[self.method.currentIndex()] is Method.LSCF)
        self.correct.setVisible(WINDOWS[self.window_box.currentIndex()] is Window.FORCE_EXPONENTIAL)
        self.chain_view.set_sensors(self.live.sensors)
        self.info.setText(view.info(self.live))

    # ------------------------------------------------------------- the chain's element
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
        self._handled()
        self.live.set_system(ChainSystem(masses, springs, dampers, s.friction.copy()))
        self.chain_view.set_masses(self.live.system.masses)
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

    # ------------------------------------------------------------- the test
    def hit(self) -> None:
        """Strike the mass at the next step (a hammer test)."""
        self._handled()
        self.live.hit()

    def measure_again(self) -> None:
        """Empty the average and measure again, the chain ringing on."""
        self._handled()
        self.live.restart()
        self._picked = None
        self.redraw()

    def auto_poles(self) -> None:
        self._picked = None
        self._draw_tab()

    def clear_poles(self) -> None:
        self._picked = ()
        self._draw_tab()

    def _on_pole_clicked(self, _item, points, _event=None) -> None:
        if not len(points) or self._modes is None or self._modes.stabilization is None:
            return
        order, _ = points[0].data()
        x = float(points[0].pos().x())
        picked = list(self._picked) if self._picked is not None else self._used()
        near = [p for p in picked if p[0] == order and abs(p[1] - x) <= 1e-6 * max(x, 1.0)]
        if near:
            picked.remove(near[0])
        else:
            picked.append((int(order), x))
        self._picked = tuple(picked)
        self._draw_tab()

    def _used(self) -> list[tuple[int, float]]:
        """The poles used now, as (order, Hz)."""
        stab = self._modes.stabilization if self._modes is not None else None
        if stab is None:
            return []
        return [(int(o), float(x)) for x, o in zip(stab.used.x, stab.used.y, strict=True)]

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, nothing measured, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._picked = None
        self._stop()
        self.redraw()

    def _advance(self, duration: float) -> None:
        self.live.advance(duration)

    def frame_context(self) -> str:
        return f"{self.exciter.currentText()}, block {self.block.currentText()}, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        d = view.chain_view(self.live, at=t)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.forces.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.strip_force.setPen(pg.mkPen(c.force, width=1))
        self.strip_response.setPen(pg.mkPen(c.mass[0], width=1))
        self.block_force.setPen(pg.mkPen(c.force, width=1))
        self.block_response.setPen(pg.mkPen(c.mass[0], width=1))
        self.block_window.setPen(pg.mkPen(c.grey, width=1, style=DASH))
        self.frf_exact.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.frf_estimate.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.frf_fit.setPen(pg.mkPen(c.fit, width=1.5, style=DOT))
        self.phase_exact.setPen(pg.mkPen(c.strong, width=1.5, style=DASH))
        self.phase_estimate.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.coherence_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        for line in self.mode_lines:
            line.setPen(pg.mkPen(c.faint, width=1, style=DOT))
        self.stab_indicator.setPen(pg.mkPen(c.grey, width=1))
        self.stab_points[Stability.NEW].setBrush(pg.mkBrush(c.stab_new))
        self.stab_points[Stability.NEW].setPen(pg.mkPen(None))
        self.stab_points[Stability.FREQUENCY].setPen(pg.mkPen(c.stab_freq, width=1.5))
        self.stab_points[Stability.STABLE].setBrush(pg.mkBrush(c.stab_stable))
        self.stab_points[Stability.STABLE].setPen(pg.mkPen(None))
        self.stab_used.setPen(pg.mkPen(c.force, width=2))
        self.stab_used.setBrush(pg.mkBrush(None))
        self.frf_legend.setBrush(colors.legend_brush())
        self.mac.apply_theme()
        self.shape_line.setPen(pg.mkPen(c.grey, width=1, style=DASH))
        self.shape_found.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.shape_found.setSymbolPen(pg.mkPen(None))
        self.shape_exact.setSymbolBrush(pg.mkBrush(None))
        self.shape_exact.setSymbolPen(pg.mkPen(c.strong, width=1.5))
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self._blocks = -1
        self._block_at = 0.0
        self.force_y.reset()
        self.response_y.reset()
        self._draw_moving()
        self._draw_tab()

    def _draw_live(self, frame: bool = False) -> None:
        """What moves, and the tab showing when it has news: a block in, or the block filling."""
        live = self.live
        self._draw_moving()
        tab = self.tabs.currentIndex()
        if tab == view.TAB_MEASUREMENT:
            if len(live.blocks) != self._blocks:
                self._draw_measurement()
            elif not live.done and (not frame or time.perf_counter() - self._block_at >= BLOCK_EVERY):
                self._draw_block()
        elif tab in (view.TAB_MODES, view.TAB_STABILIZATION) and len(live.blocks) != self._blocks:
            self._draw_tab()

    def _draw_moving(self) -> None:
        """The chain, its free body, the strip, the clock and the readout."""
        live = self.live
        d = view.chain_view(live, hold=HOLD_FRAMES * self._speed() if self.running else 0.0)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale)
        self.forces.show(view.free_body(live, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        sv = view.strip(live, self.practice_state())
        self.strip_force.setData(*sv.force)
        self.strip_response.setData(*sv.response)
        self.force_plot.setXRange(*sv.span, padding=0)
        self.force_y.fit(-sv.force_top, sv.force_top)
        if sv.response_top > 0:
            self.response_y.fit(-sv.response_top, sv.response_top)
        self.response_plot.setLabel("left", sv.label, units="m/s²")
        self.marks.draw(list(live.edits), sv.span[0])
        self.readout.setText(view.readout(live))

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        self._blocks = len(self.live.blocks)
        if i == view.TAB_MEASUREMENT:
            self._draw_measurement()
        elif i == view.TAB_MODES:
            self._draw_modes()
        elif i == view.TAB_STABILIZATION:
            self._draw_stabilization()

    def _state(self) -> ModalTestState:
        return view.resolve(self.practice_state(), self.live.system)

    def _modes_view(self) -> ModesView:
        """The modes extracted, worked out again only when what they depend on changed."""
        s = self._state()
        key = (
            id(self.live.blocks[-1]) if self.live.blocks else None,
            len(self.live.blocks),
            self.live.processing,
            s.method,
            s.order,
            s.correct,
            s.real,
            s.window,
            s.exp_end,
            self._picked,
            self.live.test,
        )
        if self._modes is None or key != self._modes_key:
            self._modes = view.modes_view(self.live, s, self._picked)
            self._modes_key = key
        return self._modes

    def _draw_block(self) -> None:
        self._block_at = time.perf_counter()
        bv = view.block_view(self.live, self._state())
        self.block_force.setData(*bv.force)
        self.block_response.setData(*bv.response)
        self.block_window.setData(*bv.window)
        self.block_plot.setXRange(*bv.span, padding=0.01)

    def _draw_measurement(self) -> None:
        self._blocks = len(self.live.blocks)
        self._draw_block()
        s = self._state()
        fv = view.frf_view(self.live, s, self._modes_view() if self.live.done else None)
        self.frf_exact.setData(*fv.exact)
        self.frf_estimate.setData(*fv.estimate)
        self.frf_fit.setData(*fv.fit)
        self.phase_exact.setData(*fv.exact_phase)
        self.phase_estimate.setData(*fv.phase)
        self.coherence_item.setData(*fv.coherence)
        self.frf_plot.setXRange(*fv.band, padding=0)
        top = float(np.max(fv.exact.y)) if fv.exact.y.size else 1.0
        self.frf_plot.setYRange(np.log10(top) - 4, np.log10(top) + 0.5, padding=0)
        self.frf_plot.setTitle(fv.label, size="9pt")
        self._mode_lines(fv.modes)
        self.frf_note.setText(fv.note)

    def _mode_lines(self, modes: tuple[float, ...]) -> None:
        while len(self.mode_lines) < len(modes):
            line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(colors.faint, style=DOT))
            self.frf_plot.addItem(line, ignoreBounds=True)
            self.mode_lines.append(line)
        for i, line in enumerate(self.mode_lines):
            line.setVisible(i < len(modes))
            if i < len(modes):
                line.setValue(modes[i])

    def _draw_modes(self) -> None:
        mv = self._modes_view()
        self.table.setRowCount(len(mv.rows))
        for r, row in enumerate(mv.rows):
            for c, (text, name) in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if name:
                    item.setForeground(pg.mkColor(role(name)))
                self.table.setItem(r, c, item)
        self.mac.set_matrix(mv.macs, list(mv.found), list(mv.exact))
        self.modes_note.setText(mv.note)
        self._draw_shape(mv)

    def _draw_shape(self, mv: ModesView) -> None:
        sv = view.shape_view(mv, self.shape.value())
        self.shape_found.setData(*sv.found)
        self.shape_exact.setData(*sv.exact)
        self.shape_line.setData(*sv.line)
        self.shape_plot.setTitle(sv.title, size="9pt")
        self.shape_plot.setRange(xRange=(-1.2, 1.2), yRange=(-1.2, 1.2), padding=0)

    def _draw_stabilization(self) -> None:
        mv = self._modes_view()
        sv = mv.stabilization
        for line in self.stab_lines:
            self.stab_plot.removeItem(line)
        self.stab_lines = []
        if sv is None:
            for item in self.stab_points.values():
                item.setData([])
            self.stab_used.setData([])
            self.stab_indicator.setData([], [])
            self.stab_note.setText(
                "The diagram is LSCF's, once the averages are in." if self.live.done else mv.note.split("<br>")[0]
            )
            return
        for status, curve, ids in sv.points:
            self.stab_points[status].setData(
                [{"pos": (float(x), float(y)), "data": d} for x, y, d in zip(curve.x, curve.y, ids, strict=True)]
            )
        self.stab_used.setData(sv.used.x, sv.used.y)
        self.stab_indicator.setData(*sv.indicator)
        for r, f in enumerate(mv.exact_hz):
            if sv.band[0] <= f <= sv.band[1]:
                line = pg.InfiniteLine(
                    pos=f, angle=90, pen=pg.mkPen(colors.mode[r % len(colors.mode)], width=1, style=DOT)
                )
                self.stab_plot.addItem(line, ignoreBounds=True)
                self.stab_lines.append(line)
        self.stab_plot.setRange(xRange=sv.band, yRange=(0, sv.top + 1), padding=0.02)
        self.stab_note.setText(
            f"{len(sv.used.x)} poles used, {'picked by hand' if self._picked is not None else 'picked automatically'}"
            ". The mode indicator is drawn gray behind."
        )
