"""Operational modal analysis page (#478 Phase 5): the chain shaken by forces nobody measures, its modes found from
the accelerometers' signals alone, as the record comes in.

The chain is the Simulation page's, followed when it changes there; on this page it runs live
(`view_models/live_oma.LiveOma`): random forces at every mass or one, white or low-passed, and a machine's sine on m1
if one runs; m, k and c change as it runs, on the chain's handles and in the boxes, this page's copy only (the
record starts again on the new chain). Left: the chain's picked element, the test (where the forces act, their
spectrum, the machine, the accelerometers, the record's length, the block and the sensors' noise), then the Things
to try (their predictions asked once the reader has handled it). Center: the chain beside the picked mass's free
body (the ambient force drawn, never measured), the run's controls (Record again; Fit now runs SSI on the record so
far), the accelerometers' signals as they run, and what the record is doing. Right: the Spectrum (the singular
values building block by block, the peaks and their EFDD bells, the harmonics crossed out; a click adds or drops a
peak), the Modes (each exact mode against EFDD's and SSI's, side by side, and one peak's bell and autocorrelation),
SSI's Stabilization diagram (a click uses or drops a pole) and the Theory. The block and the noise reprocess the
record without recording again; SSI runs once the record is in, or on Fit now.

What the page shows is `view_models/oma.py`'s and `live_oma.py`'s; its trials, problems, tips and notes are
`course/oma_trials.py`'s (no Qt). The controls are bound to the state (`OmaState`) by `bindings.Bindings`, but for
the accelerometers' boxes, read and written by hand; the chain is read from the run, so Defaults round-trips.

Working on it: `tests/test_oma_page.py` (the page live: the record building, the live changes, the trials,
Defaults, peaks and poles picked), `test_live_oma.py` (the Qt-free run), `test_oma_view.py`, `test_readiness.py`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.identification import Stability
from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..core.oma import Colour
from ..course.oma_trials import (
    CHAIN_TIP,
    EFDD_TIP,
    FORCES_TIP,
    MODES_TIP,
    NOTES_HTML,
    PROBLEMS,
    STAB_TIP,
    STRIP_TIP,
    SV_TIP,
    TIPS,
    TRIALS,
)
from ..course.style import colors, role
from ..view_models import oma as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_oma import BLOCKS
from ..view_models.oma import COLOURS, HEADERS, SPEEDS, Analysis, OmaState, SsiFit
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
from .modal_test import ModalChainView
from .notes_view import NotesBrowser
from .panels import spin
from .plots import SteadyRange, decimate
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "OmaPage"]

OPENING = OmaState("", "")
DOT = QtCore.Qt.PenStyle.DotLine
DASH = QtCore.Qt.PenStyle.DashLine
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
PEAK_REACH = 0.04  # a click on s₁ within this fraction of a peak's frequency drops it; else adds the highest line


class OmaPage(QtWidgets.QWidget, LivePage):
    """The chain's element and the test on the left; the chain, its free body and the signals in the center; the
    Spectrum, Modes, Stabilization and Theory tabs on the right."""

    PLAYED_AFTER = 400.0  # s of run: two blocks in since the reader's change
    STEP = 10.0  # s: a test's step's slice (nothing is measured between frames)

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
        self._analysis: Analysis | None = None
        self._analysis_key: tuple | None = None
        self._ssi: SsiFit | None = None
        self._ssi_key: tuple | None = None
        self._peaks: tuple[float, ...] | None = None  # s₁'s peaks picked by hand (Hz); None: automatic
        self._poles: tuple[tuple[int, float], ...] | None = None  # SSI's poles picked by hand: (order, Hz)
        self._picks_for = -1  # the record the picks were made on
        self.bindings = Bindings(OmaState, self)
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
        self.element.currentIndexChanged.connect(self._on_element_picked)

        test = Form("The test")
        self.forces = combo([], TIPS["forces"])
        test.add("Forces on:", self.forces, TIPS["forces"])
        self.colour = combo([c.value for c in COLOURS], TIPS["colour"])
        self.colour.setAccessibleName("The forces' spectrum")
        self.colour.setMinimumContentsLength(8)
        self.corner = spin(0.05, 1e3, 1.6, 2, " Hz")
        self.corner.setToolTip(TIPS["colour"])
        self.corner.setAccessibleName("The low-pass's corner")
        test.add("Spectrum:", group(self.colour, "corner", self.corner), TIPS["colour"])
        self.machine_hz = spin(0.0, 1e3, 0.0, 3, " Hz")
        self.machine_hz.setToolTip(TIPS["machine"])
        self.machine_hz.setAccessibleName("The machine's frequency")
        self.machine_force = spin(0.0, 1e4, 1.0, 2, " N")
        self.machine_force.setToolTip(TIPS["machine"])
        self.machine_force.setAccessibleName("The machine's force")
        test.add("Machine on m1:", group(self.machine_hz, "at", self.machine_force), TIPS["machine"])
        self.sensor_row = FlowLayout()
        self.sensor_boxes: list[QtWidgets.QCheckBox] = []
        sensors = QtWidgets.QWidget()
        sensors.setLayout(self.sensor_row)
        sensors.setToolTip(TIPS["sensors"])
        test.add("Accelerometers:", sensors, TIPS["sensors"])
        self.duration = test.number("Record:", 10.0, 20_000.0, 3600.0, 0, " s", TIPS["duration"])
        self.block = combo([str(b) for b in BLOCKS], TIPS["block"])
        test.add("Block:", self.block, TIPS["block"])
        self.noise = test.number("Sensor noise:", 0.0, 500.0, 2.0, 1, " %", TIPS["noise"])
        self.info = note_label()
        test.row(self.info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each set going at once. Once you've watched a record build, some ask you "
            "to predict what you'll see first.</p>",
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
        self.free_body = FreeBodyView(name="The forces on the picked mass", tip=FORCES_TIP)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.chain_view, 3)
        body.addWidget(self.free_body, 2)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.speed.setToolTip(
            "<p>Simulated seconds per second. An hour's record takes 36 s at 100×; slow it to see the chain move.</p>"
        )
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, nothing recorded.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.again_button = QtWidgets.QPushButton("Record again")
        self.again_button.setToolTip("<p>Throw the record away and record again, the chain running on.</p>")
        self.again_button.clicked.connect(self.record_again)
        self.fit_button = QtWidgets.QPushButton("Fit now")
        self.fit_button.setToolTip(
            "<p>Run SSI-cov on the record so far (it runs on its own once the record is in).</p>"
        )
        self.fit_button.clicked.connect(self.fit_now)
        row.add(self.again_button, self.fit_button)

        self.strip_plot = plot("Acceleration", "m/s²", "Time (s)", None, height=120)
        self.strip_plot.setToolTip(STRIP_TIP)
        self.strip_plot.setTitle("Recorded: the accelerations alone, never the forces", size="9pt")
        self.strip_plot.setMouseEnabled(x=False, y=False)
        self.strip_plot.enableAutoRange(x=False)
        self.strip_items: list[pg.PlotDataItem] = []
        self._strip_roles: list[str] = []  # each curve's color now: a pen is made only when it changes
        self.strip_y = SteadyRange(self.strip_plot, "y")
        self.start_line = pg.InfiniteLine(angle=90, movable=False)
        self.strip_plot.addItem(self.start_line, ignoreBounds=True)
        self.marks = ChangeMarks(self.strip_plot)
        self.scrub = Scrub(self.strip_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addLayout(body, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip_plot, 3)
        cv.addWidget(self.readout)

        # --- right: the spectrum
        spectrum = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(spectrum)
        self.sv_plot = plot("Singular value", None, "Frequency", "Hz", log_y=True, height=260)
        self.sv_plot.setToolTip(SV_TIP)
        self.sv_plot.setMouseEnabled(x=False, y=False)
        self.sv_plot.scene().sigMouseClicked.connect(self._on_sv_click)
        self.sv_legend = add_legend(self.sv_plot.getPlotItem(), offset=(-10, 10))
        self.sv_first = pg.PlotDataItem(name="s₁")
        self.sv_rest: list[pg.PlotDataItem] = []
        self.sv_plot.addItem(self.sv_first)
        self.sv_dynamic: list = []  # the bells, peaks, labels and exact lines, drawn again with each block
        self.sv_note = wrapped(muted=True)
        sv.addWidget(self.sv_plot, 1)
        sv.addWidget(self.sv_note)

        # --- right: the modes
        modes = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(modes)
        self.table = QtWidgets.QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        self.table.setToolTip(MODES_TIP)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAccessibleName("The modes found by EFDD and SSI against the exact ones")
        FitColumns(self.table)
        self.modes_note = wrapped(muted=True)
        self.modes_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.mode = QtWidgets.QSpinBox()
        self.mode.setRange(1, 1)
        self.mode.setToolTip(TIPS["mode"])
        self.mode.setAccessibleName("The peak whose EFDD fit is drawn")
        self.bell_plot = plot("s₁", None, "Frequency", "Hz", log_y=True, height=110)
        self.correlation_plot = plot("Autocorrelation", None, "Lag", "s", height=150)
        for p in (self.bell_plot, self.correlation_plot):
            p.setToolTip(EFDD_TIP)
            p.setMouseEnabled(x=False, y=False)
        self.bell_near = pg.PlotDataItem()
        self.bell_lines = pg.PlotDataItem()
        self.bell_plot.addItem(self.bell_near)
        self.bell_plot.addItem(self.bell_lines)
        self.corr_curve = pg.PlotDataItem()
        self.corr_extremes = pg.PlotDataItem(pen=None, symbol="o", symbolSize=7)
        self.corr_upper = pg.PlotDataItem()
        self.corr_lower = pg.PlotDataItem()
        for item in (self.corr_curve, self.corr_upper, self.corr_lower, self.corr_extremes):
            self.correlation_plot.addItem(item)
        self.efdd_note = wrapped(muted=True)
        self.efdd_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        mv.addWidget(self.table, 3)
        mv.addWidget(self.modes_note)
        mv.addWidget(group("EFDD of peak:", self.mode))
        mv.addWidget(self.bell_plot, 2)
        mv.addWidget(self.correlation_plot, 3)
        mv.addWidget(self.efdd_note)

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
        self.auto_button.setToolTip(
            "<p>Forget the peaks and poles picked by hand: s₁'s most prominent peaks, and one pole from each column "
            "that stays stable over five orders or more.</p>"
        )
        self.auto_button.clicked.connect(self.auto_pick)
        poles = FlowLayout()
        poles.add(self.auto_button)
        self.stab_note = wrapped(muted=True)
        self.stab_note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        bv.addWidget(self.stab_plot, 1)
        bv.addLayout(poles)
        bv.addWidget(self.stab_note)

        decimate(self.strip_plot, self.sv_plot, self.bell_plot, self.correlation_plot)
        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(spectrum, "Spectrum")
        self.tabs.addTab(ColumnScroll(modes), "Modes")
        self.tabs.addTab(stab, "Stabilization")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(300, 680, 620))

        b = self.bindings
        b.bind("colour", self.colour, choices=COLOURS)
        b.bind("block", self.block, choices=BLOCKS)
        b.bind("speed", self.speed, choices=SPEEDS)
        for field, widget in (
            ("forces", self.forces),
            ("corner", self.corner),
            ("machine_hz", self.machine_hz),
            ("machine_force", self.machine_force),
            ("duration", self.duration),
            ("noise", self.noise),
            ("mode", self.mode),
            ("tab", self.tabs),
        ):
            b.bind(field, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Operational modal analysis", self._tick, self._runs, self._sim_t)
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
    def practice_state(self) -> OmaState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        state = self.bindings.read(OPENING).with_system(self.live.system)
        return replace(state, sensors=self._sensors_ticked())

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: OmaState) -> None:
        """A Thing to try on the chain the page has (or its own): set up as it says, and set going."""
        self._setup(t, t.chain() or self.live.system, start=True)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings, at rest."""
        self.trials.combo.unpick()
        t = OmaState("", "", **setup)
        system = t.chain()
        if system is not None:
            chain_page.hand_over(self, system)
        self._setup(t, system or self.live.system, start=False)

    def _setup(self, t: OmaState, system: ChainSystem, start: bool) -> None:
        resolved = view.resolve(t, system)
        self._loading = True
        self._fill_lists(system.n)
        self.bindings.write(resolved)
        self._tick_sensors(resolved.sensors)
        self._loading = False
        self.live = view.live(resolved)
        self.arrows_scale = ArrowScale(room=1.0)
        self._handled_at = None
        self._forget()
        self.chain_view.set_masses(self.live.system.masses)
        chain_page.show_count(self.dof, system.n)
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _forget(self) -> None:
        """What was worked out from the run: worked out again."""
        self._analysis = self._ssi = None
        self._analysis_key = self._ssi_key = self._drawn = None
        self._peaks = self._poles = None

    def _fill_lists(self, n: int) -> None:
        """The mass lists for a chain of n."""
        for box, names in (
            (self.forces, ["every mass"] + [f"m{i + 1}" for i in range(n)]),
            (self.element, [f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)]),
        ):
            if box.count() == len(names):
                continue
            current = box.currentIndex()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            box.setCurrentIndex(current if 0 <= current < len(names) else 0)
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

    def _tick_sensors(self, sensors: tuple[int, ...]) -> None:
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
        if field == "mode":  # only the EFDD pictures
            if self.tabs.currentIndex() == view.TAB_MODES:
                self._draw_efdd(self._analysis_now())
            return
        view.configure(self.live, view.resolve(self.practice_state(), self.live.system))
        self.chain_view.set_masses(self.live.system.masses)
        self._handled()
        self._show_fields()
        self.redraw()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _show_fields(self) -> None:
        self.corner.setEnabled(COLOURS[self.colour.currentIndex()] is Colour.LOW_PASS)
        self.machine_force.setEnabled(self.machine_hz.value() > 0)
        self.chain_view.set_sensors(self.live.sensors)
        self.info.setText(view.info(self.live))

    # ------------------------------------------------------------- the chain's element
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
        self._handled()
        self.live.set_system(ChainSystem(masses, springs, dampers))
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

    # ------------------------------------------------------------- the record
    def record_again(self) -> None:
        """Throw the record away and record again, the chain running on."""
        self._handled()
        self.live.restart()
        self.redraw()

    def fit_now(self) -> None:
        """SSI on the record so far."""
        self._handled()
        self._fit_ssi()
        self._draw_tab()

    def auto_pick(self) -> None:
        self._peaks = self._poles = None
        self._ssi_key = None
        self._draw_tab()

    def _picks(self) -> None:
        """The picks by hand belong to the record they were made on."""
        if self._picks_for != self.live.records:
            self._picks_for = self.live.records
            self._peaks = self._poles = None
            self._ssi, self._ssi_key = None, None

    def _analysis_now(self) -> Analysis:
        """FDD and EFDD on the blocks in, worked out again only when what they depend on changed."""
        self._picks()
        spectra = self.live.spectra()
        key = (
            self.live.records,
            spectra.blocks if spectra is not None else 0,
            self.live.processing,
            self.live.ambient,
            self._peaks,
        )
        if self._analysis is None or key != self._analysis_key:
            self._analysis = view.analyze(self.live, self._peaks)
            self._analysis_key = key
        return self._analysis

    def _fit_ssi(self) -> None:
        self._picks()
        self._ssi = view.ssi_fit(self.live, self._poles)
        self._ssi_key = self._ssi_wanted()

    def _ssi_wanted(self) -> tuple:
        return (self.live.records, self.live.done, self.live.processing, self.live.ambient, self._poles)

    def _ssi_now(self) -> SsiFit | None:
        """SSI's fit: run on its own once the record is in; a Fit now's kept while the record goes on, till
        something it depends on changes."""
        self._picks()
        if self._ssi_key != self._ssi_wanted():
            if self.live.done:
                self._fit_ssi()
            else:
                self._ssi, self._ssi_key = None, None
        return self._ssi

    def _on_sv_click(self, event) -> None:
        a = self._analysis
        if a is None or a.fdd is None:
            return
        vb = self.sv_plot.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(event.scenePos()):
            return
        x = float(vb.mapSceneToView(event.scenePos()).x())
        peaks = list(self._peaks) if self._peaks is not None else [m.peak_hz for m in a.modes]
        reach = PEAK_REACH * max(x, 0.1)
        near = [p for p in peaks if abs(p - x) <= reach]
        if near:
            peaks.remove(min(near, key=lambda p: abs(p - x)))
        else:
            f = a.fdd.freqs
            window = np.flatnonzero((f >= x - reach) & (f <= x + reach) & (f > 0))
            if not window.size:
                return
            peaks.append(float(f[window[np.argmax(a.fdd.s[window, 0])]]))
        self._handled()
        self._peaks = tuple(sorted(peaks))
        self._draw_tab()

    def _on_pole_clicked(self, _item, points, _event=None) -> None:
        ssi = self._ssi
        if not len(points) or ssi is None:
            return
        order, _ = points[0].data()
        x = float(points[0].pos().x())
        picked = (
            list(self._poles)
            if self._poles is not None
            else [(o, abs(ssi.stab.pole(o, i)) / (2 * math.pi)) for o, i in ssi.poles]
        )
        near = [p for p in picked if p[0] == order and abs(p[1] - x) <= 1e-6 * max(x, 1.0)]
        if near:
            picked.remove(near[0])
        else:
            picked.append((int(order), x))
        self._handled()
        self._poles = tuple(picked)
        self._fit_ssi()
        self._draw_tab()

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()
        self.scrub.hide()

    def reset(self) -> None:
        """Back to rest at t = 0, nothing recorded, waiting."""
        self.live.reset()
        self.arrows_scale = ArrowScale(room=1.0)
        self._forget()
        self._stop()
        self.redraw()

    def frame_context(self) -> str:
        return f"forces on {self.forces.currentText()}, block {self.block.currentText()}, {sig(self._speed())}×"

    def _on_scrubbed(self, t: float) -> None:
        d = view.chain_view(self.live, self.element.currentIndex(), at=t)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.free_body.apply_theme()
        self.marks.apply_theme()
        self.scrub.apply_theme()
        self.start_line.setPen(pg.mkPen(c.muted, width=1, style=DOT))
        self.sv_first.setPen(pg.mkPen(c.strong, width=2))
        self.sv_legend.setBrush(colors.legend_brush())
        self.bell_near.setPen(pg.mkPen(c.grey, width=1))
        self.corr_curve.setPen(pg.mkPen(c.strong, width=1.5))
        self.corr_extremes.setSymbolBrush(pg.mkBrush(c.background))
        self.stab_indicator.setPen(pg.mkPen(c.grey, width=1))
        self.stab_points[Stability.NEW].setBrush(pg.mkBrush(c.stab_new))
        self.stab_points[Stability.NEW].setPen(pg.mkPen(None))
        self.stab_points[Stability.FREQUENCY].setPen(pg.mkPen(c.stab_freq, width=1.5))
        self.stab_points[Stability.STABLE].setBrush(pg.mkBrush(c.stab_stable))
        self.stab_points[Stability.STABLE].setPen(pg.mkPen(None))
        self.stab_used.setPen(pg.mkPen(c.force, width=2))
        self.stab_used.setBrush(pg.mkBrush(None))
        self._strip_roles = []  # the strip's pens made again in the next draw
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self._drawn = None
        self.strip_y.reset()
        self._draw_moving()
        self._draw_tab()

    def _draw_live(self, frame: bool = False) -> None:
        """What moves, and the tab showing when it has news: a block in, or the record done."""
        self._draw_moving()
        if self._news() != self._drawn:
            self._draw_tab()

    def _news(self) -> tuple:
        spectra = self.live.spectra()
        return (self.live.records, spectra.blocks if spectra is not None else 0, self.live.done)

    def _draw_moving(self) -> None:
        """The chain, its free body, the strip, the clock and the readout."""
        live = self.live
        element = self.element.currentIndex()
        d = view.chain_view(live, element)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale)
        self.free_body.show(view.free_body(live, element, self.arrows_scale))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        sv = view.strip(live)
        while len(self.strip_items) < len(sv.signals):
            item = pg.PlotDataItem()
            self.strip_plot.addItem(item)
            self.strip_items.append(item)
        roles = [name for _, name in sv.signals]
        if roles != self._strip_roles:
            self._strip_roles = roles
            for item, name in zip(self.strip_items, roles, strict=False):
                item.setPen(pg.mkPen(role(name), width=1))
        for k, item in enumerate(self.strip_items):
            item.setData(*(sv.signals[k][0] if k < len(sv.signals) else ([], [])))
        self.strip_plot.setXRange(*sv.span, padding=0)
        if sv.top > 0:
            self.strip_y.fit(-sv.top, sv.top)
        self.start_line.setVisible(sv.record_from is not None)
        if sv.record_from is not None:
            self.start_line.setValue(sv.record_from)
        self.marks.draw(list(live.edits), sv.span[0])
        self.readout.setText(view.readout(live))

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        self._drawn = self._news()
        i = self.tabs.currentIndex()
        if i == view.TAB_SPECTRUM:
            self._draw_spectrum()
        elif i == view.TAB_MODES:
            self._draw_modes()
        elif i == view.TAB_STABILIZATION:
            self._draw_stabilization()

    def _draw_spectrum(self) -> None:
        sv = view.spectrum_view(self.live, self._analysis_now())
        p = self.sv_plot
        for item in self.sv_dynamic:
            p.removeItem(item)
        self.sv_dynamic = []
        self.sv_first.setData(*sv.first)
        while len(self.sv_rest) < len(sv.rest):
            item = pg.PlotDataItem()
            p.addItem(item)
            if not self.sv_rest:
                self.sv_legend.addItem(item, "s₂, s₃, …")
            self.sv_rest.append(item)
        for k, item in enumerate(self.sv_rest):
            item.setPen(pg.mkPen(colors.grey, width=1))
            item.setData(*(sv.rest[k] if k < len(sv.rest) else ([], [])))
        floor = math.log10(sv.floor)

        def add(item) -> None:
            p.addItem(item)
            self.sv_dynamic.append(item)

        for curve, name in sv.bells:
            c = pg.mkColor(role(name))
            c.setAlpha(80)
            add(pg.PlotDataItem(*curve, pen=None, fillLevel=floor, brush=pg.mkBrush(c)))
        for f, s, name in sv.peaks:
            add(
                pg.PlotDataItem(
                    [f],
                    [s],
                    pen=None,
                    symbol="o",
                    symbolSize=9,
                    symbolPen=pg.mkPen(role(name), width=2),
                    symbolBrush=pg.mkBrush(colors.background),
                )
            )
        hi = sv.band[1]
        for f, s, label in sv.harmonics:
            add(
                pg.PlotDataItem(
                    [f], [s], pen=None, symbol="x", symbolSize=14, symbolPen=pg.mkPen(colors.force, width=2)
                )
            )
            text = pg.TextItem(label, color=colors.force, anchor=(1 if f > 0.6 * hi else 0, 1))
            text.setPos(f, math.log10(s))
            add(text)
        for k, f in enumerate(sv.exact):
            add(
                pg.InfiniteLine(
                    f,
                    angle=90,
                    label=str(k + 1),
                    labelOpts={"position": 0.95, "color": colors.muted},
                    pen=pg.mkPen(colors.muted, width=1, style=DOT),
                )
            )
        p.setXRange(*sv.band, padding=0)
        p.setYRange(floor, math.log10(sv.top), padding=0)
        self.sv_note.setText(sv.note)

    def _draw_modes(self) -> None:
        a = self._analysis_now()
        mv = view.modes_view(self.live, a, self._ssi_now())
        self.table.setRowCount(len(mv.rows))
        for r, row in enumerate(mv.rows):
            for c, (text, name, tip) in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if name:
                    item.setForeground(pg.mkColor(role(name)))
                if tip:
                    item.setToolTip(tip)
                self.table.setItem(r, c, item)
        self.modes_note.setText(mv.note)
        self.mode.blockSignals(True)
        self.mode.setMaximum(max(mv.count, 1))
        self.mode.blockSignals(False)
        self._draw_efdd(a)

    def _draw_efdd(self, a: Analysis) -> None:
        ev = view.efdd_view(a, self.mode.value())
        color = role(ev.role)
        self.bell_near.setData(*ev.near)
        self.bell_lines.setData(*ev.bell)
        self.bell_lines.setPen(pg.mkPen(color, width=2))
        self.corr_curve.setData(*ev.correlation)
        self.corr_extremes.setData(*ev.extremes)
        self.corr_extremes.setSymbolPen(pg.mkPen(color, width=1.5))
        pen = pg.mkPen(color, width=1, style=DASH)
        self.corr_upper.setPen(pen)
        self.corr_lower.setPen(pen)
        self.corr_upper.setData(*ev.envelope)
        self.corr_lower.setData(ev.envelope.x, -ev.envelope.y)
        self.correlation_plot.setXRange(0.0, ev.span, padding=0)
        self.efdd_note.setText(ev.note)

    def _draw_stabilization(self) -> None:
        sv = view.ssi_view(self.live, self._analysis_now(), self._ssi_now())
        for line in self.stab_lines:
            self.stab_plot.removeItem(line)
        self.stab_lines = []
        self.stab_note.setText(sv.note)
        d = sv.diagram
        if d is None:
            for item in self.stab_points.values():
                item.setData([])
            self.stab_used.setData([])
            self.stab_indicator.setData([], [])
            return
        for status, curve, ids in d.points:
            self.stab_points[status].setData(
                [{"pos": (float(x), float(y)), "data": i} for x, y, i in zip(curve.x, curve.y, ids, strict=True)]
            )
        self.stab_used.setData(d.used.x, d.used.y)
        self.stab_indicator.setData(*d.indicator)
        for r, f in enumerate(sv.exact):
            if d.band[0] <= f <= d.band[1]:
                line = pg.InfiniteLine(
                    pos=f, angle=90, pen=pg.mkPen(colors.mode[r % len(colors.mode)], width=1, style=DOT)
                )
                self.stab_plot.addItem(line, ignoreBounds=True)
                self.stab_lines.append(line)
        self.stab_plot.setRange(xRange=d.band, yRange=(0, d.top + 1), padding=0.02)
