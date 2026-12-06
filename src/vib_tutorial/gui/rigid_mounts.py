"""Rigid body on mounts page (#478): a box on four mounts in 3D, carrying a spinning disc, live.

The box is stepped as it runs (`view_models/live_mounts.LiveMounts`: its six motions about its center of mass and
the disc's spin, exactly), not a mode animated at a pace of its own or a response played back. Left: the box (its
mass, size and where its center of mass sits over the mounts), the mounts (their spacing, depth below the center
of mass, tilt, stiffness along and across, damping), the disc (its load, an unbalance or a firing torque, its
speed with Run up / Run down, its axis's tilt and its inertia), then the Things to try (setups to go back to; their
predictions asked once the reader has handled it). Center: the box in 3D (`mounts_view.MountView`: pull it and
let go, or drag its grips as it runs), the forces on it beside it (`mounts_view.ForcesView`), the run's controls,
the modes table (a row lets the box go in that mode), and its motion's time plots, which keep what came before a
change with the change marked. Right: the Frequencies tab (a point lands for each mode as the reader changes what
it's plotted against), the Elastic center, the Floor force built as the speed runs up and down, and the Theory.

What the page shows is `view_models/mounts.py`'s and `live_mounts.py`'s; its trials, problems, tips and notes are
`mounts_trials.py`'s (no Qt). The controls are bound to the state (`MountsTrial`) by `bindings.Bindings`, so
Defaults round-trips by construction.

Working on it: `tests/test_mounts_page.py` (the page live: a run up building the floor force, a row released, the
grips, a pull, a change mid-run, points landing, predictions after play), `test_live_mounts.py` (the Qt-free run),
`test_mounts_view.py` (the panels), `test_readiness.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.rigid_mounts import DOF, EXCITATIONS, TWO_PI, Excitation, elastic_centre
from ..course.mounts_trials import (
    CENTRE_TIP,
    FORCE_TIP,
    FORCES_TIP,
    FREQUENCIES_TIP,
    NOTES_HTML,
    PROBLEMS,
    STRIP_TIP,
    TABLE_TIP,
    TIPS,
    TRIALS,
    VIEW_TIP,
)
from ..course.style import colors
from ..view_models import mounts as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_mounts import COL, LiveMounts, by_speed
from ..view_models.mounts import AGAINST, START_RUN, START_RUN_UP, TAB_CENTRE, TAB_FORCE, TAB_FREQUENCIES, MountsTrial
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .layouts import FitColumns, FlowLayout, form_layout
from .lesson import (
    ActionToggle,
    Form,
    LiveLabel,
    TrialBox,
    column,
    combo,
    marker,
    note_label,
    plot,
    set_quietly,
    three_panes,
)
from .live_parts import ChangeMarks, run_row
from .mounts_view import SPRING, ForcesView, MountView
from .notes_view import NotesBrowser
from .plots import decimate
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "THEORY_HTML", "TRIALS", "MountsPage"]

THEORY_HTML = NOTES_HTML
STRIP_SECONDS = 6.0  # the time plots' window
PEAK_SECONDS = 2.0  # the drawing's magnification fits the largest motion this recent
SWING = 0.05  # m: the largest recent motion of a corner, as drawn
MAX_MAGNIFICATION = 1e5
RELEASE = 0.005  # m: a mode let go with its farthest corner this far from rest
FORCE_EVERY = 0.1  # s of run between the Floor force tab's redraws
TABLE_EVERY = 0.2  # s of run between the modes table's updates while the speed changes
SPEED_POINT = 0.01  # against the speed: a point lands each time it has moved this fraction
PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on
LAYOUT_FIELDS = (
    "mass",
    "length",
    "width",
    "height",
    "offset",
    "span",
    "track",
    "drop",
    "tilt",
    "stiffness",
    "shear_ratio",
    "zeta",
)
DRIVE_FIELDS = ("excitation", "unbalance", "torque", "crank", "spin_inertia")
GRIPS = {"mass": Grip("mass", 0.5, 1000.0, per=0.15)}
TWO_PI_RPM = TWO_PI / 60.0


class MountsPage(QtWidgets.QWidget):
    """The box's controls on the left, the live box and its modes in the center, the tabs on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = LiveMounts()
        self.points: list[view.Point] = []
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self.disc = (MountsTrial("", "").at_x, MountsTrial("", "").at_z)  # where the disc sits: its grip sets it
        self.magnification = 1.0
        self._handled_at: float | None = None
        self._grip_start: MountsTrial | None = None
        self._pull_from: np.ndarray | None = None
        self._forced_at = -1.0
        self._tabled_at = -1.0
        self._tabled_rpm = -1.0
        self._pointed_rpm = -1.0
        self._force_since = 0.0
        self.bindings = Bindings(MountsTrial, self)

        # --- left: the box, its mounts, its disc, then the Things to try
        body = Form("Box")
        self.mass = body.number("Mass m:", 0.5, 1000.0, 20.0, 1, " kg", TIPS["mass"])
        self.length = body.number("Length l:", 50.0, 3000.0, 600.0, 0, " mm", TIPS["length"])
        self.body_width = body.number("Width w:", 50.0, 3000.0, 500.0, 0, " mm", TIPS["width"])
        self.body_height = body.number("Height h:", 50.0, 3000.0, 600.0, 0, " mm", TIPS["height"])
        self.offset = body.number("Center of mass ahead:", -1000.0, 1000.0, 0.0, 1, " mm", TIPS["offset"])

        mounts = Form("Mounts")
        self.span = mounts.number("Fore and aft, half s<sub>x</sub>:", 10.0, 3000.0, 250.0, 0, " mm", TIPS["span"])
        self.track = mounts.number("Either side, half s<sub>y</sub>:", 10.0, 3000.0, 120.0, 0, " mm", TIPS["track"])
        self.drop = mounts.number("Below the center of mass d:", -500.0, 500.0, 0.0, 1, " mm", TIPS["drop"])
        self.tilt = mounts.number("Tilt toward the middle β:", 0.0, 80.0, 0.0, 2, "°", TIPS["tilt"])
        self.stiffness = mounts.number("Stiffness along, k<sub>a</sub>:", 0.1, 1e5, 50.0, 1, " kN/m", TIPS["stiffness"])
        self.shear = mounts.number("Across over along, ρ<sub>s</sub>:", 0.01, 1.0, 0.25, 2, "", TIPS["shear"])
        self.zeta = mounts.number("Damping ζ:", 0.0, 1.0, 0.05, 3, "", TIPS["zeta"])
        self.focus_info = note_label()
        mounts.row(self.focus_info)

        disc = Form("Disc")
        self.disc_form = disc
        self.excitation = combo([e.value for e in EXCITATIONS], TIPS["excitation"])
        disc.add("Load:", self.excitation, TIPS["excitation"])
        self.rpm = disc.number("Speed:", 0.0, 20000.0, 1500.0, 0, " rpm", TIPS["rpm"])
        self.unbalance = disc.number("Unbalance mₑe:", 0.0, 1000.0, 2.0, 2, " kg·mm", TIPS["unbalance"])
        self.torque = disc.number("Torque τ:", 0.0, 1e5, 10.0, 1, " N·m", TIPS["torque"])
        self.crank = disc.number("Axis tilt γ:", -80.0, 80.0, 0.0, 1, "°", TIPS["crank"])
        self.spin = disc.number("Its inertia J<sub>p</sub>:", 0.0, 10.0, 0.1, 3, " kg·m²", TIPS["spin"])
        self.ramp = disc.number("Run up/down in:", 0.1, 600.0, 6.0, 1, " s", TIPS["ramp"])
        self.run_up = ActionToggle("Run up", "Running up: click to hold")
        self.run_up.setToolTip(TIPS["run_up"])
        self.run_up.toggled.connect(self._on_run_up)
        self.run_down = ActionToggle("Run down", "Running down: click to hold")
        self.run_down.setToolTip(TIPS["run_down"])
        self.run_down.toggled.connect(self._on_run_down)
        ramps = FlowLayout()
        ramps.add(self.run_up, self.run_down)
        disc.row(ramps)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the box, some "
            "ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (body, mounts, disc, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the box and its forces, the run, the modes, the time plots
        self.view = MountView()
        self.view.setToolTip(VIEW_TIP)
        self.view.setMinimumHeight(150)
        self.view.grabbed.connect(self._on_grabbed)
        self.view.pulled.connect(self._on_pulled)
        self.view.released.connect(self._on_let_go)
        self.view.grip_taken.connect(self._on_grip_taken)
        self.view.grip_moved.connect(self._on_grip_moved)
        self.view.turned.connect(self._on_turned)
        self.forces = ForcesView()
        self.forces.setToolTip(FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the disc stopped; the landed points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.table = QtWidgets.QTableWidget(6, 9)
        self.table.setToolTip(TABLE_TIP)
        self.table.setAccessibleName("The six modes")
        self.table.setHorizontalHeaderLabels(["Mode", "f (Hz)", *DOF, "driven"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(self.table.fontMetrics().lineSpacing() + 6)  # compact rows
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        FitColumns(self.table)
        self.table.cellClicked.connect(self._on_row)
        self.modes_note = note_label()

        self.moves = plot("", "m", "Time", "s", height=70)  # units only: a title cut short on a short plot
        self.turns = plot("", "rad", "Time", "s", height=70)
        for p in (self.moves, self.turns):
            p.setToolTip(STRIP_TIP)
            p.setMouseEnabled(x=False, y=False)
            add_legend(p.getPlotItem(), offset=(10, 5), colCount=3)
        self.turns.setXLink(self.moves)
        self.dof_items = [pg.PlotDataItem(name=name) for name in DOF]
        for i, item in enumerate(self.dof_items):
            (self.moves if i < 3 else self.turns).addItem(item)
        decimate(self.moves, self.turns)
        self.marks = ChangeMarks(self.moves, self.turns)
        self.scrub = Scrub(self.moves, self.turns)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.view, 1)
        top.addWidget(self.forces, 1)
        cv.addLayout(top, 4)
        cv.addLayout(row)
        cv.addWidget(self.table)
        cv.addWidget(self.modes_note)
        cv.addWidget(self.moves, 2)
        cv.addWidget(self.turns, 2)
        cv.addWidget(self.readout)

        # --- right: Frequencies, Elastic center, Floor force, Theory
        self.against = combo([a.value for a in AGAINST], TIPS["against"])
        self.curves = QtWidgets.QCheckBox("Show the curves")
        self.curves.setToolTip(TIPS["curves"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Forget the landed points.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        against_row = form_layout()
        against_row.addRow("Against:", self.against)
        buttons = FlowLayout()
        buttons.add(self.curves, self.clear_button)
        self.freq_plot = plot("Frequency", "Hz", "", None, height=240)
        self.freq_plot.setToolTip(FREQUENCIES_TIP)
        self.freq_plot.setMouseEnabled(x=False, y=False)
        self.freq_plot.getAxis("left").enableAutoSIPrefix(False)
        self.freq_plot.getAxis("bottom").enableAutoSIPrefix(False)
        add_legend(self.freq_plot.getPlotItem(), offset=(-10, 10), colCount=3)
        self.curve_item = pg.PlotDataItem(connect="finite")
        self.load_item = pg.PlotDataItem()
        self.earlier_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=5)
        self.point_items = [marker(7, name=name) for name in DOF]
        self.now_line = pg.InfiniteLine(angle=90)
        self.focus_line = pg.InfiniteLine(angle=90)
        for item in (self.curve_item, self.load_item, self.earlier_item, *self.point_items):
            self.freq_plot.addItem(item)
        for item in (self.now_line, self.focus_line):
            self.freq_plot.addItem(item, ignoreBounds=True)
        self.freq_note = note_label()
        freq_tab = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(freq_tab)
        fv.addLayout(against_row)
        fv.addLayout(buttons)
        fv.addWidget(self.freq_plot, 1)
        fv.addWidget(self.freq_note)

        self.planes = []
        for left_label, bottom in (("z", "y (sideways)"), ("z", "x (fore and aft)")):
            p = plot(left_label, "mm", bottom, "mm", height=180)
            p.setAspectLocked(True)
            p.setToolTip(CENTRE_TIP)
            p.setMouseEnabled(x=False, y=False)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            items = {
                "box": pg.PlotDataItem(),
                "lines": pg.PlotDataItem(connect="finite"),
                "mounts": marker(10, "s"),
                "com": marker(10),
                "centre": marker(14, "x"),
            }
            for item in items.values():
                p.addItem(item)
            self.planes.append((p, items))
        self.centre_note = note_label()
        planes = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(planes)
        pv.setContentsMargins(0, 0, 0, 0)
        for p, _ in self.planes:
            pv.addWidget(p)

        self.theory = QtWidgets.QCheckBox("Show the theory")
        self.theory.setToolTip(TIPS["theory"])
        self.force_plot = plot("Force on the floor", "N", "Speed", "rpm", log_y=True, height=240)
        self.force_plot.setToolTip(FORCE_TIP)
        self.force_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.force_plot.getPlotItem(), offset=(10, 10), colCount=2)
        self.rigid_item = pg.PlotDataItem(name="bolted down (mₑeΩ²)")
        self.theory_items = [pg.PlotDataItem() for _ in range(5)]  # unnamed: shown only when asked for
        self.total_item = pg.PlotDataItem(name="all four")
        self.mount_items = [pg.PlotDataItem(name=f"mount {i + 1}") for i in range(4)]
        self.mode_lines = pg.PlotDataItem(connect="finite")
        for item in (self.mode_lines, self.rigid_item, *self.theory_items, *self.mount_items, self.total_item):
            self.force_plot.addItem(item)
        self.force_note = note_label()
        force_tab = QtWidgets.QWidget()
        ftv = QtWidgets.QVBoxLayout(force_tab)
        fb = FlowLayout()
        fb.add(self.theory)
        ftv.addLayout(fb)
        ftv.addWidget(self.force_plot, 1)
        ftv.addWidget(self.force_note)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(freq_tab, "Frequencies")
        self.tabs.addTab(column(planes, self.centre_note, stretch=False), "Elastic center")
        self.tabs.addTab(force_tab, "Floor force")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        self.bindings.bind("excitation", self.excitation, choices=EXCITATIONS)
        self.bindings.bind("against", self.against, choices=AGAINST)
        for field, widget, scale in (
            ("mass", self.mass, 1.0),
            ("length", self.length, 1e-3),
            ("width", self.body_width, 1e-3),
            ("height", self.body_height, 1e-3),
            ("offset", self.offset, 1e-3),
            ("span", self.span, 1e-3),
            ("track", self.track, 1e-3),
            ("drop", self.drop, 1e-3),
            ("tilt", self.tilt, 1.0),
            ("stiffness", self.stiffness, 1e3),
            ("shear_ratio", self.shear, 1.0),
            ("zeta", self.zeta, 1.0),
            ("rpm", self.rpm, 1.0),
            ("unbalance", self.unbalance, 1e-3),
            ("torque", self.torque, 1.0),
            ("crank", self.crank, 1.0),
            ("spin_inertia", self.spin, 1.0),
            ("ramp", self.ramp, 1.0),
            ("curves", self.curves, 1.0),
            ("theory", self.theory, 1.0),
            ("tab", self.tabs, 1.0),
        ):
            self.bindings.bind(field, widget, scale=scale)
        self.bindings.write(MountsTrial("", ""))
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Rigid body on mounts", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._push_system()
        self.reset()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> MountsTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(MountsTrial("", "", at_x=self.disc[0], at_z=self.disc[1]))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(MountsTrial("", "", **setup))

    def apply_trial(self, t: MountsTrial) -> None:
        """A setup: the box, mounts and disc as it says, the run from rest, then set going as it says."""
        self.bindings.write(t)
        self.disc = (t.at_x, t.at_z)
        self.points.clear()
        self._push_system()
        self.reset()
        self._handled_at = None
        self.trials.show_note(t.note)
        if t.release is not None:
            self.live.set_speed(t.rpm)
            self.live.release(t.release, RELEASE)
            self.live.edits.clear()
            self._run(True)
        elif t.start == START_RUN:
            self.live.set_speed(t.rpm)
            self.live.edits.clear()
            self._run(True)
        elif t.start == START_RUN_UP:
            self.live.set_speed(t.rpm, t.ramp)
            set_quietly(self.run_up, True)
            self.live.edits.clear()
            self._run(True)
        self._draw_table()
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in LAYOUT_FIELDS or field in DRIVE_FIELDS:
            self._handled()
            self._push_system()
        elif field == "rpm":
            self._handled()
            live = self.live
            if live.target > 0 and not self.run_down.isChecked():
                if self.run_up.isChecked():  # climbing: on to the new speed at the same rate
                    live.set_speed(self.rpm.value(), abs(TWO_PI_RPM * self.rpm.value() - live.omega) / live.rate)
                else:
                    live.set_speed(self.rpm.value())  # running: at once, the angle running on
            self._land()
            self._draw_table()
        elif field in ("against", "curves"):
            self._land()
            self._draw_tab()
        elif field in ("theory", "tab"):
            self._draw_tab()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _push_system(self) -> None:
        """The live box to the controls: a live change by `rigid_mounts.carry`'s rules."""
        state = self.practice_state()
        layout, drive = view.layout(state), view.drive(state)
        unbalance = state.excitation is Excitation.UNBALANCE
        for box, shown in ((self.unbalance, unbalance), (self.torque, not unbalance)):
            self.disc_form.form.setRowVisible(box, shown)
        self.live.set_layout(layout)
        self.live.set_drive(drive)
        point, _ = elastic_centre(layout.mounts())
        self.view.set_layout(layout, self.live.drive, point)
        self.focus_info.setText(view.focus_note(state))
        self._land()
        self._draw_table()
        if not self.running:
            self._draw_live()
            self._draw_tab()

    def _land(self, rpm: float | None = None) -> None:
        """A point on the Frequencies tab for the system now (see `view_models/mounts.py`)."""
        state = self.practice_state()
        if rpm is not None:
            state = view.with_value(state, rpm) if state.against is view.Against.SPEED else state
        p = view.point(state)
        if not any(q.key == p.key and abs(q.x - p.x) <= 1e-9 * max(abs(p.x), 1.0) for q in self.points):
            self.points.append(p)
            if self.tabs.currentIndex() == TAB_FREQUENCIES:
                self._draw_tab()  # coalesced: a trial's setup draws it once

    def clear_points(self) -> None:
        self.points.clear()
        self._land()
        self._draw_tab()

    def _on_run_up(self, on: bool) -> None:
        self._ramp(on, self.run_up, self.run_down, self.rpm.value())

    def _on_run_down(self, on: bool) -> None:
        self._ramp(on, self.run_down, self.run_up, 0.0)

    def _ramp(self, on: bool, button: ActionToggle, other: ActionToggle, rpm: float) -> None:
        """Run up or down to `rpm` over the ramp's time, from the speed now (`on`), or hold the speed it's at."""
        self._handled()
        live = self.live
        if not on:  # pressed again: hold the speed it's reached
            live.set_speed(live.rpm)
            return
        set_quietly(other, False)
        full = max(self.rpm.value(), live.rpm, 1e-9)  # the whole ramp's span, in its time
        live.set_speed(rpm, self.ramp.value() * abs(rpm - live.rpm) / full)
        self._force_since = live.t
        if not live.ramping:
            set_quietly(button, False)
        if not self.running:
            self._run(True)

    # ------------------------------------------------------------- the hand
    def _on_grabbed(self) -> None:
        self.scrub.hide()
        self._handled()
        self._pull_from = self.live.q.copy()
        self.live.hold(self._pull_from)

    def _on_pulled(self, dx: float, dy: float, dz: float) -> None:
        assert self._pull_from is not None, "pulled after it was grabbed"
        q = self._pull_from.copy()
        q[:3] += np.array([dx, dy, dz]) / self.magnification
        self.live.hold(q)
        self._draw_body()

    def _on_let_go(self) -> None:
        self._pull_from = None
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self.practice_state()

    def _on_grip_moved(self, name: str, dx: float, dy: float, dz: float) -> None:
        """A grip dragged by (dx, dy, dz) m in space from where it was taken (see `mounts_view`)."""
        s = self._grip_start
        assert s is not None, "moved after it was taken"
        if name == "com":
            set_quietly(self.offset, 1000.0 * (s.offset + dx))
        elif name == "mount":  # down is deeper; out from the middle is a wider track
            side = math.copysign(1.0, self.live.layout.mounts()[self.view.front()].position[1])
            set_quietly(self.drop, 1000.0 * (s.drop - dz))
            set_quietly(self.track, 1000.0 * max(s.track + side * dy, 0.01))
        elif name == "tilt":  # the mount's top pulled toward the middle tilts it more
            side = math.copysign(1.0, self.live.layout.mounts()[self.view.front()].position[1])
            set_quietly(self.tilt, min(max(s.tilt - math.degrees(side * dy / SPRING), 0.0), 80.0))
        elif name == "disc":
            self.disc = (s.at_x + dx, s.at_z + dz)
        elif name == "axis":
            g = math.radians(s.crank)
            end = np.array([math.cos(g), math.sin(g)]) * 0.18 + np.array([dx, dz])
            set_quietly(self.crank, min(max(math.degrees(math.atan2(end[1], end[0])), -80.0), 80.0))
        elif name == "mass":
            set_quietly(self.mass, GRIPS["mass"].dragged(s.mass, dz))
        self._handled()
        self._push_system()

    def _on_turned(self) -> None:
        self.forces.set_view(self.live.layout, self.view.yaw, self.view.pitch)

    def _on_row(self, row: int, _column: int = 0) -> None:
        """Let the box go in mode `row`, its farthest corner RELEASE from rest."""
        self._handled()
        self.scrub.hide()
        self.live.release(row, RELEASE)
        self.magnification = SWING / RELEASE
        if not self.running:
            self._run(True)
        self._draw_live()

    # ------------------------------------------------------------- the run
    def _on_run(self, on: bool) -> None:
        self.running = on
        if on:
            self.scrub.hide()
            self.loop.start()
        else:
            self._show_scrub()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _runs(self) -> bool:
        return self.running

    def _sim_t(self) -> float:
        return self.live.t

    def frame_context(self) -> str:
        return f"{sig(self.live.rpm, 4)} rpm, depth {sig(self.drop.value(), 4)} mm, tilt {sig(self.tilt.value(), 4)}°"

    def reset(self) -> None:
        """Back to rest at t = 0, the disc stopped, waiting for Start or Run up; the landed points kept."""
        self.live.reset()
        self.live.set_speed(0.0)
        for button in (self.run_up, self.run_down):
            set_quietly(button, False)
        self.live.edits.clear()
        self.arrows.reset()
        self.magnification = 1.0
        self._forced_at = -1.0
        self._force_since = 0.0
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._draw_live()
        self._draw_table()
        self._draw_tab()

    def _tick(self, dt: float) -> None:
        self.live.advance(dt * float(self.speed.currentData()))
        self._after_step()
        self._draw_live(frame=True)

    def step(self, duration: float) -> None:
        """Run on by `duration` s of simulated time at once (tests), drawing as the frames would."""
        end = self.live.t + duration
        while self.live.t < end - 1e-9 and not self.live.held:
            self.live.advance(min(0.05, end - self.live.t) + 1e-12)
            self._after_step()
        self._draw_live()
        self._draw_tab()

    def _after_step(self) -> None:
        live = self.live
        if self._handled_at is not None and live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        moved = abs(live.rpm - self._tabled_rpm) > max(SPEED_POINT * self._tabled_rpm, 1.0)
        if moved and live.t - self._tabled_at >= TABLE_EVERY:
            self._draw_table()
        state_against = self.against.currentIndex()
        if AGAINST[state_against] is view.Against.SPEED and self.spin.value() > 0:
            if abs(live.rpm - self._pointed_rpm) > max(SPEED_POINT * self._pointed_rpm, 10.0):
                self._pointed_rpm = live.rpm
                self._land(rpm=live.rpm)

    # ------------------------------------------------------------- scrubbing
    def _show_scrub(self) -> None:
        r = self.live.record
        if r.size > 1:
            end = float(r.t[r.size - 1])
            self.scrub.show(end, max(float(r.t[0]), end - STRIP_SECONDS))

    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        ts = r.t[: r.size]
        q = np.array([float(np.interp(t, ts, r.y[: r.size, COL[d]])) for d in DOF])
        phase = float(np.interp(t, ts, r.y[: r.size, COL["phase"]]))
        self.view.set_motion(q, self.magnification, phase)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.forces.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        for button in (self.run_up, self.run_down):
            button.apply_theme()
        for i, item in enumerate(self.dof_items):
            item.setPen(pg.mkPen(c.mass[i], width=1))
        for i, item in enumerate(self.point_items):
            item.setSymbolBrush(pg.mkBrush(c.mass[i]))
            item.setSymbolPen(pg.mkPen(c.structure, width=1))
        self.earlier_item.setSymbolBrush(pg.mkBrush(c.faint))
        self.earlier_item.setSymbolPen(pg.mkPen(c.faint))
        self.curve_item.setPen(pg.mkPen(c.grey, width=1))
        self.load_item.setPen(pg.mkPen(c.force, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.now_line.setPen(pg.mkPen(c.strong, width=1.5))
        self.focus_line.setPen(pg.mkPen(c.fit, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        for _, items in self.planes:
            items["box"].setPen(pg.mkPen(c.mass[0], width=2))
            items["lines"].setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
            for name in ("mounts", "com"):
                items[name].setSymbolBrush(pg.mkBrush(c.strong))
                items[name].setSymbolPen(None)
            items["centre"].setSymbolBrush(pg.mkBrush(c.fit))
            items["centre"].setSymbolPen(None)
        self.rigid_item.setPen(pg.mkPen(c.grey, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.theory_items[0].setPen(pg.mkPen(c.strong, width=1, style=QtCore.Qt.PenStyle.DotLine))
        for i, item in enumerate(self.theory_items[1:]):
            item.setPen(pg.mkPen(c.mass[i], width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.total_item.setPen(pg.mkPen(c.strong, width=2.5))
        for i, item in enumerate(self.mount_items):
            item.setPen(pg.mkPen(c.mass[i], width=1.2))
        self.mode_lines.setPen(pg.mkPen(c.faint, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self._draw_table()
        self._draw_live()
        self._draw_tab()

    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the box and its forces, the time plots, the readout (and, as a `frame` of the run, the Floor
        force tab at its own rate)."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        end = live.t
        for i, item in enumerate(self.dof_items):
            item.setData(t, y[:, COL[DOF[i]]])
        self.moves.setXRange(max(0.0, end - STRIP_SECONDS), max(end, STRIP_SECONDS), padding=0)
        self.marks.draw(live.edits, end - STRIP_SECONDS)
        if not live.held:
            recent = t >= end - PEAK_SECONDS
            reach = 0.5 * math.hypot(live.layout.body.length, live.layout.body.width, live.layout.body.height)
            peak = 0.0
            if recent.any():
                q = y[recent][:, :6]
                peak = float(np.max(np.linalg.norm(q[:, :3], axis=1) + reach * np.linalg.norm(q[:, 3:], axis=1)))
            peak = max(peak, float(np.linalg.norm(live.q[:3]) + reach * np.linalg.norm(live.q[3:])))
            self.magnification = min(max(SWING / peak, 1.0), MAX_MAGNIFICATION) if peak > 0 else 1.0
        self._draw_body()
        way = (" ▲" if live.target > live.omega else " ▼") if live.ramping else ""
        self.clock.setText(f"t = {sig(end, 4)} s, {live.rpm:.0f} rpm{way}")
        self.readout.setText(view.readout(live))
        if not live.ramping:  # the ramp has ended: its button goes out
            for button in (self.run_up, self.run_down):
                if button.isChecked():
                    set_quietly(button, False)
        self.run_up.setEnabled(self.run_up.isChecked() or live.target < TWO_PI_RPM * self.rpm.value() * (1 - 1e-9))
        self.run_down.setEnabled(self.run_down.isChecked() or live.target > 0)
        if frame and self.tabs.currentIndex() == TAB_FORCE and end - self._forced_at >= FORCE_EVERY:
            self._draw_force()

    def _draw_body(self) -> None:
        live = self.live
        self.view.set_motion(live.q, self.magnification, live.phase)
        self.forces.draw(view.free_body(live, self.arrows))

    @coalesce.coalesced
    def _draw_table(self) -> None:
        live = self.live
        self._tabled_at, self._tabled_rpm = live.t, live.rpm
        m = view.modes_view(self.practice_state(), live.rpm)
        self.table.blockSignals(True)
        for i in range(6):
            cells = [str(i + 1), sig(float(m.frequencies[i]))]
            cells += [f"{100 * m.energy[j, i]:.0f}" for j in range(6)]
            cells.append(f"{m.driven[i]:.2f}")
            for col, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if 2 <= col < 8:
                    fill = QtGui.QColor(colors.mass[0])
                    fill.setAlpha(int(150 * float(m.energy[col - 2, i])))
                    item.setBackground(QtGui.QBrush(fill))
                elif col == 8:
                    fill = QtGui.QColor(colors.force)
                    fill.setAlpha(int(150 * float(m.driven[i])))
                    item.setBackground(QtGui.QBrush(fill))
                self.table.setItem(i, col, item)
        self.table.blockSignals(False)
        rows = sum(self.table.rowHeight(i) for i in range(6))  # all six rows, no scrolling
        self.table.setFixedHeight(self.table.horizontalHeader().height() + rows + 2 * self.table.frameWidth())
        self.modes_note.setText(m.note)

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_FREQUENCIES:
            self._draw_frequencies()
        elif i == TAB_CENTRE:
            self._draw_centre()
        elif i == TAB_FORCE:
            self._draw_force()

    def _draw_frequencies(self) -> None:
        state = self.practice_state()
        v = view.frequencies_view(state, self.points, state.curves)
        for item, curve in zip(self.point_items, v.by_coordinate):
            item.setData(*curve)
        self.earlier_item.setData(*v.earlier)
        self.curve_item.setData(*v.curves)
        self.load_item.setData(*v.load_line)
        self.now_line.setPos(v.now)
        self.focus_line.setVisible(math.isfinite(v.focus))
        if math.isfinite(v.focus):
            self.focus_line.setPos(v.focus)
        self.freq_plot.setLabel("bottom", v.label)
        self.freq_plot.setXRange(*v.x_range, padding=0)
        self.freq_plot.setYRange(0.0, v.y_top, padding=0)
        self.freq_note.setText(v.note)

    def _draw_centre(self) -> None:
        v = view.centre_view(self.practice_state())
        for (p, items), plane in zip(self.planes, (v.front, v.side)):
            items["box"].setData(*plane.box)
            items["lines"].setData(*plane.lines)
            items["mounts"].setData(*plane.mounts)
            items["com"].setData([0.0], [0.0])
            items["centre"].setData(*plane.centre)
            p.setRange(xRange=(-plane.reach, plane.reach), yRange=(-plane.reach, plane.reach), padding=0)
        self.centre_note.setText(v.note)

    def _force_turns(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.live.record
        t, y = r.t[: r.size], r.y[: r.size]
        i = int(np.searchsorted(t, self._force_since))
        speed, phase = y[i:, COL["speed"]], y[i:, COL["phase"]]
        rpm = np.empty(0)
        peaks = []
        for name in ("mount1", "mount2", "mount3", "mount4", "floor"):
            rpm, peak = by_speed(t[i:], speed, phase, y[i:, COL[name]])
            peaks.append(peak)
        return rpm, np.column_stack(peaks) if rpm.size else np.empty((0, 5))

    @coalesce.coalesced
    def _draw_force(self, *_: object) -> None:
        self._forced_at = self.live.t
        state = self.practice_state()
        rpm, peaks = self._force_turns()
        v = view.force_view(state, rpm, peaks, state.theory)
        for item, curve in zip(self.mount_items, v.mounts):
            item.setData(*curve)
        self.total_item.setData(*v.total)
        self.rigid_item.setData(*v.rigid)
        for i, item in enumerate(self.theory_items):
            if i < len(v.theory):
                item.setData(*v.theory[i])
            else:
                item.setData([], [])
        self.mode_lines.setData(*v.modes)
        self.force_plot.setXRange(*v.rpm_range, padding=0)
        self.force_plot.setYRange(*v.y_range, padding=0)
        self.force_note.setText(v.note)
