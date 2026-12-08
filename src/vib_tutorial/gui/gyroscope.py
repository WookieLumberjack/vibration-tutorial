"""Gyroscope page (#478 Phase 5, live): a spinning top, pushed, spun up and changed as it runs; why it doesn't fall.

Left: the top (in a cup, or on a table: a disk on a round tip, or a tippe top; its mass, size, height, gravity, and
on a table its tip and friction), how it's let go (its spin, tilt and precession), then the Things to try. Center:
the top in 3D (`gyroscope_view.TopView`: drag the end of its axis to push it, hold the ring on its rim to spin it
up or down) beside it cut free (`free_body_view.FreeBodyView`: its weight and the cup's push, or the table's N and
friction, side on), the run, its tilt against time with each change marked, and what it's doing now. Right: the
path from above, the precession built by dwelling, the potential with what it has now, and the Theory.

The model is `view_models/live_top.LiveTop` (core/gyroscope.py's TopSimulator in the cup, core/sliding_top.py's
SlidingSimulator on a table), stepped as it runs; each panel is `view_models/gyroscope.py`'s. Mass, size, height,
gravity and friction change it as it runs (its angular momentum kept); the setting, shape, tip and how it's let
go let it go again. The trials, problems and notes are `course/gyroscope_trials.py`'s.

Working on it: `tests/smoke/test_smoke_rotating.py`'s Gyroscope tests drive it (a push, a spin, a live change, a
dwell's point); `tests/test_live_top.py` the model.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.gyroscope import LAUNCHES, Launch, Shape
from ..core.stepping import Budget
from ..course.gyroscope_trials import NOTES_HTML as NOTES_HTML
from ..course.gyroscope_trials import PLAYBACK, SETTINGS, TAB_PATH, TAB_POTENTIAL, TAB_PRECESSION, GyroTrial, Setting
from ..course.gyroscope_trials import PROBLEMS as PROBLEMS
from ..course.gyroscope_trials import TRIALS as TRIALS
from ..course.style import colors
from ..view_models import gyroscope as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_top import AXIS, CONTACT, LiveTop
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .gyroscope_view import TopView
from .layouts import FlowLayout
from .lesson import Dot, Form, LiveLabel, TrialBox, combo, mark, marker, note_label, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

SHAPES = (Shape.DISC, Shape.SQUARE)  # a symmetric top: the rectangle is 3D rigid body's
LIVE_FIELDS = ("mass", "radius", "height", "gravity", "friction")  # changed as it runs, L kept
TILT_SECONDS, TABLE_SECONDS = 10.0, 60.0  # s of the tilt shown, in the cup and on a table
TRAIL_SECONDS, TABLE_TRAIL = 3.0, 1.0  # s of the axis's trail in the 3D view
TRAIL_POINTS = 1500
PATH_POINTS = 4000
MEASURE_EVERY = 0.25  # s of run between the dwell's looks
TEXT_EVERY = 6  # frames between the readout's rewrites

TIPS = {
    "setting": "<p>The disk (or square) with its tip held in a cup (it can turn there but not slide), the same on a "
    "round tip that slides and rolls on a table, or a tippe top (a ball weighted low) on a table. Changing it lets "
    "the top go again.</p>",
    "shape": "<p>A disk, or a square plate: a quarter turn leaves the square as it was, so its moment is the same "
    "about every line across its axis, and it is a symmetric top too. Changing it lets the top go again.</p>",
    "mass": "<p>The disk's mass (the stem's left out). Changed as it runs, its angular momentum is kept: a heavier top "
    "precesses faster, right there.</p>",
    "radius": "<p>The disk's radius: I₃ = mr²/2. Changed as it runs, its angular momentum is kept.</p>",
    "side": "<p>The square's side: I₃ = ms²/6, the same as a disk of radius s/√3.</p>",
    "ball": "<p>The tippe top's ball's radius R (its stem left out).</p>",
    "height": "<p>From the tip to the disk's center, l: gravity's arm, and I₁ = m(r²/4 + l²) about the tip. Changed "
    "as it runs, its angular momentum is kept.</p>",
    "gravity": "<p>g: 9.81 m/s² on Earth; 0 for a free top. Set it to 0 as it precesses and it wobbles freely.</p>",
    "tip_radius": "<p>The round tip's radius R: its center is R up the axis from the end of the stem, and the disk's "
    "center a = l − R above that. Changing it lets the top go again.</p>",
    "friction": "<p>μ, Coulomb's friction between the tip and the table: μN against the slip (smoothed below "
    "5 mm/s). 0.01 is a polished, oiled surface; 0.3 is wood. It changes as it runs.</p>",
    "low": "<p>How far the tippe top's center of mass sits below the ball's center, −a (a &lt; 0): α = −a/R.</p>",
    "ratio": "<p>I₁/I₃ about the center of mass (I₃ = 0.4mR², a ball's). It turns over if 1 − α &lt; I₁/I₃ &lt; "
    "1 + α.</p>",
    "spin": "<p>ω₃, the spin about the axis it's let go with (ψ̇ + φ̇ cos θ). Negative spins it the other way. To "
    "change it as it runs, hold the ring on its rim.</p>",
    "tilt": "<p>The axis's angle from the vertical when it's let go, its tilt not changing then (a turning point).</p>",
    "launch": "<p>How it's let go: not precessing (φ̇ = 0), at the slow or fast steady rate (where there is one), "
    "or at the rate set below.</p>",
    "precession": "<p>φ̇, the axis's rate round the vertical when it's let go.</p>",
    "vectors": "<p>Draw L, ω and gravity's moment τ (on a table, friction F) on the top.</p>",
    "theory": "<p>Draw the steady precession rates at the tilt now against the spin, beside your points.</p>",
}
TILT_TIP = (
    "<p>The axis's tilt from the vertical as it runs, each change marked. Dashed: the turning points it has now, "
    "from its energy and its two momenta.</p>"
)
TABLE_TILT_TIP = "<p>The axis's tilt from the vertical as it runs, the last minute, each change marked.</p>"
POTENTIAL_TIP = (
    "<p>The tilt moves in U(θ) = (p<sub>φ</sub> − p<sub>ψ</sub> cos θ)²/2I₁ sin²θ + mgl cos θ with energy E′, from "
    "the momenta it has now: it nods between where U = E′ (dashed). A push or a spin moves the curve. The dot is "
    "the tilt now.</p>"
)
ENERGY_TIP = (
    "<p>E<sub>λ</sub>(θ), the least energy the top can have at each tilt with its Jellett's λ, which friction can't "
    "change (solid), and its energy against its tilt as it runs (thin), down to the dot, now. Friction takes energy "
    "out, so it sinks onto the curve, toward its lowest point.</p>"
)
PRECESSION_TIP = (
    "<p>Your points: each run let go or changed, once it has run 3 s, lands at its spin and the precession rate "
    "measured from its axis turning round (and moves as it runs on). <i>Show the theory</i> draws the two steady "
    "rates at the tilt now.</p>"
)
PATH_TIP = (
    "<p>The end of the axis, seen from above since the last change, the axis's length 1. Dotted: the turning "
    "points it has now.</p>"
)
TRACK_TIP = "<p>The tip's track on the table (mm), seen from above, since the last change.</p>"
FORCES_TIP = (
    "<p>The top cut free, seen side on in the plane of its axis: its weight mg at its center of mass and the cup's "
    "push R at its tip (on a table, the normal force N and friction F where it touches), which add up to its mass "
    "times its center's acceleration (ma, dashed). Under them, out of this plane: gravity's moment about the tip, "
    "which turns L round (the precession), each force's part across the plane, and the hand's.</p>"
)


class GyroscopePage(QtWidgets.QWidget, LivePage):
    """The top's controls on the left, the live top and its tilt in the center, the tabs on the right."""

    STEP = 0.05
    SCRUB_SPAN = TILT_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self.live = LiveTop(first.motion, first.round_top)
        self.log = view.PrecessionLog()
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self.asides = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._measured_at = -1.0
        self._frames = 0
        self._budget = Budget()
        self.bindings = Bindings(GyroTrial, self)

        # --- left: the top, how it's let go, then the Things to try
        body = Form("Top")
        self.body_form = body.form
        self.setting = combo([s.value for s in SETTINGS], TIPS["setting"])
        body.add("Setting:", self.setting, TIPS["setting"])
        self.shape = combo([s.value for s in SHAPES], TIPS["shape"])
        body.add("Shape:", self.shape, TIPS["shape"])
        self.mass = body.number("Mass m:", 0.001, 100.0, 0.5, 3, " kg", TIPS["mass"])
        self.radius = body.number("Disk radius r:", 1.0, 500.0, 40.0, 2, " mm", TIPS["radius"])
        self.radius_label = body.label(self.radius)
        self.top_height = body.number("Height l:", 1.0, 500.0, 30.0, 1, " mm", TIPS["height"])
        self.tip_radius = body.number("Tip radius R:", 0.5, 100.0, 10.0, 1, " mm", TIPS["tip_radius"])
        self.low = body.number("Weight below center:", 0.0, 100.0, 4.5, 2, " mm", TIPS["low"])
        self.ratio = body.number("I₁/I₃:", 0.1, 3.0, 0.8, 2, "", TIPS["ratio"])
        self.friction = body.number("Friction μ:", 0.0, 2.0, 0.3, 3, "", TIPS["friction"])
        self.gravity = body.number("Gravity g:", 0.0, 100.0, 9.81, 2, " m/s²", TIPS["gravity"])
        self.info = note_label()
        body.row(self.info)

        release = Form("Let go")
        self.release_form = release.form
        self.spin = release.number("Spin ω₃:", -20000.0, 20000.0, 1500.0, 0, " rpm", TIPS["spin"])
        self.tilt = release.number("Tilt θ₀:", 0.1, 179.0, 30.0, 1, "°", TIPS["tilt"])
        self.launch = combo([launch.value for launch in LAUNCHES], TIPS["launch"])
        release.add("Precession:", self.launch, TIPS["launch"])
        self.rate = release.number("φ̇₀:", -500.0, 500.0, 0.0, 2, " rad/s", TIPS["precession"])
        self.launch_info = note_label()
        release.row(self.launch_info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the top, "
            "some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(body)
        lv.addWidget(release)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the top and its forces, the run, its tilt, what it's doing
        self.view = TopView()
        self.view.setMinimumHeight(220)
        self.view.pushed.connect(self._on_pushed)
        self.view.spin_held.connect(self._on_spin_held)
        self.view.spin_released.connect(self._on_spin_released)
        self.forces = FreeBodyView(name="The forces on the top", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Let it go again, held there until started; your points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.vectors = QtWidgets.QCheckBox("Vectors")
        self.vectors.setChecked(True)
        self.vectors.setToolTip(TIPS["vectors"])
        self.vectors.toggled.connect(self._on_vectors)
        row.add(self.vectors)

        self.tilt_plot = plot("Tilt θ", "°", "Time", "s", height=130)
        self.tilt_plot.setToolTip(TILT_TIP)
        self.tilt_plot.setMouseEnabled(x=False, y=False)
        self.tilt_item = pg.PlotDataItem()
        self.turn_lines = [pg.InfiniteLine(angle=0), pg.InfiniteLine(angle=0)]
        for item in (*self.turn_lines, self.tilt_item):
            self.tilt_plot.addItem(item)
        decimate(self.tilt_plot)
        self.marks = ChangeMarks(self.tilt_plot)
        self.scrub = Scrub(self.tilt_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)  # rewritten as it runs: no layout pass each time

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        pair = QtWidgets.QHBoxLayout()
        pair.addWidget(self.view, 1)
        pair.addWidget(self.forces, 1)  # the top cut free, drawn as it is, needs the room
        cv.addLayout(pair, 3)
        cv.addLayout(row)
        cv.addWidget(self.tilt_plot, 2)
        cv.addWidget(self.readout)

        # --- right: Path, Precession, Potential, Theory
        self.path_plot = plot("", None, "", None, height=260)
        self.path_plot.setToolTip(PATH_TIP)
        self.path_plot.setAccessibleName("The end of the axis, seen from above")
        self.path_plot.setAspectLocked(True)
        self.path_circles = pg.PlotDataItem(connect="finite")
        self.path_item = pg.PlotDataItem()
        self.path_now = Dot(8)
        for item in (self.path_circles, self.path_item):
            self.path_plot.addItem(item)
        self.path_plot.addItem(self.path_now, ignoreBounds=True)
        self.path_note = note_label()
        path_tab = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(path_tab)
        pv.addWidget(self.path_plot, 1)
        pv.addWidget(self.path_note)

        self.precession_plot = plot("Precession rate", "rad/s", "Spin", "rpm", log_y=True, height=240)
        self.precession_plot.setToolTip(PRECESSION_TIP)
        add_legend(self.precession_plot.getPlotItem(), offset=(-10, 10))
        self.slow_item = pg.PlotDataItem(name="slow steady")
        self.fast_item = pg.PlotDataItem(name="fast steady")
        self.points_item = marker(10)
        self.precession_plot.addItem(self.slow_item)
        self.precession_plot.addItem(self.fast_item)
        self.precession_plot.addItem(self.points_item)
        self.show_theory = QtWidgets.QCheckBox("Show the theory")
        self.show_theory.setToolTip(TIPS["theory"])
        self.show_theory.toggled.connect(self._draw_precession)
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Forget your measured points.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        self.precession_note = note_label()
        precession_tab = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(precession_tab)
        buttons = FlowLayout()
        buttons.add(self.show_theory, self.clear_button)
        rv.addLayout(buttons)
        rv.addWidget(self.precession_plot, 1)
        rv.addWidget(self.precession_note)

        self.potential_plot = plot("U", "J", "Tilt θ", "°", height=240)
        self.potential_plot.setToolTip(POTENTIAL_TIP)
        self.potential_plot.setMouseEnabled(x=False, y=False)
        self.potential_item = pg.PlotDataItem()
        self.potential_trace = pg.PlotDataItem()  # on a table: the energy against the tilt as it runs
        self.energy_line = pg.InfiniteLine(angle=0)
        self.potential_turns = [pg.InfiniteLine(angle=90), pg.InfiniteLine(angle=90)]
        for item in (*self.potential_turns, self.energy_line, self.potential_trace, self.potential_item):
            self.potential_plot.addItem(item)
        self.potential_now = Dot(10)
        self.potential_plot.addItem(self.potential_now, ignoreBounds=True)
        self.potential_note = note_label()
        potential_tab = QtWidgets.QWidget()
        uv = QtWidgets.QVBoxLayout(potential_tab)
        uv.addWidget(self.potential_plot, 1)
        uv.addWidget(self.potential_note)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(path_tab, "Path")
        self.tabs.addTab(precession_tab, "Precession")
        self.tabs.addTab(potential_tab, "Potential")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 500))

        self.bindings.bind("setting", self.setting, choices=SETTINGS)
        self.bindings.bind("shape", self.shape, choices=SHAPES)
        self.bindings.bind("launch", self.launch, choices=LAUNCHES)
        for field, widget, scale in (
            ("mass", self.mass, 1.0),
            ("radius", self.radius, 1e-3),
            ("height", self.top_height, 1e-3),
            ("tip_radius", self.tip_radius, 1e-3),
            ("low", self.low, 1e-3),
            ("ratio", self.ratio, 1.0),
            ("friction", self.friction, 1.0),
            ("gravity", self.gravity, 1.0),
            ("spin_rpm", self.spin, 1.0),
            ("tilt", self.tilt, 1.0),
            ("precession", self.rate, 1.0),
            ("playback", self.speed, 1.0),
            ("tab", self.tabs, 1.0),
        ):
            self.bindings.bind(field, widget, scale=scale)
        self.bindings.write(first)
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Gyroscope", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._let_go()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> GyroTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(GyroTrial("", ""))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(GyroTrial("", "", **setup))

    def apply_trial(self, t: GyroTrial) -> None:
        """A setup: the top as it says, let go and running."""
        self.bindings.write(t)
        self._handled_at = None
        self.trials.show_note(t.note)
        self._let_go()
        self._run(True)

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field == "tab":
            self._draw_tab()
            return
        if field == "playback":
            self._draw_tab()
            return
        self._handled()
        state = self.practice_state()
        if field in LIVE_FIELDS and self.live.set_top(state.top, state.round_top):
            self._show_info(state)
            self._draw_all()
            return
        self._let_go()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_pushed(self, drag: np.ndarray, at: np.ndarray) -> None:
        live = self.live
        about = None
        if live.on_table:
            about = np.array([0.0, 0.0, float(live.last()[view.CENTRE][2])])  # G, drawn over the middle
        live.push(view.push_torque(view.live_mass(live), self.view.reach, at, drag, about))
        self._handled()
        self._draw_all()

    def _on_spin_held(self, way: int) -> None:
        live = self.live
        row = live.last()
        polar = live.table.polar if live.on_table and live.table is not None else live.motion.top.polar
        spin = float(row[view.MOMENTUM] @ row[AXIS])
        live.spin(view.rim_torque(polar, spin, way))
        self._handled()

    def _on_spin_released(self) -> None:
        self.live.spin(0.0)
        self._draw_all()

    def _on_vectors(self, on: bool) -> None:
        self.view.show_vectors = on
        self._draw_body()

    def clear_points(self) -> None:
        self.log.clear()
        self._draw_precession()

    def _let_go(self) -> None:
        """The top let go as the controls say (running if it was; held there if not)."""
        state = self.practice_state()
        self._show_rows(state.setting, state.shape)
        self.live.start(state.motion, state.round_top)
        self.view.set_top(state.top, (), state.round_top)
        self.arrows.reset()
        self.asides.reset()
        self._measured_at = -1.0
        self._show_info(state)
        cup = state.setting is Setting.CUP
        self.tilt_plot.setToolTip(TILT_TIP if cup else TABLE_TILT_TIP)
        self.path_plot.setToolTip(PATH_TIP if cup else TRACK_TIP)
        self.potential_plot.setToolTip(POTENTIAL_TIP if cup else ENERGY_TIP)
        self.potential_plot.setLabel("left", "U (J)" if cup else "E (J)")
        self.tabs.setTabEnabled(TAB_PRECESSION, cup)
        if not cup and self.tabs.currentIndex() == TAB_PRECESSION:
            self.tabs.setCurrentIndex(TAB_PATH)
        self._draw_all()
        self.loop.start()

    def _show_info(self, state: GyroTrial) -> None:
        table = state.round_top
        self.info.setText(view.info(state.top) if table is None else view.table_info(table))
        self.launch_info.setText(view.launch_info(state.motion, state.launch))

    def _show_rows(self, setting: Setting, shape: Shape) -> None:
        """Show the controls this setting uses."""
        cup, ball = setting is Setting.CUP, setting is Setting.TIPPE
        box: QtWidgets.QWidget
        for box, shown in (
            (self.top_height, not ball),
            (self.shape, not ball),
            (self.tip_radius, setting is Setting.TABLE),
            (self.low, ball),
            (self.ratio, ball),
            (self.friction, not cup),
        ):
            self.body_form.setRowVisible(box, shown)
        for box in (self.launch, self.launch_info):
            self.release_form.setRowVisible(box, cup)
        self.release_form.setRowVisible(self.rate, cup and LAUNCHES[self.launch.currentIndex()] is Launch.SET)
        square = shape is Shape.SQUARE and not ball
        self.radius_label.setText("Ball radius R:" if ball else "Side s:" if square else "Disk radius r:")
        self.radius.setToolTip(TIPS["ball"] if ball else TIPS["side"] if square else TIPS["radius"])
        self.radius_label.setToolTip(self.radius.toolTip())

    # ------------------------------------------------------------- the run
    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def reset(self) -> None:
        """Let it go again, held there until started; the points kept."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        self._let_go()

    def _held(self) -> bool:
        """A top stopped on the table (it would hop, or its rim touched) goes no further; a hand on it doesn't
        hold it still (it runs on under the push or the spin)."""
        return bool(self.live.stopped)

    def _measure(self) -> None:
        live = self.live
        if live.on_table or live.t - self._measured_at < MEASURE_EVERY:
            return
        self._measured_at = live.t
        if self.log.offer(live, live.motion.top.polar) is not None and self.tabs.currentIndex() == TAB_PRECESSION:
            self._draw_precession()

    def frame_context(self) -> str:
        return f"{self.setting.currentText()}, {sig(self.spin.value(), 6)} rpm, {sig(self.tilt.value(), 6)}°"

    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        i = min(int(np.searchsorted(r.t[: r.size], t)), r.size - 1)
        row = r.y[i]
        self.view.draw(row[AXIS], row[3:6], row[view.MOMENTUM], np.zeros((0, 3)))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.forces.apply_theme()
        self.marks.apply_theme()
        self.tilt_item.setPen(pg.mkPen(c.mass[0], width=2))
        dash = QtCore.Qt.PenStyle.DashLine
        for line in (*self.turn_lines, *self.potential_turns):
            line.setPen(pg.mkPen(c.fit, width=1, style=dash))
        self.potential_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.potential_trace.setPen(pg.mkPen(c.mass[1], width=1))
        self.energy_line.setPen(pg.mkPen(c.force, width=1.5, style=dash))
        self.potential_now.setBrush(pg.mkBrush(c.strong))
        self.potential_now.setPen(pg.mkPen(None))
        self.slow_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.fast_item.setPen(pg.mkPen(c.mass[1], width=2))
        mark(self.points_item, c.strong, filled=True)
        self.path_circles.setPen(pg.mkPen(c.fit, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.path_item.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.path_now.setBrush(pg.mkBrush(c.strong))
        self.path_now.setPen(pg.mkPen(None))
        self._draw_all()

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the top and its forces, its tilt, the clock and the readout, and the tab showing (unless
        `_draw_all` draws it next)."""
        self._frames += 1
        self._draw_body()
        self.forces.show(view.free_body(self.live, self.arrows, self.asides))
        self._draw_tilt()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        if not frame or self._frames % TEXT_EVERY == 0:
            self.readout.setText(view.readout(self.live))
        if tab:
            self._draw_live_tab()

    def _draw_body(self) -> None:
        live = self.live
        r = live.record
        t, y = r.window(TABLE_TRAIL if live.on_table else TRAIL_SECONDS)
        row = live.last()
        trail = y[thin(t.size, TRAIL_POINTS), AXIS]
        if live.on_table:
            self.view.draw(
                row[AXIS],
                row[3:6],
                row[view.MOMENTUM],
                trail,
                row[view.CENTRE],
                y[thin(t.size, TRAIL_POINTS), view.CENTRE],
                y[:, CONTACT],
                np.array([row[view.COL["fx"]], row[view.COL["fy"]]]),
            )
        else:
            self.view.draw(row[AXIS], row[3:6], row[view.MOMENTUM], trail)

    def _turns(self) -> tuple[float, float]:
        """The turning points it has now (degrees; NaN on a table)."""
        live = self.live
        if live.on_table:
            return math.nan, math.nan
        row = live.last()
        pv = view.potential_view(live.motion.top, row[view.MOMENTUM], row[AXIS], float(row[view.COL["energy"]]))
        return pv.turns

    def _draw_tilt(self) -> None:
        live = self.live
        span = TABLE_SECONDS if live.on_table else TILT_SECONDS
        t, y = live.record.window(span)
        theta = np.degrees(np.arccos(np.clip(y[:, 2], -1.0, 1.0)))
        self.tilt_item.setData(t, theta)
        end = max(float(t[-1]) if t.size else 0.0, span)
        self.tilt_plot.setXRange(end - span, end, padding=0)
        self.marks.draw(live.edits, end - span)
        turns = self._turns()
        for line, th in zip(self.turn_lines, turns):
            line.setVisible(math.isfinite(th))
            if math.isfinite(th):
                line.setPos(th)
        seen = [float(theta.min()), float(theta.max())] if theta.size else [0.0, 90.0]
        seen += [th for th in turns if math.isfinite(th)]
        lo, hi = min(seen), max(seen)
        pad = max(0.15 * (hi - lo), 0.5)
        self.tilt_plot.setYRange(max(lo - pad, 0.0), min(hi + pad, 180.0), padding=0)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_PATH:
            self._draw_path()
        elif i == TAB_PRECESSION:
            self._draw_precession()
        elif i == TAB_POTENTIAL:
            self._draw_potential()

    def _draw_live_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_PATH:
            self._draw_path()
        elif i == TAB_POTENTIAL:
            self._draw_potential()

    def _draw_path(self) -> None:
        pv = view.path_view(self.live)
        k = thin(pv.x.size, PATH_POINTS)
        if pv.track:
            self.path_item.setData(1000 * pv.x[k], 1000 * pv.y[k])
            self.path_now.setData([1000 * pv.now[0]], [1000 * pv.now[1]])
            self.path_circles.setData([], [])
            self.path_note.setText("The tip's track on the table (mm), since the last change.")
            return
        self.path_item.setData(pv.x[k], pv.y[k])
        self.path_now.setData([pv.now[0]], [pv.now[1]])
        ring = np.linspace(0.0, 2 * math.pi, 121)
        xs, ys = [], []
        for th in self._turns():
            if math.isfinite(th):
                r = math.sin(math.radians(th))
                xs += [*(r * np.cos(ring)), np.nan]
                ys += [*(r * np.sin(ring)), np.nan]
        self.path_circles.setData(np.array(xs), np.array(ys))
        self.path_note.setText(
            "The end of the axis from above since the last change: a circle is steady precession; waves, cusps or "
            "loops, nodding as it goes."
        )

    def _draw_precession(self) -> None:
        live = self.live
        points = self.log.points
        self.points_item.setData([p.spin for p in points], [abs(p.rate) for p in points])
        if self.show_theory.isChecked() and not live.on_table:
            row = live.last()
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(row[AXIS][2])))))
            most = max([abs(p.spin) for p in points] + [abs(self.spin.value()), 100.0]) * 2.0
            pv = view.precession_view(live.motion.top, tilt, points, most)
            self.slow_item.setData(pv.spin, pv.slow)
            self.fast_item.setData(pv.spin, pv.fast)
        else:
            self.slow_item.setData([], [])
            self.fast_item.setData([], [])
        most = max([abs(p.spin) for p in points] + [abs(self.spin.value()), 100.0])
        self.precession_plot.setXRange(0.0, 1.2 * most, padding=0)
        if points:
            p = points[-1]
            self.precession_note.setText(
                f"Your latest point: {sig(p.spin, 4)} rpm, {sig(abs(p.rate), 4)} rad/s at about {sig(p.tilt, 3)}° "
                f"({len(points)} point{'s' if len(points) != 1 else ''}). Let it run 3 s after each change for "
                "another."
            )
        else:
            self.precession_note.setText(
                "Let it run 3 s and its precession lands here as a point; change its spin (on the rim, or let it go "
                "again) and let it run for another."
            )

    def _draw_potential(self) -> None:
        live = self.live
        row = live.last()
        if live.on_table:
            table = live.table
            assert table is not None, "on a table"
            pv = view.table_potential_view(
                table, float(row[view.COL["jellett"]]), row[AXIS], float(row[view.COL["energy"]])
            )
            self.potential_item.setData(pv.theta, pv.U)
            t, y = live.since_change()
            k = thin(t.size, 2000)
            self.potential_trace.setData(np.degrees(np.arccos(np.clip(y[k, 2], -1.0, 1.0))), y[k, view.COL["energy"]])
            self.energy_line.hide()
            for line in self.potential_turns:
                line.hide()
            self.potential_now.setData([pv.now], [pv.level])
            self.potential_plot.enableAutoRange()
            self.potential_note.setText(
                "Friction takes energy out but leaves Jellett's λ, so the energy sinks onto E<sub>λ</sub>, toward "
                "its lowest point."
            )
            return
        self.potential_trace.setData([], [])
        pv = view.potential_view(live.motion.top, row[view.MOMENTUM], row[AXIS], float(row[view.COL["energy"]]))
        lo = [th for th in pv.turns if math.isfinite(th)]
        a = min(lo + [pv.now]) - 15.0
        b = max(lo + [pv.now]) + 15.0
        keep = (pv.theta >= max(a, 0.0)) & (pv.theta <= min(b, 180.0))
        self.potential_item.setData(pv.theta[keep], pv.U[keep])
        self.energy_line.show()
        self.energy_line.setPos(pv.level)
        for line, th in zip(self.potential_turns, pv.turns):
            line.setVisible(math.isfinite(th))
            if math.isfinite(th):
                line.setPos(th)
        self.potential_now.setData([pv.now], [pv.level])
        shown = pv.U[keep]
        if shown.size:
            low = float(np.min(shown))
            span = max(pv.level - low, 1e-6 * abs(low) + 1e-9)
            self.potential_plot.setXRange(max(a, 0.0), min(b, 180.0), padding=0)
            self.potential_plot.setYRange(low - 0.2 * span, pv.level + 1.5 * span, padding=0)
        self.potential_note.setText(
            "The well the tilt moves in, from what the top has now: it nods between where the curve meets its "
            "energy (dashed). Push it or spin it, and the well moves."
        )
