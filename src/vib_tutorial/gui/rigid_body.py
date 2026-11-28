"""3D rigid body page (#478 Phase 4): a body tumbling in space, live, changed and kicked as it turns.

The body free in space, turning about its center of mass G, stepped as it runs (`view_models/live_rigid_body`:
RK4 on its quaternion and its angular momentum). Left: the body (a box, a cylinder or a sphere, and a point mass
anywhere on it), how it's let go (spun about a principal axis, nudged off it), the Kick, the view's options, then
the Things to try (their predictions asked once the reader has handled it). Center: the body in 3D
(`rigid_body_view.BodyView`): drag its faces' rings to change its size, its corner's for its mass, the point mass
to move it, or across the body to kick it, all as it turns, L kept; the run's controls and the readout. Right:
**Principal axes** (turn a frame by hand until the products of inertia vanish: `FrameView`), **Components** (ω,
L, τ or I against time in any axes, with the equations at an instant written out: `components_tab`,
`equations_snapshot`), **Energy** (the balance through every kick and change), **Orientation** (the start's pose,
the orientation four ways, and stepping it three ways), and the Theory: four tabs, over the standard's three, at
the user's call (#478).

What the page shows is `view_models/rigid_body.py`'s; its trials, problems, tips and notes are
`rigid_body_trials.py`'s (no Qt). The controls are bound to the state (`RigidTrial`) by `bindings.Bindings`, so
Defaults round-trips by construction.

Working on it: `tests/test_rigid_body_page.py` (the page live: the grips, the point mass, kicks, the frame, the
tabs, predictions after play), `test_live_rigid_body.py` and `test_rigid_body.py` (the Qt-free parts),
`test_readiness.py`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import rotation
from ..core.rigid_body import Drift, Shape, Torque, compare
from ..core.rotation import Turning
from ..core.stepping import FRAME_BUDGET, Budget
from ..view_models import live_rigid_body as lrb
from ..view_models import rigid_body as view
from ..view_models.components import SHOW_I, SHOW_L, SHOW_W, series
from ..view_models.rigid_body import FRAMES, Axes, RigidTrial
from ..view_models.text import entry
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .components_tab import ComponentsTab
from .equations_snapshot import bracket, equation, snapshot_html
from .frame_loop import FrameLoop
from .layouts import ColumnScroll
from .lesson import Form, LiveLabel, TrialBox, column, combo, note_label, plot, theory, three_panes
from .live_parts import SPEEDS, ChangeMarks, EnergyTab, run_row
from .matrix_table import table_html
from .rigid_body_trials import NOTES_HTML, PROBLEMS, TIPS, TRIALS
from .rigid_body_view import BodyView, FrameView
from .style import colors
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "RigidBodyPage"]

PROBE_STEPS = 200  # steps in a frame while the cost of a step isn't known yet
CHECK_POINTS = 2000  # the plots' samples, at most
TRAIL = 3.0  # s of ω's direction drawn
POLHODE = 20.0  # s of ω's path on the body drawn
SNAPSHOT_FRAMES = 10  # while it runs the snapshot and the orientation are rewritten every this many frames
PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on
SNAPSHOT_TIP = (
    "<p>The equations of motion at one instant, in the axes picked, with the numbers. While it runs it is the "
    "latest instant; pause it and drag the line across the plot to see any other.</p>"
)
DRIFT_TIP = (
    "<p>The body's start (its shape, spin and pose; no kicks) stepped by RK4 three ways at one coarse step: its "
    "rotation matrix, never corrected; its Euler angles; and its quaternion, made unit each step. Top: how far "
    "each orientation is from the true one (a quaternion stepped 8 times finer), in degrees. Below: how far the "
    "matrix has strayed from being a rotation, and how far a quaternion's length does if it isn't made unit.</p>"
)
ENERGY_TIP = (
    "<p>The energy, all of it kinetic (no springs, no gravity), against what it started with, what the kicks' "
    "torque did (its work ∫τ·ω dt, stepped with the motion) and what changing the body did (L kept, so a smaller "
    "moment of inertia means more energy: your hand's work). What's left is RK4's own error.</p>"
)
AXES_TIP = (
    "<p>The body's inertia tensor about G as the frame x′, y′, z′ sees it, RᵀIR (kg·m², ×10⁻³): moments on the "
    "diagonal, products of inertia off it (tinted). In the principal axes there are none.</p>"
)


class RigidBodyPage(QtWidgets.QWidget):
    """Controls on the left, the body in the center, its axes, components, energy and orientation on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = lrb.LiveRigidBody()
        self.running = False
        self.R = np.eye(3)  # the Principal axes tab's frame, in the body's axes
        self._frames = 0
        self._snap_t: float | None = None  # the instant dragged to; None: the latest
        self._budget = Budget()
        self._pace = 1.0
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._point_start = np.zeros(3)
        self.drift: Drift | None = None
        self.bindings = Bindings(RigidTrial, self)

        # --- left: the body, the start, the kick, the view; then the Things to try
        form = Form("Body")
        self.shape = combo([s.value for s in view.SHAPES], TIPS["shape"])
        form.add("Shape:", self.shape, TIPS["shape"])
        self.mass = form.number("Mass:", 0.1, 50.0, 1.0, 2, " kg", TIPS["mass"])
        self.side_a = form.number("Side a (x):", 10.0, 1000.0, 300.0, 0, " mm", TIPS["a"])
        self.side_b = form.number("Side b (y):", 10.0, 1000.0, 200.0, 0, " mm", TIPS["b"])
        self.side_c = form.number("Side c (z):", 10.0, 1000.0, 100.0, 0, " mm", TIPS["c"])
        self.info = note_label()
        form.row(self.info)
        self.body_form = form
        extra = Form("Point mass")
        self.point = extra.number("Mass:", 0.0, 10.0, 0.0, 2, " kg", TIPS["point"])
        self.offset = [
            extra.number(f"At {axis}:", -500.0, 500.0, 0.0, 0, " mm", TIPS["offset"]) for axis in ("x", "y", "z")
        ]
        spin = Form("Let go")
        self.spin_axis = combo(view.SPIN_AXES, TIPS["spin_axis"])
        spin.add("Spun about:", self.spin_axis, TIPS["spin_axis"])
        self.rate = spin.number("Rate:", 0.0, 30.0, 6.0, 2, " rad/s", TIPS["rate"])
        self.nudge = spin.number("Nudge:", 0.0, 90.0, 1.0, 1, "°", TIPS["nudge"])
        kick = Form("Kick")
        self.kick_axis = combo(view.KICKS, TIPS["kick_axis"])
        kick.add("About:", self.kick_axis, TIPS["kick_axis"])
        self.kick_size = kick.number("Size:", 0.0005, 1.0, 0.01, 4, " N·m·s", TIPS["kick_size"])
        self.kick_button = QtWidgets.QPushButton("Kick")
        self.kick_button.setToolTip(TIPS["kick"])
        self.kick_button.clicked.connect(self.kick)
        kick.row(self.kick_button)
        shown = Form("Show")
        self.vectors = QtWidgets.QCheckBox("Vectors L, ω, τ")
        self.vectors.setToolTip(TIPS["vectors"])
        shown.row(self.vectors)
        self.principal_box = QtWidgets.QCheckBox("Principal axes")
        self.principal_box.setToolTip(TIPS["principal"])
        shown.row(self.principal_box)
        self.path_box = combo(view.PATHS, TIPS["path"])
        shown.add("ω's path:", self.path_box, TIPS["path"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the body, "
            "some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        # --- center: the body, the run, the readout
        self.view = BodyView()
        self.view.setMinimumHeight(260)
        self.view.grip_taken.connect(self._on_grip_taken)
        self.view.grip_moved.connect(self._on_grip_moved)
        self.view.point_taken.connect(self._on_point_taken)
        self.view.point_moved.connect(self._on_point_moved)
        self.view.kicked.connect(self._on_kicked)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to the start, held there until started.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())
        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(self.view, 1)
        cv.addLayout(row)
        cv.addWidget(self.readout)

        # --- right: Principal axes, Components, Energy, Orientation, Theory
        self.frame_view = FrameView()
        self.frame_view.setMinimumHeight(220)
        self.frame_view.frame_dragged.connect(self._on_frame_dragged)
        self.frame_reset = QtWidgets.QPushButton("Back to the body's axes")
        self.frame_reset.setToolTip("<p>Put the frame back along the body's own x, y, z.</p>")
        self.frame_reset.clicked.connect(self.reset_frame)
        self.tensor_text = LiveLabel(wrap=True)
        self.tensor_text.setToolTip(AXES_TIP)
        self.axes_note = note_label()
        axes = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(axes)
        av.addWidget(self.frame_view, 3)
        av.addWidget(self.frame_reset, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        av.addWidget(self.tensor_text)
        av.addWidget(self.axes_note)

        self.components = ComponentsTab(
            [f.value for f in FRAMES],
            {"show": TIPS["comp_show"], "frame": TIPS["comp_frame"], "span": TIPS["comp_span"]},
            SNAPSHOT_TIP,
        )
        self.components.changed.connect(self._draw_components)
        self.components.dragged.connect(self._on_snapshot_dragged)
        self.energy = EnergyTab(balance=lrb.energy_view, tip=ENERGY_TIP, empty="Let it go to see its energy.")
        self.marks = ChangeMarks(self.energy.plot)

        pose = Form("Let go turned (Euler's angles, z-x-z)")
        self.pose = [
            pose.number("φ, about Z:", -180.0, 180.0, 0.0, 1, "°", TIPS["pose"]),
            pose.number("θ, then about x:", 0.0, 180.0, 0.0, 1, "°", TIPS["pose"]),
            pose.number("ψ, then about z:", -180.0, 180.0, 0.0, 1, "°", TIPS["pose"]),
        ]
        for turn in self.pose[0::2]:
            turn.setWrapping(True)
        self.orient_text = LiveLabel(wrap=True)
        drift = Form("Step it three ways (torque-free)")
        self.drift_step = combo([name for name, _ in view.DRIFT_STEPS], TIPS["drift_step"])
        drift.add("Step:", self.drift_step, TIPS["drift_step"])
        self.drift_span = combo([f"{sig(v)} s" for v in view.DRIFT_SPANS], TIPS["drift_span"])
        drift.add("For:", self.drift_span, TIPS["drift_span"])
        self.drift_button = QtWidgets.QPushButton("Step them")
        self.drift_button.setToolTip(DRIFT_TIP)
        self.drift_button.clicked.connect(self.step_three)
        drift.row(self.drift_button)
        self.drift_plot = plot("Off by", "°", "Time", "s", log_y=True, height=180)
        self.drift_plot.setToolTip(DRIFT_TIP)
        add_legend(self.drift_plot.getPlotItem(), offset=(-10, -10))
        self.drift_items = [pg.PlotDataItem(name=n) for n in ("rotation matrix", "Euler angles", "quaternion")]
        for item in self.drift_items:
            self.drift_plot.addItem(item)
        self.strayed_plot = plot("Not a rotation by", None, "Time", "s", log_y=True, height=150)
        self.strayed_plot.setToolTip(DRIFT_TIP)
        add_legend(self.strayed_plot.getPlotItem(), offset=(-10, -10))
        self.strayed_items = [
            pg.PlotDataItem(name=n) for n in ("matrix: ‖BᵀB − 1‖", "quaternion left alone: ||q| − 1|")
        ]
        for item in self.strayed_items:
            self.strayed_plot.addItem(item)
        self.drift_note = note_label("Press <i>Step them</i> to step the body's start three ways.")

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(axes, "Principal axes")
        self.tabs.addTab(self.components, "Components")
        self.tabs.addTab(self.energy, "Energy")
        self.tabs.addTab(
            ColumnScroll(column(pose, self.orient_text, drift, self.drift_plot, self.strayed_plot, self.drift_note)),
            "Orientation",
        )
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, column(form, extra, spin, kick, shown, self.trials), centre, self.tabs)

        b = self.bindings
        b.bind("shape", self.shape, choices=view.SHAPES)
        b.bind("mass", self.mass)
        for field, box in (("a", self.side_a), ("b", self.side_b), ("c", self.side_c)):
            b.bind(field, box, scale=0.001)
        b.bind("point", self.point)
        for field, box in zip(("point_x", "point_y", "point_z"), self.offset, strict=True):
            b.bind(field, box, scale=0.001)
        b.bind("spin_axis", self.spin_axis)
        b.bind("rate", self.rate)
        b.bind("nudge", self.nudge)
        for field, box in zip(("pose_phi", "pose_theta", "pose_psi"), self.pose, strict=True):
            b.bind(field, box)
        b.bind("kick_axis", self.kick_axis)
        b.bind("kick_size", self.kick_size)
        b.bind("tab", self.tabs)
        b.bind("show", self.components.show_box)
        b.bind("frame", self.components.frame_box, choices=FRAMES)
        b.bind("vectors", self.vectors)
        b.bind("principal", self.principal_box)
        b.bind("path", self.path_box)
        b.bind("drift_step", self.drift_step)
        b.bind("drift_span", self.drift_span)
        b.write(RigidTrial("", ""))
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "3D rigid body", self._tick, self._runs, self._sim_t)
        self._push_body()
        self.restart()
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> RigidTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(RigidTrial("", ""))

    @property
    def body(self):
        return self.live.body

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(RigidTrial("", "", **setup))

    def apply_trial(self, t: RigidTrial) -> None:
        """A setup: the body as it says, let go as it says (kicked too with `kicked`), at its speed."""
        self.bindings.write(t)
        self.speed.setCurrentIndex(SPEEDS.index(t.speed) if t.speed in SPEEDS else SPEEDS.index(1.0))
        self._handled_at = None
        self.trials.show_note(t.note)
        self._push_body()
        self.reset_frame()
        self.restart()
        if t.kicked:
            J, held = view.kick_impulse(t.kick_axis, t.kick_size)
            self.live.kick(J, held)
        self._run(True)  # a trial lets it go
        if t.tab == view.TAB_ORIENTATION and t.name == "Step it three ways":
            self.step_three()
        self._on_view_options()

    # ------------------------------------------------------------- what the reader changes
    _BODY = ("shape", "mass", "a", "b", "c", "point", "point_x", "point_y", "point_z")
    _START = ("spin_axis", "rate", "nudge", "pose_phi", "pose_theta", "pose_psi")
    _VIEW = ("vectors", "principal", "path")

    def _on_field(self, field: str) -> None:
        if field in self._BODY:
            self._handled()
            self._push_body()
        elif field in self._START:
            self.restart()
        elif field in self._VIEW:
            self._on_view_options()
        elif field in ("drift_step", "drift_span"):
            self._clear_drift()
        elif field in ("tab", "show", "frame"):
            self._draw_tab()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _push_body(self) -> None:
        """The body to the controls: a live change as it turns (L kept)."""
        s = self.practice_state()
        shape = s.shape
        names = {
            Shape.CUBOID: ("Side a (x):", "Side c (z):"),
            Shape.CYLINDER: ("Radius a:", "Length c (z):"),
            Shape.SPHERE: ("Radius a:", "Length c (z):"),
        }[shape]
        form = self.body_form
        form.label(self.side_a).setText(names[0])
        form.label(self.side_c).setText(names[1])
        for box, on in ((self.side_b, shape is Shape.CUBOID), (self.side_c, shape is not Shape.SPHERE)):
            box.setVisible(on)
            form.label(box).setVisible(on)
        body = view.body_of(s)
        self.live.set_body(body)
        self.view.set_body(body)
        self.frame_view.set_body(body)
        self.info.setText(view.info(body))
        self._draw_axes()
        self._draw_now()

    def _on_view_options(self) -> None:
        self.view.show_vectors = self.vectors.isChecked()
        self.view.show_principal = self.principal_box.isChecked()
        self.view.path_mode = self.path_box.currentIndex()
        self._draw_now()

    def _box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {"a": self.side_a, "b": self.side_b, "c": self.side_c, "mass": self.mass}[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._box(name).value()

    def _on_grip_moved(self, name: str, value: float) -> None:
        start = self._grip_start
        if name == "mass":
            new = view.GRIPS["mass"].dragged(start, value)
        else:
            new = 1000 * view.side_dragged(start / 1000, value)
        box = self._box(name)
        box.blockSignals(True)
        box.setValue(new)
        box.blockSignals(False)
        self._handled()
        self._push_body()

    def _on_point_taken(self) -> None:
        self._point_start = np.array([box.value() / 1000 for box in self.offset])

    def _on_point_moved(self, dx: float, dy: float, dz: float) -> None:
        p = view.offset_dragged(self._point_start, np.array([dx, dy, dz]))
        for box, v in zip(self.offset, p, strict=True):
            box.blockSignals(True)
            box.setValue(1000 * v)
            box.blockSignals(False)
        self._handled()
        self._push_body()

    def _on_kicked(self, jx: float, jy: float, jz: float) -> None:
        self._handled()
        self.live.kick(np.array([jx, jy, jz]), Torque.SPACE)
        self._run(True)

    def kick(self) -> None:
        """The Kick button: its impulse, from now (a body at rest is set going)."""
        self._handled()
        s = self.practice_state()
        J, held = view.kick_impulse(s.kick_axis, s.kick_size)
        self.live.kick(J, held)
        self._run(True)

    def _on_frame_dragged(self, frm: np.ndarray, to: np.ndarray) -> None:
        _, P = self.body.principal()
        self.R = view.frame_after_drag(self.R, P, frm, to)
        self.frame_view.set_frame(self.R)
        self._draw_axes()

    def reset_frame(self) -> None:
        self.R = np.eye(3)
        self.frame_view.set_frame(self.R)
        self._draw_axes()

    # ------------------------------------------------------------- the run
    def restart(self) -> None:
        """Let the body go again from the start (if it is running; held there if not)."""
        s = self.practice_state()
        self._clear_drift()
        self._snap_t = None
        self.live.start(s.spin_axis, s.rate, s.nudge, view.pose(s))
        nudged = s.rate != 0.0 and s.nudge != 0.0
        self.view.nudged = s.spin_axis if nudged else None
        self._pace = 1.0
        self._draw_tab()
        self._draw_now()

    def _on_run(self, on: bool) -> None:
        self.running = on
        if on:
            self.loop.start()
        else:
            self._draw_tab()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _runs(self) -> bool:
        return self.running

    def _sim_t(self) -> float:
        return self.live.t

    def frame_context(self) -> str:
        return f"{self.shape.currentText()}, {self.spin_axis.currentText()}, {sig(self.rate.value())} rad/s"

    def reset(self) -> None:
        """Back to the start, held there until started."""
        self.running = False
        self.run_button.rest()
        self.restart()

    def _tick(self, dt: float) -> None:
        self.step(dt * float(self.speed.currentData()), FRAME_BUDGET)

    def step(self, duration: float, budget: float | None = None) -> None:
        """Run the body on by `duration` s of simulated time and redraw. With a `budget` (s of computing: the frame
        loop's), no more steps than it allows at the cost seen so far; the rest is dropped (a fast spin plays
        slower than asked). None: all of it."""
        steps = 10**9 if budget is None else max(1, int(self._budget.allows(PROBE_STEPS, budget)))
        began = time.perf_counter()
        self.live.advance(duration, max_steps=steps)
        if self.live.last_steps:
            self._budget.spent(time.perf_counter() - began, self.live.last_steps)
        if duration > 0:
            self._pace = 0.8 * self._pace + 0.2 * (1.0 - self.live.dropped / duration)
        if self._handled_at is not None and self.live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._draw_now()
        self._draw_live_tab()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.frame_view.apply_theme()
        self.components.apply_theme()
        self.energy.apply_theme()
        self.marks.apply_theme()
        for item, color in zip(self.drift_items, (c.mass[0], c.mass[1], c.mass[2]), strict=True):
            item.setPen(pg.mkPen(color, width=1.5))
        for item, color in zip(self.strayed_items, (c.mass[0], c.mass[2]), strict=True):
            item.setPen(pg.mkPen(color, width=1.5))
        self._draw_axes()
        self._draw_tab()
        self._draw_now()

    @coalesce.coalesced
    def _draw_now(self) -> None:
        live = self.live
        n = live.record.size
        if n == 0:
            return
        y = live.record.y[n - 1]
        q, L, tau = y[lrb.Q], y[lrb.MOMENTUM], y[lrb.TORQUE]
        I_inv = np.linalg.inv(self.body.inertia())
        _, ys = live.record.window(TRAIL)
        k = slice(None, None, max(1, len(ys) // 600))
        B = rotation.matrix(ys[k, lrb.Q])
        omega = np.einsum(
            "nij,nj->ni", B, np.einsum("ij,nj->ni", I_inv, np.einsum("nji,nj->ni", B, ys[k, lrb.MOMENTUM]))
        )
        size = np.linalg.norm(omega, axis=1)
        trail = omega[size > 1e-12] / size[size > 1e-12, None]
        _, ys = live.record.window(POLHODE)
        k = slice(None, None, max(1, len(ys) // 1200))
        w_body = np.einsum(
            "ij,nj->ni", I_inv, np.einsum("nji,nj->ni", rotation.matrix(ys[k, lrb.Q]), ys[k, lrb.MOMENTUM])
        )
        size = np.linalg.norm(w_body, axis=1)
        on_body = w_body[size > 1e-12] / size[size > 1e-12, None]
        self.view.draw(q, L, tau, trail, on_body)
        B0 = rotation.matrix(q[None])[0]
        w = B0 @ (I_inv @ (B0.T @ L))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        self.readout.setText(
            view.readout(live.t, w, L, 0.5 * float(w @ L), view.nudge_note(self.practice_state()), self._pace)
        )

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == view.TAB_COMPONENTS:
            self._draw_components()
        elif i == view.TAB_ENERGY:
            self._draw_energy(False)
        elif i == view.TAB_ORIENTATION:
            self._draw_orientation()

    def _draw_live_tab(self) -> None:
        self._frames += 1
        i = self.tabs.currentIndex()
        if i == view.TAB_COMPONENTS:
            self._draw_components()
        elif i == view.TAB_ENERGY:
            self._draw_energy(True)
        elif i == view.TAB_ORIENTATION and (not self.running or self._frames % SNAPSHOT_FRAMES == 0):
            self._draw_orientation()

    def _draw_energy(self, frame: bool) -> None:
        self.energy.draw(self.live.record, frame)
        self.marks.draw(self.live.edits, self.live.t - 30.0)

    def _draw_axes(self) -> None:
        v = view.axes_view(self.body, self.R)
        names = ["x′", "y′", "z′"]
        T = 1e3 * v.tensor
        big = float(np.abs(T).max())
        texts = [[entry(float(T[i, j]), big).replace("-", "−") for j in range(3)] for i in range(3)]
        marked = [[i != j and texts[i][j] != "0" for j in range(3)] for i in range(3)]
        self.tensor_text.setText(
            "<p><b>I</b> in the frame, ×10⁻³ kg·m² (products of inertia in bold):</p>"
            + table_html(texts, names, names, ["i"] * 3, ["i"] * 3, "", marked=marked)
        )
        self.axes_note.setText(v.note)

    def _samples(self):
        """(t, body rows, L, τ) over the span picked, thinned to CHECK_POINTS; None before a run."""
        r = self.live.record
        n = r.size
        if n < 2:
            return None
        span = self.components.span()
        t, y = r.t[:n], r.y[:n]
        first = 0 if span is None else int(np.searchsorted(t, t[-1] - span))
        k = slice(first, n, max(1, -(-(n - first) // CHECK_POINTS)))
        return t[k], _rows(y[k, lrb.Q]), y[k, lrb.MOMENTUM], y[k, lrb.TORQUE]

    def _draw_components(self) -> None:
        tab = self.components
        show = tab.show_box.currentIndex()
        frame = FRAMES[tab.frame_box.currentIndex()]
        data = self._samples()
        if data is None:
            tab.clear("Let it go to see its components.")
            return
        t, rows, momentum, torque = data
        I_body = self.body.inertia()
        _, P = self.body.principal()
        axes = frame_rows(frame, rows, P)
        if show == SHOW_I:
            turn = np.einsum("nij,nkj->nik", axes, rows)
            in_axes = np.einsum("nik,kl,njl->nij", turn, I_body, turn)
        else:
            if show == SHOW_W:
                body_L = np.einsum("nij,nj->ni", rows, momentum)
                vector = np.einsum("nji,nj->ni", rows, np.linalg.solve(I_body, body_L.T).T)
            else:
                vector = momentum if show == SHOW_L else torque
            in_axes = np.einsum("nij,nj->ni", axes, vector)
        kicked = bool(np.abs(torque).max() > 0)
        tab.draw(t, series(show, view.AXIS_NAMES[frame], in_axes), view.components_note(show, frame, kicked))
        if not self.running or self._frames % SNAPSHOT_FRAMES == 0:
            self._draw_snapshot()

    def _instant(self) -> int:
        n = self.live.record.size
        if self._snap_t is None or self.running:
            return max(n - 3, 0)
        return min(int(np.searchsorted(self.live.record.t[:n], self._snap_t)), n - 1)

    def snapshot_now(self) -> rotation.Snapshot | None:
        r = self.live.record
        n = r.size
        if n < 2:
            return None
        t = r.t[:n]
        k = self._instant()
        near = slice(max(k - 2, 0), min(k + 3, n))
        y = r.y[near]
        rows = _rows(y[:, lrb.Q])
        frame = FRAMES[self.components.frame_box.currentIndex()]
        _, P = self.body.principal()
        turning = Turning.FIXED if frame is Axes.SPACE else Turning.BODY
        return rotation.snapshot(
            t[near], rows, frame_rows(frame, rows, P), y[:, lrb.MOMENTUM], y[:, lrb.TORQUE], self.body.inertia(),
            turning, k - near.start, kind=frame,
        )  # fmt: skip

    def _draw_snapshot(self) -> None:
        s = self.snapshot_now()
        if s is None:
            self.components.set_snapshot(None, "")
            return
        self.components.set_snapshot(
            s.t,
            snapshot_html(
                s,
                view.WHERE[FRAMES[self.components.frame_box.currentIndex()]],
                frame_note="AᵀB = Pᵀ, the body's axes in its principal ones: constant, as both turn with it.",
            ),
        )

    def _on_snapshot_dragged(self, t: float) -> None:
        self._snap_t = t
        self._draw_snapshot()

    def _draw_orientation(self) -> None:
        r = self.live.record
        if r.size == 0:
            self.orient_text.setText("")
            return
        k = self._instant()
        y = r.y[k]
        o = view.orientation_view(float(r.t[k]), y[lrb.Q], y[lrb.MOMENTUM], self.body)
        phi, theta, psi = o.angles

        def rate(v: float) -> str:
            if not math.isfinite(v):
                return "∞"
            return "0" if abs(v) < 1e-9 else sig(v).replace("-", "−")

        out = [
            f"<p><b>At t = {sig(o.t, 4)} s</b>, the body's orientation four ways.</p>",
            "<p><b>1. Rotation matrix</b> B: its columns are the body's axes x, y, z in space (drawn on the body). "
            "Nine numbers, held to three by BᵀB = 1; turns compose by multiplying, and a vector's components go "
            "from the body's axes to space's as v = B v<sub>b</sub>.</p>",
            equation("B =", bracket(o.B)),
            "<p><b>2. Euler's angles</b>, z-x-z: turn φ about Z, then θ about the line of nodes (where x has got "
            "to), then ψ about the body's z, so B = R<sub>z</sub>(φ) R<sub>x</sub>(θ) R<sub>z</sub>(ψ).</p>",
            f"<p>φ = {sig(phi)}°, θ = {sig(theta)}°, ψ = {sig(psi)}°.".replace("-", "−")
            + (
                " <b>Locked:</b> sin θ = 0, so φ and ψ turn about the same axis and only their "
                + ("sum" if theta < 1.0 else "difference")
                + " is set (ψ is taken as 0)."
                if o.locked
                else ""
            )
            + "</p>",
            f"<p>Their rates from ω: φ̇ = (ω₁ sin ψ + ω₂ cos ψ)/sin θ = {rate(o.rates[0])}, θ̇ = {rate(o.rates[1])}, "
            f"ψ̇ = ω₃ − φ̇ cos θ = {rate(o.rates[2])} rad/s; 1/sin θ = "
            + ("∞" if abs(o.sin_theta) < rotation.LOCK else sig(1 / abs(o.sin_theta)))
            + ". Near θ = 0 or 180° φ̇ and ψ̇ grow without bound, whatever ω is.</p>",
            "<p><b>3. Quaternion</b> q = (cos χ/2, sin χ/2 n̂): every orientation is one turn χ about one axis n̂. "
            "Four numbers with |q| = 1; q̇ = ½ q ⊗ (0, ω) has no singular place, which is why the page steps it.</p>",
            equation("q =", bracket(o.q), "n̂ =", bracket(o.axis)),
            f"<p>A turn of χ = {sig(o.chi)}° about n̂.</p>",
            "<p><b>4. Homogeneous transform</b> T, 4 × 4: B with the shape's center's place in space as a fourth "
            "column, so a point of the body p (from the shape's center, a 1 as its fourth component) is at T(p, 1) "
            "in space, and a direction (0) only turns.</p>",
            equation("T =", bracket(o.T)),
        ]
        if o.point is not None:
            out += [
                "<p>The point mass, at p in the body, is at T(p, 1) in space (mm):</p>",
                equation("T", bracket(o.point[0]), "→", bracket(o.point[1])),
            ]
        self.orient_text.setText("".join(out))

    def _clear_drift(self) -> None:
        self.drift = None
        for item in (*self.drift_items, *self.strayed_items):
            item.setData([], [])
        self.drift_note.setText("Press <i>Step them</i> to step the body's start three ways.")

    def step_three(self) -> None:
        """Step the body's start (no kicks) three ways at the step picked, and plot how each drifts."""
        s = self.practice_state()
        body = view.body_of(s)
        omega = lrb.start_rate(body, s.spin_axis, s.rate, s.nudge)
        rate = float(np.linalg.norm(omega))
        if rate == 0.0:
            self._clear_drift()
            self.drift_note.setText("It isn't turning: give it a rate under <i>Let go</i> to step.")
            return
        h = 2.0 * math.pi / rate / view.DRIFT_STEPS[s.drift_step][1]
        q0 = rotation.quaternion(rotation.from_euler(*np.radians(view.pose(s))))
        d = compare(body, omega, q0, view.DRIFT_SPANS[s.drift_span], h)
        self.drift = d
        floor = 1e-12
        for item, values in zip(self.drift_items, (d.matrix, d.euler, d.quaternion), strict=True):
            ok = np.isfinite(values)
            item.setData(d.t[ok], np.maximum(values[ok], floor))
        for item, values in zip(self.strayed_items, (d.orthogonality, d.length), strict=True):
            item.setData(d.t, np.maximum(values, floor))
        self.drift_note.setText(view.drift_note(d, h))


def _rows(q: np.ndarray) -> np.ndarray:
    """The body's axes in space as rows (n, 3, 3), for quaternions q (n, 4)."""
    return np.transpose(rotation.matrix(q), (0, 2, 1))


def frame_rows(frame: Axes, body_rows: np.ndarray, P: np.ndarray) -> np.ndarray:
    """A frame's axes in space as rows (n, 3, 3): space's, the body's, or its principal axes (P's columns)."""
    if frame is Axes.SPACE:
        return np.broadcast_to(np.eye(3), body_rows.shape).copy()
    if frame is Axes.BODY:
        return body_rows
    return np.einsum("ji,njk->nik", P, body_rows)
