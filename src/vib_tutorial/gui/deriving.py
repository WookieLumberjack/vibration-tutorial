"""Deriving the equations page (#478 Phase 4): two systems derived two ways, each running live.

After the mass on a spring and the pendulum, a rotation joined to a translation: a disc rolling without slipping
on a block that slides on the floor (`view_models/live_disc_block.LiveDiscBlock`: stepped exactly, its floor's
friction sticking and slipping), and a double pendulum (`live_double_pendulum.LiveDoublePendulum`: the whole
equations with the linear ghost and a twin beside them), picked by *System*. Left: the system's boxes, then the
Things to try (setups to go back to; their predictions are asked once the reader has handled the system). Center:
the system drawn (`deriving_view`: pluck it, or drag its grips to change it as it runs, the motion carried on by
its momenta) with each body cut free beside it (two `free_body_view.FreeBodyView`s, each body drawn as it is with
its forces where they act: the block and the disc, the contact force F<sub>t</sub> on both; or each bob at its rods),
the run's controls, the
coordinates against time, and a readout. Right: the **Equations** tab (Lagrange's derivation with the system's
numbers, in the coordinates picked), **Two ways** (the free-body diagrams' derivation, and the force of
constraint they had to find, worked out from the run), **Energy** (the balance through every change, friction's
heat apart) and the Theory.

What the page shows is `view_models/deriving.py`'s; its trials, problems, tips and notes are `deriving_trials.py`'s
(no Qt). The controls are bound to the state (`DerivingTrial`) by `bindings.Bindings`, so Defaults round-trips by
construction.

Working on it: `tests/test_deriving_page.py` (the page live: plucks, grips, the free-body diagrams adding up, the
constraint forces, both systems, predictions after play), `test_live_disc_block.py`, `test_live_double_pendulum.py`
(the Qt-free parts), `test_readiness.py`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from ..core.stepping import FRAME_BUDGET, Budget
from ..course.deriving_trials import NOTES_HTML, PROBLEMS, TIPS, TRIALS
from ..course.style import colors
from ..view_models import deriving as view
from ..view_models import live_disc_block as ldb
from ..view_models import live_double_pendulum as ldp
from ..view_models.deriving import DISC, PENDULUM, DerivingTrial
from ..view_models.free_body import ArrowScale
from ..view_models.live_run import EnergyView
from ..view_models.text import fmt
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .deriving_view import DiscBlockView, DoublePendulumView
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, theory, three_panes
from .live_parts import ChangeMarks, EnergyTab, run_row
from .plots import decimate
from .scrub import Scrub
from .theming import add_legend, mute
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "DerivingPage"]

STRIP_SECONDS = 10.0  # the time plot's window
PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on
CONSTRAINT_EVERY = 0.15  # s between redraws of the Two ways tab's plot while it runs
TIME_TIP = (
    "<p>The coordinates as it runs, the last 10 s. The disc on the block: the block's x and the disc's travel along "
    "it, s. The double pendulum: each rod's angle, θ₁ and θ₂, with the linear model's from the same release in "
    "gray. A dashed line marks a change: the motion carries on through it. Paused, drag the line at the end back "
    "to see it then.</p>"
)
FORCES_TIP = (
    "<p>Each body's forces now, its symbol and size a row each, cut apart as a free-body diagram cuts them: for the disc on the block, "
    "the block's (top) and the disc's (bottom), the contact force F<sub>t</sub> on both, equal and opposite, which "
    "the free-body diagrams must solve for and Lagrange's equations never need; the disc's spin, F<sub>t</sub>'s "
    "moment Jθ̈, as an arc. For the double pendulum, each bob cut free at its rods, as it is now: its weight straight "
    "down and each rod's pull along the rod. Each body is drawn as it is, each force from where it acts; the dashed "
    "arrow is their sum, the mass times its acceleration (a bob's has a part toward the pivot as it swings round).</p>"
)
CONSTRAINT_TIP = (
    "<p>The force of constraint the free-body diagrams had to find and Lagrange's equations never needed, worked "
    "out from the run: the contact force rolling takes at the disc's foot, or the rods' pulls.</p>"
)
ENERGY_TIP = (
    "<p>Where the energy went: what your hand put in (a pluck), what the dampers and the floor's friction took out "
    "(friction only while the block slides), what each change did, and what's stored now. Put in, less taken out, "
    "with the changes, is what's stored, at every instant.</p>"
)


class DerivingPage(QtWidgets.QWidget):
    """The system's controls on the left, the live system and its forces in the center, the tabs on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.disc_live = ldb.LiveDiscBlock()
        self.pendulum_live = ldp.LiveDoublePendulum()
        self.running = False
        self.scales = (ArrowScale(room=1.0), ArrowScale(room=1.0))
        self.aside = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._budget = Budget()
        self._constraint_at = -math.inf
        self.bindings = Bindings(DerivingTrial, self)

        # --- left: the system, its boxes, then the Things to try
        pick = Form("System")
        self.system = combo(list(view.SYSTEMS), TIPS["system"])
        pick.add("System:", self.system, TIPS["system"])

        disc = Form("The disc and the block")
        self.block = disc.number("Block m₁:", 0.05, 100.0, 2.0, 3, " kg", TIPS["block"])
        self.disc = disc.number("Disc m₂:", 0.05, 100.0, 1.0, 3, " kg", TIPS["disc"])
        self.shape = combo([s.value for s in view.SHAPES], TIPS["shape"])
        disc.add("Rolling:", self.shape, TIPS["shape"])
        self.radius = disc.number("Radius r:", 0.02, 0.4, 0.1, 3, " m", TIPS["radius"])
        self.k1 = disc.number("Wall spring k₁:", 1.0, 1e5, 400.0, 4, " N/m", TIPS["k1"])
        self.c1 = disc.number("Wall damper c₁:", 0.0, 1000.0, 1.0, 3, " N·s/m", TIPS["c1"])
        self.k2 = disc.number("Axle spring k₂:", 1.0, 1e5, 200.0, 4, " N/m", TIPS["k2"])
        self.c2 = disc.number("Axle damper c₂:", 0.0, 1000.0, 0.5, 3, " N·s/m", TIPS["c2"])
        self.friction = disc.number("Floor friction μ:", 0.0, 1.0, 0.02, 3, "", TIPS["friction"])
        self.disc_info = note_label()
        disc.row(self.disc_info)
        self.disc_box = disc

        pend = Form("The double pendulum")
        self.upper_bob = pend.number("Upper bob m₁:", 0.05, 100.0, 1.0, 3, " kg", TIPS["upper"])
        self.lower_bob = pend.number("Lower bob m₂:", 0.05, 100.0, 1.0, 3, " kg", TIPS["lower"])
        self.upper_length = pend.number("Upper rod L₁:", 0.1, 2.0, 0.5, 3, " m", TIPS["upper_length"])
        self.lower_length = pend.number("Lower rod L₂:", 0.1, 2.0, 0.5, 3, " m", TIPS["lower_length"])
        self.damping = pend.number("Joint damping c:", 0.0, 10.0, 0.0, 3, " N·m·s/rad", TIPS["damping"])
        self.gravity = pend.number("Gravity g:", 0.0, 100.0, 9.81, 2, " m/s²", TIPS["gravity"])
        self.pendulum_info = note_label()
        pend.row(self.pendulum_info)
        self.pendulum_box = pend

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the "
            "system, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (pick, disc, pend, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the body, its forces, the run, the coordinates against time
        self.disc_view = DiscBlockView()
        self.pendulum_view = DoublePendulumView()
        for v in (self.disc_view, self.pendulum_view):
            v.setMinimumHeight(200)
            v.grip_taken.connect(self._on_grip_taken)
            v.grip_moved.connect(self._on_grip_moved)
            v.released.connect(self._on_let_go)
        self.disc_view.grabbed.connect(self._on_grabbed)
        self.pendulum_view.grabbed.connect(self._on_grabbed)
        self.disc_view.pulled.connect(self._on_pulled)
        self.pendulum_view.turned.connect(self._on_turned)
        self.bodies = QtWidgets.QStackedWidget()
        self.bodies.addWidget(self.disc_view)
        self.bodies.addWidget(self.pendulum_view)

        self.force_titles = (QtWidgets.QLabel(), QtWidgets.QLabel())
        self.forces = (
            FreeBodyView(name="The forces on the first body", tip=FORCES_TIP),
            FreeBodyView(name="The forces on the second body", tip=FORCES_TIP),
        )
        fbd = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(fbd)
        fv.setContentsMargins(0, 0, 0, 0)
        for title, view_ in zip(self.force_titles, self.forces, strict=True):
            mute(title)
            fv.addWidget(title)
            fv.addWidget(view_, 1)

        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.time_plot = plot("Coordinates", "mm", "Time", "s", height=140)
        self.time_plot.setToolTip(TIME_TIP)
        self.time_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.time_plot.getPlotItem(), offset=(-10, 10))
        self.ghost_items = (pg.PlotDataItem(), pg.PlotDataItem())
        self.curves = (pg.PlotDataItem(name="x"), pg.PlotDataItem(name="s"))
        for item in (*self.ghost_items, *self.curves):
            self.time_plot.addItem(item)
        decimate(self.time_plot)
        self.marks = ChangeMarks(self.time_plot)
        self.scrub = Scrub(self.time_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.bodies, 1)
        top.addWidget(fbd, 1)  # the bodies cut free, drawn as they are, need the room
        cv.addLayout(top, 3)
        cv.addLayout(row)
        cv.addWidget(self.time_plot, 2)
        cv.addWidget(self.readout)

        # --- right: Equations, Two ways, Energy, Theory
        equations = QtWidgets.QWidget()
        ev = QtWidgets.QVBoxLayout(equations)
        coords = Form("")
        self.coordinates = combo([c.value for c in view.COORDINATES], TIPS["coordinates"])
        coords.add("Coordinates:", self.coordinates, TIPS["coordinates"])
        self.angles = combo([a.value for a in view.ANGLES], TIPS["angles"])
        coords.add("Angles:", self.angles, TIPS["angles"])
        self.coords_box = coords
        ev.addWidget(coords)
        self.equations = QtWidgets.QTextBrowser()
        self.equations.setAccessibleName("Lagrange's derivation")
        ev.addWidget(self.equations, 1)

        two = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(two)
        self.two_ways = QtWidgets.QTextBrowser()
        self.two_ways.setAccessibleName("The free-body diagrams' derivation")
        self.constraint_plot = plot("Force of constraint", "N", "Time", "s", height=130)
        self.constraint_plot.setToolTip(CONSTRAINT_TIP)
        self.constraint_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.constraint_plot.getPlotItem(), offset=(-10, 10))
        self.constraint_items = (pg.PlotDataItem(name="Fₜ"), pg.PlotDataItem(name="R₂"))
        for item in self.constraint_items:
            self.constraint_plot.addItem(item)
        self.constraint_note = note_label()
        tv.addWidget(self.two_ways, 3)
        tv.addWidget(self.constraint_plot, 2)
        tv.addWidget(self.constraint_note)

        self.energy = EnergyTab(balance=self._balance, tip=ENERGY_TIP, empty="Pluck it to see where the energy goes.")
        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(equations, "Equations")
        self.tabs.addTab(two, "Two ways")
        self.tabs.addTab(self.energy, "Energy")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        self.bindings.bind("system", self.system)
        self.bindings.bind("shape", self.shape, choices=view.SHAPES)
        self.bindings.bind("coordinates", self.coordinates, choices=view.COORDINATES)
        self.bindings.bind("angles", self.angles, choices=view.ANGLES)
        self.boxes = {
            "block": self.block,
            "disc": self.disc,
            "radius": self.radius,
            "k1": self.k1,
            "c1": self.c1,
            "k2": self.k2,
            "c2": self.c2,
            "upper": self.upper_bob,
            "lower": self.lower_bob,
            "upper_length": self.upper_length,
            "lower_length": self.lower_length,
        }  # each grip's box, by its field
        for field, widget in (
            *self.boxes.items(),
            ("friction", self.friction),
            ("damping", self.damping),
            ("gravity", self.gravity),
            ("tab", self.tabs),
        ):
            self.bindings.bind(field, widget)
        self.bindings.write(DerivingTrial("", ""))
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Deriving the equations", self._tick, self._runs, self._sim_t)
        self._apply_system()
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> DerivingTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(DerivingTrial("", ""))

    @property
    def is_disc(self) -> bool:
        return self.system.currentIndex() == DISC

    @property
    def live(self) -> ldb.LiveDiscBlock | ldp.LiveDoublePendulum:
        return self.disc_live if self.is_disc else self.pendulum_live

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(DerivingTrial("", "", **setup))

    def apply_trial(self, t: DerivingTrial) -> None:
        """A setup: the system as it says, from rest, then pulled to (pull1, pull2) and let go."""
        self.bindings.write(t)
        self._apply_system()
        self.reset()
        self._handled_at = None
        self.trials.show_note(t.note)
        if view.plucked(t):
            if t.system == DISC:
                self.disc_live.hold(t.pull1 / 1000, t.pull2 / 1000)
                self.disc_live.let_go()
            else:
                self.pendulum_live.hold(math.radians(t.pull1), math.radians(t.pull2))
                self.pendulum_live.let_go()
            self._run(True)
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field == "system":
            self._handled()
            self._apply_system()
        elif field in ("tab", "coordinates", "angles"):
            self._draw_equations()
            self._draw_tab()
        else:
            self._handled()
            self._push()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _apply_system(self) -> None:
        """The system picked shown: its boxes, drawing, coordinates and forces; it starts at rest."""
        disc = self.is_disc
        self.disc_box.setVisible(disc)
        self.pendulum_box.setVisible(not disc)
        self.bodies.setCurrentIndex(DISC if disc else PENDULUM)
        for widget, shown in ((self.coordinates, disc), (self.angles, not disc)):
            widget.setVisible(shown)
            label = self.coords_box.label(widget)
            if label is not None:
                label.setVisible(shown)
        titles = ("On the block", "On the disc") if disc else ("On bob 1", "On bob 2")
        for label, text in zip(self.force_titles, titles, strict=True):
            label.setText(text)
        self.time_plot.setLabel("left", "Coordinates", units="mm" if disc else "°")
        names = ("x (block)", "s (disc on it)") if disc else ("θ₁", "θ₂")
        legend = self.time_plot.getPlotItem().legend
        for item, name in zip(self.curves, names, strict=True):
            item.opts["name"] = name
            if legend is not None:
                legend.removeItem(item)
                legend.addItem(item, name)
        for item in self.ghost_items:
            item.setVisible(not disc)
        self.constraint_items[1].setVisible(not disc)
        self.constraint_items[0].opts["name"] = "Fₜ" if disc else "R₁"
        clegend = self.constraint_plot.getPlotItem().legend
        if clegend is not None:
            for item, name in zip(self.constraint_items, ("Fₜ", "R₂") if disc else ("R₁", "R₂"), strict=True):
                clegend.removeItem(item)
                if item.isVisible():
                    clegend.addItem(item, name)
        self._push()
        self.live.reset()
        for s in (*self.scales, self.aside):
            s.reset()
        self._constraint_at = -math.inf
        self._draw_equations()
        self._draw_live()

    def _push(self) -> None:
        """The live system to the controls: a live change (its momenta kept)."""
        state = self.practice_state()
        if self.is_disc:
            p = view.disc_block(state)
            self.disc_live.set_system(p)
            self.disc_view.set_system(p)
            self.disc_info.setText(view.disc_info(p))
        else:
            q = view.double_pendulum(state)
            self.pendulum_live.set_pendulum(q)
            self.pendulum_view.set_pendulum(q)
            self.pendulum_info.setText(view.pendulum_info(q))
        self._draw_equations()
        if not self.running:
            self._draw_live()

    def _box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return self.boxes[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._box(name).value()

    def _on_grip_moved(self, name: str, value: float) -> None:
        start = self._grip_start
        g = view.GRIPS[name]
        if name in ("radius", "upper_length", "lower_length"):
            new = min(max(start * value, g.low), g.high)
        else:
            new = g.dragged(start, value)
        box = self._box(name)
        box.blockSignals(True)
        box.setValue(new)
        box.blockSignals(False)
        self._handled()
        self._push()

    def _on_grabbed(self, _which: str) -> None:
        self.scrub.hide()
        self._handled()
        if self.is_disc:
            self.disc_live.hold(self.disc_live.x, self.disc_live.s)
        else:
            z = self.pendulum_live.z
            self.pendulum_live.hold(float(z[0]), float(z[1]))
        self._draw_body()

    def _on_pulled(self, x: float, s: float) -> None:
        self.disc_live.hold(x, s)
        self._draw_body()
        self._show_readout()

    def _on_turned(self, th1: float, th2: float) -> None:
        self.pendulum_live.hold(th1, th2)
        self._draw_body()
        self._show_readout()

    def _on_let_go(self) -> None:
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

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
        return view.SYSTEMS[self.system.currentIndex()]

    def reset(self) -> None:
        """Back to rest at t = 0, waiting for Start."""
        self.live.reset()
        for s in (*self.scales, self.aside):
            s.reset()
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._constraint_at = -math.inf
        self._draw_live()

    def _tick(self, dt: float) -> None:
        duration = dt * float(self.speed.currentData())
        duration = min(duration, self._budget.allows(duration, FRAME_BUDGET))
        start = time.perf_counter()
        live = self.live
        before = live.t
        live.advance(duration)
        if live.t > before:
            self._budget.spent(time.perf_counter() - start, live.t - before)
        if self._handled_at is not None and live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._draw_live(frame=True)

    def step(self, duration: float) -> None:
        """Run on by `duration` s of simulated time at once (tests), drawing as the frames would."""
        live = self.live
        end = live.t + duration
        while live.t < end - 1e-9 and live.held is None:
            live.advance(min(0.1, end - live.t) + 1e-12)
        if self._handled_at is not None and live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._constraint_at = -math.inf
        self._draw_live()

    # ------------------------------------------------------------- scrubbing
    def _show_scrub(self) -> None:
        r = self.live.record
        if r.size > 1:
            end = float(r.t[r.size - 1])
            self.scrub.show(end, max(float(r.t[0]), end - STRIP_SECONDS))

    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        ts, y = r.t[: r.size], r.y[: r.size]
        i = int(np.clip(np.searchsorted(ts, t), 0, r.size - 1))
        row = y[i]
        if self.is_disc:
            c = ldb.COL
            p = self.disc_live.system
            z = row[[c["x"], c["s"], c["v"], c["w"]]]
            stuck = bool(row[c["stuck"]])
            self.disc_view.show(float(z[0]), float(z[1]), stuck)
            self._show_forces(
                view.block_body(p, z, float(row[c["floor"]]), stuck, False, self.scales[0], t),
                view.disc_body(p, z, float(row[c["floor"]]), stuck, False, self.scales[1], self.aside, t),
            )
        else:
            c = ldp.COL
            q = self.pendulum_live.pendulum
            z = row[[c["th1"], c["th2"], c["w1"], c["w2"]]]
            self.pendulum_view.show(
                float(z[0]),
                float(z[1]),
                (float(row[c["ghost1"]]), float(row[c["ghost2"]])),
                (float(row[c["twin1"]]), float(row[c["twin2"]])),
            )
            self._show_forces(*view.bob_bodies(q, z, False, self.scales, t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.disc_view.apply_theme()
        self.pendulum_view.apply_theme()
        for f in self.forces:
            f.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        self.energy.apply_theme()
        for i, item in enumerate(self.curves):
            item.setPen(pg.mkPen(c.mass[i], width=1.5))
        for item in self.ghost_items:
            item.setPen(pg.mkPen(c.grey, width=1))  # thin: four wild curves a frame were the page's dearest paint
        self.constraint_items[0].setPen(pg.mkPen(c.force, width=2))
        self.constraint_items[1].setPen(pg.mkPen(c.mass[1], width=2))
        self._draw_tab()

    def _balance(self, t: np.ndarray, y: np.ndarray) -> EnergyView | None:
        """The Energy tab's balance over the record of the system showing."""
        return ldb.energy_view(t, y) if self.is_disc else ldp.energy_view(t, y)

    @coalesce.coalesced
    def _draw_equations(self, *_: object) -> None:
        state = self.practice_state()
        if self.is_disc:
            p = view.disc_block(state)
            eq, two = view.disc_equations(p, state.coordinates), view.disc_two_ways(p)
        else:
            q = view.double_pendulum(state)
            eq, two = view.pendulum_equations(q, state.angles), view.pendulum_two_ways(q)
        for browser, html in ((self.equations, eq), (self.two_ways, two)):
            if browser.property("html") != html:
                bar = browser.verticalScrollBar()
                at = bar.value()
                browser.setHtml(html)
                browser.setProperty("html", html)
                bar.setValue(at)

    @coalesce.coalesced(covers=("_draw_live",))
    def _draw_tab(self, *_: object) -> None:
        self._constraint_at = -math.inf
        self._draw_live()

    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the body and its forces, the coordinates, the readout, and the tab showing."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        end = live.t
        if self.is_disc:
            c = ldb.COL
            self.curves[0].setData(t, 1000 * y[:, c["x"]])
            self.curves[1].setData(t, 1000 * y[:, c["s"]])
        else:
            c = ldp.COL
            self.curves[0].setData(t, np.degrees(y[:, c["th1"]]))
            self.curves[1].setData(t, np.degrees(y[:, c["th2"]]))
            for item, col in zip(self.ghost_items, ("ghost1", "ghost2"), strict=True):
                g = np.degrees(y[:, c[col]])
                g[np.abs(g) > 720.0] = np.nan
                item.setData(t, g, connect="finite")
        self.time_plot.setXRange(max(0.0, end - STRIP_SECONDS), max(end, STRIP_SECONDS), padding=0)
        self.marks.draw(live.edits, end - STRIP_SECONDS)
        self._draw_body()
        self.clock.setText(f"t = {sig(end, 4)} s")
        self._show_readout()
        i = self.tabs.currentIndex()
        if i == view.TAB_TWO_WAYS:
            now = time.perf_counter()
            if not frame or now - self._constraint_at >= CONSTRAINT_EVERY:
                self._constraint_at = now
                self._draw_constraint()
        elif i == view.TAB_ENERGY:
            self.energy.draw(live.record, frame)

    def _show_forces(self, first, second) -> None:
        self.forces[0].show(first)
        self.forces[1].show(second)

    def _draw_body(self) -> None:
        if self.is_disc:
            live = self.disc_live
            p = live.system
            held = live.held is not None
            self.disc_view.show(live.x, live.s, live.stuck)
            z, floor, stuck = live.z, live.floor_force, live.stuck
            self._show_forces(
                view.block_body(p, z, floor, stuck, held, self.scales[0], live.t),
                view.disc_body(p, z, floor, stuck, held, self.scales[1], self.aside, live.t),
            )
        else:
            pl = self.pendulum_live
            held = pl.held is not None
            z = pl.z
            ghost = None if held else (float(pl.ghost[0]), float(pl.ghost[1]))
            twin = None if held else (float(pl.twin[0]), float(pl.twin[1]))
            self.pendulum_view.show(float(z[0]), float(z[1]), ghost, twin)
            self._show_forces(*view.bob_bodies(pl.pendulum, z, held, self.scales, pl.t))

    def _draw_constraint(self) -> None:
        live = self.live
        t, y = live.record.window(view.CONSTRAINT_SECONDS)
        if self.is_disc:
            v = view.contact_view(self.disc_live.system, t, y)
        else:
            v = view.pulls_view(self.pendulum_live.pendulum, t, y)
        for item, curve in zip(self.constraint_items, (*v.curves, None), strict=False):
            if curve is not None:
                item.setData(curve.x, curve.y)
        if len(v.curves) == 1:
            self.constraint_items[1].setData([], [])
        end = live.t
        self.constraint_plot.setXRange(
            max(0.0, end - view.CONSTRAINT_SECONDS), max(end, view.CONSTRAINT_SECONDS), padding=0
        )
        self.constraint_note.setText(v.note)

    def _show_readout(self) -> None:
        if self.is_disc:
            live = self.disc_live
            p = live.system
            if live.held is not None:
                self.readout.setText(
                    f"Held: the block at x = {fmt(live.x, 'm')}, the disc at s = {fmt(live.s, 'm')} on it. Let go "
                    "to pluck it."
                )
                return
            if live.record.size < 2:
                self.readout.setText("Pluck it: drag the block or the disc along and let go.")
                return
            floor = live.floor_force
            if p.sliding > 0 and live.stuck:
                state = f"The floor holds the block with {fmt(abs(floor), 'N')} of the {fmt(p.sliding, 'N')} it can."
            elif p.sliding > 0:
                state = f"The block slides: the floor's friction is {fmt(p.sliding, 'N')} against it."
            else:
                state = "No friction: the motion is linear."
            self.readout.setText(
                f"x = {fmt(live.x, 'm')}, s = {fmt(live.s, 'm')}, the disc turned {sig(math.degrees(live.angle))}°. "
                f"{state} Rolling takes Fₜ = {fmt(live.contact(), 'N')} at the disc's foot."
            )
            return
        pl = self.pendulum_live
        z = pl.z
        if pl.held is not None:
            self.readout.setText(
                f"Held at θ₁ = {sig(view.wrapped_degrees(z[0]))}°, θ₂ = {sig(view.wrapped_degrees(z[1]))}°: let go to "
                "pluck it."
            )
            return
        if pl.record.size < 2:
            self.readout.setText("Pluck it: drag a bob round and let go.")
            return
        self.readout.setText(
            f"θ₁ = {sig(view.wrapped_degrees(z[0]))}°, θ₂ = {sig(view.wrapped_degrees(z[1]))}°. The twin, let go a millionth of a "
            f"radian further over, is {sig(pl.apart())} rad away."
        )
