"""Fluid–structure page (#478): Duffing's mass on a spring, put in water. A cylinder rings on its spring in water or
air, open or in a pipe, carrying the fluid's added mass; or a tank's water sloshes, held still or on a structure it
damps. All of it runs live and is changed as it runs.

The body is stepped as it runs (`view_models/live_fluid.LiveFluid`), not worked out in advance. Left: what runs (the
switch), then its boxes: the cylinder's density, spring, damper, fluid and pipe; the tank's length, depth and screens;
the structure's mass and frequency, and its drive; then the Things to try (their predictions are asked once the
reader has handled the page). Center: the body (`fluid_view.FluidView`: pluck the cylinder or the structure, tap the
water, drag the grips to change it as it runs, the momentum kept), the forces on it beside it (the spring's, the
damper's, the fluid's, the drive's), the run's controls, its displacement (or the surface's at the far wall) against
time, which keeps what came before a change with the change marked, and the readout. Right: the points the reader
lands, by tab: Added mass (each pluck's C<sub>a</sub> and its frequency's fall), Sloshing (each tap's slosh frequency
against the depth), Damper (the structure's swing at each held frequency), with the theory on request; and the Theory.

What the page shows is `view_models/fluid.py`'s; its trials, problems, tips and notes are `fluid_trials.py`'s (no
Qt). The controls are bound to the state (`FluidTrial`) by `bindings.Bindings`, so Defaults round-trips by
construction.

Working on it: `tests/test_fluid_page.py` (the page live: a pluck landing its added mass, a tap its slosh, a dwell
its swing, the grips, predictions after play), `test_live_fluid.py` and `test_fluid_view.py` (the Qt-free parts),
`test_readiness.py`.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.stepping import Budget
from ..course.fluid_trials import NOTES_HTML, PROBLEMS, TIPS, TRIALS
from ..course.style import colors
from ..view_models import fluid as view
from ..view_models import live_fluid as lf
from ..view_models.fluid import (
    BODIES,
    BODY_NAMES,
    BODY_TABS,
    CA_SPAN,
    DAMPER_Y,
    FLUID_NAMES,
    FLUIDS,
    LEGEND,
    MODE_NAMES,
    MODES,
    RATIO_SPAN,
    TAB_ADDED,
    TAB_DAMPER,
    TAB_SLOSH,
    TONNE,
    FluidTrial,
    Landed,
)
from ..view_models.free_body import ArrowScale
from ..view_models.live_fluid import COL, CYLINDER, DRIVE, TANK_HELD, TANK_ON, LiveFluid
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .fluid_view import FluidView
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, set_quietly, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "FluidStructurePage"]

STRIP_SECONDS = 20.0  # the strip's window
PEAK_SECONDS = 4.0  # the drawing's magnification follows the swing this recent
MEASURE_EVERY = 0.2  # s of run between looks for a landed point
SPEEDS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
STRIP_TIP = (
    "<p>The cylinder's or the structure's displacement, or the water's surface at the far wall when the tank is "
    "held, the last 20 s. A dashed line marks a change: the motion carries on through it. Paused, drag the line at "
    "the end back to see it then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the cylinder now: its spring's kx, its damper's cẋ and the fluid's push, −m<sub>a</sub>ẍ, "
    "always against its acceleration. On the structure: its spring's and damper's, the water's pull on the tank's "
    "walls as it sloshes, and the drive's. On the held tank, the water's pull and what holds it still. Dashed, "
    "their sum.</p>"
)
ADDED_TIP = (
    "<p>Each pluck lands a point once it has rung four times: its added mass m<sub>a</sub> = k/ω² − m over "
    "ρ<sub>f</sub>πR², the added-mass coefficient C<sub>a</sub>, against the cylinder's radius over the pipe's "
    "(0: open fluid). <i>Show the theory</i> draws Fritz's (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²).</p>"
)
RATIO_TIP = (
    "<p>Each pluck's frequency over the one its spring would give it in vacuum, against the cylinder's density over "
    "the fluid's (filled: at the pipe now). The theory: 1/√(1 + C<sub>a</sub>ρ<sub>f</sub>/ρ<sub>s</sub>).</p>"
)
SLOSH_TIP = (
    "<p>Each tap lands its slosh frequency against the water's depth (filled: this tank's length). The theory: "
    "ω² = gκ tanh κd with κ = π/L, the shallow water's √(gd)/2L (dashed) and the deep water's √(gπ/L)/2π "
    "(dotted).</p>"
)
DAMPER_TIP = (
    "<p>The structure's swing over its static deflection F/k<sub>s</sub>, built by hand: hold a frequency until "
    "the swing settles and its point lands (filled; hollow, from before a change). The theory: the response with "
    "the tank sloshing, without its water, and Den Hartog's best peak for this much sloshing water.</p>"
)


class FluidStructurePage(QtWidgets.QWidget, LivePage):
    """What runs and its controls on the left, the live body and its plots in the center, the tabs on the right."""

    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = LiveFluid()
        self.landed = Landed()
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._measured_at = -1.0
        self._landed_from: float | None = None  # the change the last landed point was measured since
        self._budget = Budget()
        self._legend: tuple[str, ...] = ()
        self.bindings = Bindings(FluidTrial, self)

        # --- left: what runs, its boxes, then the Things to try
        runs = Form("What runs")
        self.body_box = combo(BODY_NAMES, TIPS["body"])
        runs.add("Body:", self.body_box, TIPS["body"])
        self.info = note_label()
        runs.row(self.info)

        cyl = Form("The cylinder")
        self.density = cyl.number("Density ρ<sub>s</sub>:", 100.0, 20000.0, 7850.0, 0, " kg/m³", TIPS["density"])
        self.stiffness = cyl.number("Stiffness k:", 100.0, 1e6, 1e4, 0, " N/m", TIPS["stiffness"])
        self.damping = cyl.number("Damping c:", 0.0, 1000.0, 5.0, 2, " N·s/m", TIPS["damping"])
        self.fluid = combo(FLUID_NAMES, TIPS["fluid"])
        cyl.add("Fluid:", self.fluid, TIPS["fluid"])
        self.walled = QtWidgets.QCheckBox("In a pipe")
        self.walled.setToolTip(TIPS["walled"])
        cyl.row(self.walled)
        self.ratio = cyl.number("Pipe R<sub>o</sub>/R:", 1.02, 20.0, 1.2, 3, "", TIPS["ratio"])
        self.cylinder_box = cyl

        tank = Form("The tank")
        self.length = tank.number("Length L:", 0.5, 5.0, 2.0, 2, " m", TIPS["length"])
        self.water_depth = tank.number("Depth d:", 0.0, 3.0, 0.4, 3, " m", TIPS["depth"])
        self.screens = tank.number("Screens ζ<sub>d</sub>:", 0.1, 30.0, 13.0, 1, " %", TIPS["screens"])
        self.tank_box = tank

        structure = Form("The structure")
        self.structure_mass = structure.number("Mass M:", 1.0, 100.0, 20.0, 2, " t", TIPS["structure_mass"])
        self.structure_hz = structure.number("Frequency f<sub>s</sub>:", 0.1, 2.0, 0.5, 3, " Hz", TIPS["structure_hz"])
        self.mode = combo(MODE_NAMES, TIPS["mode"])
        structure.add("Drive:", self.mode, TIPS["mode"])
        self.freq = structure.number("Frequency f:", 0.05, 5.0, 0.5, 3, " Hz", TIPS["freq"])
        self.structure_box = structure

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the "
            "body, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for box in (runs, cyl, tank, structure):
            lv.addWidget(box)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the body and its forces, the run, the strip, the readout
        self.body = FluidView()
        self.body.setMinimumHeight(220)
        self.body.grabbed.connect(self._on_grabbed)
        self.body.pulled.connect(self._on_pulled)
        self.body.let_go.connect(self._on_let_go)
        self.body.grip_taken.connect(self._on_grip_taken)
        self.body.grip_moved.connect(self._on_grip_moved)
        self.forces = FreeBodyView(tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0; the landed points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Displacement x", "m", "Time", "s", height=150)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        self.x_item = pg.PlotDataItem()
        self.strip.addItem(self.x_item)
        decimate(self.strip)
        self.marks = ChangeMarks(self.strip)
        self.scrub = Scrub(self.strip)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.body, 3)
        top.addWidget(self.forces, 2)
        cv.addLayout(top, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Added mass, Sloshing, Damper, Theory
        def points_item(size: int = 9) -> pg.PlotDataItem:
            return pg.PlotDataItem(pen=None, symbol="o", symbolSize=size)

        added = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(added)
        self.ca_plot = plot(
            "Added-mass coefficient C<sub>a</sub>",
            None,
            "Cylinder over pipe R/R<sub>o</sub>",
            None,
            log_y=True,
            height=170,
        )
        self.ca_plot.setToolTip(ADDED_TIP)
        self.fritz_item = pg.PlotDataItem()
        self.open_item = pg.PlotDataItem()
        self.ca_points = points_item()
        self.ca_now = pg.PlotDataItem()
        for item in (self.open_item, self.fritz_item, self.ca_now, self.ca_points):
            self.ca_plot.addItem(item)
        self.ratio_plot = plot(
            "Wet over dry frequency", None, "Density ratio ρ<sub>s</sub>/ρ<sub>f</sub>", None, log_x=True, height=170
        )
        self.ratio_plot.setToolTip(RATIO_TIP)
        self.ratio_curve = pg.PlotDataItem()
        self.ratio_points = points_item()
        self.ratio_other = points_item()
        self.ratio_now = pg.PlotDataItem()
        for item in (self.ratio_curve, self.ratio_now, self.ratio_other, self.ratio_points):
            self.ratio_plot.addItem(item)
        self.added_note = note_label()
        av.addWidget(self.ca_plot, 1)
        av.addWidget(self.ratio_plot, 1)
        av.addWidget(self.added_note)

        slosh = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(slosh)
        self.slosh_plot = plot("Slosh frequency (Hz)", None, "Depth d (m)", None, log_x=True, height=220)
        self.slosh_plot.setToolTip(SLOSH_TIP)
        self.exact_item = pg.PlotDataItem()
        self.shallow_item = pg.PlotDataItem()
        self.deep_item = pg.PlotDataItem()
        self.slosh_points = points_item()
        self.slosh_other = points_item()
        self.slosh_now = pg.PlotDataItem()
        for item in (
            self.shallow_item,
            self.deep_item,
            self.exact_item,
            self.slosh_now,
            self.slosh_other,
            self.slosh_points,
        ):
            self.slosh_plot.addItem(item)
        self.slosh_note = note_label()
        sv.addWidget(self.slosh_plot, 1)
        sv.addWidget(self.slosh_note)

        damper = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(damper)
        self.damper_plot = plot("Swing over F/k<sub>s</sub>", None, "Frequency (Hz)", None, log_y=True, height=220)
        self.damper_plot.setToolTip(DAMPER_TIP)
        self.legend = add_legend(self.damper_plot.getPlotItem(), offset=(-10, 10))
        self.with_item = pg.PlotDataItem()
        self.bare_item = pg.PlotDataItem()
        self.hartog_item = pg.PlotDataItem()
        self.dwell_points = points_item()
        self.dwell_earlier = points_item(7)
        self.damper_now = pg.PlotDataItem()
        self.damper_items = {
            "points": self.dwell_points,
            "earlier": self.dwell_earlier,
            "with": self.with_item,
            "bare": self.bare_item,
            "hartog": self.hartog_item,
        }
        for item in (
            self.bare_item,
            self.hartog_item,
            self.with_item,
            self.damper_now,
            self.dwell_earlier,
            self.dwell_points,
        ):
            self.damper_plot.addItem(item)
        self.damper_note = note_label()
        dv.addWidget(self.damper_plot, 1)
        dv.addWidget(self.damper_note)

        for p in (self.ca_plot, self.ratio_plot, self.slosh_plot, self.damper_plot):
            p.setMouseEnabled(x=False, y=False)
            p.enableAutoRange(x=False, y=False)
        self.slosh_plot.getAxis("left").enableAutoSIPrefix(False)  # linear beside a log axis: plain Hz
        self.damper_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.ca_plot.setXRange(0.0, 1.0, padding=0.02)
        self.ca_plot.setYRange(np.log10(CA_SPAN[0]), np.log10(CA_SPAN[1]), padding=0)
        self.ratio_plot.setXRange(np.log10(view.DENSITY_RATIOS[0]), np.log10(view.DENSITY_RATIOS[-1]), padding=0)
        self.ratio_plot.setYRange(*RATIO_SPAN, padding=0)
        self.slosh_plot.setXRange(np.log10(view.DEPTHS[0]), np.log10(view.DEPTHS[-1]), padding=0)
        self.damper_plot.setYRange(np.log10(DAMPER_Y[0]), np.log10(DAMPER_Y[1]), padding=0)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(added, "Added mass")
        self.tabs.addTab(slosh, "Sloshing")
        self.tabs.addTab(damper, "Damper")
        self.tabs.addTab(self.notes, "Theory")

        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.theory = QtWidgets.QCheckBox("Show the theory")
        self.theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip("<p>Forget the landed points, on every tab.</p>")
        self.clear_button.clicked.connect(self.clear_points)
        buttons = FlowLayout()
        buttons.add(self.theory, self.clear_button)
        rv.addLayout(buttons)
        rv.addWidget(self.tabs, 1)

        three_panes(self, left, centre, right, sizes=(320, 760, 560))

        self.bindings.bind("body", self.body_box, choices=BODIES)
        self.bindings.bind("fluid", self.fluid, choices=FLUIDS)
        self.bindings.bind("mode", self.mode, choices=MODES)
        for field, widget in (
            ("density", self.density),
            ("stiffness", self.stiffness),
            ("damping", self.damping),
            ("walled", self.walled),
            ("ratio", self.ratio),
            ("length", self.length),
            ("depth", self.water_depth),
            ("screens", self.screens),
            ("structure_mass", self.structure_mass),
            ("structure_hz", self.structure_hz),
            ("freq_hz", self.freq),
            ("theory", self.theory),
            ("tab", self.tabs),
        ):
            self.bindings.bind(field, widget)
        self.bindings.write(FluidTrial("", ""))
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Fluid–structure", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._push_params()
        self._push_excitation()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> FluidTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(FluidTrial("", ""))

    def frame_context(self) -> str:
        """For the frame log (frame_stats): what runs, and whether it's driven."""
        return f"{self.live.params.body}, {self.live.excitation.mode}"

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(FluidTrial("", "", **setup))

    def apply_trial(self, t: FluidTrial) -> None:
        """A setup: the body as it says, from rest, then started its way (a pluck, a tap, or the drive)."""
        self.bindings.write(t)
        self._push_params()
        self._push_excitation()
        self.reset()
        self._handled_at = None
        self.trials.show_note(t.note)
        if t.pluck_mm:
            x = 1e-3 * t.pluck_mm
            self.body.start_pull("body", x)
            self.live.hold("body", x)
            self.live.let_go()
        elif t.tap_mm:
            eta = 1e-3 * t.tap_mm
            self.body.start_pull("surface", eta)
            self.live.hold("surface", eta)
            self.live.let_go()
        if t.pluck_mm or t.tap_mm or (t.body == TANK_ON and t.mode == DRIVE):
            self._run(True)
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field == "body":
            self._handled()
            self.tabs.setCurrentIndex(BODY_TABS[self.practice_state().body])
            self._push_params()
            self._push_excitation()
            self.reset()
        elif field in ("mode", "freq_hz"):
            self._handled()
            self._push_excitation()
        elif field in ("theory", "tab"):
            self._draw_tab()
        else:
            self._handled()
            self._push_params()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _push_params(self) -> None:
        """The live body to the boxes: a live change (the motion kept); another body starts at rest."""
        state = self.practice_state()
        p = state.params()
        for box, shown in (
            (self.cylinder_box, state.body == CYLINDER),
            (self.tank_box, state.body != CYLINDER),
            (self.structure_box, state.body == TANK_ON),
        ):
            box.setVisible(shown)
        self.ratio.setEnabled(state.walled)
        self.live.set_params(p)
        self.body.set_body(p)
        self.info.setText(view.info(state))
        self.strip.setLabel("left", view.strip_label(state), units="m")
        self._draw_tab()
        if not self.running:
            self._draw_live()

    def _push_excitation(self) -> None:
        state = self.practice_state()
        self.freq.setEnabled(state.mode == DRIVE)
        self.live.set_excitation(state.excitation())
        self._draw_tab()
        if not self.running:
            self._draw_live()

    def _box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {
            "density": self.density,
            "stiffness": self.stiffness,
            "damping": self.damping,
            "structure_mass": self.structure_mass,
        }[name]

    def _per(self, name: str) -> float:
        """The grip's units per the box's: the structure's mass is in kg on the grip, t in the box."""
        return TONNE if name == "structure_mass" else 1.0

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._box(name).value() * self._per(name)

    def _on_grip_moved(self, name: str, distance: float) -> None:
        set_quietly(self._box(name), view.GRIPS[name].dragged(self._grip_start, distance) / self._per(name))
        self._handled()
        self._push_params()

    def _on_grabbed(self, what: str) -> None:
        self.scrub.hide()
        self._handled()
        value = self.live.x if what == "body" else self.live.wall
        self.body.start_pull(what, value)
        self.live.hold(what, value)

    def _on_pulled(self, value: float) -> None:
        held = self.live.held
        assert held is not None, "pulled once grabbed"
        self.live.hold(held[0], value)
        self._draw_body()

    def _on_let_go(self) -> None:
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

    # ------------------------------------------------------------- the run
    def _held(self) -> bool:
        return self.live.held is not None

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def reset(self) -> None:
        """Back to rest at t = 0, waiting for Start; the landed points kept."""
        self.live.reset()
        self.arrows.reset()
        self._measured_at = -1.0
        self._landed_from = None
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._draw_live()

    def _measure(self) -> None:
        """Every MEASURE_EVERY s of run: land a ring's point, once a change, or a dwell's, then keep it up to
        date."""
        live = self.live
        if live.held is not None or live.t - self._measured_at < MEASURE_EVERY:
            return
        self._measured_at = live.t
        body = live.params.body
        if self._landed_from == live.changed_at and body != TANK_ON:
            return  # a ring lands once; a dwell's point is kept up to date as it settles further
        point = (
            lf.added_point(live) if body == CYLINDER else lf.slosh_point(live) if body == TANK_HELD else lf.dwell(live)
        )
        last = self.landed.last()
        if (
            isinstance(point, lf.DwellPoint)
            and isinstance(last, lf.DwellPoint)
            and self._landed_from == live.changed_at
        ):
            if abs(point.ratio - last.ratio) <= 1e-5 * last.ratio:
                return  # settled: nothing new to draw
        if point is not None:
            self.landed.land(point)
            self._landed_from = live.changed_at
            self._draw_tab()

    def clear_points(self) -> None:
        self.landed.clear()
        self._landed_from = None
        self._draw_tab()

    def _fresh(self):
        """The point landed since the last change, if one has."""
        return self.landed.last() if self._landed_from == self.live.changed_at else None

    # ------------------------------------------------------------- the tabs
    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        tab = self.tabs.currentIndex()
        if tab == TAB_ADDED:
            self._draw_added()
        elif tab == TAB_SLOSH:
            self._draw_slosh()
        elif tab == TAB_DAMPER:
            self._draw_damper()

    def _draw_added(self) -> None:
        v = view.added_view(self.practice_state(), self.landed.added)
        self.ca_points.setData(*v.coefficient)
        self.ratio_points.setData(*v.ratio)
        self.ratio_other.setData(*v.ratio_other)
        for item, curve in (
            (self.fritz_item, v.fritz),
            (self.open_item, v.open_line),
            (self.ratio_curve, v.ratio_curve),
        ):
            item.setVisible(curve is not None)
            if curve is not None:
                item.setData(*curve)
        self.ca_now.setData([v.gap_now, v.gap_now], list(CA_SPAN))
        self.ratio_now.setData([v.density_now, v.density_now], list(RATIO_SPAN))
        self.added_note.setText(v.note)

    def _draw_slosh(self) -> None:
        v = view.slosh_view(self.practice_state(), self.landed.slosh)
        self.slosh_points.setData(*v.points)
        self.slosh_other.setData(*v.other)
        for item, curve in ((self.exact_item, v.exact), (self.shallow_item, v.shallow), (self.deep_item, v.deep)):
            item.setVisible(curve is not None)
            if curve is not None:
                item.setData(*curve)
        top = 1.1 * max(
            float(view.slosh_hz(self.practice_state().length, view.DEPTHS[-1:])[0]),
            float(v.points.y.max()) if v.points.y.size else 0.0,
            float(v.other.y.max()) if v.other.y.size else 0.0,
        )
        self.slosh_plot.setYRange(0.0, top, padding=0)
        depth = max(v.depth_now, view.DEPTHS[0])
        self.slosh_now.setData([depth, depth], [0.0, top])
        self.slosh_note.setText(v.note)

    def _draw_damper(self) -> None:
        state = self.practice_state()
        v = view.damper_view(state, self.landed.dwell, lf._key(self.live))
        self.dwell_points.setData(*v.points)
        self.dwell_earlier.setData(*v.earlier)
        for name in ("with", "bare", "hartog"):
            curve = {"with": v.with_tank, "bare": v.bare, "hartog": v.hartog}[name]
            item = self.damper_items[name]
            item.setVisible(curve is not None)
            if curve is not None:
                item.setData(*curve)
        self.damper_now.setData([v.freq_now, v.freq_now], list(DAMPER_Y))
        self.damper_now.setVisible(state.mode == DRIVE)
        self.damper_plot.setXRange(*v.x_span, padding=0)
        if v.legend != self._legend:
            self._legend = v.legend
            self.legend.clear()
            for name in v.legend:
                self.legend.addItem(self.damper_items[name], LEGEND[name])
        self.damper_note.setText(v.note)

    # ------------------------------------------------------------- scrubbing
    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        ts = r.t[: r.size]
        x = float(np.interp(t, ts, r.y[: r.size, COL["x"]]))
        heights = np.array([float(np.interp(t, ts, r.y[: r.size, COL[c]])) for c in ("a1", "a3", "a5")])
        self._fit(t, at_once=True)
        body_x = 0.0 if self.live.params.body == TANK_HELD else x
        self.body.show(body_x, heights, 0.0)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.body.apply_theme()
        self.forces.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        self.x_item.setPen(pg.mkPen(c.mass[0], width=2))
        dashed, dotted = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
        for item in (self.fritz_item, self.ratio_curve, self.exact_item, self.with_item):
            item.setPen(pg.mkPen(c.strong, width=1.5))
        for item in (self.open_item, self.deep_item):
            item.setPen(pg.mkPen(c.grey, width=1.5, style=dotted))
        self.shallow_item.setPen(pg.mkPen(c.grey, width=1.5, style=dashed))
        self.bare_item.setPen(pg.mkPen(c.grey, width=1.5, style=dashed))
        self.hartog_item.setPen(pg.mkPen(c.fit, width=1.5, style=dotted))
        for item in (self.ca_now, self.ratio_now, self.slosh_now, self.damper_now):
            item.setPen(pg.mkPen(c.mass[0], width=1.5))
        for item in (self.ca_points, self.ratio_points, self.slosh_points, self.dwell_points):
            item.setSymbolPen(pg.mkPen(c.background, width=1))
            item.setSymbolBrush(pg.mkBrush(c.force))
        for item in (self.ratio_other, self.slosh_other, self.dwell_earlier):
            item.setSymbolPen(pg.mkPen(c.grey, width=1.5))
            item.setSymbolBrush(None)
        self._draw_tab()
        self._draw_live()

    def _fit(self, at: float, at_once: bool = False) -> None:
        """The drawing's magnification: the body's and the surface's largest swings of the last PEAK_SECONDS."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        keep = (t >= at - PEAK_SECONDS) & (t <= at)
        body = live.params.body
        xs = y[keep, COL["x"]] if body != TANK_HELD else np.zeros(0)
        walls = y[keep, COL["wall"]]
        peak = float(np.abs(xs).max()) if xs.size else 0.0
        surface = float(np.abs(walls).max()) if walls.size else 0.0
        if live.held is not None:
            what, value = live.held
            if what == "body":
                peak = max(peak, abs(value))
            else:
                surface = max(surface, abs(value))
        self.body.fit(peak, surface, self.body.body_room(), at_once)

    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the body and its forces, the strip, the readout."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        end = live.t
        self.x_item.setData(t, y[:, COL["x"]])
        self.strip.setXRange(max(0.0, end - STRIP_SECONDS), max(end, STRIP_SECONDS), padding=0)
        self.marks.draw(live.edits, end - STRIP_SECONDS)
        self._fit(end)
        self._draw_body()
        self.clock.setText(f"t = {sig(end, 4)} s")
        moving = sum(live.stored()) > 1e-12
        self.readout.setText(view.readout(self.practice_state(), end, live.held is not None, moving, self._fresh()))

    def _draw_body(self) -> None:
        live = self.live
        t, y = live.record.window(PEAK_SECONDS)
        fastest = float(np.abs(y[:, COL["v"]]).max()) if t.size else 0.0
        flowing = abs(live.v) / fastest if fastest > 0 else 0.0
        self.body.show(0.0 if live.params.body == TANK_HELD else live.x, live.heights, flowing)
        self.forces.show(lf.free_body(live, self.arrows))

    def _drawn_after_step(self) -> None:
        self._draw_tab()
