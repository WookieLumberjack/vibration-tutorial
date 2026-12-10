"""Bearings page (#478 Phase 5, live): how a bearing carries a spinning shaft. The Jeffcott rotor runs live in
plain journal bearings or in active magnetic bearings, and the page watches journal A in its bearing.

Left: the rotor (plain journal bearings or magnetic; the speed it heads for; the part picked, the rotor or the
bearings, and its boxes: m and U; an oil film's L, D, c and μ_oil; a magnet's gains, bias and amplifier), then
the Things to try. Center: journal A in its bearing, the clearance magnified (`bearing_view.BearingView`: press
the journal and drag to push it), the film's pressure round it or the magnets' currents, beside the journal cut
free (`free_body_view.FreeBodyView`); the run; the journal's place against time, each change marked; and what
it's doing now. Right: Fluid film (the locus, a point per held speed, the theory's curve asked for, and the
film's eight coefficients now), Magnetic (the dynamic stiffness, a spring and a damper per shaking frequency,
the theory asked for) and the Theory.

The model is `view_models/live_bearing.LiveBearing` (the Jeffcott page's `LiveRotor`, watched at journal A, its
hand and shaker there), with `bearings_trials.TRIP` set. Each panel is `view_models/bearings.py`'s. The trials,
problems and notes are `course/bearings_trials.py`'s.

Working on it: `tests/test_bearings_page.py` drives it (a trial, a live change, a push, a locus point, the
shaker's point, a landing); `tests/test_live_bearing.py` the model and the panels.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.rotor import RotorSystem
from ..core.stepping import Budget
from ..course.bearings_trials import NOTES_HTML as NOTES_HTML
from ..course.bearings_trials import PLAYBACK, PRESETS, SHAKE, TAB_FILM, TAB_MAGNET, TRIP, BearingsTrial
from ..course.bearings_trials import PROBLEMS as PROBLEMS
from ..course.bearings_trials import TRIALS as TRIALS
from ..course.style import colors
from ..view_models import bearings as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_bearing import LiveBearing
from ..view_models.text import number as sig
from . import coalesce
from .bearing_view import BearingView
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

PRACTICE_SETUP = BearingsTrial  # what a practice problem's setup and the page's practice_state are

STRIP_SECONDS = 5.0
STRIP_POINTS = 2500
TEXT_EVERY = 6  # frames between the readout's rewrites
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine

TIPS = {
    "preset": "<p>The Jeffcott rotor in plain journal bearings, carried on a film of oil, or in active magnetic "
    "bearings, held by electromagnets a controller sets. Changing it starts again, held until Start.</p>",
    "speed": "<p>The speed the rotor heads for. Hold one a second and the Fluid film tab lands the journal's "
    "place.</p>",
    "element": "<p>The part to change: the rotor (its mass, which the bearings carry, and its unbalance) or the "
    "bearings, both alike.</p>",
    "theory": "<p>Draw what the theory predicts beside your points.</p>",
    "clear": "<p>Forget the measured points.</p>",
    "shaking": "<p>Shake journal A sideways with a steady 2 N at the frequency set: half a second later the "
    "bearing's push back, as a spring and a damper, lands on the plot.</p>",
    "shake_hz": "<p>The shaker's frequency. Change it as it runs to land another point.</p>",
}
LOCUS_TIP = (
    "<p>Where journal A's center settles in its clearance, built by hand: hold a speed a second and its place lands "
    "here, a point per speed. The circle is the clearance: on it, the journal touches the bearing. The load is "
    "down, the shaft turns counterclockwise. Points on a rotor since changed are paler. <i>Show the theory</i> "
    "draws the short bearing's locus: every short bearing's journal sits on this one curve.</p>"
)
STIFFNESS_TIP = (
    "<p>The magnetic bearing's push back on the journal, as a spring k and a damper c, a point per shaking "
    "frequency, built by hand. <i>Show the theory</i> draws the controller's: its damping turns negative where "
    "the amplifier's lag is too much.</p>"
)
STRIP_TIP = "<p>Journal A's place in its bearing, sideways (x) and up and down (y), each change marked.</p>"
FORCES_TIP = (
    "<p>Journal A cut free, seen end on, the shaft turning counterclockwise: the bearing's push (the film's "
    "pressure added up, or the magnets' pull), the shaft's (holding the rest of the rotor to it), its weight, "
    "the shaker's and your own. They add up to its mass times its acceleration, nearly nothing once it settles: "
    "the bearing then carries what the shaft brings it.</p>"
)


class BearingsPage(QtWidgets.QWidget, LivePage):
    """The rotor's controls on the left, the journal in its bearing and its forces in the center, the tabs on the
    right."""

    STEP = 0.02
    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self._loaded: BearingsTrial = first  # the setup the rotor came from (its fields the boxes don't show)
        self.system: RotorSystem = first.system()
        self.live = LiveBearing(self.system, 0.0)
        self.live.trip = TRIP
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._frames = 0
        self._budget = Budget()
        self._drawn: tuple[int, int, bool] = (-1, -1, False)  # the points landed and the theory, when drawn
        self.bindings = Bindings(BearingsTrial, self)

        # --- left: the rotor, then the Things to try
        form = Form("Rotor")
        self.form = form.form
        self.preset = combo(PRESETS, TIPS["preset"])
        form.add("Bearings:", self.preset, TIPS["preset"])
        self.set_speed = form.number("Speed:", 0.0, 20000.0, 1000.0, 0, " rpm", TIPS["speed"])
        self.element = combo(view.element_names(self.system), TIPS["element"])
        form.add("Picked:", self.element, TIPS["element"])
        self.boxes = []
        self.box_labels = []
        for _ in range(5):
            box = form.number("Value:", 0.0, 1e7, 1.0, 2, "", "")
            self.boxes.append(box)
            self.box_labels.append(form.label(box))

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing how a bearing carries the shaft. Once you've handled the "
            "rotor, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(form)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the journal and its forces, the run, the strip, what it's doing
        self.view = BearingView()
        self.view.setMinimumHeight(220)
        self.view.pushed.connect(self._on_pushed)
        self.view.let_go.connect(self._on_let_go)
        self.forces = FreeBodyView(name="The forces on journal A", tip=FORCES_TIP)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip(
            "<p>Start the rotor again from rest, held until started; your points are kept.</p>"
        )
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Journal A", "µm", "Time", "s", height=130)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        add_legend(self.strip.getPlotItem(), offset=(10, 10))
        self.strip_x = pg.PlotDataItem(name="x")
        self.strip_y = pg.PlotDataItem(name="y")
        for item in (self.strip_x, self.strip_y):
            self.strip.addItem(item)
        decimate(self.strip)
        self.marks = ChangeMarks(self.strip)
        self.scrub = Scrub(self.strip)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        pair = QtWidgets.QHBoxLayout()
        pair.addWidget(self.view, 3)
        pair.addWidget(self.forces, 2)
        cv.addLayout(pair, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Fluid film, Magnetic, Theory
        self.show_theory = QtWidgets.QCheckBox("Show the theory")
        self.show_theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip(TIPS["clear"])
        self.clear_button.clicked.connect(self.clear_points)
        self.locus = plot("Up", "clearances", "Sideways", "clearances", height=300)
        self.locus.setToolTip(LOCUS_TIP)
        self.locus.setMouseEnabled(x=False, y=False)
        self.locus.setAspectLocked(True)
        for axis in ("left", "bottom"):
            self.locus.getAxis(axis).enableAutoSIPrefix(False)
        a = np.linspace(0.0, 2.0 * np.pi, 121)
        self.clearance = pg.PlotDataItem(np.cos(a), np.sin(a))
        self.theory_locus = pg.PlotDataItem()
        self.points = pg.ScatterPlotItem()
        self.now_dot = pg.ScatterPlotItem(size=9)
        for item in (self.clearance, self.theory_locus, self.points, self.now_dot):
            self.locus.addItem(item)
        self.locus.getPlotItem().setXRange(-1.05, 1.05, padding=0.02)
        self.locus.getPlotItem().setYRange(-1.05, 1.05, padding=0.02)
        self.coefficients = LiveLabel(wrap=True)
        self.film_note = LiveLabel(wrap=True)
        film_tab = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(film_tab)
        top = FlowLayout()
        top.add(self.show_theory, self.clear_button)
        fv.addLayout(top)
        fv.addWidget(self.locus, 1)
        fv.addWidget(self.coefficients)
        fv.addWidget(self.film_note)

        self.shaking = QtWidgets.QCheckBox("Shake journal A")
        self.shaking.setToolTip(TIPS["shaking"])
        self.shake_hz = QtWidgets.QDoubleSpinBox()
        self.shake_hz.setRange(1.0, 2000.0)
        self.shake_hz.setDecimals(0)
        self.shake_hz.setSuffix(" Hz")
        self.shake_hz.setToolTip(TIPS["shake_hz"])
        self.shake_hz.setAccessibleName("Shaking frequency")
        self.show_theory_m = QtWidgets.QCheckBox("Show the theory")
        self.show_theory_m.setToolTip(TIPS["theory"])
        self.show_theory_m.toggled.connect(self.show_theory.setChecked)
        self.show_theory.toggled.connect(self.show_theory_m.setChecked)
        self.k_plot = plot("Spring k", "N/m", "Frequency", "Hz", log_x=True, height=150)
        self.c_plot = plot("Damper c", "N·s/m", "Frequency", "Hz", log_x=True, height=150)
        self.k_points = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.c_points = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.k_theory = pg.PlotDataItem()
        self.c_theory = pg.PlotDataItem()
        self.c_zero = pg.InfiniteLine(angle=0, pos=0.0)
        self.band_lines = [pg.InfiniteLine(angle=90), pg.InfiniteLine(angle=90)]
        for p, items in ((self.k_plot, (self.k_theory, self.k_points)), (self.c_plot, (self.c_theory, self.c_points))):
            p.setToolTip(STIFFNESS_TIP)
            p.setMouseEnabled(x=False, y=False)
            p.getPlotItem().setXRange(*np.log10(view.SHAKE_HZ), padding=0.02)  # a log axis: its range in decades
            for item in items:
                p.addItem(item)
        self.c_plot.addItem(self.c_zero, ignoreBounds=True)
        for line in self.band_lines:
            self.c_plot.addItem(line, ignoreBounds=True)
        self.magnet_note = note_label()
        magnet_tab = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(magnet_tab)
        mtop = FlowLayout()
        mtop.add(self.shaking, self.shake_hz, self.show_theory_m)
        mv.addLayout(mtop)
        mv.addWidget(self.k_plot, 1)
        mv.addWidget(self.c_plot, 1)
        mv.addWidget(self.magnet_note)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(film_tab, "Fluid film")
        self.tabs.addTab(magnet_tab, "Magnetic")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 500))

        self.bindings.bind("preset", self.preset, choices=PRESETS)
        self.bindings.bind("target_rpm", self.set_speed)
        self.bindings.bind("element", self.element)
        self.bindings.bind("theory", self.show_theory)
        self.bindings.bind("shaking", self.shaking)
        self.bindings.bind("shake_hz", self.shake_hz)
        self.bindings.bind("playback", self.speed)
        self.bindings.bind("tab", self.tabs)
        self.bindings.changed.connect(self._on_field)
        for box in self.boxes:
            box.valueChanged.connect(self._on_box)

        self.loop = FrameLoop(self, "Bearings", self._tick, self._runs, self._sim_t)
        self._apply(first)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> BearingsTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        state = self.bindings.read(dataclasses.replace(self._loaded, name="", note="", predict=None, rotor=None))
        own = state.system()
        return dataclasses.replace(state, rotor=None if self.system == own else self.system)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(BearingsTrial(**setup))

    def apply_trial(self, t: BearingsTrial) -> None:
        """A setup: the rotor as it says, started and running."""
        self._apply(t)
        self.trials.show_note(t.note)
        self._run(True)

    def _apply(self, t: BearingsTrial) -> None:
        self._loaded = t
        self.system = t.system()
        self.bindings.write(dataclasses.replace(t, target_rpm=t.running_rpm()))
        self._handled_at = None
        self._show_boxes()
        self._start()

    def _state(self) -> BearingsTrial:
        return self.practice_state()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in ("tab", "playback", "theory"):
            self._draw_tab()
            return
        if field == "element":
            self._show_boxes()
            return
        self._handled()
        state = self._state()
        if field == "target_rpm":
            self.live.set_speed(state.running_rpm())
            self._draw_all()
            return
        if field in ("shaking", "shake_hz"):
            self._shake(state)
            self._draw_all()
            return
        if field == "preset":
            fresh = BearingsTrial(preset=state.preset)
            keep = {f: getattr(state, f) for f in ("theory", "shaking", "shake_hz", "element")}
            tab = TAB_MAGNET if fresh.system().bearing_a.magnet is not None else TAB_FILM
            if self.tabs.currentIndex() not in (TAB_FILM, TAB_MAGNET):
                tab = self.tabs.currentIndex()
            self._loaded = dataclasses.replace(fresh, **keep, tab=tab, playback=state.playback)
            self.system = fresh.system()
            self.bindings.write(dataclasses.replace(self._loaded, target_rpm=fresh.running_rpm()))
            self._show_boxes()
            self._start()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_box(self, _value: float) -> None:
        which = self.boxes.index(self.sender())  # type: ignore[arg-type]
        self._handled()
        self._set_system(view.edited(self.system, self.element.currentIndex(), which, self.boxes[which].value()))

    def _set_system(self, system: RotorSystem) -> None:
        """A change as it runs: the motion carries on."""
        if system == self.system:
            return
        self.system = system
        self.live.set_system(system)
        self._draw_all()

    def _shake(self, state: BearingsTrial) -> None:
        self.live.shake(SHAKE if state.shaking else 0.0, state.shake_hz)

    def _on_pushed(self, dx: float, dy: float) -> None:
        self._handled()
        self.live.hand(view.hand_force(self.system, complex(dx, dy)))

    def _on_let_go(self) -> None:
        self.live.hand(0j)
        self._draw_all()

    def _advance(self, duration: float) -> None:
        """On by `duration` s; a slice under half the simulator's step rounds to none, so it takes one whole step
        (else a test's `step` would ask for the same remainder for ever)."""
        if not self.live.advance(duration) and not self.live.tripped:
            self.live.advance(self.live.sim.step_size())

    def _held(self) -> bool:
        """A grip held, or the run tripped: a test's step stops there."""
        return self.view.held or self.live.tripped

    def clear_points(self) -> None:
        self.live.clear_points()
        self._draw_tab()

    # ------------------------------------------------------------- the boxes
    def _show_boxes(self) -> None:
        element = max(self.element.currentIndex(), 0)
        specs = view.element_boxes(self.system, element)
        for i, (box, label) in enumerate(zip(self.boxes, self.box_labels)):
            shown = i < len(specs)
            self.form.setRowVisible(box, shown)
            if not shown:
                continue
            spec = specs[i]
            box.blockSignals(True)
            box.setDecimals(spec.decimals)
            box.setRange(spec.low, spec.high)
            box.setSuffix(spec.unit)
            box.setValue(spec.value)
            box.setToolTip(spec.tip)
            box.blockSignals(False)
            label.setText(spec.label)
            label.setToolTip(spec.tip)
            box.setAccessibleName(spec.label.rstrip(":"))

    # ------------------------------------------------------------- the run
    def _start(self) -> None:
        """From rest as the controls say (running if it was; held there if not)."""
        state = self._state()
        self.live.set_ramp(state.ramp)
        self.live.start(self.system, 0.0)
        self.live.set_speed(state.running_rpm())
        self._shake(state)
        self.arrows.reset()
        self._draw_all()
        self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _resumed(self) -> None:
        if self.live.tripped:  # tripped or landed: Start runs it again from rest, the points kept
            self._restart()

    def reset(self) -> None:
        """From rest again, held there until started; the points kept."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        self._restart()

    def _restart(self) -> None:
        loci, stiffness = list(self.live.loci), list(self.live.stiffness)
        self._start()
        self.live.loci[:0] = loci
        self.live.stiffness[:0] = stiffness
        self._draw_tab()

    def frame_context(self) -> str:
        return f"{self.preset.currentText()}, {sig(self.live.rpm, 4)} rpm"

    def _on_scrubbed(self, t: float) -> None:
        self._draw_body(t)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.forces.apply_theme()
        self.marks.apply_theme()
        self.strip_x.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.strip_y.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.clearance.setPen(pg.mkPen(c.strong, width=1.5))
        self.theory_locus.setPen(pg.mkPen(c.mass[1], width=1.5, style=DASH))
        self.now_dot.setBrush(pg.mkBrush(None))
        self.now_dot.setPen(pg.mkPen(c.force, width=2))
        for item in (self.k_theory, self.c_theory):
            item.setPen(pg.mkPen(c.mass[1], width=1.5, style=DASH))
        self.c_zero.setPen(pg.mkPen(c.muted, width=1))
        for line in self.band_lines:
            line.setPen(pg.mkPen(c.force, width=1, style=DOT))
        self._drawn = (-1, -1, False)
        self._draw_all()

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_body(self, at: float | None = None) -> None:
        b = view.body(self.live, at)
        magnet = self.system.bearing_a.magnet
        self.view.show(b, view.phase(self.live, at), magnet.bias if magnet is not None else 0.0)
        self.forces.show(view.free_body(self.live, self.arrows, at))

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the journal and its forces, the strip, the clock and the readout, and the tab showing's
        points; a trip stops the run."""
        self._frames += 1
        if self.live.tripped and self.running:  # stopped as a machine's protection would: Start runs it afresh
            self.running = False
            self.run_button.rest()
            self._show_scrub()
        self._draw_body()
        self._draw_strip()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        every = not frame or self._frames % TEXT_EVERY == 0
        if every:
            self.readout.setText(view.readout(self.live))
        if not tab:
            return
        i = self.tabs.currentIndex()
        if i == TAB_FILM:
            fv = view.fluid_film(self.live, False)
            self.now_dot.setData([fv.now[0]], [fv.now[1]])
            if every:
                self.coefficients.setText(view.coefficients(fv))
                self.film_note.setText(fv.note)
        if self._points() != self._drawn[:2]:
            self._draw_tab()

    def _points(self) -> tuple[int, int]:
        return len(self.live.loci), len(self.live.stiffness)

    def _draw_strip(self) -> None:
        sv = view.strip(self.live, STRIP_SECONDS)
        k = thin(sv.t.size, STRIP_POINTS)
        self.strip_x.setData(sv.t[k], sv.x[k])
        self.strip_y.setData(sv.t[k], sv.y[k])
        end = max(float(sv.t[-1]) if sv.t.size else 0.0, STRIP_SECONDS)
        self.strip.setXRange(end - STRIP_SECONDS, end, padding=0)
        self.marks.draw(self.live.edits, end - STRIP_SECONDS)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._drawn = (*self._points(), self.show_theory.isChecked())
        self.show_theory_m.blockSignals(True)  # the Magnetic tab's copy of the one box
        self.show_theory_m.setChecked(self.show_theory.isChecked())
        self.show_theory_m.blockSignals(False)
        i = self.tabs.currentIndex()
        if i == TAB_FILM:
            self._draw_film()
        elif i == TAB_MAGNET:
            self._draw_magnet()

    def _draw_film(self) -> None:
        c = colors
        fv = view.fluid_film(self.live, self.show_theory.isChecked())
        brushes = [pg.mkBrush(c.muted if old else c.mass[0]) for old in fv.stale]
        self.points.setData(fv.x, fv.y, size=9, brush=brushes, pen=pg.mkPen(None))
        self.theory_locus.setData(fv.theory_x, fv.theory_y)
        self.now_dot.setData([fv.now[0]], [fv.now[1]])
        self.coefficients.setText(view.coefficients(fv))
        n = fv.rpm.size
        landed = f"{n} point{'s' if n != 1 else ''} landed. " if n else ""
        self.film_note.setText(landed + (fv.note or "Hold a speed a second: the journal's place lands here."))

    def _draw_magnet(self) -> None:
        c = colors
        mv = view.magnetic(self.live, self.show_theory.isChecked())
        brushes = [pg.mkBrush(c.muted if old else c.mass[0]) for old in mv.stale]
        for item, values in ((self.k_points, mv.k), (self.c_points, mv.c)):
            item.setData(mv.hz, values, symbolBrush=brushes, symbolPen=pg.mkPen(None))
        self.k_theory.setData(mv.theory_hz, mv.theory_k)
        self.c_theory.setData(mv.theory_hz, mv.theory_c)
        # The damper's scale: its points and the theory where it damps (below the band the integral's negative
        # damping runs off far below them)
        top = max([float(mv.c.max()) if mv.c.size else 0.0, float(mv.theory_c.max()) if mv.theory_c.size else 0.0, 1.0])
        low = min([float(mv.c.min()) if mv.c.size else 0.0, -0.5 * top])
        self.c_plot.getPlotItem().setYRange(max(low, -2.0 * top), 1.15 * top, padding=0.02)
        lo, hi = mv.band
        for line, at in zip(self.band_lines, (lo, hi)):
            shown = bool(np.isfinite(at))
            line.setVisible(shown)
            if shown:
                line.setPos(np.log10(at))
        n = mv.hz.size
        text = (
            f"{n} point{'s' if n != 1 else ''} landed. "
            if n
            else "Shake journal A: half a second later its point lands. "
        )
        self.magnet_note.setText(text + mv.note)
