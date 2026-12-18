"""Self-excited vibration page (#478): Fluid–structure's cylinder on a spring, now in a flow that feeds it. A block
on a moving belt, a square section in wind, a cylinder in a current or a wing section runs live, each drawing on a
steady source until it swings, and is changed as it runs.

The body is stepped as it runs (`view_models/live_self.LiveSelf`), not worked out in advance. Left: what runs (the
switch), then its boxes: the speed that feeds it, its mass, spring and damper, and its own (the belt's friction,
the section's side, the cylinder's diameter, the wing's center of mass); then the Things to try (their predictions
are asked once the reader has handled the page). Center: the body (`self_view.SelfView`: tap it, drag the grips to
change it as it runs, the momentum kept), the forces on it beside it (the spring's, the damper's, the source's:
the belt's friction, the wind's, the wake's lift, the wing's lift), the run's controls, its displacement against
time, which keeps what came before a change with the change marked, and the readout. Right: the points the reader
lands, by tab: Onset (each tap's ζ and frequency against the speed), Amplitude (each steady swing, and its
frequency, against the speed), Phase plane (the path, and what the source fed and the damper took over the last
cycle), with the theory on request; and the Theory.

What the page shows is `view_models/self_excited.py`'s; its trials, problems, tips and notes are
`self_excited_trials.py`'s (no Qt). The controls are bound to the state (`SelfTrial`) by `bindings.Bindings`, so
Defaults round-trips by construction.

Working on it: `tests/test_self_page.py` (the page live: a tap landing its onset, a swing its amplitude, the grips,
predictions after play), `test_live_self.py` and `test_self_view.py` (the Qt-free parts), `test_readiness.py`.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.stepping import Budget
from ..course.self_excited_trials import NOTES_HTML, PROBLEMS, TIPS, TRIALS
from ..course.style import colors
from ..view_models import live_self as ls
from ..view_models import self_excited as view
from ..view_models.free_body import ArrowScale
from ..view_models.live_self import BELT, COL, GALLOP, VIV, WING, LiveSelf
from ..view_models.self_excited import (
    BODIES,
    BODY_NAMES,
    BODY_TABS,
    GRIPS,
    TAB_AMPLITUDE,
    TAB_ONSET,
    TAB_PHASE,
    Landed,
    SelfTrial,
)
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FlowLayout
from .lesson import Dot, Form, LiveLabel, TrialBox, combo, note_label, plot, set_quietly, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .plots import decimate
from .scrub import Scrub
from .self_view import MAX_DRAG, SWING, WAKE_WAVE, SelfView
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "SelfExcitedPage"]

STRIP_SECONDS = 20.0  # the strip's window
PEAK_SECONDS = 4.0  # the drawing's magnification follows the swing this recent
MEASURE_EVERY = 0.2  # s of run between looks for a landed point
TAP_ROOM = 0.9  # a drag from rest reaches this share of the tap's limit (`live_self.TAP_LIMIT`)
WAKE_SECONDS = 6.0  # the cylinder's wake drawn this far back, at most
WAKE_POINTS = 240
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
STRIP_TIP = (
    "<p>The body's displacement, the last 20 s (the block's from the wall's spring at rest, a section's up, the "
    "wing's plunge down). A dashed line marks a change: the motion carries on through it. Paused, drag the line at "
    "the end back to see it then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the body now: its spring's, its damper's and its source's (the belt's friction, the wind's, "
    "the wake's lift, the wing's lift; for the cylinder, the water's damping and the reaction of the water it "
    "carries too), and a hand's while it's held. Dashed, their sum. Watch the source's turn with the motion: "
    "pushing along it, it feeds the swing.</p>"
)
ZETA_TIP = (
    "<p>Each tap lands its damping ratio ζ (negative: growing) once it has rung four times, or grown twenty-fold, "
    "against the speed that feeds it (filled; hollow, from before a change). The wing's two modes land both. "
    "<i>Show the theory</i> draws the linearized ζ.</p>"
)
FREQ_TIP = "<p>The tap's frequency (each mode's), and the theory's.</p>"
AMPLITUDE_TIP = (
    "<p>Each steady swing (half its peak to peak) lands once it holds, or 0 once it rests, against the speed (the "
    "cylinder's as a reduced velocity U/f<sub>n</sub>D). The vertical line is the speed now; <i>Show the theory</i> "
    "draws the onset and, for galloping, the averaged steady swings (solid: they last).</p>"
)
RATIO_TIP = (
    "<p>The steady swing's frequency over the body's own. For the cylinder, the lock-in plot: near 1 over a band of "
    "speeds; the theory's dotted line is the wake's own, St U/D.</p>"
)
PHASE_TIP = (
    "<p>The phase plane: the velocity against the displacement from rest since the last change, the last few "
    "cycles; the dot is now. A growing swing spirals out, a dying one in; a limit cycle is a closed loop. For the "
    "belt, the dashed line is its speed: a stuck block rides along it.</p>"
)


class SelfExcitedPage(QtWidgets.QWidget, LivePage):
    """What runs and its controls on the left, the live body and its plots in the center, the tabs on the right."""

    SCRUB_SPAN = STRIP_SECONDS

    follows_chain = False  # MainWindow: this page has its own models, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = LiveSelf()
        self.landed = Landed()
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._measured_at = -1.0
        self._tapped_at: float | None = None  # the change a tap from rest began (its let-go)
        self._onset_from: float | None = None  # the change the last onset point was measured since
        self._amplitude_from: float | None = None  # and the last swing
        self._landed_from: float | None = None  # and the last point of either
        self._budget = Budget()
        self.bindings = Bindings(SelfTrial, self)

        # --- left: what runs, its boxes, then the Things to try
        runs = Form("What runs")
        self.body_box = combo(BODY_NAMES, TIPS["body"])
        runs.add("Body:", self.body_box, TIPS["body"])
        self.info = note_label()
        runs.row(self.info)

        own = Form("Its source, mass, spring and damper")
        self.speed_box = own.number("Belt speed V:", 0.0, 50.0, 0.1, 3, " m/s", TIPS["speed"])
        self.mass = own.number("Mass m:", 0.1, 1000.0, 1.0, 3, " kg", TIPS["mass"])
        self.stiffness = own.number("Stiffness k:", 1.0, 1e5, 400.0, 2, " N/m", TIPS["stiffness"])
        self.damping = own.number("Damping c:", 0.0, 1000.0, 0.5, 4, " N·s/m", TIPS["damping"])
        self.own_box = own

        belt = Form("The belt's friction")
        self.static = belt.number("Static μ<sub>s</sub>:", 0.01, 1.5, 0.4, 3, "", TIPS["static"])
        self.kinetic = belt.number("Sliding μ<sub>k</sub>:", 0.01, 1.5, 0.25, 3, "", TIPS["kinetic"])
        self.belt_box = belt

        section = Form("The section")
        self.side = section.number("Side D:", 0.01, 1.0, 0.1, 3, " m", TIPS["side"])
        self.section_box = section

        cylinder = Form("The cylinder")
        self.diameter = cylinder.number("Diameter D:", 0.01, 1.0, 0.05, 3, " m", TIPS["diameter"])
        self.cylinder_box = cylinder

        wing = Form("The wing")
        self.x_cg = wing.number("Center of mass x<sub>cg</sub>:", -0.5, 0.5, 0.2, 2, " b", TIPS["x_cg"])
        self.wing_box = wing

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
        for box in (runs, own, belt, section, cylinder, wing):
            lv.addWidget(box)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the body and its forces, the run, the strip, the readout
        self.body = SelfView()
        self.body.setMinimumHeight(220)
        self.body.grabbed.connect(self._on_grabbed)
        self.body.pulled.connect(self._on_pulled)
        self.body.let_go.connect(self._on_let_go)
        self.body.grip_taken.connect(self._on_grip_taken)
        self.body.grip_moved.connect(self._on_grip_moved)
        self.forces_across = FreeBodyView(tip=FORCES_TIP)
        self.forces_up = FreeBodyView(tip=FORCES_TIP, vertical=True)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0; the landed points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Block's x", "m", "Time", "s", height=150)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        self.strip.getAxis("bottom").enableAutoSIPrefix(False)  # seconds, however long it has run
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
        top.addWidget(self.forces_across, 2)
        top.addWidget(self.forces_up, 2)
        cv.addLayout(top, 3)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Onset, Amplitude, Phase plane, Theory
        def points_item(size: int = 9) -> pg.PlotDataItem:
            return pg.PlotDataItem(pen=None, symbol="o", symbolSize=size)

        def now_line() -> pg.PlotDataItem:
            return pg.PlotDataItem()

        onset = QtWidgets.QWidget()
        ov = QtWidgets.QVBoxLayout(onset)
        self.zeta_plot = plot("Damping ratio ζ", None, "Belt speed V (m/s)", None, height=170)
        self.zeta_plot.setToolTip(ZETA_TIP)
        self.zeta_zero = pg.PlotDataItem()
        self.zeta_theory = [pg.PlotDataItem() for _ in range(2)]
        self.zeta_points, self.zeta_earlier = points_item(), points_item(7)
        self.zeta_now = now_line()
        for item in (self.zeta_zero, *self.zeta_theory, self.zeta_now, self.zeta_earlier, self.zeta_points):
            self.zeta_plot.addItem(item)
        self.freq_plot = plot("Frequency (Hz)", None, "Belt speed V (m/s)", None, height=170)
        self.freq_plot.setToolTip(FREQ_TIP)
        self.freq_theory = [pg.PlotDataItem() for _ in range(2)]
        self.freq_points, self.freq_earlier = points_item(), points_item(7)
        self.freq_now = now_line()
        for item in (*self.freq_theory, self.freq_now, self.freq_earlier, self.freq_points):
            self.freq_plot.addItem(item)
        self.onset_note = note_label()
        ov.addWidget(self.zeta_plot, 1)
        ov.addWidget(self.freq_plot, 1)
        ov.addWidget(self.onset_note)

        amplitude = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(amplitude)
        self.amp_plot = plot("Swing (mm)", None, "Belt speed V (m/s)", None, height=170)
        self.amp_plot.setToolTip(AMPLITUDE_TIP)
        self.stable_items = [pg.PlotDataItem(connect="finite") for _ in range(3)]
        self.unstable_items = [pg.PlotDataItem(connect="finite") for _ in range(3)]
        self.onset_line = pg.PlotDataItem()
        self.amp_points, self.amp_earlier = points_item(), points_item(7)
        self.amp_now = now_line()
        for item in (
            *self.unstable_items,
            *self.stable_items,
            self.onset_line,
            self.amp_now,
            self.amp_earlier,
            self.amp_points,
        ):
            self.amp_plot.addItem(item)
        self.ratio_plot = plot("Frequency over its own", None, "Belt speed V (m/s)", None, height=170)
        self.ratio_plot.setToolTip(RATIO_TIP)
        self.one_line = pg.PlotDataItem()
        self.strouhal_item = pg.PlotDataItem()
        self.ratio_points, self.ratio_earlier = points_item(), points_item(7)
        self.ratio_now = now_line()
        for item in (self.one_line, self.strouhal_item, self.ratio_now, self.ratio_earlier, self.ratio_points):
            self.ratio_plot.addItem(item)
        self.amplitude_note = note_label()
        av.addWidget(self.amp_plot, 1)
        av.addWidget(self.ratio_plot, 1)
        av.addWidget(self.amplitude_note)

        phase = QtWidgets.QWidget()
        hv = QtWidgets.QVBoxLayout(phase)
        self.phase_plot = plot("Velocity", "m/s", "Displacement from rest", "m", height=220)
        self.phase_plot.setToolTip(PHASE_TIP)
        self.path_item = pg.PlotDataItem()
        self.belt_item = pg.PlotDataItem()
        self.phase_now = Dot(10)
        self.phase_plot.addItem(self.belt_item)
        self.phase_plot.addItem(self.path_item)
        self.phase_plot.addItem(self.phase_now, ignoreBounds=True)
        self.phase_note = note_label()
        hv.addWidget(self.phase_plot, 1)
        hv.addWidget(self.phase_note)

        for p in (self.zeta_plot, self.freq_plot, self.amp_plot, self.ratio_plot, self.phase_plot):
            p.setMouseEnabled(x=False, y=False)
            p.enableAutoRange(x=False, y=False)
        for p in (self.zeta_plot, self.freq_plot, self.amp_plot, self.ratio_plot):
            p.getAxis("bottom").enableAutoSIPrefix(False)
            p.getAxis("left").enableAutoSIPrefix(False)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(onset, "Onset")
        self.tabs.addTab(amplitude, "Amplitude")
        self.tabs.addTab(phase, "Phase plane")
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
        for field, widget in (
            ("speed", self.speed_box),
            ("mass", self.mass),
            ("stiffness", self.stiffness),
            ("damping", self.damping),
            ("static", self.static),
            ("kinetic", self.kinetic),
            ("side", self.side),
            ("diameter", self.diameter),
            ("x_cg", self.x_cg),
            ("theory", self.theory),
            ("tab", self.tabs),
        ):
            self.bindings.bind(field, widget)
        self.bindings.write(SelfTrial("", "").resolved())
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Self-excited", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._push_params()
        self._fit(at_once=True)

    # ------------------------------------------------------------- the state
    def practice_state(self) -> SelfTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(SelfTrial("", ""))

    def frame_context(self) -> str:
        """For the frame log (frame_stats): what runs."""
        return self.live.params.body

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(SelfTrial("", "", **setup))

    def apply_trial(self, t: SelfTrial) -> None:
        """A setup: the body as it says, from rest, then let go from `start_mm` and run (a cylinder just runs)."""
        self.bindings.write(t.resolved())
        self._push_params()
        self.reset()
        self._handled_at = None
        self.trials.show_note(t.note)
        if t.start_mm:
            self.live.hold(self.live.params.rest + 1e-3 * t.start_mm)
            self._let_go()
            self._fit(at_once=True)
        if t.start_mm or t.body == VIV:
            self._run(True)
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field == "body":
            self._handled()
            state = dataclasses.replace(self.practice_state(), speed=None, mass=None, stiffness=None, damping=None)
            self.bindings.write(dataclasses.replace(state.resolved(), tab=BODY_TABS[state.body]))
            self._push_params()
            self.reset()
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
        body = state.body
        for box, shown in (
            (self.belt_box, body == BELT),
            (self.section_box, body == GALLOP),
            (self.cylinder_box, body == VIV),
            (self.wing_box, body == WING),
        ):
            box.setVisible(shown)
        self.forces_across.setVisible(body == BELT)
        self.forces_up.setVisible(body != BELT)
        self.own_box.label(self.speed_box).setText(view.speed_label(state))
        self.mass.setSuffix(" kg" if body == BELT else " kg/m")
        self.live.set_params(p)
        self.body.set_body(p)
        self.info.setText(view.info(state))
        self.strip.setLabel("left", view.strip_label(state), units="m")
        across = view.SPEED_LABEL[body]
        for plot_ in (self.zeta_plot, self.freq_plot):
            plot_.setLabel("bottom", across if body != VIV else "Current U (m/s)")
        for plot_ in (self.amp_plot, self.ratio_plot):
            plot_.setLabel("bottom", across)
        self.amp_plot.setLabel("left", view.AMPLITUDE_LABEL[body])
        self._draw_tab()
        if not self.running:
            self._draw_live()

    def _box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {"mass": self.mass, "stiffness": self.stiffness, "damping": self.damping, "speed": self.speed_box}[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._box(name).value()

    def _on_grip_moved(self, name: str, distance: float) -> None:
        set_quietly(self._box(name), GRIPS[name].dragged(self._grip_start, distance))
        self._handled()
        self._push_params()

    def _on_grabbed(self) -> None:
        self.scrub.hide()
        self._handled()
        live = self.live
        p = live.params
        if self._peak() < ls.TAP_LIMIT * p.scale:  # at rest: the whole drag a tap
            self._fit(at_once=True)
        live.hold(live.x)

    def _on_pulled(self, offset: float) -> None:
        self.live.hold(self.live.params.rest + offset)
        self._draw_body()

    def _on_let_go(self) -> None:
        self._let_go()
        if not self.running:
            self._run(True)  # a tap sets it going

    def _let_go(self) -> None:
        self.live.let_go()
        self._tapped_at = self.live.changed_at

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
        self._tapped_at = self._onset_from = self._amplitude_from = self._landed_from = None
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._fit(at_once=True)
        self._draw_live()

    def _measure(self) -> None:
        """Every MEASURE_EVERY s of run: land a tap's onset once it has rung, and the swing once it's steady, once
        a change each."""
        live = self.live
        if live.held is not None or live.t - self._measured_at < MEASURE_EVERY:
            return
        self._measured_at = live.t
        changed = live.changed_at
        landed = False
        if self._tapped_at == changed and self._onset_from != changed:
            onset = ls.onset_point(live)
            if onset is not None:
                self.landed.land_onset(onset)
                self._onset_from = changed
                landed = True
        if self._amplitude_from != changed:
            swing = ls.amplitude_point(live)
            if swing is not None:
                self.landed.land_amplitude(swing)
                self._amplitude_from = changed
                landed = True
        if landed:
            self._landed_from = changed
            self._draw_tab()

    def clear_points(self) -> None:
        self.landed.clear()
        self._landed_from = None
        self._draw_tab()

    def _fresh(self):
        """The point landed since the last change, if one has."""
        return self.landed.last if self._landed_from == self.live.changed_at else None

    # ------------------------------------------------------------- the tabs
    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        tab = self.tabs.currentIndex()
        if tab == TAB_ONSET:
            self._draw_onset()
        elif tab == TAB_AMPLITUDE:
            self._draw_amplitude()
        elif tab == TAB_PHASE:
            self._draw_phase()

    @staticmethod
    def _curves(items: list[pg.PlotDataItem], curves) -> None:
        for i, item in enumerate(items):
            shown = i < len(curves)
            item.setVisible(shown)
            if shown:
                item.setData(*curves[i])

    def _draw_onset(self) -> None:
        v = view.onset_view(self.practice_state(), self.landed.onsets)
        self.zeta_points.setData(*v.zeta)
        self.zeta_earlier.setData(*v.zeta_earlier)
        self.freq_points.setData(*v.freq)
        self.freq_earlier.setData(*v.freq_earlier)
        self._curves(self.zeta_theory, v.zeta_theory)
        self._curves(self.freq_theory, v.freq_theory)
        self.zeta_zero.setData(list(v.x_span), [0.0, 0.0])
        self.zeta_now.setData([v.speed_now] * 2, list(v.zeta_span))
        self.freq_now.setData([v.speed_now] * 2, list(v.freq_span))
        for p in (self.zeta_plot, self.freq_plot):
            p.setXRange(*v.x_span, padding=0)
        self.zeta_plot.setYRange(*v.zeta_span, padding=0)
        self.freq_plot.setYRange(*v.freq_span, padding=0)
        self.onset_note.setText(v.note)

    def _draw_amplitude(self) -> None:
        v = view.amplitude_view(self.practice_state(), self.landed.amplitudes)
        self.amp_points.setData(*v.amplitude)
        self.amp_earlier.setData(*v.amplitude_earlier)
        self.ratio_points.setData(*v.ratio)
        self.ratio_earlier.setData(*v.ratio_earlier)
        self._curves(self.stable_items, v.stable)
        self._curves(self.unstable_items, v.unstable)
        self.onset_line.setVisible(bool(np.isfinite(v.onset)))
        if np.isfinite(v.onset):
            self.onset_line.setData([v.onset] * 2, list(v.y_span))
        self.strouhal_item.setVisible(v.strouhal is not None)
        if v.strouhal is not None:
            self.strouhal_item.setData(*v.strouhal)
        self.one_line.setData(list(v.x_span), [1.0, 1.0])
        self.amp_now.setData([v.speed_now] * 2, list(v.y_span))
        self.ratio_now.setData([v.speed_now] * 2, list(v.ratio_span))
        for p in (self.amp_plot, self.ratio_plot):
            p.setXRange(*v.x_span, padding=0)
        self.amp_plot.setYRange(*v.y_span, padding=0)
        self.ratio_plot.setYRange(*v.ratio_span, padding=0)
        self.amplitude_note.setText(v.note)

    def _draw_phase(self) -> None:
        live = self.live
        p = live.params
        t, y = live.since_change()
        keep = t >= live.t - view.PHASE_PERIODS / p.natural_hz
        x, v = y[keep, COL["x"]] - p.rest, y[keep, COL["v"]]
        cycle = view.last_cycle(v, y[keep, COL["fed"]], y[keep, COL["dissipated"]])
        pv = view.phase_view(self.practice_state(), x, v, cycle)
        self.path_item.setData(*pv.path)
        self.belt_item.setVisible(pv.belt is not None)
        if pv.belt is not None:
            self.belt_item.setData(*pv.belt)
        reach_x = max(float(np.abs(x).max()) if x.size else 0.0, abs(live.x - p.rest), 1e-9)
        reach_v = max(float(np.abs(v).max()) if v.size else 0.0, abs(live.v), p.speed if p.body == BELT else 0.0, 1e-9)
        self.phase_plot.setXRange(-1.15 * reach_x, 1.15 * reach_x, padding=0)
        self.phase_plot.setYRange(-1.15 * reach_v, 1.15 * reach_v, padding=0)
        self.phase_now.setPos(live.x - p.rest, live.v)
        self.phase_note.setText(pv.note)

    # ------------------------------------------------------------- scrubbing
    def _on_scrubbed(self, t: float) -> None:
        r = self.live.record
        ts = r.t[: r.size]
        x, a = (float(np.interp(t, ts, r.y[: r.size, COL[c]])) for c in ("x", "a"))
        stuck = bool(np.interp(t, ts, r.y[: r.size, COL["stuck"]]) > 0.5)
        self._fit(at=t, at_once=True)
        self.body.show(x - self.live.params.rest, a, stuck, t, self._trail(t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.body.apply_theme()
        self.forces_across.apply_theme()
        self.forces_up.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        self.x_item.setPen(pg.mkPen(c.mass[0], width=2))
        dashed, dotted = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
        for item in (*self.zeta_theory, *self.freq_theory, *self.stable_items):
            item.setPen(pg.mkPen(c.strong, width=1.5))
        for item in self.unstable_items:
            item.setPen(pg.mkPen(c.strong, width=1.5, style=dashed))
        self.onset_line.setPen(pg.mkPen(c.fit, width=1.5, style=dashed))
        self.strouhal_item.setPen(pg.mkPen(c.grey, width=1.5, style=dotted))
        for item in (self.zeta_zero, self.one_line):
            item.setPen(pg.mkPen(c.faint, width=1))
        self.belt_item.setPen(pg.mkPen(c.grey, width=1.5, style=dashed))
        for item in (self.zeta_now, self.freq_now, self.amp_now, self.ratio_now):
            item.setPen(pg.mkPen(c.mass[0], width=1.5))
        for item in (self.zeta_points, self.freq_points, self.amp_points, self.ratio_points):
            item.setSymbolPen(pg.mkPen(c.background, width=1))
            item.setSymbolBrush(pg.mkBrush(c.force))
        for item in (self.zeta_earlier, self.freq_earlier, self.amp_earlier, self.ratio_earlier):
            item.setSymbolPen(pg.mkPen(c.grey, width=1.5))
            item.setSymbolBrush(None)
        self.path_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.phase_now.setPen(pg.mkPen(c.background, width=1.5))
        self.phase_now.setBrush(pg.mkBrush(c.mass[0]))
        self._draw_tab()
        self._draw_live()

    def _peak(self, at: float | None = None) -> float:
        """The body's largest swing from rest over the last PEAK_SECONDS (to `at`), a hand's pull too."""
        live = self.live
        end = live.t if at is None else at
        t, y = live.record.window(STRIP_SECONDS)
        keep = (t >= end - PEAK_SECONDS) & (t <= end)
        xs = y[keep, COL["x"]] - live.params.rest
        peak = float(np.abs(xs).max()) if xs.size else 0.0
        if live.held is not None and at is None:
            peak = max(peak, abs(live.held - live.params.rest))
        return peak

    def _fit(self, at: float | None = None, at_once: bool = False) -> None:
        """The drawing's magnification: the recent swing's, or at rest a tap's (a whole drag from rest a tap)."""
        tap = TAP_ROOM * ls.TAP_LIMIT * self.live.params.scale * SWING / MAX_DRAG
        self.body.fit(max(self._peak(at), tap), at_once)

    def _trail(self, at: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The cylinder's wake as shed up to `at`: each bit's age, the cylinder's displacement and q then."""
        live = self.live
        if live.params.body != VIV:
            return None
        span = min(WAKE_SECONDS, 3.2 / (WAKE_WAVE * max(live.params.shedding_hz, 1e-3)))
        t, y = live.record.window(span + (live.t - at))
        keep = t <= at
        t, y = t[keep], y[keep]
        every = max(1, t.size // WAKE_POINTS)
        return at - t[::-every], y[::-every, COL["x"]], y[::-every, COL["a"]]

    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the body and its forces, the strip, the readout, and the phase plane when it shows."""
        live = self.live
        t, y = live.record.window(STRIP_SECONDS)
        end = live.t
        self.x_item.setData(t, y[:, COL["x"]])
        self.strip.setXRange(max(0.0, end - STRIP_SECONDS), max(end, STRIP_SECONDS), padding=0)
        self.marks.draw(live.edits, end - STRIP_SECONDS)
        self._fit()
        self._draw_body()
        self.clock.setText(f"t = {sig(end, 4)} s")
        p = live.params
        moving = self._peak() > ls.REST * p.scale
        self.readout.setText(
            view.readout(self.practice_state(), end, live.held is not None, moving, live.stuck, self._fresh())
        )
        if self.tabs.currentIndex() == TAB_PHASE:
            self._draw_phase()

    def _draw_body(self) -> None:
        live = self.live
        self.body.show(live.x - live.params.rest, live.a, live.stuck, live.t, self._trail(live.t))
        forces = self.forces_across if live.params.body == BELT else self.forces_up
        forces.show(view.drawn_forces(live.params, ls.free_body(live, self.arrows)))

    def _drawn_after_step(self) -> None:
        self._draw_tab()
