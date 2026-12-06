"""Numerical integration page (#478 Phase 4): what a time-stepping scheme does to a vibration, watched as it steps.

The oscillator runs live (`view_models/live_integration.LiveIntegration`): its true motion in closed form, and two
schemes stepping it beside it, each in a slot the reader picks (A and B). Left: the oscillator (m, k, c, and a
stiff mode hung from it), the force, the step and the two schemes, then the Things to try (setups to go back to;
their predictions asked once the reader has handled the run). Center: each scheme's mass (the Single oscillator's
`live_body`, in its slot's color), jumping once a step and waiting for the next, against a dashed outline of where
the mass really is; pluck either, or drag its grips to change m, k and c as it runs. Under them the run's controls,
the first mass's displacement (the true motion as a line, each scheme's steps as dots) and each scheme's error.
Right: the Spectral radius, Period error and Numerical damping against Δt/T, built by hand (#478 item 3): each run
lands a point measured from its own steps, and dragging the step line on the plot tries another Δt; the theory's
curves come on with *Show the theory*. Then the Theory.

What the page shows is `view_models/integration.py`'s and `live_integration.py`'s; its trials, problems, tips and
notes are `integration_trials.py`'s (no Qt). The controls are bound to the state (`IntegrationTrial`) by
`bindings.Bindings`, so Defaults round-trips by construction. The start x₀ isn't a control: a trial sets it, a
pluck replaces it, and Reset goes back to it.

Working on it: `tests/test_integration_page.py` (the page live: the strobe, a step dragged landing points, a blow
up and a pluck, a live change of k keeping Δt, the schemes picked, predictions after play, Defaults),
`test_live_integration.py` (the Qt-free run), `test_integration_view.py` (the panels), `test_readiness.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.integration import SCHEMES, Scheme
from ..course.integration_trials import (
    BODY_TIP,
    ERROR_TIP,
    NOTES_HTML,
    PROBLEMS,
    SPECTRAL_TIP,
    STEP_TIP,
    TIME_TIP,
    TIPS,
    TRIALS,
)
from ..course.style import colors, paint, role
from ..view_models import integration as view
from ..view_models.grips import Grip
from ..view_models.integration import TABS, IntegrationTrial, SpectralRecorder
from ..view_models.live_integration import COL, period
from ..view_models.text import fmt, tint
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .drag import DragLine
from .frame_loop import FrameLoop
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, set_quietly, three_panes
from .live_body import LiveMassView
from .live_parts import ChangeMarks, run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange
from .scrub import Scrub
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "IntegrationPage"]

PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on
SYSTEM_FIELDS = ("mass", "stiffness", "damping", "stiff_hz")
GRIPS = {  # the Single oscillator's
    "mass": Grip("mass", 0.01, 1e4, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e8, per=0.3),
    "damping": Grip("damping", 0.01, 1e6, per=0.3, zero_below=0.02),
}
RATIO_BOUNDS = (0.01, 10.0)  # Δt/T the step line drags between (the plots' span)


class SpectralPanel(QtWidgets.QWidget):
    """One spectral tab: the points the runs measured, the theory's curves, the step to drag (see the module)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        self.theory = QtWidgets.QCheckBox("Show the theory")
        self.theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip(TIPS["clear"])
        buttons = FlowLayout()
        buttons.add(self.clear_button, self.theory)
        v.addLayout(buttons)
        self.plot = plot("", None, "Δt / T", None, log_x=True, height=200)
        self.plot.setToolTip(SPECTRAL_TIP)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.enableAutoRange(False)
        self.plot.setXRange(math.log10(RATIO_BOUNDS[0]), math.log10(RATIO_BOUNDS[1]), padding=0)
        self.curves = [pg.PlotDataItem() for _ in view.ROLES]
        self.points = [pg.PlotDataItem(pen=None, symbol="o", symbolSize=9) for _ in view.ROLES]
        self.faded = pg.PlotDataItem(pen=None, symbol="o", symbolSize=7)
        self.unit_line = pg.InfiniteLine(angle=0, pos=1.0)
        self.others = pg.InfiniteLine(angle=90)  # the stiff mode's Δt/T
        self.step = DragLine(STEP_TIP, log=True, bounds=RATIO_BOUNDS, role="strong")
        self.step.clearMarkers()
        self.step.addMarker("<|>", position=0.985, size=12)  # at the top: clear of the points (a blown ρ of 1.84)
        for item in (self.unit_line, self.others, *self.curves, self.faded, *self.points, self.step):
            self.plot.addItem(item)
        self.note = note_label()
        v.addWidget(self.plot, 1)
        v.addWidget(self.note)
        self._range: tuple[float, float] | None = None

    def apply_theme(self) -> None:
        for i, r in enumerate(view.ROLES):
            color = role(r)
            self.curves[i].setPen(pg.mkPen(color, width=2))
            self.points[i].setSymbolBrush(pg.mkBrush(color))
            self.points[i].setSymbolPen(pg.mkPen(colors.structure, width=1))
        self.faded.setSymbolBrush(pg.mkBrush(colors.faint))
        self.faded.setSymbolPen(pg.mkPen(colors.grey, width=1))
        self.unit_line.setPen(pg.mkPen(colors.faint, width=1))
        self.others.setPen(pg.mkPen(colors.grey, width=1.5, style=QtCore.Qt.PenStyle.DotLine))
        self.step.apply_theme()

    def draw(self, v: view.SpectralView) -> None:
        self.plot.setTitle(v.title)
        self.plot.setLabel("left", v.left, units=v.units)
        if v.y_range != self._range:
            self._range = v.y_range
            self.plot.setYRange(*v.y_range, padding=0)
        self.unit_line.setVisible(v.unit_line is not None)
        by_role = {c.role: c for c in v.curves}
        for i, r in enumerate(view.ROLES):
            c = by_role.get(r)
            self.curves[i].setData(*((c.x, c.y) if c is not None else ([], [])))
        mine = {m.role: m for m in v.points if not m.faded}
        for i, r in enumerate(view.ROLES):
            m = mine.get(r)
            self.points[i].setData(*((m.x, m.y) if m is not None else ([], [])))
        faded = [m for m in v.points if m.faded]
        if faded:
            self.faded.setData(np.concatenate([m.x for m in faded]), np.concatenate([m.y for m in faded]))
        else:
            self.faded.setData([], [])
        self.step.set_value(v.steps[0])
        self.others.setVisible(len(v.steps) > 1)
        if len(v.steps) > 1:
            self.others.setValue(math.log10(max(v.steps[-1], 1e-9)))
        self.note.setText(v.note)


class IntegrationPage(QtWidgets.QWidget):
    """The oscillator and the schemes on the left, the masses and their traces in the center, the tabs right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.x0 = IntegrationTrial("", "").x0
        self.live = view.live(IntegrationTrial("", ""))
        self.recorder = SpectralRecorder()
        self.running = False
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._captions: list[str] = ["", ""]
        self.bindings = Bindings(IntegrationTrial, self)

        # --- left: the oscillator, the force, the stepping, the Things to try
        osc = Form("Oscillator")
        self.mass = osc.number("Mass m:", 0.01, 1e4, 1.0, 3, " kg", TIPS["mass"])
        self.stiffness = osc.number("Stiffness k:", 0.01, 1e8, 400.0, 2, " N/m", TIPS["stiffness"])
        self.damping = osc.number("Damping c:", 0.0, 1e6, 0.0, 3, " N·s/m", TIPS["damping"])
        self.stiff = osc.number("Stiff mode:", 0.0, 1e5, 0.0, 1, " Hz", TIPS["stiff"])
        self.info = note_label()
        osc.row(self.info)

        force = Form("Force")
        self.force = force.number("Force F:", 0.0, 1e4, 0.0, 3, " N", TIPS["force"])
        self.freq = force.number("at f:", 0.01, 1e4, 2.0, 3, " Hz", TIPS["freq"])

        stepping = Form("Stepping")
        self.per_period = stepping.number("Steps a period:", 0.1, 1000.0, 10.0, 2, "", TIPS["per_period"])
        names = [s.value for s in SCHEMES]
        self.scheme_a = combo(names, TIPS["scheme"])
        self.scheme_b = combo(names, TIPS["scheme"])
        for box in (self.scheme_a, self.scheme_b):
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        stepping.add("Scheme A:", self.scheme_a, TIPS["scheme"])
        stepping.add("Scheme B:", self.scheme_b, TIPS["scheme"])
        self.alpha = stepping.number("HHT α:", -1 / 3, 0.0, -0.1, 3, "", TIPS["alpha"])
        self.alpha.setSingleStep(0.05)
        self.alpha_label = stepping.label(self.alpha)
        self.step_info = note_label()
        stepping.row(self.step_info)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the run, "
            "some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (osc, force, stepping, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the two masses, the run, the trace and the error
        self.bodies = [LiveMassView(role=r) for r in view.ROLES]
        for body in self.bodies:
            body.setToolTip(BODY_TIP)
            body.setMinimumHeight(120)
            body.grabbed.connect(self._on_grabbed)
            body.pulled.connect(self._on_pulled)
            body.let_go.connect(self._on_let_go)
            body.grip_taken.connect(self._on_grip_taken)
            body.grip_moved.connect(self._on_grip_moved)
        self.bodies[0].setAccessibleName("The mass as scheme A steps it")
        self.bodies[1].setAccessibleName("The mass as scheme B steps it")
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to the start at t = 0; the measured points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.x_plot = plot("Displacement x₁", "m", "Time", "s", height=130)
        self.x_plot.setToolTip(TIME_TIP)
        self.x_plot.setMouseEnabled(x=False, y=False)
        self.true_item = pg.PlotDataItem()
        self.dots = [pg.PlotDataItem(pen=None, symbol="o", symbolSize=6) for _ in view.ROLES]
        for item in (self.true_item, *self.dots):
            self.x_plot.addItem(item)
        self.err_plot = plot("Error", "m", "Time", "s", log_y=True, height=100)
        self.err_plot.setToolTip(ERROR_TIP)
        self.err_plot.setMouseEnabled(x=False, y=False)
        self.err_plot.setXLink(self.x_plot)
        self.err_items = [pg.PlotDataItem() for _ in view.ROLES]
        for item in self.err_items:
            self.err_plot.addItem(item)
        self.x_range = SteadyRange(self.x_plot, "y")
        self.err_range = SteadyRange(self.err_plot, "y")
        self.marks = ChangeMarks(self.x_plot, self.err_plot)
        self.scrub = Scrub(self.x_plot, self.err_plot)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(3 * self.readout.fontMetrics().lineSpacing())

        self.captions = [LiveLabel() for _ in self.bodies]
        pair = QtWidgets.QHBoxLayout()
        for caption, body in zip(self.captions, self.bodies):
            one = QtWidgets.QVBoxLayout()
            one.addWidget(caption)
            one.addWidget(body, 1)
            pair.addLayout(one, 1)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addLayout(pair, 3)
        cv.addLayout(row)
        cv.addWidget(self.x_plot, 3)
        cv.addWidget(self.err_plot, 2)
        cv.addWidget(self.readout)

        # --- right: the three spectral tabs, the Theory
        self.panels = [SpectralPanel() for _ in TABS]
        self.tabs = QtWidgets.QTabWidget()
        for panel, name in zip(self.panels, TABS):
            self.tabs.addTab(panel, name)
            panel.step.dragged.connect(self._on_step_dragged)
            panel.clear_button.clicked.connect(self.clear_points)
            panel.theory.toggled.connect(self._on_theory)
        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        self.bindings.bind("scheme_a", self.scheme_a, choices=SCHEMES)
        self.bindings.bind("scheme_b", self.scheme_b, choices=SCHEMES)
        for field, widget in (
            ("mass", self.mass),
            ("stiffness", self.stiffness),
            ("damping", self.damping),
            ("stiff_hz", self.stiff),
            ("force", self.force),
            ("freq_hz", self.freq),
            ("per_period", self.per_period),
            ("alpha", self.alpha),
            ("tab", self.tabs),
            ("theory", self.panels[0].theory),
        ):
            self.bindings.bind(field, widget)
        self.bindings.write(IntegrationTrial("", ""))
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Numerical integration", self._tick, self._runs, self._sim_t)
        self.apply_theme()
        self._show_fields()
        self._draw_live()
        self._draw_tab()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> IntegrationTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(IntegrationTrial("", "", x0=self.x0))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(IntegrationTrial("", "", **setup))

    def apply_trial(self, t: IntegrationTrial) -> None:
        """A setup: the oscillator, the step and the schemes as it says, let go from its start at t = 0."""
        self.bindings.write(t)
        self._sync_theory(t.theory)
        self.x0 = t.x0
        self.live = view.live(t)
        self.recorder.clear()
        self._handled_at = None
        self.trials.show_note(t.note)
        self._show_fields()
        self.scrub.hide()
        self._run(True)
        self._draw_live()
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        state = self.practice_state()
        if field in SYSTEM_FIELDS:
            self._handled()
            self.live.set_model(state.model())
            set_quietly(self.per_period, period(self.live.model) / self.live.h)  # Δt kept in seconds
        elif field == "per_period":
            self._handled()
            self.live.set_step(state.step())
        elif field in ("force", "freq_hz"):
            self._handled()
            self.live.set_drive(state.drive())
        elif field in ("scheme_a", "scheme_b"):
            self._handled()
            self.live.set_schemes(state.schemes)
        elif field == "alpha":
            self._handled()
            self.live.set_alpha(state.alpha)
        elif field == "theory":
            self._sync_theory(state.theory)
        self._show_fields()
        if not self.running:
            self._draw_live()
        self._draw_tab()

    def _handled(self) -> None:
        self.scrub.hide()
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _on_theory(self, on: bool) -> None:
        """A tab's own box: the state's one (bound to the first tab's)."""
        if self.panels[0].theory.isChecked() != on:
            self.panels[0].theory.setChecked(on)  # → bindings.changed("theory")
        self._sync_theory(on)

    def _sync_theory(self, on: bool) -> None:
        for panel in self.panels:
            set_quietly(panel.theory, on)

    def _on_step_dragged(self, ratio: float) -> None:
        """The step line dragged on a spectral plot, to Δt/T₁ = `ratio`."""
        set_quietly(self.per_period, 1.0 / ratio)
        self._on_field("per_period")

    def _show_fields(self) -> None:
        live = self.live
        hht = Scheme.HHT in live.schemes
        self.alpha.setVisible(hht)
        self.alpha_label.setVisible(hht)
        self.info.setText(view.info(live.model))
        self.step_info.setText(view.step_text(live.model, live.h))
        for body in self.bodies:
            body.set_values(live.model.mass, live.model.stiffness, live.model.damping)
        self._caption()

    def _caption(self) -> None:
        """Each mass's name above it, in its color; and when it blew up."""
        live = self.live
        for i, (label, s) in enumerate(zip(self.captions, live.schemes)):
            blew = live.blew_at[i]
            text = tint(view.ROLES[i], f"{'AB'[i]}: {s.value}", bold=True)
            if blew is not None:
                text += f": blew up at t = {fmt(blew, 's')}"
            if text != self._captions[i]:
                self._captions[i] = text
                label.setText(paint(text))

    # ------------------------------------------------------------- the hand
    def _on_grabbed(self) -> None:
        self._handled()
        x = self.live.held if self.live.held is not None else self.live.x
        for body in self.bodies:
            body.start_pluck(x)
        self.live.hold(x)

    def _on_pulled(self, x: float) -> None:
        self.live.hold(x)
        self._draw_bodies()

    def _on_let_go(self) -> None:
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

    def _grip_box(self, name: str) -> QtWidgets.QDoubleSpinBox:
        return {"mass": self.mass, "stiffness": self.stiffness, "damping": self.damping}[name]

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self._grip_box(name).value()

    def _on_grip_moved(self, name: str, distance: float) -> None:
        set_quietly(self._grip_box(name), GRIPS[name].dragged(self._grip_start, distance))
        self._on_field(name)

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

    def reset(self) -> None:
        """Back to the start at t = 0, waiting; the measured points kept."""
        self.live.x0 = self.x0
        self.live.reset()
        self.scrub.hide()
        self.running = False
        self.run_button.rest()
        self._draw_live()

    def _tick(self, dt: float) -> None:
        self._advance(dt * float(self.speed.currentData()))
        self._draw_live()

    def step(self, duration: float) -> None:
        """Run on by `duration` s of simulated time at once (tests), measuring and drawing as the frames would."""
        end = self.live.t + duration
        while self.live.t < end - 1e-9 and self.live.held is None:
            self._advance(min(1 / 60, end - self.live.t) + 1e-12)
        self._draw_live()
        self._draw_tab()

    def _advance(self, duration: float) -> None:
        self.live.advance(duration)
        if self.recorder.take(self.live):
            self._draw_tab()
        if self._handled_at is not None and self.live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()

    def clear_points(self) -> None:
        self.recorder.clear()
        self._draw_tab()

    # ------------------------------------------------------------- scrubbing
    def _show_scrub(self) -> None:
        r = self.live.record
        if r.size > 1:
            lo = view.time_view(self.live).span[0]
            self.scrub.show(float(r.t[r.size - 1]), max(lo, float(r.t[0])))

    def _on_scrubbed(self, t: float) -> None:
        """Paused and scrubbed back: each mass where its last step before t left it, the outline where it was."""
        live = self.live
        r = live.record
        true = float(np.interp(t, r.t[: r.size], r.y[: r.size, 0]))
        for i, body in enumerate(self.bodies):
            b = live.steps[i]
            k = int(np.searchsorted(b.t[: b.size], t, side="right")) - 1
            blew = live.blew_at[i]
            gone = k < 0 or (blew is not None and t >= blew)
            body.show(None if gone else float(b.y[k, COL["x"]]), true)
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        for body in self.bodies:
            body.apply_theme()
        for panel in self.panels:
            panel.apply_theme()
        self.scrub.apply_theme()
        self.marks.apply_theme()
        self.true_item.setPen(pg.mkPen(c.strong, width=1))
        for i, r in enumerate(view.ROLES):
            color = role(r)
            self.dots[i].setSymbolBrush(pg.mkBrush(color))
            self.dots[i].setSymbolPen(None)
            self.err_items[i].setPen(pg.mkPen(color, width=1.5))
        self._captions = ["", ""]
        self._caption()
        self._draw_live()
        self._draw_tab()

    @coalesce.coalesced
    def _draw_live(self) -> None:
        """What moves: the masses, the trace, the error, the clock and the readout."""
        live = self.live
        tv = view.time_view(live)
        self.true_item.setData(tv.t, tv.x)
        for item, d in zip(self.dots, tv.dots):
            item.setData(d.t, d.y)
        self.x_plot.setXRange(*tv.span, padding=0)
        self.x_range.fit(*tv.y_range)
        ev = view.error_view(live)
        logs = []
        for item, d in zip(self.err_items, ev.curves):
            item.setData(d.t, d.y)
            if d.y.size:
                logs += [float(np.log10(d.y.min())), float(np.log10(d.y.max()))]
        if logs:
            self.err_range.fit(min(logs) - 0.5, max(logs) + 0.5)
        self.marks.draw(live.edits, tv.span[0])
        self._draw_bodies(max(abs(tv.y_range[1]) / 1.4, 1e-9))
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        rows = view.scheme_rows(live)
        self.readout.setText(paint("<br>".join(tint(r.role, "■") + " " + r.text for r in rows)))
        self._caption()

    def _draw_bodies(self, peak: float | None = None) -> None:
        bv = view.body_view(self.live)
        held = self.live.held
        for body, b in zip(self.bodies, bv.bodies):
            if peak is not None:
                body.fit(peak)
            if held is not None:
                body.show(held, held)
            else:
                body.show(None if b.x is None else float(b.x[0]), float(bv.true[0]))

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i >= len(self.panels):
            return
        theory = self.panels[0].theory.isChecked()
        self.panels[i].draw(view.spectral_view(i, self.live, self.recorder, theory))

    def frame_context(self) -> str:
        return ", ".join(s.value for s in self.live.schemes)
