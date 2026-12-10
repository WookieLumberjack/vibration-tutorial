"""Machinery diagnostics page (#478 Phase 5, live): reading a machine's faults from its signals. One machine runs
live, a shaft on two bearings driving a pinion in a gearbox, watched by an accelerometer on the casing and two
proximity probes at the disk.

Left: the machine (the speed it heads for, the pinion's teeth, a gear fault, a bearing defect, a shaft fault, the
noise) and a run-up (to a speed over a time, the Run up button), then the Things to try. Center: the machine
turning (`machine_view.MachineView`: the gears meshing, the bearing's balls rolling, its defect flashing as a ball
strikes it; the shaft whirling; press the casing to knock it), the run and Knock, the accelerometer's record, each
change marked, and what it's doing now. Right: Run-up (the frequency and order maps a run-up builds, and its 1X and
2X tracked against their steady curves), Gear & bearing (the spectrum, round the mesh or the cepstrum; the envelope's
band dragged on it; the envelope's spectrum), Shaft (the probes' orbit, the 1X vector's polar trend, and the 1X,
2X and 3X against the speed) and the Theory.

It builds on Bearings' and the Jeffcott rotor's live shaft (`view_models/live_machine.LiveMachine`, a `LiveRotor`
with the casing fed its angle each step). Each panel is `view_models/diagnostics.py`'s; the trials, problems and
notes are `course/diagnostics_trials.py`'s.

Working on it: `tests/test_diagnostics_page.py` drives it (a trial, a live fault, a knock, the band dragged, a
run-up, a trip).
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.stepping import Budget
from ..course.diagnostics_trials import (
    BEARING_FAULTS,
    GEAR_FAULTS,
    PLAYBACK,
    RAMP,
    SHAFT_FAULTS,
    TAB_GEAR,
    TAB_RUNUP,
    TAB_SHAFT,
    TRIP,
    VIEW_CEPSTRUM,
    VIEW_MESH,
    VIEWS,
    DiagnosticsTrial,
)
from ..course.diagnostics_trials import NOTES_HTML as NOTES_HTML
from ..course.diagnostics_trials import PROBLEMS as PROBLEMS
from ..course.diagnostics_trials import TRIALS as TRIALS
from ..course.style import colors
from ..view_models import diagnostics as view
from ..view_models.live_machine import LiveMachine
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .layouts import FlowLayout
from .lesson import Form, LiveLabel, TrialBox, combo, marker, plot, theory, three_panes
from .live_page import LivePage
from .live_parts import ChangeMarks, run_row
from .machine_view import MachineView
from .plots import decimate, thin
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

PRACTICE_SETUP = DiagnosticsTrial  # what a practice problem's setup and the page's practice_state are

STRIP_POINTS = 2000
TEXT_EVERY = 6  # frames between the readout's rewrites
TAB_EVERY = 0.25  # s (wall) between the tab's redraws as it runs
MAPS_EVERY = 0.5  # s between the run-up's maps
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine

TIPS = {
    "rpm": "<p>The speed the shaft heads for; the pinion and the bearing's inner race turn with it.</p>",
    "teeth": "<p>The pinion's teeth: the mesh is at teeth × the shaft's speed.</p>",
    "gear": "<p>An eccentric pinion modulates the mesh once a turn; a cracked tooth kicks it once a turn. "
    "Changed as it runs, the spectra start again from the change.</p>",
    "bearing": "<p>Where the pinion's bearing (a 6205, 9 balls) has its defect: each ball that meets it strikes "
    "it, ringing the casing.</p>",
    "shaft": "<p>A fault on the shaft, read by the probes at the disk: a breathing crack, a rub that bows it "
    "(Newkirk), or a journal its oil film heats on one side (Morton). Changed as it runs, the motion carries "
    "on.</p>",
    "noise": "<p>The rest of the machine, as white noise at the accelerometer, RMS.</p>",
    "run_to": "<p>The speed the run-up ends at.</p>",
    "run_s": "<p>How long it takes: the speed rises steadily.</p>",
    "run_up": "<p>Run up (or down) from the speed now, recording for the Run-up tab's maps.</p>",
    "knock": "<p>Knock the casing with a hammer (or press it on the drawing): it rings at its resonance, where "
    "the envelope's band belongs.</p>",
    "view": "<p>The casing's spectrum, the whole of it or round the mesh, or its cepstrum.</p>",
    "band": "<p>The band the envelope is taken in: round a resonance the strikes ring, clear of the mesh. Drag "
    "it on the whole spectrum.</p>",
}
STRIP_TIP = "<p>The accelerometer on the casing over the last fifth of a second, each change marked.</p>"
MAP_TIP = (
    "<p>The run-up's spectrum, each block's line against the speed then. Top: against frequency (the orders fan "
    "out, the casing's mode a band they light up). Bottom: against order, from the record resampled at equal "
    "angles (they stand still).</p>"
)
ORDERS_TIP = "<p>The 1X and 2X tracked through the run-up; dashed: their steady state at each speed.</p>"
SPECTRUM_TIP = (
    "<p>The casing's amplitude spectrum (flat-top window, averaged) since the last change: each tone reads its "
    "amplitude. Dotted: the mesh's harmonics. The shaded band is the envelope's: drag it, or its edges. Round "
    "the mesh, the dots are the lines at the mesh ± k × the shaft's speed.</p>"
)
CEPSTRUM_TIP = (
    "<p>The real cepstrum: the inverse FFT of the log power spectrum. Dotted: 1/the shaft's speed and its "
    "multiples; dashed: 1/the mesh.</p>"
)
ENVELOPE_TIP = (
    "<p>The spectrum of the envelope of the record band-passed to the shaded band: the strikes' rate. Dotted: the "
    "defect's frequency and its harmonics; dots: its sidebands.</p>"
)
ORBIT_TIP = "<p>The disk's center as the two probes read it over the last fifth of a second.</p>"
TREND_TIP = (
    "<p>The probe's 1X vector, a revolution a point, since the shaft last changed: its length the amplitude, its "
    "angle the phase. A rub's or a hot journal's bow makes it spiral, against the spin.</p>"
)
BODE_TIP = "<p>The probe's 1X, 2X and 3X against the speed, a revolution a point, since the shaft last changed.</p>"


class DiagnosticsPage(QtWidgets.QWidget, LivePage):
    """The machine's controls on the left, the machine and its accelerometer in the center, the analyses on the
    right."""

    STEP = 0.02
    SCRUB_SPAN = 5.0

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        first = TRIALS[0]
        self._loaded: DiagnosticsTrial = first  # the setup the machine came from (its fields no control shows)
        self.live = LiveMachine(first.shaft, first.casing())
        self.live.trip = TRIP
        self.running = False
        self._handled_at: float | None = None
        self._frames = 0
        self._budget = Budget()
        self._tab_at = -1.0  # wall time the tab was last drawn
        self._maps_at = -1.0
        self.bindings = Bindings(DiagnosticsTrial, self)

        # --- left: the machine, the run-up, then the Things to try
        form = Form("Machine")
        self.rpm = form.number("Speed:", 0.0, 6000.0, 1797.0, 0, " rpm", TIPS["rpm"])
        self.teeth = form.number("Pinion teeth:", 8, 80, 27, 0, "", TIPS["teeth"])
        self.gear = combo([g.value for g in GEAR_FAULTS], TIPS["gear"])
        form.add("Gear fault:", self.gear, TIPS["gear"])
        self.bearing = combo([b.value for b in BEARING_FAULTS], TIPS["bearing"])
        form.add("Bearing defect:", self.bearing, TIPS["bearing"])
        self.shaft = combo([s.value for s in SHAFT_FAULTS], TIPS["shaft"])
        form.add("Shaft fault:", self.shaft, TIPS["shaft"])
        self.noise = form.number("Noise:", 0.0, 5.0, 0.2, 2, " m/s²", TIPS["noise"])
        run = Form("Run-up")
        self.run_to = run.number("To:", 60.0, 6000.0, 4200.0, 0, " rpm", TIPS["run_to"])
        self.run_s = run.number("Over:", 1.0, 60.0, 20.0, 1, " s", TIPS["run_s"])
        self.run_up_button = QtWidgets.QPushButton("Run up")
        self.run_up_button.setToolTip(TIPS["run_up"])
        self.run_up_button.clicked.connect(self.run_up)
        run.row(self.run_up_button)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing a fault and how its signals give it away. Once you've "
            "handled the machine, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(form)
        lv.addWidget(run)
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the machine, the run, the accelerometer, what it's doing
        self.view = MachineView()
        self.view.setMinimumHeight(200)
        self.view.knocked.connect(self.knock)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.knock_button = QtWidgets.QPushButton("Knock")
        self.knock_button.setToolTip(TIPS["knock"])
        self.knock_button.clicked.connect(self.knock)
        row.add(self.knock_button)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Start the machine again from rest, held until started.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.strip = plot("Accelerometer", "m/s²", "Time", "s", height=130)
        self.strip.setToolTip(STRIP_TIP)
        self.strip.setMouseEnabled(x=False, y=False)
        self.strip_item = pg.PlotDataItem()
        self.strip.addItem(self.strip_item)
        decimate(self.strip)
        self.marks = ChangeMarks(self.strip)
        self.scrub = Scrub(self.strip)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(self.view, 2)
        cv.addLayout(row)
        cv.addWidget(self.strip, 2)
        cv.addWidget(self.readout)

        # --- right: Run-up
        self.freq_map = plot("Frequency", "Hz", "Shaft speed", "rpm", height=150)
        self.order_map = plot("Order", None, "Shaft speed", "rpm", height=150)
        self.order_map.setXLink(self.freq_map)
        self.freq_image = pg.ImageItem(axisOrder="row-major")
        self.order_image = pg.ImageItem(axisOrder="row-major")
        self.map_bars: list[pg.ColorBarItem] = []
        self.now_lines: list[pg.InfiniteLine] = []
        for p, image in ((self.freq_map, self.freq_image), (self.order_map, self.order_image)):
            p.setToolTip(MAP_TIP)
            p.setMouseEnabled(x=False, y=False)
            p.addItem(image)
            bar = pg.ColorBarItem(values=(-view.MAP_DB, 0.0), label="dB below the peak", interactive=False, width=12)
            bar.setImageItem(image, insert_in=p.getPlotItem())
            self.map_bars.append(bar)
        self.mode_line = pg.InfiniteLine(angle=0)
        self.freq_map.addItem(self.mode_line, ignoreBounds=True)
        self.orders_plot = plot("Amplitude", "m/s²", "Shaft speed", "rpm", height=150)
        self.orders_plot.setToolTip(ORDERS_TIP)
        self.orders_plot.setXLink(self.freq_map)
        add_legend(self.orders_plot.getPlotItem(), offset=(-10, 10))
        self.tracks = [pg.PlotDataItem(name="1X tracked"), pg.PlotDataItem(name="2X tracked")]
        self.steadies = [pg.PlotDataItem(name="1X steady"), pg.PlotDataItem(name="2X steady")]
        for item in (*self.steadies, *self.tracks):
            self.orders_plot.addItem(item)
        for p in (self.freq_map, self.order_map, self.orders_plot):
            line = pg.InfiniteLine(angle=90)
            p.addItem(line, ignoreBounds=True)
            self.now_lines.append(line)
        self.map_note = LiveLabel(wrap=True)
        runup_tab = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(runup_tab)
        for w in (self.freq_map, self.order_map, self.orders_plot):
            rv.addWidget(w, 1)
        rv.addWidget(self.map_note)

        # --- right: Gear & bearing
        self.view_box = combo(VIEWS, TIPS["view"])
        self.view_box.setAccessibleName("Spectrum view")
        self.view_box.setMinimumContentsLength(14)
        self.low = QtWidgets.QDoubleSpinBox()
        self.high = QtWidgets.QDoubleSpinBox()
        for box, name in ((self.low, "Envelope band from"), (self.high, "Envelope band to")):
            box.setRange(100.0, 9000.0)
            box.setDecimals(0)
            box.setSuffix(" Hz")
            box.setToolTip(TIPS["band"])
            box.setAccessibleName(name)
        band_label = QtWidgets.QLabel("Band:")
        band_label.setToolTip(TIPS["band"])
        self.spec_plot = plot("Amplitude", "m/s²", "Frequency", "Hz", log_y=True, height=170)
        self.spec_plot.setToolTip(SPECTRUM_TIP)
        self.spec_plot.setMouseEnabled(x=False, y=False)
        self.spec_item = pg.PlotDataItem()
        self.mesh_lines = [pg.InfiniteLine(angle=90) for _ in range(3)]
        self.side_dots = marker(9)
        self.band_region = pg.LinearRegionItem(orientation="vertical", bounds=(100.0, 9000.0))
        self.band_region.setToolTip(TIPS["band"])
        self.band_region.sigRegionChangeFinished.connect(self._on_band_dragged)
        self.spec_plot.addItem(self.band_region, ignoreBounds=True)
        for line in self.mesh_lines:
            self.spec_plot.addItem(line, ignoreBounds=True)
        for item in (self.spec_item, self.side_dots):
            self.spec_plot.addItem(item)
        self.cep_plot = plot("Cepstrum", None, "Quefrency", "s", height=170)
        self.cep_plot.setToolTip(CEPSTRUM_TIP)
        self.cep_plot.setMouseEnabled(x=False, y=False)
        self.cep_item = pg.PlotDataItem()
        self.rahmonic_lines = [pg.InfiniteLine(angle=90) for _ in range(3)]
        self.cep_mesh = pg.InfiniteLine(angle=90)
        for line in (*self.rahmonic_lines, self.cep_mesh):
            self.cep_plot.addItem(line, ignoreBounds=True)
        self.cep_plot.addItem(self.cep_item)
        self.env_plot = plot("Envelope", "m/s²", "Frequency", "Hz", height=170)
        self.env_plot.setToolTip(ENVELOPE_TIP)
        self.env_plot.setMouseEnabled(x=False, y=False)
        self.env_item = pg.PlotDataItem()
        self.defect_lines = [pg.InfiniteLine(angle=90) for _ in range(4)]
        self.env_dots = marker(9)
        for line in self.defect_lines:
            self.env_plot.addItem(line, ignoreBounds=True)
        for item in (self.env_item, self.env_dots):
            self.env_plot.addItem(item)
        self.gear_note = LiveLabel(wrap=True)
        gear_tab = QtWidgets.QWidget()
        gv = QtWidgets.QVBoxLayout(gear_tab)
        top = FlowLayout()
        top.add(self.view_box, band_label, self.low, self.high)
        gv.addLayout(top)
        gv.addWidget(self.spec_plot, 1)
        gv.addWidget(self.cep_plot, 1)
        gv.addWidget(self.env_plot, 1)
        gv.addWidget(self.gear_note)

        # --- right: Shaft
        self.orbit_plot = plot("y", "µm", "x", "µm", height=150)
        self.orbit_plot.setToolTip(ORBIT_TIP)
        self.orbit_plot.setAspectLocked(True)
        self.orbit_plot.setMouseEnabled(x=False, y=False)
        self.orbit_item = pg.PlotDataItem()
        self.orbit_plot.addItem(self.orbit_item)
        self.trend_plot = plot("1X, imaginary", "µm", "1X, real", "µm", height=150)
        self.trend_plot.setToolTip(TREND_TIP)
        self.trend_plot.setAspectLocked(True)
        self.trend_plot.setMouseEnabled(x=False, y=False)
        self.trend_item = pg.PlotDataItem()
        self.trend_now = pg.ScatterPlotItem(size=9)
        self.trend_origin = pg.ScatterPlotItem(size=5)
        for item in (self.trend_item, self.trend_origin, self.trend_now):
            self.trend_plot.addItem(item)
        pair = QtWidgets.QHBoxLayout()
        pair.addWidget(self.orbit_plot, 1)
        pair.addWidget(self.trend_plot, 1)
        self.bode_plot = plot("Amplitude", "µm", "Shaft speed", "rpm", height=150)
        self.bode_plot.setToolTip(BODE_TIP)
        self.bode_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.bode_plot.getPlotItem(), offset=(-10, 10))
        self.bode = [pg.PlotDataItem(name=f"{k}X") for k in (1, 2, 3)]
        for item in self.bode:
            self.bode_plot.addItem(item)
        decimate(self.bode_plot)
        self.shaft_note = LiveLabel(wrap=True)
        shaft_tab = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(shaft_tab)
        sv.addLayout(pair, 1)
        sv.addWidget(self.bode_plot, 1)
        sv.addWidget(self.shaft_note)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(runup_tab, "Run-up")
        self.tabs.addTab(gear_tab, "Gear && bearing")
        self.tabs.addTab(shaft_tab, "Shaft")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(300, 640, 560))

        self.bindings.bind("rpm", self.rpm)
        self.bindings.bind("teeth", self.teeth)
        self.bindings.bind("gear", self.gear, choices=GEAR_FAULTS)
        self.bindings.bind("bearing", self.bearing, choices=BEARING_FAULTS)
        self.bindings.bind("shaft", self.shaft, choices=SHAFT_FAULTS)
        self.bindings.bind("noise", self.noise)
        self.bindings.bind("run_to", self.run_to)
        self.bindings.bind("run_s", self.run_s)
        self.bindings.bind("low", self.low)
        self.bindings.bind("high", self.high)
        self.bindings.bind("view", self.view_box)
        self.bindings.bind("playback", self.speed)
        self.bindings.bind("tab", self.tabs)
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Machinery diagnostics", self._tick, self._runs, self._sim_t)
        self._apply(first)
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> DiagnosticsTrial:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(dataclasses.replace(self._loaded, name="", note="", predict=None))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(DiagnosticsTrial(**setup))

    def apply_trial(self, t: DiagnosticsTrial) -> None:
        """A setup: the machine as it says, started and running."""
        self._apply(t)
        self.trials.show_note(t.note)
        self._run(True)

    def _apply(self, t: DiagnosticsTrial) -> None:
        self._loaded = t
        self.bindings.write(t)
        self._handled_at = None
        self._start()
        if t.run:
            self.live.queue_run_up(t.run_to, t.run_s)

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        state = self.practice_state()
        if field in ("tab", "playback", "view"):
            self._draw_tab(force=True)
            return
        if field in ("low", "high"):
            self._show_band(state)
            self._draw_tab(force=True)
            return
        if field in ("run_to", "run_s"):
            return
        self._handled()
        if field == "rpm":
            self.live.set_ramp(RAMP)
            self.live.set_speed(state.rpm)
        elif field == "shaft":
            self.live.set_shaft(state.shaft)
        else:  # the casing: teeth, a gear or bearing fault, the noise
            self.live.set_casing(dataclasses.replace(self.live.casing, **self._casing_changes(state)))
        self._draw_all()

    @staticmethod
    def _casing_changes(state: DiagnosticsTrial) -> dict:
        c = state.casing()
        return {f: getattr(c, f) for f in ("teeth", "gear", "bearing_fault", "noise")}

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def run_up(self) -> None:
        """Run up (or down) from the speed now, as the Run-up boxes say."""
        self._handled()
        state = self.practice_state()
        self.live.run_up(state.run_to, state.run_s)
        self.bindings.write(dataclasses.replace(state, rpm=state.run_to))
        if not self.running:
            self._run(True)
        self._maps_at = -1.0
        self._draw_all()

    def knock(self) -> None:
        self._handled()
        self.live.knock()
        self._draw_all()

    def _on_band_dragged(self) -> None:
        low, high = self.band_region.getRegion()
        state = self.practice_state()
        self.bindings.write(dataclasses.replace(state, low=round(float(low)), high=round(float(high))))
        self._draw_tab(force=True)

    def _show_band(self, state: DiagnosticsTrial) -> None:
        self.band_region.blockSignals(True)
        self.band_region.setRegion(state.band())
        self.band_region.blockSignals(False)

    def _held(self) -> bool:
        return bool(self.live.tripped)

    def _advance(self, duration: float) -> None:
        """On by `duration` s; a slice under half the simulator's step rounds to none, so it takes one whole step
        (else a test's `step` would ask for the same remainder for ever)."""
        queued = self.live.queued
        if not self.live.advance(duration) and not self.live.tripped:
            self.live.advance(self.live.sim.step_size())
        if queued is not None and self.live.queued is None:  # a trial's run-up began: the box heads there too
            self.bindings.write(dataclasses.replace(self.practice_state(), rpm=queued[0]))

    # ------------------------------------------------------------- the run
    def _start(self) -> None:
        """From rest as the controls say (running if it was; held there if not)."""
        state = self.practice_state()
        self.live.casing = state.casing()
        self.live.fault = state.shaft
        self.live.set_ramp(RAMP)
        self.live.start(rpm=state.rpm)
        self._show_band(state)
        self._maps_at = -1.0
        self._draw_all()
        self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _resumed(self) -> None:
        if self.live.tripped:  # tripped: Start runs it again from rest
            self._start()

    def reset(self) -> None:
        """From rest again, held there until started."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        self._start()

    def frame_context(self) -> str:
        return f"{self.shaft.currentText()}, {sig(self.live.rpm, 4)} rpm"

    def _on_scrubbed(self, t: float) -> None:
        self.view.show(view.body(self.live, t))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.view.apply_theme()
        self.marks.apply_theme()
        self.strip_item.setPen(
            pg.mkPen(c.mass[0], width=1)
        )  # 1 px: at 1.2 this zigzag took 24 ms a frame on a Retina Mac
        cmap = pg.colormap.get("viridis")
        for bar in self.map_bars:
            bar.setColorMap(cmap)
        self.mode_line.setPen(pg.mkPen(c.strong, width=1, style=DASH))
        for line in self.now_lines:
            line.setPen(pg.mkPen(c.strong, width=1.5))
        for item, k in zip(self.tracks, (0, 1)):
            item.setPen(pg.mkPen(c.mass[k], width=2))
        for item, k in zip(self.steadies, (0, 1)):
            item.setPen(pg.mkPen(c.mass[k], width=1.5, style=DASH))
        self.spec_item.setPen(pg.mkPen(c.mass[0], width=1.2))
        for line in (*self.mesh_lines, *self.rahmonic_lines, *self.defect_lines):
            line.setPen(pg.mkPen(c.muted, width=1, style=DOT))
        self.cep_mesh.setPen(pg.mkPen(c.muted, width=1, style=DASH))
        for dots in (self.side_dots, self.env_dots):
            dots.setSymbolBrush(pg.mkBrush(c.force))
            dots.setSymbolPen(pg.mkPen(None))
        colour = pg.mkColor(c.mass[1])
        colour.setAlphaF(0.15)
        self.band_region.setBrush(pg.mkBrush(colour))
        for line in self.band_region.lines:
            line.setPen(pg.mkPen(c.mass[1], width=2))
        self.cep_item.setPen(pg.mkPen(c.mass[0], width=1.2))
        self.env_item.setPen(pg.mkPen(c.mass[0], width=1.2))
        self.orbit_item.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.trend_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.trend_now.setBrush(pg.mkBrush(c.force))
        self.trend_now.setPen(pg.mkPen(None))
        self.trend_origin.setBrush(pg.mkBrush(c.muted))
        self.trend_origin.setPen(pg.mkPen(None))
        for item, k in zip(self.bode, (0, 1, 2)):
            item.setPen(pg.mkPen(c.mass[k], width=1.5))
        self._draw_all()

    def _draw_all(self) -> None:
        self._draw_live()
        self._draw_tab(force=True)

    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the machine, the strip, the clock and the readout; the tab showing, every TAB_EVERY s as
        it runs; a trip stops the run."""
        self._frames += 1
        if self.live.tripped and self.running:  # stopped as a machine's protection would: Start runs it afresh
            self.running = False
            self.run_button.rest()
            self._show_scrub()
        self.view.show(view.body(self.live))
        self._draw_strip()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        if not frame or self._frames % TEXT_EVERY == 0:
            self.readout.setText(view.readout(self.live))
        if frame:
            self._draw_tab()

    def _drawn_after_step(self) -> None:
        self._draw_tab(force=True)

    def _draw_strip(self) -> None:
        sv = view.strip(self.live)
        k = thin(sv.t.size, STRIP_POINTS)
        self.strip_item.setData(sv.t[k], sv.x[k])
        end = max(float(sv.t[-1]) if sv.t.size else 0.0, view.STRIP_S)
        self.strip.setXRange(end - view.STRIP_S, end, padding=0)
        self.marks.draw(self.live.edits, end - view.STRIP_S)

    @coalesce.coalesced
    def _draw_tab(self, force: bool = False) -> None:
        """The tab showing, now (`force`) or if TAB_EVERY s have passed since it was last drawn."""
        now = time.perf_counter()
        if not force and now - self._tab_at < TAB_EVERY:
            return
        self._tab_at = now
        i = self.tabs.currentIndex()
        if i == TAB_RUNUP:
            self._draw_run_up(force)
        elif i == TAB_GEAR:
            self._draw_gear()
        elif i == TAB_SHAFT:
            self._draw_shaft()

    def _draw_run_up(self, force: bool) -> None:
        rpm = self.live.rpm
        for line in self.now_lines:
            line.setPos(rpm)
        now = time.perf_counter()
        if not force and now - self._maps_at < MAPS_EVERY:
            return
        self._maps_at = now
        rv = view.run_up(self.live)
        self.map_note.setText(rv.note)
        self.mode_line.setPos(rv.mode_hz)
        for image, m in ((self.freq_image, rv.frequency), (self.order_image, rv.order)):
            if m is None:
                image.clear()
                continue
            image.setImage(m.db, autoLevels=False, levels=(-view.MAP_DB, 0.0))
            image.setRect(QtCore.QRectF(m.rpm[0], m.axis[0], m.rpm[1] - m.rpm[0], m.axis[1] - m.axis[0]))
        for item, y in zip(self.tracks, (rv.one, rv.two)):
            item.setData(rv.rpm, y)
        for item, y in zip(self.steadies, (rv.steady_one, rv.steady_two)):
            item.setData(rv.steady_rpm, y)
        if rv.frequency is not None:
            self.freq_map.getPlotItem().setXRange(*rv.frequency.rpm, padding=0)
            self.freq_map.getPlotItem().setYRange(0.0, view.MAP_TOP_HZ, padding=0)
            self.order_map.getPlotItem().setYRange(0.0, view.MAP_TOP_ORDER, padding=0)

    def _draw_gear(self) -> None:
        state = self.practice_state()
        gv = view.gear_bearing(self.live, state.band(), state.view)
        cep = state.view == VIEW_CEPSTRUM
        self.spec_plot.setVisible(not cep)
        self.cep_plot.setVisible(cep)
        self.band_region.setVisible(state.view != VIEW_MESH)
        self.gear_note.setText(gv.note)
        if cep:
            self.cep_item.setData(gv.quefrency, gv.cepstrum)
            for line, at in zip(self.rahmonic_lines, (*gv.rahmonics, None, None, None)):
                line.setVisible(at is not None)
                if at is not None:
                    line.setPos(at)
            self.cep_mesh.setPos(gv.mesh_period)
        else:
            self.spec_item.setData(gv.freqs, np.maximum(gv.amplitude, 1e-6))
            self.side_dots.setData(gv.side_f, np.maximum(gv.side_a, 1e-6))
            for line, at in zip(self.mesh_lines, gv.mesh):
                line.setPos(at)
                line.setVisible(state.view != VIEW_MESH or at == gv.mesh[0])
            if state.view == VIEW_MESH and gv.freqs.size:
                self.spec_plot.getPlotItem().setXRange(float(gv.freqs[0]), float(gv.freqs[-1]), padding=0)
            else:
                self.spec_plot.getPlotItem().setXRange(0.0, view.TOP_HZ, padding=0)
        self.env_item.setData(gv.env_f, gv.env_a)
        self.env_dots.setData(gv.env_side_f, gv.env_side_a)
        for line, at in zip(self.defect_lines, (*gv.defect_lines, None, None, None, None)):
            line.setVisible(at is not None)
            if at is not None:
                line.setPos(at)

    def _draw_shaft(self) -> None:
        s = view.shaft(self.live)
        self.orbit_item.setData(s.orbit_x, s.orbit_y)
        self.trend_item.setData(s.trend_re, s.trend_im)
        self.trend_origin.setData([0.0], [0.0])
        self.trend_now.setData(s.trend_re[-1:], s.trend_im[-1:])
        for item, y in zip(self.bode, s.orders):
            item.setData(s.rpm[: y.size], y)
        self.shaft_note.setText(s.note)


__all__ = ["NOTES_HTML", "PRACTICE_SETUP", "PROBLEMS", "TRIALS", "DiagnosticsPage"]
