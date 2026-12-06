"""Signals & spectra page (#478 Phase 4): a body shaken or struck, an accelerometer on it, sampled and analyzed live.

The body is a mass on its spring and damper with an accelerometer on it, stepped as it runs
(`view_models/live_signals.LiveSignals`). A shaker drives it (two tones, a chirp, a random force) and a hammer
strikes it (click the mass, *Hit*, or at each block's start); m, k and c change as it runs, on the body's grips
and in the boxes. Both channels are sampled as it runs, and the analyzer builds the spectrum by hand: the samples
fall as dots on the block filling now, the window drawn over it; when it's full it joins the average, and the
spectrum is read against the truth (each tone's true value, a random force's or a triggered blow's true spectrum
through the body, the noise's expected level). Left: the body, the force, the analyzer, then the Things to try
(setups to go back to; their predictions asked once the reader has handled it). Center: the body and the forces
on it, the run's controls, the block filling and the spectrum. Right: the Windows compared, the Spectrogram
(filling as each block lands), the Transducers (the accelerometer's band, its mass on the body) and the Theory.

What the page shows is `view_models/signals.py`'s and `live_signals.py`'s; its trials, problems, tips and notes
are `signals_trials.py`'s (no Qt). The controls are bound to the state (`SignalsState`) by `bindings.Bindings`, so
Defaults round-trips by construction.

Working on it: `tests/test_signals_page.py` (the page live: blocks joining the average, a blow, the grips, the
live changes, aliasing and the filter, predictions after play, Defaults), `test_live_signals.py` (the Qt-free run),
`test_view_models.py` (the panels), `test_readiness.py`.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.signals import WINDOWS
from ..course.signals_trials import (
    NOTES_HTML,
    PROBLEMS,
    SENSOR_TIP,
    SPECTROGRAM_TIP,
    SPECTRUM_TIP,
    TIME_TIP,
    TIPS,
    TRIALS,
    WINDOWS_TIP,
)
from ..course.style import colors
from ..view_models import signals as view
from ..view_models.free_body import ArrowScale
from ..view_models.grips import Grip
from ..view_models.live_signals import Drive
from ..view_models.signals import BLOCKS, CHANNELS, DRIVES, SCALES, SignalsState
from ..view_models.text import number as sig
from . import coalesce
from .bindings import Bindings
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import ColumnScroll, FlowLayout
from .lesson import Form, TrialBox, combo, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_parts import run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .signals_view import SignalsBodyView
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "SignalsPage"]

PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on
BLOW_SHOWN = 0.12  # s (on screen, at the run's speed) the hammer's arrow shows after a blow
BODY_FIELDS = ("mass", "stiffness", "damping", "sensor_mass", "sensor_hz", "sensor_zeta")
FORCE_FIELDS = ("drive", "f1", "force1", "f2", "force2", "sweep", "random", "hammer", "tip", "auto_hit")
ANALYZER_FIELDS = ("fs", "filtered", "noise", "block", "window", "overlap", "averages", "channel")
GRIPS = {  # the Single oscillator's
    "mass": Grip("mass", 0.01, 1e4, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e8, per=0.3),
    "damping": Grip("damping", 0.01, 1e6, per=0.3, zero_below=0.02),
}
OPENING = SignalsState("", "")  # the page opens on it, at rest


class SignalsPage(QtWidgets.QWidget):
    """The body, the force and the analyzer on the left, the body and its spectrum in the center, the tabs right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.live = view.live(OPENING)
        self.running = False
        self.arrows = ArrowScale(room=1.0)
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._blocks = -1  # the run's block count when the spectrum was last drawn
        self._dots = True  # the samples drawn as dots
        self.bindings = Bindings(SignalsState, self)

        # --- left: the body, the force, the analyzer, the Things to try
        body = Form("The body")
        self.mass = body.number("Mass m:", 0.01, 1e4, 1.0, 3, " kg", TIPS["mass"])
        self.stiffness = body.number("Stiffness k:", 0.01, 1e8, OPENING.stiffness, 1, " N/m", TIPS["stiffness"])
        self.damping = body.number("Damping c:", 0.0, 1e6, OPENING.damping, 3, " N·s/m", TIPS["damping"])
        self.info = note_label()
        body.row(self.info)

        force = Form("The force")
        self.drive = combo([d.value for d in DRIVES], TIPS["drive"])
        force.add("Shaker:", self.drive, TIPS["drive"])
        self.f1 = force.number("f₁:", 0.1, 1e5, 50.0, 2, " Hz", TIPS["f1"])
        self.force1 = force.number("Force F₁:", 0.0, 1e4, 1.0, 4, " N", TIPS["force1"])
        self.f2 = force.number("f₂:", 0.1, 1e5, 120.0, 2, " Hz", TIPS["f2"])
        self.force2 = force.number("Force F₂:", 0.0, 1e4, 0.1, 4, " N", TIPS["force2"])
        self.sweep = force.number("Sweep time:", 0.01, 100.0, 4.0, 2, " s", TIPS["sweep"])
        self.random = force.number("RMS:", 0.0, 1e4, 1.0, 3, " N", TIPS["random"])
        self.hammer = force.number("Hammer:", 0.0, 1e5, 100.0, 1, " N", TIPS["hammer"])
        self.tip = force.number("Tip T:", 0.0001, 0.1, 0.001, 4, " s", TIPS["tip"])
        self.hit_button = QtWidgets.QPushButton("Hit")
        self.hit_button.setToolTip(TIPS["hit"])
        self.hit_button.clicked.connect(self.hit)
        self.auto_hit = QtWidgets.QCheckBox("At each block's start")
        self.auto_hit.setToolTip(TIPS["auto_hit"])
        hits = FlowLayout()
        hits.add(self.hit_button, self.auto_hit)
        force.row(hits)
        self.force_box = force

        analyzer = Form("The analyzer")
        self.fs = analyzer.number("Sample rate fₛ:", 16.0, 65536.0, 1024.0, 1, " Hz", TIPS["fs"])
        self.filtered = QtWidgets.QCheckBox("Anti-alias filter")
        self.filtered.setToolTip(TIPS["filtered"])
        analyzer.row(self.filtered)
        self.block = combo([str(b) for b in BLOCKS], TIPS["block"])
        analyzer.add("Block N:", self.block, TIPS["block"])
        self.taper = combo([w.value for w in WINDOWS], TIPS["window"])
        analyzer.add("Window:", self.taper, TIPS["window"])
        self.overlap = analyzer.number("Overlap:", 0.0, 75.0, 50.0, 0, " %", TIPS["overlap"])
        self.averages = QtWidgets.QSpinBox()
        self.averages.setRange(1, 1000)
        analyzer.add("Averages:", self.averages, TIPS["averages"])
        self.noise = analyzer.number("Noise RMS:", 0.0, 1e3, 0.0, 4, " m/s²", TIPS["noise"])
        self.channel = combo([c.value for c in CHANNELS], TIPS["channel"])
        analyzer.add("Channel:", self.channel, TIPS["channel"])
        self.acq_note = note_label()
        analyzer.row(self.acq_note)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the body "
            "and the analyzer, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (body, force, analyzer, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the body, the run, the block filling, the spectrum
        self.body = SignalsBodyView()
        self.body.setMinimumHeight(150)
        self.body.tapped.connect(self.hit)
        self.body.grip_taken.connect(self._on_grip_taken)
        self.body.grip_moved.connect(self._on_grip_moved)
        self.forces = FreeBodyView(name="The forces on the body")
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, the analyzer emptied.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.time_plot = plot("Acceleration", "m/s²", "Time", "s", height=120)
        self.time_plot.setToolTip(TIME_TIP)
        self.time_plot.setMouseEnabled(x=False, y=False)
        self.time_plot.enableAutoRange(x=False)
        self.time_y = SteadyRange(self.time_plot, "y")
        self.analog_item = pg.PlotDataItem()
        self.upper_item = pg.PlotDataItem()
        self.lower_item = pg.PlotDataItem()
        self.samples_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.blow_items = pg.PlotDataItem(pen=None, symbol="t1", symbolSize=10)
        for item in (self.analog_item, self.upper_item, self.lower_item, self.samples_item, self.blow_items):
            self.time_plot.addItem(item)
        decimate(self.time_plot)

        self.zoom = QtWidgets.QCheckBox("Close up: the last 64 samples")
        self.zoom.setToolTip(TIPS["zoom"])
        self.scale = QtWidgets.QComboBox()
        self.scale.addItems([s.value for s in SCALES])
        self.scale.setToolTip(TIPS["scale"])
        self.scale.setAccessibleName("Spectrum as")
        views = FlowLayout()
        views.add(self.zoom, QtWidgets.QLabel("Spectrum as:"), self.scale)

        self.spec_plot = plot("Amplitude", "m/s²", "Frequency", "Hz", log_y=True, height=170)
        self.spec_plot.setToolTip(SPECTRUM_TIP)
        self.spec_plot.setMouseEnabled(x=True, y=False)
        self.spec_legend = add_legend(self.spec_plot.getPlotItem(), offset=(-10, 10))
        self.band = pg.LinearRegionItem((0, 1), movable=False)
        self.band.setZValue(-10)
        for line in self.band.lines:
            line.setPen(pg.mkPen(None))
        self.spec_item = pg.PlotDataItem(name="the analyzer's average")
        self.truth_item = pg.PlotDataItem()
        self.noise_item = pg.PlotDataItem()
        self.tone_items = pg.PlotDataItem(pen=None, symbol="o", symbolSize=11)
        self.tone_items.setZValue(6)
        for item in (self.band, self.truth_item, self.noise_item, self.spec_item, self.tone_items):
            self.spec_plot.addItem(item)
        self.legend_shown: tuple[bool, ...] = ()
        self.spec_note = note_label()
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.body, 3)
        top.addWidget(self.forces, 2)
        cv.addLayout(top, 2)
        cv.addLayout(row)
        cv.addWidget(self.time_plot, 2)
        cv.addWidget(self.readout)
        cv.addLayout(views)
        cv.addWidget(self.spec_plot, 3)
        cv.addWidget(self.spec_note)

        # --- right: windows
        wins = QtWidgets.QWidget()
        wv = QtWidgets.QVBoxLayout(wins)
        self.kernel_plot = plot("Level", "dB", "Offset from the tone", "lines", height=200)
        self.kernel_plot.setToolTip(WINDOWS_TIP)
        self.kernel_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.kernel_plot.getPlotItem(), offset=(-10, 10))
        self.kernel_items = [pg.PlotDataItem(name=w.value) for w in WINDOWS]
        self.half_lines = [pg.InfiniteLine(angle=90, pos=p) for p in (-0.5, 0.5)]
        for item in (*self.half_lines, *self.kernel_items):
            self.kernel_plot.addItem(item)
        wv.addWidget(self.kernel_plot, 1)
        self.shape_plot = plot("w", None, "Sample / N", None, height=110)
        self.shape_plot.setMouseEnabled(x=False, y=False)
        self.shape_items = [pg.PlotDataItem() for _ in WINDOWS]
        for item in self.shape_items:
            self.shape_plot.addItem(item)
        wv.addWidget(self.shape_plot)
        self.window_note = note_label()
        wv.addWidget(self.window_note)

        # --- right: spectrogram
        sgram = QtWidgets.QWidget()
        sgv = QtWidgets.QVBoxLayout(sgram)
        self.sgram_plot = plot("Frequency", "Hz", "Time", "s", height=200)
        self.sgram_plot.setToolTip(SPECTROGRAM_TIP)
        self.sgram_plot.setMouseEnabled(x=False, y=False)
        self.sgram_image = pg.ImageItem(axisOrder="row-major")
        self.sgram_plot.addItem(self.sgram_image)
        sgv.addWidget(self.sgram_plot, 1)
        self.sgram_note = note_label()
        sgv.addWidget(self.sgram_note)

        # --- right: transducers
        sensors = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(sensors)
        sensor = Form("The accelerometer")
        self.sensor_mass = sensor.number("Its mass mₛ:", 0.0001, 10.0, 0.01, 4, " kg", TIPS["sensor_mass"])
        self.sensor_hz = sensor.number("Its fₙ:", 1.0, 1e6, 30000.0, 1, " Hz", TIPS["sensor_hz"])
        self.sensor_zeta = sensor.number("Its damping ζ:", 0.001, 2.0, 0.01, 3, "", TIPS["sensor_zeta"])
        sv.addWidget(sensor)
        self.ratio_plot = plot(
            "Reading / truth", None, "f / fₙ (the sensor's)", None, log_x=True, log_y=True, height=150
        )
        self.ratio_plot.setToolTip(SENSOR_TIP)
        self.ratio_plot.setMouseEnabled(x=False, y=False)
        add_legend(self.ratio_plot.getPlotItem(), offset=(10, 10))
        self.flat_band = pg.LinearRegionItem((np.log10(0.95), np.log10(1.05)), orientation="horizontal", movable=False)
        for line in self.flat_band.lines:
            line.setPen(pg.mkPen(None))
        self.acc_item = pg.PlotDataItem(name="accelerometer")
        self.seis_item = pg.PlotDataItem(name="seismometer")
        self.sensor_tones = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        for item in (self.flat_band, self.acc_item, self.seis_item, self.sensor_tones):
            self.ratio_plot.addItem(item)
        sv.addWidget(self.ratio_plot, 2)
        self.phase_plot = plot("Accelerometer's lag", "°", "f / fₙ (the sensor's)", None, log_x=True, height=100)
        self.phase_plot.setMouseEnabled(x=False, y=False)
        self.phase_item = pg.PlotDataItem()
        self.phase_plot.addItem(self.phase_item)
        self.phase_plot.setXLink(self.ratio_plot)
        sv.addWidget(self.phase_plot, 1)
        self.sensor_note = note_label()
        sv.addWidget(self.sensor_note)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(wins, "Windows")
        self.tabs.addTab(sgram, "Spectrogram")
        self.tabs.addTab(ColumnScroll(sensors), "Transducers")
        self.tabs.addTab(self.notes, "Theory")

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        b = self.bindings
        b.bind("drive", self.drive, choices=DRIVES)
        b.bind("block", self.block, choices=BLOCKS)
        b.bind("window", self.taper, choices=WINDOWS)
        b.bind("channel", self.channel, choices=CHANNELS)
        b.bind("scale", self.scale, choices=SCALES)
        for field, widget in (
            ("mass", self.mass),
            ("stiffness", self.stiffness),
            ("damping", self.damping),
            ("sensor_mass", self.sensor_mass),
            ("sensor_hz", self.sensor_hz),
            ("sensor_zeta", self.sensor_zeta),
            ("f1", self.f1),
            ("force1", self.force1),
            ("f2", self.f2),
            ("force2", self.force2),
            ("sweep", self.sweep),
            ("random", self.random),
            ("hammer", self.hammer),
            ("tip", self.tip),
            ("auto_hit", self.auto_hit),
            ("fs", self.fs),
            ("filtered", self.filtered),
            ("noise", self.noise),
            ("overlap", self.overlap),
            ("averages", self.averages),
            ("zoom", self.zoom),
            ("tab", self.tabs),
        ):
            b.bind(field, widget)
        b.write(OPENING)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Signals & spectra", self._tick, self._runs, self._sim_t)
        self._show_fields()
        self._show_system()
        self.apply_theme()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> SignalsState:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(OPENING)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(SignalsState("", "", **setup))

    def apply_trial(self, t: SignalsState) -> None:
        """A setup: the body, the force and the analyzer as it says, the run from rest (or the tones settled),
        then started if it says how (`start`)."""
        self.bindings.write(t)
        self.live = view.live(t)
        self._show_fields()
        self._show_system()
        self._stop()
        self.trials.show_note(t.note)
        self._handled_at = None
        if t.start is not None:
            self._run(True)
        self.redraw()

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        state = self.practice_state()
        if field in BODY_FIELDS:
            self._handled()
            view.configure(self.live, state)
            self._show_system()
            self._blocks = -1
        elif field in FORCE_FIELDS:
            self._handled()
            view.configure(self.live, state)
            self._show_fields()
            self._blocks = -1
        elif field in ANALYZER_FIELDS:
            self._handled()
            view.configure(self.live, state)
            self.acq_note.setText(view.acquisition_note(state))
            self.time_y.reset()
            self._blocks = -1
        self.redraw()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _show_fields(self) -> None:
        state = self.practice_state()
        tones, chirp = state.drive is Drive.TONES, state.drive is Drive.CHIRP
        shown = {
            self.f1: tones or chirp,
            self.force1: tones or chirp,
            self.f2: tones or chirp,
            self.force2: tones,
            self.sweep: chirp,
            self.random: state.drive is Drive.NOISE,
        }
        for widget, on in shown.items():
            widget.setVisible(on)
            self.force_box.label(widget).setVisible(on)
        self.force_box.label(self.f1).setText("From f₁:" if chirp else "f₁:")
        self.force_box.label(self.f2).setText("To f₂:" if chirp else "f₂:")
        self.acq_note.setText(view.acquisition_note(state))

    def _show_system(self) -> None:
        state = self.practice_state()
        self.body.set_values(state.mass, state.stiffness, state.damping)
        self.body.set_sensor(state.sensor_mass / state.mass)
        self.info.setText(view.info(state))

    def hit(self) -> None:
        """A blow from the hammer now; it sets the run going."""
        self._handled()
        self.live.hit()
        if not self.running:
            self._run(True)

    # ------------------------------------------------------------- the grips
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
            self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _stop(self) -> None:
        self.running = False
        self.run_button.rest()

    def _runs(self) -> bool:
        return self.running

    def _sim_t(self) -> float:
        return self.live.t

    def reset(self) -> None:
        """Back to rest at t = 0, the analyzer emptied, waiting."""
        self.live.reset()
        self.arrows.reset()
        self.time_y.reset()
        self._stop()
        self.redraw()

    def _tick(self, dt: float) -> None:
        self.live.advance(dt * float(self.speed.currentData()))
        if self._handled_at is not None and self.live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._draw_live()

    def step(self, duration: float) -> None:
        """Run on by `duration` s of simulated time at once (tests), drawing as the frames would."""
        end = self.live.t + duration
        while self.live.t < end - 1e-9:
            self.live.advance(min(0.5, end - self.live.t) + 1e-12)
        if self._handled_at is not None and self.live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._draw_live()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.body.apply_theme()
        self.forces.apply_theme()
        self.analog_item.setPen(pg.mkPen(c.grey, width=1))
        for item in (self.upper_item, self.lower_item):
            item.setPen(pg.mkPen(c.fit, width=1.2, style=QtCore.Qt.PenStyle.DashLine))
        self.samples_item.setPen(None if self._dots else pg.mkPen(c.mass[0], width=1.5))
        self.samples_item.setSymbolPen(pg.mkPen(c.mass[0], width=1))
        self.samples_item.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.blow_items.setSymbolPen(pg.mkPen(c.force))
        self.blow_items.setSymbolBrush(pg.mkBrush(c.force))
        self.band.setBrush(pg.mkBrush(*c.band_shade))
        self.spec_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.truth_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.noise_item.setPen(pg.mkPen(c.grey, width=1.5, style=QtCore.Qt.PenStyle.DotLine))
        self.tone_items.setSymbolPen(pg.mkPen(c.force, width=2))
        self.tone_items.setSymbolBrush(None)
        for items in (self.kernel_items, self.shape_items):
            for item, color in zip(items, (c.grey, c.mass[0], c.mode[3]), strict=True):
                item.setPen(pg.mkPen(color, width=1.5))
        for line in self.half_lines:
            line.setPen(pg.mkPen(c.faint, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.sgram_image.setLookupTable(
            pg.ColorMap(
                [0.0, 0.5, 1.0], [pg.mkColor(c.background), pg.mkColor(c.mode[1]), pg.mkColor(c.force)]
            ).getLookupTable(nPts=256)
        )
        self.flat_band.setBrush(pg.mkBrush(*c.band_shade))
        self.acc_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.seis_item.setPen(pg.mkPen(c.mass[1], width=2))
        self.sensor_tones.setSymbolPen(pg.mkPen(c.force, width=2))
        self.sensor_tones.setSymbolBrush(None)
        self.phase_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self._blocks = -1
        self._draw_live()
        self._draw_tab()

    def _draw_live(self) -> None:
        """What moves: the body and its forces, the block filling, the readout, and the spectrum (and the
        spectrogram) when a block has joined the average."""
        live, state = self.live, self.practice_state()
        self.body.fit(float(np.max(np.abs(live.trace.window(1.0)[1][:, 0]))) if live.trace.size else 0.0)
        self.body.show(float(live.x[0]))
        self.forces.show(view.free_body(live, self.arrows))
        since = live.t - live.blows[-1] if live.blows else np.inf
        self.body.show_blow(0.0 <= since < BLOW_SHOWN * float(self.speed.currentData()))
        self.clock.setText(f"t = {sig(live.t, 4)} s")

        tv = view.time_view(live, state)
        self.analog_item.setData(*tv.analog)
        self.samples_item.setData(*tv.samples)
        if tv.dots != self._dots:  # dots on the analog line, or (too many to see) a line through them
            self._dots = tv.dots
            self.samples_item.setSymbol("o" if tv.dots else None)
            self.samples_item.setPen(None if tv.dots else pg.mkPen(colors.mass[0], width=1.5))
        self.upper_item.setData(*tv.upper)
        self.lower_item.setData(*tv.lower)
        self.blow_items.setData(*tv.blows)
        self.time_plot.setXRange(*tv.span, padding=0.01)
        self.time_y.fit(-tv.peak, tv.peak)
        self.time_plot.setLabel("left", tv.label, units=tv.units)
        self.readout.setText(view.readout(live, state))
        if live.blocks != self._blocks:
            self._blocks = live.blocks
            self._draw_spectrum()
            if self.tabs.currentIndex() == view.TAB_SPECTROGRAM:
                self._draw_spectrogram()

    def _draw_spectrum(self) -> None:
        sv = view.spectrum_view(self.live, self.practice_state())
        self.spec_item.setData(*sv.spectrum)
        self.truth_item.setData(*sv.truth)
        self.noise_item.setData(*sv.noise)
        self.tone_items.setData(*sv.tones)
        self.band.setVisible(sv.band is not None)
        if sv.band is not None:
            self.band.setRegion(sv.band)
        self.spec_plot.setLabel("left", sv.label, units=sv.units)
        self.spec_plot.setXRange(0.0, sv.nyquist, padding=0)
        self.spec_plot.setYRange(*sv.y_range, padding=0)
        self._legend(bool(sv.truth.x.size), bool(sv.noise.x.size), bool(sv.tones.x.size))
        self.spec_note.setText(sv.note)

    def _legend(self, truth: bool, noise: bool, tones: bool) -> None:
        """List the truth, the noise's level and the true tones only when they're drawn."""
        shown = (truth, noise, tones)
        if shown == self.legend_shown:
            return
        self.legend_shown = shown
        for item in (self.truth_item, self.noise_item, self.tone_items):
            self.spec_legend.removeItem(item)
        if truth:
            self.spec_legend.addItem(self.truth_item, "the truth")
        if noise:
            self.spec_legend.addItem(self.noise_item, "the noise's expected level")
        if tones:
            self.spec_legend.addItem(self.tone_items, "the true tones")

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == view.TAB_WINDOWS:
            self._draw_windows()
        elif i == view.TAB_SPECTROGRAM:
            self._draw_spectrogram()
        elif i == view.TAB_SENSORS:
            self._draw_sensors()

    def _draw_windows(self) -> None:
        wv = view.windows_view(self.practice_state())
        for i, (item, shape) in enumerate(zip(self.kernel_items, self.shape_items, strict=True)):
            item.setData(*wv.kernels[i])
            shape.setData(*wv.shapes[i])
            for it in (item, shape):
                pen = pg.mkPen(it.opts["pen"])
                pen.setWidthF(2.5 if i == wv.current else 1.0)
                it.setPen(pen)
        self.kernel_plot.setXRange(-view.SPAN, view.SPAN, padding=0)
        self.kernel_plot.setYRange(-120.0, 5.0, padding=0)
        self.window_note.setText(wv.note)

    def _draw_spectrogram(self) -> None:
        sg = view.spectrogram_view(self.live, self.practice_state())
        if sg.image.size == 0:
            self.sgram_image.clear()
        else:
            self.sgram_image.setImage(sg.image, autoLevels=False, levels=(0.0, 1.0))
            self.sgram_image.setRect(QtCore.QRectF(*sg.rect))
            self.sgram_plot.setXRange(sg.rect[0], sg.rect[0] + sg.rect[2], padding=0)
        self.sgram_plot.setYRange(0.0, sg.nyquist, padding=0)
        self.sgram_note.setText(sg.note)

    def _draw_sensors(self) -> None:
        sv = view.sensor_view(self.practice_state())
        self.acc_item.setData(*sv.accelerometer)
        self.seis_item.setData(*sv.seismometer)
        self.phase_item.setData(*sv.lag)
        self.sensor_tones.setData(*sv.tones)
        self.ratio_plot.setXRange(-2.0, 2.0, padding=0)
        self.ratio_plot.setYRange(-2.0, 2.0, padding=0)
        self.phase_plot.setYRange(0.0, 180.0, padding=0.05)
        self.sensor_note.setText(sv.note)
