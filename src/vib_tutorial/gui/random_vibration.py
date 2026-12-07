"""Random vibration page (#478 Phase 4): the chain shaken at its base or by random forces, live, its response's
PSD, RMS and statistics built up as it runs against the exact ones.

The chain is the Simulation page's, followed when it changes there; on this page it's shaken as it runs
(`view_models/live_random.LiveRandom`): its base moves with a base input, a force's arrow shows it as it acts, and
m, k and c change as it runs, on the chain's handles and in the boxes, this page's copy only (Defaults puts the
chain it opened with back). Left: the chain's picked element, the input, the response watched, the analyzer, then
the Things to try (setups to go back to, started as a long-shaken chain would be; their predictions asked once the
reader has handled it). Center: the chain, the run's controls, the response as it runs with ±σ and ±3σ of the
exact RMS, and the RMS so far settling toward the exact one within its expected scatter. Right: the PSD (the
input's, Welch's estimate filling block by block against H G Hᴴ, the cumulative RMS beside Miles'), the
Statistics (the response's histogram and its peaks' against the Gaussian and Rice, its rates, moments and largest
peaks against Rice, Davenport and Vanmarcke), Miles (mode by mode) and the Theory.

What the page shows is `view_models/random_vibration.py`'s and `live_random.py`'s; its trials, problems, tips and
notes are `course/random_trials.py`'s (no Qt). The input, the response, the analyzer and the run's speed are bound
to the state (`RandomState`) by `bindings.Bindings`; the chain is read from the run, so Defaults round-trips.

Working on it: `tests/test_random_page.py` (the page live: the chain's handles, the live changes, the band's
edges dragged, the trials and Defaults), `test_live_random.py` (the Qt-free run), `test_view_models.py`,
`test_readiness.py`.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.modal import ModalResult
from ..core.model import ChainSystem
from ..core.random_vibration import Input, Quantity
from ..core.stepping import FRAME_BUDGET, Budget
from ..course.random_trials import (
    AMPLITUDE_TIP,
    CHAIN_TIP,
    CUMULATIVE_TIP,
    INPUT_TIP,
    NOTES_HTML,
    OPENING,
    PEAKS_TIP,
    PROBLEMS,
    PSD_TIP,
    RMS_TIP,
    TIME_TIP,
    TIPS,
    TRIALS,
)
from ..course.style import colors
from ..view_models import random_vibration as view
from ..view_models.grips import Grip
from ..view_models.random_vibration import (
    BLOCKS,
    INPUTS,
    PSD_UNITS,
    QUANTITIES,
    SPEEDS,
    STRETCHES,
    RandomState,
)
from ..view_models.text import fmt
from ..view_models.text import number as sig
from . import chain_page, coalesce
from .bindings import Bindings
from .drag import DragLine
from .frame_loop import FrameLoop
from .layouts import ColumnScroll, FitColumns, wrapped
from .lesson import Form, TrialBox, combo, note_label, plot, set_quietly, three_panes
from .live_label import LiveLabel
from .live_parts import run_row
from .notes_view import NotesBrowser
from .plots import SteadyRange, decimate
from .random_chain_view import RandomChainView
from .theming import add_legend, mute
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "RandomVibrationPage"]

DECADES_SHOWN = (3, 6)  # below the top of the input's PSD, and of the response's: their skirts fall far further
PLAYED_AFTER = 5.0  # s of run after the reader's first change: they've handled it, predictions on
PROBE_STEPS = 2000  # steps in a frame while a step's cost isn't known
STATISTICS_EVERY = 15  # frames between redraws of the Statistics tab while it runs (4 a second at 60 fps; by
# frames, not real time: a frame slower than the time apart redrew it every frame)
GRIPS = {
    "mass": Grip("mass", 0.001, 1e5, per=0.4),
    "stiffness": Grip("stiffness", 0.01, 1e9, per=0.3),
    "damping": Grip("damping", 0.0, 1e7, per=0.3, zero_below=0.002),
}
BAND_TIP = (
    "<p>An edge of the input's band. Drag it to narrow or widen the band: the boxes follow, and the counting "
    "starts again. Drag the top past the modes to see the mass line, or in round one mode to see Miles' equation "
    "overestimate.</p>"
)
MILES_TIP = (
    "<p>Each mode in the band as a single-degree-of-freedom system under the input at its frequency: its Q = 1/2ζ, "
    "and the RMS Miles' equation gives it. Their SRSS is the Miles estimate.</p>"
)


class RandomVibrationPage(QtWidgets.QWidget):
    """The chain's element, the input, the response and the analyzer on the left; the chain and its response in the
    center; the PSD, Statistics, Miles and Theory tabs on the right."""

    dof_requested = QtCore.Signal(int)
    edit_parameters = QtCore.Signal()
    system_requested = QtCore.Signal(object)

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self._handled_at: float | None = None
        self._grip_start = 0.0
        self._blocks = -1  # the run's block count when the PSD was last drawn
        self._stats_frames = 0  # frames since the Statistics tab was last drawn
        self._budget = Budget()
        self._loading = False
        self.bindings = Bindings(RandomState, self)
        start = view.resolve(OPENING, ChainSystem.uniform())
        self.live = view.live(replace(start, settled=False))

        # --- left: the chain's element, the input, the response, the analyzer, the Things to try
        chain = Form("The chain")
        self.dof = chain_page.dof_box(self)
        chain.add("Masses:", self.dof, chain_page.DOF_TIP)
        self.element = combo([], TIPS["element"])
        chain.add("Element:", self.element, TIPS["element"])
        self.element_m = chain.number("Its mass m:", GRIPS["mass"].low, GRIPS["mass"].high, 1.0, 3, " kg")
        self.element_k = chain.number("Its spring k:", GRIPS["stiffness"].low, GRIPS["stiffness"].high, 400, 1, " N/m")
        self.element_c = chain.number("Its damper c:", 0.0, GRIPS["damping"].high, 2.0, 3, " N·s/m")
        for box, tip in ((self.element_m, "element_m"), (self.element_k, "element_k"), (self.element_c, "element_c")):
            box.setToolTip(TIPS[tip])
            chain.label(box).setToolTip(TIPS[tip])
            box.valueChanged.connect(self._on_element_value)
        self.element.currentIndexChanged.connect(self._show_element)
        self.info = note_label()
        chain.row(self.info)

        source = Form("The input")
        self.kind = combo([i.value for i in INPUTS], TIPS["kind"])
        source.add("Input:", self.kind, TIPS["kind"])
        self.level = source.number("Level:", 1e-6, 1e6, 0.01, 4, " g²/Hz", TIPS["level"])
        self.f_lo = source.number("From:", 0.0, 1e5, 0.5, 2, " Hz", TIPS["band"])
        self.f_hi = source.number("To:", 0.01, 1e5, 10.0, 2, " Hz", TIPS["band"])
        self.mass = combo([], TIPS["mass"])
        source.add("On mass:", self.mass, TIPS["mass"])
        self.source_box = source

        response = Form("The response")
        self.quantity = combo([q.value for q in QUANTITIES], TIPS["quantity"])
        response.add("Watch:", self.quantity, TIPS["quantity"])
        self.index = combo([], TIPS["index"])
        response.add("Of:", self.index, TIPS["index"])
        self.block = combo([str(b) for b in BLOCKS], TIPS["block"])
        response.add("Welch's block:", self.block, TIPS["block"])
        self.analyzer = note_label()
        response.row(self.analyzer)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each started as a long-shaken chain would be. Once you've handled the "
            "chain, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (chain, source, response, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the chain, the run, the response, the RMS so far
        self.chain_view = RandomChainView()
        self.chain_view.setToolTip(CHAIN_TIP)
        self.chain_view.setMinimumHeight(130)
        self.chain_view.grip_taken.connect(self._on_grip_taken)
        self.chain_view.grip_moved.connect(self._on_grip_moved)
        self.chain_view.picked.connect(self._on_picked)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, SPEEDS)
        self.speed.setToolTip(
            "<p>Simulated seconds per second. A lightly damped mode needs minutes of run for fine lines: speed it "
            "up to watch the estimates settle.</p>"
        )
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to rest at t = 0, everything counted emptied.</p>")
        self.reset_button.clicked.connect(self.reset)

        self.time_plot = plot("Response", None, "Time (s)", None, height=120)  # no "ks" a long run
        self.time_plot.setToolTip(TIME_TIP)
        self.time_plot.setMouseEnabled(x=False, y=False)
        self.time_plot.enableAutoRange(x=False)
        self.time_y = SteadyRange(self.time_plot, "y")
        self.response_item = pg.PlotDataItem()
        self.sigma_items = [pg.InfiniteLine(angle=0, movable=False) for _ in range(4)]
        self.mark_items: list[pg.InfiniteLine] = []
        self.time_plot.addItem(self.response_item)
        for line in self.sigma_items:
            self.time_plot.addItem(line)
        decimate(self.time_plot)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        self.rms_plot = plot("RMS so far", None, "Time counted (s)", None, height=110)
        self.rms_plot.setToolTip(RMS_TIP)
        self.rms_plot.setMouseEnabled(x=False, y=False)
        self.rms_item = pg.PlotDataItem()
        self.exact_line = pg.InfiniteLine(angle=0, movable=False)
        self.upper_item = pg.PlotDataItem()
        self.lower_item = pg.PlotDataItem()
        for item in (self.upper_item, self.lower_item, self.exact_line, self.rms_item):
            self.rms_plot.addItem(item)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(self.chain_view, 3)
        cv.addLayout(row)
        cv.addWidget(self.time_plot, 3)
        cv.addWidget(self.readout)
        cv.addWidget(self.rms_plot, 2)

        # --- right: the PSD
        psd_tab = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(psd_tab)
        self.input_plot = plot("Input PSD", None, "Frequency", "Hz", log_x=True, log_y=True, height=90)
        self.input_plot.setToolTip(INPUT_TIP)
        self.input_plot.setMouseEnabled(x=False, y=False)
        self.input_item = pg.PlotDataItem()
        self.input_plot.addItem(self.input_item)
        self.band_lines = (
            DragLine(BAND_TIP, log=True, role="force"),
            DragLine(BAND_TIP, log=True, role="force"),
        )
        for line in self.band_lines:
            self.input_plot.addItem(line)
        self.band_lines[0].dragged.connect(self._on_lo_dragged)
        self.band_lines[1].dragged.connect(self._on_hi_dragged)
        self.band_lines[0].released.connect(self._on_band_released)
        self.band_lines[1].released.connect(self._on_band_released)
        self.psd_plot = plot("Response PSD", None, "Frequency", "Hz", log_x=True, log_y=True, height=170)
        self.psd_plot.setToolTip(PSD_TIP)
        self.psd_plot.setMouseEnabled(x=False, y=False)
        self.psd_legend = add_legend(self.psd_plot.getPlotItem(), offset=(-10, 10))
        self.exact_item = pg.PlotDataItem(name="exact, H G Hᴴ")
        self.estimate_item = pg.PlotDataItem(name="Welch's estimate so far")
        self.mode_lines: list[pg.InfiniteLine] = []
        for item in (self.exact_item, self.estimate_item):
            self.psd_plot.addItem(item)
        self.cumulative_plot = plot("Cumulative RMS", None, "Frequency", "Hz", log_x=True, height=120)
        self.cumulative_plot.setToolTip(CUMULATIVE_TIP)
        self.cumulative_plot.setMouseEnabled(x=False, y=False)
        self.cumulative_legend = add_legend(self.cumulative_plot.getPlotItem(), offset=(10, 10))
        self.cum_exact = pg.PlotDataItem(name="exact")
        self.cum_estimate = pg.PlotDataItem(name="estimated")
        self.miles_line = pg.InfiniteLine(angle=0, movable=False)
        for item in (self.cum_exact, self.cum_estimate):
            self.cumulative_plot.addItem(item)
        self.cumulative_plot.addItem(self.miles_line)
        decimate(self.psd_plot, self.cumulative_plot)
        for p in (self.psd_plot, self.cumulative_plot):
            p.setXLink(self.input_plot)
        self.psd_note = LiveLabel(wrap=True)  # rewritten every frame while the first block fills
        mute(self.psd_note)
        pv.addWidget(self.input_plot, 2)
        pv.addWidget(self.psd_plot, 4)
        pv.addWidget(self.cumulative_plot, 3)
        pv.addWidget(self.psd_note)

        # --- right: the statistics
        stats = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(stats)
        self.amplitude_plot = plot("Probability density", None, "Value / σ", None, height=120)
        self.amplitude_plot.setToolTip(AMPLITUDE_TIP)
        self.amplitude_plot.setMouseEnabled(x=False, y=False)
        self.amplitude_legend = add_legend(self.amplitude_plot.getPlotItem(), offset=(-10, 10))
        self.hist_item = pg.PlotDataItem(stepMode="center", name="the run")
        self.gauss_item = pg.PlotDataItem(name="Gaussian")
        self.peaks_plot = plot("Probability density", None, "Peak height / σ", None, height=120)
        self.peaks_plot.setToolTip(PEAKS_TIP)
        self.peaks_plot.setMouseEnabled(x=False, y=False)
        self.peaks_legend = add_legend(self.peaks_plot.getPlotItem(), offset=(-10, 10))
        self.peak_hist_item = pg.PlotDataItem(stepMode="center", name="the run's peaks")
        self.rice_item = pg.PlotDataItem(name="Rice")
        for plot_, items in (
            (self.amplitude_plot, (self.hist_item, self.gauss_item)),
            (self.peaks_plot, (self.peak_hist_item, self.rice_item)),
        ):
            for item in items:
                plot_.addItem(item)
        self.stats_table = QtWidgets.QTableWidget(0, 3)
        self.stats_table.setHorizontalHeaderLabels(["", "The run", "Gaussian, Rice"])
        self.stats_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats_table.verticalHeader().setVisible(False)
        FitColumns(self.stats_table)
        self.stretch = combo([fmt(s, "s") for s in STRETCHES], TIPS["stretch"])
        self.stretch.setAccessibleName("Largest value over")
        stretch_row = QtWidgets.QHBoxLayout()
        stretch_row.addWidget(QtWidgets.QLabel("Largest value over:"))
        stretch_row.addWidget(self.stretch, 1)
        self.largest = wrapped(muted=True)
        sv.addWidget(self.amplitude_plot, 2)
        sv.addWidget(self.peaks_plot, 2)
        sv.addWidget(self.stats_table, 2)
        sv.addLayout(stretch_row)
        sv.addWidget(self.largest)

        # --- right: Miles
        miles = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(miles)
        self.miles_table = QtWidgets.QTableWidget(0, 6)
        self.miles_table.setHorizontalHeaderLabels(["Mode", "fn", "ζ", "Q", "Input there", "Its RMS"])
        self.miles_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.miles_table.verticalHeader().setVisible(False)
        FitColumns(self.miles_table)
        self.miles_table.setToolTip(MILES_TIP)
        self.miles_note = wrapped(muted=True)
        mv.addWidget(self.miles_table, 1)
        mv.addWidget(self.miles_note)

        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(psd_tab, "PSD")
        self.tabs.addTab(ColumnScroll(stats), "Statistics")
        self.tabs.addTab(miles, "Miles")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(300, 700, 600))

        b = self.bindings
        b.bind("kind", self.kind, choices=INPUTS)
        b.bind("quantity", self.quantity, choices=QUANTITIES)
        b.bind("block", self.block, choices=BLOCKS)
        b.bind("stretch", self.stretch, choices=STRETCHES)
        b.bind("speed", self.speed, choices=SPEEDS)
        for field, widget in (
            ("level", self.level),
            ("f_lo", self.f_lo),
            ("f_hi", self.f_hi),
            ("mass", self.mass),
            ("index", self.index),
            ("tab", self.tabs),
        ):
            b.bind(field, widget)
        b.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Random vibration", self._tick, self._runs, self._sim_t)
        self._setup(start, ChainSystem.uniform(), start=False)
        self.apply_theme()

    # ------------------------------------------------------------- the chain
    @property
    def system(self) -> ChainSystem:
        return self.live.system

    def set_system(self, system: ChainSystem, result: ModalResult | None = None) -> None:
        """A chain from the window (the Simulation page's): the page set up for it, as the trial showing says (or
        as it opens), at rest."""
        chosen = self.trials.combo.chosen()
        self._setup(replace(TRIALS[chosen] if chosen is not None else OPENING, settled=False), system, start=False)

    # ------------------------------------------------------------- the state
    def practice_state(self) -> RandomState:
        """The chain and the page's settings, as a setup: what a practice spec checks, and Defaults puts back."""
        return replace(self.bindings.read(OPENING).with_system(self.live.system), settled=False)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def apply_trial(self, t: RandomState) -> None:
        """A Thing to try on the chain the page has: set up as it says, settled and started."""
        self._setup(t, self.live.system, start=t.settled)
        self.trials.show_note(t.note)

    def load_setup(self, setup: dict) -> None:
        """A practice problem's setup (or Defaults'): its chain through the window, then the settings; a problem's
        starts as a trial does."""
        self.trials.combo.unpick()
        t = RandomState("", "", **setup)
        system = t.chain()
        if system is not None:
            chain_page.hand_over(self, system)
        self._setup(t, system or self.live.system, start=t.settled)

    def _setup(self, t: RandomState, system: ChainSystem, start: bool) -> None:
        resolved = view.resolve(t, system)
        self._loading = True
        self._fill_lists(system.n)
        self.bindings.write(resolved)
        self._fill_lists(system.n)  # the response's list as its quantity says: a spring's or a mass's
        self.bindings.write(resolved)
        self._loading = False
        self.live = view.live(resolved)
        self._budget.forget()
        self._handled_at = None
        self.chain_view.set_masses(self.live.system.masses)
        chain_page.show_count(self.dof, system.n)
        self._show_fields()
        self._show_element()
        self._stop()
        if start:
            self._run(True)
        self.redraw()

    def _fill_lists(self, n: int) -> None:
        """The mass and spring lists for a chain of n."""
        spring = self.quantity.currentIndex() == QUANTITIES.index(Quantity.SPRING)
        for box, names in (
            (self.mass, [f"m{i + 1}" for i in range(n)]),
            (self.index, [f"k{i + 1}" if spring else f"m{i + 1}" for i in range(n)]),
            (self.element, [f"m{i + 1}, k{i + 1}, c{i + 1}" for i in range(n)]),
        ):
            if box.count() == n and box.itemText(0) == names[0]:
                continue
            current = box.currentIndex()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            box.setCurrentIndex(current if 0 <= current < n else n - 1)
            box.blockSignals(False)

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if self._loading:
            return
        state = self.practice_state()
        if field == "kind":  # another kind of input: its own level and, for a base, a band from above 0
            state = view.resolve(replace(state, level=None, f_lo=None), self.live.system)
            self._loading = True
            self.bindings.write(state)
            self._loading = False
        if field == "quantity":
            self._fill_lists(self.live.system.n)
            state = self.practice_state()
        if field in ("tab", "speed"):
            self._draw_tab()
            return
        try:
            view.configure(self.live, state)
        except ValueError:  # a band that can't be (its bottom over its top, a base's from 0): back as it was
            self._loading = True
            inp = self.live.input
            for box, value in ((self.f_lo, inp.f_lo), (self.f_hi, inp.f_hi), (self.level, inp.level)):
                set_quietly(box, value)
            self._loading = False
            return
        self._handled()
        self._show_fields()
        self.redraw()

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self.live.t

    def _show_fields(self) -> None:
        kind = INPUTS[self.kind.currentIndex()]
        self.mass.setVisible(kind is Input.FORCE_ONE)
        self.source_box.label(self.mass).setVisible(kind is Input.FORCE_ONE)
        self.level.setSuffix(" " + PSD_UNITS[kind])
        quantity = QUANTITIES[self.quantity.currentIndex()]
        self.chain_view.watch("spring" if quantity is Quantity.SPRING else "mass", self.index.currentIndex())
        self.info.setText(view.info(self.live))
        self.analyzer.setText(view.analyzer_note(self.live))

    # ------------------------------------------------------------- the chain's element
    def _element_boxes(self) -> dict[str, QtWidgets.QDoubleSpinBox]:
        return {"mass": self.element_m, "stiffness": self.element_k, "damping": self.element_c}

    def _show_element(self, *_: object) -> None:
        i = self.element.currentIndex()
        if i < 0:
            return
        s = self.live.system
        for box, value in zip(self._element_boxes().values(), (s.masses[i], s.stiffness[i], s.damping[i]), strict=True):
            set_quietly(box, float(value))

    def _on_element_value(self, *_: object) -> None:
        if self._loading:
            return
        i = self.element.currentIndex()
        s = self.live.system
        masses, springs, dampers = s.masses.copy(), s.stiffness.copy(), s.damping.copy()
        masses[i], springs[i], dampers[i] = self.element_m.value(), self.element_k.value(), self.element_c.value()
        self._change_chain(ChainSystem(masses, springs, dampers))

    def _change_chain(self, system: ChainSystem) -> None:
        """A live change of this page's chain (not the window's)."""
        self._handled()
        self.live.set_system(system)
        self._budget.forget()
        self.chain_view.set_masses(self.live.system.masses)
        self._show_fields()
        self.redraw()

    def _on_picked(self, i: int) -> None:
        self.element.setCurrentIndex(i)

    def _on_grip_taken(self, name: str, i: int) -> None:
        self.element.setCurrentIndex(i)
        self._grip_start = self._element_boxes()[name].value()

    def _on_grip_moved(self, name: str, i: int, distance: float) -> None:
        set_quietly(self._element_boxes()[name], GRIPS[name].dragged(self._grip_start, distance))
        self._on_element_value()

    # ------------------------------------------------------------- the band's edges
    def _on_lo_dragged(self, f: float) -> None:
        set_quietly(self.f_lo, min(f, 0.9 * self.f_hi.value()))
        self._place_band_lines()

    def _on_hi_dragged(self, f: float) -> None:
        set_quietly(self.f_hi, max(f, 1.1 * self.f_lo.value(), self.f_hi.minimum()))
        self._place_band_lines()

    def _on_band_released(self, _f: float) -> None:
        self._on_field("f_hi")

    def _place_band_lines(self) -> None:
        lo, hi = self.f_lo.value(), self.f_hi.value()
        lo_line, hi_line = self.band_lines
        lo_line.setVisible(lo > 0)
        if lo > 0:
            lo_line.set_value(lo)
        hi_line.set_value(hi)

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
        """Back to rest at t = 0, everything counted emptied, waiting."""
        self.live.reset()
        self._budget.forget()
        self.time_y.reset()
        self._stop()
        self.redraw()

    def _tick(self, dt: float) -> None:
        self.step(dt * SPEEDS[self.speed.currentIndex()], FRAME_BUDGET)

    def step(self, duration: float, budget: float | None = None) -> None:
        """Run on by `duration` s of simulated time and draw. With a `budget` (s of computing: the frame loop's),
        no more steps than it allows at the cost seen so far (a stiff chain at 100× runs slower than asked);
        None: all of it (tests)."""
        if budget is None:
            end = self.live.t + duration
            while self.live.t < end - 1e-9:
                self.live.advance(min(10.0, end - self.live.t) + 1e-12)
        else:
            most = max(1, int(self._budget.allows(PROBE_STEPS, budget)))
            began = time.perf_counter()
            steps = self.live.advance(duration, most)
            self._budget.spent(time.perf_counter() - began, steps)
        if budget is None:
            self._stats_frames = STATISTICS_EVERY  # a test's step: the tab showing drawn, however soon
        if self._handled_at is not None and self.live.t - self._handled_at >= PLAYED_AFTER:
            self.trials.set_played()
        self._draw_live()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.chain_view.apply_theme()
        self.response_item.setPen(pg.mkPen(c.mass[0], width=1))
        for i, line in enumerate(self.sigma_items):
            line.setPen(
                pg.mkPen(c.fit, width=1.2, style=QtCore.Qt.PenStyle.DashLine if i < 2 else QtCore.Qt.PenStyle.DotLine)
            )
        self.rms_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.exact_line.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        for item in (self.upper_item, self.lower_item):
            item.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.input_item.setPen(pg.mkPen(c.force, width=1.5))
        for line in self.band_lines:
            line.apply_theme()
        self.exact_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.estimate_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.cum_exact.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.cum_estimate.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.miles_line.setPen(pg.mkPen(c.mass[1], width=1.5, style=QtCore.Qt.PenStyle.DotLine))
        for line in self.mode_lines:
            line.setPen(pg.mkPen(c.faint, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.hist_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.peak_hist_item.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.gauss_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.rice_item.setPen(pg.mkPen(c.strong, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        for line in self.mark_items:
            line.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.redraw()

    @coalesce.coalesced
    def redraw(self) -> None:
        """Everything, at once (a setup, a change, a theme)."""
        self._blocks = self.live.blocks  # the tab showing drawn once, by `_draw_tab`, not by `_draw_live` too
        self._stats_frames = 0
        self.time_y.reset()
        self._place_band_lines()
        self._draw_live()
        self._draw_tab()

    def _draw_live(self) -> None:
        """What moves: the chain, the response, the RMS so far, and the tab showing when it has news."""
        live = self.live
        self._stats_frames += 1
        d = view.chain_view(live)
        self.chain_view.update_state(d.x, d.peak, d.force, d.target, d.force_scale, d.ground)
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        tv = view.time_view(live)
        self.response_item.setData(*tv.response)
        for line, k in zip(self.sigma_items, (1, -1, 3, -3), strict=True):
            line.setValue(k * tv.sigma)
        self._marks(tv.marks)
        self.time_plot.setXRange(*tv.span, padding=0.01)
        self.time_y.fit(-3.5 * tv.sigma, 3.5 * tv.sigma)
        self.time_plot.setLabel("left", tv.label, units=tv.units)
        rv = view.rms_view(live)
        self.rms_item.setData(*rv.run)
        self.upper_item.setData(*rv.upper)
        self.lower_item.setData(*rv.lower)
        self.exact_line.setValue(rv.exact)
        self.rms_plot.setXRange(*rv.span, padding=0.02)
        self.rms_plot.setYRange(0.0, 1.6 * rv.exact if rv.exact > 0 else 1.0, padding=0)
        self.rms_plot.setLabel("left", "RMS so far", units=view.output(self.practice_state()).unit())
        self.readout.setText(view.readout(live))
        tab = self.tabs.currentIndex()
        if tab == view.TAB_PSD and live.blocks != self._blocks:
            self._blocks = live.blocks
            self._draw_psd()
        elif tab == view.TAB_PSD and live.blocks == 0:  # the first block filling: its share (unchanged, not laid out)
            self.psd_note.setText(view.psd_view(live).note)
        elif tab == view.TAB_STATISTICS and self._stats_frames >= STATISTICS_EVERY:
            self._draw_statistics()

    def _marks(self, marks: tuple[float, ...]) -> None:
        while len(self.mark_items) < len(marks):
            line = pg.InfiniteLine(
                angle=90, movable=False, pen=pg.mkPen(colors.grey, style=QtCore.Qt.PenStyle.DashLine)
            )
            self.time_plot.addItem(line)
            self.mark_items.append(line)
        for line, t in zip(self.mark_items, marks, strict=False):
            line.setValue(t)
        for i, line in enumerate(self.mark_items):
            line.setVisible(i < len(marks))

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == view.TAB_PSD:
            self._blocks = self.live.blocks
            self._draw_psd()
        elif i == view.TAB_STATISTICS:
            self._draw_statistics()
        elif i == view.TAB_MILES:
            self._draw_miles()

    def _draw_psd(self) -> None:
        live = self.live
        iv = view.input_view(live)
        self.input_item.setData(*iv.psd)
        self.input_plot.setLabel("left", f"Input PSD ({iv.units})")  # units in the text: no SI prefix on g²/Hz
        top = float(np.max(iv.psd.y)) if iv.psd.y.size else 1.0
        self.input_plot.setYRange(np.log10(top) - DECADES_SHOWN[0], np.log10(top) + 0.5, padding=0)
        pv = view.psd_view(live)
        self.exact_item.setData(*pv.exact)
        self.estimate_item.setData(*pv.estimate)
        self.cum_exact.setData(*pv.cumulative_exact)
        self.cum_estimate.setData(*pv.cumulative_estimate)
        self.miles_line.setValue(pv.miles)
        while len(self.mode_lines) < len(pv.modes):
            line = pg.InfiniteLine(
                angle=90, movable=False, pen=pg.mkPen(colors.faint, style=QtCore.Qt.PenStyle.DotLine)
            )
            self.psd_plot.addItem(line)
            self.mode_lines.append(line)
        for i, line in enumerate(self.mode_lines):
            line.setVisible(i < len(pv.modes))
            if i < len(pv.modes):
                line.setValue(np.log10(pv.modes[i]))
        lo = max(pv.x_range[1] / 2000, (pv.exact.x[0] if pv.exact.x.size else pv.x_range[1] / 2000))
        self.input_plot.setXRange(np.log10(lo), np.log10(pv.x_range[1]), padding=0)
        self.psd_plot.setLabel("left", f"Response PSD ({pv.units})")
        peak = float(np.max(pv.exact.y)) if pv.exact.y.size else 1.0
        self.psd_plot.setYRange(np.log10(peak) - DECADES_SHOWN[1], np.log10(peak) + 0.5, padding=0)
        self.cumulative_plot.setLabel("left", "Cumulative RMS", units=view.output(self.practice_state()).unit())
        self.psd_note.setText(pv.note)

    def _draw_statistics(self) -> None:
        self._stats_frames = 0
        sv = view.statistics_view(self.live)
        self.hist_item.setData(sv.histogram.x, sv.histogram.y[:-1])
        self.gauss_item.setData(*sv.gaussian)
        self.peak_hist_item.setData(sv.peaks.x, sv.peaks.y[:-1])
        self.rice_item.setData(*sv.rice)
        self.amplitude_plot.setXRange(-4.5, 4.5, padding=0)
        self.peaks_plot.setXRange(-2.0, 4.5, padding=0)
        if self.stats_table.rowCount() != len(sv.rows):  # a label a cell, made once and written after
            self.stats_table.setRowCount(len(sv.rows))
            for r in range(len(sv.rows)):
                for c in range(3):
                    label = QtWidgets.QLabel()
                    label.setTextFormat(QtCore.Qt.TextFormat.RichText)
                    label.setContentsMargins(4, 0, 4, 0)
                    self.stats_table.setCellWidget(r, c, label)
        for r, row in enumerate(sv.rows):
            for c, text in enumerate(row):
                cell = self.stats_table.cellWidget(r, c)
                assert isinstance(cell, QtWidgets.QLabel), "made above"
                cell.setText(text)
        self.largest.setText(sv.largest)

    def _draw_miles(self) -> None:
        mv = view.miles_view(self.live)
        self.miles_table.setRowCount(len(mv.rows))
        for r, row in enumerate(mv.rows):
            for c, text in enumerate(row):
                self.miles_table.setItem(r, c, QtWidgets.QTableWidgetItem(text))
        self.miles_note.setText(mv.note)
