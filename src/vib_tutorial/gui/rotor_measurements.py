"""Rotor measurements page (#478 Phase 6, live): the Rotor builder's rotor run up through its critical speeds and
coasted down, measured as a machine is, by probes at its bearings and transducers on its pedestals, the force never
measured; then its criticals and their damping fitted from the 1X vectors.

Left: the system (a single mode, its natural frequency, damping and drive, the page's opening; or the Rotor builder's
rotor, whether it can be measured here, and a button to load one that can into the builder; a single mode hides
the probes' layout and distance, the shaft and the MAC tab, none of them its), how
it's measured (the top speed, the probes' layout and distance from their bearings, the ramps, the band filter,
the noise), the shaft's bow and runout, then the Things to try. Center: the rotor whirling in 3D (the builder's
`WhirlView`) beside the shown bearing end on (`EndView`: the probes, the orbit they read, the keyphasor mark, and
the heavy spot and the bow the probes never see; a probe clicked is checked), the run, the bearing's raw signals
with the keyphasor's pulses, and the readout. Right: above the tabs, what every tab shows (#705): a checkbox a
sensor, grouped by bearing and pedestal, each with its curves' color (`sensor_role`), and the tracker, the legs,
compensation and integration; then Bode & polar, Fit (its band dragged on its plot), MAC and the Theory. The
bearing drawn end on is the one last checked or clicked (`MeasureState.sensor`); no sensor can be left
unchecked.

The rotor (Rotor, not Single mode) is the Rotor builder's: the main window hands it over (`set_rotor`) when the page is built or shown, and
a trial's rotor goes back to the builder (`rotor_requested`). The model is `view_models/live_measurement
.LiveMeasurement`; each panel is `view_models/rotor_measurements.py`'s; the trials, problems and notes are
`course/rotor_measurements_trials.py`'s.

Working on it: `tests/test_rotor_measurements_page.py` drives it (a trial, a run through, the tabs, an
incompatible rotor, a live setting held to the next run).
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import identification as ident
from ..core import rotor_fits as rf
from ..core import rotor_measurements as rm
from ..core import rotor_swept_fit as sf
from ..core.rotor_builder import Rotor
from ..course.rotor_builder_trials import OPENING
from ..course.rotor_measurements_trials import NOTES_HTML as NOTES_HTML
from ..course.rotor_measurements_trials import PROBLEMS as PROBLEMS
from ..course.rotor_measurements_trials import SPLIT_TOP
from ..course.rotor_measurements_trials import TRIALS as TRIALS
from ..course.style import colors, role
from ..view_models import rotor_builder as builder_view
from ..view_models import rotor_measurements as view
from ..view_models.live_builder import MAX_STEP
from ..view_models.live_measurement import LiveMeasurement, Stage
from ..view_models.rotor_measurements import (
    PLAYBACK,
    RUN_FIELDS,
    TAB_BODE,
    TAB_FIT,
    TAB_MAC,
    Drive,
    Layout,
    Legs,
    MeasureState,
    System,
    Tracking,
)
from ..view_models.text import fixed
from ..view_models.text import number as sig
from . import coalesce, theming
from .bindings import Bindings
from .frame_loop import FrameLoop
from .layouts import ColumnScroll, FitColumns, FlowLayout, group
from .lesson import Form, LiveLabel, TrialBox, combo, note_label, plot, set_quietly, theory, three_panes
from .live_page import LivePage
from .live_parts import run_row
from .panels import spin
from .plots import decimate, thin
from .recompute import Recompute
from .rotor_builder_views import WhirlView
from .scrub import Scrub
from .theming import add_legend
from .transport import Transport

PRACTICE_SETUP = MeasureState

WAVE_SECONDS = 0.5
WAVE_POINTS = 2000
TEXT_EVERY = 6  # frames between the readout's rewrites
SOLID = QtCore.Qt.PenStyle.SolidLine
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
OPENING_STATE = MeasureState("", "", system=System.SINGLE)  # one mode first, the fundamentals
COMPATIBLE = (OPENING.rotor, SPLIT_TOP)  # what the button loads into the builder

TIPS = {
    "system": "<p><b>Single mode</b>: one mode on its own, its natural frequency and damping yours, to learn what a "
    "run does to a resonance before a real rotor's. <b>Rotor</b>: the Rotor builder's rotor, its modes and bearings "
    "as built there.</p>",
    "top": "<p>How fast the run goes before it coasts down. It starts at the Rotor builder's <i>Sweep to</i> "
    "({}), and follows it when that changes there; a Thing to try sets its own. Set it here to run this rotor "
    "higher or lower without changing the builder.</p>",
    "fn": "<p>The single mode's undamped natural frequency. The run goes to twice it and back.</p>",
    "zeta": "<p>The single mode's damping ratio, as a percentage of critical.</p>",
    "drive": "<p>What drives the single mode: its <b>unbalance</b>, a force growing with the speed squared, or a "
    "<b>constant force</b> turning with the shaft, the same size at every speed (as a bowed shaft's load). Each is "
    "sized for the same steady peak.</p>",
    "sensor": "<p>Check the sensors to plot and fit: the Bode, the polar plot and the Fit tab all use the checked "
    "ones, each in its own color. LSRF, LSCF and the swept fit fit them together, then each alone as a reference; "
    "half-power, the phase slope and the circle fit each one alone. The bearing last checked (or a probe clicked "
    "on the end view) is the one drawn end on, with its signals below. The MAC tab reads the checked ones too.</p>",
    "layout": "<p>Where the two probes at each bearing point: 45° either side of the top, as most machines have "
    "them, up and sideways, or angles of your own (set for the bearing shown).</p>",
    "angle": "<p>The probe's angle from the top, + to the right, seen from the rotor's far end (the shaft turning "
    "counterclockwise).</p>",
    "distance": "<p>How far the probes sit from their bearing along the shaft, inboard toward the span (negative: "
    "outboard). A bearing's journal hardly moves; a probe further in reads more of the shaft's bending.</p>",
    "accel": "<p>How fast the run goes up. The response takes time to build: fast, it never reaches its steady "
    "peak, and peaks late.</p>",
    "decel": "<p>How fast it coasts down from the top: the peaks come early.</p>",
    "settling": "<p>The band filter's settling time (to 98 % of a step), and beside it its band: how far from 1X it "
    "still passes half the power. The longer, the narrower its band and the less noise gets through, but the more "
    "it lags and clips a peak the speed sweeps through, and smooths away the ringing after it, which is real. Keep "
    "it shorter than the time the run takes to cross a critical's half-power band; the one-revolution DFT follows "
    "the shaft's own motion (the Theory: <i>Which tracker is right?</i>).</p>",
    "noise": "<p>Noise on the probes' signals, µm RMS (the pedestals' transducers get the same share).</p>",
    "bow": "<p>A bowed shaft: an arc between the bearings, this much at midspan. It pushes with the shaft's own "
    "stiffness at every speed, and the probes read it at slow roll.</p>",
    "bow_angle": "<p>The bow's high side, from the heavy spot, in the direction of rotation. At 180° the two oppose: "
    "the amplitude dips to a null before the critical.</p>",
    "runout": "<p>The shaft's surface out of round under the probes, read as motion though nothing moves: an "
    "error, not a force.</p>",
    "scratch": "<p>A spot of other material or a scratch under the probes: a blip in the signal once a turn.</p>",
    "tracking": "<p>How the 1X vector is taken: a DFT over each revolution, keyphasor to keyphasor; or a band "
    "filter, two first-order lags round 1X, read at each keyphasor pulse.</p>",
    "legs": "<p>Which legs to show and fit: the run-up, the coast-down or both.</p>",
    "compensate": "<p>Subtract each sensor's slow-roll vector, what it read before the run, from every vector: the "
    "bow's and the runout's reading taken off.</p>",
    "integrate": "<p>The pedestals' velocities divided by iΩ: their displacement, to set beside the probes'.</p>",
    "method": "<p>How the critical's speed and damping are worked out from the vectors in the band: half-power, "
    "the phase's slope, a circle fit on one sensor, LSRF or LSCF on one sensor or all, or the swept fit: each mode "
    "modeled as the run drove it, at its ramp, read by its tracker, from the modes LSCF or half-power found. LSRF is "
    "LSCF's model in powers of iΩ rather than of e<sup>iΩΔt</sup>: there to set beside it, its own diagram and picks; "
    "the swept fit starts from LSCF's.</p>",
    "forcing": "<p>What the swept fit says drives each mode: an unbalance, growing with Ω²; a bow, the same at every "
    "speed; or both. On a machine you don't know which: try each.</p>",
    "weight": "<p>The vectors as measured, or divided by Ω²: an unbalance's force grows with Ω², so over Ω² the "
    "response is a frequency response times a constant.</p>",
    "band": "<p>The speeds the fit uses: drag it on the plot, or type it. <i>Auto</i> (the top at 0): from "
    f"{sig(100 * view.BAND, 2)} % below the lowest peak the checked sensors measured to as far above the highest "
    "(a run-up peaks late, a coast-down early), shown in the note under the table.</p>",
}
BODE_TIP = (
    "<p>Each checked sensor, in its own color: its 1X amplitude and phase lag against the speed, run-up solid, "
    "coast-down dashed, the steady response dotted. The lag climbs through 90° at each critical.</p>"
)
POLAR_TIP = (
    "<p>The checked sensors' 1X vectors as a polar plot, seen from the far end as the end view is: the amplitude out "
    "from the center, the lag clockwise (against the rotation, the arrow) from each sensor's zero, which sits where "
    "the sensor is mounted. The rim counts the first sensor's lag. A point is where the high spot was as the "
    "keyphasor mark passed its pickup, so on a round orbit both probes' points land together. Each critical is a "
    "loop; slow roll sits near the center.</p>"
)
SLOPE_TIP = (
    "<p>What phase slope reads: each sensor's lag over the band, each leg (unwrapped, as it's fitted), the point "
    "where it climbs fastest (the dot) and its slope there, fitted over the span between the small dots. ζ = 1/(Ω_n "
    "dφ/dΩ), the slope in radians per rpm: the steeper, the lighter the damping.</p>"
)
CIRCLE_TIP = (
    "<p>What the circle fit reads: each sensor's vectors over the band on a polar plot (as on the Bode tab), the points "
    "near the peak it fitted (dots), the circle through them and its center, and the vector at its Ω_n (the large "
    "dot): there the speed along the circle runs fastest. ζ comes from how the angle about the center sweeps with "
    "speed either side.</p>"
)
FIT_TIP = (
    "<p>The checked sensors' 1X vectors over the whole run as the fit takes them: velocities integrated, slow roll "
    "taken off and divided by Ω² (what an unbalance's push grows with) as set, each leg's over the largest in the "
    "band; the fit's curve over the band; half-power's peak, its peak/√2 line and its half-power speeds. The swept fit draws the "
    "run it models, and dotted beside it the same modes held steady at its speed and ζ: what the ramp bent. Drag "
    "the shaded band, or its edges, to choose what's fitted; the boxes follow.</p>"
)
BAND_STEP = 10.0  # rpm: a dragged band's edges round to this
STAB_TIP = (
    "<p>LSCF (or LSRF) fits a model of every order from 1 up and finds its poles; each row is one order's. A physical mode's "
    "pole holds its frequency as the order grows, so it stacks into a column; a computational one wanders. A pole "
    "is stable in frequency within 1 % of one at the order below, and in damping too within 5 %. The table's "
    "<i>Stable over</i> says how many orders each mode used held its frequency over, and how many of them its "
    "damping too (●): the leg's reading, listed first, has the most ●, as a tester picks. Each leg's diagram is its "
    "own. Hover a pole for its speed and ζ; click one to pick it, again to drop it; <i>Clear picks</i> drops them "
    "all.</p>"
)
MAC_TIP = (
    "<p>How alike the measured 1X vectors at each speed are to each exact whirl mode at that speed, read at the "
    "checked sensors: 1 the same shape, 0 nothing alike; a curve a mode the run passes, solid up, dashed down. The "
    "dashed verticals: the speeds the fit found its shapes at, listed in the table below.</p>"
)
WAVE_TIP = (
    "<p>The shown bearing's raw signals: its probes in µm, its pedestal's velocity in mm/s, noise and all. The "
    "ticks are the keyphasor's pulses, one each revolution.</p>"
)
SHAFT = 0.4  # the end view's shaft disk, its radius over the orbit's reach
END_TIP = (
    "<p>The shown bearing seen end on from the rotor's far end, the shaft turning counterclockwise: its two probes, "
    "the orbit they read (runout and noise included), and the shaft as a disk where the orbit is now, far bigger "
    "than to scale. On its rim: the keyphasor notch, which passes the pickup on the housing (90°R) once a turn, the "
    "pulse each phase lag is counted from; in red what no sensor reads, the heavy spot (and the bow's high side, a "
    "triangle); and the high spot (hollow), the side of the shaft the 1X orbit throws out, nearest the probes when "
    "they read their peak. Below the critical the high spot follows the heavy spot; through it, it falls 90° "
    "behind; above it, it sits opposite. Shown only where the 1X stands clear of the noise.</p>"
)


STAB_LIFT = 0.35  # the coast-down's poles, this much of a row up, beside the run-up's
STAB_MARKS = {"new": ("o", 5, False), "frequency": ("t1", 8, False), "stable": ("o", 8, True)}  # symbol, size, filled
POLE_TEXT = {"new": "○", "frequency": "△", "stable": "●"}  # the pole table's cells, as the diagram marks them
POLE_FIXED = 4  # the pole table's columns before the orders': leg, speed, ζ, stable over
POLE_TIP = (
    "<p>Each row is a column of the diagram: poles stable in frequency, one an order. Click an order's cell to pick "
    "that pole, again to drop it; click the row's speed to pick the column's middle pole, as the fit would. Poles "
    "the fit used are shaded in its color, picks in yours.</p>"
)


def _pole_tip(x: float, y: float, data) -> str:
    leg, order, _, zeta, rpm = data
    return f"{leg}, order {order}: {sig(rpm, 4)} rpm, ζ {sig(100 * zeta, 3)} %"


def _stab_key(fitted: str, data: str) -> str:
    """What the diagram's markers mean, colored as they're drawn: `fitted` the sensors its fit is of, `data` the
    sensor whose run is drawn faint behind."""

    def span(color: str, text: str) -> str:
        return f'<span style="color:{color}">{text}</span>'

    up, down = role("mass.0"), role("mass.1")
    return (
        f"○ new · △ stable in frequency · ● stable in frequency and damping (each against the order below: within "
        f"{sig(100 * ident.STABLE_FREQ, 2)} % and {sig(100 * ident.STABLE_DAMPING, 2)} %) · "
        f"{span(colors.fit, '◯ used by the fit')} · {span(colors.force, '● picked by you')}. "
        f"{span(up, 'Run-up')}, {span(down, 'coast-down')} (a third of a row up); {data}'s run faint behind. "
        f"The diagram is the fit in the table's first rows ({fitted}). With nothing picked, the fit takes each column of "
        f"poles stable in frequency over {ident.AUTO_RUN} orders or more; a pick replaces that choice on its own leg."
    )


def _sentence(text: str) -> str:
    """`text` with its first letter capitalized, the rest kept ("LSRF fit", not "Lsrf fit")."""
    return text[:1].upper() + text[1:]


class PolarFrame:
    """A polar plot's frame on a plot with no axes (`view.PolarGrid`): faint rings and spokes, each ring's amplitude,
    the first sensor's lag round the rim, each sensor's zero (a stub in its color, named), and the rotation's arrow.
    Redrawn only when the frame changes."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        self.plot = plot
        self.web = pg.PlotDataItem(connect="finite")
        self.arrow = pg.PlotDataItem(connect="finite")
        self.zero_items: list[pg.PlotDataItem] = []
        self.texts: list[pg.TextItem] = []
        for item in (self.web, self.arrow):
            item.setZValue(-5)
            plot.addItem(item)
        self._shown: view.PolarGrid | None = None

    def apply_theme(self) -> None:
        self._shown = None  # recolored at the next show

    def _text(self, i: int) -> pg.TextItem:
        while len(self.texts) <= i:
            t = pg.TextItem(anchor=(0.5, 0.5))
            self.plot.addItem(t)
            self.texts.append(t)
        return self.texts[i]

    def show(self, grid: view.PolarGrid | None) -> None:
        if grid == self._shown:
            return
        self._shown = grid
        for t in self.texts:
            t.setText("")
        for z in self.zero_items:
            z.setData([], [])
        if grid is None:
            self.web.setData([], [])
            self.arrow.setData([], [])
            return
        c = colors
        R = grid.rings[-1]
        a = np.linspace(0.0, 2 * np.pi, 121)
        xs: list[float] = []
        ys: list[float] = []
        for r in grid.rings:
            xs += [*(r * np.sin(a)), math.nan]
            ys += [*(r * np.cos(a)), math.nan]
        for angle, _ in grid.ticks:  # a spoke at each lag label
            n = math.radians(angle)
            xs += [0.0, R * math.sin(n), math.nan]
            ys += [0.0, R * math.cos(n), math.nan]
        self.web.setData(xs, ys)
        self.web.setPen(pg.mkPen(c.faint, width=1))
        i = 0
        labeled = grid.rings[:-1] if len(grid.rings) > 2 else grid.rings  # the rim's would sit on the lag labels
        for r, label in zip(labeled, grid.ring_labels):  # each ring's amplitude, along a spoke between labels
            n = math.radians(grid.ticks[0][0] + 0.5 * view.POLAR_TICK) if grid.ticks else 0.0
            t = self._text(i)
            t.setText(label)
            t.setColor(c.muted)
            t.setAnchor((0.5, 0.5))
            t.setPos(r * math.sin(n), r * math.cos(n))
            i += 1
        for angle, label in grid.ticks:
            n = math.radians(angle)
            t = self._text(i)
            t.setText(label)
            t.setColor(c.muted)
            t.setAnchor((0.5, 0.5))
            t.setPos(1.13 * R * math.sin(n), 1.13 * R * math.cos(n))
            i += 1
        while len(self.zero_items) < len(grid.zeros):
            item = pg.PlotDataItem()
            self.plot.addItem(item)
            self.zero_items.append(item)
        for item, (angle, name, which) in zip(self.zero_items, grid.zeros):  # each sensor's zero, where it's mounted
            n = math.radians(angle)
            item.setData([R * math.sin(n), 1.05 * R * math.sin(n)], [R * math.cos(n), 1.05 * R * math.cos(n)])
            item.setPen(pg.mkPen(role(which), width=4))
            t = self._text(i)
            t.setText(name)
            t.setColor(role(which))
            t.setAnchor((0.5 - 0.5 * math.sin(n), 0.5 + 0.5 * math.cos(n)))
            t.setPos(1.24 * R * math.sin(n), 1.24 * R * math.cos(n))
            i += 1
        # the rotation: an arc low on the left, its head pointing the way the shaft turns
        ends = (250.0, 205.0) if grid.rotation > 0 else (205.0, 250.0)  # counterclockwise: the angle falls
        span = np.radians(np.linspace(*ends, 25))
        r = 1.3 * R
        ax, ay = list(r * np.sin(span)), list(r * np.cos(span))
        tip = np.array([ax[-1], ay[-1]])
        ahead = tip - np.array([ax[-3], ay[-3]])  # the way it travels at the tip
        ahead /= np.linalg.norm(ahead)
        side = np.array([-ahead[1], ahead[0]])
        h = 0.07 * R
        for sign in (1, -1):  # the head's two barbs
            p = tip - h * ahead + sign * 0.6 * h * side
            ax += [math.nan, float(tip[0]), float(p[0])]
            ay += [math.nan, float(tip[1]), float(p[1])]
        self.arrow.setData(ax, ay)
        self.arrow.setPen(pg.mkPen(c.muted, width=1.5))
        t = self._text(i)
        t.setText("Rotation")
        t.setColor(c.muted)
        t.setAnchor((1.0, 0.5))
        mid = math.radians(228.0)
        t.setPos(1.4 * R * math.sin(mid), 1.4 * R * math.cos(mid))
        reach = 1.5 * R
        self.plot.setRange(xRange=(-reach, reach), yRange=(-reach, reach), padding=0)


class EndView(pg.PlotWidget):
    """The bearing end on (see the module's docstring): drawn from `view_models.rotor_measurements.EndView`.
    `probe_clicked(i)` when the reader clicks the bearing's probe i (0 or 1)."""

    probe_clicked = QtCore.Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.scene().sigMouseClicked.connect(self._on_click)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.setAspectLocked(True)
        self.setMouseEnabled(x=False, y=False)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setAccessibleName("The bearing end on")
        self.setToolTip(END_TIP)
        self.housing = pg.PlotDataItem()
        self.orbit = pg.PlotDataItem()
        self.dot = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8)
        self.probes = [pg.PlotDataItem() for _ in range(2)]
        self.labels = [pg.TextItem(anchor=(0.5, 0.5)) for _ in range(2)]
        self.shaft = pg.PlotDataItem()  # the shaft, a disk where the orbit is now, turning
        self.mark = pg.PlotDataItem()  # the keyphasor notch on its rim
        self.heavy = pg.PlotDataItem(pen=None, symbol="o", symbolSize=10)
        self.bow = pg.PlotDataItem(pen=None, symbol="t", symbolSize=10)
        self.high = pg.PlotDataItem(pen=None, symbol="o", symbolSize=12)
        self.pickup = pg.PlotDataItem()  # the keyphasor's pickup, where the mark sends its pulse
        self.pickup_label = pg.TextItem("Keyphasor", anchor=(0.5, 0.0))  # under the pickup, clear of the housing
        items = (self.housing, self.orbit, self.shaft, self.mark, self.pickup, *self.probes, self.dot, self.high,
                 self.heavy, self.bow)  # fmt: skip
        for item in (*items, *self.labels, self.pickup_label):
            self.addItem(item)
        self.legend = add_legend(self.getPlotItem(), offset=(5, 5))
        self._title = ""
        self._bowed = False
        self._reach = 0.0
        self._probes: tuple[float, ...] = ()
        a = np.linspace(0.0, 2 * np.pi, 49)
        self._ring = (np.cos(a), np.sin(a))

    def apply_theme(self) -> None:
        c = colors
        self.housing.setPen(pg.mkPen(c.structure, width=2))
        self.orbit.setPen(pg.mkPen(c.mass[0], width=1.5))
        self.dot.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.dot.setSymbolPen(pg.mkPen(c.mass[0]))
        for p in self.probes:
            p.setPen(pg.mkPen(c.strong, width=4))
        for label in self.labels:
            label.setColor(c.strong)
        self.shaft.setPen(pg.mkPen(c.structure, width=2))
        self.mark.setPen(pg.mkPen(c.strong, width=4))
        self.pickup.setPen(pg.mkPen(c.muted, width=5))
        self.pickup_label.setColor(c.muted)
        for item in (self.heavy, self.bow):
            item.setSymbolBrush(pg.mkBrush(c.force))
            item.setSymbolPen(pg.mkPen(c.force))
        self.high.setSymbolBrush(pg.mkBrush(None))
        self.high.setSymbolPen(pg.mkPen(c.mass[0], width=2.5))
        self._keyed(self._bowed)
        self._reach = 0.0

    def _keyed(self, bowed: bool) -> None:
        """The legend's rows: the bow's only when there is one."""
        self._bowed = bowed
        self.legend.clear()
        rows = [(self.mark, "Keyphasor notch"), (self.heavy, "Heavy spot"), (self.high, "High spot (1X)")] + [
            (self.bow, "Bow, high side")] * bowed  # fmt: skip
        for item, name in rows:
            self.legend.addItem(item, name)

    def _on_click(self, event) -> None:
        """A click near a probe (its stem or its label) picks it."""
        if not self._probes or self._reach <= 0:
            return
        at = self.getPlotItem().vb.mapSceneToView(event.scenePos())
        R = self._reach
        for i, angle in enumerate(self._probes):
            n = np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
            for r in (1.4, 1.85):  # the stem's middle, the label
                if math.hypot(at.x() - r * R * n[0], at.y() - r * R * n[1]) < 0.3 * R:
                    self.probe_clicked.emit(i)
                    return

    def show(self, e: view.EndView | None) -> None:
        if e is None:
            for item in (self.orbit, self.dot, self.shaft, self.mark, self.heavy, self.bow, self.high, *self.probes):
                item.setData([], [])
            for label in self.labels:
                label.setText("")
            return
        r = e.reach
        if abs(r - self._reach) > 0.2 * self._reach or e.probes != self._probes:  # the frame: only when it grows
            self._reach, self._probes = r * 1.3 if r > self._reach else r, e.probes
            R = self._reach
            a = np.linspace(0, 2 * np.pi, 97)
            self.housing.setData(1.25 * R * np.cos(a), 1.25 * R * np.sin(a))
            for i, (item, label) in enumerate(zip(self.probes, self.labels)):
                if i < len(e.probes):
                    n = np.array([math.sin(math.radians(e.probes[i])), math.cos(math.radians(e.probes[i]))])
                    item.setData([1.25 * R * n[0], 1.6 * R * n[0]], [1.25 * R * n[1], 1.6 * R * n[1]])
                    label.setText(e.labels[i])
                    label.setPos(*(1.85 * R * n))
                else:
                    item.setData([], [])
                    label.setText("")
            k = np.array([math.sin(math.radians(view.KEYPHASOR)), math.cos(math.radians(view.KEYPHASOR))])
            self.pickup.setData([1.25 * R * k[0], 1.45 * R * k[0]], [1.25 * R * k[1], 1.45 * R * k[1]])
            self.pickup_label.setPos(*(1.66 * R * k - np.array([0.0, 0.08 * R])))
            self.setRange(xRange=(-2.1 * R, 2.1 * R), yRange=(-2.1 * R, 2.1 * R), padding=0)
        if e.title != self._title:
            self._title = e.title
            self.setTitle(e.title)
        if (e.bow is not None) != self._bowed:
            self._keyed(e.bow is not None)
        R = self._reach
        o = e.orbit
        self.orbit.setData(o[:, 0], o[:, 1]) if o.size else self.orbit.setData([], [])
        c = o[-1] if o.size else np.zeros(2)
        self.dot.setData([c[0]], [c[1]])

        rho = SHAFT * R  # the shaft drawn this big: its orbit, in µm, would be lost on a shaft to scale
        self.shaft.setData(c[0] + rho * self._ring[0], c[1] + rho * self._ring[1])

        def on_rim(item: pg.PlotDataItem, angle: float | None) -> None:
            if angle is None:
                item.setData([], [])
            else:
                item.setData([c[0] + rho * math.cos(angle)], [c[1] + rho * math.sin(angle)])

        cut = (math.cos(e.mark), math.sin(e.mark))  # the notch: a cut in from the rim
        self.mark.setData(
            [c[0] + 0.7 * rho * cut[0], c[0] + rho * cut[0]], [c[1] + 0.7 * rho * cut[1], c[1] + rho * cut[1]]
        )
        on_rim(self.heavy, e.heavy)
        on_rim(self.bow, e.bow)
        on_rim(self.high, e.high)


class RotorMeasurementsPage(QtWidgets.QWidget, LivePage):
    """How it's measured on the left, the rotor and its bearing in the center, the plots on the right."""

    STEP = 0.02
    SCRUB_SPAN = WAVE_SECONDS

    follows_chain = False  # MainWindow: this page follows the Rotor builder's rotor, not the chain
    follows_rotor = True
    rotor_requested = QtCore.Signal(object, float)  # a rotor (and its top speed) for the Rotor builder
    builder_requested = QtCore.Signal()  # the reader followed the link to the Rotor builder

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.rotor: Rotor = OPENING.rotor
        self.top: float = OPENING.top_rpm
        self._loaded: MeasureState = OPENING_STATE
        self._checked: tuple[int, ...] = OPENING_STATE.checked
        self._focus = OPENING_STATE.sensor
        self._angles: tuple[tuple[float, float], ...] = ()
        self.live: LiveMeasurement | None = None
        self.running = False
        self._handled_at: float | None = None
        self._frames = 0
        self._picks: list[view.Pick] = []
        self._keys = {style: pg.PlotDataItem() for style in (SOLID, DASH, DOT)}  # a legend's line-style rows
        self._sensor_keys: list[pg.PlotDataItem] = []  # the Bode legend's rows for the sensors' colors
        self._fit_keys: list[pg.PlotDataItem] = []  # the Fit legend's
        self._fit_row = pg.PlotDataItem()  # the Fit legend's row for the fit's curve
        self._steady_row = pg.PlotDataItem()  # and for the swept fit's steady one, dotted
        self._fit_shown: view.FitView | None = None  # the last fit drawn, kept while the worker makes the next
        self.fitter = Recompute(self._on_fitted, self, progress=self._on_step)  # the swept fit, off the GUI thread
        self._asked: tuple | None = None  # the key of the swept fit last asked of the worker
        self._step_text = ""  # what it's doing, for the run bar
        self.step_items: list[pg.PlotDataItem] = []  # the swept fit's running model, drawn while it searches
        self._legs_drawn: tuple = ()
        self._fit: view.FitView | None = None
        self.kept: list[view.KeptFit] = []  # fits kept to compare (#705 step 4): through new runs, until cleared
        self.kept_mac: dict[str, view.KeptMac] = {}  # MACs kept, one a probe layout, the same way
        self._mac_shown: view.MacView | None = None
        self._kept_mac_rows: list[pg.PlotDataItem] = []  # the MAC legend's row for each kept layout
        self.bindings = Bindings(MeasureState, self)

        # --- left: the rotor, how it's measured, the shaft, then the Things to try
        system = Form("System")
        self.system_form = system.form
        self.system = combo([m.value for m in System], TIPS["system"])
        system.add("Measure:", self.system, TIPS["system"])
        self.fn = system.number("Natural freq.:", 600.0, 12000.0, 3000.0, 0, " rpm", TIPS["fn"])
        self.zeta = system.number("Damping:", 0.2, 20.0, 2.0, 1, " %", TIPS["zeta"])
        self.drive = combo([m.value for m in Drive], TIPS["drive"])
        system.add("Drive:", self.drive, TIPS["drive"])
        rotor_box = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(rotor_box)
        rv.setContentsMargins(0, 0, 0, 0)
        self.rotor_note = note_label()
        self.load_button = QtWidgets.QPushButton("Load a rotor that can be measured")
        self.load_button.setToolTip(
            "<p>Load the Rotor builder's opening rotor into the builder, to use here as it is or change there.</p>"
        )
        self.load_button.clicked.connect(self.load_compatible)
        self.builder_link = note_label()  # where the rotor comes from, and changes (#705 note 1)
        self.builder_link.setText("The rotor is the <a href='#builder'>Rotor builder</a>'s: change it there.")
        self.builder_link.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.builder_link.linkActivated.connect(self._on_builder_link)
        rv.addWidget(self.builder_link)
        rv.addWidget(self.rotor_note)
        rv.addWidget(self.load_button)
        self.system_form.addRow(rotor_box)

        form = Form("Measurement")
        self.form = form.form
        self.layout_box = combo([m.value for m in Layout], TIPS["layout"])
        form.add("Probes:", self.layout_box, TIPS["layout"])
        self.angle_boxes = [form.number(f"Probe {i + 1}:", -180.0, 180.0, 0.0, 0, "°", TIPS["angle"]) for i in range(2)]
        self.distance = form.number("From bearing:", -500.0, 500.0, 40.0, 0, " mm", TIPS["distance"])
        self.top_box = form.number("Top speed:", 500.0, 60000.0, OPENING.top_rpm, 0, " rpm", "")
        self.accel = form.number("Run-up:", 10.0, 2000.0, 500.0, 0, " rpm/s", TIPS["accel"])
        self.decel = form.number("Coast-down:", 10.0, 2000.0, 250.0, 0, " rpm/s", TIPS["decel"])
        self.settling = spin(0.05, 10.0, 1.0, 2, " s")  # by the Tracker, shown with the band filter (#705 note 4)
        self.settling.setToolTip(TIPS["settling"])
        self.band_label = QtWidgets.QLabel()
        self.band_label.setToolTip(TIPS["settling"])
        theming.mute(self.band_label)
        self.noise = form.number("Noise:", 0.0, 20.0, 0.25, 2, " µm", TIPS["noise"])

        shaft = Form("The shaft")
        self.bow = shaft.number("Bow:", 0.0, 200.0, 0.0, 1, " µm", TIPS["bow"])
        self.bow_angle = shaft.number("Bow at:", -180.0, 180.0, 0.0, 0, "°", TIPS["bow_angle"])
        self.runout = shaft.number("Runout:", 0.0, 50.0, 0.0, 1, " µm", TIPS["runout"])
        self.scratch = shaft.number("Scratch:", 0.0, 50.0, 0.0, 1, " µm", TIPS["scratch"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to: the first three on a single mode, the rest each loading its rotor into the "
            "Rotor builder. Once you've run one, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(system)
        lv.addWidget(form)
        lv.addWidget(shaft)
        self.shaft_box = shaft
        lv.addWidget(self.trials)
        lv.addStretch(1)

        # --- center: the rotor and its bearing, the run, the waves, the readout
        self.whirl = WhirlView()
        self.whirl.setMinimumHeight(200)
        self.end = EndView()
        self.end.setMinimumHeight(200)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self, PLAYBACK)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to slow roll, the record cleared, held until started.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.waves = plot("Signal", None, "Time", "s", height=130)
        self.waves_empty = pg.TextItem("Start the run: the bearing's signals scroll here.", anchor=(0.5, 0.5))
        self.waves.addItem(self.waves_empty, ignoreBounds=True)
        self.waves_empty.setPos(0.5 * WAVE_SECONDS, 0.0)
        self._waves_unit = ""
        self.waves.setToolTip(WAVE_TIP)
        self.waves.setMouseEnabled(x=False, y=False)
        add_legend(self.waves.getPlotItem(), offset=(10, 10))
        self.wave_items: list[pg.PlotDataItem] = []
        self.ticks = pg.PlotDataItem(connect="pairs")
        self.waves.addItem(self.ticks)
        decimate(self.waves)
        self.scrub = Scrub(self.waves)
        self.scrub.scrubbed.connect(self._on_scrubbed)
        self.readout = LiveLabel(wrap=True)

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        pair = QtWidgets.QHBoxLayout()
        pair.addWidget(self.whirl, 3)
        pair.addWidget(self.end, 2)
        cv.addLayout(pair, 3)
        cv.addLayout(row)
        cv.addWidget(self.waves, 2)
        cv.addWidget(self.readout)

        # --- right: Bode & polar, Fit, MAC, Theory
        self.tracking = combo([m.value for m in Tracking], TIPS["tracking"])
        self.legs = combo([m.value for m in Legs], TIPS["legs"])
        self.compensate = QtWidgets.QCheckBox("Compensate slow roll")
        self.compensate.setToolTip(TIPS["compensate"])
        self.integrate = QtWidgets.QCheckBox("Integrate velocity")
        self.integrate.setToolTip(TIPS["integrate"])
        self.amp_plot = plot("1X amplitude", None, "Speed", "rpm", height=230)  # its legend takes room off the top
        self.lag_plot = plot("Phase lag", "°", "Speed", "rpm", height=120)
        self.lag_plot.setXLink(self.amp_plot)
        self._lag_cut = math.nan  # where the lag plot wraps (`view.lag_cut`)
        for p in (self.amp_plot, self.lag_plot):
            p.setToolTip(BODE_TIP)
            p.getAxis("left").enableAutoSIPrefix(False)
        add_legend(self.amp_plot.getPlotItem(), offset=(-10, 10))
        self.polar_plot = plot("", None, "", None, height=200)
        self.polar_plot.setAspectLocked(True)
        self.polar_plot.setToolTip(POLAR_TIP)
        self.polar_plot.showGrid(x=False, y=False)
        for side in ("left", "bottom"):
            self.polar_plot.hideAxis(side)
        self.polar_plot.setMouseEnabled(x=False, y=False)
        self.polar_plot.setAccessibleName("Polar plot of the checked sensors' 1X vectors")
        self.polar_frame = PolarFrame(self.polar_plot)
        self.bode_items: list[pg.PlotDataItem] = []
        self.lag_items: list[pg.PlotDataItem] = []
        self.polar_items: list[pg.PlotDataItem] = []
        self._polar_title = ""
        self.bode_note = note_label()
        bode_tab = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(bode_tab)
        bv.addWidget(self.amp_plot, 3)
        bv.addWidget(self.lag_plot, 2)
        bv.addWidget(self.polar_plot, 3)
        bv.addWidget(self.bode_note)

        self.method = combo([m.value for m in rf.Method], TIPS["method"])
        self.forcing = combo([f.value for f in sf.Forcing], TIPS["forcing"])
        self.weight = combo([m.value for m in rf.Weight], TIPS["weight"])
        self.band_lo = QtWidgets.QDoubleSpinBox()
        self.band_hi = QtWidgets.QDoubleSpinBox()
        for box in (self.band_lo, self.band_hi):
            box.setRange(0.0, 100000.0)
            box.setDecimals(0)
            box.setSingleStep(50.0)
            box.setSuffix(" rpm")
            box.setToolTip(TIPS["band"])
        self.band_hi.setSpecialValueText("Auto")  # its 0: the band round the run's peaks
        self.band_lo.setAccessibleName("Band from")
        self.band_hi.setAccessibleName("Band to")
        self.fit_plot = plot("1X (the band's largest 1)", None, "Speed", "rpm", height=240)
        self.fit_marks: list[pg.PlotDataItem] = []  # what half-power read
        self.slope_plot = plot("Phase lag", "°", "Speed", "rpm", height=170)  # what phase slope read
        self.slope_plot.setToolTip(SLOPE_TIP)
        self.slope_plot.getAxis("left").enableAutoSIPrefix(False)
        self.slope_items: list[pg.PlotDataItem] = []
        self.circle_plot = plot("", None, "", None, height=220)  # what the circle fit read
        self.circle_plot.setAspectLocked(True)
        self.circle_plot.showGrid(x=False, y=False)
        for side in ("left", "bottom"):
            self.circle_plot.hideAxis(side)
        self.circle_plot.setMouseEnabled(x=False, y=False)
        self.circle_plot.setToolTip(CIRCLE_TIP)
        self.circle_plot.setAccessibleName("The circle fit's polar plot")
        self.circle_frame = PolarFrame(self.circle_plot)
        self.circle_items: list[pg.PlotDataItem] = []
        self.slope_marks: list[pg.PlotDataItem] = []
        self.circle_marks: list[pg.PlotDataItem] = []
        self.slope_plot.hide()  # shown with the method that reads it
        self.circle_plot.hide()
        self.fit_plot.setToolTip(FIT_TIP)
        self.fit_plot.getAxis("left").enableAutoSIPrefix(False)
        self.fit_items: list[pg.PlotDataItem] = []
        add_legend(self.fit_plot.getPlotItem(), offset=(-10, 10))
        self.band_region = pg.LinearRegionItem(orientation="vertical", bounds=(0.0, 100000.0))
        self.band_region.setZValue(-10)  # under the curves
        self.band_region.setToolTip(FIT_TIP)
        self.band_region.sigRegionChangeFinished.connect(self._on_band_dragged)
        self.fit_plot.addItem(self.band_region, ignoreBounds=True)
        self.stab_plot = plot("Model order", None, "Speed", "rpm", height=170)
        self.stab_plot.setToolTip(STAB_TIP)
        self.stab_data = [pg.PlotDataItem() for _ in range(2)]  # each leg's data, faint, scaled to the orders
        self.stab_used = pg.ScatterPlotItem()  # a ring round each pole the fit used
        self.stab_points = pg.ScatterPlotItem(hoverable=True, hoverSize=12, tip=_pole_tip)
        self.stab_points.sigClicked.connect(self._on_pole)
        for item in (*self.stab_data, self.stab_used, self.stab_points):
            self.stab_plot.addItem(item)
        self.stab_key = note_label()  # what the markers mean, under the diagram
        self.pole_table = QtWidgets.QTableWidget(0, POLE_FIXED + rf.MAX_ORDER)
        self.pole_table.setHorizontalHeaderLabels(
            ["Leg", "Speed (rpm)", "ζ (%)", "Stable over", *[str(k) for k in range(1, rf.MAX_ORDER + 1)]]
        )
        self.pole_table.verticalHeader().setVisible(False)
        self.pole_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pole_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.pole_table.setAccessibleName("Columns of poles to pick from, a cell an order")
        self.pole_table.setToolTip(POLE_TIP)
        self.pole_table.setMinimumHeight(150)
        header = self.pole_table.horizontalHeader()
        for k in range(POLE_FIXED):
            header.setSectionResizeMode(k, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        for k in range(POLE_FIXED, POLE_FIXED + rf.MAX_ORDER):
            header.setSectionResizeMode(k, QtWidgets.QHeaderView.ResizeMode.Fixed)
            header.resizeSection(k, 26)
        self.pole_table.cellClicked.connect(self._on_pole_cell)
        self._pole_rows: list[view.PoleColumn] = []
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Sensors", "Leg", "Speed (rpm)", "ζ (%)", "Speed error", "ζ error", "Stable over"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAccessibleName("The fit against the exact critical")
        self.table.setMinimumHeight(110)
        FitColumns(self.table)
        self.fit_note = note_label()
        fit_tab = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(fit_tab)
        ftop = FlowLayout()
        self.forcing_group = group("Forcing:", self.forcing)
        self.keep_button = QtWidgets.QPushButton("Keep this fit")
        self.keep_button.setToolTip(
            "<p>Keep the fit as it stands, listed under the table with what it was measured and fitted with (hover a "
            "kept row): change the ramps, the tracker, the sensors, the method or the band, fit again, and compare. "
            "Kept fits stay through new runs, until cleared.</p>"
        )
        self.keep_button.clicked.connect(self.keep_fit)
        self.clear_kept = QtWidgets.QPushButton("Clear kept")
        self.clear_kept.setToolTip("<p>Drop the kept fits.</p>")
        self.clear_kept.clicked.connect(self.drop_kept)
        self.clear_picks = QtWidgets.QPushButton("Clear picks")
        self.clear_picks.setToolTip("<p>Drop the poles picked on the diagram: the fit chooses its own again.</p>")
        self.clear_picks.clicked.connect(self.drop_picks)
        ftop.add(group("Method:", self.method), self.forcing_group, group("Weight:", self.weight),
                 group("Band:", self.band_lo, "to", self.band_hi), self.keep_button, self.clear_kept,
                 self.clear_picks)  # fmt: skip
        fv.addLayout(ftop)
        fv.addWidget(self.fit_plot, 4)
        fv.addWidget(self.slope_plot, 2)
        fv.addWidget(self.circle_plot, 3)
        fv.addWidget(self.stab_plot, 2)
        fv.addWidget(self.stab_key)
        fv.addWidget(self.pole_table, 1)
        fv.addWidget(self.table, 2)  # kept fits scroll under the live one
        fv.addWidget(self.fit_note)

        self.mac_plot = plot("MAC", None, "Speed", "rpm", height=300)  # its legend takes room off the top
        self.mac_plot.setToolTip(MAC_TIP)
        self.mac_plot.getAxis("left").enableAutoSIPrefix(False)
        add_legend(self.mac_plot.getPlotItem(), offset=(-10, 10))
        self.mac_items: list[pg.PlotDataItem] = []
        self.mac_table = QtWidgets.QTableWidget(0, 1)
        self.mac_table.verticalHeader().setVisible(False)
        self.mac_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mac_table.setAccessibleName("The found shapes' MAC with each exact mode")
        self.mac_table.setMinimumHeight(80)
        FitColumns(self.mac_table)
        self.auto_table = QtWidgets.QTableWidget(0, 1)  # the exact modes' AutoMAC at the checked sensors (#705 14)
        self.auto_table.verticalHeader().setVisible(False)
        self.auto_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.auto_table.setAccessibleName("The exact modes' MAC with each other at the checked sensors")
        self.auto_table.setToolTip(
            "<p>The exact modes against each other, read at the checked sensors: how far these sensors tell the modes "
            "apart. Off the diagonal near 0, they can; near 1, two modes look alike to them, and a measured shape can't "
            "say which it is. More sensors, or placed where the modes differ, pull it down (Test planning, later, "
            "picks sensors this way).</p>"
        )
        self.auto_table.setMinimumHeight(80)
        FitColumns(self.auto_table)
        self.found_lines: list[pg.InfiniteLine] = []  # each found shape's speed on the chart
        self._mode_keys: list[pg.PlotDataItem] = []  # the MAC legend's row a mode
        self.mac_note = note_label()
        self.keep_mac_button = QtWidgets.QPushButton("Keep this MAC")
        self.keep_mac_button.setToolTip(
            "<p>Keep the MAC against the speed, drawn dotted under its probes' layout: change the probes, run again "
            "and set the two side by side. Try a pair at right angles, then a custom pair that isn't. One kept a "
            "layout; kept through new runs until cleared.</p>"
        )
        self.keep_mac_button.clicked.connect(self.keep_mac)
        self.clear_mac = QtWidgets.QPushButton("Clear kept")
        self.clear_mac.setToolTip("<p>Drop the kept MACs.</p>")
        self.clear_mac.clicked.connect(self.drop_kept_mac)
        mac_top = FlowLayout()
        mac_top.add(self.keep_mac_button, self.clear_mac)
        mac_tab = QtWidgets.QWidget()
        mv = QtWidgets.QVBoxLayout(mac_tab)
        mv.addLayout(mac_top)
        mv.addWidget(self.mac_plot, 3)
        mv.addWidget(self.mac_table, 1)
        mv.addWidget(self.auto_table, 1)
        mv.addWidget(self.mac_note)

        self.notes = theory(NOTES_HTML)
        for picker in (self.tracking, self.legs, self.method, self.forcing, self.weight):
            picker.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ColumnScroll(bode_tab), "Bode && polar")  # scrolls on a short screen, as the Fit tab
        self.tabs.addTab(ColumnScroll(fit_tab), "Fit")  # scrolls on a short screen, the plots kept their height
        self.tabs.addTab(ColumnScroll(mac_tab), "MAC")  # scrolls on a short screen, as the Fit tab
        self.tabs.addTab(self.notes, "Theory")

        # what every tab shows, above them: the sensors checked, then how the vectors are read
        self.sensor_boxes: list[QtWidgets.QCheckBox] = []
        self.sensor_pane = QtWidgets.QWidget()
        self.sensor_pane.setToolTip(TIPS["sensor"])
        pv = QtWidgets.QVBoxLayout(self.sensor_pane)
        pv.setContentsMargins(4, 4, 4, 0)
        self.sensor_flow = FlowLayout()
        pv.addLayout(self.sensor_flow)
        shown = FlowLayout()
        self.settling_group = group("Settling:", self.settling, self.band_label)
        shown.add(group("Tracker:", self.tracking), self.settling_group, group("Legs:", self.legs), self.compensate,
                  self.integrate)  # fmt: skip
        pv.addLayout(shown)
        right = QtWidgets.QWidget()
        rv2 = QtWidgets.QVBoxLayout(right)
        rv2.setContentsMargins(0, 0, 0, 0)
        rv2.addWidget(self.sensor_pane)
        rv2.addWidget(self.tabs, 1)
        three_panes(self, left, centre, right, sizes=(300, 650, 550))

        b = self.bindings
        b.bind("system", self.system, choices=tuple(System))
        b.bind("fn", self.fn)
        b.bind("zeta", self.zeta)
        b.bind("drive", self.drive, choices=tuple(Drive))
        b.bind("layout", self.layout_box, choices=tuple(Layout))
        b.bind("distance", self.distance)
        b.bind("accel", self.accel)
        b.bind("decel", self.decel)
        b.bind("settling", self.settling)
        b.bind("noise", self.noise)
        b.bind("bow", self.bow)
        b.bind("bow_angle", self.bow_angle)
        b.bind("runout", self.runout)
        b.bind("scratch", self.scratch)
        b.bind("tracking", self.tracking, choices=tuple(Tracking))
        b.bind("legs", self.legs, choices=tuple(Legs))
        b.bind("compensate", self.compensate)
        b.bind("integrate", self.integrate)
        b.bind("method", self.method, choices=tuple(rf.Method))
        b.bind("forcing", self.forcing, choices=tuple(sf.Forcing))
        b.bind("weight", self.weight, choices=tuple(rf.Weight))
        b.bind("band_lo", self.band_lo)
        b.bind("band_hi", self.band_hi)
        b.bind("playback", self.speed)
        b.bind("tab", self.tabs)
        b.changed.connect(self._on_field)
        for box in self.angle_boxes:
            box.valueChanged.connect(self._on_angle)
        self.top_box.valueChanged.connect(self._on_top)
        self.end.probe_clicked.connect(self._on_probe_clicked)
        self._builders_top = OPENING.top_rpm

        self.loop = FrameLoop(self, "Rotor measurements", self._tick, self._runs, self._sim_t)
        self._apply(OPENING_STATE)
        self.apply_theme()

    # ------------------------------------------------------------- the rotor
    def set_rotor(self, rotor: Rotor, top_rpm: float) -> None:
        """The Rotor builder's rotor and its top speed (MainWindow): a new one starts again, held at slow roll."""
        if (rotor, top_rpm) == (self.rotor, self._builders_top):
            return
        self.rotor, self.top, self._builders_top = rotor, top_rpm, top_rpm
        if self.system.currentIndex() == list(System).index(System.ROTOR):  # a single mode keeps its run
            self._reset_run()

    def load_compatible(self) -> None:
        """A rotor that can be measured, into the Rotor builder and here."""
        self._use(*COMPATIBLE)

    def _use(self, rotor: Rotor, top: float) -> None:
        self.rotor_requested.emit(rotor, top)
        self.set_rotor(rotor, top)

    # ------------------------------------------------------------- the state
    def practice_state(self) -> MeasureState:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        base = dataclasses.replace(
            self._loaded, name="", note="", predict=None, angles=self._angles, top_rpm=self.top,
            checked=self._checked, sensor=self._focus,
        )  # fmt: skip
        return self.bindings.read(base)

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(MeasureState("", "", **setup), run=False)

    def apply_trial(self, t: MeasureState, run: bool = True) -> None:
        """A setup: its rotor into the Rotor builder, its settings, and its run started."""
        self._apply(t)
        self.trials.show_note(t.note)
        if run and self.live is not None:
            self._run(True)

    @coalesce.coalesced
    def _apply(self, t: MeasureState) -> None:
        self._loaded = t.with_(name="", note="", predict=None)
        self._angles = t.angles
        self._checked, self._focus = t.checked, t.sensor
        if t.rotor is not None:
            self.rotor_requested.emit(t.rotor, t.top_rpm or self.top)
            self.rotor, self.top = t.rotor, t.top_rpm or self.top
        elif t.top_rpm is not None:
            self.top = t.top_rpm
        self._fill_sensors()
        self.bindings.write(t)
        self._picks = []
        self._handled_at = None
        self._reset_run()

    def _state(self) -> MeasureState:
        return self.practice_state()

    def _run_rotor(self) -> Rotor:
        """What's measured: the single mode, or the Rotor builder's rotor."""
        return view.run_rotor(self._state(), self.rotor)

    # ------------------------------------------------------------- what the reader changes
    def _on_field(self, field: str) -> None:
        if field in RUN_FIELDS:
            self._handled()
            self._reset_run()
            return
        if field in ("band_lo", "band_hi", "method", "forcing", "weight", "legs", "tracking"):
            self._picks = []
        self._fit = None
        self._draw_all()

    def _on_angle(self, _value: float) -> None:
        if self.live is None:
            return
        state = self._state()
        pairs = list(view.angles(state, self._run_rotor()))
        b = view.shown_bearing(self.live, state)
        pairs[b] = (self.angle_boxes[0].value(), self.angle_boxes[1].value())
        self._angles = tuple(pairs)
        self._handled()
        self._reset_run()

    def _on_top(self, value: float) -> None:
        """The run's top speed, the reader's: the run starts again, held."""
        self.top = value
        self._handled()
        self._reset_run()

    def _on_band_dragged(self, _region=None) -> None:
        """The band dragged on the Fit plot: its edges into the boxes, rounded, and the fit again."""
        lo, hi = (round(float(x) / BAND_STEP) * BAND_STEP for x in self.band_region.getRegion())
        if hi <= lo:
            return
        self.bindings.write(self._state().with_(band_lo=max(lo, 0.0), band_hi=hi))
        self._on_field("band_lo")

    def _handled(self) -> None:
        if self._handled_at is None:
            self._handled_at = self._run_t()

    def _fill_sensors(self) -> None:
        """A checkbox a sensor, grouped by bearing, each marked in its curve's color; rebuilt when the sensors
        change (another rotor, another probe layout)."""
        names = view.sensor_names(self._state(), self._run_rotor())
        if [b.accessibleName() for b in self.sensor_boxes] == names:
            self._tick_sensors()
            return
        while self.sensor_flow.count():
            item = self.sensor_flow.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        self.sensor_boxes = []
        n = len(names)
        self._checked = tuple(k for k in self._checked if k < n) or ((0,) if n else ())
        self._focus = self._focus if self._focus < n else (self._checked[0] if self._checked else 0)
        groups: dict[str, list[QtWidgets.QCheckBox]] = {}
        for name in names:
            where, _, what = name.rpartition(" ")
            box = QtWidgets.QCheckBox(what)
            box.setAccessibleName(name)
            box.setToolTip(TIPS["sensor"])
            box.toggled.connect(self._on_sensor_toggled)
            self.sensor_boxes.append(box)
            groups.setdefault(where, []).append(box)
        for where, boxes in groups.items():
            self.sensor_flow.add(group(f"{where}:", *boxes))
        self._tick_sensors()
        self._color_sensors()

    def _tick_sensors(self) -> None:
        for k, box in enumerate(self.sensor_boxes):
            set_quietly(box, k in self._checked)

    def _color_sensors(self) -> None:
        """Each sensor's checkbox marked with a swatch of its curves' color."""
        for k, box in enumerate(self.sensor_boxes):
            pix = QtGui.QPixmap(14, 14)
            pix.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(pix)
            painter.setPen(QtGui.QPen(QtGui.QColor(role(view.sensor_role(k))), 3))
            painter.drawLine(1, 7, 13, 7)
            painter.end()
            box.setIcon(QtGui.QIcon(pix))

    def _on_sensor_toggled(self, _on: bool) -> None:
        """A sensor checked or not: every tab's plots follow; the last one checked is drawn end on."""
        now = tuple(k for k, box in enumerate(self.sensor_boxes) if box.isChecked())
        if not now:  # never none: keep the last one
            self._tick_sensors()
            return
        added = [k for k in now if k not in self._checked]
        self._checked = now
        if added:
            self._focus = added[-1]
        elif self._focus not in now:
            self._focus = now[-1]
        self._picks = []
        self._fit = None
        self._show_angles()
        self._draw_all()

    def _on_probe_clicked(self, i: int) -> None:
        """A probe clicked on the end view: checked, and the one drawn."""
        if self.live is None:
            return
        probes = [k for k in view.bearing_sensors(self.live, view.shown_bearing(self.live, self._state()))
                  if self.live.sensors[k].kind is rm.Kind.PROBE]  # fmt: skip
        if i >= len(probes):
            return
        k = probes[i]
        if k in self._checked:
            self._focus = k
            self._draw_all()
            return
        self.sensor_boxes[k].setChecked(True)

    def _on_builder_link(self, _href: str) -> None:
        self.builder_requested.emit()

    def _show_system(self, state: MeasureState) -> None:
        """A single mode's own boxes, or the rotor's: a single mode has fixed probes, no bow or runout, one mode."""
        single = state.system is System.SINGLE
        self.builder_link.setVisible(not single)
        for box in (self.fn, self.zeta, self.drive):
            self.system_form.setRowVisible(box, single)
        for box in (self.top_box, self.layout_box, self.distance):  # a single mode runs to twice its critical
            self.form.setRowVisible(box, not single)
        self.shaft_box.setVisible(not single)
        self.integrate.setVisible(not single)  # no pedestals, no velocities
        if single and self.tabs.currentIndex() == TAB_MAC:
            self.tabs.setCurrentIndex(TAB_BODE)
        self.tabs.setTabVisible(TAB_MAC, not single)

    def _show_angles(self) -> None:
        single = self.system.currentIndex() == list(System).index(System.SINGLE)
        custom = not single and self.layout_box.currentIndex() == list(Layout).index(Layout.CUSTOM)
        for box in self.angle_boxes:
            self.form.setRowVisible(box, custom)
        if self.live is not None:
            b = view.shown_bearing(self.live, self._state())
            for box, a in zip(self.angle_boxes, self.live.setup.angles[b]):
                set_quietly(box, a)

    def _on_pole(self, _item, points, *_) -> None:
        if len(points) == 0:
            return
        data = points[0].data()
        if data is None:
            return
        self._toggle_pick((str(data[0]), int(data[1]), int(data[2])))

    def _on_pole_cell(self, row: int, column: int) -> None:
        """A click on the pole table: an order's cell picks that pole; the row's own cells, its middle pole."""
        if not 0 <= row < len(self._pole_rows):
            return
        col = self._pole_rows[row]
        if column < POLE_FIXED:
            self._toggle_pick((col.leg, *col.middle))
            return
        order = column - POLE_FIXED + 1
        here = [(o, i) for o, i, _ in col.cells if o == order]
        if here:  # two of one order: the one the column's middle pole would be, else the first
            self._toggle_pick((col.leg, *(col.middle if col.middle in here else here[0])))

    def _toggle_pick(self, key: view.Pick) -> None:
        if key in self._picks:
            self._picks.remove(key)
        else:
            self._picks.append(key)
        self._fit = None
        self._draw_tab()

    def drop_picks(self) -> None:
        """Every pick dropped: the fit chooses its own poles again."""
        self._picks = []
        self._fit = None
        self._draw_tab()

    # ------------------------------------------------------------- the run
    def _reset_run(self) -> None:
        """The run again from slow roll as the controls say, held until started."""
        self.running = False
        self.run_button.rest()
        self.scrub.hide()
        self._fill_sensors()
        state = self._state()
        rotor, top = view.run_rotor(state, self.rotor), view.run_top(state, self.top)
        set_quietly(self.top_box, self.top)
        tip = TIPS["top"].format(f"{sig(self._builders_top, 6)} rpm")
        self.top_box.setToolTip(tip)
        self.form.labelForField(self.top_box).setToolTip(tip)
        c = view.compatible(rotor, top)
        self.rotor_note.setText(view.compatibility_text(c))
        self.load_button.setVisible(not c.ok)
        self.live = view.live(state, rotor, top)
        self.run_button.setEnabled(self.live is not None)
        self.whirl.set_rotor(rotor)
        self._show_system(state)
        self._show_angles()
        self._fit = None
        self._legs_drawn = ()
        self._draw_all()
        self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _resumed(self) -> None:
        if self.live is not None and self.live.finished:  # done: Start runs it again
            self._reset_run()
            self.running = True
            self.run_button.set_running(True)

    def reset(self) -> None:
        self._reset_run()

    def _advance(self, duration: float) -> None:
        if self.live is None:
            return
        if not self.live.advance(duration) and not self.live.finished:
            self.live.advance(MAX_STEP)

    def _held(self) -> bool:
        return self.live is None or self.live.finished

    def _run_t(self) -> float:
        return float(self.live.t) if self.live is not None else 0.0

    def _sim_t(self) -> float:
        return self._run_t()

    def _show_scrub(self) -> None:
        if self.live is not None and self.live.raw.size > 1:
            end = float(self.live.t)
            self.scrub.show(end, max(0.0, end - self.SCRUB_SPAN))

    def frame_context(self) -> str:
        rpm = self.live.rpm if self.live is not None else 0.0
        focus = self.sensor_boxes[self._focus].accessibleName() if self._focus < len(self.sensor_boxes) else ""
        return f"{focus}, {sig(rpm, 4)} rpm"

    def _on_scrubbed(self, t: float) -> None:
        if self.live is None:
            return
        b = view.shown_bearing(self.live, self._state())
        self.end.show(view.end_view(self.live, b, t, self.SCRUB_SPAN))
        self.clock.setText(f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        fill = QtGui.QColor(colors.fit)
        fill.setAlphaF(0.12)
        self.band_region.setBrush(pg.mkBrush(fill))
        self.band_region.setHoverBrush(pg.mkBrush(fill.lighter(120)))
        for line in self.band_region.lines:
            line.setPen(pg.mkPen(colors.fit, width=2))
            line.setHoverPen(pg.mkPen(colors.fit, width=4))
        self.whirl.apply_theme()
        self.end.apply_theme()
        self.polar_frame.apply_theme()
        self.circle_frame.apply_theme()
        self._color_sensors()
        self.ticks.setPen(pg.mkPen(colors.muted, width=1))
        self._legs_drawn = ()
        self._fit = None
        self._draw_all()

    def _draw_all(self) -> None:
        self._draw_live(tab=False)
        self._draw_tab()

    def _draw_live(self, frame: bool = False, tab: bool = True) -> None:
        """What moves: the rotor, its bearing, the waves, the clock and the readout; the tab when a leg grew."""
        self._frames += 1
        run = self.live
        if run is not None and run.finished and self.running:
            self.running = False
            self.run_button.rest()
            self._show_scrub()
        self.whirl.show(builder_view.whirl_view(run))
        if run is None:
            self.end.show(None)
            self._draw_waves(None)
            self.clock.setText("t = 0 s")
            self.readout.setText("")
            return
        state = self._state()
        self.end.show(view.end_view(run, view.shown_bearing(run, state)))
        self._draw_waves(run)
        self.clock.setText(f"t = {sig(run.t, 4)} s")
        if not frame or self._frames % TEXT_EVERY == 0:
            self.readout.setText(view.readout(run, state))
        if tab and self._legs_now() != self._legs_drawn and (not frame or self._frames % TEXT_EVERY == 0):
            self._fit = None
            self._draw_tab()

    def _legs_now(self) -> tuple:
        run = self.live
        return tuple((g.stage, len(g.dft)) for g in run.legs) if run is not None else ()

    def _draw_marks(self, plot_: pg.PlotWidget, items: list[pg.PlotDataItem], marks: tuple[view.Mark, ...]) -> None:
        """A method's inputs (`view.Mark`): lines in the sensor's color, dashed on the coast-down, or dots."""
        self._pool(plot_, items, len(marks))
        for item, m in zip(items, marks):
            color = role(m.role)
            if m.dots:
                big = "the peak" in m.label or "steepest" in m.label or "Ω_n" in m.label
                item.setPen(None)
                item.setSymbol("+" if "center" in m.label else "o")
                item.setSymbolSize(10 if big else 4 if "points" in m.label else 6)
                item.setSymbolBrush(pg.mkBrush(color))
                item.setSymbolPen(pg.mkPen(color, width=1.5))
            else:
                item.setSymbol(None)
                item.setPen(pg.mkPen(color, width=2.5, style=DASH if m.dashed else SOLID))
            item.setData(m.x, m.y)

    def _draw_method(self, mv: view.MethodView | None) -> None:
        """Phase slope's lag plot, or the circle fit's polar plot: the one the method uses, the other hidden."""
        lag = mv is not None and mv.kind == "lag"
        circle = mv is not None and mv.kind == "polar"
        self.slope_plot.setVisible(lag)
        self.circle_plot.setVisible(circle)
        if lag:
            assert mv is not None
            self._pool(self.slope_plot, self.slope_items, len(mv.curves))
            for item, c in zip(self.slope_items, mv.curves):
                item.setPen(self._curve_pen(c))
                item.setData(c.rpm, c.values.real)
            self._draw_marks(self.slope_plot, self.slope_marks, mv.marks)
            self.slope_plot.enableAutoRange()
        if circle:
            assert mv is not None
            self._pool(self.circle_plot, self.circle_items, len(mv.curves))
            for item, c in zip(self.circle_items, mv.curves):
                item.setPen(self._curve_pen(c, 1.0))
                item.setData(c.values.real, c.values.imag)
            self._draw_marks(self.circle_plot, self.circle_marks, mv.marks)
            self.circle_frame.show(mv.grid)
            self.circle_plot.setTitle(mv.title)

    def _pool(self, plot_: pg.PlotWidget, items: list[pg.PlotDataItem], n: int) -> None:
        while len(items) < n:
            item = pg.PlotDataItem()
            plot_.addItem(item)
            items.append(item)
        for item in items[n:]:
            item.setData([], [])
            item.setVisible(False)
        for item in items[:n]:
            item.setVisible(True)

    def _draw_waves(self, run: LiveMeasurement | None) -> None:
        if run is None:
            self._pool(self.waves, self.wave_items, 0)
            self.ticks.setData([], [])
            return
        w = view.waves(run, view.shown_bearing(run, self._state()), WAVE_SECONDS)
        legend = self.waves.getPlotItem().legend
        if len(self.wave_items) != len(w.traces) or any(i.name() != t.label for i, t in zip(self.wave_items, w.traces)):
            for item in self.wave_items:
                self.waves.removeItem(item)
            self.wave_items = []
            for t in w.traces:
                item = pg.PlotDataItem(name=t.label)
                self.waves.addItem(item)
                self.wave_items.append(item)
            if legend is not None:
                legend.clear()
                for item in self.wave_items:
                    legend.addItem(item, item.name())
        self.waves_empty.setVisible(not w.t.size)
        self.waves_empty.setColor(colors.muted)
        unit = view.waves_unit(w)
        if unit != self._waves_unit:  # the probes in µm, a pedestal's velocity in mm/s: the axis says which
            self._waves_unit = unit
            self.waves.setLabel("left", unit)
        k = thin(w.t.size, WAVE_POINTS)
        low, high = 0.0, 0.0
        for item, t in zip(self.wave_items, w.traces):
            item.setPen(pg.mkPen(role(t.role), width=1))
            item.setData(w.t[k], t.values[k])
            if t.values.size:
                low, high = min(low, float(t.values.min())), max(high, float(t.values.max()))
        span = max(high - low, 1e-9)
        tx = np.repeat(w.ticks, 2)
        ty = np.tile([high + 0.05 * span, high + 0.15 * span], w.ticks.size)
        self.ticks.setData(tx, ty)
        end = max(float(w.t[-1]) if w.t.size else 0.0, WAVE_SECONDS)
        self.waves.setXRange(end - WAVE_SECONDS, end, padding=0)

    def _sync_tracker(self) -> None:
        """The settling time and its bandwidth, shown while the band filter tracks."""
        band = self.tracking.currentText() == Tracking.BAND.value
        if band != self.settling_group.isVisibleTo(self):
            self.settling_group.setVisible(band)
        text = view.band_text(self.settling.value())
        if text != self.band_label.text():
            self.band_label.setText(text)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        self._sync_tracker()
        if self.live is None:
            for p, items in ((self.amp_plot, self.bode_items), (self.lag_plot, self.lag_items),
                             (self.polar_plot, self.polar_items), (self.fit_plot, self.fit_items),
                             (self.mac_plot, self.mac_items)):  # fmt: skip
                self._pool(p, items, 0)
            self.stab_points.setData([])
            self.stab_used.setData([])
            for item in self.stab_data:
                item.setData([], [])
            self.table.setRowCount(0)
            self.mac_table.setRowCount(0)
            for note in (self.bode_note, self.fit_note, self.mac_note):
                note.setText("No run: the rotor can't be measured here.")
            return
        self._legs_drawn = self._legs_now()
        i = self.tabs.currentIndex()
        if i == TAB_BODE:
            self._draw_bode()
        elif i == TAB_FIT:
            self._draw_fit()
        elif i == TAB_MAC:
            self._draw_mac()

    def _curve_pen(self, c: view.Curve, width: float = 1.5) -> object:
        color = colors.muted if c.role == "muted" else colors.fit if c.role == "fit" else role(c.role)
        style = DOT if c.steady else DASH if c.dashed else SOLID
        return pg.mkPen(color, width=width, style=style)

    def _sensor_rows(self, legend: pg.LegendItem, sensors: tuple[int, ...], keys: list[pg.PlotDataItem]) -> None:
        """A legend's row for each sensor: its color, solid, and its name."""
        assert self.live is not None, "drawn with a run"
        while len(keys) < len(sensors):
            keys.append(pg.PlotDataItem())
        for k, key in zip(sensors, keys):
            key.setPen(pg.mkPen(role(view.sensor_role(k)), width=2))
            legend.addItem(key, self.live.sensors[k].label)

    def _style_key(self, legend: pg.LegendItem, rows: list[tuple[str, QtCore.Qt.PenStyle]]) -> None:
        """A legend's rows for what each line style means, in the muted color (the curves' rows give the colors)."""
        for name, style in rows:
            item = self._keys[style]
            item.setPen(pg.mkPen(colors.muted, width=1.5, style=style))
            legend.addItem(item, name)

    def _leg_rows(self, state: MeasureState, steady: bool = False) -> list[tuple[str, QtCore.Qt.PenStyle]]:
        shown = view.legs(state)
        rows = [(f"{stage.value}: {'dashed' if stage is Stage.DOWN else 'solid'}", DASH if stage is Stage.DOWN else SOLID)
                for stage in shown]  # fmt: skip
        return rows + ([("Steady: dotted", DOT)] if steady else [])

    def _draw_bode(self) -> None:
        assert self.live is not None, "drawn with a run"
        state = self._state()
        bv = view.bode(self.live, state)
        pv = view.polar(self.live, state)
        n = len(bv.curves)
        self._pool(self.amp_plot, self.bode_items, n)
        self._pool(self.lag_plot, self.lag_items, n)
        self._pool(self.polar_plot, self.polar_items, len(pv.curves))
        legend = self.amp_plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        cut = view.lag_cut([c.values for c in bv.curves])  # the wrap where no curve is
        for c, amp, lag in zip(bv.curves, self.bode_items, self.lag_items):
            pen = self._curve_pen(c)
            amp.setPen(pen)
            lag.setPen(pen)
            amp.setData(c.rpm, np.abs(c.values))
            lag.setData(c.rpm, view.lag(c.values, cut))
        if cut != self._lag_cut:
            self._lag_cut = cut
            ticks = [(v, sig(float(v % 360), 3)) for v in np.arange(math.ceil(cut / 90) * 90, cut + 361, 90)]
            self.lag_plot.getAxis("left").setTicks([ticks, []])
            self.lag_plot.setYRange(cut, cut + 360, padding=0.02)
        if legend is not None:
            self._sensor_rows(legend, tuple(view.checked(self.live, state)), self._sensor_keys)
        if legend is not None:
            self._style_key(legend, self._leg_rows(state, steady=True))
        for c, item in zip(pv.curves, self.polar_items):
            item.setPen(self._curve_pen(c))
            item.setData(c.values.real, c.values.imag)
        self.amp_plot.setLabel("left", "1X amplitude", units=bv.unit)
        self.polar_frame.show(pv.grid)
        title = f"{pv.label} ({pv.unit})" if pv.label == "1X" else f"{pv.label}, 1X ({pv.unit})"
        if title != self._polar_title:
            self._polar_title = title
            self.polar_plot.setTitle(title)
        self.amp_plot.setXRange(0.0, self.live.top, padding=0.02)
        self.bode_note.setText(bv.note)

    def _draw_fit(self) -> None:
        assert self.live is not None, "drawn with a run"
        state = self._state()
        self.forcing_group.setVisible(state.method is rf.Method.SWEPT)
        poles = state.method in (*rf.POLES, rf.Method.SWEPT)
        self.stab_plot.setVisible(poles)  # before a fit's ready, too
        self.stab_key.setVisible(poles)
        self.pole_table.setVisible(poles)
        self.clear_picks.setVisible(poles)
        self.clear_picks.setEnabled(bool(self._picks))
        fv = self._current_fit()
        if fv is None:
            self.fit_note.setText("Fitting…")
            self.keep_button.setEnabled(False)  # not the last fit under this setup's name
            return
        curves = (*fv.data, *fv.fits)
        self._pool(self.fit_plot, self.fit_items, len(curves))
        self._draw_marks(self.fit_plot, self.fit_marks, fv.marks)
        self._draw_method(fv.method)
        self.fit_plot.setLabel("left", view.fit_axis(state), units=None)
        legend = self.fit_plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        for item, c in zip(self.fit_items, curves):
            item.setPen(self._curve_pen(c, 2.5 if c.role == "fit" else 1.5))
            item.setData(c.rpm, np.abs(c.values))
            item.setVisible(True)
        if legend is not None:  # a row a sensor (its color), each leg's line, and the fit's
            self._sensor_rows(legend, fv.sensors, self._fit_keys)
            self._style_key(legend, self._leg_rows(state))
            if fv.fits:
                self._fit_row.setPen(pg.mkPen(colors.fit, width=2.5))
                legend.addItem(self._fit_row, _sentence(fv.fits[0].label.rpartition(", ")[2]))
            if any(c.steady for c in fv.fits):
                self._steady_row.setPen(pg.mkPen(colors.fit, width=2.5, style=DOT))
                legend.addItem(self._steady_row, view.STEADY_FIT.capitalize())
        self.band_region.blockSignals(True)
        self.band_region.setRegion(fv.band)
        self.band_region.blockSignals(False)
        self.fit_plot.setXRange(0.0, self.live.top, padding=0.02)  # the whole run, the band dragged over it
        tallest = max((float(np.nanmax(np.abs(c.values))) for c in fv.fits if c.steady), default=0.0)
        self.fit_plot.setYRange(0.0, max(1.25, 1.1 * tallest), padding=0)  # the band's largest is 1; a steady fit's
        # peak, above the run's, is the point: kept in
        self._draw_stabilization(fv)
        self._fill_pole_table(fv)
        self.stab_plot.setXRange(*fv.band, padding=0.02)
        self._fill_table(fv)
        names = [self.live.sensors[k].label for k in fv.sensors]
        on = names[0] if len(names) == 1 else f"{len(names)} sensors"
        self.fit_note.setText(
            f"{state.method.value} on {on}, {sig(fv.band[0], 4)} to {sig(fv.band[1], 4)} rpm. {fv.note}".strip()
        )

    def _fill_table(self, fv: view.FitView) -> None:
        """Each kept fit's rows at the top, muted, its setup in its tooltip (#705 note 8: under the live rows a kept
        fit seemed to do nothing), then the fit's own."""
        kept = [(k, row) for k in self.kept for row in k.rows]
        self.table.setRowCount(len(fv.rows) + len(kept))
        rows = [(k.label, row, k.setup) for k, row in kept] + [(row.who, row, "") for row in fv.rows]
        muted = QtGui.QBrush(QtGui.QColor(colors.muted))
        for r, (who, row, setup) in enumerate(rows):
            cells = (who, row.leg, sig(row.rpm, 4), sig(100 * row.zeta, 3), _share(row.rpm_error),
                     _share(row.zeta_error), _stable(row.orders, row.damped))  # fmt: skip
            for col, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if setup:
                    item.setToolTip(f"<p>{setup}</p>")
                    item.setForeground(muted)
                self.table.setItem(r, col, item)
        self.keep_button.setEnabled(any(math.isfinite(row.rpm) for row in fv.rows if row.leg != "Exact"))
        self.clear_kept.setEnabled(bool(self.kept))

    def keep_fit(self) -> None:
        """The fit shown, kept under the table to compare with the next ones."""
        if self.live is None or self._fit_shown is None:
            return
        k = view.keep(self.live, self._state(), self._fit_shown, len(self.kept) + 1)
        self.kept.append(k)
        self._fill_table(self._fit_shown)
        self.table.scrollToTop()
        self.fit_note.setText(view.kept_text(k))  # what keeping did, until the next fit's note

    def keep_mac(self) -> None:
        """The MAC shown, kept under its probes' layout (replacing that layout's last), drawn dotted."""
        if self._mac_shown is None or not self._mac_shown.curves:
            return
        k = view.keep_mac(self._mac_shown, self._state())
        if k.layout not in self.kept_mac and len(self.kept_mac) == len(KEPT_STYLES):
            self.kept_mac.pop(next(iter(self.kept_mac)))  # the oldest makes room
        self.kept_mac[k.layout] = k
        self._draw_mac()

    def drop_kept_mac(self) -> None:
        self.kept_mac = {}
        self._draw_mac()

    def drop_kept(self) -> None:
        self.kept = []
        if self._fit_shown is not None:
            self._fill_table(self._fit_shown)

    def _fit_key(self) -> tuple:
        """What a fit was made from: the state, the picks and how far the legs had got."""
        return (self._state(), tuple(self._picks), self._legs_now())

    def _current_fit(self) -> view.FitView | None:
        """The fit for the controls as they are: worked out here, or, the swept fit (a second or so), asked of the
        worker, the last one shown meanwhile (None: none yet)."""
        if self._fit is None and self.live is not None:
            state = self._state()
            data = view.fit_data(self.live, state)
            picks = self._picks or None
            if state.method is rf.Method.SWEPT:
                key = self._fit_key()
                if key != self._asked:  # asked once: a redraw meanwhile mustn't stop it and start it again
                    self._asked = key
                    self.fitter.request(partial(_keyed, key, view.fit_from, data, state, picks))
                return self._fit_shown
            self._fit = self._fit_shown = view.fit_from(data, state, picks)
        return self._fit

    def _on_step(self, step: object) -> None:
        """The swept fit's progress (#705 note 7): what it's doing, under the plot; its running model, on it."""
        if self.live is None or self._fit is not None or not isinstance(step, (sf.Step, view.SweptStart)):
            return
        self._step_text = view.step_text(step)
        self.fit_note.setText(self._step_text)
        if not isinstance(step, sf.Step) or not step.curves:
            return
        labels = [x.label for x in self.live.sensors]
        curves = view.step_curves(step, view.checked(self.live, self._state()), labels)
        self._pool(self.fit_plot, self.step_items, len(curves))
        for item, c in zip(self.step_items, curves):
            item.setPen(self._curve_pen(c, 2.5))
            item.setData(c.rpm, np.abs(c.values))
        if self._fit_shown is not None:  # the last fit's own curves aside while this one searches
            for item, c in zip(self.fit_items, (*self._fit_shown.data, *self._fit_shown.fits)):
                item.setVisible(c.role != "fit")
        legend = self.fit_plot.getPlotItem().legend
        if legend is not None:  # the fit's row names the running model, not the last fit's
            for row in (self._fit_row, self._steady_row):
                legend.removeItem(row)
            self._fit_row.setPen(pg.mkPen(colors.fit, width=2.5))
            legend.addItem(self._fit_row, "Modeled so far")

    def updating_text(self) -> str:
        """What the swept fit is doing, for the run bar while it works (`transport`)."""
        return self._step_text

    def _clear_steps(self) -> None:
        for item in self.step_items:
            item.setData([], [])

    def _on_fitted(self, result: tuple) -> None:
        key, fv = result
        self._asked = None  # answered: the next time the fit is needed, it's asked again
        self._step_text = ""
        if key != self._fit_key():  # the controls or the run moved on meanwhile: a newer request is coming
            return
        self._clear_steps()
        self._fit = self._fit_shown = fv
        if self.tabs.currentIndex() in (TAB_FIT, TAB_MAC):
            self._draw_tab()

    def _fill_pole_table(self, fv: view.FitView) -> None:
        """Each column of poles a row, each order a cell: its symbol in the leg's color, shaded where used or picked."""
        c = colors
        self._pole_rows = list(fv.pole_table)
        self.pole_table.setRowCount(len(self._pole_rows))
        used_bg, picked_bg = QtGui.QColor(c.fit), QtGui.QColor(c.force)
        used_bg.setAlpha(55)  # a tint over the table's own background, in either theme
        picked_bg.setAlpha(70)
        for r, col in enumerate(self._pole_rows):
            leg = QtGui.QBrush(QtGui.QColor(role("mass.0" if col.leg == Stage.UP.value else "mass.1")))
            fixed_cells = (col.leg, sig(col.rpm, 4), sig(100 * col.zeta, 3), _stable(col.orders, col.damped))
            for k, text in enumerate(fixed_cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setForeground(leg)
                if (col.leg, *col.middle) in self._picks:
                    item.setBackground(picked_bg)
                elif col.used:
                    item.setBackground(used_bg)
                self.pole_table.setItem(r, k, item)
            by_order: dict[int, list[tuple[int, str]]] = {}
            for o, i, status in col.cells:
                by_order.setdefault(o, []).append((i, status))
            used = {(p.order, p.index) for p in fv.stabilization if p.used and p.leg == col.leg}
            for o in range(1, rf.MAX_ORDER + 1):
                poles = by_order.get(o, [])
                item = QtWidgets.QTableWidgetItem("".join(POLE_TEXT[st] for _, st in poles))
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                item.setForeground(leg)
                if any((col.leg, o, i) in self._picks for i, _ in poles):
                    item.setBackground(picked_bg)
                elif any((o, i) in used for i, _ in poles):
                    item.setBackground(used_bg)
                if poles:
                    item.setToolTip(f"{col.leg}, order {o}: click to pick, again to drop")
                self.pole_table.setItem(r, POLE_FIXED + o - 1, item)

    def _draw_stabilization(self, fv: view.FitView) -> None:
        """Each leg's poles at every order (the coast-down's a third of a row up), marked by how stable, a ring
        round each the fit used, the reader's picks in the force color; each leg's data faint behind."""
        c = colors
        top = max((p.order for p in fv.stabilization), default=1)
        spots, rings = [], []
        for p in fv.stabilization:
            leg = role("mass.0" if p.leg == Stage.UP.value else "mass.1")
            y = p.order + (STAB_LIFT if p.leg == Stage.DOWN.value else 0.0)
            symbol, size, fill = STAB_MARKS[p.status]
            spot = dict(pos=(p.rpm, y), data=(*p.key, p.zeta, p.rpm), size=size, symbol=symbol, pen=pg.mkPen(leg),
                        brush=pg.mkBrush(leg) if fill else pg.mkBrush(None))  # fmt: skip
            if p.key in self._picks:
                spot.update(size=11, brush=pg.mkBrush(c.force), pen=pg.mkPen(c.force))
            spots.append(spot)
            if p.used:
                rings.append(dict(pos=(p.rpm, y), size=16, symbol="o", pen=pg.mkPen(c.fit, width=2), brush=None))
        self.stab_points.setData(spots)
        self.stab_used.setData(rings)
        for item, d in zip(self.stab_data, (*fv.data, None, None)):
            if d is None or not d.values.size:
                item.setData([], [])
                continue
            item.setPen(pg.mkPen(c.faint, width=1.5, style=DASH if d.dashed else SOLID))
            item.setData(d.rpm, np.abs(d.values) * top)  # the data's 1 at the top order
        fitted = next((r.who for r in fv.rows if r.who), "the sensors")
        data = fv.data[0].label.split(",")[0] if fv.data else "the first sensor"
        self.stab_key.setText(_stab_key(fitted, data))

    def _mode_key(self, i: int, c: view.Curve) -> pg.PlotDataItem:
        """The legend's row for mode i: its color, solid, whichever legs are drawn."""
        while len(self._mode_keys) <= i:
            self._mode_keys.append(pg.PlotDataItem())
        key = self._mode_keys[i]
        key.setPen(pg.mkPen(role(c.role), width=1.5))
        return key

    def _fill_auto(self, mv: view.MacView) -> None:
        """The modes' AutoMAC at the checked sensors: a row and a column a mode; hidden under two sensors."""
        auto = mv.auto
        self.auto_table.setVisible(auto is not None and len(mv.modes) > 1)
        if auto is None:
            return
        n = auto.shape[0]
        heads = [f"Mode {j + 1}" for j in range(n)]
        self.auto_table.setColumnCount(1 + n)
        self.auto_table.setHorizontalHeaderLabels(["Exact modes, at the checked sensors", *heads])
        self.auto_table.setRowCount(n)
        for i in range(n):
            self.auto_table.setItem(i, 0, QtWidgets.QTableWidgetItem(mv.modes[i]))
            for j in range(n):
                self.auto_table.setItem(i, 1 + j, _mac_cell(float(auto[i, j])))

    def _draw_mac(self) -> None:
        assert self.live is not None, "drawn with a run"
        state = self._state()
        fv = self._current_fit()
        mv = self._mac_shown = view.mac_view(
            self.live, state, fv.found if fv is not None else (), fv.found_names if fv is not None else ()
        )
        kept = [(style, c) for (style, k) in zip(KEPT_STYLES, self.kept_mac.values()) for c in k.curves]
        self._pool(self.mac_plot, self.mac_items, len(mv.curves) + len(kept))
        legend = self.mac_plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        listed: set[str] = set()
        for item, c in zip(self.mac_items, mv.curves):
            item.setPen(self._curve_pen(c))
            item.setData(c.rpm, c.values.real)
            mode = c.label.rsplit(",", 1)[0]
            if legend is not None and mode not in listed:  # each mode once, whichever legs are shown (#705 13)
                listed.add(mode)
                legend.addItem(self._mode_key(len(listed) - 1, c), mode)
        for item, (style, c) in zip(self.mac_items[len(mv.curves) :], kept):
            item.setPen(pg.mkPen(role(c.role), width=1.5, style=style))
            item.setData(c.rpm, c.values.real)
        if legend is not None:
            self._style_key(legend, self._leg_rows(state))
            while len(self._kept_mac_rows) < len(self.kept_mac):
                self._kept_mac_rows.append(pg.PlotDataItem())
            for row, style, name in zip(self._kept_mac_rows, KEPT_STYLES, self.kept_mac):
                row.setPen(pg.mkPen(colors.muted, width=1.5, style=style))
                legend.addItem(row, f"{name} (kept)")
        self.keep_mac_button.setEnabled(bool(mv.curves))
        self.clear_mac.setEnabled(bool(self.kept_mac))
        self.mac_plot.setYRange(0.0, 1.05, padding=0)
        self.mac_plot.setXRange(0.0, self.live.top, padding=0.02)
        while len(self.found_lines) < len(mv.found_at):
            line = pg.InfiniteLine(angle=90, movable=False)
            self.mac_plot.addItem(line)
            self.found_lines.append(line)
        for i, line in enumerate(self.found_lines):
            if i < len(mv.found_at):
                rpm, name = mv.found_at[i]
                line.setPen(pg.mkPen(colors.fit, width=1.5, style=DASH))
                line.setValue(rpm)
                line.setToolTip(name)
            line.setVisible(i < len(mv.found_at))
        self._fill_auto(mv)
        self.mac_table.setColumnCount(1 + len(mv.modes))
        self.mac_table.setHorizontalHeaderLabels(["Shape found", *[f"Mode {j + 1}" for j in range(len(mv.modes))]])
        self.mac_table.setRowCount(len(mv.shapes))
        for r, (name, macs) in enumerate(mv.shapes):
            self.mac_table.setItem(r, 0, QtWidgets.QTableWidgetItem(name))
            for j, m in enumerate(macs):
                self.mac_table.setItem(r, 1 + j, _mac_cell(float(m)))
        self.mac_note.setText(mv.note)


def _mac_cell(x: float) -> QtWidgets.QTableWidgetItem:
    item = QtWidgets.QTableWidgetItem(fixed(float(x), 2) if math.isfinite(x) else "–")
    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    return item


KEPT_STYLES = (DOT, QtCore.Qt.PenStyle.DashDotLine, QtCore.Qt.PenStyle.DashDotDotLine)  # a kept MAC's, by layout


def _keyed(key: tuple, job, *args) -> tuple:
    """A worker's job tagged with what it was made from."""
    return key, job(*args)


def _stable(orders: int, damped: int) -> str:
    """A mode's column in words: its orders, and its poles stable in damping too."""
    return "" if not orders else f"{orders} orders, {damped} ●"


def _share(x: float) -> str:
    return "–" if not math.isfinite(x) else f"{sig(100 * x, 2, plus=True)} %"
