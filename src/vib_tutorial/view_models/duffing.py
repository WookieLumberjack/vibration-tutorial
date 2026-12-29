"""Duffing & Mathieu's view model (#478): what the page draws and prints, from its state and its live run
(`native/app/src/duffing_page.rs` binds it; the run is `live_duffing.LiveDuffing`).

The page's state is a `DuffingTrial` (its trials, its problems' setups and Defaults share it): the mass on its spring
(m, k, k₃, c), what acts on it (free, a drive F or a pump μ, at f), a sweep, the theory shown or not, the tab. Each
panel has a function from it and what the run has measured:

- `response_view`: the amplitude against the frequency the reader builds: the points landed by dwelling (`Dwell`),
  a sweep's drive cycles by leg, a pluck's backbone, and behind *Show the theory* harmonic balance's curves
  (`response`: the drive's or the pump's, the backbone, the linear spring, the folds and their jumps).
- `phase_view`: the path in the phase plane, the Poincaré section (a dot a drive cycle, at one frequency), the
  harmonics' text.
- `chart_view`: the Ince–Strutt chart: the points pumped from rest (grew, or stayed), the pump now, and behind *Show
  the theory* Floquet's chart (`chart`) and harmonic balance's first tongue.
- `info`, `readout`: the texts.

Working on it: keep it free of Qt (see the package's docstring); `tests/test_duffing_view.py` checks the panels
against runs of the live model, and every trial's numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.duffing import (
    Cycle,
    Duffing,
    ResponseCurve,
    Sweep,
    amplitudes,
    floquet_growth,
    linear_response,
    measured_jump,
    parametric_amplitudes,
    parametric_curve,
    response_curve,
    tongue_hz,
)
from ..core.practice import Placement, Prediction
from .grips import Grip
from .live_duffing import DRIVE, FREE, PUMP, Backbone, Excitation, Harmonics, Landed, Params, PumpPoint, oscillator
from .plot import Curve
from .text import fmt, number
from .text import number as sig

TAB_RESPONSE, TAB_PHASE, TAB_CHART = range(3)
MODES = (FREE, DRIVE, PUMP)
MODE_NAMES = ("Free: pluck it", "Drive the mass", "Pump the spring")
SWEEPS = (Sweep.HOLD, Sweep.UP, Sweep.DOWN, Sweep.UP_DOWN, Sweep.DOWN_UP)
SWEEP_NAMES = ("Hold", "Up", "Down", "Up, then down", "Down, then up")
SWEEP_TIME = 120.0  # s a leg
SPANS = {FREE: (0.6, 1.9), DRIVE: (0.6, 1.9), PUMP: (1.5, 2.6)}  # the frequencies shown and swept, × f_n
CHART_RATIOS = np.linspace(0.3, 4.0, 186)  # Ω / ω_n across the Ince–Strutt chart
CHART_DEPTHS = np.linspace(0.0, 1.0, 61)  # μ up it
CHART_STEPS = 300  # RK4 steps per pump period for its Floquet multipliers
GROWTH_TOP = 0.15  # σ / ω_n where the chart's color saturates
JUMP_FLOOR = 0.05  # of the pumped curve's peak: a swing smaller than this is rest, to the jump detector
SECTION_POINTS = 4000  # Poincaré dots kept
PHASE_CYCLES = 3  # drive cycles of path in the phase plane (a free swing's: its natural periods)
GRIPS = {
    "mass": Grip("mass", 0.05, 50.0),
    "stiffness": Grip("stiffness", 10.0, 1e4),
    "damping": Grip("damping", 0.01, 100.0, zero_below=0.011),
}

# The response plot's legend entries, by key: the page maps each to its item.
LEGEND = {
    "points": "Landed by dwelling",
    "earlier": "Before a change",
    "up": "Sweeping up",
    "down": "Sweeping down",
    "bone": "A free swing's cycles",
    "stable": "Harmonic balance",
    "unstable": "… unstable",
    "backbone": "Backbone",
    "linear": "Linear spring (k₃ = 0)",
}


@dataclass(frozen=True)
class DuffingTrial:
    """The page's settings, as a trial sets them (see the module); a trial also starts the run its way: a sweep
    (`sweep`), a pluck from `pluck_mm`, or a hand putting the mass on harmonic balance's upper branch (`upper`)."""

    name: str
    note: str
    mode: str = DRIVE
    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 1.0
    cubic: float = 1e5
    force: float = 2.0
    pump: float = 0.3
    freq_hz: float = 3.0
    sweep: Sweep = Sweep.HOLD
    pluck_mm: float = 0.0
    upper: bool = False
    theory: bool = False
    tab: int = TAB_RESPONSE
    predict: Prediction | Placement | None = None

    def params(self) -> Params:
        return Params(self.mass, self.stiffness, self.damping, self.cubic)

    def excitation(self) -> Excitation:
        return Excitation(self.mode, self.force, self.pump, self.freq_hz)

    def oscillator(self) -> Duffing:
        """`core/duffing.Duffing` as it runs: the force only when driven, the pump only when pumped."""
        return oscillator(self.params(), self.excitation())


def sig3(value: float) -> str:
    """Three significant figures, trailing zeros kept as the notes print them: 24.0, 8.80, 5.23, 112."""
    return number(value, 3, zeros=True)


def fmt_length(a: float) -> str:
    """A length in mm below a meter, in km from one, else in m (three significant figures, zeros kept)."""
    return fmt(a, "m", largest="k", smallest="m", zeros=True)


def natural_hz(p: Params) -> float:
    """The small swing's natural frequency (Hz); with no linear spring, the backbone's at 10 mm."""
    return p.natural_hz if p.stiffness > 0 else float(Duffing(p.mass, 0.0, p.damping, p.cubic).backbone_hz(0.01))


def span(state: DuffingTrial, freq_hz: float | None = None) -> tuple[float, float]:
    """The frequencies shown and swept: `SPANS` × the natural frequency, widened to take in `freq_hz`."""
    fn = natural_hz(state.params())
    lo, hi = (r * fn for r in SPANS[state.mode])
    f = state.freq_hz if freq_hz is None else freq_hz
    return min(lo, 0.95 * f), max(hi, 1.05 * f)


def info(state: DuffingTrial) -> str:
    """The oscillator's line under its boxes: f_n and ζ, and the escape amplitude or the cubic's share at the peak."""
    osc = state.oscillator()
    parts = []
    if osc.stiffness > 0:
        parts.append(f"Small swings: f<sub>n</sub> = {sig(osc.natural_hz)} Hz, ζ = {sig(100 * osc.zeta, 2)} %.")
    else:
        parts.append("No linear spring: the frequency depends on the swing alone.")
    if osc.cubic < 0:
        parts.append(f"Escape amplitude {fmt_length(osc.escape)}.")
    elif osc.cubic > 0 and osc.stiffness > 0 and state.mode == DRIVE:
        tip = response_curve(osc, 3 * osc.natural_hz, points=300).tip
        if 0 < tip < math.inf:
            share = 0.75 * osc.cubic * tip**2 / osc.stiffness
            parts.append(f"At the peak ({fmt_length(tip)}) the cubic adds {sig(100 * share)} % to the stiffness.")
    return " ".join(parts)


# ------------------------------------------------------------------ the response plot


@dataclass(frozen=True)
class Response:
    """Harmonic balance's curves for the oscillator as it runs."""

    curve: ResponseCurve  # the drive's, or the pump's half harmonic
    stable: Curve  # pieces joined by NaN gaps
    unstable: Curve
    linear: Curve  # driven only
    backbone: Curve  # at twice its frequency when pumped
    jumps: Curve  # pairs: each fold's drop or jump
    y_top: float


def _joined(parts: list[tuple[np.ndarray, np.ndarray]]) -> Curve:
    if not parts:
        return Curve.empty()
    return Curve(
        np.concatenate([np.append(p[0], np.nan) for p in parts]),
        np.concatenate([np.append(p[1], np.nan) for p in parts]),
    )


def response(osc: Duffing, x_span: tuple[float, float], pumped: bool) -> Response:
    """Harmonic balance over `x_span`: the drive's curve, or (`pumped`) the pump's half-harmonic swing."""
    lo, hi = x_span
    curve = parametric_curve(osc, hi) if pumped else response_curve(osc, hi)
    pieces: dict[bool, list[tuple[np.ndarray, np.ndarray]]] = {True: [], False: []}
    top = 0.0
    for f, a, ok in curve.pieces:
        pieces[bool(ok)].append((f, a))
        inside = (f >= lo) & (f <= hi) & np.isfinite(a)
        if inside.any():
            top = max(top, float(a[inside].max()))
    y_top = 1.15 * (top or 1e-3)
    f = np.linspace(lo, hi, 600)
    linear = Curve.empty()
    if osc.force > 0 and osc.stiffness > 0:
        lin = linear_response(osc, f)
        linear = Curve(f, np.where(lin <= 2 * y_top, lin, np.nan))
    a = np.linspace(0.0, 2 * y_top, 300)
    bone = osc.backbone_hz(a)
    folds = curve.folds
    return Response(
        curve,
        _joined(pieces[True]),
        _joined(pieces[False]),
        linear,
        Curve(2 * bone if pumped else bone, a),
        Curve(np.ravel([(j.freq_hz, j.freq_hz) for j in folds]), np.ravel([(j.amplitude, j.lands_at) for j in folds])),
        y_top,
    )


@dataclass(frozen=True)
class ResponseView:
    points: Curve  # landed on this system
    earlier: Curve  # landed before a change
    up: Curve  # a sweep's drive cycles, by leg
    down: Curve
    bone: Curve  # a free swing's cycles
    now: Curve  # the last drive cycle's (or the swing's) point
    theory: Response | None
    x_span: tuple[float, float]
    y_span: tuple[float, float]
    y_label: str
    legend: tuple[str, ...]  # LEGEND's keys shown
    note: str


def _cloud(pairs: list[tuple[float, float]]) -> Curve:
    a = np.array(pairs, dtype=float).reshape(-1, 2)
    return Curve(a[:, 0], a[:, 1])


def response_view(
    state: DuffingTrial,
    current: list[Landed],
    earlier: list[Landed],
    cycles: list[Cycle],
    bone: Backbone | None,
    freq_hz: float,
) -> ResponseView:
    """The response plot (see the module): `cycles` are the run's drive cycles (a sweep's are drawn by leg), `bone` a
    free swing's, `freq_hz` the drive's now."""
    pumped = state.mode == PUMP
    x_span = span(state, freq_hz)
    osc = state.oscillator()
    half = [c for c in cycles if math.isfinite(c.half)] if pumped else cycles

    def amp(c: Cycle) -> float:  # a cycle's measured swing
        return c.half if pumped else c.amplitude

    def leg(name: str) -> Curve:
        return _cloud([(c.freq_hz, amp(c)) for c in half if c.leg == name])

    up, down = (leg("up"), leg("down")) if state.mode != FREE else (Curve.empty(), Curve.empty())
    bone_curve = Curve(bone.freq_hz, bone.amplitude) if bone is not None else Curve.empty()
    now = Curve.empty()
    if state.mode != FREE and half:
        last = half[-1]
        now = Curve.point(last.freq_hz, amp(last))
    elif bone is not None and bone.amplitude.size:
        now = Curve.point(float(bone.freq_hz[-1]), float(bone.amplitude[-1]))
    theory = response(osc, x_span, pumped) if state.theory else None
    shown = [p.amplitude for p in (*current, *earlier)]
    shown += list(up.y) + list(down.y) + list(bone_curve.y)
    finite = [a for a in shown if math.isfinite(a)]
    top = max([*finite, theory.y_top / 1.15 if theory else 0.0, 1e-3])
    if (
        theory is not None and theory.y_top < 1.15 * top
    ):  # the backbone up to the plot's top, past a free swing's points
        a = np.linspace(0.0, 1.15 * top, 300)
        bone_hz = osc.backbone_hz(a)
        theory = replace(theory, backbone=Curve(2 * bone_hz if pumped else bone_hz, a))
    legend = ["points", "earlier"]
    legend += ["bone"] if state.mode == FREE else ["up", "down"]
    if theory is not None:
        legend += [] if state.mode == FREE else ["stable", "unstable"]  # nothing drives a free swing
        legend += ["backbone"] + (["linear"] if state.mode == DRIVE and osc.force > 0 and osc.stiffness > 0 else [])
    count = len(current)
    if state.mode == FREE:
        note = (
            "Pluck it: drag the mass out and let go. Each swing lands its frequency at its amplitude as it dies away."
            if bone is None or not bone.amplitude.size
            else f"{bone.amplitude.size} swings since the pluck, the last ±{fmt_length(float(bone.amplitude[-1]))} at "
            f"{sig(float(bone.freq_hz[-1]))} Hz."
        )
    else:
        what = "half-harmonic swing" if pumped else "swing"
        note = (
            f"{count} point{'s' if count != 1 else ''} landed. Hold a frequency until the {what} settles, and its "
            "point lands; sweep to see the jumps."
        )
    return ResponseView(
        _cloud([(p.freq_hz, p.amplitude) for p in current]),
        _cloud([(p.freq_hz, p.amplitude) for p in earlier]),
        up,
        down,
        bone_curve,
        now,
        theory,
        x_span,
        (0.0, 1.15 * top),
        "Amplitude, ½X (half harmonic)" if pumped else "Amplitude (first harmonic)",
        tuple(legend),
        note,
    )


# ------------------------------------------------------------------ the phase plane


@dataclass(frozen=True)
class PhaseView:
    path: Curve  # v against x since the last change, the last few cycles
    section: Curve  # the Poincaré section: (x, v) at each drive cycle's end, at the held frequency
    note: str


def phase_view(x: np.ndarray, v: np.ndarray, section: list[tuple[float, float]], harm: Harmonics | None) -> PhaseView:
    """The path, the section and the harmonics' text (`harm`, the steady response's; None when free)."""
    if harm is None:
        note = "Free: the path spirals in as the swing dies away. Drive or pump it for the section and the harmonics."
    else:
        one = harm.amplitudes[harm.orders.index(1.0)]
        biggest = float(harm.amplitudes.max()) or 1.0
        parts = [
            f"{'½' if n == 0.5 else sig(n)}X {fmt_length(a)}"
            for n, a in zip(harm.orders, harm.amplitudes, strict=True)
            if a >= 1e-4 * biggest
        ]
        lead = (
            "Linear: all 1X."
            if len(parts) == 1 and one > 0
            else "The harmonics: " + ", ".join(parts) + f" (over the last {harm.periods} drive periods)."
        )
        note = (
            lead + " The dots are the Poincaré section, the state once a drive cycle: one dot for a steady swing at "
            "the drive's frequency, two for ½X, a cloud that never settles for chaos."
        )
    return PhaseView(Curve(x, v), _cloud(section[-SECTION_POINTS:]), note)


# ------------------------------------------------------------------ the Ince–Strutt chart


@dataclass(frozen=True)
class Chart:
    growth: np.ndarray  # (ratios, depths): σ / ω_n of the pumped linear spring's swing
    rect: tuple[float, float, float, float]  # the image's x, y, width, height on the axes
    tongue: Curve  # harmonic balance's first tongue (NaN where it has none)
    zeta: float = 0.0  # the damping ratio it's for


def chart(zeta: float) -> Chart:
    """Floquet's chart at a damping ratio (~0.1 s: the page redraws it only when ζ changes)."""
    growth = floquet_growth(zeta, CHART_RATIOS, CHART_DEPTHS, CHART_STEPS).T
    dr, dm = CHART_RATIOS[1] - CHART_RATIOS[0], CHART_DEPTHS[1] - CHART_DEPTHS[0]
    rect = (
        float(CHART_RATIOS[0] - dr / 2),
        float(CHART_DEPTHS[0] - dm / 2),
        float(CHART_RATIOS[-1] - CHART_RATIOS[0] + dr),
        float(CHART_DEPTHS[-1] - CHART_DEPTHS[0] + dm),
    )
    # harmonic balance's first tongue: (1 - r²/4)² + (ζ r)² = (μ/2)², a quadratic in r²
    lo, hi = [], []
    for mu in CHART_DEPTHS:
        roots = np.roots([1 / 16, zeta**2 - 0.5, 1 - mu * mu / 4])
        r2 = np.sort(roots[(np.abs(roots.imag) < 1e-12) & (roots.real > 0)].real)
        lo.append(math.sqrt(r2[0]) if r2.size == 2 else np.nan)
        hi.append(math.sqrt(r2[1]) if r2.size == 2 else np.nan)
    tongue = Curve(np.concatenate([lo[::-1], hi]), np.concatenate([CHART_DEPTHS[::-1], CHART_DEPTHS]))
    return Chart(growth, rect, tongue, zeta)


@dataclass(frozen=True)
class ChartView:
    grew: Curve  # (Ω/ω_n, μ) pumped from rest: rest grew
    stayed: Curve  # ... rest stayed
    now: Curve  # the pump now
    note: str


NO_SPRING = "No linear spring: no natural frequency to chart the pump against."


def chart_view(state: DuffingTrial, points: list[PumpPoint], freq_hz: float) -> ChartView:
    """The reader's Ince–Strutt points and the pump now, with what the last point measured."""
    p = state.params()
    if p.stiffness <= 0:
        return ChartView(Curve.empty(), Curve.empty(), Curve.empty(), NO_SPRING)
    grew = _cloud([(q.ratio, q.depth) for q in points if q.grows])
    stayed = _cloud([(q.ratio, q.depth) for q in points if not q.grows])
    r = freq_hz / p.natural_hz
    now = Curve.point(r, state.pump) if state.mode == PUMP else Curve.empty()
    if state.mode != PUMP:
        note = "Switch to Pump the spring: each pump setting, started from rest, lands a point here."
    elif not points:
        note = (
            f"Pumping at Ω/ω<sub>n</sub> = {sig(r)} with μ = {sig(state.pump)}: start from rest (Reset, then Start) "
            "and wait. Its point lands once rest has grown, or stayed."
        )
    else:
        last = points[-1]
        note = f"The last point: at Ω/ω<sub>n</sub> = {sig(last.ratio)}, μ = {sig(last.depth)}, rest " + (
            f"grew as e<sup>{sig(last.rate)} ω<sub>n</sub> t</sup>."
            if last.grows
            else f"stayed, {sig(math.ceil(10 * p.decay_time))} s and more."
        )
    return ChartView(grew, stayed, now, note)


# ------------------------------------------------------------------ the readout


def steady_states(state: DuffingTrial, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic balance's steady amplitudes at a frequency (smallest first) and their stability: the drive's, or
    pumped the half-harmonic swing's (rest first)."""
    osc = state.oscillator()
    return parametric_amplitudes(osc, freq_hz) if state.mode == PUMP else amplitudes(osc, freq_hz)


def _measured(cycles: list[Cycle], pumped: bool, floor: float) -> str | None:
    """'Measured: the jump at ...' for a sweep's legs so far, if any jumped."""
    found = []
    for leg, word in (("up", "going up"), ("down", "going down")):
        f = measured_jump(cycles, leg, half=pumped, floor=floor)
        if f is not None:
            found.append(f"{sig(f)} Hz {word}")
    return "Measured: the jump at " + " and ".join(found) + "." if found else None


def readout(
    state: DuffingTrial,
    t: float,
    freq_hz: float,
    sweeping: bool,
    cycles: list[Cycle],
    last: Landed | None,
    escaped: bool,
    held: bool,
) -> str:
    """The text under the time plot: what the run is doing and what it measured, and a run-away."""
    osc = state.oscillator()
    if escaped:
        return (
            f"<b>Over the hilltop (±{fmt_length(osc.escape)}): the mass ran away.</b> Drag it back, or Reset."
            if osc.cubic < 0
            else "<b>The swing grew without bound: a linear spring has nothing to stop it.</b> Reset to start again."
        )
    if held:
        return "Held: let go to set it swinging."
    if t <= 0:
        return {
            FREE: "Pluck it: drag the mass out and let go.",
            DRIVE: "Start, and the force drives it from rest.",
            PUMP: "Start, and the pump works on it from rest: a little noise gives it something to grow from.",
        }[state.mode]
    pumped = state.mode == PUMP
    lines = []
    if sweeping:
        lines.append(f"Sweeping, now at {sig(freq_hz, 4)} Hz.")
    elif state.mode != FREE:
        lines.append(f"At {sig(freq_hz, 4)} Hz.")
    if last is not None:
        lines.append(
            f"Steady: {'½X ' if last.half else ''}{fmt_length(last.amplitude)} at {sig(last.freq_hz, 4)} Hz, landed."
        )
    if state.mode != FREE:
        floor = JUMP_FLOOR * parametric_curve(osc, 3 * natural_hz(state.params())).tip if pumped else 0.0
        measured = _measured(cycles, pumped, floor)
        if measured:
            lines.append(measured)
    if pumped and osc.stiffness > 0 and not sweeping:
        edges = tongue_hz(osc)
        if edges is None:
            lines.append("The pump is too weak for the damping: rest is stable at every frequency.")
    return " ".join(lines)


def section(cycles: list[Cycle], since: float) -> list[tuple[float, float]]:
    """The Poincaré section: each held drive cycle's end state since the last change."""
    return [(c.x, c.v) for c in cycles if c.leg == "hold" and c.t > since]
