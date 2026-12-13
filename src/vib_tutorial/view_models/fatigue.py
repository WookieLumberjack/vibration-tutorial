"""The Fatigue page's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `FatigueState` (its trials, `practice_state()` and `load_setup` all use one): the shaking's
level, the bracket (its mass, the payload, the root's and the mount's stiffness, the damping), the detail's S–N
curve (its slope and its range at two million cycles), the tab and the run's speed. `bracket(s)`, `shaking(s)` and
`curve(s)` are what it makes; `live(s)` the run (`live_fatigue.LiveFatigue`), and `configure(run, s)` changes it
as it runs, by the run's rules. Each panel has a function here:

- `chain_drawing(run)`: the bracket and its payload on the shaken base (Random vibration's chain, drawn the same
  way); `picture_at(run, t)` the same at a past moment (the scrub's).
- `free_body(run, scale)`: the forces on the bracket: its root's spring and damper (the stress is the spring's),
  the mount's, and the net, the bracket's mass times its acceleration.
- `trace(run)`: the root's stress, its ±σ lines and the reader's changes.
- `readout(run)`: what's been counted since the last change, against the two spectral estimates.
- `rainflow_view(run)`: the **Rainflow** tab: the last reversals read, the stack still open, the cycles counted.
- `ranges_view(run)`: the **Ranges** tab: the counted ranges' density against Rayleigh's and Dirlik's, and the
  same weighted by the damage each range does.
- `damage_view(run)`: the **Damage** tab: the S–N curve with the counted cycles' exceedance, and Miner's sum as it
  grows against the two estimates' straight lines.

Working on it: keep it free of Qt (see the package's docstring). `tests/test_fatigue_view.py` checks the panels,
and every trial's note against the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.fatigue import Curve, dirlik_pdf_of, rayleigh_pdf_of
from ..core.practice import Prediction
from ..core.random_vibration import Input, RandomInput
from .free_body import ArrowScale, FreeBody, arrow
from .live_fatigue import Bracket, LiveFatigue, Spectral
from .plot import Curve as Line
from .random_vibration import ChainDrawing, chain_view
from .text import fmt
from .text import number as sig

TAB_RAINFLOW, TAB_RANGES, TAB_DAMAGE, TAB_THEORY = range(4)
SPEEDS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)  # the run's, × real time
BAND = (10.0, 250.0)  # Hz: the shaking's
N_REF = 2e6  # the cycles the S–N curve's reference range is quoted at
TRACE_PERIODS = 12  # of the bracket's lowest mode, on the trace
RANGE_BINS = 40
RANGE_TOP = 7.0  # the Ranges tab's axis, in σ (a range of 2σ is a Rayleigh's commonest)
SHOWN_REVERSALS = 40  # on the Rainflow tab
SN_FLOOR = 0.1  # the S–N plot's smallest range, in σ
HOUR = 3600.0


@dataclass(frozen=True)
class FatigueState:
    name: str
    note: str
    level: float = 0.02  # g²/Hz, from 10 to 250 Hz
    arm: float = 2.0  # kg: the bracket
    payload: float = 1.0  # kg
    k_arm: float = 400.0  # kN/m: the bracket's root
    k_mount: float = 40.0  # kN/m: the payload's mount
    zeta: float = 2.0  # %: each spring's damping ratio
    b: float = 3.0  # the S–N curve's slope
    s_ref: float = 80.0  # MPa: the range the detail survives two million cycles of
    tab: int = TAB_DAMAGE
    speed: float = 1.0  # the run's, × real time
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def bracket(s: FatigueState) -> Bracket:
    return Bracket(s.arm, s.payload, 1e3 * s.k_arm, 1e3 * s.k_mount, s.zeta / 100.0)


def shaking(s: FatigueState) -> RandomInput:
    return RandomInput(Input.BASE, s.level, *BAND)


def curve(s: FatigueState) -> Curve:
    return Curve(s.b, s.s_ref, N_REF)


def live(s: FatigueState) -> LiveFatigue:
    return LiveFatigue(bracket(s), shaking(s), curve(s))


def configure(run: LiveFatigue, s: FatigueState) -> None:
    """The run changed to `s` as it runs, by its rules (`LiveFatigue`'s): what differs, and only that."""
    run.set_bracket(bracket(s))
    run.set_input(shaking(s))
    run.set_curve(curve(s))


def life(rate: float) -> str:
    """A damage rate per second as a life, in the largest sensible unit."""
    if rate <= 0:
        return "no damage yet"
    seconds = 1.0 / rate
    for unit, length in (("years", 365.25 * 86400), ("days", 86400), ("hours", HOUR), ("minutes", 60)):
        if seconds >= length:
            return f"{sig(seconds / length)} {unit}"
    return f"{sig(seconds)} s"


def modes(run: LiveFatigue) -> tuple[float, ...]:
    """The bracket's two natural frequencies (Hz)."""
    return tuple(float(m.fn_hz) for m in run.random.result.modes)


# ------------------------------------------------------------------ the bracket drawn


def chain_drawing(run: LiveFatigue) -> ChainDrawing:
    return chain_view(run.random)


def picture_at(run: LiveFatigue, t: float) -> ChainDrawing:
    """The bracket as it was at `t` (within the trace's record): the scrub's."""
    tr = run.random.trace
    times = tr.t[: tr.size]
    i = int(np.clip(np.searchsorted(times, t), 0, max(tr.size - 1, 0)))
    now = chain_drawing(run)
    if tr.size == 0:
        return now
    row = tr.y[i]
    return ChainDrawing(row[2:].copy(), float(row[1]), now.peak, 0.0, -1, now.force_scale)


def free_body(run: LiveFatigue, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the bracket now (its mass m₁): the root's spring and damper, k₁s₁ and c₁ṡ₁ with s₁ the root's
    stretch (the stress is σ = k₁s₁ times the stress factor), and the mount's pull, k₂s₂ and c₂ṡ₂ with s₂ the
    mount's; their sum is m₁ẍ₁."""
    system = run.random.system
    x1, x2, v1, v2, xb, vb = (float(v) for v in run.state)
    k1, k2 = (float(k) for k in system.stiffness)
    c1, c2 = (float(c) for c in system.damping)
    arrows = (
        arrow("spring", "k₁s₁", -k1 * (x1 - xb), "energy.potential"),
        arrow("damper", "c₁ṡ₁", -c1 * (v1 - vb), "energy.dissipated"),
        arrow("mount spring", "k₂s₂", k2 * (x2 - x1), "mass.1"),
        arrow("mount damper", "c₂ṡ₂", c2 * (v2 - v1), "faint"),
    )
    total = math.fsum(a.value for a in arrows)
    net = arrow("net", "m₁ẍ₁", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    sc = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(arrows, net, sc)


# ------------------------------------------------------------------ the trace and the readout


@dataclass(frozen=True)
class TraceView:
    stress: Line  # MPa
    sigma: float  # the exact RMS: ±σ drawn
    span: tuple[float, float]
    marks: tuple[float, ...]  # the reader's changes


def trace(run: LiveFatigue) -> TraceView:
    shown = TRACE_PERIODS / max(min(modes(run)), 1e-3)
    t, stress = run.stress_trace(shown)
    end = max(run.t, shown)
    span = (end - shown, end)
    marks = tuple(e for e in run.edits if span[0] <= e <= span[1])
    curve_ = Line(t, stress) if t.size else Line.empty()
    return TraceView(curve_, run.prediction().rates.sigma, span, marks)


def readout(run: LiveFatigue) -> str:
    """What's been counted since the last change, and what the spectrum says it should come to."""
    p = run.prediction()
    estimates = f"From the PSD: Dirlik's {life(p.dirlik)}, the narrow band's {life(p.narrow_band)}."
    seconds = run.counted_for()
    if seconds < 1.0:
        return f"Counting from the last change: the damage comes in as it runs. {estimates}"
    return (
        f"Over the last {sig(seconds)} s: {sig(run.cycles())} cycles counted, a damage of {sig(run.damage())}; "
        f"at this rate a life of {life(run.damage_rate())}. {estimates}"
    )


# ------------------------------------------------------------------ the Rainflow tab


@dataclass(frozen=True)
class RainflowView:
    reversals: Line  # the last reversals read, x their numbers, y their stress (MPa)
    open: Line  # those still on the stack
    full: tuple[tuple[float, float, float, float], ...]  # full cycles counted among them: (x₀, y₀, x₁, y₁)
    half: tuple[tuple[float, float, float, float], ...]  # half cycles
    span: tuple[float, float]
    note: str


def rainflow_view(run: LiveFatigue) -> RainflowView:
    rf = run.rainflow
    recent = list(rf.recent)[-SHOWN_REVERSALS:]
    if not recent:
        e = Line.empty()
        return RainflowView(e, e, (), (), (0.0, SHOWN_REVERSALS), "Start the run: the reversals come in as it goes.")
    first = recent[0][0]
    value = dict(recent)
    ids = np.array([r[0] for r in recent], dtype=float)
    ys = np.array([r[1] for r in recent])
    on = [(i, v) for i, v in zip(rf.ids, rf.stack, strict=True) if i >= first]
    open_ = Line(np.array([i for i, _ in on], dtype=float), np.array([v for _, v in on]))
    full: list[tuple[float, float, float, float]] = []
    half: list[tuple[float, float, float, float]] = []
    for a, b, _, count in rf.closed:
        if a >= first and b >= first:
            (full if count == 1.0 else half).append((float(a), value[a], float(b), value[b]))
    last = rf.closed[-1] if rf.closed else None
    told = (
        f" The last counted: {'a full cycle' if last[3] == 1.0 else 'half a cycle'} of {sig(last[2])} MPa."
        if last
        else ""
    )
    note = f"{sig(rf.read)} reversals read; {len(rf.stack)} still open on the stack.{told}"
    end = max(float(ids[-1]), first + SHOWN_REVERSALS - 1)
    return RainflowView(Line(ids, ys), open_, tuple(full), tuple(half), (end - SHOWN_REVERSALS + 1, end), note)


# ------------------------------------------------------------------ the Ranges tab


@dataclass(frozen=True)
class RangesView:
    counted: Line  # the counted ranges' density (per MPa), steps: x the bins' edges
    rayleigh: Line
    dirlik: Line
    counted_damage: Line  # the same, each range weighted by Sᵇ, each scaled to area 1
    rayleigh_damage: Line
    dirlik_damage: Line
    note: str


def _scaled(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    area = float(np.trapezoid(y, x)) if x.size > 1 else 0.0
    return y / area if area > 0 else y


def ranges_view(run: LiveFatigue) -> RangesView:
    p = run.prediction()
    sigma, b = p.rates.sigma, run.curve.b
    edges = np.linspace(0.0, RANGE_TOP * sigma, RANGE_BINS + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    S = np.linspace(0.0, RANGE_TOP * sigma, 281)
    ray, dir_ = rayleigh_pdf_of(sigma, S), dirlik_pdf_of(p.rates, S)
    hist = run.histogram(edges)
    total = float(hist.sum())
    density = hist / (total * width) if total > 0 else np.zeros_like(hist)
    weighted = density * mid**b
    weighted_area = float(np.sum(weighted) * width)
    weighted = weighted / weighted_area if weighted_area > 0 else weighted
    ray_d, dir_d = _scaled(S, ray * S**b), _scaled(S, dir_ * S**b)
    top = float(S[np.argmax(dir_d)])  # where Dirlik's damage density peaks
    note = (
        f"{sig(total)} cycles counted since the last change, in {RANGE_BINS} bins of {fmt(width, 'MPa')}. "
        f"Weighted by S<sup>{sig(b)}</sup>, the damage comes most from ranges near {fmt(top, 'MPa')}, "
        f"{sig(top / sigma)} times the RMS."
    )
    return RangesView(
        Line(edges, density),
        Line(S, ray),
        Line(S, dir_),
        Line(edges, weighted),
        Line(S, ray_d),
        Line(S, dir_d),
        note,
    )


# ------------------------------------------------------------------ the Damage tab


@dataclass(frozen=True)
class DamageView:
    sn: Line  # the S–N curve: x cycles, y the range (MPa), from `SN_FLOOR` σ up
    spectrum: Line  # the counted cycles: x how many had at least the range y
    reference: Line  # the curve's reference point (N_ref, S_ref)
    counted: Line  # Miner's sum against the seconds counted
    dirlik: Line  # Dirlik's rate's straight line
    narrow: Line  # the narrow band's
    note: str


def damage_view(run: LiveFatigue) -> DamageView:
    c = run.curve
    p: Spectral = run.prediction()
    low = SN_FLOOR * p.rates.sigma  # the smallest ranges do next to no damage: left off
    ranges, counts = run.counted()
    keep = ranges >= low
    ranges, counts = ranges[keep], counts[keep]
    if ranges.size:
        order = np.argsort(ranges)[::-1]
        spectrum = Line(np.cumsum(counts[order]), ranges[order])
    else:
        spectrum = Line.empty()
    top = max(float(ranges.max()) if ranges.size else 0.0, 2.0 * c.s_ref)
    S_line = np.geomspace(low, top * 1.2, 60)
    sn = Line(c.cycles(S_line), S_line)
    t, d = run.damage_history()
    end = max(float(t[-1]), 1.0)
    straight = np.array([0.0, end])
    note = (
        f"Miner's sum over what's counted grows by {sig(HOUR * run.damage_rate())} an hour; Dirlik's estimate is "
        f"{sig(HOUR * p.dirlik)}, the narrow band's {sig(HOUR * p.narrow_band)}."
        if run.counted_for() >= 1.0
        else "Miner's sum grows as each cycle is counted; the straight lines are what the PSD says it should."
    )
    return DamageView(
        sn,
        spectrum,
        Line.point(N_REF, c.s_ref),
        Line(t, d),
        Line(straight, p.dirlik * straight),
        Line(straight, p.narrow_band * straight),
        note,
    )
