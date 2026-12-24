"""Variability's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `VariabilityState` (its trials, `practice_state()` and `load_setup` all use one): the chain
the Scatter tab scatters (empty, the one the page follows) and its scatter (each property's coefficient of
variation, how many chains); the ring (blades, coupling, mistuning, the pattern's seed, or a pattern set by hand),
the engine-order drive (its order, its frequency, or a sweep through the band), the picked blade, the mode the Ring
modes tab draws, the run's speed and the tab. `resolve` puts its counts within the ring and turns its relative
settings (the frequency left to the engine order's tuned resonance) into numbers.

The ring runs live (`live_ring.LiveRing`); the Scatter tab's chains are worked out (`core/variability.monte_carlo`,
on the page's worker). Each panel has a function here:

- `ring_picture(live, gain, blade, at)`: the ring now (or scrubbed back): each blade on its spring to the disk, the
  coupling springs, the forces, each blade's share of the largest response (`heat`), the grips.
- `free_body(live, blade, scale)`: the forces on the picked blade now: its spring's, the coupling springs', its
  damper's, the engine-order force's.
- `trace(live, blade)`: the picked blade's displacement, the last `TRACE_S` s, and the tuned ring's steady
  amplitude at this frequency either side.
- `blades_view(live)`: each blade's response over the tuned ring's (dwelling, the amplitudes fitted so far over the
  tuned ring's steady one; sweeping, each blade's peak over the tuned ring's steady peak); `readout` says it.
- `chains_view(...)`, `modes_view(...)`, `forced_view(...)`: the Scatter, Ring modes and Forced tabs.

Working on it: Qt-free (the package's docstring); `tests/test_variability_view.py` checks the panels and the
trials' claims, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.model import ChainSystem
from ..core.practice import Prediction
from ..core.random_vibration import linear
from ..core.variability import (
    MonteCarlo,
    Ring,
    Scatter,
    amplification,
    amplification_curve,
    forced,
    monte_carlo,
    participation,
    ring_modes,
    sensitivity_sigma,
    sweep_grid,
    tuned_band,
    whitehead,
)
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_ring import Drive, LiveRing
from .modal_test import FORCE_FLOOR
from .plot import Curve
from .text import fixed
from .text import number as sig

TAB_SCATTER, TAB_MODES, TAB_FORCED, TAB_THEORY = range(4)
SPEEDS = (0.3, 1.0, 3.0, 10.0, 30.0)
TRACE_S = 3.0  # s of the run the trace shows (about 50 periods)
FORCE = 1.0  # N on each blade
SWEEP_RATE = 0.01  # Hz/s: slow beside the half-power band over a time constant (a sweep's peak 93 % of steady)
SETTLED = 0.01  # the blades' amplitudes within this (relative) of steady: settled
LEVELS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])  # the Forced tab's mistuning levels
SEEDS = 12  # mistuning patterns per level
MAX_BLADES = 48
DISK_R = 1.0  # the disk's radius, display units
BLADE_R = 1.6  # a blade's mass's, at rest
MAX_SWING = 0.22  # display units: the largest blade's swing, drawn
COLORS = 8
ROUND_OFF = 1e-12  # a frequency's spread, relative, under which it's round-off (the Scatter tab's table)
TIE = 1e-6  # blades within this of the largest, relative, are tied: the first is the worst (a tuned ring's are)


@dataclass(frozen=True)
class VariabilityState(ChainFields):
    name: str
    note: str
    mass: float = 0.0  # the chain's scatter, CoV %
    stiffness: float = 5.0
    damping: float = 0.0
    count: int = 200  # chains drawn
    blades: int = 12
    coupling: float = 5.0  # k_c / k, %
    mistuning: float = 0.0  # the blades' k, CoV %
    seed: int = 1  # the pattern's
    pattern: tuple[float, ...] = ()  # each blade's k change, %, set by hand (empty: drawn at `mistuning`, `seed`)
    engine_order: int = 3
    hz: float | None = None  # the drive's; None: the engine order's tuned resonance
    sweep: bool = False  # sweep through the band at SWEEP_RATE instead of dwelling at `hz`
    blade: int = 0  # the picked blade, from 0
    mode: int = 1  # the Ring modes tab's, from 1
    tab: int = TAB_SCATTER
    speed: float = 3.0
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


# ------------------------------------------------------------- the ring and its drive
def ring(s: VariabilityState) -> Ring:
    return Ring(int(s.blades), coupling=s.coupling / 100, mistuning=s.mistuning / 100, seed=int(s.seed))


def deltas(s: VariabilityState) -> np.ndarray:
    """Each blade's stiffness factor − 1: the hand-set pattern, or the one drawn at the mistuning."""
    if len(s.pattern) == s.blades:
        return np.array(s.pattern, dtype=float) / 100
    return ring(s).deltas()


def engine_hz(r: Ring, engine_order: int) -> float:
    """The tuned ring's resonance an engine order drives: its nodal-diameter-E mode, f√(1 + 4(k_c/k) sin²(πE/N))."""
    return r.blade_hz * math.sqrt(1 + 4 * r.coupling * math.sin(math.pi * engine_order / r.blades) ** 2)


def resolve(s: VariabilityState) -> VariabilityState:
    """The state within its ring: the counts clamped, a pattern of the wrong length dropped, the frequency in Hz."""
    blades = min(max(int(s.blades), 2), MAX_BLADES)
    s = replace(
        s,
        blades=blades,
        engine_order=min(max(int(s.engine_order), 0), blades // 2),
        blade=min(max(int(s.blade), 0), blades - 1),
        mode=min(max(int(s.mode), 1), blades),
        pattern=tuple(float(v) for v in s.pattern) if len(s.pattern) == blades else (),
    )
    if s.hz is None:
        s = replace(s, hz=round(engine_hz(ring(s), s.engine_order), 3))
    return s


def sweep_span(r: Ring) -> tuple[float, float]:
    """Where a sweep starts and stops: the tuned band, widened for the mistuning (the Forced tab's)."""
    f = sweep_grid(r, 2)
    return float(f[0]), float(f[-1])


def drive(s: VariabilityState) -> Drive:
    r = ring(s)
    lo, hi = sweep_span(r)
    hz = float(s.hz) if s.hz is not None else engine_hz(r, s.engine_order)
    if s.sweep:
        return Drive(int(s.engine_order), lo, FORCE, SWEEP_RATE, hi)
    return Drive(int(s.engine_order), hz, FORCE)


def live(s: VariabilityState) -> LiveRing:
    return LiveRing(ring(s), drive(s), deltas(s))


def configure(run: LiveRing, s: VariabilityState) -> None:
    """The settings as the ring runs: its coupling and pattern, then the drive (a sweep already going goes on)."""
    run.set_ring(ring(s), deltas(s))
    target, now = drive(s), run.drive
    if target.sweep > 0 and now.sweep > 0 and (target.engine_order, target.force) == (now.engine_order, now.force):
        run.drive = replace(now, to=target.to)  # the band widened or narrowed with the mistuning: on to its new end
        return
    run.set_drive(target)


def rolled(s: VariabilityState) -> VariabilityState:
    """Another pattern at the same mistuning."""
    return replace(s, seed=int(s.seed) + 1, pattern=())


def with_blade(s: VariabilityState, j: int, change: float) -> VariabilityState:
    """Blade j's stiffness change set (%): the pattern, by hand from now."""
    n = int(s.blades)
    pattern = list(100 * deltas(s))
    pattern[int(j) % n] = float(change)
    return replace(s, pattern=tuple(pattern), blade=int(j) % n)


def pattern_cov(d: np.ndarray) -> float:
    """A pattern's scatter, %: the RMS of its stiffness changes."""
    return float(100 * np.sqrt(np.mean(np.square(d))))


@functools.lru_cache(maxsize=32)
def _tuned_peak(blades: int, coupling: float, zeta: float, mistuning: float, engine_order: int) -> float:
    """The tuned ring's steady peak over a sweep's span, m/N."""
    r = Ring(blades, coupling=coupling, zeta=zeta, mistuning=mistuning)
    return float(forced(r, engine_order, sweep_grid(r), np.zeros(blades)).max())


def tuned_amplitude(r: Ring, engine_order: int, hz: float) -> float:
    """The tuned ring's steady amplitude at `hz` (every blade alike), m/N."""
    return float(forced(r, engine_order, np.array([hz]), np.zeros(r.blades))[0, 0])


def tuned_peak(r: Ring, engine_order: int) -> float:
    return _tuned_peak(r.blades, r.coupling, r.zeta, r.mistuning, engine_order)


# ------------------------------------------------------------- the ring drawn
@dataclass(frozen=True)
class RingPicture:
    """The ring (display units, the disk's center at 0): each blade's spring to the disk, the coupling springs, the
    blades' masses and each one's share of the largest response (`heat`, 0…1), the forces' arrows, the grips (name,
    blade, x, y), the picked blade's mass; `swing` the scale's: display units a meter."""

    springs: Curve
    couplings: Curve
    masses: Curve
    heat: tuple[float, ...]
    forces: Curve
    spots: tuple[tuple[str, int, float, float], ...]
    picked: Curve
    swing: float


def _zigzag(p0: np.ndarray, p1: np.ndarray, coils: int, amp: float, end: float = 0.15) -> tuple[list, list]:
    """A spring from p0 to p1 (straight ends `end` of its length), then a gap (NaN)."""
    d = p1 - p0
    length = float(np.hypot(*d))
    if length <= 0:
        return [p0[0], np.nan], [p0[1], np.nan]
    u, nrm = d / length, np.array([-d[1], d[0]]) / length
    s = np.concatenate([[0.0, end], np.linspace(end, 1 - end, 2 * coils + 1)[1:-1], [1 - end, 1.0]])
    side = np.zeros(s.size)
    side[2:-2] = amp * np.where(np.arange(s.size - 4) % 2 == 0, 1.0, -1.0)
    pts = p0[None, :] + (s * length)[:, None] * u[None, :] + side[:, None] * nrm[None, :]
    return [*pts[:, 0], np.nan], [*pts[:, 1], np.nan]


def _arrow_path(at: np.ndarray, vec: np.ndarray) -> tuple[list, list]:
    """An arrow from `at` along `vec`, with its head, then a gap."""
    length = float(np.hypot(*vec))
    if length < 1e-3:
        return [], []
    tip = at + vec
    u = vec / length
    nrm = np.array([-u[1], u[0]])
    head = min(0.06, 0.5 * length)
    a, b = tip - head * u + 0.5 * head * nrm, tip - head * u - 0.5 * head * nrm
    return [at[0], tip[0], np.nan, a[0], tip[0], b[0], np.nan], [at[1], tip[1], np.nan, a[1], tip[1], b[1], np.nan]


def angles(n: int) -> np.ndarray:
    """Each blade's angle: blade 1 at the top, the rest clockwise."""
    return math.pi / 2 - 2 * math.pi * np.arange(n) / n


def heat(run: LiveRing) -> np.ndarray:
    """Each blade's share of the largest response so far: its fitted amplitude, or its peak while sweeping."""
    size = run.peaks if run.drive.sweep > 0 else np.abs(a) if (a := run.amplitudes()) is not None else run.peaks
    top = float(np.max(size)) if size.size else 0.0
    return size / top if top > 0 else np.zeros(run.n)


def ring_picture(run: LiveRing, gain: float, blade: int, at: float | None = None) -> RingPicture:
    """The ring now (or at `at`, scrubbed back), its blades swung `gain` display units a meter (within MAX_SWING)."""
    n = run.n
    x = run.x
    if at is not None and run.record.size:
        t = run.record.t[: run.record.size]
        i = min(int(np.searchsorted(t, at)), run.record.size - 1)
        x = run.record.y[i, :n]
    a = angles(n)
    radial = np.column_stack([np.cos(a), np.sin(a)])
    tangent = np.column_stack([np.sin(a), -np.cos(a)])  # + clockwise, the way the blades are numbered
    swing = np.clip(gain * x, -MAX_SWING, MAX_SWING)
    roots = DISK_R * radial
    masses = BLADE_R * radial + swing[:, None] * tangent
    sx: list = []
    sy: list = []
    for j in range(n):
        px, py = _zigzag(roots[j], masses[j] - 0.07 * radial[j], 4, 0.05)
        sx += px
        sy += py
    cx: list = []
    cy: list = []
    pairs = [(0, 1)] if n == 2 else [(j, (j + 1) % n) for j in range(n)]
    for j, k in pairs:
        d = masses[k] - masses[j]
        gap = 0.07 * d / max(float(np.hypot(*d)), 1e-9)
        px, py = _zigzag(masses[j] + gap, masses[k] - gap, 3, 0.03, end=0.2)
        cx += px
        cy += py
    fx: list = []
    fy: list = []
    forces = run.forces()
    for j in range(n):
        px, py = _arrow_path(masses[j] + 0.09 * tangent[j] * np.sign(forces[j]), 0.25 * forces[j] / FORCE * tangent[j])
        fx += px
        fy += py
    mid = 0.5 * (roots + masses)
    j0, j1 = pairs[0]
    handle = 0.5 * (masses[j0] + masses[j1]) + 0.06 * (radial[j0] + radial[j1])
    spots = tuple(("blade", j, float(mid[j, 0]), float(mid[j, 1])) for j in range(n)) + (
        ("coupling", 0, float(handle[0]), float(handle[1])),
    )
    b = min(max(int(blade), 0), n - 1)
    return RingPicture(
        Curve(np.array(sx), np.array(sy)),
        Curve(np.array(cx), np.array(cy)),
        Curve(masses[:, 0].copy(), masses[:, 1].copy()),
        tuple(float(v) for v in heat(run)),
        Curve(np.array(fx), np.array(fy)),
        spots,
        Curve.point(float(masses[b, 0]), float(masses[b, 1])),
        gain,
    )


# ------------------------------------------------------------- the picked blade
def _arrow(name: str, symbol: str, value: float, role: str, short: str | None = None):
    return arrow(name, symbol, 0.0 if abs(value) < FORCE_FLOOR else float(value), role, short)


def free_body(run: LiveRing, blade: int, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the picked blade now (+ clockwise): its spring to the disk, the coupling springs to its
    neighbors, its damper, the engine-order force; their net is m a."""
    n = run.n
    j = min(max(int(blade), 0), n - 1)
    x, v = run.z[:n], run.z[n:]
    r = run.ring
    kc = r.coupling * r.stiffness
    c = 2 * r.zeta * r.mass * 2 * math.pi * r.blade_hz
    arrows = [_arrow("spring", "k(1 + δ)x", -run.stiffnesses()[j] * x[j], "energy.potential", "k")]
    if n == 2:
        arrows.append(_arrow("coupling", "kc(x₊ − x)", kc * (x[1 - j] - x[j]), "energy.potential", "kc"))
    else:
        arrows += [
            _arrow("coupling behind", "kc(x₋ − x)", kc * (x[(j - 1) % n] - x[j]), "energy.potential", "kc₋"),
            _arrow("coupling ahead", "kc(x₊ − x)", kc * (x[(j + 1) % n] - x[j]), "energy.potential", "kc₊"),
        ]
    arrows += [
        _arrow("damper", "cẋ", -c * v[j], "energy.dissipated", "c"),
        _arrow("drive", "F cos(φ + 2πEj/N)", float(run.forces()[j]), "force", "F"),
    ]
    net = _arrow("net", "mẍ", math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


@dataclass(frozen=True)
class TraceView:
    picked: Curve  # the picked blade's displacement (m)
    tuned: float  # m: the tuned ring's steady amplitude at this frequency (0 while sweeping)
    span: tuple[float, float]
    top: float  # m: the largest shown


def trace(run: LiveRing, blade: int) -> TraceView:
    n = run.n
    j = min(max(int(blade), 0), n - 1)
    t, y = run.record.window(TRACE_S)
    end = max(run.t, TRACE_S)
    tuned = (
        0.0
        if run.drive.sweep > 0
        else run.drive.force * tuned_amplitude(run.ring, run.drive.engine_order, run.drive.freq)
    )
    if not t.size:
        return TraceView(Curve.empty(), tuned, (end - TRACE_S, end), tuned)
    return TraceView(Curve(t, y[:, j]), tuned, (end - TRACE_S, end), max(float(np.max(np.abs(y[:, j]))), tuned))


# ------------------------------------------------------------- the blades' responses
@dataclass(frozen=True)
class BladesView:
    """Each blade's response over the tuned ring's (blade j at j + 1): dwelling, its amplitude so far over the
    tuned ring's steady one at this frequency; sweeping, its peak so far over the tuned ring's steady peak. `worst`
    (0-based) and its ratio; `bound` Whitehead's; `error` how far the dwell's amplitudes are from steady (0 while
    sweeping); empty before a whole period since the last change (dwelling)."""

    bars: Curve
    worst: int
    ratio: float
    bound: float
    error: float
    sweeping: bool
    periods: int

    @property
    def empty(self) -> bool:
        return self.bars.x.size == 0


def _worst(ratios: np.ndarray) -> int:
    """The worst blade: the first within TIE of the largest, so round-off doesn't pick among a tuned ring's equals."""
    return int(np.flatnonzero(ratios >= ratios.max() * (1 - TIE))[0])


def blades_view(run: LiveRing) -> BladesView:
    n, d = run.n, run.drive
    bound = whitehead(n)
    idx = np.arange(1, n + 1, dtype=float)
    if d.sweep > 0:
        top = d.force * tuned_peak(run.ring, d.engine_order)
        ratios = run.peaks / top if top > 0 else np.zeros(n)
        worst = _worst(ratios)
        return BladesView(Curve(idx, ratios), worst, float(ratios[worst]), bound, 0.0, True, 0)
    X = run.amplitudes()
    if X is None:
        return BladesView(Curve.empty(), 0, 0.0, bound, math.inf, False, 0)
    tuned = d.force * tuned_amplitude(run.ring, d.engine_order, d.freq)
    ratios = np.abs(X) / tuned if tuned > 0 else np.zeros(n)
    exact = d.force * forced(run.ring, d.engine_order, np.array([d.freq]), run.deltas)[0]
    error = float(np.linalg.norm(np.abs(X) - exact) / np.linalg.norm(exact)) if np.any(exact) else 0.0
    worst = _worst(ratios)
    return BladesView(Curve(idx, ratios), worst, float(ratios[worst]), bound, error, False, min(run.drive_periods(), 4))


def readout(run: LiveRing, view: BladesView) -> str:
    """Where the drive is, how far the response has settled, and which blade takes most."""
    d = run.drive
    pattern = pattern_cov(run.deltas)
    ring_text = (
        f"{run.n} blades, coupling {sig(100 * run.ring.coupling)} %, the blades' stiffnesses {sig(pattern, 2)} % RMS apart"
        if pattern > 0
        else f"{run.n} blades, coupling {sig(100 * run.ring.coupling)} %, tuned"
    )
    if view.sweeping:
        lo, hi = sweep_span(run.ring)
        where = (
            "swept to the end"
            if d.freq >= d.to
            else f"sweeping, now {sig(d.freq, 4)} Hz of {sig(lo, 4)} to {sig(hi, 4)}"
        )
        return (
            f"{ring_text}; engine order {d.engine_order}, {where}. The worst blade so far, blade {view.worst + 1}, "
            f"peaks at {fixed(view.ratio, 2)} times the tuned ring's steady peak (Whitehead's bound "
            f"{fixed(view.bound, 2)}; a sweep at {sig(SWEEP_RATE)} Hz/s reaches about 93 % of steady)."
        )
    if view.empty:
        return f"{ring_text}. Waiting for a whole period of the force since the last change."
    state = (
        f"Building: {view.periods} period{'s' if view.periods != 1 else ''} in, {sig(100 * view.error, 2)} % from steady"
        if view.error > SETTLED
        else "Settled"
    )
    least = float(np.min(view.bars.y))
    return (
        f"{state}. {ring_text}; engine order {d.engine_order} at {sig(d.freq, 4)} Hz. Blade {view.worst + 1} answers "
        f"{fixed(view.ratio, 2)} times the tuned ring's amplitude, the least {fixed(least, 2)} times."
    )


# ------------------------------------------------------------- the Scatter tab
def frf_grid(system: ChainSystem) -> np.ndarray:
    """The receptance's frequencies: from under the lowest mode to over the highest."""
    f0 = linear(system).modes()[0]
    fpos = f0[f0 > 1e-6]
    lo = 0.3 * float(fpos[0]) if fpos.size else 0.1
    hi = 1.8 * float(f0[-1]) if f0[-1] > 0 else 10.0
    return np.geomspace(lo, hi, 900)


def scatter(s: VariabilityState) -> Scatter:
    return Scatter(s.mass / 100, s.stiffness / 100, s.damping / 100)


def chains(system: ChainSystem, sc: Scatter, count: int, f: np.ndarray) -> tuple[np.ndarray, MonteCarlo]:
    """The scattered chains, the top mass's receptance (the page's worker's job: plain values in, none out)."""
    n = system.n
    return f, monte_carlo(system, sc, count, f, n - 1, n - 1)


@dataclass(frozen=True)
class Histogram:
    steps: Curve  # edges and densities (a step curve's)
    normal: Curve  # the first-order normal curve (empty if σ is 0)
    role: str
    name: str


@dataclass(frozen=True)
class ChainsView:
    low: Curve
    high: Curve
    samples: tuple[Curve, ...]
    nominal: Curve
    table: str  # rich text: each mode's spread, Monte Carlo and first order, and the band at the peak
    histograms: tuple[Histogram, ...]
    span: float  # % either side
    note: str


def chains_view(system: ChainSystem, sc: Scatter, f: np.ndarray, mc: MonteCarlo) -> ChainsView:
    n = system.n
    low, high = mc.band()
    samples = tuple(Curve(f, mc.frf[i]) for i in range(min(5, mc.frf.shape[0])))
    sigma = sensitivity_sigma(system, sc)
    # chains whose masses and springs don't scatter share their frequencies: their spread is round-off, shown as 0
    std = mc.freqs.std(axis=0)
    std = np.where(std <= ROUND_OFF * mc.nominal_freqs, 0.0, std)
    rows = "".join(
        f"<tr><td>{r + 1}</td><td align='right'>{sig(mc.nominal_freqs[r], 4)}</td>"
        f"<td align='right'>{sig(mc.freqs[:, r].mean(), 4)}</td><td align='right'>{sig(std[r])}</td>"
        f"<td align='right'>{sig(sigma[r])}</td>"
        f"<td align='right'>{sig(100 * std[r] / mc.nominal_freqs[r])} %</td></tr>"
        for r in range(n)
    )
    peak = int(np.argmax(mc.nominal_frf))
    table = (
        "<table cellspacing='5'><tr><th>mode</th><th>nominal (Hz)</th><th>mean</th><th>σ (Monte Carlo)</th>"
        f"<th>σ (first order)</th><th>σ/f</th></tr>{rows}</table>"
        f"At the nominal peak ({sig(f[peak])} Hz) the band spans {sig(low[peak] / mc.nominal_frf[peak], 2)} to "
        f"{sig(high[peak] / mc.nominal_frf[peak], 2)} times the nominal receptance; {mc.freqs.shape[0]} chains."
    )
    dev = 100 * (mc.freqs / mc.nominal_freqs - 1)
    dev = np.where(np.abs(dev) < 1e-7, 0.0, dev)  # round-off (%), counted in the bins at 0, not either side by chance
    pct = 100 * sigma / mc.nominal_freqs
    span = max(float(np.max(np.abs(dev))), 1e-3) * 1.1
    edges = np.linspace(-span, span, 41)
    x = np.linspace(-span, span, 300)
    hists = []
    for r in range(min(mc.freqs.shape[1], 4)):
        density, _ = np.histogram(dev[:, r], edges, density=True)
        normal = (
            Curve(x, np.exp(-0.5 * (x / pct[r]) ** 2) / (pct[r] * math.sqrt(2 * math.pi)))
            if pct[r] > 0
            else Curve.empty()
        )
        hists.append(Histogram(Curve(edges, density), normal, f"mode.{r % COLORS}", f"mode {r + 1}"))
    note = (
        "Solid: the scattered chains' frequency deviations from nominal; dashed: the first-order normal curve. A mode "
        "with σ = 0 doesn't move."
    )
    return ChainsView(Curve(f, low), Curve(f, high), samples, Curve(f, mc.nominal_frf), table, tuple(hists), span, note)


# ------------------------------------------------------------- the Ring modes tab
@dataclass(frozen=True)
class ModesView:
    tuned: Curve  # the chosen mode's blade amplitudes, tuned (largest 1)
    mistuned: Curve  # and the live ring's
    pn_tuned: Curve  # each mode's frequency and participation number, tuned
    pn_mistuned: Curve
    now: Curve  # the chosen mode's, mistuned
    n: int
    note: str


def modes_view(r: Ring, d: np.ndarray, mode: int) -> ModesView:
    n = r.blades
    m = min(max(int(mode), 1), n) - 1
    ft, pt = ring_modes(r, np.zeros(n))
    fm, pm = ring_modes(r, d)
    x = np.arange(1, n + 1, dtype=float)
    nt, nm = participation(pt), participation(pm)
    lo, hi = tuned_band(r)
    cov = pattern_cov(d)
    note = (
        f"Mode {m + 1}: tuned {sig(ft[m], 4)} Hz, moving {sig(nt[m], 2)} blades; this ring {sig(fm[m], 4)} Hz, moving "
        f"{sig(nm[m], 2)}. The tuned band runs {sig(lo, 4)} to {sig(hi, 4)} Hz; the blades {sig(cov, 2)} % RMS apart against a "
        f"coupling of {sig(100 * r.coupling)} % (ratio {sig(cov / (100 * r.coupling), 2)})."
    )
    return ModesView(
        Curve(x, pt[:, m] / np.max(np.abs(pt[:, m]))),
        Curve(x, pm[:, m] / np.max(np.abs(pm[:, m]))),
        Curve(ft, nt),
        Curve(fm, nm),
        Curve.point(float(fm[m]), float(nm[m])),
        n,
        note,
    )


# ------------------------------------------------------------- the Forced tab
@functools.lru_cache(maxsize=16)
def _curve(blades: int, coupling: float, engine_order: int) -> tuple[np.ndarray, np.ndarray]:
    return amplification_curve(Ring(blades, coupling=coupling), engine_order, LEVELS, SEEDS)


@dataclass(frozen=True)
class ForcedView:
    f: np.ndarray
    blades: tuple[Curve, ...]  # each blade's steady amplitude over the sweep, m/N
    tuned: Curve
    mean: Curve  # the amplification against mistuning (%), mean over SEEDS patterns
    top: Curve  # and the worst pattern's
    now: Curve  # the live ring's pattern: its scatter, its amplification
    bound: float
    note: str


def forced_view(r: Ring, d: np.ndarray, engine_order: int) -> ForcedView:
    n = r.blades
    f = sweep_grid(r, 900)
    x = forced(r, engine_order, f, d)
    tuned = forced(r, engine_order, f, np.zeros(n))
    mean, top = _curve(n, r.coupling, engine_order)
    levels = 100 * LEVELS
    a = amplification(r, engine_order, d)
    cov = pattern_cov(d)
    bound = whitehead(n)
    note = (
        f"This ring's pattern ({sig(cov, 2)} % RMS): the worst blade peaks at {fixed(a, 2)} times the tuned ring's. Over "
        f"{SEEDS} patterns a level the worst reaches {fixed(float(top.max()), 2)} (at {sig(levels[int(np.argmax(top))])} %); "
        f"Whitehead's bound for {n} blades is {fixed(bound, 2)} (dotted)."
    )
    return ForcedView(
        f,
        tuple(Curve(f, x[:, j]) for j in range(n)),
        Curve(f, tuned.max(axis=1)),
        Curve(levels, mean),
        Curve(levels, top),
        Curve.point(max(cov, float(levels[0])), a) if cov > 0 else Curve.empty(),
        bound,
        note,
    )
