"""Shock and earthquakes' view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `ShockState` (its trials, `practice_state()` and `load_setup` all use one): the building (the
Simulation page's chain stood up, or a trial's; on bearings or not), the shot (a classical pulse: its shape, peak
and duration, the duration left to the building by default; or an earthquake matched to a design spectrum: its
peak ground acceleration, ground type, ζ and record), the row's Q and where it stands (the table, or a floor), the
picked oscillator, the rule the Building tab combines the modes by, the run's speed and the tab. `resolve` turns its
relative settings into numbers.

The table runs live (`live_shock.LiveShock`, from #645). Each panel has a function here:

- `table_picture(live, at)`: the table now (or scrubbed back), drawn riding with it: the building's floors swaying
  on it, the row of oscillators as reeds on the table or on a floor's shelf, each bent in proportion to its
  spring's force (so a reed's bend is its share of the spectrum), reached ones marked, the picked one ringed.
- `free_body(live, j, scale)`: the forces on oscillator j's mass (1 kg): its spring's and its damper's; their net
  is its absolute acceleration.
- `trace(live, j)`: the picked oscillator's absolute acceleration since the shot, the table's behind it.
- `dots(live)`: the spectrum built live, a dot an oscillator; `readout` says where it stands.
- `spectrum_view(...)`, `building_view(...)`, `design_view(...)`: the Spectrum, Building and Design tabs.

Working on it: Qt-free (the package's docstring); `tests/test_shock_view.py` checks the panels and the trials'
claims, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.model import ChainSystem
from ..core.practice import Prediction
from ..core.random_vibration import G, linear
from ..core.seismic import GROUNDS, Design, Rule, combine, correlation, design_sa, modal, on_bearings, records
from ..core.shock import CLASSICAL, Pulse, Record, Shape, srs
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_shock import LiveShock, Shot, row
from .plot import Curve
from .text import fmt
from .text import number as sig

TAB_SPECTRUM, TAB_BUILDING, TAB_DESIGN, TAB_THEORY = range(4)
SPEEDS = (0.01, 0.03, 0.1, 0.3, 1.0)
BEARINGS = (
    0.06,
    0.15,
)  # the bearings' stiffness over the stories' mean, and their ζ (300 kN/m under the trials' 5 MN/m)
DENSE = 200  # the Spectrum tab's oscillators
TRACE_AFTER = 3.0  # the trace runs this many of the picked oscillator's periods past the record
FLOOR_H = 1.0  # display units a story
REED_SPACE = 0.32  # display units between reeds
REED_MOST = 1.6  # the tallest reed's height
SWAY = 0.3  # display units the largest sway (a floor's, a reed's bend) is drawn
INPUTS = tuple(s.value for s in CLASSICAL) + ("Earthquake",)


@dataclass(frozen=True)
class ShockState(ChainFields):
    name: str
    note: str
    shape: Shape = Shape.HALF_SINE
    quake: bool = False  # an earthquake instead of the pulse
    peak: float = 10.0  # the pulse's, g
    duration: float | None = None  # the pulse's, ms; None: from the building (`duration_for`)
    q: float = 10.0  # the row's Q = 1/2ζ
    pga: float = 0.3  # the earthquake's peak ground acceleration a_g, g
    ground: int = 2  # its ground type, an index into `GROUNDS`
    zeta_design: float = 5.0  # its design spectrum's ζ, %
    record: int = 1  # which of the records matched to it
    mount: int = 0  # where the row stands: 0 the table, k floor k
    bearings: bool = False  # the building on a slab on bearings
    rule: Rule = Rule.SRSS  # the Building tab's
    picked: int = 4  # the oscillator the free body and the trace show, from 0
    tab: int = TAB_SPECTRUM
    speed: float = 0.03
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


# ------------------------------------------------------------- the building, the shot, the row
def nice(x: float) -> float:
    """x rounded to 1, 2 or 5 times a power of ten."""
    e = 10.0 ** math.floor(math.log10(x))
    return min((m * e for m in (1, 2, 5, 10)), key=lambda v: abs(math.log(v / x)))


def duration_for(chain: ChainSystem) -> float:
    """A pulse (ms) that spreads the building's modes across the spectrum: 0.6 of its fastest mode's period, rounded
    (`nice`; the old Shock spectrum page's rule)."""
    return 1000.0 * nice(0.6 / float(linear(chain).modes()[0].max()))


def building(s: ShockState, chain: ChainSystem) -> ChainSystem:
    """The building the table carries: the chain (the state's, or the page's), on bearings if it says so (a slab as
    heavy as a floor on bearings `BEARINGS`' share as stiff as a story, at their ζ)."""
    chain = linear(s.chain() or chain)
    if not s.bearings:
        return chain
    ratio, zeta = BEARINGS
    return on_bearings(chain, float(chain.masses.mean()), ratio * float(chain.stiffness.mean()), zeta)


def design(s: ShockState) -> Design:
    return Design(s.pga, GROUNDS[min(max(int(s.ground), 0), len(GROUNDS) - 1)], s.zeta_design / 100)


def resolve(s: ShockState, chain: ChainSystem) -> ShockState:
    """The state with its numbers: the duration from the building if left to it, the counts within range."""
    b = building(s, chain)
    s = replace(
        s,
        mount=min(max(int(s.mount), 0), b.n),
        picked=min(max(int(s.picked), 0), 11),
        ground=min(max(int(s.ground), 0), len(GROUNDS) - 1),
        q=max(float(s.q), 0.5),
    )
    if s.duration is None:
        s = replace(s, duration=duration_for(s.chain() or chain))
    return s


def shot(s: ShockState) -> Shot:
    assert s.duration is not None, "resolved"
    return Shot(Pulse(s.shape, s.peak, s.duration / 1000), s.quake, design(s), int(s.record))


def zeta(s: ShockState) -> float:
    return 1.0 / (2.0 * s.q)


def live(s: ShockState, chain: ChainSystem) -> LiveShock:
    """A new run for the state: at rest, nothing fired."""
    return LiveShock(building(s, chain), row(shot(s)), zeta(s), _mount(s))


def _mount(s: ShockState) -> int | None:
    return None if s.mount <= 0 else s.mount - 1


def configure(run: LiveShock, s: ShockState, chain: ChainSystem) -> None:
    """The settings changed as it runs: the building, the row (its span follows the shot's) and its mount."""
    run.set_building(building(s, chain))
    run.set_row(row(shot(s)), zeta(s))
    run.set_mount(_mount(s))


def fire(run: LiveShock, s: ShockState) -> None:
    run.fire(shot(s))


# ------------------------------------------------------------- the table
@dataclass(frozen=True)
class TablePicture:
    table: tuple[float, float, float, float]  # x₀, y₀, x₁, y₁
    floors: Curve  # each floor's slab's center
    columns: Curve  # the stories' columns, NaN-separated
    slab_width: float
    reeds: Curve  # each reed from its foot to its tip, NaN-separated
    tips: Curve
    reached: tuple[bool, ...]
    picked: Curve
    shelf: Curve  # the row's shelf on a floor (empty on the table)
    spots: tuple[tuple[str, int, float, float], ...]  # (what, which, x, y): the grips: a floor, a reed


def _sways(run: LiveShock, at: float | None) -> tuple[np.ndarray, np.ndarray]:
    """The floors' displacements and the reeds' bends now, or as the record has them at `at`. A bend is drawn as the
    spring's force over the mass, ω² q (so the largest is the spectrum's top); the record keeps each oscillator's
    absolute acceleration, −(ω² q + 2ζω q'), its spring's and damper's together, which is drawn when scrubbed."""
    n, m = run.n, run.m
    if at is not None and run.record.size:
        t = run.record.t[: run.record.size]
        y = run.record.y[min(int(np.searchsorted(t, at)), run.record.size - 1)]
        return y[2 : 2 + n].copy(), -y[2 + n : 2 + n + m]
    return run.floors, (2 * math.pi * run.freqs) ** 2 * run.swings


def table_picture(run: LiveShock, j: int, at: float | None = None) -> TablePicture:
    """The table now (or as the record has it at `at`), drawn riding with it, oscillator j ringed (see the
    module). Sways are drawn to the shot's largest so far, so the hardest hit reed bends `SWAY`."""
    n, m = run.n, run.m
    floors, bends = _sways(run, at)
    floor_peak = max(float(run.peaks.floor.max()), float(np.abs(floors).max()), 1e-12)
    reed_peak = max(float(run.peaks.maximax.max()), float(np.abs(bends).max()), 1e-12)
    sway = SWAY * floors / floor_peak
    bend = SWAY * bends / reed_peak
    width = REED_SPACE * (m + 1)
    x_b = width + 0.8  # the building stands right of the row
    ys = FLOOR_H * np.arange(1, n + 1)
    floor_x = x_b + sway
    cols_x, cols_y = [], []
    for side in (-0.35, 0.35):
        xs = np.concatenate([[x_b], floor_x]) + side
        ys_ = np.concatenate([[0.0], ys])
        cols_x += [*xs, np.nan]
        cols_y += [*ys_, np.nan]
    mount = run.mount
    base_y = 0.0 if mount is None else float(ys[mount])
    base_x = 0.0 if mount is None else float(sway[mount])
    heights = REED_MOST * np.sqrt(run.freqs[0] / run.freqs)
    feet = REED_SPACE * np.arange(1, m + 1) + base_x
    tips_x, tips_y = feet + bend, base_y + heights
    reeds_x = np.column_stack([feet, tips_x, np.full(m, np.nan)]).ravel()
    reeds_y = np.column_stack([np.full(m, base_y), tips_y, np.full(m, np.nan)]).ravel()
    j = min(max(int(j), 0), m - 1)
    shelf = Curve.empty() if mount is None else Curve(np.array([base_x, width + base_x]), np.array([base_y, base_y]))
    spots = tuple(("floor", i, float(floor_x[i]), float(ys[i])) for i in range(n)) + tuple(
        ("reed", i, float(tips_x[i]), float(tips_y[i])) for i in range(m)
    )
    return TablePicture(
        (-0.2, -0.25, x_b + 0.8, 0.0),
        Curve(floor_x, ys),
        Curve(np.array(cols_x), np.array(cols_y)),
        0.9,
        Curve(reeds_x, reeds_y),
        Curve(tips_x, tips_y),
        tuple(bool(r) for r in run.peaks.reached),
        Curve.point(float(tips_x[j]), float(tips_y[j])),
        shelf,
        spots,
    )


# ------------------------------------------------------------- the picked oscillator
def free_body(run: LiveShock, j: int, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on oscillator j's mass (1 kg), + along the table's motion: its spring's and its damper's (the
    table moves only their far ends); their net is its absolute acceleration."""
    j = min(max(int(j), 0), run.m - 1)
    w = 2 * math.pi * float(run.freqs[j])
    q = float(run.swings[j])
    qd = float(run.s[2 + 2 * run.n + run.m + j])
    arrows = (
        arrow("spring", "kz", -w * w * q, "energy.potential", "k"),
        arrow("damper", "cż", -2.0 * run.zeta * w * qd, "energy.dissipated", "c"),
    )
    net = arrow("net", "mÿ", math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(arrows, net, k)


@dataclass(frozen=True)
class TraceView:
    picked: Curve  # its absolute acceleration, g, against the time since the shot
    table: Curve  # the table's, g
    span: tuple[float, float]
    top: float  # g, the larger of the two so far
    end: float  # the record's end, s after the shot (NaN with none)


def trace(run: LiveShock, j: int) -> TraceView:
    """The picked oscillator's absolute acceleration since the shot, and the table's (see the module)."""
    j = min(max(int(j), 0), run.m - 1)
    if run.rec is None:
        return TraceView(Curve.empty(), Curve.empty(), (0.0, 1.0), 0.0, math.nan)
    t, y = run.since_change()
    t = t - run.changed_at
    span = (0.0, max(run.end + TRACE_AFTER / float(run.freqs[j]), 1e-3))
    picked = y[:, 2 + run.n + j] / G
    table = y[:, 0] / G
    top = max(float(np.abs(picked).max()) if t.size else 0.0, float(np.abs(table).max()) if t.size else 0.0)
    return TraceView(Curve(t, picked), Curve(t, table), span, top, run.end)


# ------------------------------------------------------------- the spectrum, built live
@dataclass(frozen=True)
class Dots:
    reached: Curve  # Hz, g: the peaks no later swing can pass
    rising: Curve  # the peaks so far of those still swinging
    modes: tuple[float, ...]  # the building's modes, Hz
    picked: Curve


def dots(run: LiveShock, j: int) -> Dots:
    p = run.peaks
    f, top = run.freqs, p.maximax / G
    shown = top > 0
    done = p.reached & shown
    j = min(max(int(j), 0), run.m - 1)
    return Dots(
        Curve(f[done], top[done]),
        Curve(f[shown & ~done], top[shown & ~done]),
        tuple(float(v) for v in run.building.modes()[0]),
        Curve.point(float(f[j]), float(top[j])) if shown[j] else Curve.empty(),
    )


def readout(run: LiveShock, j: int) -> str:
    """Where the run stands: waiting, the shot going on, the row's peaks reached."""
    if run.rec is None:
        return "Waiting for a shot: Fire puts it on the table."
    p = run.peaks
    since = run.t - run.changed_at
    count = int(p.reached.sum())
    j = min(max(int(j), 0), run.m - 1)
    picked = (
        f"The picked oscillator ({sig(float(run.freqs[j]), 3)} Hz) has taken {fmt(p.maximax[j] / G, 'g', 3)} "
        f"({'primary' if p.primary[j] >= p.residual[j] else 'residual'})."
    )
    if since <= run.end:
        return f"The shot is on the table ({fmt(since, 's', 3)} of {fmt(run.end, 's', 3)}). {picked}"
    if count < run.m:
        return f"After the shot: {count} of {run.m} oscillators have reached their peaks. {picked}"
    worst = int(np.argmax(p.maximax))
    return (
        f"Every peak reached. The hardest hit, at {sig(float(run.freqs[worst]), 3)} Hz, took "
        f"{fmt(p.maximax[worst] / G, 'g', 3)}, {sig(p.maximax[worst] / max(float(np.abs(run.rec.a).max()), 1e-12), 3)}"
        f" × the table's peak. {picked}"
    )


# ------------------------------------------------------------- the Spectrum tab
@dataclass(frozen=True)
class SpectrumView:
    maximax: Curve  # g
    primary: Curve
    residual: Curve
    pseudo_velocity: Curve  # m/s, ω |z|max (the tripartite's)
    peak: float  # the record's largest |a|, g (the stiff end's asymptote)
    impulse: Curve  # 2π f Δv, g (the soft end's)
    note: str


_DENSE: dict[tuple, tuple] = {}


def _dense(rec: Record, f_lo: float, f_hi: float, zeta: float) -> tuple:
    """The shot's spectrum over `DENSE` oscillators, kept for the record and ζ (the last few)."""
    key = (id(rec), rec.a.size, float(rec.a[-1]), f_lo, f_hi, zeta)
    if key not in _DENSE:
        if len(_DENSE) > 8:
            _DENSE.clear()
        f = np.geomspace(f_lo, f_hi, DENSE)
        _DENSE[key] = (f, srs(rec, f, zeta))
    return _DENSE[key]


def spectrum_view(run: LiveShock) -> SpectrumView | None:
    """The whole spectrum of the shot on the table at the row's ζ (None before one): what the row's dots land on."""
    rec = run.rec
    if rec is None:
        return None
    lo, hi = float(run.freqs[0]) / 2, float(run.freqs[-1]) * 2
    f, sp = _dense(rec, lo, hi, run.zeta)
    dv = abs(rec.velocity_change)
    peak = float(np.abs(rec.a).max()) / G
    i = int(np.argmax(sp.maximax))
    note = (
        f"The spectrum at Q = {sig(1 / (2 * run.zeta), 3)} peaks at {fmt(sp.maximax[i] / G, 'g', 3)}, "
        f"{sig(sp.maximax[i] / G / peak, 3)} × the table's peak, at {sig(float(f[i]), 3)} Hz. Its stiff end follows the "
        f"table ({fmt(peak, 'g', 3)}); its soft end rises as 2πfΔv, Δv = {fmt(dv, 'm/s', 3)}."
    )
    return SpectrumView(
        Curve(f, sp.maximax / G),
        Curve(f, sp.primary.max(axis=0) / G),
        Curve(f, sp.residual.max(axis=0) / G),
        Curve(f, sp.pseudo_velocity),
        peak,
        Curve(f, 2 * math.pi * f * dv / G),
        note,
    )


# ------------------------------------------------------------- the Building tab
@dataclass(frozen=True)
class BuildingView:
    f: np.ndarray  # each mode's, Hz
    share: np.ndarray  # its effective mass over the building's
    run: Curve  # floor (from 1) against the run's largest story shear so far, N
    rule: Curve  # and the modes' combined by the rule
    rules: dict[str, float]  # the base shear by each rule, N
    table: str
    note: str


def building_view(run: LiveShock, rule: Rule) -> BuildingView | None:
    """Each mode an oscillator at its own f and ζ driven by Γ times the table: its peak from the shot's spectrum,
    each story's shear from them combined by the rule, against the run's (None before a shot)."""
    rec = run.rec
    if rec is None:
        return None
    b = run.building
    f, phi = b.modes()
    _, C, _ = b.matrices()
    w = 2 * math.pi * f
    gamma = phi.T @ b.masses
    z = np.clip(np.einsum("ir,ij,jr->r", phi, C, phi) / (2 * w), 0.0, 0.99)
    sd = np.array([float(srs(rec, f[r : r + 1], float(z[r])).displacement[0]) for r in range(f.size)])
    u = phi * gamma * sd  # floors × modes
    shear = np.diff(u, prepend=0.0, axis=0) * b.stiffness[:, None]
    rho = correlation(f, z)
    combined = combine(shear, rule, rho)
    rules = {r.value: float(combine(shear[:1], r, rho)[0]) for r in Rule}
    stories = np.arange(1, b.n + 1, dtype=float)
    total = float(b.masses.sum())
    rows = "".join(
        f"<tr><td>{r + 1}</td><td>{sig(float(f[r]), 3)} Hz</td><td>{sig(100 * gamma[r] ** 2 / total, 3)} %</td>"
        f"<td>{fmt(abs(float(shear[0, r])), 'N', 3)}</td></tr>"
        for r in range(f.size)
    )
    table = f"<table cellpadding=\"3\"><tr><th>Mode</th><th>f</th><th>Mass</th><th>Base shear</th></tr>{rows}</table>"
    exact = float(run.peaks.shear[0])
    done = bool(run.peaks.reached.all()) or run.t - run.changed_at > run.end + 3.0 / float(f[0])
    note = f"From the spectrum by {rule.value}: base shear {fmt(rules[rule.value], 'N', 3)}. " + (
        f"The run's: {fmt(exact, 'N', 3)}, the spectrum's {sig(100 * (rules[rule.value] / exact - 1), 2, plus=True)} % off it."
        if done and exact > 0
        else "The run's is still coming."
    )
    return BuildingView(
        f, gamma**2 / total, Curve(stories, run.peaks.shear.copy()), Curve(stories, combined), rules, table, note
    )


# ------------------------------------------------------------- the Design tab
@dataclass(frozen=True)
class DesignView:
    target: Curve  # T (s) against S_a (g)
    mean: Curve  # the records' mean spectrum
    modes: Curve  # each mode's T and S_a
    shear: float  # the design base shear, by CQC, N
    drift: float  # the largest story drift, by CQC, m
    note: str


@functools.lru_cache(maxsize=8)
def _records_mean(d: Design) -> tuple[np.ndarray, np.ndarray]:
    recs = records(d)
    return recs[0].f, np.mean([r.spectrum for r in recs], axis=0)


def design_view(s: ShockState, chain: ChainSystem) -> DesignView:
    """The code's spectrum for the ground and a_g, the records matched to it, the building's modes on it, and its
    peaks from it by CQC."""
    d = design(s)
    T = np.geomspace(0.04, 4.0, 200)
    b = building(s, chain)
    m = modal(b, d)
    rho = correlation(m.f, d.zeta)
    shear = float(combine(m.shear[:1], Rule.CQC, rho)[0])
    drift = float(np.max(combine(m.drift, Rule.CQC, rho)))
    f, mean = _records_mean(d)
    note = (
        f"Ground {d.ground}, a<sub>g</sub> = {sig(d.pga_g, 3)} g, ζ = {sig(100 * d.zeta, 3)} %: mode 1 "
        f"(T = {fmt(float(m.T[0]), 's', 3)}, {sig(100 * float(m.mass_share[0]), 3)} % of the mass) takes "
        f"{fmt(float(m.sa[0]) / G, 'g', 3)}. By CQC the base shear is "
        f"{fmt(shear, 'N', 3)} and the largest story drift {fmt(drift, 'm', 3)}."
    )
    return DesignView(
        Curve(T, design_sa(d, T) / G), Curve(1 / f[::-1], mean[::-1] / G), Curve(m.T, m.sa / G), shear, drift, note
    )
