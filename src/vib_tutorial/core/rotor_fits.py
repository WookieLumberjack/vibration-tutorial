"""Modal parameters from a running rotor's 1X vectors: the *Rotor measurements* page's fits (#478 Phase 6).

A run-up or coast-down gives each sensor's 1X vector against the speed (`core/rotor_measurements.py`), the response
at the speed's own frequency. It looks like an FRF read along the 1X line, but its force is unknown: an unbalance
pushes with U Ω² (its size and angle unknown), a bow with K_s b, the same at every speed. What's fitted:

- **Prepared** (`prepare`): sorted by speed; a velocity's vectors integrated to a displacement's (V/(iΩ)) if asked;
  the slow-roll vector taken off if asked (compensation: runout, and a bow's shape at rest); then **weighted**
  (`Weight`): as measured, or divided by Ω² (an unbalance's response over Ω² is the FRF times its fixed U: the
  same poles, each sensor's residues scaled alike, so the poles and the shapes' MAC survive the unknown force).
- **Methods** (`Method`), each over a band of speeds round a critical:
  - *Half-power* (`half_power`): the peak's speed N_c, the speeds N₁, N₂ either side where it's fallen to 1/√2 of
    it, the amplification factor AF = N_c/(N₂ - N₁) (API 684's), ζ = 1/(2 AF). One sensor, one mode.
  - *Phase slope* (`phase_slope`): the lag climbs fastest through a critical, dφ/dΩ = 1/(ζΩ_n) there (in rad and the
    same speed units), so the speed of the steepest climb is the critical and ζ = 1/(Ω_n dφ/dΩ) there. The slope is a
    straight line fitted over `SLOPE_POINTS` vectors. A real factor (Ω²) doesn't move a phase; a constant added (an
    uncompensated slow roll) does.
  - *Circle fit* (`circle`): the vectors trace a circle through a critical (Kennedy–Pancu); the angles about its
    fitted center give Ω_n and ζ together (`identification._circle_parameters`). A constant added only moves the
    circle.
  - *LSCF* (`lscf`): a common denominator fitted to one sensor or to all of them at once
    (`identification.lscf`, PolyMAX's least-squares complex frequency domain), at every order to `MAX_ORDER`, its
    poles chosen from the stabilization diagram (`run_select`, unless the reader picks them), then their residues
    and two residual terms (`lsfd`). A run's vectors aren't a fixed-pole system's: its pole holds its frequency as
    the order grows but its fitted damping wanders, so `identification.auto_select`'s columns of poles stable in
    frequency *and* damping are rare and turn on rounding (found on 3 noise seeds in 10, #705). `run_select` takes
    columns of poles stable in frequency over `identification.AUTO_RUN` orders, each column no wider than 2
    `identification.STABLE_FREQ` (so neighbors can't chain into one; a chain too wide is split at its widest gap),
    and its pole nearest the column's median in frequency and damping. A column counts its orders, not its poles: two poles of one order in it (the ringing after a fast
    critical gives such pairs) don't cut it in two (which circled one mode twice, or missed it, #705 walkthrough
    note 5). Each mode used carries its column's span (`SpeedFit.spans`, `column_span`, the reader's picks too):
    how many orders it held its frequency over, and how many of its poles held their damping too
    (`SpeedFit.damped`). The leg's reading is the column with the most poles stable in damping too, the longer
    first on a tie: what a tester looks for. Measured on the walkthrough's case over six noise seeds (#705), it
    finds the critical every time; the longest column doesn't (a run's critical wanders over 2 % between orders,
    so its poles fall into two columns while a narrow computational mode, ζ 0.35 %, stacks up longer: stable in
    frequency, never in damping), nor each mode's share of the response (close modes' large, canceling residues). The numerators
    and residues are complex (`real=False`), as a force turning with the shaft gives.
  Each found mode (`Found`) has its damped critical speed (rpm, where its damped frequency meets 1X), its ζ, and its
  shape at the sensors: the vectors at its peak for the single-mode methods, LSFD's residues for LSCF.
- **Compared** (`compare`): each exact critical (`rotor_builder_sweep.Critical`, the mode's damped frequency meeting
  1X, and its ζ there) against the found mode nearest it.
- **MAC against speed** (`mac_by_speed`): the measured vectors at each speed (an operating deflection shape, the
  velocities integrated) against each exact whirl mode at that speed, read by the same sensors, by the complex MAC
  |aᴴb|²/(aᴴa bᴴb); `shape_mac` one found shape against the exact modes at its critical.

What isn't here: a fixed-pole fit to modes whose poles move with the speed (gyroscopic disks, oil films) is the
model's own limit, and the page shows it, not this module.

Working on it
-------------
Qt-free. `tests/test_rotor_fits.py` checks every method on the steady vectors (the exact curve: the criticals and ζ
come back) and on a run (biased: up reads late, down early), LSCF one sensor against all, the weighting and the
compensation's effect, `compare`'s pairing and the MAC against speed (high at each critical, against its own mode).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import numpy as np

from . import identification as ident
from .rotor_builder import RPM, Assembly, modes
from .rotor_builder_sweep import Critical
from .rotor_measurements import Kind, Sensor, integrate, rows
from .rotor_sweep import lag_degrees

SLOPE_POINTS = 5  # vectors a phase slope is fitted over
MAX_ORDER = 24  # LSCF's highest order
MATCH = 0.1  # a found mode further than this share of the critical's speed from it isn't that critical
MAC_BRANCHES = 6  # exact modes the MAC against speed compares with
CIRCLE_ZETA = (1e-5, 0.9)  # a circle fit's ζ outside these ran to its bounds: there was no circle to fit
FLAT = 0.5  # a phase slope's ζ above this: the phase barely climbs, no critical in the band for that sensor


class Weight(enum.Enum):
    NONE = "As measured"
    UNBALANCE = "Over Ω² (unbalance)"


class Method(enum.Enum):
    HALF_POWER = "Half-power"
    PHASE_SLOPE = "Phase slope"
    CIRCLE = "Circle fit"
    LSRF = "LSRF (rational fraction)"  # LSCF's model in s, not z: to compare with it (#705 PR I)
    LSCF = "LSCF (PolyMAX)"
    SWEPT = "Swept (run modeled)"  # `core/rotor_swept_fit.py`: needs the legs' ramps, so the page fits it, not `fit`


SINGLE = (Method.HALF_POWER, Method.PHASE_SLOPE, Method.CIRCLE)  # one sensor, one mode
POLES = (Method.LSRF, Method.LSCF)  # a common denominator: a stabilization diagram, all sensors or one


@dataclass(frozen=True, eq=False)
class Prepared:
    """The vectors as fitted: speeds ascending (rpm), (n, sensors), displacements where integrated, weighted."""

    rpm: np.ndarray
    vectors: np.ndarray
    weight: Weight

    def band(self, lo: float, hi: float) -> np.ndarray:
        return (self.rpm >= lo) & (self.rpm <= hi)


def prepare(
    rpm: np.ndarray,
    vectors: np.ndarray,
    sensors: tuple[Sensor, ...],
    slow_roll: np.ndarray | None = None,
    slow_rpm: float = 0.0,
    integrated: bool = True,
    weight: Weight = Weight.UNBALANCE,
) -> Prepared:
    """A leg's vectors ready to fit: sorted, velocities integrated (`integrated`), the slow-roll vector (measured at
    `slow_rpm`) taken off if given, then weighted."""
    order = np.argsort(rpm, kind="stable")
    r, V = np.asarray(rpm, dtype=float)[order], np.array(vectors, dtype=complex)[order]
    velocity = np.array([s.kind is Kind.VELOCITY for s in sensors])
    slow = None if slow_roll is None else np.array(slow_roll, dtype=complex)
    if integrated and velocity.any():
        V[:, velocity] = integrate(V[:, velocity], r)
        if slow is not None:
            slow[velocity] = integrate(slow[None, velocity], np.array([slow_rpm]))[0]
    if slow is not None:
        V = V - slow[None, :]
    if weight is Weight.UNBALANCE:
        V = V / ((r * RPM) ** 2)[:, None]
    return Prepared(r, V, weight)


@dataclass(frozen=True, eq=False)
class Found:
    rpm: float  # the damped critical speed: where its damped frequency meets 1X
    zeta: float
    shape: np.ndarray  # (sensors,) complex, at the sensors
    sensor: int | None = None  # the sensor a single-sensor fit used


@dataclass(frozen=True, eq=False)
class Inputs:
    """What a single-sensor method read off the data, to draw on its plot (#705 note 6), in the prepared vectors'
    units: half-power's peak (rpm, |V|) and its half-power speeds (None: that side not reached); phase slope's
    steepest point (rpm, lag in degrees, unwrapped as fitted), its slope (degrees per rpm) and the speeds it fitted
    it over; the circle fit's points (their vectors), its circle (center, radius) and the vector nearest its Ω_n."""

    peak: tuple[float, float] | None = None
    half: tuple[float | None, float | None] = (None, None)
    steep: tuple[float, float, float] | None = None
    window: tuple[float, float] | None = None
    points: np.ndarray | None = None
    circle: tuple[complex, float] | None = None
    resonance: complex | None = None


@dataclass(eq=False)
class SpeedFit:
    method: Method
    found: list[Found]
    curve: tuple[np.ndarray, np.ndarray] | None = None  # (rpm, vectors (n, sensors)): LSCF's synthesized fit
    stabilization: ident.Stabilization | None = None
    chosen: list[tuple[int, int]] = field(default_factory=list)  # LSCF: the diagram's poles used, (order, index)
    spans: list[int] = field(default_factory=list)  # LSCF: each found mode's column, in orders (`column_span`)
    damped: list[int] = field(default_factory=list)  # LSCF: each found mode's column's poles stable in damping too
    # What went wrong, as codes the page words: "few" (too few vectors in the band), "edge" (the peak or the
    # steepest climb at the band's edge), "no climb" / "flat" (the phase doesn't climb, or barely: no critical this
    # sensor sees), "no circle" (the fit ran to its bounds: half-power's values kept), "unstable" (no pole picked);
    # LSFD's own sentences pass through.
    notes: list[str] = field(default_factory=list)
    inputs: Inputs | None = None  # the single-sensor methods: what they read, to draw (#705 note 6)


# ------------------------------------------------------------------ single-sensor methods
def _peak(p: Prepared, sensor: int, lo: float, hi: float) -> tuple[np.ndarray, int] | None:
    idx = np.flatnonzero(p.band(lo, hi))
    if idx.size < 3:
        return None
    k = int(np.argmax(np.abs(p.vectors[idx, sensor])))
    return idx, int(idx[k])


def half_power(p: Prepared, sensor: int, lo: float, hi: float) -> SpeedFit:
    """API 684's half-power: AF = N_c/(N₂ - N₁), ζ = 1/(2 AF), on one sensor's amplitude in the band."""
    out = SpeedFit(Method.HALF_POWER, [])
    got = _peak(p, sensor, lo, hi)
    if got is None:
        out.notes.append("few")
        return out
    idx, k = got
    mag = np.abs(p.vectors[idx, sensor])
    zeta = ident.half_power_damping(p.rpm[idx], mag, int(k - idx[0]))
    out.inputs = Inputs(
        peak=(float(p.rpm[k]), float(mag[k - idx[0]])), half=ident.half_power_points(p.rpm[idx], mag, int(k - idx[0]))
    )
    if zeta is None:
        out.notes.append("edge")
        return out
    out.found.append(Found(float(p.rpm[k]), zeta, p.vectors[k].copy(), sensor))
    return out


def amplification(zeta: float) -> float:
    """API 684's amplification factor, 1/(2ζ)."""
    return 1.0 / (2.0 * zeta) if zeta > 0 else math.inf


def phase_slope(p: Prepared, sensor: int, lo: float, hi: float) -> SpeedFit:
    """The critical where the lag climbs fastest, ζ = 1/(Ω_n dφ/dΩ) there (φ in rad, Ω in rpm)."""
    out = SpeedFit(Method.PHASE_SLOPE, [])
    idx = np.flatnonzero(p.band(lo, hi))
    if idx.size < SLOPE_POINTS + 2:
        out.notes.append("few")
        return out
    r = p.rpm[idx]
    phi = np.radians(lag_degrees(p.vectors[idx, sensor]))
    half = SLOPE_POINTS // 2
    slopes = np.array(
        [np.polyfit(r[i - half : i + half + 1], phi[i - half : i + half + 1], 1)[0] for i in range(half, r.size - half)]
    )
    j = int(np.argmax(slopes))
    i = j + half
    out.inputs = Inputs(
        steep=(float(r[i]), float(np.degrees(phi[i])), float(np.degrees(slopes[j]))),
        window=(float(r[i - half]), float(r[i + half])),
    )
    if slopes[j] <= 0:
        out.notes.append("no climb")
        return out
    if j in (0, slopes.size - 1):
        out.notes.append("edge")
    if 1.0 / (r[i] * slopes[j]) > FLAT:
        out.notes.append("flat")
    out.found.append(Found(float(r[i]), 1.0 / (r[i] * slopes[j]), p.vectors[idx[i]].copy(), sensor))
    return out


def circle(p: Prepared, sensor: int, lo: float, hi: float) -> SpeedFit:
    """Kennedy–Pancu on one sensor: Ω_n and ζ from the angles about the circle's center, started from the
    half-power values."""
    out = SpeedFit(Method.CIRCLE, [])
    start = half_power(p, sensor, lo, hi)
    if not start.found:
        out.notes += start.notes
        return out
    f0 = start.found[0]
    idx = np.flatnonzero(p.band(lo, hi) & (np.abs(p.rpm - f0.rpm) <= max(3.0 * f0.zeta * f0.rpm, 1e-9)))
    if idx.size < ident.MIN_CIRCLE_POINTS:
        out.notes.append("few")
        out.found.append(Found(f0.rpm, f0.zeta, f0.shape, sensor))
        return out
    w = p.rpm[idx] * RPM
    wr, zeta = ident._circle_parameters(w, p.vectors[idx, sensor], f0.rpm * RPM, f0.zeta)
    k = int(np.argmin(np.abs(p.rpm - wr / RPM)))
    out.inputs = Inputs(
        points=p.vectors[idx, sensor].copy(),
        circle=ident.fit_circle(p.vectors[idx, sensor]),
        resonance=complex(p.vectors[k, sensor]),
    )
    if not (lo <= wr / RPM <= hi and CIRCLE_ZETA[0] < zeta < CIRCLE_ZETA[1]):  # ran to its bounds: no circle
        out.notes.append("no circle")
        out.found.append(Found(f0.rpm, f0.zeta, f0.shape, sensor))
        return out
    rpm = wr / RPM * math.sqrt(max(1.0 - zeta**2, 0.0))  # the damped crossing
    out.found.append(Found(rpm, zeta, p.vectors[k].copy(), sensor))
    return out


# ------------------------------------------------------------------ LSCF
def _held(stab: ident.Stabilization) -> list[tuple[float, int, int]]:
    """(|λ|, order, index) of every pole stable in frequency and not overdamped, by frequency."""
    return sorted(
        (abs(lam), order, i)
        for k, order in enumerate(stab.orders)
        for i, (lam, st) in enumerate(zip(stab.poles[k], stab.status[k]))
        if st in (ident.Stability.FREQUENCY, ident.Stability.STABLE) and 0 < -lam.real / abs(lam) <= ident.MAX_ZETA
    )


def columns(stab: ident.Stabilization) -> list[list[tuple[float, int, int]]]:
    """The held poles in columns, each no wider than 2 STABLE_FREQ; an order may sit in one twice. Chained where
    each is within STABLE_FREQ of the next, then a chain too wide split at its widest gap, again until each fits: the
    columns part where the poles do, not where a window from the lowest happens to end."""
    held = _held(stab)
    chains: list[list[tuple[float, int, int]]] = []
    for item in held:
        if chains and item[0] - chains[-1][-1][0] <= ident.STABLE_FREQ * item[0]:
            chains[-1].append(item)
        else:
            chains.append([item])
    columns: list[list[tuple[float, int, int]]] = []
    while chains:
        c = chains.pop()
        if len(c) < 2 or c[-1][0] - c[0][0] <= 2 * ident.STABLE_FREQ * c[-1][0]:
            columns.append(c)
            continue
        j = int(np.argmax(np.diff([w for w, _, _ in c])))  # the widest gap
        chains += [c[: j + 1], c[j + 1 :]]
    return sorted(columns, key=lambda c: c[0][0])


def run_select(stab: ident.Stabilization) -> list[tuple[int, int]]:
    """(order, index) of one pole per column of a run's stabilization diagram (see the module's docstring)."""
    chosen = []
    for col in columns(stab):
        if len({order for _, order, _ in col}) < ident.AUTO_RUN:  # its orders, not its poles
            continue
        chosen.append(middle(stab, col))
    return chosen


def middle(stab: ident.Stabilization, col: list[tuple[float, int, int]]) -> tuple[int, int]:
    """The column's pole nearest its median in frequency and damping together, each over the column's own spread
    (median absolute deviation): by frequency alone, a stray pole beside the column at another damping can win."""
    lam = np.array([stab.pole(order, i) for _, order, i in col])
    w, z = np.abs(lam), np.log(-lam.real / np.abs(lam))

    def spread(x: np.ndarray) -> np.ndarray:
        d = np.abs(x - np.median(x))
        return d / (np.median(d) or 1.0)

    score = spread(w) + spread(z)
    k = min(range(len(col)), key=lambda j: (score[j], -col[j][1]))
    return col[k][1], col[k][2]


def column_span(stab: ident.Stabilization, order: int, i: int) -> tuple[int, int]:
    """The pole (order, index)'s column: how many orders it held its frequency over, and how many of its poles held
    their damping too ((0, 0): it isn't held)."""
    for col in columns(stab):
        if any(o == order and j == i for _, o, j in col):
            both = sum(stab.status[stab.orders.index(o)][j] is ident.Stability.STABLE for _, o, j in col)
            return len({o for _, o, _ in col}), both
    return 0, 0


def lscf(
    p: Prepared,
    sensors: list[int],
    lo: float,
    hi: float,
    picks: list[tuple[int, int]] | None = None,
    max_order: int = MAX_ORDER,
    method: Method = Method.LSCF,
) -> SpeedFit:
    """LSCF (or LSRF, `method`) + LSFD on `sensors` (one, or all) over the band: complex numerators and residues.
    The poles are the stabilization diagram's `picks` ((order, index), the reader's), or `run_select`'s."""
    out = SpeedFit(method, [])
    mask = p.band(lo, hi)
    if mask.sum() < 4:
        out.notes.append("few")
        return out
    f = p.rpm / 60.0  # the 1X frequency, Hz
    H = p.vectors[:, sensors]
    band = (lo / 60.0, hi / 60.0)
    stab = (ident.lsrf if method is Method.LSRF else ident.lscf)(f, H, band, max_order, real=False)
    out.stabilization = stab
    chosen = (
        [(o, i) for o, i in picks if o in stab.orders and i < len(stab.poles[stab.orders.index(o)])]
        if picks
        else run_select(stab)
    )
    out.chosen = list(chosen)
    held = [column_span(stab, order, i) for order, i in chosen]
    out.spans, out.damped = [a for a, _ in held], [b for _, b in held]
    if not chosen:
        out.notes.append("unstable")
        return out
    poles = [stab.pole(order, i) for order, i in chosen]
    fit = ident.lsfd(f, H, band, poles, real=False)
    out.notes += fit.notes
    full = np.zeros((len(poles), p.vectors.shape[1]), dtype=complex)
    for k, m in enumerate(fit.modes):
        full[k, sensors] = m.plus
        out.found.append(Found(m.fd_hz * 60.0, m.zeta, full[k].copy(), sensors[0] if len(sensors) == 1 else None))
    r = p.rpm[mask]
    curve = np.full((r.size, p.vectors.shape[1]), np.nan, dtype=complex)
    curve[:, sensors] = fit.synthesize(r / 60.0)
    out.curve = (r, curve)
    return out


def fit(
    p: Prepared, method: Method, sensors: list[int], lo: float, hi: float, picks: list[tuple[int, int]] | None = None
) -> SpeedFit:
    """A fit by `method` over the band: a single-sensor method on `sensors[0]`, LSCF on all of `sensors` (with the
    reader's `picks`, if any)."""
    if method in POLES:
        return lscf(p, sensors, lo, hi, picks, method=method)
    if method is Method.SWEPT:
        raise ValueError("the swept fit models the run: `rotor_swept_fit.swept`, not one leg's vectors")
    single = {Method.HALF_POWER: half_power, Method.PHASE_SLOPE: phase_slope, Method.CIRCLE: circle}[method]
    return single(p, sensors[0], lo, hi)


# ------------------------------------------------------------------ against the exact rotor
@dataclass(frozen=True)
class Comparison:
    critical: Critical
    found: Found | None  # None: missed

    @property
    def rpm_error(self) -> float:
        """The found critical less the exact, as a share of it."""
        return math.nan if self.found is None else self.found.rpm / self.critical.rpm - 1.0

    @property
    def zeta_error(self) -> float:
        return math.nan if self.found is None else self.found.zeta / self.critical.zeta - 1.0


def compare(
    found: list[Found], criticals: tuple[Critical, ...], lo: float = 0.0, hi: float = math.inf
) -> list[Comparison]:
    """Each exact critical in the band with the found mode nearest it (within MATCH of its speed), each found mode
    used once, nearest pairs first."""
    crit = [c for c in criticals if lo <= c.rpm <= hi]
    pairs = sorted(
        ((abs(f.rpm - c.rpm) / c.rpm, i, j) for i, c in enumerate(crit) for j, f in enumerate(found)),
        key=lambda t: t[0],
    )
    taken_c: dict[int, int] = {}
    taken_f: set[int] = set()
    for gap, i, j in pairs:
        if gap > MATCH or i in taken_c or j in taken_f:
            continue
        taken_c[i] = j
        taken_f.add(j)
    return [Comparison(c, found[taken_c[i]] if i in taken_c else None) for i, c in enumerate(crit)]


def _mac(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.real(np.vdot(a, a) * np.vdot(b, b)))
    return float(abs(np.vdot(a, b)) ** 2 / den) if den > 0 else 0.0


def _displacement_rows(assembly: Assembly, sensors: tuple[Sensor, ...]) -> np.ndarray:
    """Every sensor's row read on q: a velocity transducer's as the displacement it integrates to."""
    return rows(assembly.rotor, sensors)


@dataclass(frozen=True, eq=False)
class SpeedMac:
    rpm: np.ndarray  # (n,)
    mac: np.ndarray  # (n, branches): each speed's measured vectors against each exact mode there
    hz: np.ndarray  # (n, branches): the exact modes' damped frequencies
    whirl: np.ndarray  # (n, branches)


def mac_by_speed(
    assembly: Assembly, sensors: tuple[Sensor, ...], p: Prepared, branches: int = MAC_BRANCHES
) -> SpeedMac:
    """The MAC of the measured vectors (displacements: `prepare(..., integrated=True)`) at each speed with each exact
    whirl mode at that speed, read by the same sensors. Weighting doesn't change it (a real factor a row)."""
    C = _displacement_rows(assembly, sensors)
    basis = None if assembly.films else assembly.basis(0.5 * float(p.rpm.max(initial=0.0)) * RPM)
    n = p.rpm.size
    mac, hz, whirl = np.zeros((n, branches)), np.full((n, branches), np.nan), np.zeros((n, branches))
    for i, r in enumerate(p.rpm):
        w = r * RPM
        m = modes(assembly, w, assembly.basis(w) if assembly.films else basis)
        k = min(branches, m.hz.size)
        exact = C @ m.shapes[:, :k]
        mac[i, :k] = [_mac(p.vectors[i], exact[:, j]) for j in range(k)]
        hz[i, :k], whirl[i, :k] = m.hz[:k], m.whirl[:k]
    return SpeedMac(p.rpm, mac, hz, whirl)


GRID_POINTS = 120  # the exact modes' speed grid: this many evenly over the run
GRID_NEAR = 30  # and this many more within GRID_SPAN of each critical, where the MAC turns fastest
GRID_SPAN = 0.08


def grid_speeds(top_rpm: float, criticals: list[float]) -> np.ndarray:
    """The speeds (rpm) the exact modes are solved at once a run: evenly up to the top, denser near each critical."""
    parts = [np.linspace(0.0, top_rpm, GRID_POINTS)[1:]]
    parts += [np.linspace((1 - GRID_SPAN) * c, (1 + GRID_SPAN) * c, GRID_NEAR) for c in criticals if 0 < c < top_rpm]
    r = np.unique(np.concatenate(parts))
    return r[(r > 0) & (r <= top_rpm)]


@dataclass(frozen=True, eq=False)
class ExactGrid:
    """The exact whirl modes solved once on a speed grid (`grid_speeds`), read at every sensor: a MAC against the
    speed reads them here, not solving the rotor again each redraw (#705: 226 ms a call on the MAC tab)."""

    rpm: np.ndarray  # (g,)
    shapes: np.ndarray  # (g, sensors, branches) complex
    hz: np.ndarray  # (g, branches), NaN past the modes there are
    whirl: np.ndarray  # (g, branches)


def exact_grid(assembly: Assembly, sensors: tuple[Sensor, ...], rpm: np.ndarray, branches: int) -> ExactGrid:
    C = _displacement_rows(assembly, sensors)
    basis = None if assembly.films else assembly.basis(0.5 * float(rpm.max(initial=0.0)) * RPM)
    g = rpm.size
    shapes = np.zeros((g, len(sensors), branches), dtype=complex)
    hz, whirl = np.full((g, branches), np.nan), np.zeros((g, branches))
    for i, r in enumerate(rpm):
        w = r * RPM
        m = modes(assembly, w, assembly.basis(w) if assembly.films else basis)
        k = min(branches, m.hz.size)
        shapes[i, :, :k] = C @ m.shapes[:, :k]
        hz[i, :k], whirl[i, :k] = m.hz[:k], m.whirl[:k]
    return ExactGrid(rpm, shapes, hz, whirl)


def mac_on_grid(grid: ExactGrid, p: Prepared, use: list[int]) -> SpeedMac:
    """`mac_by_speed` read off the grid: at each grid speed within the leg's, its nearest measured vector against
    each exact mode there, over the sensors `use`."""
    if not p.rpm.size:
        return SpeedMac(p.rpm, np.zeros((0, grid.hz.shape[1])), np.zeros((0, grid.hz.shape[1])), np.zeros((0, 0)))
    inside = np.flatnonzero((grid.rpm >= p.rpm.min()) & (grid.rpm <= p.rpm.max()))
    near = np.clip(np.searchsorted(p.rpm, grid.rpm[inside]), 1, p.rpm.size - 1)
    near -= (grid.rpm[inside] - p.rpm[near - 1]) < (p.rpm[near] - grid.rpm[inside])
    branches = grid.hz.shape[1]
    mac = np.zeros((inside.size, branches))
    for row, (i, j) in enumerate(zip(inside, near)):
        for b in range(branches):
            if np.isfinite(grid.hz[i, b]):
                mac[row, b] = _mac(p.vectors[j, use], grid.shapes[i, use, b])
    return SpeedMac(grid.rpm[inside], mac, grid.hz[inside], grid.whirl[inside])


def auto_mac(assembly: Assembly, sensors: tuple[Sensor, ...], criticals: list[Critical], use: list[int]) -> np.ndarray:
    """The AutoMAC of the exact modes at their own criticals, read at the sensors `use` (N, N): how far those
    sensors tell the modes apart (1 off the diagonal: two modes they can't)."""
    C = _displacement_rows(assembly, sensors)[use]
    cols = []
    for c in criticals:
        w = c.rpm * RPM
        m = modes(assembly, w, assembly.basis(w) if assembly.films else None)
        cols.append(C @ m.shapes[:, c.branch])
    n = len(cols)
    return np.array([[_mac(cols[i], cols[j]) for j in range(n)] for i in range(n)])


def shape_mac(
    assembly: Assembly, sensors: tuple[Sensor, ...], found: Found, branches: int = MAC_BRANCHES
) -> np.ndarray:
    """A found shape's MAC with each exact whirl mode at its critical speed (branches,), read by the same sensors;
    NaN for a shape at one sensor."""
    C = _displacement_rows(assembly, sensors)
    m = modes(assembly, found.rpm * RPM, None if not assembly.films else assembly.basis(found.rpm * RPM))
    k = min(branches, m.hz.size)
    exact = C @ m.shapes[:, :k]
    use = np.abs(found.shape) > 0  # a single sensor's LSCF fills only its own entry
    out = np.full(branches, np.nan)
    if use.sum() < 2:  # one entry: any shape matches it
        return out
    out[:k] = [_mac(found.shape[use], exact[use, j]) for j in range(k)]
    return out
