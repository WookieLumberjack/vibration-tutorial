"""Duffing oscillator: a mass on a spring that stiffens (or softens) as it stretches, and may pulse.

    m x'' + c x' + k (1 + mu cos phi) x + k3 x^3 = F cos(phi) + noise,   phi' = Omega(t)

The pump mu makes the linear stiffness pulse at the drive's frequency (parametric
excitation: the Mathieu equation, with k3 = 0 and F = 0); the noise is a small random
force, so a state the pump makes unstable has something to grow from.

k3 > 0 hardens the spring, k3 < 0 softens it. A softening spring's potential
has a hilltop at the escape amplitude sqrt(k / -k3): past it the spring pushes
outward, and a mass carried over it runs away.

Harmonic balance keeps the first harmonic, x = a cos(phi - theta). The cubic's
first harmonic is (3/4) k3 a^3 cos(phi - theta), so the spring acts as one of
stiffness kappa(a) = k + (3/4) k3 a^2, and

    (kappa(a) - m Omega^2) a = F cos(theta),   c Omega a = F sin(theta).

Squared and added, G(s) = s [(kappa - m Omega^2)^2 + c^2 Omega^2] = F^2 with
s = a^2: a cubic in s, so at one frequency there can be one steady amplitude
or three. With three, the middle one is unstable (a saddle of the averaged
equations: their trace is -c/m < 0 and their determinant has the sign of
dG/ds), and the outer two are both stable, so the amplitude a sweep finds
depends on where it came from. A branch ends where dG/ds = 0 (a fold), and the
response jumps from there to the other stable branch. The backbone,
m Omega^2 = kappa(a), is the free oscillation's frequency at amplitude a,
which the curve leans along.

Parametrized by the amplitude, the response is two branches of
Omega^2 at each a (a quadratic), which meet at the curve's tip: that traces
the whole curve, unstable middle included, in one pass (`response_curve`).

Pumped, the mass's rest is unstable inside tongues of (Omega, mu) round
Omega = 2 omega_n / n, where it swings at Omega / 2 (n = 1), Omega (n = 2), ...
Harmonic balance on x = a cos(phi/2 - theta) gives the first tongue's response,

    (kappa(a) - m Omega^2 / 4)^2 + (c Omega / 2)^2 = (mu k / 2)^2,

in closed form for a^2 (`parametric_amplitudes`): rest outside the tongue,
growing without bound inside it on a linear spring, and settling on a cubic
spring's branch where kappa(a) has detuned it. Floquet theory gives the whole
chart (`floquet_growth`): the largest multiplier of the linear equation over a
pump period, for every (Omega, mu) at once.

The simulator steps the linear part exactly (first-order hold, as the chain's
simulator does) and treats the cubic's and the pump's forces as an input, linear
over the step, whose end value depends on where the step ends: one scalar Newton
solve per step. The step resolves the drive and the spring's stiffness at the
largest amplitude in reach.

Working on it
-------------
`core/duffing.py` (the *Duffing & Mathieu* page, `native/app/src/duffing_page.rs`, its own single-DOF model, not the chain):
harmonic balance traced by amplitude (`response_curve`: the two roots in Ω² at each a, joined at the tip, so
the unstable branch is one curve with the rest), stability by the sign of dG/ds, folds refined by `brentq`.
`DuffingSimulator` keeps the exact FOH update for the linear part and puts the cubic's force in as the input,
linear over the step, its end value by scalar Newton; second order (a test checks the error quarters with the
step), so the step resolves the stiffness at `REACH` times the largest amplitude in sight. An advance plans the
drive first (`Drive.plan`, a leg at a time, the same numbers as `Drive.advance`, which a test checks), steps
the motion in Rust where it's built (`native.NewtonSteps` with a `cubic` law; `_steps_reference` is the Python,
and `tests/test_native.py` compares them on every preset), then sums each closed cycle's harmonics
(`_cycles`), and returns the drive's phase unwrapped at every sample (`Samples.phase`, from `turned`: the
live model's record keeps it, `view_models/live_duffing.py`). Each drive cycle's
first and half harmonics (`Cycle`, both over the cycle and the one before, so a ½X swing doesn't leak into the
1X) are what the page plots against harmonic balance; Poincaré dots only while the frequency is held. The pump
μ (k(1 + μ cos φ), sharing the drive's phase) goes into the same Newton remainder;
`parametric_amplitudes`/`parametric_curve` are its first tongue's harmonic balance in closed form,
`floquet_growth` the Ince–Strutt chart (RK4 of every cell at once, the multipliers from the monodromy matrix:
it depends on ζ alone). A pumped state needs `noise` (a seeded random force) to leave rest; a linear spring
inside a tongue grows to `RUNAWAY` and the page pauses. `tests/test_duffing.py` checks the presets' numbers.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import scipy.linalg
import scipy.optimize

from . import native
from .foh import foh_discretize
from .ode import rk4_step
from .xoshiro import Xoshiro

TWO_PI = 2.0 * math.pi
MAX_STEP = 0.01  # s
STEPS_PER_PERIOD = 64  # of the drive, or of the stiffest the spring gets
MAX_STEPS_PER_ADVANCE = 100_000
REACH = 1.5  # the step resolves the stiffness at this many times the largest amplitude in sight
NEWTON_ITERATIONS = 12
ESCAPED = 2.0  # a softening spring's mass this many times the escape amplitude out has run away
RUNAWAY = 1e3  # m: past this a spring with nothing to stop it (pumped, linear) has grown without bound
NOISE_SEED = 2  # the pump's noise; see `pump_point` on how a seed sways a point near the tongue


@dataclass(frozen=True)
class Duffing:
    """The oscillator and the drive's amplitude: SI throughout (kg, N/m, N·s/m, N/m³, N)."""

    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 1.0
    cubic: float = 1e5  # k3: > 0 hardening, < 0 softening
    force: float = 2.0  # the drive's amplitude F
    pump: float = 0.0  # mu: the linear stiffness is k (1 + mu cos phi)
    noise: float = 0.0  # N rms, a random force at each step

    def __post_init__(self) -> None:
        if self.mass <= 0:
            raise ValueError("the mass must be positive")
        if min(self.stiffness, self.damping, self.force, self.pump, self.noise) < 0:
            raise ValueError("stiffness, damping, force, pump and noise must be non-negative")
        if self.cubic < 0 and self.stiffness <= 0:
            raise ValueError("a softening spring needs a linear stiffness to soften")

    def with_(self, **changes) -> Duffing:
        return dataclasses.replace(self, **changes)

    @property
    def natural_hz(self) -> float:
        """The small-amplitude natural frequency (Hz), sqrt(k/m) / 2 pi."""
        return math.sqrt(self.stiffness / self.mass) / TWO_PI

    @property
    def zeta(self) -> float:
        """The damping ratio c / (2 sqrt(k m)) (inf with no linear spring)."""
        return self.damping / (2.0 * math.sqrt(self.stiffness * self.mass)) if self.stiffness > 0 else math.inf

    @property
    def escape(self) -> float:
        """A softening spring's escape amplitude (m), its potential's hilltop; inf for a hardening one.

        The force k x + k3 x^3 peaks at 1/sqrt(3) of it and is back to zero there.
        """
        return math.sqrt(self.stiffness / -self.cubic) if self.cubic < 0 else math.inf

    def restoring(self, x):
        """The spring's force k x + k3 x^3 (N)."""
        return self.stiffness * x + self.cubic * x**3

    def potential(self, x):
        """The spring's energy k x^2 / 2 + k3 x^4 / 4 (J)."""
        return 0.5 * self.stiffness * x**2 + 0.25 * self.cubic * x**4

    def kappa(self, a):
        """The spring's stiffness to the first harmonic at amplitude a: k + (3/4) k3 a^2 (N/m)."""
        return self.stiffness + 0.75 * self.cubic * np.square(a)

    def backbone_hz(self, a):
        """The free oscillation's frequency at amplitude a (Hz), by harmonic balance; NaN past kappa = 0."""
        kap = np.asarray(self.kappa(a), dtype=float)
        with np.errstate(invalid="ignore"):
            return np.where(kap >= 0, np.sqrt(np.maximum(kap, 0.0) / self.mass), np.nan) / TWO_PI

    def amplitude_of(self, energy: float) -> float:
        """The amplitude (m) a free oscillation with this much energy (J) swings to (inf past a hilltop)."""
        k, k3 = self.stiffness, self.cubic
        if energy <= 0:
            return 0.0
        if k3 == 0:
            return math.sqrt(2.0 * energy / k) if k > 0 else math.inf
        disc = 0.25 * k * k + k3 * energy
        if disc < 0:
            return math.inf  # over the softening spring's hilltop
        s = (-0.5 * k + math.sqrt(disc)) / (0.5 * k3)
        return math.sqrt(s) if s >= 0 else math.inf


# ------------------------------------------------------------------ harmonic balance
def _g_terms(osc: Duffing, omega, s):
    """G(s) - F^2 and dG/ds at frequency omega (rad/s), s = a^2."""
    alpha = osc.kappa(np.sqrt(s)) - osc.mass * omega**2
    damp = (osc.damping * omega) ** 2
    return s * (alpha**2 + damp) - osc.force**2, alpha**2 + damp + 1.5 * osc.cubic * s * alpha


def amplitudes(osc: Duffing, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """The steady amplitudes (m) at one frequency, smallest first, and whether each is stable.

    The real positive roots of G(a^2) = F^2, below a softening spring's escape amplitude.
    """
    w = TWO_PI * freq_hz
    alpha = osc.stiffness - osc.mass * w * w
    beta = 0.75 * osc.cubic
    lin = alpha * alpha + (osc.damping * w) ** 2
    if osc.force == 0:
        return np.zeros(1), np.ones(1, dtype=bool)
    if beta == 0:
        s = np.array([osc.force**2 / lin]) if lin > 0 else np.empty(0)
    else:
        roots = np.roots([beta * beta, 2 * alpha * beta, lin, -(osc.force**2)])
        s = np.sort(roots[(np.abs(roots.imag) <= 1e-9 * np.abs(roots).max()) & (roots.real > 0)].real)
    a = np.sqrt(s)
    a = a[a < osc.escape]
    return a, _g_terms(osc, w, a * a)[1] > 0


def steady_phase(osc: Duffing, freq_hz: float, a: float) -> float:
    """The lag theta (rad) of the steady response x = a cos(phi - theta) of amplitude a at freq_hz."""
    w = TWO_PI * freq_hz
    return math.atan2(osc.damping * w * a, (float(osc.kappa(a)) - osc.mass * w * w) * a)


@dataclass
class Fold:
    """Where a stable branch ends: the response jumps from `amplitude` to `lands_at` (m) at freq_hz."""

    freq_hz: float
    amplitude: float
    lands_at: float

    @property
    def down(self) -> bool:
        return self.lands_at < self.amplitude


@dataclass
class ResponseCurve:
    """The harmonic-balance response: pieces of the curve, each all stable or all unstable, and its folds."""

    pieces: list[tuple[np.ndarray, np.ndarray, bool]]  # (Hz, m, stable); neighbors share an end point
    folds: list[Fold]
    tip: float  # the largest amplitude on the curve (m); inf if it runs off (no damping)

    @property
    def peak(self) -> float:
        """The largest amplitude drawn (m)."""
        return max((float(np.nanmax(a)) for _, a, _ in self.pieces if a.size), default=0.0)

    def band(self) -> tuple[float, float] | None:
        """The frequencies (Hz) between which two stable amplitudes coexist, if any."""
        if len(self.folds) < 2:
            return None
        f = sorted(fold.freq_hz for fold in self.folds)
        return f[0], f[-1]


def _first_root(fun, xs: np.ndarray) -> float | None:
    """The first sign change of fun along the grid xs, refined; None if it has none."""
    values = fun(xs)
    change = np.flatnonzero(np.sign(values[:-1]) * np.sign(values[1:]) <= 0)
    if not change.size:
        return None
    i = change[0]
    if values[i] == 0:
        return float(xs[i])
    return scipy.optimize.brentq(fun, xs[i], xs[i + 1], xtol=1e-14 * xs[i + 1], rtol=1e-12)


def response_curve(osc: Duffing, freq_max_hz: float, points: int = 1200) -> ResponseCurve:
    """The steady response from 0 to about freq_max_hz, by harmonic balance (see the module's notes).

    For each amplitude a, m^2 W^2 + (c^2 - 2 m kappa) W + kappa^2 - F^2 / a^2 = 0 in W = Omega^2.
    Its two roots meet at the tip (the discriminant's first zero), where the curve turns back.
    """
    m, c, F = osc.mass, osc.damping, osc.force
    if F <= 0:
        return ResponseCurve([], [], 0.0)
    w_max = TWO_PI * max(freq_max_hz, osc.natural_hz, 1e-6)

    def disc(a):
        return c**4 - 4 * m * osc.kappa(a) * c**2 + 4 * m * m * F * F / np.square(a)

    a_min = F / (m * (1.5 * w_max) ** 2 + osc.stiffness + abs(osc.cubic) * 1e-30) * 0.5
    if osc.cubic < 0:
        a_cap = 0.999 * osc.escape
    elif osc.cubic > 0:  # where the backbone passes 3 times the range
        a_cap = math.sqrt(max(m * (3 * w_max) ** 2 - osc.stiffness, 0.0) / (0.75 * osc.cubic))
    else:
        a_cap = 50.0 * F / osc.stiffness if osc.stiffness > 0 else 50.0 * F / (m * w_max**2)
    a_cap = max(a_cap, 4 * a_min)
    grid = np.geomspace(a_min, a_cap, 4 * points)
    tip = _first_root(disc, grid)
    a_end = tip if tip is not None else a_cap
    a = np.geomspace(a_min, a_end, points)
    if tip is not None:  # crowd the points toward the tip, where the branches turn
        a = np.unique(np.concatenate([a, a_end * (1 - np.geomspace(1e-7, 1 - a_min / a_end, points // 2))]))
        a[-1] = a_end
    kap = osc.kappa(a)
    b = c * c - 2 * m * kap
    d = np.maximum(disc(a), 0.0)  # b^2 - 4 m^2 (kappa^2 - F^2 / a^2)
    with np.errstate(invalid="ignore"):
        w2_plus = (-b + np.sqrt(d)) / (2 * m * m)
        w2_minus = (-b - np.sqrt(d)) / (2 * m * m)
    left = w2_minus > 0
    branches = []
    if left.any():  # Omega rising from 0, where kappa(a) a = F, to the tip
        w_left, a_left = np.sqrt(w2_minus[left]), a[left]
        a_static = _first_root(lambda y: osc.kappa(y) * y - F, a)
        if a_static is not None and a_static < a_left[0]:
            w_left, a_left = np.concatenate([[0.0], w_left]), np.concatenate([[a_static], a_left])
        branches.append((w_left, a_left))
    right = w2_plus > 0
    if tip is not None and branches:  # one curve: up the left branch, over the tip, down the right
        w = np.concatenate([branches[0][0], np.sqrt(w2_plus[right])[::-1]])
        aa = np.concatenate([branches[0][1], a[right][::-1]])
        branches = [(w, aa)]
    else:
        branches.append((np.sqrt(w2_plus[right])[::-1], a[right][::-1]))

    pieces: list[tuple[np.ndarray, np.ndarray, bool]] = []
    folds: list[Fold] = []
    for w, aa in branches:
        if w.size < 2:
            continue
        stable = _g_terms(osc, w, aa * aa)[1] > 0
        cuts = np.flatnonzero(stable[1:] != stable[:-1]) + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts, [w.size]])
        for s0, s1 in zip(starts, ends):
            lo = max(s0 - 1, 0)  # share the end point with the piece before, so the line is unbroken
            pieces.append((w[lo:s1] / TWO_PI, aa[lo:s1], bool(stable[s0])))
        for i in cuts:
            f_fold, a_fold = _fold_point(osc, w[i - 1], aa[i - 1], w[i], aa[i])
            others, _ = amplitudes(osc, f_fold)  # the fold's double root, and the branch it jumps to
            if others.size:
                folds.append(Fold(f_fold, a_fold, float(others[np.argmax(np.abs(others - a_fold))])))
    return ResponseCurve(pieces, folds, tip if tip is not None else math.inf)


def _fold_point(osc: Duffing, w0: float, a0: float, w1: float, a1: float) -> tuple[float, float]:
    """The fold between two neighboring points of the curve, where dG/ds = 0: (Hz, m).

    Found along the amplitude between them, each amplitude's frequency the root of the
    quadratic in Omega^2 nearer the line between the two points.
    """
    m, c, F = osc.mass, osc.damping, osc.force

    def point(a: float) -> float:
        kap = float(osc.kappa(a))
        b = c * c - 2 * m * kap
        d = math.sqrt(max(b * b - 4 * m * m * (kap * kap - F * F / (a * a)), 0.0))
        roots = [math.sqrt(max(r, 0.0)) for r in ((-b + d) / (2 * m * m), (-b - d) / (2 * m * m))]
        guess = w0 + (a - a0) / (a1 - a0) * (w1 - w0) if a1 != a0 else w0
        return min(roots, key=lambda w: abs(w - guess))

    def slope(a: float) -> float:
        return float(_g_terms(osc, point(a), a * a)[1])

    if a0 == a1 or slope(a0) * slope(a1) > 0:
        return 0.5 * (w0 + w1) / TWO_PI, 0.5 * (a0 + a1)
    a = scipy.optimize.brentq(slope, a0, a1, xtol=1e-15, rtol=1e-13)
    return point(a) / TWO_PI, a


def linear_response(osc: Duffing, freq_hz: np.ndarray) -> np.ndarray:
    """The amplitude (m) the spring would give without its cubic term: F / |k - m Omega^2 + i c Omega|."""
    w = TWO_PI * np.asarray(freq_hz, dtype=float)
    with np.errstate(divide="ignore"):
        return osc.force / np.abs(osc.stiffness - osc.mass * w * w + 1j * osc.damping * w)


# ------------------------------------------------------------------ parametric excitation
def gap_stiffness(k: float, gap: float, amplitude) -> np.ndarray:
    """A gap's describing function (the notes' *Other force laws*): the stiffness the first harmonic sees from a
    spring k behind a clearance `gap` either way, at swing `amplitude` (0 while it never closes, rising toward
    k as the gap becomes a small share of the swing)."""
    A = np.asarray(amplitude, dtype=float)
    r = np.divide(gap, A, out=np.ones_like(A), where=A > gap)
    return np.where(A > gap, k * (1 - (2 / math.pi) * (np.arcsin(r) + r * np.sqrt(1 - r * r))), 0.0)


def tongue_hz(osc: Duffing) -> tuple[float, float] | None:
    """The first tongue's edges (Hz) at the pump's depth: where rest turns unstable, if it does.

    (k - m Omega^2 / 4)^2 + (c Omega / 2)^2 = (mu k / 2)^2 is a quadratic in Omega^2.
    """
    m, c, k, mu = osc.mass, osc.damping, osc.stiffness, osc.pump
    roots = np.roots([m * m / 16, c * c / 4 - m * k / 2, k * k * (1 - mu * mu / 4)])
    w2 = np.sort(roots[(np.abs(roots.imag) <= 1e-12 * np.abs(roots).max()) & (roots.real > 0)].real)
    if mu <= 0 or w2.size < 2:
        return None
    return float(math.sqrt(w2[0]) / TWO_PI), float(math.sqrt(w2[1]) / TWO_PI)


def parametric_amplitudes(osc: Duffing, freq_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """The steady half-harmonic amplitudes (m) under the pump alone, smallest (rest) first, and their stability.

    Rest is stable outside the tongue. The swinging branches have kappa(a) = m Omega^2 / 4 +- d,
    d = sqrt((mu k / 2)^2 - (c Omega / 2)^2); the one whose detuning has the cubic's sign is stable.
    """
    m, c, k, k3, mu = osc.mass, osc.damping, osc.stiffness, osc.cubic, osc.pump
    w = TWO_PI * freq_hz
    detune = k - m * w * w / 4
    pumped, damped = (mu * k / 2) ** 2, (c * w / 2) ** 2
    a, stable = [0.0], [detune * detune + damped > pumped]
    if k3 != 0 and pumped > damped:
        d = math.sqrt(pumped - damped)
        for sign in (1.0, -1.0):
            sq = (m * w * w / 4 + sign * d - k) / (0.75 * k3)
            if sq > 0 and math.sqrt(sq) < osc.escape:
                a.append(math.sqrt(sq))
                stable.append(sign * k3 > 0)
    order = np.argsort(a)
    return np.array(a)[order], np.array(stable)[order]


def parametric_phase(osc: Duffing, freq_hz: float, a: float) -> float:
    """The lag theta (rad) of the steady half-harmonic swing x = a cos(phi/2 - theta) of amplitude a."""
    w = TWO_PI * freq_hz
    half_pump = osc.pump * osc.stiffness / 2
    return 0.5 * math.atan2(-osc.damping * w / 2, -(float(osc.kappa(a)) - osc.mass * w * w / 4)) if half_pump else 0.0


def parametric_curve(osc: Duffing, freq_max_hz: float, points: int = 800) -> ResponseCurve:
    """The half-harmonic response under the pump, 0 to freq_max_hz: rest (solid outside the tongue, dashed
    inside), the two swinging branches, and the jumps: up from rest at a tongue edge where the stable branch
    is already swinging, down to rest where the swinging branches meet (c Omega = mu k).
    """
    if osc.pump <= 0:
        return ResponseCurve([], [], 0.0)
    m, c, k, k3, mu = osc.mass, osc.damping, osc.stiffness, osc.cubic, osc.pump
    f = np.linspace(0.0, freq_max_hz, points)
    w = TWO_PI * f
    pumped, damped = (mu * k / 2) ** 2, (c * w / 2) ** 2
    detune = k - m * w * w / 4
    inside = detune**2 + damped < pumped
    pieces: list[tuple[np.ndarray, np.ndarray, bool]] = []
    cuts = np.flatnonzero(inside[1:] != inside[:-1]) + 1
    for s0, s1 in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [f.size]])):
        lo = max(s0 - 1, 0)
        pieces.append((f[lo:s1], np.zeros(s1 - lo), not bool(inside[s0])))
    folds: list[Fold] = []
    tip = 0.0
    if k3 != 0:
        with np.errstate(invalid="ignore"):
            d = np.sqrt(np.where(pumped > damped, pumped - damped, np.nan))
        for sign in (1.0, -1.0):
            sq = (m * w * w / 4 + sign * d - k) / (0.75 * k3)
            a = np.where(sq > 0, np.sqrt(np.abs(sq)), np.nan)
            a = np.where(a < osc.escape, a, np.nan)
            if np.isfinite(a).any():
                pieces.append((f, a, sign * k3 > 0))
                if sign * k3 > 0:
                    tip = float(np.nanmax(a))
        edges = tongue_hz(osc)
        for fe in edges or ():
            amps, stable = parametric_amplitudes(osc, fe)
            swinging = amps[stable & (amps > 0)]
            if swinging.size and swinging.max() > 1e-6 * max(tip, 1e-300):
                folds.append(Fold(fe, 0.0, float(swinging.max())))
        if c > 0:
            fm = mu * k / c / TWO_PI  # the branches meet
            amps, stable = parametric_amplitudes(osc, fm * (1 - 1e-9))
            if fm <= freq_max_hz and amps.size > 1 and stable[0]:
                folds.append(Fold(fm, float(amps[1:].mean()), 0.0))
    return ResponseCurve(pieces, folds, tip)


def floquet_growth(zeta: float, ratios: np.ndarray, depths: np.ndarray, steps: int = 400) -> np.ndarray:
    """The pumped linear spring's growth rate over omega_n, (len(depths), len(ratios)): > 0 inside a tongue.

    x'' + 2 zeta omega_n x' + omega_n^2 (1 + mu cos Omega t) x = 0 in tau = Omega t, r = Omega / omega_n:
    x'' + (2 zeta / r) x' + (1 + mu cos tau) x / r^2 = 0. The monodromy matrix over one pump period, by RK4
    for every cell at once; its multipliers' product is exp(-4 pi zeta / r) (Liouville), its largest
    |lambda| gives sigma / omega_n = r ln|lambda| / (2 pi).
    """
    r = np.asarray(ratios, dtype=float)[None, :]
    mu = np.asarray(depths, dtype=float)[:, None]
    shape = (mu.size, r.size)
    damp = np.broadcast_to(2 * zeta / r, shape)
    inv_r2 = 1.0 / r**2
    # two solutions at once: from x = 1 and from x' = 1
    x = np.stack([np.ones(shape), np.zeros(shape)])
    v = np.stack([np.zeros(shape), np.ones(shape)])
    h = TWO_PI / steps

    def rates(y: np.ndarray) -> np.ndarray:  # y = (x, v, τ), τ carried as a state so the pump steps with them
        x, v, tau = y
        return np.stack([v, -damp * v - (1 + mu * np.cos(tau)) * inv_r2 * x, np.ones_like(tau)])

    y = np.stack([x, v, np.zeros_like(x)])
    for _ in range(steps):
        y = rk4_step(rates, y, h)
    x, v = y[0], y[1]
    trace = x[0] + v[1]
    det = np.exp(-2 * TWO_PI * zeta / r) * np.ones(shape)
    root = np.sqrt((trace * trace - 4 * det).astype(complex))
    biggest = np.maximum(np.abs(trace + root), np.abs(trace - root)) / 2
    return r * np.log(biggest) / TWO_PI


# ------------------------------------------------------------------ drive
class Sweep(Enum):
    HOLD = "Hold the frequency"
    UP = "Sweep up"
    DOWN = "Sweep down"
    UP_DOWN = "Sweep up, then down"
    DOWN_UP = "Sweep down, then up"


@dataclass
class Drive:
    """The drive's frequency, held or swept linearly between two frequencies, and its phase phi.

    The phase is integrated (phi += Omega dt, at the middle of each step's frequency),
    so the frequency can change without a jump in the force. A sweep's legs each take
    `sweep_time`; when the last ends the drive holds the frequency it ended at.
    """

    freq_hz: float = 3.0  # held, or where the sweep is now
    start_hz: float = 2.0
    end_hz: float = 6.0
    sweep_time: float = 100.0  # s per leg
    mode: Sweep = Sweep.HOLD
    phase: float = 0.0
    elapsed: float = 0.0  # s into the current leg
    legs: list[str] = field(default_factory=list)  # "up"/"down" still to run, the current first

    def start(self, mode: Sweep) -> None:
        """Start a sweep (from its first leg's start) or hold the frequency where it is."""
        self.mode = mode
        self.elapsed = 0.0
        self.legs = {
            Sweep.HOLD: [],
            Sweep.UP: ["up"],
            Sweep.DOWN: ["down"],
            Sweep.UP_DOWN: ["up", "down"],
            Sweep.DOWN_UP: ["down", "up"],
        }[mode]
        if self.legs:
            self.freq_hz = self.start_hz if self.legs[0] == "up" else self.end_hz

    @property
    def leg(self) -> str:
        """ "up", "down", or "hold"."""
        return self.legs[0] if self.legs else "hold"

    @property
    def max_hz(self) -> float:
        """The highest frequency the drive reaches from here."""
        return max(self.freq_hz, self.start_hz, self.end_hz) if self.legs else self.freq_hz

    def frequency_at(self, elapsed: float) -> float:
        """The frequency (Hz) `elapsed` s into the current leg (the held one if none)."""
        if not self.legs:
            return self.freq_hz
        frac = min(max(elapsed / self.sweep_time, 0.0), 1.0)
        if self.legs[0] == "down":
            frac = 1.0 - frac
        return self.start_hz + (self.end_hz - self.start_hz) * frac

    def advance(self, dt: float) -> float:
        """Move on by dt; return the phase's advance over it (rad)."""
        if not self.legs:
            dphi = TWO_PI * self.freq_hz * dt
        else:
            dphi = TWO_PI * self.frequency_at(self.elapsed + 0.5 * dt) * dt
            self.elapsed += dt
            self.freq_hz = self.frequency_at(self.elapsed)
            if self.elapsed >= self.sweep_time - 1e-12:
                self.legs.pop(0)
                self.elapsed = 0.0
                if not self.legs:
                    self.mode = Sweep.HOLD
        self.phase += dphi
        return dphi

    def plan(self, dt: float, steps: int) -> tuple[list[str], np.ndarray, np.ndarray]:
        """`advance` `steps` times, a leg at a time: each step's leg, phase advance and frequency at its end.
        The same sums in the same order (`np.cumsum` adds as `+=` does), so the same numbers."""
        legs: list[str] = []
        dphi, freqs = np.empty(steps), np.empty(steps)
        k = 0
        while k < steps:
            if not self.legs:
                legs += ["hold"] * (steps - k)
                dphi[k:] = TWO_PI * self.freq_hz * dt
                freqs[k:] = self.freq_hz
                break
            n = steps - k
            elapsed = np.cumsum(np.concatenate([[self.elapsed], np.full(n, dt)]))  # before each step, and after
            ends = np.flatnonzero(elapsed[1:] >= self.sweep_time - 1e-12)
            if ends.size:
                n = int(ends[0]) + 1
            dphi[k : k + n] = TWO_PI * self._frequencies(elapsed[:n] + 0.5 * dt) * dt
            freqs[k : k + n] = self._frequencies(elapsed[1 : n + 1])
            legs += [self.legs[0]] * n
            self.phase += float(dphi[k : k + n].sum())  # (DuffingSimulator.advance keeps its own, wrapped)
            self.elapsed = float(elapsed[n])
            self.freq_hz = float(freqs[k + n - 1])
            if ends.size:
                self.legs.pop(0)
                self.elapsed = 0.0
                if not self.legs:
                    self.mode = Sweep.HOLD
            k += n
        return legs, dphi, freqs

    def _frequencies(self, elapsed: np.ndarray) -> np.ndarray:
        """`frequency_at` at each of the elapsed times, in the current leg."""
        frac = np.minimum(np.maximum(elapsed / self.sweep_time, 0.0), 1.0)
        if self.legs[0] == "down":
            frac = 1.0 - frac
        return self.start_hz + (self.end_hz - self.start_hz) * frac


# ------------------------------------------------------------------ simulation
@dataclass
class Cycle:
    """One cycle of the drive: the response's first harmonic over it, and the state where it began."""

    t: float  # s, the cycle's end
    freq_hz: float  # 1 / its length
    amplitude: float  # m, of x's first harmonic over this cycle and the one before
    lag: float  # rad, behind the force
    leg: str  # the drive's "up", "down" or "hold" over it
    x: float  # m and m/s at the cycle's end (phi = 0 mod 2 pi): the Poincaré section
    v: float
    half: float = math.nan  # m, of x's half harmonic (Omega / 2) over this cycle and the one before


@dataclass
class Samples:
    """Every step of an advance: time, displacement, velocity, force, the drive's frequency, and its phase φ
    (unwrapped, counted from the last reset)."""

    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    force: np.ndarray
    freq_hz: np.ndarray
    cycles: list[Cycle]
    phase: np.ndarray = field(default_factory=lambda: np.zeros(0))


class DuffingSimulator:
    """Steps the oscillator under its drive (see the module's notes)."""

    def __init__(self, osc: Duffing | None = None, drive: Drive | None = None, seed: int = NOISE_SEED) -> None:
        self.osc = osc or Duffing()
        self.drive = drive or Drive()
        self.t = 0.0
        self.x = 0.0
        self.v = 0.0
        self.escaped = False  # over a softening spring's hilltop, or grown past RUNAWAY
        self.turned = self.drive.phase  # the drive's phase φ unwrapped (rad): `drive.phase` is kept wrapped
        self._rng = Xoshiro(seed)  # the egui app's generator: both apps pump from the same noise
        self._noise = 0.0  # the random force at the current step's start (N)
        self._cache: dict[tuple, tuple] = {}
        self._tip = 0.0
        self._clear_sums()
        self._set_tip()

    def _clear_sums(self) -> None:
        # This cycle's integrals of x cos phi, x sin phi, x cos psi, x sin psi (psi = phi / 2, kept
        # continuous over pairs of cycles by the parity) and its length, and the last cycle's. Both
        # harmonics are taken over the pair: over one cycle a half-harmonic swing would leak into the first.
        self._sums = [0.0] * 5
        self._last = (0.0,) * 5
        self._parity = 0
        self._began = math.nan  # when this cycle began (s): its frequency is 1 / its length

    def set_system(self, osc: Duffing) -> None:
        """New parameters; the state carries on."""
        self.osc = osc
        self._cache.clear()
        self._set_tip()

    def _set_tip(self) -> None:
        top = max(self.drive.max_hz, self.osc.natural_hz, 0.1)
        tips = [response_curve(self.osc, top, points=200).tip, parametric_curve(self.osc, top, 200).tip]
        self._tip = max((t for t in tips if math.isfinite(t)), default=0.0)

    def reset(self) -> None:
        self.t = 0.0
        self.x = self.v = 0.0
        self.escaped = False
        self.drive.phase = self.turned = 0.0
        self._noise = 0.0
        self._clear_sums()

    def set_state(self, x: float, v: float) -> None:
        self.x, self.v = float(x), float(v)
        self.escaped = False
        self._clear_sums()

    def start_on(self, a: float, half: bool = False) -> None:
        """Put the mass on the steady response of amplitude a at the drive's frequency and phase:
        the forced first harmonic, or (`half`) the pump's half-harmonic swing."""
        w = TWO_PI * self.drive.freq_hz
        if half:
            theta = parametric_phase(self.osc, self.drive.freq_hz, a)
            psi = 0.5 * self.drive.phase - theta
            self.set_state(a * math.cos(psi), -0.5 * a * w * math.sin(psi))
            return
        theta = steady_phase(self.osc, self.drive.freq_hz, a)
        self.set_state(a * math.cos(self.drive.phase - theta), -a * w * math.sin(self.drive.phase - theta))

    @property
    def energy(self) -> float:
        """Kinetic and spring energy (J), the pump's stiffness left out."""
        return 0.5 * self.osc.mass * self.v**2 + float(self.osc.potential(self.x))

    @property
    def runaway(self) -> float:
        """How far out (m) the mass counts as gone: past a softening spring's hilltop, or RUNAWAY."""
        return ESCAPED * self.osc.escape if self.osc.cubic < 0 else RUNAWAY

    def step_size(self) -> float:
        """The step (s): STEPS_PER_PERIOD to the drive's period and to the stiffest the spring gets in reach.

        Rounded down to a power of two, so the discretizations are reused.
        """
        osc = self.osc
        reach = REACH * max(osc.amplitude_of(self.energy) if osc.cubic > 0 else 0.0, self._tip, abs(self.x))
        stiff = osc.stiffness * (1 + osc.pump) + 3.0 * max(osc.cubic, 0.0) * reach * reach
        f = max(self.drive.max_hz, math.sqrt(stiff / osc.mass) / TWO_PI)
        h = MAX_STEP if f <= 0 else min(MAX_STEP, 1.0 / (STEPS_PER_PERIOD * f))
        return 2.0 ** math.floor(math.log2(h))

    def _discrete(self, h: float) -> tuple[float, ...]:
        """(Phi, g0, g1) as floats: z1 = Phi z0 + g0 u0 + g1 u1 for the force u, linear over the step."""
        key = (h, self.osc.mass, self.osc.stiffness, self.osc.damping)
        if key not in self._cache:
            m = self.osc.mass
            A = np.array([[0.0, 1.0], [-self.osc.stiffness / m, -self.osc.damping / m]])
            Phi, G0, G1 = foh_discretize(A, np.array([[0.0], [1.0 / m]]), h)
            g0, g1 = G0[:, 0], G1[:, 0]
            self._cache[key] = (Phi[0, 0], Phi[0, 1], Phi[1, 0], Phi[1, 1], g0[0], g0[1], g1[0], g1[1])
        return self._cache[key]

    def advance(self, duration: float) -> Samples:
        """Step on by about `duration` s (whole steps, at most MAX_STEPS_PER_ADVANCE); every step's samples.

        The input u = F cos phi + noise - k3 x^3 - mu k cos(phi) x is linear over each step; its end
        value depends on x1, found by Newton (`_steps`).
        """
        h = self.step_size()
        steps = min(round(duration / h), MAX_STEPS_PER_ADVANCE)
        osc, drive = self.osc, self.drive
        noise = osc.noise * self._rng.standard_normal(steps) if osc.noise > 0 else np.zeros(steps)
        if self.escaped:
            steps = 0
        # The drive over the steps: each step's leg, the phase at its start (wrapped) and end, the frequency.
        before = dataclasses.replace(drive, legs=list(drive.legs))
        legs, dphi, freqs = drive.plan(h, steps)
        start = np.empty(steps)
        phi = before.phase % TWO_PI
        for i, d in enumerate(dphi.tolist()):
            start[i] = phi
            phi += d
            if phi >= TWO_PI:
                phi -= TWO_PI
        end = start + dphi  # unwrapped: ≥ 2π where a cycle closes within the step
        c1 = np.cos(end)
        applied = osc.force * c1 + noise[:steps]
        x0, v0, n0 = self.x, self.v, self._noise
        c0 = math.cos(before.phase % TWO_PI)
        u0 = osc.force * c0 + n0 - (osc.cubic * x0 * x0 + osc.pump * osc.stiffness * c0) * x0
        xs, vs, done = self._steps(h, x0, v0, u0, applied, c1)
        if done:
            self.escaped = bool(abs(xs[done - 1]) > self.runaway or not math.isfinite(xs[done - 1]))
        if done < steps:  # escaped part way: the drive only got as far as the mass did
            drive.__dict__.update(before.__dict__)
            phi = drive.phase % TWO_PI
            for i in range(done):
                drive.advance(h)
                phi = end[i] - TWO_PI if end[i] >= TWO_PI else end[i]
        xs, vs = xs[:done], vs[:done]
        ts = np.cumsum(np.concatenate([[self.t], np.full(done, h)]))[1:]
        cycles = self._cycles(h, x0, v0, xs, vs, ts, start[:done], end[:done], legs)
        if done:
            self.x, self.v, self.t = float(xs[-1]), float(vs[-1]), float(ts[-1])
            self._noise = float(noise[done - 1])
        drive.phase = phi
        phase = self.turned + np.cumsum(dphi[:done])
        if done:
            self.turned = float(phase[-1])
        return Samples(ts, xs, vs, applied[:done], freqs[:done], cycles, phase)

    def _steps(
        self, h: float, x: float, v: float, u0: float, applied: np.ndarray, c1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """(x, v) at each step's end from (x, v) under the input u0, the applied force at each step's end and
        the pump's cos φ there; and how many steps it took (to where the mass ran away, or all): in Rust
        (`native.NewtonSteps`) where it's built."""
        if native.module is None or not applied.size:
            return self._steps_reference(h, x, v, u0, applied, c1)
        p00, p01, p10, p11, g0x, g0v, g1x, g1v = self._discrete(h)
        osc = self.osc
        kernel = native.NewtonSteps(
            np.array([[p00, p01], [p10, p11]]),
            np.array([[g0x], [g0v]]),
            np.array([[g1x], [g1v]]),
            1e-13,
            NEWTON_ITERATIONS,
            watch=(0, self.runaway),
            cubic=[(0, 0, osc.cubic, osc.pump * osc.stiffness)],
        )
        z = np.empty((applied.size, 2))
        done = kernel.run(np.array([x, v]), np.array([u0]), applied[:, None], c1, z, np.empty((applied.size, 1)))
        return z[:, 0], z[:, 1], done

    def _steps_reference(
        self, h: float, x: float, v: float, u0: float, applied: np.ndarray, c1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """`_steps` in Python: scalar Newton on each step's end x."""
        p00, p01, p10, p11, g0x, g0v, g1x, g1v = self._discrete(h)
        k3, pk = self.osc.cubic, self.osc.pump * self.osc.stiffness
        limit = self.runaway
        xs, vs = np.empty(applied.size), np.empty(applied.size)
        for i, (e1, c) in enumerate(zip(applied.tolist(), c1.tolist(), strict=True)):
            px = p00 * x + p01 * v + g0x * u0
            pv = p10 * x + p11 * v + g0v * u0
            x1 = px + g1x * (e1 - (k3 * x * x + pk * c) * x)
            for _ in range(NEWTON_ITERATIONS):
                r = x1 - px - g1x * (e1 - (k3 * x1 * x1 + pk * c) * x1)
                x1 -= r / (1.0 + g1x * (3.0 * k3 * x1 * x1 + pk * c))
                if abs(r) <= 1e-13 * (abs(x1) + 1e-12):
                    break
            u0 = e1 - (k3 * x1 * x1 + pk * c) * x1
            x, v = x1, pv + g1v * u0
            xs[i], vs[i] = x, v
            if abs(x) > limit or not math.isfinite(x):
                return xs, vs, i + 1
        return xs, vs, applied.size

    def _cycles(
        self,
        h: float,
        x0: float,
        v0: float,
        xs: np.ndarray,
        vs: np.ndarray,
        ts: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        legs: list[str],
    ) -> list[Cycle]:
        """The drive cycles that closed over the steps: each one's first and half harmonics by the trapezoidal
        rule, over it and the one before (carried across advances in `_sums`, `_last`, `_parity`, `_began`)."""
        if not xs.size:
            return []
        xa = np.concatenate([[x0], xs[:-1]])  # each step's start
        va = np.concatenate([[v0], vs[:-1]])
        closes = np.flatnonzero(end >= TWO_PI)
        # ψ = φ/2 + π × parity: the parity flips after each step that closes a cycle
        flips = np.zeros(xs.size, dtype=int)
        flips[closes[closes + 1 < xs.size] + 1] = 1
        sign = np.where((self._parity + np.cumsum(flips)) % 2, -1.0, 1.0)
        terms = (
            0.5
            * h
            * np.stack(
                [
                    xa * np.cos(start) + xs * np.cos(end),
                    xa * np.sin(start) + xs * np.sin(end),
                    sign * (xa * np.cos(0.5 * start) + xs * np.cos(0.5 * end)),
                    sign * (xa * np.sin(0.5 * start) + xs * np.sin(0.5 * end)),
                    np.full(xs.size, 2.0),
                ]
            )
        )
        sums, last, parity, began = list(self._sums), self._last, self._parity, self._began
        cycles: list[Cycle] = []
        first = 0
        for i in closes.tolist():
            sc, ss, hc, hs, span = (a + b for a, b in zip(sums, terms[:, first : i + 1].sum(axis=1), strict=True))
            frac = (TWO_PI - start[i]) / (end[i] - start[i])
            pair = span + last[4]
            pc, ps = sc + last[0], ss + last[1]
            half = 2.0 * math.hypot(hc + last[2], hs + last[3]) / pair if last[4] > 0 else math.nan
            ended = float((ts[i - 1] if i else self.t) + frac * h)
            length = ended - began if ended > began else span  # the first cycle's start isn't known
            cycles.append(
                Cycle(
                    ended,
                    1.0 / length,
                    2.0 * math.hypot(pc, ps) / pair,
                    math.atan2(ps, pc),
                    legs[i],
                    float(xa[i] + frac * (xs[i] - xa[i])),
                    float(va[i] + frac * (vs[i] - va[i])),
                    half,
                )
            )
            began = ended
            last = (sc, ss, hc, hs, span)
            sums = [0.0] * 5
            parity ^= 1
            first = i + 1
        rest = terms[:, first:].sum(axis=1)
        self._sums = [a + float(b) for a, b in zip(sums, rest, strict=True)]
        self._last, self._parity, self._began = last, parity, began
        return cycles


# ------------------------------------------------------------------ measured jumps
def measured_jump(
    cycles: list[Cycle], leg: str, span: float = 3.0, ratio: float = 1.5, half: bool = False, floor: float = 0.0
) -> float | None:
    """Where one leg of a sweep jumped (Hz), if its amplitude changed by more than `ratio` within `span` s
    (a jump up takes a few of the damping's time constants to grow); None if it changed by less.

    The frequency is where the biggest such change is halfway through (in log amplitude). The leg's first
    2 `span` s are left out: from rest the amplitude grows as it settles, which is no jump.
    A resonance as sharp as the sweep is slow can pass the test too: compare with the folds.
    `half` follows the half harmonic instead of the first; amplitudes below `floor` (m) count as the
    floor, so the noise's jitter about rest is no jump.
    """
    run = [c for c in cycles if c.leg == leg and (not half or math.isfinite(c.half))]
    run = [c for c in run if c.t >= run[0].t + 2 * span] if run else run
    if len(run) < 4:
        return None
    t = np.array([c.t for c in run])
    a = np.log(np.maximum([c.half if half else c.amplitude for c in run], max(floor, 1e-300)))
    later = np.minimum(np.searchsorted(t, t + span), t.size - 1)
    change = a[later] - a
    i = int(np.argmax(np.abs(change)))
    if abs(change[i]) < math.log(ratio):
        return None
    half = 0.5 * (a[i] + a[later[i]])
    past = np.flatnonzero((a[i : later[i] + 1] - half) * np.sign(change[i]) >= 0)
    return run[i + int(past[0])].freq_hz


# ------------------------------------------------------------------ presets
@dataclass(frozen=True)
class DuffingPreset:
    name: str
    osc: Duffing
    start_hz: float
    end_hz: float
    sweep_time: float  # s per leg
    mode: Sweep
    freq_hz: float  # held (HOLD), or where a sweep starts from otherwise
    note: str


PRESETS = (
    DuffingPreset(
        "Hardening spring: the jump",
        Duffing(),
        2.0,
        6.0,
        120.0,
        Sweep.UP_DOWN,
        2.0,
        "Up the upper branch past the linear resonance (3.18 Hz) and off its end at the fold (4.45 Hz), "
        "a little late as the sweep overruns it; back down along the lower branch to its fold (3.64 Hz) "
        "and up. Between the folds both branches are stable.",
    ),
    DuffingPreset(
        "Softening spring: the jump",
        Duffing(damping=0.8, cubic=-2e4, force=1.25),
        1.5,
        4.5,
        120.0,
        Sweep.UP_DOWN,
        1.5,
        "The curve leans the other way: up the lower branch to its fold (2.97 Hz) and a jump up, then down "
        "along the upper branch to its fold (2.55 Hz) and a jump down.",
    ),
    DuffingPreset(
        "Linear spring: no jump",
        Duffing(cubic=0.0),
        2.0,
        6.0,
        120.0,
        Sweep.UP_DOWN,
        2.0,
        "<m>k<sub>3</sub></m> = 0: one amplitude at each frequency, so the two sweeps agree, apart from the ringing a sweep "
        "leaves behind just past the resonance.",
    ),
    DuffingPreset(
        "Two stable states",
        Duffing(),
        2.0,
        6.0,
        120.0,
        Sweep.HOLD,
        4.0,
        "Held at 4 Hz, inside the band: the mass settles on the lower branch from rest. Start it on the "
        "upper branch and it stays; start it on the middle one and it falls off to one or the other.",
    ),
    DuffingPreset(
        "Escape from the well",
        Duffing(cubic=-4e4, force=1.25),
        1.0,
        4.5,
        120.0,
        Sweep.DOWN,
        4.5,
        "A softening spring driven harder: below the resonance the upper branch leans into the escape "
        "amplitude (0.1 m), and the mass is thrown over the potential's hilltop.",
    ),
    DuffingPreset(
        "Parametric resonance",
        Duffing(cubic=0.0, force=0.0, pump=0.3, noise=1e-3),
        5.0,
        8.0,
        120.0,
        Sweep.HOLD,
        2.0 / TWO_PI * 20.0,
        "No force: the stiffness pulses ±30 % at twice the natural frequency (6.37 Hz), like a swing pumped "
        "twice a swing. Rest is unstable there, and the noise grows into a swing at half the pump's "
        "frequency, by <m>e<sup>0.05ω<sub>n</sub>t</sup></m>, with nothing on a linear spring to stop it.",
    ),
    DuffingPreset(
        "Parametric resonance, hardening",
        Duffing(force=0.0, pump=0.3, noise=1e-3),
        5.0,
        8.0,
        120.0,
        Sweep.HOLD,
        2.0 / TWO_PI * 20.0,
        "The same pump on the hardening spring: as the swing grows its frequency rises out of the tongue, "
        "and it settles at 27.5 mm, half the pump's frequency.",
    ),
    DuffingPreset(
        "Parametric sweep: the jump",
        Duffing(force=0.0, pump=0.3, noise=1e-2),
        5.0,
        8.0,
        180.0,
        Sweep.DOWN_UP,
        8.0,
        "Down from rest: rest stays stable down to the tongue's upper edge (6.80 Hz), then the noise grows "
        "and the swing jumps up to the branch, which it follows down to the lower edge (5.89 Hz). Back up, "
        "it grows again a little past that edge (the growth is nil at the edge itself) and rides the branch "
        "far past the tongue: between 6.8 and 8 Hz rest and a 40–60 mm swing are both stable.",
    ),
    DuffingPreset(
        "Chaos (Ueda)",
        Duffing(stiffness=0.0, damping=0.05, cubic=1.0, force=7.5),
        0.05,
        0.5,
        120.0,
        Sweep.HOLD,
        1.0 / TWO_PI,
        "<m>ẍ + 0.05ẋ + x³ = 7.5 cos t</m>: no linear spring, light damping, a big drive. The response never "
        "repeats: once per drive cycle the Poincaré section's dot lands somewhere new on a strange attractor.",
    ),
)
