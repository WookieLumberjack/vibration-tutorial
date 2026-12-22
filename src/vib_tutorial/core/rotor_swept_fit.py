"""A critical's speed and damping fitted to a run as it was run: the *Rotor measurements* page's swept fit (#478).

Every other fit (`core/rotor_fits.py`) reads a run's 1X vectors as if each were the steady response at its speed. A
run never holds a speed: when its ramp crosses a critical's half-power band faster than the response builds up, the
run-up's peak comes late and low, the coast-down's early, both wide (Lewis 1932), and a steady fit reads the run's
width as damping. This fit models the run instead: each mode is an oscillator driven by the unbalance as the run
drove it, at the leg's known ramp, read by the leg's own tracker, and its speed and damping are what make that
model match the measured vectors.

- **The model of a mode.** A rotor's mode r is a pair of poles λ, λ̄ (λ = -ζω_n + iω_d). An unbalance's force,
  Ω² P e^{iφ} with P fixed, turns forward, so at positive speeds only λ resonates; λ̄'s share is a smooth tail,
  left to the offset. Its response y = c w e^{iφ} (c the mode's coefficient at a sensor: its residue times P),
  with the slowly varying w the 1X vector, steps exactly as the run's speed Ω(t) = Ω₀ + αt ramps:

      ẇ = (λ - iΩ) w + Ω²

  stepped with the exponential midpoint rule from the steady state, Ω²/(iΩ - λ), at a speed ahead of the band
  (`_columns`; the recurrence summed in blocks, `_recur`). A ramp of 0 is that steady state at each speed.
- **The tracker** (`SweptLeg.settling`): the one-revolution DFT reads the mean of w over the revolution whose mean
  speed is N (a ramp's revolution at N takes 2π/Ω exactly, centered on the time Ω = N); the band filter, two
  equal lags (τ = settling / `SETTLE_TAUS`) on w, stepped for w linear between samples, read when Ω = N. A real
  signal Re(c w e^{iφ}) demodulated carries a 2X image, c̄ w̄ e^{-2iφ}, as well as c w: a revolution's mean doesn't
  drop it when w changes within the revolution, as through a critical at a fast ramp (left out, the model is 4 %
  off at 2000 rpm/s), so the tracker reads it too (`_track`), turned to the angle the keyphasor sets.
- **The fit**: the vectors in the band, stacked over the legs, as V(N) ≈ Σ_r (c_r A_r(N) + c̄_r B_r(N)) + o, A_r
  the mode's tracked response and B_r its image's, each sensor its own coefficients c_r (shared by the legs: the
  same residues and unbalance) and each leg its own offset o (runout, a bow's slow roll, and the tails of modes
  outside the band, which a tracker lags one way going up and the other coming down). For each trial (ω_d, ζ) of
  every mode they're solved linearly, Re c and Im c as real unknowns (variable projection); the speeds and dampings
  are searched by `scipy.optimize.least_squares` from a start the other fits give, each ω_d within `SPAN` of its
  start. Modes in one band are fitted together, and several legs together from the mean of each one's own fit. The
  weighting is the vectors' (`rotor_fits.Weight`): divided by Ω², so is the model.
- **The forcing** (`Forcing`): an unbalance's force grows as Ω², a bow's is the same at every speed (`POWERS`); the
  model drives each mode with the one chosen, or with both, each its own coefficients. On a real machine which
  drives it isn't known, and the vectors round a critical can't say: there an unbalance's response is a bow's plus
  a near constant (for one mode, Ω²H = ω_n²H - 1/m + a damping term), which the offset takes, so each forcing fits
  about as well and gives nearly the same speed and damping. What tells a bow is outside the band: its reading at
  slow roll, and the null it makes below the critical when it lies against the heavy spot.
- **Steady beside it** (`SweptFit.steady`): the same modes, coefficients and mean offset held at each speed, what
  the found speed and ζ give with no ramp: the modeled run is that curve as the ramp and the tracker bent it.
- **Growing** (`grow`): the start the other fits give may hold fewer modes than the band (half-power finds one; a
  split critical is two), so a mode more is added where the misfit peaks, and kept while it cuts the misfit and
  stays off its bounds (a mode at ζ's floor is noise fitted as a spike; one at a bound, a mode the run doesn't
  drive).
- **What it can't do**: a mode the band's leg passed just before the band rings on into it, and unless the band
  takes it in (and its start), that ringing is read as this mode's; a mode the unbalance doesn't drive has nothing
  to fit and runs to its bounds ("edge").

Working on it
-------------
Qt-free. `tests/test_rotor_swept_fit.py` checks the model column against a brute-force integration of the real
oscillator read by the page's own trackers, the steady limit against the steady vectors' exact criticals, and the
fit on a fast live run of the opening rotor: near the exact speed and ζ where half-power reads ζ several times too
high. On a worker thread it stops at its next model run when asked (`worker.check()` in the residual) and reports
each step as a `Step` (`worker.report`; the misfit no oftener than `STEP_EVERY`), which the page words and draws
(`tests/test_rotor_measurements_page.py`, `test_the_swept_fit_says_what_its_doing_...`). Keep a report plain data,
and cheap: it runs inside the search.
"""

from __future__ import annotations

import enum
import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize
import scipy.signal

from . import worker
from .rotor_builder import RPM, TWO_PI
from .rotor_fits import Found
from .rotor_measurements import SETTLE_TAUS

SPAN = 0.1  # a mode's damped speed may move this share of its start
ZETA = (1e-4, 0.3)  # ζ's bounds
HELD_FLOOR = 3.0  # a mode found under this many times ζ's floor is noise (`_held`): the page's least is 0.2 %
MARGIN = 0.25  # of the band's width: how far ahead of the band the model starts, steady
MIN_MARGIN = 60.0  # rpm
STEP = 0.4  # |λ - iΩ| h at most: the step's share of the fastest rotation w makes (the step is exact for a held speed)
REV_STEPS = 32  # steps a revolution at least: what the tracker's 2X image needs, and what binds (#705: at 8 with STEP
# 0.05, the old grid, the bowed trial's fit took 150 s on one BLAS thread; here 14 s, its misfit the same 0.78 %, the
# model 1.8 ‰ off a brute-force run, `test_the_model_is_a_run_of_the_oscillator_as_the_trackers_read_it`)
MAX_DECAY = 30.0  # e-folds a block of the recurrence may decay through
GROW_MOST = 3  # modes `grow` fits in one band at most
GROW_GAIN = 0.3  # a mode more is kept if it cuts the misfit by this share
GROW_ZETA = 0.02  # a mode added where the misfit peaks starts at this ζ


class Forcing(enum.Enum):
    """What the model says drives each mode: an unbalance (Ω², turning with the shaft), a bow (the shaft's own
    stiffness pushing toward it: the same at every speed), or both, each its own coefficients."""

    UNBALANCE = "Unbalance (Ω²)"
    BOW = "Bow (constant)"
    BOTH = "Both"


POWERS = {Forcing.UNBALANCE: (2,), Forcing.BOW: (0,), Forcing.BOTH: (2, 0)}  # the force's power of Ω


@dataclass(frozen=True, eq=False)
class SweptLeg:
    """One leg of a run as fitted: its speeds (rpm, any order) and vectors (n, sensors), prepared as the other fits'
    (`rotor_fits.prepare`); its ramp, signed (rpm/s, + up, - down, 0 steady); its tracker (the band filter's settling
    time, s; 0 the one-revolution DFT); and whether the vectors were divided by Ω²."""

    rpm: np.ndarray
    vectors: np.ndarray
    rate: float
    settling: float = 0.0
    weighted: bool = True


@dataclass(eq=False)
class SweptFit:
    found: list[Found]
    curves: list[tuple[np.ndarray, np.ndarray]]  # each leg's (rpm in the band, ascending; the model's vectors)
    misfit: float = math.nan  # how far the model misses the vectors in the band: |V - model| / |V|
    alone: list[SweptFit] = field(default_factory=list)  # with several legs: each leg's own fit, the joint's start
    # the same modes, coefficients and (the legs' mean) offset held at each speed, no ramp: (rpm over the band,
    # vectors), what the found speed and ζ would give steady, to set beside the modeled run (#705)
    steady: tuple[np.ndarray, np.ndarray] | None = None
    # "few" (too few vectors in the band for the modes), "no start" (no mode to start from), "edge" (a mode's speed
    # or ζ ran to its bound), "failed" (the search didn't converge)
    notes: list[str] = field(default_factory=list)


STEADY_POINTS = 200  # the steady curve's speeds over the band
STEP_EVERY = 0.2  # s: the misfit reported no oftener while a search runs


@dataclass(frozen=True, eq=False)
class Step:
    """What the fit is doing, reported as it goes (`worker.report`, #705 note 7): the page words it and draws the
    curves. `kind`: "legs" (fitting `legs` from `modes`), "misfit" (the model nearer: `modes` now, `misfit`,
    `curves`), "trying" (a mode more at `at`, where the model misses most), "added", "refused" (`why`: "gain", it
    cut the misfit too little, or "held", a mode ran to a bound of ζ), "dropped" (`modes`: the ones the band doesn't
    hold)."""

    kind: str
    legs: tuple[str, ...] = ()  # each leg fitted: "up", "down" or "steady"
    modes: tuple[tuple[float, float], ...] = ()  # (rpm, ζ)
    misfit: float = math.nan
    at: float = math.nan
    why: str = ""
    curves: tuple[tuple[np.ndarray, np.ndarray], ...] = ()  # each leg's (rpm, model over the band's largest vector)


def _names(legs: list[SweptLeg]) -> tuple[str, ...]:
    return tuple("up" if leg.rate > 0 else "down" if leg.rate < 0 else "steady" for leg in legs)


def pole(rpm: float, zeta: float) -> complex:
    """λ for a damped speed (rpm) and ζ."""
    wd = rpm * RPM
    return complex(-zeta * wd / math.sqrt(1.0 - zeta * zeta), wd)


def _recur(L: np.ndarray, S: np.ndarray, w0: np.ndarray) -> np.ndarray:
    """w_{k+1} = e^{L_k} w_k + S_k, from w0: (K+1, m), summed in blocks so no block's factors overflow."""
    K, m = L.shape
    out = np.empty((K + 1, m), dtype=complex)
    out[0] = w0
    decay = float(np.max(-L.real, initial=0.0))
    block = K if decay <= 0 else max(1, int(MAX_DECAY / decay))
    w = w0.astype(complex)
    for k0 in range(0, K, block):
        c = np.cumsum(L[k0 : k0 + block], axis=0)
        w_seg = np.exp(c) * (w[None, :] + np.cumsum(S[k0 : k0 + block] * np.exp(-c), axis=0))
        out[k0 + 1 : k0 + 1 + len(c)] = w_seg
        w = w_seg[-1]
    return out


@dataclass(frozen=True, eq=False)
class _Grid:
    """A leg's time grid, fixed for the search: t from the start speed, its speeds Ω (rad/s), the ramp α (rad/s²)."""

    t: np.ndarray
    omega: np.ndarray
    alpha: float


def _grid(leg: SweptLeg, lo: float, hi: float, wmax: float) -> _Grid:
    alpha = leg.rate * RPM
    margin = max(MARGIN * (hi - lo), MIN_MARGIN, 3.0 * leg.settling * abs(leg.rate))
    if alpha > 0:
        a, b = max(lo - margin, float(np.min(leg.rpm))), hi
    else:
        a, b = min(hi + margin, float(np.max(leg.rpm))), lo
    a, b = a * RPM, b * RPM
    span = abs(b - a) / abs(alpha)
    fastest = ZETA[1] * wmax + max(abs(wmax - min(a, b)), abs(max(a, b) - wmax * (1 - 2 * SPAN)))
    h = min(STEP / fastest, TWO_PI / max(a, b) / REV_STEPS)
    if leg.settling:
        h = min(h, leg.settling / SETTLE_TAUS / 20.0)
    n = max(math.ceil(span / h), 50)
    t = np.linspace(0.0, span + 4 * TWO_PI / min(a, b), n + 1)  # a little past the band: a revolution's other half
    return _Grid(t, a + alpha * t, alpha)


def _at(t: np.ndarray, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Each column of the complex x (K+1, m) interpolated at the times `at`: (n, m)."""
    return np.stack(
        [np.interp(at, t, x[:, j].real) + 1j * np.interp(at, t, x[:, j].imag) for j in range(x.shape[1])], axis=1
    )


def _track(leg: SweptLeg, grid: _Grid, rpm: np.ndarray, u: np.ndarray, image: bool) -> np.ndarray:
    """The leg's tracker on the series u (on the grid) read at the speeds `rpm`. An `image` series rotates with
    e^{-2iφ} counted from the grid's start: each reading turns it to the angle its keyphasor mark sets (φ = 0 at the
    revolution's start for the DFT, at the reading for the filter)."""
    t, h = grid.t, np.diff(grid.t)
    W = rpm * RPM
    tc = (W - grid.omega[0]) / grid.alpha  # when the speed is N

    def turn(at: np.ndarray) -> np.ndarray:
        phase = grid.omega[0] * at + 0.5 * grid.alpha * at * at
        return np.exp(2j * phase)[:, None] if image else np.ones((len(at), 1))

    if leg.settling:
        tau = leg.settling / SETTLE_TAUS
        beta = math.exp(-h[0] / tau)
        gamma = tau * (1 - beta) / h[0]
        b, den = [1 - gamma, gamma - beta], [1.0, -beta]
        # settled at the start: on w, each lag's output is its input; on the image, turning at -2Ω, u/(1 - 2iΩτ)
        settled = 1.0 / (1.0 - 2j * grid.omega[0] * tau) if image else 1.0
        y = u
        for _ in range(2):
            y = scipy.signal.lfilter(b, den, y, axis=0, zi=(settled - b[0]) * y[:1])[0]
        return _at(t, y, tc) * turn(tc)
    # the mean over the revolution whose mean speed is N: centered on tc, 2π/Ω long; ∫ u Ω dt / 2π
    dI = 0.5 * (u[1:] * grid.omega[1:, None] + u[:-1] * grid.omega[:-1, None]) * h[:, None]
    I = np.vstack([np.zeros((1, u.shape[1])), np.cumsum(dI, axis=0)])
    t1, t2 = tc - np.pi / W, tc + np.pi / W
    return (_at(t, I, t2) - _at(t, I, t1)) / TWO_PI * turn(t1)


def _columns(
    leg: SweptLeg, grid: _Grid | None, rpm: np.ndarray, poles: np.ndarray, power: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Each pole's response to a force Ω^power e^{iφ} (2 an unbalance's, 0 a bow's) as the leg's tracker reads it at
    the speeds `rpm`, (n, poles) each: A, what a mode's coefficient c multiplies, and B, the 2X image's, which c̄
    multiplies (V = c A + c̄ B); divided by Ω² if the leg's vectors are."""
    W = rpm * RPM
    if grid is None:  # steady: no image
        A = (W**power)[:, None] / (1j * W[:, None] - poles[None, :])
        B = np.zeros_like(A)
    else:
        h = np.diff(grid.t)
        mid = grid.omega[:-1] + 0.5 * grid.alpha * h
        a = poles[None, :] - 1j * mid[:, None]
        L = a * h[:, None]
        S = np.expm1(L) / a * (mid**power)[:, None]
        w = _recur(L, S, grid.omega[0] ** power / (1j * grid.omega[0] - poles))
        phase = grid.omega[0] * grid.t + 0.5 * grid.alpha * grid.t**2
        A = _track(leg, grid, rpm, w, image=False)
        B = _track(leg, grid, rpm, np.conj(w) * np.exp(-2j * phase)[:, None], image=True)
    if leg.weighted:
        A, B = A / (W * W)[:, None], B / (W * W)[:, None]
    return A, B


def swept(
    legs: list[SweptLeg],
    sensors: list[int],
    lo: float,
    hi: float,
    start: list[tuple[float, float]],
    forcing: Forcing = Forcing.UNBALANCE,
    each: bool = True,
) -> SweptFit:
    """The modes started at `start` ((damped speed rpm, ζ) each) fitted together to the legs' vectors on `sensors`
    over the band lo–hi (rpm): the run modeled at each leg's ramp and read by its tracker, each mode driven as
    `forcing` says; with several legs and `each`, each leg is fitted alone first and the joint fit starts from their
    mean."""
    out = SweptFit([], [])
    if not start:
        out.notes.append("no start")
        return out
    m = len(start)
    powers = POWERS[forcing]
    q = m * len(powers)  # the model's columns: each mode under each force
    rpm0 = np.array([r for r, _ in start])  # the bounds stay about the caller's start
    x0 = np.array([v for _, z in start for v in (0.0, math.log(min(max(z, ZETA[0] * 2), ZETA[1] / 2)))])
    lower = np.array([v for _ in start for v in (-SPAN, math.log(ZETA[0]))])
    upper = np.array([v for _ in start for v in (SPAN, math.log(ZETA[1]))])
    if len(legs) > 1 and each:  # each leg alone first: the legs' mean is a start the joint fit can't be led astray from
        out.alone = [swept([leg], sensors, lo, hi, start, forcing) for leg in legs]
        if all(a.found for a in out.alone):
            for k in range(m):
                x0[2 * k] = np.mean([a.found[k].rpm for a in out.alone]) / rpm0[k] - 1.0
                x0[2 * k + 1] = np.mean([math.log(a.found[k].zeta) for a in out.alone])
            x0 = np.clip(x0, lower, upper)
    picked = []
    for leg in legs:
        mask = (leg.rpm >= lo) & (leg.rpm <= hi)
        order = np.argsort(leg.rpm[mask])
        picked.append((leg.rpm[mask][order], leg.vectors[mask][order][:, sensors]))
    n = sum(len(r) for r, _ in picked)
    if n < 2 * q + 2 * len(legs):
        out.notes.append("few")
        return out
    D = np.vstack([v for _, v in picked])
    scale = float(np.max(np.abs(D))) or 1.0
    D = D / scale
    wmax = max(r for r, _ in start) * (1 + SPAN) * RPM
    grids = [None if leg.rate == 0 else _grid(leg, lo, hi, wmax) for leg in legs]
    # each leg its own offset: the tails of modes outside the band, which a tracker lags one way going up and the
    # other coming down
    offsets = np.zeros((n, len(legs)))
    row = 0
    for k, (r, _) in enumerate(picked):
        offsets[row : row + len(r), k] = 1.0
        row += len(r)

    def poles_at(x: np.ndarray) -> np.ndarray:
        return np.array([pole(rpm0[k] * (1 + x[2 * k]), math.exp(x[2 * k + 1])) for k in range(m)])

    def design(x: np.ndarray) -> np.ndarray:
        """The model's complex columns for real unknowns: Re c and Im c of each mode under each force (c A + c̄ B =
        Re c (A + B) + Im c i(A - B)), and each leg's offset's, 1 and i."""
        poles = poles_at(x)
        A, B = [], []
        for power in powers:
            cols = [_columns(leg, g, r, poles, power) for leg, g, (r, _) in zip(legs, grids, picked, strict=True)]
            A.append(np.vstack([a for a, _ in cols]))
            B.append(np.vstack([b for _, b in cols]))
        Am, Bm = np.hstack(A), np.hstack(B)
        return np.hstack([Am + Bm, 1j * (Am - Bm), offsets, 1j * offsets])

    def solve(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The real unknowns (columns, sensors) and the residual (n, sensors), each column scaled to 1 for the solve."""
        size = np.max(np.abs(G), axis=0)
        size[size == 0] = 1.0
        Gs = G / size
        coef = np.linalg.lstsq(np.vstack([Gs.real, Gs.imag]), np.vstack([D.real, D.imag]), rcond=None)[0]
        return coef / size[:, None], D - Gs @ coef

    best = [math.inf, -math.inf]  # the least misfit yet, and when it was last reported

    def residual(x: np.ndarray) -> np.ndarray:
        worker.check()  # each model run: a newer request or the app quitting stops the fit here
        miss = solve(design(x))[1]
        size = float(np.linalg.norm(miss) / np.linalg.norm(D))
        if size < best[0]:
            best[0] = size
            if time.monotonic() - best[1] >= STEP_EVERY:
                best[1] = time.monotonic()
                model = D - miss
                curves, row = [], 0
                for r_, _ in picked:
                    curves.append((r_, model[row : row + len(r_)]))
                    row += len(r_)
                modes = tuple((rpm0[k] * (1 + x[2 * k]), math.exp(x[2 * k + 1])) for k in range(m))
                worker.report(Step("misfit", names, modes, size, curves=tuple(curves)))
        r = miss.ravel()
        return np.concatenate([r.real, r.imag])

    names = _names(legs)
    worker.report(Step("legs", names, tuple(start)))

    res = scipy.optimize.least_squares(residual, x0, bounds=(lower, upper), x_scale=np.tile([0.01, 0.3], m))
    if not res.success:
        out.notes.append("failed")
    if np.any(np.isclose(res.x, lower, atol=1e-6)) or np.any(np.isclose(res.x, upper, atol=1e-6)):
        out.notes.append("edge")
    G = design(res.x)
    coef = solve(G)[0]
    c = (coef[:q] + 1j * coef[q : 2 * q]) * scale  # (mode under each force, sensors): its coefficients
    model = (G @ coef) * scale
    out.misfit = float(np.linalg.norm(D * scale - model) / np.linalg.norm(D * scale))
    width = legs[0].vectors.shape[1]
    poles = poles_at(res.x)
    for k in range(m):
        wd = poles[k].imag
        # the mode's coefficients at its critical: each force's at its own size there (Ω^power)
        parts = [c[j * m + k] * wd**power for j, power in enumerate(powers)]
        shape = np.zeros(width, dtype=complex)
        shape[sensors] = np.sum(parts, axis=0)
        out.found.append(Found(rpm0[k] * (1 + res.x[2 * k]), math.exp(res.x[2 * k + 1]), shape))
    row = 0
    for r, _ in picked:
        full = np.full((len(r), width), np.nan, dtype=complex)
        full[:, sensors] = model[row : row + len(r)]
        out.curves.append((r, full))
        row += len(r)
    out.steady = _steady(legs[0].weighted, lo, hi, poles, powers, coef, q, len(legs), scale, sensors, width)
    return out


def _steady(
    weighted: bool,
    lo: float,
    hi: float,
    poles: np.ndarray,
    powers: tuple[int, ...],
    coef: np.ndarray,
    q: int,
    legs: int,
    scale: float,
    sensors: list[int],
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The fitted modes held at each speed of the band (`SweptFit.steady`)."""
    rpm = np.linspace(lo, hi, STEADY_POINTS)
    still = SweptLeg(rpm, np.zeros((rpm.size, width)), 0.0, 0.0, weighted)
    A = np.hstack([_columns(still, None, rpm, poles, power)[0] for power in powers])  # steady: no image
    model = np.hstack([A, 1j * A]) @ coef[: 2 * q]
    offsets = coef[2 * q : 2 * q + legs] + 1j * coef[2 * q + legs : 2 * q + 2 * legs]
    full = np.full((rpm.size, width), np.nan, dtype=complex)
    full[:, sensors] = (model + offsets.mean(axis=0)) * scale
    return rpm, full


def _held(mode: Found, lo: float, hi: float) -> bool:
    """A mode the run can show: its ζ off both bounds. Near ζ's floor (within `HELD_FLOOR` of it: a half-power band
    of a rpm or two) it's noise fitted as a spike; at its ceiling, a mode the run doesn't drive (#717). One just
    outside the band is kept: it takes a neighbor's tail (the worked example's narrow band needs it)."""
    return HELD_FLOOR * ZETA[0] < mode.zeta < 0.99 * ZETA[1]


def grow(
    legs: list[SweptLeg],
    sensors: list[int],
    lo: float,
    hi: float,
    start: list[tuple[float, float]],
    forcing: Forcing = Forcing.UNBALANCE,
    most: int = GROW_MOST,
) -> SweptFit:
    """`swept` from `start`, then a mode more where the misfit peaks, kept while each cuts the misfit by `GROW_GAIN`
    at least, and is held (`_held`), to `most` modes, after dropping any mode the start gave that isn't: a start the other fits gave may hold fewer modes than the band
    does (half-power finds one, and a split critical is two)."""
    fit = _pruned(legs, sensors, lo, hi, start, forcing, each=False)
    while fit.found and len(fit.found) < most:
        worst, at = 0.0, math.nan
        for leg, (r, model) in zip(legs, fit.curves, strict=True):
            mask = (leg.rpm >= lo) & (leg.rpm <= hi)
            measured = leg.vectors[mask][np.argsort(leg.rpm[mask])][:, sensors]
            miss = np.linalg.norm(measured - model[:, sensors], axis=1)
            j = int(np.argmax(miss)) if miss.size else -1
            if j >= 0 and miss[j] > worst:
                worst, at = float(miss[j]), float(r[j])
        if not math.isfinite(at):
            break
        more = [(x.rpm, x.zeta) for x in fit.found] + [(at, GROW_ZETA)]
        worker.report(Step("trying", _names(legs), at=at))
        bigger = swept(legs, sensors, lo, hi, sorted(more), forcing, each=False)
        if not bigger.found or bigger.misfit > (1 - GROW_GAIN) * fit.misfit:
            worker.report(Step("refused", _names(legs), at=at, why="gain"))
            break
        if not all(_held(x, lo, hi) for x in bigger.found):
            worker.report(Step("refused", _names(legs), at=at, why="held"))
            break
        worker.report(Step("added", _names(legs), tuple((x.rpm, x.zeta) for x in bigger.found), bigger.misfit, at))
        fit = bigger
    if len(legs) == 1:
        return fit
    joint = swept(legs, sensors, lo, hi, [(x.rpm, x.zeta) for x in fit.found], forcing)
    if len(joint.found) > 1 and not all(_held(x, lo, hi) for x in joint.found):  # refitted jointly only: each
        alone = joint.alone  # leg's own fit is a row of its own, and refitting it each time is slow
        joint = _pruned(legs, sensors, lo, hi, [(x.rpm, x.zeta) for x in joint.found if _held(x, lo, hi)], forcing,
                        each=False)  # fmt: skip
        joint.alone = alone
    return joint


def _pruned(
    legs: list[SweptLeg],
    sensors: list[int],
    lo: float,
    hi: float,
    start: list[tuple[float, float]],
    forcing: Forcing,
    each: bool,
) -> SweptFit:
    """`swept`, refitted without any mode it found that the band doesn't hold (`_held`), while one is left."""
    fit = swept(legs, sensors, lo, hi, start, forcing, each=each)
    while len(fit.found) > 1 and not all(_held(x, lo, hi) for x in fit.found):
        gone = tuple((x.rpm, x.zeta) for x in fit.found if not _held(x, lo, hi))
        worker.report(Step("dropped", _names(legs), gone))
        fit = swept(legs, sensors, lo, hi, [(x.rpm, x.zeta) for x in fit.found if _held(x, lo, hi)], forcing, each=each)
    return fit
