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
- **What it can't do**: a mode the band's leg passed just before the band rings on into it, and unless the band
  takes it in (and its start), that ringing is read as this mode's; a mode the unbalance doesn't drive has nothing
  to fit and runs to its bounds ("edge").

Working on it
-------------
Qt-free. `tests/test_rotor_swept_fit.py` checks the model column against a brute-force integration of the real
oscillator read by the page's own trackers, the steady limit against the steady vectors' exact criticals, and the
fit on a fast live run of the opening rotor: near the exact speed and ζ where half-power reads ζ several times too
high.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize
import scipy.signal

from .rotor_builder import RPM, TWO_PI
from .rotor_fits import Found
from .rotor_measurements import SETTLE_TAUS

SPAN = 0.1  # a mode's damped speed may move this share of its start
ZETA = (1e-4, 0.3)  # ζ's bounds
MARGIN = 0.25  # of the band's width: how far ahead of the band the model starts, steady
MIN_MARGIN = 60.0  # rpm
STEP = 0.05  # |λ - iΩ| h at most: the step's share of the fastest rotation w makes
REV_STEPS = 8  # steps a revolution at least
MAX_DECAY = 30.0  # e-folds a block of the recurrence may decay through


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
    # "few" (too few vectors in the band for the modes), "no start" (no mode to start from), "edge" (a mode's speed
    # or ζ ran to its bound), "failed" (the search didn't converge)
    notes: list[str] = field(default_factory=list)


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


def _columns(leg: SweptLeg, grid: _Grid | None, rpm: np.ndarray, poles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each pole's response as the leg's tracker reads it at the speeds `rpm`, (n, poles) each: A, what a mode's
    coefficient c multiplies, and B, the 2X image's, which c̄ multiplies (V = c A + c̄ B); divided by Ω² if the
    leg's vectors are."""
    W = rpm * RPM
    if grid is None:  # steady: no image
        A = (W * W)[:, None] / (1j * W[:, None] - poles[None, :])
        B = np.zeros_like(A)
    else:
        h = np.diff(grid.t)
        mid = grid.omega[:-1] + 0.5 * grid.alpha * h
        a = poles[None, :] - 1j * mid[:, None]
        L = a * h[:, None]
        S = np.expm1(L) / a * (mid * mid)[:, None]
        w = _recur(L, S, grid.omega[0] ** 2 / (1j * grid.omega[0] - poles))
        phase = grid.omega[0] * grid.t + 0.5 * grid.alpha * grid.t**2
        A = _track(leg, grid, rpm, w, image=False)
        B = _track(leg, grid, rpm, np.conj(w) * np.exp(-2j * phase)[:, None], image=True)
    if leg.weighted:
        A, B = A / (W * W)[:, None], B / (W * W)[:, None]
    return A, B


def swept(legs: list[SweptLeg], sensors: list[int], lo: float, hi: float, start: list[tuple[float, float]]) -> SweptFit:
    """The modes started at `start` ((damped speed rpm, ζ) each) fitted together to the legs' vectors on `sensors`
    over the band lo–hi (rpm): the run modeled at each leg's ramp and read by its tracker."""
    out = SweptFit([], [])
    if not start:
        out.notes.append("no start")
        return out
    m = len(start)
    rpm0 = np.array([r for r, _ in start])  # the bounds stay about the caller's start
    x0 = np.array([v for _, z in start for v in (0.0, math.log(min(max(z, ZETA[0] * 2), ZETA[1] / 2)))])
    lower = np.array([v for _ in start for v in (-SPAN, math.log(ZETA[0]))])
    upper = np.array([v for _ in start for v in (SPAN, math.log(ZETA[1]))])
    if len(legs) > 1:  # each leg alone first: the legs' mean is a start the joint fit can't be led astray from
        alone = [swept([leg], sensors, lo, hi, start) for leg in legs]
        if all(a.found for a in alone):
            for k in range(m):
                x0[2 * k] = np.mean([a.found[k].rpm for a in alone]) / rpm0[k] - 1.0
                x0[2 * k + 1] = np.mean([math.log(a.found[k].zeta) for a in alone])
            x0 = np.clip(x0, lower, upper)
    picked = []
    for leg in legs:
        mask = (leg.rpm >= lo) & (leg.rpm <= hi)
        order = np.argsort(leg.rpm[mask])
        picked.append((leg.rpm[mask][order], leg.vectors[mask][order][:, sensors]))
    n = sum(len(r) for r, _ in picked)
    if n < 2 * m + 2:
        out.notes.append("few")
        return out
    D = np.vstack([v for _, v in picked])
    scale = float(np.max(np.abs(D))) or 1.0
    D = D / scale
    wmax = max(r for r, _ in start) * (1 + SPAN) * RPM
    grids = [None if leg.rate == 0 else _grid(leg, lo, hi, wmax) for leg in legs]

    def design(x: np.ndarray) -> np.ndarray:
        """The model's complex columns for real unknowns: Re c and Im c of each mode (c A + c̄ B = Re c (A + B) +
        Im c i(A - B)), and each leg's offset's, 1 and i."""
        poles = np.array([pole(rpm0[k] * (1 + x[2 * k]), math.exp(x[2 * k + 1])) for k in range(m)])
        A, B = (
            np.vstack(z)
            for z in zip(
                *(_columns(leg, grid, r, poles) for leg, grid, (r, _) in zip(legs, grids, picked, strict=True)),
                strict=True,
            )
        )
        offsets = np.zeros((n, len(legs)))  # each leg its own: a tracker lags the tails one way up, the other down
        row = 0
        for k, (r, _) in enumerate(picked):
            offsets[row : row + len(r), k] = 1.0
            row += len(r)
        return np.hstack([A + B, 1j * (A - B), offsets, 1j * offsets])

    def solve(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The real unknowns (columns, sensors) and the residual (n, sensors), each column scaled to 1 for the solve."""
        size = np.max(np.abs(G), axis=0)
        Gs = G / size
        coef = np.linalg.lstsq(np.vstack([Gs.real, Gs.imag]), np.vstack([D.real, D.imag]), rcond=None)[0]
        return coef / size[:, None], D - Gs @ coef

    def residual(x: np.ndarray) -> np.ndarray:
        r = solve(design(x))[1].ravel()
        return np.concatenate([r.real, r.imag])

    res = scipy.optimize.least_squares(residual, x0, bounds=(lower, upper), x_scale=np.tile([0.01, 0.3], m))
    if not res.success:
        out.notes.append("failed")
    if np.any(np.isclose(res.x, lower, atol=1e-6)) or np.any(np.isclose(res.x, upper, atol=1e-6)):
        out.notes.append("edge")
    G = design(res.x)
    coef = solve(G)[0]
    c = (coef[:m] + 1j * coef[m : 2 * m]) * scale  # each mode's coefficient at each sensor
    model = (G @ coef) * scale
    width = legs[0].vectors.shape[1]
    for k in range(m):
        shape = np.zeros(width, dtype=complex)
        shape[sensors] = c[k]
        out.found.append(Found(rpm0[k] * (1 + res.x[2 * k]), math.exp(res.x[2 * k + 1]), shape))
    row = 0
    for r, _ in picked:
        full = np.full((len(r), width), np.nan, dtype=complex)
        full[:, sensors] = model[row : row + len(r)]
        out.curves.append((r, full))
        row += len(r)
    return out
