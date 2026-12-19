"""Active vibration control on the chain: velocity feedback, collocation, spillover, actuator lag, against a TMD.

The *Active control* page. A `Controller` measures one mass's velocity (or, with `law` `POSITION`, its
displacement) and pushes on another (or the same) with u = −g ẋ_s (u = −g x_s) through two first-order lags of time
constant τ (a sensor filter and the actuator, a second-order roll-off: with one lag alone the feedback turns into
added stiffness at high frequency, never into negative damping). `loop` is the chain's state space with the loop
open, the actuator's force an input and the force the loop asks for a row of the state, `Loop.closed` the loop
closed (the two lags' states appended when τ > 0), so its poles give each mode's damping exactly, and the live page
steps either (open while the actuator saturates). `modal_damping_estimate` is the light-feedback first-order
estimate, Δζ_r = g φ_r(a) φ_r(s) / 2ω_r, which is positive for every mode only when the sensor and actuator are
collocated. `with_tmd` adds a tuned mass damper (Den Hartog's tuning on mode 1's modal mass at its mass) for
comparison, and `skyhook` is the single-mass isolator with a damper to the sky against one to the base.

Working on it
-------------
`tracked_damping` pairs poles by `linear_sum_assignment`, real poles included, NaN once overdamped. `root_locus`
is the locus the page draws, worked out here so the page's widgets stay free of `np.linalg` (readiness).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import scipy.optimize

from .modal import state_receptance
from .model import ChainSystem, second_order

TWO_PI = 2.0 * math.pi
VELOCITY, POSITION = "velocity", "position"


@dataclass(frozen=True)
class Controller:
    sensor: int = 3  # mass index whose velocity (or displacement) is measured
    actuator: int = 3  # mass index pushed on
    gain: float = 20.0  # N·s/m (N/m for POSITION)
    lag: float = 0.0  # s, each of the two lags' time constant (0: ideal)
    law: str = VELOCITY  # what's fed back: the sensor's velocity, or its displacement


Tmd = tuple[int, float, float, float]  # (mass index, m, k, c) of an absorber hung from that mass


@dataclass(frozen=True)
class Loop:
    """The chain (with an absorber, if one hangs on it) and the loop, opened at the actuator:
    z' = A z + B f + b u, u = k·z the force the loop asks for, f a force on each of the chain's masses, x = C_x z.
    Closed (u = k·z) it's `closed`; an actuator that saturates pushes its limit instead, the loop open."""

    A: np.ndarray
    B: np.ndarray
    b: np.ndarray  # the actuator's column
    k: np.ndarray  # the force the loop asks for, as a row of the state (0 with no controller)
    Cx: np.ndarray
    n: int  # the chain's masses (the absorber's state follows them)

    @property
    def closed(self) -> np.ndarray:
        return self.A + np.outer(self.b, self.k)


def loop(system: ChainSystem, ctrl: Controller | None, tmd: Tmd | None = None) -> Loop:
    """The chain and the loop, opened at the actuator (`Loop`): its masses' states, the absorber's, then the lags'
    (τu̇₁ = −u₁ − g y_s, τu̇₂ = u₁ − u₂, the force u₂; y_s the sensor's velocity or displacement)."""
    M, C, K = system.matrices()
    n = system.n
    if tmd is not None:
        j, mt, kt, ct = tmd
        M, C, K = (np.pad(X, ((0, 1), (0, 1))) for X in (M, C, K))
        M[n, n] = mt
        for mat, v in ((K, kt), (C, ct)):
            mat[j, j] += v
            mat[n, n] += v
            mat[j, n] -= v
            mat[n, j] -= v
    m = M.shape[0]
    a = ctrl.actuator if ctrl is not None else 0
    E = np.zeros((m, n + 1))
    E[:n, :n] = np.eye(n)
    E[a, n] = 1.0  # the actuator's push on its mass
    A2, B2 = second_order(M, C, K, inputs=E)
    lagged = ctrl is not None and ctrl.lag > 0
    size = 2 * m + (2 if lagged else 0)
    A = np.zeros((size, size))
    A[: 2 * m, : 2 * m] = A2
    B = np.zeros((size, n))
    B[: 2 * m] = B2[:, :n]
    b = np.zeros(size)
    b[: 2 * m] = B2[:, n]
    k = np.zeros(size)
    if ctrl is not None:
        y = ctrl.sensor + (0 if ctrl.law == POSITION else m)  # the sensed state
        if lagged:
            t = ctrl.lag
            A[2 * m, y] = -ctrl.gain / t
            A[2 * m, 2 * m] = -1.0 / t
            A[2 * m + 1, 2 * m] = 1.0 / t
            A[2 * m + 1, 2 * m + 1] = -1.0 / t
            k[2 * m + 1] = 1.0
        else:
            k[y] = -ctrl.gain
    Cx = np.zeros((n, size))
    Cx[:, :n] = np.eye(n)
    return Loop(A, B, b, k, Cx, n)


def closed_loop(
    system: ChainSystem, ctrl: Controller | None, tmd: Tmd | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, B, C_x) of the chain with the loop closed: z' = A z + B f (f on each mass), x = C_x z."""
    lp = loop(system, ctrl, tmd)
    return lp.closed, lp.B, lp.Cx


def root_locus(system: ChainSystem, ctrl: Controller, gains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The closed loop's poles in the upper half plane (real ones included) at each of `gains`, and each pole's gain:
    (λ, g), flat, for the locus and a pole dragged along it."""
    roots = []
    for g in gains:
        lam = np.linalg.eigvals(closed_loop(system, replace(ctrl, gain=float(g)))[0])
        roots.append(lam[lam.imag >= 0])
    return np.concatenate(roots), np.repeat(np.asarray(gains, dtype=float), [len(r) for r in roots])


def poles(A: np.ndarray) -> np.ndarray:
    """A's eigenvalues in the upper half plane (real ones included), by size."""
    lam = np.linalg.eigvals(A)
    lam = lam[lam.imag >= 0]
    return lam[np.argsort(np.abs(lam))]


def frf(A: np.ndarray, B: np.ndarray, Cx: np.ndarray, out: int, inp: int, f: np.ndarray) -> np.ndarray:
    """Receptance x_out / f_inp at the frequencies f (Hz)."""
    return state_receptance(A, B[:, inp], Cx[out], f)


@dataclass(frozen=True)
class Pole:
    freq_hz: float
    zeta: float


def oscillating_poles(A: np.ndarray) -> list[Pole]:
    """The poles with Im > 0 (one per oscillating mode), by frequency."""
    lam = np.linalg.eigvals(A)
    up = sorted((p for p in lam if p.imag > 1e-9), key=lambda p: abs(p))
    return [Pole(abs(p) / TWO_PI, -p.real / abs(p)) for p in up]


def max_real(A: np.ndarray) -> float:
    return float(np.max(np.linalg.eigvals(A).real))


def modal_damping_estimate(system: ChainSystem, ctrl: Controller) -> np.ndarray:
    """Δζ_r = g φ_r(a) φ_r(s) / 2ω_r for each mode: light, ideal feedback, the modes left uncoupled."""
    w, phi = system.modes("rad/s")
    with np.errstate(divide="ignore", invalid="ignore"):
        return ctrl.gain * phi[ctrl.actuator] * phi[ctrl.sensor] / (2 * w)


def tracked_damping(system: ChainSystem, ctrl: Controller, gains: np.ndarray) -> np.ndarray:
    """Each mode's damping ratio (its pole followed from the first gain by continuity) at each gain; NaN once the
    pole has reached the real axis (no longer oscillating). Shape (len(gains), N).

    The poles in the upper half plane, real ones included, are paired with the last step's by least total
    distance (`linear_sum_assignment`), so a mode that turns overdamped keeps its own pole on the real axis
    instead of taking its neighbor's."""
    n = system.n
    out = np.full((len(gains), n), np.nan)
    prev = None
    for i, g in enumerate(gains):
        lam = np.linalg.eigvals(closed_loop(system, replace(ctrl, gain=float(g)))[0])
        if prev is None:
            up = lam[lam.imag > 1e-9]
            prev = up[np.argsort(np.abs(up))][:n]
        else:
            pool = lam[lam.imag > -1e-9]
            rows, cols = scipy.optimize.linear_sum_assignment(np.abs(prev[:, None] - pool[None, :]))
            nxt = prev.copy()
            nxt[rows] = pool[cols]
            prev = nxt
        oscillating = prev.imag > 1e-9 * np.maximum(1.0, np.abs(prev))
        out[i, : len(prev)] = np.where(oscillating, -prev.real / np.abs(prev), np.nan)
    return out


def best_gain(system: ChainSystem, ctrl: Controller, mode: int = 0, top: float | None = None) -> tuple[float, float]:
    """(g, ζ): the gain that damps `mode` most, collocated or not, and the damping it reaches."""
    w, _ = system.modes("rad/s")
    top = top or 20 * float(np.max(system.masses)) * float(w[-1])
    gains = np.concatenate([[0.0], np.geomspace(1e-3 * top, top, 400)])
    z = tracked_damping(system, ctrl, gains)[:, mode]
    i = int(np.nanargmax(z))
    return float(gains[i]), float(z[i])


def tmd_for(system: ChainSystem, mass: int, ratio: float) -> Tmd:
    """Den Hartog's absorber on mode 1 at `mass`: m_t = μ × the mode's modal mass there (1/φ²), tuned to
    f = 1/(1 + μ) and ζ = √(3μ / 8(1 + μ)³)."""
    w, phi = system.modes("rad/s")
    modal_mass = 1.0 / phi[mass, 0] ** 2
    mt = ratio * modal_mass
    wt = w[0] / (1 + ratio)
    zt = math.sqrt(3 * ratio / (8 * (1 + ratio) ** 3))
    return mass, mt, mt * wt * wt, 2 * zt * mt * wt


def skyhook(r: np.ndarray, zeta_passive: float, zeta_sky: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transmissibility |X/Y| of a mass on a spring over a moving base, against r = ω/ω_n: a passive damper
    (to the base), a skyhook damper (to an inertial frame) and both together."""
    r = np.asarray(r, dtype=float)
    passive = np.abs((1 + 2j * zeta_passive * r) / (1 - r * r + 2j * zeta_passive * r))
    sky = np.abs(1 / (1 - r * r + 2j * zeta_sky * r))
    both = np.abs((1 + 2j * zeta_passive * r) / (1 - r * r + 2j * (zeta_passive + zeta_sky) * r))
    return passive, sky, both
