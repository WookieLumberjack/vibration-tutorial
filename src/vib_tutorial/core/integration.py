"""Numerical integration of Mẍ + Cẋ + Kx = f: what the usual time-stepping schemes do to a vibration.

The *Numerical integration* page. A `Model` is one mass on a spring and a damper, optionally with a second,
light mass on a stiff spring (a mode far above the first, as a fine mesh has). Each `Scheme` steps it with a
fixed Δt: central difference, Newmark's average and linear acceleration, HHT-α, classical Runge–Kutta, explicit
Euler, and the exact first-order-hold update the rest of the app uses. `exact` is the closed form (free
vibration plus the harmonic force's steady state). For one undamped or damped oscillator, `amplification` is
each scheme's one-step map of the free motion, and `spectral` reads from it the spectral radius (stable when
≤ 1), the period's error and the damping the scheme adds, against Ω = ωΔt.

`Run` steps one scheme from a state, a step at a time, the step free to change between steps: `simulate` runs
one from the load's start, and the live page (`view_models/live_integration.py`) one for each scheme it shows.
`closed_form` is the exact state from any state, the force at any phase: the live page's true motion, carried on
from each change.

Working on it
-------------
Each scheme is its one-step amplification matrix (`tests/test_integration.py` checks `Run` against it, and each
scheme's order).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
import scipy.linalg

from .foh import foh_discretize

TWO_PI = 2.0 * math.pi


class Scheme(Enum):
    FOH = "Exact update (FOH)"
    CENTRAL = "Central difference"
    AVERAGE = "Newmark, average acceleration"
    LINEAR = "Newmark, linear acceleration"
    HHT = "HHT-α"
    RK4 = "Runge–Kutta 4"
    EULER = "Explicit Euler"


SCHEMES = tuple(Scheme)

# The largest stable Ω = ωΔt of an undamped oscillator (inf: unconditionally stable; 0: never).
STABLE_LIMIT = {
    Scheme.FOH: math.inf,
    Scheme.CENTRAL: 2.0,
    Scheme.AVERAGE: math.inf,
    Scheme.LINEAR: 2.0 * math.sqrt(3.0),
    Scheme.HHT: math.inf,
    Scheme.RK4: 2.0 * math.sqrt(2.0),
    Scheme.EULER: 0.0,
}


def newmark_parameters(scheme: Scheme, alpha: float = 0.0) -> tuple[float, float, float]:
    """(α, γ, β): HHT-α's (α ≤ 0, γ = ½ − α, β = (1 − α)²/4), or plain Newmark's (α = 0)."""
    if scheme is Scheme.HHT:
        return alpha, 0.5 - alpha, 0.25 * (1.0 - alpha) ** 2
    if scheme is Scheme.LINEAR:
        return 0.0, 0.5, 1.0 / 6.0
    return 0.0, 0.5, 0.25


@dataclass(frozen=True)
class Model:
    """A mass on a spring and a damper; with `stiff_hz` > 0 a second mass, a tenth of the first, hangs from it on a
    spring stiff enough that alone it would vibrate at `stiff_hz`."""

    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 0.0
    stiff_hz: float = 0.0

    @property
    def n(self) -> int:
        return 2 if self.stiff_hz > 0 else 1

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, k, c = self.mass, self.stiffness, self.damping
        if self.n == 1:
            return np.array([[m]]), np.array([[c]]), np.array([[k]])
        m2 = 0.1 * m
        k2 = m2 * (TWO_PI * self.stiff_hz) ** 2
        return (np.diag([m, m2]), np.array([[c, 0.0], [0.0, 0.0]]), np.array([[k + k2, -k2], [-k2, k2]]))

    def state_space(self) -> tuple[np.ndarray, np.ndarray]:
        M, C, K = self.matrices()
        n = self.n
        Mi = np.linalg.inv(M)
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -Mi @ K
        A[n:, n:] = -Mi @ C
        B = np.zeros((2 * n, n))
        B[n:] = Mi
        return A, B

    def frequencies_hz(self) -> np.ndarray:
        M, _, K = self.matrices()
        return np.sqrt(np.clip(scipy.linalg.eigh(K, M, eigvals_only=True), 0.0, None)) / TWO_PI


@dataclass(frozen=True)
class Load:
    """The first mass let go from `x0` at rest, and a force F sin 2πf t on it."""

    x0: float = 0.01
    force: float = 0.0
    freq_hz: float = 1.0

    def at(self, model: Model) -> Callable[[float], np.ndarray]:
        n = model.n
        e = np.zeros(n)
        e[0] = 1.0
        w = TWO_PI * self.freq_hz
        F = self.force
        return lambda t: e * (F * math.sin(w * t))

    def start(self, model: Model) -> np.ndarray:
        x = np.zeros(model.n)
        x[0] = self.x0
        return x


def closed_form(
    model: Model, z0: np.ndarray, force: float, freq_hz: float, phase: float, tau: np.ndarray
) -> np.ndarray:
    """The state z = [x; ẋ] τ after it was `z0`, the force F sin(2πf τ + phase) on the first mass, in closed form:
    the steady state under the sine plus the free motion that makes up the start,
    z = e^{Aτ}(z₀ − z_p(0)) + z_p(τ). A row of 2n a τ."""
    A, B = model.state_space()
    n = model.n
    w = TWO_PI * freq_hz
    b = np.zeros(n)
    b[0] = force
    # F sin(wτ + φ) = Im(F e^{i(wτ + φ)}): z_p = Im(Z e^{i(wτ + φ)}), (iw − A) Z = B F
    Z = np.linalg.solve(1j * w * np.eye(2 * n) - A, B @ b) if force else np.zeros(2 * n, dtype=complex)
    start = np.asarray(z0, dtype=float) - (Z * np.exp(1j * phase)).imag
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    # e^{Aτ} by the eigen-decomposition (A is small); expm at each τ if it's defective
    lam, V = np.linalg.eig(A)
    if np.linalg.cond(V) < 1e10:
        c = np.linalg.solve(V, start.astype(complex))
        free = ((np.exp(np.outer(tau, lam)) * c) @ V.T).real
    else:
        free = np.array([scipy.linalg.expm(A * s) @ start for s in tau])
    return free + np.outer(np.exp(1j * (w * tau + phase)), Z).imag


def exact(model: Model, load: Load, t: np.ndarray) -> np.ndarray:
    """The first mass's displacement in closed form (`closed_form` from the load's start at rest)."""
    z0 = np.concatenate([load.start(model), np.zeros(model.n)])
    return closed_form(model, z0, load.force, load.freq_hz, 0.0, t)[:, 0]


class Run:
    """One scheme stepping the model from a state at a time `t`, a step at a time: what `simulate` steps, and the
    live page's runs (`view_models/live_integration.py`). `force(t)` is the force vector at t.

    The step may change from one `step(h)` to the next, and `restart(model, x, v)` carries on from a state on a
    new model (a live change): each scheme keeps what it needs. Newmark's and HHT-α's acceleration is worked out
    again from the equation; central difference, a two-step scheme, starts again from x and its velocity
    estimate, x<sub>n−1</sub> = x − hẋ + ½h²ẍ, as at the start."""

    def __init__(
        self,
        scheme: Scheme,
        model: Model,
        x: np.ndarray,
        v: np.ndarray,
        t: float,
        force: Callable[[float], np.ndarray],
        alpha: float = -0.1,
    ) -> None:
        self.scheme, self.force, self.alpha, self.t = scheme, force, alpha, t
        self.restart(model, x, v)

    def restart(self, model: Model, x: np.ndarray, v: np.ndarray) -> None:
        self.model = model
        self.M, self.C, self.K = model.matrices()
        self.Mi = np.linalg.inv(self.M)
        self._x = np.array(x, dtype=float)
        self._v = np.array(v, dtype=float)
        self._a = self.Mi @ (self.force(self.t) - self.C @ self._v - self.K @ self._x)
        self._prev: np.ndarray | None = None  # central difference's x_{n−1}, seeded at the next step
        self._h = math.nan  # the step the factors below are for
        self._solve: tuple[np.ndarray, np.ndarray] | None = None
        self._maps: tuple[np.ndarray, ...] = ()

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def v(self) -> np.ndarray:
        """The velocity now: central difference's estimated from its last two positions, the others' their own."""
        if self.scheme is Scheme.CENTRAL and self._prev is not None:
            h = self._h
            v_half = (self._x - self._prev) / h
            a = self.Mi @ (self.force(self.t) - self.C @ v_half - self.K @ self._x)
            return v_half + 0.5 * h * a
        return self._v

    def _prepare(self, h: float) -> None:
        if h == self._h:
            return
        M, C, K = self.M, self.C, self.K
        if self.scheme is Scheme.CENTRAL:
            if self._prev is not None:  # a new step: start again from x and ẋ
                self._v = self.v
                self._a = self.Mi @ (self.force(self.t) - C @ self._v - K @ self._x)
            self._prev = self._x - h * self._v + 0.5 * h * h * self._a
            self._solve = scipy.linalg.lu_factor(M / h**2 + C / (2 * h))
            self._maps = (M / h**2 - C / (2 * h), K - 2 * M / h**2)
        elif self.scheme in (Scheme.AVERAGE, Scheme.LINEAR, Scheme.HHT):
            al, g, b = newmark_parameters(self.scheme, self.alpha)
            self._solve = scipy.linalg.lu_factor(M + (1 + al) * (g * h * C + b * h * h * K))
        else:
            A, B = self.model.state_space()
            self._maps = foh_discretize(A, B, h) if self.scheme is Scheme.FOH else (A, B)
        self._h = h

    def step(self, h: float) -> None:
        """One step of h, from t to t + h."""
        self._prepare(h)
        t0, t1 = self.t, self.t + h
        f, s = self.force, self.scheme
        if s is Scheme.CENTRAL:
            assert self._solve is not None and self._prev is not None, "set by _prepare"
            right_prev, mid = self._maps
            x_next = scipy.linalg.lu_solve(self._solve, f(t0) - mid @ self._x - right_prev @ self._prev)
            self._prev, self._x = self._x, x_next
        elif s in (Scheme.AVERAGE, Scheme.LINEAR, Scheme.HHT):
            assert self._solve is not None, "set by _prepare"
            al, g, b = newmark_parameters(s, self.alpha)
            C, K, x, v, a = self.C, self.K, self._x, self._v, self._a
            xt = x + h * v + h * h * (0.5 - b) * a
            vt = v + h * (1 - g) * a
            rhs = f((1 + al) * t1 - al * t0) - (1 + al) * (C @ vt + K @ xt) + al * (C @ v + K @ x)
            self._a = scipy.linalg.lu_solve(self._solve, rhs)
            self._x, self._v = xt + b * h * h * self._a, vt + g * h * self._a
        else:
            n = self.model.n
            z = np.concatenate([self._x, self._v])
            if s is Scheme.FOH:
                Phi, G0, G1 = self._maps
                z = Phi @ z + G0 @ f(t0) + G1 @ f(t1)
            else:
                A, B = self._maps

                def rate(t: float, z: np.ndarray) -> np.ndarray:
                    return A @ z + B @ f(t)

                if s is Scheme.EULER:
                    z = z + h * rate(t0, z)
                else:
                    k1 = rate(t0, z)
                    k2 = rate(t0 + h / 2, z + h / 2 * k1)
                    k3 = rate(t0 + h / 2, z + h / 2 * k2)
                    k4 = rate(t1, z + h * k3)
                    z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self._x, self._v = z[:n], z[n:]
        self.t = t1


def simulate(
    scheme: Scheme, model: Model, load: Load, h: float, steps: int, alpha: float = -0.1, limit: float = 1e6
) -> np.ndarray:
    """The first mass's displacement at t = 0, h, …, steps·h. Once it passes `limit` times the start (the scheme
    has blown up) the rest is NaN."""
    run = Run(scheme, model, load.start(model), np.zeros(model.n), 0.0, load.at(model), alpha)
    out = np.full(steps + 1, np.nan)
    out[0] = run.x[0]
    bound = limit * (abs(load.x0) + abs(load.force) / model.stiffness + 1e-12)
    for i in range(1, steps + 1):
        run.step(h)
        if not abs(run.x[0]) < bound:
            break
        out[i] = run.x[0]
    return out


def amplification(scheme: Scheme, Omega: float, zeta: float = 0.0, alpha: float = -0.1) -> np.ndarray:
    """The free motion's one-step map for an oscillator with ω = 1 and Δt = Ω (so Ω = ωΔt)."""
    h, w = Omega, 1.0
    A = np.array([[0.0, 1.0], [-w * w, -2 * zeta * w]])
    if scheme is Scheme.FOH:
        return scipy.linalg.expm(A * h)
    if scheme is Scheme.EULER:
        return np.eye(2) + h * A
    if scheme is Scheme.RK4:
        hA = h * A
        return np.eye(2) + hA + hA @ hA / 2 + hA @ hA @ hA / 6 + hA @ hA @ hA @ hA / 24
    if scheme is Scheme.CENTRAL:  # on [x_n, x_{n−1}]
        d = 1 + zeta * h
        return np.array([[(2 - h * h) / d, -(1 - zeta * h) / d], [1.0, 0.0]])
    al, g, b = newmark_parameters(scheme, alpha)  # on [x, v, a]
    c, k = 2 * zeta, 1.0
    lhs = 1 + (1 + al) * (g * h * c + b * h * h * k)
    cols = []
    for x, v, a in np.eye(3):
        xt = x + h * v + h * h * (0.5 - b) * a
        vt = v + h * (1 - g) * a
        a1 = (-(1 + al) * (c * vt + k * xt) + al * (c * v + k * x)) / lhs
        cols.append([xt + b * h * h * a1, vt + g * h * a1, a1])
    return np.array(cols).T


@dataclass(frozen=True)
class Spectral:
    """What a scheme does to a free vibration per step: the spectral radius ρ (stable if ≤ 1), the period's
    relative error (T̄ − T)/T, and the damping ratio of the motion it computes (NaN once it no longer
    oscillates)."""

    radius: float
    period_error: float
    damping: float


def spectral(scheme: Scheme, Omega: float, zeta: float = 0.0, alpha: float = -0.1) -> Spectral:
    lam = np.linalg.eigvals(amplification(scheme, Omega, zeta, alpha))
    radius = float(np.max(np.abs(lam)))
    oscillating = lam[lam.imag > 1e-12]
    if oscillating.size == 0:
        return Spectral(radius, math.nan, math.nan)
    principal = oscillating[np.argmax(np.abs(oscillating))]
    log = np.log(principal)  # σ + iθ per step
    theta = float(log.imag)
    exact_period = TWO_PI / math.sqrt(max(1 - zeta * zeta, 1e-300))  # damped period for ω = 1
    period = TWO_PI * Omega / theta
    return Spectral(radius, period / exact_period - 1, float(-log.real / abs(log)))


def spectral_curves(
    scheme: Scheme, Omegas: np.ndarray, zeta: float = 0.0, alpha: float = -0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ρ, period error, damping) at each Ω."""
    rows = [spectral(scheme, float(o), zeta, alpha) for o in Omegas]
    return (
        np.array([r.radius for r in rows]),
        np.array([r.period_error for r in rows]),
        np.array([r.damping for r in rows]),
    )


def stable_limit(scheme: Scheme, zeta: float = 0.0, alpha: float = -0.1) -> float:
    """The largest stable Ω (inf if none is found up to 100), by bisection on ρ ≤ 1."""
    if scheme is Scheme.EULER and zeta == 0:
        return 0.0

    def stable(o: float) -> bool:
        return spectral(scheme, o, zeta, alpha).radius <= 1 + 1e-12

    if stable(100.0) and scheme is not Scheme.EULER:
        return math.inf
    lo, hi = 1e-6, 100.0
    if not stable(lo):
        return 0.0
    # walk up to the first unstable Ω, then bisect
    o = lo
    while o < hi and stable(o):
        o *= 1.05
    lo, hi = o / 1.05, o
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if stable(mid):
            lo = mid
        else:
            hi = mid
    return lo
