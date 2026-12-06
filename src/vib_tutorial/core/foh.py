"""The exact first-order-hold (FOH) update of a linear state space, z' = A z + B f: every linear record's.

With f linear between samples h apart, the update is exact (`foh_discretize`):
z[k] = Φ z[k-1] + Γ₀ f[k-1] + Γ₁ f[k]. Diagonalized, Φ = V diag(μ) V⁻¹, it is one first-order recursive filter
per eigenvalue, η_r[k] = μ_r η_r[k-1] + (V⁻¹Γ₀ f[k-1] + V⁻¹Γ₁ f[k])_r, which `scipy.signal.lfilter` runs in C:
the virtual modal test's chain, the OMA and random-vibration records and the shock page's chain all step this
way. A defective Φ (a free chain's rigid-body λ = 0, at a small h) has no diagonal form to trust: then `FohSteps`
steps z itself.

A record from a given state, `respond` (and `free`, with no input; `run` on an update a stepper keeps), steps
the update directly: its inputs' part worked out first (Γ₀ f[k-1] + Γ₁ f[k], every input at once), then `drift`,
z[k] = Φ z[k-1] + d[k-1], in Rust (`linear_drift`) where it's built and in Python otherwise (`drift_reference`):
the One mass pages, the bounce–pitch car, the quarter-car's drive, the frame's loads and free swing, the complex
modes' free decays, the double pendulum's linear swing, the round rotor, the arm on a mass, the periodic
impulses and the force identification's pulse response. A loop stepping Φ z by hand belongs here instead.

Working on it: keep `drift` and `drift_reference` the same update, sample for sample (`tests/test_native.py`
compares them), and `FohSteps` the same as stepping it (`tests/test_foh.py`). The chain's `Simulator` keeps its own
cached `LinearSteps`, as it steps a frame at a time with an energy ledger.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable

import numpy as np
import scipy.linalg

from . import native
from .frf_matrix import MAX_EIGVEC_CONDITION


def foh_discretize(A: np.ndarray, B: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Phi, Gamma0, Gamma1): z1 = Phi z0 + Gamma0 u0 + Gamma1 u1."""
    ns, nu = B.shape
    aug = np.zeros((ns + 2 * nu, ns + 2 * nu))
    aug[:ns, :ns] = A * h
    aug[:ns, ns : ns + nu] = B * h
    aug[ns : ns + nu, ns + nu :] = np.eye(nu)
    E = scipy.linalg.expm(aug)
    Phi = E[:ns, :ns]
    G1 = E[:ns, ns : ns + nu]
    G2 = E[:ns, ns + nu :]
    return Phi, G1 - G2, G2


def _inputs(B: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B as columns and u as a row per sample, a column per input."""
    B = np.asarray(B, dtype=float)
    B = B[:, None] if B.ndim == 1 else B
    u = np.asarray(u, dtype=float).reshape(len(u), -1)
    if u.shape[1] != B.shape[1]:
        raise ValueError(f"{u.shape[1]} inputs for {B.shape[1]} columns of B")
    return B, u


def respond(A: np.ndarray, B: np.ndarray, h: float, u: np.ndarray, z0: np.ndarray | None = None) -> np.ndarray:
    """The states (len(u), n) of z' = A z + B u under u sampled every h (a row per sample, a column per input:
    a 1-D u is one input) and linear between samples, exactly. z[0] is z0 (rest by default)."""
    B, u = _inputs(B, u)
    Phi, G0, G1 = foh_discretize(A, B, h)
    return _steps(Phi, G0, G1, u, z0)


def transition(A: np.ndarray, h: float) -> np.ndarray:
    """Φ = e^{A h}: z' = A z's exact step over h."""
    return scipy.linalg.expm(A * h)


def free(A: np.ndarray, h: float, steps: int, z0: np.ndarray) -> np.ndarray:
    """The states (steps + 1, n) of z' = A z from z0, h apart: z[k] = expm(A h)ᵏ z0."""
    return drift(scipy.linalg.expm(A * h), np.zeros((steps, A.shape[0])), z0)


def run(Phi, G0, G1, u: np.ndarray, z0: np.ndarray | None = None) -> np.ndarray:
    """`respond`'s steps on an update already discretized (`foh_discretize`), for a stepper that keeps its own:
    the states (len(u), n), z[0] = z0."""
    return _steps(Phi, G0, G1, np.asarray(u, dtype=float).reshape(len(u), -1), z0)


def _steps(Phi, G0, G1, u: np.ndarray, z0: np.ndarray | None) -> np.ndarray:
    n = Phi.shape[0]
    z0 = np.zeros(n) if z0 is None else np.asarray(z0, dtype=float)
    if not len(u):
        return np.empty((0, n))
    return drift(Phi, u[:-1] @ np.asarray(G0).T + u[1:] @ np.asarray(G1).T, z0)


def drift(Phi: np.ndarray, drive: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """The states (len(drive) + 1, n) of z[k] = Φ z[k-1] + d[k-1] from z[0] = z0: the update with its inputs'
    part worked out (any number of inputs, or none: zeros for a free decay), in one pass of the Rust
    `linear_drift` where it's built."""
    z0 = np.asarray(z0, dtype=float)
    drive = np.asarray(drive, dtype=float).reshape(-1, Phi.shape[0])
    if native.module is None:
        return drift_reference(Phi, drive, z0)
    z = np.empty((len(drive) + 1, Phi.shape[0]))
    z[0] = z0
    native.module.linear_drift(np.ascontiguousarray(Phi, dtype=float), z0, np.ascontiguousarray(drive), z[1:])
    return z


def drift_reference(Phi: np.ndarray, drive: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """`drift`'s steps in Python: z[k] = Φ z[k-1] + d[k-1], from z[0] = z0."""
    z = np.empty((len(drive) + 1, Phi.shape[0]))
    z[0] = z0
    for k in range(1, len(z)):
        z[k] = Phi @ z[k - 1] + drive[k - 1]
    return z


def with_harmonic(A: np.ndarray, b: np.ndarray, omega: float) -> np.ndarray:
    """A sine drive as two more states: z' = A z + b sin Ωt becomes w' = A' w for w = (z, s, c), with
    (s, c)' = Ω (c, −s), so that from (s, c) = (sin θ, cos θ) the drive is s and e^{A' h} steps it exactly."""
    n = A.shape[0]
    out = np.zeros((n + 2, n + 2))
    out[:n, :n], out[:n, n] = A, b
    out[n, n + 1], out[n + 1, n] = omega, -omega
    return out


class MapCache[T]:
    """A stepper's maps (e^{A h}, an FOH update, its quadratic integrals) by key, worked out once: `get(key, make)`.
    Kept small (the step sizes and setups a page goes back to): past `size` entries it starts again."""

    def __init__(self, size: int = 8) -> None:
        self.size = size
        self._maps: dict[Hashable, T] = {}

    def get(self, key: Hashable, make: Callable[[], T]) -> T:
        if key not in self._maps:
            if len(self._maps) >= self.size:
                self._maps.clear()
            self._maps[key] = make()
        return self._maps[key]

    def clear(self) -> None:
        """Forget them all (the system changed)."""
        self._maps.clear()


class FohSteps:
    """The update from rest, resumable: each `run` carries on from the state and the input where the last left
    them. Inputs are a column each (`B`'s), a row per sample."""

    def __init__(self, A: np.ndarray, B: np.ndarray, h: float) -> None:
        self.Phi, self.G0, self.G1 = foh_discretize(A, B, h)
        self.f_prev = np.zeros(B.shape[1])  # the input at the last sample
        self._z = np.zeros(A.shape[0])
        mu, V = np.linalg.eig(self.Phi)
        self.modal = bool(np.linalg.cond(V) < MAX_EIGVEC_CONDITION)
        if self.modal:
            Vinv = np.linalg.inv(V)
            self._mu, self._V, self._Vinv = mu, V, Vinv
            self._b0, self._b1 = Vinv @ self.G0, Vinv @ self.G1
            self._eta = np.zeros(mu.size, dtype=complex)

    @property
    def state(self) -> np.ndarray:
        return (self._V @ self._eta).real if self.modal else self._z

    @state.setter
    def state(self, z: np.ndarray) -> None:
        if self.modal:
            self._eta = self._Vinv @ z
        else:
            self._z = np.array(z, dtype=float)

    def run(self, f: np.ndarray) -> np.ndarray:
        """The states (len(f), A's size) at the samples of f (len(f), inputs); f[k] is the input at the end of
        step k."""
        import scipy.signal  # deferred: scipy.signal adds ~0.9 s to startup

        f = np.asarray(f, dtype=float).reshape(len(f), -1)
        before = np.vstack([self.f_prev[None, :], f[:-1]])
        self.f_prev = f[-1].copy()
        if not self.modal:
            z = drift(self.Phi, before @ self.G0.T + f @ self.G1.T, self._z)[1:]
            self._z = z[-1].copy()
            return z
        drive = before @ self._b0.T + f @ self._b1.T
        eta = np.empty(drive.shape, dtype=complex)
        for r, mu in enumerate(self._mu):
            eta[:, r], _ = scipy.signal.lfilter([1.0], [1.0, -mu], drive[:, r], zi=[mu * self._eta[r]])
        self._eta = eta[-1].copy()
        return (eta @ self._V.T).real
