"""The Continuous systems page's live bodies (#478 Phase 4): a string, bar, beam or plate, and the mesh of masses
that copies it, each moving exactly from wherever it was.

Every body is linear, so each is stepped in closed form, exact at any instant, however long the frame:

* **`ModalBody`**: undamped modes with a damping ratio each (the continuum's, the plate's and the mesh's when
  nothing else damps it). A mode is an oscillator, q̈ + 2ζωq̇ + ω²q = Im(p Y e^{iθ}), with the drive's phase
  θ = θ₀ + Ωt: its motion is the steady response to the drive plus the free motion that makes up the start
  (`_free`). A rigid mode (ω = 0) drifts. The continuum is its first `MODES_1D` modes (`continuum_body`), the
  plate its first `PLATE_MODES` (`plate_body`), the mesh all of its own (`mesh_body`).
* **`ComplexBody`**: the mesh with a dashpot on its end, whose damping isn't modal: the state-space
  eigenvectors, each a first-order mode, ż = λz + forcing, in closed form the same way.
* **`Waveguide`**: a string's or bar's continuum with a matched end or a joint, which have no modes to speak of
  (a matched end takes every wave away): d'Alembert's two waves, each moved a cell a step, exact at any cell
  size; an end or the joint scatters them in closed form (`continuum_waves`' rules). It has no damping of its
  own; the matched end is its loss.

**The drive** shakes the left end, Y sin θ, where the end is held; a free end is pushed instead, with the force
ZΩY cos θ (Z the medium's impedance, μ times the wave's speed at Ω) that would move a medium going on forever
by Y. The plate is pushed at a point, `drive_force` sized so it would move that point by Y if pushed slowly.
Held and shaken, the continuum's motion is the support's static shape `support_shape` times y(t) plus its
modes; a mode is then forced by −ÿ∫μ s φ (the support's inertia), and a change of the drive's speed keeps the
medium's velocity, not the modes' (`ModalBody.set_drive`, its `gamma`). The mesh's coordinates are absolute:
the shaken node and the massless slopes condensed onto it follow y.

**Starting from a shape.** `start` takes each body's own coordinates; `continuum_coords`, `mesh_coords` and
`plate_coords` turn a displacement and a velocity (along s = x/L, or across the plate) into them, by projecting
onto the modes. So a pluck, a tap or a live change of the medium starts each body from the shape it had (the
page's rules are the live model's). `static_shape` is the shape a hand holding a point pulls it to: a string's
or bar's in closed form (piecewise linear, balanced against the inertia where nothing holds it), a beam's and
a plate's from their modes' flexibility.

**The wavenumber, measured.** `wavenumber(A, spacing, terms)` reads a driven steady pattern's wavenumber off
complex amplitudes A at equally spaced points of a uniform stretch: a string's or bar's (three terms) satisfy
A_{j−1} + A_{j+1} = 2cos(κd) A_j whatever the ends make of the waves, a beam's (five: bending waves and their
near fields) A_{j−2} − pA_{j−1} + qA_j − pA_{j+1} + A_{j+2} = 0, with 2cos κd a root of y² − py + q − 2 = 0. It
is exact for the mesh's Bloch waves too, so past the mesh's cut-off (or in a two-mass chain's gap) no root is a
cosine: that wave doesn't travel, it dies along the mesh.

Working on it
-------------
Qt-free and NumPy only (core's rule); the page's live model is `view_models/live_continuum.py`. The continuum's
modes are `core/continuum.py`'s exact ones (a thick beam's frequencies Timoshenko's from `beams_plates`, its
shapes Euler–Bernoulli's: exact pinned–pinned, an approximation otherwise, which the page labels). The mesh is
`continuum.element_matrices`, with a joint's or two masses a cell's changes. `tests/test_continuum_bodies.py`
checks each body against an independent solution (a mode's free motion, the steady response, the waveguide
against the modes, the mesh against `continuum_waves.WaveRun`), and the wavenumbers against the dispersion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.linalg
import scipy.special

from .beams_plates import Beam, Material, Plate, Theory, beam_omega, circular_modes, rect_modes
from .continuum import (
    Continuum,
    End,
    Kind,
    Scheme,
    _beam_basis,
    _beam_matrix,
    element_matrices,
)

TWO_PI = 2.0 * math.pi
S_POINTS = 801  # along s = x/L: where the continuum is drawn and its shapes are integrated
MODES_1D = 240  # the continuum's modes
PLATE_MODES = 120  # the plate's
PLATE_POINTS = 61  # across the plate's longer side (a circular plate's diameter)
RESONANCE = 1e-9  # an undamped mode driven exactly at its frequency answers as if this damped it (2ζ)
CELLS = 2000  # the waveguide's cells along the length
POISSON = 0.3


def s_grid(points: int = S_POINTS) -> np.ndarray:
    return np.linspace(0.0, 1.0, points)


def trapezoid_weights(points: int) -> np.ndarray:
    w = np.full(points, 1.0 / (points - 1))
    w[[0, -1]] *= 0.5
    return w


# ------------------------------------------------------------- the drive
@dataclass(frozen=True)
class Forcing:
    """A body's drive now: amplitude Y (m), speed Ω (rad/s), each mode's (or state's) forcing per unit Y as a
    complex p (forcing Im(p Y e^{iθ})), and the support's displacement as Y sin θ when it's shaken."""

    amplitude: float = 0.0
    omega: float = 0.0
    p: np.ndarray | None = None
    support: bool = False

    @property
    def on(self) -> bool:
        return self.amplitude != 0.0 and self.omega > 0.0 and self.p is not None


class _Phased:
    """A body's drive phase and its shaken support (what every body shares)."""

    forcing: Forcing
    theta0: float
    t0: float

    def theta(self, t: float | np.ndarray) -> float | np.ndarray:
        return self.theta0 + self.forcing.omega * (np.asarray(t, dtype=float) - self.t0)

    def support(self, t: float) -> tuple[float, float]:
        """The shaken support's displacement and velocity at t (0, 0 when it isn't)."""
        f = self.forcing
        if not (f.on and f.support):
            return 0.0, 0.0
        th = float(self.theta(t))
        return f.amplitude * math.sin(th), f.amplitude * f.omega * math.cos(th)


class _Outputs(_Phased):
    """A body whose coordinates map to its outputs by `phi`, its shaken support's by `static`."""

    phi: np.ndarray
    static: np.ndarray | None

    def coords(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def outputs(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The outputs' displacements and velocities at t."""
        q, v = self.coords(t)
        u, w = q @ self.phi, v @ self.phi
        y, yd = self.support(t)
        if self.static is not None and (y or yd):
            u, w = u + y * self.static, w + yd * self.static
        return u, w


class ModalBody(_Outputs):
    """Modes with a damping ratio each, in closed form (see the module). `phi` maps the modal coordinates to the
    outputs (a row a mode), `static` the support's displacement to them (None: no support shaken), `gamma` the
    support's static shape on each mode (None: the coordinates are absolute, as the mesh's)."""

    def __init__(
        self,
        omega: np.ndarray,
        zeta: np.ndarray,
        phi: np.ndarray,
        static: np.ndarray | None = None,
        gamma: np.ndarray | None = None,
    ) -> None:
        self.omega = np.asarray(omega, dtype=float)
        self.zeta = np.where(self.omega > 0, zeta, 0.0)
        self.phi = phi
        self.static = static
        self.gamma = gamma
        n = self.omega.size
        self.t0, self.theta0 = 0.0, 0.0
        self.q0, self.v0 = np.zeros(n), np.zeros(n)
        self.forcing = Forcing()
        self._steady = np.zeros(n, dtype=complex)

    @property
    def size(self) -> int:
        return self.omega.size

    @property
    def steady(self) -> np.ndarray:
        """Each mode's steady response to the drive now, g: q = Im(g e^{iθ}) once the start-up has died."""
        return self._steady

    def _gain(self, forcing: Forcing) -> np.ndarray:
        if not forcing.on:
            return np.zeros(self.size, dtype=complex)
        w, z, big = self.omega, self.zeta, forcing.omega
        assert forcing.p is not None, "on: it has its forcing"
        den = w * w - big * big + 2j * z * w * big
        den = np.where(np.abs(den) < RESONANCE * big * big, RESONANCE * big * big * 1j, den)  # undamped, on a mode
        return forcing.p * forcing.amplitude / den

    def start(self, t: float, q: np.ndarray, v: np.ndarray) -> None:
        """Carry on from modal coordinates q, q̇ at t, the drive's phase running on."""
        self.theta0 = float(self.theta(t))
        self.t0 = t
        self.q0, self.v0 = np.array(q, dtype=float), np.array(v, dtype=float)

    def set_drive(self, t: float, forcing: Forcing, theta: float) -> None:
        """A new drive from t, its phase θ there. The medium's displacement and velocity carry on: where the
        support is shaken, the modes take up its change of speed (and of place, if the amplitude changed)."""
        q, v = self.coords(t)
        y0, yd0 = self.support(t)
        self.forcing = forcing
        self.theta0, self.t0 = theta, t
        self._steady = self._gain(forcing)
        y1, yd1 = self.support(t)
        if self.gamma is not None:
            q, v = q + self.gamma * (y0 - y1), v + self.gamma * (yd0 - yd1)
        self.q0, self.v0 = q, v

    def coords_many(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """q and q̇ at each t (a row a time)."""
        tau = np.atleast_1d(np.asarray(t, dtype=float))[:, None] - self.t0
        g = self._steady
        e0 = np.exp(1j * self.theta0)
        h0 = self.q0 - (g * e0).imag
        hd0 = self.v0 - (1j * self.forcing.omega * g * e0).imag
        h, hd = _free(self.omega, self.zeta, h0, hd0, tau)
        if self.forcing.on:
            e = np.exp(1j * (self.theta0 + self.forcing.omega * tau))
            h = h + (g * e).imag
            hd = hd + (1j * self.forcing.omega * g * e).imag
        return h, hd

    def coords(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        q, v = self.coords_many(np.array([t]))
        return q[0], v[0]

    def outputs_many(self, t: np.ndarray, columns: np.ndarray | None = None) -> np.ndarray:
        """The outputs' displacements at each t (a row a time), or only those in `columns`."""
        q, _ = self.coords_many(t)
        return _with_support(self, t, q, columns)


def _with_support(body, t, coords: np.ndarray, columns: np.ndarray | None) -> np.ndarray:
    """Coordinates (a row a time) to outputs, the shaken support's static part added."""
    phi = body.phi if columns is None else body.phi[:, columns]
    out = coords @ phi
    f = body.forcing
    if body.static is not None and f.on and f.support:
        static = body.static if columns is None else body.static[columns]
        out = out + np.outer(f.amplitude * np.sin(np.atleast_1d(body.theta(t))), static)
    return out


def _free(omega, zeta, h0, hd0, tau) -> tuple[np.ndarray, np.ndarray]:
    """Each mode's free motion τ after (h₀, ḣ₀): damped where ω > 0, a drift where it's rigid."""
    flexible = omega > 0
    wn = np.where(flexible, omega, 1.0)
    wd = wn * np.sqrt(1.0 - zeta * zeta)
    zw = zeta * omega
    e = np.exp(-zw * tau)
    c, s = np.cos(wd * tau), np.sin(wd * tau)
    h = e * (h0 * c + (hd0 + zw * h0) / wd * s)
    hd = e * (hd0 * c - (omega * omega * h0 + zw * hd0) / wd * s)
    h = np.where(flexible, h, h0 + hd0 * tau)
    hd = np.where(flexible, hd, hd0 + 0.0 * tau)
    return h, hd


class ComplexBody(_Outputs):
    """A damped mesh whose damping isn't modal (a dashpot on its end): the state z = [x; ẋ] on its free DOFs,
    by the eigenvectors of its state matrix (see the module). `phi` maps x to the outputs (a row a DOF)."""

    def __init__(self, k: np.ndarray, m: np.ndarray, c: np.ndarray, phi: np.ndarray, static: np.ndarray | None) -> None:
        n = k.shape[0]
        self.n = n
        self.m = m
        a = np.zeros((2 * n, 2 * n))
        a[:n, n:] = np.eye(n)
        a[n:, :n] = -np.linalg.solve(m, k)
        a[n:, n:] = -np.linalg.solve(m, c)
        self.lam, self.v = np.linalg.eig(a)
        self.w = np.linalg.inv(self.v)
        self.phi = phi
        self.static = static
        self.t0, self.theta0 = 0.0, 0.0
        self.eta0 = np.zeros(2 * n, dtype=complex)
        self.forcing = Forcing()
        self._up = np.zeros(2 * n, dtype=complex)
        self._down = np.zeros(2 * n, dtype=complex)

    @property
    def size(self) -> int:
        return 2 * self.n

    def _particular(self, tau: np.ndarray) -> np.ndarray:
        """η_p τ after the anchor (a row a τ)."""
        if not self.forcing.on:
            return np.zeros((tau.size, self.lam.size), dtype=complex)
        th = (self.theta0 + self.forcing.omega * tau)[:, None]
        return (self._up * np.exp(1j * th) - self._down * np.exp(-1j * th)) / 2j

    def start(self, t: float, x: np.ndarray, v: np.ndarray) -> None:
        self.theta0 = float(self.theta(t))
        self.t0 = t
        self.eta0 = self.w @ np.concatenate([x, v]).astype(complex)

    def set_drive(self, t: float, forcing: Forcing, theta: float) -> None:
        x, v = self.coords(t)
        self.forcing = forcing
        if forcing.on:
            assert forcing.p is not None, "on: it has its forcing"
            b = np.concatenate([np.zeros(self.n), np.linalg.solve(self.m, forcing.p)]) * forcing.amplitude
            big = forcing.omega
            self._up = (self.w @ b) / (1j * big - self.lam)
            self._down = (self.w @ np.conj(b)) / (-1j * big - self.lam)
        self.theta0, self.t0 = theta, t
        self.eta0 = self.w @ np.concatenate([x, v]).astype(complex)

    def coords_many(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tau = np.atleast_1d(np.asarray(t, dtype=float)) - self.t0
        p0 = self._particular(np.zeros(1))[0]
        eta = np.exp(np.outer(tau, self.lam)) * (self.eta0 - p0) + self._particular(tau)
        z = (eta @ self.v.T).real
        return z[:, : self.n], z[:, self.n :]

    def coords(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        x, v = self.coords_many(np.array([t]))
        return x[0], v[0]

    def outputs_many(self, t: np.ndarray, columns: np.ndarray | None = None) -> np.ndarray:
        x, _ = self.coords_many(t)
        return _with_support(self, t, x, columns)


# ------------------------------------------------------------- the continuum's modes
@lru_cache(maxsize=32)
def unit_shapes(kind: Kind, left: End, right: End, count: int = MODES_1D) -> tuple[np.ndarray, np.ndarray, int]:
    """On a unit length: the flexible modes' κL (count) and the modes' shapes along `s_grid` (the rigid ones
    first, then the flexible, a row each, normalized so ∫φ² ds = 1), and how many are rigid."""
    s = s_grid()
    unit = Continuum(kind, 1.0, left, right)
    roots = unit.exact_wavenumbers(count)
    if kind is not Kind.BEAM:
        flexible = np.sin(np.outer(roots, s)) if left is End.FIXED else np.cos(np.outer(roots, s))
    else:
        rows = []
        for beta in roots:
            mat = _beam_matrix(left, right, np.array([beta]))[0]
            a = np.linalg.svd(mat)[2][-1]  # the end conditions' null vector
            rows.append(_beam_basis(beta * s, beta, 0) @ a)
        flexible = np.array(rows)
    rigid = {
        0: [],
        1: [s if left is End.PINNED else (1.0 - s) if right is End.PINNED else np.ones_like(s)],
        2: [np.ones_like(s), s - 0.5],
    }[unit.rigid_modes]
    shapes = np.array(rigid + list(flexible)) if rigid else flexible
    w = trapezoid_weights(s.size)
    shapes = shapes / np.sqrt((shapes * shapes) @ w)[:, None]
    shapes.setflags(write=False)
    roots.setflags(write=False)
    return roots, shapes, len(rigid)


def continuum_omega(c: Continuum, theory: Theory = Theory.EULER, poisson: float = POISSON, count: int = MODES_1D):
    """The continuum's modes' ω (rad/s), the rigid ones 0, in `unit_shapes`' order. A beam's by its theory, on
    Euler–Bernoulli's wavenumbers."""
    roots, _, rigid = unit_shapes(c.kind, c.left, c.right, count)
    kappa = roots / c.length
    if c.kind is Kind.BEAM and theory is not Theory.EULER:
        beam = Beam(c.length, c.depth, c.width, Material(c.modulus, poisson, c.density))
        flexible = beam_omega(beam, kappa, theory)
    else:
        flexible = c.omega(kappa)
    return np.concatenate([np.zeros(rigid), flexible])


def support_shape(c: Continuum) -> np.ndarray | None:
    """The static shape along s when the left end, held, is moved by 1 (the others held as they are), or None
    when the left end is free (it's pushed, not shaken)."""
    s = s_grid()
    if c.left is End.FREE:
        return None
    if c.kind is not Kind.BEAM:
        return 1.0 - s if c.right is End.FIXED else np.ones_like(s)

    # w = a + b s + c s² + d s³: the left end's conditions with w(0) = 1, the right's held
    def rows(at: float) -> dict[int, np.ndarray]:
        return {
            0: np.array([1.0, at, at * at, at**3]),
            1: np.array([0.0, 1.0, 2 * at, 3 * at * at]),
            2: np.array([0.0, 0.0, 2.0, 6 * at]),
            3: np.array([0.0, 0.0, 0.0, 6.0]),
        }

    conditions = {End.CLAMPED: (0, 1), End.PINNED: (0, 2), End.FREE: (2, 3)}
    left, right = rows(0.0), rows(1.0)
    mat = np.array([left[o] for o in conditions[c.left]] + [right[o] for o in conditions[c.right]])
    rhs = np.array([1.0, 0.0, 0.0, 0.0])
    coef = np.linalg.lstsq(mat, rhs, rcond=None)[0]
    return coef[0] + coef[1] * s + coef[2] * s * s + coef[3] * s**3


def impedance(c: Continuum, omega: float, theory: Theory = Theory.EULER) -> float:
    """μ times the wave's phase speed at Ω: what a free end pushed by the drive works against."""
    mu = c.mass_per_length
    if c.kind is not Kind.BEAM:
        return mu * c.speed
    return mu * math.sqrt(c.speed * max(omega, 1e-12))  # ω/κ with ω = aκ²


def continuum_body(
    c: Continuum, zeta: float, theory: Theory = Theory.EULER, poisson: float = POISSON, count: int = MODES_1D
) -> ModalBody:
    """The continuum by its modes, drawn along `s_grid` (see the module)."""
    _, shapes, _ = unit_shapes(c.kind, c.left, c.right, count)
    m = c.mass_per_length * c.length
    phi = shapes / math.sqrt(m)  # ∫μφ² dx = 1
    omega = continuum_omega(c, theory, poisson, count)
    static = support_shape(c)
    gamma = None if static is None else (phi * static) @ trapezoid_weights(static.size) * m
    return ModalBody(omega, np.full(omega.size, zeta), phi, static, gamma)


def continuum_forcing(body: ModalBody, c: Continuum, amplitude: float, omega: float, theory=Theory.EULER) -> Forcing:
    """The drive on the continuum's modes (see the module): the support's inertia where the left end is held, a
    push ZΩY cos θ on the free end where it isn't."""
    if amplitude == 0.0 or omega <= 0:
        return Forcing()
    if body.gamma is not None:
        return Forcing(amplitude, omega, (omega * omega * body.gamma).astype(complex), support=True)
    z = impedance(c, omega, theory)
    return Forcing(amplitude, omega, 1j * z * omega * body.phi[:, 0], support=False)


def continuum_coords(body: ModalBody, c: Continuum, u: np.ndarray, v: np.ndarray, t: float):
    """Modal coordinates for a displacement u and velocity v along `s_grid`, the shaken support's static part at
    t taken out."""
    m = c.mass_per_length * c.length
    w = trapezoid_weights(u.size) * m
    y, yd = body.support(t)
    if body.static is not None:
        u, v = u - y * body.static, v - yd * body.static
    return (body.phi * u) @ w, (body.phi * v) @ w


def static_shape(c: Continuum, at: float, theory: Theory = Theory.EULER) -> np.ndarray:
    """The continuum's shape along s with a hand holding s = `at` at 1 (see the module), or zeros where that
    point can't move. A string's or bar's in closed form, a beam's from its modes."""
    s = s_grid()
    if c.kind is not Kind.BEAM:
        return string_static(s, at, c.left, c.right, np.ones_like(s), np.ones_like(s))
    body = continuum_body(c, 0.0, theory)
    flexible = body.omega > 0
    phi = body.phi[flexible]
    p = np.array([np.interp(at, s, row) for row in phi])
    shape = (p / body.omega[flexible] ** 2) @ phi
    peak = float(np.interp(at, s, shape))
    return shape / peak if abs(peak) > 1e-12 * max(np.max(np.abs(shape)), 1e-300) else np.zeros_like(s)


def string_static(
    s: np.ndarray, at: float, left: End, right: End, compliance: np.ndarray, mass: np.ndarray
) -> np.ndarray:
    """A string's or bar's static shape along s with a point force at `at`, scaled so it's 1 there: the internal
    force piecewise constant (or balanced against the inertia when neither end holds it), the slope its force
    times the local compliance. `compliance` and `mass` are per length, relative (a joint's sides)."""
    held_left, held_right = left is not End.FREE, right is not End.FREE
    ds = np.diff(s)
    g = 0.5 * (compliance[:-1] + compliance[1:])  # each cell's
    past = np.clip(s[1:] - np.maximum(s[:-1], at), 0.0, None)  # each cell's length past the hand

    def integrate(smooth: np.ndarray) -> np.ndarray:
        """u from the internal force: its smooth part (at the nodes) less the hand's step, integrated exactly."""
        cell = g * (0.5 * (smooth[:-1] + smooth[1:]) * ds - past)
        return np.concatenate([[0.0], np.cumsum(cell)])

    ones = np.ones_like(s)
    if held_left and held_right:  # N₀ − step, with u(1) = 0
        smooth = float(np.sum(g * past) / np.sum(g * ds)) * ones
    elif held_left:  # nothing past the hand
        smooth = ones
    elif held_right:  # −1 past the hand, u(1) = 0
        smooth = 0.0 * ones
    else:  # free–free: balanced by the inertia
        m = _cumulative(mass, s)
        smooth = m / m[-1]
    u = integrate(smooth)
    if held_right and not held_left:
        u = u - u[-1]
    if not (held_left or held_right):
        w = trapezoid_weights(s.size) * mass
        u = u - (u @ w) / w.sum()
    i = int(np.clip(np.searchsorted(s, at, side="right") - 1, 0, ds.size - 1))
    peak = float(u[i] + g[i] * 0.5 * (smooth[i] + smooth[i + 1]) * (at - s[i]))
    return u / peak if abs(peak) > 1e-12 * max(float(np.max(np.abs(u))), 1e-300) else np.zeros_like(s)


def _cumulative(f: np.ndarray, s: np.ndarray) -> np.ndarray:
    out = np.zeros_like(s)
    out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))
    return out


# ------------------------------------------------------------- the mesh
@dataclass(frozen=True)
class MeshSpec:
    """The mesh: N elements, its mass shared out by `scheme`; `cell_ratio` m₂/m₁ alternates the nodes' masses
    (two masses a cell, lumped strings and bars only; 1: uniform); a joint at `joint_at` (s) with the far side's
    impedance `joint_ratio` times; the right end a matched dashpot when `matched`."""

    elements: int
    scheme: Scheme = Scheme.LUMPED
    cell_ratio: float = 1.0
    joint_at: float | None = None
    joint_ratio: float = 2.0
    matched: bool = False


def far_side(c: Continuum, ratio: float) -> Continuum:
    """The medium past a joint with `ratio` times its impedance: a string's mass per length × ratio² (same
    tension: the speed ÷ ratio), a bar's section × ratio (its width)."""
    if c.kind is Kind.STRING:
        return c.with_(line_density=c.line_density * ratio * ratio)
    return c.with_(width=c.width * ratio)


def joint_node(spec: MeshSpec) -> int | None:
    if spec.joint_at is None:
        return None
    return int(np.clip(round(spec.joint_at * spec.elements), 1, spec.elements - 1))


def node_masses(spec: MeshSpec) -> np.ndarray:
    """Each node's mass factor in a two-masses-a-cell chain: alternating 2/(1 + r), 2r/(1 + r), so the cells keep
    the medium's mass."""
    n = spec.elements + 1
    r = spec.cell_ratio
    w = np.where(np.arange(n) % 2 == 0, 2.0 / (1.0 + r), 2.0 * r / (1.0 + r))
    return w


class Mesh:
    """The mesh's matrices, condensed (the lumped beam's slopes) and split into the moving DOFs a, the shaken
    node b and the held ones (see the module)."""

    def __init__(self, c: Continuum, spec: MeshSpec) -> None:
        self.continuum, self.spec = c, spec
        n_el = spec.elements
        d = c.dofs_per_node
        self.d = d
        size = (n_el + 1) * d
        h = c.length / n_el
        self.h = h
        self.nodes = np.linspace(0.0, c.length, n_el + 1)
        k = np.zeros((size, size))
        m = np.zeros((size, size))
        jn = joint_node(spec)
        far = far_side(c, spec.joint_ratio) if jn is not None else c
        for e in range(n_el):
            ke, me = element_matrices(far if jn is not None and e >= jn else c, h, spec.scheme)
            sl = slice(e * d, (e + 2) * d)
            k[sl, sl] += ke
            m[sl, sl] += me
        if spec.cell_ratio != 1.0:
            w = np.repeat(node_masses(spec), d)
            m = m * np.sqrt(np.outer(w, w))  # lumped: each node's mass times its factor
        cmat = np.zeros((size, size))
        right = c.right
        if spec.matched:
            right = End.FREE
            cmat[-d, -d] = math.sqrt(far.rigidity * far.mass_per_length)
        held = set()
        for node, end in ((0, c.left), (n_el, right)):
            if end in (End.FIXED, End.PINNED, End.CLAMPED):
                held.add(node * d)
            if end is End.CLAMPED:
                held.add(node * d + 1)
        self.shaken = 0 if c.left is not End.FREE else None  # the left deflection, when it's held
        free = np.array([i for i in range(size) if i not in held], dtype=int)
        massless = free[np.all(np.abs(m[np.ix_(free, free)]) == 0.0, axis=0)]
        a = np.array([i for i in free if i not in set(massless)], dtype=int)
        o = massless
        self.a, self.o, self.size = a, o, size
        kaa, kao, koo = k[np.ix_(a, a)], k[np.ix_(a, o)], k[np.ix_(o, o)]
        self.ta = np.zeros((size, a.size))  # x_a → every DOF
        self.ta[a, np.arange(a.size)] = 1.0
        self.ty = np.zeros(size)  # the shaken support's y → every DOF
        kcb = np.zeros(a.size)
        mab = np.zeros(a.size)
        if self.shaken is not None:
            self.ty[self.shaken] = 1.0
            kcb = k[a, self.shaken].copy()
            mab = m[a, self.shaken].copy()
        if o.size:
            koa = k[np.ix_(o, a)]
            solve_oa = np.linalg.solve(koo, koa)
            self.ta[o] = -solve_oa
            kc = kaa - kao @ solve_oa
            if self.shaken is not None:
                solve_ob = np.linalg.solve(koo, k[o, self.shaken])
                self.ty[o] = -solve_ob
                kcb = kcb - kao @ solve_ob
        else:
            kc = kaa
        self.k, self.m, self.c = kc, m[np.ix_(a, a)], cmat[np.ix_(a, a)]
        self.kcb, self.mab = kcb, mab
        self.far = far

    def support_force(self, omega: float) -> np.ndarray:
        """The moving DOFs' force per unit support displacement, at Ω: −(K_ab − Ω²M_ab)."""
        return -(self.kcb - omega * omega * self.mab)

    def push_force(self, omega: float, theory: Theory = Theory.EULER) -> np.ndarray:
        """The free left end pushed, ZΩ cos θ a unit Y, as a complex force (see the module)."""
        f = np.zeros(self.a.size, dtype=complex)
        f[int(np.flatnonzero(self.a == 0)[0])] = 1j * impedance(self.continuum, omega, theory) * omega
        return f

    def dofs(self, values: np.ndarray) -> np.ndarray:
        """Every DOF from the moving ones (the held and the shaken at 0)."""
        return self.ta @ values

    def deflections(self, full: np.ndarray) -> np.ndarray:
        return full[..., :: self.d]


def mesh_body(mesh: Mesh, zeta: float) -> ModalBody | ComplexBody:
    """The mesh by its modes (or, with a dashpot, its state's), its outputs every DOF (see the module)."""
    out_static = mesh.ty if mesh.shaken is not None else None
    if mesh.spec.matched:
        return ComplexBody(mesh.k, mesh.m, mesh.c, mesh.ta.T, out_static)
    lam, vecs = scipy.linalg.eigh(mesh.k, mesh.m)
    omega = np.sqrt(np.clip(lam, 0.0, None))
    omega[omega < 1e-6 * max(float(omega[-1]), 1e-300)] = 0.0
    return ModalBody(omega, np.full(omega.size, zeta), (mesh.ta @ vecs).T, out_static, None)


def mesh_forcing(body: ModalBody | ComplexBody, mesh: Mesh, amplitude: float, omega: float, theory=Theory.EULER):
    """The drive on the mesh: its left node shaken where it's held, pushed where it's free."""
    if amplitude == 0.0 or omega <= 0:
        return Forcing()
    support = mesh.shaken is not None
    f = mesh.support_force(omega).astype(complex) if support else mesh.push_force(omega, theory)
    if isinstance(body, ComplexBody):
        return Forcing(amplitude, omega, f, support)
    vecs = _mass_normalized(body, mesh)
    return Forcing(amplitude, omega, vecs.T @ f, support)


def _mass_normalized(body: ModalBody, mesh: Mesh) -> np.ndarray:
    """The modes on the moving DOFs (a column each), from the outputs they were mapped to."""
    return body.phi[:, mesh.a].T


def mesh_coords(body: ModalBody | ComplexBody, mesh: Mesh, x_full: np.ndarray, v_full: np.ndarray):
    """The body's coordinates for every DOF's displacement and velocity (only the moving ones count: the rest
    follow them)."""
    x, v = x_full[mesh.a], v_full[mesh.a]
    if isinstance(body, ComplexBody):
        return x, v
    vecs = _mass_normalized(body, mesh)
    return vecs.T @ mesh.m @ x, vecs.T @ mesh.m @ v


def mesh_field_from(c: Continuum, mesh: Mesh, s: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Every DOF's value for a shape u along s: the deflections at the nodes, a beam's slopes from u's slope."""
    nodes = mesh.nodes / c.length
    full = np.zeros(mesh.size)
    full[:: mesh.d] = np.interp(nodes, s, u)
    if mesh.d == 2:
        slope = np.gradient(u, s) / c.length
        full[1::2] = np.interp(nodes, s, slope)
    return full


def dof_curve(mesh: Mesh, full: np.ndarray, s: np.ndarray) -> np.ndarray:
    """A shape on every DOF between the nodes, along s, as the elements interpolate it (linear, or Hermite's
    cubics with the slopes)."""
    n_el = mesh.spec.elements
    x = np.clip(np.asarray(s, dtype=float), 0.0, 1.0) * n_el
    e = np.minimum(x.astype(int), n_el - 1)
    r = x - e
    if mesh.d == 1:
        return full[e] * (1 - r) + full[e + 1] * r
    h = mesh.h
    w1, t1, w2, t2 = full[2 * e], full[2 * e + 1], full[2 * e + 2], full[2 * e + 3]
    return (
        w1 * (1 - 3 * r**2 + 2 * r**3)
        + t1 * h * (r - 2 * r**2 + r**3)
        + w2 * (3 * r**2 - 2 * r**3)
        + t2 * h * (-(r**2) + r**3)
    )


# ------------------------------------------------------------- the waveguide
class Waveguide(_Phased):
    """A string's or bar's continuum as d'Alembert's two waves (see the module): `x` its cells' places, a
    joint's side's at its own speed; stepped `tau` at a time."""

    def __init__(self, c: Continuum, spec: MeshSpec) -> None:
        if c.kind is Kind.BEAM:
            raise ValueError("a beam's waves aren't a waveguide's")
        self.continuum = c
        self.far = far_side(c, spec.joint_ratio) if spec.joint_at is not None else c
        node = joint_node(spec)
        self.joint_x = None if node is None else node * c.length / spec.elements
        sides = [(0.0, self.joint_x if self.joint_x is not None else c.length, c.speed)]
        if self.joint_x is not None:
            sides.append((self.joint_x, c.length, self.far.speed))
        transit = sum((b - a) / v for a, b, v in sides)
        self.tau = transit / CELLS
        xs, speeds = [], []
        for i, (a, b, v) in enumerate(sides):
            cells = max(1, round((b - a) / (v * self.tau)))
            x = np.linspace(a, b, cells + 1)[(1 if i else 0) :]
            xs.append(x)
            speeds.append(np.full(x.size, v))
        self.x = np.concatenate(xs)
        self.speed = np.concatenate(speeds)
        self.junction = None if self.joint_x is None else len(xs[0]) - 1
        self.left_free = c.left is End.FREE
        self.rho_right = 0.0 if spec.matched else (1.0 if c.right is End.FREE else -1.0)
        q = spec.joint_ratio
        self.scatter = ((1.0 - q) / (1.0 + q), 2.0 / (1.0 + q))
        self.r = np.zeros(self.x.size)
        self.l = np.zeros(self.x.size)
        self._r_in = 0.0
        self.t = 0.0
        self.forcing = Forcing()
        self.theta0, self.t0 = 0.0, 0.0
        self._base = 0.0  # the pushed end's drive at its start (its integral starts there)

    def drive_value(self, t: float) -> float:
        f = self.forcing
        return f.amplitude * math.sin(float(self.theta(t))) if f.on else 0.0

    def set_drive(self, t: float, forcing: Forcing, theta: float) -> None:
        old = self.drive_value(t) - self._base if self.left_free else 0.0
        self.forcing, self.theta0, self.t0 = forcing, theta, t
        self._base = self.drive_value(t) - old  # the pushed end's integral runs on

    def start(self, t: float, u: np.ndarray, v: np.ndarray) -> None:
        """From a displacement and velocity at the cells: r = (u − D)/2, l = (u + D)/2, with D = P/Z, P = ∫μv dx
        the momentum up to x and Z = μc the impedance there (dD/dx = v/c within a stretch). Still stretches have
        r = K, l = −K, which every end and the joint pass on as they are only if K goes as 1/Z across the joint
        (P is continuous there) and P's constant suits the ends: a matched end lets no wave in (l = 0 there), a
        free end reflects r whole (D = 0 there). Else a still stretch would send out a front that isn't there."""
        self.t = t
        mu = np.full(self.x.size, self.continuum.mass_per_length)
        if self.junction is not None:
            mu[self.junction + 1 :] = self.far.mass_per_length
        z = mu * self.speed
        p = _cumulative(mu * v, self.x)
        if self.rho_right == 0.0:  # matched: no wave comes in, l(L) = 0
            p = p - p[-1] - z[-1] * u[-1]
        elif self.rho_right > 0 and not self.left_free:  # free right end: D(L) = 0
            p = p - p[-1]
        d = p / z
        self.r, self.l = 0.5 * (u - d), 0.5 * (u + d)
        self._r_in = 0.0
        j = self.junction
        if j is not None:  # the joint's cell: its l and the r arriving are the near side's, its r the far side's
            self._r_in = float(self.r[j])
            self.r[j] = 0.5 * (u[j] - p[j] / (self.far.mass_per_length * self.far.speed))

    def steps(self, until: float) -> list[float]:
        """Step on to `until` (whole steps); the times stepped to."""
        times = []
        while self.t + self.tau <= until + 1e-12 * self.tau:
            self.t += self.tau
            self._step()
            times.append(self.t)
        return times

    def _step(self) -> None:
        r, l = self.r, self.l
        j = self.junction
        if j is not None:
            r_in, l_in = r[j - 1], l[j + 1]
        r[1:] = r[:-1].copy()
        l[:-1] = l[1:].copy()
        drive = self.drive_value(self.t)
        r[0] = (l[0] + drive - self._base) if self.left_free else (drive - l[0])
        l[-1] = self.rho_right * r[-1]
        if j is not None:
            refl, trans = self.scatter
            l[j] = refl * r_in + (2.0 - trans) * l_in
            r[j] = trans * r_in - refl * l_in
            self._r_in = r_in

    def displacement(self) -> np.ndarray:
        u = self.r + self.l
        j = self.junction
        if j is not None:
            u = u.copy()
            u[j] = self._r_in + self.l[j]
        return u

    def fields(self) -> tuple[np.ndarray, np.ndarray]:
        """The displacement and velocity at the cells: v = c(l′ − r′)."""
        return self.displacement(), self.speed * np.gradient(self.l - self.r, self.x)


# ------------------------------------------------------------- the plate
@dataclass(frozen=True)
class PlateGrid:
    """Where the plate is drawn: x along a, y along b (m; a circular plate's from its center), and which points
    are on it."""

    x: np.ndarray
    y: np.ndarray
    inside: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.y.size, self.x.size


def plate_grid(plate: Plate, points: int = PLATE_POINTS) -> PlateGrid:
    if plate.circular:
        x = np.linspace(-plate.a, plate.a, points)
        X, Y = np.meshgrid(x, x)
        return PlateGrid(x, x, np.hypot(X, Y) <= plate.a * (1 + 1e-9))
    longer = max(plate.a, plate.b)
    nx = max(round(points * plate.a / longer), 11)
    ny = max(round(points * plate.b / longer), 11)
    x, y = np.linspace(0.0, plate.a, nx), np.linspace(0.0, plate.b, ny)
    return PlateGrid(x, y, np.ones((ny, nx), dtype=bool))


@lru_cache(maxsize=16)
def _plate_shapes(plate: Plate, points: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The plate's modes' ω and shapes on its grid (flattened, a row each, ∫ρhφ² dA = 1)."""
    grid = plate_grid(plate, points)
    if not plate.circular:
        modes = rect_modes(plate, count)
        X, Y = np.meshgrid(grid.x, grid.y)
        rows = [np.sin(md.m * math.pi * X / plate.a) * np.sin(md.n * math.pi * Y / plate.b) for md in modes]
        norm = math.sqrt(plate.surface_mass * plate.a * plate.b / 4.0)
        shapes = np.array([r.ravel() / norm for r in rows])
        return np.array([TWO_PI * md.freq_hz for md in modes]), shapes
    lams, shapes = _unit_circle(points, count)
    omega = lams**2 * plate.scale / plate.a**2  # ω = λ²√(D/ρh)/a²
    return omega, shapes / math.sqrt(plate.surface_mass * plate.a**2)


@lru_cache(maxsize=4)
def _unit_circle(points: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The clamped circular plate's modes on a unit radius with ρh = 1: each's λ and its shape on the grid
    (flattened, ∫φ² dA = 1); a mode with nodal diameters is a pair, cos nθ and sin nθ. Its size and material only
    scale them."""
    unit = Plate(1.0, 1.0, 0.003, circular=True)
    grid = plate_grid(unit, points)
    modes = circular_modes(unit, count)
    X, Y = np.meshgrid(grid.x, grid.y)
    r, th = np.minimum(np.hypot(X, Y), 1.0), np.arctan2(Y, X)
    rr = np.linspace(0.0, 1.0, 2001)
    lams: list[float] = []
    rows: list[np.ndarray] = []
    for md in modes:
        n, lam = md.m, md.root
        ratio = scipy.special.jv(n, lam) / scipy.special.iv(n, lam)
        radial = scipy.special.jv(n, lam * r) - ratio * scipy.special.iv(n, lam * r)
        fine = scipy.special.jv(n, lam * rr) - ratio * scipy.special.iv(n, lam * rr)
        radial_norm = float(np.trapezoid(fine * fine * rr, rr))
        for turn in (np.cos, np.sin) if n else (np.cos,):
            shape = np.where(grid.inside, radial * turn(n * th), 0.0)
            rows.append(shape.ravel() / math.sqrt(radial_norm * (math.pi if n else TWO_PI)))
            lams.append(lam)
    order = np.argsort(lams, kind="stable")
    out = np.array(lams)[order], np.array(rows)[order]
    for x in out:
        x.setflags(write=False)
    return out


def plate_body(plate: Plate, zeta: float, points: int = PLATE_POINTS, count: int = PLATE_MODES) -> ModalBody:
    omega, shapes = _plate_shapes(plate, points, count)
    return ModalBody(omega, np.full(omega.size, zeta), shapes)


def plate_cell(plate: Plate, grid: PlateGrid) -> float:
    return float((grid.x[1] - grid.x[0]) * (grid.y[1] - grid.y[0]))


def plate_at(body: ModalBody, grid: PlateGrid, x: float, y: float) -> np.ndarray:
    """Each mode's value at (x, y) (the nearest grid point)."""
    i = int(np.argmin(np.abs(grid.y - y)))
    j = int(np.argmin(np.abs(grid.x - x)))
    return body.phi[:, i * grid.x.size + j]


def plate_static(body: ModalBody, grid: PlateGrid, x: float, y: float) -> np.ndarray:
    """The plate held at (x, y) at 1, from its modes' flexibility (zeros where it can't move there)."""
    p = plate_at(body, grid, x, y)
    shape = (p / body.omega**2) @ body.phi
    peak = float(p @ (p / body.omega**2))
    return shape / peak if peak > 0 else np.zeros_like(shape)


def drive_force(body: ModalBody, grid: PlateGrid, x: float, y: float) -> float:
    """The force that would hold (x, y) 1 m out if pushed slowly: its static stiffness there."""
    p = plate_at(body, grid, x, y)
    flex = float(p @ (p / body.omega**2))
    return 1.0 / flex if flex > 0 else 0.0


def plate_forcing(body: ModalBody, grid: PlateGrid, at: tuple[float, float], amplitude: float, omega: float):
    if amplitude == 0.0 or omega <= 0:
        return Forcing()
    p = plate_at(body, grid, *at)
    return Forcing(amplitude, omega, (drive_force(body, grid, *at) * p).astype(complex), support=False)


def plate_resample(values: np.ndarray, old: PlateGrid, old_plate: Plate, new: PlateGrid, plate: Plate) -> np.ndarray:
    """Values over one plate's grid (flattened) on another's, the same points relative to the plate's sides (or
    radius): a plate made longer keeps its shape, stretched. 0 off the plate."""

    def scaled(grid: PlateGrid, p: Plate) -> tuple[np.ndarray, np.ndarray]:
        return (grid.x / p.a, grid.y / p.a) if p.circular else (grid.x / p.a, grid.y / p.b)

    ox, oy = scaled(old, old_plate)
    nx, ny = scaled(new, plate)
    field = np.where(old.inside, values.reshape(old.shape), 0.0)
    across = np.array([np.interp(nx, ox, row) for row in field])  # each old row onto the new x
    out = np.array([np.interp(ny, oy, col) for col in across.T]).T
    return np.where(new.inside, out, 0.0).ravel()


def plate_coords(body: ModalBody, plate: Plate, grid: PlateGrid, u: np.ndarray, v: np.ndarray):
    """Modal coordinates for a displacement and velocity over the grid (flattened), by ∫ρh φ u dA."""
    w = np.where(grid.inside.ravel(), plate.surface_mass * plate_cell(plate, grid), 0.0)
    return (body.phi * u) @ w, (body.phi * v) @ w


# ------------------------------------------------------------- the wavenumber, measured
@dataclass(frozen=True)
class Wavenumber:
    """What a driven pattern says: its wavenumber (rad/m) and whether it travels; one that doesn't is reported
    at the band's edge it's past (π/d, or 0)."""

    kappa: float
    travels: bool


def wavenumber(amplitudes: np.ndarray, spacing: float, terms: int = 3, stride: int = 1) -> Wavenumber | None:
    """The wavenumber of complex amplitudes at equally spaced points of a uniform stretch (see the module), from
    the recurrence between points `stride` apart (every offset's equations together), or None when there are too
    few points or nothing moves."""
    a = np.asarray(amplitudes, dtype=complex)
    m = max(int(stride), 1)
    d = spacing * m
    if terms == 3:
        if a.size < 2 * m + 2:
            return None
        mid, sides = a[m:-m], a[: -2 * m] + a[2 * m :]
        power = float(np.vdot(mid, mid).real)
        if power <= 0:
            return None
        return _from_cosine([float((np.vdot(mid, sides) / power).real)], d)
    if a.size < 4 * m + 3:
        return None
    rows = np.stack([a[m : -3 * m] + a[3 * m : -m], -a[2 * m : -2 * m]], axis=1)  # p and q
    rhs = a[: -4 * m] + a[4 * m :]
    if not np.any(np.abs(rows) > 0):
        return None
    (p, q), *_ = np.linalg.lstsq(rows, rhs, rcond=None)
    p, q = p.real, q.real
    disc = p * p - 4.0 * (q - 2.0)
    if disc < 0:
        return _from_cosine([p / 2.0], d)
    root = math.sqrt(disc)
    return _from_cosine([(p - root) / 2.0, (p + root) / 2.0], d)


def _from_cosine(ys: list[float], spacing: float) -> Wavenumber:
    inside = [y for y in ys if -2.0 <= y <= 2.0]
    if inside:
        y = max(inside, key=lambda v: -abs(v))  # the one well inside, if both are
        return Wavenumber(math.acos(y / 2.0) / spacing, True)
    y = min(ys, key=abs)
    return Wavenumber(math.pi / spacing if y < 0 else 0.0, False)


def diatomic_dispersion(c: Continuum, h: float, ratio: float, q: np.ndarray) -> np.ndarray:
    """A two-masses-a-cell lumped chain's two branches, ω (rad/s), at wavenumbers q up to π/2h (a column each):
    ω² = k(1/m₁ + 1/m₂) ∓ k√((1/m₁ + 1/m₂)² − 4 sin²(qh)/(m₁m₂)), k the spring R/h, the cells of mass 2μh."""
    k = c.rigidity / h
    m1, m2 = (c.mass_per_length * h * f for f in (2.0 / (1.0 + ratio), 2.0 * ratio / (1.0 + ratio)))
    s = (1.0 / m1 + 1.0 / m2) * k
    root = np.sqrt(np.clip(s * s - 4.0 * k * k * np.sin(np.asarray(q) * h) ** 2 / (m1 * m2), 0.0, None))
    return np.sqrt(np.stack([s - root, s + root], axis=-1).clip(0.0))
