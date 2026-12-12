"""Lumped-parameter model of a spring-mass-damper chain.

Topology (N masses, N spring/damper elements)::

    ground --[k1,c1]-- m1 --[k2,c2]-- m2 --[k3,c3]-- m3 ... --[kN,cN]-- mN

Element 1 ties mass 1 to ground; element i (i >= 2) ties mass i-1 to mass i.
The equations of motion are

    M x'' + C x' + K x = f(t) + f_friction

with diagonal M and tridiagonal C, K assembled element by element. Each
mass may also slide with Coulomb friction against the fixed floor: a force of
size friction_i (N, mu N) opposing its velocity, or anything up to
static_ratio x friction_i while it sticks (the same surface under every mass,
so one ratio of static to sliding friction). Friction makes the chain nonlinear; everything built on M, C
and K (modes, FRFs, substructuring) ignores it, and only the simulator applies it.
All quantities are SI: kg, N/m, N*s/m, m, N.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

DEFAULT_MASS = 1.0  # kg
DEFAULT_STIFFNESS = 400.0  # N/m
DEFAULT_DAMPING = 2.0  # N*s/m


@dataclass
class ChainSystem:
    masses: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    # N, Coulomb (sliding) friction on each mass: None (zeros) is made an array by __post_init__.
    friction: np.ndarray = None  # type: ignore[assignment]
    static_ratio: float = 1.0  # static / sliding friction, the same for every mass
    _matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.masses = np.asarray(self.masses, dtype=float).copy()
        self.stiffness = np.asarray(self.stiffness, dtype=float).copy()
        self.damping = np.asarray(self.damping, dtype=float).copy()
        n = self.masses.size
        self.friction = np.zeros(n) if self.friction is None else np.asarray(self.friction, dtype=float).copy()
        if not (self.stiffness.size == self.damping.size == self.friction.size == n) or n == 0:
            raise ValueError("masses, stiffness, damping and friction must have the same nonzero length")
        if np.any(self.masses <= 0):
            raise ValueError("masses must be positive")
        if np.any(self.stiffness < 0) or np.any(self.damping < 0) or np.any(self.friction < 0):
            raise ValueError("stiffness, damping and friction must be non-negative")
        self.static_ratio = float(self.static_ratio)
        if self.static_ratio < 1.0:
            raise ValueError("static friction can't be less than sliding friction (static_ratio >= 1)")

    @classmethod
    def uniform(
        cls,
        n: int = 4,
        mass: float = DEFAULT_MASS,
        stiffness: float = DEFAULT_STIFFNESS,
        damping: float = DEFAULT_DAMPING,
        friction: float = 0.0,
        static_ratio: float = 1.0,
    ) -> ChainSystem:
        return cls(np.full(n, mass), np.full(n, stiffness), np.full(n, damping), np.full(n, friction), static_ratio)

    @property
    def static_friction(self) -> np.ndarray:
        """The most friction can hold each mass with while it sticks (N)."""
        return self.static_ratio * self.friction

    @property
    def n(self) -> int:
        return self.masses.size

    def same_as(self, other: ChainSystem | None) -> bool:
        """Whether `other` is this chain: the same masses, springs, dampers and friction (to rounding)."""
        return (
            other is not None
            and other.n == self.n
            and all(
                np.allclose(a, b)
                for a, b in (
                    (self.masses, other.masses),
                    (self.stiffness, other.stiffness),
                    (self.damping, other.damping),
                    (self.friction, other.friction),
                )
            )
            and math.isclose(self.static_ratio, other.static_ratio)
        )

    def copy(self) -> ChainSystem:
        return ChainSystem(self.masses, self.stiffness, self.damping, self.friction, self.static_ratio)

    def resized(self, n: int) -> ChainSystem:
        """Return a copy with n masses, padding with the last element's values."""

        def fit(a: np.ndarray) -> np.ndarray:
            return a[:n] if n <= a.size else np.concatenate([a, np.full(n - a.size, a[-1])])

        return ChainSystem(
            fit(self.masses), fit(self.stiffness), fit(self.damping), fit(self.friction), self.static_ratio
        )

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (M, C, K). Cached; treat the arrays as read-only."""
        if self._matrices is None:
            self._matrices = (
                np.diag(self.masses),
                assemble_chain(self.damping),
                assemble_chain(self.stiffness),
            )
        return self._matrices

    def modes(self, units: Literal["Hz", "rad/s"] = "Hz") -> tuple[np.ndarray, np.ndarray]:
        """(f in `units`, Φ): the undamped modes, ascending, Φ mass-normalized, a column per mode, each column's
        largest entry positive (`modal.normal_modes`). Friction and damping play no part."""
        from .modal import normal_modes  # modal builds on this module

        M, _, K = self.matrices()
        w2, phi = normal_modes(K, M)
        w = np.sqrt(np.clip(w2, 0.0, None))
        return (w / (2 * math.pi) if units == "Hz" else w), phi


def assemble_chain(values: np.ndarray) -> np.ndarray:
    """Assemble the tridiagonal matrix for a grounded chain of two-node elements.

    Element i connects node i-1 to node i; element 0 connects ground to node 0.
    Each element contributes [[v, -v], [-v, v]] to its two nodes (the ground
    node's row/column is dropped).
    """
    n = len(values)
    mat = np.zeros((n, n))
    for i, v in enumerate(values):
        mat[i, i] += v
        if i > 0:
            mat[i - 1, i - 1] += v
            mat[i - 1, i] -= v
            mat[i, i - 1] -= v
    return mat


def element_forces(system: ChainSystem, x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tension in each spring k_i (x_i - x_{i-1}) and damper c_i (v_i - v_{i-1}) (N); x_0 = ground.

    x and v have the masses along the last axis; so do the results. Positive
    means the element is stretched (or stretching) and pulls its two masses together.
    """
    spring = system.stiffness * np.diff(x, prepend=0.0, axis=-1)
    damper = system.damping * np.diff(v, prepend=0.0, axis=-1)
    return spring, damper


def pluck_shape(system: ChainSystem, dof: int, x_dof: float) -> np.ndarray:
    """Static displacements (m) with mass `dof` held at `x_dof` and no other load.

    This is the shape a chain takes when one mass is pulled aside slowly by
    hand: the other masses sit where their springs balance, K_ff x_f = -K_fd x_d.
    A part of the chain joined to neither the ground nor the held mass by a
    spring has no unique rest position; it stays at zero (least squares).
    """
    K = system.matrices()[2]
    free = np.arange(system.n) != dof
    x = np.zeros(system.n)
    x[dof] = x_dof
    if free.any():
        rhs = -K[np.ix_(free, [dof])][:, 0] * x_dof
        x[free] = np.linalg.lstsq(K[np.ix_(free, free)], rhs, rcond=None)[0]
    return x


def held(pull: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Whether static friction holds a mass at rest against `pull`: |pull| <= F_s, to within rounding.

    A pull equal to the static friction holds. Drags in even steps land on it
    exactly, and its last bit differs by platform, so the drag and the
    simulator share this one test (with a margin far above rounding, far below
    any force that matters) and agree on which masses stay put.
    """
    return np.abs(pull) <= static * (1 + 1e-9)


def drag_shape(system: ChainSystem, x: np.ndarray, dof: int, x_dof: float) -> np.ndarray:
    """Displacements (m) after mass `dof` is moved slowly from `x` (at rest) to `x_dof`.

    Without friction this is ``pluck_shape``. With friction the chain's shape
    depends on how it got there: each other mass stays where it is while the
    pull of its springs is within its static friction, and one pulled harder
    slides until the pull has fallen to its sliding friction (moved slowly, it
    has no speed to carry it further). Several masses can slide at once, each
    against the pull of the others, so the sliding set is found by trial: solve
    with the masses that slip, let go of any that would have to slide against
    its pull, add any stuck one now pulled too hard, until nothing changes.
    """
    if not np.any(system.friction > 0):
        return pluck_shape(system, dof, x_dof)
    K = system.matrices()[2]
    Fk, Fs = system.friction, system.static_friction
    old = np.asarray(x, dtype=float).copy()
    old[dof] = x_dof
    others = np.arange(system.n) != dof
    sliding = np.zeros(system.n, dtype=bool)
    way = np.zeros(system.n)  # the way each sliding mass moves (and its springs pull)
    y = old.copy()
    for _ in range(4 * system.n + 4):
        y = old.copy()
        s = np.flatnonzero(sliding)
        if s.size:
            # Sliding: spring pull -(K y)_j = Fk_j way_j. Solve for the change from where
            # they were (least squares), so a part held by no spring stays put.
            rhs = -Fk[s] * way[s] - K[s] @ old
            y[s] += np.linalg.lstsq(K[np.ix_(s, s)], rhs, rcond=None)[0]
        backwards = sliding & (Fk > 0) & (way * (y - old) < 0)
        if backwards.any():
            sliding &= ~backwards  # it would have to slide against its pull: it sticks
            continue
        pull = -(K @ y)
        slips = others & ~sliding & ~held(pull, Fs)
        if not slips.any():
            break
        way[slips] = np.sign(pull[slips])
        sliding |= slips
    return y


@dataclass(frozen=True)
class MassChange:
    """What a live change of masses does (`change_masses`): the new rates, and the energy it books."""

    rates: np.ndarray  # q̇ after
    carried_off: float  # J: the kinetic energy of what a lighter piece dropped, at its speed
    capture_loss: float  # J: what a heavier piece's capture at rest lost (momentum kept, energy not)


def change_masses(
    m_old: np.ndarray, m_new: np.ndarray, rates: np.ndarray, pieces: np.ndarray | None = None
) -> MassChange:
    """A live change of masses, by `Simulator.set_system`'s rule (#478 item 4), for every live model: each piece's
    speed is u = E q̇ (E = `pieces`, I by default: a piece a coordinate). A lighter piece drops what it loses at its
    speed; then a heavier one captures its extra at rest, keeping the momentum Eᵀ diag(m) E q̇. One piece alone: a
    heavier mass keeps m v, a lighter one keeps v."""
    m_old, m_new = np.asarray(m_old, dtype=float), np.asarray(m_new, dtype=float)
    rates = np.asarray(rates, dtype=float)
    E = np.eye(rates.size) if pieces is None else np.asarray(pieces, dtype=float)
    u = E @ rates
    kept = np.minimum(m_old, m_new)
    carried = 0.5 * float(((m_old - kept) * u * u).sum())
    if np.array_equal(kept, m_new):  # nothing heavier: each piece keeps its speed
        return MassChange(rates.copy(), carried, 0.0)
    middle, heavier = E.T @ (kept[:, None] * E), E.T @ (m_new[:, None] * E)
    new = np.linalg.solve(heavier, middle @ rates)
    return MassChange(new, carried, 0.5 * float(rates @ middle @ rates) - 0.5 * float(new @ heavier @ new))


def second_order(
    M: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    G: np.ndarray | None = None,
    inputs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(A, B): M q'' + (C + G) q' + K q = E u as z' = A z + B u, z = [q, q'], with A = [[0, I], [−M⁻¹K, −M⁻¹(C + G)]]
    and B = [0; M⁻¹E]. E (`inputs`, n × inputs, or one column as a vector) maps the inputs to the generalized
    forces: a force on each coordinate by default (E = I). G is a gyroscopic (skew) matrix, added to the damping.
    Every model's first-order form is this one: M⁻¹ by one `solve`, never an inverse."""
    M = np.atleast_2d(np.asarray(M, dtype=float))
    n = M.shape[0]
    D = np.asarray(C, dtype=float) if G is None else np.asarray(C, dtype=float) + G
    E = np.eye(n) if inputs is None else np.asarray(inputs, dtype=float).reshape(n, -1)
    rates = np.linalg.solve(M, np.hstack([np.asarray(K, dtype=float).reshape(n, n), D.reshape(n, n), E]))
    A = np.zeros((2 * n, 2 * n))
    A[:n, n:] = np.eye(n)
    A[n:, :n] = -rates[:, :n]
    A[n:, n:] = -rates[:, n : 2 * n]
    return A, np.vstack([np.zeros((n, E.shape[1])), rates[:, 2 * n :]])


def state_space(system: ChainSystem) -> tuple[np.ndarray, np.ndarray]:
    """First-order form z' = A z + B f with z = [x, v] (`second_order`).

    B maps a force vector (one entry per mass) into the state derivative.
    """
    return second_order(*system.matrices())
