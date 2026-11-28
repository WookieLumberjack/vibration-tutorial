"""A disc rolling on a sliding block (#478 Phase 4, Deriving the equations): translation and rotation, one constraint.

The page's first system, the step after the mass on a spring and the pendulum. A block of mass M slides on the
floor, tied to the wall by a spring k₁ and a damper c₁, with Coulomb friction μ under it. A disc of mass m and
radius r rolls without slipping on the block's top, its axle tied to a post on the block by k₂ and c₂. Its
coordinates are the block's x and the disc's travel along the block s, so the disc turns θ = s/r and its centre
is at x + s. With the disc's spin inertia I = βmr² (`Shape`: β = ½ a disc, 1 a ring, 0 a block that slides
without turning),

    T = ½Mẋ² + ½m(ẋ + ṡ)² + ½(I/r²)ṡ²,   V = ½k₁x² + ½k₂s²,   D = ½c₁ẋ² + ½c₂ṡ²

and Lagrange's equations, with the floor's friction F as the generalized force on x (it does no work on δs), are

    (M + m)ẍ + m s̈ + c₁ẋ + k₁x = F
    m ẍ + (m + I/r²) s̈ + c₂ṡ + k₂s = 0

(`matrices`). The mass matrix is coupled through m, the stiffness isn't: the coupling is the inertia's. I/r² = βm
whatever r is, so the disc's size never enters the motion, only how its mass is spread. Measured from the walls
(`Coordinates.ABSOLUTE`, X = x + s the disc's centre) K is coupled too, and the mass matrix only through I/r².

The contact force the block puts on the disc along its top, the one the free-body diagrams need and Lagrange's
equations don't, is F_c = −(I/r²) s̈ (`contact`): the disc's spin is the only thing it drives. With β = 0 it's
zero, and the disc slides on a frictionless top. The floor pushes up N = (M + m)g whatever the motion (nothing
moves up or down), so the friction is μN while the block slides, against its motion; while it's stuck (ẋ = 0)
the floor holds it with whatever force F = m s̈ + k₁x that takes (`pull`), up to μN.

`Steps` steps it exactly: each stretch between stick–slip events is linear with a constant force, stepped by
e^{Ah} on w = [x, s, ẋ, ṡ, F] (`foh.free`, in Rust where it's built). An event within a step (the sliding block
coming to rest, or a stuck one's pull growing past μN) is found on a cubic through the step's ends
(`simulator.first_root`, as the chain's friction is), stepped to exactly, and the rest of the step run in the new
state. Stopped, the block sticks if the floor can hold it (`model.held`, the chain's test) and slides back
otherwise. The dampers' loss over each step is exact (zᵀWz, Van Loan's exponential,
`simulator.quadratic_integrals`), and friction's heat is −F Δx, exactly, since F is constant between events.

Working on it: Qt-free (`tests/test_qt_free.py`); `tests/test_disc_block.py` checks the matrices against T, V
and D, the coordinates' invariance, the frictionless stepper against the closed form, the Coulomb limit (a light
disc: 4F/k₁ lost a cycle, stopped within F/k₁), sticking while the disc swings, and the energy closing.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from .foh import free
from .model import held
from .simulator import first_root, quadratic_integrals
from .stepping import StepClock

TWO_PI = 2.0 * math.pi
G = 9.81
STEPS_PER_PERIOD = 100  # of the fastest mode
MAX_STEP = 0.005  # s
MAX_STEPS = 20_000  # an advance's most; past it the rest is dropped (`StepClock`)
EVENTS_PER_STEP = 6  # stick–slip events handled within one step (then the rest is stepped as is)


class Shape(enum.Enum):
    DISC = "A disc"
    RING = "A ring"
    SLIDER = "A block (slides, no spin)"


SPIN = {Shape.DISC: 0.5, Shape.RING: 1.0, Shape.SLIDER: 0.0}  # β: I = βmr²


class Coordinates(enum.Enum):
    RELATIVE = "The block's x and the disc's travel on it, s"
    ABSOLUTE = "Each from its rest: the block's x, the disc's X = x + s"


def transform(coordinates: Coordinates) -> np.ndarray:
    """T: (x, s) = T q, q the coordinates' own."""
    return np.eye(2) if coordinates is Coordinates.RELATIVE else np.array([[1.0, 0.0], [-1.0, 1.0]])


@dataclass(frozen=True)
class DiscBlock:
    block: float = 2.0  # kg, M
    disc: float = 1.0  # kg, m
    radius: float = 0.1  # m, r: drawn and turned through, but the motion doesn't depend on it
    shape: Shape = Shape.DISC
    k1: float = 400.0  # N/m, the wall's spring
    c1: float = 1.0  # N·s/m
    k2: float = 200.0  # N/m, the axle's spring to the post
    c2: float = 0.5  # N·s/m
    friction: float = 0.02  # μ under the block
    gravity: float = G

    @property
    def spin(self) -> float:
        """I/r² = βm (kg): the disc's spin, as a mass on s."""
        return SPIN[self.shape] * self.disc

    @property
    def inertia(self) -> float:
        """I = βmr² (kg·m²)."""
        return self.spin * self.radius**2

    @property
    def normal(self) -> float:
        """N = (M + m)g: the floor's push up on the block."""
        return (self.block + self.disc) * self.gravity

    @property
    def sliding(self) -> float:
        """μN: the friction while the block slides, and the most the floor holds it with (N)."""
        return self.friction * self.normal

    def matrices(self, coordinates: Coordinates = Coordinates.RELATIVE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(M, C, K) of the linear equations in the coordinates (friction aside)."""
        M, m, J = self.block, self.disc, self.spin
        Mq = np.array([[M + m, m], [m, m + J]])
        Cq = np.diag([self.c1, self.c2])
        Kq = np.diag([self.k1, self.k2])
        T = transform(coordinates)
        return T.T @ Mq @ T, T.T @ Cq @ T, T.T @ Kq @ T

    def energies(self, x, s, v, w) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(the block's ½Mẋ², the disc's ½m(ẋ + ṡ)², its spin's ½(I/r²)ṡ², the wall spring's ½k₁x², the axle
        spring's ½k₂s²) at (x, s, ẋ = v, ṡ = w)."""
        x, s, v, w = (np.asarray(a, dtype=float) for a in (x, s, v, w))
        return (
            0.5 * self.block * v * v,
            0.5 * self.disc * (v + w) ** 2,
            0.5 * self.spin * w * w,
            0.5 * self.k1 * x * x,
            0.5 * self.k2 * s * s,
        )

    def stored(self, z: np.ndarray) -> float:
        return float(sum(self.energies(*z[:4])))

    def frequencies(self) -> np.ndarray:
        """The undamped modes' frequencies (Hz), lowest first (no friction: linear)."""
        M, _, K = self.matrices()
        w2 = scipy.linalg.eigh(K, M, eigvals_only=True)
        return np.sqrt(np.maximum(w2, 0.0)) / TWO_PI

    def modes(self) -> tuple[np.ndarray, np.ndarray]:
        """(frequencies in Hz, shapes as columns (x, s), each scaled to its largest part 1)."""
        M, _, K = self.matrices()
        w2, phi = scipy.linalg.eigh(K, M)
        phi = phi / phi[np.argmax(np.abs(phi), axis=0), range(2)]
        return np.sqrt(np.maximum(w2, 0.0)) / TWO_PI, phi

    def separate_frequencies(self) -> tuple[float, float]:
        """(the block alone with the disc fixed to it, √(k₁/(M + m)); the disc on a fixed block, √(k₂/(m + I/r²)))
        in Hz: each coordinate with the other held."""
        return (
            math.sqrt(self.k1 / (self.block + self.disc)) / TWO_PI,
            math.sqrt(self.k2 / (self.disc + self.spin)) / TWO_PI,
        )


def accelerations(p: DiscBlock, z: np.ndarray, force: float, stuck: bool) -> tuple[float, float]:
    """(ẍ, s̈) at z = [x, s, ẋ, ṡ] with the floor's friction `force` (sliding) or the block stuck."""
    x, s, v, w = (float(a) for a in z[:4])
    if stuck:
        return 0.0, -(p.c2 * w + p.k2 * s) / (p.disc + p.spin)
    M, C, K = p.matrices()
    rhs = -C @ np.array([v, w]) - K @ np.array([x, s]) + np.array([force, 0.0])
    a = np.linalg.solve(M, rhs)
    return float(a[0]), float(a[1])


def contact(p: DiscBlock, s_ddot: float) -> float:
    """F_c: the block's force on the disc along its top, in +x (N), that rolling takes: −(I/r²) s̈."""
    return -p.spin * s_ddot


def pull(p: DiscBlock, z: np.ndarray) -> float:
    """The floor's force holding a stuck block still (N, in +x): m s̈ + k₁x, s̈ the disc's on the held block."""
    _, s_ddot = accelerations(p, z, 0.0, True)
    return p.disc * s_ddot + p.k1 * float(z[0])


def _systems(p: DiscBlock) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A sliding, A stuck) on w = [x, s, ẋ, ṡ, F], and P: P @ w is the pull on a stuck block."""
    M, C, K = p.matrices()
    Minv = np.linalg.inv(M)
    slide = np.zeros((5, 5))
    slide[0, 2] = slide[1, 3] = 1.0
    slide[2:4, 0:2] = -Minv @ K
    slide[2:4, 2:4] = -Minv @ C
    slide[2:4, 4] = Minv[:, 0]
    stick = np.zeros((5, 5))
    stick[1, 3] = 1.0
    rolling = p.disc + p.spin
    stick[3, 1], stick[3, 3] = -p.k2 / rolling, -p.c2 / rolling
    P = np.array([p.k1, -p.disc * p.k2 / rolling, 0.0, -p.disc * p.c2 / rolling, 0.0])
    return slide, stick, P


class Steps:
    """The disc on the block stepped exactly from a state (see the module): `t`, `z` = [x, s, ẋ, ṡ], `force` (the
    floor's friction now: ∓μN sliding, the pull holding it while `stuck`), `dissipated` and `heat` (J, the dampers'
    and friction's since the start), and `advance(duration)` giving that stretch's samples."""

    def __init__(self, p: DiscBlock, z: np.ndarray | None = None, t: float = 0.0) -> None:
        self.p = p
        self.z = np.zeros(4) if z is None else np.asarray(z, dtype=float).copy()
        self.t = t
        self.dissipated = self.heat = 0.0
        self.clock = StepClock()
        self.slide, self.stick, self.P = _systems(p)
        self.fastest_hz = float(max(p.frequencies()))
        self._maps: dict[tuple[bool, float], tuple[np.ndarray, np.ndarray]] = {}
        self.stuck, self.way = self._state(0.0)

    # ------------------------------------------------------------- the floor
    def _state(self, forced: float) -> tuple[bool, float]:
        """(stuck, the way it slides ±1) for the state now; `forced` the way a block that just broke free goes."""
        if self.p.sliding <= 0.0:
            return False, 0.0
        if forced:
            return False, forced
        v = float(self.z[2])
        if v != 0.0:
            return False, math.copysign(1.0, v)
        f = float(self.P[:4] @ self.z)
        if held(np.array([f]), np.array([self.p.sliding]))[0]:
            return True, 0.0
        return False, -math.copysign(1.0, f)

    @property
    def force(self) -> float:
        """The floor's friction on the block now (N, in +x)."""
        if self.stuck:
            return float(self.P[:4] @ self.z)
        return -self.p.sliding * self.way

    def _w(self) -> np.ndarray:
        return np.append(self.z, 0.0 if self.stuck else -self.p.sliding * self.way)

    def _map(self, stuck: bool, s: float, h: float) -> tuple[np.ndarray, np.ndarray]:
        """(Φ, W) over s: the state's map and the dampers' loss form; cached for whole steps."""
        key = (stuck, h)
        if s == h and key in self._maps:
            return self._maps[key]
        A = self.stick if stuck else self.slide
        Q = np.zeros((5, 5))
        Q[2, 2], Q[3, 3] = self.p.c1, self.p.c2
        out = (scipy.linalg.expm(A * s), quadratic_integrals(A, s, [Q])[0])
        if s == h:
            self._maps[key] = out
        return out

    def step_size(self) -> float:
        """STEPS_PER_PERIOD a period of the fastest mode, at most MAX_STEP, rounded down to a power of two."""
        f = self.fastest_hz
        h = MAX_STEP if f <= 0 else min(MAX_STEP, 1.0 / (STEPS_PER_PERIOD * f))
        return 2.0 ** math.floor(math.log2(h))

    # ------------------------------------------------------------- stepping
    def _event(self, w0: np.ndarray, w1: np.ndarray, s: float) -> tuple[float, float] | None:
        """(time, way) of the first stop (way 0) or break-free (way ±1) within a stretch s from w0 to w1."""
        F = self.p.sliding
        if F <= 0.0:
            return None
        if self.stuck:
            p1 = float(self.P @ w1)
            if held(np.array([p1]), np.array([F]))[0]:
                return None
            sg = math.copysign(1.0, p1)
            A = self.stick
            g0, g1 = F - sg * float(self.P @ w0), F - sg * p1
            d0, d1 = -sg * float(self.P @ (A @ w0)), -sg * float(self.P @ (A @ w1))
            return first_root(g0, d0, g1, d1, s), -sg
        if self.way * w1[2] > 0.0:
            return None
        A = self.slide
        d = self.way
        return first_root(d * w0[2], d * float((A @ w0)[2]), d * w1[2], d * float((A @ w1)[2]), s), 0.0

    def _step(self, h: float) -> None:
        """One step of h, its events within it handled: z, the clock's losses and the floor's state on."""
        left = h
        for attempt in range(EVENTS_PER_STEP + 1):
            w = self._w()
            Phi, W = self._map(self.stuck, left, h)
            w1 = Phi @ w
            event = self._event(w, w1, left) if attempt < EVENTS_PER_STEP else None
            s = left
            if event is not None and event[0] < left:
                s = event[0]
                Phi, W = self._map(self.stuck, s, h)
                w1 = Phi @ w
            self.dissipated += float(w @ W @ w)
            self.heat += -float(w[4]) * float(w1[0] - w[0])
            forced = 0.0
            if event is not None:
                if event[1] == 0.0:
                    before = self.p.stored(w1)
                    w1[2] = 0.0  # came to rest: exactly (the crumb of energy this takes is friction's)
                    self.heat += before - self.p.stored(w1)
                else:
                    forced = event[1]
            self.z = w1[:4].copy()
            self.stuck, self.way = self._state(forced)
            left -= s
            if event is None or left <= 1e-15:
                return

    def _plain(self, h: float, steps: int) -> np.ndarray:
        """`steps` steps with no event in them (no friction, or one that can't change: checked by the caller)."""
        A = self.stick if self.stuck else self.slide
        ws = free(A, h, steps, self._w())
        _, W = self._map(self.stuck, h, h)
        self._lost = np.einsum("ij,jk,ik->i", ws[:-1], W, ws[:-1])
        return ws

    def advance(self, duration: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step on by about `duration` s (whole steps, the rest carried): the samples' times, states (rows), the
        floor's force, and the dampers' and friction's running losses (J) at each."""
        h = self.step_size()
        steps = self.clock.steps(duration, h, MAX_STEPS)
        ts = self.t + h * np.arange(1, steps + 1)
        zs = np.empty((steps, 4))
        forces, lost, heat = np.empty(steps), np.empty(steps), np.empty(steps)
        if steps and self.p.sliding <= 0.0:
            ws = self._plain(h, steps)
            zs[:] = ws[1:, :4]
            forces[:] = 0.0
            lost[:] = self.dissipated + np.cumsum(self._lost)
            heat[:] = self.heat
            self.z = zs[-1].copy()
            self.dissipated = float(lost[-1])
        else:
            for k in range(steps):
                self._step(h)
                zs[k], forces[k], lost[k], heat[k] = self.z, self.force, self.dissipated, self.heat
        if steps:
            self.t = float(ts[-1])
        return ts, zs, forces, lost, heat
