"""A spinning top with its tip held in a cup: Euler's equations, Lagrange's top, and its closed forms.

The *Gyroscope* page. The `Top` is a disk of mass m and radius r on a light stem, its center a height l up the
axis from the tip, which is held at the origin (it can turn there but not slide). About the tip its moments of
inertia are I₁ = m(r²/4 + l²) across the axis and I₃ = mr²/2 along it. A square plate of side s
(`Shape.SQUARE`) is the same kind of top: a quarter turn leaves it as it was, so its moment is the same about
every line across its axis, ms²/12 (I₃ = ms²/6), and it moves as a disk of radius s/√3 does. In Euler angles (precession φ about the
vertical, tilt θ from it, spin ψ about the axis) Lagrange's function is

    L = ½I₁(θ'² + φ'² sin²θ) + ½I₃(ψ' + φ' cos θ)² − mgl cos θ,

and φ and ψ don't appear in it, so their momenta are conserved: p_ψ = I₃ω₃ (ω₃ = ψ' + φ' cos θ, the spin about
the axis) and p_φ = I₁φ' sin²θ + I₃ω₃ cos θ (the angular momentum about the vertical). With the energy, the tilt
alone is left: with u = cos θ, u'² = f(u) = (α − βu)(1 − u²) − (b − au)², a cubic (a = p_ψ/I₁, b = p_φ/I₁,
β = 2mgl/I₁, α = 2E'/I₁, E' the energy less the spin's ½I₃ω₃²). The axis nods between two of its roots, the
turning points (`Motion.turning`), in a nutation period of 4K(m)/√(β(u₃ − u₁)) (`Motion.nutation_period`), and
precesses at φ' = (b − au)/(1 − u²) as it goes, so the tip of the axis traces waves, cusps or loops
(`Motion.path`). Held at one tilt, it precesses steadily at either root of I₁ cos θ φ'² − I₃ω₃φ' + mgl = 0
(`steady_precession`); upright, it sleeps if I₃²ω₃² > 4I₁mgl (`Top.sleeping_spin`).

`TopSimulator` steps the whole rigid body, not the Euler angles (they are singular upright, where φ and ψ turn
about the same axis): its orientation as a unit quaternion and its angular momentum L in space. Each step is
split (Strang) into gravity's moment, held over half a step (L += ½h τ, τ = −mgl e₃ × ẑ: exact, since τ depends
on the orientation alone), the free top's motion over a whole step (exact: a symmetric body turns about L at
|L|/I₁ and about its own axis at (1/I₃ − 1/I₁)L₃), and gravity's half step again. This is symplectic and second
order; L·ẑ and L·e₃ are conserved to round-off (the moment is across both), and the energy stays within an error
that falls as h². `euler_reference` is the Euler-angle equations by `solve_ivp`, for the tests.

Working on it
-------------
`core/gyroscope.py` (the *Gyroscope* page, `native/app/src/gyroscope_page.rs`, its own model, not the chain): a symmetric top
(a disk on a light stem, or a square plate, `Shape.SQUARE`: its moment is the same about every line across its
axis, so it is a disk of radius s/√3; `Top.radius` holds its side, `Top.corner` its reach) with its tip held
at the origin. The closed forms are Lagrange's: the spin and the vertical momentum conserved, the tilt in an
effective potential, its turning points the roots of a cubic in cos θ (`Motion.roots`: cos θ₀ is one, divided
out, the quadratic left solved exactly), the nutation period an elliptic integral, the mean precession by
Gauss–Legendre, the path (waves, cusps, loops) from φ' at the turning points, and the two steady precession
rates. `TopSimulator` steps the whole body, not the Euler angles (singular upright): a unit quaternion and L
in space, Strang-split into gravity's moment over half steps (exact: it depends on the orientation alone) and
the free symmetric top over a whole step (exact: about L at |L|/I₁ and about its axis), so it is symplectic
and second order, both momenta are kept to round-off, and the step only has to resolve the free wobble
(`PER_PERIOD` a turn), not the spin; ~1.5 µs a step in plain Python floats. The hand acts in gravity's half steps too
(a push in space, a spin about the axis; exact there, their work summed as the kinetic energy's exact change), and
`set_top` changes the top as it turns, q and L kept (#478 Phase 5: the live page, `view_models/live_top.py`).
`euler_reference` (the Euler-angle
equations by `solve_ivp`) is for the tests. A rectangular plate (`Shape.RECTANGLE`, sides `radius` along the
mark and `breadth`) is an asymmetric top, I₁ ≠ I₂ (`Top.moments`; `Top.symmetric`): its free energy is the
symmetric one with I₁ plus (1/I₂ − 1/I₁)L₂²/2, whose exact flow turns the body about its own y axis
(`_about_y`), split round the symmetric step (skipped when I₁ = I₂, so symmetric tops step exactly as before).
None of `Motion`'s closed forms hold for it (the page disables Potential and Precession, starts it at rest for
a steady launch, and keeps it in the cup); without gravity `FreeSpin` is Euler–Poinsot's exact ω in Jacobi's
cn, sn, dn (axes sorted; a and c traded below 2EI_b), and `body_reference` (Euler's equations and q by
`solve_ivp`, any moments) checks both. The page's *Chaos* tab (every top in the cup) keeps a Poincaré section
(ψ mod 180° and ω₃ where the tilt peaks, `_section`) and a twin let go `TWIN` further over, whose separation
it plots. The page plays on its own frame loop while it shows, once started, and every control lets the top go
again (still waiting if it was). `tests/test_gyroscope.py` checks the simulation against the closed forms and
the trials' numbers.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace

import numpy as np
import scipy.integrate
import scipy.special

from . import rotation
from .rotation import Snapshot, Turning
from .stepping import StepClock

G = 9.81
RPM = 2.0 * math.pi / 60.0  # rad/s per rpm
PER_PERIOD = 200  # steps per period of the fastest motion the steps sample (the axis turning about L)
MAX_STEP = 0.01  # s
MAX_STEPS_PER_ADVANCE = 200_000
STEADY = 1e-9  # turning points closer than this (in cos θ) are steady precession
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


class Shape(enum.Enum):
    DISC = "Disk"
    SQUARE = "Square plate"
    RECTANGLE = "Rectangular plate"


SHAPES = tuple(Shape)


@dataclass(frozen=True)
class Top:
    """A disk (or a square or rectangular plate) on a light stem, its tip held at the origin. A rectangle's side
    `radius` lies along its mark (the body's x axis) and `breadth` across it (y)."""

    mass: float = 0.5  # kg
    radius: float = 0.04  # m, the disk's radius r, or the square's side s, or the rectangle's a
    height: float = 0.03  # m, from the tip to the plate's center (l)
    gravity: float = G
    shape: Shape = Shape.DISC
    breadth: float = 0.02  # m, a rectangle's other side b

    @property
    def symmetric(self) -> bool:
        """I₁ = I₂: everything but a rectangle with unequal sides."""
        return self.shape is not Shape.RECTANGLE or self.breadth == self.radius

    @property
    def polar(self) -> float:
        """I₃, about the axis: mr²/2, ms²/6, or m(a² + b²)/12."""
        if self.shape is Shape.RECTANGLE:
            return self.mass * (self.radius**2 + self.breadth**2) / 12.0
        return self.mass * self.radius**2 / (2.0 if self.shape is Shape.DISC else 6.0)

    @property
    def plate(self) -> float:
        """The plate's moment about the body's x axis through its center: I₃/2 for a disk or a square
        (perpendicular axes, and the same about every line across the axis, as a quarter turn leaves a square as
        it was), mb²/12 for a rectangle."""
        if self.shape is Shape.RECTANGLE:
            return self.mass * self.breadth**2 / 12.0
        return 0.5 * self.polar

    @property
    def transverse(self) -> float:
        """I₁, about the body's x axis through the tip (parallel axes): every line across the axis but a
        rectangle's."""
        return self.plate + self.mass * self.height**2

    @property
    def second(self) -> float:
        """I₂, about the body's y axis through the tip: I₁ but for a rectangle, m(a²/12 + l²)."""
        if self.shape is Shape.RECTANGLE:
            return self.mass * (self.radius**2 / 12.0 + self.height**2)
        return self.transverse

    @property
    def moments(self) -> tuple[float, float, float]:
        """(I₁, I₂, I₃) about the tip, the principal moments."""
        return self.transverse, self.second, self.polar

    @property
    def corner(self) -> float:
        """How far the plate reaches from its axis: r, a square's corner s/√2, or a rectangle's √(a² + b²)/2."""
        if self.shape is Shape.RECTANGLE:
            return 0.5 * math.hypot(self.radius, self.breadth)
        return self.radius if self.shape is Shape.DISC else self.radius / math.sqrt(2.0)

    @property
    def weight_moment(self) -> float:
        """mgl: gravity's moment on the top lying flat."""
        return self.mass * self.gravity * self.height

    @property
    def sleeping_spin(self) -> float:
        """The least spin (rad/s) that keeps the top upright: I₃ω₃ = 2√(I₁ mgl)."""
        return 2.0 * math.sqrt(self.transverse * self.weight_moment) / self.polar


def steady_precession(top: Top, spin: float, tilt: float) -> tuple[float, float]:
    """The slow and the fast steady precession rates (rad/s) at tilt θ: the roots of
    I₁ cos θ φ'² − I₃ω₃ φ' + mgl = 0, the smaller in size first. NaN where there are none (spinning too slowly);
    the fast one is NaN lying flat (cos θ = 0), where only the slow mgl/I₃ω₃ is left."""
    a2 = top.transverse * math.cos(tilt)
    p = top.polar * spin
    w = top.weight_moment
    if abs(a2) < 1e-12 * top.transverse:
        return (w / p if p else math.nan), math.nan
    disc = p * p - 4.0 * a2 * w
    if disc < -1e-12 * p * p:  # round-off at the least spin is a double root
        return math.nan, math.nan
    root = math.sqrt(max(disc, 0.0))
    one, two = (p - math.copysign(root, p)) / (2 * a2), (p + math.copysign(root, p)) / (2 * a2)
    return (one, two) if abs(one) <= abs(two) else (two, one)


def least_spin(top: Top, tilt: float) -> float:
    """The least spin (rad/s) at which the top can precess steadily at tilt θ: I₃ω₃ = 2√(I₁ mgl cos θ). Upright
    it is the sleeping top's; below the horizontal (cos θ < 0) any spin will do."""
    c = math.cos(tilt)
    return 2.0 * math.sqrt(top.transverse * top.weight_moment * c) / top.polar if c > 1e-12 else 0.0


def effective_potential(top: Top, p_psi: float, p_phi: float, theta):
    """U(θ) = (p_φ − p_ψ cos θ)²/2I₁ sin²θ + mgl cos θ (J), with any momenta (`Motion.effective_potential` is
    its let-go's): the live page's, as a push or a spin-up changes them."""
    c, s = np.cos(theta), np.sin(theta)
    return (p_phi - p_psi * c) ** 2 / (2 * top.transverse * s * s) + top.weight_moment * c


def turning_points(top: Top, p_psi: float, p_phi: float, energy: float) -> tuple[float, float]:
    """The tilts (rad, uppermost first) the axis nods between with momenta p_ψ, p_φ and energy E′ (less the spin's
    ½I₃ω₃²): f(u) = (α − βu)(1 − u²) − (b − au)²'s roots in [−1, 1] (`Motion.roots`, from any state). NaN: none."""
    i1 = top.transverse
    a, b, alpha, beta = p_psi / i1, p_phi / i1, 2 * energy / i1, 2 * top.weight_moment / i1
    roots = np.roots([beta, -(alpha + a * a), 2 * a * b - beta, alpha - b * b])
    scale = max(1.0, float(np.max(np.abs(roots)))) if roots.size else 1.0
    real = np.sort(roots.real[np.abs(roots.imag) <= 1e-6 * scale])
    inside = real[(real >= -1 - 1e-9) & (real <= 1 + 1e-9)]
    if inside.size < 2:
        return math.nan, math.nan
    u1, u2 = np.clip(inside[-2:], -1.0, 1.0)
    return math.acos(float(u2)), math.acos(float(u1))


class Launch(enum.Enum):
    REST = "At rest (φ' = 0)"
    SLOW = "Slow steady precession"
    FAST = "Fast steady precession"
    SET = "Set φ' below"


LAUNCHES = tuple(Launch)


class Path(enum.Enum):
    STEADY = "a circle: steady precession"
    WAVES = "waves: it precesses one way all the time"
    CUSPS = "cusps: it stops at the top of each nod"
    LOOPS = "loops: it runs backward at one turning point"


@dataclass(frozen=True)
class Motion:
    """The top let go at tilt θ₀ (rad) with spin ω₃ (rad/s) about its axis and precession rate φ'₀ (rad/s), its
    tilt not changing (θ'₀ = 0), so θ₀ is one of the turning points."""

    top: Top
    spin: float
    tilt: float
    precession: float = 0.0

    @classmethod
    def launched(cls, top: Top, spin: float, tilt: float, launch: Launch, rate: float = 0.0) -> Motion:
        """Let go as `launch` says: at rest, at either steady rate (at rest where there's none), or at `rate`."""
        if launch is Launch.SET:
            return cls(top, spin, tilt, rate)
        if launch is Launch.REST:
            return cls(top, spin, tilt, 0.0)
        slow, fast = steady_precession(top, spin, tilt)
        chosen = slow if launch is Launch.SLOW else fast
        return cls(top, spin, tilt, chosen if math.isfinite(chosen) else 0.0)

    # ------------------------------------------------------------- what's conserved
    @property
    def spin_momentum(self) -> float:
        """p_ψ = I₃ω₃."""
        return self.top.polar * self.spin

    @property
    def vertical_momentum(self) -> float:
        """p_φ = I₁φ' sin²θ + I₃ω₃ cos θ, the angular momentum about the vertical (I₂ for a rectangle: it leans
        about its x axis, so its precession φ' sin θ is about y)."""
        s, c = math.sin(self.tilt), math.cos(self.tilt)
        return self.top.second * self.precession * s * s + self.spin_momentum * c

    @property
    def energy(self) -> float:
        """E' (J): the energy less the spin's ½I₃ω₃² (constant too, but for a rectangle's)."""
        s = math.sin(self.tilt)
        return 0.5 * self.top.second * (self.precession * s) ** 2 + self.top.weight_moment * math.cos(self.tilt)

    @property
    def total_energy(self) -> float:
        return self.energy + 0.5 * self.top.polar * self.spin**2

    def angular_momentum(self) -> np.ndarray:
        """L (space axes, z up) at the start: I₁φ' ẑ + (I₃ω₃ − I₁φ' cos θ) e₃, with the axis e₃ leaning toward −y
        (turned about the body's x axis, so a rectangle's I₂ in place of I₁)."""
        s, c = math.sin(self.tilt), math.cos(self.tilt)
        i1, p = self.top.second, self.precession
        along = self.spin_momentum - i1 * p * c
        return np.array([0.0, -along * s, i1 * p + along * c])

    # ------------------------------------------------------------- the tilt alone
    @property
    def _abab(self) -> tuple[float, float, float, float]:
        i1 = self.top.transverse
        return (
            self.spin_momentum / i1,
            self.vertical_momentum / i1,
            2 * self.energy / i1,
            2 * self.top.weight_moment / i1,
        )

    def cubic(self) -> tuple[float, float, float, float]:
        """f(u)'s coefficients, highest first: u'² = f(u) = (α − βu)(1 − u²) − (b − au)²."""
        a, b, alpha, beta = self._abab
        return beta, -alpha - a * a, -beta + 2 * a * b, alpha - b * b

    def f(self, u):
        c3, c2, c1, c0 = self.cubic()
        return ((c3 * u + c2) * u + c1) * u + c0

    def roots(self) -> tuple[float, float, float]:
        """f's roots, smallest first: the turning points u₁ ≤ u₂ (cos θ) and the third, u₃ ≥ 1 (inf without
        gravity). cos θ₀ is one of the first two, so it is divided out and the quadratic left solved exactly."""
        c3, c2, c1, _ = self.cubic()
        u0 = math.cos(self.tilt)
        q2, q1 = c3, c2 + u0 * c3
        q0 = c1 + u0 * q1
        if q2 == 0.0:  # no gravity: f is a quadratic
            other = -q0 / q1
            lo, hi = sorted((u0, other))
            return lo, hi, math.inf
        disc = q1 * q1 - 4 * q2 * q0
        root = math.sqrt(max(disc, 0.0))
        r1, r2 = sorted(((-q1 - root) / (2 * q2), (-q1 + root) / (2 * q2)))
        lo, mid, hi = sorted((u0, r1, r2))
        return lo, mid, hi

    def turning(self) -> tuple[float, float]:
        """The tilts (rad) the axis nods between, the uppermost first."""
        u1, u2, _ = self.roots()
        return math.acos(min(1.0, u2)), math.acos(max(-1.0, u1))

    @property
    def steady(self) -> bool:
        u1, u2, _ = self.roots()
        return u2 - u1 < STEADY

    def nutation_period(self) -> float:
        """The time (s) for one nod and back: 4K(m)/√(β(u₃ − u₁)), m = (u₂ − u₁)/(u₃ − u₁). Steady, it is the
        small nod's, 2π/√(β(u₃ − u₂)); without gravity 2π/√(α + a²)."""
        u1, u2, u3 = self.roots()
        c3, c2, _, _ = self.cubic()
        if not math.isfinite(u3):
            return 2.0 * math.pi / math.sqrt(-c2)
        return 4.0 * scipy.special.ellipk((u2 - u1) / (u3 - u1)) / math.sqrt(c3 * (u3 - u1))

    def nutation_hz(self) -> float:
        return 1.0 / self.nutation_period()

    def precession_rate(self, u):
        """φ' = (b − a u)/(1 − u²) at cos θ = u."""
        a, b, _, _ = self._abab
        return (b - a * u) / (1.0 - u * u)

    def mean_precession(self) -> float:
        """The precession's mean rate (rad/s) over a nod: its advance over the nod, 2∫φ' du/√f, over the period."""
        u1, u2, u3 = self.roots()
        if u2 - u1 < STEADY:
            return float(self.precession_rate(0.5 * (u1 + u2)))
        c3, c2, _, _ = self.cubic()
        chi = 0.25 * math.pi * (_NODES + 1.0)  # Gauss–Legendre on [0, π/2]
        u = u1 + (u2 - u1) * np.sin(chi) ** 2
        speed = np.sqrt(c3 * (u3 - u)) if math.isfinite(u3) else math.sqrt(-c2) * np.ones_like(u)
        advance = 2.0 * float(np.sum(_WEIGHTS * 0.25 * math.pi * 2.0 * self.precession_rate(u) / speed))
        return advance / self.nutation_period()

    def path(self) -> Path:
        """What the tip of the axis traces: from φ' at the two turning points."""
        u1, u2, _ = self.roots()
        if u2 - u1 < STEADY:
            return Path.STEADY
        a, b, _, _ = self._abab
        lo, hi = b - a * u1, b - a * u2
        scale = max(abs(a), abs(b), 1e-300)
        if min(abs(lo), abs(hi)) < 1e-9 * scale:
            return Path.CUSPS
        return Path.LOOPS if (lo > 0) != (hi > 0) else Path.WAVES

    def effective_potential(self, theta):
        """U(θ) = ½I₁(b − a cos θ)²/sin²θ + mgl cos θ (J): the tilt moves in it with energy E'."""
        a, b, _, _ = self._abab
        c, s = np.cos(theta), np.sin(theta)
        return 0.5 * self.top.transverse * (b - a * c) ** 2 / (s * s) + self.top.weight_moment * c


# ------------------------------------------------------------------ the simulation
@dataclass
class TopSamples:
    """Each step's end: time, the axis e₃ and the disk's mark (the body's x axis) in space, and the energy (J)."""

    t: np.ndarray
    axis: np.ndarray  # (n, 3)
    mark: np.ndarray  # (n, 3)
    energy: np.ndarray
    momentum: np.ndarray  # (n, 3): L in space
    work: np.ndarray  # J: the hand's work so far (its pushes and its spinning)


class TopSimulator:
    """The whole rigid body, stepped by the split above: orientation q (a unit quaternion, body to space) and L.

    The hand acts on it too, a torque held in the gravity's half steps (exact there: L moves, q doesn't): a push,
    `push(torque, duration)`, a torque in space for `duration` s (whole half steps cut at its end, so L jumps by
    exactly torque × duration), and a spin, `axial`, a torque about the top's own axis while it's set (its
    hand on the disk's rim). Each kick's work at the fixed orientation is the kinetic energy's exact change,
    ΔL·ω(L + ΔL/2), summed in `work`. `set_top` changes the top as it turns (`Motion.top`): nothing outside
    acts in that instant, so q and L are kept and the energy's jump is returned for the books."""

    def __init__(self, motion: Motion, per_period: int = PER_PERIOD) -> None:
        self.motion = motion
        self.per_period = per_period
        self._moments(motion.top)
        half = 0.5 * motion.tilt  # a turn by θ about x: the axis leans toward −y
        self.q = [math.cos(half), math.sin(half), 0.0, 0.0]
        self.L = [float(v) for v in motion.angular_momentum()]
        self.t = 0.0
        self.work = 0.0  # J: the hand's
        self.torque = (0.0, 0.0, 0.0)  # N·m in space: the hand's push, for `push_left` s more
        self.push_left = 0.0
        self.axial = 0.0  # N·m about the top's axis: the hand spinning it up (+) or down, while set
        self.h = self._step()
        self._clock = StepClock()  # the part of a step asked for and not yet stepped, carried

    def _moments(self, top: Top) -> None:
        self.i1, self.i3, self.w = top.transverse, top.polar, top.weight_moment
        self.second = top.second
        self.skew = 1.0 / top.second - 1.0 / top.transverse  # a rectangle's: 0 for a symmetric top

    def _step(self) -> float:
        """A step resolving the fastest turning now: the axis about L (|L|/I₁) or the fall (√(mgl/I₁))."""
        least = min(self.i1, self.second)
        rate = max(math.sqrt(sum(v * v for v in self.L)) / least, math.sqrt(abs(self.w) / least), 1e-3)
        return min(2.0 * math.pi / rate / self.per_period, MAX_STEP)

    def set_top(self, top: Top) -> float:
        """A live change of the top (its mass, size, height or gravity): q and L kept; the energy's jump (J)."""
        before = self.energy()
        self.motion = replace(self.motion, top=top)
        self._moments(top)
        self.h = self._step()
        return self.energy() - before

    def push(self, torque: tuple[float, float, float], duration: float) -> None:
        """The hand's torque (N·m, in space) for `duration` s from now, after any push still going."""
        self.torque = (float(torque[0]), float(torque[1]), float(torque[2]))
        self.push_left = duration

    def omega(self) -> tuple[float, float, float]:
        """ω in space: L/I₁ + (1/I₃ − 1/I₁)(L·e₃)e₃ (+ a rectangle's (1/I₂ − 1/I₁)(L·e₂)e₂)."""
        return _omega(self.q, self.L, self.i1, self.i3, self.skew)

    def axis(self) -> tuple[float, float, float]:
        w, x, y, z = self.q
        return 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)

    def energy(self) -> float:
        lx, ly, lz = self.L
        ex, ey, ez = self.axis()
        w, x, y, z = self.q
        along = lx * ex + ly * ey + lz * ez
        across = lx * 2 * (x * y - w * z) + ly * (1 - 2 * (x * x + z * z)) + lz * 2 * (y * z + w * x)  # L·e₂
        return (
            0.5 * (lx * lx + ly * ly + lz * lz) / self.i1
            + 0.5 * (1 / self.i3 - 1 / self.i1) * along**2
            + 0.5 * self.skew * across**2
            + self.w * ez
        )

    def _steps(self, duration: float) -> int:
        """The whole steps `duration` makes with what's owed (`core/stepping.py`)."""
        return self._clock.steps(duration, self.h, MAX_STEPS_PER_ADVANCE)

    def advance(self, duration: float) -> TopSamples:
        """Step on by `duration` (whole steps, the part of one left over carried to the next call; at most MAX_STEPS_PER_ADVANCE)."""
        if self.axial or self.push_left > 0:  # the hand's spin may want finer steps (else the step stays put)
            self.h = self._step()
        n = self._steps(duration)
        out = np.empty((n, 12))
        h, i1, i3, wgt, skew = self.h, self.i1, self.i3, self.w, self.skew
        half = 0.5 * h
        tx, ty, tz = self.torque
        axial, left, work = self.axial, self.push_left, self.work
        kick = 0.5 * h * wgt
        spin_gain = (1.0 / i3 - 1.0 / i1) * h
        skew_gain = 0.5 * skew * h  # half a step of a rectangle's part, about its own y axis
        w, x, y, z = self.q
        lx, ly, lz = self.L
        t = self.t
        for k in range(n):
            if axial or left > 0:  # the hand's half step, before gravity's
                lx, ly, lz, left, work = _hand(
                    w, x, y, z, lx, ly, lz, tx, ty, tz, axial, left, half, work, i1, i3, skew
                )
            # gravity, half a step: τ = mgl(−e₃y, e₃x, 0)
            ex, ey = 2 * (x * z + w * y), 2 * (y * z - w * x)
            lx -= kick * ey
            ly += kick * ex
            if skew:  # a rectangle's (1/I₂ − 1/I₁)L₂²/2, half a step: about its own y axis by (1/I₂ − 1/I₁)L₂h/2
                w, x, y, z = _about_y(w, x, y, z, lx, ly, lz, skew_gain)
                ex, ey = 2 * (x * z + w * y), 2 * (y * z - w * x)
            # the free top, a whole step: about its own axis (body z) by (1/I₃ − 1/I₁)L₃h ...
            ez = 1 - 2 * (x * x + y * y)
            along = lx * ex + ly * ey + lz * ez
            c, s = math.cos(0.5 * spin_gain * along), math.sin(0.5 * spin_gain * along)
            w, x, y, z = w * c - z * s, x * c + y * s, y * c - x * s, z * c + w * s
            # ... then about L, in space, by |L|h/I₁
            size = math.sqrt(lx * lx + ly * ly + lz * lz)
            if size > 0:
                c, s = math.cos(0.5 * size * h / i1), math.sin(0.5 * size * h / i1) / size
                ax, ay, az = lx * s, ly * s, lz * s
                w, x, y, z = (
                    c * w - ax * x - ay * y - az * z,
                    c * x + ax * w + ay * z - az * y,
                    c * y - ax * z + ay * w + az * x,
                    c * z + ax * y - ay * x + az * w,
                )
            if skew:
                w, x, y, z = _about_y(w, x, y, z, lx, ly, lz, skew_gain)
            # gravity's other half, then the hand's
            ex, ey = 2 * (x * z + w * y), 2 * (y * z - w * x)
            lx -= kick * ey
            ly += kick * ex
            if axial or left > 0:
                lx, ly, lz, left, work = _hand(
                    w, x, y, z, lx, ly, lz, tx, ty, tz, axial, left, half, work, i1, i3, skew
                )
            t += h
            ez = 1 - 2 * (x * x + y * y)
            along = lx * ex + ly * ey + lz * ez
            across = lx * 2 * (x * y - w * z) + ly * (1 - 2 * (x * x + z * z)) + lz * 2 * (y * z + w * x)
            out[k] = (
                t,
                ex,
                ey,
                ez,
                1 - 2 * (y * y + z * z),
                2 * (x * y + w * z),
                2 * (x * z - w * y),
                0.5 * (lx * lx + ly * ly + lz * lz) / i1
                + 0.5 * (1 / i3 - 1 / i1) * along**2
                + 0.5 * skew * across**2
                + wgt * ez,
                lx,
                ly,
                lz,
                work,
            )
        if n:
            norm = math.sqrt(w * w + x * x + y * y + z * z)
            self.q = [w / norm, x / norm, y / norm, z / norm]
        self.L = [lx, ly, lz]
        self.t, self.push_left, self.work = t, left, work
        return TopSamples(out[:, 0], out[:, 1:4], out[:, 4:7], out[:, 7], out[:, 8:11], out[:, 11])


def _omega(q, L, i1: float, i3: float, skew: float) -> tuple[float, float, float]:
    """ω in space from q and L: L/I₁ + (1/I₃ − 1/I₁)(L·e₃)e₃ + skew (L·e₂)e₂."""
    w, x, y, z = q
    lx, ly, lz = L
    ex, ey, ez = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    gain = (1 / i3 - 1 / i1) * (lx * ex + ly * ey + lz * ez)
    ox, oy, oz = lx / i1 + gain * ex, ly / i1 + gain * ey, lz / i1 + gain * ez
    if skew:
        fx, fy, fz = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)
        g2 = skew * (lx * fx + ly * fy + lz * fz)
        ox, oy, oz = ox + g2 * fx, oy + g2 * fy, oz + g2 * fz
    return ox, oy, oz


def _hand(w, x, y, z, lx, ly, lz, tx, ty, tz, axial, left, half, work, i1, i3, skew):
    """The hand's half step at a fixed orientation: its push (what's left of it) and its spin about the axis, L
    moved by them and their work, ΔL·ω(L + ΔL/2), the kinetic energy's exact change, added."""
    dt = min(half, left) if left > 0 else 0.0
    ex, ey, ez = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    dx, dy, dz = tx * dt + axial * half * ex, ty * dt + axial * half * ey, tz * dt + axial * half * ez
    ox, oy, oz = _omega((w, x, y, z), (lx + 0.5 * dx, ly + 0.5 * dy, lz + 0.5 * dz), i1, i3, skew)
    return lx + dx, ly + dy, lz + dz, left - dt, work + dx * ox + dy * oy + dz * oz


def _about_y(w, x, y, z, lx, ly, lz, gain):
    """q turned about the body's own y axis by gain × L₂ (L₂ = L·e₂, which the turn keeps): q ⊗ (c, 0, s, 0)."""
    along = lx * 2 * (x * y - w * z) + ly * (1 - 2 * (x * x + z * z)) + lz * 2 * (y * z + w * x)
    c, s = math.cos(0.5 * gain * along), math.sin(0.5 * gain * along)
    return w * c - y * s, x * c - z * s, y * c + w * s, z * c + x * s


def tilt_and_azimuth(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """θ from the vertical and φ (rad, unwrapped) of axes (n, 3), φ = 0 leaning toward −y as the launch does."""
    theta = np.arccos(np.clip(axis[:, 2], -1.0, 1.0))
    phi = np.unwrap(np.arctan2(axis[:, 0], -axis[:, 1]))
    return theta, phi


def euler_reference(motion: Motion, t: np.ndarray, rtol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """θ(t) and φ(t) from the Euler-angle equations by `solve_ivp`: I₁θ'' = I₁φ'² sin θ cos θ − I₃ω₃φ' sin θ +
    mgl sin θ, φ' = (b − a cos θ)/sin²θ. Singular where sin θ = 0 (the top upright): the tests keep away."""
    a, b, _, _ = motion._abab
    g = motion.top.weight_moment / motion.top.transverse

    def rates(_, y):
        th, dth, _ = y
        s, c = math.sin(th), math.cos(th)
        dphi = (b - a * c) / (s * s)
        return [dth, dphi * dphi * s * c - a * dphi * s + g * s, dphi]

    sol = scipy.integrate.solve_ivp(
        rates, (0.0, float(t[-1])), [motion.tilt, 0.0, 0.0], t_eval=t, rtol=rtol, atol=1e-12, method="DOP853"
    )
    return sol.y[0], sol.y[2]


def body_reference(motion: Motion, t: np.ndarray, rtol: float = 1e-11) -> tuple[np.ndarray, np.ndarray]:
    """The axis e₃ in space (len(t), 3) and ω in the body's axes (len(t), 3), by `solve_ivp` on Euler's
    equations, I ω' = (Iω) × ω + τ, τ = mgl (ẑ_y, −ẑ_x, 0) with ẑ in the body's axes, and q' = ½ q ⊗ (0, ω):
    nothing assumed of the moments, for the tests."""
    top = motion.top
    inertia = np.array(top.moments)
    w = top.weight_moment
    half = 0.5 * motion.tilt
    q0 = np.array([math.cos(half), math.sin(half), 0.0, 0.0])
    c, s = math.cos(motion.tilt), math.sin(motion.tilt)
    # L in the body's axes: the launch's turned back by θ about x
    L = motion.angular_momentum()
    M0 = np.array([L[0], c * L[1] + s * L[2], -s * L[1] + c * L[2]])

    def rates(_, y):
        qw, qx, qy, qz = y[3:7]
        omega = y[:3]
        up = np.array([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)])  # ẑ in body
        torque = w * np.array([up[1], -up[0], 0.0])
        domega = (np.cross(inertia * omega, omega) + torque) / inertia
        ox, oy, oz = omega
        dq = 0.5 * np.array(
            [
                -qx * ox - qy * oy - qz * oz,
                qw * ox + qy * oz - qz * oy,
                qw * oy - qx * oz + qz * ox,
                qw * oz + qx * oy - qy * ox,
            ]
        )
        return np.concatenate([domega, dq])

    sol = scipy.integrate.solve_ivp(
        rates, (0.0, float(t[-1])), np.concatenate([M0 / inertia, q0]), t_eval=t, rtol=rtol, atol=1e-12, method="DOP853"
    )
    qw, qx, qy, qz = sol.y[3:7]
    axis = np.stack([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)], axis=1)
    return axis, sol.y[:3].T


def body_rates(axis: np.ndarray, mark: np.ndarray, momentum: np.ndarray, top: Top) -> np.ndarray:
    """ω in the body's axes (n, 3) from samples: L's components along the mark e₁, e₂ = e₃ × e₁ and the axis e₃,
    over the moments."""
    side = np.cross(axis, mark)
    M = np.stack([np.sum(momentum * mark, 1), np.sum(momentum * side, 1), np.sum(momentum * axis, 1)], axis=1)
    return M / np.array(top.moments)


# ------------------------------------------------------------------ components, in a frame
class Frame(enum.Enum):
    """Axes to see a vector or the inertia in: fixed in space, turning with the body, or following the axis
    (its precession and nutation, not the spin about it: the frame the top's closed forms are written in)."""

    SPACE = "Space (fixed)"
    BODY = "Body (turns with the top)"
    AXIS = "Axis frame (follows the axis, not the spin)"


def frame_axes(axis: np.ndarray, mark: np.ndarray, frame: Frame) -> np.ndarray:
    """The frame's unit vectors in space at each sample, (n, 3, 3): row i is axis i. Body: the mark e₁,
    e₂ = e₃ × e₁ and the axis e₃. Axis frame: the line of nodes n = ẑ × e₃ (horizontal, across the axis),
    e₃ × n, and e₃; where the axis is upright n is taken along x."""
    count = len(axis)
    if frame is Frame.SPACE:
        return np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    if frame is Frame.BODY:
        return np.stack([mark, np.cross(axis, mark), axis], axis=1)
    nodes = np.stack([-axis[:, 1], axis[:, 0], np.zeros(count)], axis=1)
    size = np.linalg.norm(nodes, axis=1)
    upright = size < 1e-9
    nodes[upright] = (1.0, 0.0, 0.0)
    nodes /= np.where(upright, 1.0, size)[:, None]
    return np.stack([nodes, np.cross(axis, nodes), axis], axis=1)


def in_frame(vectors: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Space vectors (n, 3) as their components along a frame's axes (`frame_axes`)."""
    return np.einsum("nij,nj->ni", axes, vectors)


def inertia_in(axis: np.ndarray, mark: np.ndarray, moments: tuple[float, float, float], axes: np.ndarray) -> np.ndarray:
    """The inertia tensor (n, 3, 3) in a frame's axes: diag(I₁, I₂, I₃) in the body's, I = B diag Bᵀ in space
    (B's columns the body axes), and F I Fᵀ in a frame F. Constant in the body's axes, as the mass doesn't move
    in them; in space it turns with the body."""
    body = frame_axes(axis, mark, Frame.BODY)  # rows: e₁, e₂, e₃ in space
    turn = np.einsum("nij,nkj->nik", axes, body)  # the body's axes in the frame's: columns
    return np.einsum("nik,k,njk->nij", turn, np.asarray(moments, dtype=float), turn)


def angular_velocity(axis: np.ndarray, mark: np.ndarray, momentum: np.ndarray, moments) -> np.ndarray:
    """ω in space (n, 3): L's components in the body's axes over the moments, turned back to space. Not along L
    unless the moments are equal."""
    body = frame_axes(axis, mark, Frame.BODY)
    rates = in_frame(momentum, body) / np.asarray(moments, dtype=float)
    return np.einsum("nij,ni->nj", body, rates)


def gravity_torque(axis: np.ndarray, weight_moment: float) -> np.ndarray:
    """Gravity's moment about the tip (n, 3), mgl e₃ × (−ẑ): horizontal, across the axis."""
    return weight_moment * np.cross(axis, [0.0, 0.0, -1.0])


def frame_rate(axis: np.ndarray, mark: np.ndarray, omega: np.ndarray, frame: Frame) -> np.ndarray:
    """How fast a frame's axes turn, Ω in space (n, 3). Space: 0. Body: ω. Axis frame: Euler's φ̇ẑ + θ̇n, which
    is ω less the spin about the axis, ψ̇e₃: across the axis it is ω's part, and along it φ̇ cos θ, with
    φ̇ = ω·e₂′/sin θ (e₂′ = e₃ × n; taken as 0 upright, where φ is undefined)."""
    if frame is Frame.SPACE:
        return np.zeros_like(omega)
    if frame is Frame.BODY:
        return omega.copy()
    axes = frame_axes(axis, mark, Frame.AXIS)
    parts = in_frame(omega, axes)
    sin = np.hypot(axis[:, 0], axis[:, 1])
    upright = sin < 1e-9
    parts[:, 2] = np.where(upright, 0.0, parts[:, 1] * axis[:, 2] / np.where(upright, 1.0, sin))
    return np.einsum("nij,ni->nj", axes, parts)


TURNING = {Frame.SPACE: Turning.FIXED, Frame.BODY: Turning.BODY, Frame.AXIS: Turning.OTHER}


def snapshot(
    t: np.ndarray,
    axis: np.ndarray,
    mark: np.ndarray,
    momentum: np.ndarray,
    torque: np.ndarray,
    moments: tuple[float, float, float],
    frame: Frame,
    k: int,
) -> Snapshot:
    """The equations at sample `k` of a top's samples, in `frame`'s axes (`rotation.snapshot`)."""
    return rotation.snapshot(
        t,
        frame_axes(axis, mark, Frame.BODY),
        frame_axes(axis, mark, frame),
        momentum,
        torque,
        np.diag(np.asarray(moments, dtype=float)),
        TURNING[frame],
        k,
        kind=frame,
        frame_rate=lambda omega: frame_rate(axis[k : k + 1], mark[k : k + 1], omega, frame),
    )


@dataclass(frozen=True)
class FreeSpin:
    """The free asymmetric top's ω in its own axes, exactly (Euler–Poinsot): with the moments sorted
    I_a < I_b < I_c, energy E and |L| = M, two of ω's components go as Jacobi's cn and sn and the third as dn (or
    the other way, as M² is above or below 2E I_b), at the rate λ, with parameter k² (Landau & Lifshitz §37)."""

    order: tuple[int, int, int]  # the body axes, by their moments
    flip: float  # +1, or −1 where the order turns the axes left-handed (one component's sign flipped)
    amplitudes: tuple[float, float, float]  # of cn, sn, dn's components (in the sorted order)
    rate: float  # λ (1/s)
    k2: float  # Jacobi's parameter m = k²
    start: float  # λt at t = 0
    swapped: bool  # M² < 2E I_b: the sorted axes a and c trade roles

    @classmethod
    def of(cls, top: Top, omega: np.ndarray) -> FreeSpin:
        """From ω (body axes) at t = 0."""
        moments = np.array(top.moments)
        i, j, k = (int(v) for v in np.argsort(moments))
        order = (i, j, k)
        flip = 1.0 if order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.0
        I = moments[list(order)]
        w = omega[list(order)] * np.array([flip, 1.0, 1.0])
        E2 = float(np.sum(I * w * w))  # 2E
        M2 = float(np.sum((I * w) ** 2))
        swapped = M2 < E2 * I[1]
        if swapped:  # the formulas with a and c traded: the axes reversed, so left-handed again
            I, w = I[::-1], w[::-1] * np.array([-1.0, 1.0, 1.0])
        a, b, c = I
        # with a and c traded each ratio is a negative over a negative
        A = (
            math.sqrt(max((E2 * c - M2) / (a * (c - a)), 0.0)),
            math.sqrt(max((E2 * c - M2) / (b * (c - b)), 0.0)),
            math.sqrt(max((M2 - E2 * a) / (c * (c - a)), 0.0)),
        )
        rate = math.sqrt(abs((c - b) * (M2 - E2 * a) / (a * b * c)))
        k2 = (b - a) * (E2 * c - M2) / ((c - b) * (M2 - E2 * a))
        # dn > 0, so the third keeps its sign; Euler's equations tie sn's to it, I_b ω_b' = (I_c − I_a)ω_c ω_a
        sign = math.copysign(1.0, w[2])
        middle = sign * math.copysign(1.0, c - a)
        phase = math.atan2(w[1] / (middle * A[1]) if A[1] else 0.0, w[0] / A[0] if A[0] else 1.0)
        start = float(scipy.special.ellipkinc(phase, k2))
        return cls(order, flip, (A[0], middle * A[1], sign * A[2]), rate, k2, start, swapped)

    def omega(self, t: np.ndarray) -> np.ndarray:
        """ω (body axes) at times t: (len(t), 3)."""
        sn, cn, dn, _ = scipy.special.ellipj(self.rate * np.asarray(t) + self.start, self.k2)
        sorted_w = np.stack([self.amplitudes[0] * cn, self.amplitudes[1] * sn, self.amplitudes[2] * dn], axis=1)
        if self.swapped:
            sorted_w = (sorted_w * np.array([-1.0, 1.0, 1.0]))[:, ::-1]
        sorted_w = sorted_w * np.array([self.flip, 1.0, 1.0])
        out = np.empty_like(sorted_w)
        out[:, list(self.order)] = sorted_w
        return out

    @property
    def period(self) -> float:
        """The time (s) for ω to come back in the body: 4K(k)/λ (sn and cn's period)."""
        return 4.0 * float(scipy.special.ellipk(self.k2)) / self.rate
