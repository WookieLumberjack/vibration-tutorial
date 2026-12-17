"""Fluid–structure live (#478): a cylinder on a spring in water, or a tank of water, held still or on a structure.

Duffing's mass on a spring, put in water. One switch, `body`, picks what runs:

- `CYLINDER`: a circular cylinder (per meter of length) on a spring and a damper, in a fluid (water or air) that
  is open or inside a concentric pipe (`gap_ratio`, R_o/R). The fluid moves with it in a potential flow, so it
  carries an added mass m<sub>a</sub> (`core/added_mass`): ρπR² in open fluid, Fritz's ρπR²(R_o² + R²)/(R_o² − R²) in the
  pipe. The fluid's force on it is −m<sub>a</sub>ẍ, so it runs as m + m<sub>a</sub> on its spring.
- `TANK_HELD`: a rectangular tank held still, its water free to slosh: the spring–mass analog's odd modes
  (`core/sloshing`), each a mass m<sub>n</sub> on a spring k<sub>n</sub> = m<sub>n</sub>ω<sub>n</sub>² and a damper
  (screens, ζ<sub>d</sub>), relative to the tank. Its surface is drawn from them (`surface`).
- `TANK_ON`: the same tank on a structure of one mode (mass, frequency, damping): a tuned liquid damper. The
  liquid that doesn't slosh, m₀, moves with the structure.

Each is linear, stepped by the exact FOH update (`foh.FohSteps`, 80 steps a period of its fastest mode or the drive, at most
1/256 s), driven (`DRIVE`, the cylinder or the structure, F cos φ with φ̇ = 2πf) or not (`FREE`).

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_params(p)`: a box or a grip changed the body, the fluid or the tank, a live change. The state is mapped
  onto the new system: positions kept; a moving mass grown (heavier, or more added mass: the gap closing, water
  for air) captures its extra at rest (momentum kept, `capture_loss`), one shrunk drops a piece at its speed
  (`carried_off`); a stiffer spring stores ½Δk x² more (`spring_work`). A tank refilled or resized keeps its
  surface: each mode's wave height and its rate, its masses' motion worked back from them (`refill`, the
  stored energy's jump). Switching `body` starts again at rest.
- `set_excitation(e)`: free or driven, the force and its frequency; the phase runs on, no jump.
- `hold(what, value)` then `let_go()`: a hand holds the body (`"body"`: the cylinder, or the structure, the
  water settled with it) at x, or the water's surface at the far wall at η (`"surface"`: the first mode only), all
  at rest; the clock stops, and the energy the hand put in is `released`. Let go, it runs on: a pluck.
- `advance(duration)`: step on (nothing while held), the samples into `record`.

The record (`COLUMNS`) keeps the body's x and v (the cylinder's, the structure's, or the surface's height at the
far wall when the tank is held), the drive's force, the fluid's force on the body, the wall's height, each mode's
wave height (`a1`, `a3`, `a5`, for drawing it scrubbed), the books and the drive's phase (last).

What's measured (each lands a point the page keeps):

- `ring(live)`: a free ring since the last change, split into damped exponentials by the matrix pencil
  (`live_rotor.pencil_poles`): the strongest pole's natural frequency |s|/2π and ζ. The FOH samples are exact,
  so it is exact too, air's tiny added mass included.
- `added_point(live)`: the cylinder's ring: m<sub>a</sub> = k/ω<sub>n</sub>² − m and C<sub>a</sub> = m<sub>a</sub>/ρπR²,
  against R_o/R.
- `slosh_point(live)`: the held tank's ring: the slosh frequency against the depth over the length.
- `dwell(live)`: the structure, driven, once steady: its swing over the static F/k<sub>s</sub> at f (the last
  `PERIODS` periods against the `PERIODS` before, within `TOLERANCE`, and one clean sine at f, its residue within
  `CLEAN`: the slow beat of the structure's two coupled modes has died away).

Working on it: Qt-free (the package's docstring); `tests/test_live_fluid.py` checks each point against the closed
forms (Fritz, the slosh frequency, `sloshing.damper_response`), the live changes' rules and the books closing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.added_mass import AIR, WATER, Body
from ..core.foh import FohSteps
from ..core.sdof import TWO_PI
from ..core.signals import phasors_on
from ..core.sloshing import Damper, Structure, Tank, slosh_mass, slosh_omega, wavenumber
from ..core.stepping import StepClock
from .free_body import ArrowScale, FreeBody, arrow
from .grips import Grip
from .live_rotor import pencil_poles
from .live_run import EnergyRow, EnergyView, LiveRun, SineDrive, balance
from .record import SampleBuffer

CYLINDER, TANK_HELD, TANK_ON = "cylinder", "tank held", "tank on"
BODIES = (CYLINDER, TANK_HELD, TANK_ON)
FREE, DRIVE = "free", "drive"
FLUIDS = (WATER, AIR)
MODES = 3  # odd sloshing modes kept: 1, 3, 5
STEPS_PER_PERIOD = 80  # a period of the fastest mode or the drive: the books' trapezoid within ~0.1 %
MAX_STEP = 1.0 / 256  # s
MAX_STEPS = 50_000  # in one advance
RING_CROSSINGS = 9  # a ring's upward and downward zero crossings before it lands: four periods
RING_POINTS = 400  # the ring resampled to at most this many points for the pencil
PERIODS = 3  # a dwell's window, periods
TOLERANCE = 0.001  # the two windows' relative difference that counts as steady
CLEAN = 0.001  # and what's left after one sine at the drive, its RMS over the sine's amplitude, at most this
COLUMNS = (
    "x",
    "v",
    "f",
    "fluid",
    "wall",
    "a1",
    "a3",
    "a5",
    "kinetic",
    "potential",
    "work",
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "refill",
    "released",
    "phase",
)
COL = {name: i for i, name in enumerate(COLUMNS)}
GRIPS = {
    "density": Grip("density", 100.0, 20000.0, per=0.5),  # kg/m³: the cylinder's
    "stiffness": Grip("stiffness", 100.0, 1e6),  # N/m per meter
    "damping": Grip("damping", 0.01, 1000.0, zero_below=0.011),  # N·s/m per meter
    "structure_mass": Grip("structure_mass", 1000.0, 1e5, per=0.5),  # kg
}


@dataclass(frozen=True)
class Params:
    """What runs: the body and its fluid, or the tank and its structure (SI; the cylinder's per meter of length)."""

    body: str = CYLINDER
    radius: float = 0.05  # m: the cylinder
    density: float = 7850.0  # kg/m³: steel
    stiffness: float = 1e4  # N/m
    damping: float = 5.0  # N·s/m
    fluid: float = WATER  # kg/m³
    gap_ratio: float = math.inf  # the pipe's radius over the cylinder's (∞: open fluid)
    length: float = 2.0  # m: the tank, along the motion
    depth: float = 0.4  # m
    breadth: float = 2.0  # m
    screens: float = 0.05  # the sloshing's damping ratio
    structure_mass: float = 10000.0  # kg
    structure_hz: float = 0.5
    structure_zeta: float = 0.01

    # ------------------------------------------------------------- the cylinder
    def cylinder(self) -> Body:
        return Body(radius=self.radius, density=self.density, fluid=self.fluid, outer=self.gap_ratio * self.radius)

    @property
    def mass(self) -> float:
        """The cylinder's own, per meter."""
        return self.cylinder().mass

    @property
    def added(self) -> float:
        """Its added mass, per meter."""
        return self.cylinder().added_mass

    @property
    def coefficient(self) -> float:
        """C_a = m_a/ρπR²."""
        return self.cylinder().coefficient

    @property
    def dry_hz(self) -> float:
        return math.sqrt(self.stiffness / self.mass) / TWO_PI

    @property
    def wet_hz(self) -> float:
        return math.sqrt(self.stiffness / (self.mass + self.added)) / TWO_PI

    # ------------------------------------------------------------- the tank
    def tank(self) -> Tank:
        return Tank(length=self.length, depth=self.depth, breadth=self.breadth, fluid=WATER)

    def structure(self) -> Structure:
        return Structure(self.structure_mass, self.structure_hz, self.structure_zeta)

    def damper(self) -> Damper | None:
        """The tank as a damper (None: empty)."""
        return Damper(self.tank(), 1, self.screens, MODES) if self.depth > 0 else None

    @property
    def structure_stiffness(self) -> float:
        return self.structure_mass * (TWO_PI * self.structure_hz) ** 2

    def slosh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The odd modes' masses, circular frequencies and wavenumbers (empty when the tank is)."""
        if self.depth <= 0:
            return np.empty(0), np.empty(0), np.empty(0)
        n = np.arange(1, 2 * MODES, 2)
        tank = self.tank()
        return slosh_mass(tank, n), slosh_omega(tank, n), wavenumber(tank, n)

    def slosh_hz(self) -> float:
        """The first sloshing mode's frequency."""
        _, w, _ = self.slosh()
        return float(w[0]) / TWO_PI if w.size else 0.0


@dataclass(frozen=True)
class Excitation:
    mode: str = FREE
    force: float = 1.0  # N (per meter on the cylinder)
    freq_hz: float = 1.5


@dataclass(frozen=True)
class System:
    """The body as M q̈ + C q̇ + K q = b f: its matrices, what each coordinate is and the state space."""

    M: np.ndarray  # diagonal
    K: np.ndarray
    C: np.ndarray
    b: np.ndarray
    slosh: int  # the coordinates' first sloshing mass (0 held; 1 on a structure; none for the cylinder)
    masses: np.ndarray  # the sloshing masses
    omegas: np.ndarray
    k: np.ndarray  # their wavenumbers

    @property
    def n(self) -> int:
        return self.M.shape[0]

    @property
    def A(self) -> np.ndarray:
        n = self.n
        Minv = np.diag(1.0 / np.diag(self.M))
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -Minv @ self.K
        A[n:, n:] = -Minv @ self.C
        return A

    @property
    def B(self) -> np.ndarray:
        return np.concatenate([np.zeros(self.n), self.b / np.diag(self.M)])[:, None]


def system(p: Params) -> System:
    """The body's M, C, K (see the module)."""
    if p.body == CYLINDER:
        one = np.ones((1, 1))
        return System(
            (p.mass + p.added) * one,
            p.stiffness * one,
            p.damping * one,
            np.ones(1),
            1,
            np.empty(0),
            np.empty(0),
            np.empty(0),
        )
    m, w, k = p.slosh()
    springs, dampers = m * w * w, 2.0 * p.screens * m * w
    if p.body == TANK_HELD:
        return System(np.diag(m), np.diag(springs), np.diag(dampers), np.zeros(m.size), 0, m, w, k)
    n = m.size + 1
    rigid = p.tank().liquid_mass - float(m.sum()) if m.size else 0.0
    M = np.diag(np.concatenate([[p.structure_mass + rigid], m]))
    K, C = np.zeros((n, n)), np.zeros((n, n))
    ws = TWO_PI * p.structure_hz
    K[0, 0], C[0, 0] = p.structure_stiffness, 2.0 * p.structure_zeta * p.structure_mass * ws
    for i in range(m.size):
        for X, value in ((K, springs[i]), (C, dampers[i])):
            X[0, 0] += value
            X[0, i + 1] = X[i + 1, 0] = -value
            X[i + 1, i + 1] = value
    b = np.zeros(n)
    b[0] = 1.0
    return System(M, K, C, b, 1, m, w, k)


def wave_heights(p: Params, s: System, q: np.ndarray) -> np.ndarray:
    """Each mode's height at the far wall, a<sub>n</sub> = m<sub>n</sub>k<sub>n</sub>² r<sub>n</sub>/2ρB, r<sub>n</sub>
    its mass's displacement relative to the tank (q a row each sample, or one state)."""
    if s.masses.size == 0:
        return np.zeros(q.shape[:-1] + (MODES,))
    r = q[..., s.slosh :] - (q[..., :1] if s.slosh else 0.0)
    a = r * (s.masses * s.k**2 / (2.0 * WATER * p.breadth))
    return np.concatenate([a, np.zeros(q.shape[:-1] + (MODES - s.masses.size,))], axis=-1)


def surface(p: Params, heights: np.ndarray, points: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """The water's surface across the tank, η(x) = −Σ a<sub>n</sub> cos k<sub>n</sub>x (x from the near wall), from
    the modes' heights at the far wall."""
    x = np.linspace(0.0, p.length, points)
    if p.depth <= 0:
        return x, np.zeros(points)
    k = wavenumber(p.tank(), np.arange(1, 2 * MODES, 2))
    return x, -(np.cos(np.outer(x, k)) @ heights)


@dataclass(frozen=True)
class Ring:
    """A free ring's strongest mode: its natural frequency |s|/2π and damping ratio."""

    natural_hz: float
    zeta: float


@dataclass(frozen=True)
class AddedPoint:
    """The cylinder's ring: its added mass per meter and C_a against R_o/R (∞: open), in its fluid."""

    gap_ratio: float
    fluid: float
    density: float  # the cylinder's
    dry_hz: float  # its spring's, in vacuum
    natural_hz: float
    added: float
    coefficient: float
    key: tuple

    @property
    def density_ratio(self) -> float:
        """ρ<sub>s</sub>/ρ<sub>f</sub>."""
        return self.density / self.fluid

    @property
    def frequency_ratio(self) -> float:
        """The ring's frequency over the dry one."""
        return self.natural_hz / self.dry_hz


@dataclass(frozen=True)
class SloshPoint:
    """The held tank's ring: the slosh frequency at its depth over its length."""

    depth: float
    length: float
    natural_hz: float
    key: tuple

    @property
    def ratio(self) -> float:
        return self.depth / self.length


@dataclass(frozen=True)
class DwellPoint:
    """The structure, driven at f, once steady: its swing over F/k<sub>s</sub>."""

    freq_hz: float
    ratio: float
    key: tuple


class LiveFluid(LiveRun):
    """The cylinder, or the tank, stepped as it runs (see the module)."""

    def __init__(self, params: Params | None = None, excitation: Excitation | None = None, capacity: int = 200_000):
        self.params = params or Params()
        self.excitation = excitation or Excitation()
        self.edits: list[float] = []
        self.changed_at = 0.0
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.clock = StepClock()
        self.drive = SineDrive()
        self.reset()

    # ------------------------------------------------------------- the state
    def reset(self) -> None:
        """Back to t = 0, at rest, its books cleared."""
        self.t = 0.0
        self.system = system(self.params)
        self.z = np.zeros(2 * self.system.n)
        self.drive.phase = 0.0
        self.held: tuple[str, float] | None = None
        self.books = dict.fromkeys(("work", "dissipated", "spring_work", "capture_loss", "carried_off", "refill"), 0.0)
        self.books["released"] = 0.0
        self._last_terms = 0.0  # a live change's named terms (`_carried`), the rest booked as `refill`
        self.clear_run()
        self.clock.reset()
        self._steps: dict[float, FohSteps] = {}

    @property
    def q(self) -> np.ndarray:
        return self.z[: self.system.n]

    @property
    def qdot(self) -> np.ndarray:
        return self.z[self.system.n :]

    @property
    def x(self) -> float:
        """The body's displacement: the cylinder's or the structure's; the far wall's height for a held tank."""
        return float(self.wall) if self.params.body == TANK_HELD else float(self.q[0])

    @property
    def v(self) -> float:
        if self.params.body == TANK_HELD:
            return float(wave_heights(self.params, self.system, self.qdot).sum())
        return float(self.qdot[0])

    @property
    def heights(self) -> np.ndarray:
        """Each mode's height at the far wall now."""
        return wave_heights(self.params, self.system, self.q)

    @property
    def wall(self) -> float:
        return float(self.heights.sum())

    @property
    def force_now(self) -> float:
        e = self.excitation
        return e.force * math.cos(self.drive.phase) if e.mode == DRIVE and self.params.body != TANK_HELD else 0.0

    def stored(self, z: np.ndarray | None = None) -> tuple[float, float]:
        """Kinetic and potential energy (J) in state z (now by default)."""
        z = self.z if z is None else z
        n, s = self.system.n, self.system
        q, qd = z[:n], z[n:]
        return 0.5 * float(qd @ s.M @ qd), 0.5 * float(q @ s.K @ q)

    def _energy(self, z: np.ndarray | None = None) -> float:
        return sum(self.stored(z))

    # ------------------------------------------------------------- what the reader does
    def set_params(self, p: Params) -> None:
        """A live change (see the module); a new body starts again at rest."""
        if p == self.params:
            return
        if p.body != self.params.body:
            self.params = p
            self.reset()
            return
        old, before = self.params, self._energy()
        new = system(p)
        z = self._carried(old, p, new)
        self.params, self.system, self.z = p, new, z
        self._steps = {}
        if self.held is not None:
            self._hold_state()
        self.books["refill"] += self._energy() - before - self._last_terms
        self.mark_change()

    def _carried(self, old: Params, p: Params, new: System) -> np.ndarray:
        """The state on the new system, its terms booked (`_last_terms`, their sum)."""
        s, n = self.system, self.system.n
        q, qd = self.z[:n].copy(), self.z[n:].copy()
        terms = 0.0
        if p.body == CYLINDER:
            M0, M1 = float(s.M[0, 0]), float(new.M[0, 0])
            spring = 0.5 * (p.stiffness - old.stiffness) * q[0] ** 2
            self.books["spring_work"] += spring
            terms += spring
            if M1 > M0:  # captured at rest: momentum kept
                v1 = qd[0] * M0 / M1
                loss = 0.5 * M0 * qd[0] ** 2 - 0.5 * M1 * v1**2
                self.books["capture_loss"] += loss
                terms -= loss
                qd[0] = v1
            elif M1 < M0:  # a piece dropped at its speed
                off = 0.5 * (M0 - M1) * qd[0] ** 2
                self.books["carried_off"] += off
                terms -= off
            self._last_terms = terms
            return np.concatenate([q, qd])
        # a tank: the structure's coordinate as the cylinder's; the sloshing kept by its wave heights
        nn = new.n
        q1, qd1 = np.zeros(nn), np.zeros(nn)
        if p.body == TANK_ON:
            q1[0] = q[0]
            ks0, ks1 = old.structure_stiffness, p.structure_stiffness
            spring = 0.5 * (ks1 - ks0) * q[0] ** 2
            self.books["spring_work"] += spring
            terms += spring
            M0, M1 = float(s.M[0, 0]), float(new.M[0, 0])
            qd1[0] = qd[0] * M0 / M1 if M1 > M0 else qd[0]
            if M1 > M0:
                loss = 0.5 * M0 * qd[0] ** 2 - 0.5 * M1 * qd1[0] ** 2
                self.books["capture_loss"] += loss
                terms -= loss
            elif M1 < M0:
                off = 0.5 * (M0 - M1) * qd[0] ** 2
                self.books["carried_off"] += off
                terms -= off
        if new.masses.size:
            a = wave_heights(old, s, q)[: new.masses.size]
            ad = wave_heights(old, s, qd)[: new.masses.size]
            per = new.masses * new.k**2 / (2.0 * WATER * p.breadth)  # height per relative displacement
            base, based = (q1[0], qd1[0]) if new.slosh else (0.0, 0.0)
            q1[new.slosh :] = base + a / per
            qd1[new.slosh :] = based + ad / per
        self._last_terms = terms
        return np.concatenate([q1, qd1])

    def set_excitation(self, e: Excitation) -> None:
        """Free or driven, its force and frequency: the phase runs on."""
        if e == self.excitation:
            return
        self.excitation = e
        for steps in self._steps.values():
            steps.f_prev = np.array([self.force_now])
        self.mark_change()

    def hold(self, what: str, value: float) -> None:
        """A hand holds the body at x (`"body"`), or the surface at the far wall at η (`"surface"`), all at rest; the
        clock stops (see the module)."""
        before = self._energy()
        self.held = (what, value)
        self._hold_state()
        self.books["released"] += self._energy() - before

    def _hold_state(self) -> None:
        assert self.held is not None, "only while held"
        what, value = self.held
        s, n = self.system, self.system.n
        q = np.zeros(n)
        if what == "body" and self.params.body != TANK_HELD:
            q[:] = value  # the structure at x, its sloshing masses settled with it (the cylinder: q[0])
        elif what == "surface" and s.masses.size:
            base = float(self.q[0]) if s.slosh else 0.0
            q[: s.slosh] = base
            q[s.slosh :] = base
            per = s.masses[0] * s.k[0] ** 2 / (2.0 * WATER * self.params.breadth)
            q[s.slosh] = base + value / per
        self.z = np.concatenate([q, np.zeros(n)])

    def let_go(self) -> None:
        if self.held is None:
            return
        self.held = None
        self.mark_change()

    # ------------------------------------------------------------- stepping
    def step_size(self) -> float:
        fastest = float(np.max(np.abs(np.linalg.eigvals(self.system.A)))) / TWO_PI
        drive = self.excitation.freq_hz if self.excitation.mode == DRIVE else 0.0
        h = min(MAX_STEP, 1.0 / max(STEPS_PER_PERIOD * max(fastest, drive), 1e-9))
        return 2.0 ** math.floor(math.log2(h))

    def _stepper(self, h: float) -> FohSteps:
        steps = self._steps.get(h)
        if steps is None:
            steps = FohSteps(self.system.A, self.system.B, h)
            self._steps = {h: steps}
        steps.state = self.z
        steps.f_prev = np.array([self.force_now])
        return steps

    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held): the number of samples recorded."""
        if self.held is not None:
            return 0
        h = self.step_size()
        n = self.clock.steps(duration, h, MAX_STEPS)
        if n == 0:
            return 0
        e, s = self.excitation, self.system
        f0, z0 = self.force_now, self.z.copy()
        steps = self._stepper(h)  # from the state and the force now, before the phase runs on
        phase = self.drive.run(h, e.freq_hz, n)
        driven = e.mode == DRIVE and self.params.body != TANK_HELD
        f = e.force * np.cos(phase) if driven else np.zeros(n)
        z = steps.run(f[:, None])
        times = self.t + h * np.arange(1, n + 1)
        self.t, self.z = float(times[-1]), z[-1].copy()
        nq = s.n
        q, qd = z[:, :nq], z[:, nq:]
        # the books, by the trapezoid from the state before
        qd_all = np.vstack([z0[None, nq:], qd])
        f_all = np.concatenate([[f0], f])
        power_in = f_all * (qd_all @ s.b)
        power_out = np.einsum("ij,jk,ik->i", qd_all, s.C, qd_all)
        work = self.books["work"] + np.cumsum(0.5 * h * (power_in[1:] + power_in[:-1]))
        dissipated = self.books["dissipated"] + np.cumsum(0.5 * h * (power_out[1:] + power_out[:-1]))
        self.books["work"], self.books["dissipated"] = float(work[-1]), float(dissipated[-1])
        kinetic = 0.5 * np.einsum("ij,jk,ik->i", qd, s.M, qd)
        potential = 0.5 * np.einsum("ij,jk,ik->i", q, s.K, q)
        heights = wave_heights(self.params, s, q)
        wall = heights.sum(axis=1)
        if self.params.body == CYLINDER:
            m_a = self.params.added
            accel = (f - self.params.stiffness * q[:, 0] - self.params.damping * qd[:, 0]) / float(s.M[0, 0])
            fluid = -m_a * accel
            x, v = q[:, 0], qd[:, 0]
        elif self.params.body == TANK_ON:
            fluid = self._walls(q, qd)
            x, v = q[:, 0], qd[:, 0]
        else:
            fluid = self._walls(q, qd)
            x, v = wall, wave_heights(self.params, s, qd).sum(axis=1)
        b = self.books
        cols = np.column_stack(
            [
                x,
                v,
                f,
                fluid,
                wall,
                heights,
                kinetic,
                potential,
                work,
                dissipated,
                np.full((n, 6), [b["spring_work"], b["capture_loss"], b["carried_off"], b["refill"], b["released"], 0]),
            ]
        )
        cols[:, COL["phase"]] = phase
        self.record.extend(times, cols)
        return n

    def _walls(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """The sloshing masses' pull on the tank (N, + along x), a value a sample."""
        s = self.system
        if s.masses.size == 0:
            return np.zeros(len(q))
        base, based = (q[:, :1], qd[:, :1]) if s.slosh else (0.0, 0.0)
        r, rd = q[:, s.slosh :] - base, qd[:, s.slosh :] - based
        springs, dampers = s.masses * s.omegas**2, 2.0 * self.params.screens * s.masses * s.omegas
        return r @ springs + rd @ dampers

    def walls_now(self) -> float:
        return float(self._walls(self.q[None, :], self.qdot[None, :])[0])


# ------------------------------------------------------------------ what's measured


def _key(live: LiveFluid) -> tuple:
    """What a point depends on: the body's own settings (the drive's for a dwell)."""
    p = live.params
    if p.body == CYLINDER:
        return (p.body, p.radius, p.density, p.stiffness, p.damping)
    if p.body == TANK_HELD:
        return (p.body, p.breadth, p.screens)
    return (p.body, p.length, p.depth, p.breadth, p.screens, p.structure_mass, p.structure_hz, p.structure_zeta)


def ring(live: LiveFluid) -> Ring | None:
    """The free ring since the last change: its strongest mode (see the module), or None (driven, held, or under
    four periods)."""
    if live.held is not None or (live.excitation.mode == DRIVE and live.params.body != TANK_HELD):
        return None
    t, y = live.since_change()
    x = y[:, COL["x"]] if y.size else np.zeros(0)
    if x.size < 16 or not np.any(x):
        return None
    signs = np.signbit(x)
    if np.count_nonzero(signs[1:] != signs[:-1]) < RING_CROSSINGS:
        return None
    every = max(1, x.size // RING_POINTS)
    xs = x[::every]
    poles, amps = pencil_poles(xs.astype(complex), float(t[every] - t[0]) if t.size > every else 1.0)
    up = poles.imag > 0
    if not up.any():
        return None
    s = poles[up][int(np.argmax(amps[up]))]
    wn = abs(s)
    return Ring(wn / TWO_PI, -s.real / wn)


def added_point(live: LiveFluid) -> AddedPoint | None:
    """The cylinder's ring as its added mass (see the module), or None."""
    p = live.params
    r = ring(live) if p.body == CYLINDER else None
    if r is None:
        return None
    added = p.stiffness / (TWO_PI * r.natural_hz) ** 2 - p.mass
    coefficient = added / (p.fluid * math.pi * p.radius**2)
    return AddedPoint(p.gap_ratio, p.fluid, p.density, p.dry_hz, r.natural_hz, added, coefficient, _key(live))


def slosh_point(live: LiveFluid) -> SloshPoint | None:
    """The held tank's ring as its slosh frequency, or None."""
    p = live.params
    r = ring(live) if p.body == TANK_HELD and p.depth > 0 else None
    return None if r is None else SloshPoint(p.depth, p.length, r.natural_hz, _key(live))


def dwell(live: LiveFluid) -> DwellPoint | None:
    """The structure, driven and steady (see the module), or None."""
    p, e = live.params, live.excitation
    if p.body != TANK_ON or e.mode != DRIVE or e.force == 0 or live.held is not None:
        return None
    _, y = live.since_change()
    if len(y) < 2:
        return None
    phase, x = y[:, COL["phase"]], y[:, COL["x"]]
    if phase[-1] - phase[0] < 2 * PERIODS * TWO_PI:
        return None
    end = phase[-1]
    now_at = phase > end - PERIODS * TWO_PI
    before_at = (phase > end - 2 * PERIODS * TWO_PI) & ~now_at
    (X_now,), (rest,) = phasors_on(phase[now_at], x[now_at, None])
    (X_before,), _ = phasors_on(phase[before_at], x[before_at, None])
    a_now = abs(X_now)
    if a_now == 0 or abs(X_now - X_before) > TOLERANCE * a_now:
        return None
    if rest > CLEAN * a_now:  # the structure's own ring not yet died away
        return None
    return DwellPoint(e.freq_hz, a_now * p.structure_stiffness / e.force, _key(live))


# ------------------------------------------------------------------ the free body


def free_body(live: LiveFluid, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the cylinder, or on the structure with its tank, or on the held tank, now (each row kept, at
    zero when it doesn't act); held, the hand's holds it still."""
    p, x, v = live.params, live.x, live.v
    if p.body == CYLINDER:
        f = live.force_now
        spring, damper = -p.stiffness * x, -p.damping * v
        accel = 0.0 if live.held is not None else (f + spring + damper) / (p.mass + p.added)
        arrows = [
            arrow("spring", "kx", spring, "energy.potential"),
            arrow("damper", "cẋ", damper, "energy.dissipated"),
            arrow("fluid", "m<sub>a</sub>ẍ", -p.added * accel, "energy.added", short="fluid"),
            arrow("drive", "f", f, "force"),
        ]
        symbol = "mẍ"
    elif p.body == TANK_ON:
        ks = p.structure_stiffness
        cs = 2.0 * p.structure_zeta * p.structure_mass * TWO_PI * p.structure_hz
        arrows = [
            arrow("spring", "k<sub>s</sub>x", -ks * x, "energy.potential", short="spring"),
            arrow("damper", "c<sub>s</sub>ẋ", -cs * v, "energy.dissipated", short="damper"),
            arrow("water", "sloshing", live.walls_now(), "energy.added"),
            arrow("drive", "f", live.force_now, "force"),
        ]
        symbol = "(M + m₀)ẍ"
    else:
        arrows = [arrow("water", "sloshing", live.walls_now(), "energy.added")]
        arrows.append(arrow("hold", "holding it", -arrows[0].value, "muted"))
        symbol = "net"
    if live.held is not None and p.body != TANK_HELD:
        arrows.append(arrow("hand", "hand", -math.fsum(a.value for a in arrows), "muted"))
    net = arrow("net", symbol, math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    s = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, s)


# ------------------------------------------------------------------ the books


def energy_view(t: np.ndarray, y: np.ndarray) -> EnergyView | None:
    """The energy balance over the record `(t, y)` and the ledger at its end, or None if empty."""
    if t.size == 0:
        return None
    c = COL
    stored = y[:, c["kinetic"]] + y[:, c["potential"]]
    put_in = y[:, c["work"]] + y[:, c["released"]]
    taken_out = y[:, c["dissipated"]]
    changes = y[:, c["spring_work"]] - y[:, c["capture_loss"]] - y[:, c["carried_off"]] + y[:, c["refill"]]
    end = y[-1]
    rows = (
        EnergyRow("Put in by the drive", float(end[c["work"]]), "force"),
        EnergyRow("Put in by your hand", float(end[c["released"]]), "muted"),
        EnergyRow("Changing the spring", float(end[c["spring_work"]]), "energy.potential"),
        EnergyRow("Lost capturing mass", -float(end[c["capture_loss"]]), "energy.added"),
        EnergyRow("Carried off by mass", -float(end[c["carried_off"]]), "energy.added"),
        EnergyRow("Refilling the tank", float(end[c["refill"]]), "energy.added"),
        EnergyRow("Taken out by the dampers", -float(end[c["dissipated"]]), "energy.dissipated"),
        EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
    )
    return balance(
        t,
        stored,
        put_in,
        taken_out,
        changes,
        rows,
        "what was put in, less what was taken out, with the changes' own terms",
    )
