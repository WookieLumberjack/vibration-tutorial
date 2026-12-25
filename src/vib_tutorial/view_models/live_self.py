"""Self-excited vibration live (#478): a block on a moving belt, a square section in wind, a cylinder in a current
and a wing section, each running from a steady source of energy, stepped as it runs and changed as it runs.

Fluid–structure's cylinder on a spring, now in a flow that feeds it. One switch, `body`, picks what runs:

- `BELT`: a block on a spring and a damper, riding a belt at V whose friction falls as the sliding speed grows
  (`core/self_excited.Belt`): rest, steady sliding, is unstable below an onset speed, and the swing grows until the
  block sticks to the belt and slips back: stick-slip.
- `GALLOP`: a square section of side D on a spring across a wind U, its force quasi-steady (Parkinson and Smith's
  polynomial, `core/self_excited.force_coefficient`): unstable above Den Hartog's onset U_g, the swing settling where
  the wind's work over a cycle meets the damper's, with two stable swings over a band of speeds.
- `VIV`: a cylinder of diameter D on a spring in a current U, its added mass carried (Fluid–structure's), coupled
  to Facchinetti's wake oscillator (`core/self_excited.Viv`): the wake sheds at St U/D, until near the cylinder's own
  frequency the cylinder takes it over: lock-in.
- `WING`: a typical section in plunge h and pitch θ in steady lift (`core/self_excited.Flutter`), its pitch spring
  hardening, k_θ(θ + κθ³): the lift's stiffness pulls the two modes' frequencies together as the airspeed grows,
  and where they meet one's damping crosses zero, flutter; the hardening spring holds it to a limit cycle.

Each is stepped by RK4 (`core/ode.rk4_step_floats`), 80 steps a period of its fastest motion (at most 1/256 s),
its books (the source's work, the damper's) as extra components of the state so they get the same weights. The
belt's friction jumps where the block sticks: a step that crosses zero slip is split there, and the block sticks
if the static friction can hold it, the spring's pull then carried by the belt until it can't.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_params(p)`: a box or a grip changed m, k, c or the speed (the belt's, the wind's, the current's, the
  airspeed), or a body's own (the friction, the section, x_cg), a live change by `Simulator.set_system`'s rules:
  positions kept; a heavier body captures its extra at rest (momentum kept, `capture_loss`), a lighter one drops a
  piece at its speed (`carried_off`); a stiffer spring stores ½Δk x² more (`spring_work`). A speed change keeps
  the state: the source changes, nothing jumps. Switching `body` starts again at rest.
- `hold(x)` then `let_go()`: a hand holds the body (the block, the section, the cylinder, the wing's plunge) still
  at x, the clock stopped, and what it puts in is `released`. Let go, it runs on: a tap, or a pluck onto a large
  swing.
- `advance(duration)`: step on (nothing while held), the samples into `record`. It's a `stepping.Stepper`.

What's measured (each lands a point the page keeps):

- `onset_point(live)`: tapped from rest (let go within `TAP_LIMIT` of it), the ring's poles by the matrix pencil
  (`live_rotor.pencil_poles`) over its first `RING_CROSSINGS` crossings, cut where it has grown `LINEAR` times its
  start or stuck: each mode's frequency and ζ, negative growing, against the speed. The wing's two modes both.
- `amplitude_point(live)`: once the swing is steady (its last `WINDOW` cycles, upward crossings of the velocity, as
  large and as long as the `WINDOW` before, within `TOLERANCE`), or has died to `REST` of its scale: its amplitude
  (half the peak to peak; 0 once at rest) and frequency against the speed. A cylinder in a current never rests:
  its steady frequency over f_n is its point on the lock-in plot too.
- `free_body(live)`: the forces on the body now (the spring's, the damper's, the source's: the belt's friction,
  the wind's, the wake's lift and the water's damping, the wing's lift), a hand's while held; the cylinder's net
  is (m + m_a)ÿ, the water it carries moving with it.
- `energy_view(t, y)`: the books: stored against what the source and the hand put in, the damper took out, and the
  live changes' own terms.

The record (`COLUMNS`) keeps the body's x and v (the block's, the section's, the cylinder's, the wing's plunge),
its second coordinate and rate (the wake's q and q̇, the wing's θ and θ̇), the source's force, whether the block
sticks, the energies and the ledger.

Working on it: Qt-free (the package's docstring); `tests/test_live_self.py` checks each point against the
closed forms (the belt's and the section's ζ and onset, the wing's poles, the averaged galloping amplitude, the
old sweep's lock-in), the live changes' rules and the books closing.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core.added_mass import AIR, WATER
from ..core.model import change_masses
from ..core.ode import rk4_step_floats
from ..core.self_excited import TWO_PI, Belt, Flutter, force_coefficient
from ..core.stepping import StepClock
from .free_body import ArrowScale, FreeBody, arrow
from .live_rotor import pencil_poles
from .live_run import EnergyRow, EnergyView, LiveRun, balance
from .record import SampleBuffer

BELT, GALLOP, VIV, WING = "belt", "gallop", "viv", "wing"
BODIES = (BELT, GALLOP, VIV, WING)
FLUIDS = (WATER, AIR)
AIR_DENSITY = 1.225  # kg/m³: the wind's and the airspeed's
STEPS_PER_PERIOD = 80
MAX_STEP = 1.0 / 256  # s
MAX_STEPS = 20_000  # in one advance
RING_CROSSINGS = 9  # zero crossings of a tap's ring before it lands: four periods
RING_POINTS = 400  # the ring resampled to at most this many points for the pencil
LINEAR = 20.0  # a tap's ring is fitted until it has grown this many times its start
TAP_LIMIT = 0.05  # a tap's start, as a share of the body's scale (`scale`), is small enough to be linear
OSCILLATES = 1e-9  # a pole oscillates if its imaginary part is past this share of its size
WINDOW = 3  # cycles in each of the two estimates a steady swing compares
TOLERANCE = 0.002  # their relative difference that counts as steady
REST = 1e-3  # a swing this share of its scale has died: at rest
WAKE_START = 2.0  # the wake oscillator's q at rest (Facchinetti's start)


@dataclass(frozen=True)
class Params:
    """What runs and its numbers, SI (per meter of span for the sections). `stiffness` and `damping` are the
    plunge spring's and damper's for the wing; its pitch's are `pitch_stiffness` (N·m/rad), `pitch_damping`."""

    body: str = BELT
    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 0.5
    speed: float = 0.1  # the belt's, the wind's, the current's or the airspeed (m/s)
    static: float = 0.4  # the belt's μ_s
    kinetic: float = 0.25  # μ_k
    stribeck: float = 0.05  # v_s (m/s)
    side: float = 0.1  # the square section's D (m)
    diameter: float = 0.05  # the cylinder's D (m)
    fluid: float = WATER  # what the cylinder is in (kg/m³)
    semichord: float = 0.15  # the wing's b (m)
    x_cg: float = 0.2  # the wing's center of mass behind its elastic axis (semichords)
    radius: float = 0.5  # its radius of gyration (semichords)
    e: float = 0.3  # its elastic axis behind the quarter chord (semichords)
    pitch_stiffness: float = 79.94
    pitch_damping: float = 0.0424
    hardening: float = 10.0  # κ (1/rad²): the pitch spring's k_θ(θ + κθ³)

    # ------------------------------------------------------------- the bodies
    def belt(self) -> Belt:
        return Belt(self.mass, self.stiffness, self.damping, self.speed, self.static, self.kinetic, self.stribeck)

    @property
    def added_mass(self) -> float:
        """The cylinder's, ρπD²/4 (Fluid–structure's C_a = 1); none for the others."""
        return self.fluid * math.pi * self.diameter**2 / 4 if self.body == VIV else 0.0

    @property
    def moving_mass(self) -> float:
        return self.mass + self.added_mass

    @property
    def inertia(self) -> float:
        """The wing's moment of inertia about its elastic axis, m(rb)² (kg·m²/m)."""
        return self.mass * (self.radius * self.semichord) ** 2

    @property
    def unbalance(self) -> float:
        """The wing's static moment S = m x_cg b (kg·m/m)."""
        return self.mass * self.x_cg * self.semichord

    @property
    def natural_hz(self) -> float:
        """The body's own frequency (still, with its added mass; the wing's plunge alone)."""
        return math.sqrt(self.stiffness / self.moving_mass) / TWO_PI

    @property
    def pitch_hz(self) -> float:
        return math.sqrt(self.pitch_stiffness / self.inertia) / TWO_PI

    @property
    def zeta(self) -> float:
        """The structure's own damping ratio, c/2√(k m) (the wing's plunge)."""
        return self.damping / (2 * math.sqrt(self.stiffness * self.moving_mass))

    def flutter(self) -> Flutter:
        """`core/self_excited.Flutter` for the wing: its linear part (the hardening is a large swing's)."""
        return Flutter(
            self.semichord,
            self.mass,
            self.x_cg,
            self.radius,
            self.e,
            self.natural_hz,
            self.pitch_hz,
            self.zeta,
            AIR_DENSITY,
            pitch_zeta=self.pitch_damping / (2 * math.sqrt(self.pitch_stiffness * self.inertia)),
        )

    @property
    def shedding_hz(self) -> float:
        """The cylinder's wake's own frequency, St U/D (St = 0.2)."""
        return STROUHAL * self.speed / self.diameter

    @property
    def reduced(self) -> float:
        """U / f_n D: the current's reduced velocity."""
        return self.speed / (self.natural_hz * self.diameter)

    @property
    def scale(self) -> float:
        """A swing's size to judge a tap and rest by (m): the block's 1 mm; a section's D; the wing's semichord."""
        return {BELT: 1e-3, GALLOP: self.side, VIV: self.diameter, WING: self.semichord}[self.body]

    @property
    def fastest_hz(self) -> float:
        f = self.natural_hz
        if self.body == WING:
            f = max(f, self.pitch_hz) * 2  # the hardening spring stiffens a large swing
        if self.body == VIV:
            f = max(f, self.shedding_hz)
        return f

    @property
    def rest(self) -> float:
        """Where the body rests: the block in steady sliding at Nμ(V)/k, the others at 0."""
        return self.belt().rest if self.body == BELT else 0.0


STROUHAL = 0.2
WAKE_EPS, WAKE_A, WAKE_GAMMA, WAKE_LIFT = 0.3, 12.0, 0.8, 0.3  # Facchinetti's ε, A, γ and C_L0

DEFAULTS = {
    BELT: Params(),
    GALLOP: Params(GALLOP, 5.0, 5.0 * (TWO_PI * 2.0) ** 2, 2 * 0.005 * 5.0 * TWO_PI * 2.0, 6.0),
    VIV: Params(
        VIV,
        20.0,
        (20.0 + WATER * math.pi * 0.05**2 / 4) * TWO_PI**2,
        2 * 0.005 * (20.0 + WATER * math.pi * 0.05**2 / 4) * TWO_PI,
        0.25,
    ),
    WING: Params(
        WING,
        10.0,
        10.0 * (TWO_PI * 3.0) ** 2,
        2 * 0.01 * math.sqrt(10.0 * (TWO_PI * 3.0) ** 2 * 10.0),
        15.0,
    ),
}


def defaults(body: str) -> Params:
    """A body's numbers as the page first shows them."""
    return DEFAULTS[body]


# ------------------------------------------------------------------ the equations, a body at a time
# Each takes the state as floats and gives its rate: the coordinates' and the books' (the source's power on the
# body, the damper's power taken out), the books last.

Rhs = Callable[[Sequence[float]], tuple[float, ...]]


def _belt_rhs(p: Params, sign: float) -> Rhs:
    """The block sliding, the belt's friction along `sign` (the slip's, fixed over the step: a step that crosses
    zero slip is split there)."""
    belt = p.belt()
    m, k, c, V, N = p.mass, p.stiffness, p.damping, p.speed, belt.normal

    def f(z: Sequence[float]) -> tuple[float, ...]:
        x, v = z[0], z[1]
        F = sign * N * belt.mu(V - v)
        return v, (F - k * x - c * v) / m, F * v, c * v * v

    return f


def _wind_force(p: Params, v: float) -> float:
    """The wind's force on the square section moving at v across it (N/m): ½ρU²D C(α), α = −v/U, against."""
    U = max(p.speed, 1e-9)
    return -0.5 * AIR_DENSITY * U * U * p.side * force_coefficient(-v / U)


def _gallop_rhs(p: Params) -> Rhs:
    m, k, c = p.mass, p.stiffness, p.damping

    def f(z: Sequence[float]) -> tuple[float, ...]:
        y, v = z[0], z[1]
        F = _wind_force(p, v)
        return v, (F - k * y - c * v) / m, F * v, c * v * v

    return f


def _wake(p: Params) -> tuple[float, float, float]:
    """The wake's numbers now: the lift per unit q (N/m), its fluid damping (N·s/m) and Ω_f (rad/s)."""
    U, D = p.speed, p.diameter
    wf = TWO_PI * STROUHAL * U / D
    lift = 0.25 * p.fluid * U * U * D * WAKE_LIFT
    return lift, WAKE_GAMMA * wf * p.fluid * D * D, wf


def _viv_rhs(p: Params) -> Rhs:
    mt, k, c, D = p.moving_mass, p.stiffness, p.damping, p.diameter
    lift, fluid_damping, wf = _wake(p)
    r = c + fluid_damping

    def f(z: Sequence[float]) -> tuple[float, ...]:
        y, v, q, w = z[0], z[1], z[2], z[3]
        L = lift * q
        acc = (L - r * v - k * y) / mt
        dw = WAKE_A / D * acc - WAKE_EPS * wf * (q * q - 1) * w - wf * wf * q
        return v, acc, w, dw, L * v, r * v * v

    return f


def _wing_lift(p: Params, theta: float) -> float:
    """The steady lift ½ρU²(2b)2πθ (N/m), up."""
    return 0.5 * AIR_DENSITY * p.speed**2 * 2 * p.semichord * TWO_PI * theta


def _wing_rhs(p: Params) -> Rhs:
    m, S, I = p.mass, p.unbalance, p.inertia
    kh, ch, kt, ct, kappa = p.stiffness, p.damping, p.pitch_stiffness, p.pitch_damping, p.hardening
    arm = p.e * p.semichord
    det = m * I - S * S

    def f(z: Sequence[float]) -> tuple[float, ...]:
        h, hd, th, thd = z[0], z[1], z[2], z[3]
        L = _wing_lift(p, th)
        # m ḧ + S θ̈ = −k_h h − c_h ḣ − L;  S ḧ + I θ̈ = −k_θ(θ + κθ³) − c_θ θ̇ + L·arm (h down, θ nose up)
        fh = -kh * h - ch * hd - L
        ft = -kt * (th + kappa * th**3) - ct * thd + L * arm
        hdd = (I * fh - S * ft) / det
        tdd = (m * ft - S * fh) / det
        return hd, hdd, thd, tdd, -L * hd + L * arm * thd, ch * hd * hd + ct * thd * thd

    return f


def potential(p: Params, x: float, a: float) -> float:
    """The springs' energy (J/m): ½kx², and the wing's pitch ½k_θθ² + ¼k_θκθ⁴."""
    out = 0.5 * p.stiffness * x * x
    if p.body == WING:
        out += p.pitch_stiffness * (0.5 * a * a + 0.25 * p.hardening * a**4)
    return out


def kinetic(p: Params, v: float, w: float) -> float:
    """The moving masses' energy (J/m): ½(m + m_a)v², the wing's ½(mḣ² + 2Sḣθ̇ + Iθ̇²)."""
    if p.body == WING:
        return 0.5 * (p.mass * v * v + 2 * p.unbalance * v * w + p.inertia * w * w)
    return 0.5 * p.moving_mass * v * v


COLUMNS = (
    "x",
    "v",
    "a",  # the wake's q, the wing's θ
    "w",  # their rates
    "source",  # the source's force on the body (N/m): friction, wind, the wake's lift, the wing's lift (down +)
    "stuck",
    "kinetic",
    "potential",
    "fed",  # the source's work on the body
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "released",
    "start",  # what it held at rest at the start: the block's spring, stretched by the belt before t = 0
)
COL = {name: i for i, name in enumerate(COLUMNS)}


class LiveSelf(LiveRun):
    """One self-excited body, stepped live and changed as it runs (see the module)."""

    def __init__(self, params: Params | None = None, capacity: int = 200_000) -> None:
        self.params = params or Params()
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.edits: list[float] = []
        self.clock = StepClock()
        self.reset()

    # ------------------------------------------------------------- the state
    @property
    def x(self) -> float:
        return self.z[0]

    @property
    def v(self) -> float:
        return self.z[1]

    @property
    def a(self) -> float:
        return self.z[2]

    @property
    def w(self) -> float:
        return self.z[3]

    def stored(self) -> float:
        return kinetic(self.params, self.v, self.w) + potential(self.params, self.x, self.a)

    def step_size(self) -> float:
        return min(MAX_STEP, 1.0 / (STEPS_PER_PERIOD * self.params.fastest_hz))

    def source_force(self) -> float:
        """The source's force on the body now (N/m): the friction holding a stuck block is what the spring and
        damper need."""
        p, v = self.params, self.v
        if p.body == BELT:
            if self.stuck:
                return p.stiffness * self.x + p.damping * v
            return p.belt().friction(p.speed - v)
        if p.body == GALLOP:
            return _wind_force(p, v)
        if p.body == VIV:
            return _wake(p)[0] * self.a
        return -_wing_lift(p, self.a)

    # ------------------------------------------------------------- what the reader does
    def reset(self) -> None:
        """Back to t = 0 at rest (the block sliding steadily, the wake shedding), the record cleared."""
        p = self.params
        self.t = 0.0
        self.z = [p.rest, 0.0, WAKE_START if p.body == VIV else 0.0, 0.0]
        self.stuck = False
        self.clear_run()
        self.clock.reset()
        self.held: float | None = None
        self.fed = self.dissipated = 0.0
        self.spring_work = self.capture_loss = self.carried_off = self.released = 0.0
        self.start = self.stored()
        self.tapped_from = 0.0  # how far from rest the last let-go was (m)

    def set_params(self, params: Params) -> None:
        """A live change (see the module); a new body starts again at rest."""
        if params == self.params:
            return
        old = self.params
        self.params = params
        if params.body != old.body:
            self.reset()
            return
        x, a = self.x, self.a
        if params.body == WING:
            M0 = np.array([[old.mass, old.unbalance], [old.unbalance, old.inertia]])
            M1 = np.array([[params.mass, params.unbalance], [params.unbalance, params.inertia]])
            rates = np.array([self.v, self.w])
            before = kinetic(old, *rates)
            if params.mass >= old.mass:  # captured at rest: the momenta kept
                rates = np.linalg.solve(M1, M0 @ rates)
                self.capture_loss += before - kinetic(params, *rates)
            else:  # a piece dropped at its speed
                self.carried_off += before - kinetic(params, *rates)
            self.z[1], self.z[3] = float(rates[0]), float(rates[1])
        else:
            change = change_masses(np.array([old.moving_mass]), np.array([params.moving_mass]), np.array([self.v]))
            self.capture_loss += change.capture_loss
            self.carried_off += change.carried_off
            self.z[1] = float(change.rates[0])
        self.spring_work += potential(params, x, a) - potential(old, x, a)
        if self.stuck and abs(params.stiffness * x + params.damping * self.v) > params.belt().normal * params.static:
            self.stuck = False
        if self.stuck:  # stuck, it rides the belt at its new speed: the belt's friction brings it there
            before = kinetic(params, self.z[1], 0.0)
            self.z[1] = params.speed
            self.fed += kinetic(params, self.z[1], 0.0) - before
        self.mark_change()

    def hold(self, x: float) -> None:
        """A hand holds the body still at x (the wing's plunge, its pitch let back to 0): what it puts in, or takes
        out, is booked as `released`."""
        before = self.stored()
        self.held = x
        self.z[0], self.z[1] = x, 0.0
        if self.params.body == WING:
            self.z[2] = self.z[3] = 0.0
        self.stuck = False
        self.released += self.stored() - before

    def let_go(self) -> None:
        if self.held is None:
            return
        self.tapped_from = abs(self.held - self.params.rest)
        self.held = None
        self.mark_change()

    # ------------------------------------------------------------- stepping
    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held): the number of samples recorded."""
        if self.held is not None or duration <= 0:
            return 0
        h = self.step_size()
        steps = self.clock.steps(duration, h, MAX_STEPS)
        if steps == 0:
            return 0
        p = self.params
        rows = np.empty((steps, len(COLUMNS)))
        t = self.t + h * np.arange(1, steps + 1)
        rhs = {GALLOP: _gallop_rhs, VIV: _viv_rhs, WING: _wing_rhs}.get(p.body)
        rhs_p = rhs(p) if rhs is not None else None
        for i in range(steps):
            if p.body == BELT:
                self._belt_step(h)
            else:
                assert rhs_p is not None, "every body but the belt has one"
                self._step(rhs_p, h)
            z = self.z
            rows[i, COL["x"]], rows[i, COL["v"]], rows[i, COL["a"]], rows[i, COL["w"]] = z[0], z[1], z[2], z[3]
            rows[i, COL["source"]] = self.source_force()
            rows[i, COL["stuck"]] = float(self.stuck)
            rows[i, COL["kinetic"]] = kinetic(p, z[1], z[3])
            rows[i, COL["potential"]] = potential(p, z[0], z[2])
            rows[i, COL["fed"]] = self.fed
            rows[i, COL["dissipated"]] = self.dissipated
        rows[:, COL["spring_work"]] = self.spring_work
        rows[:, COL["capture_loss"]] = self.capture_loss
        rows[:, COL["carried_off"]] = self.carried_off
        rows[:, COL["released"]] = self.released
        rows[:, COL["start"]] = self.start
        self.t = float(t[-1])
        self.record.extend(t, rows)
        return steps

    def _step(self, f: Rhs, h: float) -> None:
        """One RK4 step of a smooth body, its books with it."""
        body = self.params.body
        if body == GALLOP:
            y = rk4_step_floats(f, (self.z[0], self.z[1], self.fed, self.dissipated), h)
            self.z[0], self.z[1], self.fed, self.dissipated = y
        else:
            y = rk4_step_floats(f, (*self.z, self.fed, self.dissipated), h)
            self.z = list(y[:4])
            self.fed, self.dissipated = y[4], y[5]

    def _belt_step(self, h: float) -> None:
        """One step of the block: stuck, it rides the belt while the static friction can hold it; sliding, an RK4
        step, split where the slip crosses zero (and stuck from there if it can hold)."""
        p = self.params
        V, k, c = p.speed, p.stiffness, p.damping
        hold = p.belt().normal * p.static
        left = h
        for _ in range(8):  # a step holds a stick or a slip or two, rarely more
            if left <= 0:
                return
            if self.stuck:
                x0 = self.z[0]
                need0 = k * x0 + c * V
                if abs(need0) > hold:
                    self.stuck = False
                    continue
                x1 = x0 + V * left
                need1 = k * x1 + c * V
                if abs(need1) > hold:  # breaks free within the step: ride to there
                    reach = (math.copysign(hold, need1) - c * V) / k
                    dt = (reach - x0) / V if V else left
                    dt = min(max(dt, 0.0), left)
                    x1 = x0 + V * dt
                    self._ride(x0, x1, dt)
                    left -= dt
                    self.stuck = False
                    continue
                self._ride(x0, x1, left)
                return
            slip0 = V - self.z[1]
            if slip0 == 0.0:  # just let go of the belt: the spring's pull decides the way it slips
                sign = 1.0 if k * self.z[0] + c * V > 0 else -1.0
            else:
                sign = math.copysign(1.0, slip0)
            f = _belt_rhs(p, sign)
            start = (self.z[0], self.z[1], self.fed, self.dissipated)
            y = rk4_step_floats(f, start, left)
            slip1 = V - y[1]
            if slip1 * sign > 0:
                self.z[0], self.z[1], self.fed, self.dissipated = y
                return
            # crossed zero slip: step to where it does (secant on the step's length), and stick if it can hold
            lo, s_lo, hi, s_hi = 0.0, slip0, left, slip1
            dt = left
            for _ in range(4):
                dt = lo + (hi - lo) * s_lo / (s_lo - s_hi) if s_lo != s_hi else hi
                y = rk4_step_floats(f, start, dt)
                s_mid = V - y[1]
                if s_mid * sign > 0:
                    lo, s_lo = dt, s_mid
                else:
                    hi, s_hi = dt, s_mid
            self.z[0], self.fed, self.dissipated = y[0], y[2], y[3]
            self.z[1] = V
            left -= dt
            if abs(k * self.z[0] + c * V) <= hold:
                self.stuck = True

    def _ride(self, x0: float, x1: float, dt: float) -> None:
        """Stuck to the belt from x0 to x1 over dt: the friction does what the spring and damper need."""
        p = self.params
        V, k, c = p.speed, p.stiffness, p.damping
        self.z[0], self.z[1] = x1, V
        self.fed += (0.5 * k * (x0 + x1) + c * V) * V * dt
        self.dissipated += c * V * V * dt


# ------------------------------------------------------------------ what the page shows from the run


def _key(p: Params) -> Params:
    """The system a point is measured on: its numbers but the speed."""
    return dataclasses.replace(p, speed=0.0)


@dataclass(frozen=True)
class OnsetPoint:
    """A tap's ring at this speed: each mode's frequency (Hz) and ζ (negative: growing)."""

    speed: float
    freq_hz: tuple[float, ...]
    zeta: tuple[float, ...]
    key: Params


def onset_point(live: LiveSelf) -> OnsetPoint | None:
    """The tap's ring as its modes (see the module), or None: held, not tapped from rest, a cylinder in a current
    (its wake never rests), or under four periods."""
    p = live.params
    if live.held is not None or p.body == VIV or live.tapped_from > TAP_LIMIT * p.scale:
        return None
    t, y = live.since_change()
    if t.size < 16:
        return None
    d = y[:, COL["x"]] - p.rest
    if p.body == WING:
        d = d / p.semichord + y[:, COL["a"]]  # both modes in one signal
    start = float(np.abs(d[: max(1, d.size // 50)]).max())
    if start == 0:
        return None
    big = np.flatnonzero((np.abs(d) > LINEAR * start) | (y[:, COL["stuck"]] > 0))
    if big.size:
        d, t = d[: big[0]], t[: big[0]]
    signs = np.signbit(d)
    crossings = int(np.count_nonzero(signs[1:] != signs[:-1]))
    if crossings < RING_CROSSINGS:
        if not big.size or crossings < 4:  # grown out of its linear range: fit what there is, if two periods
            return None
    every = max(1, d.size // RING_POINTS)
    ds = d[::every]
    if ds.size < 16:
        return None
    poles, amps = pencil_poles(ds.astype(complex), float(t[every] - t[0]))
    up = poles.imag > OSCILLATES * np.abs(poles)  # a real pole's imaginary part is rounding, of either sign
    if not up.any():
        return None
    poles, amps = poles[up], amps[up]
    keep = 2 if p.body == WING else 1
    order = np.argsort(-amps)[:keep]
    chosen = sorted(poles[order], key=lambda s: abs(s))
    return OnsetPoint(
        p.speed,
        tuple(abs(s) / TWO_PI for s in chosen),
        tuple(-s.real / abs(s) for s in chosen),
        _key(p),
    )


@dataclass(frozen=True)
class Cycle:
    """A swing's cycle, from one upward crossing of the velocity to the next."""

    t: float
    period: float
    amplitude: float  # half its peak to peak (m)


def cycles(live: LiveSelf) -> list[Cycle]:
    """The cycles since the last change."""
    t, y = live.since_change()
    if t.size < 3:
        return []
    v = y[:, COL["v"]]
    x = y[:, COL["x"]]
    up = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    if up.size < 2:
        return []
    at = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    return [
        Cycle(float(at[j + 1]), float(at[j + 1] - at[j]), 0.5 * float(x[i:k].max() - x[i:k].min()))
        for j, (i, k) in enumerate(itertools.pairwise(up))
    ]


@dataclass(frozen=True)
class AmplitudePoint:
    """A steady swing at this speed: its amplitude (m; 0 at rest) and frequency (Hz; NaN at rest)."""

    speed: float
    amplitude: float
    freq_hz: float
    key: Params

    def ratio(self, p: Params) -> float:
        """The frequency over the body's own (the lock-in plot's)."""
        return self.freq_hz / p.natural_hz


def amplitude_point(live: LiveSelf) -> AmplitudePoint | None:
    """The swing's point once it's steady, or at rest (see the module), or None."""
    p = live.params
    if live.held is not None:
        return None
    t, y = live.since_change()
    if t.size and p.body != VIV and t[-1] - live.changed_at > 2 / p.natural_hz:
        tail = t > t[-1] - 2 / p.natural_hz  # the last two periods
        if float(np.abs(y[tail, COL["x"]] - p.rest).max()) < REST * p.scale and not y[tail, COL["stuck"]].any():
            return AmplitudePoint(p.speed, 0.0, math.nan, _key(p))
    found = cycles(live)[1:]  # the first straddles the change
    if len(found) < 2 * WINDOW:
        return None
    amps = np.array([c.amplitude for c in found[-2 * WINDOW :]])
    periods = np.array([c.period for c in found[-2 * WINDOW :]])
    before, now = amps[:WINDOW].mean(), amps[WINDOW:].mean()
    if abs(now - before) > TOLERANCE * now:
        return None
    if abs(periods[:WINDOW].mean() - periods[WINDOW:].mean()) > TOLERANCE * periods[WINDOW:].mean():
        return None
    return AmplitudePoint(p.speed, float(now), float(1.0 / periods[WINDOW:].mean()), _key(p))


class Landed:
    """The points landed so far, a point replacing one on the same system at the same speed within `SAME` of its
    amplitude (so both of galloping's swings at a speed are kept)."""

    SAME = 0.15

    def __init__(self) -> None:
        self.onsets: list[OnsetPoint] = []
        self.amplitudes: list[AmplitudePoint] = []

    def land_onset(self, point: OnsetPoint) -> None:
        self.onsets = [o for o in self.onsets if not (o.key == point.key and o.speed == point.speed)]
        self.onsets.append(point)

    def land_amplitude(self, point: AmplitudePoint) -> None:
        a = point.amplitude
        self.amplitudes = [
            q
            for q in self.amplitudes
            if not (q.key == point.key and q.speed == point.speed and abs(q.amplitude - a) <= self.SAME * max(a, 1e-12))
        ]
        self.amplitudes.append(point)

    def clear(self) -> None:
        self.onsets, self.amplitudes = [], []


# ------------------------------------------------------------------ the forces and the books


def free_body(live: LiveSelf, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the body now (each row kept, zero where it doesn't act); held, the hand's holds it still."""
    p, x, v = live.params, live.x, live.v
    source = live.source_force()
    names = {
        BELT: ("friction", "μN", "energy.added"),
        GALLOP: ("wind", "F", "energy.added"),
        VIV: ("wake", "lift", "energy.added"),
        WING: ("lift", "L", "energy.added"),
    }[p.body]
    x_, v_, a_ = {BELT: ("x", "ẋ", "ẍ"), GALLOP: ("y", "ẏ", "ÿ"), VIV: ("y", "ẏ", "ÿ"), WING: ("h", "ḣ", "ḧ")}[p.body]
    arrows = [
        arrow("spring", f"k{x_}", -p.stiffness * x, "energy.potential"),
        arrow("damper", f"c{v_}", -p.damping * v, "energy.dissipated"),
        arrow(names[0], names[1], source, names[2]),
    ]
    if p.body == VIV:  # the water it carries moves with it: on the net's side, (m + m_a)ÿ
        fluid_damping = _wake(p)[1]
        arrows.insert(2, arrow("fluid", "fluid", -fluid_damping * v, "energy.dissipated"))
    if live.held is not None:
        arrows.append(arrow("hand", "hand", -math.fsum(a.value for a in arrows), "muted"))
    total = math.fsum(a.value for a in arrows)
    mass = "(m + mₐ)" if p.body == VIV else "m"
    net = arrow("net", f"{mass}{a_}", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    s = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, s)


def energy_view(t: np.ndarray, y: np.ndarray) -> EnergyView | None:
    """The energy balance over the record `(t, y)` (its `COLUMNS`) and the ledger at its end, or None if empty."""
    if t.size == 0:
        return None
    c = COL
    stored = y[:, c["kinetic"]] + y[:, c["potential"]]
    put_in = y[:, c["fed"]] + y[:, c["released"]] + y[:, c["start"]]
    taken_out = y[:, c["dissipated"]]
    changes = y[:, c["spring_work"]] - y[:, c["capture_loss"]] - y[:, c["carried_off"]]
    end = y[-1]
    rows = (
        EnergyRow("Fed by the source", float(end[c["fed"]]), "energy.added"),
        EnergyRow("Stored at the start", float(end[c["start"]]), "energy.stored"),
        EnergyRow("Put in by your hand", float(end[c["released"]]), "muted"),
        EnergyRow("Changing the spring", float(end[c["spring_work"]]), "energy.potential"),
        EnergyRow("Lost capturing mass", -float(end[c["capture_loss"]]), "energy.added"),
        EnergyRow("Carried off by mass", -float(end[c["carried_off"]]), "energy.added"),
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
        "what the source and your hand put in, less what the dampers took out, with the changes' own terms",
    )
