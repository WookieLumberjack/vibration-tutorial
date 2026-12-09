"""A drive train running live (#478 Phase 5, Torsional): started, run up, held at a speed, handled and changed
as it runs.

The train (`core/torsional.py`) turns whole, as the start-up does (`core/torsional_startup.py`, whose motor and
step this shares): the disks' angles are the whole turn, the rigid-body mode carries the turning, and the shafts
twist on top. Every disk has its own torque input (B = diag(1/J)), and what acts on the train is a force law on
those inputs, stepped by the exact FOH update with Newton on the laws at each step's end (`native.NewtonSteps`):

- **the motor** on the first disk (`torsional_startup.Motor`): an induction motor started direct on line, a
  synchronous one on its cage, or a **drive** (`MotorKind.DRIVE`): an induction motor on a variable-frequency
  supply, its synchronous speed ramped (`Ramp`) to the speed the reader sets, so the train runs up, dwells and
  coasts down. At constant V/f its curve keeps its shape in slip speed (the slip a share of the rated
  synchronous speed), and like a drive with slip compensation it sets the synchronous speed that slip above the
  speed asked for, where the motor's curve carries the train's steady drag (`steady_slip`), so the motor runs at
  the speed set. With no switch-on transient, Kloss's curve about the moving synchronous speed is a speed governor
  with a torque limit; an engine held to a speed by its governor (the diesel set) is one too;
- **the load** on the last disk, rising as its speed squared (`load` N·m at the motor's rated speed, referred);
- **the pulses** (`Pulse`, `pulses`): each excitation order a torque a sin(nθ) at n times its disk's angle, so
  the speed sets its frequency, and each mesh's transmission error e = E sin(z θ) as the stretch it imposes,
  the force k_m e + c_m ė on the two gears, equal and opposite through their base radii;
- **the hand** (`hand`): a torque on one disk while it's held, the reader twisting it (let go, the train rings).

Live changes (`set_train`, #478 item 4) keep the angles and each disk's angular momentum J θ' (a disk made
heavier turns slower at once, as a skater's arms go out); a stiffer or softer shaft keeps its twist, so its
strain energy jumps by ½Δk·twist². Each jump is booked as its own term (`changes`). A change of the train's
shape (a disk added or removed, a shaft made a mesh, other teeth) returns False: the page starts it again.

The books: the stored energy (½θ'ᵀMθ' + ½θᵀKθ) against the motor's, the load's, the pulses' and the hand's work
and the dampers' loss, each power integrated over every step by the trapezoidal rule, so they close to the step's
second order.

Working on it
-------------
`core/torsional_run.py`: the live train's stepper (`TrainSimulator`, a `stepping.Stepper`), on the kernel's motor
(with its ramp), quadratic and pulse laws (`native.NewtonSteps`; `_steps_reference` the Python, which
`tests/test_native.py` compares). `tests/test_torsional_run.py` checks a start-up against the start-up's own
stepper, the steady swing at a dwell against `forced_response`, the drive's ramp, a live change's momentum and
energy, the hand, and the books.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from . import native
from .foh import foh_discretize
from .stepping import StepClock
from .torsional import TWO_PI, DriveTrain, Mesh, modes
from .torsional_startup import MODE_CAP, NEWTON_ITERATIONS, Motor, MotorKind, StartUp, drag

STEPS_PER_PERIOD = 40  # steps to the fastest mode and the motor's pulsation
STEPS_PER_PULSE = 20  # steps to a pulse's period: a tooth-pass is kilohertz, and its amplitude is what's read
MAX_STEP = 1e-3  # s
PULSE_CAP = 4000.0  # Hz: a pulse up to this (at the top speed) is resolved by the step
MAX_STEPS_PER_ADVANCE = 20_000
RAMP_RPM_PER_S = 200.0  # how fast the drive moves to a new speed (its synchronous speed's rate)
TOP_SPEED = 1.15  # the step resolves the pulses up to this times the fastest the motor is set to
START_HZ = 1.0  # the drive's line frequency at the start: its ramp starts here


@dataclass(frozen=True)
class Ramp:
    """A drive's line frequency (ω_e, rad/s) from `start` at time `t0`, moving at `rate` (rad/s², signed)
    until it reaches `to`, and held there."""

    t0: float
    start: float
    rate: float
    to: float

    def line(self, t: float) -> float:
        if self.rate == 0.0:
            return self.start
        w = self.start + self.rate * max(t - self.t0, 0.0)
        return min(w, self.to) if self.rate > 0 else max(w, self.to)

    def terms(self) -> list[float]:
        """The kernel's motor terms for it (`newton::Motor`'s ramp_*)."""
        return [self.t0, self.start, self.rate, self.to]


@dataclass(frozen=True)
class Pulse:
    """A torque at an order of a disk's angle θ: sine·sin(nθ + phase) + rate·n·θ'·cos(nθ + phase), times each
    weight into its disk (see the module)."""

    disc: int  # whose angle
    order: float  # of that disk's angle
    sine: float  # N·m (a mesh's: N, times the weights' radii)
    rate: float = 0.0  # N·m·s (a mesh's damping times its error)
    weights: tuple[tuple[int, float], ...] = ()  # (disk, weight)
    name: str = "Torque"

    def torque(self, angle: np.ndarray, speed: np.ndarray) -> np.ndarray:
        n = self.order
        x = n * angle
        return self.sine * np.sin(x) + self.rate * n * speed * np.cos(x)


def pulses(train: DriveTrain) -> list[Pulse]:
    """The excitation's orders (each on its disk) and each mesh's transmission error (see the module)."""
    out = []
    exc = train.excitation
    if exc is not None:
        for order, amplitude in exc.harmonics:
            if order > 0 and amplitude > 0:
                out.append(Pulse(exc.disc, order, amplitude, weights=((exc.disc, 1.0),), name=f"{exc.name} {order:g}×"))
    for i in train.meshes:
        mesh = train.links[i]
        assert isinstance(mesh, Mesh)
        if mesh.error > 0:
            # the error's stretch −e on the spring: +r_in (k e + c ė) on the near gear, −r_out on the far one
            out.append(
                Pulse(
                    i,
                    float(mesh.teeth_in),
                    mesh.stiffness * mesh.error,
                    mesh.damping * mesh.error,
                    ((i, mesh.base_radius), (i + 1, -mesh.radius_out)),
                    f"Tooth pass ({mesh.name})",
                )
            )
    return out


def same_shape(a: DriveTrain, b: DriveTrain) -> bool:
    """Whether a running train can change from `a` to `b` (see the module): the same disks in the same order,
    joined the same way, a mesh's teeth the same."""
    if a.n != b.n:
        return False
    for x, y in zip(a.links, b.links, strict=True):
        if isinstance(x, Mesh) != isinstance(y, Mesh):
            return False
        if isinstance(x, Mesh) and isinstance(y, Mesh) and (x.teeth_in, x.teeth_out) != (y.teeth_in, y.teeth_out):
            return False
    return True


@dataclass
class TrainSamples:
    """Every step of an advance: time; each disk's angle and speed; each link's torque (N·m, at its near disk);
    the motor's and the load's torques; the books (J, running totals)."""

    t: np.ndarray
    angles: np.ndarray  # (step, disk), rad
    speeds: np.ndarray  # (step, disk), rad/s
    links: np.ndarray  # (step, link), N·m
    motor: np.ndarray  # N·m
    load: np.ndarray  # N·m, against the turning
    stored: np.ndarray
    motor_work: np.ndarray
    load_work: np.ndarray  # taken out by the load (positive)
    pulse_work: np.ndarray
    hand_work: np.ndarray
    lost: np.ndarray  # by the dampers
    changes: np.ndarray

    @property
    def rpm(self) -> np.ndarray:
        """The motor's speed."""
        return self.speeds[:, 0] * 60.0 / TWO_PI


def steady_slip(train: DriveTrain, motor: Motor, load: float, speed: float) -> float:
    """The slip at which an induction motor's curve carries the train's steady drag at the motor speed `speed`
    (rad/s): on a drive, a share of its rated synchronous speed, which its synchronous speed must be above
    `speed` by. At most the breakdown slip (beyond it, it can't)."""
    need = drag(train, StartUp(motor, load), speed)
    sb = motor.breakdown_slip
    if need <= 0:
        return 0.0
    if need >= motor.breakdown:
        return sb
    # Kloss: 2 T_b s s_b/(s² + s_b²) = T, the root below s_b
    r = motor.breakdown / need
    return sb * (r - math.sqrt(r * r - 1.0))


class TrainSimulator:
    """Steps the train live (see the module)."""

    def __init__(self, train: DriveTrain, motor: Motor, load: float, rpm: float | None = None) -> None:
        """At rest at time 0. A drive (`MotorKind.DRIVE`) runs up to `rpm` (the motor's speed, a slip below its
        synchronous speed; the motor's synchronous speed by default)."""
        if load < 0:
            raise ValueError("the load can't be negative")
        self.motor = motor
        self.load = load
        self.t = 0.0
        self._clock = StepClock()
        self.field_on = False
        self.hand_disc = 0
        self.hand_torque = 0.0
        self.train = train
        self._target = motor.sync_speed * 60.0 / TWO_PI if rpm is None else rpm
        target = self._sync_for(self._target) if rpm is not None else motor.sync_speed
        p = motor.pole_pairs
        start = min(TWO_PI * START_HZ, target * p)
        self.ramp = Ramp(0.0, start, RAMP_RPM_PER_S * TWO_PI / 60.0 * p, target * p)
        self._set(train)
        n = train.n
        self.z = np.zeros(2 * n)
        self._u = np.zeros(n)
        self._totals = np.zeros(6)  # motor, load, pulses, hand, lost, changes
        self._power = np.zeros(5)  # the step's start's powers: motor, load, pulses, hand, lost
        self._u = self._inputs_now()

    # ------------------------------------------------------------- the system
    def _set(self, train: DriveTrain) -> None:
        """The update for `train` (its step from `step_size`)."""
        self.train = train
        n = train.n
        m, c, k = train.matrices()
        self._m, self._c, self._k = m, c, k
        a = np.zeros((2 * n, 2 * n))
        a[:n, n:] = np.eye(n)
        minv = np.diag(1.0 / np.diag(m))
        a[n:, :n] = -minv @ k
        a[n:, n:] = -minv @ c
        b = np.zeros((2 * n, n))
        b[n:, :] = minv
        self.h = self.step_size()
        self._phi, self._g0, self._g1 = foh_discretize(a, b, self.h)
        self._pulses = pulses(train)
        self._links = np.zeros((n - 1, 2 * n))
        self._errors: list[tuple[int, Pulse]] = []  # (link, its error's pulse): a mesh's torque includes it
        for i in range(n - 1):
            w, ki, ci = train.link_terms(i)
            self._links[i, i : i + 2] = ki * w * w[0]
            self._links[i, n + i : n + i + 2] = ci * w * w[0]
        for p in self._pulses:
            if p.name.startswith("Tooth pass"):
                self._errors.append((p.disc, p))
        self._load_speed = self.motor.sync_speed * train.speeds[-1]

    def step_size(self) -> float:
        """STEPS_PER_PERIOD to the motor's line frequency twice (its pulsations) and the modes up to MODE_CAP,
        and STEPS_PER_PULSE to the pulses up to PULSE_CAP at TOP_SPEED times the fastest the motor is set to; at
        most MAX_STEP; a power of two."""
        train, motor = self.train, self.motor
        top = TOP_SPEED * max(motor.sync_speed, self.ramp.to / motor.pole_pairs) / TWO_PI  # rev/s
        f = [2.0 * motor.line_hz]
        f += [md.freq_hz for md in modes(train) if md.freq_hz <= MODE_CAP]
        s = train.speeds
        pulsed = [min(p.order * s[p.disc] * top, PULSE_CAP) for p in pulses(train)]
        h = min(MAX_STEP, 1.0 / (STEPS_PER_PERIOD * max(f)), 1.0 / (STEPS_PER_PULSE * max(pulsed, default=1.0)))
        return 2.0 ** math.floor(math.log2(h))

    @property
    def n(self) -> int:
        return self.train.n

    def stored(self, z: np.ndarray | None = None) -> float:
        """½θ'ᵀMθ' + ½θᵀKθ (J)."""
        z = self.z if z is None else z
        n = self.n
        return 0.5 * float(z[n:] @ self._m @ z[n:]) + 0.5 * float(z[:n] @ self._k @ z[:n])

    @property
    def rpm(self) -> float:
        return float(self.z[self.n]) * 60.0 / TWO_PI

    @property
    def changes(self) -> float:
        """The live changes' energy so far (J)."""
        return float(self._totals[5])

    @property
    def set_rpm(self) -> float:
        """The speed the drive is set to (rpm): the motor's, its synchronous speed a slip above."""
        return self._target

    def _slip_base(self) -> float | None:
        """What a drive's slip is a share of: its rated synchronous speed (constant V/f keeps the curve's slip
        speed at every frequency); None for a motor on the line (its synchronous speed)."""
        return self.motor.sync_speed if self.motor.kind is MotorKind.DRIVE else None

    def _sync_for(self, rpm: float) -> float:
        """The synchronous speed (rad/s) that runs the motor at `rpm` on a drive (`steady_slip`, a share of the
        rated synchronous speed)."""
        speed = rpm * TWO_PI / 60.0
        if self.motor.kind is not MotorKind.DRIVE or speed <= 0:
            return speed
        return speed + steady_slip(self.train, self.motor, self.load, speed) * self.motor.sync_speed

    @property
    def sync_rpm(self) -> float:
        """The drive's synchronous speed now (the motor's own, for the others)."""
        return self._sync(self.t) * 60.0 / TWO_PI

    def _sync(self, t: float) -> float:
        if self.motor.kind is MotorKind.DRIVE:
            return self.ramp.line(t) / self.motor.pole_pairs
        return self.motor.sync_speed

    def damped(self, rpm: float | None = None) -> DriveTrain:
        """The train with what the motor and the load do to a small swing at the motor's speed `rpm` (now's by
        default) as dampers on their disks: the induction cage's slope −dT/dΩ (a drive's at the slip it would run
        that speed at, `steady_slip`; a motor on the line's about its synchronous speed, none past its breakdown,
        where it would push the swing on), and the load's 2 T Ω/Ω_ref². How the steady response is worked out for
        a train on its motor: an induction motor damps the train it drives."""
        om = (self.rpm if rpm is None else rpm) * TWO_PI / 60.0
        discs = list(self.train.discs)
        m = self.motor
        slope = 0.0
        if m.kind is MotorKind.DRIVE:
            slope = m.cage(steady_slip(self.train, m, self.load, abs(om)))[1] / m.sync_speed
        elif m.kind is MotorKind.INDUCTION:
            ws = m.sync_speed
            slope = max(m.cage((ws - om) / ws)[1] / ws, 0.0)
        discs[0] = dataclasses.replace(discs[0], damping=discs[0].damping + slope)
        load = 2.0 * self.load * abs(om) * self.train.speeds[-1] / self._load_speed**2
        discs[-1] = dataclasses.replace(discs[-1], damping=discs[-1].damping + load)
        return self.train.with_(discs=tuple(discs))

    # ------------------------------------------------------------- what the reader does
    def set_train(self, train: DriveTrain) -> bool:
        """A live change (see the module): True if it carries on, False if the train's shape changed."""
        if not same_shape(self.train, train):
            return False
        if train == self.train:
            return True
        n = self.n
        before = self.stored()
        j0 = np.diag(self._m).copy()
        top = self.ramp.to
        self._set(train)
        assert self.ramp.to == top
        self.z[n:] *= j0 / np.diag(self._m)  # each disk's J θ' kept
        self._totals[5] += self.stored() - before
        self._retarget()
        self._u = self._inputs_now()
        self._power = self._powers(self.z[None, :], self._u[None, :])[0]
        return True

    def set_speed(self, rpm: float) -> None:
        """The drive's new speed (the motor's, rpm), its synchronous speed ramped at RAMP_RPM_PER_S from where it
        is to a slip above it."""
        if self.motor.kind is not MotorKind.DRIVE:
            return
        self._target = rpm
        self._retarget()

    def _retarget(self) -> None:
        """Ramp a drive's synchronous speed to what runs it at the speed set (the drag changed, or the speed)."""
        if self.motor.kind is not MotorKind.DRIVE:
            return
        p = self.motor.pole_pairs
        now = self.ramp.line(self.t)
        to = self._sync_for(self._target) * p
        if math.isclose(to, self.ramp.to, rel_tol=1e-12):
            return
        rate = math.copysign(RAMP_RPM_PER_S * TWO_PI / 60.0 * p, to - now) if to != now else 0.0
        self.ramp = Ramp(self.t, now, rate, to)
        if self.step_size() != self.h:  # faster or slower pulses: another step
            self._set(self.train)
            self._u = self._inputs_now()

    def set_motor(self, motor: Motor, load: float) -> None:
        """The motor's torques and the load changed as it runs (the same kind of motor)."""
        if motor.kind is not self.motor.kind or motor.pole_pairs != self.motor.pole_pairs:
            raise ValueError("another kind of motor starts again")
        self.motor, self.load = motor, load
        self._load_speed = motor.sync_speed * self.train.speeds[-1]
        self._retarget()

    def hand(self, disc: int, torque: float) -> None:
        """The reader's torque on a disk while held (N·m, + with the turning); 0 lets go."""
        if not 0 <= disc < self.n:
            raise ValueError("no such disk")
        self.hand_disc, self.hand_torque = disc, float(torque)

    @property
    def held(self) -> bool:
        return bool(self.hand_torque)

    # ------------------------------------------------------------- stepping
    def advance(self, duration: float) -> TrainSamples:
        """Step on by `duration` s (whole steps, the part of one left over carried to the next call; at most
        MAX_STEPS_PER_ADVANCE): every step's samples."""
        h = self.h
        steps = self._clock.steps(duration, h, MAX_STEPS_PER_ADVANCE)
        ts = np.cumsum(np.concatenate([[self.t], np.full(steps, h)]))[1:]
        applied = np.zeros((steps, self.n))
        applied[:, self.hand_disc] = self.hand_torque
        zs, us = self._steps(self.z, self._u, applied, ts)
        if steps:
            self.z, self._u, self.t = zs[-1].copy(), us[-1].copy(), float(ts[-1])
        return self._samples(ts, zs, us)

    def _samples(self, ts: np.ndarray, zs: np.ndarray, us: np.ndarray) -> TrainSamples:
        powers = self._powers(zs, us)
        start = np.vstack([self._power[None, :], powers[:-1]]) if ts.size else powers
        work = np.cumsum(0.5 * (start + powers) * self.h, axis=0) + self._totals[:5]
        if ts.size:
            self._totals[:5] = work[-1]
            self._power = powers[-1]
        return self._sample(ts, zs, us, work)

    def _sample(self, ts: np.ndarray, zs: np.ndarray, us: np.ndarray, work: np.ndarray) -> TrainSamples:
        """The samples at states zs under inputs us, the books' running totals `work` (step, 5)."""
        n = self.n
        speeds = zs[:, n:]
        stored = 0.5 * np.einsum("si,ij,sj->s", speeds, self._m, speeds)
        stored += 0.5 * np.einsum("si,ij,sj->s", zs[:, :n], self._k, zs[:, :n])
        links = zs @ self._links.T
        for i, p in self._errors:  # a mesh's force includes the error's stretch
            mesh = self.train.links[i]
            assert isinstance(mesh, Mesh), "a tooth-pass is a mesh's"
            links[:, i] -= mesh.base_radius * p.torque(zs[:, i], speeds[:, i])
        motor, load = self._sources(zs, us)
        return TrainSamples(
            ts,
            zs[:, :n],
            speeds,
            links,
            motor,
            -load,
            stored,
            work[:, 0],
            -work[:, 1],
            work[:, 2],
            work[:, 3],
            work[:, 4],
            np.full(ts.size, self._totals[5]),
        )

    def now(self) -> TrainSamples:
        """The state now as one sample (the books' totals so far)."""
        zs, us = self.z[None, :], self._u[None, :]
        return self._sample(np.array([self.t]), zs, us, self._totals[None, :5].copy())

    def _pulse_torques(self, zs: np.ndarray) -> np.ndarray:
        """(step, disk): the pulses' torques."""
        n = self.n
        out = np.zeros((zs.shape[0], n))
        for p in self._pulses:
            t = p.torque(zs[:, p.disc], zs[:, n + p.disc])
            for d, w in p.weights:
                out[:, d] += w * t
        return out

    def _sources(self, zs: np.ndarray, us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The motor's torque and the load's (signed, on the last disk) at each step."""
        n = self.n
        r = zs[:, 2 * n - 1] / self._load_speed
        load = -self.load * r * np.abs(r)
        pulse = self._pulse_torques(zs)
        motor = us[:, 0] - pulse[:, 0] - (self.hand_torque if self.hand_disc == 0 else 0.0)
        return motor, load

    def _powers(self, zs: np.ndarray, us: np.ndarray) -> np.ndarray:
        """(step, 5): the motor's, the load's, the pulses', the hand's power and the dampers' loss."""
        n = self.n
        speeds = zs[:, n:]
        motor, load = self._sources(zs, us)
        pulse = self._pulse_torques(zs)
        return np.column_stack(
            [
                motor * speeds[:, 0],
                load * speeds[:, n - 1],
                np.einsum("sd,sd->s", pulse, speeds),
                self.hand_torque * speeds[:, self.hand_disc],
                np.einsum("si,ij,sj->s", speeds, self._c, speeds),
            ]
        )

    def _inputs_now(self) -> np.ndarray:
        """The laws' inputs at the state now (and the hand's): where a step starts from."""
        u, _ = self._laws(self.z, self.t, self.field_on)
        u[self.hand_disc] += self.hand_torque
        return u

    # ------------------------------------------------------------- the laws
    def _motor_terms(self) -> list[float]:
        m = self.motor
        drive = m.kind is MotorKind.DRIVE
        return [
            self._sync(self.t),
            TWO_PI * m.line_hz,
            m.breakdown,
            m.breakdown_slip,
            0.0 if drive else m.transient,
            m.time_constant,
            float(m.pole_pairs),
            m.pulsating,
            m.field,
            m.field_slip,
            *(self.ramp.terms() if drive else [0.0, 0.0, 0.0, 0.0]),
            self._slip_base() or 0.0,
        ]

    def _steps(
        self, z: np.ndarray, u: np.ndarray, applied: np.ndarray, ts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The states and inputs at the step ends ts: in Rust (`native.NewtonSteps`) where it's built."""
        if native.module is None or not ts.size:
            return self._steps_reference(z, u, applied, ts)
        n = self.n
        kernel = native.NewtonSteps(
            self._phi,
            self._g0,
            self._g1,
            1e-12,
            NEWTON_ITERATIONS,
            quadratic=[(n - 1, 2 * n - 1, -self.load, self._load_speed)],
            motor=(0, 0, n, self._motor_terms(), self.motor.kind is MotorKind.SYNCHRONOUS, self.field_on),
            pulse=[
                ([(d, w) for d, w in p.weights], p.disc, n + p.disc, p.order, 0.0, p.sine, p.rate) for p in self._pulses
            ],
        )
        zs, us = np.empty((ts.size, 2 * n)), np.empty((ts.size, n))
        kernel.run(z, u, applied, ts, zs, us)
        latched = kernel.field_on
        assert latched is not None, "the kernel has a motor"
        self.field_on = latched
        return zs, us

    def _laws(self, z: np.ndarray, t: float, field_on: bool) -> tuple[np.ndarray, np.ndarray]:
        """The laws' inputs at z and time t, and their derivatives (inputs × states)."""
        n = self.n
        u = np.zeros(n)
        du = np.zeros((n, 2 * n))
        m = self.motor
        drive = m.kind is MotorKind.DRIVE
        torque, d_angle, d_speed = dataclasses.replace(m, transient=0.0 if drive else m.transient).torque(
            t, z[0], z[n], field_on, sync_speed=self._sync(t), slip_base=self._slip_base()
        )
        u[0] += torque
        du[0, 0] += d_angle
        du[0, n] += d_speed
        r = z[2 * n - 1] / self._load_speed
        u[n - 1] -= self.load * r * abs(r)
        du[n - 1, 2 * n - 1] -= 2.0 * self.load * abs(r) / self._load_speed
        for p in self._pulses:
            x = p.order * z[p.disc]
            s, c = math.sin(x), math.cos(x)
            v = z[n + p.disc]
            val = p.sine * s + p.rate * p.order * v * c
            da = p.sine * p.order * c - p.rate * p.order**2 * v * s
            dv = p.rate * p.order * c
            for d, w in p.weights:
                u[d] += w * val
                du[d, p.disc] += w * da
                du[d, n + p.disc] += w * dv
        return u, du

    def _steps_reference(
        self, z: np.ndarray, u: np.ndarray, applied: np.ndarray, ts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """`_steps` in Python: Newton on the inputs at each step's end, as the kernel does."""
        n = self.n
        phi, g0, g1 = self._phi, self._g0, self._g1
        m = self.motor
        field_slip = m.field_slip if m.kind is MotorKind.SYNCHRONOUS and m.field > 0 else -math.inf
        zs = np.empty((ts.size, 2 * n))
        us = np.empty((ts.size, n))
        eye = np.eye(n)
        for k, t1 in enumerate(ts.tolist()):
            if not self.field_on and 1.0 - z[n] / self._sync(t1) < field_slip:
                self.field_on = True
            a = applied[k]
            p = phi @ z + g0 @ u
            for _ in range(NEWTON_ITERATIONS):
                lu, dl = self._laws(p + g1 @ u, t1, self.field_on)
                r = u - a - lu
                du = np.linalg.solve(eye - dl @ g1, r)
                size = max(1.0, float(np.max(np.abs(u))))
                u = u - du
                if float(np.max(np.abs(du))) <= 1e-12 * size:
                    break
            lu, _ = self._laws(p + g1 @ u, t1, self.field_on)
            u = a + lu
            z = p + g1 @ u
            zs[k] = z
            us[k] = u
        return zs, us
