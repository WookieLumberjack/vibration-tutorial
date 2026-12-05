"""The box on its mounts live (#478, Rigid body on mounts): stepped as it runs, changed as it runs.

The run steps `core/rigid_mounts.live_system` exactly (`foh.FohSteps`, the load linear between samples: 40 steps a
period of the fastest mode and 100 a turn of the load), z = (q, q'), q the box's six small motions about its center
of mass (x, y, z, roll, pitch, yaw), driven by the disc it carries (`Drive`): its unbalance turning with it, or a
torque about its axis at twice the speed, and the disc's motor's reaction while it speeds up
(`rigid_mounts.loads_in_time`). The disc's spin couples pitch and yaw (`Drive.gyroscopic`), so the system depends
on the speed: steady, it is discretized once a speed; while the speed ramps it is discretized again every
`RAMP_STEP` of the speed, which holds each piece's system within that of the speed's own.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_layout(layout)`: a box or a grip changed the box or its mounts, a live change by `rigid_mounts.carry`'s
  rules (the box keeps its place, its momentum and its angular momentum).
- `set_drive(drive)`: the load, its size, where the disc sits, its axis or its inertia; the speed is `set_speed`'s.
- `set_speed(rpm, seconds)`: to `rpm` at once (`seconds` 0: the angle runs on, no jump) or at a steady rate over
  `seconds` (Run up and Run down): `ramping` while it does.
- `hold(q)` then `let_go()`: a hand holds the box still at q; the clock stops; let go, it runs on from there.
- `release(mode, size)`: let go from mode `mode`'s shape at the present speed (`spinning_modes`), its farthest
  corner `size` from rest: it swings in that mode alone (with the load off), at its own frequency, and dies away.
- `advance(duration)`: step on (nothing while held), the samples into `record`. The part of a step left over is
  carried to the next (`StepClock`): it's a `stepping.Stepper`.

`edits` keeps the changes' times for the time plots' marks: a grip's run of changes is one mark, at its last.

The record (`COLUMNS`) keeps each sample's q, each mount's force on the floor and the four's sum (their sizes, N),
the speed (Hz) and the disc's angle. `by_speed` (Vibration isolation's) turns a run up or down into each turn's
largest force against the speed.

Working on it: Qt-free (the package's docstring); `tests/test_live_mounts.py` checks a steady run lands the
steady response `rigid_mounts.spectrum` works out (spinning too), a released mode swings alone at its frequency,
the rules of a live change, a ramp's speed and angle, and a hand's hold.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..core.foh import FohSteps
from ..core.rigid_mounts import (
    DOF,
    TWO_PI,
    Drive,
    Excitation,
    Layout,
    LiveSystem,
    carry,
    corner_motion,
    live_system,
    loads_in_time,
    spinning_modes,
)
from ..core.stepping import StepClock
from .live_isolation import by_speed
from .record import SampleBuffer

__all__ = ["COL", "COLUMNS", "LiveMounts", "by_speed"]

STEPS_PER_PERIOD = 40  # a period of the fastest mode
STEPS_PER_TURN = 100  # a turn of the load: linear between samples, it is then within 0.04 % of a sine's
MAX_STEP = 1.0 / 256  # s: the longest step, with nothing fast
MAX_STEPS = 50_000  # in one advance
RAMP_STEP = 0.01  # a ramp's system is held for at most this fraction of the speed's change (or 1 rad/s)
MARK_GAP = 0.25  # s: changes closer than this (a grip's drag) share one mark
MOUNTS = 4
COLUMNS = (*DOF, *(f"mount{i + 1}" for i in range(MOUNTS)), "floor", "speed", "phase")
COL = {name: i for i, name in enumerate(COLUMNS)}


class LiveMounts:
    """The box on its mounts, stepped as it runs (see the module)."""

    def __init__(self, layout: Layout | None = None, drive: Drive | None = None, capacity: int = 200_000) -> None:
        self.layout = layout or Layout()
        self.drive = drive or Drive()
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.clock = StepClock()
        self._steps: dict[tuple[float, float], FohSteps] = {}
        self._systems: dict[float, LiveSystem] = {}
        self.reset()

    # ------------------------------------------------------------- the state
    def reset(self) -> None:
        """Back to t = 0, at rest, the disc's angle at zero and its speed the drive's own."""
        self.t = 0.0
        self.z = np.zeros(12)
        self.phase = 0.0
        self.omega = TWO_PI * self.drive.rpm / 60.0
        self.target = self.omega
        self.rate = 0.0  # rad/s² toward the target (0: there)
        self.held = False
        self.edits: list[float] = []
        self.record.clear()
        self.clock.reset()
        self._forget()

    def _forget(self) -> None:
        self._steps = {}
        self._systems = {}

    @property
    def q(self) -> np.ndarray:
        return self.z[:6]

    @property
    def rpm(self) -> float:
        return 60.0 * self.omega / TWO_PI

    @property
    def ramping(self) -> bool:
        return self.rate > 0 and self.omega != self.target

    @property
    def spins(self) -> bool:
        """Whether the disc's spin enters the motion (its inertia isn't zero)."""
        return self.drive.spin_inertia != 0

    def system(self, omega: float | None = None) -> LiveSystem:
        """The state space at the speed `omega` (rad/s; now by default), kept for each speed met."""
        w = self.omega if omega is None else omega
        key = w if self.spins else 0.0
        s = self._systems.get(key)
        if s is None:
            if len(self._systems) > 64:
                self._systems = {}
            s = self._systems[key] = live_system(self.layout, self.drive, 60.0 * w / TWO_PI)
        return s

    def load(self) -> np.ndarray:
        """Q now (6)."""
        return loads_in_time(self.drive, np.array([self.omega]), np.array([self.phase]), np.array([self._accel()]))[0]

    def mount_forces(self) -> np.ndarray:
        """Each mount's force on the floor now (4 × 3, N)."""
        return (self.system().D @ self.z).reshape(MOUNTS, 3)

    def _accel(self) -> float:
        return math.copysign(self.rate, self.target - self.omega) if self.ramping else 0.0

    def _changed(self) -> None:
        if self.edits and self.t - self.edits[-1] < MARK_GAP:
            self.edits[-1] = self.t
        else:
            self.edits.append(self.t)

    # ------------------------------------------------------------- what the reader does
    def set_layout(self, layout: Layout) -> None:
        """A live change of the box or its mounts (see the module)."""
        if layout == self.layout:
            return
        if not self.held:
            self.z = carry(self.layout, layout, self.z)
        self.layout = layout
        self._forget()
        self._changed()

    def set_drive(self, drive: Drive) -> None:
        """A change of the load or the disc (see the module); the speed stays `set_speed`'s."""
        drive = replace(drive, rpm=self.drive.rpm)
        if drive == self.drive:
            return
        self.drive = drive
        self._forget()
        self._changed()

    def set_speed(self, rpm: float, seconds: float = 0.0) -> None:
        """To `rpm` at once (`seconds` 0) or at a steady rate over `seconds` (see the module)."""
        target = TWO_PI * max(rpm, 0.0) / 60.0
        self.target = target
        self.drive = replace(self.drive, rpm=max(rpm, 0.0))
        if seconds <= 0 or target == self.omega:
            self.omega, self.rate = target, 0.0
        else:
            self.rate = abs(target - self.omega) / seconds
        self._changed()

    def hold(self, q) -> None:
        """A hand holds the box still at q (6); the clock stops."""
        self.held = True
        self.z = np.concatenate([np.asarray(q, dtype=float), np.zeros(6)])

    def let_go(self) -> None:
        if not self.held:
            return
        self.held = False
        self._changed()

    def release(self, mode: int, size: float) -> None:
        """Let go from mode `mode`'s shape at the present speed, its farthest corner `size` (m) from rest."""
        state = spinning_modes(self.layout, self.drive, self.rpm).states[:, mode].real
        reach = corner_motion(self.layout.body, state[:6])
        self.z = state * (size / reach if reach > 0 else 0.0)
        self.held = False
        self._changed()

    # ------------------------------------------------------------- stepping
    def step_size(self) -> float:
        """STEPS_PER_PERIOD a period of the fastest mode and STEPS_PER_TURN a turn of the load (the faster of the
        speed now and where it's going), at most MAX_STEP, rounded down to a power of two (so a few step sizes are
        discretized, and kept)."""
        fastest = float(np.max(np.abs(np.linalg.eigvals(self.system().A)))) / TWO_PI
        order = self.drive.order if self.drive.kind is Excitation.TORQUE else 1
        turns = order * max(self.omega, self.target) / TWO_PI
        h = min(MAX_STEP, 1.0 / max(STEPS_PER_PERIOD * fastest, STEPS_PER_TURN * turns, 1e-9))
        return 2.0 ** math.floor(math.log2(h))

    def _stepper(self, h: float, omega: float, before: np.ndarray) -> FohSteps:
        key = (h, omega if self.spins else 0.0)
        steps = self._steps.get(key)
        if steps is None:
            s = self.system(omega)
            steps = FohSteps(s.A, s.B, h)
            if len(self._steps) > 8:
                self._steps = {}
            self._steps[key] = steps
        steps.state = self.z
        steps.f_prev = before
        return steps

    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held): the number of samples recorded."""
        if self.held:
            return 0
        h = self.step_size()
        n = self.clock.steps(duration, h, MAX_STEPS)
        if n == 0:
            return 0
        tau = h * np.arange(1, n + 1)
        omega, phase, accel = self._run(tau)
        Q = loads_in_time(self.drive, omega, phase, accel)
        z = np.empty((n, 12))
        before = self.load()
        pieces = self._pieces(omega)
        for lo, hi in pieces:
            at = self.omega if len(pieces) == 1 else float(omega[(lo + hi - 1) // 2])
            z[lo:hi] = self._stepper(h, at, before).run(Q[lo:hi])
            self.z, before = z[hi - 1].copy(), Q[hi - 1]
        self.omega, self.phase = float(omega[-1]), float(phase[-1])
        times = self.t + tau
        self.t = float(times[-1])
        if not self.ramping:
            self.rate = 0.0
        per = (z @ self.system().D.T).reshape(n, MOUNTS, 3)  # D (the mounts') doesn't depend on the speed
        cols = np.column_stack(
            [
                z[:, :6],
                np.linalg.norm(per, axis=2),
                np.linalg.norm(per.sum(axis=1), axis=1),
                omega / TWO_PI,
                phase,
            ]
        )
        self.record.extend(times, cols)
        return n

    def _pieces(self, omega: np.ndarray) -> list[tuple[int, int]]:
        """The stretches of the samples stepped with one system: all of them unless the spin matters and the speed
        changes, then pieces over which it changes at most RAMP_STEP of itself (or 1 rad/s)."""
        n = omega.size
        if not self.spins or omega[0] == omega[-1] == self.omega:
            return [(0, n)]
        out, lo = [], 0
        while lo < n:
            width = max(RAMP_STEP * abs(float(omega[lo])), 1.0)
            hi = lo + 1 + int(np.searchsorted(np.abs(omega[lo + 1 :] - omega[lo]), width, side="right"))
            out.append((lo, hi))
            lo = hi
        return out

    def _run(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The speed, the disc's angle and the speed's rate of change at `tau` s from now."""
        w0, phi0 = self.omega, self.phase
        if not self.ramping:
            return np.full(tau.size, w0), phi0 + w0 * tau, np.zeros(tau.size)
        a = self._accel()
        until = abs(self.target - w0) / self.rate  # s to the target
        ramp = np.minimum(tau, until)
        omega = np.where(tau >= until, self.target, w0 + a * ramp)
        phase = phi0 + w0 * tau + a * (0.5 * ramp * ramp + ramp * (tau - ramp))
        return omega, phase, np.where(tau < until, a, 0.0)
