"""The drive train live (#478 Phase 5, Torsional): run up, held at a speed, twisted by hand and changed as it runs.

The run steps `core/torsional_run.TrainSimulator`. What the reader does to it, each a physical event (#478 item 4)
with its energy booked:

- `start(train, motor, load, rpm)`: from rest, the motor switched on (a drive heading for `rpm`). The clock and
  the books start again; so does `tracker`.
- `set_train(train)`: a box changed a disk, a shaft, a mesh or the excitation as it runs: the angles and each
  disk's momentum kept, the energy's jump booked. A new shape (a disk added, a shaft made a mesh) returns False:
  the page starts it again.
- `set_speed(rpm)`: the drive heads for a new speed (its ramp). `set_motor(motor, load)`: the motor's torques or
  the load changed (another kind of motor returns False).
- `hand(disc, torque)`: the reader's torque on a disk while held (0 lets go): let go, the train rings.
- `advance(duration)`: step on, the samples into `record` (a row every `RECORD_DT`), every step into `tracker`.

The record's columns (`columns(n)`, `self.col`): the motor's speed and the drive's synchronous speed; the motor's
angle (whole turns kept off: what the dial shows); each disk's twist, its angle referred to the motor's shaft
(θ_i/s_i) less the motor's, the twist the drawing magnifies; each disk's speed; each link's torque at the row's
time and its highest and lowest over the row's `RECORD_DT` (a kilohertz tooth-pass shows as the band it fills,
not aliased); the motor's, the load's and the hand's torque and the pulses' on each disk; and the books.

`OrderTracker` builds the interference diagram from the run (#478 item 3): it fits each link's torque with a
mean and a sinusoid at each source's order of the motor's angle (order tracking, as an analyzer does it; least
squares, so a window of any length reads a steady swing exactly), its sums kept in blocks of `BLOCK` s, and
every block lands a point: the motor's speed and each order's swing in each link (over at least `PERIODS` of the
order and `WINDOW` s), so a slow run-up traces each order's line and a dwell lands its point. A change starts its
window again.

Working on it: Qt-free (the package's docstring); `tests/test_live_train.py` checks the record, the tracker
against the steady response, a live change, the hand and the books.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..core.torsional import FAN, TWO_PI, DriveTrain, sources
from ..core.torsional_run import TrainSamples, TrainSimulator
from ..core.torsional_startup import Motor, MotorKind
from .live_run import EnergyRow, EnergyView, LiveRun, balance
from .record import SampleBuffer

RECORD_DT = 1e-3  # s a row
BLOCK = 0.05  # s: the tracker's block
WINDOW = 0.25  # s: an order's swing is measured over at least this
PERIODS = 4  # and over at least this many of its periods
MOST_BLOCKS = 40  # 2 s: the longest window
STEADY = 0.01  # a window whose speed stays within this share of its mean is a dwell
DRIVE = Motor(MotorKind.DRIVE, 50.0, 2, 1600.0, 0.2)  # the default: a 4-pole drive on 50 Hz, 1600 N·m at most
BOOKS = ("stored", "motor_work", "load_work", "pulse_work", "hand_work", "lost", "changes")


def columns(n: int) -> tuple[str, ...]:
    """The record's columns for a train of n disks (see the module)."""
    links = n - 1
    return (
        ("rpm", "sync_rpm", "angle")
        + tuple(f"twist{i}" for i in range(n))
        + tuple(f"speed{i}" for i in range(n))
        + tuple(f"link{i}" for i in range(links))
        + tuple(f"high{i}" for i in range(links))
        + tuple(f"low{i}" for i in range(links))
        + ("motor", "load", "hand", "hand_disc")
        + tuple(f"pulse{i}" for i in range(n))
        + BOOKS
    )


@dataclass(frozen=True)
class OrderPoint:
    """A block's measure: the motor's speed (rpm) and each source's swing in each link (N·m, NaN where its window
    is too short yet), and whether the speed held over the window."""

    t: float
    rpm: float
    swing: np.ndarray  # (source, link)
    steady: bool


def _fit(n: int, total: np.ndarray, s0: complex, s2: complex, s1: np.ndarray) -> np.ndarray:
    """Each link's swing: T ≈ m + A cos x + B sin x by least squares over n samples, from the sums ΣT (`total`, a
    link each), Σe^{−ix}, Σe^{−2ix} and ΣT e^{−ix} (a link each); √(A² + B²)."""
    c, s = s0.real, -s0.imag  # Σcos, Σsin
    cc, ss, cs = 0.5 * (n + s2.real), 0.5 * (n - s2.real), -0.5 * s2.imag
    normal = np.array([[n, c, s], [c, cc, cs], [s, cs, ss]])
    rhs = np.vstack([total, s1.real, -s1.imag])  # ΣT, ΣT cos, ΣT sin
    _, a, b = np.linalg.solve(normal, rhs)
    return np.hypot(a, b)


class OrderTracker:
    """Each order's swing in each link, measured from the run (see the module)."""

    def __init__(self, train: DriveTrain, h: float) -> None:
        self.reset(train, h)

    def reset(self, train: DriveTrain, h: float) -> None:
        """Another train (or other orders): the points go too."""
        self.train = train
        self.h = h
        self.sources = sources(train)
        self.orders = np.array([s.order for s in self.sources])
        self.points: list[OrderPoint] = []
        self.restart()

    def restart(self, h: float | None = None) -> None:
        """A change: the window starts again (the points stay); `h` the step, if it changed."""
        if h is not None:
            self.h = h
        self._per_block = max(1, round(BLOCK / self.h))  # steps a block
        self._blocks: deque[tuple] = deque(maxlen=MOST_BLOCKS)
        self._open()

    def _open(self) -> None:
        k, links = self.orders.size, self.train.n - 1
        self._n = 0
        self._speed = 0.0
        self._lo, self._hi = math.inf, -math.inf
        self._sum = np.zeros(links)
        self._s0 = np.zeros(k, dtype=complex)  # Σ e^{−ix}, x = n θ
        self._s2 = np.zeros(k, dtype=complex)  # Σ e^{−2ix}
        self._s1 = np.zeros((k, links), dtype=complex)  # Σ T e^{−ix}

    def add(self, s: TrainSamples) -> None:
        """Every step of an advance, into the blocks; a point for each block finished."""
        i = 0
        while i < s.t.size:
            j = min(s.t.size, i + self._per_block - self._n)
            self._take(s, i, j)
            i = j
            if self._n == self._per_block:
                self._close(float(s.t[j - 1]))

    def _take(self, s: TrainSamples, i: int, j: int) -> None:
        if j <= i:
            return
        speed = s.speeds[i:j, 0]
        phase = np.exp(-1j * np.outer(self.orders, s.angles[i:j, 0]))  # (source, step)
        links = s.links[i:j]
        self._n += j - i
        self._speed += float(speed.sum())
        self._lo, self._hi = min(self._lo, float(speed.min())), max(self._hi, float(speed.max()))
        self._sum += links.sum(axis=0)
        self._s0 += phase.sum(axis=1)
        self._s2 += (phase * phase).sum(axis=1)
        self._s1 += phase @ links

    def _close(self, t: float) -> None:
        self._blocks.append((self._n, self._speed, self._lo, self._hi, self._sum, self._s0, self._s2, self._s1))
        self._open()
        self.points.append(self._measure(t))

    def _measure(self, t: float) -> OrderPoint:
        blocks = list(self._blocks)
        recent = blocks[-max(1, round(WINDOW / BLOCK)) :]
        n = sum(b[0] for b in recent)
        rpm = sum(b[1] for b in recent) / n * 60.0 / TWO_PI
        swing = np.full((self.orders.size, self.train.n - 1), math.nan)
        steady = True
        for a, order in enumerate(self.orders):
            hz = order * rpm / 60.0
            if hz <= 0:  # standing or turning back: no swing at an order of it
                continue
            k = math.ceil(max(WINDOW, PERIODS / hz) / BLOCK - 1e-9)
            if k > len(blocks):
                continue
            use = blocks[-k:]
            swing[a] = _fit(
                sum(b[0] for b in use),
                sum(b[4] for b in use),
                sum(b[5][a] for b in use),
                sum(b[6][a] for b in use),
                sum(b[7][a] for b in use),
            )
            lo, hi = min(b[2] for b in use), max(b[3] for b in use)
            mid = 0.5 * (lo + hi)
            steady = steady and mid > 0 and (hi - lo) <= STEADY * mid
        return OrderPoint(t, rpm, swing, steady)

    def clear(self) -> None:
        self.points.clear()


class LiveTrain(LiveRun):
    """The train, live (see the module)."""

    def __init__(
        self,
        train: DriveTrain = FAN,
        motor: Motor = DRIVE,
        load: float = 300.0,
        rpm: float | None = 1480.0,
        capacity: int = 60_000,
    ) -> None:
        self.capacity = capacity
        self.edits: list[float] = []
        self.start(train, motor, load, rpm)

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def train(self) -> DriveTrain:
        return self.sim.train

    @property
    def motor(self) -> Motor:
        return self.sim.motor

    @property
    def dropped(self) -> float:
        """s of the time last asked for that the step budget left out."""
        return self.sim._clock.dropped

    @property
    def held(self) -> bool:
        return self.sim.held

    def last(self) -> np.ndarray:
        """The latest row."""
        return self.record.y[self.record.size - 1]

    def value(self, name: str, row: np.ndarray | None = None) -> float:
        return float((self.last() if row is None else row)[self.col[name]])

    # ------------------------------------------------------------- what the reader does
    def start(self, train: DriveTrain, motor: Motor, load: float, rpm: float | None = None) -> None:
        """From rest (see the module)."""
        self.sim = TrainSimulator(train, motor, load, rpm)
        names = columns(train.n)
        self.col = {name: i for i, name in enumerate(names)}
        self.record = SampleBuffer(len(names), self.capacity)
        self.clear_run()
        self.tracker = OrderTracker(train, self.sim.h)
        self._bin = -1.0
        self._keep_now()

    def set_train(self, train: DriveTrain) -> bool:
        """A live change (see the module): True if it carries on."""
        if train == self.train:
            return True
        if not self.sim.set_train(train):
            return False
        if [s.order for s in sources(train)] == self.tracker.orders.tolist():
            self.tracker.train = train
            self.tracker.restart(self.sim.h)
        else:  # other orders: the points so far were of those
            self.tracker.reset(train, self.sim.h)
        self.mark_change()
        self._keep_now()
        return True

    def set_speed(self, rpm: float) -> None:
        """The drive's new speed (rpm): a new stretch."""
        if self.motor.kind is not MotorKind.DRIVE or math.isclose(rpm, self.sim.set_rpm):
            return
        self.sim.set_speed(rpm)
        self.tracker.restart(self.sim.h)
        self.mark_change()

    def set_motor(self, motor: Motor, load: float) -> bool:
        """The motor's torques or the load changed as it runs; False if it's another kind of motor."""
        if motor.kind is not self.motor.kind or motor.pole_pairs != self.motor.pole_pairs:
            return False
        if (motor, load) != (self.motor, self.sim.load):
            self.sim.set_motor(motor, load)
            self.tracker.restart()
            self.mark_change()
        return True

    def hand(self, disc: int, torque: float) -> None:
        """The reader's torque on a disk while held (N·m, + with the turning); 0 lets go."""
        if bool(torque) != self.held or (torque and disc != self.sim.hand_disc):
            self.tracker.restart()
            self.mark_change()
        self.sim.hand(disc, torque)

    # ------------------------------------------------------------- stepping
    def advance(self, duration: float) -> int:
        """Step on by about `duration` s: the number of rows recorded."""
        if duration <= 0:
            return 0
        s = self.sim.advance(duration)
        if s.t.size == 0:
            return 0
        self.tracker.add(s)
        rows, ts = self._rows(s)
        self.record.extend(ts, rows)
        return int(ts.size)

    def _rows(self, s: TrainSamples) -> tuple[np.ndarray, np.ndarray]:
        """A row every RECORD_DT (the bin's last step), each link's highest and lowest over its bin."""
        bins = np.floor(s.t / RECORD_DT)
        last = np.flatnonzero(np.concatenate([bins[1:] > bins[:-1], [True]]))  # each bin's last step
        first = np.concatenate([[0], last[:-1] + 1])
        high = np.maximum.reduceat(s.links, first, axis=0)
        low = np.minimum.reduceat(s.links, first, axis=0)
        if bins[0] == self._bin and self.record.size:  # the bin the last advance left open: fold it in
            prev = self.last()
            n1 = self.train.n - 1
            hi0, lo0 = self.col["high0"], self.col["low0"]
            high[0] = np.maximum(high[0], prev[hi0 : hi0 + n1])
            low[0] = np.minimum(low[0], prev[lo0 : lo0 + n1])
            self.record.size -= 1
        self._bin = float(bins[-1])
        return self._table(s, last, high, low), s.t[last]

    def _table(self, s: TrainSamples, k: np.ndarray, high: np.ndarray, low: np.ndarray) -> np.ndarray:
        sim = self.sim
        train = sim.train
        speeds = train.speeds
        angles = s.angles[k]
        twist = angles / speeds - angles[:, :1]
        pulses = sim._pulse_torques(np.hstack([angles, s.speeds[k]]))
        m = k.size
        books = np.column_stack([getattr(s, name)[k] for name in BOOKS])
        return np.column_stack(
            [
                s.rpm[k],
                np.full(m, sim.sync_rpm),
                np.mod(angles[:, 0], TWO_PI),
                twist,
                s.speeds[k],
                s.links[k],
                high,
                low,
                s.motor[k],
                s.load[k],
                np.full(m, sim.hand_torque),
                np.full(m, float(sim.hand_disc)),
                pulses,
                books,
            ]
        )

    def _keep_now(self) -> None:
        """A row now (a start, a change), replacing one at the same instant."""
        sim = self.sim
        s = sim.now()
        rows = self._table(s, np.array([0]), s.links, s.links)
        if self.record.size and self.record.t[self.record.size - 1] >= sim.t:
            self.record.y[self.record.size - 1] = rows[0]
        else:
            self.record.extend(s.t, rows)
        self._bin = math.floor(sim.t / RECORD_DT)

    # ------------------------------------------------------------- the books
    def energy_view(self) -> EnergyView | None:
        """The books over the record: the stored energy (the turning's and the shafts' twist) against the motor's,
        the pulses', the hand's and the changes' work, less what the load and the dampers took."""
        t, y = self.record.t[: self.record.size], self.record.y[: self.record.size]
        if t.size == 0:
            return None
        c = self.col

        def total(name: str) -> np.ndarray:
            return y[:, c[name]] - y[0, c[name]]

        stored = y[:, c["stored"]]
        start = float(stored[0])
        put_in = start + total("motor_work") + total("pulse_work") + total("hand_work")
        taken_out = total("load_work") + total("lost")
        changes = total("changes")
        rows = (
            EnergyRow("Stored at the start", start, "muted"),
            EnergyRow("Put in by the motor", float(total("motor_work")[-1]), "energy.added"),
            EnergyRow("Put in by the pulsing torques", float(total("pulse_work")[-1]), "force"),
            EnergyRow("Put in by your hand", float(total("hand_work")[-1]), "muted"),
            EnergyRow("Changing the train", float(changes[-1]), "energy.potential"),
            EnergyRow("Taken out by the load", -float(total("load_work")[-1]), "energy.dissipated"),
            EnergyRow("Taken out by the dampers", -float(total("lost")[-1]), "energy.friction"),
            EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
        )
        story = "what it had at the start, plus the motor's, the pulsing torques', your hand's and the changes' work, less what the load and the dampers took"
        return balance(t, stored, put_in, taken_out, changes, rows, story)
