"""The Quarter-car page's live run (#478 Phase 5): a car driven over a rough road, stepped exactly, its body's
acceleration, its suspension's travel and its tire's load counted as it goes, their PSDs built up as it runs.

**The road** is laid down as the car drives, in space: knots `DS` apart, linear between, a first-order process in
distance whose slope is white (`core/quarter_car.LaidRoad`), so its PSD is ISO 8608's G_d(n₀)(n/n₀)⁻² above a cut at `LOW_N` cycles/m (the long
waves a car rides over whole), at the class's level (`quarter_car.CLASSES`). A bump (a 1 − cos rise and fall of a
height and a length) is laid on the road just ahead of the front wheel when asked. The rear wheel of a half car
reads the same road a wheelbase later: the knots are kept that long.

**The car** is the quarter car (`quarter_car.Car`, q = [x_body, x_wheel]) or, switched, the half car
(`quarter_car.HalfCar`, q = [x_G, θ, x_f, x_r]), stepped by the exact FOH update with the road's heights under the
wheels as the inputs. A step is the time the car takes to cover `DS`, h = DS/v, so the road is linear over each
step, and the update is exact at any speed; a new speed is a new step (its maps cached).

**What's counted**, every step since the last change: the body's acceleration (at G), the front suspension's
travel and the front tire's dynamic load (+ pressing harder) (`CHANNELS`): each one's running RMS, and their PSDs
by Welch (`core/oma.WelchSums`, Hann blocks of about `BLOCK_SECONDS`, half overlapping, live) against
`prediction`, the exact PSD |H|² G_z with the road's own PSD (`road_psd`: the knots' process, its linear
interpolation's sinc⁴ in) and, for the half car, the rear wheel's input the wheelbase's delay behind the front's.
The tire leaving the road (its dynamic load below minus its static load) is counted as a share of the time.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_car(car)` / `set_half(half)`: m, k, c changed as it drives, by `Simulator.set_system`'s rules (a heavier
  mass keeps its momentum, a lighter one its speed; a spring's change keeps the stretch), the energy that changes
  booked (`jumps`); the counts restart.
- `set_body(half)`: the quarter car switched for the half car (None: back), set down on the road where it is, at
  rest on its springs; the counts restart.
- `set_speed(v)`, `set_grade(grade)`: the road's speed (a new step) or class; the counts restart, the road goes on.
- `bump(height, length)`: a bump laid ahead of the front wheel, marked.
- `reset()`: back to the start of the road (the same road, by its seed), at rest; `advance(duration)`: drive on.

What's drawn from it: `record` (every step: the road under each wheel, the channels front and rear, the body's
pitch, and each coordinate), `spectra()`, `rms()`, `lift()`, `prediction()`.

Working on it: Qt-free (the package's docstring); `tests/test_live_car.py` checks the
road's PSD against ISO's, each channel's PSD and RMS against the prediction, the half car's delay, the bump, and
the live changes' rules and what restarts.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..core import foh
from ..core.model import change_masses, second_order
from ..core.oma import WelchSums
from ..core.quarter_car import DS, Car, HalfCar, LaidRoad, road_psd
from ..core.stepping import StepClock
from .live_run import LiveRun
from .record import SampleBuffer

G = 9.80665
TWO_PI = 2.0 * math.pi
MAX_STEPS = 200_000  # in one `advance`
BLOCK_SECONDS = 8.0  # a Welch block, about
AHEAD = 80  # knots of road laid ahead of the front wheel (4 m): what the car is about to meet
CHANNELS = ("Body acceleration", "Suspension travel", "Dynamic tire load")
UNITS = ("m/s²", "m", "N")
# the record's columns: the road under each wheel, the three channels front then rear (the body's acceleration
# at G both times), the pitch, then q (the quarter car's rear and pitch columns 0)
COLUMNS = ("z_f", "z_r", "body", "travel_f", "travel_r", "tyre_f", "tyre_r", "pitch", "x_G", "theta", "x_f", "x_r")


@dataclass(frozen=True)
class Jump:
    """A live change at t: the energy it changed (J) and what changed it."""

    t: float
    energy: float
    cause: str


@dataclass(frozen=True)
class Spectra:
    f: np.ndarray
    psd: np.ndarray  # (lines, channels), one-sided
    blocks: int


class LiveCar(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        car: Car | None = None,
        speed: float = 20.0,
        grade: str = "C",
        half: HalfCar | None = None,
        seed: int = 1,
    ) -> None:
        self.car = car or Car()
        self.half = half
        self.speed = float(speed)
        self.grade = grade
        self.seed = seed
        self.clock = StepClock()
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        return 4 if self.half is not None else 2

    @property
    def delay(self) -> int:
        """Knots between the front wheel and the rear (0 for the quarter car)."""
        return round(self.half.wheelbase / DS) if self.half is not None else 0

    def weights(self) -> tuple[float, float]:
        """Each tire's static load (N); the quarter car's rear is its front's."""
        if self.half is not None:
            return self.half.weights
        return self.car.weight, self.car.weight

    def _matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.half is not None:
            return self.half.matrices()
        M, C, K = self.car.matrices()
        return M, C, K, np.array([[0.0], [self.car.tyre]])

    def _build(self) -> None:
        """A, B (a column a wheel's road), and the outputs' rows on [state, input] (`COLUMNS`' channels)."""
        M, C, K, E = self._matrices()
        self.A, self.B = second_order(M, C, K, inputs=E)
        self.h = DS / self.speed
        n, w = self.n, E.shape[1]
        size = 2 * n + w
        rows = np.zeros((6, size))  # body, travel_f, travel_r, tyre_f, tyre_r, pitch
        acc = np.hstack([self.A[n:], self.B[n:]])  # q'' on [z, u]
        if self.half is None:
            rows[0] = acc[0]
            rows[1, 0], rows[1, 1] = 1.0, -1.0
            rows[2] = rows[1]
            rows[3, 1], rows[3, 2 * n] = -self.car.tyre, self.car.tyre
            rows[4] = rows[3]
        else:
            a, b, kt = self.half.front, self.half.rear, self.half.tyre
            rows[0] = acc[0]
            rows[1, :4] = [1.0, a, -1.0, 0.0]
            rows[2, :4] = [1.0, -b, 0.0, -1.0]
            rows[3, 2], rows[3, 2 * n] = -kt, kt
            rows[4, 3], rows[4, 2 * n + 1] = -kt, kt
            rows[5] = acc[1]
        self._rows = rows

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.h, self.A.tobytes())
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    # ------------------------------------------------------------- the run's life
    def reset(self) -> None:
        """Back to the start of the road (the same road, by its seed), at rest on it."""
        self.t = 0.0
        self.distance = 0.0
        self.dropped = 0.0
        self.changed_at = 0.0
        self.edits: list[float] = []
        self.jumps: list[Jump] = []
        self.road = LaidRoad(self.grade, self.seed)
        self._ahead = deque(self.road.take(AHEAD))  # the road laid ahead of the front wheel, nearest first
        self._build()
        self.z = np.zeros(2 * self.n)
        self._behind: deque[float] = deque([0.0] * (self.delay + 1))  # knots from the rear wheel to the front
        self._knot = (0.0, 0.0)  # the road under the wheels now
        self.record = SampleBuffer(len(COLUMNS))
        self.clock.reset()
        self._restart()

    def _restart(self) -> None:
        """What's counted, from now (a change)."""
        self.changed_at = self.t
        self._sums = np.zeros(3)
        self._steps = 0
        self._lifted = 0
        self._samples: list[np.ndarray] = []
        self._held = 0  # samples in `_samples`
        block = 2 ** round(math.log2(BLOCK_SECONDS * self.speed / DS))
        self._welch = WelchSums(block, 3)
        self._buffer = np.empty((0, 3))

    def _change(self) -> None:
        self.mark()
        self._restart()

    # ------------------------------------------------------------- what the reader changes
    def _changed(self, before: tuple[np.ndarray, ...], cause: str) -> None:
        """The car's matrices went from `before` to now: the masses' rule on the rates, the energy booked (the
        stretch kept, so a spring's change books ½ xᵀ ΔK x; the road's heights under the tires unchanged)."""
        n = self.n
        x, v = self.z[:n], self.z[n:]
        M_old, _, K_old, _ = before
        M_new, _, K_new, _ = self._matrices()
        moved = change_masses(np.diag(M_old), np.diag(M_new), v)
        self.z = np.concatenate([x, moved.rates])
        energy = 0.5 * float(x @ (K_new - K_old) @ x) - moved.carried_off - moved.capture_loss
        if energy:
            self.jumps.append(Jump(self.t, energy, cause))
        self._build()
        self._change()

    def set_car(self, car: Car) -> None:
        """The quarter car's m, k, c changed as it drives (see the module); kept for later if the half car's on."""
        if self.half is not None or car == self.car:
            self.car = car
            return
        before = self._matrices()
        self.car = car
        self._changed(before, "the car")

    def set_half(self, half: HalfCar) -> None:
        """The half car's m, k, c, its axles' places changed as it drives (see the module)."""
        if self.half is None or half == self.half:
            return
        if half.wheelbase != self.half.wheelbase:
            self.half = half
            self.set_body(half)
            return
        before = self._matrices()
        self.half = half
        self._changed(before, "the car")

    def set_body(self, half: HalfCar | None) -> None:
        """The quarter car switched for the half car (None: back), set down on the road where it is: at rest on
        its springs, its wheels and body lifted by the road under them."""
        self.half = half
        self._build()
        n = self.n
        front = self._knot[0]
        back = list(self._behind)
        self._behind = deque(([front] * (self.delay + 1 - len(back)) + back)[-(self.delay + 1) :])
        rear = self._behind[0] if half is not None else front
        self._knot = (front, rear)
        self.z = np.zeros(2 * n)
        self.z[:n] = self._rest(front, rear)
        self._change()

    def _rest(self, front: float, rear: float) -> np.ndarray:
        """q at rest on the springs over road heights front and rear: K q = E u."""
        _, _, K, E = self._matrices()
        u = np.array([front]) if self.half is None else np.array([front, rear])
        return np.linalg.solve(K, E @ u)

    def set_speed(self, speed: float) -> None:
        """Another speed: another step (the road goes on); the counts restart."""
        if speed == self.speed:
            return
        self.speed = float(speed)
        self._build()
        self._change()

    def set_grade(self, grade: str) -> None:
        """Another class of road from here on; the counts restart."""
        if grade == self.grade:
            return
        self.grade = grade
        self.road.grade = grade
        self._change()

    def bump(self, height: float = 0.05, length: float = 0.5) -> None:
        """A bump laid on the road `AHEAD` knots on, where the road ahead drawn ends: the car meets it soon."""
        self.road.lay_bump(height, length)
        self.mark()

    # ------------------------------------------------------------- stepping
    def step_size(self) -> float:
        return self.h

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Drive on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the
        steps taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        self._ahead.extend(self.road.take(steps))
        front = np.concatenate([[self._knot[0]], [self._ahead.popleft() for _ in range(steps)]])
        if self.half is not None:
            behind = np.concatenate([np.array(self._behind), front[1:]])
            rear = behind[: steps + 1]
            u = np.column_stack([front, rear])
            self._behind = deque(behind[-(self.delay + 1) :])
        else:
            u = front[:, None]
        Phi, G0, G1 = self._update()
        z = foh.run(Phi, G0, G1, u, self.z)
        zu = np.hstack([z[1:], u[1:]])
        out = zu @ self._rows.T  # (steps, 6)
        t = self.t + self.h * np.arange(1, steps + 1)
        q = np.zeros((steps, 4))
        if self.half is None:
            q[:, 0], q[:, 2] = z[1:, 0], z[1:, 1]
        else:
            q[:] = z[1:, :4]
        rear_road = u[1:, -1]
        self.record.extend(t, np.column_stack([u[1:, 0], rear_road, out[:, :5], out[:, 5], q]))
        self._count(out)
        self.z = z[-1]
        self._knot = (float(u[-1, 0]), float(u[-1, -1]))
        self.t = float(t[-1])
        self.distance += steps * DS
        return steps

    def _count(self, out: np.ndarray) -> None:
        channels = out[:, [0, 1, 3]]
        self._sums += np.sum(channels**2, axis=0)
        self._steps += len(out)
        self._lifted += int(np.sum(out[:, 3] < -self.weights()[0]))
        self._buffer = np.vstack([self._buffer, channels])
        self._welch.add(self._buffer)
        drop = self._welch.next_start
        if drop:
            self._buffer = self._buffer[drop:]
            self._welch.next_start = 0

    # ------------------------------------------------------------- what's drawn
    def under(self) -> tuple[float, float]:
        """The road's height under the front wheel and the rear now (m)."""
        return self._knot

    def ahead(self) -> np.ndarray:
        """The road laid ahead of the front wheel (m), a knot every `DS`, nearest first."""
        return np.fromiter(self._ahead, float, len(self._ahead))

    @property
    def fs(self) -> float:
        return 1.0 / self.h

    def rms(self) -> np.ndarray:
        """Each channel's RMS since the last change (`CHANNELS`); zeros before a step."""
        return np.sqrt(self._sums / self._steps) if self._steps else np.zeros(3)

    def lift(self) -> float:
        """The share of the time since the last change that the front tire's dynamic load was below minus its
        static load: off the road (were it free to leave)."""
        return self._lifted / self._steps if self._steps else 0.0

    def blocks(self) -> int:
        """Welch blocks averaged since the last change."""
        return self._welch.count

    def block_seconds(self) -> float:
        """A Welch block's length (s)."""
        return self._welch.block * self.h

    def counted(self) -> float:
        """Seconds counted since the last change."""
        return self._steps * self.h

    def spectra(self) -> Spectra | None:
        """Each channel's PSD by Welch since the last change; None before a whole block."""
        s = self._welch.spectra(self.fs)
        if s is None:
            return None
        psd = np.real(np.einsum("fii->fi", s.G))
        return Spectra(s.freqs, psd, s.blocks)

    def transfer(self, f: np.ndarray) -> np.ndarray:
        """Each channel per unit road height under the front wheel (channels, lines): the rear wheel's input, for
        the half car, the wheelbase's delay behind, e^{−iωL/v}."""
        f = np.asarray(f, dtype=float)
        n = self.n
        w = TWO_PI * f
        rows = self._rows[[0, 1, 3]]
        Cx, Du = rows[:, : 2 * n], rows[:, 2 * n :]
        lam, V = np.linalg.eig(self.A)
        VB = np.linalg.solve(V, self.B)  # modal inputs
        CV = Cx @ V
        # H(iω) = C V (iω − Λ)⁻¹ V⁻¹ B + D, a column an input
        inv = 1.0 / (1j * w[:, None] - lam[None, :])  # (lines, states)
        H = np.einsum("cs,fs,si->fci", CV, inv, VB) + Du[None, :, :]
        if self.half is None:
            return H[:, :, 0].T
        L = self.half.wheelbase
        return (H[:, :, 0] + H[:, :, 1] * np.exp(-1j * w * L / self.speed)[:, None]).T

    def prediction(self, f: np.ndarray) -> np.ndarray:
        """Each channel's exact PSD (channels, lines): |H|² times the road's PSD as it's laid."""
        return np.abs(self.transfer(f)) ** 2 * road_psd(self.grade, self.speed, f)[None, :]
