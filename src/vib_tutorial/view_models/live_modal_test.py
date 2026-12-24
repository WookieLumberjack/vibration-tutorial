"""The Virtual modal test's live run (#478 Phase 5): the chain struck by a hammer or driven by a shaker at one mass,
accelerometers on the masses the reader picks, the FRF averaged block by block as it runs.

**The chain.** The Simulation page's chain, stepped by the exact first-order-hold update (`core/foh.py`) with the
force as the FOH input, linear between steps; with friction on any mass, by `Simulator.drive`, stick-slip and all.
The step is a whole fraction of the sampling interval (`steps_a_sample`): at least `MIN_STEPS` a sample, and
`STEPS_A_BLOW` across a hammer's blow, so the samples fall on steps. An accelerometer reads its mass's acceleration,
a = (f − C v − K x)/m on that row, exact at every step.

**The force.** A hammer's blow is a half-sine of `Measurement.blow` N over `Measurement.tip` s (a hard tip is
short, a soft one long), its knots the half-sine at each step. `hit()` strikes at the next step; with
`Measurement.auto` the hammer strikes again once the block is full and the last blow's ring has died away
(`settle_time`), as a tester waits: a short block cuts the ring off (leakage), but the next blow never lands on it.
Struck once a block, back to back, the response would be periodic in the block, and no block would leak. A shaker's force is a random signal at the sample rate, linear between its
samples (RMS `Measurement.shaker`): on all the time (`Exciter.RANDOM`), or for the first `Measurement.burst` of each
block (`Exciter.BURST`).

**What's measured.** Every channel (the force, and each accelerometer) goes through its own anti-alias filter, an
8-pole Butterworth at f_s/2.56 (`core/signals.anti_alias`, as Signals'), stepped by the FOH update on the channel
as stepped (exact for the force, which is linear between steps; to the step's second order for an acceleration),
and is sampled at f_s (`sample_rate`: the band f_s/2.56 clears the chain's highest mode by 25 %). The same filter on
the force and the response cancels in their ratio. The blocks are cut from the samples: a hammer's from
`PRETRIGGER` samples before each blow (a second blow inside a block rejects it, `rejected`, and the block starts
again from that blow); continuous random's half overlapping, once the chain has settled (`core/measurement.
settle_time`); burst random's back to back, each starting with its burst. Each block is kept noise-free, with its
own unit noise, so `processing` (the window, the estimator, the noise on each channel) can change without measuring
again: `estimate()` averages the kept blocks' spectra under it (H1 or H2, and the coherence), as
`core/measurement.FrfEstimator` does. After `Measurement.averages` blocks the estimate is done (`done`): the hammer
stops, the shaker runs on.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_system(system)`: m, k, c (or friction) changed as it runs, by `Simulator.set_system`'s rules (a heavier mass
  keeps its momentum, a spring's change keeps the stretch); the blocks start again, marked (they're of another
  chain now). Another number of masses is another chain: `reset`.
- `set_measurement(test)`: another exciter, mass, sensors, tip, block or number of averages: the blocks start
  again, marked; the chain rings on.
- `set_processing(p)`: reprocesses the blocks kept; nothing restarts.
- `hit()`: a blow at the next step (a hammer test); `restart()`: measure again, the chain as it is.

Working on it: Qt-free (the package's docstring); `tests/test_live_modal_test.py` checks the estimate against the
exact FRF, a blow's spectrum, the double hit, the settling, burst random, friction's force-dependence, a live change
and reprocessing.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.forcing import ForceController, ForceSettings
from ..core.measurement import (
    PRETRIGGER,
    Estimate,
    Estimator,
    MeasurementSettings,
    Processing,
    Response,
    add_noise,
    block_windows,
    settle_time,
    transfer,
)
from ..core.modal import TWO_PI, ModalResult, modal_analysis
from ..core.model import ChainSystem, change_masses, state_space
from ..core.signals import FILTER_POLES, FILTER_RATIO, anti_alias
from ..core.simulator import Simulator
from ..core.stepping import StepClock
from .live_run import LiveRun
from .record import SampleBuffer

MIN_STEPS = 7  # steps a sample: 16 a period of the filters' corner, f_s/2.56
STEPS_A_BLOW = 8  # steps across a hammer's blow, at least
CLEARANCE = 1.25  # the band f_s/2.56 over the chain's highest mode
MAX_STEPS = 200_000  # in one `advance`
OVERLAP = 0.5  # continuous random's blocks
BLOCKS = (256, 512, 1024, 2048, 4096, 8192)


class Exciter(enum.Enum):
    HAMMER = "Impact hammer"
    RANDOM = "Shaker, random"
    BURST = "Shaker, burst random"


@dataclass(frozen=True)
class Measurement:
    """What's measured, and how: a change starts the blocks again."""

    exciter: Exciter = Exciter.HAMMER
    at: int = 0  # the mass struck or shaken
    sensors: tuple[int, ...] = ()  # the masses with an accelerometer; (): every mass
    tip: float = 0.05  # s: a blow's length
    blow: float = 100.0  # N: a blow's peak
    shaker: float = 10.0  # N RMS
    burst: float = 0.5  # of a block, the shaker on
    auto: bool = True  # the hammer strikes again once the block is full and the ring has died away
    block: int = 2048  # samples
    averages: int = 5


def sample_rate(result: ModalResult) -> float:
    """f_s (Hz): the band f_s/2.56 clears the highest mode by `CLEARANCE`, rounded up to two figures."""
    top = max((m.fn_hz for m in result.complex_modes if m.is_oscillatory), default=1.0)
    need = CLEARANCE * top * FILTER_RATIO
    scale = 10.0 ** (math.floor(math.log10(need)) - 1)
    return math.ceil(need / scale - 1e-9) * scale


def steps_a_sample(fs: float, test: Measurement) -> int:
    """Steps a sampling interval: `MIN_STEPS`, and `STEPS_A_BLOW` across a blow."""
    return max(MIN_STEPS, math.ceil(STEPS_A_BLOW / (test.tip * fs) - 1e-9))


def _filters(fs: float, channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A filter a channel, as one state space (A, B, C): block-diagonal, an input and an output a channel."""
    a, b, c = anti_alias(fs, FILTER_POLES, FILTER_RATIO)
    p = FILTER_POLES
    A = np.zeros((p * channels, p * channels))
    B = np.zeros((p * channels, channels))
    C = np.zeros((channels, p * channels))
    for j in range(channels):
        s = slice(j * p, (j + 1) * p)
        A[s, s], B[s, j], C[j, s] = a, b, c
    return A, B, C


class LiveModalTest(LiveRun):
    """The run (see the module)."""

    def __init__(
        self, system: ChainSystem, test: Measurement | None = None, processing: Processing | None = None, seed: int = 1
    ) -> None:
        self.system = system
        self.test = self._fit(test or Measurement(), system.n)
        self.processing = processing or Processing()
        self.seed = seed
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @staticmethod
    def _fit(test: Measurement, n: int) -> Measurement:
        """The test on a chain of n masses: its mass and sensors on it."""
        sensors = tuple(sorted({s for s in test.sensors if 0 <= s < n}))
        return replace(test, at=min(max(test.at, 0), n - 1), sensors=sensors if test.sensors else ())

    @property
    def n(self) -> int:
        return self.system.n

    @property
    def sensors(self) -> tuple[int, ...]:
        return self.test.sensors or tuple(range(self.n))

    @property
    def nonlinear(self) -> bool:
        return bool(np.any(self.system.friction > 0))

    def _build(self) -> None:
        """The sample rate, the step, the chain's update, the accelerometers' rows and the filters."""
        self.result = modal_analysis(self.system)
        self.fs = sample_rate(self.result)
        self.per = steps_a_sample(self.fs, self.test)
        self.h = 1.0 / (self.per * self.fs)
        A, B = state_space(self.system)
        n = self.n
        self.A, self.b = A, B[:, self.test.at]
        rows = list(self.sensors)
        self._acc_rows = A[n + np.array(rows)]  # a = row · z + b · f
        self._acc_b = self.b[n + np.array(rows)]
        self._fA, self._fB, self._fC = _filters(self.fs, 1 + len(rows))
        self._sim: Simulator | None = None
        if self.nonlinear:
            self._sim = Simulator(self.system, ForceController(ForceSettings(target=self.test.at)))

    def _chain_update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("chain", self.A.tobytes(), self.b.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.b[:, None], self.h))

    def _filter_update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("filters", self._fA.shape[0], self.fs, self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self._fA, self._fB, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, nothing measured."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._rng = np.random.default_rng(self.seed)
        self._step = 0  # steps taken since the reset: a sample at every `per`-th
        self._build()
        self.z = np.zeros(2 * self.n)
        self.accel = np.zeros(self.n)  # each mass's acceleration now (m/s²)
        self.record = SampleBuffer(2 + 2 * self.n)  # f, the filtered force, each mass's x, then its a (sensors: 0)
        self._filters_reset()
        self._knot = 0.0
        self._restart()

    def _filters_reset(self) -> None:
        self.zf = np.zeros(self._fA.shape[0])
        self._last_channels = np.zeros(self._fA.shape[0] // FILTER_POLES)

    def _restart(self) -> None:
        """Measure from now: no blocks, no captures; the chain and the filters ring on."""
        self.blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []  # f, x, unit noises
        self.rejected = 0
        self.hits: list[int] = []  # the blows' first steps (since the reset), the ones still acting
        self._blows_due: list[int] = []  # the samples of blows placed whose samples haven't come yet
        self._samples = np.zeros((0, 1 + len(self.sensors)))
        self._first = self._step // self.per + 1  # the sample index of `_samples`' first row
        self._capture: int | None = None  # the sample a block starts at, being filled
        self._started = 0  # blocks started (captured, being captured)
        self._next_hit: int | None = None
        self._source: dict[int, float] = {}  # the shaker's samples, by sample index
        self._sums: tuple[Processing, int, np.ndarray, np.ndarray, np.ndarray] | None = None
        t = self.test
        if t.exciter is Exciter.HAMMER:
            if t.auto:
                self._next_hit = self._step + 1
        elif t.exciter is Exciter.RANDOM:
            self._capture = self._first + math.ceil(settle_time(self.result) * self.fs)
        else:
            self._capture = self._first  # each block starts with its burst
        self._origin = self._first

    def restart(self) -> None:
        """Measure again (the run bar's Reset keeps the chain; this keeps it ringing)."""
        self.mark_change()
        self._restart()

    def set_system(self, system: ChainSystem) -> None:
        """A live change (see the module); another number of masses is another chain."""
        if system.same_as(self.system):
            return
        if system.n != self.n:
            self.system = system
            self.test = self._fit(self.test, system.n)
            self.reset()
            return
        n = self.n
        z = self.z.copy()
        z[n:] = change_masses(self.system.masses, system.masses, z[n:]).rates
        fs = self.fs
        self.system = system
        self._build()
        self.z = z
        if self._sim is not None:
            self._sim.state = z.copy()
            self._sim._u = self._knot
        if self.fs != fs:
            self._filters_reset()
        self.mark_change()
        self._restart()

    def set_measurement(self, test: Measurement) -> None:
        test = self._fit(test, self.n)
        if test == self.test:
            return
        old = (self.test.at, self.sensors, self.fs, self.per)
        self.test = test
        self._build()
        if self._sim is not None:
            self._sim.state = self.z.copy()
            self._sim._u = self._knot
        if (test.at, self.sensors, self.fs, self.per) != old:
            self._filters_reset()
        self.mark_change()
        self._restart()

    def set_processing(self, processing: Processing) -> None:
        self.processing = processing

    def hit(self) -> None:
        """A blow at the next step (a hammer test only)."""
        if self.test.exciter is Exciter.HAMMER:
            self._next_hit = self._step + 1

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    @property
    def done(self) -> bool:
        return len(self.blocks) >= self.test.averages

    def _blows(self, steps: int) -> np.ndarray:
        """The hammer's knots for the next `steps` steps, the blows scheduled among them placed (and the next
        scheduled after each, with `Measurement.auto`)."""
        first, last = self._step + 1, self._step + steps
        t = self.test
        span = math.ceil(t.tip / self.h)
        while self._next_hit is not None and self._next_hit <= last:
            s = self._next_hit
            self.hits.append(s)
            self._blows_due.append(math.ceil(s / self.per))
            self._next_hit = None
            self._started += 1
            if t.auto and self._started < t.averages:
                self._next_hit = s + max(t.block * self.per, math.ceil(settle_time(self.result) / self.h))
        self.hits = [s for s in self.hits if s + span >= first]
        k = np.arange(first, last + 1)
        u = np.zeros(steps)
        for s in self.hits:
            tau = (k - s) * self.h
            on = (tau > 0) & (tau < t.tip)
            u[on] += t.blow * np.sin(math.pi * tau[on] / t.tip)
        return u

    def _shaken(self, steps: int) -> np.ndarray:
        """The shaker's knots: its signal at each sample, linear between, gated to each block's burst."""
        first, last = self._step + 1, self._step + steps
        lo, hi = first // self.per, last // self.per + 1
        for i in range(lo, hi + 1):
            if i not in self._source:
                self._source[i] = self.test.shaker * float(self._rng.standard_normal())
        for i in [i for i in self._source if i < lo]:
            del self._source[i]
        values = np.array([self._source[i] for i in range(lo, hi + 1)])
        if self.test.exciter is Exciter.BURST:
            on = round(self.test.burst * self.test.block)
            index = np.arange(lo, hi + 1)
            values = values * (((index - self._origin) % self.test.block) < on)
        k = np.arange(first, last + 1)
        at, frac = k // self.per - lo, (k % self.per) / self.per
        return values[at] * (1.0 - frac) + values[np.minimum(at + 1, hi - lo)] * frac

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        u = self._blows(steps) if self.test.exciter is Exciter.HAMMER else self._shaken(steps)
        n = self.n
        if self._sim is not None:
            z, a = self._sim.drive(u, self.h)
            acc = a[:, list(self.sensors)]
            self.accel = a[-1].copy()
        else:
            Phi, G0, G1 = self._chain_update()
            z = foh.run(Phi, G0, G1, np.concatenate([[self._knot], u]), self.z)[1:]
            acc = z @ self._acc_rows.T + u[:, None] * self._acc_b[None, :]
            self.accel = self.A[n:] @ z[-1] + self.b[n:] * u[-1]
        channels = np.column_stack([u, acc])
        Phi, G0, G1 = self._filter_update()
        zf = foh.run(Phi, G0, G1, np.vstack([self._last_channels, channels]), self.zf)[1:]
        measured = zf @ self._fC.T
        k = self._step + np.arange(1, steps + 1)
        t = self.t + np.arange(1, steps + 1) * self.h  # on from now: a live change can change h
        every = np.zeros((steps, n))
        every[:, list(self.sensors)] = acc
        self.record.extend(t, np.column_stack([u, measured[:, 0], z[:, :n], every]))
        on = k % self.per == 0
        if np.any(on):
            self._take(k[on] // self.per, measured[on])
        self.z, self.zf = z[-1].copy(), zf[-1].copy()
        self._knot, self._last_channels = float(u[-1]), channels[-1].copy()
        self._step += steps
        self.t = float(t[-1])
        return steps

    def _take(self, index: np.ndarray, samples: np.ndarray) -> None:
        """New samples: blocks cut from them, a blow inside one rejecting it."""
        self._samples = np.vstack([self._samples, samples])
        while self._blows_due and self._blows_due[0] <= index[-1]:
            self._blow_at(self._blows_due.pop(0))
        self._cut()
        keep = index[-1] + 1 - PRETRIGGER  # a blow's block starts before it
        if self._capture is not None:
            keep = min(keep, self._capture)
        drop = max(0, keep - self._first)
        self._samples = self._samples[drop:]
        self._first += drop

    def _blow_at(self, sample: int) -> None:
        """A blow at this sample: a block starts `PRETRIGGER` before it, unless one being filled has it inside."""
        start = sample - PRETRIGGER
        if self._capture is not None:
            end = self._capture + self.test.block
            if sample >= end:
                self._cut()
            elif self._capture < start:
                self.rejected += 1  # a second blow inside the block
        if self.done:
            self._capture = None
            return
        self._capture = max(start, self._first)

    def _cut(self) -> None:
        """Cut every block the samples now hold."""
        t = self.test
        while self._capture is not None and self._capture + t.block <= self._first + len(self._samples):
            if self.done:
                self._capture = None
                return
            i = self._capture - self._first
            assert i >= 0, "the samples are kept from the block being filled"
            block = self._samples[i : i + t.block]
            rng = np.random.default_rng([self.seed, len(self.blocks), self.rejected])
            nf = rng.standard_normal(t.block)
            nx = rng.standard_normal((t.block, block.shape[1] - 1))
            self.blocks.append((block[:, 0].copy(), block[:, 1:].copy(), nf, nx))
            if t.exciter is Exciter.HAMMER:
                self._capture = None
            elif t.exciter is Exciter.RANDOM:
                self._capture += round(t.block * (1.0 - OVERLAP))
            else:
                self._capture += t.block

    # ------------------------------------------------------------- what's drawn
    def settings(self) -> MeasurementSettings:
        """The test as `core/measurement` describes one (for its windows)."""
        return MeasurementSettings(fs=self.fs, block=self.test.block, tip_width=self.test.tip)

    def filling(self) -> np.ndarray:
        """The block being filled so far: its samples (rows: the force, then each sensor), empty if none is."""
        if self._capture is None or self.done:
            return np.zeros((0, 1 + len(self.sensors)))
        i = max(0, self._capture - self._first)
        return self._samples[i : i + self.test.block]

    @property
    def force(self) -> float:
        """The force on the struck or shaken mass now (N)."""
        return self._knot

    def filled(self) -> float:
        """How full the block being filled is (0 … 1); 0 between a hammer's blocks, 1 when done."""
        if self.done:
            return 1.0
        if self._capture is None:
            return 0.0
        have = self._first + len(self._samples) - self._capture
        return min(max(have, 0), self.test.block) / self.test.block

    def estimate(self) -> Estimate | None:
        """The FRF (accelerance at each sensor) from the blocks kept, under `processing`; None before the first."""
        if not self.blocks:
            return None
        p = self.processing
        w_f, w_x = block_windows(self.settings(), p)
        if self._sums is None or self._sums[0] != p or self._sums[1] > len(self.blocks):
            nbins = self.test.block // 2 + 1
            s = len(self.sensors)
            self._sums = (replace(p), 0, np.zeros(nbins), np.zeros((nbins, s), dtype=complex), np.zeros((nbins, s)))
        _, count, Sff, Sxf, Sxx = self._sums
        for b in range(count, len(self.blocks)):
            f, x = add_noise(*self.blocks[b], p)
            F = np.fft.rfft(w_f * f)
            X = np.fft.rfft(w_x[:, None] * x, axis=0)
            Sff += np.abs(F) ** 2
            Sxf += X * F.conj()[:, None]
            Sxx += np.abs(X) ** 2
        self._sums = (self._sums[0], len(self.blocks), Sff, Sxf, Sxx)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = Sxf / Sff[:, None] if p.estimator is Estimator.H1 else Sxx / Sxf.conj()
            coherence = np.abs(Sxf) ** 2 / (Sff[:, None] * Sxx)
        last = add_noise(*self.blocks[-1], p)
        return Estimate(
            freqs=np.fft.rfftfreq(self.test.block, 1.0 / self.fs),
            H=H,
            coherence=coherence,
            count=len(self.blocks),
            t=np.arange(self.test.block) / self.fs,
            f=last[0],
            x=last[1],
            response_window=w_x,
            response=Response.ACCELERATION,
        )

    def truth(self, freqs: np.ndarray) -> np.ndarray:
        """The exact accelerance (m/s² per N) at each sensor, the force at `Measurement.at`, friction left out:
        (F, sensors)."""
        w = TWO_PI * np.asarray(freqs, dtype=float)
        H = transfer(self.system, 1j * w, self.test.at)[:, list(self.sensors)]
        return -(w * w)[:, None] * H

    def lines_across(self) -> list[float]:
        """Each mode's lines across its half-power width, 2ζf_n/Δf (C-15: four or more)."""
        df = self.fs / self.test.block
        return [2.0 * m.zeta_modal * m.fn_hz / df for m in self.result.modes]
