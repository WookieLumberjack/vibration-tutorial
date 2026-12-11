"""Operational modal analysis's live run (#478 Phase 5): the chain shaken by forces nobody measures, accelerometers on
the masses the reader picks, the responses' cross-spectral matrix averaged block by block as it runs.

It builds on the Virtual modal test's run (`live_modal_test`): the same chain, step, accelerometers, anti-alias
filters and sample rate (`sample_rate`, `steps_a_sample`, `_filters`), but no force channel: OMA has only the
responses.

**The ambient forces.** Independent random forces on every mass, or on one (`Ambient.at`), each a white signal at the
sample rate, linear between its samples (`Ambient.level` N RMS), so stepping it by the FOH update is exact. Low-passed
(`Colour.LOW_PASS`), each goes through a second-order Butterworth low-pass at `Ambient.corner_hz`, carried as two
states a force beside the chain's, so that is exact too. A machine running (`Ambient.machine_hz` > 0) adds a sine of
`Ambient.machine_force` N on m1, its knots the sine at each step. The forces are drawn on the free body but never
measured.

**What's measured.** Each accelerometer reads its mass's acceleration, a = (f − C v − K x)/m on that row, exact at
every step, through its own 8-pole anti-alias filter at f_s/2.56, sampled at f_s. The record starts once the chain
has settled from rest (`core/measurement.settle_time`, as continuous random's blocks wait on the Virtual modal test)
and runs for `Ambient.duration` s, then is done (`done`): the chain runs on, unrecorded. Each sample is kept
noise-free with its own unit noise, so the sensor noise (`OmaProcessing.noise`, a share of each channel's RMS) and
the block can change without recording again.

**Welch, live.** Every half-overlapping Hann block of `OmaProcessing.block` samples the record holds is added to the
responses' cross-spectral matrix as it comes in (`spectra()`: `core/oma.Spectra`, the same scaling as
`core/oma.cross_spectra`, so `core/oma.fdd` takes it), so FDD's first singular value builds up as the reader
watches. The noise level is the record's RMS so far, fixed when a block is added; a change of processing adds every
block again with the record's RMS. `measured()` is the whole record with its noise, for EFDD's kurtosis and SSI.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_system(system)`: m, k, c changed as it runs, by `Simulator.set_system`'s rules (a heavier mass keeps its
  momentum, a spring's change keeps the stretch); the record starts again, marked (it's of another chain now),
  without waiting to settle: the reader's change is part of what the record sees. Another number of masses is
  another chain: `reset`. Friction is left out: OMA needs the chain linear.
- `set_ambient(ambient)`: other forces, sensors or record length: the record starts again, marked; the chain runs
  on (a longer record only goes on, the samples kept).
- `set_processing(p)`: the noise or the block: the blocks are added again; nothing restarts.
- `restart()`: record again, the chain as it is; `reset()`: back to t = 0 at rest.

Working on it: Qt-free (the package's docstring); `tests/test_live_oma.py` checks the live spectra against
`core/oma.cross_spectra` on the same record and against the exact H G Hᴴ, FDD's peaks and EFDD's damping against
the exact modes, a force at a node, the machine's sine, the live changes and reprocessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.measurement import settle_time
from ..core.modal import TWO_PI, modal_analysis
from ..core.model import ChainSystem, change_masses, state_space
from ..core.oma import Colour, Spectra
from ..core.stepping import StepClock
from .live_modal_test import MIN_STEPS, _filters, sample_rate
from .live_run import LiveRun
from .record import SampleBuffer

MAX_STEPS = 200_000  # in one `advance`
OVERLAP = 0.5  # Welch's blocks
BLOCKS = (512, 1024, 2048, 4096, 8192)
MAX_RECORD = 20_000.0  # s


@dataclass(frozen=True)
class Ambient:
    """What shakes the chain and what's measured: a change records again."""

    at: int | None = None  # the mass the random forces act on; None: every mass
    colour: Colour = Colour.WHITE
    corner_hz: float = 5.0  # a low-pass's corner
    level: float = 1.0  # N RMS, each random force's
    machine_hz: float = 0.0  # a machine running: a sine on m1 (0: none)
    machine_force: float = 1.0  # N, its amplitude
    sensors: tuple[int, ...] = ()  # the masses with an accelerometer; (): every mass
    duration: float = 3600.0  # s, the record's length: 34 blocks of 4096 at 20 Hz


@dataclass(frozen=True)
class OmaProcessing:
    """How the record is read: a change only reprocesses it."""

    block: int = 4096  # samples, Welch's
    noise: float = 0.02  # each sensor's noise, a share of its channel's RMS


@dataclass(frozen=True)
class _Running:
    """The blocks added so far, under the processing they were added with: the sums and the next block's start."""

    processing: OmaProcessing
    G: np.ndarray  # (lines, s, s), unscaled Σ Y Yᴴ
    count: int
    next_start: int  # the record's sample the next block starts at


class LiveOma(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        system: ChainSystem,
        ambient: Ambient | None = None,
        processing: OmaProcessing | None = None,
        seed: int = 1,
    ) -> None:
        self.system = ChainSystem(system.masses, system.stiffness, system.damping)
        self.ambient = self._fit(ambient or Ambient(), system.n)
        self.processing = processing or OmaProcessing()
        self.seed = seed
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.records = 0  # the records begun: what's worked out from one is stale once this moves on
        self.reset()

    # ------------------------------------------------------------- the model
    @staticmethod
    def _fit(ambient: Ambient, n: int) -> Ambient:
        """The forces and sensors on a chain of n masses."""
        at = None if ambient.at is None else min(max(ambient.at, 0), n - 1)
        sensors = tuple(sorted({s for s in ambient.sensors if 0 <= s < n}))
        duration = min(max(ambient.duration, 1.0), MAX_RECORD)
        return replace(ambient, at=at, sensors=sensors if ambient.sensors else (), duration=duration)

    @property
    def n(self) -> int:
        return self.system.n

    @property
    def sensors(self) -> tuple[int, ...]:
        return self.ambient.sensors or tuple(range(self.n))

    @property
    def forced(self) -> list[int]:
        """The masses the random forces act on."""
        return list(range(self.n)) if self.ambient.at is None else [self.ambient.at]

    @property
    def streams(self) -> int:
        """The random forces' streams."""
        return len(self.forced)

    def _build(self) -> None:
        """The sample rate, the step, the chain's update with the forces' filters, and the accelerometers' rows.

        The state is the chain's x and v, then each low-passed force's two filter states; the inputs are the random
        streams (into the filters, or straight onto their masses), then the machine's sine on m1."""
        self.result = modal_analysis(self.system)
        self.fs = sample_rate(self.result)
        self.per = MIN_STEPS  # no blow to resolve
        self.h = 1.0 / (self.per * self.fs)
        n, a = self.n, self.ambient
        A, B = state_space(self.system)
        k = self.streams
        lp = a.colour is Colour.LOW_PASS
        size = 2 * n + (2 * k if lp else 0)
        Az = np.zeros((size, size))
        Bz = np.zeros((size, k + 1))
        Az[: 2 * n, : 2 * n] = A
        Bz[: 2 * n, k] = B[:, 0]  # the machine on m1
        force = np.zeros((n, size + k + 1))  # each mass's ambient force from [state, inputs]
        if lp:
            wc = TWO_PI * a.corner_hz
            for j, mass in enumerate(self.forced):
                i = 2 * n + 2 * j  # the filter's states: y and y'
                Az[i, i + 1] = 1.0
                Az[i + 1, i], Az[i + 1, i + 1] = -wc * wc, -math.sqrt(2.0) * wc
                Bz[i + 1, j] = wc * wc
                Az[: 2 * n, i] += B[:, mass]  # its output, y, pushes its mass
                force[mass, i] = 1.0
        else:
            for j, mass in enumerate(self.forced):
                Bz[: 2 * n, j] = B[:, mass]
                force[mass, size + j] = 1.0
        force[0, size + k] += 1.0
        self.A, self.B = Az, Bz
        self._force_rows = force  # f = rows · [z, u]
        self._acc = np.hstack([Az[n : 2 * n], Bz[n : 2 * n]])  # a = rows · [z, u]
        self._fA, self._fB, self._fC = _filters(self.fs, len(self.sensors))

    def _chain_update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("chain", self.A.tobytes(), self.B.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    def _filter_update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = ("filters", self._fA.shape[0], self.fs, self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self._fA, self._fB, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, nothing recorded."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._rng = np.random.default_rng(self.seed)
        self._step = 0
        self._build()
        self.z = np.zeros(self.A.shape[0])
        self.accel = np.zeros(self.n)
        self.forces = np.zeros(self.n)  # each mass's ambient force now (N)
        self.record = SampleBuffer(3 * self.n)  # each mass's ambient force, x, then a
        self._source: dict[int, np.ndarray] = {}
        self._knots = np.zeros(self.B.shape[1])
        self.zf = np.zeros(self._fA.shape[0])
        self._last = np.zeros(len(self.sensors))
        self._restart(settle_time(self.result))

    def _restart(self, wait: float = 0.0) -> None:
        """Record from `wait` s on (from the next sample): nothing kept yet; the chain and the filters run on."""
        self.records += 1
        self._start = self._step // self.per + 1 + math.ceil(wait * self.fs)  # the record's first sample index
        self.y = np.zeros((0, len(self.sensors)))  # the record, noise-free
        self.unit_noise = np.zeros((0, len(self.sensors)))
        self._noise_rng = np.random.default_rng([self.seed, len(self.edits)])
        self._running: _Running | None = None

    def restart(self) -> None:
        """Record again from now, the chain as it is."""
        self.mark_change()
        self._restart()

    def set_system(self, system: ChainSystem) -> None:
        """A live change (see the module); another number of masses is another chain."""
        system = ChainSystem(system.masses, system.stiffness, system.damping)
        if system.same_as(self.system):
            return
        if system.n != self.n:
            self.system = system
            self.ambient = self._fit(self.ambient, system.n)
            self.reset()
            return
        n = self.n
        z = self.z.copy()
        z[n : 2 * n] = change_masses(self.system.masses, system.masses, z[n : 2 * n]).rates
        fs = self.fs
        self.system = system
        self._build()
        self.z = z
        if self.fs != fs:
            self.zf = np.zeros(self._fA.shape[0])
            self._last = np.zeros(len(self.sensors))
            self._source.clear()
        self.mark_change()
        self._restart()

    def set_ambient(self, ambient: Ambient) -> None:
        """Other forces, sensors or record length (see the module)."""
        ambient = self._fit(ambient, self.n)
        if ambient == self.ambient:
            return
        longer = replace(ambient, duration=self.ambient.duration) == self.ambient
        old = (self.forced, self.ambient.colour, self.sensors)
        self.ambient = ambient
        if longer:  # the record only goes on, or stops sooner
            if self.y.shape[0] > self.wanted:
                self.y, self.unit_noise = self.y[: self.wanted], self.unit_noise[: self.wanted]
                self._running = None
            return
        z = self.z
        self._build()
        if (self.forced, ambient.colour, self.sensors) != old:  # the state's filters or the channels changed
            self.z = np.concatenate([z[: 2 * self.n], np.zeros(self.A.shape[0] - 2 * self.n)])
            self._source.clear()
            self._knots = np.zeros(self.B.shape[1])
            self.zf = np.zeros(self._fA.shape[0])
            self._last = np.zeros(len(self.sensors))
        self.mark_change()
        self._restart()

    def set_processing(self, processing: OmaProcessing) -> None:
        if processing != self.processing:
            self.processing = processing
            self._running = None

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    @property
    def wanted(self) -> int:
        """The record's samples, all told."""
        return round(self.ambient.duration * self.fs)

    @property
    def done(self) -> bool:
        return self.y.shape[0] >= self.wanted

    def filled(self) -> float:
        """How much of the record is in (0 … 1)."""
        return min(self.y.shape[0] / self.wanted, 1.0)

    @property
    def settling(self) -> float:
        """Seconds still to wait before the record starts (0 once it has)."""
        return max(0.0, (self._start - self._step / self.per) / self.fs)

    def _random(self, steps: int) -> np.ndarray:
        """The random streams' knots for the next `steps` steps: a sample at each sampling instant, linear between."""
        first, last = self._step + 1, self._step + steps
        lo, hi = first // self.per, last // self.per + 1
        k = self.streams
        for i in range(lo, hi + 1):
            if i not in self._source:
                self._source[i] = self.ambient.level * self._rng.standard_normal(k)
        for i in [i for i in self._source if i < lo]:
            del self._source[i]
        values = np.array([self._source[i] for i in range(lo, hi + 1)])
        idx = np.arange(first, last + 1)
        at, frac = idx // self.per - lo, ((idx % self.per) / self.per)[:, None]
        return values[at] * (1.0 - frac) + values[np.minimum(at + 1, hi - lo)] * frac

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        a = self.ambient
        k = self._step + np.arange(1, steps + 1)
        t = k * self.h
        u = np.zeros((steps, self.B.shape[1]))
        u[:, : self.streams] = self._random(steps)
        if a.machine_hz > 0:
            u[:, -1] = a.machine_force * np.sin(TWO_PI * a.machine_hz * t)
        Phi, G0, G1 = self._chain_update()
        z = foh.run(Phi, G0, G1, np.vstack([self._knots, u]), self.z)[1:]
        zu = np.hstack([z, u])
        accel = zu @ self._acc.T
        forces = zu @ self._force_rows.T
        acc = accel[:, list(self.sensors)]
        Phi, G0, G1 = self._filter_update()
        zf = foh.run(Phi, G0, G1, np.vstack([self._last, acc]), self.zf)[1:]
        measured = zf @ self._fC.T
        n = self.n
        self.record.extend(t, np.column_stack([forces, z[:, :n], accel]))
        on = k % self.per == 0
        if np.any(on):
            self._take(k[on] // self.per, measured[on])
        self.z, self.zf = z[-1].copy(), zf[-1].copy()
        self._knots, self._last = u[-1].copy(), acc[-1].copy()
        self.accel, self.forces = accel[-1].copy(), forces[-1].copy()
        self._step += steps
        self.t = float(t[-1])
        return steps

    def _take(self, index: np.ndarray, samples: np.ndarray) -> None:
        """New samples: those from the record's start, up to its length, kept with their unit noise."""
        keep = samples[index >= self._start][: max(0, self.wanted - self.y.shape[0])]
        if keep.size:
            self.y = np.vstack([self.y, keep])
            self.unit_noise = np.vstack([self.unit_noise, self._noise_rng.standard_normal(keep.shape)])

    # ------------------------------------------------------------- what's drawn
    def measured(self) -> np.ndarray:
        """The record so far with its sensor noise, `OmaProcessing.noise` × each channel's RMS: (samples, sensors)."""
        if self.y.shape[0] == 0:
            return self.y.copy()
        rms = np.sqrt(np.mean(self.y**2, axis=0))
        return self.y + self.processing.noise * rms[None, :] * self.unit_noise

    def spectra(self) -> Spectra | None:
        """The responses' cross-spectral matrix from the blocks in so far (Welch's, live); None before the first."""
        p = self.processing
        block = p.block
        s = len(self.sensors)
        if self._running is None or self._running.processing != p:
            self._running = _Running(p, np.zeros((block // 2 + 1, s, s), dtype=complex), 0, 0)
        run = self._running
        hop = max(1, round(block * (1.0 - OVERLAP)))
        start, count, G = run.next_start, run.count, run.G
        if start + block <= self.y.shape[0]:
            w = hann(block)
            y = self.measured()
            while start + block <= y.shape[0]:
                seg = y[start : start + block] - y[start : start + block].mean(axis=0)
                Y = np.fft.rfft(seg * w[:, None], axis=0)
                G += Y[:, :, None] * Y[:, None, :].conj()
                count += 1
                start += hop
            self._running = replace(run, G=G, count=count, next_start=start)
        if count == 0:
            return None
        w = hann(block)
        scaled = G * (2.0 / (self.fs * np.sum(w**2) * count))
        scaled[0] /= 2.0
        if block % 2 == 0:
            scaled[-1] /= 2.0
        return Spectra(np.fft.rfftfreq(block, 1.0 / self.fs), scaled, count, block)

    def blocks_wanted(self) -> int:
        """The blocks the whole record will hold."""
        block = self.processing.block
        hop = max(1, round(block * (1.0 - OVERLAP)))
        return max(0, (self.wanted - block) // hop + 1)

    def lines_across(self) -> list[float]:
        """Each mode's lines across its half-power width, 2ζf_n/Δf (the Virtual modal test's rule: four or more)."""
        df = self.fs / self.processing.block
        return [2.0 * m.zeta_modal * m.fn_hz / df for m in self.result.modes]

    def truth(self, freqs: np.ndarray) -> np.ndarray:
        """The exact cross-spectral matrix of the accelerations at the sensors (noise and filters left out),
        H S Hᴴ with S each force's one-sided PSD (white knots linear between samples: 2 level² h_s sinc⁴(f h_s),
        h_s = 1/f_s; low-passed, times the filter's |L|²): (F, s, s)."""
        f = np.asarray(freqs, dtype=float)
        w = TWO_PI * f
        n, hs = self.n, 1.0 / self.fs
        A, B = state_space(self.system)
        S = 2.0 * self.ambient.level**2 * hs * np.sinc(f * hs) ** 4
        if self.ambient.colour is Colour.LOW_PASS:
            wc = TWO_PI * self.ambient.corner_hz
            L = wc * wc / (wc * wc - w * w + 1j * math.sqrt(2.0) * wc * w)
            S = S * np.abs(L) ** 2
        rows = list(self.sensors)
        out = np.zeros((f.size, len(rows), len(rows)), dtype=complex)
        Bf = B[:, self.forced]
        eye = np.eye(2 * n)
        for i, wi in enumerate(w):
            X = np.linalg.solve(1j * wi * eye - A, Bf)  # states per force
            H = (A[n:] @ X + B[n:][:, self.forced])[rows]  # accelerations per force
            out[i] = S[i] * H @ H.conj().T
        return out


def hann(block: int) -> np.ndarray:
    """The periodic Hann window (scipy's `hann(block, sym=False)`)."""
    return 0.5 - 0.5 * np.cos(TWO_PI * np.arange(block) / block)
