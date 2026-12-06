"""The Random vibration page's live run (#478 Phase 4): the chain shaken at its base or by random forces, stepped
exactly, its response's PSD and statistics built up as it runs.

The chain is in absolute coordinates on a base that moves: x (the masses), v, then the base's x_g and v_g, then
the band's filters. Spring and damper 1 tie mass 1 to the base. The input is white Gaussian knots, `step` apart
and linear between (the FOH input, so stepping it is exact), each stream through the band's filter
(`random_vibration.band_filter`: Butterworth edges, `EDGES` poles each, at f_lo and f_hi) carried as states: the
base's acceleration (the base then integrated, so it moves as it's shaken), the force on one mass, or one force a
mass, independent. So the input's PSD is known exactly, `RandomInput.psd` with `edges` and `step` (the filter's
|B|² times the knots' sinc⁴(f h)), and `prediction`, H G Hᴴ, is the truth for what drives the chain. A base needs
a band from above 0 Hz: below it the base would wander off. The step is `STEPS_A_PERIOD` a period of f_hi: fine
enough that the stepped trace shows the peaks without interpolating.

**What's counted.** The response (`Output`: a mass's displacement relative to the base, its absolute acceleration
in g, or a spring's force) every step: its running mean square, skewness and kurtosis, a histogram of y/σ (σ the
exact RMS), the time beyond ±kσ, its upward zero crossings, its peaks (local maxima) and their heights, and the
largest value in each `stretch` s. Every `KEEP` steps it's sampled (f_s = 4 f_hi) for the analyzer: Hann blocks of
`block` samples, half overlapping, every block since the restart averaged (Welch's method, live).

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_system(system)`: m, k, c changed as it runs, by `Simulator.set_system`'s rules (a heavier mass keeps its
  momentum, a lighter one its speed; a spring's change keeps the stretch), the energy that changes booked
  (`jumps`); the estimates restart (they're of another chain now). Another number of masses is another chain:
  `reset`.
- `set_input(inp)`: a new level, band or kind of input: the filters keep their states where they still fit, the
  base stops where it is for a force; the estimates restart.
- `set_output(out)`, `set_block(block)`, `set_stretch(seconds)`: what's counted restarts (the run carries on).
- `settle()`: run on unrecorded for the chain's settling time, so the counting starts on a stationary response
  (a trial starts there); `reset()`: back to t = 0 at rest.
- `advance(duration)`: run on. It's a `stepping.Stepper`.

What's drawn from it: `trace` (every step: the response, the base's displacement, then each mass's), `spectrum()`,
`statistics()`, `rms_history`, `prediction` and `rice` (the exact PSD, its RMS, Miles' mode by mode, and Rice's
rates).

Working on it: Qt-free (the package's docstring); `tests/test_live_random.py` checks the input's PSD and RMS
against the exact ones, the response's estimate and statistics against `prediction` and Rice, the live changes'
rules and what restarts.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.measurement import settle_time
from ..core.modal import ModalResult, modal_analysis
from ..core.model import ChainSystem, change_masses
from ..core.random_vibration import (
    BLOCKS,
    LEVELS,
    G,
    Input,
    Output,
    Prediction,
    Quantity,
    RandomInput,
    Rice,
    band_filter,
    linear,
    predict,
    rice,
)
from ..core.signals import Spectrum, Window, block_power, scaled, window
from ..core.stepping import StepClock
from .record import SampleBuffer

STEPS_A_PERIOD = 32  # steps a period of the band's top: its knots' sinc⁴ is 0.994 there
KEEP = 8  # steps a sample: f_s = 4 f_hi, the filter 48 dB down at f_s/2
EDGES = 8  # Butterworth poles at each of the band's edges
MAX_STEPS = 200_000  # in one `advance`
WARM_UP_MAX = 600.0  # s: `settle` runs at most this long
LINES = 4  # a suggested block's lines across the narrowest half-power width
HISTOGRAM_SPAN = 5.0  # the amplitude histogram's bins, ±this many σ
HISTOGRAM_BINS = 50
PEAK_SPAN = (-2.0, 5.0)  # the peaks' histogram's bins, in σ
PEAK_BINS = 35
RMS_EVERY = 0.5  # s of simulated time between the running RMS's points
STRETCH = 60.0  # s: the largest value's stretch, by default
OPENING = RandomInput(Input.BASE, 0.01, 0.5, 10.0)  # g²/Hz from 0.5 Hz (a base needs a band above 0) to 10 Hz


@dataclass(frozen=True)
class Jump:
    """A live change at t: the energy it changed (J) and what changed it."""

    t: float
    energy: float
    cause: str


@dataclass(frozen=True)
class Statistics:
    """What the response has done since the counting restarted: how long (s) and how many steps, its RMS,
    skewness and kurtosis, the fraction of the time beyond ±kσ (`LEVELS`, σ the exact RMS), the histogram of
    y/σ (density: its area 1), upward zero crossings and peaks a second, the peaks' heights over σ (a histogram,
    density), and each whole stretch's largest value over σ."""

    duration: float
    steps: int
    rms: float
    skewness: float
    kurtosis: float
    exceedance: tuple[float, ...]
    bins: np.ndarray  # the amplitude histogram's edges, in σ
    density: np.ndarray
    nu0: float
    nu_peak: float
    peak_bins: np.ndarray
    peak_density: np.ndarray
    peaks: int
    maxima: np.ndarray


def step_for(inp: RandomInput) -> float:
    """The step (s): `STEPS_A_PERIOD` a period of the band's top."""
    return 1.0 / (STEPS_A_PERIOD * inp.f_hi)


def sample_rate(inp: RandomInput) -> float:
    """The analyzer's samples a second."""
    return 1.0 / (KEEP * step_for(inp))


def shaped(inp: RandomInput) -> RandomInput:
    """The input as the run makes it: the band's edges and the knots' step."""
    return replace(inp, edges=EDGES, step=step_for(inp))


def suggested_block(inp: RandomInput, result: ModalResult) -> int:
    """`LINES` lines across the narrowest half-power width of the modes in the band, as a block length."""
    widths = [
        2.0 * m.zeta_modal * m.fn_hz
        for m in result.modes
        if inp.f_lo <= m.fn_hz <= inp.f_hi and math.isfinite(m.zeta_modal) and m.zeta_modal > 0
    ]
    if not widths:
        return BLOCKS[0]
    want = LINES * sample_rate(inp) / min(widths)
    return min((b for b in BLOCKS if b >= want), default=BLOCKS[-1])


class LiveRandom:
    """The run (see the module)."""

    def __init__(
        self,
        system: ChainSystem,
        inp: RandomInput | None = None,
        out: Output | None = None,
        block: int | None = None,
        stretch: float = STRETCH,
        seed: int = 1,
    ) -> None:
        self.system = linear(system)
        self.input = shaped(inp or OPENING)
        self.output = out or Output(Quantity.ACCELERATION, self.system.n - 1)
        self.result = modal_analysis(self.system)
        self.block = block or suggested_block(self.input, self.result)
        self.stretch = stretch
        self.seed = seed
        self.clock = StepClock()
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        return self.system.n

    @property
    def streams(self) -> int:
        """Independent input streams: one, or a force a mass."""
        return self.n if self.input.kind is Input.FORCE_ALL else 1

    def _build(self) -> None:
        """A, B (a column a stream), the output's row and the trace's rows, from the chain and the input."""
        n, inp = self.n, self.input
        Af, bf, cf = band_filter(inp)
        self._cf = cf
        nf = Af.shape[0]
        self.h = inp.step
        self.nf = nf
        size = 2 * n + 2 + self.streams * nf
        A = np.zeros((size, size))
        B = np.zeros((size, self.streams))
        _, C, K = self.system.matrices()
        m = self.system.masses
        A[:n, n : 2 * n] = np.eye(n)
        A[n : 2 * n, :n] = -K / m[:, None]
        A[n : 2 * n, n : 2 * n] = -C / m[:, None]
        A[n, 2 * n] = self.system.stiffness[0] / m[0]  # spring and damper 1 pull mass 1 toward the base
        A[n, 2 * n + 1] = self.system.damping[0] / m[0]
        A[2 * n, 2 * n + 1] = 1.0  # x_g' = v_g
        for j in range(self.streams):
            s = slice(2 * n + 2 + j * nf, 2 * n + 2 + (j + 1) * nf)
            A[s, s] = Af
            B[s, j] = bf
            if inp.kind is Input.BASE:
                A[2 * n + 1, s] = cf  # v_g' = a_g
            else:
                mass = j if inp.kind is Input.FORCE_ALL else inp.mass
                A[n + mass, s] = cf / m[mass]
        self.A, self.B = A, B
        self._row = self._output_row(self.output)
        self._knot_rms = math.sqrt(inp.si_level / (2.0 * self.h))  # one-sided level = 2 σ² h across the band

    def _output_row(self, out: Output) -> np.ndarray:
        n = self.n
        row = np.zeros(self.A.shape[0])
        i = out.index
        if not 0 <= i < n:
            raise ValueError("the output isn't on the chain")
        if out.quantity is Quantity.DISPLACEMENT:
            row[i], row[2 * n] = 1.0, -1.0  # relative to the base
        elif out.quantity is Quantity.ACCELERATION:
            row[:] = self.A[n + i] / G  # absolute, in g
        else:
            k = self.system.stiffness[i]
            row[i] = k
            row[i - 1 if i > 0 else 2 * n] = -k
        return row

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.A.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    def _predict(self) -> None:
        self.prediction: Prediction = predict(self.system, self.input, self.output, self.result)
        self.rice: Rice = rice(self.prediction)

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, nothing counted."""
        self.t = 0.0
        self.dropped = 0.0  # s of the time last asked for that `advance` left out
        self.clock.reset()
        self._rng = np.random.default_rng(self.seed)
        self.jumps: list[Jump] = []
        self.trace = SampleBuffer(2 + self.n)
        self._build()
        self.x = np.zeros(self.A.shape[0])
        self._knot = np.zeros(self.streams)  # the last knot: the next step's input starts from it
        self._predict()
        self._restart()

    def _restart(self) -> None:
        """Count from now: the statistics, the analyzer and the running RMS."""
        self._since = 0  # steps since the last sample
        self._pending = np.zeros(0)
        self._window = window(Window.HANN, self.block)
        self._sum = np.zeros(self.block // 2 + 1)
        self.blocks = 0
        self._restart_counts()
        self.rms_history: deque[tuple[float, float]] = deque(maxlen=20_000)
        self._next_rms = self.t + RMS_EVERY
        self.started = self.t  # when the counting began

    def _restart_counts(self) -> None:
        self._count = 0
        self._moments = np.zeros(4)  # Σy, Σy², Σy³, Σy⁴
        self._beyond = np.zeros(len(LEVELS))
        self._bins = np.linspace(-HISTOGRAM_SPAN, HISTOGRAM_SPAN, HISTOGRAM_BINS + 1)
        self._hist = np.zeros(HISTOGRAM_BINS)
        self._peak_bins = np.linspace(*PEAK_SPAN, PEAK_BINS + 1)
        self._peak_hist = np.zeros(PEAK_BINS)
        self._peaks = self._ups = 0
        self._tail = np.zeros(0)  # the last two values: a crossing or a peak may straddle two advances
        self._restart_maxima()

    def _restart_maxima(self) -> None:
        self._maxima: list[float] = []
        self._stretch_max = -math.inf
        self._stretch_left = self.stretch

    def settle(self) -> None:
        """Run on, unrecorded, for the chain's settling time (at most `WARM_UP_MAX`), then count from there: the
        chain as a long-shaken one would be, its base back at 0 (a trial starts here)."""
        Phi, G0, G1 = self._update()
        total = math.ceil(min(settle_time(self.result), WARM_UP_MAX) / self.h)
        run, knot = self._rng, self._knot  # the warm-up has knots of its own: the run's go on as they'd have gone
        self._rng = np.random.default_rng((self.seed, round(self.t / self.h)))
        for start in range(0, total, MAX_STEPS):
            m = min(MAX_STEPS, total - start)
            self.x = foh.run(Phi, G0, G1, self._knots(m), self.x)[-1]
        self._rng, self._knot = run, knot
        n = self.n
        self.x[:n] -= self.x[2 * n]  # the chain and its base moved back together: the stretches kept
        self.x[2 * n] = 0.0
        self._restart()

    def set_system(self, system: ChainSystem) -> None:
        """A live change of m, k or c (see the module); another number of masses is another chain."""
        system = linear(system)
        if system.n != self.n:
            self.system = system
            self.result = modal_analysis(system)
            self.output = replace(self.output, index=min(self.output.index, system.n - 1))
            if self.input.kind is Input.FORCE_ONE:
                self.input = replace(self.input, mass=min(self.input.mass, system.n - 1))
            self.reset()
            return
        if all(
            np.array_equal(a, b)
            for a, b in zip(
                (system.masses, system.stiffness, system.damping),
                (self.system.masses, self.system.stiffness, self.system.damping),
                strict=True,
            )
        ):
            return
        before = self.energy()
        n = self.n
        self.x[n : 2 * n] = change_masses(self.system.masses, system.masses, self.x[n : 2 * n]).rates
        self.system = system
        self.result = modal_analysis(system)
        self._build()
        self.jumps.append(Jump(self.t, self.energy() - before, "chain"))
        self._predict()
        self._restart()

    def set_input(self, inp: RandomInput) -> None:
        inp = shaped(inp)
        if inp == self.input:
            return
        old_streams, old_nf, n = self.streams, self.nf, self.n
        self.input = inp
        self._build()
        x = np.zeros(self.A.shape[0])
        x[: 2 * n + 2] = self.x[: 2 * n + 2]
        if inp.kind is not Input.BASE:
            x[2 * n + 1] = 0.0  # the base stops where it is
        if self.streams == old_streams and self.nf == old_nf:
            x[2 * n + 2 :] = self.x[2 * n + 2 :]  # the filters carry on (the same states, new corners)
        else:
            self._knot = np.zeros(self.streams)
        self.x = x
        self._predict()
        self._restart()

    def set_output(self, out: Output) -> None:
        if out == self.output:
            return
        self._row = self._output_row(out)
        self.output = out
        self._predict()
        self._restart()

    def set_block(self, block: int) -> None:
        if block != self.block:
            self.block = block
            self._pending = np.zeros(0)
            self._window = window(Window.HANN, block)
            self._sum = np.zeros(block // 2 + 1)
            self.blocks = 0

    def set_stretch(self, seconds: float) -> None:
        if seconds != self.stretch:
            self.stretch = seconds
            self._restart_maxima()

    # ------------------------------------------------------------- energy
    def energy(self) -> float:
        """The chain's kinetic and strain energy (J), the base's motion its own."""
        n = self.n
        x, v, xg = self.x[:n], self.x[n : 2 * n], self.x[2 * n]
        stretch = np.diff(np.concatenate([[xg], x]))
        return 0.5 * float(self.system.masses @ (v * v) + self.system.stiffness @ (stretch * stretch))

    # ------------------------------------------------------------- running
    def _knots(self, steps: int) -> np.ndarray:
        """The input from the last knot on: (steps + 1, streams)."""
        new = self._knot_rms * self._rng.standard_normal((steps, self.streams))
        u = np.vstack([self._knot[None, :], new])
        self._knot = new[-1].copy()
        return u

    def step_size(self) -> float:
        return self.h

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        Phi, G0, G1 = self._update()
        z = foh.run(Phi, G0, G1, self._knots(steps), self.x)
        t = self.t + self.h * np.arange(1, steps + 1)
        n = self.n
        y = z[1:] @ self._row
        self.trace.extend(t, np.column_stack([y, z[1:, 2 * n], z[1:, :n]]))
        self._count_steps(t, y)
        first = KEEP - self._since
        idx = np.arange(first - 1, steps, KEEP)  # the samples among these steps (0-based)
        self._since = (self._since + steps) % KEEP
        if idx.size:
            self._analyze(y[idx])
        self.x = z[-1]
        self.t = float(t[-1])
        while self.t >= self._next_rms:
            self.rms_history.append((self._next_rms, self.rms()))
            self._next_rms += RMS_EVERY
        return steps

    def _count_steps(self, t: np.ndarray, y: np.ndarray) -> None:
        sigma = self.prediction.rms
        self._count += y.size
        self._moments += [y.sum(), (y * y).sum(), (y**3).sum(), (y**4).sum()]
        if sigma > 0:
            eta = y / sigma
            self._beyond += [np.count_nonzero(np.abs(eta) > k) for k in LEVELS]
            self._hist += np.histogram(eta, self._bins)[0]
        joined = np.concatenate([self._tail, y])
        self._ups += int(np.count_nonzero((joined[:-1] < 0) & (joined[1:] >= 0)))
        if joined.size >= 3:
            mid = joined[1:-1]
            top = mid[(mid > joined[:-2]) & (mid >= joined[2:])]
            self._peaks += top.size
            if sigma > 0:
                self._peak_hist += np.histogram(top / sigma, self._peak_bins)[0]
        self._tail = joined[-2:]
        self._largest(y)

    def _largest(self, y: np.ndarray) -> None:
        """Each whole stretch's largest value, the stretch ending where its time runs out."""
        per = max(1, round(self.stretch / self.h))
        left = max(1, round(self._stretch_left / self.h))
        i = 0
        while i < y.size:
            take = min(left, y.size - i)
            self._stretch_max = max(self._stretch_max, float(y[i : i + take].max()))
            i += take
            left -= take
            if left == 0:
                sigma = self.prediction.rms
                self._maxima.append(self._stretch_max / sigma if sigma > 0 else 0.0)
                self._stretch_max, left = -math.inf, per
        self._stretch_left = left * self.h

    def _analyze(self, samples: np.ndarray) -> None:
        self._pending = np.concatenate([self._pending, samples])
        step = self.block // 2
        while self._pending.size >= self.block:
            self._sum += block_power(self._pending[: self.block], self._window)
            self.blocks += 1
            self._pending = self._pending[step:]

    # ------------------------------------------------------------- what's drawn
    @property
    def fs(self) -> float:
        return sample_rate(self.input)

    def acting(self) -> tuple[np.ndarray, float]:
        """What the input does now: the force on each mass (N) and the base's acceleration (m/s²)."""
        n, nf = self.n, self.nf
        forces = np.zeros(n)
        base = 0.0
        for j in range(self.streams):
            value = float(self._cf @ self.x[2 * n + 2 + j * nf : 2 * n + 2 + (j + 1) * nf])
            if self.input.kind is Input.BASE:
                base = value
            else:
                forces[j if self.input.kind is Input.FORCE_ALL else self.input.mass] = value
        return forces, base

    def rms(self) -> float:
        """The response's RMS so far (about 0: the mean square)."""
        return math.sqrt(self._moments[1] / self._count) if self._count else 0.0

    def spectrum(self) -> Spectrum | None:
        """Welch's estimate so far: every block since the restart (None before the first is full)."""
        if not self.blocks:
            return None
        return scaled(self._sum / self.blocks, self.fs, self._window, self.blocks)

    def filled(self) -> float:
        """How full the block filling now is (0 … 1)."""
        return min(self._pending.size, self.block) / self.block

    def statistics(self) -> Statistics:
        n = self._count
        duration = n * self.h
        mean = self._moments / n if n else np.zeros(4)
        ms = mean[1]
        skew = mean[2] / ms**1.5 if ms > 0 else 0.0
        kurt = mean[3] / (ms * ms) if ms > 0 else 0.0
        width = np.diff(self._bins)
        peak_width = np.diff(self._peak_bins)
        return Statistics(
            duration,
            n,
            math.sqrt(ms),
            float(skew),
            float(kurt),
            tuple(float(b / n) if n else 0.0 for b in self._beyond),
            self._bins,
            self._hist / (n * width) if n else np.zeros_like(self._hist),
            self._ups / duration if duration else 0.0,
            self._peaks / duration if duration else 0.0,
            self._peak_bins,
            self._peak_hist / (self._peaks * peak_width) if self._peaks else np.zeros_like(self._peak_hist),
            self._peaks,
            np.array(self._maxima),
        )
