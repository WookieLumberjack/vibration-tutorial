"""Variability's live run (#478 Phase 5): a bladed ring (`core/variability.Ring`) stepped live under an
engine-order force, dwelling at one frequency or sweeping through its band, its blades' stiffnesses changed as it
runs.

**The ring and the drive.** `Ring.matrices(deltas)`: each blade a mass on its own spring to the disk (held still),
neighbors joined by the coupling springs; `deltas` each blade's stiffness factor − 1, the mistuning pattern. The
force on blade j is `Drive.force` cos(φ + 2πEj/N) N, E the engine order: the same on every blade, a wave
traveling round the ring, `core/variability.forced`'s F_j = e^{i2πEj/N} with time put in. It enters as two
inputs, F cos φ and F sin φ, so the update is the exact FOH one, its knots the force at each step. The phase φ
is carried from step to step, so neither a change of frequency nor a sweep ever jumps. The step is a power of
two, at least `STEPS_PER_PERIOD` a period of the fastest mode or the drive.

**Dwelling and sweeping.** `Drive.sweep` (Hz/s) > 0 carries the frequency up to `Drive.to` and holds it there:
the drive's own change as it runs, not marked. `amplitudes()` is each blade's complex amplitude at the drive,
fitted over the last whole periods since the last change (`PERIODS` at most), by least squares: it
settles onto `forced` as the start's free vibration dies away. `peaks` is each blade's largest |x| since the last
change: over a sweep through the band, each blade's peak response, what the Forced tab's amplification is built
from.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_ring(ring, deltas)`: a blade's stiffness (a grip), the coupling, a pattern rolled: the masses don't change,
  so every blade keeps its place and its speed (a spring keeps its stretch). Marked.
- `set_drive(drive)`: another frequency (the phase carried on), engine order, force or sweep: marked.
- `reset()`: back to t = 0 at rest, the ring as it is.

Working on it: Qt-free (the package's docstring); `tests/test_live_ring.py` checks the amplitudes settling onto
`forced`, the tuned ring's traveling wave, a sweep's frequency and peaks, a blade's live change (state kept, the
fit restarted) and that a frequency change keeps the phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.modal import TWO_PI
from ..core.stepping import StepClock
from ..core.variability import Ring
from .live_run import LiveRun
from .record import SampleBuffer

STEPS_PER_PERIOD = 40  # of the fastest mode or the drive
LONGEST_STEP = 1.0 / 64.0  # s
MAX_STEPS = 100_000  # in one `advance`
PERIODS = 4  # the drive's periods `amplitudes` fits over


@dataclass(frozen=True)
class Drive:
    """The engine-order force: `force` N on every blade at `freq` Hz, its phase stepping 2π`engine_order`/N blade
    to blade; `sweep` Hz/s carries `freq` up to `to` Hz (0: it dwells)."""

    engine_order: int = 3
    freq: float = 16.0
    force: float = 1.0
    sweep: float = 0.0
    to: float = 0.0


class LiveRing(LiveRun):
    """The run (see the module)."""

    def __init__(self, ring: Ring, drive: Drive | None = None, deltas: np.ndarray | None = None) -> None:
        self.ring = ring
        self.deltas = self._pattern(ring, deltas)
        self.drive = self._fit(drive or Drive())
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        return self.ring.blades

    @staticmethod
    def _pattern(ring: Ring, deltas: np.ndarray | None) -> np.ndarray:
        d = ring.deltas() if deltas is None else np.asarray(deltas, dtype=float)
        if d.shape != (ring.blades,):
            raise ValueError("a pattern has a factor a blade")
        if np.any(d <= -1.0):
            raise ValueError("a blade's spring must stay stiffer than nothing")
        return d.copy()

    def _fit(self, drive: Drive) -> Drive:
        return replace(drive, freq=max(drive.freq, 1e-3), sweep=max(drive.sweep, 0.0), to=max(drive.to, drive.freq))

    def stiffnesses(self) -> np.ndarray:
        """Each blade's spring to the disk, N/m."""
        return self.ring.stiffness * (1.0 + self.deltas)

    def _build(self) -> None:
        """The ring's update, the two inputs (F cos φ, F sin φ), and the step."""
        M, C, K = self.ring.matrices(self.deltas)
        n = self.n
        Minv = np.linalg.inv(M)
        self.A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ K, -Minv @ C]])
        theta = TWO_PI * self.drive.engine_order * np.arange(n) / n
        # cos(φ + θ_j) = cos φ cos θ_j − sin φ sin θ_j
        self.B = np.vstack([np.zeros((n, 2)), Minv @ np.column_stack([np.cos(theta), -np.sin(theta)])])
        fastest = max(float(np.abs(np.linalg.eigvals(self.A)).max()) / TWO_PI, self.drive.to, self.drive.freq)
        h = min(LONGEST_STEP, 1.0 / (STEPS_PER_PERIOD * fastest))
        self.h = 2.0 ** math.floor(math.log2(h))

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.A.tobytes(), self.B.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, the ring as it is."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._build()
        self.z = np.zeros(2 * self.n)
        self.phase = 0.0  # the drive's, unwrapped
        self._knot = np.zeros(2)  # the inputs at the last step
        self.peaks = np.zeros(self.n)
        self.record = SampleBuffer(self.n + 1)  # every blade's x, the phase

    def mark_change(self, at: float | None = None) -> None:
        super().mark_change(at)
        self.peaks = np.zeros(self.n)

    def set_ring(self, ring: Ring, deltas: np.ndarray | None = None) -> None:
        """Another coupling or pattern as it runs (the blades' masses the same: each keeps its place and speed)."""
        if ring.blades != self.n or ring.mass != self.ring.mass:
            raise ValueError("another number of blades, or another blade, is a new run")
        d = self._pattern(ring, deltas if deltas is not None else self.deltas)
        if ring == self.ring and np.array_equal(d, self.deltas):
            return
        self.ring, self.deltas = ring, d
        self._build()
        self.mark_change()

    def set_blade(self, j: int, delta: float) -> None:
        """Blade j's stiffness factor − 1 (a grip)."""
        d = self.deltas.copy()
        d[int(j) % self.n] = delta
        self.set_ring(self.ring, d)

    def set_drive(self, drive: Drive) -> None:
        drive = self._fit(drive)
        if drive != self.drive:
            self.drive = drive
            self._build()
            self.mark_change()

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    def _frequencies(self, steps: int) -> np.ndarray:
        """The drive's frequency over each of the next steps (rising at `sweep`, held at `to`)."""
        k = np.arange(1, steps + 1)
        if self.drive.sweep <= 0:
            return np.full(steps, self.drive.freq)
        return np.minimum(self.drive.freq + self.drive.sweep * self.h * k, self.drive.to)

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        n = self.n
        t = self.t + self.h * np.arange(1, steps + 1)
        freqs = self._frequencies(steps)
        phase = self.phase + TWO_PI * self.h * np.cumsum(freqs)
        u = self.drive.force * np.column_stack([np.cos(phase), np.sin(phase)])
        Phi, G0, G1 = self._update()
        z = foh.run(Phi, G0, G1, np.vstack([self._knot, u]), self.z)[1:]
        self.record.extend(t, np.column_stack([z[:, :n], phase]))
        self.peaks = np.maximum(self.peaks, np.abs(z[:, :n]).max(axis=0))
        self.z = z[-1].copy()
        self.phase = float(phase[-1])
        self._knot = u[-1].copy()
        self.t = float(t[-1])
        if self.drive.sweep > 0:
            self.drive = replace(self.drive, freq=float(freqs[-1]))  # the sweep's own change: not marked
        return steps

    @property
    def x(self) -> np.ndarray:
        return self.z[: self.n]

    def forces(self) -> np.ndarray:
        """Each blade's force now, N."""
        theta = TWO_PI * self.drive.engine_order * np.arange(self.n) / self.n
        return self.drive.force * np.cos(self.phase + theta) if self.t > 0 else np.zeros(self.n)

    def periods(self) -> int:
        """The drive's whole periods since the last change."""
        t, y = self.since_change()
        return int((y[-1, -1] - y[0, -1]) / TWO_PI) if t.size > 1 else 0

    def amplitudes(self, periods: int = PERIODS) -> np.ndarray | None:
        """Every blade's complex amplitude at the drive, x_j = Re(X_j e^{iφ}), fitted over the last whole `periods`
        (fewer if that's all there is since the last change; None under one), m."""
        t, y = self.since_change()
        if t.size < 2:
            return None
        phase = y[:, -1]
        whole = min(periods, int((phase[-1] - phase[0]) / TWO_PI))
        if whole < 1:
            return None
        keep = phase > phase[-1] - whole * TWO_PI
        # x = Re(X e^{iφ}) = Re X cos φ − Im X sin φ, fitted by least squares: a plain average over the window
        # leaks the 2φ term by the window's ragged end (a step in 40 a period: 0.3 %)
        basis = np.column_stack([np.cos(phase[keep]), -np.sin(phase[keep])])
        (re, im), *_ = np.linalg.lstsq(basis, y[keep, : self.n], rcond=None)
        return re + 1j * im
