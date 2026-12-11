"""Test planning's live run (#478 Phase 5): the chain stepped live under a sine on one mass, its operational
deflection shape (ODS) built from the response as it runs, period by period, at the sensors placed on it.

**The chain and the drive.** The Simulation page's chain, stepped exactly by the FOH update, a sine force of
`Drive.force` N at `Drive.freq` Hz on mass `Drive.mass` (0-based), its knots the sine at each step. Its phase is
carried from step to step, so a change of frequency never jumps. The step is a power of two, at least
`STEPS_PER_PERIOD` a period of the fastest mode or the drive.

**The ODS, built live.** `ods()` gives each mass's complex amplitude at the drive frequency, X = Re(X e^{iΩt}),
fitted over the last whole periods since the last change (`PERIODS` at most): straight after a change it holds the
transient too, and it settles onto H(Ω)F (`core/test_planning.ods`) as the transient dies away, which the page
shows as it happens. The force's phasor is −iF (F sin Ωt). `measured()` is what a test would record of it: the
sensors' amplitudes over the reference sensor's, T_j = X_j / X_ref (the reference's own is 1); a reference near a
node of the ODS makes every ratio large.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_system(system)`: m, k, c changed as it runs, by a grip or the boxes, by `Simulator.set_system`'s rules (a
  heavier mass keeps its momentum, a spring keeps its stretch). Marked: the ODS starts again from it.
- `set_drive(drive)`: another frequency (the phase carried on), another mass driven or another force: marked.
- `set_sensors(sensors)` / `set_reference(i)`: where the test reads; the chain runs on, unmarked (the physics is
  the same), and `measured()` reads the new places straight away.
- `reset()`: back to t = 0 at rest, the chain as it is.

Working on it: Qt-free (the package's docstring); `tests/test_live_planning.py` checks the steps against the exact
steady response (`core/test_planning.ods`), that the ODS settles onto it, a grip's live change (momentum kept, the
ODS restarted), that a frequency change keeps the drive's phase, and the reference's ratios.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.modal import TWO_PI
from ..core.model import ChainSystem, change_masses, state_space
from ..core.stepping import StepClock
from .live_run import LiveRun
from .record import SampleBuffer

STEPS_PER_PERIOD = 40  # of the fastest mode or the drive
LONGEST_STEP = 1.0 / 64.0  # s
MAX_STEPS = 100_000  # in one `advance`
PERIODS = 4  # the drive's periods `ods` fits over


@dataclass(frozen=True)
class Drive:
    """The sine the chain feels: `force` N at `freq` Hz on mass `mass` (0-based)."""

    mass: int = 0
    freq: float = 1.0
    force: float = 1.0


class LivePlanning(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        system: ChainSystem,
        drive: Drive | None = None,
        sensors: np.ndarray | None = None,
        reference: int = 0,
    ) -> None:
        self.system = ChainSystem(system.masses, system.stiffness, system.damping)
        self.drive = self._fit(drive or Drive())
        self.sensors = self._mask(sensors)
        self.reference = self._clamp(reference)
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        return self.system.n

    def _clamp(self, i: int) -> int:
        return min(max(int(i), 0), self.n - 1)

    def _fit(self, drive: Drive) -> Drive:
        return replace(drive, mass=min(max(drive.mass, 0), self.system.n - 1), freq=max(drive.freq, 1e-3))

    def _mask(self, sensors: np.ndarray | None) -> np.ndarray:
        if sensors is None:
            return np.ones(self.n, dtype=bool)
        mask = np.zeros(self.n, dtype=bool)
        given = np.asarray(sensors, dtype=bool)[: self.n]
        mask[: given.size] = given
        return mask

    def _build(self) -> None:
        """The chain's update, one input (the sine on the driven mass), and the step."""
        A, B = state_space(self.system)
        self.A = A
        self.B = B[:, self.drive.mass : self.drive.mass + 1]
        fastest = max(float(np.abs(np.linalg.eigvals(A)).max()) / TWO_PI, self.drive.freq)
        h = min(LONGEST_STEP, 1.0 / (STEPS_PER_PERIOD * fastest))
        self.h = 2.0 ** math.floor(math.log2(h))

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.A.tobytes(), self.B.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, the chain as it is."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._build()
        self.z = np.zeros(2 * self.n)
        self.phase = 0.0  # the drive's, now
        self._knot = 0.0  # its force at the last step
        self.record = SampleBuffer(self.n + 1)  # every mass's x, the force

    def set_system(self, system: ChainSystem) -> None:
        """The chain changed as it runs: its masses by `change_masses`' rule (momentum kept), the stretch kept."""
        if system.n != self.n:
            raise ValueError("another size of chain is a new run")
        if (
            np.array_equal(system.masses, self.system.masses)
            and np.array_equal(system.stiffness, self.system.stiffness)
            and np.array_equal(system.damping, self.system.damping)
        ):
            return
        z = self.z.copy()
        z[self.n :] = change_masses(self.system.masses, system.masses, z[self.n :]).rates
        self.system = ChainSystem(system.masses, system.stiffness, system.damping)
        self._build()
        self.z = z
        self.mark_change()

    def set_drive(self, drive: Drive) -> None:
        drive = self._fit(drive)
        if drive != self.drive:
            self.drive = drive
            self._build()
            self.mark_change()

    def set_sensors(self, sensors: np.ndarray) -> None:
        self.sensors = self._mask(sensors)

    def set_reference(self, i: int) -> None:
        self.reference = self._clamp(i)

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        n = self.n
        k = np.arange(1, steps + 1)
        t = self.t + self.h * k
        phase = self.phase + TWO_PI * self.drive.freq * self.h * k
        f = self.drive.force * np.sin(phase)
        Phi, G0, G1 = self._update()
        z = foh.run(Phi, G0, G1, np.concatenate([[self._knot], f]), self.z)[1:]
        self.record.extend(t, np.column_stack([z[:, :n], f]))
        self.z = z[-1].copy()
        self.phase = float(phase[-1] % TWO_PI)
        self._knot = float(f[-1])
        self.t = float(t[-1])
        return steps

    @property
    def x(self) -> np.ndarray:
        return self.z[: self.n]

    @property
    def force(self) -> float:
        return self._knot

    def periods(self) -> int:
        """The drive's whole periods since the last change."""
        return int((self.t - self.changed_at) * self.drive.freq)

    def ods(self, periods: int = PERIODS) -> np.ndarray | None:
        """Every mass's complex amplitude at the drive frequency, fitted over the last whole `periods` (fewer if
        that's all there is since the last change; None under one), m."""
        t, y = self.since_change()
        period = 1.0 / self.drive.freq
        whole = min(periods, int((t[-1] - t[0]) / period) if t.size > 1 else 0)
        if whole < 1:
            return None
        keep = t > t[-1] - whole * period
        t, y = t[keep], y[keep]
        # the force is F sin(phase): referring each response to the drive's phase, x = Re(X e^{i phase})
        w = np.exp(-1j * (self.phase - TWO_PI * self.drive.freq * (self.t - t)))
        return 2.0 * (w[:, None] * y[:, : self.n]).mean(axis=0)

    def measured(self, periods: int = PERIODS) -> np.ndarray | None:
        """The ODS as a test records it: each sensor's amplitude over the reference's, T_j = X_j / X_ref (NaN where
        no sensor is; None before a whole period or with the reference at rest)."""
        X = self.ods(periods)
        if X is None or abs(X[self.reference]) == 0.0:
            return None
        T = np.full(self.n, np.nan, dtype=complex)
        T[self.sensors] = X[self.sensors] / X[self.reference]
        return T
