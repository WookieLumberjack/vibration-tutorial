"""Model updating's live run (#478 Phase 5): the tested chain and its model side by side, both driven by one sine at
a measured mode's frequency, the model handled as it runs and updated a Gauss–Newton step at a time.

**The two chains.** The structure is the Simulation page's chain, the thing tested; the model is the structure with
errors in it (`core/model_updating.Errors`, factors on each mass, spring and damper). Both are stepped together,
exactly, as one state [z_structure, z_model] by the FOH update, a sine force of `Drive.force` N on each one's m1 (the
hammer's mass), its knots the sine at each step. Its phase is carried from step to step, so a change of frequency
never jumps.

**The drive.** At the frequency of the test mode `Drive.mode` (`core/model_updating.Test`, measured by the page): the
structure sits on its resonance there and swings in that mode, a quarter period behind the force; a model whose
paired mode is off that frequency swings less, and leads (its mode above the drive, too stiff) or lags further (below
it). `phasors()` gives each mass's response at the drive frequency, over the last whole periods since the last
change: the page's readout of the model's amplitude and phase against the structure's.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_model(system)` / `set_errors(errors)`: the model changed as it runs, by a grip or its boxes: m, k, c by
  `Simulator.set_system`'s rules (a heavier mass keeps its momentum, a spring keeps its stretch); the structure runs
  on. Marked, and the updating starts again from the model as it is now.
- `set_drive(drive)`: another mode driven (the frequency moves, the phase carried on) or another force: marked.
- `set_test(test)`: measured again, or read at other sensors: the drive moves to the new frequency; the updating
  starts again.
- `set_updating(updating)`: other parameters to update, or another regularization: the updating starts again.
- `update_step()`: one Gauss–Newton step (`core/model_updating.gauss_newton_step`) from where the updating started,
  applied to the model as a live change (as a grip's, but the updating's history kept): each press is one row of
  the Updating tab, and the regularization holds every step near that start, as the whole run's would.
- `set_structure(structure, test)`: another chain from the Simulation page, measured: back to rest, at t = 0.
- `reset()`: back to t = 0 at rest, the model as it is.

Working on it: Qt-free (the package's docstring); `tests/test_live_updating.py` checks the steps against the exact
steady response (each chain's FRF at the drive), the phase at resonance, a grip's live change, the updating's steps
against `core/model_updating.update`, and that a frequency change keeps the drive's phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import foh
from ..core.modal import TWO_PI, modal_analysis
from ..core.model import ChainSystem, change_masses, state_space
from ..core.model_updating import (
    Correlation,
    Errors,
    Iteration,
    Kind,
    Parameter,
    Residuals,
    Test,
    correlate,
    gauss_newton_step,
    parameters,
    residual,
)
from ..core.stepping import StepClock
from .live_run import LiveRun
from .record import SampleBuffer

STEPS_PER_PERIOD = 40  # of the fastest mode or the drive
LONGEST_STEP = 1.0 / 64.0  # s
MAX_STEPS = 100_000  # in one `advance`
PERIODS = 4  # the drive's periods `phasors` averages over


@dataclass(frozen=True)
class Drive:
    """The sine both chains feel on m1: at the frequency of the test's mode `mode` (0-based, by frequency)."""

    mode: int = 0
    force: float = 1.0  # N, its amplitude


@dataclass(frozen=True)
class Updating:
    """What an *Update* press fits: the parameters' kinds, the residuals, the regularization λ."""

    kinds: tuple[Kind, ...] = (Kind.SPRING,)
    residuals: Residuals = field(default_factory=Residuals)
    regularization: float = 0.0


@dataclass(frozen=True)
class Phasors:
    """Each mass's steady response at the drive frequency, x = Re(X e^{iωt}), the force F sin ωt's phase taken as
    −90° (so a phase of −180° is a quarter period behind the force): the structure's and the model's (m)."""

    structure: np.ndarray  # (n,) complex
    model: np.ndarray  # (n,) complex
    periods: int


class LiveUpdating(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        structure: ChainSystem,
        errors: Errors,
        test: Test,
        drive: Drive | None = None,
        updating: Updating | None = None,
    ) -> None:
        self.structure = ChainSystem(structure.masses, structure.stiffness, structure.damping)
        self.errors = errors.resized(structure.n)
        self.test = test
        self.drive = self._fit(drive or Drive())
        self.updating = updating or Updating()
        self.clock = StepClock()
        self._correlation: Correlation | None = None
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    def _fit(self, drive: Drive) -> Drive:
        return replace(drive, mode=min(max(drive.mode, 0), max(len(self.test.modes) - 1, 0)))

    @property
    def n(self) -> int:
        return self.structure.n

    @property
    def model(self) -> ChainSystem:
        return self.errors.model(self.structure)

    @property
    def freq(self) -> float:
        """The drive's frequency (Hz): the test mode's, or the structure's slowest if the test found none."""
        if self.test.modes:
            return self.test.modes[self.drive.mode].fn_hz
        return modal_analysis(self.structure).modes[0].fn_hz

    def correlation(self) -> Correlation:
        """The model against the test now."""
        if self._correlation is None:
            self._correlation = correlate(self.structure, self.errors, self.test)
        return self._correlation

    def _build(self) -> None:
        """The two chains' update, block diagonal, one input (the sine on each one's m1), and the step."""
        n = self.n
        As, Bs = state_space(self.structure)
        Am, Bm = state_space(self.model)
        self.A = np.zeros((4 * n, 4 * n))
        self.A[: 2 * n, : 2 * n], self.A[2 * n :, 2 * n :] = As, Am
        self.B = np.concatenate([Bs[:, :1], Bm[:, :1]])
        fastest = max(float(np.abs(np.linalg.eigvals(self.A)).max()) / TWO_PI, self.freq)
        h = min(LONGEST_STEP, 1.0 / (STEPS_PER_PERIOD * fastest))
        self.h = 2.0 ** math.floor(math.log2(h))
        self._correlation = None

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.A.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, the model as it is."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._build()
        self.z = np.zeros(4 * self.n)
        self.phase = 0.0  # the drive's, now
        self._knot = 0.0  # its force at the last step
        self.record = SampleBuffer(2 * self.n + 1)  # the structure's x, the model's x, the force
        self._restart_updating()

    def _restart_updating(self) -> None:
        """The updating starts again from the model as it is."""
        self.start = self.errors
        self.history: list[Iteration] = []
        self._pairs: list[tuple[int, int]] = []
        self._params: list[Parameter] = []

    def _change_model(self, errors: Errors) -> None:
        """The model's live change: its masses by `change_masses`' rule, the structure running on."""
        errors = errors.resized(self.n)
        n = self.n
        old = self.model
        self.errors = errors
        z = self.z.copy()
        z[3 * n :] = change_masses(old.masses, self.model.masses, z[3 * n :]).rates
        self._build()
        self.z = z
        self.mark_change()

    def set_errors(self, errors: Errors) -> None:
        if not _same(errors.resized(self.n), self.errors):
            self._change_model(errors)
            self._restart_updating()

    def set_model(self, system: ChainSystem) -> None:
        """The model as the reader holds it: its errors are its values over the structure's."""
        s = self.structure
        self.set_errors(Errors(system.masses / s.masses, system.stiffness / s.stiffness, system.damping / s.damping))

    def set_drive(self, drive: Drive) -> None:
        drive = self._fit(drive)
        if drive != self.drive:
            self.drive = drive
            self._build()
            self.mark_change()

    def set_test(self, test: Test) -> None:
        self.test = test
        self.drive = self._fit(self.drive)
        self._build()
        self.mark_change()
        self._restart_updating()

    def set_updating(self, updating: Updating) -> None:
        if updating != self.updating:
            self.updating = updating
            self._restart_updating()

    def set_structure(self, structure: ChainSystem, test: Test) -> None:
        """Another chain to test, measured: back to rest."""
        self.structure = ChainSystem(structure.masses, structure.stiffness, structure.damping)
        self.errors = self.errors.resized(structure.n)
        self.test = test
        self.drive = self._fit(self.drive)
        self.reset()

    def update_step(self) -> Iteration | None:
        """One Gauss–Newton step from where the updating started, applied to the model live (None: no pairs or no
        parameters to fit)."""
        u = self.updating
        if not self.history:
            self._pairs = [(p.test, p.model) for p in self.correlation().pairs]
            self._params = parameters(self.n, list(u.kinds))
            if not self._pairs or not self._params:
                return None
            r = residual(self.structure, self.start, self.test, self._pairs, u.residuals)
            first = Iteration(np.zeros(len(self._params)), self.start, float(np.linalg.norm(r)), np.zeros(0))
            self.history.append(first)
        step, _ = gauss_newton_step(
            self.structure,
            self.start,
            self.test,
            self._params,
            self._pairs,
            self.history[-1].theta,
            u.residuals,
            u.regularization,
        )
        self.history.append(step)
        self._change_model(step.errors)
        return step

    @property
    def params(self) -> list[Parameter]:
        """The parameters the updating fits (empty before its first step)."""
        return self._params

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
        t = self.t + self.h * np.arange(1, steps + 1)
        phase = self.phase + TWO_PI * self.freq * self.h * np.arange(1, steps + 1)
        f = self.drive.force * np.sin(phase)
        Phi, G0, G1 = self._update()
        z = foh.run(Phi, G0, G1, np.concatenate([[self._knot], f]), self.z)[1:]
        self.record.extend(t, np.column_stack([z[:, :n], z[:, 2 * n : 3 * n], f]))
        self.z = z[-1].copy()
        self.phase = float(phase[-1] % TWO_PI)
        self._knot = float(f[-1])
        self.t = float(t[-1])
        return steps

    @property
    def x_structure(self) -> np.ndarray:
        return self.z[: self.n]

    @property
    def x_model(self) -> np.ndarray:
        n = self.n
        return self.z[2 * n : 3 * n]

    @property
    def force(self) -> float:
        return self._knot

    def phasors(self, periods: int = PERIODS) -> Phasors | None:
        """Each mass's response at the drive frequency over the last whole `periods` (fewer if that's all there is
        since the last change, None under one), both chains."""
        t, y = self.since_change()
        period = 1.0 / self.freq
        whole = min(periods, int((t[-1] - t[0]) / period) if t.size > 1 else 0)
        if whole < 1:
            return None
        keep = t > t[-1] - whole * period
        t, y = t[keep], y[keep]
        # the force is F sin(phase): its phasor is −i F, so referring each response to it, x = Re(X e^{i phase})
        w = np.exp(-1j * self._phases(t))
        X = 2.0 * (w[:, None] * y[:, : 2 * self.n]).mean(axis=0)
        n = self.n
        return Phasors(X[:n], X[n:], whole)

    def _phases(self, t: np.ndarray) -> np.ndarray:
        """The drive's phase at the record's times `t` (since the last change, so at one frequency)."""
        return self.phase - TWO_PI * self.freq * (self.t - t)


def _same(a: Errors, b: Errors) -> bool:
    return (
        np.array_equal(a.mass, b.mass)
        and np.array_equal(a.stiffness, b.stiffness)
        and np.array_equal(a.damping, b.damping)
    )
