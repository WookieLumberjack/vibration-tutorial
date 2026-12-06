"""The Numerical integration page's live run (#478 Phase 4): the oscillator's true motion, and two schemes stepping it
beside it, a step at a time, changed as they run.

The page's body, as `live_mass.LiveMass` is the Single oscillator's. Three things move on the one oscillator
(`core/integration.py`'s `Model`: a mass on a spring and a damper, perhaps with a light mass on a stiff spring hung
from it):

- **The true motion**, in closed form (`closed_form`) from the last change: exact at any instant, whatever the step.
  The page draws it as the ghost each scheme's mass is seen against, and samples it finely for the trace
  (`sample_step`).
- **Two schemes' runs** (`core/integration.py`'s `Run`), each in a slot: each steps when the clock passes its next
  step, t<sub>n</sub> + Δt, so its mass jumps from one step's position to the next and holds there between: a
  strobe, its samples dots on the trace. A run that passes `BLOWN` times the true swing has *blown up*: it stops,
  and its time is kept (`blew_at`), until a pluck, a reset or a new scheme in its slot starts it again.

What the reader does, and what each does to the runs (the interaction logic, here rather than in Qt handlers):

- `set_step(h)`: Δt changed (a box, or the step dragged on a plot). Each run carries on from where it is, its next
  step h after its last; the true motion doesn't notice.
- `set_model(model)`: m, k, c or the stiff mode changed while it runs, by `Simulator.set_system`'s rules, the same
  for the true motion and each run: x is kept, a heavier mass keeps the momentum (it captures its extra at rest), a
  lighter one the speed. A stiff mode added starts with the light mass at the first's place and speed. Δt is kept
  in seconds, so a stiffer spring is fewer steps a period, as a code's fixed step would be.
- `set_schemes(pair)`, `set_alpha(α)`: a new scheme in a slot starts from the true motion now; HHT-α's α carries
  its run on.
- `set_drive(drive)`: the force F sin 2πft on the first mass. Its phase runs on, so a new frequency joins on with
  no jump.
- `hold(x)` then `let_go()`: a hand holds the first mass still at x (the clock stops), then lets go: the true
  motion and both runs start from there, at rest. That's a pluck.
- `advance(duration)`: run on by `duration` (nothing while held): the true motion sampled, each run's steps
  taken. It's a `stepping.Stepper`.

`changed_at` is each slot's last change (any of the above that touches its run): `view_models/integration.py`
measures a run's period and growth only after it. The records: `record`, the true motion's samples (`COLUMNS`);
`steps[i]`, slot i's steps (`STEP_COLUMNS`: x₁, x₂, and the error in x₁ against the true motion at that step).

Working on it: Qt-free (the package's docstring); `tests/test_live_integration.py` checks the runs match
`simulate`'s, the live changes' rules, blowing up and a pluck. The schemes are `core/integration.py`'s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.integration import TWO_PI, Model, Run, Scheme, closed_form
from ..core.model import change_masses
from ..core.stepping import MAX_STEPS
from .live_run import after
from .record import SampleBuffer

COLUMNS = ("x", "x2")  # the true motion's samples (x2: NaN without the stiff mode)
STEP_COLUMNS = ("x", "x2", "error")  # a run's steps
COL = {name: i for i, name in enumerate(STEP_COLUMNS)}
BLOWN = 50.0  # a run past this many times the true swing has blown up
SAMPLES_A_PERIOD = 200  # of the true motion, a period of the first mode ...
FASTEST = 1e-4  # s: ... but no closer than this (a stiff mode's ripple is drawn coarser)
PAIR = (Scheme.CENTRAL, Scheme.AVERAGE)


@dataclass(frozen=True)
class Drive:
    """The force F sin 2πft on the first mass (N, Hz)."""

    force: float = 0.0
    freq_hz: float = 2.0


def period(model: Model) -> float:
    """The first mode's period T₁ (s)."""
    f = float(model.frequencies_hz()[0])
    return 1.0 / f if f > 0 else 1.0


def sample_step(model: Model, drive: Drive) -> float:
    """How often the true motion is sampled for the trace (see the module)."""
    shortest = period(model)
    if drive.force and drive.freq_hz > 0:
        shortest = min(shortest, 1.0 / drive.freq_hz)
    return max(shortest / SAMPLES_A_PERIOD, FASTEST)


def at_rest(model: Model, x: float) -> np.ndarray:
    """The state with every mass at x, at rest (the light mass's spring unstretched)."""
    return np.concatenate([np.full(model.n, x), np.zeros(model.n)])


class LiveIntegration:
    """The true motion and two schemes' runs, live (see the module)."""

    def __init__(
        self,
        model: Model | None = None,
        h: float | None = None,
        schemes: tuple[Scheme, Scheme] = PAIR,
        alpha: float = -0.1,
        drive: Drive | None = None,
        x0: float = 0.01,
        capacity: int = 200_000,
    ) -> None:
        self.model = model or Model()
        self.h = h or period(self.model) / 10
        self.schemes = schemes
        self.alpha = alpha
        self.drive = drive or Drive()
        self.x0 = x0
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.steps = [SampleBuffer(len(STEP_COLUMNS), capacity) for _ in schemes]
        self.runs: list[Run | None] = [None, None]
        self.blew_at: list[float | None] = [None, None]  # when each slot's run blew up
        self.changed_at = [0.0, 0.0]
        self.reset()

    # ------------------------------------------------------------- the state
    def reset(self) -> None:
        """Back to t = 0, the first mass at x₀ at rest, the records cleared; the model, step and schemes as they are."""
        self.t = 0.0
        self.held: float | None = None
        self.edits: list[float] = []
        self.record.clear()
        for b in self.steps:
            b.clear()
        self._anchor(at_rest(self.model, self.x0), 0.0)
        self.swing = abs(self.x0) + abs(self.drive.force) / max(self.model.stiffness, 1e-12)
        self._start_runs()

    def _anchor(self, z: np.ndarray, phase: float) -> None:
        """The true motion carries on from state z now, the drive at `phase`."""
        self.anchor_t, self.anchor_z, self.phase = self.t, z, phase

    def _phase_at(self, t: float) -> float:
        return self.phase + TWO_PI * self.drive.freq_hz * (t - self.anchor_t)

    def force(self, t: float) -> np.ndarray:
        """The force vector at t (what the runs step with)."""
        f = np.zeros(self.model.n)
        f[0] = self.drive.force * math.sin(self._phase_at(t))
        return f

    def true_state(self, t: float | np.ndarray) -> np.ndarray:
        """The true motion's state [x; ẋ] at t (a row a time), from the last change."""
        d = self.drive
        tau = np.atleast_1d(np.asarray(t, dtype=float)) - self.anchor_t
        return closed_form(self.model, self.anchor_z, d.force, d.freq_hz, self.phase, tau)

    def _start_runs(self, slots: tuple[int, ...] = (0, 1)) -> None:
        """Start the slots' runs from the true motion now."""
        z = self.true_state(self.t)[0]
        n = self.model.n
        for i in slots:
            self.runs[i] = Run(self.schemes[i], self.model, z[:n], z[n:], self.t, self.force, self.alpha)
            self.blew_at[i] = None
            self.changed_at[i] = self.t

    def _changed(self) -> None:
        self.edits.append(self.t)
        self.changed_at = [self.t, self.t]

    # ------------------------------------------------------------- what the reader does
    def set_step(self, h: float) -> None:
        if h == self.h or h <= 0:
            return
        self.h = h
        self._changed()

    def set_model(self, model: Model) -> None:
        """A live change of m, k, c or the stiff mode (see the module)."""
        old = self.model
        if model == old:
            return

        def carried(z: np.ndarray, n_old: int) -> np.ndarray:
            x, v = z[:n_old], z[n_old:]
            # both masses scale with m (the stiff one is 0.1 m): a capture keeps the momentum, a drop the speed
            v = change_masses(np.full(v.size, old.mass), np.full(v.size, model.mass), v).rates
            if model.n > n_old:  # the light mass hung on at the first's place and speed
                x, v = np.append(x, x[0]), np.append(v, v[0])
            return np.concatenate([x[: model.n], v[: model.n]])

        self._catch_up()
        states = [None if run is None else carried(np.concatenate([run.x, run.v]), old.n) for run in self.runs]
        z = carried(self.true_state(self.t)[0], old.n)
        self.model = model
        self._anchor(z, self._phase_at(self.t))
        n = model.n
        for run, state in zip(self.runs, states):
            if run is not None and state is not None:
                run.restart(model, state[:n], state[n:])
        self._changed()

    def set_schemes(self, schemes: tuple[Scheme, Scheme]) -> None:
        new = tuple(i for i in (0, 1) if schemes[i] is not self.schemes[i])
        if not new:
            return
        self.schemes = schemes
        for i in new:
            self.steps[i].clear()
        self._start_runs(new)

    def set_alpha(self, alpha: float) -> None:
        if alpha == self.alpha:
            return
        self.alpha = alpha
        for i, run in enumerate(self.runs):
            if run is not None and run.scheme is Scheme.HHT:
                run.alpha = alpha
                run.restart(run.model, run.x, run.v)
                self.changed_at[i] = self.t

    def set_drive(self, drive: Drive) -> None:
        if drive == self.drive:
            return
        self._catch_up()
        z, phase = self.true_state(self.t)[0], self._phase_at(self.t)
        self.drive = drive
        self._anchor(z, phase)
        self.swing = max(self.swing, abs(drive.force) / max(self.model.stiffness, 1e-12))
        self._changed()

    def hold(self, x: float) -> None:
        """A hand holds the first mass still at x (see the module)."""
        self.held = x
        self._anchor(at_rest(self.model, x), self._phase_at(self.t))
        self.swing = max(self.swing, abs(x))

    def let_go(self) -> None:
        if self.held is None:
            return
        self.held = None
        self._start_runs()
        self.edits.append(self.t)

    # ------------------------------------------------------------- running
    @property
    def x(self) -> float:
        """The true motion's x₁ now."""
        return float(self.true_state(self.t)[0, 0])

    def run_x(self, i: int) -> np.ndarray | None:
        """Slot i's masses where its last step left them (None once it has blown up)."""
        run = self.runs[i]
        return None if run is None else run.x

    def advance(self, duration: float) -> int:
        """Run on by `duration` s (see the module): the true motion's samples taken. Past `MAX_STEPS`
        steps of a run it runs on less far, so a fine step on a stiff spring runs slower than asked, not wrong."""
        if self.held is not None or duration <= 0:
            return 0
        t0, t1 = self.t, self.t + min(duration, MAX_STEPS * self.h)
        dt = sample_step(self.model, self.drive)
        grid = np.arange(math.floor(t0 / dt) + 1, math.floor(t1 / dt + 1e-9) + 1) * dt
        if grid.size:
            z = self.true_state(grid)
            rows = np.full((grid.size, len(COLUMNS)), np.nan)
            rows[:, 0] = z[:, 0]
            if self.model.n > 1:
                rows[:, 1] = z[:, 1]
            self.record.extend(grid, rows)
            self.swing = max(self.swing, float(np.max(np.abs(z[:, 0]))))
        for i, run in enumerate(self.runs):
            if run is not None:
                self._step(i, run, t1)
        self.t = t1
        return int(grid.size)

    def _step(self, i: int, run: Run, until: float) -> None:
        count = int(max((until - run.t) / self.h + 1e-9, 0))
        if count:
            self._take(i, run, np.full(count, self.h))

    def _catch_up(self) -> None:
        """Step each run up to now, a part of a step, so a change reaches the runs at the instant it reaches the
        true motion: a run is up to a step behind the clock between its steps."""
        for i, run in enumerate(self.runs):
            if run is not None and self.t - run.t > 1e-9 * self.h:
                self._take(i, run, np.array([self.t - run.t]))

    def _take(self, i: int, run: Run, sizes: np.ndarray) -> None:
        """Slot i's run takes steps of these sizes, into its record; past `BLOWN` it stops (see the module)."""
        ts, rows = np.empty(sizes.size), np.full((sizes.size, len(STEP_COLUMNS)), np.nan)
        bound = BLOWN * max(self.swing, 1e-12)
        k = sizes.size - 1
        for j, h in enumerate(sizes):
            run.step(float(h))
            ts[j] = run.t
            rows[j, : run.model.n] = run.x[:2]
            if not abs(run.x[0]) < bound:
                self.runs[i], self.blew_at[i], k = None, run.t, j
                break
        ts, rows = ts[: k + 1], rows[: k + 1]
        rows[:, COL["error"]] = rows[:, 0] - self.true_state(ts)[:, 0]
        self.steps[i].extend(ts, rows)

    def since_change(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Slot i's steps after its last change: (t, columns)."""
        return after(self.steps[i], self.changed_at[i])
