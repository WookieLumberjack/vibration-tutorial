"""The double pendulum live (#478 Phase 4, Deriving the equations' second system): stepped as it swings, changed
as it swings, with its linear ghost and a twin.

The run steps the whole equations (`core/double_pendulum.rk4`) and beside them two others from the same start:

- the **ghost**, the small-swing equations M θ̈ + C θ̇ + K θ = 0 stepped exactly (`linear_system`): it keeps with
  the whole one for small swings and parts from it for large ones;
- the **twin**, the whole equations again from `TWIN` rad further over on the lower rod: it stays with the run
  for small swings, and for large ones (chaos) the gap grows exponentially (`apart`).

A change while it swings is a physical event, as on the Pendulums page:

- `set_pendulum(p)`: the angles are kept and so are the generalized momenta ∂T/∂θ̇ (the run's, the twin's, the
  ghost's by its own M), the speeds following; the stored energy's jump (the masses', the lengths', g's) is booked
  as `changes`. A damper changes only the loss.
- `hold(θ₁, θ₂)` then `let_go()`: a hand holds both rods still there (the clock stops while held, its work
  `released`); let go, all three swing from there.
- `advance(duration)`: step on (nothing while held), the samples into `record`; the part of a step left over is
  carried (`StepClock`): it's a `stepping.Stepper`.

The record (`COLUMNS`) keeps each sample's angles and speeds, the ghost's and the twin's angles, the energies
(the potential from hanging at rest) and the ledger, so `energy_view` shows the balance closing.

Working on it: Qt-free (the package's docstring); `tests/test_live_double_pendulum.py` checks a pluck against
`double_pendulum.swing`, the ghost for small swings, the twin parting in chaos, the live change and the balance.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

from ..core.double_pendulum import (
    TWIN,
    DoublePendulum,
    linear_system,
    matrices,
    momenta,
    rk4,
    speeds,
    step_size,
)
from ..core.simulator import MAX_STEPS_PER_ADVANCE
from ..core.stepping import StepClock
from .live_mass import EnergyRow, EnergyView
from .record import SampleBuffer
from .text import fmt, number

COLUMNS = (
    "th1",
    "th2",
    "w1",
    "w2",
    "ghost1",
    "ghost2",
    "twin1",
    "twin2",
    "kinetic",
    "potential",
    "dissipated",
    "released",
    "changes",
)
COL = {name: i for i, name in enumerate(COLUMNS)}


def energy(p: DoublePendulum, z) -> float:
    """Stored: T + V − V at rest."""
    kinetic, potential = p.energies(*z[:4])
    rest = p.energies(0.0, 0.0, 0.0, 0.0)[1]
    return float(kinetic + potential - rest)


def wrapped(d: np.ndarray) -> np.ndarray:
    """Each angle's difference within ±π."""
    return np.abs(np.angle(np.exp(1j * np.asarray(d))))


class LiveDoublePendulum:
    """The double pendulum, stepped live and changed as it swings (see the module)."""

    def __init__(self, pendulum: DoublePendulum | None = None, capacity: int = 200_000) -> None:
        self.pendulum = pendulum or DoublePendulum()
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.clock = StepClock()
        self.t = 0.0
        self.z = np.zeros(4)
        self.ghost = np.zeros(4)
        self.twin = np.zeros(4)
        self.held: tuple[float, float] | None = None
        self.changed_at = 0.0
        self.edits: list[float] = []
        self.dissipated = self.released = self.changes = 0.0
        self._maps: dict[float, np.ndarray] = {}

    @property
    def stored(self) -> float:
        return energy(self.pendulum, self.z)

    def apart(self) -> float:
        """How far the twin has drifted from the run (rad, both angles' gaps added, each within ±π)."""
        return float(wrapped(self.z[:2] - self.twin[:2]).sum())

    def _phi(self, h: float) -> np.ndarray:
        Phi = self._maps.get(h)
        if Phi is None:
            Phi = self._maps[h] = scipy.linalg.expm(linear_system(self.pendulum) * h)
        return Phi

    # ------------------------------------------------------------- what the reader does
    def set_pendulum(self, p: DoublePendulum) -> None:
        """A live change (see the module): the angles and the momenta ∂T/∂θ̇ kept, the energy's jump booked."""
        old = self.pendulum
        if p == old:
            return
        before = self.stored
        for z in (self.z, self.twin):
            z[2:] = speeds(p, z[0], z[1], momenta(old, *z))
        self.ghost[2:] = np.linalg.solve(matrices(p).M, matrices(old).M @ self.ghost[2:])
        self.pendulum = p
        self._maps = {}
        self.changes += self.stored - before
        self.edits.append(self.t)
        self.changed_at = self.t

    def hold(self, th1: float, th2: float) -> None:
        """A hand holds the rods still at (θ₁, θ₂); the ghost there too, the twin TWIN further over."""
        before = self.stored
        self.held = (float(th1), float(th2))
        self.z = np.array([th1, th2, 0.0, 0.0])
        self.ghost = self.z.copy()
        self.twin = np.array([th1, th2 + TWIN, 0.0, 0.0])
        self.released += self.stored - before

    def let_go(self) -> None:
        self.held = None
        self.changed_at = self.t

    def reset(self) -> None:
        """Back to t = 0 hanging still, the record and books cleared, the pendulum as it is."""
        self.record.clear()
        self.clock.reset()
        self.t = 0.0
        self.z, self.ghost, self.twin = np.zeros(4), np.zeros(4), np.zeros(4)
        self.held = None
        self.changed_at = 0.0
        self.edits = []
        self.dissipated = self.released = self.changes = 0.0

    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held): the number of samples recorded."""
        if self.held is not None or duration <= 0:
            return 0
        p = self.pendulum
        h = step_size(p)
        n = self.clock.steps(duration, h, MAX_STEPS_PER_ADVANCE)
        if n == 0:
            return 0
        whole = rk4(p, self.z, h, n)
        twin = rk4(p, self.twin, h, n)
        Phi = self._phi(h)
        ghost = np.empty((n, 4))
        g = self.ghost
        for i in range(n):
            g = Phi @ g
            ghost[i] = g
        ts = self.t + h * np.arange(1, n + 1)
        rows = np.empty((n, len(COLUMNS)))
        rows[:, COL["th1"] : COL["w2"] + 1] = whole[:, :4]
        rows[:, COL["ghost1"] : COL["ghost2"] + 1] = ghost[:, :2]
        rows[:, COL["twin1"] : COL["twin2"] + 1] = twin[:, :2]
        kinetic, potential = p.energies(*whole[:, :4].T)
        rows[:, COL["kinetic"]] = kinetic
        rows[:, COL["potential"]] = potential - p.energies(0.0, 0.0, 0.0, 0.0)[1]
        rows[:, COL["dissipated"]] = self.dissipated + whole[:, 4]
        rows[:, COL["released"]] = self.released
        rows[:, COL["changes"]] = self.changes
        self.record.extend(ts, rows)
        self.t = float(ts[-1])
        self.z, self.twin, self.ghost = whole[-1, :4].copy(), twin[-1, :4].copy(), ghost[-1].copy()
        self.dissipated += float(whole[-1, 4])
        return n

    def since_change(self) -> tuple[np.ndarray, np.ndarray]:
        """The record's samples after the last change (`changed_at`): (t, columns)."""
        t, y = self.record.t[: self.record.size], self.record.y[: self.record.size]
        i0 = int(np.searchsorted(t, self.changed_at, side="right"))
        return t[i0:], y[i0:]


def energy_view(t: np.ndarray, y: np.ndarray) -> EnergyView | None:
    """The energy balance over the record `(t, y)` (its `COLUMNS`) and the ledger at its end, or None if empty."""
    if t.size == 0:
        return None
    c = COL
    stored = y[:, c["kinetic"]] + y[:, c["potential"]]
    put_in = y[:, c["released"]]
    taken_out = y[:, c["dissipated"]]
    changes = y[:, c["changes"]]
    end = y[-1]
    residual = float(put_in[-1] + changes[-1] - taken_out[-1] - stored[-1])
    rows = (
        EnergyRow("Put in by your hand", float(end[c["released"]]), "muted"),
        EnergyRow("Changing the pendulum", float(end[c["changes"]]), "energy.added"),
        EnergyRow("Taken out by the joints' dampers", -float(end[c["dissipated"]]), "energy.dissipated"),
        EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
    )
    scale = max(abs(r.value) for r in rows)
    text = (
        f"Stored now {fmt(float(stored[-1]), 'J')}: what your hand put in, less what the dampers took out, with "
        f"the changes' own work. It closes to {fmt(abs(residual), 'J', 2, smallest='p')}"
        + (f" ({number(abs(residual) / scale, 2)} of the largest term)." if scale > 0 else ".")
    )
    return EnergyView(t, stored, put_in, taken_out, changes, rows, residual, text)
