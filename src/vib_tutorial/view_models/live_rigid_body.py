"""The rigid body live (#478 Phase 4, 3D rigid body): tumbling as it runs, changed and kicked as it runs.

The run steps `core/rigid_body.Tumbler` (RK4 on its quaternion and its angular momentum about G, the torque's work
alongside). What the reader does to it, each a physical event (#478 item 4) with its energy booked:

- `start(axis, rate, nudge, pose)`: let go spinning `rate` about principal axis `axis`, `nudge` degrees off it
  toward the next (`start_rate`), turned by Euler's z-x-z `pose` (degrees). The clock starts again.
- `set_body(body)`: a box, a grip or the dragged point mass changed the body as it turns. Nothing outside acts,
  so its angular momentum about G, L, is kept, and with it the orientation: ω = I⁻¹BᵀL follows the new inertia,
  as a skater spins faster pulling her arms in. The energy's jump ½Lᵀ(I′⁻¹ − I⁻¹)L is the hand's work
  (`changes`). (The point mass dragged moves G in the body too; the motion is about G, so it carries on there.)
- `kick(impulse, held)`: a torque impulse (N·m·s, its components in space's axes or the body's) delivered over
  `KICK_TIME`: L jumps by it (exactly, held in space), and the energy by the torque's work, stepped with the
  motion (`work`).
- `advance(duration, max_steps)`: step on, the samples into `record` (thinned between kicks: `Tumbler`'s
  `thin`). It's a `stepping.Stepper`.

The record (`COLUMNS`) keeps each sample's q, L, τ, the kinetic energy with the body of the time, and the ledger,
so `energy_view` shows the balance closing through every kick and change; `edits` keeps the changes' times.

Working on it: Qt-free (the package's docstring); `tests/test_live_rigid_body.py` checks a start, a change keeping
L, a kick's impulse and work, and the balance.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import rotation
from ..core.rigid_body import MAX_STEPS_PER_ADVANCE, Body, Torque, Tumbler
from .live_mass import EnergyRow, EnergyView
from .record import SampleBuffer
from .text import fmt, number

KICK_TIME = 0.05  # s a kick's impulse is spread over
MARK_GAP = 0.25  # s: changes closer than this (a grip's drag) share one mark
COLUMNS = ("q0", "q1", "q2", "q3", "L1", "L2", "L3", "tau1", "tau2", "tau3", "kinetic", "work", "changes")
COL = {name: i for i, name in enumerate(COLUMNS)}
Q, MOMENTUM, TORQUE = slice(0, 4), slice(4, 7), slice(7, 10)


def start_rate(body: Body, axis: int, rate: float, nudge_deg: float) -> np.ndarray:
    """ω in the body's axes at the start: `rate` about principal axis `axis`, tipped `nudge_deg` toward the next."""
    _, P = body.principal()
    d = math.radians(nudge_deg)
    return rate * (math.cos(d) * P[:, axis] + math.sin(d) * P[:, (axis + 1) % 3])


class LiveRigidBody:
    """The body, tumbling live, changed and kicked as it turns (see the module)."""

    def __init__(self, body: Body | None = None, capacity: int = 200_000) -> None:
        self.body = body or Body()
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.sim = Tumbler(self.body, (0.0, 0.0, 0.0))
        self.changes = 0.0
        self.edits: list[float] = []
        self.start_q = np.array([1.0, 0.0, 0.0, 0.0])
        self._sample()

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.sim.q)

    @property
    def L(self) -> np.ndarray:
        """The angular momentum about G, in space."""
        return np.asarray(self.sim.L)

    @property
    def B(self) -> np.ndarray:
        """The body's axes in space, as columns."""
        return rotation.matrix(self.q)

    def omega(self) -> np.ndarray:
        """ω in space."""
        return self.B @ self.sim.body_rate()

    def torque(self) -> np.ndarray:
        """The torque acting now, in space."""
        sim = self.sim
        if sim.held is Torque.NONE or sim.t >= sim.torque_until:
            return np.zeros(3)
        tau = np.asarray(sim.torque, dtype=float)
        return self.B @ tau if sim.held is Torque.BODY else tau

    def kinetic(self) -> float:
        return self.sim.energy()

    def _sample(self) -> None:
        """The state now as the record's next row (a start, a change)."""
        row = np.concatenate([self.q, self.L, self.torque(), [self.kinetic(), self.sim.work, self.changes]])
        self.record.extend(np.array([self.t]), row[None])

    def _changed(self) -> None:
        if self.edits and self.t - self.edits[-1] < MARK_GAP:
            self.edits[-1] = self.t
        else:
            self.edits.append(self.t)

    # ------------------------------------------------------------- what the reader does
    def start(self, axis: int, rate: float, nudge: float, pose: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        """Let it go from the start: see the module. The record and the books start again."""
        omega = start_rate(self.body, axis, rate, nudge)
        self.start_q = rotation.quaternion(rotation.from_euler(*np.radians(pose)))
        self.sim = Tumbler(self.body, (float(omega[0]), float(omega[1]), float(omega[2])), q=list(self.start_q))
        self.record.clear()
        self.changes = 0.0
        self.edits = []
        self._sample()

    def set_body(self, body: Body) -> None:
        """A live change of the body: L and the orientation kept, the energy's jump booked (see the module)."""
        if body == self.body:
            return
        self.body = body
        self.changes += self.sim.set_body(body)
        self._changed()
        self._sample()

    def kick(self, impulse: tuple[float, float, float] | np.ndarray, held: Torque = Torque.SPACE) -> None:
        """A torque impulse (N·m·s, in the axes it's `held` in) over KICK_TIME from now."""
        J = np.asarray(impulse, dtype=float)
        if not np.any(J) or held is Torque.NONE:
            return
        sim = self.sim
        sim.held = held
        tau = J / KICK_TIME
        sim.torque = (float(tau[0]), float(tau[1]), float(tau[2]))
        sim.kick(KICK_TIME)
        self._changed()

    def advance(self, duration: float, max_steps: int = MAX_STEPS_PER_ADVANCE) -> int:
        """Step on by about `duration` s (at most `max_steps`): the number of samples recorded."""
        if duration <= 0:
            return 0
        s = self.sim.advance(duration, max_steps=max_steps, thin=True)
        n = s.t.size
        if n == 0:
            return 0
        I = self.body.inertia()
        body_L = np.einsum("nji,nj->ni", rotation.matrix(s.q), s.momentum)
        kinetic = 0.5 * np.einsum("ni,ni->n", body_L, np.linalg.solve(I, body_L.T).T)
        rows = np.column_stack([s.q, s.momentum, s.torque, kinetic, s.work, np.full(n, self.changes)])
        self.record.extend(s.t, rows)
        return n

    @property
    def dropped(self) -> float:
        """s of the time last asked for that the step budget left out."""
        return self.sim.dropped

    @property
    def last_steps(self) -> int:
        return self.sim.last_steps


def energy_view(t: np.ndarray, y: np.ndarray) -> EnergyView | None:
    """The energy balance over the record `(t, y)` (its `COLUMNS`): the kinetic energy (all there is: no springs,
    no gravity) against what the kicks' torque did and what the changes did, from the record's first sample."""
    if t.size == 0:
        return None
    c = COL
    stored = y[:, c["kinetic"]]
    put_in = y[:, c["work"]] - y[0, c["work"]]
    changes = y[:, c["changes"]] - y[0, c["changes"]]
    taken_out = np.zeros_like(stored)
    start = float(stored[0])
    residual = float(start + put_in[-1] + changes[-1] - stored[-1])
    rows = (
        EnergyRow("At the start", start, "muted"),
        EnergyRow("Put in by the kicks", float(put_in[-1]), "force"),
        EnergyRow("Changing the body", float(changes[-1]), "energy.added"),
        EnergyRow("Stored now (½ω·L)", float(stored[-1]), "energy.stored"),
    )
    scale = max(abs(r.value) for r in rows)
    text = (
        f"Stored now {fmt(float(stored[-1]), 'J')}: what it started with, plus what the kicks did and the changes' "
        f"own terms. It closes to {fmt(abs(residual), 'J', 2, smallest='p')}"
        + (f" ({number(abs(residual) / scale, 2)} of the largest term)." if scale > 0 else ".")
    )
    return EnergyView(t, stored, start + put_in, taken_out, changes, rows, residual, text)
