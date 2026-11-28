"""The disc on the block live (#478 Phase 4, Deriving the equations): stepped as it runs, changed as it runs.

The run steps `core/disc_block.Steps` exactly, stick–slip under the block included. Every change happens at a
step boundary and is a physical event (#478 item 4), its energy booked as its own term:

- `set_system(p)`: a spring changed keeps x, s and their speeds, booking ½Δk₁x² + ½Δk₂s² (`spring_work`). The
  kinetic energy has three pieces, each a mass at its own speed: the block's M at ẋ, the disc's m at ẋ + ṡ and its
  spin I/r² at ṡ. A lighter piece drops what it loses at its speed (`carried_off`); then a heavier one captures
  its extra at rest, keeping the momenta 𝐌q̇ (the generalized momenta ∂T/∂q̇: Lagrange's own), and loses the
  capture's energy (`capture_loss`). A disc made a ring, say, spins slower for the spin it caught. A damper or
  the friction changes only the loss, and the disc's radius nothing: the motion never sees it.
- `hold(x, s)` then `let_go()`: a hand holds the block at x and the disc at s on it, still; the clock stops while
  it's held, and its work is `released`. Let go, the block slides if the springs pull it harder than the floor
  holds, and sticks otherwise.
- `advance(duration)`: step on (nothing while held), the samples into `record`. The part of a step left over is
  carried to the next (`Steps`' `StepClock`): it's a `stepping.Stepper`.

`changed_at` is the time of the last change or let-go; `edits` keeps the changes' times for the time plot's marks
(a drag's run of changes, within MARK_GAP, as one mark).

The record (`COLUMNS`) keeps each sample's x, s, ẋ, ṡ, the floor's force and whether it held the block, the
energies with the system of the time (the kinetic energy in its three pieces, each spring's), and the ledger, so
`energy_view` shows the balance closing through every change.

Working on it: Qt-free (the package's docstring); `tests/test_live_disc_block.py` checks the rules and the balance.
"""

from __future__ import annotations

import numpy as np

from ..core.disc_block import DiscBlock, Steps, accelerations, contact
from .live_mass import EnergyRow, EnergyView
from .record import SampleBuffer
from .text import fmt, number

COLUMNS = (
    "x",
    "s",
    "v",
    "w",
    "floor",
    "stuck",
    "block_ke",
    "disc_ke",
    "spin_ke",
    "wall_pe",
    "axle_pe",
    "dissipated",
    "heat",
    "released",
    "spring_work",
    "capture_loss",
    "carried_off",
)
COL = {name: i for i, name in enumerate(COLUMNS)}
MARK_GAP = 0.25  # s: changes closer than this (a grip's drag) share one mark on the time plot
BOOKS = ("released", "spring_work", "capture_loss", "carried_off")
KINETIC = ("block_ke", "disc_ke", "spin_ke")
POTENTIAL = ("wall_pe", "axle_pe")


def _inertia(block: float, disc: float, spin: float) -> np.ndarray:
    """𝐌 on (x, s) for the three pieces' masses."""
    return np.array([[block + disc, disc], [disc, disc + spin]])


class LiveDiscBlock:
    """The disc on the block, stepped live and changed as it runs (see the module)."""

    def __init__(self, system: DiscBlock | None = None, capacity: int = 200_000) -> None:
        self.system = system or DiscBlock()
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.held: tuple[float, float] | None = None
        self.changed_at = 0.0
        self.edits: list[float] = []
        self.books = dict.fromkeys(BOOKS, 0.0)
        self.steps = Steps(self.system)

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self.steps.t

    @property
    def z(self) -> np.ndarray:
        """[x, s, ẋ, ṡ]."""
        return self.steps.z

    @property
    def x(self) -> float:
        return float(self.z[0])

    @property
    def s(self) -> float:
        return float(self.z[1])

    @property
    def stuck(self) -> bool:
        """Whether the floor holds the block still now (held by a hand counts as not)."""
        return self.held is None and self.steps.stuck

    @property
    def floor_force(self) -> float:
        """The floor's friction on the block now (N, +x)."""
        return 0.0 if self.held is not None else self.steps.force

    @property
    def angle(self) -> float:
        """θ = s/r (rad): how far the disc has turned (with no spin, a block, it doesn't)."""
        return self.s / self.system.radius if self.system.spin > 0 else 0.0

    def accelerations(self) -> tuple[float, float]:
        """(ẍ, s̈) now (0 while held)."""
        if self.held is not None:
            return 0.0, 0.0
        return accelerations(self.system, self.z, self.steps.force, self.steps.stuck)

    def contact(self) -> float:
        """The block's force on the disc along its top now (N, +x): what rolling takes."""
        return contact(self.system, self.accelerations()[1])

    def stored(self) -> float:
        return self.system.stored(self.z)

    def _restart(self, z: np.ndarray) -> None:
        """The stepper rebuilt for the system now from z, the clock and the losses carried on."""
        old = self.steps
        self.steps = Steps(self.system, z, old.t)
        self.steps.dissipated, self.steps.heat = old.dissipated, old.heat

    def _changed(self) -> None:
        self.changed_at = self.t
        if self.edits and self.t - self.edits[-1] < MARK_GAP:
            self.edits[-1] = self.t
        else:
            self.edits.append(self.t)

    # ------------------------------------------------------------- what the reader does
    def set_system(self, system: DiscBlock) -> None:
        """A live change (see the module)."""
        if system == self.system:
            return
        old = self.system
        x, s, v, w = (float(a) for a in self.z)
        q, qd = np.array([x, s]), np.array([v, w])
        speeds = np.array([v, v + w, w])  # each piece's
        m_old = np.array([old.block, old.disc, old.spin])
        m_new = np.array([system.block, system.disc, system.spin])
        kept = np.minimum(m_old, m_new)
        self.books["carried_off"] += 0.5 * float(((m_old - kept) * speeds * speeds).sum())
        qd_new = qd
        if not np.array_equal(m_old, m_new):
            middle, heavier = _inertia(*kept), _inertia(*m_new)
            qd_new = np.linalg.solve(heavier, middle @ qd)  # the momenta 𝐌q̇ kept through the capture
            self.books["capture_loss"] += 0.5 * float(qd @ middle @ qd) - 0.5 * float(qd_new @ heavier @ qd_new)
        self.books["spring_work"] += 0.5 * ((system.k1 - old.k1) * x * x + (system.k2 - old.k2) * s * s)
        self.system = system
        if self.held is not None:
            qd_new = np.zeros(2)
        self._restart(np.concatenate([q, qd_new]))
        self._changed()

    def hold(self, x: float, s: float) -> None:
        """A hand holds the block at x and the disc at s on it, still."""
        before = self.stored()
        self.held = (float(x), float(s))
        self._restart(np.array([x, s, 0.0, 0.0]))
        self.books["released"] += self.stored() - before

    def let_go(self) -> None:
        if self.held is None:
            return
        self.held = None
        self._restart(self.z)  # the floor's grip worked out from the place it's let go
        self.changed_at = self.t

    def reset(self) -> None:
        """Back to t = 0 at rest, the record and books cleared; the system as it is."""
        self.record.clear()
        self.held = None
        self.changed_at = 0.0
        self.edits = []
        self.books = dict.fromkeys(BOOKS, 0.0)
        self.steps = Steps(self.system)

    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held): the number of samples recorded."""
        if self.held is not None or duration <= 0:
            return 0
        ts, zs, forces, lost, heat = self.steps.advance(duration)
        if ts.size == 0:
            return 0
        p = self.system
        rows = np.empty((ts.size, len(COLUMNS)))
        rows[:, COL["x"] : COL["w"] + 1] = zs
        rows[:, COL["floor"]] = forces
        rows[:, COL["stuck"]] = zs[:, 2] == 0.0 if p.sliding > 0 else 0.0
        for name, e in zip(KINETIC + POTENTIAL, p.energies(*zs.T), strict=True):
            rows[:, COL[name]] = e
        rows[:, COL["dissipated"]] = lost
        rows[:, COL["heat"]] = heat
        for name in BOOKS:
            rows[:, COL[name]] = self.books[name]
        self.record.extend(ts, rows)
        return ts.size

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
    stored = y[:, [c[name] for name in KINETIC + POTENTIAL]].sum(axis=1)
    put_in = y[:, c["released"]]
    taken_out = y[:, c["dissipated"]] + y[:, c["heat"]]
    changes = y[:, c["spring_work"]] - y[:, c["capture_loss"]] - y[:, c["carried_off"]]
    end = y[-1]
    residual = float(put_in[-1] + changes[-1] - taken_out[-1] - stored[-1])
    rows = (
        EnergyRow("Put in by your hand", float(end[c["released"]]), "muted"),
        EnergyRow("Changing the system", float(changes[-1]), "energy.added"),
        EnergyRow("Taken out by the dampers", -float(end[c["dissipated"]]), "energy.dissipated"),
        EnergyRow("Taken out by the floor's friction", -float(end[c["heat"]]), "force"),
        EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
    )
    scale = max(abs(r.value) for r in rows)
    text = (
        f"Stored now {fmt(float(stored[-1]), 'J')}: what your hand put in, less what the dampers and the floor took "
        f"out, with the changes' own terms. It closes to {fmt(abs(residual), 'J', 2, smallest='p')}"
        + (f" ({number(abs(residual) / scale, 2)} of the largest term)." if scale > 0 else ".")
    )
    return EnergyView(t, stored, put_in, taken_out, changes, rows, residual, text)
