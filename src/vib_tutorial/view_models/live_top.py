"""The top live (#478 Phase 5, Gyroscope): spinning as it runs, pushed, spun up and changed as it runs.

The run steps `core/gyroscope.TopSimulator` (its tip in a cup) or `core/sliding_top.SlidingSimulator` (on a
table). What the reader does to it, each a physical event (#478 item 4) with its energy booked:

- `start(motion, table)`: let go as `motion` says (in the cup), or on the table `table` (spinning at
  `motion.spin`, tilted `motion.tilt`, at rest otherwise). The clock and the books start again.
- `set_top(top, table)`: a box changed the top as it turns. Nothing outside acts in that instant, so the
  angular momentum (about the tip, in the cup; about G and G's momentum, on a table) and the orientation are
  kept; the energy's jump is the hand's (`changes`). A heavier top at the same spin precesses faster *right
  there*; g set to 0 leaves it wobbling freely. A change the motion can't carry (the shape, the tip, the
  weight's place) returns False: the page lets it go again.
- `push(torque)`: the hand's torque (N·m, in space) over `PUSH_TIME`: L jumps by torque × PUSH_TIME, and the
  energy by its work. A push across a steady precession sets it nodding.
- `spin(torque)`: the hand on the rim, a torque about the top's own axis while it's held (0 lets go): its
  work booked as it goes.
- `advance(duration)`: step on, the samples into `record` (every `RECORD_DT`). It's a `stepping.Stepper`.

The record (`COLUMNS`) keeps each sample's axis e₃, the disk's mark, L, G, the contact, and on a table
Jellett's J, the normal force and friction, and the ledger (the energy, the hand's work, friction's, the
changes), so `energy_view` shows the balance closing through every push and change; `edits` keeps the
changes' times.

Working on it: Qt-free (the package's docstring); `tests/test_live_top.py` checks a push's impulse and work, a
spin-up, a live change keeping L, and the balance, in the cup and on a table.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..core.gyroscope import MAX_STEPS_PER_ADVANCE, Motion, Top, TopSamples, TopSimulator
from ..core.sliding_top import RoundTop, SlideSamples, SlidingSimulator
from .live_run import EnergyRow, EnergyView, LiveRun, balance
from .record import SampleBuffer

PUSH_TIME = 0.05  # s a push's torque is held for
RECORD_DT = 1e-3  # s between the samples kept
COLUMNS = (
    "ex",
    "ey",
    "ez",
    "mx",
    "my",
    "mz",
    "Lx",
    "Ly",
    "Lz",
    "gx",
    "gy",
    "gz",
    "px",
    "py",
    "jellett",
    "normal",
    "fx",
    "fy",
    "energy",
    "hand",
    "friction",
    "changes",
)
COL = {name: i for i, name in enumerate(COLUMNS)}
AXIS, MARK, MOMENTUM, CENTRE, CONTACT = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 14)


def same_shape(a: Top, b: Top) -> bool:
    """Whether the cup's top can change from `a` to `b` as it turns: the same kind of plate (its mass, size,
    height and gravity can)."""
    return a.shape is b.shape


class LiveTop(LiveRun):
    """The top, spinning live, pushed, spun and changed as it turns (see the module)."""

    def __init__(self, motion: Motion | None = None, table: RoundTop | None = None, capacity: int = 200_000) -> None:
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.edits: list[float] = []
        self.start(motion or Motion(Top(), 0.0, 0.3), table)

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def on_table(self) -> bool:
        return isinstance(self.sim, SlidingSimulator)

    @property
    def dropped(self) -> float:
        """s of the time last asked for that the step budget left out."""
        return self.sim._clock.dropped

    @property
    def stopped(self) -> str:
        """Why a top on the table stopped (it hops, its rim touches), or ""."""
        sim = self.sim
        return sim.event.value if isinstance(sim, SlidingSimulator) and sim.event is not None else ""

    def last(self) -> np.ndarray:
        """The latest sample's row."""
        return self.record.y[self.record.size - 1]

    # ------------------------------------------------------------- what the reader does
    def start(self, motion: Motion, table: RoundTop | None = None) -> None:
        """Let it go from the start: see the module. The record and the books start again."""
        self.motion, self.table = motion, table
        self.sim: TopSimulator | SlidingSimulator = (
            TopSimulator(motion) if table is None else SlidingSimulator(table, motion.spin, motion.tilt)
        )
        self.clear_run()
        self.changes = 0.0
        self._bin = 0.0  # the last kept sample's RECORD_DT bin
        self._keep(self._now())

    def set_top(self, top: Top, table: RoundTop | None = None) -> bool:
        """A live change (see the module): True if the motion carries on, False if it must be let go again."""
        sim = self.sim
        if isinstance(sim, SlidingSimulator):
            if table is None or (table.offset, table.radius, table.rim) != (
                sim.top.offset,
                sim.top.radius,
                sim.top.rim,
            ):
                return False
            if table == sim.top:
                return True
            self.changes += sim.set_top(table)
            self.table = table
        else:
            if table is not None or not same_shape(top, sim.motion.top):
                return False
            if top == sim.motion.top:
                return True
            self.changes += sim.set_top(top)
        self.motion = replace(self.motion, top=top)
        self.mark_change()
        self._keep(self._now())
        return True

    def push(self, torque: tuple[float, float, float] | np.ndarray) -> None:
        """The hand's torque (N·m, in space) over PUSH_TIME from now."""
        tau = np.asarray(torque, dtype=float)
        if not np.any(tau):
            return
        self.sim.push((float(tau[0]), float(tau[1]), float(tau[2])), PUSH_TIME)
        self.mark_change(self.t + PUSH_TIME)  # what it does after the push is the new stretch

    def spin(self, torque: float) -> None:
        """The hand on the rim: a torque about the axis (N·m, + with the spin) while held; 0 lets go."""
        if bool(torque) != bool(self.sim.axial):  # the hand on, or off: a new stretch
            self.mark_change()
        self.sim.axial = float(torque)

    @property
    def held(self) -> bool:
        """Whether the hand is on it: spinning it, or a push still going."""
        return bool(self.sim.axial) or self.sim.push_left > 0

    def advance(self, duration: float, max_steps: int = MAX_STEPS_PER_ADVANCE) -> int:
        """Step on by about `duration` s: the number of samples recorded."""
        if duration <= 0:
            return 0
        s = self.sim.advance(duration)
        if s.t.size == 0:
            return 0
        rows = self._rows(s)
        keep = self._thin(s.t)
        self.record.extend(s.t[keep], rows[keep])
        return int(keep.size)

    def _thin(self, t: np.ndarray) -> np.ndarray:
        """The samples RECORD_DT apart (and the last, so the record ends where the top is)."""
        if self.on_table:  # the sliding top keeps a sample every RECORD_DT already
            return np.arange(t.size)
        bins = np.floor(t / RECORD_DT)
        k = np.flatnonzero(bins > np.concatenate([[self._bin], bins[:-1]]))  # the first sample in each new bin
        if k.size == 0 or k[-1] != t.size - 1:
            k = np.append(k, t.size - 1)
        self._bin = float(bins[-1])
        return k

    def _rows(self, s: TopSamples | SlideSamples) -> np.ndarray:
        n = s.t.size
        if isinstance(s, SlideSamples):
            return np.column_stack(
                [
                    s.axis,
                    s.mark,
                    s.momentum,
                    s.centre,
                    s.contact,
                    s.jellett,
                    s.normal,
                    s.friction,
                    s.energy,
                    s.hand,
                    s.work,
                    np.full(n, self.changes),
                ]
            )
        top = self.motion.top
        return np.column_stack(
            [
                s.axis,
                s.mark,
                s.momentum,
                top.height * s.axis,
                np.zeros((n, 2)),
                np.full((n, 4), math.nan),  # J, N and friction: a table's
                s.energy,
                s.work,
                np.zeros(n),
                np.full(n, self.changes),
            ]
        )

    def _now(self) -> TopSamples | SlideSamples:
        """The state now, as one sample."""
        sim = self.sim
        if isinstance(sim, SlidingSimulator):
            return sim.sample()
        e = np.array([sim.axis()])
        w, x, y, z = sim.q
        mark = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]])
        return TopSamples(np.array([sim.t]), e, mark, np.array([sim.energy()]), np.array([sim.L]), np.array([sim.work]))

    def _keep(self, s: TopSamples | SlideSamples) -> None:
        """A sample now (a start, a change), recorded whatever the thinning."""
        rows = self._rows(s)
        if self.record.size and self.record.t[self.record.size - 1] >= s.t[0]:
            self.record.y[self.record.size - 1] = rows[0]  # the same instant: the change's row replaces it
        else:
            self.record.extend(s.t, rows)

    # ------------------------------------------------------------- the books
    def energy_view(self) -> EnergyView | None:
        """The books over the record: the energy (the spin's, the wobble's and gravity's, mgz_G, from the tip's
        or the table's height) against what it was let go with, the hand's work, the changes' and friction's."""
        t, y = self.record.t[: self.record.size], self.record.y[: self.record.size]
        if t.size == 0:
            return None
        c = COL
        stored = y[:, c["energy"]]
        start = float(stored[0])
        put_in = start + y[:, c["hand"]] - y[0, c["hand"]]
        taken_out = y[:, c["friction"]] - y[0, c["friction"]]
        changes = y[:, c["changes"]] - y[0, c["changes"]]
        rows = (
            EnergyRow("Let go with", start, "muted"),
            EnergyRow("Put in by your hand", float(put_in[-1] - start), "force"),
            EnergyRow("Changing the top", float(changes[-1]), "energy.added"),
            EnergyRow("Taken out by friction", -float(taken_out[-1]), "energy.dissipated"),
            EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
        )
        story = "what it was let go with, plus your hand's work and the changes' own terms, less friction's"
        return balance(t, stored, put_in, taken_out, changes, rows, story)
