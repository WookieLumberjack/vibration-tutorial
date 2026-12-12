"""Shock and earthquakes' live run (#478 Phase 5, Environments): a shaking table carrying a row of oscillators and the
Simulation page's chain stood up as a building, a pulse or an earthquake record fired on it as it runs.

**What's stepped.** One linear system, stepped exactly by the FOH update, its one input the table's acceleration a:

- the table's own x<sub>t</sub> and v<sub>t</sub> (v<sub>t</sub>' = a), so it's drawn moving;
- the building, each floor's z relative to the table: M z'' + C z' + K z = −M 1 a, spring and damper 1 tying the
  first floor to the table (`core/shock.chain_response`'s equations, as a state);
- the row of oscillators, each a mass on a spring and damper at its own f and the row's ζ, q relative to its mount:
  q'' + 2ζω q' + ω² q = −a<sub>mount</sub>. Mounted on the table, a<sub>mount</sub> = a; on floor k (`mount`), the
  floor's absolute acceleration, −(M⁻¹(C z' + K z))<sub>k</sub>, a row of the state. Either way it's one LTI system,
  so the row on a floor is stepped as exactly as on the table: a component on a mass, met live.

Each oscillator's absolute acceleration is ÿ = −2ζω q' − ω² q; its largest |ÿ| against f is the shock response
spectrum (`core/shock`).

**A shot.** `fire(shot)` starts a pulse (`core/shock.Pulse`, sampled by `core/shock.record`) or a ground motion
(`core/seismic.records`, matched to a design spectrum) on the table now, whatever it's doing: the record's samples
fall on the steps (the step is the record's spacing over a whole number, fine enough for `STEPS_PER_PERIOD` a
period of the fastest oscillator or mode), the input linear between them, so it's exact; before and after it the
table's acceleration is 0 (a jump at either end a ramp over one step). The record's end (a classical pulse's
duration; a measured record's or ground motion's whole length) splits each oscillator's peaks into the primary
(while it lasts) and the residual (after).

**The peaks, live.** From each shot on (`peaks`): each oscillator's largest |ÿ| in the primary and the residual and
when it came, and whether it's *reached*: after the record, its energy E = ½(q'² + ω² q²) only falls, and
|ÿ| ≤ ω √(1 + 4ζ²) √(2E), so once that bound is under the peak so far, no later swing can pass it (on a floor, which
drives the row as it rings, once the floor is also still to `STILL` of its peak). The SRS builds a dot an oscillator
as each is reached. The building's: each floor's largest |z|, each story's drift and shear
(k Δz), and the base shear (story 1's spring and damper), against what the spectrum methods predict.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `fire(shot)`: as above; the peaks start again. Marked.
- `set_row(freqs, zeta)`: an oscillator's frequency dragged, or the row's damping: each keeps its q and q' (a
  spring keeps its stretch, the masses don't change); a changed oscillator's peaks start again.
- `set_mount(k)`: the row moved to floor k (None: the table): the row starts again, at rest on it.
- `set_building(system)`: m, k, c changed as it runs (a soft story dragged), by `Simulator.set_system`'s rules on
  the floors' absolute speeds (a heavier floor keeps its momentum); its peaks start again. Another number of floors
  (bearings put under it, `core/seismic.on_bearings`) is another building: it starts at rest on the table.
- `reset()`: back to t = 0, everything at rest, no shot.

Working on it: Qt-free (the package's docstring); `tests/test_live_shock.py` checks the row's peaks against
`core/shock.srs` (primary and residual), the reached bound, the building's floors against
`core/shock.chain_response`, the row on a floor against the SRS of that floor's record, and the live changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import foh
from ..core.model import ChainSystem, change_masses
from ..core.random_vibration import linear
from ..core.seismic import RECORDS, Design, records
from ..core.shock import Pulse, Record, record, sample_rate
from ..core.stepping import StepClock
from .live_run import LiveRun
from .record import SampleBuffer

TWO_PI = 2.0 * math.pi
STEPS_PER_PERIOD = 20  # of the fastest oscillator or mode, at least
IDLE_STEP = 1.0 / 512.0  # s, at most, with nothing fired
MAX_STEPS = 200_000  # in one `advance`
ROW = 12  # oscillators in a row
ROW_SPAN = (0.1, 10.0)  # a pulse's row: f T over this span
QUAKE_SPAN = (0.25, 12.0)  # Hz, a ground motion's row (periods 4 s to 0.08 s)
STILL = 0.01  # a floor this share of its peak is still enough that a row on it has met its peaks


@dataclass(frozen=True)
class Shot:
    """What's fired on the table: a pulse, or (`quake`) a ground motion matched to `design`, record `seed`."""

    pulse: Pulse = field(default_factory=Pulse)
    quake: bool = False
    design: Design = field(default_factory=Design)
    seed: int = 1

    def record(self, f_top: float) -> Record:
        """Its samples, fine enough for oscillators up to `f_top` Hz (a pulse's; a ground motion's are its own)."""
        if self.quake:
            return records(self.design)[(self.seed - 1) % RECORDS].record
        return record(self.pulse, sample_rate(self.pulse, f_top))


def row(shot: Shot, count: int = ROW) -> np.ndarray:
    """A row's frequencies (Hz), log-spaced: a pulse's over f T in `ROW_SPAN`, a ground motion's over `QUAKE_SPAN`."""
    lo, hi = QUAKE_SPAN if shot.quake else (s / shot.pulse.length for s in ROW_SPAN)
    return np.geomspace(lo, hi, count)


@dataclass
class Peaks:
    """Each oscillator's peaks since the shot (m/s²), and the building's (m, N)."""

    primary: np.ndarray
    residual: np.ndarray
    when: np.ndarray  # s after the shot, the maximax's
    reached: np.ndarray  # bool: no later swing can pass it
    floor: np.ndarray  # each floor's largest |z|, relative to the table
    drift: np.ndarray  # each story's largest |Δz|
    shear: np.ndarray  # each story's largest |k Δz|
    base_shear: float  # story 1's spring and damper together

    @property
    def maximax(self) -> np.ndarray:
        return np.maximum(self.primary, self.residual)


def _no_peaks(row_size: int, floors: int) -> Peaks:
    z = np.zeros
    return Peaks(z(row_size), z(row_size), z(row_size), z(row_size, dtype=bool), z(floors), z(floors), z(floors), 0.0)


class LiveShock(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        building: ChainSystem,
        freqs: np.ndarray | None = None,
        zeta: float = 0.05,
        mount: int | None = None,
    ) -> None:
        self.building = linear(building)
        self.freqs = np.asarray(freqs if freqs is not None else row(Shot()), dtype=float).copy()
        self.zeta = float(zeta)
        self.mount = self._floor(mount)
        self.shot: Shot | None = None
        self.rec: Record | None = None
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        """The building's floors."""
        return self.building.n

    @property
    def m(self) -> int:
        """The row's oscillators."""
        return self.freqs.size

    def _floor(self, k: int | None) -> int | None:
        return None if k is None else min(max(int(k), 0), self.building.n - 1)

    def _build(self) -> None:
        """A and B: the state is [x_t, v_t, z, z', q, q'], the input the table's acceleration."""
        n, m = self.n, self.m
        _, C, K = self.building.matrices()
        mass = self.building.masses
        size = 2 + 2 * n + 2 * m
        A = np.zeros((size, size))
        B = np.zeros(size)
        A[0, 1], B[1] = 1.0, 1.0
        z, v = slice(2, 2 + n), slice(2 + n, 2 + 2 * n)
        A[z, v] = np.eye(n)
        A[v, z] = -K / mass[:, None]
        A[v, v] = -C / mass[:, None]
        B[v] = -1.0
        q, qd = slice(2 + 2 * n, 2 + 2 * n + m), slice(2 + 2 * n + m, size)
        w = TWO_PI * self.freqs
        A[q, qd] = np.eye(m)
        A[qd, q] = -np.diag(w * w)
        A[qd, qd] = -np.diag(2.0 * self.zeta * w)
        if self.mount is None:
            B[qd] = -1.0
        else:  # the floor's absolute acceleration: its relative one plus the table's
            A[qd, :] -= A[2 + n + self.mount]
            B[qd] -= B[2 + n + self.mount] + 1.0
        self.A, self.B = A, B[:, None]
        self._slices = (z, v, q, qd)
        self._fastest = max(float(self.freqs.max()), _fastest_mode(self.building))
        self._choose_step()

    def _choose_step(self) -> None:
        """The step: the record's spacing over a whole number (or IDLE_STEP's power of two), fine enough."""
        need = 1.0 / (STEPS_PER_PERIOD * self._fastest)
        if self.rec is None:
            self.h = 2.0 ** math.floor(math.log2(min(need, IDLE_STEP)))
            self._per = 1
            return
        self._per = max(1, math.ceil(self.rec.h / need - 1e-9))
        self.h = self.rec.h / self._per

    def _update(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.A.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(self.A, self.B, self.h))

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0, at rest, no shot."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self.shot, self.rec = None, None
        self._build()
        self.s = np.zeros(self.A.shape[0])
        self._knot = 0.0  # the table's acceleration at the last step
        self._k = 0  # steps since the shot
        self.peaks = _no_peaks(self.m, self.n)
        self.record = SampleBuffer(2 + self.n + self.m)  # a, x_t, each floor's z, each oscillator's ÿ

    def fire(self, shot: Shot) -> None:
        """A shot on the table now (see the module)."""
        self.shot = shot
        self.rec = shot.record(self._fastest)
        self._choose_step()
        self._k = 0
        self.peaks = _no_peaks(self.m, self.n)
        self.mark_change()

    def set_row(self, freqs: np.ndarray, zeta: float | None = None) -> None:
        """Another frequency or damping in the row (see the module); another number of oscillators: a new row."""
        freqs = np.asarray(freqs, dtype=float)
        zeta = self.zeta if zeta is None else float(zeta)
        if freqs.size == self.m and np.array_equal(freqs, self.freqs) and zeta == self.zeta:
            return
        _, _, q, qd = self._slices
        same = freqs.size == self.m
        kept = (self.s[q].copy(), self.s[qd].copy()) if same else None
        changed = (freqs != self.freqs) | (zeta != self.zeta) if same else np.ones(freqs.size, dtype=bool)
        old = self.s[: 2 + 2 * self.n].copy()
        self.freqs, self.zeta = freqs.copy(), zeta
        self._build()
        self.s = np.zeros(self.A.shape[0])
        self.s[: old.size] = old
        _, _, q, qd = self._slices
        if kept is not None:
            self.s[q], self.s[qd] = kept
            self._restart_row(changed)
        else:
            self.peaks = _no_peaks(self.m, self.n)
            self.record = SampleBuffer(2 + self.n + self.m)
        self.mark()

    def _restart_row(self, which: np.ndarray) -> None:
        p = self.peaks
        for a in (p.primary, p.residual, p.when):
            a[which] = 0.0
        p.reached[which] = False

    def set_mount(self, k: int | None) -> None:
        """The row on floor k (None: the table), at rest there."""
        k = self._floor(k)
        if k == self.mount:
            return
        self.mount = k
        old = self.s[: 2 + 2 * self.n].copy()
        self._build()
        self.s = np.zeros(self.A.shape[0])
        self.s[: old.size] = old
        self._restart_row(np.ones(self.m, dtype=bool))
        self.mark()

    def set_building(self, system: ChainSystem) -> None:
        """The building changed as it runs (see the module)."""
        system = linear(system)
        if system.same_as(self.building):
            return
        z, v, q, qd = self._slices
        table, row_state = self.s[:2].copy(), np.concatenate([self.s[q], self.s[qd]])
        floors = (self.s[z].copy(), self.s[v].copy()) if system.n == self.n else None
        if floors is not None:  # momentum on the floors' absolute speeds
            speeds = change_masses(self.building.masses, system.masses, floors[1] + table[1]).rates
            floors = (floors[0], speeds - table[1])
        self.building = system
        self.mount = self._floor(self.mount)
        self._build()
        self.s = np.zeros(self.A.shape[0])
        self.s[:2] = table
        z, v, q, qd = self._slices
        if floors is not None:
            self.s[z], self.s[v] = floors
        self.s[q], self.s[qd] = row_state[: self.m], row_state[self.m :]
        p = self.peaks
        self.peaks = replace(p, floor=np.zeros(self.n), drift=np.zeros(self.n), shear=np.zeros(self.n), base_shear=0.0)
        if floors is None:
            self.record = SampleBuffer(2 + self.n + self.m)
        self.mark_change()

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    def _inputs(self, steps: int) -> np.ndarray:
        """The table's acceleration at the next `steps` steps (m/s²): the record's, linear between its samples."""
        if self.rec is None:
            return np.zeros(steps)
        k = self._k + np.arange(1, steps + 1)
        a = self.rec.a
        i, frac = k // self._per, (k % self._per) / self._per
        lo = np.where(i < a.size, a[np.minimum(i, a.size - 1)], 0.0)
        hi = np.where(i + 1 < a.size, a[np.minimum(i + 1, a.size - 1)], 0.0)
        return lo * (1.0 - frac) + hi * frac

    @property
    def end(self) -> float:
        """The shot's record's end, s after it (inf with none): primary before, residual after."""
        if self.rec is None:
            return math.inf
        return self.rec.end if self.rec.end is not None else self.rec.duration

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        u = self._inputs(steps)
        Phi, G0, G1 = self._update()
        s = foh.run(Phi, G0, G1, np.concatenate([[self._knot], u])[:, None], self.s)[1:]
        t = self.t + self.h * np.arange(1, steps + 1)
        since = self.h * (self._k + np.arange(1, steps + 1))
        z, v, q, qd = self._slices
        w = TWO_PI * self.freqs
        y = -(2.0 * self.zeta * w) * s[:, qd] - (w * w) * s[:, q]  # each oscillator's absolute acceleration
        self.record.extend(t, np.column_stack([u, s[:, 0], s[:, z], y]))
        if self.rec is not None:
            self._count(since, y, s[:, z], s[:, v])
        self.s = s[-1].copy()
        self._knot = float(u[-1])
        self._k += steps
        self.t = float(t[-1])
        if self.rec is not None:
            self._reach()
        return steps

    def _count(self, since: np.ndarray, y: np.ndarray, z: np.ndarray, v: np.ndarray) -> None:
        p = self.peaks
        size = np.abs(y)
        biggest = size.max(axis=0)
        later = biggest > p.maximax
        p.when[later] = since[size.argmax(axis=0)][later]
        for part, inside in ((p.primary, since <= self.end), (p.residual, since > self.end)):
            if inside.any():
                np.maximum(part, size[inside].max(axis=0), out=part)
        b = self.building
        drift = np.diff(z, prepend=0.0, axis=1)
        p.floor = np.maximum(p.floor, np.abs(z).max(axis=0))
        p.drift = np.maximum(p.drift, np.abs(drift).max(axis=0))
        p.shear = np.maximum(p.shear, (np.abs(drift) * b.stiffness).max(axis=0))
        base = b.stiffness[0] * z[:, 0] + b.damping[0] * v[:, 0]
        p.base_shear = max(p.base_shear, float(np.abs(base).max()))

    def _reach(self) -> None:
        """Mark each peak no later swing can pass: past the record, ω √(1 + 4ζ²) √(2E) under it."""
        if self.h * self._k <= self.end:
            return
        _, _, q, qd = self._slices
        w = TWO_PI * self.freqs
        bound = w * math.sqrt(1.0 + 4.0 * self.zeta**2) * np.sqrt(self.s[qd] ** 2 + (w * self.s[q]) ** 2)
        if self.mount is None:
            self.peaks.reached |= bound <= self.peaks.maximax
        else:  # on a floor, the floor still rings and drives it: reached once the floor's nearly still too
            self.peaks.reached |= (bound <= self.peaks.maximax) & self._floor_still()

    def _floor_still(self) -> bool:
        z, v, _, _ = self._slices
        scale = max(float(self.peaks.floor.max()), 1e-12)
        w = TWO_PI * _fastest_mode(self.building)
        return bool(np.abs(self.s[z]).max() < STILL * scale and np.abs(self.s[v]).max() < STILL * w * scale)

    # ------------------------------------------------------------- now
    @property
    def table(self) -> float:
        """The table's displacement now (m)."""
        return float(self.s[0])

    @property
    def floors(self) -> np.ndarray:
        """Each floor's displacement relative to the table now (m)."""
        return self.s[self._slices[0]].copy()

    @property
    def swings(self) -> np.ndarray:
        """Each oscillator's displacement relative to its mount now (m)."""
        return self.s[self._slices[2]].copy()

    def accelerations(self) -> np.ndarray:
        """Each oscillator's absolute acceleration now (m/s²)."""
        _, _, q, qd = self._slices
        w = TWO_PI * self.freqs
        return -(2.0 * self.zeta * w) * self.s[qd] - (w * w) * self.s[q]


def _fastest_mode(system: ChainSystem) -> float:
    """The building's fastest mode (Hz)."""
    return float(system.modes()[0].max())
