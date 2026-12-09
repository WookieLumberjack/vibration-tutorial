"""The Jeffcott rotor live (#478 Phase 5): spun up, held at a speed, pushed and tapped by hand, weighted and
changed as it runs.

The run steps `core/rotor_simulator.RotorSimulator`. What the reader does to it, each a physical event (#478 item
4):

- `start(system, rpm)`: from rest, heading for `rpm` at the ramp rate. The clock starts again; so do the sweeps
  and the rings.
- `set_system(system)`: a box changed the disk, the shaft or a bearing as it runs: the motion carries on (the
  simulator's `set_system`; a heavier disk keeps its momentum, so it slows at once), the change marked. The Bode points measured on the old rotor stay, marked stale.
- `set_speed(rpm)`: the rotor heads for a new speed at the ramp rate (`set_ramp`).
- `hand(force)`: the reader's push on the disk (N, f_x + i f_y) while held; 0 lets go, and the rotor rings.
  `tap()`: a sharp hit on the disk; it rings too.
- `add_weight(w)`: a balance weight stuck on the disk (m r e^{iθ}, kg·m from the mark), as it runs.
- `advance(duration)`: step on, a row every `RECORD_DT` into `record`, every step into the sweep and the ring.

The record's columns (`COLUMNS`): the speed and the mark's angle; the shaft's center at bearing A, the disk,
midspan and bearing B, about where gravity holds it (the vibration, as a probe reads it) and the disk's slopes;
and the forces on the disk, cut free (`DISK_FORCES`): the unbalance's, the shaft's spring, the damping, gravity,
the hand's, and their sum, the disk's mass times its acceleration.

`sweeps` holds the run's 1X vectors, a revolution a point (`core/rotor_sweep.RevolutionTracker`, as a tracking
filter takes them from a keyphasor), one `Sweep` for each rotor the run has had: the Response tab's Bode and polar
points (#478 item 3). `rings` holds what each tap or let-go rang at: the disk's whirl over `RING_TIME`, its 1X
taken out, the peaks of its full spectrum (`core/rotor_stability.whirl_spectrum`), forward and backward, and of its
tilt's; each is
a point on the Campbell diagram at the speed it rang at, built by hand.

Working on it: Qt-free (the package's docstring); `tests/test_live_rotor.py` checks the record, the forces adding
up to m·a, a live change, the hand, the tracker against the steady response and a ring against the whirl modes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.rotor import XD, YD, RotorSystem
from ..core.rotor_simulator import RPM, RotorSamples, RotorSimulator
from ..core.rotor_stability import whirl_spectrum
from ..core.rotor_sweep import RevolutionTracker, TrackedSweep, station_motion, vibration
from .live_run import LiveRun
from .record import SampleBuffer

RECORD_DT = 5e-4  # s a row
RING_TIME = 1.0  # s a ring is measured over
SHORT_RING = 0.25  # s: and over its first part, for the well damped modes
RING_DRIFT = 0.03  # a ring whose speed moves by more than this share of it is dropped
RING_PEAKS = 4  # the most peaks a ring lands
RING_FLOOR = 0.1  # a peak under this share of the ring's largest isn't landed
TILT_FLOOR = 0.005  # nor on its tilt, where the bouncing modes tilt the disk too, and more
RING_POINTS = 4096  # samples the ring's spectrum is taken over (resampled evenly)
TAP_IMPULSE = 5e-3  # N·s: a tap on the disk, downward
TAP_TILT = 2.5e-4j  # N·m·s: and on its face 50 mm off center, tilting it
RAMP = 500.0  # rpm/s, the default ramp rate
STATION_NAMES = ("A", "D", "M", "B")
DISK_FORCES = ("unbalance", "shaft", "damping", "gravity", "hand", "net")
COLUMNS = (
    ("rpm", "phase")
    + tuple(f"{a}{s}" for s in STATION_NAMES for a in "xy")
    + ("tx", "ty")
    + tuple(f"{f}_{a}" for f in DISK_FORCES for a in "xy")
)
COL = {name: i for i, name in enumerate(COLUMNS)}


@dataclass
class Sweep:
    """The 1X vectors measured on one rotor, a revolution a point (`TrackedSweep`'s), and whether that rotor has
    since been changed (`stale`)."""

    sweep: TrackedSweep
    stale: bool = False


@dataclass(frozen=True)
class RingPoint:
    """A peak a ring landed: the speed it rang at (rpm), its frequency (Hz, + forward, − backward) and its
    height on the ring's full spectrum, as a share of its largest (the bouncing's and the tilting's each their
    own)."""

    rpm: float
    hz: float
    size: float


@dataclass
class _Ring:
    t0: float
    rpm: float
    t: list[np.ndarray] = field(default_factory=list)
    z: list[np.ndarray] = field(default_factory=list)  # the disk's vibration, x + iy
    tilt: list[np.ndarray] = field(default_factory=list)  # its slopes, θx + iθy
    phase: list[np.ndarray] = field(default_factory=list)


def disk_forces(
    sim: RotorSimulator, q: np.ndarray, qdot: np.ndarray, phase: np.ndarray, omega: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """The forces on the disk, cut free, each f_x + i f_y (N), (k, len(DISK_FORCES)): the unbalance's (the disk's
    mass unbalance and the weights on it, U (Ω² − iΩ') e^{iφ}), the shaft's spring (its bending, and a bow's),
    the damping (the shaft's own and, on a gyroscopic or internally damped rotor, what moves with the speed),
    gravity, the hand's, and their sum: the disk's mass times its acceleration."""
    s = sim.system
    w = float(np.mean(omega)) if omega.size else 0.0
    every = sim.force(phase, omega, alpha, w)  # (k, n_dof): unbalance, bow, gravity, hand
    unb = s.mass_unbalance * (omega**2 - 1j * alpha) * np.exp(1j * phase)
    grav = complex(s.gravity_load(w)[XD], s.gravity_load(w)[YD]) * np.ones_like(unb)
    hand = sim.hand * np.ones_like(unb)
    K = s.stiffness(w)
    C = s.damping(w) + w * s.matrices()[2]
    spring = -(q @ K[XD]) - 1j * (q @ K[YD]) + (every[:, XD] + 1j * every[:, YD]) - unb - grav - hand
    damp = -(qdot @ C[XD]) - 1j * (qdot @ C[YD])
    parts = np.column_stack([unb, spring, damp, grav, hand])
    return np.column_stack([parts, parts.sum(axis=1)])


class LiveRotor(LiveRun):
    """The rotor stepped live (see the module)."""

    def __init__(self, system: RotorSystem | None = None, rpm: float = 0.0) -> None:
        self.record = SampleBuffer(len(COLUMNS))
        self.changed_at = 0.0
        self._edits: list[float] = []
        self.sim = RotorSimulator(system)
        self.sweeps: list[Sweep] = []
        self.rings: list[RingPoint] = []
        self._ring: _Ring | None = None
        self._tracker: RevolutionTracker | None = None
        self._next_row = 0.0
        self.start(self.sim.system, rpm)

    # ------------------------------------------------------------- what it is
    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def edits(self) -> list[float]:
        return self._edits

    @property
    def system(self) -> RotorSystem:
        return self.sim.system

    @property
    def rpm(self) -> float:
        return self.sim.omega * RPM

    @property
    def set_rpm(self) -> float:
        return self.sim.target * RPM

    @property
    def held(self) -> bool:
        return self.sim.hand != 0

    @property
    def ringing(self) -> bool:
        return self._ring is not None

    def last(self) -> np.ndarray:
        """The latest row (zeros before the first)."""
        return self.record.y[self.record.size - 1] if self.record.size else np.zeros(len(COLUMNS))

    # ------------------------------------------------------------- what the reader does
    def start(self, system: RotorSystem, rpm: float = 0.0) -> None:
        """From rest, heading for `rpm`: the clock, the record, the sweeps and the rings start again."""
        accel = self.sim.accel
        self.sim = RotorSimulator(system)
        self.sim.accel = accel
        self.sim.target = rpm / RPM
        self.clear_run()
        self.sweeps.clear()
        self.rings.clear()
        self._ring = None
        self._next_row = 0.0
        self._new_sweep()

    def set_system(self, system: RotorSystem) -> None:
        """A live change: the motion carries on, the change marked; the old rotor's Bode points go stale."""
        if system == self.sim.system:
            return
        old = self.sim.system
        self.sim.set_system(system)
        if system.disc_mass != old.disc_mass and system.n_dof == old.n_dof:  # the disk's momentum kept
            n = system.n_dof
            self.sim.state[[n + XD, n + YD]] *= old.disc_mass / system.disc_mass
        self.mark_change()
        for s in self.sweeps:
            s.stale = True
        self._new_sweep()
        self._ring = None

    def set_speed(self, rpm: float) -> None:
        """Head for `rpm` at the ramp rate."""
        self.sim.target = max(rpm, 0.0) / RPM

    def set_ramp(self, rpm_per_s: float) -> None:
        self.sim.accel = rpm_per_s / RPM

    def hand(self, force: complex) -> None:
        """The reader's push on the disk (N) while held; 0 lets go, and it rings."""
        was = self.held
        self.sim.hand = complex(force)
        if force:
            self.mark()
            self._ring = None
        elif was:
            self.mark_change()
            self._start_ring()

    def tap(self, impulse: complex = -1j * TAP_IMPULSE, tilt: complex = TAP_TILT) -> None:
        """A sharp hit on the disk (N·s, f_x + i f_y), off center so it tilts it too (N·m·s on θx + iθy): it
        rings, in its tilting modes as well as its bouncing ones."""
        self.sim.tap(impulse.real, impulse.imag, tilt.real, tilt.imag)
        self.mark_change()
        self._start_ring()

    def add_weight(self, weight: complex) -> None:
        """A balance weight stuck on the disk (kg·m from the mark), as it runs."""
        self.set_system(self.system.with_(weights=(*self.system.weights, weight)))

    def clear_weights(self) -> None:
        self.set_system(self.system.with_(weights=(), plane_weights=()))

    def clear_sweeps(self) -> None:
        self.sweeps.clear()
        self._new_sweep()

    def clear_rings(self) -> None:
        self.rings.clear()

    def _new_sweep(self) -> None:
        self.sweeps.append(Sweep(TrackedSweep(self.sim.accel * RPM, True)))
        self._tracker = RevolutionTracker(self.sweeps[-1].sweep)

    def _start_ring(self) -> None:
        self._ring = _Ring(self.t, self.rpm)

    # ------------------------------------------------------------- stepping
    def advance(self, duration: float) -> int:
        """Step on by `duration` s (looping over the simulator's cap); the steps taken."""
        end = self.t + duration
        steps = 0
        while self.t < end - 1e-12:
            s = self.sim.advance(end - self.t)
            if not s.t.size:
                break
            steps += s.t.size
            self._take(s)
        return steps

    def _take(self, s: RotorSamples) -> None:
        system = self.system
        vib = vibration(system, s.q, s.omega)
        xy = station_motion(system, vib)  # (k, 4, 2)
        assert self._tracker is not None, "set in start"
        self._tracker.feed(s.phase, s.omega, xy)
        if self._ring is not None:
            self._feed_ring(s, xy[:, 1, 0] + 1j * xy[:, 1, 1], vib[:, XD + 1] + 1j * vib[:, YD + 1])
        k = self._rows(s.t)
        if k.size:
            self.record.extend(s.t[k], self._table(s, k, xy))

    def _rows(self, t: np.ndarray) -> np.ndarray:
        """The steps to keep: the first at or after each multiple of RECORD_DT."""
        slot = np.floor(t / RECORD_DT)
        keep = np.flatnonzero((slot >= self._next_row / RECORD_DT - 1e-9) & np.r_[True, np.diff(slot) > 0])
        if keep.size:
            self._next_row = (slot[keep[-1]] + 1) * RECORD_DT
        return keep

    def _table(self, s: RotorSamples, k: np.ndarray, xy: np.ndarray) -> np.ndarray:
        t, q = s.t, s.q
        if t.size > 1:
            qdot = np.gradient(q, t, axis=0)
            alpha = np.gradient(s.omega, t)
        else:
            qdot = np.array([self.sim.qdot])
            alpha = np.zeros(1)
        f = disk_forces(self.sim, q[k], qdot[k], s.phase[k], s.omega[k], alpha[k])
        rows = np.empty((k.size, len(COLUMNS)))
        rows[:, 0] = s.omega[k] * RPM
        rows[:, 1] = np.mod(s.phase[k], 2 * math.pi)
        rows[:, 2:10] = xy[k].reshape(k.size, 8)
        rows[:, 10] = q[k, XD + 1]  # the disk's slopes, θx and θy
        rows[:, 11] = q[k, YD + 1]
        rows[:, 12:] = np.stack([f.real, f.imag], axis=2).reshape(k.size, -1)  # each force's x, then its y
        return rows

    def _feed_ring(self, s: RotorSamples, z: np.ndarray, tilt: np.ndarray) -> None:
        ring = self._ring
        assert ring is not None
        if ring.rpm > 0 and abs(self.rpm - ring.rpm) > RING_DRIFT * ring.rpm:
            self._ring = None  # the speed moved on: not a ring at one speed
            return
        ring.t.append(s.t)
        ring.z.append(z)
        ring.tilt.append(tilt)
        ring.phase.append(s.phase)
        if self.t - ring.t0 >= RING_TIME:
            self._ring = None
            t, phase = np.concatenate(ring.t), np.concatenate(ring.phase)
            z, tilt = np.concatenate(ring.z), np.concatenate(ring.tilt)
            short = t <= t[0] + SHORT_RING  # a well damped mode has died away long before the ring's end
            found: list[RingPoint] = []
            for part in (
                ring_peaks(ring.rpm, t, z, phase),
                ring_peaks(ring.rpm, t, tilt, phase, TILT_FLOOR),  # the tilting modes
                ring_peaks(ring.rpm, t[short], tilt[short], phase[short], TILT_FLOOR),
            ):
                found += [p for p in part if all(abs(p.hz - q.hz) > 3.0 / SHORT_RING for q in found)]
            self.rings.extend(found)

    def value(self, name: str, row: np.ndarray | None = None) -> float:
        return float((self.last() if row is None else row)[COL[name]])


def ring_peaks(
    rpm: float, t: np.ndarray, z: np.ndarray, phase: np.ndarray, floor: float = RING_FLOOR
) -> list[RingPoint]:
    """The whirl frequencies a ring rang at: the disk's whirl z = x + iy (or its tilt), its steady 1X (forward and backward)
    taken out by least squares, its full spectrum's peaks (forward +, backward −), the largest RING_PEAKS above
    RING_FLOOR of the largest, each refined between its bins."""
    if t.size < 64 or t[-1] <= t[0]:
        return []
    basis = np.column_stack([np.ones_like(z), np.exp(1j * phase), np.exp(-1j * phase)])
    fit, *_ = np.linalg.lstsq(basis, z, rcond=None)
    rest = z - basis @ fit
    n = min(RING_POINTS, t.size)
    even = np.linspace(t[0], t[-1], n)
    zs = np.interp(even, t, rest.real) + 1j * np.interp(even, t, rest.imag)
    f, a = whirl_spectrum(zs, even[1] - even[0])
    df = f[1] - f[0]
    inner = np.arange(1, a.size - 1)
    one_x = rpm / 60.0
    clear = (np.abs(f[inner]) > 2 * df) & (np.abs(np.abs(f[inner]) - one_x) > 3 * df)  # the 1X's leftover too
    top = inner[(a[inner] > a[inner - 1]) & (a[inner] >= a[inner + 1]) & clear]
    if not top.size:
        return []
    top = top[a[top] >= floor * a[top].max()]
    top = top[np.argsort(a[top])[::-1][:RING_PEAKS]]
    out = []
    for i in top:
        lo, mid, hi = np.log(a[i - 1 : i + 2] + 1e-300)
        bend = lo - 2 * mid + hi
        shift = 0.5 * (lo - hi) / bend if bend < 0 else 0.0
        out.append(RingPoint(rpm, float(f[i] + shift * df), float(a[i] / a[top[0]])))
    return out
