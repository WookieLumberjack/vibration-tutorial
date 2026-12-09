"""The Bearings page's rotor live (#478 Phase 5): the Jeffcott rotor in plain journal bearings or in active magnetic
bearings, run as Rotor stability ran it, watched at one journal: bearing A's, magnified in its clearance.

`LiveBearing` is a `live_rotor.LiveRotor` (the run, the speed, live changes, the trip) with what the page adds:

- `hand(force)` pushes journal A, not the disk (the simulator's `hand_at`): held, it moves the journal off its
  place in the film; let go, it returns, or whirls.
- `shake(amplitude, hz)`: a shaker on journal A, `amplitude` cos(2π f t) (N, f_x + i f_y); 0 stops it.
- `journal` records journal A every `RECORD_DT` (`JOURNAL_COLUMNS`): where it is in its bearing (not about where
  gravity holds it: the film's place is the point), its velocity, the bearing's push on it (the film's whole force,
  or the magnets' pull and their controller's current) and the coils' control currents.
- `loci`: a point each time the speed has been held `SETTLE` s, the journal's mean place over the next
  `LOCUS_TIME` s (left alone: no hand, no shaker), the Fluid film tab's locus built by hand (#478 item 3), a point a
  held speed.
- A magnet's journal past its backup bearing's clearance (`MagneticBearing.touchdown`) trips the run (`landed`).
- `stiffness`: a point each time the shaker has run `SHAKE_SETTLE` s at one frequency: the bearing's push back on
  the journal over the next whole periods, against the journal's motion, at the shaker's frequency (a lock-in), as
  a spring and a damper (k, c) along the shake: the Magnetic tab's dynamic stiffness built by hand.

A box changed (`set_system`) marks the points taken on the rotor before it stale, as the Response tab's Bode points.

Working on it: Qt-free (the package's docstring); `tests/test_live_bearing.py` checks the journal's place against
the film's equilibrium (`JournalBearing.state`), the push in the film, the locus points, the shaker's points against
`MagneticBearing.dynamic_stiffness` and the record's forces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.fluid_bearing import pi_film
from ..core.rotor import XA, RotorSystem
from ..core.rotor_simulator import RPM, RotorSamples
from .live_rotor import RECORD_DT, LiveRotor
from .record import SampleBuffer

YA = XA + 4
JOURNAL_COLUMNS = ("x", "y", "vx", "vy", "fx", "fy", "ix", "iy")
COL = {name: i for i, name in enumerate(JOURNAL_COLUMNS)}
SETTLE = 1.0  # s a speed is held before its locus point is taken
LOCUS_TIME = 0.5  # s it is averaged over
SHAKE_SETTLE = 0.5  # s the shaker runs at a frequency before it is measured
SHAKE_PERIODS = 40  # whole periods it is measured over
SHAKE_TIME = 0.25  # s: and at least this long


@dataclass
class LocusPoint:
    """The journal's mean place at a held speed: x and y as fractions of the clearance (a magnet's: of its gap)."""

    rpm: float
    x: float
    y: float
    stale: bool = False


@dataclass
class StiffnessPoint:
    """The bearing's push back at one shaking frequency, as a spring k (N/m) and a damper c (N·s/m)."""

    hz: float
    k: float
    c: float
    stale: bool = False


@dataclass
class _Window:
    """A measurement under way: from `t0`, until `t1`, its sums so far."""

    t0: float
    t1: float
    sums: np.ndarray  # a locus's (∫x, ∫y, ∫1); a shake's (∫x e^{-iωt}, ∫f e^{-iωt}) along it
    last: tuple[float, complex, complex] | None = None  # the previous sample (t, x, f), for the trapezoid


def journal_size(system: RotorSystem) -> float:
    """What the journal's place is measured against (m): its film's clearance, or half its magnet's gap (where the
    backup bearing catches it); a plain support's: 0.1 mm."""
    b = system.bearing_a
    if b.film is not None:
        return b.film.clearance
    if b.magnet is not None:
        return b.magnet.touchdown
    return 1e-4


def bearing_push(
    system: RotorSystem, omega: float, q: np.ndarray, qdot: np.ndarray, control: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Journal A's bearing's push on it, f_x + i f_y (N), and its coils' control currents i_x + i_y (A), each (k,),
    for the journal at q with velocity qdot (k, n_dof) and the controllers' states (k, n_control) at speed Ω."""
    b = system.bearing_a
    x, y, vx, vy = q[:, XA], q[:, YA], qdot[:, XA], qdot[:, YA]
    zero = np.zeros(x.size, dtype=complex)
    if b.film is not None:
        load = abs(system.bearing_loads[0])
        film = b.film.with_load(load)
        w = max(abs(omega), film.slowest())
        k, c = film.film_scale, film.clearance
        if system.whole_films:
            f = np.array([pi_film(k, c, *row, w)[:2] for row in zip(x, y, vx, vy, strict=True)]).reshape(-1, 2)
            return f[:, 0] + 1j * f[:, 1], zero
        Kf, Cf, p = system._film_terms(omega)
        dofs = [XA, YA]
        push = p[dofs] - q[:, : system.n_dof] @ Kf[dofs].T - qdot @ Cf[dofs].T
        return push[:, 0] + 1j * push[:, 1], zero
    if b.magnet is not None and control is not None:
        m = b.magnet
        Fc = system._control[2]
        ctrl = control @ Fc[[XA, YA]].T  # the control currents' push, k_i i: f = k_m x + k_i i
        push = m.negative_stiffness * (x + 1j * y) + ctrl[:, 0] + 1j * ctrl[:, 1]
        return push, (ctrl[:, 0] + 1j * ctrl[:, 1]) / m.current_gain
    K, C = b.springs()
    fx = -(K[0, 0] * x + K[0, 1] * y) - (C[0, 0] * vx + C[0, 1] * vy)
    fy = -(K[1, 0] * x + K[1, 1] * y) - (C[1, 0] * vx + C[1, 1] * vy)
    return fx + 1j * fy, zero


class LiveBearing(LiveRotor):
    """The rotor stepped live, watched at journal A (see the module)."""

    def __init__(self, system: RotorSystem | None = None, rpm: float = 0.0) -> None:
        self.journal = SampleBuffer(len(JOURNAL_COLUMNS))
        self.loci: list[LocusPoint] = []
        self.stiffness: list[StiffnessPoint] = []
        self._locus: _Window | None = None
        self._shake: _Window | None = None
        self._held_since = 0.0
        self._next_journal = 0.0
        self.landed = False  # a magnet's journal landed on its backup bearing (the trip's reason)
        super().__init__(system, rpm)

    # ------------------------------------------------------------- what the reader does
    def start(self, system: RotorSystem, rpm: float = 0.0) -> None:
        super().start(system, rpm)
        self.landed = False
        self.sim.hand_at = XA
        self.journal.clear()
        self.loci.clear()
        self.stiffness.clear()
        self._locus = self._shake = None
        self._held_since = 0.0
        self._next_journal = 0.0

    def set_system(self, system: RotorSystem) -> None:
        if system == self.system:
            return
        super().set_system(system)
        for p in self.loci:
            p.stale = True
        for s in self.stiffness:
            s.stale = True
        self._restart()

    def set_speed(self, rpm: float) -> None:
        super().set_speed(rpm)
        self._restart()

    def hand(self, force: complex) -> None:
        """The reader's push on journal A (N) while held; 0 lets go."""
        super().hand(force)
        self._restart()

    def shake(self, amplitude: complex, hz: float = 0.0) -> None:
        """A shaker on journal A, `amplitude` cos(2π `hz` t) (N, f_x + i f_y); 0 stops it."""
        self.sim.shake, self.sim.shake_hz = complex(amplitude), float(hz) if amplitude else 0.0
        self._restart()

    @property
    def shaking(self) -> bool:
        return bool(self.sim.shake)

    def clear_points(self) -> None:
        self.loci.clear()
        self.stiffness.clear()

    def _restart(self) -> None:
        """Something changed: what was being measured starts again, from now."""
        self._held_since = self.t
        self._locus = self._shake = None

    # ------------------------------------------------------------- stepping
    def _take(self, s: RotorSamples) -> None:
        super()._take(s)
        n = self.system.n_dof
        qdot = np.gradient(s.q, s.t, axis=0) if s.t.size > 1 else np.array([self.sim.state[n : 2 * n]])
        w = float(np.mean(s.omega))
        push, current = bearing_push(self.system, w, s.q, qdot, s.control)
        z = s.q[:, XA] + 1j * s.q[:, YA]
        slot = np.floor(s.t / RECORD_DT)
        keep = np.flatnonzero((slot >= self._next_journal / RECORD_DT - 1e-9) & np.r_[True, np.diff(slot) > 0])
        if keep.size:
            self._next_journal = (slot[keep[-1]] + 1) * RECORD_DT
            rows = np.column_stack(
                [z.real, z.imag, qdot[:, XA], qdot[:, YA], push.real, push.imag, current.real, current.imag]
            )[keep]
            self.journal.extend(s.t[keep], rows)
        magnet = self.system.bearing_a.magnet
        if magnet is not None and not self.tripped and np.abs(z).max() > magnet.touchdown:
            self.tripped = self.landed = True  # on its backup bearing: the run stops, as a machine's would
        self._measure(s.t, z, push, s.omega)

    def _measure(self, t: np.ndarray, z: np.ndarray, push: np.ndarray, omega: np.ndarray) -> None:
        sim = self.sim
        if self.held or self.tripped:
            return
        steady = sim.omega == sim.target and bool(np.all(omega == sim.target))
        if not steady:
            self._held_since = self.t
            return
        if self.shaking:
            self._measure_shake(t, z, push)
        else:
            self._measure_locus(t, z)

    def _measure_locus(self, t: np.ndarray, z: np.ndarray) -> None:
        if self._locus is None:
            t0 = self._held_since + SETTLE
            if self.t < t0:
                return
            self._locus = _Window(t0, t0 + LOCUS_TIME, np.zeros(3, dtype=complex))
        w = self._locus
        inside = (t > w.t0) & (t <= w.t1)
        w.sums += [np.sum(z.real[inside]), np.sum(z.imag[inside]), np.count_nonzero(inside)]
        if self.t >= w.t1 and w.sums[2].real > 0:
            size = journal_size(self.system)
            x, y = w.sums[0].real / w.sums[2].real, w.sums[1].real / w.sums[2].real
            rpm = self.sim.omega * RPM
            if not any(not p.stale and abs(p.rpm - rpm) < 0.5 for p in self.loci):
                self.loci.append(LocusPoint(rpm, x / size, y / size))
            self._locus = _Window(math.inf, math.inf, np.zeros(3, dtype=complex))  # one point a held speed

    def _measure_shake(self, t: np.ndarray, z: np.ndarray, push: np.ndarray) -> None:
        sim = self.sim
        if self._shake is None:
            t0 = self._held_since + SHAKE_SETTLE
            if self.t < t0:
                return
            period = 1.0 / sim.shake_hz
            span = period * max(SHAKE_PERIODS, math.ceil(SHAKE_TIME / period))
            self._shake = _Window(t0, t0 + span, np.zeros(2, dtype=complex))
        w = self._shake
        along = sim.shake / abs(sim.shake)  # the shake's direction, as a unit x + iy
        x = (z * along.conjugate()).real  # the journal's motion along it
        f = (push * along.conjugate()).real
        ref = np.exp(-2j * math.pi * sim.shake_hz * t)
        inside = (t > w.t0) & (t <= w.t1)
        ts, xs, fs = t[inside], (x * ref)[inside], (f * ref)[inside]
        if ts.size:
            if w.last is not None:  # the trapezoid across from the last advance
                t_, x_, f_ = w.last
                ts, xs, fs = np.r_[t_, ts], np.r_[x_, xs], np.r_[f_, fs]
            dt = np.diff(ts)
            w.sums += [np.sum(0.5 * dt * (xs[1:] + xs[:-1])), np.sum(0.5 * dt * (fs[1:] + fs[:-1]))]
            w.last = (float(ts[-1]), complex(xs[-1]), complex(fs[-1]))
        if self.t >= w.t1 and w.sums[0] != 0:
            K = -w.sums[1] / w.sums[0]  # the push back is -K x
            omega = 2 * math.pi * sim.shake_hz
            hz = sim.shake_hz
            self.stiffness = [p for p in self.stiffness if p.stale or abs(p.hz - hz) > 1e-6 * hz]
            self.stiffness.append(StiffnessPoint(hz, float(K.real), float(K.imag) / omega))
            self._shake = _Window(math.inf, math.inf, np.zeros(2, dtype=complex))  # one point a frequency

    def journal_value(self, name: str) -> float:
        """The latest journal row's `name` column (0 before the first)."""
        return float(self.journal.y[self.journal.size - 1, COL[name]]) if self.journal.size else 0.0
