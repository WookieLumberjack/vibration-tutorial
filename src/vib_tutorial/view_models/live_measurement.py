"""The Rotor measurements page's live run (#478 Phase 6): the Rotor builder's rotor run up through its criticals and
coasted down, measured as a machine is, by probes at its bearings and transducers on its pedestals.

It's the Rotor builder's live run (`live_builder.LiveBuilder`: the exact FOH update in a Ritz basis, the unbalance
turning with the shaft as it ramps), with a bow's load and a constant force's added (`core/rotor_measurements.py`;
a single mode, `one_mode`, is a rotor too), and a schedule:

1. **Slow roll**: it starts turning steadily at the slow-roll speed, in its steady state there (the state's own
   (iΩ - A)⁻¹ B F, controllers and all, so nothing rings at the start; a bow's shape is put in the Ritz basis, so
   the shaft lying in its bow is held exactly), for `SLOW_ROLL_REVS` revolutions: their
   1X vectors' mean is the slow-roll vector (`slow_roll`) compensation takes off.
2. **Run-up** at the acceleration set, to the top speed; `TOP_REVS` revolutions there.
3. **Coast-down** at the deceleration set, back to slow roll; then it turns on there (`finished`).

Every step it reads every sensor (`core/rotor_measurements.Sensor`): the probes' displacement with the runout and
white noise added, the pedestals' velocity with noise; the raw readings go to `raw` (the strip chart's), and to the
two tracking filters, both run on the same signals so they can be set side by side: the one-revolution DFT
(`Revolutions`) and the constant-bandwidth filter (`BandFilter`), seeded where it has settled at the start (the
steady 1X vectors there, the runout's included). Each leg (`Leg`) keeps both trackers' vectors, a revolution a row.

The settings (`Setup`: the probes' angles and distance from their bearings, the bow, the runout, the noise, the filter's settling time, the ramps)
are taken at `start`; a run is measured under one setup. The motion is about where gravity holds the rotor, as on the
Rotor builder.

Working on it: Qt-free; `tests/test_live_measurement.py` checks the start in the steady state, a slow run's vectors
against `steady_vectors`, the run-up's peak above the critical and the coast-down's below, the narrow filter's
clipped peak, the slow-roll vector against the runout's and the bow's, and the schedule.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.rotor_builder import RPM, Rotor
from ..core.rotor_builder_sweep import unbalance_load
from ..core.rotor_measurements import (
    PROBE_INBOARD,
    BandFilter,
    Bow,
    Kind,
    Revolutions,
    Runout,
    Sensor,
    bow_load,
    bow_shape,
    push_load,
    rows,
    sensors,
    steady_vectors,
)
from .live_builder import TRIP, LiveBuilder, _model
from .record import SampleBuffer

SLOW_ROLL_REVS = 10
TOP_REVS = 20
RAW_CAPACITY = 60_000  # raw samples kept (seconds of the strip chart)


class Stage(enum.Enum):
    SLOW_ROLL = "Slow roll"
    UP = "Run-up"
    TOP = "At top speed"
    DOWN = "Coast-down"
    DONE = "Done"


@dataclass(frozen=True)
class Setup:
    """How a run is measured: the probes' angles at each bearing (`DIAGONAL` where none is given) and their distance
    inboard of it (negative: outboard), the bow, a constant force turning with the shaft, the runout, the noise's RMS on every raw sample, the band filter's
    settling time and the two ramps."""

    angles: tuple[tuple[float, float], ...] = ()
    distance: float = PROBE_INBOARD  # m
    bow: Bow = field(default_factory=Bow)
    push: float = 0.0  # N: a constant force turning with the shaft at the first disk (a single mode's: `one_mode`)
    runout: Runout = field(default_factory=Runout)
    probe_noise: float = 0.25e-6  # m
    velocity_noise: float = 0.02e-3  # m/s
    settling: float = 1.0  # s
    accel: float = 500.0  # rpm/s
    decel: float = 250.0  # rpm/s
    seed: int = 0


@dataclass
class Leg:
    """One leg of the run, a revolution a row: its speeds (rpm) and each tracker's 1X vectors (one per sensor)."""

    stage: Stage
    rate: float  # rpm/s (0 at a steady speed)
    dft_rpm: list[float] = field(default_factory=list)
    dft: list[np.ndarray] = field(default_factory=list)
    band_rpm: list[float] = field(default_factory=list)
    band: list[np.ndarray] = field(default_factory=list)

    def arrays(self, band: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(rpm (n,), vectors (n, sensors)) from the DFT, or the band filter."""
        rpm, v = (self.band_rpm, self.band) if band else (self.dft_rpm, self.dft)
        return np.array(rpm), np.array(v).reshape(len(rpm), -1)


class LiveMeasurement(LiveBuilder):
    def __init__(self, rotor: Rotor, top_rpm: float, slow_rpm: float, setup: Setup = Setup()) -> None:
        self.setup = setup
        self.top = top_rpm
        self.slow = slow_rpm
        super().__init__(rotor, slow_rpm, at_speed=True)

    # ------------------------------------------------------------- the run
    def start(self, rotor: Rotor, rpm: float = 0.0, at_speed: bool = False) -> None:
        """From slow roll, steady, under `setup` (`rpm` and `at_speed` are the Rotor builder's: a run here always
        starts at slow roll)."""
        super().start(rotor, self.slow, True)
        s = self.setup
        self.sensors: tuple[Sensor, ...] = sensors(rotor, s.angles, s.distance)
        self.C = rows(rotor, self.sensors)
        self.velocity = np.array([x.kind is Kind.VELOCITY for x in self.sensors])
        self.bow = bow_load(self.assembly, s.bow) + push_load(rotor, s.push)  # the loads the same at every speed
        if (
            s.bow.size
        ):  # the bow's shape in the basis, so the shaft lying in it is held exactly, not as near as the modes come
            b = bow_shape(rotor, s.bow)
            self.model = _model(self.assembly, self.model.omega, (b.real, b.imag))
            self.z = np.zeros(2 * self.model.r + self.assembly.n_control)
        self.rng = np.random.default_rng(s.seed)
        self.noise = np.where(self.velocity, s.velocity_noise, s.probe_noise)
        self.runout_vectors = np.array([s.runout.vector(x) for x in self.sensors])
        self._probes = [k for k, x in enumerate(self.sensors) if x.kind is Kind.PROBE]
        self._steady_start()
        start = steady_vectors(self.assembly, self.sensors, np.array([self.slow]), s.bow, s.push)[0]
        start = start + self.runout_vectors
        self.revolutions = Revolutions(len(self.sensors))
        self.filter = BandFilter(s.settling, start, self.omega, self.phase)
        self.raw = SampleBuffer(2 + len(self.sensors), RAW_CAPACITY)  # the speed (rpm), the shaft's angle, each reading
        self.legs: list[Leg] = []
        self._enter(Stage.SLOW_ROLL)

    def _steady_start(self) -> None:
        """The state now as the steady state under the loads at this speed: z = Re(Z e^{iφ}), Z = (iΩ - A)⁻¹ B F."""
        w, r = self.omega, self.model.r
        A = self.assembly.state_matrix(w, self.model.basis)
        b = np.zeros(A.shape[0], dtype=complex)
        F = self.model.T.T @ (w * w * unbalance_load(self.rotor) + self.bow)
        b[r : 2 * r] = self.model.Minv @ F
        Z = np.linalg.solve(1j * w * np.eye(A.shape[0]) - A, b)
        self.z = (Z * np.exp(1j * self.phase)).real

    def _enter(self, stage: Stage) -> None:
        self.stage = stage
        self._since = self.t
        rate = {Stage.UP: self.setup.accel, Stage.DOWN: self.setup.decel}.get(stage, 0.0)
        if stage is Stage.UP:
            self.set_ramp(rate)
            self.set_speed(self.top)
        elif stage is Stage.DOWN:
            self.set_ramp(rate)
            self.set_speed(self.slow)
        if stage is not Stage.DONE:
            self.legs.append(Leg(stage, rate))

    def _left(self) -> float:
        """The seconds left in this stage."""
        if self.stage in (Stage.UP, Stage.DOWN):
            return abs(self.target - self.omega) / self.ramp
        revs = SLOW_ROLL_REVS if self.stage is Stage.SLOW_ROLL else TOP_REVS
        return max(revs * math.tau / self.omega - (self.t - self._since), 0.0)

    def advance(self, duration: float) -> int:
        """Run on `duration` s through the schedule; the steps taken."""
        steps = 0
        left = duration
        while left > 1e-12 and not self.tripped:
            if self.stage is Stage.DONE:
                return steps + super().advance(left)
            span = min(left, self._left())
            if span > 1e-12:
                steps += super().advance(span)
                left -= span
            if self._left() <= 1e-9 or (self.stage in (Stage.UP, Stage.DOWN) and self.omega == self.target):
                order = list(Stage)
                self._enter(order[order.index(self.stage) + 1])
        return steps

    @property
    def finished(self) -> bool:
        return self.stage is Stage.DONE

    def leg(self, stage: Stage) -> Leg | None:
        return next((g for g in self.legs if g.stage is stage), None)

    @property
    def slow_roll(self) -> np.ndarray:
        """The slow-roll vector of every sensor: the mean of its revolutions' DFT vectors at slow roll."""
        g = self.leg(Stage.SLOW_ROLL)
        if g is None or not g.dft:
            return np.zeros(len(self.sensors), dtype=complex)
        return np.mean(np.array(g.dft), axis=0)

    # ------------------------------------------------------------- the loads and the readings
    def forcing(self, t: np.ndarray, omega: np.ndarray, phase: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """The Rotor builder's loads, with the bow's, Re(B e^{iφ}), turning with the shaft."""
        return super().forcing(t, omega, phase, alpha) + (self.bow[None, :] * np.exp(1j * phase)[:, None]).real

    def _take(self, t: np.ndarray, omega: np.ndarray, phase: np.ndarray, z: np.ndarray) -> None:
        r, T = self.model.r, self.model.T
        xs, ys = self.rotor.translations()
        p = z[:, :r]
        x, y = p @ T[xs].T, p @ T[ys].T
        self.record.extend(t, np.column_stack([omega / RPM, phase, x, y]))
        if np.hypot(x, y).max() > TRIP:
            self.tripped = True
        CT = self.C @ T
        s = np.where(self.velocity[None, :], z[:, r : 2 * r] @ CT.T, p @ CT.T)
        for k in self._probes:
            s[:, k] += self.setup.runout.at(self.sensors[k], phase)
        s += self.rng.standard_normal(s.shape) * self.noise[None, :]
        self.raw.extend(t, np.column_stack([omega / RPM, phase, s]))
        if self.stage is Stage.DONE:
            return
        leg = self.legs[-1]
        for w, v in self.revolutions.feed(phase, omega, s):
            leg.dft_rpm.append(w / RPM)
            leg.dft.append(v)
        for w, v in self.filter.feed(t, phase, omega, s):
            leg.band_rpm.append(w / RPM)
            leg.band.append(v)
