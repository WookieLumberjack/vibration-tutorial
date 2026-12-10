"""Machinery diagnostics live (#478 Phase 5): one machine, run as it's watched, its faults read from its signals.

The machine is a shaft on two bearings, a disk at its middle (the Jeffcott rotor, `LiveRotor`'s run), driving a
pinion in a gearbox. Two kinds of pickup watch it, as on a real machine:

- **An accelerometer on the casing** (`core/diagnostics.CasingStepper`, fed the shaft's own angle and speed each
  step, so the gearbox turns with the shaft): the pinion's mesh and a gear fault's modulation, a rolling
  bearing's defect ringing the casing's resonance, the shaft's 1X and 2X on the casing's low mode, and noise,
  sampled at `FS`. The gear and bearing faults and the casing's spectra are read from it.
- **Two proximity probes at the disk**, x and y: the shaft's vibration (`LiveRotor`'s record, about where
  gravity holds it), its 1X vector a revolution a point (`trend`). The shaft's faults are read from them: a
  breathing crack (its 2X and 3X, most at a half and a third of the critical), a rub that bows it (Newkirk:
  the 1X vector spirals), and a journal its film heats unevenly (Morton: the same spiral, from the bearing).

What the reader does, and what each does to the run (here, not in Qt handlers):

- `start(rpm)`: from rest, heading for `rpm`; every record starts again.
- `set_speed(rpm)` (at the ramp rate), `run_up(rpm, seconds)`: a run-up (or a coast-down) to `rpm` over
  `seconds`, its record (`run_record`) taken from now, for the order and frequency maps. `queue_run_up` starts
  one once the speed reaches where it's heading (a trial's run-up, from its starting speed).
- `set_casing(casing)`: a gear or bearing fault, the noise, as it runs: the casing's filters ring on from their
  state, a new defect's impacts start from the shaft's angle now; the change marked, and the spectra taken from
  it.
- `set_shaft(fault)`: a shaft fault as it runs (`ShaftFault`, the rotor `shaft_system` builds): the motion
  carries on (`LiveRotor.set_system`); the 1X trend starts again.
- `knock()`: a hammer's knock on the casing: it rings the resonance, where the envelope's band belongs.
- `advance(duration)`: step on (`LiveRotor`'s; the casing is fed every step).

What's read from it: `recent` (the casing's record since the last change, the last `SIGNAL_S` of it),
`spectrum`, `envelope_spectrum`, `cepstrum`, `kurtosis` (of it, or of a band), `run_record` (the run-up's,
low-passed and kept at `RUN_FS`), `trend` (the probes' 1X vectors), `orbit`, and the parts' angles to draw
(`cage_angle`, `defect_angle`).

Working on it: Qt-free (the package's docstring); `tests/test_live_machine.py` checks the casing's angle against
the shaft's, its lines and impacts against the steady machine's, the envelope against BPFO, the run-up's tracked
orders against their steady curves, the knock's ring, live changes, and the shaft's faults on the probes.
"""

from __future__ import annotations

import math
from dataclasses import replace
from enum import Enum

import numpy as np

from ..core import diagnostics as dg
from ..core.diagnostics import FS, RUN_FS, Casing, CasingStepper, Decimator, RunRecord
from ..core.rotor import YD, Crack, Morton, RotorSystem, Stator
from ..core.rotor_simulator import RPM, RotorSamples
from ..core.rotor_sweep import probe
from ..core.signals import Spectrum
from .live_rotor import COL, LiveRotor
from .live_run import after
from .record import SampleBuffer

TWO_PI = 2.0 * math.pi
SIGNAL_S = 4.0  # s of the casing's record the spectra take (19 blocks of 8192 at half overlap)
SIGNAL_COLUMNS = ("acceleration", "angle", "speed")
RUN_COLUMNS = ("acceleration", "angle", "speed")
DISK = 1  # the disk's station in the tracker's vectors
GRAVITY = 9.81  # m/s²: the machine is horizontal
UNBALANCE = 5e-6  # kg·m: a well balanced shaft
RING_GAP = 10e-6  # m: the Newkirk ring, round the disk where gravity holds it, set this much low
RING = Stator(clearance=15e-6, stiffness=2e4, friction=0.2, thermal_gain=120e-6, thermal_lag=5.0)
CRACK = Crack(position=0.5, depth=0.4)


class ShaftFault(Enum):
    NONE = "None"
    CRACK = "Cracked shaft"
    RUB = "Rub that bows it (Newkirk)"
    MORTON = "Hot journal (Morton)"


def shaft_system(fault: ShaftFault) -> RotorSystem:
    """The machine's shaft with `fault`: the Jeffcott rotor, horizontal, well balanced. A rub's ring sits
    round the disk where gravity holds it, `RING_GAP` low, so the disk brushes its top as it whirls."""
    s = RotorSystem(gravity=GRAVITY, unbalance=UNBALANCE)
    if fault is ShaftFault.CRACK:
        return replace(s, crack=CRACK)
    if fault is ShaftFault.RUB:
        sag = -float(s.static_deflection()[YD])  # the disk's, down
        return replace(s, stator=replace(RING, offset=sag + RING_GAP))
    if fault is ShaftFault.MORTON:
        return replace(s, morton=Morton())
    return s


class LiveMachine(LiveRotor):
    """The machine run live: the shaft, and the casing it turns in (see the module)."""

    def __init__(self, fault: ShaftFault = ShaftFault.NONE, casing: Casing | None = None, rpm: float = 0.0) -> None:
        self.fault = fault
        self.casing = casing or Casing()
        self.signal = SampleBuffer(len(SIGNAL_COLUMNS), 200_000)
        self.run = SampleBuffer(len(RUN_COLUMNS), 300_000)
        self.run_from = 0.0
        self.impacts: list[float] = []
        self.rev_times: list[float] = []  # each tracked revolution's middle (s), for the 1X trend
        self.queued: tuple[float, float] | None = None  # a run-up (rpm, seconds) waiting for the speed
        self.knocks: list[float] = []  # when the casing was knocked (s), the last few
        self.stepper = CasingStepper(self.casing)
        self.decimator = Decimator()
        super().__init__(shaft_system(fault), rpm)

    # ------------------------------------------------------------- what the reader does
    def start(self, system: RotorSystem | None = None, rpm: float = 0.0) -> None:
        """From rest, heading for `rpm`: the shaft, the casing and every record start again."""
        super().start(shaft_system(self.fault) if system is None else system, rpm)
        self.stepper = CasingStepper(self.casing)
        self.decimator = Decimator()
        self.signal.clear()
        self.run.clear()
        self.run_from = 0.0
        self.impacts.clear()
        self.rev_times.clear()
        self.queued = None
        self.knocks.clear()

    def set_system(self, system: RotorSystem) -> None:
        if system != self.system:
            self.rev_times.clear()
        super().set_system(system)

    def set_shaft(self, fault: ShaftFault) -> None:
        """A shaft fault as it runs: the motion carries on, the 1X trend starts again."""
        self.fault = fault
        self.set_system(shaft_system(fault))

    def set_casing(self, casing: Casing) -> None:
        """A gear or bearing fault, or the noise, changed as it runs (see the module)."""
        if casing == self.casing:
            return
        self.casing = casing
        self.stepper.set_casing(casing, self.sim.phase)
        self.mark_change()

    def knock(self) -> None:
        """A hammer's knock on the casing: it rings."""
        self.stepper.knock()
        self.knocks = [*self.knocks[-3:], self.t]
        self.mark_change()

    def run_up(self, rpm: float, seconds: float) -> None:
        """Run up (or down) to `rpm` over `seconds`, the run-up's record taken from now."""
        self.set_ramp(max(abs(rpm - self.rpm), 1.0) / seconds)
        self.set_speed(rpm)
        self.run.clear()
        self.run_from = self.t
        self.queued = None

    def queue_run_up(self, rpm: float, seconds: float) -> None:
        """`run_up(rpm, seconds)` once the speed reaches where it's heading now."""
        self.queued = (rpm, seconds)

    def advance(self, duration: float) -> int:
        if self.queued is not None and abs(self.rpm - self.set_rpm) < 0.5:
            self.run_up(*self.queued)
        return super().advance(duration)

    # ------------------------------------------------------------- stepping
    def _take(self, s: RotorSamples) -> None:
        sweep = self.sweeps[-1].sweep
        before = len(sweep)
        super()._take(s)
        last = math.floor(s.phase[-1] / TWO_PI) - 1 if s.phase.size else 0  # the last revolution completed
        for k in range(last - (len(sweep) - before) + 1, last + 1):  # each new one's middle
            self.rev_times.append(float(np.interp(TWO_PI * (k + 0.5), s.phase, s.t)))
        c = self.stepper.feed(s.t, s.phase, s.omega)
        if not c.t.size:
            return
        self.signal.extend(c.t, np.column_stack([c.x, c.theta, c.speed]))
        keep, low = self.decimator.feed(c.x)
        if keep.size:
            self.run.extend(c.t[keep], np.column_stack([low, c.theta[keep], c.speed[keep]]))
        self.impacts = [*self.impacts[-15:], *c.impacts.tolist()]

    # ------------------------------------------------------------- what's read from it
    def recent(self, seconds: float = SIGNAL_S) -> tuple[np.ndarray, np.ndarray]:
        """(t, the casing's acceleration): since the last change, the last `seconds` of it."""
        t, y = after(self.signal, max(self.changed_at, self.t - seconds))
        return t, y[:, 0]

    def spectrum(self) -> Spectrum | None:
        """The casing's amplitude spectrum (flat-top, averaged), once a block has filled since the change."""
        _, x = self.recent()
        return dg.amplitude_spectrum(x, FS) if x.size >= dg.BLOCK else None

    def envelope_spectrum(self, band: tuple[float, float]) -> Spectrum | None:
        _, x = self.recent()
        return dg.envelope_spectrum(x, FS, band) if x.size >= dg.BLOCK else None

    def cepstrum(self) -> tuple[np.ndarray, np.ndarray] | None:
        _, x = self.recent()
        return dg.cepstrum(x, FS) if x.size >= dg.BLOCK else None

    def kurtosis(self, band: tuple[float, float] | None = None) -> float:
        """The record's kurtosis (3 for noise), or its band's; nan with too little of it."""
        _, x = self.recent()
        if x.size < dg.BLOCK:
            return math.nan
        return dg.kurtosis(x if band is None else dg.band_pass(x, FS, band))

    def run_record(self) -> RunRecord:
        """The run-up's record since it started, low-passed and kept at RUN_FS: for the order and frequency
        maps."""
        t, y = after(self.run, self.run_from)
        return RunRecord(t, y[:, 0], y[:, 1], y[:, 2], RUN_FS)

    def trend(self, direction: str = "x") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t, rpm, the 1X vector at the disk) a revolution a point, since the shaft last changed: the probe in
        x or y, or the orbit's forward whirl ("forward", (x + iy) = F e^{iφ} + …)."""
        sweep = self.sweeps[-1].sweep
        n = min(len(self.rev_times), len(sweep))
        w, v, _ = sweep.arrays()
        v = v[len(sweep) - n :, DISK]
        one = 0.5 * (v[:, 0] + 1j * v[:, 1]) if direction == "forward" else probe(v, direction)
        return np.array(self.rev_times[-n:]) if n else np.empty(0), w[len(sweep) - n :] * RPM, one

    def orbit(self, seconds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t, x, y): the probes at the disk over the last `seconds` (m)."""
        t, y = self.record.window(seconds)
        return t, y[:, COL["xD"]], y[:, COL["yD"]]

    # ------------------------------------------------------------- the parts, to draw
    def cage_angle(self, theta: float | None = None) -> float:
        """The cage's angle (rad), with the shaft at `theta` (now's if None): it turns at FTF, the balls riding
        round with it."""
        f = self.casing.bearing.frequencies(1.0)
        return (self.sim.phase if theta is None else theta) * f["FTF"]

    def defect_angle(self, theta: float | None = None) -> float | None:
        """Where the defect is with the shaft at `theta` (now's if None; rad, from the bottom of the bearing, the
        load zone): an outer race's stays put, an inner race's turns with the shaft, a ball's rides round with the
        cage; None without one."""
        theta = self.sim.phase if theta is None else theta
        fault = self.casing.bearing_fault
        if fault is dg.BearingFault.OUTER:
            return 0.0
        if fault is dg.BearingFault.INNER:
            return theta
        if fault is dg.BearingFault.BALL:
            return self.cage_angle(theta)
        return None
