"""The Fatigue page's live run (#478 Phase 5): a bracket on a randomly shaken base, its root's stress counted by
rainflow as it runs, and the damage it does summed by Miner's rule, against the spectral estimates.

**The bracket** (`Bracket`) is two masses on the shaken base: the bracket itself (`arm` kg on its root's
stiffness `k_arm`) and a payload on its mount (`payload` kg on `k_mount`), each spring with the damping that gives
it a ratio ζ. Its stress is at the root, where it fails: the root spring's force times `stress_per_newton` (MPa/N,
the root's arm over its section modulus). A soft mount puts the payload's mode under the bracket's own: the stress
has two peaks (wide band); a stiff one, one.

**The run** is Random vibration's (`live_random.LiveRandom`): the base shaken by band-limited random acceleration,
stepped exactly, the root spring's force its output, so the stress PSD the run is held to is the prediction's
times `stress_per_newton`² (`prediction`), and its spectral moments give the narrow-band and Dirlik damage rates
(`core/fatigue.rates_of`, `narrow_band_rate`, `dirlik_rate`). Every step's stress is fed to a `fatigue.Rainflow`,
which counts each cycle as the three-point rule closes it; Miner's sum over what's counted is the damage done.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_bracket(b)`: the bracket's masses, springs, damping or stress factor changed as it runs, by the chain's
  live rules (`LiveRandom.set_system`); the counts restart (they're of another bracket).
- `set_input(inp)`: the shaking's level or band; the counts restart.
- `set_curve(curve)`: another S–N curve: nothing restarts (it only weighs what's counted).
- `reset()`, `settle()`, `advance(duration)`: as `LiveRandom`'s.

What's drawn from it: `stress_trace(seconds)`, `counted()` (the ranges and counts, the open residue's half cycles
with them), `damage()`, `damage_rate()` and `damage_history()`, `histogram(edges)`, `prediction()` (the stress
PSD, its rates, and the two spectral damage rates; `spectral(bracket, inp, curve)` the same without a run),
`state` and `acceleration()` (the free body's).

Working on it: Qt-free (the package's docstring); `tests/test_live_fatigue.py` checks the count against the batch
`rainflow` over the same record, the stress PSD's RMS against the exact one, the damage rate against Dirlik's over
a long run, and what restarts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.fatigue import (
    Curve,
    Rainflow,
    Rates,
    dirlik_rate,
    miner,
    moments_of,
    narrow_band_rate,
    rates_of,
)
from ..core.model import ChainSystem
from ..core.random_vibration import Input, Output, Quantity, RandomInput, predict
from .live_random import LiveRandom, shaped

OPENING = RandomInput(Input.BASE, 0.02, 10.0, 250.0)  # g²/Hz from 10 to 250 Hz
CHECK_EVERY = 0.25  # s between the damage history's points


@dataclass(frozen=True)
class Bracket:
    arm: float = 2.0  # kg: the bracket, lumped at its middle
    payload: float = 1.0  # kg: what it carries
    k_arm: float = 4e5  # N/m: the bracket's root
    k_mount: float = 4e4  # N/m: the payload's mount
    zeta: float = 0.02  # each spring's damping ratio
    stress_per_newton: float = 0.25  # MPa/N: the root's stress per newton of its spring's force

    def system(self) -> ChainSystem:
        """The chain: the bracket on its root over the base, the payload on its mount over the bracket; each damper
        2ζ√(k m), m what its spring carries."""
        c_arm = 2.0 * self.zeta * math.sqrt(self.k_arm * (self.arm + self.payload))
        c_mount = 2.0 * self.zeta * math.sqrt(self.k_mount * self.payload)
        return ChainSystem(
            np.array([self.arm, self.payload]),
            np.array([self.k_arm, self.k_mount]),
            np.array([c_arm, c_mount]),
        )


@dataclass(frozen=True)
class Spectral:
    """The stress the run is held to: its PSD (MPa²/Hz) on f (Hz), its rates, and the damage rates (per second)
    by the narrow-band formula and by Dirlik's."""

    f: np.ndarray
    psd: np.ndarray
    rates: Rates
    narrow_band: float
    dirlik: float


ROOT = Output(Quantity.SPRING, 0)


def spectral(bracket: Bracket, inp: RandomInput, curve: Curve) -> Spectral:
    """The stress a run of this bracket under this shaking is held to (the input as a run shapes it): the root
    force's exact PSD scaled to stress, its rates and the two spectral damage rates. No run needed (a problem's)."""
    p = predict(bracket.system(), shaped(inp), ROOT)
    return _spectral(bracket, curve, p.f, p.psd)


def _spectral(bracket: Bracket, curve: Curve, f: np.ndarray, force_psd: np.ndarray) -> Spectral:
    psd = bracket.stress_per_newton**2 * force_psd
    r = rates_of(moments_of(f, psd))
    return Spectral(f, psd, r, narrow_band_rate(r, curve), dirlik_rate(r, curve))


class LiveFatigue:
    """The run (see the module)."""

    def __init__(
        self, bracket: Bracket | None = None, inp: RandomInput | None = None, curve: Curve | None = None, seed: int = 1
    ) -> None:
        self.bracket = bracket or Bracket()
        self.curve = curve or Curve()
        self.random = LiveRandom(self.bracket.system(), inp or OPENING, ROOT, seed=seed)
        self.edits: list[float] = []  # when the reader changed the bracket or the shaking (the trace's marks)
        self._restart()

    # ------------------------------------------------------------- the run's
    @property
    def t(self) -> float:
        return self.random.t

    @property
    def input(self) -> RandomInput:
        return self.random.input

    @property
    def jumps(self) -> list:
        return self.random.jumps

    def step_size(self) -> float:
        return self.random.step_size()

    def _restart(self) -> None:
        """Count from now: the rainflow and the damage (the run restarted its own counts)."""
        self.rainflow = Rainflow()
        self.started = self.random.t  # a stress factor alone restarts this count, not the run's
        self.checks: list[tuple[float, int]] = [(self.started, 0)]  # (t, cycles closed by then): the damage's history

    def reset(self) -> None:
        self.random.reset()
        self.edits = []
        self._restart()

    def settle(self) -> None:
        self.random.settle()
        self._restart()

    def advance(self, duration: float) -> int:
        steps = self.random.advance(duration)
        if steps:
            tr = self.random.trace  # its newest `steps` rows are this advance's (column 0 the root's force)
            self.rainflow.add(self.bracket.stress_per_newton * tr.y[tr.size - steps : tr.size, 0])
            if self.t >= self.checks[-1][0] + CHECK_EVERY:
                self.checks.append((self.t, len(self.rainflow.ranges)))
        return steps

    # ------------------------------------------------------------- what the reader changes
    def set_bracket(self, bracket: Bracket) -> None:
        if bracket == self.bracket:
            return
        self.bracket = bracket
        self.random.set_system(bracket.system())
        self._edited()
        self._restart()  # the stress factor too: another bracket's stress

    def set_input(self, inp: RandomInput) -> None:
        if shaped(inp) == self.random.input:
            return
        self.random.set_input(inp)
        self._edited()
        self._restart()

    def _edited(self) -> None:
        if not self.edits or self.t - self.edits[-1] > 0.05:  # a drag's run of changes is one mark
            self.edits.append(self.t)

    def set_curve(self, curve: Curve) -> None:
        self.curve = curve

    # ------------------------------------------------------------- what's drawn
    def counted_for(self) -> float:
        """Seconds counted since the last change."""
        return self.t - self.started

    def counted(self, residue: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The stress ranges (MPa) and their counts (1 a cycle, ½ a half) since the last change."""
        return self.rainflow.counted(residue)

    def cycles(self) -> float:
        _, counts = self.counted()
        return float(counts.sum())

    def damage(self) -> float:
        """Miner's sum over what's counted, the open half cycles in."""
        ranges, counts = self.counted()
        return miner(ranges, counts, self.curve) if ranges.size else 0.0

    def damage_rate(self) -> float:
        """The damage counted per second since the last change (0 before a second)."""
        seconds = self.counted_for()
        return self.damage() / seconds if seconds >= 1.0 else 0.0

    def histogram(self, edges: np.ndarray) -> np.ndarray:
        """The counted cycles in each range bin."""
        ranges, counts = self.counted()
        hist, _ = np.histogram(ranges, bins=edges, weights=counts)
        return hist

    def stress_trace(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """The root's stress (MPa) over the last `seconds`."""
        t, y = self.random.trace.window(seconds)
        return t, self.bracket.stress_per_newton * y[:, 0]

    def prediction(self) -> Spectral:
        """The stress the run is held to: the root force's exact PSD scaled to stress, its rates and the two
        spectral damage rates."""
        p = self.random.prediction
        return _spectral(self.bracket, self.curve, p.f, p.psd)

    def damage_history(self) -> tuple[np.ndarray, np.ndarray]:
        """(seconds counted, Miner's sum of the cycles closed by then), every `CHECK_EVERY` s and now (the open
        half cycles left out until now's)."""
        ranges = np.array(self.rainflow.ranges)
        each = np.asarray(self.rainflow.counts) / self.curve.cycles(ranges) if ranges.size else np.zeros(0)
        total = np.concatenate([[0.0], np.cumsum(each)])
        t = np.array([c[0] for c in self.checks] + [self.t]) - self.started
        d = np.array([total[c[1]] for c in self.checks] + [self.damage()])
        return t, d

    @property
    def state(self) -> np.ndarray:
        """The two masses' displacements and velocities, then the base's (m, m/s)."""
        r = self.random
        n = r.n
        return np.concatenate([r.x[: 2 * n], r.x[2 * n : 2 * n + 2]])

    def acceleration(self) -> np.ndarray:
        """The two masses' accelerations now (m/s²)."""
        r = self.random
        n = r.n
        return r.A[n : 2 * n] @ r.x
