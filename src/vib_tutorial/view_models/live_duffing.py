"""One live Duffing oscillator (#478, Duffing & Mathieu): a mass on a spring that stiffens or softens as it stretches,
left free, driven, or with its spring pumped, stepped as it runs and changed as it runs.

The body is `core/duffing.py`'s: m x'' + c x' + k (1 + μ cos φ) x + k₃ x³ = F cos φ, stepped by its
`DuffingSimulator` (the exact FOH update of the linear part, the cubic's and the pump's forces by Newton, in Rust
where it's built). The reader's three ways to excite it are one switch (`Excitation.mode`):

- **free** (`FREE`): nothing acts; pluck it (hold and let go) and it swings at the frequency its amplitude gives.
- **drive** (`DRIVE`): a force F cos φ on the mass, φ' = 2πf.
- **pump** (`PUMP`): no force, the spring's stiffness pulses k (1 + μ cos φ) at the frequency f, as a swing is
  pumped; a small random force (`PUMP_NOISE`) gives an unstable rest something to grow from.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_params(params)`: a box or a grip changed m, k, k₃ or c, a live change by `Simulator.set_system`'s rules: x
  is kept, a heavier mass captures its extra at rest (m v kept), a lighter one drops a piece at its speed, and a
  spring change books V_new(x) − V_old(x) as its own term in the books. Nothing restarts.
- `set_excitation(excitation)`: the switch, F, μ or f changed. The phase runs on, so a new frequency joins with no
  jump in the force; a frequency set by hand ends a sweep.
- `sweep(mode, start_hz, end_hz, seconds)`: the drive's frequency swept up, down or both (`core/duffing.Sweep`),
  the response's harmonics a drive cycle at a time in `cycles` (each with its leg): the jumps, seen.
- `hold(x)` then `let_go()`: a hand holds the mass still at x (the clock stops; what the hand puts in is
  `released`); let go, it runs on from there: a pluck, or a mass put into the other well, or onto the other branch.
- `advance(duration)`: step on (nothing while held or once it has run away), the samples into `record`. It's a
  `stepping.Stepper`.

`changed_at` is when the present steady state could start (any change, a let-go, a sweep's start or end).

What is measured from the run (the tabs' raw material):

- `steady(live)`: once the swing at a held frequency has settled (the drive cycles' first harmonic, or the pump's
  half harmonic, the same over the last `WINDOW` cycles as over the `WINDOW` before, to `TOLERANCE`), its point
  for the amplitude-against-frequency plot. `Dwell` keeps them, both branches at one frequency: a point replaces
  one only at its frequency, on the same system, within `SAME_BRANCH` of its amplitude.
- `pump_point(live)`: pumped from rest, whether rest stayed (stable) or grew (unstable) and how fast, σ/ω_n,
  fitted to the half harmonic's growth: the Ince–Strutt chart's point at (Ω/ω_n, μ).
- `backbone(live)`: a free swing's frequency at each amplitude, a cycle at a time, as it dies away: the backbone.
- `harmonics(live)`: the steady response's ½X, 1X, … 5X, fitted against the drive's phase since the last change:
  a linear spring's response is all 1X, a cubic's has 3X (and pumped, ½X).
- `free_body(live)`: the forces on the mass now: the spring's kx and k₃x³ apart, the pump's, the damper's, the drive's,
  a hand's.
- `energy_view(t, y)`: the books: stored against what the drive, the pump, the noise and the hand put in, the
  damper took out, and the live changes' own terms.

The record (`COLUMNS`) keeps each sample's x, v, the applied force (and the noise in it), the pump's force, the
energies and the ledger, and the drive's phase φ last (`LiveRun.at_drive`). The ledger is the trapezoidal rule over
each step of the power each force puts in, the same order as the stepper, so the books close to its truncation
(`tests/test_live_duffing.py`: under 1e-3 of the largest term).

Working on it: Qt-free (the package's docstring); `tests/test_live_duffing.py` checks the live changes' rules, a
landed point against harmonic balance on both branches, a sweep's jump at the folds, the Ince–Strutt points against
Floquet, the backbone, the harmonics and the books.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..core.duffing import TWO_PI, Cycle, Drive, Duffing, DuffingSimulator, Sweep
from ..core.model import change_masses
from ..core.stepping import MAX_STEPS, StepClock
from .free_body import ArrowScale, FreeBody, arrow
from .live_run import EnergyRow, EnergyView, LiveRun, balance
from .record import SampleBuffer

FREE, DRIVE, PUMP = "free", "drive", "pump"
PUMP_NOISE = 1e-3  # N rms a step: what an unstable rest grows from
COLUMNS = (
    "x",
    "v",
    "f",
    "noise",
    "pump",
    "kinetic",
    "potential",
    "work",
    "pumped",
    "noise_work",
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "released",
    "phase",  # last: `LiveRun.at_drive`'s
)
COL = {name: i for i, name in enumerate(COLUMNS)}
MAX_CYCLES = 20_000  # drive cycles kept for the sweep's plot
WINDOW = 3  # drive cycles in each of the two estimates a steady point compares
TOLERANCE = 0.002  # their relative difference that counts as steady
SECTION_TOLERANCE = 0.02  # and how far the section's dot may move between like cycles, over the amplitude
REST = 1e-4  # m: a pumped swing smaller than this is rest (the noise's jitter)
SAME_BRANCH = 0.15  # a landed point replaces one at its frequency within this of its amplitude
GROWN = 1e4  # pumped from rest, a half harmonic this many times its start has grown
FIT_FLOOR = 100.0  # times its start: the growth is fitted above it, clear of the noise's own build-up ...
FIT_TOP = 0.3  # ... and below this share of the largest, before a cubic spring stops it
STAYED = 10.0  # decay times 2m/c from rest with no growth past `LATE_GROWN`: rest is stable
LATE_GROWN = 300.0  # times its start by then: its growth is fitted as a fast one's; short of it ...
SETTLED = 3.0  # ... it's fitted from this many decay times on, once the noise's own swing has built up ...
SLOW_GROWN = 5.0  # ... and it grows (slowly, near a tongue's edge) if it grew this many times over the fit
HARMONIC_PERIODS = 4  # whole drive periods the harmonics are fitted over
ORDERS = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)


@dataclass(frozen=True)
class Params:
    """The mass on its spring and damper: SI units (kg, N/m, N·s/m, N/m³; k₃ > 0 hardens, < 0 softens)."""

    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 1.0
    cubic: float = 1e5

    def potential(self, x: float) -> float:
        """The spring's energy ½kx² + ¼k₃x⁴ (J)."""
        return 0.5 * self.stiffness * x * x + 0.25 * self.cubic * x**4

    @property
    def natural_hz(self) -> float:
        return math.sqrt(self.stiffness / self.mass) / TWO_PI

    @property
    def decay_time(self) -> float:
        """2m/c (s): the time a small swing takes to fall by e (inf with no damper)."""
        return 2.0 * self.mass / self.damping if self.damping > 0 else math.inf


@dataclass(frozen=True)
class Excitation:
    """What acts on it: nothing, a force F cos φ, or the pump μ (see the module), at f (Hz)."""

    mode: str = DRIVE
    force: float = 2.0  # N
    pump: float = 0.3  # μ: the stiffness's swing, as a share of k
    freq_hz: float = 3.0


def oscillator(params: Params, excitation: Excitation) -> Duffing:
    """`core/duffing.Duffing` for these: the force only when driven, the pump (and its noise) only when pumped."""
    mode = excitation.mode
    return Duffing(
        params.mass,
        params.stiffness,
        params.damping,
        params.cubic,
        excitation.force if mode == DRIVE else 0.0,
        excitation.pump if mode == PUMP else 0.0,
        PUMP_NOISE if mode == PUMP else 0.0,
    )


class LiveDuffing(LiveRun):
    """One Duffing oscillator, stepped live and changed as it runs (see the module)."""

    def __init__(
        self, params: Params | None = None, excitation: Excitation | None = None, capacity: int = 200_000
    ) -> None:
        self.params = params or Params()
        self.excitation = excitation or Excitation()
        self.sim = DuffingSimulator(oscillator(self.params, self.excitation), Drive(freq_hz=self.excitation.freq_hz))
        self.record = SampleBuffer(len(COLUMNS), capacity)
        self.edits: list[float] = []
        self.clock = StepClock()
        self.reset()

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self.sim.t

    @property
    def x(self) -> float:
        return self.sim.x

    @property
    def v(self) -> float:
        return self.sim.v

    @property
    def phase(self) -> float:
        """The drive's (or the pump's) phase φ now, unwrapped (rad)."""
        return self.sim.turned

    @property
    def freq_hz(self) -> float:
        """The drive's frequency now (a sweep's where it is)."""
        return self.sim.drive.freq_hz

    @property
    def sweeping(self) -> bool:
        return bool(self.sim.drive.legs)

    @property
    def escaped(self) -> bool:
        """Run away: over a softening spring's hilltop, or grown without bound (the run stops)."""
        return self.sim.escaped

    @property
    def force_now(self) -> float:
        """The force on the mass now (N): the drive's, with the noise's."""
        return self._force

    @property
    def pump_force(self) -> float:
        """The pump's force on the mass now, −μk cos φ x (N)."""
        return -self.sim.osc.pump * self.params.stiffness * math.cos(self.phase) * self.x

    def stored(self) -> float:
        return 0.5 * self.params.mass * self.v**2 + self.params.potential(self.x)

    # ------------------------------------------------------------- what the reader does
    def reset(self) -> None:
        """Back to t = 0 at rest, the record and the cycles cleared, the parameters and the excitation as they are."""
        self.sim.reset()
        self.sim.drive.start(Sweep.HOLD)
        self.sim.drive.freq_hz = self.excitation.freq_hz
        self.clear_run()
        self.clock.reset()
        self.held: float | None = None
        self.cycles: list[Cycle] = []
        self.work = self.pumped = self.noise_work = self.dissipated = 0.0
        self.spring_work = self.capture_loss = self.carried_off = self.released = 0.0
        self._force = self.sim.osc.force  # F cos 0, no noise yet

    def _restate(self, x: float, v: float) -> None:
        """The state set (the drive cycles' sums started again), keeping whether it has run away."""
        escaped = self.sim.escaped
        self.sim.set_state(x, v)
        self.sim.escaped = escaped

    def set_params(self, params: Params) -> None:
        """A live change of m, k, k₃ or c (see the module)."""
        if params == self.params:
            return
        old, x = self.params, self.x
        change = change_masses(np.array([old.mass]), np.array([params.mass]), np.array([self.v]))
        self.capture_loss += change.capture_loss
        self.carried_off += change.carried_off
        self.spring_work += params.potential(x) - old.potential(x)
        self.params = params
        self.sim.set_system(oscillator(params, self.excitation))
        self._restate(x, float(change.rates[0]))
        self.mark_change()

    def set_excitation(self, excitation: Excitation) -> None:
        """The switch, F, μ or f changed (see the module)."""
        if excitation == self.excitation:
            return
        drive = self.sim.drive
        if excitation.freq_hz != self.excitation.freq_hz or excitation.mode != self.excitation.mode:
            drive.start(Sweep.HOLD)
            drive.freq_hz = excitation.freq_hz
        self.excitation = excitation
        self.sim.set_system(oscillator(self.params, excitation))
        self._force = self.sim.osc.force * math.cos(self.phase)
        self._restate(self.x, self.v)
        self.mark_change()

    def sweep(self, mode: Sweep, start_hz: float, end_hz: float, seconds: float) -> None:
        """Sweep the drive's frequency from `start_hz` to `end_hz` (or back), `seconds` a leg; HOLD stops it there."""
        drive = self.sim.drive
        drive.start_hz, drive.end_hz, drive.sweep_time = start_hz, end_hz, seconds
        drive.start(mode)
        self.excitation = dataclasses.replace(self.excitation, freq_hz=drive.freq_hz)
        self._force = self.sim.osc.force * math.cos(self.phase)
        self.mark_change()

    def hold(self, x: float) -> None:
        """A hand holds the mass still at x: what it puts in (or takes out) is booked as `released`."""
        before = self.stored()
        self.held = x
        self._restate(x, 0.0)
        self.sim.escaped = False  # brought back by hand
        self.released += self.stored() - before

    def let_go(self) -> None:
        self.held = None
        self.mark_change()

    def start_on(self, amplitude: float) -> None:
        """A hand sets the mass going on the steady swing of this amplitude at the drive's frequency and phase (the
        pump's ½X swing when pumped): onto the other branch. What it puts in is booked as `released`."""
        before = self.stored()
        self.held = None
        self.sim.start_on(amplitude, half=self.excitation.mode == PUMP)
        self.released += self.stored() - before
        self.mark_change()

    # ------------------------------------------------------------- stepping
    def advance(self, duration: float) -> int:
        """Step on by about `duration` s (nothing while held, or once run away): the number of samples recorded."""
        if self.held is not None or duration <= 0 or self.sim.escaped:
            return 0
        h = self.sim.step_size()
        steps = self.clock.steps(duration, h, MAX_STEPS)
        if steps == 0:
            return 0
        was_sweeping = self.sweeping
        x0, v0, f0, phase0 = self.x, self.v, self._force, self.phase
        s = self.sim.advance(steps * h)
        n = s.t.size
        if n == 0:
            return 0
        p, osc = self.params, self.sim.osc
        x = np.concatenate([[x0], s.x])
        v = np.concatenate([[v0], s.v])
        phase = np.concatenate([[phase0], s.phase])
        f = np.concatenate([[f0], s.force])
        cos = np.cos(phase)
        pump = -osc.pump * p.stiffness * cos * x

        def put_in(power: np.ndarray) -> np.ndarray:  # each step's trapezoid, summed
            return np.cumsum(0.5 * h * (power[:-1] + power[1:]))

        work = self.work + put_in(f * v)
        pumped = self.pumped + put_in(pump * v)
        noise = f - osc.force * cos
        noise_work = self.noise_work + put_in(noise * v)
        dissipated = self.dissipated + put_in(p.damping * v * v)
        rows = np.empty((n, len(COLUMNS)))
        rows[:, COL["x"]] = s.x
        rows[:, COL["v"]] = s.v
        rows[:, COL["f"]] = s.force
        rows[:, COL["noise"]] = noise[1:]
        rows[:, COL["pump"]] = pump[1:]
        rows[:, COL["kinetic"]] = 0.5 * p.mass * s.v * s.v
        rows[:, COL["potential"]] = 0.5 * p.stiffness * s.x * s.x + 0.25 * p.cubic * s.x**4
        rows[:, COL["work"]] = work - noise_work  # the drive's alone
        rows[:, COL["pumped"]] = pumped
        rows[:, COL["noise_work"]] = noise_work
        rows[:, COL["dissipated"]] = dissipated
        rows[:, COL["spring_work"]] = self.spring_work
        rows[:, COL["capture_loss"]] = self.capture_loss
        rows[:, COL["carried_off"]] = self.carried_off
        rows[:, COL["released"]] = self.released
        rows[:, COL["phase"]] = s.phase
        self.record.extend(s.t, rows)
        self.work, self.pumped = float(work[-1]), float(pumped[-1])
        self.noise_work, self.dissipated = float(noise_work[-1]), float(dissipated[-1])
        self._force = float(s.force[-1])
        self.cycles.extend(s.cycles)
        del self.cycles[:-MAX_CYCLES]
        if self.sweeping or was_sweeping:
            self.excitation = dataclasses.replace(self.excitation, freq_hz=self.freq_hz)
            if was_sweeping and not self.sweeping:  # the sweep ended: a held steady state starts now
                self.mark_change()
        return n


# ------------------------------------------------------------------ what the page shows from the run


def _key(live: LiveDuffing) -> tuple:
    """The system a point is measured on: the parameters and the excitation but its frequency."""
    return live.params, dataclasses.replace(live.excitation, freq_hz=0.0)


@dataclass(frozen=True)
class Landed:
    """A steady swing's point: its amplitude (m: the first harmonic, or pumped the half) at the drive's frequency."""

    freq_hz: float
    amplitude: float
    half: bool  # the pump's ½X swing
    key: tuple


def _since(live: LiveDuffing) -> list[Cycle]:
    return [c for c in live.cycles if c.t > live.changed_at]


def steady(live: LiveDuffing) -> Landed | None:
    """The swing's point once it's steady at a held frequency (see the module), or None."""
    mode = live.excitation.mode
    if mode == FREE or live.sweeping or live.escaped or live.held is not None:
        return None
    half = mode == PUMP
    cycles = _since(live)[1:]  # the first pair straddles the change
    if len(cycles) < 2 * WINDOW:
        return None
    values = np.array([c.half if half else c.amplitude for c in cycles[-2 * WINDOW :]])
    if not np.isfinite(values).all():
        return None
    before, now = values[:WINDOW].mean(), values[WINDOW:].mean()
    if abs(now - before) > TOLERANCE * now or (half and now < REST):
        return None
    # and the Poincaré section repeats (every other cycle, for ½X): a chaotic swing's 1X can hold still a while
    ends = cycles[-2 * WINDOW :]
    w = TWO_PI * live.freq_hz
    moved = max(math.hypot(a.x - b.x, (a.v - b.v) / w) for a, b in zip(ends[2:], ends[:-2], strict=True))
    if moved > SECTION_TOLERANCE * now:
        return None
    return Landed(live.freq_hz, float(now), half, _key(live))


class Dwell:
    """The points landed so far, both branches at a frequency kept (see the module)."""

    def __init__(self) -> None:
        self.points: list[Landed] = []

    def land(self, point: Landed) -> Landed:
        f = point.freq_hz
        self.points = [
            p
            for p in self.points
            if not (
                p.key == point.key
                and abs(p.freq_hz - f) <= 1e-6 * f
                and abs(p.amplitude - point.amplitude) <= SAME_BRANCH * point.amplitude
            )
        ]
        self.points.append(point)
        return point

    def current(self, key: tuple) -> list[Landed]:
        return sorted((p for p in self.points if p.key == key), key=lambda p: p.freq_hz)

    def earlier(self, key: tuple) -> list[Landed]:
        return sorted((p for p in self.points if p.key != key), key=lambda p: p.freq_hz)

    def clear(self) -> None:
        self.points = []


@dataclass(frozen=True)
class PumpPoint:
    """Pumped from rest at Ω/ω_n = `ratio` and depth μ: whether rest grew, and how fast (σ/ω_n; NaN if it stayed)."""

    ratio: float
    depth: float
    grows: bool
    rate: float


def pump_point(live: LiveDuffing) -> PumpPoint | None:
    """The Ince–Strutt chart's point for the pump now, once it's known (see the module), or None: not pumped, not
    from rest, or too soon to tell."""
    e, p = live.excitation, live.params
    if e.mode != PUMP or live.sweeping or live.held is not None:
        return None
    cycles = [c for c in _since(live)[1:] if math.isfinite(c.half)]
    if len(cycles) < 2 * WINDOW:
        return None
    a = np.array([c.half for c in cycles])
    t = np.array([c.t for c in cycles])
    start = float(a[:WINDOW].mean())
    if start > REST:
        return None  # already swinging: not rest's stability
    ratio = live.freq_hz / p.natural_hz
    late = t[-1] - live.changed_at >= STAYED * p.decay_time
    if not (live.escaped or a.max() >= GROWN * start or late):
        return None
    top = float(a.max())
    grow = (a > FIT_FLOOR * start) & (a < FIT_TOP * top) & (np.arange(a.size) <= int(np.argmax(a)))
    if grow.sum() < 3 or top < LATE_GROWN * start:  # not grown far: a slow growth, or the noise's jitter
        settled = t > live.changed_at + SETTLED * p.decay_time  # the noise's own swing built up
        if grow.sum() < 3 and settled.sum() >= 2 * WINDOW:
            grow = settled
        span = float(t[grow][-1] - t[grow][0]) if grow.any() else 0.0
        slope = np.polyfit(t[grow], np.log(a[grow]), 1)[0] if grow.sum() >= 3 else 0.0
        if slope * span < math.log(SLOW_GROWN):
            return PumpPoint(ratio, e.pump, False, math.nan)
    else:
        slope = np.polyfit(t[grow], np.log(a[grow]), 1)[0]
    return PumpPoint(ratio, e.pump, True, float(slope) / (TWO_PI * p.natural_hz))


@dataclass(frozen=True)
class Backbone:
    """A free swing's cycles: each one's amplitude (m) and frequency (Hz)."""

    amplitude: np.ndarray
    freq_hz: np.ndarray


def backbone(live: LiveDuffing) -> Backbone | None:
    """The free swing's frequency against its amplitude since it was let go, a cycle (upward zero crossing to the
    next) at a time: the amplitude the mean of the cycle's largest and smallest x. None if not free, or no cycle."""
    if live.excitation.mode != FREE:
        return None
    t, y = live.since_change()
    x = y[:, COL["x"]] if y.size else np.zeros(0)
    if x.size < 3:
        return None
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    if up.size < 2:
        return None
    crossing = t[up] - x[up] * (t[up + 1] - t[up]) / (x[up + 1] - x[up])  # interpolated
    amps = np.array([0.5 * (x[i:j].max() - x[i:j].min()) for i, j in itertools.pairwise(up)])
    return Backbone(amps, 1.0 / np.diff(crossing))


@dataclass(frozen=True)
class Harmonics:
    """The steady response's harmonics: each order's amplitude (m), fitted over `periods` drive periods."""

    orders: tuple[float, ...]
    amplitudes: np.ndarray
    periods: int


def harmonics(live: LiveDuffing, orders: tuple[float, ...] = ORDERS) -> Harmonics | None:
    """x fitted as a constant and cos, sin of each order times the drive's phase, over the last whole
    `HARMONIC_PERIODS` (an even number, so ½X is whole) since the last change; None if not driven or pumped, or
    under two periods."""
    if live.excitation.mode == FREE:
        return None
    whole = min(HARMONIC_PERIODS, live.drive_periods()) // 2 * 2
    if whole < 2:
        return None
    _, y = live.since_change()
    phase = y[:, -1]
    keep = phase > phase[-1] - whole * TWO_PI
    phase, x = phase[keep], y[keep, COL["x"]]
    columns = [np.ones_like(phase)]
    for n in orders:
        columns += [np.cos(n * phase), np.sin(n * phase)]
    coef, *_ = np.linalg.lstsq(np.column_stack(columns), x, rcond=None)
    return Harmonics(orders, np.hypot(coef[1::2], coef[2::2]), whole)


def free_body(live: LiveDuffing, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the mass now (each row kept, at zero when it doesn't act, so the rows hold their places); held,
    the hand's holds it still."""
    p, x, v = live.params, live.x, live.v
    arrows = [
        arrow("spring", "kx", -p.stiffness * x, "energy.potential"),
        arrow("cubic", "k₃x³", -p.cubic * x**3, "energy.stored"),
        arrow("pump", "μk cos φ x", live.pump_force, "energy.added", short="pump"),
        arrow("damper", "cẋ", -p.damping * v, "energy.dissipated"),
        arrow("drive", "f", live.force_now if live.excitation.mode != FREE else 0.0, "force"),
    ]
    if live.held is not None:
        arrows.append(arrow("hand", "hand", -math.fsum(a.value for a in arrows), "muted"))
    total = math.fsum(a.value for a in arrows)
    net = arrow("net", "mẍ", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    s = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, s)


def energy_view(t: np.ndarray, y: np.ndarray) -> EnergyView | None:
    """The energy balance over the record `(t, y)` (its `COLUMNS`) and the ledger at its end, or None if empty."""
    if t.size == 0:
        return None
    c = COL
    stored = y[:, c["kinetic"]] + y[:, c["potential"]]
    put_in = y[:, c["work"]] + y[:, c["pumped"]] + y[:, c["noise_work"]] + y[:, c["released"]]
    taken_out = y[:, c["dissipated"]]
    changes = y[:, c["spring_work"]] - y[:, c["capture_loss"]] - y[:, c["carried_off"]]
    end = y[-1]
    rows = (
        EnergyRow("Put in by the drive", float(end[c["work"]]), "force"),
        EnergyRow("Put in by the pump", float(end[c["pumped"]]), "energy.added"),
        EnergyRow("Put in by the noise", float(end[c["noise_work"]]), "muted"),
        EnergyRow("Put in by your hand", float(end[c["released"]]), "muted"),
        EnergyRow("Changing the spring", float(end[c["spring_work"]]), "energy.potential"),
        EnergyRow("Lost capturing mass", -float(end[c["capture_loss"]]), "energy.added"),
        EnergyRow("Carried off by mass", -float(end[c["carried_off"]]), "energy.added"),
        EnergyRow("Taken out by the damper", -float(end[c["dissipated"]]), "energy.dissipated"),
        EnergyRow("Stored now", float(stored[-1]), "energy.stored"),
    )
    return balance(
        t,
        stored,
        put_in,
        taken_out,
        changes,
        rows,
        "what was put in, less what was taken out, with the changes' own terms",
    )
