"""Active control's live run (#478 Phase 5): the Simulation page's chain, stepped live with a feedback loop on it,
tapped, shaken by a sine or by the floor, its loop's gain, sensor, actuator and lag changed as it runs.

Self-excited vibration showed a force in phase with the velocity feeding the motion; here the reader makes that
force, u = −g ẋ_s (or −g x_s, `POSITION`), measured at one mass and pushed on another, and chooses its sign.

**The chain and the loop.** The loop is opened at the actuator (`core/active_control.loop`): the chain (and an
absorber, if one hangs on it), the two lags' states when τ > 0, the force the loop asks for a row of the state,
u = k·z. Closed, z' = (A + b kᵀ) z + d w is linear and stepped exactly by the FOH update, w the disturbance. The
actuator pushes at most `Control.limit` N: once the force asked for passes it, the actuator saturates and pushes
its limit, the loop open (z' = A z + d w ± b u_max, linear too, the lags still following the sensor), until the
force asked for comes back inside it. The switch falls on a step (at least `STEPS_PER_PERIOD` a period of the
fastest mode or the drive), so it's within a step of exact. With the loop off, the actuator pushes nothing and the
lags still follow the sensor, so switched on again it starts from what they hold.

**The disturbance**, one switch (`Disturbance.kind`):

- `TAP`: nothing between taps; `tap(mass)` is a hammer's blow, an impulse J (`Disturbance.impulse`) that changes
  the mass's speed by J/m at once.
- `SINE`: a force F sin φ on one mass (`Disturbance.force`, `.mass`), φ carried from step to step (`SineDrive`), so
  a change of frequency never jumps.
- `FLOOR`: the floor under the first spring moves y = Y sin φ (`Disturbance.floor`): it pushes the first mass with
  k₁y + c₁ẏ. The chain's coordinates are absolute, so velocity feedback on a mass is a skyhook damper on it.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_system(system)`: m, k, c changed as it runs, by `Simulator.set_system`'s rules (a heavier mass keeps its
  momentum, a spring keeps its stretch). Another number of masses is another chain: `ValueError`, a new run.
- `set_control(control)`: the gain, the law, the sensor or the actuator, the lag, the limit, the loop on or off.
  The chain's state carries on; the lags' states are kept while there are lags (added at zero, dropped when τ goes
  to 0).
- `set_disturbance(d)`: another kind, mass, frequency or size; the drive's phase carried on.
- `set_absorber(ratio)`: hang a Den Hartog absorber on the actuator's mass (`core/active_control.tmd_for`, mass
  ratio `ratio` of mode 1's modal mass there), moving with it at first; None takes it off.
- `tap(mass)`: a blow (with `TAP`), the ring measured from it.
- `reset()`: back to t = 0 at rest, the chain and the loop as they are.

Each of these but `reset` is a change: marked on the trace, and what's measured since starts from it.

What's measured (each lands a point the page keeps):

- `damping_point(live)`: a tap's ring, every mass's, split into its damped exponentials by one matrix pencil over
  them all (`ring_poles`): each oscillating pole's frequency and ζ, against the gain. Which mode a pole is isn't
  claimed: past the optimum gain the chain's modes are new ones (the actuator pins its mass), and a mode turned
  overdamped no longer rings. Only the ring while the loop is linear counts (`_linear_ring`): up to where the
  actuator first saturates (a loop growing to its limit), or, a hard tap pinning it at once, from where it lets go.
- `response_measurement(live, out)`: with `SINE` or `FLOOR`, the response at mass `out` over the input (the force,
  or the floor's motion) at the drive, as the recorder measures (`recorder.measure`): a receptance, or a
  transmissibility; `steady` once it's settled.
- `free_body(live)`: the forces on the actuator's mass now: its springs, its dampers, the absorber's, the
  disturbance's, the actuator's.

The record (`columns`) keeps every mass's x, the absorber's, the actuator's force, the disturbance (the force, or
the floor's motion) and the drive's phase.

Working on it: Qt-free (the package's docstring); `tests/test_live_control.py` checks the steps against the closed
loop's exact response, each point against `core/active_control` (the ζ landed against the poles, the dwell against
the exact receptance and transmissibility), saturation's limit cycle, and the live changes' rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import foh
from ..core.active_control import POSITION, VELOCITY, Controller, Loop, Tmd, closed_loop, frf, loop, tmd_for
from ..core.model import ChainSystem, change_masses
from ..core.stepping import StepClock
from .free_body import ArrowScale, FreeBody, arrow
from .live_run import TWO_PI, LiveRun, SineDrive
from .record import SampleBuffer
from .recorder import Measurement, measure

TAP, SINE, FLOOR = "tap", "sine", "floor"
STEPS_PER_PERIOD = 40  # of the fastest mode or the drive
LONGEST_STEP = 1.0 / 128.0  # s
MAX_STEPS = 100_000  # in one `advance`
RING_PERIODS = 6.0  # of mode 1: how long a ring `damping_point` waits for
RING_FLOOR = 1e-3  # of its start: a ring that has died away to this is long enough
RING_POINTS = 400  # the ring resampled to at most this many points for the pencil
RING_LEAST = 48  # samples: a shorter ring isn't measured
RING_ORDER = 24  # the most exponentials the ring is split into
RING_RANK = 1e-8  # singular values below this share of the largest are rounding (the run has no noise)
RING_TRACE = 1e-4  # a pole carrying less of the ring than this share of the largest is dropped
SPLIT = (
    1e-6  # of |λ|: a pole with less imaginary part is real (the lags' double pole: an eigensolver may split it by ~√ε)
)


@dataclass(frozen=True)
class Control:
    """The loop as the reader sets it: 0-based masses, the gain (N·s/m, or N/m for `POSITION`), each lag's time
    constant (s), the actuator's limit (N; inf: none), and whether the loop is on."""

    sensor: int = 3
    actuator: int = 3
    gain: float = 20.0
    lag: float = 0.0
    law: str = VELOCITY
    limit: float = math.inf
    on: bool = True

    def controller(self) -> Controller:
        return Controller(self.sensor, self.actuator, self.gain, self.lag, self.law)


@dataclass(frozen=True)
class Disturbance:
    """What disturbs the chain: a tap's impulse (N·s), a sine's force (N) on `mass` (0-based), or the floor's motion
    (m), at `freq` Hz."""

    kind: str = TAP
    mass: int = 3
    freq: float = 1.0
    force: float = 1.0
    floor: float = 0.001
    impulse: float = 0.05


@dataclass(frozen=True)
class Key:
    """The system a point is measured on: the chain, the loop but its gain, the absorber and the disturbance's kind
    (a damping point against the gain keeps the gain out of it; a response point puts it back)."""

    system: tuple[tuple[float, ...], ...]
    control: Control
    absorber: float | None
    kind: str


@dataclass
class _Parts:
    """A state split into what carries over between layouts."""

    x: np.ndarray
    v: np.ndarray
    absorber: tuple[float, float] | None  # its x, v
    lags: np.ndarray | None  # u₁, u₂


class LiveControl(LiveRun):
    """The run (see the module)."""

    def __init__(
        self,
        system: ChainSystem,
        control: Control | None = None,
        disturbance: Disturbance | None = None,
        absorber: float | None = None,
        capacity: int = 200_000,
    ) -> None:
        self.system = ChainSystem(system.masses, system.stiffness, system.damping)
        self.control = self._fit_control(control or Control())
        self.disturbance = self._fit_disturbance(disturbance or Disturbance())
        self.ratio = absorber
        self.tmd: Tmd | None = None
        self.capacity = capacity
        self.clock = StepClock()
        self.edits: list[float] = []
        self._cache = foh.MapCache[tuple[np.ndarray, np.ndarray, np.ndarray]]()
        self.reset()

    # ------------------------------------------------------------- the model
    @property
    def n(self) -> int:
        return self.system.n

    def _clamp(self, i: int) -> int:
        return min(max(int(i), 0), self.n - 1)

    def _fit_control(self, c: Control) -> Control:
        law = c.law if c.law in (VELOCITY, POSITION) else VELOCITY
        return replace(
            c,
            sensor=self._clamp(c.sensor),
            actuator=self._clamp(c.actuator),
            gain=max(float(c.gain), 0.0),
            lag=max(float(c.lag), 0.0),
            law=law,
            limit=max(float(c.limit), 0.0),
        )

    def _fit_disturbance(self, d: Disturbance) -> Disturbance:
        kind = d.kind if d.kind in (TAP, SINE, FLOOR) else TAP
        return replace(d, kind=kind, mass=self._clamp(d.mass), freq=max(float(d.freq), 1e-3))

    def _hang(self) -> None:
        self.tmd = None if self.ratio is None else tmd_for(self.system, self.control.actuator, self.ratio)

    def _build(self) -> None:
        """The loop's matrices, the disturbance's column, and the step."""
        lp = loop(self.system, self.control.controller(), self.tmd)
        self.lp: Loop = lp
        d = self.disturbance
        self.d = lp.B[:, 0 if d.kind == FLOOR else d.mass]
        fastest = d.freq if d.kind != TAP else 0.0
        for A in (lp.A, lp.closed):
            lam = np.linalg.eigvals(A)
            lam = lam[lam.imag > SPLIT * np.abs(lam)]
            if lam.size:
                fastest = max(fastest, float(np.abs(lam).max()) / TWO_PI)
        h = min(LONGEST_STEP, 1.0 / (STEPS_PER_PERIOD * max(fastest, 1e-3)))
        self.h = 2.0 ** math.floor(math.log2(h))

    def _update(self, closed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The FOH update on (w, u): the loop closed (u then unused) or open (u the actuator's push)."""
        A = self.lp.closed if closed else self.lp.A
        B = np.column_stack([self.d, self.lp.b])
        key = (A.tobytes(), B.tobytes(), self.h)
        return self._cache.get(key, lambda: foh.foh_discretize(A, B, self.h))

    def _split(self) -> _Parts:
        n, z = self.n, self.z
        m = n + (1 if self.tmd is not None else 0)
        return _Parts(
            z[:n].copy(),
            z[m : m + n].copy(),
            (float(z[n]), float(z[m + n])) if self.tmd is not None else None,
            z[2 * m :].copy() if z.size > 2 * m else None,
        )

    def _join(self, p: _Parts) -> np.ndarray:
        """`p` in the layout `_build` made, an absorber hung moving with its mass, lags added at zero."""
        n = self.n
        hung = self.tmd is not None
        m = n + (1 if hung else 0)
        z = np.zeros(self.lp.A.shape[0])
        z[:n], z[m : m + n] = p.x, p.v
        if hung:
            assert self.tmd is not None, "hung"
            j = self.tmd[0]
            z[n], z[m + n] = p.absorber if p.absorber is not None else (p.x[j], p.v[j])
        if z.size > 2 * m and p.lags is not None:
            z[2 * m :] = p.lags
        return z

    def _changed(self, parts: _Parts) -> None:
        self._build()
        self.z = self._join(parts)
        self._saturated = 0.0
        self.mark_change()

    # ------------------------------------------------------------- the reader's
    def reset(self) -> None:
        """Back to t = 0 at rest, the chain and the loop as they are."""
        self.t = 0.0
        self.dropped = 0.0
        self.clock.reset()
        self.changed_at = 0.0
        self.edits.clear()
        self._hang()
        self._build()
        self.z = np.zeros(self.lp.A.shape[0])
        self.sine = SineDrive()
        self._w = 0.0  # the disturbance's input at the last step
        self._u = 0.0  # the actuator's force at the last step
        self._saturated = 0.0  # 0: linear; ±1: pushing its limit that way
        self.tapped = False  # a tap since the last change
        self.record = SampleBuffer(self.n + 4, self.capacity)

    def set_system(self, system: ChainSystem) -> None:
        """The chain changed as it runs: its masses by `change_masses`' rule (momentum kept), the stretch kept."""
        if system.n != self.n:
            raise ValueError("another size of chain is a new run")
        if (
            np.array_equal(system.masses, self.system.masses)
            and np.array_equal(system.stiffness, self.system.stiffness)
            and np.array_equal(system.damping, self.system.damping)
        ):
            return
        parts = self._split()
        parts.v = change_masses(self.system.masses, system.masses, parts.v).rates
        self.system = ChainSystem(system.masses, system.stiffness, system.damping)
        self._changed(parts)

    def set_control(self, control: Control) -> None:
        control = self._fit_control(control)
        if control == self.control:
            return
        parts = self._split()
        self.control = control
        self._changed(parts)

    def set_disturbance(self, disturbance: Disturbance) -> None:
        d = self._fit_disturbance(disturbance)
        if d == self.disturbance:
            return
        parts = self._split()
        self.disturbance = d
        self._w = 0.0 if d.kind == TAP else self._w
        self._changed(parts)

    def set_absorber(self, ratio: float | None) -> None:
        """Hang an absorber of mass ratio `ratio` on the actuator's mass (moving with it), or take it off (None)."""
        if ratio == self.ratio:
            return
        parts = self._split()
        parts.absorber = None
        self.ratio = ratio
        self._hang()
        self._changed(parts)

    def tap(self, mass: int | None = None) -> None:
        """A hammer's blow on `mass` (the disturbance's, by default): its speed jumps by J/m."""
        j = self.disturbance.mass if mass is None else self._clamp(mass)
        parts = self._split()
        parts.v[j] += self.disturbance.impulse / float(self.system.masses[j])
        self.z = self._join(parts)
        self.mark_change()
        self.tapped = True

    # ------------------------------------------------------------- running
    def step_size(self) -> float:
        return self.h

    def _inputs(self, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The disturbance's input to the chain at each of the next steps, what's recorded of it, and the phase."""
        d = self.disturbance
        if d.kind == TAP:
            zero = np.zeros(steps)
            return zero, zero, np.full(steps, self.sine.phase)
        phase = self.sine.run(self.h, d.freq, steps)
        if d.kind == SINE:
            w = d.force * np.sin(phase)
            return w, w, phase
        y = d.floor * np.sin(phase)
        k1, c1 = float(self.system.stiffness[0]), float(self.system.damping[0])
        return k1 * y + c1 * d.floor * TWO_PI * d.freq * np.cos(phase), y, phase

    def advance(self, duration: float, most: int = MAX_STEPS) -> int:
        """Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
        taken."""
        steps = self.clock.steps(duration, self.h, min(most, MAX_STEPS))
        self.dropped = self.clock.dropped
        if steps == 0:
            return 0
        t = self.t + self.h * np.arange(1, steps + 1)
        w, shown, phase = self._inputs(steps)
        knots = np.concatenate([[self._w], w])
        c = self.control
        k = self.lp.k
        limited = c.on and math.isfinite(c.limit)
        z_out = np.empty((steps, self.z.size))
        u_out = np.empty(steps)
        z, i = self.z, 0
        while i < steps:
            rest = steps - i
            side = self._saturated
            push = side * c.limit if side else 0.0  # (0 × inf is NaN)
            Phi, G0, G1 = self._update(closed=c.on and side == 0.0)
            u_knots = np.full(rest + 1, push)
            zs = foh.run(Phi, G0, G1, np.column_stack([knots[i:], u_knots]), z)[1:]
            asked = zs @ k
            if not c.on:
                applied, end = np.zeros(rest), rest
            elif side == 0.0:
                applied = asked
                over = np.flatnonzero(np.abs(asked) > c.limit) if limited else np.empty(0, dtype=int)
                end = int(over[0]) + 1 if over.size else rest
                if over.size:
                    applied = np.clip(asked, -c.limit, c.limit)
                    self._saturated = float(np.sign(asked[end - 1]))
            else:
                applied = np.full(rest, push)
                back = np.flatnonzero(side * asked <= c.limit)
                end = int(back[0]) + 1 if back.size else rest
                if back.size:
                    applied[end - 1] = asked[end - 1]
                    self._saturated = 0.0
            z_out[i : i + end] = zs[:end]
            u_out[i : i + end] = applied[:end]
            z = zs[end - 1]
            i += end
        n = self.n
        absorber = z_out[:, n] if self.tmd is not None else np.zeros(steps)
        self.record.extend(t, np.column_stack([z_out[:, :n], absorber, u_out, shown, phase]))
        self.z = z.copy()
        self._w = float(w[-1])
        self._u = float(u_out[-1])
        self.t = float(t[-1])
        return steps

    # ------------------------------------------------------------- what it shows
    @property
    def columns(self) -> dict[str, int]:
        n = self.n
        return {"absorber": n, "force": n + 1, "disturbance": n + 2, "phase": n + 3}

    @property
    def x(self) -> np.ndarray:
        return self.z[: self.n]

    @property
    def v(self) -> np.ndarray:
        m = self.n + (1 if self.tmd is not None else 0)
        return self.z[m : m + self.n]

    @property
    def absorber_x(self) -> float | None:
        return float(self.z[self.n]) if self.tmd is not None else None

    @property
    def force(self) -> float:
        """The actuator's push now (N)."""
        return self._u

    def floor(self) -> tuple[float, float]:
        """The floor's y and ẏ now (zero but with `FLOOR`)."""
        d = self.disturbance
        if d.kind != FLOOR:
            return 0.0, 0.0
        phase = self.sine.phase
        return d.floor * math.sin(phase), d.floor * TWO_PI * d.freq * math.cos(phase)

    @property
    def saturated(self) -> bool:
        return self._saturated != 0.0

    def key(self, with_gain: bool = False) -> Key:
        c = self.control if with_gain else replace(self.control, gain=0.0)
        s = self.system
        system = tuple(tuple(float(v) for v in a) for a in (s.masses, s.stiffness, s.damping))
        return Key(system, c, self.ratio, self.disturbance.kind)

    def stable(self) -> bool:
        """Whether the closed loop (linear: no limit) is stable."""
        A = self.lp.closed if self.control.on else self.lp.A
        return bool(np.linalg.eigvals(A).real.max() < 0)


# ------------------------------------------------------------------ what's measured


@dataclass(frozen=True)
class DampingPoint:
    """A tap's ring at this gain: each oscillating pole's frequency (Hz) and ζ (negative: growing), by frequency."""

    gain: float
    freq_hz: tuple[float, ...]
    zeta: tuple[float, ...]
    key: Key


def _linear_ring(live: LiveControl) -> tuple[np.ndarray, np.ndarray, str]:
    """The tap's ring while the loop was linear, and how it stands: "free" (the actuator never reached its limit),
    "grown" (it rang until the actuator reached its limit: the stretch before), "pinned" (it pushes its limit now)
    or "let go" (pinned at first, by a hard tap: the stretch since it last let go)."""
    t, y = live.since_change()
    c = live.control
    if not (c.on and math.isfinite(c.limit)) or t.size == 0:
        return t, y, "free"
    pinned = np.flatnonzero(np.abs(y[:, live.columns["force"]]) >= c.limit * (1 - 1e-12))
    if pinned.size == 0:
        return t, y, "free"
    if pinned[0] >= RING_LEAST:
        return t[: pinned[0]], y[: pinned[0]], "grown"
    return t[pinned[-1] + 1 :], y[pinned[-1] + 1 :], "pinned" if live.saturated else "let go"


def ring_ready(live: LiveControl) -> bool:
    """Whether the ring since the tap is long enough to measure: `RING_PERIODS` of mode 1 or died away while the
    loop was linear, or (a loop that's unstable) grown to the actuator's limit."""
    if not live.tapped or live.disturbance.kind != TAP:
        return False
    t, y, state = _linear_ring(live)
    if state == "grown":
        return True
    if state == "pinned" or t.size < 2:
        return False
    f1 = float(live.system.modes("Hz")[0][0])
    if t[-1] - t[0] >= RING_PERIODS / max(f1, 1e-3):
        return True
    if t.size < 64:
        return False
    x = y[:, : live.n]
    start = float(np.abs(x[: t.size // 8]).max())
    return start > 0 and float(np.abs(x[-t.size // 8 :]).max()) < RING_FLOOR * start


def ring_poles(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The poles s (1/s) in the upper half plane of the damped exponentials that make up every column of y (a free
    ring, evenly sampled at t): the matrix pencil (Hua and Sarkar) on the columns' Hankel matrices stacked, so a
    pole any mass shows is found; those carrying under `RING_TRACE` of the largest amplitude dropped. By size."""
    every = max(1, t.size // RING_POINTS)
    y = y[::every]
    dt = float(t[every] - t[0])
    count = y.shape[0]
    window = count // 2
    H = np.vstack([np.lib.stride_tricks.sliding_window_view(y[:, j], window + 1) for j in range(y.shape[1])])
    _, sv, Vh = np.linalg.svd(H, full_matrices=False)
    rank = min(RING_ORDER, int(np.count_nonzero(sv > RING_RANK * sv[0])))
    if rank == 0:
        return np.empty(0, dtype=complex)
    V = Vh[:rank]
    lam = np.linalg.eigvals(V[:, 1:] @ np.linalg.pinv(V[:, :-1]))
    lam = lam[np.abs(lam) > 1e-12]
    amps, *_ = np.linalg.lstsq(lam[None, :] ** np.arange(count)[:, None], y.astype(complex), rcond=None)
    size = np.linalg.norm(amps, axis=1)
    s = np.log(lam) / dt
    keep = (s.imag > 1e-6) & (size > RING_TRACE * size.max())
    s = s[keep]
    return s[np.argsort(np.abs(s))]


def damping_point(live: LiveControl) -> DampingPoint | None:
    """The tap's ring as its poles (see the module), or None: no tap since the last change, not `TAP`, or too short
    a ring."""
    if not live.tapped or live.disturbance.kind != TAP:
        return None
    t, y, state = _linear_ring(live)
    if state == "pinned" or t.size < RING_LEAST:
        return None
    s = ring_poles(t, y[:, : live.n])
    return DampingPoint(
        live.control.gain,
        tuple(float(abs(p)) / TWO_PI for p in s),
        tuple(float(-p.real / abs(p)) for p in s),
        live.key(),
    )


def response_measurement(live: LiveControl, out: int) -> Measurement | None:
    """The response at mass `out` (0-based) over the input at the drive: X/F (m/N) with `SINE`, X/Y with `FLOOR`;
    None with `TAP` or too little run since the last change."""
    d = live.disturbance
    if d.kind == TAP:
        return None
    t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
    return measure(t, y[:, min(max(out, 0), live.n - 1)], y[:, live.columns["disturbance"]], d.freq, live.changed_at)


def steady_response(
    system: ChainSystem, ctrl: Controller | None, tmd: Tmd | None, disturbance: Disturbance, out: int, f: np.ndarray
) -> np.ndarray:
    """The exact steady response at mass `out` over the input at frequencies f (Hz), the loop linear (no limit; None:
    no loop): the receptance with `SINE` (or `TAP`), the transmissibility with `FLOOR` (the first mass's receptance
    times the first spring and damper's k₁ + iωc₁)."""
    A, B, Cx = closed_loop(system, ctrl, tmd)
    out = min(max(out, 0), system.n - 1)
    if disturbance.kind == FLOOR:
        k1, c1 = float(system.stiffness[0]), float(system.damping[0])
        return frf(A, B, Cx, out, 0, f) * (k1 + 1j * TWO_PI * np.asarray(f) * c1)
    return frf(A, B, Cx, out, disturbance.mass, f)


def free_body(live: LiveControl, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the actuator's mass now: the springs and dampers either side, the absorber's, the
    disturbance's where it acts, and the actuator's push; the net is m ẍ."""
    s, j, n = live.system, live.control.actuator, live.n
    x, v = live.x, live.v
    k, c = s.stiffness, s.damping
    below_x, below_v = (x[j - 1], v[j - 1]) if j > 0 else live.floor()
    spring = -k[j] * (x[j] - below_x)
    damper = -c[j] * (v[j] - below_v)
    if j + 1 < n:
        spring += k[j + 1] * (x[j + 1] - x[j])
        damper += c[j + 1] * (v[j + 1] - v[j])
    arrows = [
        arrow("springs", "k", float(spring), "energy.potential"),
        arrow("dampers", "c", float(damper), "energy.dissipated"),
    ]
    if live.tmd is not None and live.tmd[0] == j:
        _, _, kt, ct = live.tmd
        m = n + 1
        xa, va = float(live.z[n]), float(live.z[m + n])
        arrows.append(arrow("absorber", "TMD", kt * (xa - x[j]) + ct * (va - v[j]), "energy.stored"))
    d = live.disturbance
    if d.kind == SINE and d.mass == j:
        arrows.append(arrow("disturbance", "F", live.disturbance.force * math.sin(live.sine.phase), "energy.added"))
    arrows.append(arrow("actuator", "u", live.force, "force"))
    total = math.fsum(a.value for a in arrows)
    net = arrow("net", "mẍ", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    sc = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, sc)
