"""Active control's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `ControlState` (its trials, `practice_state()` and `load_setup` all use one): the chain
(empty, the one the page follows), the loop (the sensor's and the actuator's masses, what's fed back, the gain, the
lags, the actuator's limit, on or off), the disturbance (a tap, a sine force on a mass, the floor; the drive's
frequency), the absorber, the response watched, the run's speed and the tab. `resolve` turns its relative settings
(the last mass, mode 1's frequency) into the chain's.

The chain runs live with its loop (`live_control.LiveControl`). Each panel has a function here:

- `chain_picture(live, at)`: the chain now (or scrubbed back), the actuator's push on its mass, the sensor, the
  floor.
- `free_body(live, scale)`: the forces on the actuator's mass now (`live_control.free_body`).
- `trace(live)`: the watched mass's and the sensor's displacements and the actuator's push, the last `TRACE_S` s.
- `damping_view(live, landed)`: each tap's poles landed against the gain, and once one is, each mode's exact ζ
  against the gain beside them.
- `locus_view(live, trail)`: the closed loop's poles at the gain set, the gains visited since the last change
  (the locus the reader draws by changing it), and the whole locus.
- `response_view(live, recorder, out)`: the dwells' points of the receptance (or the transmissibility) and, once
  one has landed, the exact curves: no control, the loop, the absorber.
- `readout(live)`: what the loop does: collocated or not, stable or not, pushing its limit.

Working on it: Qt-free (the package's docstring); `tests/test_control_view.py` checks the panels and the trials'
claims, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.active_control import POSITION, VELOCITY, closed_loop, oscillating_poles, poles, root_locus, tracked_damping
from ..core.model import ChainSystem
from ..core.practice import Prediction
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody
from .live_control import (
    FLOOR,
    SINE,
    TAP,
    Control,
    DampingPoint,
    Disturbance,
    LiveControl,
    steady_response,
)
from .live_control import free_body as _free_body
from .plot import Curve
from .recorder import Recorder
from .text import fmt
from .text import number as sig

TAB_DAMPING, TAB_LOCUS, TAB_RESPONSE, TAB_THEORY = range(4)
LAWS = (VELOCITY, POSITION)
KINDS = (TAP, SINE, FLOOR)
SPEEDS = (0.1, 0.3, 1.0, 3.0, 10.0)
TRACE_S = 8.0  # s of the run the traces show
COLORS = 8  # the themes' mode and mass colors
FORCE = 1.0  # N, a sine's amplitude
FLOOR_MOTION = 0.001  # m, the floor's
IMPULSE = 0.05  # N·s, a tap's
LOCUS_GAINS = np.concatenate([[0.0], np.geomspace(0.05, 2000.0, 160)])  # N·s/m (× POSITION_SCALE for N/m)
POSITION_SCALE = 20.0  # a position gain's range over a velocity gain's (N/m over N·s/m: ~ω of the modes)
SWEEP_POINTS = 18


@dataclass(frozen=True)
class ControlState(ChainFields):
    name: str
    note: str
    sensor: int = -1  # the sensor's mass, from 0 (negative: from the last)
    actuator: int = -1  # the actuator's
    law: str = VELOCITY
    gain: float = 20.0  # N·s/m (N/m for POSITION)
    lag_ms: float = 0.0  # each lag's time constant
    limit: float = 0.0  # N, the actuator's most; 0: no limit
    on: bool = True
    kind: str = TAP
    mass: int = -1  # where a tap and the sine land, from 0 (negative: from the last)
    hz: float | None = None  # the drive's frequency; None: mode 1's
    absorber: bool = False
    ratio: float = 0.05  # the absorber's mass, of mode 1's modal mass at the actuator's mass
    out: int = -1  # the response watched, from 0 (negative: from the last)
    speed: float = 1.0
    tab: int = TAB_DAMPING
    predict: Prediction | None = None  # asked before it runs, once the reader has played (Things to try)


def _index(i: int, n: int) -> int:
    return int(i) % n if i < 0 else min(int(i), n - 1)


def resolve(s: ControlState, system: ChainSystem) -> ControlState:
    """The state on `system`: the masses counted from 0, the frequency in Hz, the law and kind known ones."""
    n = system.n
    hz = s.hz if s.hz is not None else round(float(system.modes()[0][0]), 3)
    return replace(
        s,
        sensor=_index(s.sensor, n),
        actuator=_index(s.actuator, n),
        mass=_index(s.mass, n),
        out=_index(s.out, n),
        law=s.law if s.law in LAWS else VELOCITY,
        kind=s.kind if s.kind in KINDS else TAP,
        gain=max(float(s.gain), 0.0),
        lag_ms=max(float(s.lag_ms), 0.0),
        limit=max(float(s.limit), 0.0),
        hz=float(hz),
    )


# ------------------------------------------------------------- the run
def control(s: ControlState) -> Control:
    return Control(s.sensor, s.actuator, s.gain, s.lag_ms / 1000.0, s.law, s.limit if s.limit > 0 else math.inf, s.on)


def disturbance(s: ControlState) -> Disturbance:
    assert s.hz is not None, "resolved"
    return Disturbance(s.kind, s.mass, s.hz, FORCE, FLOOR_MOTION, IMPULSE)


def live(s: ControlState, system: ChainSystem) -> LiveControl:
    """The run for a resolved state, at rest."""
    return LiveControl(system, control(s), disturbance(s), s.ratio if s.absorber else None)


def configure(run: LiveControl, s: ControlState) -> None:
    """The run set as `s` (resolved) says, as it runs: each part changed (and marked) only if it differs."""
    run.set_control(control(s))
    run.set_disturbance(disturbance(s))
    run.set_absorber(s.ratio if s.absorber else None)


def gain_unit(law: str) -> str:
    return "N/m" if law == POSITION else "N·s/m"


def gains(law: str) -> np.ndarray:
    """The gains the locus and the exact damping are worked out over."""
    return LOCUS_GAINS * (POSITION_SCALE if law == POSITION else 1.0)


def info(live: LiveControl) -> str:
    """The chain's modes, and whether the loop is collocated."""
    hz = live.system.modes()[0]
    c = live.control
    where = (
        f"Collocated at m{c.sensor + 1}."
        if c.sensor == c.actuator
        else f"Measured at m{c.sensor + 1}, pushed at m{c.actuator + 1}: not collocated."
    )
    return "Modes at " + ", ".join(sig(float(f), 4) for f in hz) + f" Hz. {where}"


# ------------------------------------------------------------- the chain and its forces
@dataclass(frozen=True)
class ChainPicture:
    """The chain drawn now: each mass's displacement (m), the actuator's push (N) on mass `actuator`, its scale, the
    peak, the sensor's mass, the floor's displacement (m), the absorber's (m; None if none hangs), and whether the
    actuator is pushing its limit."""

    x: np.ndarray
    force: float
    force_scale: float
    peak: float
    actuator: int
    sensor: int
    floor: float
    absorber: float | None
    saturated: bool


def chain_picture(live: LiveControl, at: float | None = None) -> ChainPicture:
    """The chain now, or as the record has it at `at` (scrubbed back)."""
    n = live.n
    cols = live.columns
    _, recent = live.record.window(2.0)
    shown = list(range(n)) + ([cols["absorber"]] if live.tmd is not None else [])  # the absorber swings most
    if live.disturbance.kind == FLOOR:
        shown.append(cols["disturbance"])  # the floor too: the wall moves with it
    peak = float(np.max(np.abs(recent[:, shown]))) if recent.size else 0.0
    pushes = float(np.max(np.abs(recent[:, cols["force"]]))) if recent.size else 0.0
    c = live.control
    scale = 1.2 * (c.limit if math.isfinite(c.limit) and c.limit > 0 else max(pushes, 1e-9))
    x, f, floor, absorber = live.x.copy(), live.force, live.floor()[0], live.absorber_x
    if at is not None and live.record.size:
        times = live.record.t[: live.record.size]
        row = live.record.y[min(int(np.searchsorted(times, at)), live.record.size - 1)]
        x, f = row[:n].copy(), float(row[cols["force"]])
        floor = float(row[cols["disturbance"]]) if live.disturbance.kind == FLOOR else 0.0
        absorber = float(row[cols["absorber"]]) if live.tmd is not None else None
    return ChainPicture(x, f, scale, peak, c.actuator, c.sensor, floor, absorber, live.saturated)


def free_body(live: LiveControl, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the actuator's mass now."""
    return _free_body(live, scale)


@dataclass(frozen=True)
class TraceView:
    watched: Curve  # the watched mass's displacement (m)
    sensor: Curve  # the sensor's mass's (m), empty when it's the watched one
    force: Curve  # the actuator's push (N)
    limit: float  # N; inf: none
    span: tuple[float, float]
    marks: tuple[float, ...]
    top: float  # m: the largest displacement shown
    force_top: float  # N: the largest push shown


def trace(live: LiveControl, out: int) -> TraceView:
    n = live.n
    i = min(max(out, 0), n - 1)
    s = live.control.sensor
    t, y = live.record.window(TRACE_S)
    end = max(live.t, TRACE_S)
    span = (end - TRACE_S, end)
    if not t.size:
        empty = Curve.empty()
        return TraceView(empty, empty, empty, live.control.limit, span, (), 0.0, 0.0)
    force = y[:, live.columns["force"]]
    return TraceView(
        Curve(t, y[:, i]),
        Curve(t, y[:, s]) if s != i else Curve.empty(),
        Curve(t, force),
        live.control.limit,
        span,
        tuple(e for e in live.edits if e >= span[0]),
        float(np.max(np.abs(y[:, [i, s]]))),
        float(np.max(np.abs(force))),
    )


# ------------------------------------------------------------- the Damping tab
class Landed:
    """The taps' points so far: a point replacing one on the same system at the same gain."""

    def __init__(self) -> None:
        self.points: list[DampingPoint] = []

    def land(self, point: DampingPoint) -> None:
        self.points = [p for p in self.points if not (p.key == point.key and p.gain == point.gain)]
        self.points.append(point)

    def clear(self) -> None:
        self.points = []


@dataclass(frozen=True)
class DampingView:
    """The points landed on this system (ζ in % against the gain) and on earlier ones, each mode's exact ζ against
    the gain once a point has landed (NaN where it no longer oscillates), the gain set, the ζ range, a note."""

    now: Curve
    earlier: Curve
    exact: tuple[Curve, ...]
    gain: float
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    unit: str
    note: str


def damping_view(live: LiveControl, landed: Landed) -> DampingView:
    c = live.control
    grid = gains(c.law)[1:]
    key = live.key()
    mine = [p for p in landed.points if p.key == key]
    # earlier systems' points under the same law only: another law's gain is in other units (#950 A11)
    others = [p for p in landed.points if p.key != key and p.key.control.law == c.law]

    def dots(points: list[DampingPoint]) -> Curve:
        g = [max(p.gain, grid[0]) for p in points for _ in p.zeta]
        z = [100 * z for p in points for z in p.zeta]
        return Curve(np.array(g, dtype=float), np.array(z, dtype=float))

    exact: tuple[Curve, ...] = ()
    if mine:
        z = tracked_damping(live.system, replace(c.controller(), gain=0.0), grid)
        exact = tuple(Curve(grid, 100 * z[:, r]) for r in range(z.shape[1]))
    shown = [v for v in (*dots(mine).y, *(v for e in exact for v in e.y)) if np.isfinite(v)]
    low = min([-5.0, *shown])
    high = min(105.0, max([10.0, *shown]) + 5.0)
    unit = gain_unit(c.law)
    if not c.on:
        note = "The loop is off: switch it on to see what the gain does."
    elif live.disturbance.kind != TAP:
        note = "Choose Tap as the disturbance, then tap the chain: its ring lands each mode's ζ here."
    elif not mine:
        note = "Tap the chain (click a mass, or Tap): once it has rung, its modes' ζ land here at this gain."
    else:
        note = (
            f"{len(mine)} gain{'s' if len(mine) != 1 else ''} measured. Each dot is a pole the ring had; the lines are "
            "each mode's exact ζ (a line that ends has stopped oscillating: overdamped)."
        )
    return DampingView(
        dots(mine),
        dots(others),
        exact,
        max(c.gain, float(grid[0])),
        (float(grid[0]), float(grid[-1])),
        (low, high),
        unit,
        note,
    )


# ------------------------------------------------------------- the Root locus tab
@dataclass(frozen=True)
class LocusView:
    """In the plane of Re λ (1/s) and Im λ/2π (Hz): the open loop's poles, the closed loop's at the gain set, the
    gains visited since the last change (the trail the reader draws), and the whole locus with each point's gain
    (for a pole dragged along it); `whole` whether to draw the locus, `stable` whether the loop is."""

    open: Curve
    now: Curve
    trail: Curve
    path: Curve
    path_gains: np.ndarray
    whole: bool
    stable: bool
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    note: str


def _plane(lam: np.ndarray) -> Curve:
    return Curve(lam.real.astype(float), (lam.imag / (2 * math.pi)).astype(float))


def locus_view(live: LiveControl, trail: tuple[float, ...], whole: bool) -> LocusView:
    c = live.control
    ctrl = c.controller()
    path, path_gains = root_locus(live.system, ctrl, gains(c.law))
    lam0 = poles(closed_loop(live.system, None)[0])
    now = poles(closed_loop(live.system, ctrl)[0]) if c.on else lam0
    visited = [poles(closed_loop(live.system, replace(ctrl, gain=float(g)))[0]) for g in trail]
    tr = np.concatenate(visited) if visited else np.empty(0, dtype=complex)
    stable = bool(now.real.max() < 0) if now.size else True
    fmax = 1.3 * float(live.system.modes()[0][-1])
    w = 2 * math.pi * fmax
    reals = path.real[np.abs(path.real) < 5 * w]
    x_range = (max(float(reals.min()), -1.2 * w), max(float(reals.max()), 1.0) * 1.1)
    if not c.on:
        note = "The loop is off: the poles are the chain's own."
    elif stable:
        note = "Every pole is left of Re λ = 0: stable. Change the gain to draw its path; drag a pole along it."
    else:
        note = "A pole is right of Re λ = 0: unstable. It grows until the actuator pushes its limit."
    return LocusView(
        _plane(lam0), _plane(now), _plane(tr), _plane(path), path_gains, whole, stable, x_range, (0.0, fmax), note
    )


# ------------------------------------------------------------- the Response tab
@dataclass(frozen=True)
class ResponseView:
    """The dwells' points on this system (|X/F| or |X/Y| against Hz) and on earlier ones, the exact curves once a
    point has landed (named), the drive's frequency, the axis label and units, a note."""

    now: Curve
    earlier: Curve
    exact: tuple[tuple[Curve, str], ...]
    hz: float
    x_range: tuple[float, float]
    label: str
    units: str | None
    note: str


def response_key(live: LiveControl, out: int) -> tuple:
    return (live.key(with_gain=True), out)


def frequency_range(live: LiveControl) -> tuple[float, float]:
    """The modes' span, and with the floor shaking well past the last, where isolation is."""
    hz = live.system.modes()[0]
    return (0.4 * float(hz[0]), (6.0 if live.disturbance.kind == FLOOR else 1.6) * float(hz[-1]))


def sweep_frequencies(live: LiveControl) -> tuple[float, ...]:
    """A stepped sweep over the modes, each mode's frequency among them."""
    lo, hi = frequency_range(live)
    f = np.concatenate([np.geomspace(lo, hi, SWEEP_POINTS - live.n), live.system.modes()[0]])
    return tuple(float(v) for v in np.unique(np.round(f, 3)))


def response_view(live: LiveControl, recorder: Recorder, out: int) -> ResponseView:
    key = response_key(live, out)
    floor = live.disturbance.kind == FLOOR

    def dots(points) -> Curve:
        return Curve(
            np.array([p.freq_hz for p in points], dtype=float), np.array([abs(p.response) for p in points], dtype=float)
        )

    mine = recorder.current(key)
    lo, hi = frequency_range(live)
    shown = [float(live.disturbance.freq), *(p.freq_hz for p in recorder.points)]
    lo, hi = min(lo, min(shown) / 1.3), max(hi, max(shown) * 1.3)  # the drive and every point in view
    exact: tuple[tuple[Curve, str], ...] = ()
    if mine:
        f = np.geomspace(lo, hi, 800)
        d = live.disturbance
        curves = [(Curve(f, np.abs(steady_response(live.system, None, None, d, out, f))), "no control")]
        if live.control.on:
            ctrl = live.control.controller()
            curves.append((Curve(f, np.abs(steady_response(live.system, ctrl, None, d, out, f))), "the loop"))
        if live.tmd is not None:
            curves.append((Curve(f, np.abs(steady_response(live.system, None, live.tmd, d, out, f))), "the absorber"))
        exact = tuple(curves)
    if live.disturbance.kind == TAP:
        note = "Choose a sine force or the floor as the disturbance, then dwell or sweep to land points."
    elif not mine:
        note = "Dwell at a frequency until the swing settles (a point lands), or Sweep."
    else:
        note = f"{len(mine)} point{'s' if len(mine) != 1 else ''} on this setup. The lines are the exact responses."
    return ResponseView(
        dots(mine),
        dots(recorder.earlier(key)),
        exact,
        float(live.disturbance.freq),
        (lo, hi),
        f"|X{out + 1}/Y| (transmissibility)" if floor else f"|X{out + 1}/F| (receptance)",
        None if floor else "m/N",
        note,
    )


# ------------------------------------------------------------- the readout
def readout(live: LiveControl) -> str:
    """What the loop does now."""
    c = live.control
    if not c.on:
        return f"The loop is off: the actuator pushes nothing. {info(live)}"
    A = closed_loop(live.system, c.controller(), live.tmd)[0]
    found = oscillating_poles(A)
    stable = live.stable()
    least = min((p for p in found), key=lambda p: p.zeta, default=None)
    text = info(live) + " "
    if not stable:
        text += "The closed loop is unstable"
        text += (
            ": it grows until the actuator pushes its limit, then holds a limit cycle."
            if math.isfinite(c.limit)
            else ": with no limit on the actuator it grows without end."
        )
    elif least is not None:
        text += f"Least damped: {sig(least.freq_hz, 3)} Hz at ζ = {sig(100 * least.zeta, 3)} %."
    if live.saturated:
        text += f" The actuator is pushing its limit, {fmt(c.limit, 'N')}: the loop is open while it does."
    return text
