"""Self-excited vibration's view model (#478): what the page draws and prints, from its state and its live run
(`native/app/src/self_page.rs` binds it; the run is `live_self.LiveSelf`).

The page's state is a `SelfTrial` (its trials, its problems' setups and Defaults share it): the body (a block on a
belt, a square section in wind, a cylinder in a current, a wing section), the speed that feeds it (the belt's, the
wind's, the current's, the airspeed), its mass, spring and damper (each body's own until set: `None` is the
body's default), the belt's friction, the section's and the cylinder's size, the wing's center of mass, the theory
shown or not, and the tab. Each panel has a function from it and the points the run has landed:

- `onset_view`: the **Onset** tab: each tap's ζ against the speed, and its frequency (the wing's two modes both);
  behind *Show the theory* the linearized ζ and frequency (the belt's friction slope, galloping's quasi-steady
  damping, the wing's two modes by `core/self_excited.Flutter`).
- `amplitude_view`: the **Amplitude** tab: each steady swing against the speed (the cylinder's against the
  reduced velocity), and its frequency over the body's own; behind *Show the theory* the onset (and galloping's
  averaged swings, stable and not; the cylinder's Strouhal line).
- `phase_view`: the **Phase plane** tab: the velocity against the displacement since the last change, the belt's
  speed (where a stuck block rides), and what the source fed and the damper took over the last cycle.
- `info`, `readout`, `strip_label`, `speed_label`: the texts.

Working on it: keep it free of Qt (see the package's docstring); `tests/test_self_view.py` checks the panels
against runs of the live model, and every trial's numbers.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np

from ..core.practice import Placement, Prediction
from ..core.self_excited import PARKINSON, Galloping, galloping_branches
from . import live_self as ls
from .free_body import Arrow, FreeBody
from .grips import Grip
from .live_self import BELT, GALLOP, STROUHAL, VIV, WING, AmplitudePoint, OnsetPoint
from .plot import Curve
from .text import fmt
from .text import number as sig

TAB_ONSET, TAB_AMPLITUDE, TAB_PHASE = range(3)
BODIES = ls.BODIES
BODY_NAMES = ("A block on a moving belt", "A square section in wind", "A cylinder in a current", "A wing section")
BODY_TABS = {BELT: TAB_ONSET, GALLOP: TAB_ONSET, VIV: TAB_AMPLITUDE, WING: TAB_ONSET}
SPEED_TOP = {BELT: 0.3, GALLOP: 12.0, VIV: 10.0, WING: 30.0}  # the plots' speeds (the cylinder's U_r) at least
THEORY_POINTS = 240
ANGLE_HELD = 0.45  # rad: the force polynomial's reach; galloping's averaged swings past it (a ω_n/U) aren't drawn
ZETA_CLIP = 0.12  # the Onset plot's ζ reaches the theory's this far (past flutter it runs off), and the points
PHASE_PERIODS = 8.0  # the phase plane's path: the last this many natural periods since the change
GRIPS = {
    "mass": Grip("mass", 0.1, 1000.0),
    "stiffness": Grip("stiffness", 1.0, 1e5),
    "damping": Grip("damping", 0.001, 1000.0, zero_below=0.0011),
    "speed": Grip("speed", 0.001, 50.0, zero_below=0.0011),
}
# The Amplitude tab's y, by body: the swing in mm (the block's) or over the body's size.
AMPLITUDE_LABEL = {BELT: "Swing (mm)", GALLOP: "Swing over D", VIV: "Swing over D", WING: "Plunge over b"}
SPEED_LABEL = {
    BELT: "Belt speed V (m/s)",
    GALLOP: "Wind speed U (m/s)",
    VIV: "Reduced velocity U/f<sub>n</sub>D",
    WING: "Airspeed U (m/s)",
}


@dataclass(frozen=True)
class SelfTrial:
    """The page's settings, as a trial sets them (see the module); a trial also lets the body go from `start_mm`
    off rest (a tap if it's small, a pluck if not) and runs, or just runs (the cylinder: its wake needs no tap)."""

    name: str
    note: str
    body: str = BELT
    speed: float | None = None  # m/s; None: the body's default
    mass: float | None = None  # kg (a section's per meter)
    stiffness: float | None = None  # N/m (the wing's plunge spring)
    damping: float | None = None  # N·s/m
    static: float = 0.4  # the belt's μ_s
    kinetic: float = 0.25  # μ_k
    side: float = 0.1  # m: the square section's D
    diameter: float = 0.05  # m: the cylinder's D
    x_cg: float = 0.2  # the wing's center of mass behind its elastic axis, semichords
    start_mm: float = 0.0
    theory: bool = False
    tab: int = TAB_ONSET
    predict: Prediction | Placement | None = None

    def resolved(self) -> SelfTrial:
        """Each `None` as the body's default."""
        d = ls.defaults(self.body)
        return dataclasses.replace(
            self,
            speed=d.speed if self.speed is None else self.speed,
            mass=d.mass if self.mass is None else self.mass,
            stiffness=d.stiffness if self.stiffness is None else self.stiffness,
            damping=d.damping if self.damping is None else self.damping,
        )

    def params(self) -> ls.Params:
        r = self.resolved()
        assert r.speed is not None and r.mass is not None, "resolved"
        assert r.stiffness is not None and r.damping is not None, "resolved"
        return dataclasses.replace(
            ls.defaults(self.body),
            mass=r.mass,
            stiffness=r.stiffness,
            damping=r.damping,
            speed=r.speed,
            static=self.static,
            kinetic=self.kinetic,
            side=self.side,
            diameter=self.diameter,
            x_cg=self.x_cg,
        )


class Landed(ls.Landed):
    """The run's points (`live_self.Landed`), and the last landed of either kind."""

    def __init__(self) -> None:
        super().__init__()
        self.last: OnsetPoint | AmplitudePoint | None = None

    def land_onset(self, point: OnsetPoint) -> None:
        super().land_onset(point)
        self.last = point

    def land_amplitude(self, point: AmplitudePoint) -> None:
        super().land_amplitude(point)
        self.last = point

    def clear(self) -> None:
        super().clear()
        self.last = None


def hz(f: float) -> str:
    """A frequency in Hz, never mHz."""
    return fmt(f, "Hz", smallest="")


def speed_text(p: ls.Params) -> str:
    return f"{sig(p.speed, 3)} m/s"


def percent(z: float) -> str:
    return f"{sig(100 * z, 3)} %"


def info(state: SelfTrial) -> str:
    """The line under the boxes: what runs, without what it will do."""
    p = state.params()
    own = f"ζ = {percent(p.zeta)}"
    if p.body == BELT:
        return (
            f"A {sig(p.mass)} kg block on a spring at {hz(p.natural_hz)} ({own}), riding a belt. Its friction is "
            f"μ<sub>s</sub> = {sig(p.static)} at rest on the belt, falling toward μ<sub>k</sub> = {sig(p.kinetic)} "
            f"as it slides (by half within {sig(1000 * p.stribeck * math.log(2), 2)} mm/s of slip)."
        )
    if p.body == GALLOP:
        return (
            f"A square section {sig(1000 * p.side)} mm across, {sig(p.mass)} kg a meter, on a spring at "
            f"{hz(p.natural_hz)} ({own}), across a wind."
        )
    if p.body == VIV:
        ratio = p.mass / (p.added_mass)
        return (
            f"A cylinder {sig(1000 * p.diameter)} mm across, {sig(p.mass)} kg a meter (mass ratio m* = "
            f"{sig(ratio, 3)}), on a spring at {hz(p.natural_hz)} in still water ({own}), in a current."
        )
    return (
        f"A wing section {sig(2 * p.semichord)} m in chord, {sig(p.mass)} kg a meter: plunge at {hz(p.natural_hz)} "
        f"({own}), pitch at {hz(p.pitch_hz)}, its center of mass {sig(p.x_cg)} semichords behind its elastic axis "
        "(the dot), in an airflow."
    )


def strip_label(state: SelfTrial) -> str:
    return {BELT: "Block's x", GALLOP: "Displacement y", VIV: "Displacement y", WING: "Plunge h"}[state.body]


def speed_label(state: SelfTrial) -> str:
    """The speed box's label."""
    return {BELT: "Belt speed V:", GALLOP: "Wind U:", VIV: "Current U:", WING: "Airspeed U:"}[state.body]


# ------------------------------------------------------------------ the theory, linearized


def belt_zeta(p: ls.Params, speeds: np.ndarray) -> np.ndarray:
    """The block's ζ at each belt speed: (c + dF/dv)/2√(km), the friction's slope a negative damping."""
    belt = p.belt()
    return np.array([dataclasses.replace(belt, speed=float(V)).zeta for V in speeds])


def galloping(p: ls.Params) -> Galloping:
    return Galloping(p.side, p.mass, p.natural_hz, p.zeta, p.speed)


def gallop_zeta(p: ls.Params, speeds: np.ndarray) -> np.ndarray:
    """The section's ζ: its own less the wind's ρUDA₁/(4mω_n)."""
    g = galloping(p)
    return p.zeta - g.rho * speeds * p.side * PARKINSON[0] / (4 * p.mass * g.omega)


def onset_speed(p: ls.Params) -> float:
    """Where rest stops being stable (NaN if it never does): the belt's falling friction and galloping's wind beat
    the damper; the cylinder's wake sheds at f_n (as a reduced velocity, 1/St); the wing flutters."""
    if p.body == BELT:
        b = p.belt()
        drop = b.normal * (b.static - b.kinetic) / b.stribeck
        return b.onset if p.damping < drop else math.nan
    if p.body == GALLOP:
        return galloping(p).onset
    if p.body == VIV:
        return 1.0 / STROUHAL
    return p.flutter().flutter_speed()


def _damped(fn: float, zeta: np.ndarray) -> np.ndarray:
    return fn * np.sqrt(np.clip(1 - zeta**2, 0.0, None))


@functools.lru_cache(maxsize=16)
def _theory_onset(p: ls.Params, top: float) -> tuple[tuple[Curve, ...], tuple[Curve, ...]]:
    speeds = np.linspace(0.0, top, THEORY_POINTS)
    if p.body == WING:
        f, z = p.flutter().modes(speeds)
        return (Curve(speeds, z[:, 0]), Curve(speeds, z[:, 1])), (Curve(speeds, f[:, 0]), Curve(speeds, f[:, 1]))
    zeta = belt_zeta(p, speeds) if p.body == BELT else gallop_zeta(p, speeds)
    return (Curve(speeds, zeta),), (Curve(speeds, _damped(p.natural_hz, zeta)),)


@functools.lru_cache(maxsize=16)
def _branches(p: ls.Params, top: float) -> tuple[tuple[Curve, ...], tuple[Curve, ...]]:
    """Galloping's averaged steady swings over D, (stable, unstable)."""
    speeds = np.linspace(0.05 * top, top, THEORY_POINTS)
    stable: list[Curve] = []
    unstable: list[Curve] = []
    for b in galloping_branches(galloping(p), speeds):
        a = np.where(b.amplitude * galloping(p).omega <= ANGLE_HELD * b.speed, b.amplitude / p.side, np.nan)
        jumps = np.flatnonzero(np.abs(np.diff(a)) > 0.1 * np.nanmax(a)) + 1  # one root order's to another's
        speed = np.insert(b.speed, jumps, np.nan)
        (stable if b.stable else unstable).append(Curve(speed, np.insert(a, jumps, np.nan)))
    return tuple(stable), tuple(unstable)


# ------------------------------------------------------------------ the Onset tab


def _span(values: list[float], floor: float, pad: float = 0.1) -> tuple[float, float]:
    """The range taking in `values` and 0, at least `floor` across, padded."""
    finite = [v for v in values if math.isfinite(v)] + [0.0]
    lo, hi = min(finite), max(finite)
    if hi - lo < floor:
        mid = 0.5 * (hi + lo)
        lo, hi = mid - floor / 2, mid + floor / 2
    room = pad * (hi - lo)
    return lo - room, hi + room


@dataclass(frozen=True)
class OnsetView:
    zeta: Curve  # each tap's ζ against the speed (each mode's), on this system
    zeta_earlier: Curve  # on another (before a change)
    freq: Curve  # and their frequencies (Hz)
    freq_earlier: Curve
    zeta_theory: tuple[Curve, ...]  # the linearized ζ, a mode each; empty unless shown
    freq_theory: tuple[Curve, ...]
    speed_now: float
    x_span: tuple[float, float]
    zeta_span: tuple[float, float]
    freq_span: tuple[float, float]
    note: str


def _flat(points: list[OnsetPoint], field: str) -> Curve:
    xs = [q.speed for q in points for _ in getattr(q, field)]
    ys = [v for q in points for v in getattr(q, field)]
    return Curve(np.array(xs, dtype=float), np.array(ys, dtype=float))


def onset_view(state: SelfTrial, points: list[OnsetPoint]) -> OnsetView:
    p = state.params()
    key = ls._key(p)
    current = [q for q in points if q.key == key]
    earlier = [q for q in points if q.key.body == p.body and q.key != key]
    shown = [q for q in points if q.key.body == p.body]
    top = max(SPEED_TOP[p.body], 1.1 * p.speed, *(1.1 * q.speed for q in shown))
    zt, ft = _theory_onset(p, top) if state.theory and p.body != VIV else ((), ())
    clip = [float(np.clip(f(c.y), -ZETA_CLIP, ZETA_CLIP)) for c in zt for f in (np.nanmin, np.nanmax)]
    zetas = [v for q in shown for v in q.zeta] + clip
    freqs = [v for q in points for v in q.freq_hz] + [float(np.nanmax(c.y)) for c in ft] + [p.natural_hz]
    if p.body == VIV:
        note = "The cylinder never rests in a current: its wake sheds all the time. See the Amplitude tab."
    elif not points:
        note = (
            "Tap it: drag it a little off rest and let go. Once it has rung four times, or grown twenty-fold, its ζ "
            "lands (negative: growing). Tap it at other speeds to build the plot."
        )
    else:
        q = points[-1]
        modes = ", ".join(f"{hz(f)} with ζ = {sig(z, 3)}" for f, z in zip(q.freq_hz, q.zeta, strict=True))
        note = f"Last: at {sig(q.speed, 3)} m/s, it rang at {modes}."
        if any(z < 0 for z in q.zeta):
            note += " Negative: the source feeds it faster than the damper takes out, and it grows."
    if state.theory and p.body != VIV:
        onset = onset_speed(p)
        note += (
            f" The theory's onset: {sig(onset, 3)} m/s."
            if math.isfinite(onset)
            else " The theory: rest stays stable at every speed here."
        )
    return OnsetView(
        _flat(current, "zeta"),
        _flat(earlier, "zeta"),
        _flat(current, "freq_hz"),
        _flat(earlier, "freq_hz"),
        zt,
        ft,
        p.speed,
        (0.0, top),
        _span(zetas, 0.02),
        (0.0, 1.15 * max(f for f in freqs if math.isfinite(f))),
        note,
    )


# ------------------------------------------------------------------ the Amplitude tab


def _x(q: AmplitudePoint) -> float:
    """A point's speed as the plot's x: the cylinder's as a reduced velocity."""
    return q.speed / (q.key.natural_hz * q.key.diameter) if q.key.body == VIV else q.speed


def _y(q: AmplitudePoint) -> float:
    k = q.key
    return q.amplitude * {BELT: 1000.0, GALLOP: 1 / k.side, VIV: 1 / k.diameter, WING: 1 / k.semichord}[k.body]


def swing_text(q: AmplitudePoint) -> str:
    """A steady swing as the Amplitude tab plots it: in mm, or over the body's size."""
    unit = {BELT: " mm", GALLOP: " D", VIV: " D", WING: " b in plunge"}[q.key.body]
    return f"{sig(_y(q), 3)}{unit}"


def x_now(p: ls.Params) -> float:
    return p.reduced if p.body == VIV else p.speed


@dataclass(frozen=True)
class AmplitudeView:
    amplitude: Curve  # each steady swing against the speed (the cylinder's U_r), on this system
    amplitude_earlier: Curve
    ratio: Curve  # its frequency over the body's own
    ratio_earlier: Curve
    stable: tuple[Curve, ...]  # galloping's averaged swings, shown with the theory
    unstable: tuple[Curve, ...]
    onset: float  # the theory's onset, on the x axis (NaN: none, or not shown)
    strouhal: Curve | None  # the cylinder's wake alone: f/f_n = St U_r
    speed_now: float
    x_span: tuple[float, float]
    y_span: tuple[float, float]
    ratio_span: tuple[float, float]
    note: str


def amplitude_view(state: SelfTrial, points: list[AmplitudePoint]) -> AmplitudeView:
    p = state.params()
    key = ls._key(p)
    current = [q for q in points if q.key == key]
    earlier = [q for q in points if q.key.body == p.body and q.key != key]
    here = x_now(p)
    top = max(SPEED_TOP[p.body], 1.1 * here, *(1.1 * _x(q) for q in points if q.key.body == p.body))
    theory = state.theory
    stable, unstable = _branches(p, top) if theory and p.body == GALLOP else ((), ())
    strouhal = Curve(np.array([0.0, top]), np.array([0.0, STROUHAL * top])) if theory and p.body == VIV else None

    def curve(qs: list[AmplitudePoint], ratio: bool) -> Curve:
        keep = [q for q in qs if not ratio or math.isfinite(q.freq_hz)]
        ys = [q.freq_hz / q.key.natural_hz if ratio else _y(q) for q in keep]
        return Curve(np.array([_x(q) for q in keep], dtype=float), np.array(ys, dtype=float))

    ours = [q for q in points if q.key.body == p.body]
    amps = [_y(q) for q in ours] + [float(np.nanmax(c.y)) for c in (*stable, *unstable)]
    ratios = [q.freq_hz / q.key.natural_hz for q in ours if math.isfinite(q.freq_hz)]
    if p.body == VIV:
        lead = "Let the current run: its point lands once the swing is steady. Step the current to build the plot."
    else:
        lead = "Tap it, or pluck it, and let it run: its point lands once the swing is steady, or at rest."
    if not points:
        note = lead
    else:
        q = points[-1]
        where = f"U/f<sub>n</sub>D = {sig(_x(q), 3)}" if q.key.body == VIV else f"{sig(q.speed, 3)} m/s"
        if q.amplitude == 0:
            note = f"Last: at {where}, it came to rest."
        else:
            note = (
                f"Last: at {where}, it swings {swing_text(q)} at {hz(q.freq_hz)}, {sig(q.freq_hz / q.key.natural_hz, 3)} of "
                "its own frequency."
            )
    onset = onset_speed(p) if theory else math.nan
    if theory:
        if p.body == GALLOP:
            note += " Solid, the averaged steady swings that last; dashed, those that don't."
        if p.body == VIV:
            note += " The dotted line is the wake's own frequency, St U/D, without the cylinder."
    return AmplitudeView(
        curve(current, False),
        curve(earlier, False),
        curve(current, True),
        curve(earlier, True),
        stable,
        unstable,
        onset,
        strouhal,
        here,
        (0.0, top),
        (0.0, 1.15 * max([*amps, 1e-9])),
        (0.0, max(2.0, 1.15 * max([*ratios, 0.0]), STROUHAL * top if strouhal is not None else 0.0)),
        note,
    )


# ------------------------------------------------------------------ the Phase plane tab


def last_cycle(v: np.ndarray, fed: np.ndarray, lost: np.ndarray) -> tuple[float, float] | None:
    """What the source fed and the dampers took over the last whole cycle (between the last two upward crossings
    of the velocity), from the record's samples, or None before one."""
    up = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    if up.size < 2:
        return None
    i, k = int(up[-2]), int(up[-1])
    return float(fed[k] - fed[i]), float(lost[k] - lost[i])


@dataclass(frozen=True)
class PhaseView:
    path: Curve  # velocity against the displacement from rest
    belt: Curve | None  # the belt's speed: a stuck block rides along it
    note: str


def phase_view(state: SelfTrial, x: np.ndarray, v: np.ndarray, cycle: tuple[float, float] | None) -> PhaseView:
    """The path (`x` from rest), and `cycle`, what the source fed and the dampers took over the last cycle (J; a
    section's per meter), or None before one."""
    p = state.params()
    belt = None
    if p.body == BELT:
        reach = max(float(np.abs(x).max()) if x.size else 0.0, 1e-3)
        belt = Curve(np.array([-1.2 * reach, 1.2 * reach]), np.array([p.speed, p.speed]))
    if cycle is None:
        note = "Set it going: the path is the velocity against the displacement, the last few cycles."
    else:
        fed, lost = cycle
        net = fed - lost
        verdict = (
            "more than the damper takes: the swing grows"
            if net > 1e-3 * max(fed, lost, 1e-15)
            else "less than the damper takes: the swing dies"
            if net < -1e-3 * max(fed, lost, 1e-15)
            else "as much as the damper takes: a steady swing, a limit cycle"
        )
        source = {BELT: "the belt", GALLOP: "the wind", VIV: "the wake", WING: "the airflow"}[p.body]
        note = (
            f"Over the last cycle {source} fed it {fmt(fed, 'J', smallest='n')} and the damping took "
            f"{fmt(lost, 'J', smallest='n')}: {verdict}."
        )
        if p.body == BELT:
            note += " Stuck, the block rides the belt: the flat part of the path, at the belt's speed."
    return PhaseView(Curve(x, v), belt, note)


# ------------------------------------------------------------------ the forces


def drawn_forces(p: ls.Params, body: FreeBody) -> FreeBody:
    """The free body as drawn: up positive for a section, so the wing's (in h, down) turned over."""
    if p.body != WING:
        return body

    def up(a: Arrow) -> Arrow:
        return dataclasses.replace(a, value=-a.value)

    return dataclasses.replace(body, arrows=tuple(up(a) for a in body.arrows), net=up(body.net))


# ------------------------------------------------------------------ the readout


def readout(
    state: SelfTrial,
    t: float,
    held: bool,
    moving: bool,
    stuck: bool,
    last: OnsetPoint | AmplitudePoint | None,
) -> str:
    """The line under the strip: the time, and what the last landed point says, or what to do next."""
    head = f"t = {sig(t, 4)} s. "
    p = state.params()
    if held:
        return head + "Held: let go a little off rest to tap it, farther to pluck it."
    if isinstance(last, OnsetPoint):
        modes = " and ".join(f"ζ = {sig(z, 3)} at {hz(f)}" for f, z in zip(last.freq_hz, last.zeta, strict=True))
        return head + f"The tap rang with {modes}."
    if isinstance(last, AmplitudePoint):
        if last.amplitude == 0:
            return head + "At rest: rest is stable here."
        return head + f"Steady: it swings {swing_text(last)} at {hz(last.freq_hz)}."
    if p.body == BELT and stuck:
        return head + "Stuck to the belt, riding it until the spring's pull beats the static friction."
    if p.body == VIV:
        return head + f"In the current at U/f<sub>n</sub>D = {sig(p.reduced, 3)}: settling."
    return head + ("Moving: its points land as it settles." if moving else "At rest: tap it.")
