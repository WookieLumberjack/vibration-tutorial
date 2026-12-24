"""The Rotor builder page's view model (#478 Phase 5): its state, and what each panel shows of the rotor and its live
run.

The reader builds a rotor from shaft sections, disks, bearings and seals (`core/rotor_builder.py`), and it runs live
(`live_builder.LiveBuilder`): spun up through its criticals, pushed and tapped by hand, started in a whirl mode,
edited as it runs. Each panel is one pure function of the state and the run:

- `BuilderState` is the page's state (its trials, problems and Defaults): the rotor, the speed it heads for and the
  ramp, how the run starts (`Start`), the mode picked, the part picked, the matrix the Assembly tab shows, the
  sweeps' top speed and the node the Response tab plots. `live(state)` turns it into the run.
- `side_view`: the rotor from the side, bending as it runs (exaggerated: `Display`), each shaft element shaded by
  its bending moment, each bearing's push on the shaft an arrow, and the readout under it.
- `whirl_view`: the 3D view's shaft now and each node's orbit over the last revolutions (`ORBIT_POINTS` at most).
- `free_body`: the picked disk (or the first one; else a bearing) cut free, seen end on: the unbalance, the
  shaft's push, the hand's, their sum m a, and the gyroscopic moment beside; a bearing's or a seal's spring,
  damper and controller; a pedestal's bearing, its support's spring and damper, and their sum m a.
- `campbell_view`: the sweep's forward and backward branches, 1X, the critical speeds, the speed now; under it
  each branch's ζ, the onset marked.
- `response_view`: the steady unbalance response at the node plotted, from 0 to the top speed, and on it the run's
  own 1X points, a revolution a point (built by hand as it runs up), stale once the rotor changed.
- `assembly_view`: the global matrix with the picked part's share tinted, and the part's own matrix under it
  (`frame_builder.Block`s the page typesets).
- `mode_rows`, `summary`: the modes' table at the speed now, and the rotor's count.

**How big it's drawn** (`Display`, interaction logic): the motion is micrometers on a meter of shaft, so the side
view draws it `gain` times larger, its largest translation over the last `REACH_TIME` s taking `SWING` of the
view's height (`REACH_FLOOR` at least, so a still rotor isn't drawn as its rounding); the 3D view the same, its
largest `WHIRL` across. The shading and the arrows keep to the largest of the last few seconds (`ArrowScale`).

**The hand** (interaction logic): a node pulled by d (m, drawn) is pushed with the force that would hold it d/gain
from where it is, statically (`hand_force`: d over the node's static flexibility); let go, it rings. A click is a
tap (`tap_impulse`): the blow that gives the rotor the energy that pull of `TAP_REACH` would store.

Working on it: Qt-free (the package's docstring); `tests/test_rotor_builder_view.py` checks the panels.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import numpy as np

from ..core.practice import Prediction
from ..core.rotor_builder import (
    RPM,
    TWO_PI,
    Assembly,
    BearingKind,
    Part,
    Rotor,
    RotorError,
    Selection,
    Theory,
    WhirlModes,
    assemble,
    deflection,
    dof_label,
    film_state,
    modes,
)
from ..core.rotor_builder_sweep import N_BRANCHES, Sweep, lag, orbit, sweep, unbalance_response
from .frame_builder import Block
from .free_body import Arrow, ArrowScale, FreeBody, Outline, force
from .live_builder import TRIP, LiveBuilder
from .text import fmt, number

EMPTY = Rotor()
TAB_CAMPBELL, TAB_RESPONSE, TAB_ASSEMBLY = range(3)
TABS = ("Campbell", "Response", "Assembly")
SWING = 0.15  # the largest lateral motion drawn, as a fraction of the side view's height
WHIRL = 0.45  # display units: the 3D view's largest whirl
REACH_TIME = 1.0  # s of record the drawing's scale looks back over
REACH_FLOOR = 1e-6  # m: the least motion drawn full size
TAP_REACH = 20e-6  # m: a tap's blow is the one a pull this far would match
NEGLIGIBLE_MOMENT = 1e-9  # N·m: a free body's moment under this is drawn as 0 (below fmt's smallest prefix, a
# midspan disk's rounding printed as "3×10⁻⁸ nN·m", too long for its column)
ORBIT_TURNS = 2.0  # revolutions of orbit drawn in 3D
ORBIT_TIME = (0.05, 0.5)  # s: but at least, and at most, this long
ORBIT_POINTS = 400  # each orbit's points at most, every k-th sample: the record holds a sample a step, and a stiff
# rotor's are short (a stubby shaft's 40 us: 160,000 points over 13 nodes' half second, 9 ms a stroke, 10 fps)
LEVELS = 4  # a shaft element's bending moment in this many shades
MODE_ROWS = 20  # modes listed at most
MATRIX_LIMIT = 40  # DOFs: beyond this the Assembly tab shows the nodes round the picked part
RESPONSE_SPEEDS = 241  # the steady response's speeds, 0 to the top one
PEAK_SPAN, PEAK_SPEEDS = 0.02, 81  # and these many within this share of each critical
API_LOG_DEC = 0.1  # API 684's least log decrement at the running speed
DISK_R = 0.45  # the free-body diagram's disk, in its units
STRAIGHT = 1e-6  # a whirl ratio this close to 0 is a straight line's (`_branches`)


class Matrix(Enum):
    K = "Stiffness K(Ω)"
    M = "Mass M"
    C = "Damping C(Ω)"
    G = "Gyroscopic G"


MATRICES = tuple(Matrix)


class Start(Enum):
    """How a trial (or Defaults) sets the rotor going."""

    REST = "At rest, waiting"  # still; Start runs it up to the speed
    RUN_UP = "Run up from rest"
    SPEED = "At speed"  # turning at the speed from the start, its unbalance setting it whirling
    MODE = "In the mode picked"  # at speed, whirling in the mode picked


@dataclass(frozen=True)
class BuilderState:
    """The page's state (see the module)."""

    name: str
    note: str
    rotor: Rotor = EMPTY
    rpm: float = 0.0  # the speed it runs at, or heads for
    ramp: float = 500.0  # rpm/s
    start: Start = Start.MODE
    mode: int = 0  # the mode picked (from 0)
    tab: int = TAB_CAMPBELL
    picked: tuple[str, int] | None = None  # (a Selection) the part tinted on the Assembly tab, its free body drawn
    matrix: Matrix = Matrix.K
    grid: float = 0.05  # m: parts and cuts snap to it
    top_rpm: float = 12000.0  # the sweeps' top speed
    probe: int | None = None  # the node the Response tab plots (None: the first disk's)
    predict: Prediction | None = None  # asked after play (Things to try)

    def with_(self, **changes) -> BuilderState:
        return dataclasses.replace(self, **changes)


# ------------------------------------------------------------- the rotor worked out once
@lru_cache(maxsize=16)
def solved(rotor: Rotor) -> Assembly | str:
    """The rotor's matrices, or why it can't be worked out."""
    try:
        return assemble(rotor)
    except RotorError as e:
        return str(e)


@lru_cache(maxsize=32)
def modes_at(rotor: Rotor, rpm: float) -> WhirlModes | str:
    """Its whirl modes at `rpm`, or why there are none."""
    a = solved(rotor)
    if isinstance(a, str):
        return a
    try:
        return modes(a, rpm * RPM)
    except (RotorError, np.linalg.LinAlgError) as e:
        return str(e)


def swept(rotor: Rotor, top_rpm: float) -> Sweep | str:
    """The Campbell diagram and the stability map to `top_rpm` (a pure job: the page runs it on a worker)."""
    a = solved(rotor)
    if isinstance(a, str):
        return a
    try:
        return sweep(a, top_rpm)
    except np.linalg.LinAlgError as e:
        return str(e)


def steady(rotor: Rotor, top_rpm: float) -> tuple[np.ndarray, np.ndarray] | str:
    """The steady unbalance response (rpm, Q) at `RESPONSE_SPEEDS` speeds to `top_rpm`, and closely around each
    critical, where a sharp peak would fall between them (a pure job, as `swept`)."""
    a = solved(rotor)
    if isinstance(a, str):
        return a
    try:
        near = [c.rpm * (1 + PEAK_SPAN * np.linspace(-1, 1, PEAK_SPEEDS)) for c in sweep(a, top_rpm).criticals]
        rpm = np.unique(np.concatenate([np.linspace(0.0, top_rpm, RESPONSE_SPEEDS), *near]))
        rpm = rpm[rpm <= top_rpm]
        return rpm, unbalance_response(a, rpm)
    except np.linalg.LinAlgError as e:
        return str(e)


def probe_at(state: BuilderState) -> int:
    """The node the Response tab plots: the state's, else the first disk's, else midspan's."""
    r = state.rotor
    nodes = max(r.nodes.size, 1)
    if state.probe is not None and state.probe < nodes:
        return state.probe
    return r.node_at(r.discs[0].z) if r.discs else nodes // 2


def _reach(q: np.ndarray, rotor: Rotor) -> float:
    """The largest translation in q (real or complex, every DOF): a node's or a pedestal's."""
    xs, ys = rotor.translations()
    return float(np.max(np.hypot(np.abs(q[xs]), np.abs(q[ys])), initial=0.0))


def live(state: BuilderState) -> LiveBuilder | None:
    """The run the state sets going (None: the rotor can't be worked out)."""
    if isinstance(solved(state.rotor), str):
        return None
    turning = state.start in (Start.SPEED, Start.MODE)
    run = LiveBuilder(state.rotor, state.rpm, at_speed=turning)
    run.set_ramp(state.ramp)
    if state.start is Start.MODE:
        run.swing(state.mode, TAP_REACH)
    return run


# ------------------------------------------------------------- the hand
def flexibility(run: LiveBuilder, node: int) -> float:
    """m/N: how far a static push on `node` moves it (the stiffness's symmetric part at the speed now, in the
    run's basis); 0 if the rotor isn't held there."""
    T = run.model.T
    K = run.assembly.stiffness(run.omega)
    Kr = T.T @ (0.5 * (K + K.T)) @ T
    e = T[4 * node + 2]
    w, V = np.linalg.eigh(Kr)
    held = w > 1e-9 * max(float(w.max(initial=0.0)), 1.0)
    if not held.any():
        return 0.0
    c = V.T @ e
    return float(np.sum(c[held] ** 2 / w[held]))


def hand_force(run: LiveBuilder, node: int, pull: float) -> complex:
    """The push (N, up) that would hold `node` `pull` m (up) from where it is."""
    f = flexibility(run, node)
    return 1j * pull / f if f > 0 else 0j


def tap_impulse(run: LiveBuilder, node: int) -> complex:
    """A blow down on `node` (N·s): the one that gives the rotor the energy a pull of `TAP_REACH` would store."""
    f = flexibility(run, node)
    if f <= 0:
        return 0j
    stored = 0.5 * TAP_REACH**2 / f
    e = run.model.T[4 * node + 2]
    per = 0.5 * float(e @ run.model.Minv @ e)  # the kinetic energy of a unit impulse
    return -1j * math.sqrt(stored / per) if per > 0 else 0j


# ------------------------------------------------------------- how big it's drawn
class Display:
    """The drawing's scales (see the module): the motion's, the moments' and the arrows'."""

    def __init__(self) -> None:
        self.moments = ArrowScale(1.0)
        self.bearings = ArrowScale(1.0)
        self.body = ArrowScale(1.0)

    def reset(self) -> None:
        for s in (self.moments, self.bearings, self.body):
            s.reset()


def recent_reach(run: LiveBuilder) -> float:
    """The largest node translation over the last `REACH_TIME` s (m), `REACH_FLOOR` at least."""
    return max(run.largest_swing(REACH_TIME), _reach(run.q, run.rotor), REACH_FLOOR)


# ------------------------------------------------------------- the side view
@dataclass(frozen=True)
class Stroke:
    """Shaft elements drawn in one shade (`level` of `LEVELS`): their center line's z and y, NaN between."""

    level: int
    z: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Push:
    """A bearing's push on the shaft, up (as a fraction of the largest of the last seconds), at z."""

    z: float
    size: float


@dataclass(frozen=True)
class SideView:
    q: np.ndarray | None  # every DOF, as drawn (m in the view), or None: still
    gain: float
    strokes: tuple[Stroke, ...]
    pushes: tuple[Push, ...]
    text: str


def side_view(state: BuilderState, run: LiveBuilder | None, display: Display, height: float) -> SideView:
    """The rotor bending as it runs: its motion `gain` times larger, its largest `SWING` of the view's `height`
    (m)."""
    if run is None:
        a = solved(state.rotor)
        return SideView(None, 0.0, (), (), a if isinstance(a, str) else "")
    rotor = run.rotor
    reach = recent_reach(run)
    gain = SWING * height / reach
    q = run.q * gain
    moments = run.moments().max(axis=1)
    top = display.moments
    top.update(run.t, float(moments.max(initial=0.0)))
    strokes = _strokes(rotor, q, moments, top.largest)
    pushes = run.bearing_forces()
    display.bearings.update(run.t, float(np.abs(pushes.imag).max(initial=0.0)))
    big = display.bearings.largest
    bearing_pushes = tuple(
        Push(b.z, float(f.imag / big) if big > 0 else 0.0) for b, f in zip(rotor.bearings, pushes, strict=True)
    )
    return SideView(q, gain, strokes, bearing_pushes, live_text(state, run, reach, moments, gain))


def _strokes(rotor: Rotor, q: np.ndarray, moments: np.ndarray, top: float) -> tuple[Stroke, ...]:
    if top <= 0:
        return ()
    z, _, y = deflection(rotor, q)
    nodes = rotor.nodes
    by: dict[int, list[np.ndarray]] = {}
    for e, m in enumerate(moments):
        level = min(LEVELS, math.ceil(LEVELS * m / top - 1e-9))
        if level <= 0:
            continue
        inside = (z >= nodes[e] - 1e-12) & (z <= nodes[e + 1] + 1e-12)
        by.setdefault(level, []).append(np.column_stack([z[inside], y[inside]]))
    gap = np.full((1, 2), np.nan)
    out = []
    for level, parts in sorted(by.items()):
        pts = np.vstack([np.vstack([p, gap]) for p in parts])
        out.append(Stroke(level, pts[:, 0], pts[:, 1]))
    return tuple(out)


def live_text(state: BuilderState, run: LiveBuilder, reach: float, moments: np.ndarray, gain: float) -> str:
    """The readout under the side view: the speed, the largest whirl and how much it's magnified, the largest
    bending moment, the hand, the trip."""
    if run.tripped:
        return (
            f"<b>Tripped</b> at {number(run.rpm, 4)} rpm: a node whirled past {fmt(TRIP, 'm')}, as a machine's "
            "protection would stop it. Reset, or change the rotor."
        )
    heading = f", heading for {number(run.target / RPM, 4)} rpm" if abs(run.target - run.omega) > 1e-6 else ""
    if reach <= REACH_FLOOR and not run.held and not np.any(run.z):
        return (
            f"Still, at {number(run.rpm, 4)} rpm{heading}. Start runs it; or take the Hand and pluck the shaft, or "
            "pick a mode below to set it whirling."
        )
    held = " The hand holds it." if run.held else ""
    return (
        f"{number(run.rpm, 4)} rpm{heading}. Largest whirl over the last second {fmt(reach, 'm')}, drawn "
        f"{number(gain, 2)} times larger; largest bending moment now {fmt(float(moments.max(initial=0.0)), 'N·m')}."
        f"{held}"
    )


# ------------------------------------------------------------- the 3D view
@dataclass(frozen=True)
class WhirlFrame:
    q: np.ndarray  # every DOF now, in display units (its largest translation over the last while `WHIRL`)
    orbits: tuple[np.ndarray, ...]  # each point's (x, y) over the last revolutions, display units, (k, 2): every
    # node's, then every pedestal's (`Rotor.points`)


def whirl_view(run: LiveBuilder | None) -> WhirlFrame | None:
    if run is None:
        return None
    scale = WHIRL / recent_reach(run)
    turn = TWO_PI / run.omega if run.omega > 0 else ORBIT_TIME[1]
    span = float(np.clip(ORBIT_TURNS * turn, *ORBIT_TIME))
    _, y = run.record.window(span)
    y = y[::-1][:: max(1, -(-len(y) // ORBIT_POINTS))][::-1]  # every k-th, ending on the sample now
    n = run.rotor.points  # every node's orbit, then every pedestal's
    orbits = tuple(np.column_stack([y[:, 2 + k], y[:, 2 + n + k]]) * scale for k in range(n)) if y.size else ()
    return WhirlFrame(run.q * scale, orbits)


# ------------------------------------------------------------- the free-body diagram
SYMBOLS = {  # each force's name: its symbol and its color (a theme role)
    "unbalance": ("UΩ²", "force"),
    "shaft": ("shaft", "structure"),
    "hand": ("hand", "muted"),
    "spring": ("k", "energy.potential"),
    "damper": ("c", "energy.dissipated"),
    "control": ("magnet", "energy.added"),
    "bearing": ("bearing", "structure"),  # a pedestal's: the shaft's push through it
}


def body_part(state: BuilderState) -> Selection | None:
    """The part whose free body is drawn: the picked disk, bearing, seal or pedestal, else the first disk, else
    bearing 1."""
    r = state.rotor
    if state.picked is not None and state.picked[0] != "section" and r.holds(state.picked):
        return state.picked
    if r.discs:
        return ("disc", 0)
    return ("bearing", 0) if r.bearings else None


def free_body(state: BuilderState, run: LiveBuilder | None, display: Display) -> tuple[FreeBody | None, str]:
    """The part cut free, seen end on along the spin axis (x right, y up, spinning counterclockwise), and what it
    is: a disk with its forces at its center, the heavy spot and the mark turning; the shaft at a bearing or a
    seal, with its push on it."""
    part = body_part(state)
    if run is None or part is None:
        return None, "Pick a disk, a bearing, a seal or a pedestal to see its forces."
    kind, i = part
    forces = run.part_forces(part)
    names = {"disc": ("unbalance", "shaft", "hand"), "pedestal": ("bearing", "spring", "damper")}.get(
        kind, ("spring", "damper", "control")
    )
    arrows: list[Arrow] = []
    for name in names:
        if name == "hand" and not run.held:
            continue
        if name == "control" and not (kind == "bearing" and run.rotor.bearings[i].kind is BearingKind.MAGNET):
            continue
        f = forces[name]
        symbol, role = SYMBOLS[name]
        arrows.append(force(name, symbol, (f.real, f.imag), (0.0, 0.0), role))
    net_f = forces["net"]
    net = force("net", "ma" if kind in ("disc", "pedestal") else "F", (net_f.real, net_f.imag), (0.0, 0.0), "strong")
    largest = max((a.value for a in (*arrows, net)), default=0.0)
    k = display.body.update(run.t, largest)
    aside: tuple[Arrow, ...] = ()
    circles: list[tuple[float, float, float]] = [(0.0, 0.0, DISK_R if kind == "disc" else 0.15)]
    lines: tuple[tuple[float, float, float, float], ...] = ()
    if kind == "disc":
        g = forces["gyroscopic"]
        g = 0.0 if abs(g) < NEGLIGIBLE_MOMENT else g  # a disk that doesn't tilt: rounding, not a moment
        aside = (Arrow("gyroscopic", f"IpΩ × tilt rate = {fmt(abs(g), 'N·m')}", abs(g), "mass.1", "IpΩθ̇", "N·m"),)
        disc = run.rotor.discs[i]
        heavy = run.phase + disc.unbalance_angle
        if disc.unbalance:
            circles.append((0.8 * DISK_R * math.cos(heavy), 0.8 * DISK_R * math.sin(heavy), 0.05))
        lines = ((0.0, 0.0, DISK_R * math.cos(run.phase), DISK_R * math.sin(run.phase)),)
        what = f"Disk {i + 1} cut free, seen along the shaft: its forces add up to its m a."
    elif kind == "pedestal":
        s = 0.15
        circles = []
        lines = ((-s, -s, s, -s), (s, -s, s, s), (s, s, -s, s), (-s, s, -s, -s))
        what = (
            f"Pedestal {i + 1} cut free, seen along the shaft: the bearing's push from above and its support's "
            "from the ground add up to its m a."
        )
    else:
        word = "Bearing" if kind == "bearing" else "Seal"
        what = f"The shaft at {word.lower()} {i + 1}, seen along it: what the {word.lower()} pushes it with."
    outline = Outline(lines=lines, circles=tuple(circles))
    return FreeBody(tuple(arrows), net, k, aside=aside, aside_scale=0.0, outline=outline), what


# ------------------------------------------------------------- the modes' table and the readout
def _whirl_word(w: float) -> str:
    return "forward" if w > 0.5 else "backward" if w < -0.5 else "mixed" if abs(w) > 0.05 else "straight"


def _percent(zeta: float) -> str:
    return f"{number(100 * zeta)} %"


def mode_rows(rotor: Rotor, rpm: float) -> list[tuple[str, ...]]:
    """The modes at `rpm`: each one's damped frequency, ζ, log decrement and whirl."""
    m = modes_at(rotor, rpm)
    if isinstance(m, str):
        return []
    return [
        (str(i + 1), number(m.hz[i], 4, zeros=True), _percent(m.zeta[i]), number(m.log_dec[i]), _whirl_word(m.whirl[i]))
        for i in range(min(m.hz.size, MODE_ROWS))
    ]


def _count(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


def summary(rotor: Rotor, rpm: float) -> str:
    """The rotor counted, and its modes at `rpm`: how many, any rigid or growing (rich text, `{force}` for the
    warning's color)."""
    text = (
        f"{_count(len(rotor.sections), 'section')}, {_count(len(rotor.discs), 'disk')}, "
        f"{_count(len(rotor.bearings), 'bearing')}, "
        + (f"{_count(len(rotor.pedestals), 'pedestal')}, " if rotor.pedestals else "")
        + f"{_count(len(rotor.seals), 'seal')}: {rotor.nodes.size} nodes, "
        f"{rotor.n_dof} DOFs, {number(rotor.mass, 4)} kg"
    )
    a = solved(rotor)
    if isinstance(a, str):
        return text + f". <span style='color:{{force}}'>{a}</span>"
    if a.n_control:
        text += f" and {a.n_control} controller states"
    m = modes_at(rotor, rpm)
    if isinstance(m, str):
        return text + f". <span style='color:{{force}}'>{m}</span>"
    text += f". At {number(rpm, 5)} rpm: {m.hz.size} whirl modes"
    if m.rigid:
        text += f", <b>{m.rigid} roots at 0</b> (it isn't held: a rigid body)"
    if m.roots.size:
        text += f", {m.roots.size} real roots"
    unstable = int((m.zeta < 0).sum())
    return text + (f". <span style='color:{{force}}'><b>{unstable} growing: unstable.</b></span>" if unstable else ".")


# ------------------------------------------------------------- the Campbell tab
@dataclass(frozen=True)
class CampbellView:
    forward: tuple[np.ndarray, np.ndarray]  # every forward branch's (rpm, Hz), NaN between
    backward: tuple[np.ndarray, np.ndarray]
    one_x: tuple[np.ndarray, np.ndarray]
    sharp: tuple[np.ndarray, np.ndarray]  # the critical speeds (rpm, Hz)
    soft: tuple[np.ndarray, np.ndarray]  # and the critically damped crossings
    zeta_forward: tuple[np.ndarray, np.ndarray]  # each branch's ζ (%) against the speed
    zeta_backward: tuple[np.ndarray, np.ndarray]
    onset: float | None
    top: float  # rpm
    hz_top: float
    zeta_range: tuple[float, float]  # %
    note: str
    zeta_note: str


def _branches(s: Sweep, values: np.ndarray, forward: bool) -> tuple[np.ndarray, np.ndarray]:
    """Every branch's line, NaN where it whirls the other way and between branches. A straight-line whirl (on
    anisotropic supports at rest, its ratio round-off's either side of 0) goes with the forward ones."""
    keep = np.where((s.whirl > -STRAIGHT) == forward, values, np.nan)
    gap = np.full((1, keep.shape[1]), np.nan)
    return np.tile(np.r_[s.rpm, np.nan], keep.shape[1]), np.vstack([keep, gap]).T.ravel()


def campbell_view(state: BuilderState, s: Sweep, rpm: float) -> CampbellView:
    """The Campbell diagram and each branch's damping from the sweep `s`, the speed now `rpm`."""
    top = float(s.rpm[-1])
    sharp = [c for c in s.criticals if not c.damped]
    soft = [c for c in s.criticals if c.damped]
    low = float(np.nan_to_num(s.hz[:, :4], nan=0.0).max(initial=0.0))
    if sharp:
        listed = ", ".join(
            f"{c.rpm:.0f} rpm {'forward' if c.forward else 'backward'} (AF {number(c.amplification)})" for c in sharp
        )
        note = f"Critical speeds, where a branch meets 1X (circles): {listed}."
    else:
        note = f"No branch meets 1X below {top:.0f} rpm: no critical speed in the range."
    if soft:
        note += (
            f" Hollow: {len(soft)} crossings critically damped (ζ ≥ 20 %: an amplification factor 1/2ζ under 2.5, "
            "which API 684 doesn't count)."
        )
    if sharp and rpm > 0:
        near = min(sharp, key=lambda c: abs(c.rpm - rpm))
        note += (
            f" The speed now, {rpm:.0f} rpm, is {number(100 * abs(near.rpm - rpm) / rpm)} % from the nearest, "
            f"{near.rpm:.0f} rpm (its separation margin)."
        )
    zeta = 100 * s.zeta
    finite = zeta[np.isfinite(zeta)]
    lo = float(min(finite.min(initial=0.0), -1.0))
    hi = float(min(max(finite.max(initial=5.0), 5.0), 30.0))
    if s.onset is not None:
        zeta_note = (
            f"Unstable from <b>{s.onset:.0f} rpm</b> (the red line): there the least damped mode's ζ crosses 0 and it "
            "grows by itself."
        )
    else:
        zeta_note = f"Stable to {top:.0f} rpm: every mode's ζ stays above 0."
    m = modes_at(state.rotor, rpm)
    if not isinstance(m, str) and m.zeta.size:
        i = int(np.argmin(m.zeta[:N_BRANCHES]))  # of the low modes the map shows, not the mesh's highest
        ok = "meets" if m.log_dec[i] >= API_LOG_DEC else "<b>misses</b>"
        zeta_note += (
            f" At {rpm:.0f} rpm the least damped mode, {number(m.hz[i], 4)} Hz {_whirl_word(m.whirl[i])}, has ζ = "
            f"{_percent(m.zeta[i])}, δ = {number(m.log_dec[i])}: it {ok} API 684's δ ≥ {number(API_LOG_DEC, 6)}."
        )
    return CampbellView(
        _branches(s, s.hz, True),
        _branches(s, s.hz, False),
        (np.array([0.0, top]), np.array([0.0, top / 60.0])),
        (np.array([c.rpm for c in sharp]), np.array([c.hz for c in sharp])),
        (np.array([c.rpm for c in soft]), np.array([c.hz for c in soft])),
        _branches(s, zeta, True),
        _branches(s, zeta, False),
        s.onset,
        top,
        1.05 * max(1.4 * top / 60.0, low),
        (max(lo, -20.0) * 1.1, hi),
        note,
        zeta_note,
    )


# ------------------------------------------------------------- the Response tab
@dataclass(frozen=True)
class Points:
    """One rotor's run's 1X points at the node plotted: rpm, its orbit (µm) and its lag (°); stale once changed."""

    rpm: np.ndarray
    orbit: np.ndarray
    lag: np.ndarray
    stale: bool


@dataclass(frozen=True)
class ResponseView:
    rpm: np.ndarray  # the steady response's speeds
    orbit: np.ndarray  # µm
    lag: np.ndarray  # °
    points: tuple[Points, ...]
    criticals: tuple[tuple[float, bool], ...]  # (rpm, forward)
    top: float
    note: str


def run_points(state: BuilderState, run: LiveBuilder | None, node: int) -> tuple[Points, ...]:
    """The run's 1X points at `node`, a revolution a point, each rotor's apart."""
    if run is None:
        return ()
    out = []
    heavy = next((d.unbalance_angle for d in run.rotor.discs if d.unbalance), 0.0)
    for sw in run.sweeps:
        speed, vectors, _ = sw.tracked.arrays()
        if not speed.size or node >= vectors.shape[1]:
            continue
        X, Y = vectors[:, node, 0], vectors[:, node, 1]
        size = 0.5 * (np.abs(X + 1j * Y) + np.abs(X - 1j * Y))
        out.append(Points(speed / RPM, size * 1e6, np.degrees(heavy - np.angle(X)) % 360.0, sw.stale))
    return tuple(out)


def response_view(
    state: BuilderState,
    run: LiveBuilder | None,
    curve: tuple[np.ndarray, np.ndarray] | None,
    s: Sweep | None,
) -> ResponseView:
    """The steady unbalance response at the node plotted (`curve`: `steady`'s), the run's points on it, and the
    criticals (from the sweep `s`, if it's in)."""
    rotor = state.rotor
    node = probe_at(state)
    points = run_points(state, run, node)
    criticals = tuple((c.rpm, c.forward) for c in s.criticals if not c.damped) if s is not None else ()
    unbalanced = [d for d in rotor.discs if d.unbalance]
    if curve is None or not unbalanced:
        note = "No disk has an unbalance: pick one and give it some (on the left)." if curve is not None else ""
        empty = np.zeros(0)
        return ResponseView(empty, empty, empty, points, criticals, state.top_rpm, note)
    rpm, Q = curve
    size = orbit(Q[1:], node) * 1e6
    lags = lag(Q[1:], node, rotor)
    k = int(np.argmax(size))
    listed = ", ".join(
        f"disk {rotor.discs.index(d) + 1} {number(d.unbalance * 1e6, 4)} g·mm at {math.degrees(d.unbalance_angle):.0f}°"
        for d in unbalanced
    )
    note = (
        f"The steady orbit at node {node + 1} (z = {number(rotor.nodes[node])} m; its major semi-axis) against the "
        f"speed, from the disks' unbalance ({listed}), and how far its x lags the heavy spot. It peaks at "
        f"<b>{number(size[k], 4)} µm at {rpm[1:][k]:.0f} rpm</b>. The dots are the run's own, a revolution each "
        "(muted, before a change): run it up through a critical to build the curve by hand."
    )
    return ResponseView(rpm[1:], size, lags, points, criticals, float(rpm[-1]), note)


# ------------------------------------------------------------- the Assembly tab
@dataclass(frozen=True)
class AssemblyView:
    note: str
    blocks: tuple[Block, ...]


def _matrix(part: Part, which: Matrix, omega: float) -> np.ndarray:
    if which is Matrix.K:
        return part.stiffness(omega)
    if which is Matrix.C:
        return part.damping(omega)
    return part.M if which is Matrix.M else part.G


def _global(a: Assembly, which: Matrix, omega: float) -> np.ndarray:
    if which is Matrix.K:
        return a.stiffness(omega)
    if which is Matrix.C:
        return a.damping(omega)
    return a.M if which is Matrix.M else a.G


def assembly_view(state: BuilderState, rpm: float) -> AssemblyView:
    """The global matrix at `rpm` (round the picked part, if it's big), its share tinted, and the part's own."""
    a = solved(state.rotor)
    if isinstance(a, str):
        return AssemblyView("", (Block(f"<p>{a}</p>"),))
    which, omega = state.matrix, rpm * RPM
    A = _global(a, which, omega)
    n = A.shape[0]
    tint = np.zeros((n, n), dtype=bool)
    nodes: set[int] = set()
    picked = state.picked
    owned = [p for p in a.parts if p.owner == picked] if picked is not None else []
    for part in owned:
        own = _matrix(part, which, omega)
        dofs = list(part.dofs)
        tint[np.ix_(dofs, dofs)] |= own != 0
        nodes |= {d // 4 for d in dofs if d < a.rotor.n_shaft}
    keep = np.arange(n)
    if n > MATRIX_LIMIT:
        shaft = a.rotor.nodes.size
        around = sorted(nodes) if nodes else [0]
        lo, hi = max(min(around) - 1, 0), min(max(around) + 1, shaft - 1)
        hi = max(hi, min(lo + MATRIX_LIMIT // 4 - 1, shaft - 1)) if hi - lo < 2 else hi
        pedestals = sorted({d for p in owned for d in p.dofs if d >= a.rotor.n_shaft})  # the picked part's own
        keep = np.concatenate([np.arange(4 * lo, 4 * hi + 4), pedestals]).astype(int)
    labels = tuple(dof_label(a.rotor, int(d)) for d in keep)
    idx = np.ix_(keep, keep)
    whole = Block(matrix=A[idx], rows=labels, cols=labels, title=which.name, tint=tint[idx])
    lit = (
        f" Tinted: {picked[0]} {picked[1] + 1}'s share."
        if owned and picked is not None
        else " Pick a section or a part to tint its share."
    )
    unit = {
        Matrix.K: "N/m and N/rad",
        Matrix.M: "kg and kg·m²",
        Matrix.C: "N·s/m",
        Matrix.G: "kg·m² (Ω G in the equations)",
    }[which]
    shaft_kept = keep[keep < a.rotor.n_shaft]
    span = (
        f"nodes {shaft_kept[0] // 4 + 1}–{shaft_kept[-1] // 4 + 1} of {a.rotor.nodes.size}"
        + (" and its pedestal" if shaft_kept.size < keep.size else "")
        if keep.size < n
        else f"all {n} DOFs"
    )
    speed = f" at {number(rpm, 5)} rpm" if which in (Matrix.K, Matrix.C) else ""
    note = f"{which.value}{speed} over {span} ({unit}).{lit}"
    below = part_blocks(state.rotor, a, picked, which, omega) if owned and picked is not None else ()
    return AssemblyView(note, (whole, *below))


def part_blocks(rotor: Rotor, a: Assembly, selection: Selection, which: Matrix, omega: float) -> tuple[Block, ...]:
    """The picked part: what it is, and its own share of the matrix, with the global DOFs it lands on."""
    kind, i = selection
    owned = [p for p in a.parts if p.owner == selection]
    part = owned[0]
    if kind == "section":
        s = rotor.sections[i]
        text = (
            f"<p><b>Section {i + 1}</b>: {fmt(s.length, 'm')} of {s.material.name.lower()}, D = {fmt(s.outer, 'm')}"
            + (f", bore d = {fmt(s.inner, 'm')}" if s.inner else ", solid")
            + f": A<sub>s</sub> = {number(s.area * 1e6, 4)} mm², I = {number(s.inertia * 1e12, 4)} mm⁴, EI = "
            f"{fmt(s.ei, 'N·m²')}, {fmt(s.mass, 'kg')}. In {len(owned)} elements; the first, "
            f"{fmt(part.length, 'm')} long, is shown"
        )
        if rotor.theory is Theory.TIMOSHENKO:
            text += (
                f" (φ<sub>s</sub> = 12EI/κ<sub>s</sub>G<sub>m</sub>A<sub>s</sub>L<sub>e</sub>² = {number(part.phi)}, "
                f"κ<sub>s</sub> = {number(s.kappa, 3, zeros=True)})."
            )
        else:
            text += "."
        if which is Matrix.G:
            text += " Its G is twice its rotary inertia, coupling the x plane's slopes to the y plane's."
        text += "</p>"
    elif kind == "disc":
        d = rotor.discs[i]
        ratio = number(d.ip / d.id) if d.id else "∞"
        text = (
            f"<p><b>Disk {i + 1}</b> ({d.name}) at z = {fmt(d.z, 'm')}: m = {fmt(d.mass, 'kg')}, I<sub>p</sub> = "
            f"{number(d.ip, 4)} kg·m², I<sub>d</sub> = {number(d.id, 4)} kg·m² (I<sub>p</sub>/I<sub>d</sub> = "
            f"{ratio}). Rigid: it adds to M on its node, and I<sub>p</sub> to G between the slopes.</p>"
        )
    elif kind == "bearing":
        b = rotor.bearings[i]
        text = f"<p><b>Bearing {i + 1}</b> at z = {fmt(b.z, 'm')}: {b.kind.value.lower()}"
        if b.kind is BearingKind.FILM:
            w = a.loads[i]
            st = film_state(b.film, w, omega)
            text += (
                f", L<sub>b</sub> = {fmt(b.film.length, 'm')}, D<sub>b</sub> = {fmt(b.film.diameter, 'm')}, "
                f"c<sub>r</sub> = {fmt(b.film.clearance, 'm')}, μ<sub>oil</sub> = {fmt(b.film.viscosity, 'Pa·s')}, "
                f"under {fmt(w, 'N')} of the rotor's weight. At {number(omega / RPM, 4)} rpm its journal sits at "
                f"ε = {number(st.eccentricity, 3, zeros=True)}, {number(math.degrees(st.attitude))}° from the load: "
                "its K and C are full, and change with the speed (Bearings, earlier, works them out).</p>"
            )
        elif b.kind is BearingKind.MAGNET:
            m = b.magnet
            text += (
                f": k<sub>m</sub> = {fmt(m.negative_stiffness, 'N/m')} (on K's diagonal, negative), k<sub>i</sub> = "
                f"{fmt(m.current_gain, 'N/A')}; its PID's {m.n_states} states a side follow q and q̇ in the state: "
                f"k<sub>i</sub>k<sub>p</sub> = {fmt(m.current_gain * m.kp, 'N/m')} holds it.</p>"
            )
        else:
            text += ".</p>"
        if b.pedestal is not None:
            text = text.removesuffix("</p>") + (
                " It sits in a pedestal, so it works across the gap: its 2 × 2 goes in as [[K, −K], [−K, K]] on the "
                "journal's x, y and the pedestal's.</p>"
            )
    elif kind == "pedestal":
        ped = rotor.bearings[i].pedestal
        assert ped is not None, "a pedestal's part is made only for a bearing on one"
        text = (
            f"<p><b>Pedestal {i + 1}</b>, under bearing {i + 1}: m<sub>x</sub> = {fmt(ped.mx, 'kg')}, m<sub>y</sub> = "
            f"{fmt(ped.my, 'kg')}, on k<sub>x</sub> = {fmt(ped.kx, 'N/m')} and k<sub>y</sub> = {fmt(ped.ky, 'N/m')}, "
            f"c<sub>x</sub> = {fmt(ped.cx, 'N·s/m')} and c<sub>y</sub> = {fmt(ped.cy, 'N·s/m')} to the ground: two "
            "DOFs of its own after the shaft's.</p>"
        )
    else:
        seal = rotor.seals[i]
        text = (
            f"<p><b>Seal {i + 1}</b> at z = {fmt(seal.z, 'm')}: k = {fmt(seal.k, 'N/m')}, c = {fmt(seal.c, 'N·s/m')}, "
            f"swirl λ = {number(seal.swirl)}: at {number(omega / RPM, 4)} rpm, k<sub>xy</sub> = λΩc = "
            f"{fmt(seal.swirl * omega * seal.c, 'N/m')} (and k<sub>yx</sub> = −k<sub>xy</sub>), in K(Ω).</p>"
        )
    labels = tuple(dof_label(rotor, d) for d in part.dofs)
    sym = which.name
    return (
        Block(text),
        Block(f"<p>Its share of {sym}, added at {', '.join(labels)} (tinted above):</p>"),
        Block(matrix=_matrix(part, which, omega), rows=labels, cols=labels, title=sym),
    )
