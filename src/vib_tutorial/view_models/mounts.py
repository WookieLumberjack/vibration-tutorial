"""Rigid body on mounts' view model (#478): its state, and what each panel shows, without Qt.

The page's state is a `MountsTrial` (its trials, `practice_state()` and `load_setup` all use one): the box (its
mass and size, and where its center of mass sits over the mounts' middle), its four mounts (how far apart, how far
below the center of mass, their tilt, stiffness along and across, and their damping), the disc it carries (its
load, an unbalance or a firing torque, the speed, where it sits, its axis and its inertia), what the Frequencies
tab plots the modes against, the tab showing and how a trial sets it going. `layout(state)` and `drive(state)` are
the core's. The page runs it live (`live_mounts.LiveMounts`), and each panel has a function here:

- `modes_view(state, rpm)`: the modes table under the box, at the speed now: each mode's frequency, its kinetic
  energy's split among x, y, z, roll, pitch and yaw, and how hard the load drives it (its modal force over the
  largest).
- `frequencies_view(state, points, curves)`: the **Frequencies** tab. A point lands for each mode whenever what it
  is plotted against changes (`Point`: the six frequencies and each one's main coordinate), so moving the mounts
  down a few times draws the frequencies against the drop; points from before another change are faded, and the
  curves (`rigid_mounts.sweep`, or the spinning modes against the speed) are drawn only when asked for.
- `centre_view(state)`: the **Elastic center** tab, the box from the front and from the side with the mounts'
  lines of action, the center of mass and each plane's elastic center.
- `force_view(state, rpm, peaks, theory)`: the **Floor force** tab, built as the speed runs up and down: each whole
  turn's largest force on the floor against the speed, each mount's and the four's, beside the unbalance's own
  (what a bolted-down machine would pass), with the steady theory on request.
- `free_body(live, scale)`: the forces on the box now, each where it acts in 3D: the mounts' (on the box, the
  floor's push back), the load, and their sum, m times the center of mass's acceleration.
- `readout(live, state)`, `focus_note(state)`: the texts.

Working on it: keep it free of Qt (see the package's docstring). `tests/test_live_mounts.py` checks the panels;
`tests/numbers/test_numbers_rigid_mounts.py` ties the readouts to the notes.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core.practice import Placement, Prediction
from ..core.rigid_mounts import (
    DOF,
    TWO_PI,
    Body,
    Drive,
    Excitation,
    Layout,
    Sweep,
    plane_centres,
    spectrum,
    spinning_modes,
    sweep,
)
from .free_body import ArrowScale
from .live_mounts import LiveMounts
from .plot import Curve
from .text import fmt, number

__all__ = ["DOF"]  # re-exported: the table's column names

TAB_FREQUENCIES, TAB_CENTRE, TAB_FORCE = range(3)
START_RUN, START_RUN_UP = range(2)  # a trial's start: at its speed from rest, or run up from standstill
ORDER = 2  # the firing torque's order: a four-stroke four-cylinder fires twice a turn
CURVE_POINTS = 61
PEAK_SECONDS = 2.0  # the drawing's magnification fits the largest motion this recent
SWING = 0.05  # m: the largest recent motion of a corner, as drawn
MAX_MAGNIFICATION = 1e5
ROUND_OFF = 1e-9  # a sum of forces or moments this small beside its terms is 0
SPEEDS = np.geomspace(60.0, 12000.0, 400)  # rpm, the theory's on the Floor force tab


class Against(enum.Enum):
    """What the Frequencies tab plots the modes against."""

    DROP = "The mounts' depth below the center of mass"
    TILT = "The mounts' tilt"
    OFFSET = "The center of mass ahead of the mounts' middle"
    SHEAR = "Shear over axial stiffness"
    SPEED = "The disc's speed"


AGAINST = tuple(Against)
# each one's field, its display scale (the field's units a display unit), the display unit, the range drawn
AXES = {
    Against.DROP: ("drop", 1e-3, "mm", (-50.0, 150.0)),
    Against.TILT: ("tilt", 1.0, "°", (0.0, 45.0)),
    Against.OFFSET: ("offset", 1e-3, "mm", (-150.0, 150.0)),
    Against.SHEAR: ("shear_ratio", 1.0, "", (0.05, 1.0)),
    Against.SPEED: ("rpm", 1.0, "rpm", (0.0, 6000.0)),
}
SWEEP_OF = {
    Against.DROP: Sweep.DROP,
    Against.TILT: Sweep.TILT,
    Against.OFFSET: Sweep.OFFSET,
    Against.SHEAR: Sweep.SHEAR,
}


@dataclass(frozen=True)
class MountsTrial:
    name: str
    note: str
    mass: float = 20.0  # kg
    length: float = 0.6  # m
    width: float = 0.5
    height: float = 0.6
    offset: float = 0.0  # m, the center of mass ahead of the mounts' middle
    span: float = 0.25  # m, half the mounts' spacing fore and aft
    track: float = 0.12  # m, half their spacing sideways
    drop: float = 0.0  # m, how far below the center of mass they act
    tilt: float = 0.0  # degrees, each leaning toward the middle
    stiffness: float = 50e3  # N/m, along each mount's axis
    shear_ratio: float = 0.25  # across over along
    zeta: float = 0.05  # the mounts' damping: a pure bounce's ratio
    excitation: Excitation = Excitation.UNBALANCE
    rpm: float = 1500.0
    unbalance: float = 0.002  # kg·m
    torque: float = 10.0  # N·m
    at_x: float = 0.1  # m, the disc's center from the center of mass
    at_z: float = 0.1
    crank: float = 0.0  # degrees, the disc's axis up from x
    spin_inertia: float = 0.1  # kg·m², the disc's
    ramp: float = 6.0  # s: a run up's or down's time
    against: Against = Against.DROP
    curves: bool = False  # the Frequencies tab's curves drawn
    theory: bool = False  # the Floor force tab's steady theory drawn
    tab: int = TAB_FREQUENCIES
    start: int | None = None  # how the trial sets it going (`START_RUN`, `START_RUN_UP`), None: at rest
    release: int | None = None  # a mode the trial lets the box go in (index), with the load off
    predict: Prediction | Placement | None = None  # asked once the reader has played (Things to try)


def layout(t: MountsTrial) -> Layout:
    body = Body(t.mass, t.length, t.width, t.height)
    return Layout(body, t.span, t.track, t.drop, t.offset, math.radians(t.tilt), t.stiffness, t.shear_ratio, t.zeta)


def drive(t: MountsTrial) -> Drive:
    return Drive(
        t.excitation,
        t.rpm,
        t.unbalance,
        (t.at_x, 0.0, t.at_z),
        t.torque,
        ORDER,
        math.radians(t.crank),
        t.spin_inertia,
    )


def focus_tilt(t: MountsTrial) -> float:
    """The tilt (degrees) that focuses these mounts on the center of mass (NaN: none can)."""
    return math.degrees(layout(t).focus_tilt())


def focus_note(t: MountsTrial) -> str:
    """Under the mounts' boxes: the tilt that would decouple sway and roll."""
    if t.drop <= 0:
        return "Level with the center of mass (or above): no tilt is needed to decouple sway and roll."
    beta = focus_tilt(t)
    if not math.isfinite(beta):
        return "No tilt decouples sway and roll: the mounts are too far below, or too stiff across."
    return f"Tilting them {number(beta, 4)}° would decouple sway and roll."


# ------------------------------------------------------------------ the modes table


@dataclass(frozen=True)
class ModesView:
    frequencies: np.ndarray  # Hz, the six, ascending
    energy: np.ndarray  # (6 coordinates, 6 modes): each mode's kinetic energy's shares
    driven: np.ndarray  # (6): each mode's modal force over the largest
    names: tuple[str, ...]  # "roll 97 %, y 3 %"
    note: str


def modes_view(t: MountsTrial, rpm: float) -> ModesView:
    """The six modes at the disc's speed `rpm` (see the module)."""
    d = drive(t)
    m = spinning_modes(layout(t), d, rpm)
    load = d.load(max(rpm, 1e-9))
    phi = m.states[:6]
    force = np.abs(phi.conj().T @ load)
    driven = force / force.max() if force.max() > 0 else force
    names = tuple(m.name(i) for i in range(6))
    spin = t.spin_inertia > 0 and rpm > 0
    note = (
        f"At {number(rpm, 6)} rpm the disc's spin couples pitch and yaw: those modes whirl, and their frequencies "
        "move apart as it speeds up."
        if spin
        else "The disc stands still: its spin couples nothing."
        if t.spin_inertia > 0
        else ""
    )
    return ModesView(m.frequencies, m.energy, driven, names, note)


# ------------------------------------------------------------------ the Frequencies tab


@dataclass(frozen=True)
class Point:
    """A landed set of frequencies: at `x` (the quantity's display value), each mode's frequency and main
    coordinate, on the system `key` (the state but for that quantity)."""

    x: float
    frequencies: tuple[float, ...]
    dominant: tuple[int, ...]
    key: tuple


def key(t: MountsTrial) -> tuple:
    """What a point belongs to: the box and its mounts (and the disc, where it spins), all but the quantity the
    tab plots against."""
    field = AXES[t.against][0]
    fields = ["mass", "length", "width", "height", "offset", "span", "track", "drop", "tilt", "stiffness"]
    fields += ["shear_ratio"]
    if t.spin_inertia > 0:
        fields += ["rpm", "spin_inertia", "crank"]
    return (t.against, *(getattr(t, f) for f in fields if f != field))


def value(t: MountsTrial) -> float:
    """The quantity the tab plots against, in its display units."""
    field, scale, _, _ = AXES[t.against]
    return getattr(t, field) / scale


def with_value(t: MountsTrial, x: float) -> MountsTrial:
    field, scale, _, _ = AXES[t.against]
    values: dict[str, Any] = {field: x * scale}
    return replace(t, **values)


def point(t: MountsTrial) -> Point:
    """The six frequencies now, as a point to land (see the module)."""
    m = spinning_modes(layout(t), drive(t), t.rpm)
    dominant = tuple(int(np.argmax(m.energy[:, i])) for i in range(6))
    return Point(value(t), tuple(float(f) for f in m.frequencies), dominant, key(t))


@dataclass(frozen=True)
class FrequenciesView:
    by_coordinate: tuple[Curve, ...]  # the points now, a marker per main coordinate (x, y, z, roll, pitch, yaw)
    earlier: Curve  # points from before another change, faded
    curves: Curve  # the six frequencies swept (NaN between them), or empty
    load_line: Curve  # against the speed: where the load turns at the frequency (1× or 2×), or empty
    now: float  # the quantity now
    focus: float  # the focal tilt, against the tilt (NaN: none to show)
    x_range: tuple[float, float]
    y_top: float
    label: str
    note: str


def frequencies_view(t: MountsTrial, points: Sequence[Point], curves: bool) -> FrequenciesView:
    """The Frequencies tab (see the module)."""
    _, scale, unit, (lo, hi) = AXES[t.against]
    now = value(t)
    k = key(t)
    mine = [p for p in points if p.key == k]
    rest = [p for p in points if p.key != k and p.key[0] == t.against]
    by = []
    for c in range(6):
        at = [p.x for p in mine for d in p.dominant if d == c]
        fs = [f for p in mine for f, d in zip(p.frequencies, p.dominant) if d == c]
        by.append(Curve(np.array(at), np.array(fs)))
    earlier = Curve(
        np.array([p.x for p in rest for _ in p.frequencies]), np.array([f for p in rest for f in p.frequencies])
    )
    lo, hi = min(lo, now), max(hi, now)
    top = max(
        [max(p.frequencies) for p in mine + rest] + [float(spinning_modes(layout(t), drive(t), t.rpm).frequencies[-1])]
    )
    swept = Curve(np.empty(0), np.empty(0))
    load = Curve(np.empty(0), np.empty(0))
    xs = np.linspace(lo, hi, CURVE_POINTS)
    if curves:
        if t.against is Against.SPEED:
            freqs = np.array([spinning_modes(layout(t), drive(t), x).frequencies for x in xs])
        else:
            sw = SWEEP_OF[t.against]
            values = xs * scale if t.against is not Against.TILT else np.radians(xs)
            freqs, _ = sweep(layout(t), sw, values)
        top = max(top, float(np.nanmax(freqs)))
        swept = Curve(
            np.concatenate([np.append(xs, np.nan) for _ in range(6)]),
            np.concatenate([np.append(freqs[:, j], np.nan) for j in range(6)]),
        )
    if t.against is Against.SPEED:
        per = 1 if t.excitation is Excitation.UNBALANCE else ORDER
        load = Curve(np.array([lo, hi]), np.array([lo, hi]) * per / 60.0)
    focus = focus_tilt(t) if t.against is Against.TILT and t.drop > 0 else math.nan
    label = t.against.value + (f" ({unit})" if unit else "")
    note = (
        f"A point lands for each mode whenever {t.against.value.lower()} changes: change it (the box, a grip) and "
        "watch where the frequencies go. Each is colored by the coordinate with most of its mode's energy; where two "
        "come close, coupled modes veer apart and trade characters, decoupled ones cross."
    )
    if t.against is Against.SPEED:
        note += (
            " The line is the load's own frequency: where it crosses a mode, the speed is a critical speed."
            if t.excitation is Excitation.UNBALANCE
            else " The line is the torque's frequency, twice the speed's: where it crosses a mode, that mode is hit."
        )
    if math.isfinite(focus):
        note += f" Dashed: the focal tilt, {number(focus, 4)}°."
    return FrequenciesView(tuple(by), earlier, swept, load, now, focus, (lo, hi), 1.3 * top, label, note)


# ------------------------------------------------------------------ the Elastic center tab


@dataclass(frozen=True)
class Plane:
    box: Curve  # mm
    lines: Curve  # the mounts' lines of action
    mounts: Curve
    centre: Curve  # the plane's elastic center (empty: none)
    reach: float  # mm, half the view


@dataclass(frozen=True)
class CentreView:
    front: Plane  # the roll plane, y across, z up
    side: Plane  # the pitch plane, x across
    note: str


def centre_view(t: MountsTrial) -> CentreView:
    lay = layout(t)
    b = lay.body
    mounts = lay.mounts()
    roll, (px, pz) = plane_centres(mounts)
    planes = []
    for size, across, centre in ((b.width, 1, (0.0, roll)), (b.length, 0, (px, pz))):
        half, top = 500 * size, 500 * b.height
        box = Curve(np.array([-half, half, half, -half, -half]), np.array([-top, -top, top, top, -top]))
        lines, xs, zs = [], [], []
        for m in mounts:
            x0, z0 = 1000 * m.position[across], 1000 * m.position[2]
            xs.append(x0)
            zs.append(z0)
            a, c = m.axis[across], m.axis[2]
            lines += [[x0 - 600 * a, z0 - 600 * c], [x0 + 1200 * a, z0 + 1200 * c], [np.nan, np.nan]]
        pts = np.array(lines)
        cx, cz = centre
        mark = Curve(np.array([1000 * cx]), np.array([1000 * cz])) if math.isfinite(cx) and math.isfinite(cz) else None
        reach = max(half, top, abs(1000 * lay.drop) + 50) * 1.25
        planes.append(
            Plane(
                box,
                Curve(pts[:, 0], pts[:, 1]),
                Curve(np.array(xs), np.array(zs)),
                mark or Curve(np.empty(0), np.empty(0)),
                reach,
            )
        )
    note = (
        f"Front (above) and side (below). The roll plane's elastic center is at z = {_mm(roll)} mm; the pitch "
        f"plane's at x = {_mm(px)}, z = {_mm(pz)} mm, from the center of mass. Where a plane's is at the center of "
        "mass (the dot), its modes are pure."
    )
    return CentreView(planes[0], planes[1], note)


def _mm(x: float) -> str:
    return "none" if not math.isfinite(x) else number(round(1000 * x, 1) + 0.0, 6)


# ------------------------------------------------------------------ the Floor force tab


@dataclass(frozen=True)
class ForceView:
    mounts: tuple[Curve, ...]  # each mount's turn peaks against the speed
    total: Curve
    rigid: Curve  # the unbalance's own force (a bolted-down machine's), or empty
    theory: tuple[Curve, ...]  # the steady total and each mount's (empty unless asked for)
    modes: Curve  # vertical lines where the load turns at a mode's frequency
    rpm_range: tuple[float, float]
    y_range: tuple[float, float]  # log10
    note: str


def force_view(t: MountsTrial, rpm: np.ndarray, peaks: np.ndarray, theory: bool) -> ForceView:
    """The Floor force tab (see the module): `peaks` (len(rpm), 5) each whole turn's largest force, the four mounts'
    and the floor's total."""
    d = drive(t)
    top_rpm = max(float(rpm.max()) if rpm.size else 0.0, t.rpm, 600.0) * 1.1
    lo_rpm = 0.0
    xs = np.linspace(max(lo_rpm, 1.0), top_rpm, 300)
    unbalance = t.excitation is Excitation.UNBALANCE
    rigid = Curve(xs, t.unbalance * (TWO_PI * xs / 60.0) ** 2) if unbalance else Curve(np.empty(0), np.empty(0))
    theories: tuple[Curve, ...] = ()
    largest = [float(peaks.max()) if peaks.size else 0.0]
    if theory:
        sp = spectrum(layout(t), 0.0, d, xs)
        theories = (Curve(xs, sp.total), *(Curve(xs, sp.mounts[:, i]) for i in range(4)))
        largest.append(float(sp.mounts.max()))
    if unbalance and peaks.size:
        largest.append(float(rigid.y[np.searchsorted(xs, min(float(rpm.max()), xs[-1]))]))
    if unbalance and not peaks.size:
        largest.append(t.unbalance * (TWO_PI * t.rpm / 60.0) ** 2)
    if not unbalance:
        largest.append(t.torque / max(t.track, t.span))
    hi = max(max(largest), 1e-3) * 3.0
    per = 60.0 / (1 if unbalance else ORDER)  # rpm a Hz of the load
    still = layout(t).modes().frequencies
    mx, my = [], []
    for f in still:
        mx += [f * per, f * per, np.nan]
        my += [hi * 1e-4, hi, np.nan]
    peaks = peaks.reshape(-1, 5)
    mounts = tuple(Curve(rpm, np.maximum(peaks[:, i], 1e-12)) for i in range(4))
    total = Curve(rpm, np.maximum(peaks[:, 4], 1e-12))
    if unbalance:
        what = "the unbalance's own force, which a bolted-down machine would pass straight on (dashed)"
    else:
        what = "the torque, a couple: each mount carries its share though the four nearly cancel"
    note = (
        "Each whole turn's largest force on the floor, the four mounts' together (thick) and each one's, against the "
        f"speed, beside {what}. Run up or down to build it. Dotted: where the load turns at a mode's frequency (the "
        "disc standing still)."
    )
    return ForceView(
        mounts,
        total,
        rigid,
        theories,
        Curve(np.array(mx), np.array(my)),
        (0.0, top_rpm),
        (math.log10(hi * 1e-4), math.log10(hi)),
        note,
    )


# ------------------------------------------------------------------ the free-body diagram


def _v3(a) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in a)
    return x, y, z


@dataclass(frozen=True)
class Force3:
    """A force on the box: where it acts (m, from the center of mass, the box at rest), its vector (N), its label
    and its color (a theme role's name)."""

    name: str
    label: str
    at: tuple[float, float, float]
    vector: tuple[float, float, float]
    role: str


@dataclass(frozen=True)
class FreeBody3:
    forces: tuple[Force3, ...]
    net: Force3  # their sum, m times the center of mass's acceleration, at the center of mass
    moment: str  # their moment about the center of mass, as text
    scale: float  # display meters a newton


def magnification(live: LiveMounts, t: np.ndarray, y: np.ndarray) -> float:
    """How much the drawing magnifies the motion: the largest swing of a corner in the last PEAK_SECONDS (`t`, `y`
    the record's window, its first six columns the box's coordinates) or now, drawn at SWING; at least 1, at most
    MAX_MAGNIFICATION."""
    body = live.layout.body
    reach = 0.5 * math.hypot(body.length, body.width, body.height)
    q = np.vstack([y[t >= live.t - PEAK_SECONDS][:, :6], np.asarray(live.q)[None, :6]])
    peak = float(np.max(np.linalg.norm(q[:, :3], axis=1) + reach * np.linalg.norm(q[:, 3:], axis=1)))
    return min(max(SWING / peak, 1.0), MAX_MAGNIFICATION) if peak > 0 else 1.0


def free_body(live: LiveMounts, scale: ArrowScale | None = None) -> FreeBody3:
    """The forces on the box now (see the module)."""
    lay = live.layout
    rows = []
    for i, (m, f) in enumerate(zip(lay.mounts(), live.mount_forces())):
        on_box = -f  # the floor's push back through the mount
        rows.append(
            Force3(
                f"mount{i + 1}",
                f"mount {i + 1} = {fmt(float(np.linalg.norm(on_box)), 'N')}",
                _v3(m.position),
                _v3(on_box),
                f"mass.{i}",
            )
        )
    Q = live.load()
    d = live.drive
    if d.kind is Excitation.UNBALANCE:
        F = Q[:3]
        rows.append(
            Force3(
                "load",
                f"unbalance = {fmt(float(np.linalg.norm(F)), 'N')}",
                _v3(d.at),
                _v3(F),
                "force",
            )
        )
    else:
        T = float(Q[3:] @ d.axis())
        rows.append(Force3("load", f"torque = {fmt(abs(T), 'N·m')}", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "force"))
    total = np.sum([r.vector for r in rows], axis=0)
    moment = np.sum([np.cross(r.at, r.vector) for r in rows[:-1]], axis=0) + Q[3:]
    # a sum that cancels is round-off (pitch let go, the disc spinning: 2×10⁻¹⁵ N of N), shown as the 0 it is
    if np.linalg.norm(total) <= ROUND_OFF * sum(float(np.linalg.norm(r.vector)) for r in rows):
        total = np.zeros(3)
    moments = sum(float(np.linalg.norm(np.cross(r.at, r.vector))) for r in rows[:-1]) + float(np.linalg.norm(Q[3:]))
    if np.linalg.norm(moment) <= ROUND_OFF * moments:
        moment = np.zeros(3)
    net = Force3(
        "net",
        f"m a = {fmt(float(np.linalg.norm(total)), 'N')}",
        (0.0, 0.0, 0.0),
        _v3(total),
        "strong",
    )
    largest = max(float(np.linalg.norm(r.vector)) for r in (*rows, net))
    s = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody3(tuple(rows), net, f"I α = {fmt(float(np.linalg.norm(moment)), 'N·m')}", s)


# ------------------------------------------------------------------ the readout


def readout(live: LiveMounts) -> str:
    if live.held:
        return "Held by the hand: let go and it swings in its modes."
    rpm = live.rpm
    if live.ramping:
        way = "up" if live.target > live.omega else "down"
        return f"Running {way}: {rpm:.0f} rpm."
    if rpm <= 0:
        return "The disc stands still. Pull the box and let go, click a mode in the table, or Run up."
    d = live.drive
    if d.kind is Excitation.UNBALANCE:
        pull = d.unbalance * (TWO_PI * rpm / 60.0) ** 2
        return f"At {rpm:.0f} rpm the unbalance pulls {fmt(pull, 'N')} (mₑeΩ²), turning about the disc's axis."
    return f"At {rpm:.0f} rpm the torque, {fmt(d.torque, 'N·m')}, rocks the box twice a turn."
