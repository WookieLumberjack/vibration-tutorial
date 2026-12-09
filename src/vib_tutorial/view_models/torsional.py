"""What the Torsional vibration page shows (#478 Phase 5), worked out from the live train with no Qt: one function
per panel.

- `drawing`: the train side on, in a frame that turns with it (#478 item 2): each disk where it sits on its
  shaft, a mark on its face turned by its twist (θ_i/s_i less the motor's), magnified by `TwistScale` so the
  largest twist of the last seconds shows about `TWIST_ROOM`; each link colored by the torque it carries; a mesh's
  far shaft lower by the two gears' radii; and the motor's angle for the dial.
- `free_body`: the picked disk cut free, seen end on: the torques on it as arcs (each shaft's, the motor's or the
  load's, the pulsing torque, the hand's, its damper's), their sum J θ''.
- `criticals`: the interference diagram built from the run (#478 item 3): each order's swing as the tracker
  measured it, at the speed and frequency it was measured, and, asked for, the theory: the modes' flat lines,
  the orders' lines through the origin and where they cross.
- `response`: the picked link's swing against the motor's speed, as measured, and, asked for, the steady
  response worked out with the motor and the load as dampers (`TrainSimulator.damped`).
- `mode_shapes`: each mode's shape along the train referred to the motor's shaft, with the gears made rigid
  beside it where there's a mesh.
- `holzer_view`: Holzer's walk by hand: the reader's frequencies, each with the torque left over past the last
  disk (`HolzerLog`), and, asked for, the whole curve, its zeros the modes.
- `strip`: the picked link's torque (its band) and the motor's speed against time.
- `readout`: what the run is doing now, in words.

Working on it: Qt-free (the package's docstring); `tests/test_live_train.py` checks the panels with the live
model.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.torsional import TWO_PI, DriveTrain, Mesh, forced_response, holzer, modes, order_lines
from ..core.torsional import criticals as crossings
from ..core.torsional_run import TrainSimulator
from .free_body import Arrow, ArrowScale, FreeBody, Outline, arrow, turn_scale
from .live_train import LiveTrain
from .text import fmt, number

TWIST_ROOM = 0.6  # rad: the largest twist of the last seconds shows turned this far
SPACING = 1.0  # between disks along the drawing
LARGEST_DISK = 0.42  # the heaviest disk's radius, in the drawing's units


# ----------------------------------------------------------------- what the reader edits
HAND_REACH = 0.5  # drawing units: a disk dragged this far, the hand gives the motor's breakdown torque
MOST_DISCS = 12


def fmt_torque(t: float) -> str:
    return fmt(t, "N·m", largest="k", smallest="")


def hand_torque(breakdown: float, drag: float) -> float:
    """The hand's torque on a disk dragged `drag` up (drawing units; + with the turning): the motor's breakdown
    torque at HAND_REACH, enough to twist any shaft the motor can drive."""
    return breakdown * drag / HAND_REACH


def element_names(train: DriveTrain) -> list[str]:
    """The picker's items: 2i a disk, 2i + 1 the link after it."""
    out = []
    for i, d in enumerate(train.discs):
        out.append(f"Disk {i + 1}: {d.name}")
        if i < len(train.links):
            link = train.links[i]
            if isinstance(link, Mesh):
                out.append(f"  Gear mesh {link.teeth_in}:{link.teeth_out}")
            else:
                out.append(f"  Shaft: {link.name}")
    return out


@dataclass(frozen=True)
class Box:
    """One of the picked element's two boxes: its label, unit, value as shown, the field's scale (SI = shown ×
    scale), range, decimals and tooltip."""

    label: str
    unit: str
    value: float
    scale: float
    low: float
    high: float
    decimals: int
    tip: str


TIPS = {
    "inertia": "<p>The disk's polar moment of inertia J about its shaft. Changed as it runs, its angular momentum "
    "J θ̇ is kept: heavier, it turns slower at once.</p>",
    "disc_damping": "<p>A damper from the disk to ground: a fan's or pump's load rising with speed, or windage. "
    "It damps every mode the disk swings in.</p>",
    "stiffness": "<p>The shaft's (or coupling's) torsional stiffness: torque per radian of twist, GJ/L for a plain "
    "shaft. Changed as it runs, it keeps its twist, so its strain energy jumps by ½Δk·twist².</p>",
    "shaft_damping": "<p>The shaft's damping: torque per rad/s of twist rate. A rubber coupling has a lot; steel "
    "very little.</p>",
    "mesh_stiffness": "<p>The mesh's stiffness along the line of action: the teeth bending and the contact "
    "flattening, about 14 N/µm per mm of face width for steel spur gears.</p>",
    "error": "<p>The transmission error: how far the far gear lags or leads where perfect teeth would put it, one "
    "harmonic at the tooth-pass frequency (teeth × speed). It drives the mesh as a stretch it imposes.</p>",
}


def element_boxes(train: DriveTrain, element: int) -> tuple[Box, Box]:
    """The picked element's two boxes: a disk's J and damping; a shaft's k and damping; a mesh's stiffness and
    transmission error."""
    i = element // 2
    if element % 2 == 0:
        d = train.discs[i]
        return (
            Box("Inertia J:", " kg·m²", d.inertia, 1.0, 1e-4, 1e4, 4, TIPS["inertia"]),
            Box("Damping to ground:", " N·m·s/rad", d.damping, 1.0, 0.0, 1e6, 2, TIPS["disc_damping"]),
        )
    link = train.links[i]
    if isinstance(link, Mesh):
        return (
            Box("Mesh stiffness:", " N/µm", link.stiffness / 1e6, 1e6, 1.0, 1e5, 1, TIPS["mesh_stiffness"]),
            Box("Transmission error:", " µm", link.error * 1e6, 1e-6, 0.0, 1e3, 2, TIPS["error"]),
        )
    return (
        Box("Stiffness k:", " kN·m/rad", link.stiffness / 1e3, 1e3, 0.01, 1e7, 2, TIPS["stiffness"]),
        Box("Damping c:", " N·m·s/rad", link.damping, 1.0, 0.0, 1e6, 2, TIPS["shaft_damping"]),
    )


def edited(train: DriveTrain, element: int, which: int, shown: float) -> DriveTrain:
    """`train` with the picked element's box `which` (0 or 1) set to `shown` (in the box's units)."""
    box = element_boxes(train, element)[which]
    value = shown * box.scale
    i = element // 2
    if element % 2 == 0:
        d = train.discs[i]
        d = dataclasses.replace(d, inertia=value) if which == 0 else dataclasses.replace(d, damping=value)
        return train.with_disc(i, d)
    link = train.links[i]
    if isinstance(link, Mesh):
        mesh = dataclasses.replace(link, stiffness=value) if which == 0 else dataclasses.replace(link, error=value)
        return train.with_link(i, mesh)
    shaft = dataclasses.replace(link, stiffness=value) if which == 0 else dataclasses.replace(link, damping=value)
    return train.with_link(i, shaft)


def order_names(train: DriveTrain) -> list[str]:
    """The excitation's orders, for its picker."""
    exc = train.excitation
    if exc is None:
        return []
    disc = train.discs[exc.disc].name
    return [f"{sig_order(o)}× on the {disc.lower()}" for o, _ in exc.harmonics]


def sig_order(order: float) -> str:
    return number(order, 3)


def with_amplitude(train: DriveTrain, harmonic: int, amplitude: float) -> DriveTrain:
    """`train` with its excitation's `harmonic` at `amplitude` N·m."""
    exc = train.excitation
    assert exc is not None, "a train with orders to set"
    h = list(exc.harmonics)
    h[harmonic] = (h[harmonic][0], amplitude)
    return train.with_(excitation=dataclasses.replace(exc, harmonics=tuple(h)))


def can_add(train: DriveTrain) -> bool:
    return train.n < MOST_DISCS


def can_remove(train: DriveTrain, disc: int) -> bool:
    """A disk can go if two stay and it isn't a gear (a mesh needs both)."""
    if train.n <= 2:
        return False
    near = train.links[disc - 1] if disc > 0 else None
    far = train.links[disc] if disc < len(train.links) else None
    return not isinstance(near, Mesh) and not isinstance(far, Mesh)


# ----------------------------------------------------------------- the train drawn
@dataclass(frozen=True)
class DiskShape:
    x: float
    y: float  # its shaft's height
    radius: float
    mark: float  # rad: the mark's angle on its face (0 up), the twist magnified
    name: str
    role: str


@dataclass(frozen=True)
class LinkShape:
    x0: float
    y0: float
    x1: float
    y1: float
    torque: float  # N·m, at its near disk
    share: float  # |torque| over the largest link's now: its color's strength
    mesh: bool
    name: str


@dataclass(frozen=True)
class Drawing:
    disks: tuple[DiskShape, ...]
    links: tuple[LinkShape, ...]
    angle: float  # rad: the motor's turn, for the dial
    rpm: float
    gain: float  # the twist's magnification


class TwistScale(ArrowScale):
    """The twist's magnification: the largest twist of the last seconds shows TWIST_ROOM (an `ArrowScale` on
    radians)."""

    def __init__(self) -> None:
        super().__init__(TWIST_ROOM)


def _radii(train: DriveTrain) -> np.ndarray:
    """Each disk's radius in the drawing: as its inertia's fourth root (a disk's J goes as r⁴), the heaviest
    LARGEST_DISK, none under a quarter of it."""
    j = np.array([d.inertia for d in train.discs])
    return LARGEST_DISK * np.clip((j / j.max()) ** 0.25, 0.25, 1.0)


def layout(train: DriveTrain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each disk sits (x, its shaft's y) and its radius: along the drawing, a mesh's far shaft lowered
    by the two gears' radii so they touch."""
    r = _radii(train)
    x = np.arange(train.n) * SPACING
    y = np.zeros(train.n)
    for i, link in enumerate(train.links):
        y[i + 1] = y[i]
        if isinstance(link, Mesh):
            x[i + 1] = x[i]  # the pinion under the bull gear
            x[i + 2 :] -= SPACING
            y[i + 1] = y[i] - (r[i] + r[i + 1])
    return x, y, r


def drawing(live: LiveTrain, scale: TwistScale | None = None, row: np.ndarray | None = None) -> Drawing:
    """The train side on at the latest row (or `row`, scrubbed): see the module."""
    train = live.train
    row = live.last() if row is None else row
    c = live.col
    n = train.n
    twist = np.array([row[c[f"twist{i}"]] for i in range(n)])
    largest = float(np.max(np.abs(twist)))
    gain = scale.update(live.t, largest) if scale is not None else (TWIST_ROOM / largest if largest > 0 else 0.0)
    x, y, r = layout(train)
    disks = tuple(
        DiskShape(float(x[i]), float(y[i]), float(r[i]), float(gain * twist[i]), d.name, f"mass.{i % 8}")
        for i, d in enumerate(train.discs)
    )
    torques = np.array([row[c[f"link{i}"]] for i in range(n - 1)])
    top = float(np.max(np.abs(torques))) if torques.size else 0.0
    links = []
    for i, link in enumerate(train.links):
        mesh = isinstance(link, Mesh)
        share = abs(float(torques[i])) / top if top > 0 else 0.0
        if mesh:  # the line of action: where the two gears touch
            links.append(
                LinkShape(x[i] - 0.15, y[i] - r[i], x[i] + 0.15, y[i] - r[i], float(torques[i]), share, True, link.name)
            )
        else:
            links.append(LinkShape(x[i], y[i], x[i + 1], y[i + 1], float(torques[i]), share, False, link.name))
    return Drawing(disks, tuple(links), float(row[c["angle"]]), float(row[c["rpm"]]), gain)


# ----------------------------------------------------------------- the free-body diagram
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _sub(i: int) -> str:
    """A link's number as a subscript, counted from 1 (the shaft out of the motor is T₁)."""
    return str(i).translate(SUBSCRIPTS)


def _far(train: DriveTrain, i: int) -> float:
    """Link i's torque on its far disk, per N·m on its near one (a mesh's r_out/r_in, a shaft's 1)."""
    link = train.links[i]
    return link.radius_out / link.base_radius if isinstance(link, Mesh) else 1.0


def free_body(live: LiveTrain, disc: int, scale: ArrowScale | None = None, row: np.ndarray | None = None) -> FreeBody:
    """Disk `disc` cut free, seen end on (see the module): + with the turning."""
    train = live.train
    row = live.last() if row is None else row
    c = live.col
    n = train.n
    rows: list[Arrow] = []
    if disc > 0:
        t = float(row[c[f"link{disc - 1}"]]) * _far(train, disc - 1)
        rows.append(arrow("near", f"T{_sub(disc)}", t, "structure", unit="N·m"))
    if disc < n - 1:
        rows.append(arrow("far", f"T{_sub(disc + 1)}", -float(row[c[f"link{disc}"]]), "structure", unit="N·m"))
    if disc == 0:
        rows.append(arrow("motor", "motor", float(row[c["motor"]]), "energy.added", unit="N·m"))
    if disc == n - 1:
        rows.append(arrow("load", "load", -float(row[c["load"]]), "energy.dissipated", unit="N·m"))  # kept + against
    rows.append(arrow("pulse", "pulsing", float(row[c[f"pulse{disc}"]]), "force", unit="N·m"))
    damping = train.discs[disc].damping
    if damping > 0:
        rows.append(arrow("damper", "cθ̇", -damping * float(row[c[f"speed{disc}"]]), "energy.friction", unit="N·m"))
    if row[c["hand"]] and int(row[c["hand_disc"]]) == disc:
        rows.append(arrow("hand", "hand", float(row[c["hand"]]), "muted", unit="N·m"))
    total = math.fsum(a.value for a in rows)
    rows.append(arrow("net", "Jθ̈", total, "strong", unit="N·m"))
    arcs = [
        Arrow(a.name, a.label, a.value, a.role, a.symbol, a.unit, (0.0, 0.0), (0.0, 1.0), 0.2 + 0.07 * i)
        for i, a in enumerate(rows)
    ]
    turn = turn_scale(scale, live.t, max(abs(a.value) for a in arcs))
    mark = float(row[c[f"twist{disc}"]])
    outline = Outline(
        lines=((0.0, 0.0, 0.6 * math.sin(mark), 0.6 * math.cos(mark)),), circles=((0.0, 0.0, 0.6),), pins=((0.0, 0.0),)
    )
    return FreeBody(tuple(arcs[:-1]), arcs[-1], 0.0, outline=outline, turn=turn)


# ----------------------------------------------------------------- the interference diagram, built by hand
@dataclass(frozen=True)
class OrderTrace:
    label: str
    order: float  # of the motor's speed
    rpm: np.ndarray  # where it was measured
    hz: np.ndarray  # the order's frequency there
    swing: np.ndarray  # N·m in the picked link


@dataclass(frozen=True)
class Theory:
    modes_hz: tuple[float, ...]
    lines: tuple[tuple[str, float], ...]  # (label, order)
    crossings: tuple[tuple[float, float, str], ...]  # (rpm, Hz, label)


@dataclass(frozen=True)
class CriticalsView:
    traces: tuple[OrderTrace, ...]
    theory: Theory | None
    top_rpm: float
    top_hz: float


def traces(live: LiveTrain, link: int) -> tuple[OrderTrace, ...]:
    """Each source's measured swing in `link`, point by point (see `OrderTracker`)."""
    tracker = live.tracker
    points = tracker.points
    rpm = np.array([p.rpm for p in points])
    out = []
    for a, src in enumerate(tracker.sources):
        swing = np.array([p.swing[a, link] for p in points]) if points else np.zeros(0)
        keep = np.isfinite(swing)
        out.append(OrderTrace(src.label, src.order, rpm[keep], src.order * rpm[keep] / 60.0, swing[keep]))
    return tuple(out)


def theory(train: DriveTrain, top_rpm: float) -> Theory:
    lines = tuple(order_lines(train))
    hz = tuple(md.freq_hz for md in modes(train))
    cross = tuple((c.rpm, c.freq_hz, c.label) for c in crossings(train, top_rpm, list(lines)))
    return Theory(hz, lines, cross)


def criticals(live: LiveTrain, link: int, top_rpm: float, show_theory: bool) -> CriticalsView:
    """The interference diagram (see the module): up to `top_rpm`, frequencies up to the fastest order there
    (or the modes, if the theory's shown)."""
    tr = traces(live, link)
    th = theory(live.train, top_rpm) if show_theory else None
    orders = [t.order for t in tr] or [1.0]
    top_hz = max(orders) * top_rpm / 60.0
    if th is not None and th.modes_hz:
        top_hz = max(top_hz, min(th.modes_hz[-1], 4.0 * top_hz))
    return CriticalsView(tr, th, top_rpm, top_hz)


@dataclass(frozen=True)
class ResponseView:
    traces: tuple[OrderTrace, ...]
    rpm: np.ndarray  # the theory's speeds (empty if not shown)
    theory: np.ndarray  # (source, speed): N·m in the picked link


def steady_response(sim: TrainSimulator, rpm: np.ndarray) -> np.ndarray:
    """(source, link, speed): each source's steady swing, the motor and the load as dampers at each speed (a
    `Recompute`'s job: a solve a speed)."""
    out = []
    for r in rpm:
        out.append(forced_response(sim.damped(float(r)), np.array([r])).torque[:, :, 0])
    return np.stack(out, axis=-1) if out else np.zeros((0, sim.n - 1, 0))


def response(
    live: LiveTrain, link: int, rpm: np.ndarray | None = None, steady: np.ndarray | None = None
) -> ResponseView:
    """The picked link's swing against speed: measured, and the steady response (`steady_response`) if given."""
    tr = traces(live, link)
    if rpm is None or steady is None:
        return ResponseView(tr, np.zeros(0), np.zeros((len(tr), 0)))
    return ResponseView(tr, rpm, steady[:, link, :])


# ----------------------------------------------------------------- the modes, and Holzer's walk by hand
@dataclass(frozen=True)
class ModeShape:
    hz: float
    zeta: float
    shape: np.ndarray  # each disk's swing referred to the motor's shaft, largest 1
    twist: np.ndarray  # each link's share of its strain energy
    rigid_hz: float | None  # the same mode with the gears rigid (None: it's the mesh's own, gone; or no mesh)


def mode_shapes(train: DriveTrain) -> tuple[ModeShape, ...]:
    """Each mode, with its frequency when the gears are made rigid beside it: the modes that twist the shafts
    keep theirs (in order); a mesh's own mode is gone (see the module)."""
    ms = modes(train)
    rigid: list[float] = []
    if train.meshes:
        try:
            rigid = [md.freq_hz for md in modes(train.rigid_gears())]
        except ValueError:  # nothing left to twist
            rigid = []
    out = []
    k = 0  # the shafts' modes so far
    for md in ms:
        r = None
        if not isinstance(train.links[md.link], Mesh) and train.meshes:
            r = rigid[k] if k < len(rigid) else None
            k += 1
        out.append(ModeShape(md.freq_hz, md.zeta, md.shape, md.twist, r))
    return tuple(out)


@dataclass(frozen=True)
class HolzerPoint:
    hz: float
    share: float  # the residual over Σ J ω²


@dataclass
class HolzerLog:
    """The frequencies the reader has walked the train at (Holzer by hand)."""

    points: list[HolzerPoint] = field(default_factory=list)

    def walk(self, train: DriveTrain, hz: float) -> HolzerPoint:
        point = HolzerPoint(hz, holzer(train, hz * TWO_PI).share)
        self.points.append(point)
        return point

    def clear(self) -> None:
        self.points.clear()


@dataclass(frozen=True)
class HolzerView:
    points: tuple[HolzerPoint, ...]
    hz: np.ndarray  # the curve's (empty if not shown)
    share: np.ndarray
    modes_hz: tuple[float, ...]  # the zeros, if shown


def holzer_view(train: DriveTrain, log: HolzerLog, top_hz: float, show_theory: bool) -> HolzerView:
    """The reader's walks and, asked for, the whole curve up to `top_hz` (see the module)."""
    if not show_theory:
        return HolzerView(tuple(log.points), np.zeros(0), np.zeros(0), ())
    hz = np.linspace(top_hz / 600.0, top_hz, 600)
    share = np.array([holzer(train, f * TWO_PI).share for f in hz])
    zeros = tuple(md.freq_hz for md in modes(train) if md.freq_hz <= top_hz)
    return HolzerView(tuple(log.points), hz, share, zeros)


# ----------------------------------------------------------------- the strip chart, and the readout
@dataclass(frozen=True)
class StripView:
    t: np.ndarray
    torque: np.ndarray  # the picked link's, N·m
    high: np.ndarray
    low: np.ndarray
    rpm: np.ndarray
    marks: tuple[float, ...]


def strip(live: LiveTrain, link: int, seconds: float = 5.0) -> StripView:
    t, y = live.record.window(seconds)
    c = live.col
    return StripView(
        t,
        y[:, c[f"link{link}"]],
        y[:, c[f"high{link}"]],
        y[:, c[f"low{link}"]],
        y[:, c["rpm"]],
        tuple(e for e in live.edits if t.size and e >= t[0]),
    )


def readout(live: LiveTrain, link: int) -> str:
    """The motor's speed (and where the drive is heading), and what the picked link carries: its torque on
    average over the last block's window and its latest measured swing."""
    sim = live.sim
    parts = [f"The motor turns at {number(sim.rpm, 4)} rpm"]
    if sim.motor.kind.name == "DRIVE":
        parts[0] += f", the drive set to {number(sim.set_rpm, 4)} rpm"
    parts[0] += "."
    t, y = live.record.window(0.25)
    if t.size:
        name = live.train.links[link].name
        mean = float(np.mean(y[:, live.col[f"link{link}"]]))
        hi = float(np.max(y[:, live.col[f"high{link}"]]))
        lo = float(np.min(y[:, live.col[f"low{link}"]]))
        parts.append(f"The {name.lower()} carries {fmt_torque(mean)}, swinging ±{fmt_torque(0.5 * (hi - lo))}.")
    return " ".join(parts)
