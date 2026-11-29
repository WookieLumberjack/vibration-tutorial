"""Deriving the equations' view model (#478 Phase 4): its state, and what each panel shows, without Qt.

The page's state is a `DerivingTrial` (its trials, `practice_state()` and `load_setup` all use one). It holds two
systems, picked by `system`: the disc rolling on a sliding block (`disc_block`, run live by
`live_disc_block.LiveDiscBlock`) and the double pendulum (`double_pendulum`, `live_double_pendulum`). Each panel
has a function here:

- `disc_info`, `pendulum_info`: the system's numbers under its boxes.
- `block_body`, `disc_body`: the forces on the block and on the disc now, each its own free-body diagram (+x), the
  contact force F<sub>t</sub> in both, equal and opposite; the disc's spin as an aside row (F<sub>t</sub>'s moment
  about its center, Jθ̈). `bob_bodies`: each bob cut free at its rods, drawn as it is (`free_body.Outline`), its
  weight, its rods' pulls along them and its mass times its acceleration in their own directions.
- The **Equations** tab: `disc_equations` and `pendulum_equations`, Lagrange's derivation stepped through with the
  page's numbers in the coordinates picked (rich text).
- The **Two ways** tab: `disc_two_ways` and `pendulum_two_ways`, the free-body diagrams' derivation beside
  Lagrange's, and `contact_view` / `pulls_view`: the force of constraint each needed and Lagrange didn't, worked
  out from the run's record (the contact force rolling takes, and the friction it needs; the rods' pulls).
- The Energy tab is the live models' `energy_view`.
- `GRIPS`: how the drawn bodies' grips set M, m, r, k₁, k₂, c₁, c₂ and L₁, L₂, m₁, m₂.

Working on it: Qt-free (the package's docstring). `tests/test_deriving_page.py` and `tests/test_view_models.py`
check the panels; the free-body diagrams' rows sum to the mass times the acceleration (a test checks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.disc_block import SPIN, Coordinates, DiscBlock, Shape, accelerations, contact
from ..core.double_pendulum import Angles, DoublePendulum, matrices, modes, newton
from ..core.double_pendulum import accelerations as swing_accelerations
from ..core.double_pendulum import damping as joint_damping
from ..core.practice import Placement, Prediction
from . import live_disc_block as ldb
from . import live_double_pendulum as ldp
from .free_body import ROOM, TURN, Arrow, ArrowScale, FreeBody, Outline, arrow, force, moment
from .grips import Grip
from .plot import Curve
from .text import entry, fmt
from .text import number as sig

TWO_PI = 2.0 * math.pi
DISC, PENDULUM = range(2)
SYSTEMS = ("A disc rolling on a sliding block", "A double pendulum")
TAB_EQUATIONS, TAB_TWO_WAYS, TAB_ENERGY = range(3)
SHAPES = tuple(Shape)
COORDINATES = tuple(Coordinates)
ANGLES = tuple(Angles)
CONSTRAINT_SECONDS = 10.0  # the Two ways tab's plot of the constraint forces: the last this many seconds
CONSTRAINT_POINTS = 1500  # at most this many samples of it worked out


@dataclass(frozen=True)
class DerivingTrial:
    name: str
    note: str
    system: int = DISC
    # the disc on the block
    block: float = 2.0  # kg, M
    disc: float = 1.0  # kg, m
    radius: float = 0.1  # m, r
    shape: Shape = Shape.DISC
    k1: float = 400.0  # N/m, the wall's spring
    c1: float = 1.0  # N·s/m
    k2: float = 200.0  # N/m, the axle's spring
    c2: float = 0.5  # N·s/m
    friction: float = 0.02  # μ under the block
    coordinates: Coordinates = Coordinates.RELATIVE
    # the double pendulum
    upper: float = 1.0  # kg, m₁
    lower: float = 1.0  # kg, m₂
    upper_length: float = 0.5  # m, L₁
    lower_length: float = 0.5  # m, L₂
    damping: float = 0.0  # N·m·s/rad, c at each joint
    gravity: float = 9.81
    angles: Angles = Angles.ABSOLUTE
    # how a trial starts it: the block's x and the disc's s (mm), or θ₁ and θ₂ (°), let go from rest; 0, 0 at rest
    pull1: float = 0.0
    pull2: float = 0.0
    tab: int = TAB_EQUATIONS
    predict: Prediction | Placement | None = None  # asked once the reader has played (Things to try)


def disc_block(t: DerivingTrial) -> DiscBlock:
    return DiscBlock(t.block, t.disc, t.radius, t.shape, t.k1, t.c1, t.k2, t.c2, t.friction)


def double_pendulum(t: DerivingTrial) -> DoublePendulum:
    return DoublePendulum(t.upper, t.lower, t.upper_length, t.lower_length, t.gravity, t.damping, t.damping)


def plucked(t: DerivingTrial) -> bool:
    return t.pull1 != 0 or t.pull2 != 0


def wrapped_degrees(angle: float) -> float:
    """An angle (rad) as the drawing shows it, in degrees within ±180 (a rod gone over the top comes round)."""
    return math.degrees(math.atan2(math.sin(angle), math.cos(angle)))


# ------------------------------------------------------------------ the numbers under the boxes


def disc_info(p: DiscBlock) -> str:
    f1, f2 = p.frequencies()
    a, b = p.separate_frequencies()
    return (
        f"J/r² = {sig(p.spin)} kg (J = {sig(p.inertia, 3)} kg·m²); f = {sig(f1)} and {sig(f2)} Hz (the block "
        f"alone {sig(a)} Hz, the disc on a held block {sig(b)} Hz). The floor holds the block with up to μN = "
        f"{sig(p.sliding)} N."
    )


def pendulum_info(p: DoublePendulum) -> str:
    slow, fast = modes(p)
    a, b = p.separate_frequencies()
    return (
        f"Small swings: f = {sig(slow.frequency)} and {sig(fast.frequency)} Hz (each rod alone as a simple "
        f"pendulum: {sig(a)} and {sig(b)} Hz)."
    )


# ------------------------------------------------------------------ the grips


GRIPS = {
    "block": Grip("block", 0.05, 100.0, per=0.15),  # the block's mass, its corner dragged up
    "disc": Grip("disc", 0.05, 100.0, per=0.15),  # the disc's mass, its ring dragged up
    "radius": Grip("radius", 0.02, 0.4, per=0.15),  # the disc's rim dragged out
    "k1": Grip("k1", 1.0, 1e5, per=0.1),
    "k2": Grip("k2", 1.0, 1e5, per=0.1),
    "c1": Grip("c1", 0.01, 1000.0, per=0.1, zero_below=0.02),
    "c2": Grip("c2", 0.01, 1000.0, per=0.1, zero_below=0.02),
    "upper": Grip("upper", 0.05, 100.0, per=0.4),
    "lower": Grip("lower", 0.05, 100.0, per=0.4),
    "upper_length": Grip("upper_length", 0.1, 2.0, per=0.5),
    "lower_length": Grip("lower_length", 0.1, 2.0, per=0.5),
}


# ------------------------------------------------------------------ the free-body diagrams


def _hand(rows: list[Arrow], held: bool) -> list[Arrow]:
    """While a hand holds the body still, its force balances the rest."""
    if held:
        rows.append(arrow("hand", "hand", -math.fsum(a.value for a in rows), "muted"))
    return rows


def _scaled(rows: list[Arrow], net: Arrow, aside: tuple[Arrow, ...], scale, aside_scale, t: float) -> FreeBody:
    largest = max(abs(a.value) for a in (*rows, net))
    s = scale.update(t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    big = max((abs(a.value) for a in aside), default=0.0)
    a = aside_scale.update(t, big) if aside_scale is not None else (1.0 / big if big > 0 else 0.0)
    return FreeBody(tuple(rows), net, s, aside, a)


def block_body(
    p: DiscBlock,
    z: np.ndarray,
    floor: float,
    stuck: bool,
    held: bool = False,
    scale: ArrowScale | None = None,
    t: float = 0.0,
) -> FreeBody:
    """The forces on the block (N, +x): the wall's spring and damper, the floor's friction, the axle's spring and
    damper pulling on the post, and the disc's push back along the top (−F<sub>t</sub>); the net m₁ẍ."""
    x, s, v, w = (float(a) for a in z[:4])
    s_ddot = 0.0 if held else accelerations(p, z, floor, stuck)[1]
    x_ddot = 0.0 if held or stuck else accelerations(p, z, floor, False)[0]
    rows = [
        arrow("wall spring", "k₁x", -p.k1 * x, "energy.potential"),
        arrow("wall damper", "c₁ẋ", -p.c1 * v, "energy.dissipated"),
        arrow("floor", "F", 0.0 if held else floor, "energy.friction"),
        arrow("axle spring", "k₂s", p.k2 * s, "energy.added"),
        arrow("axle damper", "c₂ṡ", p.c2 * w, "energy.dissipated"),
        arrow("contact", "−Fₜ", -contact(p, s_ddot), "force"),
    ]
    rows = _hand(rows, held)
    total = math.fsum(a.value for a in rows)
    net = arrow("net", "m₁ẍ", p.block * x_ddot if not held else total, "strong")
    body = _scaled(rows, net, (), scale, None, t)
    left, top, post = -0.5 * BLOCK_W, 0.5 * BLOCK_H, -0.5 * BLOCK_W + 0.06
    places = {
        "wall spring": (left, 0.05),
        "wall damper": (left, -0.07),
        "floor": (0.0, -0.5 * BLOCK_H),
        "axle spring": (post, POST_TOP),
        "axle damper": (post, POST_TOP - 0.12),
        "contact": (0.12, top),
        "hand": (0.3, 0.0),
        "net": (0.0, 0.0),
    }
    outline = Outline(
        lines=((post, top, post, POST_TOP + 0.04),),
        boxes=((left, -0.5 * BLOCK_H, 0.5 * BLOCK_W, 0.5 * BLOCK_H),),
    )
    return _in_plane(body, places, outline)


def disc_body(
    p: DiscBlock,
    z: np.ndarray,
    floor: float,
    stuck: bool,
    held: bool = False,
    scale: ArrowScale | None = None,
    aside_scale: ArrowScale | None = None,
    t: float = 0.0,
) -> FreeBody:
    """The forces on the disc (N, +x): the axle's spring and damper, and the block's push along its top, the contact
    force F<sub>t</sub> rolling takes; the net m₂(ẍ + s̈). Aside: F<sub>t</sub>'s moment about the disc's center,
    which spins it, Jθ̈ (N·m)."""
    _, s, _, w = (float(a) for a in z[:4])
    if held:
        x_ddot = s_ddot = 0.0
    else:
        x_ddot, s_ddot = accelerations(p, z, floor, stuck)
        if stuck:
            x_ddot = 0.0
    fc = contact(p, s_ddot)
    rows = [
        arrow("axle spring", "k₂s", -p.k2 * s, "energy.added"),
        arrow("axle damper", "c₂ṡ", -p.c2 * w, "energy.dissipated"),
        arrow("contact", "Fₜ", fc, "force"),
    ]
    rows = _hand(rows, held)
    total = math.fsum(a.value for a in rows)
    net = arrow("net", "m₂(ẍ + s̈)", p.disc * (x_ddot + s_ddot) if not held else total, "strong")
    spin = arrow("spin", "Jθ̈", -fc * p.radius, "structure", unit="N·m")
    body = _scaled(rows, net, (spin,), scale, aside_scale, t)
    r = DISC_R
    places = {
        "axle spring": (0.0, 0.07),
        "axle damper": (0.0, -0.07),
        "contact": (0.0, -r),
        "hand": (0.0, 0.2),
        "net": (0.0, 0.0),
    }
    # Fₜ at the foot turns the disc counterclockwise on the page by r·Fₜ: the spin's arc, about its center
    arc = moment("spin", "Jθ̈", fc * p.radius, "structure", (0.0, 0.0), math.pi / 2, 0.27)
    room = ROOM * aside_scale.room if aside_scale is not None else 1.0  # the arc's share of the spin's scale
    turn = TURN * body.aside_scale / room
    planar = _in_plane(body, places, Outline(circles=((0.0, 0.0, r),), pins=((0.0, 0.0),), role="mass.1"))
    return replace(planar, aside=(arc,), turn=turn)


BLOCK_W, BLOCK_H = 1.2, 0.36  # the block cut free, in the diagram's units
POST_TOP = 0.5  # its post's top, where the axle's spring and damper pull
DISC_R = 0.45  # the disc cut free


def _in_plane(body: FreeBody, places: dict[str, tuple[float, float]], outline: Outline) -> FreeBody:
    """A body whose forces all lie along x, drawn as it is: each force from where it acts, + to the right."""

    def placed(a: Arrow) -> Arrow:
        return replace(a, value=abs(a.value), at=places[a.name], direction=(1.0 if a.value >= 0 else -1.0, 0.0))

    return replace(body, arrows=tuple(placed(a) for a in body.arrows), net=placed(body.net), outline=outline)


@dataclass(frozen=True)
class BobForces:
    """The forces on each bob, as vectors in the plane (N, (x, y), y up), and each rod's pull along it (N, + a
    pull)."""

    rod1: np.ndarray  # rod 1's force on bob 1
    rod2: np.ndarray  # rod 2's force on bob 2 (bob 1 feels the opposite)
    pull1: float
    pull2: float


def _kinematics(p: DoublePendulum, th1, th2, w1, w2, a1, a2):
    """Each bob's acceleration (x, y), y up: bob 1 on its circle, bob 2 on bob 1's plus its own."""
    L1, L2 = p.upper_length, p.lower_length
    acc1 = L1 * a1 * np.array([np.cos(th1), np.sin(th1)]) + L1 * w1 * w1 * np.array([-np.sin(th1), np.cos(th1)])
    acc2 = acc1 + L2 * a2 * np.array([np.cos(th2), np.sin(th2)]) + L2 * w2 * w2 * np.array([-np.sin(th2), np.cos(th2)])
    return acc1, acc2


def bob_forces(p: DoublePendulum, z: np.ndarray, held: bool = False) -> BobForces:
    """What the rods do to the bobs at z = (θ₁, θ₂, θ̇₁, θ̇₂): each bob's mass times its acceleration, less its
    weight, is what its rods push it with (the rods are light: rod 2 pushes bob 1 back as hard as bob 2)."""
    th1, th2, w1, w2 = (float(a) for a in z[:4])
    a1, a2 = (0.0, 0.0) if held else swing_accelerations(p, th1, th2, w1, w2)
    if held:
        w1 = w2 = 0.0
    acc1, acc2 = _kinematics(p, th1, th2, w1, w2, a1, a2)
    up = np.array([0.0, p.gravity])
    rod2 = p.lower * (acc2 + up)
    rod1 = p.upper * (acc1 + up) + rod2
    u1 = np.array([-math.sin(th1), math.cos(th1)])  # from bob 1 toward the pivot
    u2 = np.array([-math.sin(th2), math.cos(th2)])  # from bob 2 toward bob 1
    return BobForces(rod1, rod2, float(rod1 @ u1), float(rod2 @ u2))


STUB = 0.5  # a rod's stub on a bob cut free (the diagram's units)
BOB = 0.11


def _bob(
    k: str,
    mass: float,
    gravity: float,
    rods: list[tuple[str, np.ndarray, np.ndarray]],
    acc: np.ndarray,
    held: bool,
    scale: ArrowScale | None,
    t: float,
) -> FreeBody:
    """Bob `k` cut free, drawn at 0 with its rods' stubs: its weight, each rod's pull along it, what else the rods
    and joints push it with (their dampers' push across, or the hand's holding it) and the sum, its mass times its
    acceleration. `rods`: each rod's (name, its force on the bob, the way along it from the bob)."""
    at = (0.0, 0.0)
    weight = np.array([0.0, -mass * gravity])
    rows = [force("weight", f"m{k}g", weight, at, "energy.potential")]
    along = np.zeros(2)
    for name, push, way in rods:
        pull = float(push @ way) * way
        along += pull
        rows.append(force(name, name, pull, at, "structure" if name == "rod 1" else "force"))
    rest = mass * acc - weight - along  # across the rods: the dampers', or the hand's
    if held:
        rows.append(force("hand", "hand", rest, at, "muted"))
    elif float(np.hypot(*rest)) > 1e-9 * mass * gravity:
        rows.append(force("dampers", "dampers", rest, at, "energy.dissipated"))
    net = force("net", f"m{k}a{k}", mass * acc, at, "strong")
    largest = max(a.value for a in (*rows, net))
    s = scale.update(t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    stubs = tuple((BOB * float(w[0]), BOB * float(w[1]), STUB * float(w[0]), STUB * float(w[1])) for _, _, w in rods)
    shape = Outline(lines=stubs, circles=((0.0, 0.0, BOB),), role="mass.0" if k == "₁" else "mass.1", room=1.8)
    return FreeBody(tuple(rows), net, s, outline=shape)


def bob_bodies(
    p: DoublePendulum,
    z: np.ndarray,
    held: bool = False,
    scales: tuple[ArrowScale, ArrowScale] | None = None,
    t: float = 0.0,
) -> tuple[FreeBody, FreeBody]:
    """Each bob cut free at its rods, as it is now: its weight straight down, each rod's pull along the rod (rod 2
    pulls bob 1 toward bob 2 as hard as it pulls bob 2 back), the joints' dampers' push across, or the hand's
    while it holds them, and the net, its mass times its acceleration (its centripetal part along the rods too)."""
    th1, th2, w1, w2 = (float(a) for a in z[:4])
    f = bob_forces(p, z, held)
    if held:
        acc1 = acc2 = np.zeros(2)
    else:
        acc1, acc2 = _kinematics(p, th1, th2, w1, w2, *swing_accelerations(p, th1, th2, w1, w2))
    u1 = np.array([-math.sin(th1), math.cos(th1)])  # from bob 1 toward the pivot
    u2 = np.array([-math.sin(th2), math.cos(th2)])  # from bob 2 toward bob 1
    s1, s2 = scales if scales is not None else (None, None)
    rods1 = [("rod 1", f.rod1, u1), ("rod 2", -f.rod2, -u2)]
    one = _bob("₁", p.upper, p.gravity, rods1, acc1, held, s1, t)
    two = _bob("₂", p.lower, p.gravity, [("rod 2", f.rod2, u2)], acc2, held, s2, t)
    return one, two


# ------------------------------------------------------------------ the constraint forces from the run


@dataclass(frozen=True)
class ConstraintView:
    curves: tuple[Curve, ...]  # each force against time (N)
    names: tuple[str, ...]
    note: str


def _strided(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    step = max(1, math.ceil(t.size / CONSTRAINT_POINTS))
    return t[::step], y[::step]


def contact_view(p: DiscBlock, t: np.ndarray, y: np.ndarray) -> ConstraintView:
    """The contact force rolling took over the record (N), and the friction coefficient it needs between the disc
    and the block, |F<sub>t</sub>|/m<sub>2</sub>g at its largest."""
    if t.size == 0:
        return ConstraintView((Curve.empty(),), ("Fₜ",), "Pluck it: the contact force the disc needs shows here.")
    t, y = _strided(t, y)
    c = ldb.COL
    M, C, K = p.matrices()
    q, qd = y[:, [c["x"], c["s"]]], y[:, [c["v"], c["w"]]]
    rhs = -qd @ C.T - q @ K.T
    rhs[:, 0] += y[:, c["floor"]]
    sliding = np.linalg.solve(M, rhs.T).T[:, 1]
    held = -(p.c2 * y[:, c["w"]] + p.k2 * y[:, c["s"]]) / (p.disc + p.spin)
    s_ddot = np.where(y[:, c["stuck"]] > 0, held, sliding)
    fc = -p.spin * s_ddot
    biggest = float(np.max(np.abs(fc)))
    if p.spin == 0:
        note = "A block that slides without turning: its top needs no grip, F<sub>t</sub> = 0."
    else:
        note = (
            f"The most rolling took: |F<sub>t</sub>| = {fmt(biggest, 'N')}, so the top must grip with μ ≥ "
            f"{sig(biggest / (p.disc * p.gravity))} (|F<sub>t</sub>|/m<sub>2</sub>g) or the disc slips. Lagrange's equations never needed it."
        )
    return ConstraintView((Curve(t, fc),), ("Fₜ",), note)


def pulls_view(p: DoublePendulum, t: np.ndarray, y: np.ndarray) -> ConstraintView:
    """The rods' pulls over the record (N): what holds the bobs to their circles, which Lagrange never needed."""
    if t.size == 0:
        e = Curve.empty()
        return ConstraintView((e, e), ("R₁", "R₂"), "Pluck it: the rods' pulls show here.")
    t, y = _strided(t, y)
    c = ldp.COL
    p1, p2 = np.empty(t.size), np.empty(t.size)
    for i, row in enumerate(y):
        f = bob_forces(p, row[[c["th1"], c["th2"], c["w1"], c["w2"]]])
        p1[i], p2[i] = f.pull1, f.pull2
    rest = (p.upper + p.lower) * p.gravity, p.lower * p.gravity
    note = (
        f"Hanging still, rod 1 holds both bobs up, {fmt(rest[0], 'N')}, and rod 2 the lower, {fmt(rest[1], 'N')}. "
        f"Swinging, they pull up to {fmt(float(p1.max()), 'N')} and {fmt(float(p2.max()), 'N')}: the bobs' turning "
        "takes it. Lagrange's equations never needed them."
    )
    return ConstraintView((Curve(t, p1), Curve(t, p2)), ("R₁", "R₂"), note)


# ------------------------------------------------------------------ the derivations as text


def num(value: float) -> str:
    return entry(float(value)).replace("-", "−")


def matrix_html(name: str, A: np.ndarray) -> str:
    """A 2 × 2 matrix as a bracketed table, its coupling (off-diagonal) entries in bold."""

    def cell(i: int, j: int) -> str:
        text = num(A[i, j])
        return f"<b>{text}</b>" if i != j and text != "0" else text

    bracket = "<td rowspan='2' valign='middle'><span style='font-size:22pt; font-weight:200'>{}</span></td>"
    rows = [
        f"<td align='right'>{cell(i, 0)}</td><td>&nbsp;&nbsp;</td><td align='right'>{cell(i, 1)}</td>" for i in range(2)
    ]
    return (
        f"<table cellspacing='0' cellpadding='1'><tr><td rowspan='2' valign='middle'>{name} =&nbsp;</td>"
        f"{bracket.format('[')}{rows[0]}{bracket.format(']')}</tr><tr>{rows[1]}</tr></table>"
    )


def matrices_html(named: list[tuple[str, np.ndarray]]) -> str:
    """Matrices two to a line."""
    rows = [named[i : i + 2] for i in range(0, len(named), 2)]
    return (
        "<table>"
        + "".join(
            "<tr>"
            + "".join(f"<td valign='middle'>{matrix_html(n, A)}</td><td>&nbsp;&nbsp;</td>" for n, A in r)
            + "</tr>"
            for r in rows
        )
        + "</table>"
    )


def entries(letter: str, symbols: tuple[str, str, str], A: np.ndarray) -> str:
    """M₁₁ = m₁ + m₂ = 3, M₁₂ = …: each entry in symbols and in numbers (once, where they're the same)."""
    return ", ".join(
        f"{letter}{ij} = {s}" + ("" if s == num(v) else f" = {num(v)}")
        for ij, s, v in zip(("₁₁", "₁₂", "₂₂"), symbols, (A[0, 0], A[0, 1], A[1, 1]), strict=True)
    )


def frequencies_html(M: np.ndarray, K: np.ndarray) -> str:
    """det(K − ω²M) = 0 as a quadratic in ω², with the page's numbers, and its roots."""
    a = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    b = M[0, 0] * K[1, 1] + M[1, 1] * K[0, 0] - M[0, 1] * K[1, 0] - M[1, 0] * K[0, 1]
    c = K[0, 0] * K[1, 1] - K[0, 1] * K[1, 0]
    root = math.sqrt(max(b * b - 4 * a * c, 0.0))
    w2 = sorted(((b - root) / (2 * a), (b + root) / (2 * a)))
    f = [math.sqrt(max(x, 0.0)) / TWO_PI for x in w2]
    return (
        "<p>det(K − ω²M) = 0 is a quadratic in ω²: "
        f"<b>{sig(a, 4)} ω⁴ − {sig(b, 4)} ω² + {sig(c, 4)} = 0</b>, so ω² = {sig(w2[0], 4)} and {sig(w2[1], 4)} "
        f"(rad/s)², <b>f = {sig(f[0])} and {sig(f[1])} Hz</b>.</p>"
    )


def _disc_names(coords: Coordinates) -> tuple[str, str]:
    return ("x", "s") if coords is Coordinates.RELATIVE else ("x", "X")


def disc_equations(p: DiscBlock, coords: Coordinates) -> str:
    """Lagrange's derivation for the disc on the block, step by step with the page's numbers."""
    M, C, K = p.matrices(coords)
    q1, q2 = _disc_names(coords)
    beta = SPIN[p.shape]
    rel = coords is Coordinates.RELATIVE
    html = ["<h3>1. The coordinates</h3>"]
    if rel:
        html.append(
            "<p>The block's x from where the wall's spring is slack, and the disc's travel s along the block from "
            "where its axle's spring is slack. Rolling, the disc's foot doesn't slide on the block, so it turns "
            "θ = s/r: one coordinate for its two motions. Its center moves ẋ + ṡ.</p>"
        )
    else:
        html.append(
            "<p>Each body from where it rests: the block's x and the disc's center X. The disc's travel on the "
            "block is s = X − x, and rolling it turns θ = (X − x)/r.</p>"
        )
    spin = (
        "no spin: a block that slides (J = 0)"
        if beta == 0
        else f"J = {'½' if beta == 0.5 else ''}m₂r² = {sig(p.inertia, 3)} kg·m², so J/r² = {sig(p.spin)} kg"
    )
    html.append("<h3>2. The energies</h3>")
    if rel:
        html.append(
            "<p align='center'><b>T = ½m₁ẋ² + ½m₂(ẋ + ṡ)² + ½Jθ̇²</b>, with θ̇ = ṡ/r: the last is ½(J/r²)ṡ²</p>"
            "<p align='center'><b>V = ½k₁x² + ½k₂s²</b>, &nbsp; <b>D = ½c₁ẋ² + ½c₂ṡ²</b></p>"
        )
    else:
        html.append(
            "<p align='center'><b>T = ½m₁ẋ² + ½m₂Ẋ² + ½(J/r²)(Ẋ − ẋ)²</b></p>"
            "<p align='center'><b>V = ½k₁x² + ½k₂(X − x)²</b>, &nbsp; <b>D = ½c₁ẋ² + ½c₂(Ẋ − ẋ)²</b></p>"
        )
    html.append(f"<p>For {p.shape.value.lower()}, {spin}: r itself never appears.</p>")
    html.append(
        "<h3>3. The generalized forces</h3>"
        f"<p>The floor's friction F acts on the block. Moving δ{q1} with {q2} held, the block moves δx and F does "
        f"F δx; moving δ{q2} alone, the block stays put and it does nothing: <b>Q = (F, 0)</b>. The contact force "
        "between the disc and the block does no work at all: the disc's foot doesn't slide.</p>"
    )
    if rel:
        m_sym = ("m₁ + m₂", "m₂", "m₂ + J/r²")
        k_sym = ("k₁", "0", "k₂")
        c_sym = ("c₁", "0", "c₂")
    else:
        m_sym = ("m₁ + J/r²", "−J/r²", "m₂ + J/r²")
        k_sym = ("k₁ + k₂", "−k₂", "k₂")
        c_sym = ("c₁ + c₂", "−c₂", "c₂")
    html += [
        "<h3>4. Lagrange's equations</h3>",
        f"<p>T, V and D are quadratic already, so M, C and K are their Hessians: "
        f"{entries('M', m_sym, M)}; {entries('C', c_sym, C)}; {entries('K', k_sym, K)}.</p>",
        matrices_html([("M", M), ("K", K), ("C", C)]),
        "<p>" + _coupling(M, K) + "</p>",
        "<h3>5. The frequencies</h3>",
        frequencies_html(M, K),
    ]
    a, b = p.separate_frequencies()
    html.append(
        f"<p>With the disc held on the block the block alone would swing at {sig(a)} Hz; with the block held, the "
        f"disc at {sig(b)} Hz. Coupled, they split.</p>"
    )
    return "".join(html)


def _coupling(M: np.ndarray, K: np.ndarray) -> str:
    m, k = abs(M[0, 1]) > 1e-12, abs(K[0, 1]) > 1e-12
    if m and k:
        return "Both M and K couple the coordinates."
    if m:
        return "M couples the coordinates (dynamic coupling) and K doesn't."
    if k:
        return "K couples the coordinates (static coupling) and M doesn't."
    return "Neither couples them: each coordinate moves on its own."


def disc_two_ways(p: DiscBlock) -> str:
    """The free-body diagrams' derivation for the disc on the block, beside Lagrange's."""
    return (
        "<h3>1. Cut the bodies apart</h3>"
        "<p>The disc feels its axle's spring −k₂s and damper −c₂ṡ, and at its foot the block's push along the top, "
        "the contact force F<sub>t</sub> (unknown), with the block's push up, m₂g. The block feels the wall's spring −k₁x and "
        "damper −c₁ẋ, the floor's friction F and push up N, the axle's spring and damper the other way, +k₂s and "
        "+c₂ṡ, and the disc's push back, −F<sub>t</sub> along the top and m₂g down.</p>"
        "<h3>2. Newton and Euler, body by body</h3>"
        "<ul><li>The disc along x: <b>m₂(ẍ + s̈) = F<sub>t</sub> − k₂s − c₂ṡ</b></li>"
        "<li>The disc's spin about its center: <b>Jθ̈ = −F<sub>t</sub>r</b>, and rolling θ̈ = s̈/r, so <b>F<sub>t</sub> = −(J/r²)s̈</b></li>"
        "<li>The block along x: <b>m₁ẍ = −k₁x − c₁ẋ + F + k₂s + c₂ṡ − F<sub>t</sub></b></li></ul>"
        "<p>Three equations, three unknowns: ẍ, s̈ and F<sub>t</sub> (and up and down, N = (m₁ + m₂)g).</p>"
        "<h3>3. Eliminate the contact force</h3>"
        "<p>Put F<sub>t</sub> into the disc's equation: <b>m₂ẍ + (m₂ + J/r²)s̈ + c₂ṡ + k₂s = 0</b>, Lagrange's second row. Add "
        "the disc's equation to the block's and F<sub>t</sub> and the axle's forces cancel: <b>(m₁ + m₂)ẍ + m₂s̈ + c₁ẋ + k₁x = F"
        "</b>, Lagrange's first. The same equations; Lagrange's came without F<sub>t</sub> because it does no work.</p>"
        f"<p>Here J/r² = {sig(p.spin)} kg. The plot below takes F<sub>t</sub> from the run itself: what the free-body diagrams "
        "had to solve for.</p>"
    )


TH1, TH2 = "θ<sub>1</sub>", "θ<sub>2</sub>"
W1, W2 = "θ̇<sub>1</sub>", "θ̇<sub>2</sub>"
A1, A2 = "θ̈<sub>1</sub>", "θ̈<sub>2</sub>"
M1, M2, L1, L2 = "m<sub>1</sub>", "m<sub>2</sub>", "L<sub>1</sub>", "L<sub>2</sub>"


def _pendulum_names(angles: Angles) -> tuple[str, str]:
    return (TH1, TH2) if angles is Angles.ABSOLUTE else (TH1, "φ")


def _pendulum_coordinates(angles: Angles) -> str:
    text = (
        f"<p>Each rod's angle from the vertical, {TH1} and {TH2}. The bobs sit at x<sub>1</sub> = {L1} sin {TH1}, "
        f"y<sub>1</sub> = −{L1} cos {TH1} and x<sub>2</sub> = x<sub>1</sub> + {L2} sin {TH2}, y<sub>2</sub> = "
        f"y<sub>1</sub> − {L2} cos {TH2} (y up from the pivot)."
    )
    if angles is Angles.RELATIVE:
        text += f" The coordinates are {TH1} and the elbow's bend φ = {TH2} − {TH1}."
    return text + "</p>"


def pendulum_equations(p: DoublePendulum, angles: Angles) -> str:
    """Lagrange's derivation for the double pendulum, whole and for small swings, with the page's numbers."""
    m = matrices(p, angles)
    C = joint_damping(p, angles)
    q1, q2 = _pendulum_names(angles)
    if angles is Angles.ABSOLUTE:
        m_sym = (f"({M1} + {M2}){L1}²", f"{M2}{L1}{L2}", f"{M2}{L2}²")
        k_sym = (f"({M1} + {M2})g{L1}", "0", f"{M2}g{L2}")
    else:
        m_sym = (f"({M1} + {M2}){L1}² + 2{M2}{L1}{L2} + {M2}{L2}²", f"{M2}{L1}{L2} + {M2}{L2}²", f"{M2}{L2}²")
        k_sym = (f"({M1} + {M2})g{L1} + {M2}g{L2}", f"{M2}g{L2}", f"{M2}g{L2}")
    slow, fast = modes(p)
    named = [("M", m.M), ("K", m.K)] + ([("C", C)] if np.any(C) else [])
    html = [
        "<h3>1. The coordinates</h3>",
        _pendulum_coordinates(angles),
        "<h3>2. The energies</h3>",
        f"<p>Differentiating the positions, v<sub>1</sub>² = {L1}²{W1}² and v<sub>2</sub>² = {L1}²{W1}² + "
        f"2{L1}{L2} cos({TH1} − {TH2}){W1}{W2} + {L2}²{W2}², so</p>"
        f"<p align='center'><b>T = ½({M1} + {M2}){L1}²{W1}² + {M2}{L1}{L2} cos({TH1} − {TH2}) {W1}{W2} + "
        f"½{M2}{L2}²{W2}²</b></p>"
        f"<p align='center'><b>V = −({M1} + {M2})g{L1} cos {TH1} − {M2}g{L2} cos {TH2}</b></p>"
        "<p>Unlike the disc's, T depends on the angles too: its cross term carries the cosine of the rods' angle "
        "apart. The joints' dampers make D = ½c₁" + W1 + "² + ½c₂(" + W2 + " − " + W1 + ")².</p>",
        "<h3>3. Lagrange's equations, whole</h3>",
        f"<ul><li><b>({M1} + {M2}){L1}²{A1} + {M2}{L1}{L2}(cos Δ {A2} + sin Δ {W2}²) + ({M1} + {M2})g{L1} sin "
        f"{TH1} = Q<sub>1</sub></b></li>"
        f"<li><b>{M2}{L2}²{A2} + {M2}{L1}{L2}(cos Δ {A1} − sin Δ {W1}²) + {M2}g{L2} sin {TH2} = Q<sub>2</sub></b>"
        f"</li></ul><p>with Δ = {TH1} − {TH2} and Q the dampers', −∂D/∂θ̇. No rod's pull appears: the coordinates "
        "keep the rods' lengths, so the forces that do it do no work.</p>",
        "<h3>4. Small swings</h3>",
        f"<p>Near the bottom cos Δ ≈ 1, sin θ ≈ θ, and the squared rates are second order: M is T's Hessian at "
        f"rest and K is V's. In ({q1}, {q2}): {entries('M', m_sym, m.M)}; {entries('K', k_sym, m.K)}.</p>",
        matrices_html(named),
        "<p>" + _coupling(m.M, m.K) + "</p>",
        "<h3>5. The frequencies</h3>",
        frequencies_html(m.M, m.K),
        f"<p>The slower mode swings the rods together, {TH2} = {sig(slow.ratio)} {TH1}; the faster against each "
        f"other, {TH2} = {sig(fast.ratio)} {TH1}.</p>".replace("-", "−"),
    ]
    return "".join(html)


def pendulum_two_ways(p: DoublePendulum) -> str:
    """The free-body diagram's derivation for the double pendulum, the rods' pulls found and eliminated."""
    rows = newton(p)
    return (
        "<h3>1. Cut each bob free</h3>"
        f"<p>Bob 2 feels its weight {M2}g and rod 2's pull R<sub>2</sub>, toward bob 1. Bob 1 feels its weight, "
        "rod 1's pull R<sub>1</sub> toward the pivot, and rod 2's pull R<sub>2</sub> toward bob 2. Four unknowns: "
        f"{A1}, {A2}, R<sub>1</sub> and R<sub>2</sub>.</p>"
        "<h3>2. The accelerations</h3>"
        f"<p>Bob 1 moves on a circle: {L1}{A1} across rod 1 and {L1}{W1}² toward the pivot. Bob 2's acceleration is "
        f"bob 1's plus its own circle about bob 1: {L2}{A2} across rod 2 and {L2}{W2}² along it.</p>"
        "<h3>3. Newton, across the rods</h3>"
        f"<p>Bob 2 across its rod, where R<sub>2</sub> has no part: <b>{M2}({L2}{A2} + {L1}{A1} cos Δ − "
        f"{L1}{W1}² sin Δ) = −{M2}g sin {TH2}</b>. Bob 1 across rod 1, where R<sub>2</sub> does pull: "
        f"<b>{M1}{L1}{A1} = −{M1}g sin {TH1} − R<sub>2</sub> sin Δ</b>, and R<sub>2</sub> comes from bob 2 along "
        "its rod. R<sub>1</sub> is left in bob 1's equation along rod 1: it never enters the motion.</p>"
        "<h3>4. Small swings, and Lagrange's</h3>"
        f"<p>Linearized, the two rows are {M1}{L1}{A1} + ({M1} + {M2})g{TH1} − {M2}g{TH2} = 0 and "
        f"{M2}{L1}{A1} + {M2}{L2}{A2} + {M2}g{TH2} = 0: right, but not symmetric (here M's rows "
        f"{num(rows.M[0, 0])}, {num(rows.M[0, 1])} and {num(rows.M[1, 0])}, {num(rows.M[1, 1])}). {L1} times their "
        f"sum (both bobs' moments about the pivot) and {L2} times the second (bob 2's about the elbow) are "
        "Lagrange's, symmetric. The plot below takes the rods' pulls from the run: what the free-body diagrams "
        "had to find.</p>"
    )
