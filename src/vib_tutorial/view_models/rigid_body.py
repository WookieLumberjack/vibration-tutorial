"""3D rigid body's view model (#478 Phase 4): its state, and what each panel shows, without Qt.

The page's state is a `RigidTrial` (its trials, `practice_state()` and `load_setup` all use one): the body (a
shape, its size and mass, a point mass and where it sits), how it is let go (spun about a principal axis, nudged
off it, turned by Euler's angles), the kick the *Kick* button gives, the view's options and the tabs' settings.
The page runs a `live_rigid_body.LiveRigidBody` built from it, and each panel has a function here:

- `info(body)`: the moments and where G is, under the boxes.
- `axes_view(body, R)`: the **Principal axes** tab, built by hand: a frame turned in the body (its axes R's
  columns, in the body's) sees the tensor as RᵀIR; how far it is from diagonal, and whether it has clicked onto
  the principal axes.
- `components_note(show, frame, kicked)`: the **Components** tab's line under its plot (the plot itself is
  `view_models/components.series`).
- The **Energy** tab is `live_rigid_body.energy_view`'s.
- `orientation_view(q, L, body, t)`: the **Orientation** tab's numbers: B, Euler's angles and their rates, the
  quaternion's turn and axis, the homogeneous transform, the point mass carried through it. `drift_note(d, h)`:
  the same tab's stepping three ways (`rigid_body.compare`).
- `readout(...)`: the line under the body.
- `kick_impulse(axis, size)`, `drag_kick(...)`, `GRIPS`, `side_dragged`: how the Kick button, a drag on the body
  and the grips act.

Working on it: Qt-free (the package's docstring). `tests/test_rigid_body_page.py` checks the panels through the
page, `tests/test_readiness.py` their plainness.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from ..core import rotation
from ..core.practice import Prediction
from ..core.rigid_body import Body, Drift, Shape, Torque, in_frame, products_share, snapped
from .components import SHOW_I, SHOW_L, SHOW_W
from .grips import Grip
from .text import fmt
from .text import number as sig

TAB_AXES, TAB_COMPONENTS, TAB_ENERGY, TAB_ORIENTATION = range(4)
SHAPES = tuple(Shape)
PATHS = ("In space", "On the body", "Both", "None")  # where the view traces ω's direction
PATH_SPACE, PATH_BODY, PATH_BOTH, PATH_NONE = range(4)
SPIN_AXES = ("Principal axis 1 (least I)", "Principal axis 2 (middle I)", "Principal axis 3 (greatest I)")
KICKS = ("About space's X", "About space's Y", "About space's Z", "About the body's x", "About the body's y",
         "About the body's z")  # fmt: skip
DRIFT_STEPS = (("1/20 of a turn", 20), ("1/50 of a turn", 50))
DRIFT_SPANS = (5.0, 10.0, 20.0)  # s
SNAP_DEGREES = 4.0  # a frame turned this near the principal axes clicks onto them
KICK_GAIN = 2.0  # 1/s: a drag on the body kicks it with this times its mass times r × the drag (N·m·s)
SIDE_RANGE = (0.01, 1.0)  # m, the boxes' range
OFFSET_RANGE = 0.5  # m: the point mass stays within this of the shape's center


class Axes(enum.Enum):
    SPACE = "Space (fixed)"
    BODY = "Body (its own x, y, z)"
    PRINCIPAL = "Principal axes (1, 2, 3)"


FRAMES = tuple(Axes)
AXIS_NAMES = {Axes.SPACE: ("X", "Y", "Z"), Axes.BODY: ("x", "y", "z"), Axes.PRINCIPAL: ("1", "2", "3")}
WHERE = {
    Axes.SPACE: "in fixed axes (X, Y, Z)",
    Axes.BODY: "in the body's own axes (x, y, z: the shape's)",
    Axes.PRINCIPAL: "in the body's principal axes (1, 2, 3)",
}


@dataclass(frozen=True)
class RigidTrial:
    name: str
    note: str
    shape: Shape = Shape.CUBOID
    mass: float = 1.0
    a: float = 0.30  # m
    b: float = 0.20
    c: float = 0.10
    point: float = 0.0  # kg
    point_x: float = 0.0  # m from the shape's center, in its axes
    point_y: float = 0.0
    point_z: float = 0.0
    spin_axis: int = 1  # principal axis, 0 to 2
    rate: float = 6.0  # rad/s
    nudge: float = 1.0  # degrees off the axis
    pose_phi: float = 0.0  # the start's Euler angles, z-x-z, degrees
    pose_theta: float = 0.0
    pose_psi: float = 0.0
    kick_axis: int = 2  # `KICKS`
    kick_size: float = 0.01  # N·m·s
    kicked: bool = False  # a trial kicks it as it lets it go
    tab: int = TAB_COMPONENTS
    show: int = 0  # the Components tab's `SHOWS` (ω)
    frame: Axes = Axes.PRINCIPAL
    vectors: bool = True
    principal: bool = False  # draw the principal axes
    path: int = PATH_SPACE
    drift_step: int = 0
    drift_span: int = 1
    speed: float = 1.0  # a trial's playback speed (not a control the state keeps)
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def body_of(t: RigidTrial) -> Body:
    return Body(t.shape, t.mass, t.a, t.b, t.c, t.point, (t.point_x, t.point_y, t.point_z))


def pose(t: RigidTrial) -> tuple[float, float, float]:
    return (t.pose_phi, t.pose_theta, t.pose_psi)


def kick_impulse(axis: int, size: float) -> tuple[np.ndarray, Torque]:
    """The Kick button's impulse (N·m·s) and the axes it's held in: `size` about axis `axis` of `KICKS`."""
    J = np.zeros(3)
    J[axis % 3] = size
    return J, Torque.SPACE if axis < 3 else Torque.BODY


def drag_kick(mass: float, at: np.ndarray, drag: np.ndarray) -> np.ndarray:
    """A drag on the body as a kick (N·m·s, in space): pushing the point `at` (m from G) along `drag` (m), as a
    hand flicking it, KICK_GAIN × mass × at × drag."""
    return KICK_GAIN * mass * np.cross(at, drag)


# ------------------------------------------------------------------ the grips

GRIPS = {"mass": Grip("mass", 0.1, 50.0, per=0.1), "point": Grip("point", 0.01, 10.0, per=0.1)}


def side_dragged(start: float, out: float) -> float:
    """A side (m) after its face is dragged `out` m outward from where it was: the body stays centered, so the
    side grows by twice it."""
    return min(max(start + 2.0 * out, SIDE_RANGE[0]), SIDE_RANGE[1])


def offset_dragged(start: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """The point mass's place (m, the body's axes) after it is dragged `moved` (in the body's axes), kept near."""
    p = np.asarray(start, dtype=float) + np.asarray(moved, dtype=float)
    reach = float(np.linalg.norm(p))
    return p if reach <= OFFSET_RANGE else p * OFFSET_RANGE / reach


# ------------------------------------------------------------------ the numbers under the boxes


def info(body: Body) -> str:
    moments, _ = body.principal()
    G = body.centre()
    where = (
        f"; G is {sig(1000 * G[0])}, {sig(1000 * G[1])}, {sig(1000 * G[2])} mm from the shape's center"
        if body.point > 0
        else ""
    )
    return (
        f"Principal moments I₁, I₂, I₃ = {sig(1e3 * moments[0], 4)}, {sig(1e3 * moments[1], 4)}, "
        f"{sig(1e3 * moments[2], 4)} ×10⁻³ kg·m²{where}."
    )


# ------------------------------------------------------------------ the Principal axes tab


@dataclass(frozen=True)
class AxesView:
    tensor: np.ndarray  # RᵀIR: the tensor about G in the frame (kg·m²)
    share: float  # its products beside its moments (`products_share`)
    snapped: bool  # the frame lies on the principal axes
    moments: np.ndarray  # the principal moments, ascending
    note: str


def axes_view(body: Body, R: np.ndarray) -> AxesView:
    """The tensor as the frame R (its axes as columns, in the body's) sees it."""
    I = body.inertia()
    moments, P = body.principal()
    T = in_frame(I, R)
    share = products_share(T)
    on = snapped(R, P, 1e-6) is not None or share < 1e-9
    spherical = float(np.ptp(moments)) < 1e-9 * float(moments.max())
    if spherical:
        note = "Every moment is the same (a sphere's): any frame is principal, and there are never products."
    elif on:
        note = (
            "No products of inertia: this frame lies on the principal axes, and its diagonal is the principal "
            f"moments, {sig(1e3 * moments[0], 4)}, {sig(1e3 * moments[1], 4)} and {sig(1e3 * moments[2], 4)} "
            "×10⁻³ kg·m². Spun about any of them, L is along ω."
        )
    else:
        tilt = math.degrees(math.acos(min(1.0, float(np.abs(R.T @ P).max(axis=1).min()))))
        note = (
            f"The products of inertia are {sig(100 * share)} % of the moments. Turn the frame to shrink them: its "
            f"worst axis is {sig(tilt)}° from the nearest principal axis (within {sig(SNAP_DEGREES)}° it clicks on)."
        )
    return AxesView(T, share, on, moments, note)


def turned(R: np.ndarray, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
    """The frame R turned by the least rotation taking the direction `frm` to `to` (both in the body's axes): a
    frame's arrow dragged from one place to another."""
    a = np.asarray(frm, dtype=float) / np.linalg.norm(frm)
    b = np.asarray(to, dtype=float) / np.linalg.norm(to)
    axis = np.cross(a, b)
    s, c = float(np.linalg.norm(axis)), float(a @ b)
    if s < 1e-12:
        return R
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    turn = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    return turn @ R


def frame_after_drag(R: np.ndarray, P: np.ndarray, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
    """`turned`, then clicked onto the principal axes if every axis is within SNAP_DEGREES of one."""
    out = turned(R, frm, to)
    near = snapped(out, P, SNAP_DEGREES)
    return out if near is None else near


# ------------------------------------------------------------------ the Components tab


def components_note(show: int, frame: Axes, kicked: bool) -> str:
    """The line under the Components tab's plot (`show`: 0 ω, 1 L, 2 τ, 3 I, as `components.SHOWS`)."""
    if show == 3:
        return {
            Axes.SPACE: "In fixed axes I = B I<sub>body</sub> B<sup>T</sup> changes as the body turns, products of "
            "inertia and all.",
            Axes.BODY: "Constant (unless you change the body): the mass doesn't move in the body's own axes. With "
            "the point mass off its axes, there are products of inertia.",
            Axes.PRINCIPAL: "Constant and diagonal: the principal axes are the ones without products of inertia.",
        }[frame]
    if show == 1:
        return (
            "dL/dt = τ: L changes only while a kick acts."
            if kicked
            else "No torque: L is fixed in space (changing the body keeps it too); only its components in turning "
            "axes change."
        ) + (" In fixed axes." if frame is Axes.SPACE else " In axes that turn with the body.")
    if show == 0:
        return (
            "ω = I<sup>−1</sup>L: along L only if it spins about a principal axis (or the body is a sphere). In the "
            "principal axes ω's components are what Euler's equations move."
        )
    return "A kick's torque, while it acts (50 ms)." if kicked else "No torque: kick it to see one."


# ------------------------------------------------------------------ the Orientation tab


@dataclass(frozen=True)
class OrientationView:
    t: float
    B: np.ndarray  # the body's axes in space, as columns
    angles: tuple[float, float, float]  # φ, θ, ψ (degrees)
    locked: bool
    rates: tuple[float, float, float]  # φ̇, θ̇, ψ̇ (rad/s; inf at the lock)
    sin_theta: float
    q: np.ndarray  # unit, q₀ ≥ 0
    chi: float  # degrees
    axis: np.ndarray
    T: np.ndarray  # the shape's frame (origin at its center) to space's (origin at G), 4 × 4
    point: tuple[np.ndarray, np.ndarray] | None  # the point mass (mm): in the body, and carried to space


def orientation_view(t: float, q: np.ndarray, L: np.ndarray, body: Body) -> OrientationView:
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    q = -q if q[0] < 0 else q
    B = rotation.matrix(q)
    phi, theta, psi, locked = rotation.to_euler(B)
    w_body = np.linalg.solve(body.inertia(), B.T @ np.asarray(L, dtype=float))
    rates = tuple(float(v) for v in rotation.euler_rates(theta, psi, w_body))
    chi, axis = rotation.axis_angle(q)
    T = rotation.homogeneous(B, -B @ body.centre())
    point = None
    if body.point > 0:
        p = np.append(np.asarray(body.offset, dtype=float), 1.0)
        point = (1000 * p[:3], 1000 * (T @ p)[:3])
    deg = math.degrees
    return OrientationView(
        t,
        B,
        (deg(phi), deg(theta), deg(psi)),
        bool(locked),
        (rates[0], rates[1], rates[2]),
        math.sin(theta),
        q,
        deg(chi),
        np.asarray(axis, dtype=float),
        T,
        point,
    )


def drift_note(d: Drift, h: float) -> str:
    failed = np.flatnonzero(~np.isfinite(d.euler))
    euler = (
        f"The Euler angles met the lock at t = {sig(d.t[failed[0]])} s (a rate of 1/sin θ = ∞) and stop there."
        if failed.size
        else f"The Euler angles end {sig(d.euler[-1], 2)}° off; their 1/sin θ reached {sig(np.max(d.lock))}, and the "
        "nearer the lock, the worse they step."
    )
    return (
        f"At a step of {sig(h * 1000)} ms, after {sig(d.t[-1])} s: the matrix is {sig(d.matrix[-1], 2)}° off and "
        f"‖BᵀB − 1‖ = {sig(d.orthogonality[-1], 2)}, no longer quite a rotation (left alone, it keeps growing); the "
        f"quaternion is {sig(d.quaternion[-1], 2)}° off and exactly a rotation (made unit each step; left alone its "
        f"length would be out by {sig(d.length[-1], 2)}). {euler} RK4's error falls as the step's fourth power: try "
        "the finer step."
    )


# ------------------------------------------------------------------ the readout


def readout(t: float, omega: np.ndarray, L: np.ndarray, energy: float, nudge: str = "", pace: float = 1.0) -> str:
    """The line under the body: |ω|, |L|, the energy and how far ω is from L."""
    wn, Ln = float(np.linalg.norm(omega)), float(np.linalg.norm(L))
    apart = math.degrees(math.acos(max(-1.0, min(1.0, float(omega @ L) / (wn * Ln))))) if wn * Ln > 0 else 0.0
    text = (
        f"t = {sig(t, 4)} s: |ω| = {sig(wn)} rad/s, |L| = {sig(Ln, 4)} N·m·s, energy ½ω·L = {fmt(energy, 'J', 4)}; "
        f"ω is {sig(apart)}° from L." + nudge
    )
    if pace < 0.95:
        text += (
            f" Playing at {sig(100 * pace, 2)} % of the speed asked: this fast a spin needs more steps a second than "
            "a frame has time for."
        )
    return text


def nudge_note(t: RigidTrial) -> str:
    if t.rate == 0.0 or t.nudge == 0.0:
        return ""
    return (
        f" ω started {sig(t.nudge)}° off principal axis {t.spin_axis + 1} (dashed), toward axis "
        f"{(t.spin_axis + 1) % 3 + 1}: the nudge."
    )


# ------------------------------------------------------------------ the spin, from the record
def body_rows(q: np.ndarray) -> np.ndarray:
    """The body's axes in space as rows (n, 3, 3), for quaternions q (n, 4)."""
    return np.transpose(rotation.matrix(q), (0, 2, 1))


def spin_in_body(body: Body, q: np.ndarray, L: np.ndarray) -> np.ndarray:
    """ω in the body's axes (n, 3), from the orientations q (n, 4) and the momenta L in space (n, 3): I⁻¹ Bᵀ L."""
    return np.linalg.solve(body.inertia(), np.einsum("nji,nj->ni", rotation.matrix(q), L).T).T


def spin_in_space(body: Body, q: np.ndarray, L: np.ndarray) -> np.ndarray:
    """ω in space (n, 3): B I⁻¹ Bᵀ L."""
    return np.einsum("nij,nj->ni", rotation.matrix(q), spin_in_body(body, q, L))


def directions(v: np.ndarray) -> np.ndarray:
    """The rows of v as unit vectors, those of ~zero length left out (a trail's points)."""
    size = np.linalg.norm(v, axis=1)
    keep = size > 1e-12
    return v[keep] / size[keep, None]


def frame_rows(frame: Axes, rows: np.ndarray, P: np.ndarray) -> np.ndarray:
    """A frame's axes in space as rows (n, 3, 3): space's, the body's (`rows`), or its principal axes (P's
    columns)."""
    if frame is Axes.SPACE:
        return np.broadcast_to(np.eye(3), rows.shape).copy()
    if frame is Axes.BODY:
        return rows
    return np.einsum("ji,njk->nik", P, rows)


def components(
    body: Body, show: int, frame: Axes, rows: np.ndarray, momentum: np.ndarray, torque: np.ndarray
) -> np.ndarray:
    """What the Components tab plots: for SHOW_I the inertia tensor in the frame's axes (n, 3, 3); else ω, L or τ's
    components in them (n, 3). `rows` are the body's axes in space (`body_rows`), L and τ in space."""
    axes = frame_rows(frame, rows, body.principal()[1])
    if show == SHOW_I:
        turn = np.einsum("nij,nkj->nik", axes, rows)
        return np.einsum("nik,kl,njl->nij", turn, body.inertia(), turn)
    if show == SHOW_W:
        vector = np.einsum(
            "nji,nj->ni", rows, np.linalg.solve(body.inertia(), np.einsum("nij,nj->ni", rows, momentum).T).T
        )
    else:
        vector = momentum if show == SHOW_L else torque
    return np.einsum("nij,nj->ni", axes, vector)
