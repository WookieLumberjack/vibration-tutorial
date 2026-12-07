"""3D rigid body's views (#478 Phase 4): the body tumbling, handled as it turns, and the frame turned by hand.

`BodyView` draws the body in 3D, orthographically about its center of mass G (drag off the body to turn the view,
double-click to reset it): lit faces, its own axes x, y, z from the shape's center (with the offset d from G drawn
when the point mass moves G off it), its principal axes (dashed) on request, L, ω and a kick's τ, ω's trail, and
the point mass. It forwards what the hand does; what each means is the view model's (`view_models/rigid_body.py`)
and the live model's:

- **Grips** (rings): on the body's +x, +y and +z faces (a box's sides; a cylinder's radius and length; a sphere's
  radius) and a corner (its mass). `grip_taken(name)`, `grip_moved(name, value)` (a face: meters dragged outward
  along it; the mass: meters dragged up), `grip_released(name)`.
- **The point mass**: drag its dot to move it in the body. `point_taken()`, `point_moved(dx, dy, dz)` (meters, in
  the body's axes, from where it was taken), `point_released()`.
- **A kick**: drag across the body itself and let go: `kicked(Jx, Jy, Jz)`, the impulse in space
  (`rigid_body.drag_kick`), the drag drawn as an arrow while it lasts.

`FrameView` draws the body still, in its own axes, with a frame of three arrows x′, y′, z′ to turn by hand (the
Principal axes tab): drag an arrow's tip and the frame turns with it, `frame_dragged(from, to)` (directions in the
body's axes); drag elsewhere to turn the view.

Working on it: `tests/test_rigid_body_page.py` drags the grips, the point mass, a kick and the frame;
`tests/test_drag.py` turns both views.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import rotation
from ..core.rigid_body import Body, Shape
from ..course.style import colors
from ..view_models.rigid_body import PATH_BODY, PATH_BOTH, PATH_SPACE, drag_kick, spin_in_space
from . import coalesce
from .lesson import Dot
from .orbit_view import OrbitView

STRIPS = 24  # a cylinder's side, in flat faces
BODY_AXES = 6  # the body's axes' color, colors.mass[k], as on the Gyroscope page
GRIP_PX = 7.0  # a grip's radius on screen
NEAR_PX = 12.0  # how near a press must be to a grip, the point mass or an arrow's tip
VIEW_TIP = (
    "<p>The body in 3D, about its center of mass G (the gray dot): drag off the body to turn the view, "
    "double-click to reset it. The colored lines are its own axes x, y, z from the shape's center (d: from G to "
    "it, when the point mass moves G); dashed, its principal axes 1, 2, 3, or the one it was spun about when the "
    "nudge tipped ω off it. With <i>Vectors</i> ticked: L, ω and a kick's τ, each scaled to fit, and the thin "
    "line where ω has pointed.</p>"
    "<p><b>Handle it as it turns:</b> drag the rings on its faces out or in to change its size, the ring on its "
    "corner up for more mass, or the point mass's dot to move it; L is kept, so ω follows. <b>Kick it:</b> drag "
    "across the body and let go.</p>"
)
FRAME_TIP = (
    "<p>The body held still in its own axes, and a frame x′, y′, z′ to turn by hand: drag an arrow's tip and the "
    "frame turns with it (drag elsewhere to turn the view). The tensor beside is the body's as this frame sees it: "
    "turn it until the products of inertia vanish, and it lies on the principal axes (within a few degrees it "
    "clicks on).</p>"
)


def _shade(base: QtGui.QColor, lit: float) -> QtGui.QColor:
    """`base` lit from a side `lit` (the cosine of its angle to the light: 1 full on, 0 or less in shadow): toward
    white in the light and black in the shade, a little see-through so the axes inside still show."""
    k = max(0.0, min(1.0, lit))
    if k > 0.6:
        mix, toward = (k - 0.6) / 0.4 * 0.5, 1.0
    else:
        mix, toward = (0.6 - k) / 0.6 * 0.6, 0.0
    r, g, b = (base.redF(), base.greenF(), base.blueF())
    out = QtGui.QColor.fromRgbF(*(v + (toward - v) * mix for v in (r, g, b)))
    out.setAlphaF(0.82)
    return out


class BodyView(OrbitView, pg.PlotWidget):
    """The body in 3D, orthographically projected about its center of mass, handled as it turns (see the module)."""

    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)
    grip_released = QtCore.Signal(str)
    point_taken = QtCore.Signal()
    point_moved = QtCore.Signal(float, float, float)
    point_released = QtCore.Signal()
    kicked = QtCore.Signal(float, float, float)

    YAW, PITCH = math.radians(30.0), math.radians(20.0)
    RIM = 48

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The body in 3D")
        self.setToolTip(VIEW_TIP)
        self.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.yaw, self.pitch = self.YAW, self.PITCH
        self._drag: QtCore.QPointF | None = None
        self.body = Body()
        self.reach = 0.3
        self.show_vectors = True
        self.show_principal = False
        self.nudged: int | None = None  # the principal axis ω was nudged off at the start: drawn (dashed) even
        # with the principal axes off, so the small angle to L and ω reads as the nudge (#409 N-5)
        self._last: tuple | None = None
        plot = self.getPlotItem()
        self.space = pg.PlotCurveItem(connect="finite")  # X, Y, Z, dotted
        self.space_labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in "XYZ"]
        self.outline = pg.PlotCurveItem(connect="finite")  # lines on the body, its visible side only
        self.far = pg.PlotCurveItem(connect="finite")  # a sphere's screen outline
        self.faces = [QtWidgets.QGraphicsPathItem() for _ in range(STRIPS + 2)]  # those facing the viewer, shaded
        self.ball = QtWidgets.QGraphicsPathItem()  # a sphere's disk, shaded by a gradient
        self.axes = [pg.PlotCurveItem() for _ in range(3)]
        self.axis_labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in "xyz"]
        self.principal = [pg.PlotCurveItem() for _ in range(3)]
        self.principal_labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in "123"]
        self.trail = pg.PlotCurveItem()  # ω's direction in space (Poinsot's herpolhode's direction)
        self.polhode = pg.PlotCurveItem()  # ω's direction on the body, turning with it (the polhode's)
        self.path_mode = PATH_SPACE
        self.vectors = [pg.PlotCurveItem() for _ in range(3)]  # L, ω, τ
        self.labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in ("L", "ω", "τ")]
        self.mass_dot = Dot(10)
        self.centre = Dot(5)
        self.offset_line = pg.PlotCurveItem()  # d, from G to the shape's center
        self.offset_label = pg.TextItem("d", anchor=(0.5, 0.5))
        self.kick_line = pg.PlotCurveItem()  # a drag across the body, as it lasts
        self.grips = {n: QtWidgets.QGraphicsEllipseItem() for n in ("a", "b", "c", "mass")}
        self._B = np.eye(3)  # the body's turn as last drawn
        self._hold: tuple[str, QtCore.QPointF] | None = None  # what the hand holds, and where it took it
        bigger = QtGui.QFont()
        bigger.setPointSizeF(bigger.pointSizeF() * 1.15)
        for label in (*self.axis_labels, *self.principal_labels, *self.labels):
            label.setFont(bigger)
        for face in (self.ball, *self.faces):
            face.setZValue(-1)  # under the lines: the axes and vectors show over the body
        self.space.setZValue(-2)  # space's axes, behind it
        for item in (
            self.space,
            *self.space_labels,
            self.ball,
            *self.faces,
            self.far,
            self.outline,
            self.trail,
            self.polhode,
            *self.axes,
            *self.principal,
            *self.vectors,
            *self.axis_labels,
            *self.principal_labels,
            *self.labels,
        ):
            plot.addItem(item)
        for item in (self.offset_line, self.offset_label, self.kick_line):
            plot.addItem(item)
        for grip in self.grips.values():
            grip.setZValue(30)
            plot.addItem(grip)
        plot.addItem(self.mass_dot, ignoreBounds=True)
        plot.addItem(self.centre, ignoreBounds=True)
        self.mass_dot.setZValue(31)
        self.apply_theme()

    def set_body(self, body: Body) -> None:
        self.body = body
        half = 0.5 * np.array([body.a, body.b, body.c]) if body.shape is Shape.CUBOID else None
        size = float(np.linalg.norm(half)) if half is not None else math.hypot(body.a, 0.5 * body.c)
        if body.shape is Shape.SPHERE:
            size = body.a
        if body.point > 0:
            size = max(size, float(np.linalg.norm(np.asarray(body.offset) - body.centre())))
        self.reach = 1.25 * size
        span = 1.5 * self.reach
        self.setRange(xRange=(-span, span), yRange=(-span, span), padding=0)
        self._place_static()

    def _place_static(self) -> None:
        R = self.reach
        ends = np.array([[1.2 * R, 0, 0], [0, 1.2 * R, 0], [0, 0, 1.2 * R]])
        line = []
        for e in ends:
            line += [np.zeros(3), e, np.full(3, np.nan)]
        self.space.setData(*self.project(np.array(line)))
        for label, e in zip(self.space_labels, ends):
            x, y = self.project(1.1 * e)
            label.setPos(float(x), float(y))
        if self._last is not None:
            self.draw(*self._last)

    def toward(self) -> np.ndarray:
        """The unit vector from the body toward the viewer, in space."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([-sy * math.cos(self.pitch), -cy * math.cos(self.pitch), math.sin(self.pitch)])

    def light(self) -> np.ndarray:
        """Where the light comes from: toward the viewer, from the upper left of the screen."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        across = np.array([cy, -sy, 0.0])  # the screen's x, in space
        up = np.cross(self.toward(), across)  # its y
        v = self.toward() + 0.6 * up - 0.4 * across
        return v / np.linalg.norm(v)

    def _faces(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The body's flat faces in its own axes from G, each (corners (k, 3), outward normal): a box's six, a
        cylinder's STRIPS around its side and its two ends; none for a sphere."""
        body = self.body
        if body.shape is Shape.CUBOID:
            c = body.corners()
            sides = (
                ((4, 5, 7, 6), (1, 0, 0)),
                ((0, 2, 3, 1), (-1, 0, 0)),
                ((2, 6, 7, 3), (0, 1, 0)),
                ((0, 1, 5, 4), (0, -1, 0)),
                ((1, 3, 7, 5), (0, 0, 1)),
                ((0, 4, 6, 2), (0, 0, -1)),
            )
            return [(c[list(k)], np.array(n, dtype=float)) for k, n in sides]
        if body.shape is Shape.CYLINDER:
            a, h, G = body.a, 0.5 * body.c, body.centre()
            out = []
            edges = np.linspace(0.0, 2.0 * math.pi, STRIPS + 1)
            for t0, t1 in itertools.pairwise(edges):
                p0, p1 = (a * math.cos(t0), a * math.sin(t0)), (a * math.cos(t1), a * math.sin(t1))
                quad = np.array([[*p0, -h], [*p1, -h], [*p1, h], [*p0, h]]) - G
                mid = 0.5 * (t0 + t1)
                out.append((quad, np.array([math.cos(mid), math.sin(mid), 0.0])))
            ring = np.linspace(0.0, 2.0 * math.pi, self.RIM, endpoint=False)
            for z in (h, -h):
                cap = np.column_stack([a * np.cos(ring), a * np.sin(ring), np.full_like(ring, z)]) - G
                out.append((cap, np.array([0.0, 0.0, math.copysign(1.0, z)])))
            return out
        return []

    def _shape_lines(self) -> tuple[np.ndarray, np.ndarray]:
        """Lines fixed on the body, so its turning shows, in its own axes from G, as one polyline with NaN breaks,
        and each point's outward normal (drawn only where it faces the viewer): a cylinder's rims, four lines
        along its side and a mark on its end, a sphere's three great circles. A box's edges are its faces'."""
        body, nan = self.body, np.full((1, 3), np.nan)
        G = body.centre()
        ring = np.linspace(0.0, 2.0 * math.pi, self.RIM + 1)
        points: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        if body.shape is Shape.CUBOID:
            return np.zeros((0, 3)), np.zeros((0, 3))
        if body.shape is Shape.CYLINDER:
            a, h = body.a, 0.5 * body.c
            radial = np.column_stack([np.cos(ring), np.sin(ring), np.zeros_like(ring)])
            for z in (-h, h):  # a rim shows if its side or its end faces the viewer
                points += [np.column_stack([a * np.cos(ring), a * np.sin(ring), np.full_like(ring, z)]), nan]
                normals += [radial + [0.0, 0.0, math.copysign(1.0, z)], nan]
            for k in range(4):
                c, s_ = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
                points += [np.array([[a * c, a * s_, -h], [a * c, a * s_, h]]), nan]
                normals += [np.array([[c, s_, 0.0], [c, s_, 0.0]]), nan]
            points += [np.array([[0.0, 0.0, h], [a, 0.0, h]]), nan]
            normals += [np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]), nan]
            return np.vstack(points) - G, np.vstack(normals)
        a = body.a
        for i, j in ((0, 1), (1, 2), (2, 0)):  # three great circles, fixed in it
            pts = np.zeros((len(ring), 3))
            pts[:, i], pts[:, j] = np.cos(ring), np.sin(ring)
            points += [a * pts, nan]
            normals += [pts, nan]
        return np.vstack(points) - G, np.vstack(normals)

    def _draw_body(self, B: np.ndarray) -> None:
        """The faces toward the viewer, filled and lit (a convex body hides the rest), and the lines on its
        visible side."""
        c = colors
        toward, light = self.toward(), self.light()
        base = QtGui.QColor(c.mass[0])
        edge = (
            pg.mkPen(c.mass[0], width=1.5) if self.body.shape is Shape.CUBOID else QtGui.QPen(QtCore.Qt.PenStyle.NoPen)
        )
        faces = self._faces()
        for k, item in enumerate(self.faces):
            if k >= len(faces):
                item.hide()
                continue
            corners, normal = faces[k]
            n = B @ normal
            if float(n @ toward) <= 0.0:
                item.hide()
                continue
            x, y = self.project(corners @ B.T)
            path = QtGui.QPainterPath()
            path.moveTo(float(x[0]), float(y[0]))
            for u, v in zip(x[1:], y[1:]):
                path.lineTo(float(u), float(v))
            path.closeSubpath()
            item.setPath(path)
            item.setBrush(QtGui.QBrush(_shade(base, float(n @ light))))
            item.setPen(edge)
            item.show()
        points, normals = self._shape_lines()
        if len(points):
            facing = (normals @ B.T) @ toward
            shown = np.where((facing > 0.0)[:, None], points, np.nan)
            self.outline.setData(*self.project(shown @ B.T))
        else:
            self.outline.setData([], [])
        if self.body.shape is Shape.SPHERE:
            a = self.body.a
            sx, sy = self.project(B @ -self.body.centre())
            cx, cy = float(sx), float(sy)
            path = QtGui.QPainterPath()
            path.addEllipse(QtCore.QPointF(cx, cy), a, a)
            self.ball.setPath(path)
            lx, ly = self.project(light)  # the bright spot, toward the light on the screen
            glow = QtGui.QRadialGradient(QtCore.QPointF(cx + 0.45 * a * float(lx), cy + 0.45 * a * float(ly)), 1.4 * a)
            glow.setColorAt(0.0, _shade(base, 1.0))
            glow.setColorAt(1.0, _shade(base, 0.0))
            self.ball.setBrush(QtGui.QBrush(glow))
            self.ball.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
            self.ball.show()
            ring = np.linspace(0.0, 2.0 * math.pi, self.RIM + 1)
            self.far.setData(cx + a * np.cos(ring), cy + a * np.sin(ring))
        else:
            self.ball.hide()
            self.far.setData([], [])

    @coalesce.coalesced(leaf=True)
    def draw(
        self, q: np.ndarray, momentum: np.ndarray, torque: np.ndarray, trail: np.ndarray, on_body: np.ndarray
    ) -> None:
        """The body turned by the quaternion q, with L and τ (space); `trail` where ω has pointed in space (n, 3)
        and `on_body` where it has pointed in the body's axes (m, 3), drawn turning with it."""
        self._last = (q, momentum, torque, trail, on_body)
        body, R = self.body, self.reach
        B = rotation.matrix(np.asarray(q)[None])[0]
        self._B = B
        self._draw_body(B)
        cx, cy = self.project(np.zeros((1, 3)))
        self.centre.setData(cx, cy)
        if body.point > 0:
            px, py = self.project((B @ (np.asarray(body.offset) - body.centre()))[None])
            self.mass_dot.setData(px, py)
        else:
            self.mass_dot.setData([], [])
        _, P = body.principal()
        C = B @ -body.centre()  # the shape's center, from G
        if body.point > 0 and float(np.linalg.norm(C)) > 1e-9:
            x, y = self.project(np.array([np.zeros(3), C]))
            self.offset_line.setData(x, y)
            self.offset_label.setPos(float(x[1] + x[0]) / 2, float(y[1] + y[0]) / 2)
            self.offset_label.show()
        else:
            self.offset_line.setData([], [])
            self.offset_label.hide()
        for k in range(3):
            self._line(self.axes[k], self.axis_labels[k], B[:, k], 0.8 * R, True, origin=C)
            shown = self.show_principal or k == self.nudged
            self._line(self.principal[k], self.principal_labels[k], B @ P[:, k], 0.95 * R, shown)
        omega = spin_in_space(body, np.asarray(q)[None], np.asarray(momentum)[None])[0]
        for item, label, v, length in zip(self.vectors, self.labels, (momentum, omega, torque), (1.2, 1.05, 0.7)):
            if not self.show_vectors or float(np.linalg.norm(v)) < 1e-12:
                item.setData([], [])
                label.hide()
                continue
            self._line(item, label, v / float(np.linalg.norm(v)), length * R, True)
        if self.path_mode in (PATH_SPACE, PATH_BOTH) and trail.size:
            self.trail.setData(*self.project(1.05 * R * trail))
        else:
            self.trail.setData([], [])
        if self.path_mode in (PATH_BODY, PATH_BOTH) and on_body.size:
            self.polhode.setData(*self.project(1.05 * R * on_body @ B.T))
        else:
            self.polhode.setData([], [])
        self._place_grips()

    def _line(
        self,
        item: pg.PlotCurveItem,
        label: pg.TextItem,
        v: np.ndarray,
        length: float,
        on: bool,
        origin: np.ndarray | None = None,
    ) -> None:
        if not on:
            item.setData([], [])
            label.hide()
            return
        o = np.zeros(3) if origin is None else origin
        x, y = self.project(np.array([o, o + length * v]))
        item.setData(x, y)
        lx, ly = self.project(o + 1.12 * length * v)
        label.setPos(float(lx), float(ly))
        label.show()

    def apply_theme(self) -> None:
        c = colors
        self.space.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
        for label in self.space_labels:
            label.setColor(c.grey)
        self.outline.setPen(pg.mkPen(c.mass[0], width=2))
        self.far.setPen(pg.mkPen(c.mass[0], width=1))
        for item, label in zip(self.axes, self.axis_labels):
            item.setPen(pg.mkPen(c.mass[BODY_AXES], width=2))
            label.setColor(c.mass[BODY_AXES])
        for item, label in zip(self.principal, self.principal_labels):
            item.setPen(pg.mkPen(c.strong, width=2, style=QtCore.Qt.PenStyle.DashLine))
            label.setColor(c.strong)
        self.trail.setPen(pg.mkPen(c.mass[2], width=1))
        self.polhode.setPen(pg.mkPen(c.mass[1], width=1.5))
        for item, label, color in zip(self.vectors, self.labels, (c.force, c.mass[2], c.mass[3])):
            item.setPen(pg.mkPen(color, width=2.5))
            label.setColor(color)
        self.mass_dot.setBrush(pg.mkBrush(c.strong))
        self.mass_dot.setPen(pg.mkPen(None))
        self.centre.setBrush(pg.mkBrush(c.grey))
        self.centre.setPen(pg.mkPen(None))
        self.offset_line.setPen(pg.mkPen(c.grey, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.offset_label.setColor(c.grey)
        self.kick_line.setPen(pg.mkPen(c.force, width=2.5))
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        if self._last is not None:
            self.draw(*self._last)

    # ------------------------------------------------------------------ the hand
    def _px(self) -> float:
        """View units (meters) a pixel."""
        rect = self.getPlotItem().vb.viewRect()
        return rect.width() / max(self.getPlotItem().vb.width(), 1.0)

    def grip_spots(self) -> dict[str, np.ndarray]:
        """Where each grip is, from G in the body's axes: the +x, +y and +z faces (as the shape has them) and a
        corner, for the mass."""
        body = self.body
        G = body.centre()
        if body.shape is Shape.CUBOID:
            a, b, c = 0.5 * body.a, 0.5 * body.b, 0.5 * body.c
            spots = {"a": (a, 0.0, 0.0), "b": (0.0, b, 0.0), "c": (0.0, 0.0, c), "mass": (a, b, c)}
        elif body.shape is Shape.CYLINDER:
            spots = {"a": (body.a, 0.0, 0.0), "c": (0.0, 0.0, 0.5 * body.c), "mass": (0.0, body.a, 0.5 * body.c)}
        else:
            r = body.a / math.sqrt(3.0)
            spots = {"a": (body.a, 0.0, 0.0), "mass": (r, r, r)}
        return {k: np.asarray(v) - G for k, v in spots.items()}

    def _screen(self, p_body: np.ndarray) -> tuple[float, float]:
        x, y = self.project((self._B @ p_body)[None])
        return float(x[0]), float(y[0])

    def _place_grips(self) -> None:
        r = GRIP_PX * self._px()
        spots = self.grip_spots()
        for name, grip in self.grips.items():
            spot = spots.get(name)
            grip.setVisible(spot is not None)
            if spot is not None:
                x, y = self._screen(spot)
                grip.setRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))

    def _axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The screen's x and y directions and the direction toward the viewer, in space."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([cy, -sy, 0.0]), np.array([sy * sp, cy * sp, cp]), self.toward()

    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip ("a", "b", "c", "mass"), the point mass ("point") or the body's middle ("body") is, in view
        coordinates (tests take them)."""
        if name == "point":
            x, y = self._screen(np.asarray(self.body.offset) - self.body.centre())
        elif name == "body":
            x, y = self._screen(-self.body.centre())
        else:
            x, y = self._screen(self.grip_spots()[name])
        return QtCore.QPointF(x, y)

    def _view_pos(self, event) -> QtCore.QPointF:
        return self.getPlotItem().vb.mapSceneToView(self.mapToScene(event.position().toPoint()))

    def _hit(self, pos: QtCore.QPointF) -> str | None:
        near = NEAR_PX * self._px()
        if self.body.point > 0:
            p = self.press_point("point")
            if math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= near:
                return "point"
        for name in self.grip_spots():
            p = self.press_point(name)
            if math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= near:
                return name
        if math.hypot(pos.x(), pos.y()) <= 0.8 * self.reach / 1.25:
            return "body"
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = self._view_pos(event)
            what = self._hit(pos)
            if what is not None:
                self._hold = (what, pos)
                if what == "point":
                    self.point_taken.emit()
                elif what != "body":
                    self.grip_taken.emit(what)
                event.accept()
                return
        super().mousePressEvent(event)

    def _dragged(self, pos: QtCore.QPointF) -> np.ndarray:
        assert self._hold is not None, "a drag starts where it was taken"
        start = self._hold[1]
        ex, ey, _ = self._axes()
        return (pos.x() - start.x()) * ex + (pos.y() - start.y()) * ey

    def mouseMoveEvent(self, event) -> None:
        if self._hold is None:
            super().mouseMoveEvent(event)
            return
        what, start = self._hold
        pos = self._view_pos(event)
        moved = self._dragged(pos)
        if what == "point":
            d = self._B.T @ moved
            self.point_moved.emit(float(d[0]), float(d[1]), float(d[2]))
        elif what == "body":
            self.kick_line.setData([start.x(), pos.x()], [start.y(), pos.y()])
        elif what == "mass":
            self.grip_moved.emit(what, pos.y() - start.y())
        else:
            normal = self._B @ np.eye(3)["abc".index(what)]  # a, b, c: the +x, +y, +z faces
            ex, ey, _ = self._axes()
            seen = np.array([normal @ ex, normal @ ey])  # the face's outward direction on screen
            span = float(seen @ seen)
            out = 0.0 if span < 0.04 else float(np.array([pos.x() - start.x(), pos.y() - start.y()]) @ seen) / span
            self.grip_moved.emit(what, out)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._hold is None:
            super().mouseReleaseEvent(event)
            return
        what, start = self._hold
        pos = self._view_pos(event)
        if what == "body":
            self.kick_line.setData([], [])
            ex, ey, toward = self._axes()
            u, v = start.x(), start.y()
            depth = math.sqrt(max(self.reach**2 - u * u - v * v, 0.0))
            at = u * ex + v * ey + depth * toward  # where on the body it was pushed, from G
            J = drag_kick(self.body.total, at, self._dragged(pos))
            if float(np.linalg.norm(J)) > 0:
                self.kicked.emit(float(J[0]), float(J[1]), float(J[2]))
        elif what == "point":
            self.point_released.emit()
        else:
            self.grip_released.emit(what)
        self._hold = None
        event.accept()


class FrameView(OrbitView, pg.PlotWidget):
    """The body held still in its own axes, with a frame to turn by hand (see the module)."""

    YAW, PITCH = math.radians(30.0), math.radians(20.0)
    frame_dragged = QtCore.Signal(object, object)  # (from, to): an arrow's direction before and after, body axes

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The body and a frame to turn")
        self.setToolTip(FRAME_TIP)
        self.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.yaw, self.pitch = self.YAW, self.PITCH
        self.body = Body()
        self.R = np.eye(3)  # the frame's axes, as columns, in the body's
        self.reach = 0.3
        self._hold: int | None = None  # the arrow held
        plot = self.getPlotItem()
        self.outline = pg.PlotCurveItem(connect="finite")
        self.body_axes = [pg.PlotCurveItem() for _ in range(3)]
        self.body_labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in "xyz"]
        self.arrows = [pg.PlotCurveItem() for _ in range(3)]
        self.tips = [Dot(11) for _ in range(3)]
        self.labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in ("x′", "y′", "z′")]
        self.mass_dot = Dot(9)
        for item in (self.outline, *self.body_axes, *self.body_labels, *self.arrows, *self.labels):
            plot.addItem(item)
        for dot in (*self.tips, self.mass_dot):
            plot.addItem(dot, ignoreBounds=True)
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        self.outline.setPen(pg.mkPen(c.mass[0], width=1.5))
        for item, label in zip(self.body_axes, self.body_labels, strict=True):
            item.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
            label.setColor(c.grey)
        for k, (item, label, tip) in enumerate(zip(self.arrows, self.labels, self.tips, strict=True)):
            item.setPen(pg.mkPen(c.mass[k + 1], width=3))
            label.setColor(c.mass[k + 1])
            tip.setBrush(pg.mkBrush(c.mass[k + 1]))
            tip.setPen(pg.mkPen(c.background, width=1.5))
        self.mass_dot.setBrush(pg.mkBrush(c.strong))
        self.mass_dot.setPen(pg.mkPen(None))
        self._place_static()

    def set_body(self, body: Body) -> None:
        self.body = body
        G = body.centre()
        if body.shape is Shape.CUBOID:
            size = float(np.linalg.norm(0.5 * np.array([body.a, body.b, body.c])))
        elif body.shape is Shape.CYLINDER:
            size = math.hypot(body.a, 0.5 * body.c)
        else:
            size = body.a
        self.reach = 1.25 * max(size + float(np.linalg.norm(G)), 0.05)
        span = 1.35 * self.reach
        self.setRange(xRange=(-span, span), yRange=(-span, span), padding=0)
        self._place_static()

    def set_frame(self, R: np.ndarray) -> None:
        self.R = np.asarray(R, dtype=float)
        self._place_static()

    def _outline(self) -> np.ndarray:
        """The body's edges (a box's twelve, a cylinder's rims and four sides, a sphere's three circles), from G."""
        body, nan = self.body, np.full((1, 3), np.nan)
        G = body.centre()
        ring = np.linspace(0.0, 2.0 * math.pi, 49)
        parts: list[np.ndarray] = []
        if body.shape is Shape.CUBOID:
            c = body.corners()
            for i, j in itertools.combinations(range(8), 2):
                if bin(i ^ j).count("1") == 1:  # corners differing in one coordinate share an edge
                    parts += [c[[i, j]], nan]
            return np.vstack(parts)
        if body.shape is Shape.CYLINDER:
            a, h = body.a, 0.5 * body.c
            for z in (-h, h):
                parts += [np.column_stack([a * np.cos(ring), a * np.sin(ring), np.full_like(ring, z)]), nan]
            for k in range(4):
                cs, sn = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
                parts += [np.array([[a * cs, a * sn, -h], [a * cs, a * sn, h]]), nan]
            return np.vstack(parts) - G
        for i, j in ((0, 1), (1, 2), (2, 0)):
            pts = np.zeros((len(ring), 3))
            pts[:, i], pts[:, j] = np.cos(ring), np.sin(ring)
            parts += [body.a * pts, nan]
        return np.vstack(parts) - G

    def _place_static(self) -> None:
        R = self.reach
        self.outline.setData(*self.project(self._outline()))
        C = -self.body.centre()
        for k in range(3):
            end = C + 0.7 * R * np.eye(3)[k]
            x, y = self.project(np.array([C, end]))
            self.body_axes[k].setData(x, y)
            lx, ly = self.project(C + 0.8 * R * np.eye(3)[k])
            self.body_labels[k].setPos(float(lx), float(ly))
        for k in range(3):
            tip = self.R[:, k] * R
            x, y = self.project(np.array([np.zeros(3), tip]))
            self.arrows[k].setData(x, y)
            self.tips[k].setData([x[1]], [y[1]])
            lx, ly = self.project(1.12 * tip)
            self.labels[k].setPos(float(lx), float(ly))
        if self.body.point > 0:
            px, py = self.project((np.asarray(self.body.offset) - self.body.centre())[None])
            self.mass_dot.setData(px, py)
        else:
            self.mass_dot.setData([], [])

    # ------------------------------------------------------------------ the hand
    def _view_pos(self, event) -> QtCore.QPointF:
        return self.getPlotItem().vb.mapSceneToView(self.mapToScene(event.position().toPoint()))

    def _px(self) -> float:
        rect = self.getPlotItem().vb.viewRect()
        return rect.width() / max(self.getPlotItem().vb.width(), 1.0)

    def tip_point(self, k: int) -> QtCore.QPointF:
        """Arrow k's tip on screen, in view coordinates (tests take it)."""
        x, y = self.project((self.R[:, k] * self.reach)[None])
        return QtCore.QPointF(float(x[0]), float(y[0]))

    def _direction(self, pos: QtCore.QPointF) -> np.ndarray:
        """The direction (body axes) a tip dragged to `pos` points: onto the arrows' sphere, on its near side (its
        rim if the pointer is outside it)."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ex, ey = np.array([cy, -sy, 0.0]), np.array([sy * sp, cy * sp, cp])
        toward = np.array([-sy * cp, -cy * cp, sp])
        u, v = pos.x() / self.reach, pos.y() / self.reach
        r = math.hypot(u, v)
        if r > 1.0:
            u, v = u / r, v / r
        depth = math.sqrt(max(1.0 - u * u - v * v, 0.0))
        return u * ex + v * ey + depth * toward

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = self._view_pos(event)
            near = NEAR_PX * self._px()
            for k in range(3):
                tip = self.tip_point(k)
                if math.hypot(pos.x() - tip.x(), pos.y() - tip.y()) <= near:
                    self._hold = k
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._hold is None:
            super().mouseMoveEvent(event)
            return
        to = self._direction(self._view_pos(event))
        self.frame_dragged.emit(self.R[:, self._hold].copy(), to)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._hold is None:
            super().mouseReleaseEvent(event)
            return
        self._hold = None
        event.accept()
