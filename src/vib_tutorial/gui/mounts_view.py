"""Rigid body on mounts' views (#478): the box on its mounts in 3D, handled as it runs, and its forces beside it.

`MountView` draws the box orthographically about its center of mass (drag off the box to turn the view, double-click
to reset it), its motion magnified (`set_motion(q, magnification)`: q in meters and radians, drawn `magnification`
times larger, the factor written under it), its four mounts, the disc it carries (its unbalance's dot turning with
it) with its axis (dashed) and, for a torque, the torque roll axis, and the elastic center (a cross). It forwards
what the hand does; what each means is the page's:

- **The box**: press on it and drag, `grabbed()`, `pulled(dx, dy, dz)` (meters in space, as drawn, from where it
  was taken), `released()`: a pluck.
- **Grips** (rings): the center of mass ("com"), the foot of the mount nearest the eye ("mount", `front()`: its
  depth and track), the top of that mount ("tilt"), the disc ("disc": where it sits), the end of the disc's axis ("axis":
  its tilt) and a top corner ("mass"). `grip_taken(name)`, `grip_moved(name, dx, dy, dz)` (meters in space from
  where it was taken), `grip_released(name)`.

`ForcesView` draws the forces on the box (`view_models/mounts.free_body`) on the box held still, its outline only,
each from where it acts, in the same view as `MountView`'s (`set_view`), with their sizes in a column on the left
where they never move.

Working on it: `tests/test_mounts_page.py` drags the box, every grip and a row of the table; `tests/test_drag.py`
turns the view.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.rigid_mounts import Drive, Excitation, Layout, torque_roll_axis
from ..course.style import colors, role
from ..view_models.mounts import FreeBody3
from ..view_models.text import number as sig
from . import coalesce
from .lesson import Dot, LiveLabel
from .orbit_view import OrbitView

SPRING = 0.12  # m, a mount's drawn length
COILS = 6
DISC = 0.07  # m, the disc's drawn radius
AXIS = 0.18  # m, its axis's drawn half-length
GRIP_PX = 7.0
NEAR_PX = 12.0
GRIPS = ("com", "mount", "tilt", "disc", "axis", "mass")


def rotate(points: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Points (n, 3) turned by the rotation vector θ (Rodrigues)."""
    angle = float(np.linalg.norm(theta))
    if angle < 1e-15:
        return points
    k = theta / angle
    c, s = math.cos(angle), math.sin(angle)
    return points * c + np.cross(k, points) * s + np.outer(points @ k, k) * (1 - c)


def corners(layout: Layout) -> np.ndarray:
    b = layout.body
    return 0.5 * np.array(
        [[sx * b.length, sy * b.width, sz * b.height] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )


def edges(points: np.ndarray) -> np.ndarray:
    """A box's 12 edges as one polyline broken by NaN rows."""
    out = []
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:  # corners differing in one coordinate
                out += [points[i], points[j], [np.nan] * 3]
    return np.array(out)


def coil(bottom: np.ndarray, top: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """A zigzag spring from `bottom` to `top`: straight ends, COILS turns between. It zigzags across `rest` (the
    mount's axis at rest), squared to the spring as it leans: picking the side from the leaning axis flipped it
    mid-swing, where the axis crossed the choice's threshold."""
    axis = top - bottom
    length = float(np.linalg.norm(axis))
    if length == 0:
        return np.array([bottom, top])
    a = axis / length
    side = np.cross(rest, [0.0, 0.0, 1.0] if abs(rest[2]) < 0.9 else [1.0, 0.0, 0.0])
    side -= (side @ a) * a
    side /= np.linalg.norm(side)
    n = 2 * COILS
    s = np.linspace(0.15, 0.85, n + 1)
    wiggle = 0.025 * np.array([0.0] + [(-1) ** i for i in range(1, n)] + [0.0])
    middle = bottom + np.outer(s, axis) + np.outer(wiggle, side)
    return np.vstack([bottom, middle, top])


def disc_rim(drive: Drive, phase: float = 0.0, points: int = 33) -> tuple[np.ndarray, np.ndarray]:
    """The disc's rim (points × 3) round its axis at its center, and its unbalance's spot at the angle `phase`."""
    n = drive.axis()
    u = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, u)
    a = np.linspace(0.0, 2 * math.pi, points)
    centre = np.array(drive.at)
    rim = centre + DISC * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v))
    spot = centre + 0.75 * DISC * (math.cos(phase) * u + math.sin(phase) * v)
    return rim, spot


class MountView(OrbitView, pg.PlotWidget):
    """The box on its mounts in 3D (see the module)."""

    YAW, PITCH = math.radians(35.0), math.radians(22.0)

    grabbed = QtCore.Signal()
    pulled = QtCore.Signal(float, float, float)
    released = QtCore.Signal()
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float, float, float)
    grip_released = QtCore.Signal(str)
    turned = QtCore.Signal()  # the view was turned: a view sharing it follows

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The box on its mounts")
        self.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.yaw, self.pitch = self.YAW, self.PITCH
        self._drag: QtCore.QPointF | None = None
        self._hold: tuple[str, QtCore.QPointF] | None = None
        self.layout_ = Layout()
        self.placed = False  # nothing drawn (or taken) until `set_layout`
        self.drive = Drive()
        self.centre = np.zeros(3)
        self.q = np.zeros(6)
        self.magnification = 1.0
        self.phase = 0.0
        plot = self.getPlotItem()
        self.floor = QtWidgets.QGraphicsPathItem()
        self.rest = pg.PlotCurveItem(connect="finite")
        self.edges = pg.PlotCurveItem(connect="finite")
        self.springs = pg.PlotCurveItem(connect="finite")
        self.pads = pg.PlotCurveItem(connect="finite")
        self.cross = pg.PlotCurveItem(connect="finite")
        self.rim = pg.PlotCurveItem()
        self.crank = pg.PlotCurveItem()
        self.roll_axis = pg.PlotCurveItem()
        self.spot = Dot(7)
        self.com = Dot(9)
        self.factor = pg.TextItem(anchor=(0.5, 0.0))
        self.grips = {n: QtWidgets.QGraphicsEllipseItem() for n in GRIPS}
        for item in (
            self.floor,
            self.rest,
            self.springs,
            self.pads,
            self.edges,
            self.cross,
            self.crank,
            self.roll_axis,
            self.rim,
            self.factor,
        ):
            plot.addItem(item)
        plot.addItem(self.spot, ignoreBounds=True)
        plot.addItem(self.com, ignoreBounds=True)
        for grip in self.grips.values():
            grip.setZValue(30)
            plot.addItem(grip)
        self.com.setZValue(31)
        self.apply_theme()

    # ------------------------------------------------------------------ what's drawn
    def set_layout(self, layout: Layout, drive: Drive, centre: np.ndarray) -> None:
        """A new box, mounts or disc: what doesn't move is drawn again; `centre` is the elastic center."""
        self.layout_, self.drive, self.centre = layout, drive, centre
        self.placed = True
        self._place_static()

    def mount_feet(self) -> np.ndarray:
        """Where the mounts stand on the floor (4 × 3)."""
        return np.array([np.array(m.position) - SPRING * np.array(m.axis) for m in self.layout_.mounts()])

    def _place_static(self) -> None:
        layout = self.layout_
        b = layout.body
        ground = self.mount_feet()
        z0 = float(ground[:, 2].min())
        reach = 0.75 * max(b.length, b.width) + 0.1
        rim = np.array([[sx * reach, sy * reach, z0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        sx, sy = self.project(rim)
        path = QtGui.QPainterPath()
        path.moveTo(float(sx[0]), float(sy[0]))
        for a, c in zip(sx[1:], sy[1:]):
            path.lineTo(float(a), float(c))
        self.floor.setPath(path)
        self.rest.setData(*self.project(edges(corners(layout))))
        pads = []
        for g in ground:
            pads += [g + [0.03, 0.0, 0.0], g - [0.03, 0.0, 0.0], [np.nan] * 3]
            pads += [g + [0.0, 0.03, 0.0], g - [0.0, 0.03, 0.0], [np.nan] * 3]
        self.pads.setData(*self.project(np.array(pads)))
        c, d = self.centre, 0.03
        cross = [c - [d, 0, 0], c + [d, 0, 0], [np.nan] * 3, c - [0, d, 0], c + [0, d, 0], [np.nan] * 3]
        self.cross.setData(*self.project(np.array(cross + [c - [0, 0, d], c + [0, 0, d]])))
        long = 0.6 * max(b.length, b.height)
        if self.drive.kind is Excitation.TORQUE:
            a = torque_roll_axis(b, self.drive.axis())
            self.roll_axis.setData(*self.project(np.array([-long * a, long * a])))
        else:
            self.roll_axis.setData([], [])
        lowest = min(z0, -0.5 * b.height)
        top = 0.5 * b.height + 0.12
        span = max(reach * 1.2, 0.5 * (top - lowest) + 0.15)
        mid = 0.5 * (top + lowest) * math.cos(self.pitch)
        self.setRange(xRange=(-span, span), yRange=(mid - span * 0.75, mid + span * 0.75), padding=0)
        _, fy = self.project(np.array([[0.0, 0.0, lowest]]))
        self.factor.setPos(0.0, float(fy[0]) - 0.02)
        self.turned.emit()
        self._draw()

    def set_motion(self, q: np.ndarray, magnification: float, phase: float = 0.0) -> None:
        """The box displaced by q (m, rad), drawn `magnification` times larger; the disc's angle `phase`."""
        self.q, self.magnification, self.phase = np.asarray(q, dtype=float), magnification, phase
        self._draw()

    def moved(self, points: np.ndarray) -> np.ndarray:
        """Points on the box (n × 3, at rest) where it's drawn now (a large rotation, so the drawing doesn't
        stretch)."""
        q = self.q * self.magnification
        return rotate(points, q[3:]) + q[:3]

    @coalesce.coalesced(leaf=True)
    def _draw(self) -> None:
        self.edges.setData(*self.project(edges(self.moved(corners(self.layout_)))))
        springs = []
        feet = self.mount_feet()
        for m, foot in zip(self.layout_.mounts(), feet):
            top = self.moved(np.array([m.position]))[0]
            springs += list(coil(foot, top, np.array(m.axis))) + [[np.nan] * 3]
        self.springs.setData(*self.project(np.array(springs)))
        rim, spot = disc_rim(self.drive, self.phase)
        self.rim.setData(*self.project(self.moved(rim)))
        sx, sy = self.project(self.moved(spot[None]))
        self.spot.setData([float(sx[0])], [float(sy[0])])
        n, at = self.drive.axis(), np.array(self.drive.at)
        self.crank.setData(*self.project(self.moved(np.array([at - AXIS * n, at + AXIS * n]))))
        cx, cy = self.project(self.moved(np.zeros((1, 3))))
        self.com.setData([float(cx[0])], [float(cy[0])])
        self.factor.setText(f"motion × {sig(self.magnification, 3)}" if self.magnification > 1.0 else "")
        self._place_grips()

    def apply_theme(self) -> None:
        c = colors
        grid = QtGui.QColor(c.grey)
        grid.setAlpha(40)
        self.floor.setBrush(QtGui.QBrush(grid))
        self.floor.setPen(pg.mkPen(c.grey, width=1))
        self.rest.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.edges.setPen(pg.mkPen(c.mass[0], width=2.5))
        self.springs.setPen(pg.mkPen(c.strong, width=1.5))
        self.pads.setPen(pg.mkPen(c.strong, width=3))
        self.cross.setPen(pg.mkPen(c.fit, width=2.5))
        self.rim.setPen(pg.mkPen(c.force, width=2))
        self.crank.setPen(pg.mkPen(c.grey, width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.roll_axis.setPen(pg.mkPen(c.mass[2], width=2))
        self.spot.setBrush(pg.mkBrush(c.force))
        self.spot.setPen(pg.mkPen(None))
        self.com.setBrush(pg.mkBrush(c.strong))
        self.com.setPen(pg.mkPen(None))
        self.factor.setColor(c.muted)
        for grip in self.grips.values():
            grip.setPen(pg.mkPen(c.strong, width=1.5))
            grip.setBrush(pg.mkBrush(None))

    # ------------------------------------------------------------------ the hand
    def _px(self) -> float:
        rect = self.getPlotItem().vb.viewRect()
        return rect.width() / max(self.getPlotItem().vb.width(), 1.0)

    def grip_spots(self) -> dict[str, np.ndarray]:
        """Where each grip is in space, as drawn now."""
        m = self.layout_.mounts()[self.front()]
        n, at = self.drive.axis(), np.array(self.drive.at)
        b = self.layout_.body
        return {
            "com": self.moved(np.zeros((1, 3)))[0],
            "mount": self.mount_feet()[self.front()],
            "tilt": self.moved(np.array([m.position]))[0],
            "disc": self.moved(at[None])[0],
            "axis": self.moved((at + AXIS * n)[None])[0],
            "mass": self.moved(np.array([[0.5 * b.length, -0.5 * b.width, 0.5 * b.height]]))[0],
        }

    def front(self) -> int:
        """The mount nearest the eye: the one whose grips are drawn (the others hide behind the box)."""
        ex, ey = self._axes()
        toward = np.cross(ex, ey)
        return int(np.argmax([np.array(m.position) @ toward for m in self.layout_.mounts()]))

    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip or the box ("box", its top face's middle) is, in view coordinates (tests take them)."""
        if name == "box":
            b = self.layout_.body
            p = self.moved(np.array([[-0.25 * b.length, 0.0, 0.5 * b.height]]))[0]
        else:
            p = self.grip_spots()[name]
        x, y = self.project(p[None])
        return QtCore.QPointF(float(x[0]), float(y[0]))

    def _place_grips(self) -> None:
        r = GRIP_PX * self._px()
        for name, grip in self.grips.items():
            p = self.press_point(name)
            grip.setRect(QtCore.QRectF(p.x() - r, p.y() - r, 2 * r, 2 * r))

    def _axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The screen's x and y directions, in space."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([cy, -sy, 0.0]), np.array([sy * sp, cy * sp, cp])

    def _view_pos(self, event) -> QtCore.QPointF:
        return self.getPlotItem().vb.mapSceneToView(self.mapToScene(event.position().toPoint()))

    def _on_box(self, pos: QtCore.QPointF) -> bool:
        x, y = self.project(self.moved(corners(self.layout_)))
        return bool(x.min() <= pos.x() <= x.max() and y.min() <= pos.y() <= y.max())

    def _hit(self, pos: QtCore.QPointF) -> str | None:
        if not self.placed:
            return None
        near = NEAR_PX * self._px()
        for name in GRIPS:
            p = self.press_point(name)
            if math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= near:
                return name
        return "box" if self._on_box(pos) else None

    def _moved_by(self, pos: QtCore.QPointF) -> np.ndarray:
        assert self._hold is not None, "a drag starts where it was taken"
        start = self._hold[1]
        ex, ey = self._axes()
        return (pos.x() - start.x()) * ex + (pos.y() - start.y()) * ey

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = self._view_pos(event)
            what = self._hit(pos)
            if what is not None:
                self._hold = (what, pos)
                if what == "box":
                    self.grabbed.emit()
                else:
                    self.grip_taken.emit(what)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._hold is None:
            super().mouseMoveEvent(event)
            return
        d = self._moved_by(self._view_pos(event))
        if self._hold[0] == "box":
            self.pulled.emit(float(d[0]), float(d[1]), float(d[2]))
        else:
            self.grip_moved.emit(self._hold[0], float(d[0]), float(d[1]), float(d[2]))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._hold is None:
            super().mouseReleaseEvent(event)
            return
        what = self._hold[0]
        self._hold = None
        if what == "box":
            self.released.emit()
        else:
            self.grip_released.emit(what)
        event.accept()


class ForcesView(QtWidgets.QWidget):
    """The forces on the box, on its outline held still (see the module)."""

    ROWS = 6  # four mounts, the load, the net

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setToolTip("")
        self.labels = [LiveLabel() for _ in range(self.ROWS + 1)]  # the last: the moment
        column = QtWidgets.QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        for label in self.labels:
            column.addWidget(label)
        column.addStretch(1)
        self.plot = pg.PlotWidget()
        self.plot.setAccessibleName("The forces on the box")
        self.plot.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.plot.hideAxis(side)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.outline = pg.PlotCurveItem(connect="finite")
        self.arrows = [pg.PlotCurveItem(connect="finite") for _ in range(self.ROWS)]
        self.plot.addItem(self.outline)
        for item in self.arrows:
            self.plot.addItem(item)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addLayout(column)
        row.addWidget(self.plot, 1)
        self.yaw, self.pitch = MountView.YAW, MountView.PITCH
        self.layout_ = Layout()
        self._last: FreeBody3 | None = None
        self._roles: list[str] = []
        self.apply_theme()

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from ..core.rotation import project_z_up

        return project_z_up(p, self.yaw, self.pitch)

    def set_view(self, layout: Layout, yaw: float, pitch: float) -> None:
        self.layout_, self.yaw, self.pitch = layout, yaw, pitch
        self.outline.setData(*self.project(edges(corners(layout))))
        b = layout.body
        reach = 0.75 * max(b.length, b.width, b.height) + 0.15
        self.plot.setRange(xRange=(-reach, reach), yRange=(-reach, reach), padding=0)
        self._draw_arrows()

    def draw(self, fb: FreeBody3) -> None:
        """The forces `fb` (their arrows sized by its scale), each with its head, its size in the column."""
        self._last = fb
        self._draw_arrows()

    @coalesce.coalesced(leaf=True)
    def _draw_arrows(self) -> None:
        fb = self._last
        if fb is None:
            return
        rows = (*fb.forces, fb.net)
        b = self.layout_.body
        room = 0.8 * max(b.length, b.width, b.height)
        head = 0.06 * room
        for item, label, f in zip(self.arrows, self.labels, rows):
            at = np.array(f.at)
            tip = at + room * fb.scale * np.array(f.vector)
            x, y = self.project(np.array([at, tip]))
            dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
            length = math.hypot(dx, dy)
            if length > 2 * head:  # a head where the arrow is long enough to carry one
                ux, uy = dx / length, dy / length
                for s in (1.0, -1.0):
                    hx = x[1] - head * (ux * 0.87 - s * uy * 0.5)
                    hy = y[1] - head * (uy * 0.87 + s * ux * 0.5)
                    x = np.append(x, [np.nan, x[1], hx])
                    y = np.append(y, [np.nan, y[1], hy])
            item.setData(x, y)
            label.setText(f"<span style='color:{role(f.role)}'>{f.label}</span>")
        self.labels[-1].setText(fb.moment)
        roles = [f.role for f in rows]
        if roles != self._roles:
            self._roles = roles
            for item, r in zip(self.arrows, roles):
                item.setPen(pg.mkPen(role(r), width=2.5))

    def apply_theme(self) -> None:
        self.outline.setPen(pg.mkPen(colors.grey, width=1))
        self._roles = []
        self._draw_arrows()
