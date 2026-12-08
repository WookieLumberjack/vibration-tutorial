"""The Gyroscope page's 3D view of the top (#478 Phase 5): an orthographic projection, turned by dragging off the
top, that draws the disk (or a tippe top's ball) on its stem, the axis's trail and the turning points' circles, and
the vectors ω, L and τ (or the friction F on a table). The page passes it each frame's state (`draw`).

It forwards what the hand does to the top as it runs; what each means is the view model's
(`view_models/gyroscope.py`):

- **A push:** drag from the end of the axis (the dot) and let go: `pushed(drag, at)`, the drag in space (m) and
  where it was taken, from the tip; the drag is drawn as an arrow while it lasts.
- **A spin:** hold the ring on the disk's rim (it stays put as the disk spins under it) and drag along the rim:
  `spin_held(way)`, +1 with the spin (it spins up) or −1 against it, sent again as the way changes;
  `spin_released()` when let go.

Working on it: `tests/smoke/test_smoke_rotating.py`'s Gyroscope tests push and spin it (`press_point`).
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.gyroscope import Shape, Top
from ..core.sliding_top import RoundTop
from ..course.style import colors
from .lesson import Dot
from .orbit_view import OrbitView

GRIP_PX = 7.0  # the rim's grip's radius on screen
NEAR_PX = 12.0  # how near a press must be to the axis's end or the rim's grip
VIEW_TIP = (
    "<p>The top on its tip, in 3D: drag off the top to turn the view, double-click to reset it. The line through "
    "the disk is its axis and the tick on the disk a mark that turns with it; the thin line is where the end of the "
    "axis has been, between the dotted circles at the turning points it has now. With <i>Vectors</i> ticked: the "
    "angular momentum L, the angular velocity ω and gravity's moment τ (on a table, friction F), each scaled to "
    "fit.</p>"
    "<p><b>Handle it as it runs:</b> drag from the end of its axis and let go to <b>push</b> it; hold the ring "
    "on its rim and drag along the rim to <b>spin it</b> up (with the spin) or down (against it).</p>"
)


class TopView(OrbitView, pg.PlotWidget):
    """The top in 3D, orthographically projected; drag off it to turn it, on its grips to push or spin it."""

    pushed = QtCore.Signal(object, object)  # (the drag in space (m), where it was taken: the axis's end)
    spin_held = QtCore.Signal(int)  # +1 with the spin, −1 against it
    spin_released = QtCore.Signal()

    YAW, PITCH = math.radians(25.0), math.radians(20.0)
    RIM = 48  # points round the disk

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The top in 3D")
        self.setToolTip(VIEW_TIP)
        self.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.yaw, self.pitch = self.YAW, self.PITCH
        self._drag: QtCore.QPointF | None = None
        self.top = Top()
        self.round: RoundTop | None = None  # on a table
        self.ball = False
        self.reach = 1.0  # the drawn axis's length (m)
        self.turning: tuple[float, ...] = (0.0, 0.0)
        self.show_vectors = True
        self._last: tuple | None = None
        self._hold: tuple[str, QtCore.QPointF] | None = None  # a grip taken: "end" or "rim", and where
        self._way = 0  # the rim's drag: +1 with the spin, −1 against it
        self._rim_at = np.zeros(3)  # the rim's grip, in space (m)
        self._end_at = np.zeros(3)  # the axis's end
        self._spin_dir = np.zeros(3)  # which way the rim moves at the grip as it spins

        plot = self.getPlotItem()
        self.table = QtWidgets.QGraphicsPathItem()
        self.vertical = pg.PlotCurveItem()
        self.circles = pg.PlotCurveItem(connect="finite")  # the turning points' circles
        self.trail = pg.PlotCurveItem()
        self.track = pg.PlotCurveItem()  # the tip's, on the table
        self.stem = pg.PlotCurveItem()
        self.tip = pg.PlotCurveItem()  # a round tip's outline
        self.disc = QtWidgets.QGraphicsPathItem()
        self.rim = pg.PlotCurveItem()
        self.spoke = pg.PlotCurveItem()
        self.axis_line = pg.PlotCurveItem()
        self.vectors = [pg.PlotCurveItem() for _ in range(3)]  # L, ω, τ
        self.labels = [pg.TextItem(t, anchor=(0.5, 0.5)) for t in ("L", "ω", "τ")]
        self.end = Dot(7)
        self.push_line = pg.PlotCurveItem()  # a push's drag, while it lasts
        self.rim_grip = QtWidgets.QGraphicsEllipseItem()
        self.rim_grip.setZValue(30)
        for item in (
            self.table,
            self.vertical,
            self.circles,
            self.trail,
            self.track,
            self.stem,
            self.tip,
            self.disc,
            self.rim,
            self.spoke,
            self.axis_line,
            *self.vectors,
            *self.labels,
            self.push_line,
            self.rim_grip,
        ):
            plot.addItem(item)
        plot.addItem(self.end, ignoreBounds=True)
        self.apply_theme()

    def set_top(self, top: Top, turning: tuple[float, ...], round_top: RoundTop | None = None) -> None:
        """A new top or launch: its size sets the view's, and its turning points the circles (none on a table,
        where the view follows the top: its center of mass stays over the middle)."""
        self.top, self.turning, self.round = top, turning, round_top
        self.ball = round_top is not None and round_top.rim == 0
        self.reach = 2.4 * top.radius if self.ball else 1.6 * max(top.height, top.corner)
        self.labels[2].setText("F" if round_top is not None else "τ")
        self._last = None
        self._place_static()

    def _place_static(self) -> None:
        R = self.reach
        ring = np.linspace(0, 2 * math.pi, 97)
        table = np.stack([1.1 * R * np.cos(ring), 1.1 * R * np.sin(ring), np.zeros_like(ring)], axis=1)
        sx, sy = self.project(table)
        path = QtGui.QPainterPath()
        path.moveTo(float(sx[0]), float(sy[0]))
        for a, b in zip(sx[1:], sy[1:]):
            path.lineTo(float(a), float(b))
        self.table.setPath(path)
        vx, vy = self.project(np.array([[0, 0, 0], [0, 0, 1.15 * R]]))
        self.vertical.setData(vx, vy)
        lines = []
        for th in self.turning:
            circle = np.stack(
                [
                    R * math.sin(th) * np.cos(ring),
                    R * math.sin(th) * np.sin(ring),
                    R * math.cos(th) * np.ones_like(ring),
                ],
                axis=1,
            )
            lines.append(circle)
            lines.append(np.full((1, 3), np.nan))
        if lines:
            self.circles.setData(*self.project(np.concatenate(lines)))
        else:
            self.circles.setData([], [])
        span = 1.25 * R
        self.setRange(xRange=(-span, span), yRange=(-0.6 * span, 1.2 * span), padding=0)
        if self._last is not None:
            self.draw(*self._last)

    def _anchor(self, axis: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Where the drawn axis starts, for axes (..., 3) and centers of mass G: the stem's end (the tip), or a
        ball's center."""
        rt = self.round
        if rt is None:
            return np.zeros_like(axis)
        hub = centre - rt.offset * axis  # the round tip's center
        return hub if self.ball else hub - rt.radius * axis

    def _outline(self, item: QtWidgets.QGraphicsPathItem, x: np.ndarray, y: np.ndarray) -> None:
        path = QtGui.QPainterPath()
        path.moveTo(float(x[0]), float(y[0]))
        for a, b in zip(x[1:], y[1:]):
            path.lineTo(float(a), float(b))
        item.setPath(path)

    def draw(
        self,
        axis: np.ndarray,
        mark: np.ndarray,
        momentum: np.ndarray,
        trail: np.ndarray,
        centre: np.ndarray | None = None,
        trail_centres: np.ndarray | None = None,
        track: np.ndarray | None = None,
        force: np.ndarray | None = None,
    ) -> None:
        """The top with its axis along `axis` (a unit vector), the disk's mark toward `mark`, and L; `trail` is
        where the axis has pointed (n, 3). On a table: G at `centre` (drawn over the middle), G when the axis
        pointed along `trail` (n, 3; its height), where the tip has touched the table (`track`, (m, 2)) and the
        friction."""
        self._last = (axis, mark, momentum, trail, centre, trail_centres, track, force)
        top, R = self.top, self.reach
        here = np.zeros(3) if centre is None else np.array([centre[0], centre[1], 0.0])
        G = top.height * axis if centre is None else centre - here
        anchor = self._anchor(axis, G)
        ring = np.linspace(0, 2 * math.pi, self.RIM + 1)[:, None]
        side = np.cross(axis, mark)
        if self.ball:
            rt = self.round
            assert rt is not None  # a ball is only ever on a table
            # its outline is a circle on the screen whatever the view; its equator turns with it
            cx, cy = self.project(anchor)
            self._outline(self.disc, cx + rt.radius * np.cos(ring[:, 0]), cy + rt.radius * np.sin(ring[:, 0]))
            rim = anchor + rt.radius * (np.cos(ring) * mark + np.sin(ring) * side)
            spoke = np.array([anchor, anchor + rt.radius * mark])
            self.stem.setData([], [])
            self.tip.setData([], [])
            start = anchor
        else:
            if top.shape is Shape.DISC:
                rim = G + top.radius * (np.cos(ring) * mark + np.sin(ring) * side)
            else:  # its corners, half a side along the mark and half the other across it
                across = top.breadth if top.shape is Shape.RECTANGLE else top.radius
                k = 0.5 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]]) * [top.radius, across]
                rim = G + k[:, :1] * mark + k[:, 1:] * side
            self._outline(self.disc, *self.project(rim))
            spoke = np.array([G, G + (1.0 if top.shape is Shape.DISC else 0.5) * top.radius * mark])
            if self.round is None:
                self.tip.setData([], [])
            else:
                hub = anchor + self.round.radius * axis
                hx, hy = self.project(hub)
                self.tip.setData(
                    hx + self.round.radius * np.cos(ring[:, 0]), hy + self.round.radius * np.sin(ring[:, 0])
                )
            tx, ty = self.project(np.array([anchor, G]))
            self.stem.setData(tx, ty)
            start = G
        rx, ry = self.project(rim)
        self.rim.setData(rx, ry)
        sx, sy = self.project(spoke)
        self.spoke.setData(sx, sy)
        end = anchor + R * axis
        ax, ay = self.project(np.array([start, end]))
        self.axis_line.setData(ax, ay)
        ex, ey = self.project(end)
        self.end.setData([ex], [ey])
        if trail.size:
            ends = R * trail
            if trail_centres is not None:  # each over the middle, as the top is drawn: where it pointed, not went
                ends = ends + self._anchor(trail, trail_centres * [0.0, 0.0, 1.0])
            px, py = self.project(ends)
            self.trail.setData(px, py)
        else:
            self.trail.setData([], [])
        if track is not None and track.size:
            flat = np.column_stack([track[:, 0] - here[0], track[:, 1] - here[1], np.zeros(len(track))])
            self.track.setData(*self.project(flat))
        else:
            self.track.setData([], [])
        self._draw_vectors(axis, mark, momentum, np.zeros(3) if centre is None else G, force)
        self._place_grip(axis, G, momentum, end)

    def _place_grip(self, axis: np.ndarray, G: np.ndarray, momentum: np.ndarray, end: np.ndarray) -> None:
        """The rim's grip, where the rim crosses the horizontal through G (it doesn't spin with the disk), and the
        way the rim moves there as it spins (for the drag's sign)."""
        across = np.cross([0.0, 0.0, 1.0], axis)
        size = float(np.linalg.norm(across))
        across = across / size if size > 1e-9 else np.array([1.0, 0.0, 0.0])
        rim = self.round.radius if self.ball and self.round is not None else self.top.corner
        self._rim_at = G + rim * across
        spin = float(momentum @ axis)
        self._spin_dir = (1.0 if spin >= 0 else -1.0) * np.cross(axis, across)
        self._end_at = end
        r = GRIP_PX * self._px()
        x, y = self.project(self._rim_at)
        self.rim_grip.setRect(QtCore.QRectF(float(x) - r, float(y) - r, 2 * r, 2 * r))

    def _draw_vectors(
        self, axis: np.ndarray, mark: np.ndarray, momentum: np.ndarray, origin: np.ndarray, force: np.ndarray | None
    ) -> None:
        top, R = self.top, self.reach
        size = float(np.linalg.norm(momentum))
        if not self.show_vectors or size == 0:
            for item, label in zip(self.vectors, self.labels):
                item.setData([], [])
                label.hide()
            return
        along = float(momentum @ axis)
        rt = self.round
        i1, i3 = (top.transverse, top.polar) if rt is None else (rt.central, rt.polar)
        omega = momentum / i1 + (1 / i3 - 1 / i1) * along * axis
        if rt is None and not top.symmetric:  # a rectangle's own y axis has I₂
            side = np.cross(axis, mark)
            omega = omega + (1 / top.second - 1 / i1) * float(momentum @ side) * side
        if rt is None:
            third = -top.weight_moment * np.cross(axis, [0.0, 0.0, 1.0])
        else:
            third = np.zeros(3) if force is None else np.array([force[0], force[1], 0.0])
        for item, label, v, length in zip(
            self.vectors, self.labels, (momentum, omega, third), (1.25 * R, 1.05 * R, 0.6 * R)
        ):
            n = float(np.linalg.norm(v))
            if n < 1e-12:
                item.setData([], [])
                label.hide()
                continue
            tip = origin + length * v / n
            x, y = self.project(np.array([origin, tip]))
            item.setData(x, y)
            lx, ly = self.project(origin + 1.1 * (tip - origin))
            label.setPos(float(lx), float(ly))
            label.show()

    def apply_theme(self) -> None:
        c = colors
        grid = QtGui.QColor(c.grey)
        grid.setAlpha(40)
        self.table.setBrush(QtGui.QBrush(grid))
        self.table.setPen(pg.mkPen(c.grey, width=1))
        self.vertical.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.circles.setPen(pg.mkPen(c.fit, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.trail.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.track.setPen(pg.mkPen(c.mass[2], width=1.5))
        self.stem.setPen(pg.mkPen(c.strong, width=3))
        self.tip.setPen(pg.mkPen(c.strong, width=2))
        fill = QtGui.QColor(c.mass[0])
        fill.setAlpha(110)
        self.disc.setBrush(QtGui.QBrush(fill))
        self.disc.setPen(pg.mkPen(None))
        self.rim.setPen(pg.mkPen(c.mass[0], width=2))
        self.spoke.setPen(pg.mkPen(c.strong, width=3))
        self.axis_line.setPen(pg.mkPen(c.strong, width=1.5))
        self.end.setBrush(pg.mkBrush(c.mass[1]))
        self.end.setPen(pg.mkPen(None))
        for item, label, color in zip(self.vectors, self.labels, (c.force, c.mass[2], c.mass[3])):
            item.setPen(pg.mkPen(color, width=2.5))
            label.setColor(color)
        self.push_line.setPen(pg.mkPen(c.force, width=2.5))
        self.rim_grip.setPen(pg.mkPen(c.strong, width=2))
        self.rim_grip.setBrush(QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush))

    # ------------------------------------------------------------- the hand
    def _px(self) -> float:
        """View units (meters) a pixel."""
        vb = self.getPlotItem().vb
        return vb.viewRect().width() / max(vb.width(), 1.0)

    def _axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The screen's x and y directions, in space."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([cy, -sy, 0.0]), np.array([sy * sp, cy * sp, cp])

    def press_point(self, name: str) -> QtCore.QPointF:
        """Where the axis's end ("end") or the rim's grip ("rim") is, in view coordinates (tests take them)."""
        x, y = self.project(self._end_at if name == "end" else self._rim_at)
        return QtCore.QPointF(float(x), float(y))

    def _view_pos(self, event) -> QtCore.QPointF:
        return self.getPlotItem().vb.mapSceneToView(self.mapToScene(event.position().toPoint()))

    def _hit(self, pos: QtCore.QPointF) -> str | None:
        if self._last is None:  # nothing drawn yet
            return None
        near = NEAR_PX * self._px()
        for name in ("end", "rim"):
            p = self.press_point(name)
            if math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= near:
                return name
        return None

    def _dragged(self, start: QtCore.QPointF, pos: QtCore.QPointF) -> np.ndarray:
        ex, ey = self._axes()
        return (pos.x() - start.x()) * ex + (pos.y() - start.y()) * ey

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = self._view_pos(event)
            what = self._hit(pos)
            if what is not None:
                self._hold = (what, pos)
                self._way = 0
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._hold is None:
            super().mouseMoveEvent(event)
            return
        what, start = self._hold
        pos = self._view_pos(event)
        if what == "end":
            self.push_line.setData([start.x(), pos.x()], [start.y(), pos.y()])
        else:
            along = float(self._dragged(start, pos) @ self._spin_dir)
            way = 0 if abs(along) < 2 * self._px() else (1 if along > 0 else -1)
            if way and way != self._way:
                self._way = way
                self.spin_held.emit(way)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._hold is None:
            super().mouseReleaseEvent(event)
            return
        what, start = self._hold
        self._hold = None
        if what == "end":
            self.push_line.setData([], [])
            drag = self._dragged(start, self._view_pos(event))
            if float(np.linalg.norm(drag)) > 0:
                self.pushed.emit(drag, self._end_at.copy())
        elif self._way:
            self._way = 0
            self.spin_released.emit()
        event.accept()
