"""Self-excited vibration's body drawn live (#478 items 1, 4): the block on its moving belt, or a square section, a
cylinder or a wing section on its springs in a flow, moving as `view_models/live_self.LiveSelf` runs it.

`SelfView` draws what runs (`set_body` for what it is, `show` each frame):

- **The belt**: the block on a spring and a damper from the wall, sitting on a belt whose marks move at its speed
  (drawn at a pace that grows with it), the belt's arrow and speed under it; "stuck" over the block while it rides
  the belt.
- **The sections** (a meter of each, seen end on): on a spring and a damper from the ground, moving up and down
  across the flow from the left (its arrows grow with the speed). The cylinder trails its wake: where the wake
  oscillator's q stood as each bit of it was shed, carried downstream (`show`'s `trail`). The wing plunges and
  pitches about its elastic axis (the dot), its center of mass the ring behind it.

The motion is drawn magnified (the scale bar under it reads it), the largest recent swing filling `SWING` display
units; the wing's pitch with the same magnification as its nose's travel.

**The hand** (the view only forwards it; what it means is the page's and the model's `hold`): press on the body and
drag it along its motion (`grabbed`, `pulled(x)` in meters from rest along the body's coordinate: the block's x,
a section's y up, the wing's h down), let go (`let_go`). At rest the page magnifies it so the whole drag is a tap. **Grips**:
the handle on the body (its mass: drag up or right), on the spring and the damper (stiffer, more damping: drag up),
on the belt's or the flow's arrow (faster: drag right): `grip_taken(name)`, `grip_moved(name, distance)`,
`grip_released(name)`.

Working on it: `tests/test_self_page.py` taps and drags the grips with synthetic mouse events.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.style import colors, text_on
from ..view_models import live_self as ls
from ..view_models.grips import body_size
from ..view_models.text import fmt
from ..view_models.text import number as sig
from .animation import damper_path, spring_path
from .drag import Grabbable

VIEW = QtCore.QRectF(-0.3, -0.95, 3.1, 1.75)
SWING = 0.3  # display units the largest recent swing is drawn across
MAX_DRAG = 0.4
GRIP_R = 0.06
SCALE_Y = -0.88
# the belt
REST_X = 1.45  # the block's center at rest
SIDE = 0.4  # its side, at 1 kg
BELT_TOP, BELT_THICK = -0.3, 0.12
BELT_LEFT, BELT_RIGHT = 0.35, 2.75
BELT_ARROW_Y = -0.58
MARK_GAP = 0.25  # between the belt's marks
# the sections
BODY_X, BODY_Y = 1.75, 0.1  # at rest
SECTION = 0.4  # the square's side and the cylinder's diameter, drawn
SEMICHORD = 0.55  # the wing's, drawn
GROUND = -0.62
SPREAD = 0.11  # the spring left of the body's axis, the damper right
FLOW_ROWS = (-0.36, -0.06, 0.24, 0.54)
FLOW_LEFT = -0.2
WAKE_WAVE = 0.35  # display units between the wake's crests
WAKE_SWAY = 0.07  # display units a unit of the wake's q
MAX_PITCH = 1.2  # rad, drawn
WING_T = 0.12  # the section's thickness, of its chord
TIP = (
    "<p>What runs, moving (magnified: the bar underneath is to scale).</p><p><b>Tap it:</b> drag the body a little "
    "off rest and let go. <b>Change it as it runs:</b> drag the handle on the body (heavier, up or right), on the "
    "spring or the damper (up: more), or on the belt's or the flow's arrow (right: faster).</p>"
)


def _wing_outline() -> np.ndarray:
    """A symmetric section, chord 2 (semichords) from x = −1 (the nose) to 1, as a closed polygon."""
    x = 1 - np.cos(np.linspace(0.0, math.pi, 30))  # 0 … 2, closer at the nose
    t = WING_T * 2 * 5 * (0.2969 * np.sqrt(x / 2) - 0.126 * x / 2 - 0.3516 * (x / 2) ** 2 + 0.2843 * (x / 2) ** 3)
    t -= t[-1] * x / 2  # a closed trailing edge
    upper = np.column_stack((x - 1, t))
    lower = np.column_stack((x[::-1] - 1, -t[::-1]))
    return np.vstack((upper, lower))


WING = _wing_outline()


def _length(m: float) -> str:
    return fmt(m, "m", largest="", smallest="µ")


def _polygon(points: np.ndarray) -> QtGui.QPolygonF:
    return QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in points])


def axis_x(p: ls.Params) -> float:
    """The wing's elastic axis, semichords behind mid-chord: e behind the quarter chord."""
    return -0.5 + p.e


class SelfView(Grabbable, pg.PlotWidget):
    grabbed = QtCore.Signal()
    pulled = QtCore.Signal(float)  # m from rest, along the body's coordinate
    let_go = QtCore.Signal()
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)  # display units since taken (+ to grow)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The self-excited body, moving")
        self.setToolTip(TIP)
        self.setMouseTracking(True)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setRange(VIEW, padding=0)
        self.params = ls.Params()
        self.gain = 1.0  # display units a meter
        self.held: object = False  # True while the body's held, a grip's name while it's dragged
        self._grip_from: QtCore.QPointF | None = None
        self._grab_from = 0.0  # where the press was along the motion, from the body's drawn place
        self._offset = 0.0  # the body's drawn offset now
        self._pitch = 0.0  # the wing's drawn pitch now
        self._side = SIDE  # the block's, drawn

        def add(item, z: float = 0.0):
            item.setZValue(z)
            self.addItem(item)
            return item

        self.wall = add(pg.PlotDataItem(), 1)
        self.hatch = add(pg.PlotDataItem(connect="finite"), 1)
        self.spring = add(pg.PlotDataItem(), 2)
        self.damper = add(pg.PlotDataItem(connect="finite"), 2)
        self.belt = add(pg.PlotDataItem(connect="finite"), 1)
        self.rollers = [add(QtWidgets.QGraphicsEllipseItem(), 1) for _ in range(2)]
        self.marks = add(pg.PlotDataItem(connect="finite"), 1)
        self.arrow = add(pg.PlotDataItem(connect="finite"), 1)  # the belt's, or the flow's rows
        self.block = add(QtWidgets.QGraphicsRectItem(), 5)
        self.shape = add(QtWidgets.QGraphicsPolygonItem(), 5)
        self.pivot = add(QtWidgets.QGraphicsEllipseItem(), 6)
        self.cg = add(QtWidgets.QGraphicsEllipseItem(), 6)
        self.wake = add(pg.PlotDataItem(), 0)
        self.rest = add(pg.PlotDataItem(), 0)
        self.mass_label = add(pg.TextItem(anchor=(0.5, 0.5)), 7)
        self.spring_label = add(pg.TextItem(anchor=(1.0, 0.5)), 7)
        self.speed_label = add(pg.TextItem(anchor=(0.0, 0.5)), 7)
        self.stuck_label = add(pg.TextItem("stuck", anchor=(0.5, 1.0)), 7)
        self.grips = {
            name: add(QtWidgets.QGraphicsEllipseItem(), 8) for name in ("mass", "stiffness", "damping", "speed")
        }
        self.scale_bar = add(pg.PlotDataItem([0.0, SWING], [SCALE_Y, SCALE_Y]))
        self.scale_text = add(pg.TextItem(anchor=(0, 0.5)))
        self.scale_text.setPos(SWING + 0.05, SCALE_Y)
        self.apply_theme()
        self.set_body(self.params)

    # ------------------------------------------------------------- what it is
    def apply_theme(self) -> None:
        c = colors
        pen = pg.mkPen(c.structure, width=2)
        self.wall.setPen(pg.mkPen(c.structure, width=4))
        for item in (self.hatch, self.spring, self.damper, self.belt):
            item.setPen(pen)
        for roller in self.rollers:
            roller.setPen(pen)
            roller.setBrush(pg.mkBrush(c.background))
        self.marks.setPen(pg.mkPen(c.grey, width=2))
        self.arrow.setPen(pg.mkPen(c.faint, width=2))
        self.wake.setPen(pg.mkPen(c.faint, width=2))
        self.rest.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashLine))
        fill = c.mass[0]
        for item in (self.block, self.shape):
            item.setBrush(pg.mkBrush(fill))
            item.setPen(pg.mkPen(c.structure, width=1.5))
        self.pivot.setPen(pg.mkPen(c.structure, width=1))
        self.pivot.setBrush(pg.mkBrush(c.background))
        self.cg.setPen(pg.mkPen(c.strong, width=2))
        self.cg.setBrush(QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush))
        self.mass_label.setColor(text_on(fill))
        for label in (self.spring_label, self.speed_label, self.stuck_label):
            label.setColor(c.muted)
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        self.scale_bar.setPen(pg.mkPen(c.grey, width=2))
        self.scale_text.setColor(c.muted)

    @property
    def belted(self) -> bool:
        return self.params.body == ls.BELT

    def set_body(self, p: ls.Params) -> None:
        """What runs (see the module): its parts shown, its fixed geometry and labels."""
        self.params = p
        belt = p.body == ls.BELT
        for item in (self.block, self.belt, self.marks, *self.rollers):
            item.setVisible(belt)
        self.shape.setVisible(not belt)
        self.pivot.setVisible(p.body == ls.WING)
        self.cg.setVisible(p.body == ls.WING)
        self.wake.setVisible(p.body == ls.VIV)
        self.mass_label.setVisible(p.body != ls.WING)
        self._side = SIDE * body_size(p.mass, 1.0) if belt else SIDE
        self.mass_label.setText(f"{sig(p.mass)} kg" if belt else f"{sig(p.mass)} kg/m")
        self.spring_label.setText(
            f"k = {fmt(p.stiffness, 'N/m', largest='M', smallest='')}\nc = {fmt(p.damping, 'N·s/m', smallest='')}"
        )
        self.speed_label.setText(f"{'V' if belt else 'U'} = {sig(p.speed, 3)} m/s")
        if belt:
            self._set_belt()
        else:
            self._set_section(p)
        self._arrow()
        self.show(0.0)

    def _set_belt(self) -> None:
        bottom, top = BELT_TOP - 0.02, BELT_TOP + 0.75
        self.wall.setData([0, 0], [bottom, top])
        hx, hy = [], []
        for yy in np.linspace(bottom + 0.05, top, 8):
            hx += [0, -0.1, np.nan]
            hy += [yy, yy - 0.1, np.nan]
        self.hatch.setData(hx, hy)
        r = BELT_THICK / 2
        mid = BELT_TOP - r
        self.belt.setData(
            [BELT_LEFT, BELT_RIGHT, np.nan, BELT_LEFT, BELT_RIGHT], [BELT_TOP, BELT_TOP, np.nan, mid - r, mid - r]
        )
        for roller, x in zip(self.rollers, (BELT_LEFT, BELT_RIGHT), strict=True):
            roller.setRect(QtCore.QRectF(x - r, mid - r, 2 * r, 2 * r))
        self.rest.setData([REST_X, REST_X], [BELT_TOP + self._side + 0.04, BELT_TOP + self._side + 0.12])

    def _set_section(self, p: ls.Params) -> None:
        x0, x1 = BODY_X - 0.42, BODY_X + 0.42
        self.wall.setData([x0, x1], [GROUND, GROUND])
        hx, hy = [], []
        for xx in np.linspace(x0 + 0.05, x1, 9):
            hx += [xx, xx - 0.1, np.nan]
            hy += [GROUND, GROUND - 0.1, np.nan]
        self.hatch.setData(hx, hy)
        self.rest.setData([BODY_X + 0.5, BODY_X + 0.62], [BODY_Y, BODY_Y])

    def _arrow_length(self) -> float:
        """The belt's or the flow's arrows: longer as it's faster, against the body's default speed."""
        s, s0 = self.params.speed, ls.defaults(self.params.body).speed
        return 0.12 + 0.5 * s / (s + s0)

    def _arrow(self) -> None:
        n = self._arrow_length()
        xs, ys = [], []
        rows = [(1.0, BELT_ARROW_Y)] if self.belted else [(FLOW_LEFT, y) for y in FLOW_ROWS]
        for x, y in rows:
            xs += [x, x + n, np.nan, x + n, x + n - 0.08, np.nan, x + n, x + n - 0.08, np.nan]
            ys += [y, y, np.nan, y, y + 0.05, np.nan, y, y - 0.05, np.nan]
        self.arrow.setData(xs, ys)
        x, y = rows[2] if not self.belted else rows[0]
        self.speed_label.setPos(x + n + 0.1, y) if self.belted else self.speed_label.setPos(
            FLOW_LEFT, FLOW_ROWS[-1] + 0.15
        )

    # ------------------------------------------------------------- the motion
    def fit(self, peak: float, at_once: bool = False) -> None:
        """Magnify: the largest recent swing `peak` (m) to fill SWING; at once if it grew, slowly as it dies;
        never under the hand."""
        if self.held is not False:
            return
        target = SWING / max(peak, 1e-7)
        self.gain = target if at_once or target < self.gain else self.gain + 0.03 * (target - self.gain)

    def show(self, x: float, theta: float = 0.0, stuck: bool = False, t: float = 0.0, trail=None) -> None:
        """The body at x (m from rest, along its coordinate), the wing at pitch θ (rad, nose up), the block
        `stuck`, the belt's marks at time t, and the cylinder's wake `trail` (ages in s, displacements in m, q)."""
        p = self.params
        self._offset = off = self.gain * x
        self.stuck_label.setVisible(stuck)
        if self.belted:
            self._show_belt(off, t)
        else:
            if p.body == ls.WING:
                off = -off  # h is down
                self._offset = off
                self._pitch = float(np.clip(theta * self.gain * p.semichord / SEMICHORD, -MAX_PITCH, MAX_PITCH))
            self._show_section(off, trail)
        self._place_grips()
        self.scale_text.setText(f"= {_length(SWING / self.gain)}")

    def _show_belt(self, off: float, t: float) -> None:
        s = self._side
        left = REST_X - s / 2 + off
        self.block.setRect(QtCore.QRectF(left, BELT_TOP, s, s))
        mid = BELT_TOP + s / 2
        rest_left = REST_X - s / 2
        self.spring.setData(*spring_path(0.0, left, mid + 0.09))
        self.damper.setData(*damper_path(0.0, left, mid - 0.09, rest_left))
        self.mass_label.setPos(left + s / 2, mid)
        self.spring_label.setPos(0.62 * left, BELT_TOP + s + 0.16)
        self.stuck_label.setPos(left + s / 2, BELT_TOP + s + 0.2)
        pace = 0.6 * self.params.speed / (self.params.speed + ls.defaults(ls.BELT).speed)
        shift = (pace * t) % MARK_GAP
        top = np.arange(BELT_LEFT + shift, BELT_RIGHT, MARK_GAP)
        bottom = np.arange(BELT_RIGHT - shift, BELT_LEFT, -MARK_GAP)
        low = BELT_TOP - BELT_THICK
        xs, ys = [], []
        for x in top:
            xs += [x, min(x + 0.06, BELT_RIGHT), np.nan]
            ys += [BELT_TOP - 0.025, BELT_TOP - 0.025, np.nan]
        for x in bottom:
            xs += [x, max(x - 0.06, BELT_LEFT), np.nan]
            ys += [low + 0.025, low + 0.025, np.nan]
        self.marks.setData(xs, ys)

    def _body_points(self, off: float) -> np.ndarray:
        p = self.params
        y = BODY_Y + off
        h = SECTION / 2
        if p.body == ls.GALLOP:
            return np.array([[BODY_X - h, y - h], [BODY_X + h, y - h], [BODY_X + h, y + h], [BODY_X - h, y + h]])
        if p.body == ls.VIV:
            a = np.linspace(0.0, 2 * math.pi, 48)
            return np.column_stack((BODY_X + h * np.cos(a), y + h * np.sin(a)))
        ax = axis_x(p)
        pts = (WING - [ax, 0.0]) * SEMICHORD
        ca, sa = math.cos(-self._pitch), math.sin(-self._pitch)  # nose (left) up is clockwise
        return pts @ np.array([[ca, sa], [-sa, ca]]) + [BODY_X, y]

    def _show_section(self, off: float, trail) -> None:
        p = self.params
        y = BODY_Y + off
        self.shape.setPolygon(_polygon(self._body_points(off)))
        bottom = y if p.body == ls.WING else y - SECTION / 2
        xs, ys = spring_path(GROUND, bottom, BODY_X - SPREAD)
        self.spring.setData(ys, xs)
        rest_bottom = BODY_Y if p.body == ls.WING else BODY_Y - SECTION / 2
        xs, ys = damper_path(GROUND, bottom, BODY_X + SPREAD, rest_bottom - GROUND)
        self.damper.setData(ys, xs)
        self.mass_label.setPos(BODY_X, y)
        self.spring_label.setPos(BODY_X - SPREAD - 0.1, 0.5 * (GROUND + bottom))
        r = 0.035
        self.pivot.setRect(QtCore.QRectF(BODY_X - r, y - r, 2 * r, 2 * r))
        if p.body == ls.WING:
            gx = p.x_cg * SEMICHORD
            cx, cy = BODY_X + gx * math.cos(self._pitch), y - gx * math.sin(self._pitch)
            rc = 0.045
            self.cg.setRect(QtCore.QRectF(cx - rc, cy - rc, 2 * rc, 2 * rc))
        if p.body == ls.VIV and trail is not None:
            ages, ds, qs = trail
            pace = WAKE_WAVE * max(p.shedding_hz, 1e-3)
            wx = BODY_X + SECTION / 2 + pace * np.asarray(ages)
            wy = BODY_Y + self.gain * np.asarray(ds) + WAKE_SWAY * np.asarray(qs)
            keep = wx <= VIEW.right()
            self.wake.setData(wx[keep], wy[keep])
        elif p.body == ls.VIV:
            self.wake.setData([], [])

    def _grip_spots(self) -> dict[str, tuple[float, float]]:
        p, off = self.params, self._offset
        n = self._arrow_length()
        if self.belted:
            s = self._side
            left = REST_X - s / 2 + off
            mid = BELT_TOP + s / 2
            return {
                "mass": (left + s, BELT_TOP + s),
                "stiffness": (0.5 * left, mid + 0.09),
                "damping": (0.3 * left, mid - 0.09),
                "speed": (1.0 + n, BELT_ARROW_Y),
            }
        y = BODY_Y + off
        bottom = y if p.body == ls.WING else y - SECTION / 2
        if p.body == ls.GALLOP:
            mass = (BODY_X + SECTION / 2, y + SECTION / 2)
        elif p.body == ls.VIV:
            mass = (BODY_X + SECTION / 2 * math.cos(math.pi / 4), y + SECTION / 2 * math.sin(math.pi / 4))
        else:
            tail = (1 - axis_x(p)) * SEMICHORD
            mass = (BODY_X + tail * math.cos(self._pitch), y - tail * math.sin(self._pitch))
        return {
            "mass": mass,
            "stiffness": (BODY_X - SPREAD, 0.5 * (GROUND + bottom)),
            "damping": (BODY_X + SPREAD, GROUND + 0.3 * (bottom - GROUND)),
            "speed": (FLOW_LEFT + n, FLOW_ROWS[2]),
        }

    def _place_grips(self) -> None:
        for name, (gx, gy) in self._grip_spots().items():
            self.grips[name].setRect(QtCore.QRectF(gx - GRIP_R, gy - GRIP_R, 2 * GRIP_R, 2 * GRIP_R))

    # ------------------------------------------------------------- the hand
    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip, or the body (`"body"`), is (tests drag them)."""
        if name == "body":
            if self.belted:
                s = self._side
                return QtCore.QPointF(REST_X - 0.2 * s + self._offset, BELT_TOP + 0.4 * s)
            return QtCore.QPointF(BODY_X - 0.05, BODY_Y + self._offset - 0.03)
        gx, gy = self._grip_spots()[name]
        return QtCore.QPointF(gx, gy)

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        for name, (gx, gy) in self._grip_spots().items():
            if (pos.x() - gx) ** 2 + (pos.y() - gy) ** 2 <= (1.5 * GRIP_R) ** 2:
                return name
        if self.belted:
            s = self._side
            left = REST_X - s / 2 + self._offset
            inside = left <= pos.x() <= left + s and BELT_TOP <= pos.y() <= BELT_TOP + s
            return "body" if inside else None
        poly = _polygon(self._body_points(self._offset))
        near = abs(pos.x() - BODY_X) <= 0.15 and abs(pos.y() - BODY_Y - self._offset) <= 0.15
        return "body" if poly.containsPoint(pos, QtCore.Qt.FillRule.OddEvenFill) or near else None

    def _along(self, pos: QtCore.QPointF) -> float:
        return pos.x() if self.belted else pos.y()

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        if what != "body":
            self._grip_from = pos
            self.grip_taken.emit(what)
            return
        self._grab_from = self._along(pos) - self._offset
        self.grabbed.emit()
        self._pull(pos)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        if what == "body":
            offset = float(np.clip(self._along(pos) - self._grab_from, -MAX_DRAG, MAX_DRAG))
            sign = -1.0 if self.params.body == ls.WING else 1.0
            self.pulled.emit(sign * offset / self.gain)
            return
        start = self._grip_from
        assert isinstance(what, str) and start is not None, "a grip's drag starts where it was taken"
        dx, dy = pos.x() - start.x(), pos.y() - start.y()
        self.grip_moved.emit(what, dx + dy if what == "mass" else dx if what == "speed" else dy)

    def _let_go(self, what: object) -> None:
        if what == "body":
            self.let_go.emit()
            return
        self._grip_from = None
        self.grip_released.emit(str(what))
