"""The Quarter-car's car drawn driving, live (#478 items 1, 4): the road going by, the tire, the wheel, the
suspension and the body, and grips that change the car as it drives.

`CarView` draws `view_models/quarter_car.CarPicture`: bottom to top, the road's profile (behind the car and the
road laid ahead of it), each tire (a spring) up to its wheel, the suspension (a spring and a damper) up to the
body, the body's rest level dashed, and the half car's body as a beam over both wheels, pitching. The car stays
put and the road goes by.

**Grips** (the page's `GRIPS`): the body's top corner (drag up or right: heavier), the wheel's corner (the same),
the front spring and the front damper (drag up: stiffer): `grip_taken(name)`, `grip_moved(name, distance)`
(display units since it was taken, + to grow), `grip_released(name)`. What a drag means is the page's: the view
only draws and forwards.

The axes aren't locked to one aspect (the view is wide and short), so the grips are sized in pixels.

Working on it: `tests/test_quarter_car_page.py` drags the grips with synthetic mouse events.
"""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.style import colors
from ..view_models.quarter_car import BODY_H, SUSP_H, SWING, TYRE_H, WHEEL_H, CarPicture
from .drag import Grabbable

GRIP_PX = 6.0  # a grip's radius (pixels)
Y_RANGE = (-SWING - 0.1, TYRE_H + WHEEL_H + SUSP_H + BODY_H + SWING + 0.25)


class CarView(Grabbable, pg.PlotWidget):
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)  # the grip, display units dragged since it was taken (+ to grow)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The car driving over the road")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.setMouseTracking(True)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.held = False
        self._picture: CarPicture | None = None
        self._range: tuple[float, float] | None = None
        self._grip_from: QtCore.QPointF | None = None

        def add(item, z: float = 0.0):
            item.setZValue(z)
            self.addItem(item)
            return item

        self.road = add(pg.PlotDataItem(), 0)
        self.rest = add(pg.PlotDataItem(), 0)
        self.tyres = add(pg.PlotDataItem(connect="finite"), 1)
        self.springs = add(pg.PlotDataItem(connect="finite"), 1)
        self.dampers = add(pg.PlotDataItem(connect="finite"), 1)
        self.wheels: list[QtWidgets.QGraphicsRectItem] = [add(QtWidgets.QGraphicsRectItem(), 2) for _ in range(2)]
        self.body = add(QtWidgets.QGraphicsPolygonItem(), 3)
        self.grips = {
            name: add(QtWidgets.QGraphicsEllipseItem(), 10) for name in ("sprung", "spring", "damper", "unsprung")
        }
        # each label beside its grip, away from the others: the body's above its corner to the left, the spring's
        # to its left, the damper's and the wheel's to their right
        anchors = {"sprung": (1, 1), "spring": (1, 0.5), "damper": (0, 0.5), "unsprung": (0, 0)}
        self.labels = {name: add(pg.TextItem(anchor=anchors[name]), 9) for name in self.grips}
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        self.road.setPen(pg.mkPen(c.structure, width=3))
        for item in (self.tyres, self.springs, self.dampers):
            item.setPen(pg.mkPen(c.structure, width=2))
        self.rest.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashLine))
        for rect in self.wheels:
            rect.setBrush(pg.mkBrush(c.mass[1]))
            rect.setPen(pg.mkPen(c.structure, width=1.5))
        self.body.setPen(pg.mkPen(c.structure, width=1.5))
        self.body.setBrush(pg.mkBrush(c.mass[0]))
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        for label in self.labels.values():
            label.setColor(c.muted)
        if self._picture is not None:
            self.show_picture(self._picture)

    def show_picture(self, p: CarPicture) -> None:
        self._picture = p
        if p.x_range != self._range:
            self._range = p.x_range
            x0, x1 = p.x_range
            self.setRange(QtCore.QRectF(x0, Y_RANGE[0], x1 - x0, Y_RANGE[1] - Y_RANGE[0]), padding=0)
        self.road.setData(*p.road)
        self.tyres.setData(*p.tyres)
        self.springs.setData(*p.springs)
        self.dampers.setData(*p.dampers)
        self.rest.setData(*p.rest)
        for k, rect in enumerate(self.wheels):
            rect.setVisible(k < len(p.wheels))
            if k < len(p.wheels):
                x0, y0, x1, y1 = p.wheels[k]
                rect.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        self.body.setPolygon(QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in zip(*p.body)]))
        self._draw_grips()

    def _pixel(self) -> tuple[float, float]:
        size = self.plotItem.vb.viewPixelSize()
        if size[0] > 0 and size[1] > 0 and math.isfinite(size[0]) and math.isfinite(size[1]):
            return float(size[0]), float(size[1])
        return 0.01, 0.01

    def _draw_grips(self) -> None:
        p = self._picture
        assert p is not None, "drawn"
        px, py = self._pixel()
        rx, ry = GRIP_PX * px, GRIP_PX * py
        said = dict(p.values)
        for name, x, y in p.spots:
            self.grips[name].setRect(QtCore.QRectF(x - rx, y - ry, 2 * rx, 2 * ry))
            label = self.labels[name]
            label.setText(said[name])
            side = -1.0 if name in ("sprung", "spring") else 1.0
            label.setPos(x + side * 1.5 * rx, y + (1.5 * ry if name == "sprung" else 0.0))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_picture", None) is not None:
            self._draw_grips()

    # ------------------------------------------------------------- the hand
    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip is, in view coordinates (tests drag them)."""
        p = self._picture
        assert p is not None, "drawn"
        x, y = next((x, y) for n, x, y in p.spots if n == name)
        return QtCore.QPointF(x, y)

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        p = self._picture
        if p is None:
            return None
        px, py = self._pixel()
        for name, x, y in p.spots:
            if ((pos.x() - x) / px) ** 2 + ((pos.y() - y) / py) ** 2 <= (1.6 * GRIP_PX) ** 2:
                return name
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        assert isinstance(what, str), "a grip"
        self._grip_from = pos
        self.grip_taken.emit(what)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        start = self._grip_from
        assert isinstance(what, str) and start is not None, "pulled once taken"
        dx, dy = pos.x() - start.x(), pos.y() - start.y()
        self.grip_moved.emit(what, dx + dy if what in ("sprung", "unsprung") else dy)

    def _let_go(self, what: object) -> None:
        assert isinstance(what, str), "a grip"
        self._grip_from = None
        self.grip_released.emit(what)
