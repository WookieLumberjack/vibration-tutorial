"""Variability's bladed disk drawn (#478 items 1, 2, 4): the ring running under its engine-order force, each blade
shaded by its share of the largest response, with handles that change a blade's stiffness and the coupling.

`RingView` draws `view_models/variability.RingPicture`: the disk, each blade's spring to it and its mass, the
coupling springs, the forces' arrows, the picked blade ringed, and a handle on each blade's spring and on one
coupling spring. A drag on a handle signals `grip_taken(name, j)`, `grip_moved(name, j, distance)` (display units
outward since it was taken, + to grow) and `grip_released(name, j)`; a click on a blade picks it (`picked(j)`).
What a drag means is the view model's and the page's (`view_models/grips.py`'s `Grip`): the view only draws and
forwards.

Working on it: `tests/test_variability_page.py` drags the handles with synthetic mouse events and checks the page
follows.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import colors
from ..view_models.variability import BLADE_R, DISK_R, RingPicture
from .drag import Grabbable

GRIP_R = 0.06  # a handle's radius, and how near a press must be
PICK_R = 0.12  # how near a blade's mass a click picks it


def _mix(a, b, share: float):
    """A color `share` of the way from a to b."""
    ca, cb = pg.mkColor(a), pg.mkColor(b)
    s = min(max(share, 0.0), 1.0)
    return pg.mkColor(
        int(ca.red() + s * (cb.red() - ca.red())),
        int(ca.green() + s * (cb.green() - ca.green())),
        int(ca.blue() + s * (cb.blue() - ca.blue())),
    )


class RingView(Grabbable, pg.PlotWidget):
    NOT_HELD = None
    grip_taken = QtCore.Signal(str, int)
    grip_moved = QtCore.Signal(str, int, float)
    grip_released = QtCore.Signal(str, int)
    picked = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.held = None
        self.setAccessibleName("The bladed disk, running under its engine-order force")
        self.setMouseTracking(True)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        r = BLADE_R + 0.35
        self.setRange(QtCore.QRectF(-r, -r, 2 * r, 2 * r), padding=0)
        self._picture: RingPicture | None = None
        self._grip_from: QtCore.QPointF | None = None
        self._moved = False

        def add(item, z: float = 0.0):
            item.setZValue(z)
            self.addItem(item)
            return item

        self.disk = add(QtWidgets.QGraphicsEllipseItem(-DISK_R, -DISK_R, 2 * DISK_R, 2 * DISK_R), 0)
        self.springs = add(pg.PlotDataItem(connect="finite"), 2)
        self.couplings = add(pg.PlotDataItem(connect="finite"), 2)
        self.forces = add(pg.PlotDataItem(connect="finite"), 3)
        self.masses = add(pg.PlotDataItem(pen=None, symbol="s", symbolSize=16), 5)
        self.picked_mark = add(pg.PlotDataItem(pen=None, symbol="o", symbolSize=28), 4)
        self.handles: list[QtWidgets.QGraphicsEllipseItem] = []
        self.apply_theme()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        self.disk.setPen(pg.mkPen(colors.structure, width=2))
        fill = pg.mkColor(colors.structure)
        fill.setAlpha(40)
        self.disk.setBrush(pg.mkBrush(fill))
        self.springs.setPen(pg.mkPen(colors.structure, width=1.5))
        self.couplings.setPen(pg.mkPen(colors.grey, width=1.2))
        self.forces.setPen(pg.mkPen(colors.force, width=2))
        self.picked_mark.setSymbolBrush(None)
        self.picked_mark.setSymbolPen(pg.mkPen(colors.strong, width=2))
        for handle in self.handles:
            handle.setBrush(pg.mkBrush(colors.background))
            handle.setPen(pg.mkPen(colors.strong, width=2))
        if self._picture is not None:
            self.show_picture(self._picture)

    def show_picture(self, p: RingPicture) -> None:
        self._picture = p
        self.springs.setData(*p.springs)
        self.couplings.setData(*p.couplings)
        self.forces.setData(*p.forces)
        brushes = [pg.mkBrush(_mix(colors.background, colors.force, h)) for h in p.heat]
        self.masses.setData(p.masses.x, p.masses.y, symbolBrush=brushes, symbolPen=pg.mkPen(colors.strong, width=1.5))
        self.picked_mark.setData(*p.picked)
        while len(self.handles) < len(p.spots):
            handle = QtWidgets.QGraphicsEllipseItem()
            handle.setZValue(8)
            handle.setBrush(pg.mkBrush(colors.background))
            handle.setPen(pg.mkPen(colors.strong, width=2))
            self.addItem(handle)
            self.handles.append(handle)
        for i, handle in enumerate(self.handles):
            if i < len(p.spots):
                _, _, x, y = p.spots[i]
                handle.setRect(QtCore.QRectF(x - GRIP_R, y - GRIP_R, 2 * GRIP_R, 2 * GRIP_R))
                handle.show()
            else:
                handle.hide()

    def spot(self, name: str, j: int) -> QtCore.QPointF:
        """Where a handle is, in view coordinates (tests drag them)."""
        assert self._picture is not None, "drawn"
        x, y = next((x, y) for n, k, x, y in self._picture.spots if n == name and k == j)
        return QtCore.QPointF(x, y)

    def blade_point(self, j: int) -> QtCore.QPointF:
        """Where blade j's mass is drawn (tests click it)."""
        assert self._picture is not None, "drawn"
        return QtCore.QPointF(float(self._picture.masses.x[j]), float(self._picture.masses.y[j]))

    # ------------------------------------------------------------- the hand
    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        p = self._picture
        if p is None:
            return None
        for name, j, x, y in p.spots:
            if (pos.x() - x) ** 2 + (pos.y() - y) ** 2 <= (1.6 * GRIP_R) ** 2:
                return (name, j)
        d = (p.masses.x - pos.x()) ** 2 + (p.masses.y - pos.y()) ** 2
        if d.size and float(d.min()) <= PICK_R**2:
            return ("pick", int(np.argmin(d)))
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        assert isinstance(what, tuple), "a handle or a blade"
        name, j = what
        self._grip_from, self._moved = pos, False
        if name != "pick":
            if name == "blade":
                self.picked.emit(j)
            self.grip_taken.emit(name, j)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        assert isinstance(what, tuple) and self._grip_from is not None, "pulled once taken"
        name, j = what
        if name == "pick":
            return
        start = np.array([self._grip_from.x(), self._grip_from.y()])
        out = start / max(float(np.hypot(*start)), 1e-9)  # outward, where it was taken
        self._moved = True
        self.grip_moved.emit(name, j, float(np.dot([pos.x() - start[0], pos.y() - start[1]], out)))

    def _let_go(self, what: object) -> None:
        assert isinstance(what, tuple), "a handle or a blade"
        name, j = what
        self._grip_from = None
        if name == "pick":
            self.picked.emit(j)
        else:
            self.grip_released.emit(name, j)
