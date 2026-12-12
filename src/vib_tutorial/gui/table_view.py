"""Shock and earthquakes' shaking table drawn (#478 items 1, 2, 4): the table, the building swaying on it, and the row
of oscillators as reeds, on the table or on a floor's shelf.

`TableView` draws `view_models/shock.TablePicture`: the table, each story's columns and each floor's slab, the
reeds (each bent by its spring's force, solid once its peak is reached), the picked reed's tip ringed, and a
handle on each floor. A drag on a floor's handle signals `grip_taken("floor", i)`, `grip_moved("floor", i,
distance)` (display units sideways since it was taken, + to the right) and `grip_released("floor", i)`; a click
on a reed picks it (`picked(j)`). What a drag means is the page's (`view_models/grips.py`'s `Grip`): the view only
draws and forwards.

Working on it: `tests/test_shock_page.py` drags a floor and clicks a reed with synthetic mouse events.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import colors
from ..view_models.shock import TablePicture
from .drag import Grabbable

GRIP_R = 0.08  # a handle's radius, and how near a press must be
PICK_R = 0.15  # how near a reed's tip a click picks it


class TableView(Grabbable, pg.PlotWidget):
    NOT_HELD = None
    grip_taken = QtCore.Signal(str, int)
    grip_moved = QtCore.Signal(str, int, float)
    grip_released = QtCore.Signal(str, int)
    picked = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.held = None
        self.setAccessibleName("The shaking table, the building and the row of oscillators on it")
        self.setMouseTracking(True)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self._picture: TablePicture | None = None
        self._range: tuple | None = None
        self._grip_from: QtCore.QPointF | None = None

        def add(item, z: float = 0.0):
            item.setZValue(z)
            self.addItem(item)
            return item

        self.table = add(QtWidgets.QGraphicsRectItem(), 0)
        self.columns = add(pg.PlotDataItem(connect="finite"), 1)
        self.slabs = add(pg.PlotDataItem(connect="finite"), 2)
        self.shelf = add(pg.PlotDataItem(), 2)
        self.reeds = add(pg.PlotDataItem(connect="finite"), 3)
        self.tips = add(pg.PlotDataItem(pen=None, symbol="o", symbolSize=9), 4)
        self.picked_mark = add(pg.PlotDataItem(pen=None, symbol="o", symbolSize=20), 5)
        self.handles: list[QtWidgets.QGraphicsEllipseItem] = []
        self.apply_theme()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        fill = pg.mkColor(colors.structure)
        fill.setAlpha(70)
        self.table.setPen(pg.mkPen(colors.structure, width=1.5))
        self.table.setBrush(pg.mkBrush(fill))
        self.columns.setPen(pg.mkPen(colors.structure, width=1.5))
        self.slabs.setPen(pg.mkPen(colors.mass[0], width=6))
        self.shelf.setPen(pg.mkPen(colors.structure, width=3))
        self.reeds.setPen(pg.mkPen(colors.mass[1], width=2))
        self.picked_mark.setSymbolBrush(None)
        self.picked_mark.setSymbolPen(pg.mkPen(colors.strong, width=2))
        for handle in self.handles:
            handle.setBrush(pg.mkBrush(colors.background))
            handle.setPen(pg.mkPen(colors.strong, width=2))
        if self._picture is not None:
            self.show_picture(self._picture)

    def show_picture(self, p: TablePicture) -> None:
        self._picture = p
        x0, y0, x1, y1 = p.table
        self.table.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        top = max(float(np.nanmax(p.floors.y)) if p.floors.y.size else 1.0, float(np.nanmax(p.tips.y)))
        view = (x0 - 0.1, y0 - 0.1, x1 + 0.1, top + 0.3)
        if view != self._range:
            self._range = view
            self.setRange(QtCore.QRectF(view[0], view[1], view[2] - view[0], view[3] - view[1]), padding=0)
        self.columns.setData(*p.columns)
        half = p.slab_width / 2
        n = p.floors.x.size
        sx = np.column_stack([p.floors.x - half, p.floors.x + half, np.full(n, np.nan)]).ravel()
        sy = np.column_stack([p.floors.y, p.floors.y, np.full(n, np.nan)]).ravel()
        self.slabs.setData(sx, sy)
        self.shelf.setData(*p.shelf)
        self.reeds.setData(*p.reeds)
        reached = pg.mkBrush(colors.mass[1])
        rising = pg.mkBrush(colors.background)
        self.tips.setData(
            p.tips.x,
            p.tips.y,
            symbolBrush=[reached if r else rising for r in p.reached],
            symbolPen=pg.mkPen(colors.mass[1], width=1.5),
        )
        self.picked_mark.setData(*p.picked)
        floors = [s for s in p.spots if s[0] == "floor"]
        while len(self.handles) < len(floors):
            handle = QtWidgets.QGraphicsEllipseItem()
            handle.setZValue(8)
            handle.setBrush(pg.mkBrush(colors.background))
            handle.setPen(pg.mkPen(colors.strong, width=2))
            self.addItem(handle)
            self.handles.append(handle)
        for i, handle in enumerate(self.handles):
            if i < len(floors):
                _, _, x, y = floors[i]
                handle.setRect(QtCore.QRectF(x + half - GRIP_R, y - GRIP_R, 2 * GRIP_R, 2 * GRIP_R))
                handle.show()
            else:
                handle.hide()

    def spot(self, name: str, j: int) -> QtCore.QPointF:
        """Where a handle (a floor's) or a reed's tip is, in view coordinates (tests drag and click them)."""
        p = self._picture
        assert p is not None, "drawn"
        x, y = next((x, y) for n, k, x, y in p.spots if n == name and k == j)
        if name == "floor":
            x += p.slab_width / 2
        return QtCore.QPointF(x, y)

    # ------------------------------------------------------------- the hand
    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        p = self._picture
        if p is None:
            return None
        half = p.slab_width / 2
        for name, j, x, y in p.spots:
            if name == "floor" and (pos.x() - x - half) ** 2 + (pos.y() - y) ** 2 <= (1.6 * GRIP_R) ** 2:
                return ("floor", j)
        d = (p.tips.x - pos.x()) ** 2 + (p.tips.y - pos.y()) ** 2
        if d.size and float(d.min()) <= PICK_R**2:
            return ("pick", int(np.argmin(d)))
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        assert isinstance(what, tuple), "a handle or a reed"
        name, j = what
        self._grip_from = pos
        if name != "pick":
            self.grip_taken.emit(name, j)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        assert isinstance(what, tuple) and self._grip_from is not None, "pulled once taken"
        name, j = what
        if name != "pick":
            self.grip_moved.emit(name, j, float(pos.x() - self._grip_from.x()))

    def _let_go(self, what: object) -> None:
        assert isinstance(what, tuple), "a handle or a reed"
        name, j = what
        self._grip_from = None
        if name == "pick":
            self.picked.emit(j)
        else:
            self.grip_released.emit(name, j)
