"""The Bearings page's body (#478 Phase 5): journal A in its bearing, seen end on, the clearance magnified.

The bore is drawn `JOURNAL + 1` across and the journal `JOURNAL`, so the gap between them is the clearance (or a
magnet's gap to its backup bearing) at the scale of the journal's center moving in a unit circle: where the
journal touches the bore, its center is a whole clearance off. Round an oil film's bore its pressure at the
bearing's middle (`view_models/bearings.body`), its peak a fixed height out, cavitated (none) where it would pull;
round a magnetic bearing its four magnets, each filled as far as its coil's current is of twice the bias. The
journal's tick turns with the shaft; its center's path of the last tenth of a second trails behind it.

Press the journal and drag to push it (`pushed`, the drag in clearances, x + iy; `let_go` on release): the push is
`bearings.hand_force`'s.

Working on it: `tests/test_bearings_page.py` presses, drags and releases on it.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.style import colors
from ..view_models.bearings import BodyView

JOURNAL = 2.0  # the journal's radius, in clearances
BORE = JOURNAL + 1.0
PRESSURE_ROOM = 1.2  # how far out the largest pressure reaches
MAGNET_IN, MAGNET_OUT, MAGNET_HALF = BORE + 0.25, BORE + 1.25, 0.55  # a magnet's pole, out from the center
REACH = MAGNET_OUT + 0.2

TIP = (
    "<p>Journal A in its bearing, seen end on along the shaft, the shaft turning counterclockwise. The gap is "
    "magnified: the journal touches the bore when its center is a whole clearance off. <b>Press the journal and "
    "drag</b> to push it, and let go.</p>"
    "<p>Round an oil film, its pressure at the bearing's middle, pushing the journal where it's high: highest "
    "just past the narrowest gap, none where the oil would be pulled apart. Round a magnetic bearing, its four "
    "magnets, each filled as far as its coil carries of twice the bias current.</p>"
)


def _circle(r: float, n: int = 121, x: float = 0.0, y: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    a = np.linspace(0.0, 2.0 * math.pi, n)
    return x + r * np.cos(a), y + r * np.sin(a)


class BearingView(pg.PlotWidget):
    pushed = QtCore.Signal(float, float)
    let_go = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Journal A in its bearing")
        self.setToolTip(TIP)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setXRange(-REACH, REACH, padding=0)
        self.setYRange(-REACH, REACH, padding=0)
        self.bore = pg.PlotDataItem(*_circle(BORE))
        self.limit = pg.PlotDataItem(*_circle(1.0))  # where the journal's center can go
        self.base = pg.PlotCurveItem()
        self.outer = pg.PlotCurveItem()
        self.fill = pg.FillBetweenItem(self.base, self.outer)
        self.journal = pg.PlotDataItem()
        self.tick = pg.PlotDataItem()
        self.trail = pg.PlotDataItem()
        self.centre = pg.ScatterPlotItem(size=7)
        self.magnets: list[QtWidgets.QGraphicsRectItem] = []
        self.levels: list[QtWidgets.QGraphicsRectItem] = []
        for item in (self.fill, self.base, self.outer, self.bore, self.limit, self.trail, self.journal, self.tick):
            self.addItem(item)
        self.addItem(self.centre)
        for k in range(4):
            outline, level = QtWidgets.QGraphicsRectItem(), QtWidgets.QGraphicsRectItem()
            for item in (level, outline):
                self.addItem(item)
            self.magnets.append(outline)
            self.levels.append(level)
            self._place(k, outline, 1.0)
        self._film: bool | None = (
            None  # what's drawn round the bore: a film's pressure or the magnets (None: neither yet)
        )
        self._here = (0.0, 0.0)  # the journal's center, as drawn
        self._grip: QtCore.QPointF | None = None
        self.apply_theme()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.setBackground(c.background)
        self.journal.setPen(pg.mkPen(c.mass[0], width=2))
        self.tick.setPen(pg.mkPen(c.mass[0], width=2))
        self.bore.setPen(pg.mkPen(c.strong, width=2))
        self.limit.setPen(pg.mkPen(c.faint, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.trail.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.centre.setBrush(pg.mkBrush(c.mass[0]))
        self.centre.setPen(pg.mkPen(None))
        pressure = QtGui.QColor(c.force)
        pressure.setAlphaF(0.35)
        self.fill.setBrush(pg.mkBrush(pressure))
        self.outer.setPen(pg.mkPen(c.force, width=1.5))
        self.base.setPen(pg.mkPen(None))
        level = QtGui.QColor(c.force)
        level.setAlphaF(0.6)
        for outline, bar in zip(self.magnets, self.levels):
            outline.setPen(pg.mkPen(c.strong, width=1.5))
            outline.setBrush(pg.mkBrush(None))
            bar.setPen(pg.mkPen(None))
            bar.setBrush(pg.mkBrush(level))

    @staticmethod
    def _place(k: int, item: QtWidgets.QGraphicsRectItem, share: float) -> None:
        """Magnet `k` (+x, -x, +y, -y), or its fill `share` of the way out from its pole."""
        depth = (MAGNET_OUT - MAGNET_IN) * min(max(share, 0.0), 1.0)
        a, b = MAGNET_IN, MAGNET_IN + depth
        h = MAGNET_HALF
        rect = {
            0: QtCore.QRectF(a, -h, b - a, 2 * h),
            1: QtCore.QRectF(-b, -h, b - a, 2 * h),
            2: QtCore.QRectF(-h, a, 2 * h, b - a),
            3: QtCore.QRectF(-h, -b, 2 * h, b - a),
        }[k]
        item.setRect(rect)

    def show(self, b: BodyView, phase: float, bias: float = 0.0) -> None:
        """The journal where `b` says, its tick at `phase`; the film's pressure or the magnets' currents."""
        self._here = (b.x, b.y)
        self.journal.setData(*_circle(JOURNAL, 73, b.x, b.y))
        self.tick.setData([b.x, b.x + JOURNAL * math.cos(phase)], [b.y, b.y + JOURNAL * math.sin(phase)])
        self.trail.setData(b.trail_x, b.trail_y)
        self.centre.setData([b.x], [b.y])
        if b.film != self._film:
            self._film = b.film
            for item in (self.fill, self.base, self.outer):
                item.setVisible(b.film)
            for item in (*self.magnets, *self.levels):
                item.setVisible(not b.film)
        if b.film:
            r = BORE + (PRESSURE_ROOM * b.pressure / b.peak if b.peak > 0 else np.zeros_like(b.pressure))
            close = np.r_[b.theta, b.theta[:1]]
            r = np.r_[r, r[:1]]
            self.base.setData(BORE * np.cos(close), BORE * np.sin(close))
            self.outer.setData(r * np.cos(close), r * np.sin(close))
        else:
            for k, (bar, i) in enumerate(zip(self.levels, b.currents)):
                self._place(k, bar, i / (2.0 * bias) if bias > 0 else 0.0)

    # ------------------------------------------------------------- handling
    def _at(self, event) -> QtCore.QPointF:
        return self.getPlotItem().getViewBox().mapSceneToView(self.mapToScene(event.position().toPoint()))

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            at = self._at(event)
            if math.hypot(at.x() - self._here[0], at.y() - self._here[1]) <= JOURNAL:
                self._grip = at
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._grip is None:
            super().mouseMoveEvent(event)
            return
        d = self._at(event) - self._grip
        self.pushed.emit(d.x(), d.y())
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._grip is not None:
            self._grip = None
            self.let_go.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    @property
    def held(self) -> bool:
        return self._grip is not None
