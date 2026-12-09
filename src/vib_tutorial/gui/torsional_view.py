"""The Torsional page's body: the drive train side on, turning, drawn in a frame that turns with it
(`view_models/torsional.drawing`), so what shows is the twist: each disk a mark on its face, raised or lowered by
its twist (magnified, the factor written in the corner), the marks joined along the train; each shaft drawn
thicker and stronger the more torque it carries; a mesh's two gears touching; and a dial with the motor's turn.

Press a disk to pick it, and drag it up or down to twist it (`twisted`, the drag's height in the drawing's units:
the page turns it into a torque), let go to let it ring (`let_go`); press a shaft to pick it. `picked` says which
element (2i a disk, 2i + 1 the link after it).

Working on it: `tests/test_torsional_page.py` twists a disk through it.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.torsional import DriveTrain, Mesh
from ..course.style import colors
from ..view_models import torsional as view
from ..view_models.text import number as sig

DISK_WIDTH = 0.14
DIAL = 0.22  # the dial's radius
GRAB = 0.12  # how near a shaft a press picks it


class TrainView(pg.PlotWidget):
    picked = QtCore.Signal(int)
    twisted = QtCore.Signal(int, float)  # disk, the drag's height
    let_go = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The drive train, turning: drag a disk up or down to twist it")
        self.setMenuEnabled(False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setMouseEnabled(x=False, y=False)
        self.setAspectLocked(True)
        self.setToolTip(
            "<p>The train side on, motor on the left, drawn turning with it so what shows is the twist: each disk's "
            "mark rises or falls with its twist (magnified, the factor in the corner), the dashed line joining "
            "them. A shaft is drawn thicker and stronger the more torque it carries. Press a disk or a shaft to "
            "pick it; drag a disk up or down to twist it, and let go.</p>"
        )
        self.train: DriveTrain | None = None
        self.element = 0
        self._press: tuple[int, float] | None = None  # the disk held, and the height pressed at
        self._x = np.zeros(0)
        self._y = np.zeros(0)
        self._r = np.zeros(0)
        self.disks: list[QtWidgets.QGraphicsRectItem] = []
        self.links: list[pg.PlotDataItem] = []
        self.marks = pg.PlotDataItem(symbol="o", symbolSize=9)
        self.twist_line = pg.PlotDataItem()
        self.dial_face = pg.PlotDataItem()
        self.dial_hand = pg.PlotDataItem()
        self.gain = pg.TextItem(anchor=(1, 0))
        self.speed_text = pg.TextItem(anchor=(0.5, 0))
        for item in (self.twist_line, self.marks, self.dial_face, self.dial_hand):
            self.addItem(item)
        self.addItem(self.gain, ignoreBounds=True)
        self.addItem(self.speed_text, ignoreBounds=True)

    # ------------------------------------------------------------- the train
    def set_train(self, train: DriveTrain, element: int) -> None:
        """Draw `train`'s disks and shafts (its shape), `element` picked."""
        for item in (*self.disks, *self.links):
            self.removeItem(item)
        self.train = train
        self._x, self._y, self._r = view.layout(train)
        self.disks = []
        for x, y, r in zip(self._x, self._y, self._r):
            rect = QtWidgets.QGraphicsRectItem(x - DISK_WIDTH / 2, y - r, DISK_WIDTH, 2 * r)
            self.addItem(rect)
            self.disks.append(rect)
        self.links = [pg.PlotDataItem() for _ in train.links]
        for item in self.links:
            self.addItem(item)
            item.setZValue(-1)
        x0, x1 = float(self._x.min()) - 0.4, float(self._x.max()) + 0.4
        y0, y1 = float((self._y - self._r).min()) - 0.15, float((self._y + self._r).max()) + 0.15
        cx, cy = x1 + DIAL + 0.1, y1 - DIAL
        ring = np.linspace(0.0, 2 * math.pi, 61)
        self.dial_face.setData(cx + DIAL * np.cos(ring), cy + DIAL * np.sin(ring))
        self._dial = (cx, cy)
        self.gain.setPos(cx + DIAL, y0 + 0.05)
        self.speed_text.setPos(cx, cy - DIAL - 0.03)
        self.setRange(xRange=(x0, cx + DIAL + 0.05), yRange=(y0, y1), padding=0.02)
        self.element = element
        self.apply_theme()

    def select(self, element: int) -> None:
        self.element = element
        self._outline()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.marks.setSymbolBrush(pg.mkBrush(c.strong))
        self.marks.setSymbolPen(pg.mkPen(None))
        self.marks.setPen(None)
        self.twist_line.setPen(pg.mkPen(c.strong, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.dial_face.setPen(pg.mkPen(c.structure, width=1))
        self.dial_hand.setPen(pg.mkPen(c.mass[0], width=2))
        self.gain.setColor(c.muted)
        self.speed_text.setColor(c.muted)
        self._outline()

    def _outline(self) -> None:
        c = colors
        for i, rect in enumerate(self.disks):
            fill = QtGui.QColor(c.mass[i % len(c.mass)])
            fill.setAlpha(110)
            rect.setBrush(QtGui.QBrush(fill))
            rect.setPen(
                pg.mkPen(c.strong if self.element == 2 * i else c.structure, width=3 if self.element == 2 * i else 1)
            )

    def draw(self, d: view.Drawing) -> None:
        """The marks, the shafts' torques, the dial and the magnification (`view.drawing`)."""
        c = colors
        if not self.disks or len(d.disks) != len(self.disks):
            return
        mx = np.array([s.x + DISK_WIDTH / 2 for s in d.disks])
        my = np.array([s.y + 0.85 * s.radius * math.sin(s.mark) for s in d.disks])
        self.marks.setData(mx, my)
        self.twist_line.setData(mx, my)
        for i, (item, link) in enumerate(zip(self.links, d.links)):
            picked = self.element == 2 * i + 1
            pen = pg.mkPen(c.force if link.share > 0.02 else c.structure, width=1.5 + 5.0 * link.share)
            if picked:
                pen.setColor(QtGui.QColor(c.strong))
            item.setPen(pen)
            item.setData([link.x0, link.x1], [link.y0, link.y1])
        cx, cy = self._dial
        self.dial_hand.setData([cx, cx + DIAL * math.sin(d.angle)], [cy, cy + DIAL * math.cos(d.angle)])
        self.gain.setText(f"twist ×{sig(d.gain, 2)}" if d.gain > 0 else "")
        self.speed_text.setText(f"{sig(d.rpm, 4)} rpm")

    # ------------------------------------------------------------- the reader's hand
    def _at(self, event: QtGui.QMouseEvent) -> QtCore.QPointF:
        return self.plotItem.vb.mapSceneToView(self.mapToScene(event.position().toPoint()))

    def hit(self, x: float, y: float) -> int | None:
        """The element under (x, y) in the drawing's units: 2i a disk, 2i + 1 a shaft; None."""
        for i in range(len(self.disks)):
            if abs(x - self._x[i]) <= DISK_WIDTH and abs(y - self._y[i]) <= self._r[i]:
                return 2 * i
        if self.train is None:
            return None
        for i, link in enumerate(self.train.links):
            if isinstance(link, Mesh):
                if abs(x - self._x[i]) <= 0.25 and abs(y - (self._y[i] - self._r[i])) <= GRAB:
                    return 2 * i + 1
            elif self._x[i] < x < self._x[i + 1] and abs(y - self._y[i]) <= GRAB:
                return 2 * i + 1
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        p = self._at(event)
        element = self.hit(p.x(), p.y())
        if element is None:
            return
        self.picked.emit(element)
        if element % 2 == 0:
            self._press = (element // 2, p.y())
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._press is None:
            super().mouseMoveEvent(event)
            return
        disc, y0 = self._press
        self.twisted.emit(disc, self._at(event).y() - y0)
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._press is None:
            super().mouseReleaseEvent(event)
            return
        self._press = None
        self.let_go.emit()
        event.accept()
