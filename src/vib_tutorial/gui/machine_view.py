"""The Machinery diagnostics page's body (#478 Phase 5): the machine, turning (`view_models/diagnostics.body`).

On the left the gearbox end on: its casing, the pinion on the shaft meshing with the wheel (their teeth turning
as the shaft does, the eccentric pinion drawn off its center and a cracked tooth marked), the accelerometer on the
casing's top, in the strip's color, and beside the gears the pinion's ball bearing, magnified: its races, its
cage's balls rolling round, and the defect, flashing as a ball strikes it. A knock shakes the casing's outline.
On the right the shaft side on, between its bearings, the disk at its middle, its whirl magnified (×
`WHIRL`, its scale bar); the two proximity probes at the disk; a crack's tick opening and shutting, a rub's ring round the
disk, a hot journal glowing at bearing A.

Press the casing to knock it (`knocked`).

Working on it: `tests/test_diagnostics_page.py` knocks through it.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.diagnostics import BearingFault, GearFault
from ..course.style import colors
from ..view_models.diagnostics import WHIRL, BodyView
from ..view_models.live_machine import ShaftFault
from ..view_models.text import number as sig

PINION = 0.5  # the pinion's pitch radius
ADDENDUM = 0.07  # a tooth's height either side of the pitch circle
WHEEL_X = PINION * 2.5  # the wheel's center (its pitch radius 1.5 × the pinion's)
CASING = QtCore.QRectF(-3.5, -1.35, 5.7, 2.7)
BEARING_X = -2.4  # the bearing's center
OUTER, INNER = 0.9, 0.5  # its races' radii
BALL_PITCH, BALL = 0.7, 0.16
SENSOR = QtCore.QRectF(0.0, CASING.top() + CASING.height(), 0.4, 0.3)  # the accelerometer, on top
SHAFT_A, SHAFT_B, DISK_X = 3.1, 6.1, 4.6  # the side view's bearings and disk
DISK_H, DISK_W = 1.0, 0.18
SWING = 0.4  # the side view's largest drawn whirl
WHIRL_GAIN = SWING  # display units a WHIRL of whirl
RING_GAP = 0.12

TIP = (
    "<p>Left, the gearbox end on: the pinion on the shaft drives the wheel; the accelerometer sits on top of the "
    "casing. Beside the gears, the pinion's ball bearing, magnified: the balls roll round on their cage, and a "
    "defect flashes as a ball strikes it (an outer race's stays at the bottom, in the load zone; an inner race's "
    "turns with the shaft; a ball's rides round with the cage). <b>Press the casing</b> to knock it.</p>"
    "<p>Right, the shaft side on between its bearings, the disk's whirl magnified; the two proximity probes at "
    "the disk read it. A crack is the tick at midspan, opening as the shaft turns it to the bottom; a rub's ring "
    "is drawn round the disk; a hot journal glows at bearing A.</p>"
)


def _circle(r: float, x: float = 0.0, y: float = 0.0, n: int = 73) -> tuple[np.ndarray, np.ndarray]:
    a = np.linspace(0.0, 2.0 * math.pi, n)
    return x + r * np.cos(a), y + r * np.sin(a)


def gear_outline(teeth: int, radius: float, angle: float, x: float = 0.0, y: float = 0.0):
    """A gear's outline: `teeth` trapezoids round its pitch circle, turned to `angle`."""
    k = np.arange(4 * teeth)
    a = angle + (k + np.array([0.15, 0.35, 0.65, 0.85])[k % 4] - k % 4) * (2 * math.pi / (4 * teeth))
    r = np.where((k % 4 == 1) | (k % 4 == 2), radius + ADDENDUM, radius - ADDENDUM)
    a, r = np.r_[a, a[:1]], np.r_[r, r[:1]]
    return x + r * np.cos(a), y + r * np.sin(a)


class MachineView(pg.PlotWidget):
    knocked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The machine, turning: press the casing to knock it")
        self.setToolTip(TIP)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setXRange(CASING.left() - 0.1, SHAFT_B + 0.8, padding=0)
        self.setYRange(CASING.top() - 0.2, SENSOR.bottom() + 0.2, padding=0)
        self.casing = QtWidgets.QGraphicsRectItem(CASING)
        self.sensor = QtWidgets.QGraphicsRectItem(SENSOR)
        self.addItem(self.casing)
        self.addItem(self.sensor)
        self.pinion = pg.PlotDataItem()
        self.wheel = pg.PlotDataItem()
        self.hubs = pg.PlotDataItem()
        self.tooth = pg.ScatterPlotItem(size=9)
        self.outer = pg.PlotDataItem(*_circle(OUTER, BEARING_X))
        self.inner = pg.PlotDataItem()
        self.balls = pg.ScatterPlotItem(size=1)
        self.defect = pg.ScatterPlotItem()
        self.shaft = pg.PlotDataItem()
        self.disk = pg.PlotDataItem()
        self.housings = [pg.PlotDataItem() for _ in range(2)]
        self.hot = pg.ScatterPlotItem(size=26)
        self.probes = pg.PlotDataItem(connect="pairs")
        self.crack = pg.PlotDataItem()
        self.ring = pg.PlotDataItem(connect="pairs")
        for item in (
            self.wheel,
            self.pinion,
            self.hubs,
            self.tooth,
            self.outer,
            self.inner,
            self.balls,
            self.defect,
            self.hot,
            *self.housings,
            self.shaft,
            self.disk,
            self.ring,
            self.crack,
            self.probes,
        ):
            self.addItem(item)
        self.reading = pg.TextItem(anchor=(0, 0.5))
        self.gain = pg.TextItem(anchor=(0, 0.5))
        self.scale_bar = pg.PlotDataItem()
        self.addItem(self.scale_bar)
        self.labels = [
            pg.TextItem("Bearing (magnified)", anchor=(0.5, 0)),
            pg.TextItem("y", anchor=(0.5, 1)),
            pg.TextItem("x", anchor=(0, 1)),
            pg.TextItem("to the pinion", anchor=(0, 0)),
        ]
        for item in (self.reading, self.gain, *self.labels):
            self.addItem(item, ignoreBounds=True)
        self.gain.setText(f"{sig(WHIRL * 1e6, 3)} µm")
        self.reading.setPos(SENSOR.right() + 0.1, SENSOR.center().y())
        self.gain.setPos(SHAFT_B + 0.12, -DISK_H / 2 - SWING + WHIRL_GAIN / 2)
        bar = SHAFT_B
        self.scale_bar.setData([bar, bar], [-DISK_H / 2 - SWING, -DISK_H / 2 - SWING + WHIRL_GAIN])
        self.labels[0].setPos(BEARING_X, -OUTER - 0.12)
        top = DISK_H / 2 + SWING + 0.1
        self.labels[1].setPos(DISK_X, top + 0.45)
        self.labels[2].setPos(DISK_X + 0.45, top + 0.35)
        self.labels[3].setPos(SHAFT_A - 0.45, -0.1)
        self.apply_theme()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.setBackground(c.background)
        self._casing_pen = pg.mkPen(c.strong, width=2)
        self._knock_pen = pg.mkPen(c.force, width=4)
        self.casing.setPen(self._casing_pen)
        self.casing.setBrush(pg.mkBrush(None))
        self.sensor.setPen(pg.mkPen(c.mass[0], width=2))
        self.sensor.setBrush(pg.mkBrush(c.mass[0]))
        self.pinion.setPen(pg.mkPen(c.mass[1], width=2))
        self.wheel.setPen(pg.mkPen(c.strong, width=1.5))
        self.hubs.setPen(pg.mkPen(c.faint, width=1))
        self.tooth.setBrush(pg.mkBrush(c.force))
        self.tooth.setPen(pg.mkPen(None))
        for item in (self.outer, self.inner):
            item.setPen(pg.mkPen(c.strong, width=2))
        self.balls.setBrush(pg.mkBrush(None))
        self.balls.setPen(pg.mkPen(c.strong, width=1.5))
        self.shaft.setPen(pg.mkPen(c.strong, width=3))
        self.disk.setPen(pg.mkPen(c.mass[1], width=2))
        for h in self.housings:
            h.setPen(pg.mkPen(c.strong, width=2))
        self.probes.setPen(pg.mkPen(c.mass[2], width=3))
        self.crack.setPen(pg.mkPen(c.force, width=3))
        self.ring.setPen(pg.mkPen(c.force, width=2))
        self.reading.setColor(c.strong)
        self.gain.setColor(c.muted)
        self.scale_bar.setPen(pg.mkPen(c.muted, width=2))
        for label in self.labels:
            label.setColor(c.muted)
        self._flash = QtGui.QColor(c.force)

    def show(self, b: BodyView) -> None:
        """The machine as `b` has it."""
        off = 0.0, 0.0
        if b.gear is GearFault.ECCENTRIC:  # drawn off its center, the runout turning with it
            off = 0.04 * math.cos(b.pinion), 0.04 * math.sin(b.pinion)
        self.pinion.setData(*gear_outline(b.teeth, PINION, b.pinion, *off))
        self.wheel.setData(*gear_outline(b.wheel_teeth, WHEEL_X - PINION, b.wheel, WHEEL_X))
        hx, hy = _circle(0.08)
        self.hubs.setData(np.r_[hx + off[0], np.nan, hx + WHEEL_X], np.r_[hy + off[1], np.nan, hy], connect="finite")
        if b.gear is GearFault.CRACK:
            a = b.pinion  # the cracked tooth, at the shaft's mark
            self.tooth.setData([off[0] + PINION * math.cos(a)], [off[1] + PINION * math.sin(a)])
        else:
            self.tooth.setData([], [])
        # the bearing: the inner race turns with the shaft (its tick), the balls with the cage
        ix, iy = _circle(INNER, BEARING_X)
        tick = INNER * np.array([math.cos(b.pinion), math.sin(b.pinion)])
        self.inner.setData(
            np.r_[ix, np.nan, BEARING_X + 0.8 * tick[0], BEARING_X + tick[0]],
            np.r_[iy, np.nan, 0.8 * tick[1], tick[1]],
            connect="finite",
        )
        rolled = b.cage + 2 * math.pi * np.arange(b.balls) / b.balls - 0.5 * math.pi
        scale = self._pixels(2 * BALL)
        self.balls.setData(BEARING_X + BALL_PITCH * np.cos(rolled), BALL_PITCH * np.sin(rolled), size=scale)
        if b.defect is None:
            self.defect.setData([], [])
        else:
            r = {BearingFault.OUTER: OUTER, BearingFault.INNER: INNER}.get(b.bearing, BALL_PITCH)
            d = b.defect - 0.5 * math.pi  # from the bottom
            if b.bearing is BearingFault.BALL:
                d = float(rolled[0])  # on the first ball
            flash = QtGui.QColor(self._flash)
            flash.setAlphaF(0.35 + 0.65 * b.flash)
            self.defect.setData(
                [BEARING_X + r * math.cos(d)],
                [r * math.sin(d)],
                size=8 + 14 * b.flash,
                brush=pg.mkBrush(flash),
                pen=pg.mkPen(None),
            )
        self.casing.setPen(self._knock_pen if b.knock > 0 else self._casing_pen)
        self.reading.setText(f"{sig(b.acceleration, 2)} m/s²")
        self._shaft(b)

    def _shaft(self, b: BodyView) -> None:
        """The side view: the shaft bowed through the disk's place (its vertical whirl, magnified)."""
        dy = max(-1.0, min(1.0, b.whirl[1])) * WHIRL_GAIN
        x = np.linspace(SHAFT_A - 0.3, SHAFT_B + 0.3, 41)
        s = np.clip((x - SHAFT_A) / (SHAFT_B - SHAFT_A), 0.0, 1.0)
        self.shaft.setData(x, dy * np.sin(math.pi * s))
        self.disk.setData(
            [DISK_X - DISK_W, DISK_X + DISK_W, DISK_X + DISK_W, DISK_X - DISK_W, DISK_X - DISK_W],
            dy + np.array([-1, -1, 1, 1, -1]) * DISK_H / 2,
        )
        for h, at in zip(self.housings, (SHAFT_A, SHAFT_B)):
            h.setData([at - 0.15, at + 0.15, at + 0.15, at - 0.15, at - 0.15], [-0.15, -0.15, 0.15, 0.15, -0.15])
        top = DISK_H / 2 + SWING + 0.1
        self.probes.setData([DISK_X, DISK_X, DISK_X + 0.2, DISK_X + 0.45], [top, top + 0.4, top - 0.05, top + 0.35])
        faults = b.shaft
        if faults is ShaftFault.CRACK:
            open_ = 0.08 + 0.17 * b.crack_open
            cx = DISK_X + DISK_W + 0.25
            self.crack.setData([cx - 0.05, cx, cx + 0.05], [-open_, 0.0, -open_])
        else:
            self.crack.setData([], [])
        if faults is ShaftFault.RUB:
            y0, y1 = DISK_H / 2 + RING_GAP * 0.5, -DISK_H / 2 - RING_GAP * 1.5
            self.ring.setData([DISK_X - 0.3, DISK_X + 0.3, DISK_X - 0.3, DISK_X + 0.3], [y0, y0, y1, y1])
        else:
            self.ring.setData([], [])
        if faults is ShaftFault.MORTON:
            glow = QtGui.QColor(self._flash)
            glow.setAlphaF(0.2 + 0.8 * b.hot)
            self.hot.setData([SHAFT_A], [0.0], brush=pg.mkBrush(glow), pen=pg.mkPen(None))
        else:
            self.hot.setData([], [])

    def _pixels(self, length: float) -> float:
        """`length` in the drawing's units, in pixels (a scatter's size)."""
        vb = self.getPlotItem().getViewBox()
        w = vb.width()
        span = vb.viewRange()[0]
        return max(4.0, length * w / max(span[1] - span[0], 1e-9))

    # ------------------------------------------------------------- handling
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            at = self.getPlotItem().getViewBox().mapSceneToView(self.mapToScene(event.position().toPoint()))
            if CASING.contains(at):
                self.knocked.emit()
                event.accept()
                return
        super().mousePressEvent(event)
