"""Signals & spectra's body drawn (#478 items 1, 2): the mass on its spring and damper, an accelerometer on it.

It's the Single oscillator's `live_body.LiveMassView` (its grips set m, k and c as it runs), with an accelerometer
on the mass's top: a case, its seismic mass inside on a crystal, a cable off it, sized by its mass against the
body's (so a heavy one looks it). A press on the mass strikes it, as the hammer would (`tapped`), rather than
plucking it; `show_blow(on)` draws the hammer's arrow against the mass while a blow lasts.

Working on it: `tests/test_signals_page.py` clicks the mass and drags its grips.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.signals_trials import BODY_TIP
from ..course.style import colors
from .live_body import LiveMassView

SENSOR_SHARE = (0.12, 0.7)  # the case's width over the mass's side, smallest and largest


class SignalsBodyView(LiveMassView):
    tapped = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self._ratio = 0.01  # the sensor's mass over the body's
        self.case = QtWidgets.QGraphicsRectItem()
        self.seismic = QtWidgets.QGraphicsRectItem()
        self.crystal = QtWidgets.QGraphicsRectItem()
        self.cable = pg.PlotDataItem()
        self.blow = pg.PlotDataItem()
        super().__init__(parent)
        self.setAccessibleName("The body on its spring and damper, an accelerometer on it")
        self.setToolTip(BODY_TIP)
        for item, z in ((self.cable, 5), (self.case, 6), (self.crystal, 7), (self.seismic, 7), (self.blow, 9)):
            item.setZValue(z)
            self.addItem(item)
        self.blow.hide()
        self.apply_theme()
        self._place(0.0)

    def set_sensor(self, ratio: float) -> None:
        """The sensor's mass over the body's: the size it's drawn (at the next `show`)."""
        self._ratio = ratio

    def show_blow(self, on: bool) -> None:
        self.blow.setVisible(on)

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        super().apply_theme()
        if not hasattr(self, "case"):
            return  # the base class themes before the sensor is made
        self.case.setBrush(pg.mkBrush(colors.background))
        self.case.setPen(pg.mkPen(colors.structure, width=1.5))
        self.crystal.setBrush(pg.mkBrush(colors.grey))
        self.crystal.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
        self.seismic.setBrush(pg.mkBrush(colors.structure))
        self.seismic.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
        self.cable.setPen(pg.mkPen(colors.grey, width=1.5))
        self.blow.setPen(pg.mkPen(colors.force, width=4))

    def _place(self, offset: float) -> None:
        super()._place(offset)
        if not hasattr(self, "case"):
            return
        s, xc = self._side, self._centre
        w = s * float(np.clip(self._ratio ** (1 / 3), *SENSOR_SHARE))
        h = 0.8 * w
        top = s / 2
        self.case.setRect(QtCore.QRectF(xc - w / 2, top, w, h))
        self.crystal.setRect(QtCore.QRectF(xc - 0.3 * w, top + 0.1 * h, 0.6 * w, 0.25 * h))
        self.seismic.setRect(QtCore.QRectF(xc - 0.3 * w, top + 0.35 * h, 0.6 * w, 0.4 * h))
        cx = np.linspace(xc + w / 2, xc + w / 2 + 0.25, 12)
        self.cable.setData(cx, top + h / 2 + 0.12 * np.sin(np.linspace(0, np.pi, 12)))
        right = xc + s / 2
        self.blow.setData([right + 0.32, right + 0.04, right + 0.12, right + 0.04, right + 0.12],
                          [0.0, 0.0, 0.06, 0.0, -0.06])  # fmt: skip

    # ------------------------------------------------------------- the hand: a press on the mass strikes it
    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        if what is True:
            self.tapped.emit()
            return
        super()._take(what, pos)

    def _pull(self, pos: QtCore.QPointF) -> None:
        if self.held is True:
            return
        super()._pull(pos)

    def _let_go(self, what: object) -> None:
        if what is True:
            return
        super()._let_go(what)
