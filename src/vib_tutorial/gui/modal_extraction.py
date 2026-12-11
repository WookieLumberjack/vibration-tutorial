"""Modal parameter extraction's widgets, shared by Model updating and the Virtual modal test: the MAC matrix, and
`colored`, a value's text and color by its error. The rebuilt pages (the Virtual modal test, OMA) draw their own
stabilization diagram and table from their view models.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import colors, text_on


def colored(value: float, good: float, fair: float, text: str) -> tuple[str, str]:
    """(text, color) by |value| against two thresholds."""
    v = abs(value)
    return text, colors.good if v <= good else colors.fair if v <= fair else colors.poor


class MacPlot(pg.PlotWidget):
    """MAC of each identified shape (rows) with each exact mode shape (columns)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.setMenuEnabled(False)
        self.getViewBox().invertY(True)
        self.setLabel("bottom", "Exact mode")
        self.setLabel("left", "Identified")
        self.setTitle("MAC: identified vs exact shapes", size="9pt")
        self.image = pg.ImageItem()
        self.addItem(self.image)
        self.labels: list[pg.TextItem] = []
        self.apply_theme()

    def apply_theme(self) -> None:
        """The color map, from the background at MAC 0 to colors.mac_high at 1; labels follow in set_matrix."""
        self.cmap = pg.ColorMap([0.0, 1.0], [pg.mkColor(colors.background), pg.mkColor(colors.mac_high)])
        self.image.setLookupTable(self.cmap.getLookupTable(nPts=256))

    def set_matrix(
        self, macs: np.ndarray, rows: list[str], cols: list[str], text: np.ndarray | None = None, fmt: str = "{:.2f}"
    ) -> None:
        """Color by `macs` (0 to 1); label each cell with `text` (the MACs if None), formatted by `fmt`."""
        for t in self.labels:
            self.removeItem(t)
        self.labels = []
        if macs.size == 0:
            self.image.clear()
            return
        self.image.setImage(macs.T, levels=(0.0, 1.0))
        self.image.setRect(QtCore.QRectF(0, 0, macs.shape[1], macs.shape[0]))
        for i in range(macs.shape[0]):
            for j in range(macs.shape[1]):
                v = macs[i, j]
                label = fmt.format(v if text is None else text[i, j])
                t = pg.TextItem(label, color=text_on(self.cmap.map(v, mode="qcolor").name()), anchor=(0.5, 0.5))
                t.setPos(j + 0.5, i + 0.5)
                self.addItem(t)
                self.labels.append(t)
        self.getAxis("bottom").setTicks([[(j + 0.5, c) for j, c in enumerate(cols)]])
        self.getAxis("left").setTicks([[(i + 0.5, r) for i, r in enumerate(rows)]])
        self.setRange(xRange=(0, macs.shape[1]), yRange=(0, macs.shape[0]), padding=0)
