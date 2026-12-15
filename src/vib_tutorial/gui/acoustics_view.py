"""The Vibro-acoustics page's two views of its panel (#478 Phase 5), drawn from `view_models/acoustics.py`'s.

- `PanelView`: the panel from the room, its deflection in color with its nodal lines, and the shaker a + the
  reader drags (`gui/drag.py`'s `DragPoint`: `moved(x, y)` in meters, the page clamps and places it).
- `SliceView`: a slice across the panel's middle, out into the room (z up): the wall on either side, the panel's
  section moving, exaggerated, and the sound field that landed with the last point at the drive's phase now
  (pushing in the force's color, pulling in the first mode color's), and under sound the incoming wave's way.

Each keeps its color scale while what it shows stays the same size, so a growing motion looks it.

Working on it: `tests/test_acoustics_page.py` drives both through the page.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.style import colors
from ..view_models.acoustics import PanelDrawing, SliceDrawing
from .drag import DragPoint

GROW = 1.0  # a scale grows at once to fit ...
SHRINK = 0.4  # ... and shrinks only once what it shows is below this share of it


class _Scale:
    """A color (or deflection) scale that holds still while what it shows stays about the same size."""

    def __init__(self) -> None:
        self.size = 0.0

    def fit(self, peak: float) -> float:
        if peak > GROW * self.size or peak < SHRINK * self.size:
            self.size = peak
        return self.size if self.size > 0 else 1.0

    def reset(self) -> None:
        self.size = 0.0


def _diverging(low: str, high: str) -> np.ndarray:
    cmap = pg.ColorMap([0.0, 0.5, 1.0], [QtGui.QColor(low), QtGui.QColor(colors.background), QtGui.QColor(high)])
    return cmap.getLookupTable(nPts=256)


def _bare(plot: pg.PlotWidget, name: str, tip: str) -> None:
    plot.setAccessibleName(name)
    plot.setToolTip(tip)
    plot.setMenuEnabled(False)
    plot.setMouseEnabled(x=False, y=False)
    plot.hideButtons()
    plot.setAspectLocked(True)


class PanelView(pg.PlotWidget):
    """The panel from the room (see the module)."""

    moved = QtCore.Signal(float, float)  # where the shaker's dragged to (m)

    def __init__(self, tip: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        _bare(self, "The panel from the room, its deflection in color", tip)
        item = self.getPlotItem()
        item.setLabel("bottom", "x", units="m")
        item.setLabel("left", "y", units="m")
        self.scale = _Scale()
        self.image = pg.ImageItem()
        self.iso = pg.IsocurveItem(level=0.0)
        self.iso.setParentItem(self.image)
        self.outline = pg.PlotDataItem()
        self.shaker = DragPoint("<p>The shaker: drag it to push somewhere else.</p>", size=16)
        self.shaker.dragged.connect(self.moved)
        for it in (self.image, self.outline, self.shaker):
            self.addItem(it)
        self._shape: tuple | None = None
        self._drawing: PanelDrawing | None = None
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        self.image.setLookupTable(_diverging(c.mode[1], c.mode[0]))
        self.iso.setPen(pg.mkPen(c.strong, width=1.5))
        self.outline.setPen(pg.mkPen(c.structure, width=2))
        self.shaker.apply_theme()
        if self._drawing is not None:
            self.show(self._drawing)

    def show(self, d: PanelDrawing) -> None:
        self._drawing = d
        size = self.scale.fit(d.peak)
        u = d.u.T  # ImageItem: x first
        self.image.setImage(u, levels=(-size, size), autoLevels=False)
        self.iso.setData(u, level=0.0)
        dx, dy = d.x[1] - d.x[0], d.y[1] - d.y[0]
        shape = (d.a, d.b, u.shape)
        if shape != self._shape:
            self._shape = shape
            self.image.setRect(QtCore.QRectF(d.x[0] - dx / 2, d.y[0] - dy / 2, dx * u.shape[0], dy * u.shape[1]))
            self.outline.setData([0, d.a, d.a, 0, 0], [0, 0, d.b, d.b, 0])
            pad = 0.06 * d.a
            self.getPlotItem().vb.setRange(xRange=(-pad, d.a + pad), yRange=(-pad, d.b + pad), padding=0)
        self.shaker.setVisible(d.shaker is not None)
        if d.shaker is not None:
            self.shaker.place(*d.shaker)


class SliceView(pg.PlotWidget):
    """A slice across the panel's middle, out into the room (see the module)."""

    def __init__(self, tip: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        _bare(self, "The sound in a slice across the panel's middle, out into the room", tip)
        item = self.getPlotItem()
        item.setLabel("bottom", "x", units="m")
        item.setLabel("left", "Into the room", units="m")
        self.scale = _Scale()
        self.bend = _Scale()
        self.image = pg.ImageItem()
        self.walls = pg.PlotDataItem(connect="pairs")
        self.section = pg.PlotDataItem()
        self.incoming = pg.PlotDataItem()
        self.caption = pg.TextItem(anchor=(0, 0))
        for it in (self.image, self.walls, self.section, self.incoming, self.caption):
            self.addItem(it)
        self._shape: tuple | None = None
        self._drawing: SliceDrawing | None = None
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        self.image.setLookupTable(_diverging(c.mode[0], c.force))
        self.walls.setPen(pg.mkPen(c.structure, width=4))
        self.section.setPen(pg.mkPen(c.mass[0], width=3))
        self.incoming.setPen(pg.mkPen(c.force, width=2))
        self.caption.setColor(c.muted)
        if self._drawing is not None:
            self.show(self._drawing)

    def reset(self) -> None:
        self.scale.reset()
        self.bend.reset()

    def show(self, d: SliceDrawing) -> None:
        self._drawing = d
        x, z, a = d.x, d.z, d.a
        dx, dz = x[1] - x[0], z[1] - z[0]
        if d.p is None:
            self.image.clear()
        else:
            size = self.scale.fit(d.peak)
            self.image.setImage(d.p.T, levels=(-size, size), autoLevels=False)
            self.image.setRect(QtCore.QRectF(x[0] - dx / 2, z[0] - dz / 2, dx * x.size, dz * z.size))
        depth = 0.06 * a  # the panel's largest deflection, drawn
        bend = self.bend.fit(d.section_peak)
        self.section.setData(d.section.x, depth * d.section.y / bend)
        self.caption.setText(d.caption)
        shape = (a, x[0], x[-1], z[-1])
        if shape != self._shape:
            self.caption.setPos(x[0], z[-1] + dz / 2)
            self._shape = shape
            self.walls.setData([x[0] - dx, 0.0, a, x[-1] + dx], [0.0, 0.0, 0.0, 0.0])
            self.getPlotItem().vb.setRange(
                xRange=(x[0] - dx, x[-1] + dx), yRange=(-0.25 * a, z[-1] + dz / 2), padding=0
            )
        if d.incoming is None:
            self.incoming.setData([], [])
        else:
            # the wave's way, toward the panel's middle from behind, at its angle from the normal
            s, c_ = math.sin(d.incoming), math.cos(d.incoming)
            length = 0.2 * a
            tip = (0.5 * a, -0.04 * a)
            tail = (tip[0] - length * s, tip[1] - length * c_)
            head = 0.05 * a
            left = (tip[0] - head * math.sin(d.incoming + 0.4), tip[1] - head * math.cos(d.incoming + 0.4))
            right = (tip[0] - head * math.sin(d.incoming - 0.4), tip[1] - head * math.cos(d.incoming - 0.4))
            xs = [tail[0], tip[0], left[0], tip[0], right[0]]
            ys = [tail[1], tip[1], left[1], tip[1], right[1]]
            self.incoming.setData(xs, ys)
