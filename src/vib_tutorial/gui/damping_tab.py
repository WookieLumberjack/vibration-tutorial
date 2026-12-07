"""The Simulation page's Damping tab: one damper's c against every mode's damping ratio, built a value at a time.

The page lands a point for each mode whenever the picked damper's c changes while the tab shows, and gives this
widget the plain view to draw (`view_models/damper_sweep.py`'s `damping_view`, which says what the tab shows). Each
mode keeps its color: filled dots for points on the chain as it is, hollow ones from before another change; once
*Show the curves* is on, each mode's exact ζ over the whole range (solid) and the modal-damping approximation's
(dashed); a dotted line at the damper's present c.

Working on it: the widget only draws; what lands and when is the page's (`SimulationPage._land`), the sweep behind
the curves runs in its `Recompute`. `tests/smoke/test_smoke_modes.py` checks a value changed on the tab lands a point and
Defaults puts the tab back.
"""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import colors, role
from ..view_models.damper_sweep import DampingView
from .layouts import FlowLayout, group, plot_height, wrapped
from .lesson import plot
from .theming import add_legend

TIP = (
    "<p>Pick a damper, then change its c in the chain's boxes (<i>System parameters</i>), as the chain runs: each "
    "value lands every mode's exact damping ratio ζ here, from the state-space eigenvalues. The c axis is "
    "logarithmic, so try values from 0.5 to 1000 N·s/m.</p>"
    "<p>Hollow dots were landed before another change to the chain. <i>Show the curves</i> draws each mode's exact "
    "ζ over the whole range (solid) and the usual approximation, ζ = φᵀCφ/2ω with the undamped shapes (dashed).</p>"
)
APPROX_CAP = 2.0  # the approximation's ζ drawn no higher: it climbs without end


class DampingTab(QtWidgets.QWidget):
    """The Damping tab's controls and plot (see the module); `set_view` draws a `DampingView`."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.damper = QtWidgets.QComboBox()
        self.damper.setToolTip(TIP)
        self.curves = QtWidgets.QCheckBox("Show the curves")
        self.curves.setToolTip(TIP)
        self.clear = QtWidgets.QPushButton("Clear points")
        self.plot = plot("ζ", None, "c", "N·s/m", log_x=True, height=200)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.setToolTip(TIP)
        self.legend = add_legend(self.plot.getPlotItem(), offset=(10, 10))
        self.note = wrapped()
        self.note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.view: DampingView | None = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        row = FlowLayout()
        row.add(group("Damper:", self.damper), self.curves, self.clear)
        v.addLayout(row)
        v.addWidget(self.plot, 1)
        v.addWidget(self.note)
        plot_height(self.plot, 200)

    def set_dampers(self, n: int) -> None:
        """The picker's dampers for a chain of n masses, quietly, keeping the pick where it can."""
        if self.damper.count() == n:
            return
        at = self.damper.currentIndex()
        self.damper.blockSignals(True)
        self.damper.clear()
        self.damper.addItems([f"c{i + 1}: {'wall' if i == 0 else f'm{i}'} to m{i + 1}" for i in range(n)])
        self.damper.setCurrentIndex(min(max(at, 0), n - 1))
        self.damper.blockSignals(False)

    def set_view(self, view: DampingView) -> None:
        self.view = view
        self._draw()

    def apply_theme(self) -> None:
        self._draw()

    def _draw(self) -> None:
        view = self.view
        if view is None:
            return
        p = self.plot
        p.clear()
        self.legend.clear()
        dash = QtCore.Qt.PenStyle.DashLine
        for m in view.modes:
            color = role(m.role)
            if m.exact is not None:
                p.plot(*m.exact, pen=pg.mkPen(color, width=1.5), connect="finite")
            if m.approx is not None:
                c, z = m.approx
                p.plot(c, z.clip(max=APPROX_CAP), pen=pg.mkPen(color, width=1, style=dash), connect="finite")
            if m.earlier[0].size:
                p.addItem(
                    pg.PlotDataItem(
                        *m.earlier,
                        pen=None,
                        symbol="o",
                        symbolSize=7,
                        symbolPen=pg.mkPen(color, width=1.5),
                        symbolBrush=None,
                    )
                )
            now = pg.PlotDataItem(
                *m.now, pen=None, symbol="o", symbolSize=8, symbolPen=None, symbolBrush=pg.mkBrush(color)
            )
            p.addItem(now)
            self.legend.addItem(now, m.label)
        if any(m.approx is not None for m in view.modes):
            self.legend.addItem(pg.PlotDataItem(pen=pg.mkPen(colors.grey, width=1, style=dash)), "Approximation")
        if view.marker is not None:
            line = pg.InfiniteLine(
                math.log10(view.marker), angle=90, pen=pg.mkPen(colors.muted, width=1, style=QtCore.Qt.PenStyle.DotLine)
            )
            p.addItem(line)
        p.setXRange(math.log10(view.x_range[0]), math.log10(view.x_range[1]), padding=0.02)
        p.setYRange(*view.y_range, padding=0)
        p.setTitle(view.title, size="9pt")
        p.setLabel("bottom", view.x_label)
        self.note.setText(view.note)
