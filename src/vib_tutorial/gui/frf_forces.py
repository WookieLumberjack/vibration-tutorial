"""The FRF matrix page's Forces tab: which force made a measured response (`view_models/frf_forces.py` says
what each panel shows).

Its controls (the force, what the sensor measures, the noise, how it's solved) sit at its top, bound to the page's
state by the page; the selected cell picks the force's mass and the sensor's. Then the force against the true one,
the L-curve and the Picard plot, in a column that scrolls in a short window.

Working on it: drawn only while it shows (`FrfMatrixPage.redraw`); `tests/test_frf_matrix.py` drives it.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import force_id as fid
from ..course.style import colors
from ..view_models import frf_forces as ff
from ..view_models.frf_forces import ForceView, LCurveView, PicardView
from .layouts import ColumnScroll, plot_height, wrapped
from .lesson import Form, combo

PLOT_PX = 190

TIPS = {
    "shape": "<p>The force to identify: an impact (a half-sine), two of them, or a smooth random burst. It acts on "
    "the selected cell's column: click a cell to move it.</p>",
    "width": "<p>How long each impact lasts (a burst's smoothing).</p>",
    "measure": "<p>What the sensor on the selected cell's row measures. An accelerometer on the force's own mass "
    "feels it at once.</p>",
    "noise": "<p>The sensor's noise, as a share of its RMS.</p>",
    "method": "<p>How G f = y is solved: plainly (useless), keeping the first k singular directions, or Tikhonov's "
    "weighting s²/(s² + α²).</p>",
    "lam": "<p>Tikhonov's α, as log₁₀ α.</p>",
    "keep": "<p>How many singular directions truncated SVD keeps.</p>",
}


def decades(values) -> list[tuple[float, str]]:
    """A log axis's ticks at each power of ten the values span (pyqtgraph's own label 2 … 9 too, and crowd)."""
    v = np.asarray(values, dtype=float)
    v = v[v > 0]
    if not v.size:
        return []
    lo, hi = math.floor(math.log10(float(v.min()))), math.ceil(math.log10(float(v.max())))
    step = max(1, (hi - lo) // 6)
    return [(float(e), f"10{superscript(e)}") for e in range(lo, hi + 1, step)]


def superscript(n: int) -> str:
    return str(n).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


class ForcesTab(ColumnScroll):
    """The measurement's controls, then the force, the L-curve and the Picard plot."""

    def __init__(self) -> None:
        inner = QtWidgets.QWidget()
        super().__init__(inner)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.form = form = Form("The force and its measurement")
        self.shape = combo([s.value for s in fid.SHAPES], TIPS["shape"])
        form.add("Force:", self.shape, TIPS["shape"])
        self.width_box = form.number("Lasting:", 10.0, 2000.0, 100.0, 0, " ms", TIPS["width"])
        self.measure = combo([o.value for o in fid.OUTPUTS], TIPS["measure"])
        form.add("Sensor reads:", self.measure, TIPS["measure"])
        self.noise = form.number("Noise:", 0.0, 100.0, 2.0, 2, " %", TIPS["noise"])
        self.method = combo([m.value for m in fid.METHODS], TIPS["method"])
        form.add("Solved by:", self.method, TIPS["method"])
        self.log_lam = form.number("log₁₀ α:", -16.0, 6.0, -4.0, 2, "", TIPS["lam"])
        self.log_lam.setSingleStep(0.1)
        self.keep = form.number("Keep q:", 1, fid.SAMPLES, 40, 0, "", TIPS["keep"])
        buttons = QtWidgets.QHBoxLayout()
        self.corner_button = QtWidgets.QPushButton("α at the corner")
        self.corner_button.setToolTip("<p>Set α to the L-curve's corner.</p>")
        self.discrepancy_button = QtWidgets.QPushButton("α from the noise")
        self.discrepancy_button.setToolTip(
            "<p>The discrepancy principle: the α whose residual ‖Gf − y‖ is the noise's own size.</p>"
        )
        buttons.addWidget(self.corner_button)
        buttons.addWidget(self.discrepancy_button)
        form.row(buttons)

        self.title = wrapped()
        self.force_plot = pg.PlotWidget()
        self.force_plot.setLabel("left", "Force  [N]")
        self.force_plot.setLabel("bottom", "Time", units="s")
        self.truth_item = self.force_plot.plot(name="True force")
        self.estimate_item = self.force_plot.plot(name="Worked back")
        self.force_note = wrapped()
        self.l_plot = pg.PlotWidget()
        self.l_plot.setLogMode(x=True, y=True)
        self.l_plot.setLabel("left", "‖f‖")
        self.l_plot.setLabel("bottom", "‖Gf − y‖")
        self.l_plot.setTitle("The L-curve", size="9pt")
        self.l_plot.getAxis("bottom").enableAutoSIPrefix(False)  # its ticks are powers of ten (`decades`)
        self.l_item = self.l_plot.plot()
        self.l_corner = pg.PlotDataItem(pen=None, symbol="d", symbolSize=11)
        self.l_now = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9)
        self.l_plot.addItem(self.l_corner)
        self.l_plot.addItem(self.l_now)
        self.l_note = wrapped(muted=True)
        self.picard_plot = pg.PlotWidget()
        self.picard_plot.setLogMode(x=False, y=True)
        self.picard_plot.setLabel("bottom", "i")
        self.picard_plot.setTitle("G's singular values s<sub>i</sub> and the data's |u<sub>i</sub>ᵀy|", size="9pt")
        self.s_item = self.picard_plot.plot()
        self.beta_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.picard_plot.addItem(self.beta_item)
        self.lam_line = pg.InfiniteLine(angle=0)
        self.picard_plot.addItem(self.lam_line)
        self.picard_note = wrapped(muted=True)
        for plot in (self.force_plot, self.l_plot, self.picard_plot):
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.setMouseEnabled(x=False, y=False)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot_height(plot, PLOT_PX)
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 0, 0)
        for w in (form, self.title, self.force_plot, self.force_note, self.l_plot, self.l_note):
            layout.addWidget(w)
        layout.addWidget(self.picard_plot)
        layout.addWidget(self.picard_note)
        layout.addStretch(1)
        self.apply_theme()

    def apply_theme(self) -> None:
        self.truth_item.setPen(pg.mkPen(colors.foreground, width=1.5))
        self.estimate_item.setPen(pg.mkPen(colors.force, width=2))
        self.l_item.setPen(pg.mkPen(colors.strong, width=1.5))
        self.l_corner.setSymbolBrush(pg.mkBrush(colors.force))
        self.l_corner.setSymbolPen(pg.mkPen(colors.strong))
        self.l_now.setSymbolBrush(pg.mkBrush(colors.mass[0]))
        self.l_now.setSymbolPen(pg.mkPen(colors.strong))
        self.s_item.setPen(pg.mkPen(colors.strong, width=1.5))
        self.beta_item.setSymbolBrush(pg.mkBrush(colors.force))
        self.beta_item.setSymbolPen(None)
        self.lam_line.setPen(pg.mkPen(colors.muted, width=1.2, style=QtCore.Qt.PenStyle.DashLine))

    def show_method(self, method: fid.Method) -> None:
        """α and its buttons for Tikhonov, k for truncated SVD, neither for the plain inverse."""
        self.form.form.setRowVisible(self.log_lam, method is fid.Method.TIKHONOV)
        self.form.form.setRowVisible(self.keep, method is fid.Method.TSVD)

    def set_views(self, force: ForceView, lcurve: LCurveView, picard: PicardView) -> None:
        self.title.setText(force.title)
        self.truth_item.setData(*force.truth)
        self.estimate_item.setData(*force.estimate, antialias=force.smooth)
        self.force_plot.setXRange(0.0, float(force.truth.x[-1]), padding=0)
        if force.y_range is None:
            self.force_plot.enableAutoRange(axis="y")
        else:
            self.force_plot.setYRange(*force.y_range, padding=0)
        self.force_note.setText(force.note)
        self.l_item.setData(*lcurve.curve)
        for axis, values in (("bottom", lcurve.curve.x), ("left", lcurve.curve.y)):
            self.l_plot.getAxis(axis).setTicks([decades(values), []])
        self.l_corner.setData(*lcurve.corner)
        self.l_now.setData(*lcurve.now)
        self.l_note.setText(lcurve.note)
        self.s_item.setData(*picard.singular)
        self.beta_item.setData(*picard.data)
        self.lam_line.setVisible(picard.lam is not None)
        if picard.lam is not None:
            self.lam_line.setPos(math.log10(max(picard.lam, ff.FLOOR)))
        self.picard_plot.setYRange(*picard.y_range, padding=0.02)
        self.picard_note.setText(picard.note)
