"""Modal parameter extraction's widgets, shared by OMA, Model updating and the Virtual modal test: the
stabilization diagram, the results table and the MAC matrix.

A page runs the extraction (core.identification) on its FRFs or spectra and shows the identified modes against the
exact ones: natural frequency, damping ratio and MAC, a MAC matrix, and for LSCF the stabilization diagram, where
poles can be picked by clicking. The Virtual modal test draws its own diagram and table from its view model, and
takes only the MAC matrix.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.identification import ModeMatch, Stability, Stabilization
from ..course.style import colors, text_on
from ..view_models.text import number as sig
from .layouts import FitColumns, header_tip, wrapped
from .theming import add_legend


def colored(value: float, good: float, fair: float, text: str) -> tuple[str, str]:
    """(text, color) by |value| against two thresholds."""
    v = abs(value)
    return text, colors.good if v <= good else colors.fair if v <= fair else colors.poor


class StabilizationPlot(pg.PlotWidget):
    """Poles of every LSCF model order against frequency; click one to select or deselect it."""

    pole_clicked = QtCore.Signal(int, int)  # order, index among that order's poles

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setLabel("bottom", "Frequency", units="Hz")
        self.setLabel("left", "Model order")
        self.showGrid(x=True, y=True, alpha=0.2)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.legend = add_legend(self, offset=(-5, -5))
        self.mif = self.plot()
        self.scatter = {
            Stability.NEW: pg.ScatterPlotItem(symbol="o", size=4, pen=None),
            Stability.FREQUENCY: pg.ScatterPlotItem(symbol="t", size=7, brush=None),
            Stability.STABLE: pg.ScatterPlotItem(symbol="o", size=7, pen=None),
        }
        names = {Stability.NEW: "new", Stability.FREQUENCY: "stable f", Stability.STABLE: "stable f and ζ"}
        for st, item in self.scatter.items():
            self.addItem(item)
            self.legend.addItem(item, names[st])
            item.sigClicked.connect(self._on_click)
        self.selected = pg.ScatterPlotItem(symbol="o", size=15, brush=None)
        # The ring sits over its pole and takes the click, so it deselects the pole.
        self.selected.sigClicked.connect(self._on_click)
        self.addItem(self.selected)
        self.legend.addItem(self.selected, "selected")
        self.lines: list[pg.InfiniteLine] = []
        self.message = pg.TextItem("", anchor=(0.5, 0.5))
        self.addItem(self.message)
        self.apply_theme()

    def apply_theme(self) -> None:
        """Pole markers and the indicator curve; the mode lines are drawn in set_data."""
        self.legend.setBrush(colors.legend_brush())
        self.mif.setPen(pg.mkPen(colors.grey, width=1))
        self.scatter[Stability.NEW].setBrush(pg.mkBrush(colors.stab_new))
        self.scatter[Stability.FREQUENCY].setPen(pg.mkPen(colors.stab_freq))
        self.scatter[Stability.STABLE].setBrush(pg.mkBrush(colors.stab_stable))
        self.selected.setPen(pg.mkPen(colors.force, width=2))
        self.message.setColor(colors.muted)

    def set_data(
        self,
        stab: Stabilization | None,
        selection: list[tuple[int, int]],
        freqs: np.ndarray,
        indicator: np.ndarray,
        exact_hz: list[float],
    ) -> None:
        for line in self.lines:
            self.removeItem(line)
        self.lines = []
        if stab is None or not stab.orders:
            for item in (*self.scatter.values(), self.selected):
                item.setData([], [])
            self.mif.setData([], [])
            self.message.setText("The stabilization diagram belongs to the LSCF method.")
            self.message.setPos(0.5, 0.5)
            self.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
            return
        self.message.setText("")
        top = max(stab.orders)
        for st, item in self.scatter.items():
            spots = [
                {"pos": (abs(l) / (2 * math.pi), order), "data": (order, i)}
                for order, poles, status in zip(stab.orders, stab.poles, stab.status)
                for i, (l, s) in enumerate(zip(poles, status))
                if s is st
            ]
            item.setData(spots)
        self.selected.setData(
            [{"pos": (abs(stab.pole(o, i)) / (2 * math.pi), o), "data": (o, i)} for o, i in selection]
        )
        lo, hi = stab.band
        if indicator.size:
            y = np.log10(np.maximum(indicator, 1e-300))
            span = y.max() - y.min()
            y = (y - y.min()) / (span if span > 0 else 1.0) * top
            self.mif.setData(freqs, y)
        for r, f in enumerate(exact_hz):
            if lo <= f <= hi:
                line = pg.InfiniteLine(
                    pos=f,
                    angle=90,
                    pen=pg.mkPen(colors.mode[r % len(colors.mode)], width=1, style=QtCore.Qt.PenStyle.DotLine),
                )
                self.addItem(line)
                self.lines.append(line)
        self.setRange(xRange=(lo, hi), yRange=(0, top + 1), padding=0.02)

    def _on_click(self, _item, points, _event=None) -> None:
        if len(points):
            order, i = points[0].data()
            self.pole_clicked.emit(int(order), int(i))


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


class ResultsView(QtWidgets.QWidget):
    """Identified vs exact: a table per mode, the MAC matrix and notes."""

    HEADERS = ["Mode", "fₙ exact", "fₙ found", "error", "ζ exact", "ζ found", "error", "MAC"]

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = QtWidgets.QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        tips = [
            "Exact mode number; 'extra' is an identified mode that matches none (a noise or computational pole)",
            "|λ|/2π of the exact damped eigenvalue [Hz]",
            "|λ|/2π of the identified pole [Hz]",
            "Relative frequency error",
            "Exact damping ratio −Re λ/|λ|",
            "Identified damping ratio",
            "Relative damping error. Damping is always the hardest parameter to measure.",
            "Modal assurance criterion between the identified and exact complex shapes: 1 = same shape",
        ]
        for c, tip in enumerate(tips):
            header_tip(self.table, c, tip)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        FitColumns(self.table)
        self.notes = wrapped()
        self.notes.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.mac = MacPlot()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table, 3)
        layout.addWidget(self.notes)
        layout.addWidget(self.mac, 2)

    def set_results(self, rows: list[ModeMatch], macs: np.ndarray, notes: str) -> None:
        self.table.setRowCount(len(rows))
        for r, m in enumerate(rows):
            cells: list[tuple[str, str | None]] = []
            color = colors.mode[(m.mode - 1) % len(colors.mode)] if m.mode else colors.muted
            cells.append((str(m.mode) if m.mode else "extra", color))
            fe: float | None
            ze: float | None
            if m.exact is not None:
                fe, ze = abs(m.exact) / (2 * math.pi), -m.exact.real / abs(m.exact)
                cells.append((f"{sig(fe, 4)}", None))
            else:
                fe = ze = None
                cells.append(("—", None))
            ident = m.identified
            if ident is None:
                cells += [("missed", colors.poor), ("", None), (f"{ze:.4f}", None), ("", None), ("", None), ("", None)]
            else:
                cells.append((f"{sig(ident.fn_hz, 4)}", None))
                cells.append(
                    colored(100 * (ident.fn_hz / fe - 1), 0.5, 2.0, f"{100 * (ident.fn_hz / fe - 1):+.2f}%")
                    if fe
                    else ("", None)
                )
                cells.append((f"{ze:.4f}" if ze is not None else "—", None))
                cells.append((f"{ident.zeta:.4f}", None))
                cells.append(
                    colored(100 * (ident.zeta / ze - 1), 5.0, 20.0, f"{100 * (ident.zeta / ze - 1):+.1f}%")
                    if ze
                    else ("", None)
                )
                cells.append(colored(1 - m.mac, 0.01, 0.1, f"{m.mac:.3f}") if m.mode else ("", None))
            for c, (text, col) in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if col:
                    item.setForeground(pg.mkColor(col))
                self.table.setItem(r, c, item)
        self.notes.setText(notes)
