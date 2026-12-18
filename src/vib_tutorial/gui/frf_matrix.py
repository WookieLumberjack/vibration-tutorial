"""FRF matrix page: every receptance H_jk, and how modes and inputs build it up.

The center is an N x N grid of small plots, one per term of the receptance matrix H(Ω) (row j = response x_j,
column k = force at m_k). The controls choose which modal terms are summed, and which forces act together; the
selected cell is drawn large on the right with its individual terms, their sum, and the full solution.

What each panel shows is `view_models/frf_matrix.py`'s (the page's state, `FrfTrial`, and one function a panel);
its trials, problems and notes are `frf_trials`'s. The page follows the Simulation page's chain, keeps the cell
picked and the modes ticked, and binds its view controls to the state (`Bindings`), so Defaults puts them back.

Working on it: `FrfGrid` keeps its cells across a new n (it adds and removes only the rows and columns that
change, the layout worked out once at the end), and its cells are bare `ViewBox`es with `PlotCurveItem`s that
take log10 of their data themselves: n² PlotItems with n + 2 PlotDataItems each took 0.4–0.9 s to make
(#316 E3). A new theme builds it again from scratch. `tests/test_frf_matrix.py` checks a new n keeps the
shared cells and leaves nothing behind.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import ChainSystem, ModalResult, modal_analysis
from ..core import force_id as fid
from ..course.frf_trials import NOTES_HTML, PROBLEMS, TRIALS
from ..course.style import colors, paint, role
from ..view_models import frf_forces as ff
from ..view_models import frf_matrix as v
from ..view_models.frf_matrix import AntiresonanceView, DetailView, Expansion, FrfData, FrfTrial, GridView, Quantity
from . import chain_page, coalesce, weak
from .bindings import Bindings
from .frf_forces import ForcesTab
from .layouts import ColumnScroll, ResetButton, form_layout, plot_height, wrapped
from .lesson import RunButton, TrialBox, three_panes
from .notes_view import NotesBrowser
from .theming import add_legend, mute
from .transport import Transport

__all__ = ["PROBLEMS", "THEORY_HTML", "TRIALS", "Expansion", "FrfMatrixPage", "FrfTrial", "Quantity"]

BUILD_MS = 900  # each step of the build-up
PLOTS_PX = 480  # the Antiresonances tab's two plots together, at least
BUILD_TIP = (
    "<p>Sum the modal terms from the first: the slider ticks the first ones and leaves the rest out, and "
    "<i>Start</i> on the run bar (Build H, Space) steps it from one term to all of them, so each mode's term can "
    "be seen adding its peak, and the dips appearing where neighboring terms cancel. Reset sums them all.</p>"
)


def set_phase_ticks(axis: pg.AxisItem, phase: bool) -> None:
    """Degrees on multiples of 90 (labels every 180 when the range is wide); otherwise automatic."""
    if phase:
        axis.setTickSpacing(180.0, 90.0)
    else:
        axis.setTickSpacing()


def swatch(color: str) -> QtGui.QIcon:
    pix = QtGui.QPixmap(12, 12)
    pix.fill(QtGui.QColor(color))
    return QtGui.QIcon(pix)


def _curve(plot: pg.ViewBox, pen: QtGui.QPen, z: float = 0.0) -> pg.PlotCurveItem:
    curve = pg.PlotCurveItem(pen=pen)
    curve.setZValue(z)
    plot.addItem(curve)
    return curve


def _no_activation() -> None:
    """`FrfGrid.build`'s stand-in for the layout's `activate` while it adds its items."""


class FrfGrid(pg.GraphicsLayoutWidget):
    """N x N small plots of H_jk: row j = response x_j, column k = force at m_k."""

    cell_clicked = QtCore.Signal(int, int, bool)  # output j, input k, add to inputs (Ctrl held)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The FRF matrix: each force to each response")
        self.n = 0
        self.n_terms = 0
        self.cells: list[list[pg.ViewBox]] = []  # bare views: a PlotItem (its axes, buttons, menu) took 5 ms
        self.full: list[list[pg.PlotDataItem]] = []
        self.total: list[list[pg.PlotDataItem]] = []
        self.terms: list[list[list[pg.PlotDataItem]]] = []
        self.headers: list[pg.LabelItem] = []  # "F at m_k" over each column
        self.row_labels: list[pg.LabelItem] = []  # "x_j" by each row
        self.left_axes: list[pg.AxisItem] = []
        self.bottom_axes: list[pg.AxisItem] = []
        self.corner: pg.LabelItem | None = None
        self.footer: pg.LabelItem | None = None
        self.font = QtGui.QFont()
        self.font.setPointSize(7)
        self.scene().sigMouseClicked.connect(self._on_click)

    def build(self, n: int, n_terms: int, force: bool = False) -> None:
        """Lay out the grid for n masses and n_terms modal terms per cell (from scratch if `force`: a new theme).

        A new n keeps the cells both sizes share and adds or removes the rest, and the layout is worked out
        once at the end (pyqtgraph's `addItem` does it after every item): building all n² cells and their
        curves anew took 0.4 s at n = 5, 0.9 s at 7."""
        if force:
            self.clear()
            self.n = self.n_terms = 0
            self.cells, self.full, self.total, self.terms = [], [], [], []
            self.headers, self.row_labels, self.left_axes, self.bottom_axes = [], [], [], []
            self.corner = self.footer = None
        if n == self.n and n_terms <= self.n_terms:
            return
        layout = self.ci.layout
        layout.activate = _no_activation  # an instance attribute shadows the C++ method until deleted
        try:
            if n != self.n:
                self._resize(n)
            self._set_term_count(n_terms)
        finally:
            del layout.activate
            layout.activate()

    def _resize(self, n: int) -> None:
        old = self.n
        if self.corner is None:
            self.corner = pg.LabelItem("", size="8pt")
            self.addItem(self.corner, row=0, col=0, colspan=2)
        for item in [*self.bottom_axes[n:], *([self.footer] if self.footer is not None else [])]:
            self.removeItem(item)
        self.bottom_axes = self.bottom_axes[:n]
        for item in self.bottom_axes:
            self.removeItem(item)  # back below the last row
        # Fewer: the rows and columns past n go.
        for j in range(old):
            for k in range(old):
                if j >= n or k >= n:
                    p = self.cells[j][k]
                    p.setXLink(None)
                    p.setYLink(None)
                    self.removeItem(p)
        for item in [*self.headers[n:], *self.row_labels[n:], *self.left_axes[n:]]:
            self.removeItem(item)
        del self.headers[n:], self.row_labels[n:], self.left_axes[n:]
        for grid in (self.cells, self.full, self.total, self.terms):
            del grid[n:]
            for row in grid:
                del row[n:]
        # More: new columns on the rows kept, then new rows.
        for k in range(old, n):
            header = pg.LabelItem(f"<b>F at m{k + 1}</b>", size="9pt", color=colors.mass[k])
            self.addItem(header, row=0, col=k + 2)
            self.headers.append(header)
        for j in range(n):
            if j >= old:
                label = pg.LabelItem(f"<b>x{j + 1}</b>", size="9pt", color=colors.mass[j])
                self.addItem(label, row=j + 1, col=0)
                self.row_labels.append(label)
                for grid in (self.cells, self.full, self.total, self.terms):
                    grid.append([])
            for k in range(len(self.cells[j]), n):
                self._add_cell(j, k)
            if j >= old:
                axis = pg.AxisItem("left", linkView=self.cells[j][0])
                axis.setStyle(tickFont=self.font, tickTextOffset=2)
                axis.setWidth(44)
                axis.enableAutoSIPrefix(False)
                self.addItem(axis, row=j + 1, col=1)
                self.left_axes.append(axis)
        for k in range(n):
            if k >= len(self.bottom_axes):
                axis = pg.AxisItem("bottom", linkView=self.cells[0][k])
                axis.setStyle(tickFont=self.font, tickTextOffset=2)
                axis.setLogMode(x=True, y=False)
                self.bottom_axes.append(axis)
            self.addItem(self.bottom_axes[k], row=n + 1, col=k + 2)
        if self.footer is None:
            self.footer = pg.LabelItem("Frequency [Hz]", size="8pt")
        self.addItem(self.footer, row=n + 2, col=2, colspan=n)
        self.n = n

    def _add_cell(self, j: int, k: int) -> None:
        p = pg.ViewBox(enableMenu=False)
        p.setMouseEnabled(x=False, y=False)
        p.setBorder(pg.mkPen(colors.cell_border, width=1))
        if j == k:
            p.setBackgroundColor(colors.diagonal_tint)
        if self.cells[0]:
            p.setXLink(self.cells[0][0])
            p.setYLink(self.cells[0][0])
        self.addItem(p, row=j + 1, col=k + 2)
        # 1 px pens: up to a few hundred curves are drawn at once. The sum and the full solution over the terms.
        self.full[j].append(_curve(p, pg.mkPen(colors.strong, width=1), z=1))
        self.total[j].append(_curve(p, pg.mkPen(colors.force, width=1, style=QtCore.Qt.PenStyle.DashLine), z=2))
        self.cells[j].append(p)
        self.terms[j].append([])

    def _set_term_count(self, n_terms: int) -> None:
        """At least n_terms term curves in each cell: set_curves colors them and hides those past the terms."""
        for row, terms_row in zip(self.cells, self.terms):
            for p, terms in zip(row, terms_row):
                while len(terms) < n_terms:
                    terms.append(_curve(p, pg.mkPen(colors.grey, width=1)))
        self.n_terms = n_terms

    def set_curves(self, view: GridView) -> None:
        """Draw a `GridView`: every cell's full solution and sum, and the terms it draws."""
        f, q = view.freqs, view.quantity
        log_y = q is Quantity.MAGNITUDE
        for axis in self.left_axes:
            axis.setLogMode(x=False, y=log_y)
            set_phase_ticks(axis, q is Quantity.PHASE)
        ticks = v.log_ticks(f[0], f[-1], (1, 2, 5) if self.n <= 4 else (1,))
        for axis in self.bottom_axes:
            axis.setTicks(ticks)
        # The curves are PlotCurveItems (a PlotDataItem costs 0.7 ms to make, and n² × n of them were made on a
        # new n): they take log10 of the data themselves where the axes are logarithmic.
        x = np.log10(f)

        def y(values: np.ndarray) -> np.ndarray:
            return np.log10(values) if log_y else values  # magnitudes: positive, or NaN where zero

        full, total = y(view.full), y(view.total)
        shown = [None if t is None else (role(t[0]), y(t[1])) for t in view.terms]
        for j in range(self.n):
            for k in range(self.n):
                self.full[j][k].setData(x, full[:, j, k], connect="finite")
                self.total[j][k].setData(x, total[:, j, k], connect="finite")
                for i, curve in enumerate(self.terms[j][k]):
                    term = shown[i] if i < len(shown) else None
                    curve.setVisible(term is not None)
                    if term is not None:
                        color, values = term
                        curve.setPen(pg.mkPen(color, width=1))
                        curve.setData(x, values[:, j, k], connect="finite")
        self.cells[0][0].setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)
        self.cells[0][0].setYRange(*view.y_range, padding=0)
        assert self.corner is not None, "laid out by build"
        self.corner.setText(f"<i>{q.axis_label}</i>", size="8pt")

    def set_selection(self, output: int, inputs: set[int]) -> None:
        thin = pg.mkPen(colors.cell_border, width=1)
        bold = pg.mkPen(colors.force, width=3)
        for j, row in enumerate(self.cells):
            for k, p in enumerate(row):
                p.setBorder(bold if j == output and k in inputs else thin)

    def _on_click(self, event) -> None:
        pos = event.scenePos()
        for j, row in enumerate(self.cells):
            for k, p in enumerate(row):
                if p.sceneBoundingRect().contains(pos):
                    add = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
                    self.cell_clicked.emit(j, k, add)
                    return


class FrfDetail(QtWidgets.QWidget):
    """The selected term large: its parts, their sum, and the full solution."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.header = wrapped()
        self.header.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.plots = pg.GraphicsLayoutWidget()
        self.top = self.plots.addPlot(row=0, col=0)
        self.bottom = self.plots.addPlot(row=1, col=0)
        self.bottom.setXLink(self.top)
        self.bottom.setLabel("bottom", "Frequency", units="Hz")
        for p in (self.top, self.bottom):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").enableAutoSIPrefix(False)
        self.legend = add_legend(self.top, offset=(-5, 5))
        self.plots.ci.layout.setRowStretchFactor(0, 3)
        self.plots.ci.layout.setRowStretchFactor(1, 2)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.plots, 1)

    def set_view(self, view: DetailView) -> None:
        """Draw a `DetailView`: its two panels, each term's natural frequency and the band where the sum misses."""
        f = view.freqs
        self.header.setText(paint(view.header))
        self.legend.clear()
        for p, panel in zip((self.top, self.bottom), view.panels):
            p.clear()
            pq = panel.quantity
            p.setLogMode(x=True, y=pq is Quantity.MAGNITUDE)
            p.setLabel("left", pq.axis_label)
            set_phase_ticks(p.getAxis("left"), pq is Quantity.PHASE)
            for fn, line_role in view.lines:
                p.addItem(
                    pg.InfiniteLine(
                        pos=math.log10(fn),
                        angle=90,
                        pen=pg.mkPen(role(line_role), width=1, style=QtCore.Qt.PenStyle.DotLine),
                    )
                )
            if view.worst is not None:
                lo_f, hi_f, peak_f = view.worst
                brush = pg.mkColor(colors.force)
                brush.setAlpha(40)
                band = pg.LinearRegionItem(
                    (math.log10(lo_f), math.log10(hi_f)),
                    movable=False,
                    brush=brush,
                    pen=pg.mkPen(None),
                )
                band.setZValue(-10)
                p.addItem(band)
                p.addItem(
                    pg.InfiniteLine(
                        pos=math.log10(peak_f),
                        angle=90,
                        pen=pg.mkPen(colors.force, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
                    )
                )
            for c in panel.terms:
                p.plot(f, c.values, pen=pg.mkPen(role(c.role), width=1.5), name=c.name, connect="finite")
            p.plot(f, panel.full, pen=pg.mkPen(colors.strong, width=2.5), name="Full solution", connect="finite")
            p.plot(
                f,
                panel.total,
                pen=pg.mkPen(colors.force, width=2, style=QtCore.Qt.PenStyle.DashLine),
                name="Sum of the terms shown",
                connect="finite",
            )
            p.setYRange(*panel.y_range, padding=0)
        ticks = v.log_ticks(f[0], f[-1], (1, 2, 5))
        for p in (self.top, self.bottom):
            p.getAxis("bottom").setTicks(ticks)
        self.top.setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)


class AntiresonanceTab(ColumnScroll):
    """The selected cell with no damping, its modes' terms and where they cancel; then the damped cell with those
    frequencies marked (`view_models/frf_matrix.py`'s `antiresonance_view` says what)."""

    def __init__(self) -> None:
        inner = QtWidgets.QWidget()
        super().__init__(inner)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.header = wrapped()
        self.header.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.note = wrapped()
        self.note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.plots = pg.GraphicsLayoutWidget()
        self.terms = self.plots.addPlot(row=0, col=0)
        self.damped = self.plots.addPlot(row=1, col=0)
        self.damped.setXLink(self.terms)
        self.terms.setTitle("No damping: each mode's term and their sum", size="9pt")
        self.damped.setTitle("With the chain's damping: |H|, the antiresonances marked", size="9pt")
        self.terms.setLabel("left", "H  [m/N]")
        self.damped.setLabel("left", "|H|  [m/N]")
        self.damped.setLabel("bottom", "Frequency", units="Hz")
        for p in (self.terms, self.damped):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").enableAutoSIPrefix(False)
        self.legend = add_legend(self.terms, offset=(-5, 5))
        self.plots.ci.layout.setRowStretchFactor(0, 3)
        self.plots.ci.layout.setRowStretchFactor(1, 2)
        plot_height(self.plots, PLOTS_PX)  # a short window scrolls the tab rather than squash them
        self.view: AntiresonanceView | None = None
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header)
        layout.addWidget(self.plots, 1)
        layout.addWidget(self.note)

    def set_view(self, view: AntiresonanceView) -> None:
        self.view = view
        self._draw()

    def _draw(self) -> None:
        view = self.view
        if view is None:
            return
        f = view.freqs
        self.header.setText(paint(view.header))
        self.note.setText(paint(view.note))
        self.legend.clear()
        top, bottom = self.terms, self.damped
        for p in (top, bottom):
            p.clear()
        self.plots.setVisible(view.single)
        if not view.single:
            return
        top.setLogMode(x=True, y=False)
        bottom.setLogMode(x=True, y=True)
        top.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(colors.muted, width=1)))
        dotted = QtCore.Qt.PenStyle.DotLine
        for fn, line_role in view.peaks:
            for p in (top, bottom):
                p.addItem(
                    pg.InfiniteLine(pos=math.log10(fn), angle=90, pen=pg.mkPen(role(line_role), width=1, style=dotted))
                )
        for c in view.terms:
            top.plot(f, c.values, pen=pg.mkPen(role(c.role), width=1.5), connect="finite")  # named in the header
        top.plot(f, view.total, pen=pg.mkPen(colors.strong, width=2.5), name="Their sum: H, undamped", connect="finite")
        dashed = QtCore.Qt.PenStyle.DashLine
        if view.zeros:
            zeros = np.array(view.zeros)
            top.plot(
                zeros,
                np.zeros(zeros.size),
                pen=None,
                symbol="o",
                symbolSize=9,
                symbolPen=pg.mkPen(colors.strong, width=1),
                symbolBrush=pg.mkBrush(colors.force),
                name="Antiresonance",
            )
            for z in view.zeros:
                bottom.addItem(
                    pg.InfiniteLine(pos=math.log10(z), angle=90, pen=pg.mkPen(colors.force, width=1.5, style=dashed))
                )
        bottom.plot(f, view.damped, pen=pg.mkPen(colors.strong, width=2), connect="finite")
        top.setYRange(*view.y_range, padding=0)
        bottom.setYRange(*view.damped_range, padding=0)
        ticks = v.log_ticks(f[0], f[-1], (1, 2, 5))
        for p in (top, bottom):
            p.getAxis("bottom").setTicks(ticks)
        top.setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)


class FrfMatrixPage(QtWidgets.QWidget):
    """Controls on the left, the N x N grid in the center, the selected term and theory on the right."""

    dof_requested = QtCore.Signal(int)  # the user changed N here; the main window owns the system
    system_requested = QtCore.Signal(object)  # a trial's chain, for the Simulation page
    edit_parameters = QtCore.Signal()  # the user wants the Simulation page's parameter panel

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.system: ChainSystem | None = None
        self.result: ModalResult | None = None
        self.data: FrfData | None = None  # H and its terms, worked out for the chain and the expansion
        self.output = 0
        self.inputs: set[int] = {0}
        self._dirty = False
        self._unchecked: set[str] = set()  # remembered by label across recomputes
        self._rebuild_grid = False  # the theme changed: build the grid again

        # --- controls
        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each sets up the chain and the plots to show one idea from the Theory tab. "
            "Loading one replaces the Simulation page's chain.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)

        box = QtWidgets.QGroupBox("FRF matrix H(Ω) = (K − Ω²M + iΩC)⁻¹")
        form = form_layout(box)
        self.dof = chain_page.dof_box(self)
        form.addRow("Number of masses:", self.dof)
        self.quantity = QtWidgets.QComboBox()
        for q in Quantity:
            self.quantity.addItem(q.value, q)
        self.quantity.setToolTip(
            "<p>What each small plot shows. The large plot on the right shows the pair: "
            "magnitude with phase, or real with imaginary part.</p>"
            "<p>The modal terms add as complex numbers, so their <b>real and imaginary parts add "
            "directly</b>; their magnitudes and phases do not.</p>"
        )
        form.addRow("Show:", self.quantity)
        self.expansion = QtWidgets.QComboBox()
        for e in Expansion:
            self.expansion.addItem(e.value, e)
        self.expansion.setToolTip(
            "<p><b>Exact:</b> each eigenvalue pair of the state-space model contributes "
            "R/(iΩ − λ) + R*/(iΩ − λ*). The sum of all of them is the full solution for any "
            "damping.</p>"
            "<p><b>Classical:</b> each undamped mode contributes φφᵀ/(ω<sub>r</sub>² − Ω² + "
            "2iζ<sub>r</sub>ω<sub>r</sub>Ω). With non-proportional damping even the sum of all modes "
            "misses the full solution, because the coupling terms of ΦᵀCΦ are dropped.</p>"
        )
        form.addRow("Modal terms:", self.expansion)
        link = chain_page.edit_link(
            self, "Masses, springs and dampers are edited on the <a href='#sim'>Simulation page</a>."
        )
        form.addRow(link)

        self.mode_box = QtWidgets.QGroupBox("Modes included in the sum")
        mv = QtWidgets.QVBoxLayout(self.mode_box)
        self.mode_list = QtWidgets.QVBoxLayout()
        mv.addLayout(self.mode_list)
        buttons = QtWidgets.QHBoxLayout()
        self.all_button = QtWidgets.QPushButton("All")
        self.none_button = QtWidgets.QPushButton("None")
        self.all_button.clicked.connect(weak.slot(self, lambda self: self._check_all(True)))
        self.none_button.clicked.connect(weak.slot(self, lambda self: self._check_all(False)))
        buttons.addWidget(self.all_button)
        buttons.addWidget(self.none_button)
        mv.addLayout(buttons)
        build = QtWidgets.QHBoxLayout()
        self.build_label = QtWidgets.QLabel("First:")
        self.build = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.build.setAccessibleName("Modes summed, from the first")
        self.build_label.setBuddy(self.build)
        self.build.setToolTip(BUILD_TIP)
        self.build.setPageStep(1)
        self.build.valueChanged.connect(self._on_build)
        self.build_count = QtWidgets.QLabel()
        build.addWidget(self.build_label)
        build.addWidget(self.build, 1)
        build.addWidget(self.build_count)
        mv.addLayout(build)
        # Built mode by mode from the run bar (#409 U-16: it ran while the bar said nothing did), which stands in
        # for these two and hides them.
        self.build_play = RunButton()
        self.build_play.setToolTip(BUILD_TIP)
        self.build_play.toggled.connect(self._on_build_play)
        self.build_reset = ResetButton()
        self.build_reset.setToolTip(BUILD_TIP)
        self.build_reset.clicked.connect(self._on_build_reset)
        build_run = QtWidgets.QHBoxLayout()
        build_run.addWidget(self.build_play)
        build_run.addWidget(self.build_reset)
        mv.addLayout(build_run)
        self.build_timer = QtCore.QTimer(self)
        self._build_paused = False  # paused mid-build: Resume carries on from the slider, Start from one term
        self.build_timer.setInterval(BUILD_MS)
        self.build_timer.timeout.connect(self._build_step)
        self.show_terms = QtWidgets.QCheckBox("Draw each mode's term in the grid too")
        self.show_terms.setToolTip("The large plot always draws them. In the grid they can crowd the small plots.")
        mv.addWidget(self.show_terms)
        self.mode_note = wrapped(muted=True)
        mv.addWidget(self.mode_note)
        self.mode_checks: list[QtWidgets.QCheckBox] = []

        io_box = QtWidgets.QGroupBox("Response and forces")
        iv = QtWidgets.QVBoxLayout(io_box)
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(QtWidgets.QLabel("Response of:"))
        self.output_combo = QtWidgets.QComboBox()
        self.output_combo.setAccessibleName("Response of")
        self.output_combo.currentIndexChanged.connect(self._on_output)
        out_row.addWidget(self.output_combo, 1)
        iv.addLayout(out_row)
        iv.addWidget(QtWidgets.QLabel("Unit forces (in phase) at:"))
        self.input_grid = QtWidgets.QGridLayout()
        iv.addLayout(self.input_grid)
        self.input_checks: list[QtWidgets.QCheckBox] = []
        io_note = QtWidgets.QLabel(
            "Click a plot to select it. Ctrl+click more plots in the same row, or tick more "
            "forces, to apply several forces at once: x<sub>j</sub> = Σ<sub>k</sub> H<sub>jk</sub>F<sub>k</sub>, "
            "the sum along the row."
        )
        io_note.setWordWrap(True)
        mute(io_note)
        iv.addWidget(io_note)

        for combo in (self.trials.combo, self.quantity, self.expansion, self.output_combo):
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
        self.bindings = b = Bindings(FrfTrial, self)
        b.bind("quantity", self.quantity, choices=tuple(Quantity))
        b.bind("expansion", self.expansion, choices=tuple(Expansion))
        b.bind("show_terms", self.show_terms)
        b.changed.connect(self._on_changed)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(box)
        lv.addWidget(self.mode_box)
        lv.addWidget(io_box)
        lv.addWidget(self.trials)  # Things to try after the system (#478 item 4)
        lv.addStretch(1)

        # --- center: the grid
        self.grid = FrfGrid()
        self.grid.cell_clicked.connect(self._on_cell)
        self.grid_title = wrapped()
        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(self.grid_title)
        cv.addWidget(self.grid, 1)

        # --- right: the selected term, and theory
        self.detail = FrfDetail()
        self.theory = NotesBrowser()
        self.theory.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.antiresonances = AntiresonanceTab()
        self.forces = f = ForcesTab()
        self.tabs.addTab(self.detail, "Selected")
        self.tabs.addTab(self.antiresonances, "Antiresonances")
        self.tabs.addTab(self.forces, "Forces")
        self.tabs.addTab(self.theory, "Theory")
        b.bind("tab", self.tabs)
        b.bind("shape", f.shape, choices=fid.SHAPES)
        b.bind("width", f.width_box, scale=1e-3)
        b.bind("measure", f.measure, choices=fid.OUTPUTS)
        b.bind("noise", f.noise)
        b.bind("method", f.method, choices=fid.METHODS)
        b.bind("log_lam", f.log_lam)
        b.bind("keep", f.keep)
        f.corner_button.clicked.connect(self._lam_at_corner)
        f.discrepancy_button.clicked.connect(self._lam_from_noise)
        self.found: ff.Identified | None = None  # the Forces tab's last identification

        three_panes(self, left, centre, self.tabs, sizes=(350, 800, 550))

    def apply_theme(self) -> None:
        """Swatches now; the grid, its curves and the large plot are redrawn when the page shows."""
        for k, c in enumerate(self.input_checks):
            c.setIcon(swatch(colors.mass[k]))
        self.forces.apply_theme()
        self._rebuild_grid = True
        if self.system is not None:
            self._dirty = True
            if self.isVisible():
                self.refresh()

    # ------------------------------------------------------------ inputs
    def set_system(self, system: ChainSystem, result: ModalResult | None = None) -> None:
        """New chain parameters. Recomputed now if visible, else when the page is shown."""
        self.system = system
        self.result = result
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def load_trial(self, index: int) -> None:
        """Load TRIALS[index]: its chain (through the Simulation page), cells, quantity and modes."""
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(FrfTrial("", "", **setup))

    def practice_state(self) -> FrfTrial:
        """The page's cell, what it shows and the modes left out, as a trial: what a practice spec checks."""
        assert self.system is not None, "the chain comes before any practice"
        unticked = {t.mode for t in self.terms if t.label in self._unchecked and t.mode is not None}
        return self.bindings.read(
            FrfTrial(
                "",
                "",
                self.output,
                tuple(sorted(self.inputs)),
                unticked=tuple(sorted(unticked)),
                damping=tuple(float(c) for c in self.system.damping),
                stiffness=tuple(float(k) for k in self.system.stiffness),
            )
        )

    def apply_trial(self, trial: FrfTrial) -> None:
        self.trials.show_note(trial.note)
        self._unchecked = set()
        self.bindings.write(trial)  # quietly: worked out and drawn once, below
        chain_page.hand_over(self, trial.system())
        if self._dirty:
            self.refresh()
        else:
            self._recompute_terms()  # its expansion
        self._unchecked = {t.label for t in self.terms if t.mode in trial.unticked}
        for t, c in zip(self.terms, self.mode_checks):
            c.blockSignals(True)
            c.setChecked(t.label not in self._unchecked)
            c.blockSignals(False)
        self._stop_build()
        self._sync_build()
        self.output, self.inputs = trial.output, set(trial.inputs)
        self._sync_io()
        self.redraw()

    def _on_changed(self, field: str) -> None:
        """A bound control changed: a new expansion splits H again; the rest only redraw."""
        if field == "expansion":
            self._recompute_terms()
        else:
            self.redraw()

    def _on_cell(self, j: int, k: int, add: bool) -> None:
        if add and j == self.output:
            inputs = self.inputs ^ {k}
            self.inputs = inputs or {k}
        else:
            self.output, self.inputs = j, {k}
        self._sync_io()
        self.redraw()

    def _on_output(self, j: int) -> None:
        if j >= 0 and j != self.output:
            self.output = j
            self.redraw()

    def _on_input_toggled(self) -> None:
        inputs = {k for k, c in enumerate(self.input_checks) if c.isChecked()}
        if not inputs:  # keep at least one force
            self._sync_io()
            return
        self.inputs = inputs
        self.redraw()

    def _on_mode_toggled(self) -> None:
        self._unchecked = {t.label for t, c in zip(self.terms, self.mode_checks) if not c.isChecked()}
        self._sync_build()
        self.redraw()

    # ------------------------------------------------------------- building H up
    def _sync_build(self) -> None:
        """The slider at how many terms are ticked, when they're the first ones (otherwise a pick of its own)."""
        on = self.selected_terms()
        r = int(on.sum())
        first = bool(on[:r].all()) if on.size else True
        self.build.blockSignals(True)
        self.build.setRange(0, len(self.mode_checks))
        self.build.setValue(r if first else self.build.value())
        self.build.blockSignals(False)
        self.build_count.setText(f"{r} of {len(self.mode_checks)}" if first else "a pick")

    def _on_build(self, r: int) -> None:
        """The slider: the first `r` terms ticked, the rest not."""
        for i, c in enumerate(self.mode_checks):
            c.blockSignals(True)
            c.setChecked(i < r)
            c.blockSignals(False)
        self._on_mode_toggled()

    def transport(self) -> Transport:
        """The run bar builds H mode by mode, whichever tab shows."""
        return Transport(self.build_play, self.build_reset, label="Build H")

    def _on_build_play(self, on: bool) -> None:
        """Start (from one term), Pause or Resume the build."""
        if not on:
            self.build_timer.stop()
            self._build_paused = True
            return
        if not self._build_paused or self.build.value() >= self.build.maximum():
            self.build.setValue(1)
        self._build_paused = False
        self.build_timer.start()

    def _on_build_reset(self) -> None:
        """Back at rest with every term summed: H whole."""
        self._stop_build()
        self.build.setValue(self.build.maximum())

    def _build_step(self) -> None:
        if self.build.value() >= self.build.maximum():
            self._stop_build()
            return
        self.build.setValue(self.build.value() + 1)
        if self.build.value() >= self.build.maximum():
            self._stop_build()

    def _stop_build(self) -> None:
        """Back at Start (a build that's run to the end, a new trial)."""
        self.build_timer.stop()
        self._build_paused = False
        self.build_play.rest()

    def hideEvent(self, event) -> None:
        if self.build_timer.isActive():  # held where it is: Resume carries on
            self._on_build_play(False)
            self.build_play.set_running(False)
        super().hideEvent(event)

    def _check_all(self, on: bool) -> None:
        for c in self.mode_checks:
            c.blockSignals(True)
            c.setChecked(on)
            c.blockSignals(False)
        self._on_mode_toggled()

    # ----------------------------------------------------------- compute
    @property
    def terms(self) -> tuple:
        return self.data.terms if self.data is not None else ()

    @property
    def H(self) -> np.ndarray:
        """(F, n, n): the full solution."""
        assert self.data is not None, "worked out once there's a chain"
        return self.data.H

    @property
    def term_H(self) -> np.ndarray:
        """(R, F, n, n): each modal term's H."""
        assert self.data is not None, "worked out once there's a chain"
        return self.data.term_h

    def refresh(self) -> None:
        if self.system is None:
            return
        self._dirty = False
        n = self.system.n
        if self.result is None:
            self.result = modal_analysis(self.system)
        chain_page.show_count(self.dof, n)
        if len(self.input_checks) != n:
            self._build_io(n)
        self._recompute_terms()

    def _build_io(self, n: int) -> None:
        self.output, self.inputs = 0, {0}  # H11, the worked example's
        self.output_combo.blockSignals(True)
        self.output_combo.clear()
        self.output_combo.addItems([f"m{j + 1}  (x{j + 1})" for j in range(n)])
        self.output_combo.blockSignals(False)
        for c in self.input_checks:
            self.input_grid.removeWidget(c)
            c.setParent(None)
            c.deleteLater()
        self.input_checks = []
        for k in range(n):
            c = QtWidgets.QCheckBox(f"m{k + 1}")
            c.setIcon(swatch(colors.mass[k]))
            c.toggled.connect(self._on_input_toggled)
            self.input_grid.addWidget(c, k // 4, k % 4)
            self.input_checks.append(c)
        self._sync_io()

    def _sync_io(self) -> None:
        self.output_combo.blockSignals(True)
        self.output_combo.setCurrentIndex(self.output)
        self.output_combo.blockSignals(False)
        for k, c in enumerate(self.input_checks):
            c.blockSignals(True)
            c.setChecked(k in self.inputs)
            c.blockSignals(False)

    def _recompute_terms(self) -> None:
        if self.system is None or self.result is None:
            return
        self.data = v.frf_data(self.system, self.result, self.expansion.currentData())
        self._build_mode_checks()
        self.grid.build(self.system.n, len(self.data.terms), force=self._rebuild_grid)
        self._rebuild_grid = False
        self.redraw()

    def _build_mode_checks(self) -> None:
        for c in self.mode_checks:
            self.mode_list.removeWidget(c)
            c.setParent(None)
            c.deleteLater()
        self.mode_checks = []
        assert self.data is not None, "after the terms are worked out"
        for t, (text, color) in zip(self.terms, v.mode_items(self.data)):
            c = QtWidgets.QCheckBox(text)
            c.setIcon(swatch(role(color)))
            c.setChecked(t.label not in self._unchecked)
            c.toggled.connect(self._on_mode_toggled)
            self.mode_list.addWidget(c)
            self.mode_checks.append(c)
        self._sync_build()

    def selected_terms(self) -> np.ndarray:
        return np.array([c.isChecked() for c in self.mode_checks], dtype=bool)

    @coalesce.coalesced
    def redraw(self) -> None:
        data = self.data
        if data is None:
            return
        q = self.quantity.currentData()
        sel = self.selected_terms()
        grid = v.grid_view(data, q, sel, self.show_terms.isChecked())
        self.grid.set_curves(grid)
        self.grid.set_selection(self.output, self.inputs)
        self.grid_title.setText(paint(grid.title))
        self.detail.set_view(v.detail_view(data, q, self.output, tuple(self.inputs), sel))
        if self.tabs.currentWidget() is self.antiresonances:  # drawn only while it shows
            assert self.system is not None and self.result is not None, "data comes from them"
            view = v.antiresonance_view(self.system, self.result, data, self.output, tuple(sorted(self.inputs)))
            self.antiresonances.set_view(view)
        if self.tabs.currentWidget() is self.forces:  # and this one
            self._draw_forces()

    def _draw_forces(self) -> None:
        assert self.system is not None, "drawn after the chain"
        state = self.practice_state()
        self.forces.show_method(state.method)
        self.found = found = ff.identify(state, self.system)
        self.forces.set_views(ff.force_view(state, found), ff.lcurve_view(found), ff.picard_view(state, found))

    def _set_lam(self, lam: float) -> None:
        """Tikhonov at `lam`: the method and α set, drawn once."""
        f = self.forces
        with coalesce.batch():
            f.method.setCurrentIndex(fid.METHODS.index(fid.Method.TIKHONOV))
            f.log_lam.setValue(math.log10(lam))

    def _lam_at_corner(self) -> None:
        if self.found is not None:
            self._set_lam(self.found.curve.corner)

    def _lam_from_noise(self) -> None:
        if self.found is not None:
            self._set_lam(fid.discrepancy(self.found.problem))


THEORY_HTML = NOTES_HTML  # the Theory tab's, the same as the Theory window's
