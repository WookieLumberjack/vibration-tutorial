"""Modal coupling page: two subsystems, one mode each, joined as a 2-DOF system.

The chain from the Simulation page is split into A (grounded, masses 1..j) and B (the rest, its first spring and
damper tied to ground). One mode of each becomes an equivalent oscillator, and the two oscillators are joined B's on
A's. The page compares the 2-DOF model's modes with the chain's, and shows how the two modes veer apart as B's
frequency or mass is swept: the mode splitting of a vibration absorber, which happens whether or not it was intended.

What each panel shows is `view_models/coupling.py`'s (the page's state, `CouplingTrial`, and one function a panel);
its trials, problems and notes are `coupling_trials`'s, its Matrices tab `coupling_matrices`'s. The page follows the
Simulation page's chain, keeps the split and the modes picked, and binds its other controls to the state
(`Bindings`), so Defaults puts them back.

Working on it: `tests/test_gui_smoke.py`'s `test_modal_coupling_page` drives it; `tests/test_coupling_view.py`
checks the panels.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import ChainSystem, ModalResult, modal_analysis
from ..core.modal_coupling import A_MASS_NAMES, A_MASSES, FRF_POINTS, SWEEPS, CoupledModel
from ..view_models import coupling as v
from ..view_models.coupling import (
    TAB_SHAPES,
    Coupling,
    CouplingTrial,
    FrfView,
    Row,
    SchematicView,
    ShapePanel,
    VeeringView,
)
from ..view_models.text import number as sig
from . import chain_page, coalesce, weak
from .animation import MASS_WIDTH, spring_path
from .axes import log_axes
from .bindings import Bindings
from .coupling_matrices import matrices_html
from .coupling_trials import NOTES_HTML, PROBLEMS, TRIALS
from .layouts import ColumnScroll, FitColumns, form_layout, header_tip, wrapped
from .lesson import TrialBox
from .mode_swing import ModeSwing, SwingLoop
from .notes_view import NotesBrowser
from .style import colors, paint, role, text_on
from .theming import add_legend

__all__ = ["NOTES_HTML", "PROBLEMS", "TAB_SHAPES", "TRIALS", "CouplingTrial", "ModalCouplingPage"]

DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine
SPLIT_TIP = (
    "<p>Split the chain after this mass. <b>A</b> is the masses up to it, on the ground as "
    "before. <b>B</b> is the rest; the spring and damper that joined it to A are tied to the "
    "ground instead.</p>"
    "<p>Each is solved on its own, one mode of each becomes a single-DOF oscillator, and the two "
    "oscillators are joined again, B's on A's.</p>"
)
A_MASS_TIP = (
    "<p>The mass of A's oscillator.</p>"
    "<p><b>Modal mass at the interface</b>, 1/φ<sub>tip</sub>² (φ mass-normalized): the mass of "
    "A's mode as its tip feels it. B is joined to A at A's tip, so this is the right one.</p>"
    "<p><b>Effective mass (base)</b>, Γ² with Γ = φᵀM1: the mass of A's mode as a shaking ground "
    "feels it. Right for B, which is joined at its base, but not for A. Choose it to see the "
    "difference.</p>"
)
RESIDUAL_TIP = (
    "<p>B's mass that is not in its chosen mode, m<sub>B</sub> − m<sub>eff</sub>, belongs to its "
    "other modes. Well below their frequencies they move rigidly with B's base, which is A's "
    "tip, so this mass rides on A's oscillator.</p>"
    "<p>With it (and the modal mass at the interface), the 2-DOF model is a Rayleigh–Ritz model "
    "of the chain, so its frequencies can only be too high.</p>"
)
SWEEP_TIP = (
    "<p><b>B's frequency:</b> B's springs are scaled so that f<sub>B</sub>/f<sub>A</sub> runs "
    "across the plot while the mass ratio μ stays as it is.</p>"
    "<p><b>Mass ratio:</b> all of B (masses and springs) is scaled so that μ runs across the plot "
    "while f<sub>B</sub> stays as it is.</p>"
    "<p>B's dampers are scaled with it, so its damping ratios stay the same.</p>"
)
SWEEP_NAMES = {"frequency": "B's frequency over A's", "mass": "Mass ratio μ (B's over A's)"}  # plain text: a combo's
FRF_POINT_TIP = (
    "<p>Where the force is applied and the response read (a drive-point FRF).</p>"
    "<p><b>A's tip (the interface):</b> the 2-DOF model's u<sub>a</sub>.</p>"
    "<p><b>B's tip (the free end):</b> where a force is usually applied. The 2-DOF model gives it as "
    "u<sub>a</sub> + Γφ<sub>tip</sub>(u<sub>b</sub> − u<sub>a</sub>): B moving with its base plus its "
    "mode relative to it (the shapes on the Mode shapes tab).</p>"
    "<p>Both views also show A and B on their own, each at its own tip: A with B removed, B with A "
    "removed and its base on the ground. Their peaks are the modes the oscillators stand for.</p>"
)
FRF_POINT_NAMES = {"interface": "A's tip (the interface)", "free": "B's tip (the free end)"}
STYLES = {"solid": QtCore.Qt.PenStyle.SolidLine, "dash": DASH, "dot": DOT}


def sub_color(name: str) -> str:
    return colors.sub["AB".index(name)]


def _fit_table(table: QtWidgets.QTableWidget) -> None:
    # The header's size hint, not its height: a hidden table has not laid its header out yet.
    header = table.horizontalHeader()
    height = max(header.height(), header.sizeHint().height()) + 2 * table.frameWidth()
    height += sum(table.rowHeight(r) for r in range(table.rowCount()))
    table.setFixedHeight(height)


def _table(headers: list[str], tips: list[str]) -> QtWidgets.QTableWidget:
    table = QtWidgets.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    for col, tip in enumerate(tips):
        header_tip(table, col, tip)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
    FitColumns(table)
    return table


def _set_rows(table: QtWidgets.QTableWidget, rows: tuple[Row, ...]) -> None:
    """A view model's rows into `table`: each cell's text, its role's color and bold."""
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for col, cell in enumerate(row.cells):
            item = QtWidgets.QTableWidgetItem(cell.text)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if cell.role:
                item.setForeground(pg.mkColor(role(cell.role)))
            if cell.bold:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            table.setItem(r, col, item)
    _fit_table(table)


def _pen(curve: v.Curve) -> pg.QtGui.QPen:
    return pg.mkPen(role(curve.role), width=curve.width, style=STYLES[curve.style])


class CouplingSchematic(pg.PlotWidget):
    """A and B on their own (top), and the equivalent 2-DOF system they become (bottom)."""

    GAP = 0.6  # extra room before B, for its own ground

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The two subsystems and their coupling")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setFixedHeight(250)
        self._items: list = []

    def _add(self, item):
        self.addItem(item)
        self._items.append(item)
        return item

    def _wall(self, x: float, y: float) -> None:
        pen = pg.mkPen(colors.structure, width=2)
        self._add(pg.PlotDataItem([x, x], [y - 0.3, y + 0.3], pen=pg.mkPen(colors.structure, width=4)))
        hx, hy = [], []
        for yy in np.linspace(y - 0.25, y + 0.3, 6):
            hx += [x, x - 0.08, np.nan]
            hy += [yy, yy - 0.08, np.nan]
        self._add(pg.PlotDataItem(hx, hy, pen=pen, connect="finite"))

    def _mass(self, xc: float, y: float, fill: str, text: str, outline: str | None = None, w: float = MASS_WIDTH):
        rect = QtWidgets.QGraphicsRectItem(QtCore.QRectF(xc - w / 2, y - 0.2, w, 0.4))
        rect.setBrush(pg.mkBrush(fill))
        rect.setPen(pg.mkPen(outline or colors.structure, width=2 if outline else 1))
        rect.setZValue(5)
        self._add(rect)
        label = pg.TextItem(anchor=(0.5, 0.5))
        label.setHtml(f"<span style='color:{text_on(fill)}'>{text}</span>")  # its subscripts (m<sub>a</sub>)
        label.setPos(xc, y)
        label.setZValue(6)
        self._add(label)

    def _spring(self, x0: float, x1: float, y: float, color: str) -> None:
        self._add(pg.PlotDataItem(*spring_path(x0, x1, y), pen=pg.mkPen(color, width=2)))

    def _text(self, text: str, x: float, y: float, color: str, anchor=(0.5, 0.5)) -> None:
        item = pg.TextItem(anchor=anchor)
        item.setHtml(f"<span style='color:{color}'>{text}</span>")  # its subscripts (m<sub>a</sub>)
        item.setPos(x, y)
        self._add(item)

    def set_view(self, view: SchematicView) -> None:
        for item in self._items:
            self.removeItem(item)
        self._items = []
        n, split = view.n, view.split
        half = MASS_WIDTH / 2
        # --- top: A and B on their own
        y = 0.75
        self._text("on their own", -0.25, y + 0.5, colors.muted, anchor=(0.0, 0.5))
        self._wall(0.0, y)
        right = 0.0
        for i in range(n):
            b = i >= split
            name = "B" if b else "A"
            xc = i + 1.0 + (self.GAP if b else 0.0)
            if i == split:  # B's own ground, where A's tip was
                right = split + 0.35 + self.GAP / 2
                self._wall(right, y)
            self._spring(right, xc - half, y, sub_color(name))
            self._mass(xc, y, colors.mass[i], f"m{i + 1}")
            right = xc + half
        self._text("A", split / 2 + 0.5, y - 0.4, sub_color("A"))
        self._text("B", split + 1 + self.GAP + (n - split - 1) / 2, y - 0.4, sub_color("B"))
        # --- bottom: the equivalent 2-DOF system
        y = -0.85
        self._text("equivalent 2-DOF", -0.25, y + 0.55, colors.muted, anchor=(0.0, 0.5))
        self._wall(0.0, y)
        xa, xb = 1.5, 3.2
        w = 0.6
        if not view.model:
            self._text("—", 1.5, y, colors.muted)
        else:
            self._spring(0.0, xa - w / 2, y, sub_color("A"))
            self._spring(xa + w / 2, xb - w / 2, y, sub_color("B"))
            self._mass(xa, y, sub_color("A"), "m<sub>a</sub>", w=w)
            self._mass(xb, y, sub_color("B"), "m<sub>b</sub>", w=w)
            self._text(view.label_a, xa / 2 - 0.1, y + 0.3, sub_color("A"))
            self._text(view.label_b, (xa + xb) / 2, y + 0.3, sub_color("B"))
            self._text(view.mass_a, xa, y - 0.25, colors.foreground, anchor=(0.5, 0.0))
            self._text(view.mass_b, xb + 0.2, y - 0.25, colors.foreground, anchor=(0.0, 0.0))
        self.setRange(QtCore.QRectF(-0.4, -1.45, n + 1.0 + self.GAP + 0.2, 2.55), padding=0)


class SubsystemTable(QtWidgets.QTableWidget):
    """The modes of A and of B on their own, with the masses a joint would feel. A click couples that mode."""

    HEADERS = [
        "Mode",
        "fₙ [Hz]",
        "ζ modal",
        "Effective\nmass [kg]",
        "Share of\nits mass",
        "Modal mass at\ninterface [kg]",
    ]
    TIPS = [
        "Mode r of A (grounded, tip free) or of B (its first spring and damper tied to ground). "
        "Click a row to couple that mode.",
        "Natural frequency of the subsystem on its own: Kφ = ω²Mφ",
        "Modal damping ratio φᵀCφ / (2ω), φ mass-normalized: the damping of the equivalent oscillator",
        "Γ² with Γ = φᵀM1: the mass of this mode that a motion of the subsystem's base (the ground) "
        "feels. They add up to the subsystem's mass. For B, whose base is A's tip, this is the mass "
        "of its oscillator.",
        "Effective mass as a fraction of the subsystem's total mass",
        "1/φ_tip² for A: the mass of this mode that A's tip feels, as for a vibration absorber's "
        "primary. B is joined to A at A's tip, so this is the mass of A's oscillator (by default).",
    ]

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(0, len(self.HEADERS), parent)
        self.setHorizontalHeaderLabels(self.HEADERS)
        for col, tip in enumerate(self.TIPS):
            header_tip(self, col, tip)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        FitColumns(self)
        self.rows: list[tuple[str, int]] = []  # (subsystem, 0-based mode) of each row

    def set_rows(self, rows: tuple[Row, ...]) -> None:
        self.rows = [(row.sub, row.mode) for row in rows]
        _set_rows(self, rows)


class VeeringPlot(QtWidgets.QWidget):
    """Natural frequencies of the chain and of the 2-DOF model as B's frequency or mass is swept."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = QtWidgets.QComboBox()
        self.kind.setAccessibleName("Sweep")
        for k in SWEEPS:
            self.kind.addItem(SWEEP_NAMES[k], k)
        self.kind.setToolTip(SWEEP_TIP)
        top = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel("Sweep:")
        label.setToolTip(SWEEP_TIP)
        top.addWidget(label)
        top.addWidget(self.kind)
        top.addStretch(1)
        self.plot = pg.PlotWidget(axisItems=log_axes())
        self.plot.setLogMode(x=True, y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("left", "Natural frequency", units="Hz")
        self.plot.setMouseEnabled(x=False, y=False)
        self.legend = add_legend(self.plot, offset=(5, 5))
        self.note = wrapped(muted=True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.note)
        self.view: VeeringView | None = None

    def apply_theme(self) -> None:
        self.legend.setBrush(colors.legend_brush())

    def set_view(self, view: VeeringView | str) -> None:
        """Draw a `VeeringView`, or say why there's none."""
        self.plot.clear()
        self.legend.clear()
        if isinstance(view, str):
            self.view = None
            self.plot.setTitle("")
            self.note.setText(view)
            return
        self.view = view
        for c in view.curves:
            self.plot.plot(c.x, c.y, pen=_pen(c), name=c.name or None)
        now = pg.InfiniteLine(
            pos=math.log10(view.x_now),
            angle=90,
            pen=pg.mkPen(colors.grey, width=1),
            label="now",
            labelOpts={"position": 0.95, "color": colors.muted},
        )
        self.plot.addItem(now)
        self.plot.plot(
            [view.x_now] * len(view.now),
            list(view.now),
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush=None,
            symbolPen=pg.mkPen(colors.strong, width=2),
        )
        self.plot.setYRange(*(math.log10(y) for y in view.y_range), padding=0)
        self.plot.setXRange(*(math.log10(x) for x in view.x_range), padding=0)
        self.plot.setLabel("bottom", view.bottom)
        self.plot.setTitle(view.title, size="10pt")
        self.note.setText(view.note)


class ShapePlots(pg.GraphicsLayoutWidget):
    """Each 2-DOF mode drawn on the chain, over the chain's own mode it stands for."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.plots = []
        self.legends = []
        for r in range(2):
            p = self.addPlot(row=r, col=0)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setMouseEnabled(x=False, y=False)
            p.setYRange(-1.15, 1.6, padding=0)
            p.getAxis("left").setTicks([[(y, sig(y, 6)) for y in (-1, -0.5, 0, 0.5, 1)]])
            p.setLabel("left", "Normalized amplitude")
            self.plots.append(p)
            self.legends.append(add_legend(p, offset=(5, 2), colCount=2))
        self.swing_loop = SwingLoop(self, "Modal coupling")  # the two swing in one loop: one paint a frame
        self.swings = [ModeSwing(p, "Modal coupling", host=self, loop=self.swing_loop) for p in self.plots]
        self.plots[1].setLabel("bottom", "Position along chain (0 = ground)")
        self.apply_theme()

    def apply_theme(self) -> None:
        for legend in self.legends:
            legend.setBrush(colors.legend_brush())

    def set_view(self, panels: tuple[ShapePanel, ...]) -> None:
        for p, legend, swing in zip(self.plots, self.legends, self.swings):
            p.clear()
            legend.clear()
            p.setTitle("")
            swing.set_shape(np.zeros(0), np.zeros(0, complex))
        for p, swing, panel in zip(self.plots, self.swings, panels):
            p.addItem(
                pg.InfiniteLine(
                    pos=panel.split_at,
                    angle=90,
                    pen=pg.mkPen(colors.grey, width=1, style=DASH),
                    label="split",
                    labelOpts={"position": 0.08, "color": colors.muted},
                )
            )
            p.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(colors.faint, width=1)))
            color = role(panel.role)
            p.plot(
                panel.x,
                panel.chain,
                pen=pg.mkPen(color, width=3),
                symbol="s",
                symbolSize=9,
                symbolPen=None,
                symbolBrush=color,
                name=panel.chain_name,
            )
            p.plot(
                panel.x,
                panel.model,
                pen=pg.mkPen(colors.strong, width=2, style=DASH),
                symbol="o",
                symbolSize=11,
                symbolBrush=None,
                symbolPen=pg.mkPen(colors.strong, width=2),
                name=panel.model_name,
            )
            p.setTitle(panel.title, size="10pt")
            swing.set_shape(panel.x, panel.chain.astype(complex), color)
            n = int(panel.x[-1])
            p.setXRange(0, n, padding=0.05)
            p.getAxis("bottom").setTicks([[(0, "ground")] + [(i, f"m{i}") for i in range(1, n + 1)]])


class DrivePointFrf(QtWidgets.QWidget):
    """Receptance at A's tip (the interface) or B's tip (the free end) for a force there.

    The chain, the 2-DOF model, and the side that holds the point on its own.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.point = QtWidgets.QComboBox()
        self.point.setAccessibleName("Force and response at")
        for p in FRF_POINTS:
            self.point.addItem(FRF_POINT_NAMES[p], p)
        self.point.setToolTip(FRF_POINT_TIP)
        top = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel("Force and response at:")
        label.setToolTip(FRF_POINT_TIP)
        top.addWidget(label)
        top.addWidget(self.point)
        top.addStretch(1)
        self.plot = pg.PlotWidget(axisItems=log_axes())
        self.plot.setLogMode(x=True, y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("left", "|X / F|  [m/N]")
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.legend = add_legend(self.plot, offset=(-5, 5))
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.plot, 1)

    def apply_theme(self) -> None:
        self.legend.setBrush(colors.legend_brush())

    def set_view(self, view: FrfView | None) -> None:
        p = self.plot
        p.clear()
        self.legend.clear()
        if view is None:
            p.setTitle("")
            return
        for c in view.curves:
            p.plot(c.x, c.y, pen=_pen(c), name=c.name)
        for fr in view.lines:
            p.addItem(pg.InfiniteLine(pos=math.log10(fr), angle=90, pen=pg.mkPen(colors.grey, width=1, style=DOT)))
        p.setTitle(view.title, size="10pt")
        p.setXRange(math.log10(view.freqs[0]), math.log10(view.freqs[-1]), padding=0)


class ModalCouplingPage(QtWidgets.QWidget):
    """Controls, schematic and tables on the left; veering, shapes, FRF and theory on the right."""

    dof_requested = QtCore.Signal(int)  # the user changed N here; the main window owns the system
    edit_parameters = QtCore.Signal()  # the user wants the Simulation page's parameter panel
    system_requested = QtCore.Signal(object)  # a trial's chain, for the Simulation page

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.system: ChainSystem | None = None
        self.full: ModalResult | None = None
        self.coupling: Coupling | None = None
        self._dirty = False
        self._split_wanted: int | None = None  # None: the middle of the chain
        self._modes_wanted = [0, 0]

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each loads a chain into the Simulation page and splits and couples it to "
            "show one idea from the Theory tab.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)

        box = QtWidgets.QGroupBox("Modal coupling")
        form = form_layout(box)
        self.dof = chain_page.dof_box(self)
        form.addRow("Number of masses:", self.dof)
        splits = QtWidgets.QWidget()
        splits.setToolTip(SPLIT_TIP)
        self.split_row = QtWidgets.QHBoxLayout(splits)
        self.split_row.setContentsMargins(0, 0, 0, 0)
        self.split_row.setSpacing(3)
        self.split_group = QtWidgets.QButtonGroup(self)
        self.split_group.setExclusive(True)
        self.split_group.idClicked.connect(self._on_split)
        self.split_buttons: list[QtWidgets.QPushButton] = []
        split_label = QtWidgets.QLabel("Split after:")
        split_label.setToolTip(SPLIT_TIP)
        form.addRow(split_label, splits)
        self.mode_a = QtWidgets.QComboBox()
        self.mode_b = QtWidgets.QComboBox()
        for s, combo in enumerate((self.mode_a, self.mode_b)):
            combo.setAccessibleName(f"{'AB'[s]}'s mode")
            combo.setToolTip(
                "The mode of this subsystem that becomes its oscillator. Or click its row in the table below."
            )
            combo.activated.connect(weak.slot(self, lambda self, i, s=s: self._on_mode(s, i)))
        self.mode_labels = [QtWidgets.QLabel(), QtWidgets.QLabel()]
        form.addRow(self.mode_labels[0], self.mode_a)
        form.addRow(self.mode_labels[1], self.mode_b)
        self.a_mass = QtWidgets.QComboBox()
        self.a_mass.setAccessibleName("Mass of A's oscillator")
        for key in A_MASSES:
            self.a_mass.addItem(A_MASS_NAMES[key][0].upper() + A_MASS_NAMES[key][1:], key)
        self.a_mass.setToolTip(A_MASS_TIP)
        a_mass_label = QtWidgets.QLabel("Mass of A's oscillator:")
        a_mass_label.setToolTip(A_MASS_TIP)
        form.addRow(a_mass_label, self.a_mass)
        self.residual = QtWidgets.QCheckBox("Add B's residual mass to A")
        self.residual.setChecked(True)
        self.residual.setToolTip(RESIDUAL_TIP)
        form.addRow(self.residual)
        link = chain_page.edit_link(
            self, "Masses, springs and dampers are edited on the <a href='#sim'>Simulation page</a>."
        )
        form.addRow(link)

        self.schematic = CouplingSchematic()
        self.summary = wrapped()
        self.sub_title = QtWidgets.QLabel("<b>A and B on their own</b> (click a row to couple that mode)")
        self.sub_table = SubsystemTable()
        self.sub_table.cellClicked.connect(self._on_sub_row)
        self.osc_title = QtWidgets.QLabel("<b>Equivalent oscillators</b>")
        self.osc_table = _table(
            ["Oscillator", "m [kg]", "k [N/m]", "c [N·s/m]", "fₙ [Hz]", "ζ"],
            [
                "The mode each oscillator stands for",
                "<p>m<sub>a</sub>: A's modal mass at the interface (or its effective mass), plus B's residual "
                "mass if added. m<sub>b</sub>: B's effective mass.</p>",
                "k = m ω²: the oscillator keeps its mode's natural frequency",
                "c = m φᵀCφ = 2ζωm: the oscillator keeps its mode's modal damping ratio",
                "Natural frequency of the oscillator on its own (without the residual mass)",
                "Damping ratio of the oscillator on its own",
            ],
        )
        self.result_title = QtWidgets.QLabel("<b>Coupled: the 2-DOF model against the whole chain</b>")
        self.result_table = _table(
            ["2-DOF\nmode", "fₙ 2-DOF\n[Hz]", "ζ 2-DOF", "Chain\nmode", "fₙ chain\n[Hz]", "ζ chain", "Error", "MAC"],
            [
                "<p>Mode of the 2-DOF model (ground – k<sub>a</sub> – m<sub>a</sub> – k<sub>b</sub> – m<sub>b</sub>)</p>",
                "Natural frequency of the 2-DOF model",
                "Exact damping ratio of the 2-DOF model (from its damped eigenvalues)",
                "The chain's mode whose shape the 2-DOF mode matches best (each 2-DOF mode a different one)",
                "Natural frequency of that mode of the whole chain",
                "Exact damping ratio of that mode of the whole chain",
                "<p>(f<sub>2-DOF</sub> − f<sub>chain</sub>) / f<sub>chain</sub>. With the modal mass at the "
                "interface and the residual mass the 2-DOF model is a Rayleigh–Ritz model, so its mode 1 is "
                "never below the chain's mode 1, nor its mode 2 below the chain's mode 2. Paired by shape with "
                "higher chain modes, the error can be negative.</p>",
                "Modal assurance criterion between the chain's mode and the 2-DOF mode drawn on the chain "
                "(Mode shapes tab). Low: the two modes are too far apart for this pairing to mean much.",
            ],
        )
        self.result_note = wrapped(muted=True)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(box)
        lv.addWidget(self.trials)  # Things to try after the system (#478 item 4)
        lv.addWidget(self.schematic)
        lv.addWidget(self.summary)
        lv.addSpacing(6)
        lv.addWidget(self.result_title)
        lv.addWidget(self.result_table)
        lv.addWidget(self.result_note)
        lv.addSpacing(6)
        lv.addWidget(self.osc_title)
        lv.addWidget(self.osc_table)
        lv.addSpacing(6)
        lv.addWidget(self.sub_title)
        lv.addWidget(self.sub_table)
        lv.addStretch(1)
        left_scroll = ColumnScroll(left)

        self.veering = VeeringPlot()
        self.shapes = ShapePlots()
        self.frf = DrivePointFrf()
        self.matrices = QtWidgets.QTextBrowser()
        self.theory = NotesBrowser()
        self.theory.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.veering, "Veering && splitting")
        self.tabs.addTab(self.shapes, "Mode shapes")
        self.tabs.addTab(self.frf, "Drive-point FRF")
        self.tabs.addTab(self.matrices, "Matrices (step by step)")
        self.tabs.addTab(self.theory, "Theory")

        self.bindings = b = Bindings(CouplingTrial, self)
        b.bind("a_mass", self.a_mass, choices=A_MASSES)
        b.bind("residual", self.residual)
        b.bind("sweep", self.veering.kind, choices=SWEEPS)
        b.bind("frf_point", self.frf.point, choices=FRF_POINTS)
        b.bind("tab", self.tabs)
        b.changed.connect(self._on_changed)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.tabs)
        splitter.setSizes([620, 1080])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self.apply_theme()

    def apply_theme(self) -> None:
        """Recolor the labels now; everything drawn from the model is redrawn when the page shows."""
        for name, label in zip("AB", self.mode_labels):
            label.setText(f"<b style='color:{sub_color(name)}'>Mode of {name}:</b>")
        self.veering.apply_theme()
        self.shapes.apply_theme()
        self.frf.apply_theme()
        scroll = self.theory.verticalScrollBar().value()
        self.theory.setHtml(NOTES_HTML)  # its links, in the new link color
        self.theory.verticalScrollBar().setValue(scroll)
        if self.system is not None:
            self._dirty = True
            if self.isVisible():
                self.refresh()

    # ------------------------------------------------------------ inputs
    @property
    def model(self) -> CoupledModel | None:
        """The 2-DOF model shown, if the chain can be split."""
        return self.coupling.model if self.coupling is not None else None

    @property
    def split(self) -> int:
        """Number of masses in A (split after mass `split`); 0 when the chain cannot be split."""
        return self.split_group.checkedId() + 1

    def set_split(self, split: int) -> None:
        """Split the chain after mass `split` (1-based: A is masses 1..split)."""
        if self.system is None or not 1 <= split <= self.system.n - 1:
            raise ValueError("the split must leave at least one mass on each side")
        self._on_split(split - 1)

    def set_modes(self, mode_a: int, mode_b: int) -> None:
        """Couple A's mode `mode_a` with B's mode `mode_b` (0-based; clipped to what there is)."""
        self._modes_wanted = [mode_a, mode_b]
        self.refresh()

    def set_system(self, system: ChainSystem, full: ModalResult | None = None) -> None:
        """New chain parameters. Recomputed now if visible, else when the page is shown."""
        self.system = system
        self.full = full
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def load_trial(self, index: int) -> None:
        """Load TRIALS[index]: its chain (through the Simulation page), split, modes and A's mass."""
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(CouplingTrial("", "", **setup))

    def apply_trial(self, trial: CouplingTrial) -> None:
        """A state: its chain (through the Simulation page), then how it's split and coupled and what shows. Worked
        out now only if the page shows."""
        self.trials.show_note(trial.note)
        self.bindings.write(trial)  # quietly: worked out and drawn once, below
        self._split_wanted = trial.split
        self._modes_wanted = [trial.mode_a, trial.mode_b]
        chain_page.hand_over(self, trial.system())
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def state(self) -> CouplingTrial:
        """The chain and how it's split and coupled, as the page's state (the split and modes clipped to the
        chain)."""
        s = self.system
        n = s.n if s is not None else 0
        split = int(np.clip(self._split_wanted or n // 2, 1, max(n - 1, 1)))
        return self.bindings.read(
            CouplingTrial(
                "",
                "",
                **(v.elements(s) if s is not None else dict(masses=(), springs=(), dampers=())),
                split=split,
                mode_a=int(np.clip(self._modes_wanted[0], 0, max(split - 1, 0))),
                mode_b=int(np.clip(self._modes_wanted[1], 0, max(n - split - 1, 0))),
            )
        )

    def practice_state(self) -> CouplingTrial:
        """The page's state: what a practice spec checks."""
        return self.state()

    def _on_changed(self, field: str) -> None:
        """A bound control changed: the sweep and the FRF's point redraw their tab; the rest couple again."""
        c = self.coupling
        if field == "tab":
            return
        if field == "sweep" and c is not None:
            self.veering.set_view(v.veering_view(c, self.veering.kind.currentData()))
        elif field == "frf_point" and c is not None:
            self.frf.set_view(v.frf_view(c, self.frf.point.currentData()))
        else:
            self.refresh()

    def _on_split(self, i: int) -> None:
        self._split_wanted = i + 1
        self.refresh()

    def _on_mode(self, s: int, index: int) -> None:
        self._modes_wanted[s] = index
        self.refresh()

    def _on_sub_row(self, row: int, _col: int) -> None:
        name, r = self.sub_table.rows[row]
        self._on_mode("AB".index(name), r)

    def _build_split_buttons(self, n: int) -> None:
        for b in self.split_buttons:
            self.split_group.removeButton(b)
            self.split_row.removeWidget(b)
            b.deleteLater()
        self.split_buttons = []
        for i in range(n - 1):
            b = QtWidgets.QPushButton(f"m{i + 1}")
            b.setCheckable(True)
            b.setMinimumWidth(10)
            b.setToolTip(SPLIT_TIP)
            self.split_group.addButton(b, i)
            self.split_row.addWidget(b, 1)
            self.split_buttons.append(b)

    def _sync_controls(self, n: int, split: int) -> None:
        if len(self.split_buttons) != n - 1:
            self._build_split_buttons(n)
        for i, b in enumerate(self.split_buttons):
            b.blockSignals(True)
            b.setChecked(i == split - 1)
            b.setText(f"m{i + 1} ✂" if i == split - 1 else f"m{i + 1}")
            font = b.font()
            font.setBold(i == split - 1)
            b.setFont(font)
            b.blockSignals(False)

    def _fill_mode_combos(self, c: Coupling) -> None:
        for combo, items, r in zip((self.mode_a, self.mode_b), v.mode_choices(c), (c.mode_a, c.mode_b)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(list(items))
            if items:
                combo.setCurrentIndex(r)
            combo.blockSignals(False)

    # ----------------------------------------------------------- compute
    @coalesce.coalesced
    def refresh(self) -> None:
        if self.system is None:
            return
        self._dirty = False
        system = self.system
        n = system.n
        chain_page.show_count(self.dof, n)
        full = self.full if self.full is not None else modal_analysis(system)
        self.full = full
        state = self.state()
        self.coupling = c = v.couple(state, full, system)
        self._sync_controls(n, c.split)
        self._fill_mode_combos(c)
        self.sub_table.set_rows(v.subsystem_rows(c))
        self.schematic.set_view(v.schematic_view(c))
        self.summary.setText(paint(v.summary(c)))
        model = c.model
        _set_rows(self.osc_table, v.oscillator_rows(model) if model is not None else ())
        _set_rows(self.result_table, v.result_rows(c.comparisons))
        self.result_note.setText(v.result_note(c))
        self.veering.set_view(v.veering_view(c, state.sweep))
        self.shapes.set_view(v.shapes_view(c))
        self.frf.set_view(v.frf_view(c, state.frf_point))
        scroll = self.matrices.verticalScrollBar().value()
        self.matrices.setHtml(matrices_html(model, full) if model is not None else f"<p>{c.reason}</p>")
        self.matrices.verticalScrollBar().setValue(scroll)
