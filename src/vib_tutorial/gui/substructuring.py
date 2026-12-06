"""Substructuring page: component mode synthesis of the chain.

The chain from the Simulation page is cut at interface masses into substructures A, B, C, ... (or left whole, as one
substructure). The boundary (master) DOFs are the interfaces and the tip, where the force is applied. The page
reduces the chain by Craig–Bampton (fixed interface), Rubin or MacNeal (free interface), compares the reduced model's
modes and tip FRF with the full model's, runs both in time, recovers the interior DOFs from the coupled solve (back
expansion), compares the three methods, and walks through the matrices.

On the Qt-free template (#478 item 7): its state is `view_models/cms.py`'s `CmsTrial`, `v.reduce` works out what
every panel draws, and one function a panel there gives the panel its view; this module only binds the controls to
the state and the views to the widgets. The method and the tab are bound (`Bindings`); the cuts and the modes kept,
whose controls are rebuilt with the chain, the page keeps as it wants them, fitted to the chain when drawn, so
Defaults puts them back. Things to try come after the controls (#478 item 4). The Time response and Back expansion
tabs are live runs of their own (`cms_time.py`, `cms_recovery.py`).

Working on it: `tests/test_cms_view.py` checks the view model, `tests/test_gui_smoke.py` the page.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core import ChainSystem, ComponentMode, ModalResult, modal_analysis
from ..core.substructure import METHODS, CMSModel
from ..course.cms_matrices import matrices_html
from ..course.cms_trials import NOTES_HTML, PROBLEMS, TRIALS
from ..course.style import MAX_DOF, colors, current, paint, role, text_on
from ..view_models import cms as v
from ..view_models.cms import BasisView, CmsTrial, ConvergenceView, FrfView, SchematicView, ShapeView
from ..view_models.text import number as sig
from . import chain_page, coalesce, weak
from .animation import MASS_WIDTH, spring_path
from .axes import log_axes
from .bindings import Bindings
from .cms_recovery import BackExpansionView
from .cms_time import CMSTimeView
from .layouts import ColumnScroll, form_layout, wrapped
from .lesson import TrialBox
from .notes_view import NotesBrowser
from .theming import add_legend, mute, restyle_plot_item
from .view_tables import pen, set_headers, set_rows, setup_table

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "CmsTrial", "SubstructuringPage"]

INTERFACE_TIP = (
    "<p>Cut the chain at these masses: click a mass to add or remove a cut. Each interface becomes a boundary (master) "
    "DOF shared by the substructures on either side, A from the ground, then B, C, ... The tip, where the force acts, "
    "is always a boundary DOF too.</p>"
    "<p>With no cut the whole chain is one substructure and the tip is its only boundary DOF: "
    "the smallest model, and the largest error.</p>"
    "<p>More cuts make smaller substructures, each with fewer modes to keep, but every interface "
    "stays in the reduced model as a physical DOF.</p>"
)
METHOD_ITEMS = (
    "Craig–Bampton (fixed interface)",
    "Rubin (free interface)",
    "MacNeal (free interface, massless residual)",
)
DASH = QtCore.Qt.PenStyle.DashLine
DOT = QtCore.Qt.PenStyle.DotLine


def _plot(plot, curve: v.Curve, **extra):
    """A view's curve on `plot`: its pen, and its markers filled or outlined in its color."""
    color = role(curve.role)
    if curve.symbol:
        extra.update(symbol=curve.symbol, symbolSize=9 if curve.filled else 11)
        if curve.filled:
            extra.update(symbolBrush=color, symbolPen=None)
        else:
            extra.update(symbolBrush=None, symbolPen=pg.mkPen(color, width=2))
    return plot.plot(curve.x, curve.y, pen=pen(curve), name=curve.name or None, **extra)


class SubstructureSchematic(pg.PlotWidget):
    """The chain with the substructures banded and the boundary (master) DOFs outlined."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The substructures and their interfaces")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setFixedHeight(190)
        self._items: list = []

    def _add(self, item):
        self.addItem(item)
        self._items.append(item)
        return item

    def set_view(self, view: SchematicView) -> None:
        for item in self._items:
            self.removeItem(item)
        self._items = []
        n = view.n
        self._add(pg.PlotDataItem([0, 0], [-0.35, 0.35], pen=pg.mkPen(colors.structure, width=4)))
        for band in view.bands:
            rect = QtWidgets.QGraphicsRectItem(QtCore.QRectF(band.x0, band.y0, band.x1 - band.x0, band.y1 - band.y0))
            color = pg.mkColor(role(band.role))
            rect.setPen(pg.mkPen(color, width=1.5, style=DASH))
            color.setAlpha(45 if current().dark else 28)
            rect.setBrush(pg.mkBrush(color))
            rect.setZValue(-5)
            self._add(rect)
            label = pg.TextItem(band.label, color=role(band.role), anchor=(0.0, 1.0) if band.above else (1.0, 0.0))
            label.setPos(band.x0 if band.above else band.x1, band.y1 if band.above else band.y0)
            self._add(label)
        boundary = set(view.boundary)
        right_prev = 0.0
        for i in range(n):
            xc = i + 1.0
            spring = pg.mkPen(role(view.springs[i]), width=2)
            self._add(pg.PlotDataItem(*spring_path(right_prev, xc - MASS_WIDTH / 2, 0.0), pen=spring))
            right_prev = xc + MASS_WIDTH / 2
            master = i in boundary
            rect = QtWidgets.QGraphicsRectItem(QtCore.QRectF(xc - MASS_WIDTH / 2, -0.2, MASS_WIDTH, 0.4))
            rect.setBrush(pg.mkBrush(colors.mass[i]))
            rect.setPen(pg.mkPen(colors.structure, width=4 if master else 1))
            rect.setZValue(5)
            self._add(rect)
            name = pg.TextItem(f"m{i + 1}", color=text_on(colors.mass[i]), anchor=(0.5, 0.5))
            name.setPos(xc, 0)
            name.setZValue(6)
            self._add(name)
            if view.marks:
                color = pg.mkColor(colors.strong if master else colors.muted).name()
                text = pg.TextItem(html=f'<span style="color:{color}">{view.marks[i]}</span>', anchor=(0.5, 0.0))
                text.setPos(xc, -0.2)
                self._add(text)
        # The force at the tip.
        y = 0.28
        self._add(pg.PlotDataItem([n + MASS_WIDTH / 2, n + 0.6], [y, y], pen=pg.mkPen(colors.force, width=3)))
        self._add(pg.ArrowItem(pos=(n + 0.6, y), angle=180, headLen=12, tipAngle=40, brush=colors.force, pen=None))
        force = pg.TextItem("F", color=colors.force, anchor=(0.0, 0.5))
        force.setPos(n + 0.65, y)
        self._add(force)
        self.setRange(QtCore.QRectF(-0.4, -0.95, n + 1.4, 1.75), padding=0)


class ComponentTable(QtWidgets.QTableWidget):
    """Each substructure's own modes (boundary held or free) and the coupled mode each one becomes; clicking the
    selected row again clears it."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        setup_table(self, v.COMPONENT_HEADERS, v.component_tips(v.CB), selectable=True)
        self.setToolTip(
            "Click a row to draw this component mode over the coupled mode it becomes "
            "(Modes & FRF tab). Click it again to clear."
        )

    def mousePressEvent(self, event) -> None:
        index = self.indexAt(event.position().toPoint())
        if index.isValid() and self.selectionModel().isRowSelected(index.row()):
            self.clearSelection()
            return
        super().mousePressEvent(event)


class ComparisonPlots(pg.GraphicsLayoutWidget):
    """The mode picked (true and reduced, and a substructure's own mode over it) above the tip FRF."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.shape = self.addPlot(row=0, col=0)
        self.shape.setLabel("bottom", "Position along chain (0 = ground)")
        self.shape.setLabel("left", "Normalized amplitude")
        self.shape.showGrid(x=True, y=True, alpha=0.3)
        self.shape.setMouseEnabled(x=False, y=False)
        # Headroom above +1 for a one-row legend, so it never covers a shape.
        self.shape.setYRange(-1.15, 1.5, padding=0)
        self.shape.getAxis("left").setTicks([[(y, f"{sig(y, 6)}") for y in (-1, -0.5, 0, 0.5, 1)]])
        self.shape_legend = add_legend(self.shape, offset=(5, 2), colCount=3)
        self.frf = self.addPlot(row=1, col=0, axisItems=log_axes())
        self.frf.setLogMode(x=True, y=True)
        self.frf.setLabel("left", "|X / F|  [m/N]")
        self.frf.setLabel("bottom", "Frequency", units="Hz")
        self.frf.showGrid(x=True, y=True, alpha=0.3)
        self.frf_legend = add_legend(self.frf, offset=(-5, 5), colCount=2)
        self.ci.layout.setRowStretchFactor(0, 2)
        self.ci.layout.setRowStretchFactor(1, 3)
        self._shape_items: list = []
        self._frf_items: list = []
        self.apply_theme()

    def apply_theme(self) -> None:
        """The mode-shape legend's opaque background; the curves are drawn from their views."""
        self.shape_legend.setBrush(colors.legend_brush())

    def set_shape(self, view: ShapeView | None) -> None:
        for item in self._shape_items:
            self.shape.removeItem(item)
        self._shape_items = []
        self.shape_legend.clear()
        if view is None:
            self.shape.setTitle("")
            return
        for x in view.interfaces:
            line = pg.InfiniteLine(
                pos=x,
                angle=90,
                pen=pg.mkPen(colors.grey, width=1, style=DASH),
                label="interface",
                labelOpts={"position": 0.08, "color": colors.muted},
            )
            self.shape.addItem(line)
            self._shape_items.append(line)
        for curve in view.curves:
            self._shape_items.append(_plot(self.shape, curve))
        self.shape.setXRange(0, view.n, padding=0.05)
        self.shape.getAxis("bottom").setTicks([[(0, "ground")] + [(i, f"m{i}") for i in range(1, view.n + 1)]])
        self.shape.setTitle(view.title, size="10pt")

    def set_frf(self, view: FrfView) -> None:
        for item in self._frf_items:
            self.frf.removeItem(item)
        self._frf_items = []
        self.frf_legend.clear()
        for curve in view.curves:
            self._frf_items.append(self.frf.plot(curve.x, curve.y, pen=pen(curve), name=curve.name))
        for fr in view.lines:
            line = pg.InfiniteLine(pos=math.log10(fr), angle=90, pen=pg.mkPen(colors.grey, width=1, style=DOT))
            self.frf.addItem(line)
            self._frf_items.append(line)
        self.frf.setTitle(view.title, size="10pt")
        lo, hi = view.span
        self.frf.setXRange(math.log10(lo), math.log10(hi), padding=0)


class BasisPlots(QtWidgets.QWidget):
    """Every column of the global T drawn as a shape along the chain: the reduced model's basis.

    The plots are pooled and reused rather than rebuilt: destroying a PlotItem that has been in a GraphicsLayout can
    leave the scene pointing at freed C++ objects, which crashed the app after a few changes of N.
    """

    COLS = 2

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.header = wrapped()
        self.plots = pg.GraphicsLayoutWidget()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.plots, 1)
        self._slots: list[_BasisSlot] = []  # every plot ever made; the first `shown` are in the layout
        self.shown = 0

    def _slot(self, c: int) -> _BasisSlot:
        while len(self._slots) <= c:
            self._slots.append(_BasisSlot())
        return self._slots[c]

    def apply_theme(self) -> None:
        """The pooled plots, including those not in the layout now; the curves are drawn from their view."""
        for slot in self._slots:
            slot.apply_theme()

    def set_view(self, view: BasisView | None) -> None:
        # Take the plots out of the layout, but keep them (and so their C++ objects) alive.
        for slot in self._slots[: self.shown]:
            self.plots.ci.removeItem(slot.plot)
        self.shown = 0
        if view is None:
            self.header.setText("")
            return
        self.header.setText(paint(view.header))
        xs = np.arange(view.n + 1)
        ticks = [[(0, "gnd")] + [(i, f"m{i}") for i in range(1, view.n + 1)]]
        for c, column in enumerate(view.columns):
            slot = self._slot(c)
            p = slot.plot
            self.plots.addItem(p, row=c // self.COLS, col=c % self.COLS)
            p.setXRange(0, view.n, padding=0.05)
            p.getAxis("bottom").setTicks(ticks)
            p.setYRange(*column.y_range, padding=0)
            p.setTitle(column.title, size="9pt")
            slot.set_boundaries(view.boundary)
            color = role(column.role)
            slot.curve.setData(xs, column.y)
            slot.curve.setPen(pg.mkPen(color, width=2))
            slot.curve.setSymbolBrush(color)
        self.shown = len(view.columns)


class _BasisSlot:
    """One reusable basis plot: its curve and its boundary-mass lines."""

    def __init__(self) -> None:
        self.plot = p = pg.PlotItem()
        p.setMouseEnabled(x=False, y=False)
        p.hideButtons()
        p.showGrid(x=True, y=True, alpha=0.25)
        self.zero = pg.InfiniteLine(pos=0, angle=0)
        p.addItem(self.zero)
        self.lines: list[pg.InfiniteLine] = []
        self.curve = p.plot(symbol="o", symbolSize=7, symbolPen=None)
        self.apply_theme()

    def apply_theme(self) -> None:
        restyle_plot_item(self.plot)
        self.zero.setPen(pg.mkPen(colors.faint, width=1))
        for line in self.lines:
            line.setPen(pg.mkPen(colors.faint, width=1, style=DASH))

    def set_boundaries(self, boundary: tuple[float, ...]) -> None:
        while len(self.lines) < len(boundary):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(colors.faint, width=1, style=DASH))
            self.plot.addItem(line)
            self.lines.append(line)
        for i, line in enumerate(self.lines):
            line.setVisible(i < len(boundary))
            if i < len(boundary):
                line.setPos(boundary[i])


class MethodComparison(QtWidgets.QWidget):
    """The same cut reduced by all three methods: errors now, and how they converge."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.header = wrapped()
        self.table = setup_table(QtWidgets.QTableWidget(), v.METHODS_HEADERS, ("", "", *v.METHODS_TIPS))
        self.plot = pg.PlotWidget(axisItems=log_axes())
        self.plot.setLogMode(y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "Reduced-model coordinates (modes kept + boundary DOFs)")
        self.plot.setLabel("left", "|frequency error|  [%]")
        self.plot.setMouseEnabled(x=False, y=False)
        self.legend = add_legend(self.plot, offset=(-5, 5))
        self.note = wrapped(v.CONVERGENCE_NOTE, muted=True)
        self.note.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.table)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.note)
        self.methods: v.Methods | None = None

    @property
    def current(self) -> dict[str, CMSModel | None]:
        """Each method's model now, by its key (None: it has none)."""
        return dict(zip(METHODS, self.methods.current)) if self.methods is not None else {}

    def set_methods(self, methods: v.Methods) -> None:
        self.methods = methods
        set_rows(self.table, v.methods_rows(methods))
        self.header.setText(paint(v.methods_header(methods)))

    def set_view(self, view: ConvergenceView | None) -> None:
        """How the picked mode's error converges as each method keeps more modes."""
        self.plot.clear()
        self.legend.clear()
        self.note.setVisible(view is not None)
        if view is None:
            self.plot.setTitle("")
            return
        for curve in view.curves:
            _plot(self.plot, curve)
        for point in view.now:
            self.plot.plot(
                point.x,
                point.y,
                pen=None,
                symbol="o",
                symbolSize=15,
                symbolBrush=None,
                symbolPen=pg.mkPen(role(point.role), width=2),
            )
        if view.ticks:
            self.plot.getAxis("bottom").setTicks([[(n, str(n)) for n in view.ticks]])
        self.plot.setTitle(view.title, size="10pt")


class SubstructuringPage(QtWidgets.QWidget):
    """Controls, Things to try, schematic and tables on the left; plots, matrices and theory on the right."""

    dof_requested = QtCore.Signal(int)  # the user changed N here; the main window owns the system
    edit_parameters = QtCore.Signal()  # the user wants the Simulation page's parameter panel
    system_requested = QtCore.Signal(object)  # a trial's chain, for the Simulation page

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.system: ChainSystem | None = None
        self.full: ModalResult | None = None
        self.cms: v.Cms | None = None
        self._dirty = False
        self._interfaces_wanted: tuple[int, ...] = ()
        self._kept_wanted = [1] * len(v.SUB_NAMES)  # per substructure, kept across changes; fitted to the chain
        self._component: int | None = None  # the component mode drawn over the coupled one, if any

        # --- controls
        box = QtWidgets.QGroupBox("Component mode synthesis")
        form = form_layout(box)
        self.dof = chain_page.dof_box(self)
        form.addRow("Number of masses:", self.dof)
        self.method = QtWidgets.QComboBox()
        for key, text in zip(METHODS, METHOD_ITEMS):
            self.method.addItem(text, key)
        # sized to its longest item, the combo set the pane's minimum and left the tabs too little on macOS
        self.method.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.method.setMinimumContentsLength(22)
        self.method.setToolTip(
            "Craig–Bampton: modes of each substructure with its boundary held, plus static constraint "
            "modes.\nRubin: modes with the boundary free, plus the residual flexibility of the "
            "discarded modes (and their residual mass).\nMacNeal: as Rubin, but the residual "
            "flexibility has no mass, so the boundary DOFs carry no inertia.\n"
            "The Compare methods tab shows all three side by side."
        )
        form.addRow("Method:", self.method)
        cuts = QtWidgets.QWidget()
        cuts.setToolTip(INTERFACE_TIP)
        self.cut_row = QtWidgets.QHBoxLayout(cuts)
        self.cut_row.setContentsMargins(0, 0, 0, 0)
        self.cut_row.setSpacing(3)
        self.cut_buttons: list[QtWidgets.QPushButton] = []
        cuts_label = QtWidgets.QLabel("Interfaces at:")
        cuts_label.setToolTip(INTERFACE_TIP)
        form.addRow(cuts_label, cuts)
        # One "Modes kept in X" row per substructure, rebuilt when their number changes.
        kept_box = QtWidgets.QWidget()
        self.kept_form = form_layout(kept_box)
        self.kept_form.setContentsMargins(0, 0, 0, 0)
        form.addRow(kept_box)
        self.kept: list[QtWidgets.QSpinBox] = []
        self.kept_info: list[QtWidgets.QLabel] = []
        self.kept_labels: list[QtWidgets.QLabel] = []
        self._build_kept_rows(2)
        presets = QtWidgets.QHBoxLayout()
        self.guyan_button = guyan = QtWidgets.QPushButton()
        guyan.clicked.connect(weak.slot(self, lambda self: self._set_all_kept(0)))
        self.exact_button = exact = QtWidgets.QPushButton()
        exact.clicked.connect(weak.slot(self, lambda self: self._set_all_kept(MAX_DOF)))
        presets.addWidget(guyan)
        presets.addWidget(exact)
        form.addRow(presets)
        link = chain_page.edit_link(
            self, "Masses, springs and dampers are edited on the <a href='#sim'>Simulation page</a>."
        )
        form.addRow(link)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each loads the 8-mass chain into the Simulation page and sets the cut, the "
            "modes kept and the method to show one idea from the Theory tab.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)

        self.schematic = SubstructureSchematic()
        self.table = setup_table(QtWidgets.QTableWidget(), *v.comparison_headers(v.CB), selectable=True)
        self.component_title = wrapped()
        self.component_table = ComponentTable()
        self.component_note = wrapped(muted=True)
        self.table.itemSelectionChanged.connect(self._on_row)
        self.component_table.itemSelectionChanged.connect(self._on_component_row)
        self.summary = wrapped()
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(box)
        lv.addWidget(self.trials)
        lv.addWidget(self.schematic)
        lv.addWidget(self.summary)
        lv.addWidget(self.table)
        lv.addSpacing(8)
        lv.addWidget(self.component_title)
        lv.addWidget(self.component_table)
        lv.addWidget(self.component_note)
        lv.addStretch(1)
        left_scroll = ColumnScroll(left)

        # --- right: plots, matrices, theory
        self.plots = ComparisonPlots()
        self.matrices = QtWidgets.QTextBrowser()
        self.theory = NotesBrowser()
        self.theory.setHtml(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.basis = BasisPlots()
        self.compare = MethodComparison()
        self.time = CMSTimeView()
        self.recovery = BackExpansionView()
        self.tabs.addTab(self.plots, "Modes && FRF")
        self.tabs.addTab(self.time, "Time response")
        self.tabs.addTab(self.recovery, "Back expansion")
        self.tabs.addTab(self.compare, "Compare methods")
        self.tabs.addTab(self.basis, "Basis (T)")
        self.tabs.addTab(self.matrices, "Matrices (step by step)")
        self.tabs.addTab(self.theory, "Theory")

        self.bindings = b = Bindings(CmsTrial, self)
        b.bind("method", self.method, choices=METHODS)
        b.bind("tab", self.tabs)
        b.changed.connect(self._on_changed)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.tabs)
        splitter.setSizes([600, 1100])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self._apply_method()
        self.apply_theme()

    def apply_theme(self) -> None:
        """Recolor the labels now; everything drawn from the model is redrawn when the page shows."""
        self.plots.apply_theme()
        self.basis.apply_theme()
        self.time.apply_theme()
        self.recovery.apply_theme()
        scroll = self.theory.verticalScrollBar().value()
        self.theory.setHtml(NOTES_HTML)  # its links, in the new link color
        self.theory.verticalScrollBar().setValue(scroll)
        if self.system is not None:
            self._dirty = True
            if self.isVisible():
                self.refresh()

    # ------------------------------------------------------------ what it shows
    @property
    def method_key(self) -> str:
        return self.method.currentData()

    @property
    def model(self) -> CMSModel | None:
        """The reduced model shown, if the chain could be reduced."""
        return self.cms.model if self.cms is not None else None

    @property
    def comparisons(self) -> tuple:
        return self.cms.comparisons if self.cms is not None else ()

    @property
    def components(self) -> tuple[ComponentMode, ...]:
        return self.cms.components if self.cms is not None else ()

    @property
    def component(self) -> ComponentMode | None:
        """The component mode drawn over the coupled one, if any."""
        if self._component is None or not 0 <= self._component < len(self.components):
            return None
        return self.components[self._component]

    @property
    def interfaces(self) -> list[int]:
        """The interface masses (0-based), in order along the chain."""
        return [i for i, b in enumerate(self.cut_buttons) if b.isChecked()]

    def set_interfaces(self, interfaces: list[int]) -> None:
        """Cut the chain at these masses (0-based, each below the tip; none = one substructure)."""
        if self.system is not None and not all(0 <= i < self.system.n - 1 for i in interfaces):
            raise ValueError("each interface must be between the first and the last mass")
        self._interfaces_wanted = tuple(sorted(set(interfaces)))
        self.refresh()

    def _apply_method(self) -> None:
        """The presets' texts and the tables' headers, for the method."""
        method = self.method_key
        text = v.method_text(method)
        self.guyan_button.setText(text.fewest)
        self.guyan_button.setToolTip(text.fewest_tip)
        self.exact_button.setText(text.most)
        self.exact_button.setToolTip(text.most_tip)
        self.component_title.setText(text.components_title)
        set_headers(self.table, *v.comparison_headers(method))
        set_headers(self.component_table, v.COMPONENT_HEADERS, v.component_tips(method))

    def _build_kept_rows(self, count: int) -> None:
        if count == len(self.kept):
            return
        while self.kept_form.rowCount():
            self.kept_form.removeRow(0)  # deletes the row's widgets
        self.kept, self.kept_info, self.kept_labels = [], [], []
        for s in range(count):
            row = QtWidgets.QHBoxLayout()
            spin = QtWidgets.QSpinBox()
            spin.valueChanged.connect(weak.slot(self, lambda self, value, s=s: self._on_kept(s, value)))
            info = QtWidgets.QLabel()
            mute(info)
            row.addWidget(spin)
            row.addWidget(info, 1)
            label = QtWidgets.QLabel()
            label.setBuddy(spin)  # its name for a screen reader (the field is the row)
            self.kept_form.addRow(label, row)
            self.kept.append(spin)
            self.kept_info.append(info)
            self.kept_labels.append(label)

    def _build_cut_buttons(self, n: int) -> None:
        """One toggle per mass that can be an interface (all but the tip)."""
        for b in self.cut_buttons:
            self.cut_row.removeWidget(b)
            b.deleteLater()
        self.cut_buttons = []
        for i in range(n - 1):
            b = QtWidgets.QPushButton(f"m{i + 1}")
            b.setCheckable(True)
            b.setMinimumWidth(10)
            b.setToolTip(INTERFACE_TIP)
            b.toggled.connect(weak.slot(self, lambda self, on, i=i: self._on_cut(i, on)))
            self.cut_row.addWidget(b, 1)
            self.cut_buttons.append(b)

    def _sync_controls(self, c: v.Cms) -> None:
        """The cut buttons and the kept boxes fitted to the chain, as the model has them, quietly."""
        n = c.system.n
        if len(self.cut_buttons) != n - 1:
            self._build_cut_buttons(n)
        for i, b in enumerate(self.cut_buttons):
            on = i in c.interfaces
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
            # A cut reads as such in any theme: scissors and bold, not only the button's pressed shade.
            b.setText(f"✂ m{i + 1}" if on else f"m{i + 1}")
            font = b.font()
            font.setBold(on)
            b.setFont(font)
        rows = v.kept_rows(c)
        self._build_kept_rows(len(rows))
        for spin, label, info, row in zip(self.kept, self.kept_labels, self.kept_info, rows):
            spin.blockSignals(True)
            spin.setRange(row.lo, row.hi)
            spin.setValue(row.value)
            spin.setSuffix(f" of {row.hi}")
            spin.setEnabled(row.hi > row.lo)
            spin.setToolTip(row.tip)
            spin.blockSignals(False)
            label.setText(paint(row.label))
            info.setText(row.info)

    # ------------------------------------------------------------ the state
    def load_trial(self, index: int) -> None:
        """TRIALS[index]: its chain (through the Simulation page), cut, modes kept, method and tab, then its row of
        the table and its force."""
        trial = TRIALS[index]
        self.apply_trial(trial)
        self.refresh()
        self._finish_trial(trial)

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(CmsTrial("", "", **setup))

    def apply_trial(self, trial: CmsTrial) -> None:
        """A state: its chain (through the Simulation page), then how it's cut and reduced and what shows. Worked
        out now only if the page shows."""
        self.trials.show_note(trial.note)
        self.bindings.write(trial)  # quietly: worked out and drawn once, below
        self._apply_method()
        self._kept_wanted = trial.kept_in(len(v.SUB_NAMES))
        self._component = None
        chain_page.hand_over(self, trial.system())
        self._interfaces_wanted = tuple(trial.interfaces)  # after the chain: a new N clears them
        self._dirty = True
        if self.isVisible():
            self.refresh()

    @coalesce.coalesced
    def _finish_trial(self, trial: CmsTrial) -> None:
        """A trial's mode row and force, on the model `refresh` made: in a trial's batch it waits for that refresh,
        as it's asked for after it."""
        if trial.mode:
            self.table.selectRow(trial.mode - 1)
        if trial.force is None:
            return
        view = self.recovery if trial.tab == v.TAB_RECOVERY else self.time
        view.reset()
        view.kind.setCurrentIndex(view.kind.findData(trial.force))
        if trial.tune and self.full is not None:
            view.freq.setValue(self.full.modes[trial.tune - 1].omega_n / (2 * np.pi))
        if view is self.recovery:
            self.recovery.select(1, 1)  # m2 and k2
        view.button.click()

    def state(self) -> CmsTrial:
        """The chain and how it's cut and reduced, as the page's state (the cuts and modes fitted to the chain)."""
        s = self.system
        wanted = CmsTrial("", "", interfaces=self._interfaces_wanted, kept=tuple(self._kept_wanted))
        if s is None:
            return self.bindings.read(replace(wanted, masses=(), springs=(), dampers=()))
        state = self.bindings.read(replace(wanted, **v.elements(s)))
        interfaces, _, kept = v.fit(state, s)
        return replace(state, interfaces=interfaces, kept=kept)

    def practice_state(self) -> CmsTrial:
        """The page's state: what a practice spec checks."""
        return self.state()

    # ------------------------------------------------------------ inputs
    def set_system(self, system: ChainSystem, full: ModalResult | None = None) -> None:
        """New chain parameters. Recomputed now if visible, else when the page is shown."""
        if self.system is not None and system.n != self.system.n:
            self._interfaces_wanted = ()  # a new N starts again from one substructure
        self.system = system
        self.full = full
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def _on_changed(self, field: str) -> None:
        """A bound control changed: a new method reduces again; the tab only shows."""
        if field == "method":
            self._apply_method()
            self.refresh()

    def _on_cut(self, i: int, on: bool) -> None:
        self._interfaces_wanted = tuple(sorted(set(self._interfaces_wanted) ^ {i}))
        self.refresh()

    def _on_kept(self, s: int, value: int) -> None:
        self._kept_wanted[s] = value
        self.refresh()

    def _set_all_kept(self, value: int) -> None:
        self._kept_wanted = [value] * len(v.SUB_NAMES)
        self.refresh()

    def _on_component_row(self) -> None:
        rows = self.component_table.selectionModel().selectedRows()
        if not rows or not self.components:
            self._component = None
            self._draw_mode()
            return
        self._component = rows[0].row()
        comp = self.components[self._component]
        self.table.selectRow(comp.closest - 1)  # shows the coupled mode, which keeps the overlay
        self._draw_mode()
        self.tabs.setCurrentWidget(self.plots)

    @coalesce.coalesced
    def _on_row(self) -> None:
        comp = self.component
        if comp is not None and self.table.currentRow() != comp.closest - 1:
            self.component_table.clearSelection()  # a different coupled mode: drop the overlay
            self._component = None
        self._draw_mode()

    def _draw_mode(self) -> None:
        """The mode picked in the table, on the Modes & FRF and Compare methods tabs."""
        if self.cms is None:
            return
        r = self.table.currentRow()
        self.plots.set_shape(v.shape_view(self.cms, r, self._component))
        if self.compare.methods is not None:
            self.compare.set_view(v.convergence_view(self.compare.methods, r))

    # ----------------------------------------------------------- compute
    @coalesce.coalesced
    def refresh(self) -> None:
        if self.system is None:
            return
        self._dirty = False
        system = self.system
        chain_page.show_count(self.dof, system.n)
        full = self.full if self.full is not None else modal_analysis(system)
        self.full = full
        self.cms = c = v.reduce(self.state(), full, system)
        self._sync_controls(c)
        self.schematic.set_view(v.schematic_view(c))
        self.summary.setText(paint(v.summary(c)))
        selected = self.table.currentRow() if self.table.selectedItems() else 0
        set_rows(self.table, v.comparison_rows(c))
        self.component_table.clearSelection()
        self._component = None
        set_rows(self.component_table, v.component_rows(c))
        self.component_note.setText(v.component_note(c))
        self.compare.set_methods(v.methods(c))
        self.plots.set_frf(v.frf_view(c))
        self.basis.set_view(v.basis_view(c))
        model = c.model
        if model is None:
            self.plots.set_shape(None)
            methods = self.compare.methods
            assert methods is not None, "set above"
            self.compare.set_view(v.convergence_view(methods, 0))  # the other methods may still work
            self.time.set_model(None, full, c.reason)
            self.recovery.set_model(None, full, c.reason)
            self.matrices.setHtml(f"<p>{c.reason}</p>")
            return
        self.table.blockSignals(True)
        self.table.selectRow(min(selected, len(c.comparisons) - 1))
        self.table.blockSignals(False)
        self._draw_mode()
        self.time.set_model(model, full)
        self.recovery.set_model(model, full)
        scroll = self.matrices.verticalScrollBar().value()
        self.matrices.setHtml(matrices_html(model, full))
        self.matrices.verticalScrollBar().setValue(scroll)
