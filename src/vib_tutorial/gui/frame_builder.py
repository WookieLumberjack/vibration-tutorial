"""Frame builder page (#478 Phase 4, live): build a plane frame or truss on a grid, watch its matrices assemble, and
handle it as it runs: pluck a node, tap it, shake it, change it.

Left: Things to try, the challenges, the selected item's properties (a node's position, support, point mass and
torsion spring; a member's kind, material and section; a spring's or damper's value), the model (consistent or
lumped mass, Euler–Bernoulli or Timoshenko beams, Rayleigh damping, the grid), the shaker and what to show. Center:
the tools, the canvas (the Hand plucks and taps; the others build: click to place nodes, click two nodes to join
them, drag a node to move it), the run's controls, and the modes' table (a click sets the frame swinging in that
mode). Right: the Assembly tab (the global matrix, the picked element's share tinted, its own matrices and T under
it), the Response tab (the receptance from the shaker, its frequency dragged on it, and the plotted DOF's trace), the
Formulations tab (the undamped modes beside the state space's), and the Theory.

The frame runs live (`view_models/live_frame.py`): a change of values carries the motion on; a node, member or
support added or removed stops it at rest (the run pauses). What each panel shows is `view_models/frame_builder.py`'s
(no Qt); the state is its `FrameState`, its trials and problems `frame_builder_trials.py`'s (re-exported here, where
the practice window and the Theory tab look for them), the notes there too (Qt-free). The canvas is
`frame_builder_canvas.py`'s `FrameCanvas`. `matrix_html` stays here: the Rotor builder's Assembly tab draws its
matrices with it too.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.frame import (
    MATERIALS,
    MAX_NODES,
    SHAPES,
    SUPPORTS,
    THEORIES,
    Element,
    Frame,
    Kind,
    Node,
    Section,
    Shape,
)
from ..core.practice import number
from ..core.undo import UndoStack
from ..course.frame_builder_trials import NOTES_HTML as NOTES_HTML
from ..course.frame_builder_trials import PROBLEMS as PROBLEMS
from ..course.frame_builder_trials import TRIALS as TRIALS
from ..course.style import colors, paint, rgb
from ..view_models import frame_builder as view
from ..view_models.frame_builder import (
    COLORS,
    MATRICES,
    TAB_ASSEMBLY,
    TAB_FORMULATIONS,
    TAB_RESPONSE,
    TABS,
    Block,
    Display,
    FrameState,
    Start,
)
from ..view_models.live_frame import pace
from ..view_models.text import number as sig
from . import coalesce, weak
from .bindings import Bindings
from .challenge import ChallengeBox
from .drag import DragLine
from .frame_builder_canvas import TOOL_HINTS, TOOLS, FrameCanvas, Tool
from .frame_loop import FrameLoop
from .layouts import FitColumns, FlowLayout, group
from .lesson import Form, TrialBox, column, combo, note_label, plot, readout_label, set_quietly, theory, three_panes
from .live_label import LiveLabel
from .live_parts import run_row
from .theming import add_legend, mute
from .transport import Transport

__all__ = [
    "NOTES_HTML",
    "PROBLEMS",
    "SUPPORTS",
    "TAB_ASSEMBLY",
    "TAB_FORMULATIONS",
    "TAB_RESPONSE",
    "TOOLS",
    "TRIALS",
    "FramePage",
    "Tool",
    "matrix_html",
]

GRIDS = (0.05, 0.1, 0.125, 0.25, 0.5, 1.0)  # m
DOF_CHOICES = ("u, along x", "v, along y", "θ, a turn")
PLAYED_AFTER = 2.0  # s of run after the reader's first handling: predictions on
FREQ_BOUNDS = (0.01, 1e5)  # Hz


TIPS = {
    "x": "<p>The node's position, x across.</p>",
    "y": "<p>The node's position, y up.</p>",
    "support": "<p>Which of the node's DOFs (u, v, θ) a support holds: pinned holds u and v, a roller one of them, "
    "clamped all three, guided one translation and the turn.</p>",
    "point_mass": "<p>A point mass at the node (0: none). It adds m to its u and v on M's diagonal.</p>",
    "point_inertia": "<p>The point mass's rotary inertia J about the node, on its θ.</p>",
    "torsion": "<p>A torsion spring from the node's turn to the ground (0: none), on its θ in K.</p>",
    "torsion_c": "<p>A torsion damper from the node's turn to the ground (0: none), on its θ in C.</p>",
    "kind": "<p>A beam bends and stretches (three DOFs a node); a bar only stretches: its ends are pinned.</p>",
    "material": "<p>Steel (210 GPa, 7850 kg/m³), aluminum (70 GPa, 2700) or titanium (114 GPa, 4430).</p>",
    "shape": "<p>The section: a rectangle, or a round tube (solid when its wall is half its diameter).</p>",
    "depth": "<p>The section's depth in the frame's plane (a tube's outer diameter): I grows as its cube.</p>",
    "width": "<p>The rectangle's width, out of the plane.</p>",
    "wall": "<p>The tube's wall thickness.</p>",
    "divide": "<p>Cut the member into this many equal members, adding nodes between (the run stops: its DOFs "
    "change).</p>",
    "value": "<p>The spring's stiffness or the damper's coefficient.</p>",
    "lumped": "<p>Consistent mass comes from the same shape functions as the stiffness (Rayleigh–Ritz: the "
    "frequencies are upper bounds); lumped puts half each member's mass at each end.</p>",
    "theory": "<p>Euler–Bernoulli beams bend only; Timoshenko's also shear, and their sections' turning has "
    "inertia, which matters for deep beams and high modes.</p>",
    "grid": "<p>The spacing new nodes snap to.</p>",
    "matrix": "<p>The matrix the Assembly tab shows.</p>",
    "free_only": "<p>List only the free DOFs: the matrix the eigenproblem solves.</p>",
    "color": "<p>Shade each member by its axial force (tension and compression in two colors) or its bending "
    "moment, from its stiffness and its ends' moves, as it runs: the darker, the nearer the largest since the "
    "last pluck, tap or change.</p>",
    "zeta": "<p>Rayleigh damping C = αM + βK, with this ζ at the first two modes (between them it's less, "
    "beyond them more). It's proportional: on its own it leaves the modes real. The dampers come on top.</p>",
    "shake": "<p>A shaker on one DOF of a node, F sin 2πft: the arrow on the canvas. Its frequency is the line on "
    "the Response tab; drag it there.</p>",
    "drive_at": "<p>The node and the DOF the shaker drives (a moment on a turn).</p>",
    "force": "<p>The shaker's force amplitude: N, N·m on a turn.</p>",
    "freq": "<p>The shaker's frequency.</p>",
    "out_at": "<p>The node and the DOF the Response tab plots (the square on the canvas).</p>",
}
TABLE_TIP = (
    "<p>The modes: each one's frequency and how its strain energy splits between the members' stretching, their "
    "bending (and shear), and the springs. Click a row to set the frame swinging in that mode.</p>"
)
FORMS_TIP = (
    "<p>Each undamped mode (its f and the conventional ζ = φᵀCφ/2ω) beside the state space's mode that pairs "
    "with it (|λ|/2π and −Re λ/|λ|), and how complex that is: MPC 1 for a real mode. Click a row to set the frame "
    "swinging in that damped mode.</p>"
)
ASSEMBLY_TIP = (
    "<p>The global matrix over every DOF: tinted, the picked element's share Tᵀk'T; grayed and struck out, the "
    "DOFs a support holds or no element touches. A dot is an exact zero. Under it, the picked element's own "
    "matrices.</p>"
)


# ------------------------------------------------------------------ the matrices as tables
def _blend(a: str, b: str, t: float) -> str:
    """Color a mixed with t of color b, as #rrggbb (rich text has no alpha)."""
    ra, rb = rgb(a), rgb(b)
    return "#" + "".join(f"{round((1 - t) * x + t * y):02x}" for x, y in zip(ra, rb))


def _scale(A: np.ndarray) -> int:
    top = float(np.abs(A).max()) if A.size else 0.0
    return math.floor(math.log10(top)) if top > 0 else 0


def _entry(v: float, scale: int, top: float) -> str:
    if v == 0 or abs(v) < 1e-12 * top:
        return "·"
    return f"{sig(v / 10.0**scale)}".replace("-", "−")


def _power(scale: int) -> str:
    return "" if scale == 0 else f"×10<sup>{scale}</sup>".replace("-", "−")


def matrix_html(
    A: np.ndarray,
    rows: list[str] | tuple[str, ...],
    cols: list[str] | tuple[str, ...],
    tint: np.ndarray | None = None,
    struck_rows: np.ndarray | None = None,
    struck_cols: np.ndarray | None = None,
    title: str = "",
) -> str:
    """A matrix as a rich-text table, its common power of ten in the corner; `tint` (bool, A's shape) tints
    cells, struck rows and columns are grayed and struck out."""
    scale = _scale(A)
    top = float(np.abs(A).max()) if A.size else 0.0
    lit, dim = _blend(colors.background, colors.force, 0.22), _blend(colors.background, colors.grey, 0.18)
    sr = struck_rows if struck_rows is not None else np.zeros(len(rows), dtype=bool)
    sc = struck_cols if struck_cols is not None else np.zeros(len(cols), dtype=bool)

    def head(text: str, struck: bool) -> str:
        if struck:
            return f"<th style='color:{colors.grey}; white-space:nowrap'><s>{text}</s></th>"
        return f"<th style='white-space:nowrap'>{text}</th>"

    out = [
        "<table border='1' cellspacing='0' cellpadding='2' style='border-color:" + colors.cell_border + "'>",
        f"<tr><th>{title} {_power(scale)}</th>" + "".join(head(c, bool(s)) for c, s in zip(cols, sc)) + "</tr>",
    ]
    for r, label in enumerate(rows):
        cells = []
        for c in range(len(cols)):
            text = _entry(float(A[r, c]), scale, top)
            struck = bool(sr[r] or sc[c])
            style = f" style='color:{colors.grey}; white-space:nowrap'" if struck or text == "·" else ""
            if struck and text != "·":
                text = f"<s>{text}</s>"
            bg = f" bgcolor='{lit}'" if tint is not None and tint[r, c] else f" bgcolor='{dim}'" if struck else ""
            nowrap = "" if style else " style='white-space:nowrap'"
            cells.append(f"<td align='right'{nowrap}{bg}{style}>{text}</td>")
        out.append("<tr>" + head(label, bool(sr[r])) + "".join(cells) + "</tr>")
    out.append("</table>")
    return "".join(out)


def blocks_html(blocks: tuple[Block, ...]) -> str:
    """The view model's blocks typeset: paragraphs as they are, matrices as tables."""
    out = []
    for b in blocks:
        if b.matrix is None:
            out.append(b.text)
        else:
            out.append(matrix_html(b.matrix, b.rows, b.cols, b.tint, b.struck_rows, b.struck_cols, title=b.title))
    return "".join(out)


# ------------------------------------------------------------------ the page
class Properties(QtWidgets.QGroupBox):
    """The selected item's settings: a node's, a member's or a spring's (or nothing). One shows at a time."""

    def __init__(self) -> None:
        super().__init__("Selected")
        v = QtWidgets.QVBoxLayout(self)
        self.empty = note_label("Nothing picked: pick the Select tool and click a node or an element.")
        v.addWidget(self.empty)

        self.node = Form("")
        self.node.setFlat(True)
        n = self.node
        self.node_x = n.number("x:", -100.0, 100.0, 0.0, 3, " m", TIPS["x"])
        self.node_y = n.number("y:", -100.0, 100.0, 0.0, 3, " m", TIPS["y"])
        self.support = combo([s.value for s in SUPPORTS], TIPS["support"])
        n.add("Support:", self.support, TIPS["support"])
        self.mass = n.number("Point mass m:", 0.0, 1e6, 0.0, 3, " kg", TIPS["point_mass"])
        self.inertia = n.number("…its J:", 0.0, 1e5, 0.0, 4, " kg·m²", TIPS["point_inertia"])
        self.torsion = n.number("Torsion spring:", 0.0, 1e9, 0.0, 3, " kN·m/rad", TIPS["torsion"])
        self.torsion_c = n.number("Torsion damper:", 0.0, 1e9, 0.0, 3, " N·m·s/rad", TIPS["torsion_c"])
        v.addWidget(self.node)

        self.member = Form("")
        self.member.setFlat(True)
        m = self.member
        self.kind = combo([Kind.BEAM.value, Kind.BAR.value], TIPS["kind"])
        m.add("Kind:", self.kind, TIPS["kind"])
        self.material = combo([x.name for x in MATERIALS], TIPS["material"])
        m.add("Material:", self.material, TIPS["material"])
        self.shape = combo([s.value for s in SHAPES], TIPS["shape"])
        m.add("Section:", self.shape, TIPS["shape"])
        self.section_depth = m.number("Depth (in plane):", 0.1, 5000.0, 50.0, 1, " mm", TIPS["depth"])
        self.section_width = m.number("Width:", 0.1, 5000.0, 50.0, 1, " mm", TIPS["width"])
        self.wall = m.number("Wall:", 0.1, 2500.0, 25.0, 1, " mm", TIPS["wall"])
        self.member_info = note_label()
        m.row(self.member_info)
        self.parts = QtWidgets.QSpinBox()
        self.parts.setAccessibleName("Divide into parts")
        self.parts.setRange(2, 16)
        self.parts.setValue(2)
        self.divide = QtWidgets.QPushButton("Divide")
        self.divide.setToolTip(TIPS["divide"])
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Into:"))
        row.addWidget(self.parts)
        row.addWidget(self.divide, 1)
        m.row(row)
        v.addWidget(self.member)

        self.link = Form("")
        self.link.setFlat(True)
        self.value = self.link.number("Stiffness k:", 0.0, 1e12, 100.0, 3, " kN/m", TIPS["value"])
        self.link_info = note_label()
        self.link.row(self.link_info)
        v.addWidget(self.link)

        self.remove = QtWidgets.QPushButton("Delete")
        self.remove.setToolTip("<p>Remove the picked item (a node takes its elements with it). Del does it too.</p>")
        v.addWidget(self.remove)
        self.show_form(self.empty)

    def show_form(self, form: QtWidgets.QWidget) -> None:
        for w in (self.empty, self.node, self.member, self.link):
            w.setVisible(w is form)

    def current(self) -> QtWidgets.QWidget:
        return next(w for w in (self.empty, self.node, self.member, self.link) if not w.isHidden())


def _dof_boxes(form: Form, label: str, tip: str) -> tuple[QtWidgets.QSpinBox, QtWidgets.QComboBox]:
    node = QtWidgets.QSpinBox()
    node.setRange(1, MAX_NODES)
    node.setKeyboardTracking(False)
    dof = combo(DOF_CHOICES, tip)
    row = QtWidgets.QHBoxLayout()
    row.addWidget(node)
    row.addWidget(dof, 1)
    holder = QtWidgets.QWidget()
    holder.setLayout(row)
    row.setContentsMargins(0, 0, 0, 0)
    form.add(label, holder, tip)
    return node, dof


def _table(columns: list[str], tip: str) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(columns))
    t.setToolTip(tip)
    t.setHorizontalHeaderLabels(columns)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    FitColumns(t)
    return t


def _fill(table: QtWidgets.QTableWidget, rows, selected: int) -> None:
    table.blockSignals(True)
    table.setRowCount(len(rows))
    for i, texts in enumerate(rows):
        for col, text in enumerate(texts):
            item = QtWidgets.QTableWidgetItem(text)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            table.setItem(i, col, item)
    if rows:
        table.selectRow(min(selected, len(rows) - 1))
    table.blockSignals(False)


class FramePage(QtWidgets.QWidget):
    """Controls on the left, the canvas and its modes in the center, the matrices on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = FrameState("", "")
        self.live = view.live(self.state)
        self.display = Display()
        self.running = False
        self._handled = False
        self._played = 0.0
        self._grab_gain = 1.0
        self.edits: UndoStack[Frame] = UndoStack()  # the frames before, for Undo and Redo
        self.bindings = Bindings(FrameState, self)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Frames to come back to, each showing one idea from the Theory tab; then they're yours to change. "
            "Once you've handled the frame, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        self.props = Properties()
        p = self.props
        for box in (p.node_x, p.node_y, p.mass, p.inertia, p.torsion, p.torsion_c):
            box.editingFinished.connect(self._on_node_box)
        p.support.currentIndexChanged.connect(self._on_node_box)
        for box in (p.section_depth, p.section_width, p.wall):
            box.editingFinished.connect(self._on_member_box)
        for choice in (p.kind, p.material, p.shape):
            choice.currentIndexChanged.connect(self._on_member_box)
        p.value.editingFinished.connect(self._on_link_box)
        p.divide.clicked.connect(self._on_divide)
        p.remove.clicked.connect(weak.slot(self, lambda self: self.canvas.delete_selected()))

        model = Form("Model")
        self.lumped = combo(["Consistent", "Lumped"], TIPS["lumped"])
        model.add("Mass:", self.lumped, TIPS["lumped"])
        self.theory = combo([t.value for t in THEORIES], TIPS["theory"])
        model.add("Beams:", self.theory, TIPS["theory"])
        self.zeta = model.number("Damping ζ:", 0.0, 50.0, 0.0, 2, " %", TIPS["zeta"])
        self.grid = combo([f"{sig(g, 6)} m" for g in GRIDS], TIPS["grid"])
        model.add("Grid:", self.grid, TIPS["grid"])
        self.lumped.currentIndexChanged.connect(self._on_model)
        self.theory.currentIndexChanged.connect(self._on_model)
        self.zeta.valueChanged.connect(self._on_model)
        self.grid.currentIndexChanged.connect(self._on_grid)

        shaker = Form("Shaker")
        self.shake = QtWidgets.QCheckBox("Shake the frame")
        self.shake.setToolTip(TIPS["shake"])
        shaker.row(self.shake)
        self.drive_node, self.drive_dof = _dof_boxes(shaker, "At node:", TIPS["drive_at"])
        self.force = shaker.number("Force F:", -1e7, 1e7, 100.0, 3, " N", TIPS["force"])
        self.freq = shaker.number("Frequency f:", *FREQ_BOUNDS, 10.0, 3, " Hz", TIPS["freq"])
        self.out_node, self.out_dof = _dof_boxes(shaker, "Plot at:", TIPS["out_at"])
        for choice in (self.drive_dof, self.out_dof):
            choice.currentIndexChanged.connect(self._on_places)
        for spin in (self.drive_node, self.out_node):
            spin.valueChanged.connect(self._on_places)

        show = Form("Show")
        self.matrix = combo([m.value for m in MATRICES], TIPS["matrix"])
        show.add("Matrix:", self.matrix, TIPS["matrix"])
        self.free_only = QtWidgets.QCheckBox("Free DOFs only")
        self.free_only.setToolTip(TIPS["free_only"])
        show.row(self.free_only)
        self.color = combo([c.value for c in COLORS], TIPS["color"])
        show.add("Shade by:", self.color, TIPS["color"])

        # --- center: the tools, the canvas, the run, the modes
        self.canvas: FrameCanvas = FrameCanvas()
        self.canvas.edited.connect(self._on_edit)
        self.canvas.selected.connect(self._on_selected)
        self.canvas.grabbed.connect(self._on_grabbed)
        self.canvas.pulled.connect(self._on_pulled)
        self.canvas.released.connect(self._on_released)
        self.canvas.tapped.connect(self._on_tapped)
        tools = QtWidgets.QWidget()
        flow = FlowLayout(tools)
        flow.setContentsMargins(0, 0, 0, 0)
        self.tool_buttons = QtWidgets.QButtonGroup(self)
        for k, tool in enumerate(TOOLS):
            b = QtWidgets.QToolButton()
            b.setText(tool.value)
            b.setCheckable(True)
            b.setToolTip(f"<p>{TOOL_HINTS[tool]}</p>")
            self.tool_buttons.addButton(b, k)
            flow.add(b)
        self.tool_buttons.button(0).setChecked(True)
        self.tool_buttons.idClicked.connect(self._on_tool)
        self.support_kind = combo([s.value for s in SUPPORTS[1:]], TIPS["support"])
        self.support_kind.currentIndexChanged.connect(self._on_support_kind)
        self.undo_button = QtWidgets.QToolButton()
        self.undo_button.setText("Undo")
        self.undo_button.setToolTip("<p>Undo the last change (Ctrl+Z).</p>")
        self.redo_button = QtWidgets.QToolButton()
        self.redo_button.setText("Redo")
        self.redo_button.setToolTip("<p>Redo it (Ctrl+Shift+Z).</p>")
        self.clear_button = QtWidgets.QToolButton()
        self.clear_button.setText("Clear")
        self.clear_button.setToolTip("<p>Start again from an empty grid (Undo brings it back).</p>")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.clear_button.clicked.connect(self.clear)
        flow.add(group(self.support_kind), self.undo_button, self.redo_button, self.clear_button)
        for keys, slot in (("Ctrl+Z", self.undo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Y", self.redo)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
        self.hint = note_label(TOOL_HINTS[Tool.HAND])
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to t = 0 at rest.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.live_text = LiveLabel(wrap=True)
        self.live_text.setMinimumHeight(2 * self.live_text.fontMetrics().lineSpacing())

        self.table = _table(["Mode", "f (Hz)", "Axial", "Bending", "Springs"], TABLE_TIP)
        self.table.itemSelectionChanged.connect(self._on_row)
        self.readout = readout_label()

        # --- right
        self.assembly_view = QtWidgets.QTextBrowser()
        self.assembly_view.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)
        self.assembly_view.setToolTip(ASSEMBLY_TIP)
        self.assembly_note = note_label()
        self.notes = theory(NOTES_HTML)

        self.response_note = note_label()
        self.frf_mag = plot("|H|", None, "Frequency", "Hz", log_x=True, log_y=True)
        self.frf_phase = plot("Phase", "°", "Frequency", "Hz", log_x=True)
        self.trace = plot("Displacement", "m", "Time", "s")
        self.frf_legend = add_legend(self.frf_mag, offset=(-10, 10))
        self.drive_line = DragLine("<p>The shaker's frequency: drag it.</p>", log=True, bounds=FREQ_BOUNDS)
        self.drive_line.dragged.connect(self._on_freq_dragged)
        self.frf_mag.addItem(self.drive_line, ignoreBounds=True)
        self.curves = {name: (p.plot(), p.plot()) for name, p in (("mag", self.frf_mag), ("phase", self.frf_phase))}
        self.trace_curve = self.trace.plot()
        self.frf_legend.addItem(self.curves["mag"][0], "State space (exact)")
        self.frf_legend.addItem(self.curves["mag"][1], "Conventional (real modes)")

        self.forms_note = note_label()
        self.forms_table = _table(["Mode", "f (Hz)", "ζ", "f exact", "ζ exact", "MPC"], FORMS_TIP)
        self.forms_table.itemSelectionChanged.connect(self._on_forms_row)
        self.argand = plot("Im ψ", None, "Re ψ", None, height=200)
        self.argand.setAspectLocked(True)
        self.argand_lines = pg.PlotCurveItem(connect="finite")
        self.argand_dots = pg.PlotDataItem(pen=None, symbol="o", symbolSize=7)
        self.argand.addItem(self.argand_lines)
        self.argand.addItem(self.argand_dots)
        self.argand_note = note_label()

        self.tabs = QtWidgets.QTabWidget()
        panels = (
            column(self.assembly_note, self.assembly_view, stretch=False),
            column(self.response_note, self.frf_mag, self.frf_phase, self.trace, stretch=False),
            column(self.forms_note, self.forms_table, self.argand_note, self.argand, stretch=False),
        )
        for panel, name in zip(panels, TABS, strict=True):
            self.tabs.addTab(panel, name)
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        centre = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(centre)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(tools)
        v.addWidget(self.hint)
        v.addWidget(self.canvas, 4)
        v.addLayout(row)
        v.addWidget(self.live_text)
        v.addWidget(self.table, 0)
        v.addWidget(self.readout, 0)
        three_panes(self, column(self.trials, self.challenge, self.props, model, shaker, show), centre, self.tabs)

        bound = self.bindings
        bound.bind("matrix", self.matrix, choices=MATRICES)
        bound.bind("free_only", self.free_only)
        bound.bind("color", self.color, choices=COLORS)
        bound.bind("shake", self.shake)
        bound.bind("force", self.force)
        bound.bind("freq_hz", self.freq)
        bound.bind("tab", self.tabs)
        bound.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Frame builder", self._tick, self._runs, self._sim_t)
        self._on_tool(0)
        self.apply_trial(TRIALS[0].with_(note="", start=Start.REST), keep_history=False)  # at rest until handled
        self.apply_theme()

    # ------------------------------------------------------------- the state
    @property
    def frame(self) -> Frame:
        return self.state.frame

    @property
    def result(self):
        return view.solved(self.frame).result

    @property
    def assembly(self):
        return view.solved(self.frame).assembly

    @property
    def mode(self) -> int:
        return self.state.mode

    @property
    def picked(self) -> int | None:
        return self.state.picked

    def practice_state(self) -> FrameState:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(self.state.with_(name="", note="", predict=None, grid=self.canvas.grid))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(FrameState("", "", **setup))

    def apply_trial(self, t: FrameState, keep_history: bool = True) -> None:
        """A setup: its frame, set going as it says (in its mode, or shaken), from t = 0."""
        if keep_history and t.frame != self.frame:
            self.edits.record(self.frame)
        self.trials.show_note(t.note)
        self.state = t.with_(name="", note="", predict=None)
        self.bindings.write(self.state)
        self.canvas.grid = t.grid
        set_quietly(self.grid, int(np.argmin([abs(g - t.grid) for g in GRIDS])))
        self.live = view.live(self.state)
        self.display.reset()
        selection = ("element", t.picked) if t.picked is not None else None
        self._show_frame(selection=selection, fit=True)
        self._run(t.start is not Start.REST or t.shake)

    # ------------------------------------------------------------- editing
    def _set_frame(self, frame: Frame, record: bool = True, selection=None, fit: bool = True) -> None:
        """The frame edited: its run carries on, or stops at rest if its layout changed."""
        if record and frame != self.frame:
            self.edits.record(self.frame)
        picked = self.state.picked
        if selection is not None and selection[0] == "element":
            picked = selection[1]
        elif picked is not None and picked >= len(frame.elements):
            picked = None
        self.state = self.state.with_(frame=frame, picked=picked)
        carried = self.live.set_frame(frame)
        self.live.set_drive(view.drive(self.state))
        self.display.reset()
        if not carried and self.running:
            self._run(False)
        self._show_frame(selection=selection, fit=fit)

    def _show_frame(self, selection=None, fit: bool = True) -> None:
        """Everything the frame shows, after it changed."""
        f = self.frame
        set_quietly(self.lumped, int(f.lumped))
        set_quietly(self.theory, THEORIES.index(f.theory))
        set_quietly(self.zeta, 100 * f.zeta)
        r = self.result
        count = r.hz.size if r is not None else 0
        if self.state.mode >= max(count, 1):
            self.state = self.state.with_(mode=max(count - 1, 0))
        self.canvas.selection = selection
        self.canvas.set_frame(f, fit=fit, draw=False)  # drawn with its motion, by _draw_live
        self._fill_places()
        self._fill_props()
        _fill(self.table, view.mode_rows(self.state), self.state.mode)
        self._size_table()
        self.readout.setText(paint(view.summary(self.state)))
        self.undo_button.setEnabled(self.edits.can_undo)
        self.redo_button.setEnabled(self.edits.can_redo)
        self._draw_live()
        self._draw_tab()

    def undo(self) -> None:
        if (back := self.edits.undo(self.frame)) is not None:
            self._set_frame(back, record=False)

    def redo(self) -> None:
        if (forward := self.edits.redo(self.frame)) is not None:
            self._set_frame(forward, record=False)

    def clear(self) -> None:
        f = self.frame
        self._set_frame(Frame(lumped=f.lumped, theory=f.theory, zeta=f.zeta))

    def _on_edit(self, frame: Frame, selection) -> None:
        self._set_frame(frame, selection=selection)

    def _on_selected(self, selection) -> None:
        if selection is not None and selection[0] == "element":
            self.state = self.state.with_(picked=selection[1])
        self._fill_props()
        self._draw_tab()

    def _on_tool(self, index: int) -> None:
        tool = TOOLS[index]
        self.canvas.set_tool(tool)
        self.support_kind.setVisible(tool is Tool.SUPPORT)
        self.hint.setText(TOOL_HINTS[tool])

    def _on_support_kind(self, index: int) -> None:
        self.canvas.support = SUPPORTS[index + 1]

    def _on_grid(self, index: int) -> None:
        self.canvas.grid = GRIDS[index]
        self.state = self.state.with_(grid=GRIDS[index])
        self.canvas.fit()
        self.canvas.draw()

    def _on_model(self) -> None:
        frame = dataclasses.replace(
            self.frame,
            lumped=bool(self.lumped.currentIndex()),
            theory=THEORIES[self.theory.currentIndex()],
            zeta=self.zeta.value() / 100,
        )
        self._set_frame(frame, selection=self.canvas.selection, fit=False)

    def _on_field(self, name: str) -> None:
        self.state = self.bindings.read(self.state)
        if name in ("shake", "force", "freq_hz"):
            self.live.set_drive(view.drive(self.state))
            self._fill_places()  # the shaker's arrow (its line is the Response tab's)
            if name == "shake" and self.state.shake and not self.running:
                self._run(True)  # switched on, it sets the frame going
        self._draw_live()
        self._draw_tab()

    def _on_freq_dragged(self, hz: float) -> None:
        set_quietly(self.freq, hz)
        self._on_field("freq_hz")

    def _on_places(self) -> None:
        node, dof = self.drive_node.value() - 1, self.drive_dof.currentIndex()
        out = 3 * (self.out_node.value() - 1) + self.out_dof.currentIndex()
        self.state = self.state.with_(drive_node=node, drive_dof=dof, out=out)
        self.live.set_drive(view.drive(self.state))
        self._fill_places()
        self._draw_live()
        self._draw_tab()

    def _fill_places(self) -> None:
        node, dof = view.drive_at(self.state)
        out = view.out_at(self.state)
        top = max(len(self.frame.nodes), 1)
        for box, value in ((self.drive_node, node), (self.out_node, out // 3)):
            box.blockSignals(True)
            box.setMaximum(top)
            box.setValue(value + 1)
            box.blockSignals(False)
        set_quietly(self.drive_dof, dof)
        set_quietly(self.out_dof, out % 3)
        self.force.setSuffix(" N·m" if dof == 2 else " N")
        self.canvas.shaker = (node, dof) if self.state.shake else None
        self.canvas.probe = out

    def _selected(self) -> tuple[str, int] | None:
        return self.canvas.selection

    def _node_extras(self, i: int) -> dict[Kind, int | None]:
        """The indices of node i's point mass, torsion spring and torsion damper to the ground (None: none)."""
        found: dict[Kind, int | None] = {Kind.MASS: None, Kind.TORSION_SPRING: None, Kind.TORSION_DAMPER: None}
        for k, e in enumerate(self.frame.elements):
            if e.i == i and e.j is None and e.kind in found and found[e.kind] is None:
                found[e.kind] = k
        return found

    def _on_node_box(self) -> None:
        sel = self._selected()
        if sel is None or sel[0] != "node":
            return
        i = sel[1]
        p = self.props
        f = self.frame
        node = Node(p.node_x.value(), p.node_y.value(), SUPPORTS[p.support.currentIndex()])
        other = f.node_at(node.x, node.y)
        if other is not None and other != i:  # two nodes can't share a point
            node = dataclasses.replace(node, x=f.nodes[i].x, y=f.nodes[i].y)
        f = f.replace_node(i, node)
        wanted = {
            Kind.MASS: (p.mass.value(), p.inertia.value()),
            Kind.TORSION_SPRING: (p.torsion.value() * 1e3, 0.0),
            Kind.TORSION_DAMPER: (p.torsion_c.value(), 0.0),
        }
        extras = self._node_extras(i)
        drop = []
        for kind, (value, inertia) in wanted.items():
            k = extras[kind]
            if value > 0 or (kind is Kind.MASS and inertia > 0):
                e = Element(kind, i, None, value=value, inertia=inertia)
                if k is None:
                    f = f.with_element(e)
                elif f.elements[k] != e:
                    f = f.replace_element(k, e)
                if kind in self.canvas.template:
                    self.canvas.template[kind] = e
            elif k is not None:
                drop.append(k)
        for k in sorted(drop, reverse=True):
            f = f.without_element(k)
        if f != self.frame:
            self._set_frame(f, selection=("node", i), fit=False)

    def _on_member_box(self) -> None:
        sel = self._selected()
        if sel is None or sel[0] != "element":
            return
        p = self.props
        e = self.frame.elements[sel[1]]
        shape = SHAPES[p.shape.currentIndex()]
        depth = p.section_depth.value() / 1000
        section = Section(shape, depth, p.section_width.value() / 1000, min(p.wall.value() / 1000, depth / 2))
        kind = Kind.BEAM if p.kind.currentIndex() == 0 else Kind.BAR
        new = dataclasses.replace(e, kind=kind, material=MATERIALS[p.material.currentIndex()], section=section)
        self.canvas.template[kind] = new
        if new != e:
            self._set_frame(self.frame.replace_element(sel[1], new), selection=sel, fit=False)

    def _on_link_box(self) -> None:
        sel = self._selected()
        if sel is None or sel[0] != "element":
            return
        e = self.frame.elements[sel[1]]
        value = self.props.value.value() * (1e3 if e.kind is Kind.SPRING else 1.0)
        new = dataclasses.replace(e, value=value)
        self.canvas.template[e.kind] = new
        if new != e:
            self._set_frame(self.frame.replace_element(sel[1], new), selection=sel, fit=False)

    def _on_divide(self) -> None:
        sel = self._selected()
        if sel is None or sel[0] != "element":
            return
        parts = self.props.parts.value()
        if len(self.frame.nodes) + parts - 1 > MAX_NODES:
            return
        self._set_frame(self.frame.divide(sel[1], parts), selection=None)

    # ------------------------------------------------------------- filling in
    def _fill_props(self) -> None:
        p = self.props
        sel = self._selected()
        if sel is None:
            p.show_form(p.empty)
            p.remove.setEnabled(False)
            return
        p.remove.setEnabled(True)
        what, index = sel
        if what == "node":
            node = self.frame.nodes[index]
            extras = self._node_extras(index)
            mass_at = extras[Kind.MASS]
            mass = self.frame.elements[mass_at] if mass_at is not None else None
            spring = extras[Kind.TORSION_SPRING]
            damper = extras[Kind.TORSION_DAMPER]
            for box, value in (
                (p.node_x, node.x),
                (p.node_y, node.y),
                (p.support, SUPPORTS.index(node.support)),
                (p.mass, mass.value if mass else 0.0),
                (p.inertia, mass.inertia if mass else 0.0),
                (p.torsion, self.frame.elements[spring].value / 1e3 if spring is not None else 0.0),
                (p.torsion_c, self.frame.elements[damper].value if damper is not None else 0.0),
            ):
                set_quietly(box, value)
            p.node.setTitle(f"Node {index + 1}")
            p.show_form(p.node)
            return
        e = self.frame.elements[index]
        if e.kind.member:
            assert e.j is not None, "a member joins two nodes"
            sec = e.section
            for box, value in (
                (p.kind, 0 if e.kind is Kind.BEAM else 1),
                (p.material, [m.name for m in MATERIALS].index(e.material.name)),
                (p.shape, SHAPES.index(sec.shape)),
                (p.section_depth, sec.depth * 1000),
                (p.section_width, sec.width * 1000),
                (p.wall, sec.wall * 1000),
            ):
                set_quietly(box, value)
            tube = sec.shape is Shape.TUBE
            p.member.form.setRowVisible(p.section_width, not tube)
            p.member.form.setRowVisible(p.wall, tube)
            length = self.frame.length(e)
            r = math.sqrt(sec.inertia / sec.area)
            p.member_info.setText(
                f"L = {sig(length, 4)} m, A = {number(sec.area * 1e6, 4)} mm², I = {number(sec.inertia * 1e12, 4)} "
                f"mm⁴, L/r = {sig(length / r)} (slenderness)."
            )
            p.member.setTitle(f"{e.kind.value} {index + 1}: nodes {e.i + 1}–{e.j + 1}")
            p.show_form(p.member)
            return
        if e.kind.link:
            spring = e.kind is Kind.SPRING
            label = p.link.label(p.value)
            label.setText("Stiffness k:" if spring else "Damping c:")
            p.value.setSuffix(" kN/m" if spring else " N·s/m")
            set_quietly(p.value, e.value / 1e3 if spring else e.value)
            end = f"node {e.j + 1}" if e.j is not None else "the ground"
            p.link_info.setText(f"From node {e.i + 1} to {end}, {sig(self.frame.length(e), 4)} m long.")
            p.link.setTitle(f"{e.kind.value} {index + 1}")
            p.show_form(p.link)
            return
        p.show_form(p.empty)

    def _size_table(self) -> None:
        count = self.table.rowCount()
        rows = sum(self.table.rowHeight(i) for i in range(min(count, 5))) if count else 0
        self.table.setFixedHeight(self.table.horizontalHeader().height() + rows + 2 * self.table.frameWidth() + 2)

    # ------------------------------------------------------------- the modes: a click starts one
    def _on_row(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._start_mode(rows[0].row(), Start.MODE)

    def _on_forms_row(self) -> None:
        rows = self.forms_table.selectionModel().selectedRows()
        if rows:
            self._start_mode(rows[0].row(), Start.DAMPED)

    def _start_mode(self, mode: int, start: Start) -> None:
        """The frame set swinging in a mode (undamped, or the state space's), from its full swing."""
        self._touched()
        self.state = self.state.with_(mode=mode, start=start)
        for table in (self.table, self.forms_table):
            if mode < table.rowCount():
                table.blockSignals(True)
                table.selectRow(mode)
                table.blockSignals(False)
        begin = view.mode_start(self.state)
        if begin is not None:
            self.live.start(*begin)
            self.display.reset()
            self._run(True)
        self._draw_live()
        self._draw_tab()

    # ------------------------------------------------------------- the hand
    def _touched(self) -> None:
        self._handled = True

    def _on_grabbed(self, node: int) -> None:
        self._touched()
        self._grab_gain = self.display.gain(self.frame)

    def _on_pulled(self, node: int, dx: float, dy: float) -> None:
        if self.live.hold(node, (dx / self._grab_gain, dy / self._grab_gain)):
            self._draw_live()

    def _on_released(self) -> None:
        self.live.let_go()
        self.display.reset()
        if not self.running:
            self._run(True)  # a pluck sets it going

    def _on_tapped(self, node: int) -> None:
        self._touched()
        impulse = view.tap_impulse(self.live, node)
        if impulse == (0.0, 0.0):
            return
        self.live.tap(node, impulse)
        self.display.reset()
        if not self.running:
            self._run(True)

    # ------------------------------------------------------------- the run
    def _on_run(self, on: bool) -> None:
        self.running = on
        if on:
            self.loop.start()

    def _run(self, on: bool) -> None:
        if on:
            self.run_button.set_running(True)
        elif self.live.t == 0.0:
            self.run_button.rest()
        else:
            self.run_button.set_running(False)
        self._on_run(on)

    def _runs(self) -> bool:
        return self.running and self.live.model is not None

    def _sim_t(self) -> float:
        return self.live.t

    def reset(self) -> None:
        """Back to t = 0 at rest, waiting."""
        self.live.reset()
        self.display.reset()
        self.running = False
        self.run_button.rest()
        self._draw_live()
        self._draw_tab()

    def _tick(self, dt: float) -> None:
        self.step(dt * float(self.speed.currentData()))

    def step(self, seconds: float) -> None:
        """Run on by `seconds` of the page's run at 1× (not while a node is dragged to a new place), and draw."""
        if self.canvas._drag is not None:
            return
        self.live.advance(seconds * pace(self.live.result) if self.live.result is not None else 0.0)
        if self._handled:
            self._played += seconds
            if self._played >= PLAYED_AFTER:
                self.trials.set_played()
        self._draw_live()
        if self.tabs.currentIndex() == TAB_RESPONSE:
            self._draw_trace()

    def frame_context(self) -> str:
        f = self.frame
        return f"{len(f.nodes)} nodes, {len(f.elements)} elements, {self.state.color.name.lower()}"

    # ------------------------------------------------------------- drawing
    @coalesce.coalesced
    def _draw_live(self) -> None:
        """What moves: the frame, its forces, the clock and the readout."""
        cv = view.canvas_view(self.state, self.live, self.display)
        c = self.canvas
        c.q, c.strokes, c.reactions = cv.q, cv.strokes, cv.reactions
        c.draw()
        self.clock.setText(f"t = {sig(self.live.t, 4)} s")
        self.live_text.setText(cv.text)

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_ASSEMBLY:
            self._draw_assembly()
        elif i == TAB_RESPONSE:
            self._draw_response()
        elif i == TAB_FORMULATIONS:
            self._draw_formulations()

    def _draw_assembly(self) -> None:
        sel = self._selected()
        node = sel[1] if sel is not None and sel[0] == "node" else None
        state = self.state if node is None else self.state.with_(picked=None)
        av = view.assembly_view(state, node)
        self.assembly_note.setText(av.note)
        self.assembly_view.setHtml(blocks_html(av.blocks))

    def _draw_response(self) -> None:
        rv = view.response_view(self.state, self.live)
        mag, phase = self.curves["mag"], self.curves["phase"]
        if rv.freqs.size == 0:
            for exact, conventional in (mag, phase):
                exact.setData([], [])
                conventional.setData([], [])
        else:
            f = rv.freqs
            for (exact, conventional), (a, b) in (
                (mag, (np.maximum(np.abs(rv.exact), 1e-300), np.maximum(np.abs(rv.conventional), 1e-300))),
                (phase, (np.degrees(np.angle(rv.exact)), np.degrees(np.angle(rv.conventional)))),
            ):
                exact.setData(f, a)
                conventional.setData(f, b)
            self.frf_phase.setYRange(-185, 185, padding=0)
            for p in (self.frf_mag, self.frf_phase):
                p.setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)
            peak = float(np.max(np.abs(rv.exact)))
            if peak > 0:
                self.frf_mag.setYRange(math.log10(peak) - 5, math.log10(peak) + 0.5, padding=0)
        self.frf_mag.setLabel("left", rv.magnitude_label)
        self.drive_line.set_value(rv.drive_hz)
        self.response_note.setText(rv.note)
        self.trace.setLabel("left", rv.trace_label, units=rv.trace_unit)
        self._draw_trace(rv)

    def _draw_trace(self, rv=None) -> None:
        rv = rv if rv is not None else view.response_view(self.state, self.live)
        self.trace_curve.setData(rv.t, rv.y)
        end = float(rv.t[-1]) if rv.t.size else 0.0
        self.trace.setXRange(max(end - rv.span, 0.0), max(end, rv.span), padding=0)

    def _draw_formulations(self) -> None:
        fv = view.formulations_view(self.state)
        _fill(self.forms_table, fv.rows, self.state.mode)
        self.forms_note.setText(fv.note)
        self.argand_lines.setData(fv.x, fv.y)
        self.argand_dots.setData(fv.dots_x, fv.dots_y)
        self.argand.setXRange(-1.05, 1.05, padding=0)
        self.argand.setYRange(-1.05, 1.05, padding=0)
        self.argand_note.setText(fv.shape_note)

    def apply_theme(self) -> None:
        self.canvas.apply_theme()
        self.drive_line.apply_theme()
        mute(self.hint)
        dash = QtCore.Qt.PenStyle.DashLine
        for exact, conventional in self.curves.values():
            exact.setPen(pg.mkPen(colors.strong, width=2))
            conventional.setPen(pg.mkPen(colors.fit, width=2, style=dash))
        self.trace_curve.setPen(pg.mkPen(colors.strong, width=1.5))
        self.argand_lines.setPen(pg.mkPen(colors.mode[0], width=1.5))
        self.argand_dots.setSymbolBrush(pg.mkBrush(colors.mode[0]))
        self.argand_dots.setSymbolPen(None)
        self.readout.setText(paint(view.summary(self.state)))
        self._draw_live()
        self._draw_tab()
