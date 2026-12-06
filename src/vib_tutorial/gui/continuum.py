"""Continuous systems page (#478 Phase 4): a string, a bar, a beam or a plate, live, beside the mesh of masses that
copies it.

The medium runs live (`view_models/live_continuum.LiveContinuum`), each body exact at any instant: the continuum
above, its mesh below, plucked, tapped and shaken alike (a plate alone, from above). Left: the medium (its kind,
size, material and ends, and Timoshenko's theory for a thick beam), the mesh (elements, how the mass is shared out,
two masses a cell, a joint to a heavier stretch), the drive and the damping, then the Things to try (setups to go
back to; their predictions asked once the reader has handled the run). Center: the bodies (`continuum_view`): drag
either to pluck it, click to tap it, drag the ring at the right end to change the length and the joint along it;
the run's controls under them. Right: the Dispersion plot, built by driving (#478 item 3): a point lands for each
body once its swing settles, and dragging the frequency line tries another; the theory's curves come on with
*Show the theory*. The Mesh error tab (each way of sharing out the mass, mode by mode and against N), Modes per
hertz, and the Theory.

What the page shows is `view_models/continuum.py`'s and `live_continuum.py`'s; its trials, problems, tips and notes
are `continuum_trials.py`'s (no Qt). The controls are bound to the state (`ContinuumState`) by `bindings.Bindings`
(the right end's box by hand: its matched dashpot is a field of its own), so Defaults round-trips by construction.

Working on it: `tests/test_continuum_page.py` (the page live: a pluck and a tap, a drive landing points, a dragged
frequency, live changes, the grips, the plate, predictions after play, Defaults), `test_live_continuum.py` and
`test_continuum_bodies.py` (the Qt-free run), `test_continuum_view.py` (the panels), `test_readiness.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.continuum import End
from ..course.continuum_trials import (
    BODY_TIP,
    DENSITY_TIP,
    DISPERSION_TIP,
    ERROR_TIP,
    FREQ_TIP,
    NOTES_HTML,
    PLATE_TIP,
    PROBLEMS,
    TIPS,
    TRIALS,
)
from ..course.style import colors, paint, role
from ..view_models import continuum as view
from ..view_models.continuum import (
    LEFT_ENDS,
    MASSES,
    MEDIA,
    TAB_DENSITY,
    TAB_DISPERSION,
    TAB_ERRORS,
    TABS,
    ContinuumState,
    Medium,
)
from ..view_models.live_continuum import pace
from ..view_models.text import number as sig
from ..view_models.text import tint
from . import coalesce
from .bindings import Bindings
from .continuum_view import ContinuumView, PlateView
from .drag import DragLine
from .frame_loop import FrameLoop
from .layouts import FlowLayout, group
from .lesson import Form, LiveLabel, TrialBox, combo, mark, marker, note_label, plot, set_quietly, three_panes
from .live_parts import run_row
from .notes_view import NotesBrowser
from .theming import add_legend
from .transport import Transport

__all__ = ["NOTES_HTML", "PROBLEMS", "TRIALS", "ContinuumPage"]

PLAYED_AFTER = 2.0  # s of the page's run after the reader's first change: they've handled it, predictions on
RIGHT_ITEMS = (*LEFT_ENDS, "matched")  # the right end's box: the four ends, then a matched dashpot
MATCHED = len(LEFT_ENDS)
FREQ_BOUNDS = (1.0, 1e5)
DRIVE_FIELDS = ("shake", "freq_hz")


class DispersionPanel(QtWidgets.QWidget):
    """The Dispersion tab: the points the drive landed, the theory's curves, the frequency to drag."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        self.theory = QtWidgets.QCheckBox("Show the theory")
        self.theory.setToolTip(TIPS["theory"])
        self.clear_button = QtWidgets.QPushButton("Clear points")
        self.clear_button.setToolTip(TIPS["clear"])
        buttons = FlowLayout()
        buttons.add(self.clear_button, self.theory)
        v.addLayout(buttons)
        self.plot = plot("Frequency", "Hz", "Wavenumber κ", "rad/m", height=220)
        self.plot.setToolTip(DISPERSION_TIP)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.enableAutoRange(False)
        self.legend = add_legend(self.plot.getPlotItem())
        self.curves: list[pg.PlotDataItem] = []
        self.marks: list[pg.PlotDataItem] = []
        self.cut = pg.InfiniteLine(angle=90)
        self.freq = DragLine(FREQ_TIP, angle=0, bounds=FREQ_BOUNDS, role="force")
        self.plot.addItem(self.cut, ignoreBounds=True)
        self.plot.addItem(self.freq)
        self.note = note_label()
        v.addWidget(self.plot, 1)
        v.addWidget(self.note)
        self._ranges: tuple | None = None
        self._view: view.DispersionView | None = None

    def apply_theme(self) -> None:
        self.cut.setPen(pg.mkPen(colors.faint, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.freq.apply_theme()
        if self._view is not None:
            self.draw(self._view, force=True)

    def draw(self, v: view.DispersionView, force: bool = False) -> None:
        self._view = v
        ranges = (v.x_range, v.y_range)
        if ranges != self._ranges or force:
            self._ranges = ranges
            self.plot.setXRange(*v.x_range, padding=0)
            self.plot.setYRange(*v.y_range, padding=0)
        while len(self.curves) < len(v.curves):
            item = pg.PlotDataItem()
            self.plot.addItem(item)
            self.curves.append(item)
        self.legend.clear()
        for item, c in zip(self.curves, v.curves):
            style = QtCore.Qt.PenStyle.DashLine if c.dashed else QtCore.Qt.PenStyle.SolidLine
            item.setPen(pg.mkPen(role(c.role), width=2, style=style))
            item.setData(c.x, c.y)
            item.setVisible(True)
            if not c.dashed:
                self.legend.addItem(item, c.name)
        for item in self.curves[len(v.curves) :]:
            item.setVisible(False)
        while len(self.marks) < len(v.points):
            item = marker(9)
            self.plot.addItem(item)
            self.marks.append(item)
        for item, m in zip(self.marks, v.points):
            mark(item, role(m.role), filled=not m.hollow)
            item.setData(m.x, m.y)
            item.setVisible(True)
        for item in self.marks[len(v.points) :]:
            item.setVisible(False)
        self.cut.setVisible(v.cut_off is not None)
        if v.cut_off is not None:
            self.cut.setValue(v.cut_off)
        self.freq.set_value(v.freq_hz)
        self.note.setText(v.note)


class ErrorPanel(QtWidgets.QWidget):
    """The Mesh error tab: each scheme's error mode by mode; the chosen mode's against N."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        self.errors = plot("Frequency error", "%", "Mode", None, height=150)
        self.errors.setToolTip(ERROR_TIP)
        self.errors.setMouseEnabled(x=False, y=False)
        self.errors_legend = add_legend(self.errors.getPlotItem())
        self.convergence = plot("|Frequency error|", None, "Elements N", None, log_x=True, log_y=True, height=150)
        self.convergence.setToolTip(ERROR_TIP)
        self.convergence.setMouseEnabled(x=False, y=False)
        self.chosen = pg.InfiniteLine(angle=90)
        self.elements = pg.InfiniteLine(angle=90)
        self.errors.addItem(self.chosen, ignoreBounds=True)
        self.convergence.addItem(self.elements, ignoreBounds=True)
        self.lines = [pg.PlotDataItem(symbol="o", symbolSize=5) for _ in range(3)]
        self.conv = [pg.PlotDataItem(symbol="o", symbolSize=5) for _ in range(3)]
        for item in self.lines:
            self.errors.addItem(item)
        for item in self.conv:
            self.convergence.addItem(item)
        self.note = note_label()
        v.addWidget(self.errors, 1)
        v.addWidget(self.convergence, 1)
        v.addWidget(self.note)

    def apply_theme(self) -> None:
        self.chosen.setPen(pg.mkPen(colors.muted, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.elements.setPen(pg.mkPen(colors.muted, width=1, style=QtCore.Qt.PenStyle.DotLine))

    def draw(self, v: view.ErrorView) -> None:
        self.errors_legend.clear()
        for item, c in zip(self.lines, (*v.curves, None, None, None)):
            if c is None:
                item.setData([], [])
                continue
            color = role(c.role)
            item.setPen(pg.mkPen(color, width=1.5))
            item.setSymbolBrush(pg.mkBrush(color))
            item.setSymbolPen(None)
            item.setData(c.x, c.y)
            self.errors_legend.addItem(item, c.name)
        for item, c in zip(self.conv, (*v.convergence, None, None, None)):
            if c is None:
                item.setData([], [])
                continue
            color = role(c.role)
            item.setPen(pg.mkPen(color, width=1.5))
            item.setSymbolBrush(pg.mkBrush(color))
            item.setSymbolPen(None)
            item.setData(c.x, c.y)
        self.chosen.setVisible(bool(v.curves))
        self.chosen.setValue(v.chosen)
        self.elements.setVisible(bool(v.convergence))
        self.elements.setValue(math.log10(max(v.elements, 1)))
        if v.curves:
            self.errors.setXRange(0.5, v.modes + 0.5, padding=0)
        self.note.setText(v.note)

    def mode_at(self, scene_pos) -> int | None:
        vb = self.errors.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        return round(vb.mapSceneToView(scene_pos).x())


class DensityPanel(QtWidgets.QWidget):
    """The Modes per hertz tab."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        self.plot = plot("Modes below f", None, "Frequency f", "Hz", height=220)
        self.plot.setToolTip(DENSITY_TIP)
        self.plot.setMouseEnabled(x=False, y=False)
        self.legend = add_legend(self.plot.getPlotItem())
        self.cont = pg.PlotDataItem()
        self.mesh = pg.PlotDataItem()
        self.asym = pg.PlotDataItem()
        for item in (self.asym, self.mesh, self.cont):
            self.plot.addItem(item)
        self.note = note_label()
        v.addWidget(self.plot, 1)
        v.addWidget(self.note)

    def draw(self, v: view.DensityView) -> None:
        self.legend.clear()
        self.cont.setPen(pg.mkPen(role(v.continuum.role), width=2))
        self.cont.setData(v.continuum.x, v.continuum.y)
        self.legend.addItem(self.cont, v.continuum.name)
        if v.mesh is not None:
            self.mesh.setPen(pg.mkPen(role(v.mesh.role), width=2))
            self.mesh.setData(v.mesh.x, v.mesh.y)
            self.legend.addItem(self.mesh, v.mesh.name)
        else:
            self.mesh.setData([], [])
        self.asym.setPen(pg.mkPen(role(v.asymptote.role), width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.asym.setData(v.asymptote.x, v.asymptote.y)
        self.legend.addItem(self.asym, v.asymptote.name)
        self.plot.setXRange(0.0, v.top, padding=0)
        top = max(float(np.max(v.continuum.y)) if v.continuum.y.size else 1.0, float(np.max(v.asymptote.y)))
        self.plot.setYRange(0.0, 1.05 * top, padding=0)
        self.note.setText(v.note)


class ContinuumPage(QtWidgets.QWidget):
    """The medium on the left, its bodies in the center, the tabs right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = ContinuumState("", "")
        self.live = view.live(self.state)
        self.running = False
        self._handled = False
        self._played = 0.0
        self._grip_start = 0.0
        self._marks: tuple | None = None
        self._at: object = None  # what the hand holds: s along a 1D body, (x, y) on a plate
        self.bindings = Bindings(ContinuumState, self)

        # --- left: the medium, the mesh, the drive, the Things to try
        med = Form("Medium")
        self.medium = combo([m.value for m in MEDIA], TIPS["medium"])
        med.add("Medium:", self.medium, TIPS["medium"])
        self.length = med.number("Length L:", 0.01, 100.0, 0.648, 3, " m", TIPS["length"])
        self.length_label = med.label(self.length)
        self.side = med.number("Side b:", 0.01, 100.0, 0.4, 3, " m", TIPS["side"])
        self.tension = med.number("Tension T:", 0.01, 1e6, 73.0, 2, " N", TIPS["tension"])
        self.line_density = med.number("Mass per length μ:", 0.001, 1e5, 6.4, 3, " g/m", TIPS["line_density"])
        self.modulus = med.number("Modulus E:", 0.001, 1000.0, 210.0, 3, " GPa", TIPS["modulus"])
        self.density = med.number("Density ρ:", 1.0, 30000.0, 7850.0, 0, " kg/m³", TIPS["density"])
        self.section_depth = med.number("Depth h:", 0.01, 1000.0, 10.0, 2, " mm", TIPS["depth"])
        self.thickness = med.number("Thickness h:", 0.01, 1000.0, 3.0, 2, " mm", TIPS["depth"])
        self.left_end = combo([e.value for e in LEFT_ENDS], TIPS["ends"])
        self.right_end = combo([*(e.value for e in LEFT_ENDS), "Matched"], TIPS["ends"])
        for box in (self.left_end, self.right_end):
            box.setMinimumContentsLength(7)
        self.ends = group(self.left_end, "–", self.right_end)
        med.add("Ends:", self.ends, TIPS["ends"])
        self.thick = QtWidgets.QCheckBox("Thick (Timoshenko)")
        self.thick.setToolTip(TIPS["thick"])
        med.row(self.thick)
        self.info = note_label()
        med.row(self.info)

        mesh = Form("Mesh")
        self.elements = QtWidgets.QSpinBox()
        self.elements.setRange(2, 200)
        self.elements.setKeyboardTracking(False)
        mesh.add("Elements N:", self.elements, TIPS["elements"])
        self.masses = combo([m.value for m in MASSES], TIPS["masses"])
        mesh.add("Masses:", self.masses, TIPS["masses"])
        self.cell_ratio = mesh.number("Heavy / light:", 1.1, 20.0, 3.0, 2, "", TIPS["cell_ratio"])
        self.cell_label = mesh.label(self.cell_ratio)
        self.joint = QtWidgets.QCheckBox("A joint to a heavier stretch")
        self.joint.setToolTip(TIPS["joint"])
        mesh.row(self.joint)
        self.joint_ratio = mesh.number("Impedance ratio:", 0.1, 10.0, 2.0, 2, "", TIPS["joint_ratio"])
        self.joint_label = mesh.label(self.joint_ratio)
        self.mesh_info = note_label()
        mesh.row(self.mesh_info)

        drive = Form("Drive")
        self.shake = QtWidgets.QCheckBox("Shake the left end")
        self.shake.setToolTip(TIPS["shake"])
        drive.row(self.shake)
        self.freq = drive.number("Frequency f:", FREQ_BOUNDS[0], FREQ_BOUNDS[1], 200.0, 1, " Hz", TIPS["freq"])
        self.damping = drive.number("Damping ζ:", 0.0, 50.0, 3.0, 2, " %", TIPS["damping"])

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled the run, "
            "some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)

        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        for w in (med, mesh, drive, self.trials):
            lv.addWidget(w)
        lv.addStretch(1)

        # --- center: the bodies and the run
        self.body = ContinuumView()
        self.body.setToolTip(BODY_TIP)
        self.body.setMinimumHeight(220)
        self.body.grabbed.connect(self._on_grabbed)
        self.body.pulled.connect(self._on_pulled)
        self.body.released.connect(self._on_released)
        self.body.tapped.connect(self._on_tapped)
        self.body.grip_taken.connect(self._on_grip_taken)
        self.body.grip_moved.connect(self._on_grip_moved)
        self.plate = PlateView()
        self.plate.setToolTip(PLATE_TIP)
        self.plate.setMinimumHeight(220)
        self.plate.grabbed.connect(self._on_grabbed)
        self.plate.pulled.connect(self._on_pulled)
        self.plate.released.connect(self._on_released)
        self.plate.tapped.connect(self._on_tapped)
        self.bodies = QtWidgets.QStackedWidget()
        self.bodies.addWidget(self.body)
        self.bodies.addWidget(self.plate)
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to t = 0 at rest; the measured points are kept.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.readout = LiveLabel(wrap=True)
        self.readout.setMinimumHeight(2 * self.readout.fontMetrics().lineSpacing())

        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(self.bodies, 1)
        cv.addLayout(row)
        cv.addWidget(self.readout)

        # --- right: the tabs, the Theory
        self.dispersion = DispersionPanel()
        self.dispersion.freq.dragged.connect(self._on_freq_dragged)
        self.dispersion.clear_button.clicked.connect(self.clear_points)
        self.error_panel = ErrorPanel()
        self.error_panel.errors.scene().sigMouseClicked.connect(self._on_errors_click)
        self.density_panel = DensityPanel()
        self.tabs = QtWidgets.QTabWidget()
        for panel, name in zip((self.dispersion, self.error_panel, self.density_panel), TABS):
            self.tabs.addTab(panel, name)
        self.notes = NotesBrowser()
        self.notes.setHtml(NOTES_HTML)
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(self, left, centre, self.tabs, sizes=(320, 760, 560))

        self.bindings.bind("medium", self.medium, choices=MEDIA)
        self.bindings.bind("masses", self.masses, choices=MASSES)
        self.bindings.bind("left", self.left_end, choices=LEFT_ENDS)
        for field, widget, scale in (
            ("length", self.length, 1.0),
            ("side", self.side, 1.0),
            ("tension", self.tension, 1.0),
            ("line_density", self.line_density, 1e-3),
            ("modulus", self.modulus, 1e9),
            ("density", self.density, 1.0),
            ("depth", self.section_depth, 1e-3),
            ("thickness", self.thickness, 1e-3),
            ("thick", self.thick, 1.0),
            ("elements", self.elements, 1.0),
            ("cell_ratio", self.cell_ratio, 1.0),
            ("joint", self.joint, 1.0),
            ("joint_ratio", self.joint_ratio, 1.0),
            ("shake", self.shake, 1.0),
            ("freq_hz", self.freq, 1.0),
            ("damping", self.damping, 0.01),
            ("tab", self.tabs, 1.0),
            ("theory", self.dispersion.theory, 1.0),
        ):
            self.bindings.bind(field, widget, scale=scale)
        self.right_end.currentIndexChanged.connect(self._on_right_end)
        self.bindings.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Continuous systems", self._tick, self._runs, self._sim_t)
        self._write(self.state)
        self.apply_theme()
        self._draw_live()
        self._draw_tab()

    # ------------------------------------------------------------- the state
    def practice_state(self) -> ContinuumState:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        i = self.right_end.currentIndex()
        right = End.FREE if i == MATCHED else LEFT_ENDS[i]
        base = self.state.with_(name="", note="", predict=None, right=right, matched=i == MATCHED)
        return self.bindings.read(base)

    def _write(self, state: ContinuumState) -> None:
        """The controls set to `state` (made one the run can take), quietly, and shown as its medium has them."""
        s = view.coerced(state)
        self.bindings.write(s)
        set_quietly(self.right_end, MATCHED if s.matched else LEFT_ENDS.index(s.right))
        self.state = s
        self._show_fields()

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(ContinuumState("", "", **setup))

    def apply_trial(self, t: ContinuumState) -> None:
        """A setup: the medium and its mesh as it says, set off from t = 0."""
        self._write(t)
        self.state = view.coerced(t).with_(name="", note="", predict=None)
        recorder = self.live.recorder
        recorder.clear()
        self.live = view.live(self.state)
        self.live.recorder = recorder
        self._handled = False
        self._played = 0.0
        self.trials.show_note(t.note)
        self._run(True)
        self._draw_live()
        self._draw_tab()

    # ------------------------------------------------------------- what the reader changes
    def _on_right_end(self, _index: int) -> None:
        self._on_field("right")

    def _on_field(self, field: str) -> None:
        old = self.state
        state = view.coerced(self.practice_state())
        if state != self.practice_state():
            self._write(state)  # the ends the kind has, what goes with what
        self.state = state
        self._show_fields()
        if field in ("tab", "theory"):
            self._draw_tab()
            return
        self._touched()
        if field in DRIVE_FIELDS:
            self.live.set_drive(view.drive(state))
        else:
            if state.medium != old.medium:
                self.body.scale.size = 0.0
                self.plate.scale.size = 0.0
            self.live.set_setup(view.setup(state))
            self.live.set_drive(view.drive(state))
        if not self.running:
            self._draw_live()
        self._draw_tab()

    def _touched(self) -> None:
        self._handled = True

    def _show_fields(self) -> None:
        s = self.state
        plate, kind = s.plate, s.kind
        string = s.medium is Medium.STRING
        solid = s.medium in (Medium.BAR, Medium.BEAM)
        for w, on in (
            (self.side, s.medium is Medium.RECT),
            (self.tension, string),
            (self.line_density, string),
            (self.modulus, not string),
            (self.density, not string),
            (self.section_depth, solid),
            (self.thickness, plate),
            (self.thick, s.medium is Medium.BEAM),
            (self.ends, not plate),
        ):
            w.setVisible(on)
            label = self._label(w)
            if label is not None:
                label.setVisible(on)
        self.length_label.setText({Medium.RECT: "Side a:", Medium.CIRCLE: "Radius a:"}.get(s.medium, "Length L:"))
        string_like = kind is not None and kind.value != "Beam"
        for box, ends in ((self.left_end, LEFT_ENDS), (self.right_end, LEFT_ENDS)):
            listing = box.view()
            assert isinstance(listing, QtWidgets.QListView), "a combo's own list"
            for i, end in enumerate(ends):
                listing.setRowHidden(i, kind is None or end not in view.ENDS[kind])
        right_list, mass_list = self.right_end.view(), self.masses.view()
        assert isinstance(right_list, QtWidgets.QListView) and isinstance(mass_list, QtWidgets.QListView)
        right_list.setRowHidden(MATCHED, not string_like or s.masses is view.Masses.TWO)
        two = s.masses is view.Masses.TWO
        mass_list.setRowHidden(MASSES.index(view.Masses.TWO), not string_like or s.joint or s.matched)
        for w in (self.elements, self.masses):
            w.setEnabled(not plate)
        self.cell_ratio.setVisible(two)
        self.cell_label.setVisible(two)
        self.joint.setVisible(string_like and not two)
        self.joint_ratio.setVisible(string_like and s.joint and not two)
        self.joint_label.setVisible(string_like and s.joint and not two)
        self.info.setText(view.info(s))
        self.mesh_info.setText(view.mesh_text(s))
        self.bodies.setCurrentWidget(self.plate if plate else self.body)
        free = s.left is End.FREE and not plate
        self.shake.setText("Push the plate" if plate else "Push the left end" if free else "Shake the left end")

    def _label(self, w: QtWidgets.QWidget) -> QtWidgets.QWidget | None:
        for form in self.findChildren(Form):
            label = form.form.labelForField(w)
            if label is not None:
                return label
        return None

    def _on_freq_dragged(self, f: float) -> None:
        set_quietly(self.freq, f)
        self._on_field("freq_hz")

    def _on_errors_click(self, event) -> None:
        mode = self.error_panel.mode_at(event.scenePos())
        if mode is None or mode < 1:
            return
        self.state = self.state.with_(mode=mode)
        self._draw_tab()

    def clear_points(self) -> None:
        self.live.recorder.clear()
        self._marks = None
        self._draw_tab()

    # ------------------------------------------------------------- the hand
    def _on_grabbed(self, at) -> None:
        self._touched()
        self._at = at
        (self.plate if self.state.plate else self.body).ready(view.start_size(self.state))

    def _on_pulled(self, value: float) -> None:
        if self.live.hold(self._at, value):
            self._draw_bodies()

    def _on_released(self) -> None:
        self.live.let_go()
        if not self.running:
            self._run(True)  # a pluck sets it going

    def _on_tapped(self, at) -> None:
        self._touched()
        (self.plate if self.state.plate else self.body).ready(view.start_size(self.state))
        self.live.tap(at, view.tap_speed(self.state))
        if not self.running:
            self._run(True)

    def _on_grip_taken(self, name: str) -> None:
        self._grip_start = self.length.value() if name == "length" else self.state.joint_at

    def _on_grip_moved(self, name: str, value: float) -> None:
        if name == "length":
            set_quietly(self.length, self._grip_start * value)
            self._on_field("length")
            return
        self.state = self.state.with_(joint_at=value)
        self._on_field("joint_at")

    # ------------------------------------------------------------- the run
    def _on_run(self, on: bool) -> None:
        self.running = on
        if on:
            self.loop.start()

    def _run(self, on: bool) -> None:
        self.run_button.set_running(on)
        self._on_run(on)

    def _runs(self) -> bool:
        return self.running

    def _sim_t(self) -> float:
        return self.live.t

    def reset(self) -> None:
        """Back to t = 0 at rest, waiting; the measured points kept."""
        self.live.reset()
        self.running = False
        self.run_button.rest()
        self._draw_live()
        self._draw_tab()

    def _tick(self, dt: float) -> None:
        self._advance(dt * float(self.speed.currentData()))
        self._draw_live()

    def step(self, seconds: float) -> None:
        """Run on by `seconds` of the page's run at 1× (tests), measuring and drawing as the frames would."""
        frames = max(1, round(seconds * 60))
        for _ in range(frames):
            self._advance(seconds / frames)
        self._draw_live()
        self._draw_tab()

    def _advance(self, wall: float) -> None:
        self.live.advance(wall * pace(self.live.setup))
        if self._handled:
            self._played += wall
            if self._played >= PLAYED_AFTER:
                self.trials.set_played()
        marks = (len(self.live.recorder.points), tuple(w.landed for w in self.live.windows.values()))
        if marks != self._marks:
            self._marks = marks
            if self.tabs.currentIndex() == TAB_DISPERSION:
                self._draw_tab()

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        self.body.apply_theme()
        self.plate.apply_theme()
        self.dispersion.apply_theme()
        self.error_panel.apply_theme()
        self._draw_live()
        self._draw_tab()

    @coalesce.coalesced
    def _draw_live(self) -> None:
        """What moves: the bodies, the clock and the readout."""
        self._draw_bodies()
        live = self.live
        self.clock.setText(f"t = {sig(live.t, 4)} s")
        self.readout.setText(paint(self._readout()))

    def _readout(self) -> str:
        live, s = self.live, self.state
        if not s.shake:
            return "Drag a body to pluck it, or click to tap it; shake the left end to build the Dispersion plot."
        if s.plate:
            return f"Pushed at {sig(s.freq_hz, 4)} Hz."
        landed = [
            tint("strong" if name == "continuum" else "mode.0", name.capitalize(), bold=True)
            + (": landed" if w.landed else ": settling")
            for name, w in live.windows.items()
        ]
        return f"Shaken at {sig(s.freq_hz, 4)} Hz. " + ", ".join(landed) + "."

    def _draw_bodies(self) -> None:
        if self.state.plate:
            pv = view.plate_view(self.live)
            self.plate.show(pv)
            return
        bv = view.body_view(self.live)
        self.body.fit(bv)
        self.body.show(bv)

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        s = self.state
        if i == TAB_DISPERSION:
            self.dispersion.draw(view.dispersion_view(s, self.live, self.dispersion.theory.isChecked()))
        elif i == TAB_ERRORS:
            self.error_panel.draw(view.error_view(s))
        elif i == TAB_DENSITY:
            self.density_panel.draw(view.density_view(s))

    def frame_context(self) -> str:
        s = self.state
        return f"{s.medium.value}, {s.masses.value}"
