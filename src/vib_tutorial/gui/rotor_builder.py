"""Rotor builder page (#478 Phase 5, live): build a rotor from shaft sections, disks, bearings and seals, and run it:
spin it up through its criticals, push and tap it, change it as it runs.

Left: the selected part's properties (a section's length, diameters, material and elements; a disk from the library
or by its mass and inertias, and its unbalance; a bearing's springs and dampers, oil film or magnet, and the pedestal it may sit in; a seal's
stiffness, damping and swirl), the model (beam theory, horizontal or vertical, internal damping) and the run (the
speed it heads for and the ramp, the sweeps' top speed, the node the Response tab plots, the matrix shown); then
Things to try and the challenges (#478's page standard: the system first). Center: the tools (the Hand pushes and taps; the others build), the side view, bending as it runs
(magnified), its shaft shaded by its bending moment and each bearing's push an arrow; the run's controls; the run in
3D beside the picked part's free body; and the modes at the speed now (a click starts the rotor whirling in one).
Right: the Campbell tab (the sweep's branches, 1X and the criticals, each branch's ζ under it), the Response tab (the
steady unbalance response at a node, the run's own 1X points built on it as it runs up), the Assembly tab (the global
matrix with the picked part's share tinted, the part's own under it), and the Theory.

The rotor runs live (`view_models/live_builder.py`): a change of values carries the motion on; a part added, moved
or removed, a section split or deleted, or the element count stops it at rest (the run pauses). The sweeps go on a
`Recompute` worker after a control's change (at once for a trial or a practice setup), the tab saying so and
keeping its curves meanwhile. What each panel shows is `view_models/rotor_builder.py`'s (no Qt); the state is its
`BuilderState`, the trials, problems and notes `course/rotor_builder_trials.py`'s (re-exported here, where the
practice window and the Theory tab look for them). The side view and the 3D view are `rotor_builder_views.py`'s
`RotorCanvas` and `WhirlView`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.fluid_bearing import JournalBearing
from ..core.frame import MATERIALS
from ..core.practice import number
from ..core.rotor_builder import (
    BEARING_KINDS,
    DISC_LIBRARY,
    GRAVITY,
    MAX_ELEMENTS,
    RPM,
    THEORIES,
    Assembly,
    Bearing,
    BearingKind,
    Disc,
    Pedestal,
    Rotor,
    Seal,
    Section,
    Selection,
    film_state,
)
from ..core.rotor_builder_sweep import Sweep
from ..core.undo import UndoStack
from ..course.rotor_builder_trials import NOTES_HTML as NOTES_HTML
from ..course.rotor_builder_trials import OPENING
from ..course.rotor_builder_trials import PROBLEMS as PROBLEMS
from ..course.rotor_builder_trials import TRIALS as TRIALS
from ..course.style import colors, paint
from ..view_models import rotor_builder as view
from ..view_models.free_body import FreeBody, force
from ..view_models.rotor_builder import (
    MATRICES,
    TAB_ASSEMBLY,
    TAB_CAMPBELL,
    TAB_RESPONSE,
    TABS,
    BuilderState,
    Display,
    Matrix,
    Start,
)
from ..view_models.text import number as sig
from . import coalesce, settle_plots, weak
from .bindings import Bindings
from .challenge import ChallengeBox
from .frame_builder import blocks_html
from .frame_loop import FrameLoop
from .free_body_view import FreeBodyView
from .layouts import FitColumns, FlowLayout, group
from .lesson import (
    Form,
    TrialBox,
    column,
    combo,
    fmt,
    note_label,
    plot,
    readout_label,
    set_quietly,
    theory,
    three_panes,
)
from .live_label import LiveLabel
from .live_page import LivePage
from .live_parts import run_row
from .recompute import Recompute
from .rotor_builder_views import TOOL_HINTS, TOOLS, RotorCanvas, Tool, WhirlView
from .theming import add_legend, mute
from .transport import Transport

__all__ = [
    "BEARING_KINDS",
    "MATRICES",
    "NOTES_HTML",
    "PROBLEMS",
    "TAB_ASSEMBLY",
    "TAB_CAMPBELL",
    "TAB_RESPONSE",
    "THEORIES",
    "TOOLS",
    "TRIALS",
    "Matrix",
    "RotorBuilderPage",
    "Tool",
]

WORKING = "Sweeping to the top speed…"  # a sweep's tab while its result is worked out on the worker
GRIDS = (0.005, 0.01, 0.025, 0.05, 0.1)  # m
MODES_AGAIN = 0.03  # the modes' table is worked out again once the speed has moved this share since
TABLE_EVERY = 0.2  # s, and at most this often: slow, 3 % of the speed passed every frame of a run up from rest


TIPS = {
    "length": "<p>The section's length along the shaft. Parts past it move with its end.</p>",
    "outer": "<p>The section's outside diameter: its I grows as D⁴, its mass as D².</p>",
    "inner": "<p>The section's bore (0: solid). A hollow shaft is stiffer for its mass.</p>",
    "material": "<p>Steel (210 GPa, 7850 kg/m³), aluminum (70 GPa, 2700) or titanium (114 GPa, 4430).</p>",
    "elements": "<p>Beam elements in the section (more where a part cuts it): more find the higher modes better.</p>",
    "z": "<p>Where the part sits along the shaft, from its left end.</p>",
    "library": "<p>A disk from the library, by material and size (its mass and inertias worked out from them), or "
    "Custom, by its mass and inertias.</p>",
    "disc_mass": "<p>The disk's mass, on its x and y.</p>",
    "ip": "<p>The polar moment of inertia, about the spin axis: the gyroscopic moment I<sub>p</sub>Ω × the tilt "
    "rate.</p>",
    "id": "<p>The diametral moment of inertia, about a diameter: on the slopes θx and θy.</p>",
    "diameter": "<p>The disk's diameter (drawn; from the library, it sets the inertias).</p>",
    "thickness": "<p>The disk's thickness (drawn; from the library, it sets the inertias).</p>",
    "bearing_kind": "<p>Springs and dampers to the ground; a plain journal bearing's oil film, its stiffness and "
    "damping changing with the speed and its load; or an active magnetic bearing under PID control.</p>",
    "kxx": "<p>The bearing's stiffness along x (sideways).</p>",
    "kyy": "<p>The bearing's stiffness along y (up).</p>",
    "kxy": "<p>Cross-coupled stiffness: a push along x from a displacement in y, f<sub>x</sub> = −k<sub>xy</sub> y. "
    "k<sub>xy</sub> = −k<sub>yx</sub> feeds a forward whirl.</p>",
    "kyx": "<p>Cross-coupled stiffness: f<sub>y</sub> = −k<sub>yx</sub> x.</p>",
    "cxx": "<p>The bearing's damping along x.</p>",
    "cyy": "<p>The bearing's damping along y.</p>",
    "pedestal": "<p>Sit the bearing in a pedestal: a block of its own mass on springs and dampers to the ground, so "
    "the bearing works across the gap between the journal and the pedestal, and the pedestal moves too. Click "
    "its block under the bearing to see its forces. Adding or removing one stops the run.</p>",
    "ped_mx": "<p>The pedestal's mass moving sideways (x): its effective mass that way, which a frame under it may "
    "make larger than up.</p>",
    "ped_my": "<p>The pedestal's mass moving up and down (y).</p>",
    "ped_kx": "<p>The pedestal's support stiffness to the ground sideways: usually the softer way.</p>",
    "ped_ky": "<p>The pedestal's support stiffness to the ground up and down.</p>",
    "ped_cx": "<p>The pedestal's support damping sideways.</p>",
    "ped_cy": "<p>The pedestal's support damping up and down.</p>",
    "film_length": "<p>The oil film's axial length L<sub>b</sub>.</p>",
    "film_diameter": "<p>The journal's diameter D<sub>b</sub> (the shaft's, where it sits).</p>",
    "clearance": "<p>The radial clearance c<sub>r</sub> between the journal and its bearing.</p>",
    "viscosity": "<p>The oil's viscosity μ<sub>oil</sub>.</p>",
    "gap": "<p>Each magnet's air gap with the journal centered.</p>",
    "bias": "<p>The bias current in every coil.</p>",
    "kp": "<p>The PID's proportional gain: k<sub>i</sub>k<sub>p</sub> has to beat the magnets' k<sub>m</sub>.</p>",
    "ki": "<p>The PID's integral gain (0: none).</p>",
    "kd": "<p>The PID's derivative gain: the bearing's damping.</p>",
    "amplifier": "<p>The amplifier's bandwidth: its lag turns the damping negative above it.</p>",
    "seal_k": "<p>The seal's direct stiffness, on x and y.</p>",
    "seal_c": "<p>The seal's direct damping.</p>",
    "swirl": "<p>The fluid in the seal swirls round at λ times the shaft's speed, which gives it a cross-coupled "
    "stiffness k<sub>xy</sub> = λΩc, growing with the speed.</p>",
    "seal_mass": "<p>The fluid's added mass, on x and y.</p>",
    "theory": "<p>Timoshenko's beams shear, and their sections' turning has inertia (and spins, with its "
    "gyroscopic moment); Euler–Bernoulli's here keep the turning inertia (a Rayleigh beam) but don't shear.</p>",
    "gravity": "<p>A horizontal rotor's weight loads its bearings (an oil film's stiffness depends on it); a "
    "vertical one's doesn't, and its films run centered.</p>",
    "rpm": "<p>The speed the rotor runs at: change it as it runs and it heads there at the ramp's rate. The "
    "modes' table, the gyroscopic matrix, an oil film's coefficients and a seal's cross-coupling follow the speed "
    "now.</p>",
    "ramp": "<p>How fast the speed changes, up or down: slow through a critical, and the whirl has time to build "
    "toward the steady response.</p>",
    "grid": "<p>The spacing parts and cuts snap to.</p>",
    "unbalance": "<p>The disk's unbalance m e: its mass times how far its center of mass is off the shaft's "
    "(1 g·mm = 10⁻⁶ kg·m). A library disk's is 10 µm of its mass.</p>",
    "heavy": "<p>Where the heavy spot is, as an angle from the shaft's keyphasor mark in the direction of spin.</p>",
    "internal": "<p>The shaft's internal damping, as its loss time τ<sub>i</sub> (its material's, or a shrink fit's "
    "slip): τ<sub>i</sub>K<sub>shaft</sub> on the "
    "bending rate in the turning shaft. It damps at rest, but above a critical speed it drives the forward "
    "whirl.</p>",
    "top_rpm": "<p>The top of the speed range the Campbell diagram, its damping and the steady unbalance response "
    "sweep.</p>",
    "probe": "<p>The node whose orbit the Response tab plots against the speed.</p>",
    "matrix": "<p>The matrix the Assembly tab shows, at the speed now.</p>",
}
TABLE_TIP = (
    "<p>The modes at the speed now: each one's damped frequency, its damping ratio and log decrement (negative: it "
    "grows, the rotor is unstable), and whether it whirls with the spin (forward) or against it. Click a row to "
    "set the rotor whirling in it.</p>"
)
ASSEMBLY_TIP = (
    "<p>The global matrix, node by node [x, θx, y, θy]: tinted, the picked part's share. A dot is an exact zero.</p>"
)
FORCES_TIP = (
    "<p>The picked part cut free, seen along the shaft (x right, y up, spinning counterclockwise). A disk: its "
    "unbalance's pull, turning with it (the dot is the heavy spot), the shaft's push on it, the hand's, and their "
    "sum, its mass times its acceleration; its gyroscopic moment listed under them. A bearing or a seal: its "
    "spring's and its damper's push on the shaft (and a magnet's controller's), and their sum. A pedestal: the "
    "bearing's push on it, its support's spring and damper, and their sum, its m a.</p>"
)


# ------------------------------------------------------------------ the properties
class Properties(QtWidgets.QGroupBox):
    """The selected item's settings: a section's, a disk's, a bearing's or a seal's (or nothing)."""

    def __init__(self) -> None:
        super().__init__("Selected")
        v = QtWidgets.QVBoxLayout(self)
        self.empty = note_label("Nothing picked: pick the Select tool and click a section or a part.")
        v.addWidget(self.empty)

        self.section = Form("")
        self.section.setFlat(True)
        s = self.section
        self.length = s.number("Length:", 1.0, 10000.0, 250.0, 1, " mm", TIPS["length"])
        self.outer = s.number("Diameter D:", 1.0, 2000.0, 50.0, 1, " mm", TIPS["outer"])
        self.inner = s.number("Bore d:", 0.0, 1999.0, 0.0, 1, " mm", TIPS["inner"])
        self.material = combo([m.name for m in MATERIALS], TIPS["material"])
        s.add("Material:", self.material, TIPS["material"])
        self.elements = QtWidgets.QSpinBox()
        self.elements.setRange(1, MAX_ELEMENTS)
        self.elements.setKeyboardTracking(False)
        s.add("Elements:", self.elements, TIPS["elements"])
        self.section_info = note_label()
        s.row(self.section_info)
        self.add_section = QtWidgets.QPushButton("Add a section after the shaft's end")
        self.add_section.setToolTip("<p>A copy of the last section, added at the right-hand end.</p>")
        s.row(self.add_section)
        v.addWidget(self.section)

        self.disc = Form("")
        self.disc.setFlat(True)
        d = self.disc
        self.disc_z = d.number("At z:", 0.0, 100.0, 0.0, 3, " m", TIPS["z"])
        self.library = combo(["Custom", *[t.name for t in DISC_LIBRARY]], TIPS["library"])
        self.library.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        d.add("Library:", self.library, TIPS["library"])
        self.disc_mass = d.number("Mass m:", 0.0, 1e5, 10.0, 3, " kg", TIPS["disc_mass"])
        self.ip = d.number("Polar Ip:", 0.0, 1e5, 0.05, 5, " kg·m²", TIPS["ip"])
        self.id = d.number("Diametral Id:", 0.0, 1e5, 0.025, 5, " kg·m²", TIPS["id"])
        self.diameter = d.number("Diameter:", 1.0, 5000.0, 200.0, 1, " mm", TIPS["diameter"])
        self.thickness = d.number("Thickness:", 1.0, 2000.0, 30.0, 1, " mm", TIPS["thickness"])
        self.unbalance = d.number("Unbalance:", 0.0, 1e6, 0.0, 1, " g·mm", TIPS["unbalance"])
        self.heavy = d.number("Heavy spot at:", -360.0, 360.0, 0.0, 0, "°", TIPS["heavy"])
        v.addWidget(self.disc)

        self.bearing = Form("")
        self.bearing.setFlat(True)
        b = self.bearing
        self.bearing_z = b.number("At z:", 0.0, 100.0, 0.0, 3, " m", TIPS["z"])
        self.bearing_kind = combo([k.value for k in BEARING_KINDS], TIPS["bearing_kind"])
        b.add("Kind:", self.bearing_kind, TIPS["bearing_kind"])
        self.kxx = b.number("kxx:", -1e6, 1e6, 50.0, 3, " MN/m", TIPS["kxx"])
        self.kyy = b.number("kyy:", -1e6, 1e6, 50.0, 3, " MN/m", TIPS["kyy"])
        self.kxy = b.number("kxy:", -1e6, 1e6, 0.0, 3, " MN/m", TIPS["kxy"])
        self.kyx = b.number("kyx:", -1e6, 1e6, 0.0, 3, " MN/m", TIPS["kyx"])
        self.cxx = b.number("cxx:", 0.0, 1e6, 2.0, 3, " kN·s/m", TIPS["cxx"])
        self.cyy = b.number("cyy:", 0.0, 1e6, 2.0, 3, " kN·s/m", TIPS["cyy"])
        self.film_length = b.number("Film length L:", 1.0, 1000.0, 25.0, 1, " mm", TIPS["film_length"])
        self.film_diameter = b.number("Journal D:", 1.0, 2000.0, 50.0, 1, " mm", TIPS["film_diameter"])
        self.clearance = b.number("Clearance c:", 1.0, 5000.0, 50.0, 1, " µm", TIPS["clearance"])
        self.viscosity = b.number("Viscosity μ<sub>oil</sub>:", 0.1, 10000.0, 30.0, 1, " mPa·s", TIPS["viscosity"])
        self.gap = b.number("Air gap:", 0.05, 20.0, 1.0, 2, " mm", TIPS["gap"])
        self.bias = b.number("Bias current:", 0.01, 100.0, 1.0, 2, " A", TIPS["bias"])
        self.kp = b.number("kp:", 0.0, 1e7, 3500.0, 0, " A/m", TIPS["kp"])
        self.ki = b.number("ki:", 0.0, 1e9, 35000.0, 0, " A/(m·s)", TIPS["ki"])
        self.kd = b.number("kd:", 0.0, 1e5, 5.0, 2, " A·s/m", TIPS["kd"])
        self.amplifier = b.number("Amplifier:", 1.0, 1e5, 1000.0, 0, " Hz", TIPS["amplifier"])
        self.on_pedestal = QtWidgets.QCheckBox("On a pedestal")
        self.on_pedestal.setToolTip(TIPS["pedestal"])
        self.on_pedestal.setAccessibleName("On a pedestal")
        b.row(self.on_pedestal)
        self.ped_mx = b.number("Pedestal mx:", 0.001, 1e5, 100.0, 1, " kg", TIPS["ped_mx"])
        self.ped_my = b.number("Pedestal my:", 0.001, 1e5, 100.0, 1, " kg", TIPS["ped_my"])
        self.ped_kx = b.number("Support kx:", 0.001, 1e6, 20.0, 3, " MN/m", TIPS["ped_kx"])
        self.ped_ky = b.number("Support ky:", 0.001, 1e6, 50.0, 3, " MN/m", TIPS["ped_ky"])
        self.ped_cx = b.number("Support cx:", 0.0, 1e6, 5.0, 3, " kN·s/m", TIPS["ped_cx"])
        self.ped_cy = b.number("Support cy:", 0.0, 1e6, 5.0, 3, " kN·s/m", TIPS["ped_cy"])
        self.pedestal_rows = (self.ped_mx, self.ped_my, self.ped_kx, self.ped_ky, self.ped_cx, self.ped_cy)
        self.bearing_info = note_label()
        b.row(self.bearing_info)
        v.addWidget(self.bearing)
        self.spring_rows = (self.kxx, self.kyy, self.kxy, self.kyx, self.cxx, self.cyy)
        self.film_rows = (self.film_length, self.film_diameter, self.clearance, self.viscosity)
        self.magnet_rows = (self.gap, self.bias, self.kp, self.ki, self.kd, self.amplifier)

        self.seal = Form("")
        self.seal.setFlat(True)
        e = self.seal
        self.seal_z = e.number("At z:", 0.0, 100.0, 0.0, 3, " m", TIPS["z"])
        self.seal_k = e.number("Stiffness k:", 0.0, 1e6, 2.0, 3, " MN/m", TIPS["seal_k"])
        self.seal_c = e.number("Damping c:", 0.0, 1e6, 2.0, 3, " kN·s/m", TIPS["seal_c"])
        self.swirl = e.number("Swirl λ:", 0.0, 1.0, 0.5, 2, "", TIPS["swirl"])
        self.seal_mass = e.number("Added mass:", 0.0, 1e4, 0.0, 3, " kg", TIPS["seal_mass"])
        v.addWidget(self.seal)

        self.remove = QtWidgets.QPushButton("Delete")
        self.remove.setToolTip("<p>Remove the picked section or part. Del does it too.</p>")
        v.addWidget(self.remove)
        self.forms = (self.empty, self.section, self.disc, self.bearing, self.seal)
        self.show_form(self.empty)

    def show_form(self, form: QtWidgets.QWidget) -> None:
        for w in self.forms:
            w.setVisible(w is form)

    def current(self) -> QtWidgets.QWidget:
        return next(w for w in self.forms if not w.isHidden())

    def show_kind(self, kind: BearingKind) -> None:
        for rows, on in (
            (self.spring_rows, kind is BearingKind.SPRINGS),
            (self.film_rows, kind is BearingKind.FILM),
            (self.magnet_rows, kind is BearingKind.MAGNET),
        ):
            for box in rows:
                self.bearing.form.setRowVisible(box, on)

    def show_pedestal(self, on: bool) -> None:
        for box in self.pedestal_rows:
            self.bearing.form.setRowVisible(box, on)


# ------------------------------------------------------------------ the page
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


def _still() -> FreeBody:
    """An empty free body: nothing picked, or nothing running."""
    return FreeBody((), force("net", "ma", (0.0, 0.0), (0.0, 0.0), "strong"), 0.0)


class RotorBuilderPage(QtWidgets.QWidget, LivePage):
    """Controls on the left; the side view, the run, the 3D view and the free body in the center; the sweeps and the
    matrices on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def transport(self) -> Transport:
        return Transport(self.run_button, self.reset_button, self.speed, self.clock)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = BuilderState("", "")
        self.live = view.live(self.state)
        self.display = Display()
        self.running = False
        self._handled_at = None
        self._run_time = 0.0
        self._grab_gain = 1.0
        self._table_rpm = -1.0  # the speed the modes' table was worked out at
        self._table_at = -math.inf  # and when (perf_counter)
        self.edits: UndoStack[Rotor] = UndoStack()  # the rotors before, for Undo and Redo
        self.bindings = Bindings(BuilderState, self)

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Rotors to come back to, each showing one idea from the Theory tab; then they're yours to change. "
            "Once you've handled the rotor, some ask you to predict what you'll see first.</p>",
            predictions=[t.predict for t in TRIALS],
            ask_after_play=True,
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        self.props = Properties()
        p = self.props
        for box in (p.length, p.outer, p.inner, p.elements):
            box.editingFinished.connect(self._on_section_box)
        p.material.currentIndexChanged.connect(self._on_section_box)
        p.add_section.clicked.connect(self._on_add_section)
        for box in (p.disc_z, p.disc_mass, p.ip, p.id, p.diameter, p.thickness, p.unbalance, p.heavy):
            box.editingFinished.connect(self._on_disc_box)
        p.library.currentIndexChanged.connect(self._on_library)
        for box in (p.bearing_z, *p.spring_rows, *p.film_rows, *p.magnet_rows, *p.pedestal_rows):
            box.editingFinished.connect(self._on_bearing_box)
        p.bearing_kind.currentIndexChanged.connect(self._on_bearing_box)
        p.on_pedestal.toggled.connect(self._on_bearing_box)
        for box in (p.seal_z, p.seal_k, p.seal_c, p.swirl, p.seal_mass):
            box.editingFinished.connect(self._on_seal_box)
        p.remove.clicked.connect(weak.slot(self, lambda self: self.canvas.delete_selected()))

        model = Form("Model")
        self.theory = combo([t.value for t in THEORIES], TIPS["theory"])
        model.add("Beams:", self.theory, TIPS["theory"])
        self.gravity = combo(["Horizontal", "Vertical"], TIPS["gravity"])
        model.add("Rotor:", self.gravity, TIPS["gravity"])
        self.internal = model.number("Internal damping τ<sub>i</sub>:", 0.0, 1e4, 0.0, 2, " µs", TIPS["internal"])
        self.grid = combo([f"{sig(1000 * g, 6)} mm" for g in GRIDS], TIPS["grid"])
        model.add("Grid:", self.grid, TIPS["grid"])
        self.theory.currentIndexChanged.connect(self._on_model)
        self.gravity.currentIndexChanged.connect(self._on_model)
        self.internal.editingFinished.connect(self._on_model)
        self.grid.currentIndexChanged.connect(self._on_grid)

        run = Form("Run")
        self.rpm = run.number("Speed:", 0.0, 100000.0, 0.0, 0, " rpm", TIPS["rpm"])
        self.ramp = run.number("Ramp:", 1.0, 20000.0, 500.0, 0, " rpm/s", TIPS["ramp"])
        self.top_rpm = run.number("Sweep to:", 100.0, 100000.0, 12000.0, 0, " rpm", TIPS["top_rpm"])
        self.probe = QtWidgets.QSpinBox()
        self.probe.setRange(1, 1)
        self.probe.setKeyboardTracking(False)
        run.add("Response at node:", self.probe, TIPS["probe"])
        self.matrix = combo([m.value for m in MATRICES], TIPS["matrix"])
        run.add("Matrix:", self.matrix, TIPS["matrix"])
        self.probe.valueChanged.connect(self._on_probe)

        # --- center: the tools, the side view, the run, the 3D view and the free body, the modes
        self.canvas: RotorCanvas = RotorCanvas()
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
        self.disc_kind = combo(["Custom", *[t.name for t in DISC_LIBRARY]], TIPS["library"])
        self.disc_kind.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.disc_kind.setCurrentIndex(1)
        self.disc_kind.currentIndexChanged.connect(self._on_disc_kind)
        self.bearing_tool_kind = combo([k.value for k in BEARING_KINDS], TIPS["bearing_kind"])
        self.bearing_tool_kind.currentIndexChanged.connect(self._on_bearing_tool_kind)
        self.undo_button = QtWidgets.QToolButton()
        self.undo_button.setText("Undo")
        self.undo_button.setToolTip("<p>Undo the last change (Ctrl+Z).</p>")
        self.redo_button = QtWidgets.QToolButton()
        self.redo_button.setText("Redo")
        self.redo_button.setToolTip("<p>Redo it (Ctrl+Shift+Z).</p>")
        self.clear_button = QtWidgets.QToolButton()
        self.clear_button.setText("Clear")
        self.clear_button.setToolTip("<p>Start again from a bare shaft (Undo brings it back).</p>")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.clear_button.clicked.connect(self.clear)
        flow.add(group(self.disc_kind), group(self.bearing_tool_kind))
        flow.add(self.undo_button, self.redo_button, self.clear_button)
        for keys, slot in (("Ctrl+Z", self.undo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Y", self.redo)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
        self.hint = note_label(TOOL_HINTS[Tool.HAND])
        row, self.speed, self.run_button, self.reset_button, self.clock = run_row(self)
        self.run_button.toggled.connect(self._on_run)
        self.reset_button.setToolTip("<p>Back to t = 0, at rest and still.</p>")
        self.reset_button.clicked.connect(self.reset)
        self.live_text = LiveLabel(wrap=True)
        self.live_text.setMinimumHeight(2 * self.live_text.fontMetrics().lineSpacing())

        self.whirl = WhirlView()
        self.forces = FreeBodyView(name="The forces on the picked part", tip=FORCES_TIP)
        self.forces_note = note_label()
        body = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(body)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.whirl, 3)
        h.addWidget(column(self.forces_note, self.forces, stretch=False), 2)
        body.setMinimumHeight(170)
        body.setMaximumHeight(260)
        self.canvas.setMinimumHeight(150)

        self.table = _table(["Mode", "f (Hz)", "ζ", "Log dec δ", "Whirl"], TABLE_TIP)
        self.table.itemSelectionChanged.connect(self._on_row)
        self.readout = readout_label()

        # --- right
        self.campbell_note = note_label()
        self.campbell = plot("Frequency", "Hz", "Speed (rpm)", None, height=220)
        self.zeta_note = note_label()
        self.zeta_plot = plot("Damping ζ", "%", "Speed (rpm)", None, height=160)
        self.response_note = note_label()
        self.bode = plot("Orbit", "µm", "Speed (rpm)", None, log_y=True)
        self.lag_plot = plot("Lag", "°", "Speed (rpm)", None)
        self.assembly_note = note_label()
        self.assembly_view = QtWidgets.QTextBrowser()
        self.assembly_view.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)
        self.assembly_view.setToolTip(ASSEMBLY_TIP)
        self.notes = theory(NOTES_HTML)
        legend = add_legend(self.campbell, offset=(10, 10))
        self.curves: dict[str, pg.PlotCurveItem | pg.PlotDataItem] = {}
        for name, p in (
            ("forward", self.campbell),
            ("backward", self.campbell),
            ("one_x", self.campbell),
            ("z_forward", self.zeta_plot),
            ("z_backward", self.zeta_plot),
            ("orbit", self.bode),
            ("lag", self.lag_plot),
        ):
            # a PlotDataItem on the log axis: a bare PlotCurveItem ignores the log mode
            self.curves[name] = pg.PlotDataItem() if name == "orbit" else pg.PlotCurveItem(connect="finite")
            p.addItem(self.curves[name])
        legend.addItem(self.curves["forward"], "Forward whirl")
        legend.addItem(self.curves["backward"], "Backward whirl")
        legend.addItem(self.curves["one_x"], "1X: the shaft's speed")
        self.criticals = pg.PlotDataItem(pen=None, symbol="o", symbolSize=10)
        self.damped_criticals = pg.PlotDataItem(pen=None, symbol="o", symbolSize=10)
        self.campbell.addItem(self.criticals)
        self.campbell.addItem(self.damped_criticals)
        self.points = {  # the run's own 1X points: this rotor's, and those before a change
            (name, stale): pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
            for name in ("orbit", "lag")
            for stale in (False, True)
        }
        for (name, _), item in self.points.items():
            (self.bode if name == "orbit" else self.lag_plot).addItem(item)
        response_legend = add_legend(self.bode, offset=(-10, 10))
        response_legend.addItem(self.curves["orbit"], "Steady")
        response_legend.addItem(self.points[("orbit", False)], "The run, a revolution a dot")
        self.speed_lines = [pg.InfiniteLine(angle=90) for _ in range(4)]
        for line, p in zip(self.speed_lines, (self.campbell, self.zeta_plot, self.bode, self.lag_plot)):
            p.addItem(line, ignoreBounds=True)
        self.zero_line = pg.InfiniteLine(angle=0, pos=0.0)
        self.onset_line = pg.InfiniteLine(angle=90)
        for line in (self.zero_line, self.onset_line):
            self.zeta_plot.addItem(line, ignoreBounds=True)
        self.critical_lines = [pg.InfiniteLine(angle=90) for _ in range(6)]
        for line in self.critical_lines:
            self.bode.addItem(line, ignoreBounds=True)
        self.sweep_result: Sweep | None = None  # worked out when a tab needs it (None: not since a change)
        self.response: tuple[np.ndarray, np.ndarray] | None = None  # the steady response (rpm, Q)
        self.error = ""
        # The sweeps on the worker after a control's change (~200 ms; #409 P-8), at once for a trial or a setup
        # (`_now`). `_change` counts the changes that make them stale: a result for an older one is dropped.
        self.sweeper = Recompute(self._on_sweep, self)
        self.responder = Recompute(self._on_responses, self)
        self._change = 0
        self._now = 0
        self._asked = {"sweep": -1, "response": -1}  # the change each was last asked for
        self._got = {"sweep": -1, "response": -1}  # and the change its last result was for

        self.tabs = QtWidgets.QTabWidget()
        panels = (
            column(self.campbell_note, self.campbell, self.zeta_note, self.zeta_plot, stretch=False),
            column(self.response_note, self.bode, self.lag_plot, stretch=False),
            column(self.assembly_note, self.assembly_view, stretch=False),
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
        v.addWidget(body, 2)
        v.addWidget(self.table, 0)
        v.addWidget(self.readout, 0)
        three_panes(
            self, column(self.props, model, run, self.trials, self.challenge), centre, self.tabs
        )  # the system first

        bound = self.bindings
        bound.bind("rpm", self.rpm)
        bound.bind("ramp", self.ramp)
        bound.bind("top_rpm", self.top_rpm)
        bound.bind("matrix", self.matrix, choices=MATRICES)
        bound.bind("tab", self.tabs)
        bound.changed.connect(self._on_field)

        self.loop = FrameLoop(self, "Rotor builder", self._tick, self._runs, self._sim_t)
        self._on_tool(0)
        self._on_disc_kind(self.disc_kind.currentIndex())
        self.apply_trial(OPENING, keep_history=False)  # at rest until handled: Start runs it up
        self.apply_theme()

    # ------------------------------------------------------------- the state
    @property
    def rotor(self) -> Rotor:
        return self.state.rotor

    @property
    def assembly(self) -> Assembly | None:
        a = view.solved(self.rotor)
        return None if isinstance(a, str) else a

    @property
    def omega(self) -> float:
        """The speed now (rad/s): the run's, or the one it heads for if it can't run."""
        return self.live.omega if self.live is not None else self.state.rpm * RPM

    @property
    def rpm_now(self) -> float:
        return self.omega / RPM

    @property
    def result(self):
        m = view.modes_at(self.rotor, round(self.rpm_now, 1))
        return None if isinstance(m, str) else m

    @property
    def picked(self) -> Selection | None:
        return self.state.picked

    def practice_state(self) -> BuilderState:
        """The page's settings, as a trial: what a practice spec checks, and Defaults puts back."""
        return self.bindings.read(self.state.with_(name="", note="", predict=None, grid=self.canvas.grid))

    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(BuilderState("", "", **setup))

    def apply_trial(self, t: BuilderState, keep_history: bool = True) -> None:
        """A setup: its rotor, set going as it says (at rest, run up, at speed or in its mode), from t = 0."""
        self._now += 1  # a trial's sweeps at once: the reader waits for the whole setup (and tests read it)
        try:
            if keep_history and t.rotor != self.rotor:
                self.edits.record(self.rotor)
            self.trials.show_note(t.note)
            self.state = t.with_(name="", note="", predict=None)
            self.bindings.write(self.state)
            self.canvas.grid = t.grid
            set_quietly(self.grid, int(np.argmin([abs(g - t.grid) for g in GRIDS])))
            self.live = view.live(self.state)
            self.display.reset()
            self._stale()
            self._show_rotor(selection=t.picked, fit=True)
            self._run(t.start is not Start.REST and self.live is not None)
        finally:
            self._now -= 1

    # ------------------------------------------------------------- editing
    def _set_rotor(
        self, rotor: Rotor, record: bool = True, selection: Selection | None = None, fit: bool = True
    ) -> None:
        """The rotor edited: its run carries on, or stops at rest if its mesh or its parts' places changed."""
        if record and rotor != self.rotor:
            self.edits.record(self.rotor)
        picked = selection if selection is not None else self.state.picked
        if picked is not None and not rotor.holds(picked):
            picked = None
        self.state = self.state.with_(rotor=rotor, picked=picked)
        self._stale()
        if isinstance(view.solved(rotor), str):
            self.live = None
            if self.running:
                self._run(False)
        elif self.live is None:
            self.live = view.live(self.state.with_(start=Start.REST))
        else:
            carried = self.live.set_rotor(rotor)
            self.display.reset()
            if not carried and self.running:
                self._run(False)
        self._show_rotor(selection=selection, fit=fit)

    def _stale(self) -> None:
        """The sweeps no longer the rotor's."""
        self.sweep_result, self.response = None, None
        self._change += 1

    def _show_rotor(self, selection: Selection | None = None, fit: bool = True) -> None:
        """Everything the rotor shows, after it changed."""
        r = self.rotor
        set_quietly(self.theory, THEORIES.index(r.theory))
        set_quietly(self.gravity, 0 if r.gravity else 1)
        set_quietly(self.internal, r.internal * 1e6)
        if selection is not None and not r.holds(selection):
            selection = None
        self.canvas.selection = selection
        self.canvas.set_rotor(r, fit=fit)
        self.whirl.set_rotor(r)
        self._fit_probe()
        self._fill_props()
        self._fill_table(force=True)
        self.undo_button.setEnabled(self.edits.can_undo)
        self.redo_button.setEnabled(self.edits.can_redo)
        self._draw_live()
        self._draw_tab()

    def undo(self) -> None:
        if (back := self.edits.undo(self.rotor)) is not None:
            self._set_rotor(back, record=False)

    def redo(self) -> None:
        if (forward := self.edits.redo(self.rotor)) is not None:
            self._set_rotor(forward, record=False)

    def clear(self) -> None:
        self._set_rotor(Rotor(theory=self.rotor.theory, gravity=self.rotor.gravity))

    def _on_edit(self, rotor: Rotor, selection) -> None:
        self._set_rotor(rotor, selection=selection, fit=rotor.length != self.rotor.length)

    def _on_selected(self, selection) -> None:
        if selection is not None:
            self.state = self.state.with_(picked=selection)
        self._fill_props()
        self._draw_live()
        self._draw_tab()

    def _on_tool(self, index: int) -> None:
        tool = TOOLS[index]
        self.canvas.set_tool(tool)
        self.disc_kind.setVisible(tool is Tool.DISC)
        self.bearing_tool_kind.setVisible(tool is Tool.BEARING)
        self.hint.setText(TOOL_HINTS[tool])

    def _on_disc_kind(self, index: int) -> None:
        if index > 0:
            self.canvas.template["disc"] = DISC_LIBRARY[index - 1].at(0.0)

    def _on_bearing_tool_kind(self, index: int) -> None:
        b = self.canvas.template["bearing"]
        assert isinstance(b, Bearing), "the bearing tool's template"
        self.canvas.template["bearing"] = dataclasses.replace(b, kind=BEARING_KINDS[index])

    def _on_grid(self, index: int) -> None:
        self.canvas.grid = GRIDS[index]
        self.state = self.state.with_(grid=GRIDS[index])
        self.canvas.draw()

    def _on_model(self) -> None:
        rotor = dataclasses.replace(
            self.rotor,
            theory=THEORIES[self.theory.currentIndex()],
            gravity=GRAVITY if self.gravity.currentIndex() == 0 else 0.0,
            internal=self.internal.value() * 1e-6,
        )
        if rotor != self.rotor:
            self._set_rotor(rotor, selection=self.canvas.selection, fit=False)

    def _on_field(self, name: str) -> None:
        self.state = self.bindings.read(self.state)
        if self.live is not None:
            if name == "rpm":
                self.live.set_speed(self.state.rpm)
            elif name == "ramp":
                self.live.set_ramp(self.state.ramp)
        if name == "top_rpm":
            self._stale()
        self._draw_live()
        self._draw_tab()

    def _fit_probe(self) -> None:
        """The probe's box sized to the nodes, on the node plotted."""
        nodes = max(self.rotor.nodes.size, 1)
        self.probe.blockSignals(True)
        self.probe.setMaximum(nodes)
        self.probe.setValue(view.probe_at(self.state) + 1)
        self.probe.blockSignals(False)

    def _on_probe(self) -> None:
        self.state = self.state.with_(probe=self.probe.value() - 1)
        if self.tabs.currentIndex() == TAB_RESPONSE:
            self._draw_response()

    # ------------------------------------------------------------- the parts' boxes
    def _selected(self, kind: str) -> int | None:
        sel = self.canvas.selection
        return sel[1] if sel is not None and sel[0] == kind else None

    def _on_section_box(self) -> None:
        k = self._selected("section")
        if k is None:
            return
        p = self.props
        outer = p.outer.value() / 1000
        s = Section(
            p.length.value() / 1000,
            outer,
            min(p.inner.value() / 1000, 0.95 * outer),
            MATERIALS[p.material.currentIndex()],
            p.elements.value(),
        )
        if s != self.rotor.sections[k]:
            new = self.rotor.replace_section(k, s)
            self._set_rotor(new, selection=("section", k), fit=new.length != self.rotor.length)

    def _on_add_section(self) -> None:
        self._set_rotor(self.rotor.with_section(), selection=("section", len(self.rotor.sections)))

    def _clamp(self, z: float) -> float:
        return float(np.clip(z, 0.0, self.rotor.length))

    def _on_disc_box(self) -> None:
        i = self._selected("disc")
        if i is None:
            return
        p = self.props
        d = Disc(
            self._clamp(p.disc_z.value()),
            p.disc_mass.value(),
            p.ip.value(),
            p.id.value(),
            p.diameter.value() / 1000,
            p.thickness.value() / 1000,
            unbalance=p.unbalance.value() * 1e-6,
            unbalance_angle=math.radians(p.heavy.value()),
        )
        old = self.rotor.discs[i]
        if (d.mass, d.ip, d.id, d.diameter, d.thickness) == (old.mass, old.ip, old.id, old.diameter, old.thickness):
            d = dataclasses.replace(d, name=old.name)
        if d != old:
            self.canvas.template["disc"] = d
            self._set_rotor(self.rotor.replace_part("disc", i, d), selection=("disc", i), fit=False)

    def _on_library(self, index: int) -> None:
        i = self._selected("disc")
        if i is None or index == 0:
            return
        old = self.rotor.discs[i]
        d = DISC_LIBRARY[index - 1].at(old.z)
        self.canvas.template["disc"] = d
        self._set_rotor(self.rotor.replace_part("disc", i, d), selection=("disc", i), fit=False)

    def _on_bearing_box(self) -> None:
        sel = self.canvas.selection
        if sel is None or sel[0] not in ("bearing", "pedestal"):
            return
        i = sel[1]
        p = self.props
        old = self.rotor.bearings[i]
        kind = BEARING_KINDS[p.bearing_kind.currentIndex()]
        z = self._clamp(p.bearing_z.value())
        film = JournalBearing(
            p.film_length.value() / 1000,
            p.film_diameter.value() / 1000,
            p.clearance.value() * 1e-6,
            p.viscosity.value() / 1000,
            0.0,
        )
        if kind is BearingKind.FILM and old.kind is not BearingKind.FILM:
            film = dataclasses.replace(film, diameter=self.rotor.outer_at(z))
        try:
            magnet = dataclasses.replace(
                old.magnet,
                gap=p.gap.value() / 1000,
                bias=p.bias.value(),
                kp=p.kp.value(),
                ki=p.ki.value(),
                kd=p.kd.value(),
                amplifier_hz=p.amplifier.value(),
            )
        except ValueError:
            magnet = old.magnet
        b = Bearing(
            z,
            kind,
            p.kxx.value() * 1e6,
            p.kyy.value() * 1e6,
            p.kxy.value() * 1e6,
            p.kyx.value() * 1e6,
            p.cxx.value() * 1e3,
            p.cyy.value() * 1e3,
            film,
            magnet,
            Pedestal(
                p.ped_mx.value(),
                p.ped_my.value(),
                p.ped_kx.value() * 1e6,
                p.ped_ky.value() * 1e6,
                p.ped_cx.value() * 1e3,
                p.ped_cy.value() * 1e3,
            )
            if p.on_pedestal.isChecked()
            else None,
        )
        if b != old:
            other = self.rotor.part_at("bearing", z)
            if other is not None and other != i:  # two bearings can't share a place
                b = dataclasses.replace(b, z=old.z)
            self.canvas.template["bearing"] = dataclasses.replace(b, pedestal=None)  # a new one goes on the ground
            picked = sel if b.pedestal is not None else ("bearing", i)
            self._set_rotor(self.rotor.replace_part("bearing", i, b), selection=picked, fit=False)

    def _on_seal_box(self) -> None:
        i = self._selected("seal")
        if i is None:
            return
        p = self.props
        s = Seal(
            self._clamp(p.seal_z.value()),
            p.seal_k.value() * 1e6,
            p.seal_c.value() * 1e3,
            p.swirl.value(),
            p.seal_mass.value(),
        )
        if s != self.rotor.seals[i]:
            self.canvas.template["seal"] = s
            self._set_rotor(self.rotor.replace_part("seal", i, s), selection=("seal", i), fit=False)

    # ------------------------------------------------------------- filling in
    def _fill_props(self) -> None:
        p = self.props
        sel = self.canvas.selection
        if sel is None:
            p.show_form(p.empty)
            p.remove.setEnabled(False)
            return
        kind, i = sel
        p.remove.setEnabled(kind != "section" or len(self.rotor.sections) > 1)
        top = self.rotor.length
        for at in (p.disc_z, p.bearing_z, p.seal_z):
            at.setMaximum(top)
        if kind == "section":
            s = self.rotor.sections[i]
            for box, value in (
                (p.length, s.length * 1000),
                (p.outer, s.outer * 1000),
                (p.inner, s.inner * 1000),
                (p.material, [m.name for m in MATERIALS].index(s.material.name)),
                (p.elements, s.elements),
            ):
                set_quietly(box, value)
            a = self.rotor.ends[i]
            p.section_info.setText(
                f"From z = {sig(a, 4)} to {sig(a + s.length, 4)} m: A = {number(s.area * 1e6, 4)} mm², I = "
                f"{number(s.inertia * 1e12, 4)} mm⁴, {sig(s.mass, 4)} kg, L/D = {sig(s.length / s.outer)}."
            )
            p.section.setTitle(f"Section {i + 1}")
            p.show_form(p.section)
        elif kind == "disc":
            d = self.rotor.discs[i]
            names = [t.name for t in DISC_LIBRARY]
            for box, value in (
                (p.disc_z, d.z),
                (p.library, names.index(d.name) + 1 if d.name in names else 0),
                (p.disc_mass, d.mass),
                (p.ip, d.ip),
                (p.id, d.id),
                (p.diameter, d.diameter * 1000),
                (p.thickness, d.thickness * 1000),
                (p.unbalance, d.unbalance * 1e6),
                (p.heavy, math.degrees(d.unbalance_angle)),
            ):
                set_quietly(box, value)
            p.disc.setTitle(f"Disk {i + 1}")
            p.show_form(p.disc)
        elif kind in ("bearing", "pedestal"):
            b = self.rotor.bearings[i]
            ped = b.pedestal if b.pedestal is not None else Pedestal()
            for box, value in (
                (p.bearing_z, b.z),
                (p.bearing_kind, BEARING_KINDS.index(b.kind)),
                (p.kxx, b.kxx / 1e6),
                (p.kyy, b.kyy / 1e6),
                (p.kxy, b.kxy / 1e6),
                (p.kyx, b.kyx / 1e6),
                (p.cxx, b.cxx / 1e3),
                (p.cyy, b.cyy / 1e3),
                (p.film_length, b.film.length * 1000),
                (p.film_diameter, b.film.diameter * 1000),
                (p.clearance, b.film.clearance * 1e6),
                (p.viscosity, b.film.viscosity * 1000),
                (p.gap, b.magnet.gap * 1000),
                (p.bias, b.magnet.bias),
                (p.kp, b.magnet.kp),
                (p.ki, b.magnet.ki),
                (p.kd, b.magnet.kd),
                (p.amplifier, b.magnet.amplifier_hz),
                (p.ped_mx, ped.mx),
                (p.ped_my, ped.my),
                (p.ped_kx, ped.kx / 1e6),
                (p.ped_ky, ped.ky / 1e6),
                (p.ped_cx, ped.cx / 1e3),
                (p.ped_cy, ped.cy / 1e3),
            ):
                set_quietly(box, value)
            set_quietly(p.on_pedestal, b.pedestal is not None)
            p.show_kind(b.kind)
            p.show_pedestal(b.pedestal is not None)
            p.bearing_info.setText(self._bearing_info(i))
            p.bearing.setTitle(f"Bearing {i + 1}" + (" and its pedestal" if b.pedestal is not None else ""))
            p.show_form(p.bearing)
        else:
            seal = self.rotor.seals[i]
            for box, value in (
                (p.seal_z, seal.z),
                (p.seal_k, seal.k / 1e6),
                (p.seal_c, seal.c / 1e3),
                (p.swirl, seal.swirl),
                (p.seal_mass, seal.mass),
            ):
                set_quietly(box, value)
            p.seal.setTitle(f"Seal {i + 1}")
            p.show_form(p.seal)

    def _bearing_info(self, i: int) -> str:
        b = self.rotor.bearings[i]
        if b.kind is BearingKind.FILM:
            if self.assembly is None:
                return ""
            w = self.assembly.loads[i]
            st = film_state(b.film, w, self.omega)
            return f"Load {sig(w, 4)} N; at the speed, ε = {st.eccentricity:.3f}."
        if b.kind is BearingKind.MAGNET:
            m = b.magnet
            margin = m.current_gain * m.kp - m.negative_stiffness
            return (
                f"k<sub>m</sub> = {fmt(m.negative_stiffness, 'N/m')}, k<sub>i</sub>k<sub>p</sub> − k<sub>m</sub> = "
                f"{fmt(margin, 'N/m')}" + (" (too weak: it can't hold the journal)." if margin <= 0 else ".")
            )
        return ""

    # ------------------------------------------------------------- the modes: a click starts one
    def _fill_table(self, force: bool = False) -> None:
        """The modes at the speed now (again only once the speed has moved `MODES_AGAIN` since, at most every
        `TABLE_EVERY` s; or `force`)."""
        rpm = self.rpm_now
        now = time.perf_counter()
        if not force and (
            abs(rpm - self._table_rpm) <= MODES_AGAIN * max(self._table_rpm, 100.0)
            or now - self._table_at < TABLE_EVERY
        ):
            return
        self._table_rpm, self._table_at = rpm, now
        rows = view.mode_rows(self.rotor, round(rpm, 1))
        m = self.result
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(rows))
        for i, texts in enumerate(rows):
            for col, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if col in (2, 3) and m is not None and m.zeta[i] < 0:
                    item.setForeground(QtGui.QColor(colors.force))
                t.setItem(i, col, item)
        if rows:
            t.selectRow(min(self.state.mode, len(rows) - 1))
        t.blockSignals(False)
        shown = sum(t.rowHeight(i) for i in range(min(len(rows), 4))) if rows else 0
        t.setFixedHeight(t.horizontalHeader().height() + shown + 2 * t.frameWidth() + 2)
        self.readout.setText(paint(view.summary(self.rotor, round(rpm, 1))))

    def _on_row(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.start_mode(rows[0].row())

    def start_mode(self, mode: int) -> None:
        """The rotor set whirling in a mode at the speed now, from its full swing."""
        self._touched()
        self.state = self.state.with_(mode=mode)
        if self.live is not None and self.live.swing(mode, view.TAP_REACH):
            self.display.reset()
            self._run(True)
        self._draw_live()

    # ------------------------------------------------------------- the hand
    def _touched(self) -> None:
        if self._handled_at is None:
            self._handled_at = self._run_time

    def _on_grabbed(self, node: int) -> None:
        self._touched()
        self._grab_gain = self.canvas_gain()

    def canvas_gain(self) -> float:
        """How many times larger the side view draws the motion now."""
        if self.live is None:
            return 1.0
        return view.SWING * self.canvas.height_m / view.recent_reach(self.live)

    def _on_pulled(self, node: int, dy: float) -> None:
        if self.live is None:
            return
        self.live.push(node, view.hand_force(self.live, node, dy / self._grab_gain))
        if not self.running:
            self._run(True)  # a push sets it going
        self._draw_live()

    def _on_released(self) -> None:
        if self.live is None:
            return
        self.live.push(0, 0j)
        self.display.reset()

    def _on_tapped(self, node: int) -> None:
        self._touched()
        if self.live is None:
            return
        impulse = view.tap_impulse(self.live, node)
        if impulse == 0:
            return
        self.live.tap(node, impulse)
        self.display.reset()
        if not self.running:
            self._run(True)

    # ------------------------------------------------------------- the run
    def _runs(self) -> bool:
        return self.running and self.live is not None and not self.live.tripped

    def _tick(self, dt: float) -> None:
        if self.canvas._drag is None:  # not while a part is dragged to a new place
            super()._tick(dt)

    def _run_t(self) -> float:
        return self._run_time

    def _sim_t(self) -> float:
        return self.live.t if self.live is not None else 0.0

    def _advance(self, seconds: float) -> None:
        if self.live is not None:
            self.live.advance(seconds)
            if self.live.tripped and self.running:
                self._run(False)
        self._run_time += seconds

    def _measure(self) -> None:
        self._fill_table()

    def _run(self, on: bool) -> None:
        if on:
            self.run_button.set_running(True)
        elif self.live is None or self.live.t == 0.0:
            self.run_button.rest()
        else:
            self.run_button.set_running(False)
        self._on_run(on)

    def reset(self) -> None:
        """Back to t = 0, still and at rest, waiting; the run's points go with it."""
        self.live = view.live(self.state.with_(start=Start.REST))
        self.display.reset()
        self.running = False
        self.run_button.rest()
        self._fill_table(force=True)
        self._draw_live()
        self._draw_tab()

    def frame_context(self) -> str:
        r = self.rotor
        return (
            f"{len(r.sections)} sections, {len(r.discs)} disks, {len(r.bearings)} bearings, {r.nodes.size} nodes, "
            f"{sig(self.rpm_now, 4)} rpm"
        )

    # ------------------------------------------------------------- drawing
    @coalesce.coalesced
    def _draw_live(self, frame: bool = False) -> None:
        """What moves: the side view, the 3D view, the free body, the clock and the readout."""
        sv = view.side_view(self.state, self.live, self.display, self.canvas.height_m)
        c = self.canvas
        c.q, c.strokes, c.pushes = sv.q, sv.strokes, sv.pushes
        c.draw()
        self.whirl.show(view.whirl_view(self.live))
        body, what = view.free_body(self.state, self.live, self.display)
        self.forces.show(body if body is not None else _still())
        self.forces_note.setText(what)
        self.clock.setText(f"t = {sig(self.live.t if self.live is not None else 0.0, 4)} s")
        self.live_text.setText(sv.text)
        for line in self.speed_lines:
            line.setPos(self.rpm_now)
        if self.tabs.currentIndex() == TAB_RESPONSE:  # the run's points, as it runs
            self._draw_points()

    @coalesce.coalesced
    def _draw_tab(self, *_: object) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_CAMPBELL:
            self._draw_campbell()
        elif i == TAB_RESPONSE:
            self._draw_response()
        elif i == TAB_ASSEMBLY:
            self._draw_assembly()

    # ------------------------------------------------------------- the sweeps, on the worker
    def _sweep(self) -> Sweep | None:
        """The sweep, worked out if it isn't since the last change (on the worker unless a trial is being set up:
        None meanwhile, `_waiting`)."""
        if self.sweep_result is None and self.assembly is not None:
            self._ask("sweep", self.sweeper, functools.partial(view.swept, self.rotor, self.state.top_rpm))
        return self.sweep_result

    def _responses(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.response is None and self.assembly is not None:
            self._ask("response", self.responder, functools.partial(view.steady, self.rotor, self.state.top_rpm))
        return self.response

    def _ask(self, what: str, worker: Recompute, job) -> None:
        change = self._change
        if self._now:
            self._asked[what] = change
            worker.now(functools.partial(_tagged, change, job))
        elif self._asked[what] != change:  # once a change: a redraw meanwhile doesn't start it again
            self._asked[what] = change
            worker.request(functools.partial(_tagged, change, job))

    def _waiting(self, what: str) -> bool:
        """`what`'s result is being worked out on the worker: its tab keeps what it last drew."""
        return self.assembly is not None and self._asked[what] == self._change != self._got[what]

    def _on_sweep(self, tagged) -> None:
        change, result = tagged
        if change != self._change:
            return  # for a rotor since changed
        self.sweep_result = result if isinstance(result, Sweep) else None
        self.error = result if isinstance(result, str) else ""
        self._got["sweep"] = change
        if not self._now:
            self._draw_tab()
            settle_plots(self)

    def _on_responses(self, tagged) -> None:
        change, result = tagged
        if change != self._change:
            return
        self.response = result if not isinstance(result, str) else None
        self.error = result if isinstance(result, str) else self.error
        self._got["response"] = change
        if not self._now:
            self._draw_tab()
            settle_plots(self)

    def _clear(self, *names: str) -> None:
        for name in names:
            self.curves[name].setData([], [])

    def _draw_campbell(self) -> None:
        s = self._sweep()
        if s is None and self._waiting("sweep"):
            self.campbell_note.setText(WORKING)
            return
        if s is None:
            self._clear("forward", "backward", "one_x", "z_forward", "z_backward")
            for item in (self.criticals, self.damped_criticals):
                item.setData([], [])
            self.onset_line.hide()
            a = view.solved(self.rotor)
            self.campbell_note.setText(a if isinstance(a, str) else self.error)
            self.zeta_note.setText("")
            return
        cv = view.campbell_view(self.state, s, self.rpm_now)
        self.curves["forward"].setData(*cv.forward)
        self.curves["backward"].setData(*cv.backward)
        self.curves["one_x"].setData(*cv.one_x)
        self.criticals.setData(*cv.sharp)
        self.damped_criticals.setData(*cv.soft)
        self.curves["z_forward"].setData(*cv.zeta_forward)
        self.curves["z_backward"].setData(*cv.zeta_backward)
        for p in (self.campbell, self.zeta_plot):
            p.setXRange(0.0, cv.top, padding=0)
        self.campbell.setYRange(0.0, cv.hz_top, padding=0)
        self.zeta_plot.setYRange(*cv.zeta_range, padding=0)
        self.onset_line.setVisible(cv.onset is not None)
        if cv.onset is not None:
            self.onset_line.setPos(cv.onset)
        self.campbell_note.setText(cv.note)
        self.zeta_note.setText(cv.zeta_note)

    def _draw_response(self) -> None:
        curve = self._responses()
        s = self._sweep()
        if curve is None and self._waiting("response"):
            self.response_note.setText(WORKING)
            return
        rv = view.response_view(self.state, self.live, curve, s)
        if rv.rpm.size:
            self.curves["orbit"].setData(rv.rpm, np.maximum(rv.orbit, 1e-6))
            self.curves["lag"].setData(rv.rpm, rv.lag)
            peak = float(rv.orbit.max())
            if peak > 0:
                self.bode.setYRange(math.log10(peak) - 3, math.log10(peak) + 0.3, padding=0)
        else:
            self._clear("orbit", "lag")
        self.bode.getAxis("left").enableAutoSIPrefix(False)
        for p in (self.bode, self.lag_plot):
            p.setXRange(0.0, rv.top, padding=0)
        self.lag_plot.setYRange(0.0, 360.0, padding=0)
        for line in self.critical_lines:
            line.hide()
        for line, (rpm, forward) in zip(self.critical_lines, rv.criticals):
            line.setPos(rpm)
            line.setPen(pg.mkPen(colors.force if forward else colors.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
            line.show()
        self.response_note.setText(rv.note)
        self._draw_points(rv)

    def _draw_points(self, rv=None) -> None:
        """The run's own points on the Response tab (each frame as it runs)."""
        if rv is None:
            points = view.run_points(self.state, self.live, view.probe_at(self.state))
        else:
            points = rv.points
        for stale in (False, True):
            these = [p for p in points if p.stale == stale]
            rpm = np.concatenate([p.rpm for p in these]) if these else np.zeros(0)
            size = np.concatenate([p.orbit for p in these]) if these else np.zeros(0)
            lags = np.concatenate([p.lag for p in these]) if these else np.zeros(0)
            self.points[("orbit", stale)].setData(rpm, np.maximum(size, 1e-6))
            self.points[("lag", stale)].setData(rpm, lags)

    def _draw_assembly(self) -> None:
        av = view.assembly_view(self.state, self.rpm_now)
        self.assembly_note.setText(av.note)
        self.assembly_view.setHtml(blocks_html(av.blocks))

    def apply_theme(self) -> None:
        self.canvas.apply_theme()
        self.whirl.apply_theme()
        mute(self.hint)
        dash, dot = QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine
        for name in ("forward", "z_forward"):
            self.curves[name].setPen(pg.mkPen(colors.mode[0], width=2))
        for name in ("backward", "z_backward"):
            self.curves[name].setPen(pg.mkPen(colors.mode[1], width=2, style=dash))
        self.curves["one_x"].setPen(pg.mkPen(colors.force, width=1.5))
        self.curves["orbit"].setPen(pg.mkPen(colors.strong, width=2))
        self.curves["lag"].setPen(pg.mkPen(colors.strong, width=2))
        self.criticals.setSymbolBrush(pg.mkBrush(colors.force))
        self.criticals.setSymbolPen(None)
        self.damped_criticals.setSymbolBrush(None)
        self.damped_criticals.setSymbolPen(pg.mkPen(colors.force, width=1.5))
        for (_, stale), item in self.points.items():
            item.setSymbolBrush(pg.mkBrush(colors.grey if stale else colors.fit))
            item.setSymbolPen(None)
        for line in self.speed_lines:
            line.setPen(pg.mkPen(colors.grey, width=1.5, style=dash))
        for line in self.critical_lines:
            line.setPen(pg.mkPen(colors.force, width=1, style=dot))
        self.zero_line.setPen(pg.mkPen(colors.muted, width=1))
        self.onset_line.setPen(pg.mkPen(colors.force, width=1.5))
        self._fill_table(force=True)
        self._draw_live()
        self._draw_tab()


def _tagged(change: int, job):
    """`job()` with the change it was asked for, so a result for a rotor since changed is dropped."""
    return change, job()
