"""The Frame builder page's view model (#478 Phase 4): its state, and what each panel shows of the frame and its live
run.

The reader builds a plane frame or truss on a grid (`core/frame.py`), and it runs live (`live_frame.LiveFrame`):
plucked by a hand on a node, tapped, shaken, edited as it runs. Each panel is one pure function of the state and
the run:

- `FrameState` is the page's state (its trials, problems and Defaults): the frame, the mode picked and how the run
  starts, the matrix the Assembly tab shows, the members' coloring, the shaker and the DOF the Response tab plots.
  `drive(state)` and `live(state)` turn it into the run's.
- `canvas_view`: the frame drawn now, its motion exaggerated (`Display`), each member shaded by its axial force
  or its bending moment, the supports' reactions as arrows.
- `assembly_view`: the global matrix (the picked element's share tinted, the struck DOFs grayed) and, under it,
  the picked element's own matrices, its T and Tᵀk'T (or the picked node's DOFs): blocks of text and matrices the
  page typesets.
- `response_view`: the receptance from the shaker's DOF to the plotted one, by the state space (exact) and the
  conventional real modes, the shaker's frequency on it, and the plotted DOF's live trace.
- `formulations_view`: each undamped mode beside the state space's, how complex it is, and the picked mode's
  shape in the complex plane.
- `mode_rows`, `summary`: the modes' table, and the frame's count of DOFs and modes.

**How big it's drawn** (`Display`, interaction logic): a frame's motion is millimeters on meters, so the canvas
exaggerates it, `SWING / START_REACH` times (80×) unless its largest move since the last pluck, tap, start or
edit would be drawn past `SWING` of the frame's size; then less. A decaying swing so shrinks on the canvas, and a
growing one grows until it fills it. The members' shading and the reactions' arrows are sized to their largest
since the last such event, the same way.

Working on it: Qt-free (the package's docstring); `tests/readiness/frame.py` and the Frame builder's smoke tests in
`tests/smoke/test_smoke_continuous.py` check the panels, and `tests/golden/frame_views.json` holds them for the port.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import numpy as np

from ..core.frame import (
    Assembly,
    Frame,
    FrameError,
    Kind,
    Modes,
    Theory,
    assemble,
    dof_label,
    member_curve,
    modes,
)
from ..core.frame_response import Formulations, formulations, frf, frf_grid
from ..core.practice import Prediction
from .live_frame import Drive, LiveFrame, first_hz
from .text import fmt, number, tint

EMPTY = Frame()
TAB_ASSEMBLY, TAB_RESPONSE, TAB_FORMULATIONS = range(3)
TABS = ("Assembly", "Response", "Formulations")
SWING = 0.08  # the largest move drawn, as a fraction of the frame's size
START_REACH = 1e-3  # m a meter of the frame's size: a start's, a tap's, and a held node's at rest, largest move
LEVELS = 4  # a member's force drawn in this many shades
POINTS = 16  # along a member, drawn
MODE_ROWS = 20  # modes listed at most
MATRIX_LIMIT = 90  # DOFs: beyond this the Assembly tab lists the free ones only
TRACE_PERIODS = 12  # of the first mode (or the drive's, if longer) on the Response tab's trace
ROLES = {"tension": "force", "compression": "mass.0", "bending": "mass.1"}
DOF_NAMES = ("u", "v", "θ")
MPD_FLOOR = 1e-6  # degrees: an MPD under this is shown as 0


class Matrix(Enum):
    K = "Stiffness K"
    M = "Mass M"
    C = "Damping C"


MATRICES = tuple(Matrix)


class Color(Enum):
    PLAIN = "Plain"
    AXIAL = "Axial force"
    BENDING = "Bending moment"


COLORS = tuple(Color)


class Start(Enum):
    """How a trial (or Defaults) sets the frame going."""

    REST = "At rest"
    MODE = "In the mode picked"
    DAMPED = "In its damped (complex) mode"


@dataclass(frozen=True)
class FrameState:
    """The page's state (see the module)."""

    name: str
    note: str
    frame: Frame = EMPTY
    mode: int = 0  # the mode picked (from 0)
    start: Start = Start.MODE
    tab: int = TAB_ASSEMBLY
    picked: int | None = None  # the element shown under the Assembly tab's matrix (and tinted in it)
    matrix: Matrix = Matrix.K
    free_only: bool = False  # the Assembly tab lists only the free DOFs
    grid: float = 0.25  # m: new nodes snap to it
    color: Color = Color.BENDING
    shake: bool = False  # the shaker on
    drive_node: int | None = None  # None: the last node free to move along y (`default_drive`)
    drive_dof: int = 1  # 0 u, 1 v, 2 θ (a moment then)
    force: float = 100.0  # N (N·m on a turn)
    freq_hz: float = 10.0
    out: int | None = None  # the DOF the Response tab plots (None: the shaker's)
    predict: Prediction | None = None  # asked after play (Things to try)

    def with_(self, **changes) -> FrameState:
        return dataclasses.replace(self, **changes)


# ------------------------------------------------------------- the frame worked out once
@dataclass(frozen=True)
class Solved:
    assembly: Assembly
    result: Modes | None
    error: str


@lru_cache(maxsize=16)
def solved(frame: Frame) -> Solved:
    a = assemble(frame)
    try:
        return Solved(a, modes(frame, a), "")
    except FrameError as e:
        return Solved(a, None, str(e))


@lru_cache(maxsize=8)
def formulated(frame: Frame) -> Formulations | str:
    """Both models (`frame_response.formulations`), or why there are none."""
    s = solved(frame)
    if s.result is None:
        return s.error or "Nothing built yet."
    try:
        return formulations(frame, s.assembly, s.result)
    except FrameError as e:
        return str(e)


def size(frame: Frame) -> float:
    """The frame's size: its extent's larger side (m)."""
    x0, x1, y0, y1 = frame.extent()
    return max(x1 - x0, y1 - y0, 1e-3)


# ------------------------------------------------------------- the shaker and the run
def default_drive(frame: Frame) -> tuple[int, int]:
    """(node, DOF): v at the last node free to move so, else the first free DOF, else (0, 1)."""
    free = solved(frame).assembly.free
    for i in reversed(range(len(frame.nodes))):
        if free[3 * i + 1]:
            return i, 1
    dofs = np.flatnonzero(free)
    return (int(dofs[0]) // 3, int(dofs[0]) % 3) if dofs.size else (0, 1)


def drive_at(state: FrameState) -> tuple[int, int]:
    """The shaker's (node, DOF): the state's, or the default if its node is gone."""
    if state.drive_node is not None and state.drive_node < len(state.frame.nodes):
        return state.drive_node, state.drive_dof
    return default_drive(state.frame)


def out_at(state: FrameState) -> int:
    """The DOF the Response tab plots: the state's, or the shaker's if its node is gone."""
    if state.out is not None and state.out // 3 < len(state.frame.nodes):
        return state.out
    node, dof = drive_at(state)
    return 3 * node + dof


def drive(state: FrameState) -> Drive:
    node, dof = drive_at(state)
    return Drive(node, dof, state.force if state.shake else 0.0, state.freq_hz)


def mode_start(state: FrameState) -> tuple[np.ndarray, np.ndarray] | None:
    """The frame's displacement and velocity to start in the mode picked (its largest move `START_REACH` a meter of
    the frame's size): the undamped mode, at rest; or the state space's, each node at its own phase. None if the
    frame has no such mode."""
    s = solved(state.frame)
    r = s.result
    if r is None or state.mode >= r.hz.size:
        return None
    reach = START_REACH * size(state.frame)
    n = state.frame.n_dof
    if state.start is Start.DAMPED:
        forms = formulated(state.frame)
        if isinstance(forms, Formulations) and state.mode < len(forms.modes):
            m = forms.modes[state.mode]
            if m.shape is not None and m.pole is not None:
                top = _reach(m.shape)
                if top > 0:
                    psi = m.shape * (reach / top)
                    return psi.real.copy(), (m.pole * psi).real
    phi = r.shapes[:, state.mode]
    top = _reach(phi)
    if top <= 0:
        top = float(np.abs(phi[2::3]).max(initial=0.0)) * size(state.frame)  # a mode that only turns nodes
    if top <= 0:
        return None
    return phi * (reach / top), np.zeros(n)


def live(state: FrameState) -> LiveFrame:
    """The run the state sets going: at rest, or in its mode."""
    run = LiveFrame(state.frame, drive(state))
    if state.start is not Start.REST and (start := mode_start(state)) is not None:
        run.start(*start)
    return run


def tap_impulse(run: LiveFrame, node: int) -> tuple[float, float]:
    """A tap down (along x if the node can't move along y): an impulse that gives the frame the energy a pull of
    `START_REACH` a meter of its size would store there. (0, 0) if the node can't move."""
    if run.model is None:
        return 0.0, 0.0
    free = run.assembly.free
    along = 1 if free[3 * node + 1] else 0 if free[3 * node] else None
    if along is None:
        return 0.0, 0.0
    reach = START_REACH * size(run.frame)
    pulled = run.held_shape(node, (0.0, -reach) if along else (-reach, 0.0))
    assert pulled is not None, "the node moves along that DOF"
    stored = 0.5 * float(pulled @ run.assembly.K @ pulled)
    x = run.model.B[:, 3 * node + along]
    per = run._energies(x[None, :])[0][0]  # the kinetic energy of a unit impulse
    if stored <= 0 or per <= 0:
        return 0.0, 0.0
    j = -math.sqrt(stored / per)
    return (0.0, j) if along else (j, 0.0)


# ------------------------------------------------------------- how big it's drawn
class Display:
    """The canvas's exaggeration and its forces' scale (see the module): the largest of each since the last
    event (a pluck, a tap, a start, an edit, a reset)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.reach = 0.0  # m, the largest node move seen
        self.top = {"axial": 0.0, "bending": 0.0, "reaction": 0.0, "moment": 0.0}

    def gain(self, frame: Frame) -> float:
        """How many times the motion is drawn larger."""
        biggest = SWING * size(frame)
        return min(SWING / START_REACH, biggest / self.reach) if self.reach > 0 else SWING / START_REACH

    def see(self, q: np.ndarray, forces: np.ndarray, reactions: np.ndarray) -> None:
        self.reach = max(self.reach, _reach(q))
        members = forces[~np.isnan(forces[:, 0])] if forces.size else forces
        if members.size:
            self.top["axial"] = max(self.top["axial"], float(np.abs(members[:, 0]).max()))
            self.top["bending"] = max(self.top["bending"], float(np.abs(members[:, 1:]).max()))
        if reactions.size:
            self.top["reaction"] = max(self.top["reaction"], float(np.hypot(reactions[0::3], reactions[1::3]).max()))
            self.top["moment"] = max(self.top["moment"], float(np.abs(reactions[2::3]).max()))


def _reach(q: np.ndarray) -> float:
    """The largest node translation in q (real or complex, every DOF)."""
    return float(np.max(np.hypot(np.abs(q[0::3]), np.abs(q[1::3])), initial=0.0))


# ------------------------------------------------------------- the canvas
@dataclass(frozen=True)
class Stroke:
    """Members (or stretches of them) drawn in one shade: a theme role at `level` of `LEVELS`; NaN between."""

    role: str
    level: int
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Reaction:
    """A support's reaction on the frame at a node: its force (as a fraction of the largest since the last event,
    each way) and its moment (counterclockwise positive, a fraction too)."""

    node: int
    fx: float
    fy: float
    moment: float


@dataclass(frozen=True)
class CanvasView:
    q: np.ndarray  # every DOF's displacement, as drawn (exaggerated)
    gain: float
    strokes: tuple[Stroke, ...]
    reactions: tuple[Reaction, ...]
    text: str  # the live readout under the canvas


def canvas_view(state: FrameState, run: LiveFrame, display: Display) -> CanvasView:
    frame = run.frame
    q = run.displacements()
    forces = run.member_forces()
    reactions = run.reactions()
    display.see(q, forces, reactions)
    gain = display.gain(frame)
    drawn = q * gain
    strokes = _strokes(frame, drawn, forces, state.color, display) if run.model is not None else ()
    fixed = run.assembly.fixed
    rs = []
    for i in range(len(frame.nodes)):
        if not fixed[3 * i : 3 * i + 3].any():
            continue
        r = reactions[3 * i : 3 * i + 3]
        top, turn = display.top["reaction"], display.top["moment"]
        rs.append(
            Reaction(
                i,
                float(r[0] / top) if top > 0 else 0.0,
                float(r[1] / top) if top > 0 else 0.0,
                float(r[2] / turn) if turn > 0 and fixed[3 * i + 2] else 0.0,
            )
        )
    return CanvasView(drawn, gain, strokes, tuple(rs), _live_text(state, run, forces, gain))


def _strokes(frame: Frame, drawn: np.ndarray, forces: np.ndarray, color: Color, display: Display) -> tuple:
    if color is Color.PLAIN:
        return ()
    axial = color is Color.AXIAL
    top = display.top["axial" if axial else "bending"]
    if top <= 0:
        return ()
    bins: dict[tuple[str, int], list[np.ndarray]] = {}
    s = np.linspace(0.0, 1.0, POINTS)
    middle = 0.5 * (s[1:] + s[:-1])
    for k, e in enumerate(frame.elements):
        if not e.kind.member or e.j is None:
            continue
        if not axial and e.kind is not Kind.BEAM:
            continue
        x, y = member_curve(frame, k, drawn, POINTS)
        n, m1, m2 = forces[k]
        if axial:
            values = np.full(middle.size, n)
            role = np.where(values >= 0, ROLES["tension"], ROLES["compression"])
        else:
            values = m1 + (m2 - m1) * middle
            role = np.full(middle.size, ROLES["bending"])
        levels = np.ceil(np.abs(values) / top * LEVELS - 1e-9).astype(int).clip(0, LEVELS)
        for p in range(middle.size):
            if levels[p] == 0:
                continue
            bins.setdefault((str(role[p]), int(levels[p])), []).append(
                np.array([[x[p], y[p]], [x[p + 1], y[p + 1]], [np.nan, np.nan]])
            )
    out = []
    for (role_name, level), pieces in sorted(bins.items()):
        pts = np.concatenate(pieces)
        out.append(Stroke(role_name, level, pts[:, 0], pts[:, 1]))
    return tuple(out)


def _live_text(state: FrameState, run: LiveFrame, forces: np.ndarray, gain: float) -> str:
    if run.error:
        return run.error
    parts = [f"Drawn {number(gain, 2)} times larger."]
    members = forces[~np.isnan(forces[:, 0])] if forces.size else forces
    if members.size and state.color is not Color.PLAIN:
        if state.color is Color.AXIAL:
            k = int(np.argmax(np.abs(members[:, 0])))
            n = float(members[k, 0])
            parts.append(f"Largest axial force now {fmt(abs(n), 'N')} ({'tension' if n >= 0 else 'compression'}).")
        else:
            parts.append(f"Largest bending moment now {fmt(float(np.abs(members[:, 1:]).max()), 'N·m')}.")
    if run.held is not None:
        parts.append("Held: let go to pluck it.")
    elif state.shake:
        node, dof = drive_at(state)
        parts.append(f"Shaken at {dof_label(3 * node + dof)}, {number(state.freq_hz, 4)} Hz.")
    return " ".join(parts)


# ------------------------------------------------------------- the readout and the modes
def summary(state: FrameState) -> str:
    """The frame's count of nodes, elements, DOFs and modes (rich text; the error in the force's role)."""
    f = state.frame
    s = solved(f)
    a = s.assembly
    text = (
        f"{len(f.nodes)} nodes, {len(f.elements)} elements: {f.n_dof} DOFs, {int(a.fixed.sum())} held by supports, "
        f"{int(a.unused.sum())} unused, {int(a.free.sum())} free"
    )
    if s.result is not None:
        r = s.result
        if r.condensed:
            text += f", {r.condensed} of them massless (condensed out)"
        text += f": {r.hz.size} modes."
        if r.mechanisms:
            text += f" <b>{r.mechanisms} at 0 Hz</b>: a mechanism, or the frame isn't held."
    else:
        text += "." + (" " + tint("force", s.error) if s.error else "")
    return text


def mode_rows(state: FrameState) -> list[tuple[str, ...]]:
    """The modes' table: each mode's number, f, and its strain energy's shares (axial, bending, springs)."""
    r = solved(state.frame).result
    if r is None:
        return []
    rows = []
    for i in range(min(r.hz.size, MODE_ROWS)):
        if r.hz[i] > 0:
            rows.append((str(i + 1), number(float(r.hz[i]), 4), *(f"{100 * r.energy[j, i]:.0f} %" for j in range(3))))
        else:
            rows.append((str(i + 1), "0 (mechanism)", "", "", ""))
    return rows


# ------------------------------------------------------------- the Assembly tab
@dataclass(frozen=True)
class Block:
    """A paragraph (`text`, rich text) or a matrix to typeset (its rows', columns' names, cells to tint, rows and
    columns struck out)."""

    text: str = ""
    matrix: np.ndarray | None = None
    rows: tuple[str, ...] = ()
    cols: tuple[str, ...] = ()
    title: str = ""
    tint: np.ndarray | None = None
    struck_rows: np.ndarray | None = None
    struck_cols: np.ndarray | None = None


@dataclass(frozen=True)
class AssemblyView:
    note: str
    blocks: tuple[Block, ...]


def assembly_view(state: FrameState, node: int | None = None) -> AssemblyView:
    """The global matrix, then the picked element's own (or, with no element picked, node `node`'s DOFs)."""
    f = state.frame
    a = solved(f).assembly
    matrix = state.matrix
    A = {Matrix.K: a.K, Matrix.M: a.M, Matrix.C: a.C}[matrix]
    n = A.shape[0]
    if n == 0:
        return AssemblyView("", (Block("<p>Nothing built yet.</p>"),))
    picked = state.picked if state.picked is not None and state.picked < len(f.elements) else None
    tint = np.zeros((n, n), dtype=bool)
    if picked is not None:
        part = a.locals[picked]
        own = {Matrix.K: part.stiffness, Matrix.M: part.mass, Matrix.C: part.damping}[matrix]()
        dofs = list(part.dofs)
        tint[np.ix_(dofs, dofs)] = own != 0
    struck = ~a.free
    keep = a.free_dofs if state.free_only or n > MATRIX_LIMIT else np.arange(n)
    labels = tuple(dof_label(int(d)) for d in keep)
    idx = np.ix_(keep, keep)
    whole = Block(
        matrix=A[idx],
        rows=labels,
        cols=labels,
        title=matrix.name,
        tint=tint[idx],
        struck_rows=struck[keep],
        struck_cols=struck[keep],
    )
    lit = (
        f" Tinted: {f.elements[picked].kind.value.lower()} {picked + 1}'s share."
        if picked is not None
        else " Pick an element to tint its share and see its own matrices below."
    )
    unit = {Matrix.K: "N/m, N/rad and N·m/rad", Matrix.M: "kg and kg·m²", Matrix.C: "N·s/m and N·m·s/rad"}[matrix]
    note = (
        f"{matrix.value} over {'the free' if len(keep) < n else 'all ' + str(n)} DOFs ({unit}).{lit} "
        "Grayed and struck: held by a support, or unused."
    )
    if picked is not None:
        below = element_blocks(f, a, picked, matrix)
    elif node is not None and node < len(f.nodes):
        below = (Block(node_text(f, a, node)),)
    else:
        below = ()
    return AssemblyView(note, (whole, *below))


def element_blocks(frame: Frame, assembly: Assembly, k: int, matrix: Matrix) -> tuple[Block, ...]:
    """Element k: what it is, its own matrix, its T, and Tᵀ(matrix)T on the global DOFs it lands on."""
    e = frame.elements[k]
    part = assembly.locals[k]
    ends = f"node {e.i + 1}" + (f" to node {e.j + 1}" if e.j is not None else " to the ground")
    lines = [f"<p><b>{e.kind.value} {k + 1}</b>: {ends}."]
    if e.kind.member or e.kind.link:
        c, s = math.cos(part.angle), math.sin(part.angle)
        lines.append(
            f" L = {fmt(part.length, 'm')}, γ = {number(math.degrees(part.angle), 4)}° (cos γ = {c:.3f}, "
            f"sin γ = {s:.3f})."
        )
    if e.kind.member:
        sec, mat = e.section, e.material
        lines.append(
            f" {mat.name}, A = {number(sec.area * 1e6, 4)} mm², I = {number(sec.inertia * 1e12, 4)} mm⁴: EA/L = "
            f"{fmt(mat.E * sec.area / part.length, 'N/m')}"
        )
        if e.kind is Kind.BEAM:
            lines.append(f", EI/L³ = {fmt(mat.E * sec.inertia / part.length**3, 'N/m')}")
            if frame.theory is Theory.TIMOSHENKO:
                lines.append(f", χ = 12EI/κ<sub>s</sub>GAL² = {number(part.phi)}")
        lines.append(".")
    elif e.kind is Kind.MASS:
        lines.append(f" m = {fmt(e.value, 'kg')}, J = {number(e.inertia, 4)} kg·m².")
    else:
        unit = {Kind.SPRING: "N/m", Kind.DAMPER: "N·s/m", Kind.TORSION_SPRING: "N·m/rad"}.get(e.kind, "N·m·s/rad")
        lines.append(f" {'c' if e.kind.damper else 'k'} = {fmt(e.value, unit)}.")
    lines.append("</p>")
    own = {Matrix.K: part.k, Matrix.M: part.m, Matrix.C: part.c}[matrix]
    whole = part.T.T @ own @ part.T
    sym = {Matrix.K: "k'", Matrix.M: "m'", Matrix.C: "c'"}[matrix]
    glob = tuple(dof_label(d) for d in part.dofs)
    out = [
        Block("".join(lines)),
        Block(f"<p>In its own axes ({', '.join(part.local)}):</p>"),
        Block(matrix=own, rows=part.local, cols=part.local, title=sym),
    ]
    if not np.allclose(part.T, np.eye(*part.T.shape)):
        out += [
            Block("<p>d = T q<sub>e</sub>, from the global DOFs to its own:</p>"),
            Block(matrix=part.T, rows=part.local, cols=glob, title="T"),
        ]
    out += [
        Block(f"<p>Tᵀ{sym}T, added to {matrix.name} at rows and columns {', '.join(glob)} (tinted above):</p>"),
        Block(matrix=whole, rows=glob, cols=glob, title=f"Tᵀ{sym}T"),
    ]
    return tuple(out)


def node_text(frame: Frame, assembly: Assembly, i: int) -> str:
    node = frame.nodes[i]
    dofs = [3 * i + d for d in range(3)]
    names = ", ".join(dof_label(d) for d in dofs)
    held = [dof_label(d) for d in dofs if assembly.fixed[d]]
    unused = [dof_label(d) for d in dofs if assembly.unused[d]]
    out = [
        f"<p><b>Node {i + 1}</b> at ({number(node.x, 4)}, {number(node.y, 4)}) m: DOFs {names}, rows "
        f"{dofs[0] + 1}–{dofs[2] + 1}."
    ]
    if held:
        out.append(f" {node.support.value}: {', '.join(held)} held, struck out.")
    if unused:
        out.append(f" No element touches {', '.join(unused)}: struck out.")
    on = [k for k, e in enumerate(frame.elements) if i in (e.i, e.j)]
    if on:
        out.append(" On it: " + ", ".join(f"{frame.elements[k].kind.value.lower()} {k + 1}" for k in on) + ".")
    out.append("</p><p>Pick an element (the Select tool) to see its own matrices here.</p>")
    return "".join(out)


# ------------------------------------------------------------- the Response tab
@dataclass(frozen=True)
class ResponseView:
    freqs: np.ndarray  # Hz (empty: nothing to plot)
    exact: np.ndarray  # the receptance, complex
    conventional: np.ndarray
    drive_hz: float
    magnitude_label: str
    note: str
    t: np.ndarray  # the plotted DOF's recent trace
    y: np.ndarray
    trace_label: str
    trace_unit: str
    span: float  # s the trace shows


@lru_cache(maxsize=16)
def _receptances(frame: Frame, inp: int, out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forms = formulated(frame)
    assert isinstance(forms, Formulations), "only a frame with its models"
    freqs = frf_grid(forms.result.hz)
    return freqs, frf(forms.exact, freqs, inp, out), frf(forms.conventional, freqs, inp, out)


def trace_span(state: FrameState, result: Modes | None) -> float:
    """The span (s) of the Response tab's trace: `TRACE_PERIODS` of the first mode, or of the shaker's if longer."""
    period = 1.0 / first_hz(result) if result is not None else 1.0
    if state.shake and state.freq_hz > 0:
        period = max(period, 1.0 / state.freq_hz)
    return TRACE_PERIODS * period


def response_view(state: FrameState, run: LiveFrame) -> ResponseView:
    frame = state.frame
    node, dof = drive_at(state)
    inp, out = 3 * node + dof, out_at(state)
    s = solved(frame)
    turn = out % 3 == 2
    units = ("rad" if turn else "m") + "/" + ("N·m" if dof == 2 else "N")
    label = f"|{dof_label(out)} / F on {dof_label(inp)}| ({units})"
    span = trace_span(state, s.result)
    t, rows = run.records.window(span) if run.records.size else (np.zeros(0), np.zeros((0, run.columns)))
    y = rows[:, out] if out < frame.n_dof and rows.size else np.zeros(0)
    trace = (t, y, dof_label(out) if out < frame.n_dof else "", "rad" if turn else "m", span)
    empty = np.zeros(0)
    forms = formulated(frame)
    if not isinstance(forms, Formulations):
        return ResponseView(empty, empty, empty, state.freq_hz, label, forms, *trace)
    if not s.assembly.free[inp]:
        note = (
            f"The shaker's DOF, {dof_label(inp)}, is held by a support or unused: the frame doesn't feel it. Move "
            "the shaker (on the left)."
        )
        return ResponseView(empty, empty, empty, state.freq_hz, label, note, *trace)
    freqs, exact, conventional = _receptances(frame, inp, out)
    top = float(np.max(np.abs(exact), initial=0.0)) or 1e-300
    gap = float(np.max(np.abs(exact - conventional))) / top
    same = (
        "The two models agree (the damping is proportional)."
        if gap < 1e-6
        else f"They part: the conventional FRF is off by up to <b>{number(100 * gap)} %</b> of the exact peak."
    )
    undamped = (
        " No damping: each peak is infinite (the grid steps round them)."
        if frame.zeta == 0 and not s.assembly.C.any()
        else ""
    )
    shaker = (
        f" The line is the shaker's {number(state.freq_hz, 4)} Hz: drag it."
        if state.shake
        else " The line is the shaker's frequency: drag it, and switch the shaker on to drive the frame there."
    )
    note = (
        f"From {dof_label(inp)} (the arrow) to {dof_label(out)} (the square): the receptance. Solid: the state "
        f"space, exact; dashed: the conventional real modes. {same}{undamped}{shaker} Below: {dof_label(out)} as "
        "it moves."
    )
    return ResponseView(freqs, exact, conventional, state.freq_hz, label, note, *trace)


# ------------------------------------------------------------- the Formulations tab
@dataclass(frozen=True)
class FormulationsView:
    rows: tuple[tuple[str, ...], ...]
    note: str
    x: np.ndarray  # the picked mode's u and v in the complex plane: lines from 0 (NaN between) ...
    y: np.ndarray
    dots_x: np.ndarray  # ... and their ends
    dots_y: np.ndarray
    shape_note: str


def _percent(zeta: float) -> str:
    """ζ in %, an axial mode's next to nothing said so rather than in full."""
    return f"{number(100 * zeta)} %" if zeta >= 1e-4 else "< 0.01 %"


def formulations_view(state: FrameState) -> FormulationsView:
    empty = np.zeros(0)
    forms = formulated(state.frame)
    if not isinstance(forms, Formulations):
        return FormulationsView((), forms, empty, empty, empty, empty, "")
    rows = []
    for i, m in enumerate(forms.modes[:MODE_ROWS]):
        if m.hz == 0:
            rows.append((str(i + 1), "0 (mechanism)", "", "", "", ""))
        elif m.pole is None or m.measures is None:
            rows.append((str(i + 1), number(m.hz, 4), _percent(m.zeta_conventional), "overdamped", "", ""))
        else:
            rows.append(
                (
                    str(i + 1),
                    number(m.hz, 4),
                    _percent(m.zeta_conventional),
                    number(m.hz_exact, 4),
                    _percent(m.zeta_exact),
                    f"{m.measures.mpc:.3f}",
                )
            )
    n_conv, n_exact = forms.conventional.size, forms.exact.size
    first = n_exact - n_conv
    note = (
        "Proportional: ΦᵀCΦ is diagonal, so the state space's modes are the undamped ones, real, and its poles are "
        "the conventional model's."
        if forms.proportional
        else "Not proportional: the dampers' ΦᵀCΦ has terms off its diagonal, which the conventional model drops. "
        "The state space keeps them: its modes are complex, and its f and ζ move."
    )
    note += f" The conventional model has {n_conv // 2} oscillators; the state space {n_exact} states"
    note += f" ({first} first-order: a damper on a massless DOF)." if first else "."
    if forms.roots.size:
        tau = -1.0 / forms.roots[0]
        note += (
            f" {forms.roots.size} of its roots are real (overdamped modes, or relaxations), the slowest dying away "
            f"as e<sup>−t/τ</sup>, τ = {fmt(tau, 's')}."
        )
    note += " Click a row to set the frame swinging in that damped mode."
    chosen = forms.modes[state.mode] if state.mode < len(forms.modes) else None
    if chosen is None or chosen.shape is None or chosen.measures is None:
        shape_note = f"Mode {state.mode + 1} has no oscillating counterpart in the state space." if chosen else ""
        return FormulationsView(tuple(rows), note, empty, empty, empty, empty, shape_note)
    moves = np.concatenate([chosen.shape[0::3], chosen.shape[1::3]])
    moves = moves[np.abs(moves) > 1e-9]
    x = np.column_stack([np.zeros(moves.size), moves.real, np.full(moves.size, np.nan)]).ravel()
    y = np.column_stack([np.zeros(moves.size), moves.imag, np.full(moves.size, np.nan)]).ravel()
    measures = chosen.measures
    mpd = measures.mpd if measures.mpd >= MPD_FLOOR else 0.0  # a real mode's is round-off, not 10⁻¹³°
    shape_note = (
        f"Mode {state.mode + 1}'s shape ψ in the state space: each node's u and v as a point in the complex plane. "
        f"A real mode's lie on one line through 0. MPC = {measures.mpc:.3f}, MPD = {number(mpd)}°."
    )
    return FormulationsView(tuple(rows), note, x, y, moves.real.copy(), moves.imag.copy(), shape_note)
