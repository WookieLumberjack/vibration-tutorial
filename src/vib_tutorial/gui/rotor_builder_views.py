"""The Rotor builder page's views: `RotorCanvas`, the rotor from the side, which builds it with the tool picked
(split the shaft, put a disk, bearing or seal on it, drag a part along it) and bends as it runs, its shaft shaded
by its bending moment and each bearing's push an arrow; and `WhirlView`, the run in 3D, each node's orbit trailing.
The page passes them the rotor and each frame's motion (`view_models/rotor_builder.py`'s `SideView` and
`WhirlFrame`).

The Hand's gestures are signals (`grabbed(node)`, `pulled(node, dy)` in the drawing's meters, `released()`,
`tapped(node)`); what they do to the run is the page's (`view_models/rotor_builder.py`).
"""

from __future__ import annotations

import dataclasses
import math
from enum import Enum

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.rotation import project_y_up
from ..core.rotor_builder import DISC_LIBRARY, TWO_PI, Bearing, BearingKind, Disc, Rotor, Seal, Selection, deflection
from ..course.style import colors, role
from ..view_models.rotor_builder import EMPTY, LEVELS, Push, Stroke, WhirlFrame
from . import coalesce
from .edit_canvas import EditCanvas
from .rotor_view import spring_and_damper as _spring

PICK_PX = 8  # how near a click has to be to pick a part
AXIAL = 4.0  # the 3D view's display length of the shaft
NAN2 = np.full(2, np.nan)


class Tool(Enum):
    HAND = "Hand"
    SELECT = "Select"
    SPLIT = "Split"
    DISC = "Disk"
    BEARING = "Bearing"
    SEAL = "Seal"


TOOLS = tuple(Tool)
TOOL_HINTS = {
    Tool.HAND: "Drag a node up or down to push the shaft there, and let go: it rings. Click a node to tap it. The "
    "other tools build; a part moved, added or removed stops the run.",
    Tool.SELECT: "Click a section or a part to edit it on the left; drag a part along the shaft. Delete removes it.",
    Tool.SPLIT: "Click the shaft to cut its section in two there (each keeps its share of the elements).",
    Tool.DISC: "Pick a disk from the library (or Custom), then click the shaft to put it there.",
    Tool.BEARING: "Pick a kind of bearing, then click the shaft to put one there.",
    Tool.SEAL: "Click the shaft to put a seal there.",
}
PART_OF_TOOL = {Tool.DISC: "disc", Tool.BEARING: "bearing", Tool.SEAL: "seal"}
CANVAS_TIP = (
    "<p>The rotor from the side, its radii stretched to be seen: the shaft's sections, the disks, the bearings "
    "below it (springs, an oil film's housing, a magnet's stator), a pedestal's block under a bearing on one (click "
    "it to pick it), and the seals' teeth. Pick a tool above. As it "
    "runs it bends (magnified), each shaft element shaded by its bending moment (the darker, the nearer the "
    "largest of the last seconds), each bearing's push on it an arrow; the dotted line is its axis at rest.</p>"
)
WHIRL_TIP = (
    "<p>The rotor as it runs, in 3D (magnified): the shaft's center line, each node's orbit over the last "
    "revolutions, the disks, and each bearing's springs up and down and sideways (to the ground and a wall, or to "
    "its pedestal: a block on springs of its own, with an upright the bearing's sideways spring pushes on). Forward "
    "whirl goes round the way the shaft spins (x toward y); backward, against it.</p>"
)


# ------------------------------------------------------------------ drawing helpers
def _segments(points: list) -> tuple[np.ndarray, np.ndarray]:
    if not points:
        return np.zeros(0), np.zeros(0)
    a = np.array(points, dtype=float).reshape(-1, 2)
    return a[:, 0], a[:, 1]


def _box(z0: float, z1: float, y0: float, y1: float) -> list:
    return [[z0, y0], [z1, y0], [z1, y1], [z0, y1], [z0, y0], NAN2]


def _zigzag(z: float, top: float, bottom: float, width: float, turns: int = 4) -> list:
    """A spring drawn down from `top` to `bottom` at z."""
    s = np.linspace(0.0, 1.0, 2 * turns + 3)
    side = np.zeros_like(s)
    side[1:-1:2], side[2:-1:2] = 1.0, -1.0
    side[-2] = 0.0
    return [[z + width * w, top + (bottom - top) * t] for w, t in zip(side, s)] + [NAN2]


PEDESTAL_3D, PEDESTAL_HALF = -0.6, 0.12  # in the 3D view: a pedestal's center at rest, and its half size
WALL, ARM = -1.0, -0.6  # in the 3D view: the side wall's x, and the x of a pedestal's upright the bearing pushes
PEDESTAL_TOP, PEDESTAL_BOTTOM = -0.42, -0.6  # a pedestal's block, at rest, in view heights (the floor's -0.84)


def pedestal_box(rotor: Rotor, i: int, height: float, rise: float = 0.0) -> tuple[float, float, float, float]:
    """Bearing i's pedestal's block in the side view, (z0, z1, y0, y1), raised by `rise` (its y_p, drawn)."""
    z = rotor.bearings[i].z
    w = 0.05 * max(rotor.length, 0.1)
    return z - w, z + w, PEDESTAL_BOTTOM * height + rise, PEDESTAL_TOP * height + rise


def _ground(z: float, y: float, width: float) -> list:
    out = [[z - width, y], [z + width, y], NAN2]
    for k in range(5):
        x = z - width + k * width / 2
        out += [[x, y], [x - width / 3, y - width / 2.5], NAN2]
    return out


class RotorCanvas(EditCanvas, pg.PlotWidget):
    """The rotor from the side; builds it with the tool picked. Emits `edited(rotor, selection)` for every change
    and `selected(selection)` when the selection changes."""

    edited = QtCore.Signal(object, object)
    selected = QtCore.Signal(object)
    grabbed = QtCore.Signal(int)  # the Hand took a node
    pulled = QtCore.Signal(int, float)  # ... and pulled it by dy, m in the drawing
    released = QtCore.Signal()  # ... and let it go
    tapped = QtCore.Signal(int)  # the Hand clicked a node without pulling it

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setToolTip(CANVAS_TIP)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        for side in ("left", "bottom"):
            self.getAxis(side).enableAutoSIPrefix(False)
        self.setLabel("bottom", "z", units="m")
        self.setLabel("left", "r", units="m")
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.rotor = EMPTY
        self.tool = Tool.HAND
        self.grid = 0.05
        self.selection: Selection | None = None
        self.q: np.ndarray | None = None  # the displacement drawn (real, n_dof)
        self.strokes: tuple[Stroke, ...] = ()  # the shaft's bending moments, shaded
        self.pushes: tuple[Push, ...] = ()  # the bearings' pushes on it
        self._hand: int | None = None  # the node the Hand holds
        self._hand_from = np.zeros(2)
        self._pulled = False
        self.template: dict[str, Disc | Bearing | Seal] = {
            "disc": DISC_LIBRARY[0].at(0.0),
            "bearing": Bearing(0.0),
            "seal": Seal(0.0),
        }
        self.height_m = 0.2  # the view's half height (m): symbols are sized from it
        self._drag: tuple[str, int] | None = None
        self._dragged: Rotor | None = None
        plot = self.getPlotItem()
        self.axis_line = pg.PlotCurveItem()
        self.ghost = pg.PlotCurveItem(connect="finite")
        self.shaft = pg.PlotCurveItem(connect="finite")
        self.bore = pg.PlotCurveItem(connect="finite")
        self.discs = pg.PlotCurveItem(connect="finite")
        self.supports = pg.PlotCurveItem(connect="finite")
        self.seals = pg.PlotCurveItem(connect="finite")
        self.pedestals = pg.PlotCurveItem(connect="finite")  # each pedestal's block, riding on its springs
        self.highlight = pg.PlotCurveItem(connect="finite")
        self.nodes = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4)
        self.shades = {level: pg.PlotCurveItem(connect="finite") for level in range(1, LEVELS + 1)}
        self.push_arrows = pg.PlotCurveItem(connect="finite")
        for item in (
            self.axis_line,
            self.ghost,
            self.supports,
            self.pedestals,
            self.seals,
            self.bore,
            *self.shades.values(),
            self.shaft,
            self.discs,
            self.push_arrows,
            self.highlight,
            self.nodes,
        ):
            plot.addItem(item)
        self.apply_theme()

    # --------------------------------------------------------- state
    def set_rotor(self, rotor: Rotor, fit: bool = True) -> None:
        self.rotor = rotor
        if fit:
            self.fit()
        self.draw()

    def set_tool(self, tool: Tool) -> None:
        self.tool = tool
        self.draw()

    def fit(self) -> None:
        r = self.rotor
        length = max(r.length, 4 * self.grid, 1e-3)
        tall = max([s.outer / 2 for s in r.sections] + [d.diameter / 2 for d in r.discs] + [0.02])
        self.height_m = 1.6 * tall
        pad = 0.08 * length
        self.setRange(xRange=(-pad, length + pad), yRange=(-1.5 * tall, 1.3 * tall), padding=0)

    def snap(self, z: float) -> float:
        return float(np.clip(round(z / self.grid) * self.grid, 0.0, self.rotor.length))

    def _pixel(self) -> tuple[float, float]:
        sx, sy = self.getPlotItem().getViewBox().viewPixelSize()
        return sx, sy

    def part_near(self, p: np.ndarray) -> Selection | None:
        """The part (disk, bearing or seal) whose z is nearest p's, within PICK_PX."""
        sx, _ = self._pixel()
        best, reach = None, PICK_PX * sx
        h = self.height_m
        for i in self.rotor.pedestals:
            z0, z1, y0, y1 = pedestal_box(self.rotor, i, h)
            if z0 - reach <= p[0] <= z1 + reach and y0 - 0.1 * h <= p[1] <= y1 + 0.1 * h:
                return ("pedestal", i)
        for kind in ("disc", "bearing", "seal"):
            for i, part in enumerate(self.rotor.parts(kind)):
                d = abs(part.z - p[0])
                if kind == "disc":
                    d = max(d - part.thickness / 2, 0.0) if abs(p[1]) <= part.diameter / 2 else math.inf
                elif kind == "bearing" and p[1] > 0:
                    d = math.inf
                if d <= reach:
                    best, reach = (kind, i), d
        return best

    def section_near(self, p: np.ndarray) -> int | None:
        k = self.rotor.section_at(float(p[0]))
        if k is None:
            return None
        _, sy = self._pixel()
        return k if abs(p[1]) <= max(self.rotor.sections[k].outer / 2, PICK_PX * sy) else None

    def node_near(self, p: np.ndarray) -> int | None:
        """The node nearest p along the shaft, within PICK_PX (and on the shaft, give or take)."""
        r = self.rotor
        if not r.nodes.size:
            return None
        sx, sy = self._pixel()
        k = int(np.argmin(np.abs(r.nodes - p[0])))
        tall = max(r.outer_at(float(r.nodes[k])) / 2, 0.0) + 3 * PICK_PX * sy
        return k if abs(r.nodes[k] - p[0]) <= 2 * PICK_PX * sx and abs(p[1]) <= tall + self.height_m else None

    def select(self, selection: Selection | None) -> None:
        self.selection = selection
        self.draw()
        self.selected.emit(selection)

    # --------------------------------------------------------- editing
    def _commit(self, rotor: Rotor, selection: Selection | None) -> None:
        self.selection = selection
        self.edited.emit(rotor, selection)

    def new_part(self, kind: str, z: float):
        """A new part of `kind` at z, made from its template (a bearing's film fitted to the shaft there)."""
        part = dataclasses.replace(self.template[kind], z=z)
        if isinstance(part, Bearing):
            part = dataclasses.replace(part, film=dataclasses.replace(part.film, diameter=self.rotor.outer_at(z)))
        return part

    def press(self, p: np.ndarray, right: bool = False) -> None:
        """A click at p (view coordinates): what the tool does."""
        if right:
            return
        r = self.rotor
        tool = self.tool
        if tool is Tool.HAND:
            node = self.node_near(p)
            if node is not None:
                self._hand, self._hand_from, self._pulled = node, np.array(p, dtype=float), False
                self.grabbed.emit(node)
            return
        hit = self.part_near(p)
        if tool is Tool.SELECT:
            if hit is not None:
                self._drag, self._dragged = (
                    (hit if hit[0] != "pedestal" else None),
                    None,
                )  # a pedestal goes with its bearing
                self.select(hit)
            else:
                k = self.section_near(p)
                self.select(("section", k) if k is not None else None)
            return
        k = r.section_at(float(p[0]))
        if k is None:
            return
        z = self.snap(float(p[0]))
        if tool is Tool.SPLIT:
            k = r.section_at(z)
            if k is not None:
                split = r.split(k, z)
                if split is not r:
                    self._commit(split, ("section", k + 1))
            return
        kind = PART_OF_TOOL[tool]
        there = r.part_at(kind, z, reach=0.5 * self.grid)
        if there is not None:
            self.select((kind, there))
            return
        self._commit(r.with_part(kind, self.new_part(kind, z)), (kind, len(r.parts(kind))))

    def drag_to(self, p: np.ndarray) -> None:
        if self._hand is not None:
            dy = float(p[1] - self._hand_from[1])
            if abs(dy) > 2 * self._pixel()[1]:
                self._pulled = True
            if self._pulled:
                self.pulled.emit(self._hand, dy)
            return
        if self._drag is None:
            return
        kind, i = self._drag
        z = self.snap(float(p[0]))
        part = self.rotor.parts(kind)[i]
        other = self.rotor.part_at(kind, z)
        if other is None or other == i:
            self._dragged = self.rotor.replace_part(kind, i, dataclasses.replace(part, z=z))
            self.draw(self._dragged)

    def release(self) -> None:
        if self._hand is not None:
            node, pulled = self._hand, self._pulled
            self._hand, self._pulled = None, False
            if pulled:
                self.released.emit()
            else:
                self.tapped.emit(node)
            return
        if self._drag is not None and self._dragged is not None:
            self._commit(self._dragged, self._drag)
        self._drag, self._dragged = None, None

    def delete_selected(self) -> None:
        if self.selection is None:
            return
        kind, i = self.selection
        if kind == "section":
            if len(self.rotor.sections) <= 1:
                return
            rotor = self.rotor.without_section(i)
        elif kind == "pedestal":  # the bearing stays, on the ground
            b = self.rotor.bearings[i]
            self._commit(self.rotor.replace_part("bearing", i, dataclasses.replace(b, pedestal=None)), ("bearing", i))
            return
        else:
            rotor = self.rotor.without_part(kind, i)
        self._commit(rotor, None)

    # --------------------------------------------------------- drawing
    @coalesce.coalesced(leaf=True)
    def draw(self, rotor: Rotor | None = None) -> None:
        r = rotor if rotor is not None else self.rotor
        q = self.q if rotor is None and self.q is not None and self.q.size == r.n_dof else None
        h = self.height_m
        if q is not None:
            zc, _, yc = deflection(r, q)
            slope = q[3 : r.n_shaft : 4]
        else:
            zc, yc = r.nodes, np.zeros(r.nodes.size)
            slope = np.zeros(r.nodes.size)

        def centre(z: float) -> float:
            return float(np.interp(z, zc, yc)) if zc.size else 0.0

        def tilt(z: float) -> float:
            return float(np.interp(z, r.nodes, slope)) if r.nodes.size else 0.0

        ends = r.ends
        shaft: list = []
        bore: list = []
        ghost: list = []
        for s, a, b in zip(r.sections, ends[:-1], ends[1:]):
            inside = (zc >= a - 1e-12) & (zc <= b + 1e-12)
            zs, ys = zc[inside], yc[inside]
            for sign in (1.0, -1.0):
                shaft += [*np.column_stack([zs, ys + sign * s.outer / 2]), NAN2]
                if s.inner > 0:
                    bore += [*np.column_stack([zs, ys + sign * s.inner / 2]), NAN2]
            for z in (a, b):
                shaft += [[z, centre(z) - s.outer / 2], [z, centre(z) + s.outer / 2], NAN2]
        if q is not None:
            ghost = [[0.0, 0.0], [r.length, 0.0], NAN2]
        discs: list = []
        for d in r.discs:
            R, w = d.diameter / 2, d.thickness / 2
            lean = 0.04 * max(r.length, 0.1) / R  # a big disk's tilt, drawn true, would leave the view
            c, t = centre(d.z), float(np.clip(tilt(d.z), -lean, lean))
            corners = [(-w, -R), (w, -R), (w, R), (-w, R), (-w, -R)]
            discs += [[d.z + dz - t * dy, c + dy] for dz, dy in corners] + [NAN2]
        supports: list = []
        pedestals: list = []
        floor = -1.35 * h / 1.6
        for i, b in enumerate(r.bearings):
            c = centre(b.z)
            rs = r.outer_at(b.z) / 2
            w = 0.03 * max(r.length, 0.1)
            p = r.pedestal_dof(i)
            base = floor  # where the bearing ends: the ground, or its pedestal's top
            if p is not None:
                z0, z1, y0, y1 = pedestal_box(r, i, h, float(q[p + 1]) if q is not None else 0.0)
                pedestals += _box(z0, z1, y0, y1)
                supports += _zigzag(b.z, y0, floor, 0.4 * w)
                base = y1
            if b.kind is BearingKind.SPRINGS:
                supports += _zigzag(b.z, c - rs, base, 0.4 * w)
            elif b.kind is BearingKind.FILM:
                half = max(b.film.length / 2, 0.4 * w)
                supports += _box(b.z - half, b.z + half, -rs - 0.15 * h, rs + 0.15 * h)
                supports += [[b.z, -rs - 0.15 * h], [b.z, base], NAN2]
            else:
                gap = 0.12 * h
                for sign in (1.0, -1.0):
                    y0 = sign * (rs + gap)
                    supports += _box(b.z - w, b.z + w, y0, y0 + sign * 0.25 * h)
                supports += [[b.z + w, -rs - gap - 0.25 * h], [b.z + w, base], NAN2]
            supports += _ground(b.z, floor, w)
        seals: list = []
        for seal in r.seals:
            rs = r.outer_at(seal.z) / 2
            w = 0.025 * max(r.length, 0.1)
            for sign in (1.0, -1.0):
                y0, y1 = sign * (rs + 0.04 * h), sign * (rs + 0.22 * h)
                seals += [[seal.z - w, y1], [seal.z + w, y1], NAN2]
                for k in range(4):
                    z = seal.z - w + (k + 0.5) * w / 2
                    seals += [[z, y1], [z, y0], NAN2]
        self.shaft.setData(*_segments(shaft))
        self.bore.setData(*_segments(bore))
        self.ghost.setData(*_segments(ghost))
        self.discs.setData(*_segments(discs))
        self.supports.setData(*_segments(supports))
        self.pedestals.setData(*_segments(pedestals))
        self.seals.setData(*_segments(seals))
        if q is None:
            self.axis_line.setData([0.0, r.length], [0.0, 0.0])
        else:
            self.axis_line.setData([], [])
        node_y = yc[np.searchsorted(zc, r.nodes).clip(0, max(zc.size - 1, 0))] if zc.size else np.zeros(0)
        self.nodes.setData(r.nodes, node_y)
        self.highlight.setData(*_segments(self._lit(r, centre)))
        self._draw_forces(r if rotor is None else None, centre)

    def _draw_forces(self, r: Rotor | None, centre) -> None:
        """The shaft's shading and the bearings' arrows (not while a part is dragged to a new place)."""
        strokes = self.strokes if r is not None else ()
        seen = set()
        for s in strokes:
            seen.add(s.level)
            self.shades[s.level].setData(s.z, s.y)
        for level, curve in self.shades.items():
            if level not in seen and curve.xData is not None and curve.xData.size:
                curve.setData([], [])
        arrows: list = []
        if r is not None:
            h = self.height_m
            room = 0.5 * h
            w = 0.012 * max(r.length, 0.1)
            for push in self.pushes:
                if abs(push.size) < 0.02:
                    continue
                base = centre(push.z) - r.outer_at(push.z) / 2  # under the shaft: pushing up ends there
                up = push.size > 0
                tail, tip = (base - push.size * room, base) if up else (base, base + push.size * room)
                head = 0.12 * h * (1.0 if up else -1.0)
                arrows += [[push.z, tail], [push.z, tip], NAN2]
                arrows += [[push.z - w, tip - head], [push.z, tip], [push.z + w, tip - head], NAN2]
        self.push_arrows.setData(*_segments(arrows))

    def _lit(self, r: Rotor, centre) -> list:
        if self.selection is None:
            return []
        kind, i = self.selection
        h = self.height_m
        if kind == "section" and i < len(r.sections):
            a, b = r.ends[i], r.ends[i + 1]
            R = r.sections[i].outer / 2
            return _box(a, b, -R, R)
        if kind == "disc" and i < len(r.discs):
            d = r.discs[i]
            c = centre(d.z)
            return _box(d.z - d.thickness / 2, d.z + d.thickness / 2, c - d.diameter / 2, c + d.diameter / 2)
        if kind == "pedestal" and r.holds(self.selection):
            z0, z1, y0, y1 = pedestal_box(r, i, h)
            pad = 0.06 * h
            return _box(z0 - pad, z1 + pad, y0 - pad, y1 + pad)
        if kind in ("bearing", "seal") and i < len(r.parts(kind)):
            z = r.parts(kind)[i].z
            w = 0.04 * max(r.length, 0.1)
            top = r.outer_at(z) / 2 + 0.3 * h
            return _box(z - w, z + w, -1.35 * h / 1.6 if kind == "bearing" else -top, top)
        return []

    def apply_theme(self) -> None:
        c = colors
        self.axis_line.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashDotLine))
        self.ghost.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.shaft.setPen(pg.mkPen(c.structure, width=2))
        self.bore.setPen(pg.mkPen(c.structure, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.discs.setPen(pg.mkPen(c.mass[0], width=2.5))
        self.supports.setPen(pg.mkPen(c.structure, width=1.5))
        self.seals.setPen(pg.mkPen(c.mass[1], width=1.5))
        self.pedestals.setPen(pg.mkPen(c.mass[2], width=2.5))
        self.highlight.setPen(pg.mkPen(c.force, width=2.5))
        self.nodes.setSymbolBrush(pg.mkBrush(c.structure))
        self.nodes.setSymbolPen(None)
        self.push_arrows.setPen(pg.mkPen(c.fit, width=2))
        for level, curve in self.shades.items():
            color = QtGui.QColor(role("mass.1"))
            color.setAlphaF(level / LEVELS)
            curve.setPen(pg.mkPen(color, width=7))
        self.draw()


class WhirlView(pg.PlotWidget):
    """The mode whirling in 3D, orthographically projected: the center line, the orbits, the disks."""

    YAW, PITCH = math.radians(62.0), math.radians(18.0)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The whirl shape along the shaft")
        self.setToolTip(WHIRL_TIP)
        self.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.rotor = EMPTY
        plot = self.getPlotItem()
        self.axis_line = pg.PlotCurveItem(connect="finite")
        self.orbits = pg.PlotCurveItem(connect="finite")
        self.supports = pg.PlotCurveItem(connect="finite")
        self.line = pg.PlotCurveItem()
        self.discs = pg.PlotCurveItem(connect="finite")
        self.pedestals = pg.PlotCurveItem(connect="finite")
        self.dots = pg.PlotDataItem(pen=None, symbol="o", symbolSize=5)
        for item in (self.axis_line, self.supports, self.orbits, self.line, self.discs, self.pedestals, self.dots):
            plot.addItem(item)
        self.apply_theme()

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Screen (x, y) of display points p (..., 3) = (lateral x, vertical y, axial), at the fixed view."""
        return project_y_up(p, self.YAW, self.PITCH)

    def _lines(self, parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        gap = np.full((1, 3), np.nan)
        pts = np.vstack([np.vstack([p, gap]) for p in parts]) if parts else np.empty((0, 3))
        return self.project(pts)

    def _axial(self, z: np.ndarray | float) -> np.ndarray:
        L = max(self.rotor.length, 1e-6)
        return (np.asarray(z) / L - 0.5) * AXIAL

    def _radius(self, r: float) -> float:
        tall = max([s.outer / 2 for s in self.rotor.sections] + [d.diameter / 2 for d in self.rotor.discs] + [1e-3])
        return 0.7 * r / tall

    def set_rotor(self, rotor: Rotor) -> None:
        """The rotor drawn: its axis and its bearings (the motion comes each frame, `show`)."""
        self.rotor = rotor
        z = self._axial(rotor.nodes)
        zero = np.zeros_like(z)
        self.axis_line.setData(*self._lines([np.column_stack([zero, zero, z])]))
        self.setRange(xRange=(-0.6 * AXIAL, 0.6 * AXIAL), yRange=(-1.4, 1.2), padding=0)
        self.show(None)

    @coalesce.coalesced(leaf=True)
    def show(self, frame: WhirlFrame | None) -> None:
        """The run now: the shaft bent, the disks tilted, each node's orbit trailing (display units)."""
        rotor = self.rotor
        if frame is not None and frame.q.size == rotor.n_dof:
            q = frame.q
            zc, xc, yc = deflection(rotor, q)
            z = np.concatenate(
                [self._axial(rotor.nodes), self._axial(np.array([rotor.bearings[i].z for i in rotor.pedestals]))]
            )
            low = np.where(np.arange(z.size) < rotor.nodes.size, 0.0, PEDESTAL_3D)  # a pedestal's rides below
            orbits = [
                np.column_stack([o[:, 0], o[:, 1] + low[k], np.full(len(o), z[k])])
                for k, o in enumerate(frame.orbits)
                if len(o)
            ]
        else:
            q = np.zeros(rotor.n_dof)
            zc, xc, yc = rotor.nodes, np.zeros(rotor.nodes.size), np.zeros(rotor.nodes.size)
            orbits = []
        self.orbits.setData(*self._lines(orbits))
        self.supports.setData(*self._lines(self._supports(q)))
        u = self._axial(zc)
        self.line.setData(*self.project(np.column_stack([xc, yc, u])))
        ns = rotor.n_shaft  # the nodes': a pedestal's DOFs come after
        self.dots.setData(*self.project(np.column_stack([q[0:ns:4], q[2:ns:4], self._axial(rotor.nodes)])))
        rings = []
        t = np.linspace(0.0, TWO_PI, 41)
        for d in rotor.discs:
            j = rotor.node_at(d.z)
            R = self._radius(d.diameter / 2)
            c = np.array([q[4 * j], q[4 * j + 2], float(self._axial(rotor.nodes[j]))])
            tx, ty = q[4 * j + 1], q[4 * j + 3]  # slopes: the disk's normal is (tx, ty, 1) in meters
            scale = AXIAL / max(rotor.length, 1e-6)
            ring = np.column_stack([R * np.cos(t), R * np.sin(t), np.zeros_like(t)])
            ring[:, 2] = -(tx * ring[:, 0] + ty * ring[:, 1]) / scale  # square to the shaft's tangent
            rings.append(ring + c)
        self.discs.setData(*self._lines(rings))
        blocks = []
        square = PEDESTAL_HALF * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
        for i in rotor.pedestals:
            along = float(self._axial(rotor.bearings[i].z))
            c = self._pedestal_centre(q, i)
            arm = np.array([[-PEDESTAL_HALF, PEDESTAL_HALF], [ARM, PEDESTAL_HALF], [ARM, -PEDESTAL_3D]]) + c
            for outline in (square + c, arm):
                blocks.append(np.column_stack([outline, np.full(len(outline), along)]))
        self.pedestals.setData(*self._lines(blocks))

    def _pedestal_centre(self, q: np.ndarray, i: int) -> np.ndarray:
        """Bearing i's pedestal's block's center (x, y), display units: below the shaft, moved by its x_p, y_p."""
        p = self.rotor.pedestal_dof(i)
        assert p is not None, "only a bearing on a pedestal"
        return np.array([q[p], PEDESTAL_3D + q[p + 1]])

    def _supports(self, q: np.ndarray) -> list[np.ndarray]:
        """Each bearing's springs (its dampers beside them aren't drawn, too small to read here), up and down and sideways, from the journal to the ground and the
        side wall, or to its pedestal, whose own go to the ground and the wall; stretched by the motion q. An oil
        film or a magnet is drawn as a link down (its forces aren't a spring each way)."""
        rotor = self.rotor
        parts: list[np.ndarray] = []
        tick = np.array([-0.15, 0.15])
        for i, b in enumerate(rotor.bearings):
            u = float(self._axial(b.z))
            j = rotor.node_at(b.z)
            journal = np.array([q[4 * j], q[4 * j + 2], u])
            if rotor.pedestal_dof(i) is None:
                below, side = np.array([0.0, -1.0, u]), np.array([WALL, 0.0, u])
            else:
                cx, cy = self._pedestal_centre(q, i)
                below = np.array([cx, cy + PEDESTAL_HALF, u])
                side = np.array([cx + ARM, journal[1], u])  # on the pedestal's upright, level with the journal
                parts += _spring(np.array([cx, cy - PEDESTAL_HALF, u]), np.array([0.0, -1.0, u]), damper=False)
                parts += _spring(np.array([cx - PEDESTAL_HALF, cy, u]), np.array([WALL, PEDESTAL_3D, u]), damper=False)
                parts.append(np.column_stack([np.full(2, WALL), PEDESTAL_3D + tick, np.full(2, u)]))
            if b.kind is BearingKind.SPRINGS:
                parts += _spring(journal, below, damper=False)
                parts += _spring(journal, side, damper=False)
                if rotor.pedestal_dof(i) is None:
                    parts.append(np.column_stack([np.full(2, WALL), tick, np.full(2, u)]))
            else:
                parts.append(np.vstack([journal, below]))
            parts.append(np.column_stack([tick, np.full(2, -1.0), np.full(2, u)]))
        return parts

    def apply_theme(self) -> None:
        c = colors
        self.axis_line.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashDotLine))
        self.orbits.setPen(pg.mkPen(c.grey, width=1))
        self.supports.setPen(pg.mkPen(c.structure, width=1.5))
        self.line.setPen(pg.mkPen(c.strong, width=3))
        self.discs.setPen(pg.mkPen(c.mass[0], width=2))
        self.pedestals.setPen(pg.mkPen(c.mass[2], width=2))
        self.dots.setSymbolBrush(pg.mkBrush(c.strong))
        self.dots.setSymbolPen(None)
