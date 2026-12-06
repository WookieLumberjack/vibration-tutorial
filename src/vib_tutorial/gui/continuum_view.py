"""The Continuous systems page's bodies drawn (#478 Phase 4): the continuum above and its mesh below, or a plate.

`ContinuumView` draws a string, bar or beam along its length (m) with its mesh of masses beneath it, each in its own
row, their displacements magnified alike (`fit`): a string's or beam's sideways, a bar's along it (its sections, the
mesh's masses, sliding). The ends are drawn as they're held: hatching for a fixed or clamped end, a triangle for a
pinned one, a ring on a rod for a free one, a dashpot for a matched one; a joint as the far stretch drawn thicker.
`PlateView` draws a plate from above, its deflection in color, its nodal lines (where it doesn't move), and the
drive's point.

Each only draws and forwards what the hand does; what it means is the view model's (`live_continuum`'s `hold`,
`let_go`, `tap`):

- **Pluck:** press on a body and drag: `grabbed(at)` (s along it; a plate's (x, y) in m), `pulled(value)` (m, the
  point's displacement) while held, `released()`.
- **Tap:** press and let go without moving: `tapped(at)`.
- **Grips** (1D): the ring at the right end, dragged along: `grip_moved("length", ratio)`, the new length over the
  old; the joint, dragged along: `grip_moved("joint", s)`. `grip_taken(name)` and `grip_released(name)` around them.

Working on it: `tests/test_continuum_page.py` plucks, taps and drags them.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.continuum import End
from ..course.style import colors
from ..view_models import continuum as view
from .drag import Grabbable

ROW = 1.0  # the continuum's row at +ROW, the mesh's at −ROW
REACH = 0.75  # of a row the largest displacement reaches
TAP_PIXELS = 4  # a press that moves less than this is a tap
GRIP = 0.045  # of the length: how near a grip a press takes it
DECAY = 0.98  # each frame the scale may shrink by this, toward the motion's size


class _Scale:
    """The size the drawing is magnified to: grows at once with the motion, shrinks slowly, so a dying swing is
    seen dying."""

    def __init__(self) -> None:
        self.size = 0.0

    def fit(self, peak: float, floor: float) -> float:
        self.size = max(peak, self.size * DECAY, floor)
        return self.size

    def at_least(self, size: float) -> None:
        """Before a pull: big enough that the hand's reach is a pluck's (the scale holds still while held)."""
        self.size = max(self.size, size)


class _Hand(Grabbable):
    """A press that's a tap if it doesn't move, a pull if it does (both views)."""

    NOT_HELD = None
    held: object = None
    _pressed_at: QtCore.QPointF

    def _press_pixels(self, pos: QtCore.QPointF) -> QtCore.QPointF:
        return self.plotItem.vb.mapViewToScene(pos)  # type: ignore[attr-defined]

    def _moved(self, pos: QtCore.QPointF) -> bool:
        a, b = self._press_pixels(self._pressed_at), self._press_pixels(pos)
        return math.hypot(a.x() - b.x(), a.y() - b.y()) >= TAP_PIXELS


class ContinuumView(_Hand, pg.PlotWidget):
    """The 1D continuum and its mesh (see the module)."""

    grabbed = QtCore.Signal(float)
    pulled = QtCore.Signal(float)
    released = QtCore.Signal()
    tapped = QtCore.Signal(float)
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The continuum and its mesh")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        item = self.getPlotItem()
        item.hideAxis("left")
        item.setLabel("bottom", "Position x", units="m")
        self.scale = _Scale()
        self.gain = 1.0
        self._view: view.BodyView | None = None
        self._pressed_at = QtCore.QPointF()
        self._pulling = False
        self._grip_length = 1.0
        self.rests = [pg.PlotDataItem() for _ in range(2)]
        self.continuum = pg.PlotDataItem()
        self.far = pg.PlotDataItem()  # past a joint
        self.mesh_line = pg.PlotDataItem()
        self.nodes = pg.PlotDataItem(pen=None, symbol="o")
        self.heavy = pg.PlotDataItem(pen=None, symbol="o")
        self.sections = pg.PlotDataItem(connect="pairs")
        self.mesh_sections = pg.PlotDataItem(connect="pairs")
        self.ends = pg.PlotDataItem(connect="pairs")
        self.grips = pg.PlotDataItem(pen=None, symbol="o", symbolSize=13)
        self.joint_line = pg.PlotDataItem()
        self.hand = pg.PlotDataItem(pen=None, symbol="t", symbolSize=12)
        self.labels = [pg.TextItem(anchor=(0, 1)) for _ in range(2)]
        for it in (
            *self.rests,
            self.joint_line,
            self.continuum,
            self.far,
            self.mesh_line,
            self.sections,
            self.mesh_sections,
            self.nodes,
            self.heavy,
            self.ends,
            self.grips,
            self.hand,
            *self.labels,
        ):
            self.addItem(it)
        self.labels[0].setText("Continuum")
        self.labels[1].setText("Mesh")
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        for r in self.rests:
            r.setPen(pg.mkPen(c.faint, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.continuum.setPen(pg.mkPen(c.strong, width=2.5))
        self.far.setPen(pg.mkPen(c.strong, width=5))
        self.mesh_line.setPen(pg.mkPen(c.mode[0], width=1.5))
        self.nodes.setSymbolBrush(pg.mkBrush(c.mode[0]))
        self.nodes.setSymbolPen(pg.mkPen(c.structure, width=1))
        self.heavy.setSymbolBrush(pg.mkBrush(c.mode[1]))
        self.heavy.setSymbolPen(pg.mkPen(c.structure, width=1))
        self.sections.setPen(pg.mkPen(c.strong, width=1.5))
        self.mesh_sections.setPen(pg.mkPen(c.mode[0], width=2))
        self.ends.setPen(pg.mkPen(c.muted, width=1.5))
        self.grips.setSymbolBrush(None)
        self.grips.setSymbolPen(pg.mkPen(c.force, width=2))
        self.joint_line.setPen(pg.mkPen(c.muted, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.hand.setSymbolBrush(pg.mkBrush(c.force))
        self.hand.setSymbolPen(None)
        for label in self.labels:
            label.setColor(c.muted)
        if self._view is not None:
            self.show(self._view)

    # ------------------------------------------------------------- drawing
    def fit(self, v: view.BodyView) -> None:
        """Magnify the motion to its size now (see `_Scale`); held still while the hand pulls."""
        if self.held is None:
            self.scale.fit(v.peak, (1e-6 if v.axial else 1e-5) * v.length)
        self._gain(v)

    def _gain(self, v: view.BodyView) -> None:
        size = self.scale.size
        self.gain = (REACH * ROW) / size if not v.axial else 0.4 * v.length / (view.SECTIONS - 1) / size

    def ready(self, size: float) -> None:
        """Before a pull (see `_Scale.at_least`)."""
        self.scale.at_least(size)
        if self._view is not None:
            self._gain(self._view)

    def show(self, v: view.BodyView) -> None:
        self._view = v
        L, g = v.length, self.gain
        pad = 0.06 * L
        self.setXRange(-pad, L + pad, padding=0)
        self.setYRange(-2.1 * ROW, 2.1 * ROW, padding=0)
        for r, y in zip(self.rests, (ROW, -ROW)):
            r.setData([0.0, L], [y, y])
        self.labels[0].setPos(0.0, 2.0 * ROW)
        self.labels[1].setPos(0.0, -0.05 * ROW)
        if v.axial:
            self._show_bar(v)
        else:
            self._show_bent(v)
        self._show_ends(v)
        grips_x, grips_y = [L], [0.0]
        if v.joint is not None:
            grips_x.append(v.joint)
            grips_y.append(0.0)
            self.joint_line.setData([v.joint, v.joint], [-2 * ROW, 2 * ROW])
        else:
            self.joint_line.setData([], [])
        self.grips.setData(grips_x, grips_y)
        if v.held is not None:
            self.hand.setData([v.held], [ROW + g * float(np.interp(v.held, v.x, v.u)) if not v.axial else ROW])
        else:
            self.hand.setData([], [])

    def _show_bent(self, v: view.BodyView) -> None:
        g = self.gain
        y = ROW + g * v.u
        if v.joint is not None:
            near = v.x <= v.joint + 1e-12
            self.continuum.setData(v.x[near], y[near])
            self.far.setData(v.x[~near], y[~near])
        else:
            self.continuum.setData(v.x, y)
            self.far.setData([], [])
        self.mesh_line.setData(v.curve_x, -ROW + g * v.curve)
        light = ~v.heavy
        self.nodes.setData(v.nodes[light], -ROW + g * v.w[light])
        self.heavy.setData(v.nodes[v.heavy], -ROW + g * v.w[v.heavy])
        self.nodes.setSymbolSize(7)
        self.heavy.setSymbolSize(11)
        self.sections.setData([], [])
        self.mesh_sections.setData([], [])

    def _show_bar(self, v: view.BodyView) -> None:
        g = self.gain
        rest, now = view.sections(v, g)
        half = 0.35 * ROW
        xs = np.repeat(now, 2)
        ys = np.tile([ROW - half, ROW + half], now.size)
        self.sections.setData(xs, ys)
        self.continuum.setData([0.0, v.length], [ROW - half, ROW - half])
        self.far.setData([0.0, v.length], [ROW + half, ROW + half])
        self.far.setPen(pg.mkPen(colors.strong, width=1.5))
        mx = v.nodes + g * v.w
        self.mesh_line.setData(mx, np.full(mx.size, -ROW))
        light = ~v.heavy
        self.nodes.setData(mx[light], np.full(int(light.sum()), -ROW))
        self.heavy.setData(mx[v.heavy], np.full(int(v.heavy.sum()), -ROW))
        self.nodes.setSymbolSize(9)
        self.heavy.setSymbolSize(13)
        self.mesh_sections.setData([], [])
        del rest

    def _show_ends(self, v: view.BodyView) -> None:
        """Each end as it's held, at both rows; a shaken end's ground moves with it."""
        L, g = v.length, self.gain
        tick = 0.02 * L
        xs: list[float] = []
        ys: list[float] = []
        for x, end, side in ((0.0, v.left, -1), (L, v.right, 1)):
            for row, field in ((ROW, v.u), (-ROW, v.w)):
                shift = g * float(field[0 if side < 0 else -1]) if field.size else 0.0
                if v.axial:
                    x0, y0 = x + shift, row
                else:
                    x0, y0 = x, row + shift
                if side == 1 and v.matched:  # a dashpot: a rod, a cylinder, a rod to the ground
                    xs += [x0, x0 + 2 * tick, x0 + 2 * tick, x0 + 2 * tick]
                    ys += [y0, y0, y0 - 0.15, y0 + 0.15]
                    xs += [x0 + 1.5 * tick, x0 + 3 * tick, x0 + 1.5 * tick, x0 + 3 * tick, x0 + 3 * tick, x0 + 4 * tick]
                    ys += [y0 - 0.2, y0 - 0.2, y0 + 0.2, y0 + 0.2, y0 - 0.2, y0 - 0.2]
                    xs += [x0 + 3 * tick, x0 + 3 * tick, x0 + 4 * tick, x0 + 4 * tick]
                    ys += [y0 + 0.2, y0 + 0.2, y0 - 0.3, y0 + 0.3]
                    continue
                if end in (End.FIXED, End.CLAMPED):
                    xs += [x0, x0]
                    ys += [y0 - 0.35, y0 + 0.35]
                    for k in range(4):
                        yk = y0 - 0.35 + 0.233 * k
                        xs += [x0, x0 + side * tick]
                        ys += [yk + 0.15, yk]
                elif end is End.PINNED:
                    xs += [x0, x0 - tick, x0 - tick, x0 + tick, x0 + tick, x0]
                    ys += [y0, y0 - 0.25, y0 - 0.25, y0 - 0.25, y0 - 0.25, y0]
                elif not v.axial:  # free: a ring sliding on a rod (a string's); a beam's or bar's end is bare
                    xs += [x, x]
                    ys += [row - 0.9, row + 0.9]
        self.ends.setData(xs, ys)

    # ------------------------------------------------------------- the hand
    def _row_value(self, pos: QtCore.QPointF) -> float:
        """The pulled point's displacement (m) at `pos`."""
        v = self._view
        assert v is not None, "drawn before it's taken"
        if v.axial:
            return (pos.x() - self._pressed_at.x()) / self.gain
        row = ROW if self._pressed_at.y() >= 0 else -ROW
        return (pos.y() - row) / self.gain

    def grip_at(self, pos: QtCore.QPointF) -> str | None:
        v = self._view
        if v is None:
            return None
        near = GRIP * v.length
        if abs(pos.x() - v.length) <= near and abs(pos.y()) <= 0.4 * ROW:
            return "length"
        if v.joint is not None and abs(pos.x() - v.joint) <= near and abs(pos.y()) <= 0.4 * ROW:
            return "joint"
        return None

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        grip = self.grip_at(pos)
        if grip is not None:
            return grip
        v = self._view
        if v is None or not 0.0 < pos.x() < v.length or abs(abs(pos.y()) - ROW) > 0.95 * ROW:
            return None
        return float(pos.x() / v.length)

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        self._pressed_at = pos
        self._pulling = False
        if isinstance(what, str):
            assert self._view is not None, "drawn before it's taken"
            self._grip_length = self._view.length
            self.grip_taken.emit(what)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        v = self._view
        assert v is not None, "drawn before it's taken"
        if isinstance(what, str):
            if what == "length":
                self.grip_moved.emit(what, max(pos.x(), 0.05 * self._grip_length) / self._grip_length)
            else:
                self.grip_moved.emit(what, float(np.clip(pos.x() / v.length, 0.05, 0.95)))
            return
        if not self._pulling:
            if not self._moved(pos):
                return
            self._pulling = True
            assert isinstance(what, float), "a press on a body holds a point"
            self.grabbed.emit(what)
        self.pulled.emit(self._row_value(pos))

    def _let_go(self, what: object) -> None:
        if isinstance(what, str):
            self.grip_released.emit(what)
            return
        if self._pulling:
            self._pulling = False
            self.released.emit()
        else:
            assert isinstance(what, float), "a press on a body holds a point"
            self.tapped.emit(what)

    # ------------------------------------------------------------- tests
    def point(self, s: float, mesh: bool = False) -> QtCore.QPointF:
        """Where s along the body is, in view coordinates, on its row (tests press there)."""
        v = self._view
        assert v is not None, "drawn"
        return QtCore.QPointF(s * v.length, -ROW if mesh else ROW)

    def grip_point(self, name: str) -> QtCore.QPointF:
        v = self._view
        assert v is not None, "drawn"
        x = v.length if name == "length" else v.joint
        assert x is not None, "the grip is there"
        return QtCore.QPointF(x, 0.0)


class PlateView(_Hand, pg.PlotWidget):
    """The plate from above (see the module)."""

    grabbed = QtCore.Signal(object)  # (x, y), m
    pulled = QtCore.Signal(float)
    released = QtCore.Signal()
    tapped = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The plate, its deflection in color")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.setAspectLocked(True)
        item = self.getPlotItem()
        item.setLabel("bottom", "x", units="m")
        item.setLabel("left", "y", units="m")
        self.scale = _Scale()
        self.image = pg.ImageItem()
        self.iso = pg.IsocurveItem(level=0.0)
        self.iso.setParentItem(self.image)
        self.outline = pg.PlotDataItem()
        self.drive = pg.PlotDataItem(pen=None, symbol="+", symbolSize=16)
        self.hand = pg.PlotDataItem(pen=None, symbol="o", symbolSize=10)
        for it in (self.image, self.outline, self.drive, self.hand):
            self.addItem(it)
        self._view: view.PlateView | None = None
        self._pressed_at = QtCore.QPointF()
        self._pulling = False
        self._shape: tuple | None = None
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        cmap = pg.ColorMap(
            [0.0, 0.5, 1.0], [QtGui.QColor(c.mode[1]), QtGui.QColor(c.background), QtGui.QColor(c.mode[0])]
        )
        self.image.setLookupTable(cmap.getLookupTable(nPts=256))
        self.iso.setPen(pg.mkPen(c.strong, width=2))
        self.outline.setPen(pg.mkPen(c.muted, width=1.5))
        self.drive.setSymbolPen(pg.mkPen(c.force, width=2.5))
        self.hand.setSymbolBrush(pg.mkBrush(c.force))
        self.hand.setSymbolPen(None)
        if self._view is not None:
            self.show(self._view)

    def ready(self, size: float) -> None:
        self.scale.at_least(size)

    def show(self, v: view.PlateView) -> None:
        self._view = v
        size = self.scale.size if self.held is not None else self.scale.fit(v.peak, 1e-7 * v.a)
        u = np.nan_to_num(v.u).T  # ImageItem: x first
        self.image.setImage(u, levels=(-size, size), autoLevels=False)
        self.iso.setData(u, level=0.0)
        dx, dy = v.x[1] - v.x[0], v.y[1] - v.y[0]
        shape = (v.x[0], v.y[0], dx, dy, u.shape)
        if shape != self._shape:
            self._shape = shape
            self.image.setRect(QtCore.QRectF(v.x[0] - dx / 2, v.y[0] - dy / 2, dx * u.shape[0], dy * u.shape[1]))
            if v.circular:
                t = np.linspace(0, 2 * math.pi, 121)
                self.outline.setData(v.a * np.cos(t), v.a * np.sin(t))
            else:
                self.outline.setData([0, v.a, v.a, 0, 0], [0, 0, v.b, v.b, 0])
            pad = 0.05 * max(v.a, v.b)
            lo_x, hi_x = (-v.a, v.a) if v.circular else (0.0, v.a)
            lo_y, hi_y = (-v.a, v.a) if v.circular else (0.0, v.b)
            self.getPlotItem().vb.setRange(xRange=(lo_x - pad, hi_x + pad), yRange=(lo_y - pad, hi_y + pad), padding=0)
        self.drive.setData(*([v.drive[0]], [v.drive[1]]) if v.drive is not None else ([], []))
        self.hand.setData(*([v.held[0]], [v.held[1]]) if v.held is not None else ([], []))

    # ------------------------------------------------------------- the hand
    def _inside(self, pos: QtCore.QPointF) -> bool:
        v = self._view
        if v is None:
            return False
        if v.circular:
            return math.hypot(pos.x(), pos.y()) < v.a
        return 0.0 < pos.x() < v.a and 0.0 < pos.y() < v.b

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        return (float(pos.x()), float(pos.y())) if self._inside(pos) else None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        self._pressed_at = pos
        self._pulling = False

    def _pull(self, pos: QtCore.QPointF) -> None:
        v = self._view
        assert v is not None, "drawn before it's taken"
        if not self._pulling:
            if not self._moved(pos):
                return
            self._pulling = True
            self.grabbed.emit(self.held)
        span = max(v.a, v.b)
        self.pulled.emit((pos.y() - self._pressed_at.y()) / span * 4 * self.scale.size)

    def _let_go(self, what: object) -> None:
        if self._pulling:
            self._pulling = False
            self.released.emit()
        else:
            self.tapped.emit(what)

    def point(self, x: float, y: float) -> QtCore.QPointF:
        return QtCore.QPointF(x, y)
