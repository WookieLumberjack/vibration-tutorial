"""Fluid–structure's body drawn live (#478 items 1, 4): the cylinder on its spring in water, its flow drawn round
it, or the tank of water held still or on its structure, the surface sloshing.

`FluidView` draws what `view_models/live_fluid.LiveFluid` runs (`set_body` for what it is, `show` each frame):

- **The cylinder** (a meter of it, seen end on) on a spring and a damper from the wall, in water or air, open or
  inside a pipe (a ring, fixed). Round it, the potential flow it makes as it moves: the fluid's speed in color and
  its streamlines, moving with it and fading as it slows (the flow is the body's velocity's, now: at the end of a
  swing the fluid stops too).
- **The tank** of water, its surface η(x) from the modes' heights (`live_fluid.surface`), held still on the ground,
  or on a structure (a block on its spring and damper).

The motion is drawn magnified, the body's and the surface's apart (each held to its room by the page's scales; in a
pipe the cylinder's swing is held inside the gap); the scale bar under it reads the body's, the text beside it the
surface's.

**The hand** (the view only forwards it; what it means is the page's and the model's `hold`): press on the cylinder
or the structure and drag it sideways (`grabbed("body")`, `pulled(x)` in meters from rest, `let_go`), or on the
water near the far wall and drag it up or down (`grabbed("surface")`, `pulled(η)`). **Grips**: the handle on the
cylinder (its density), on the spring and the damper (stiffer, more damping: drag up), on the structure (its mass):
`grip_taken(name)`, `grip_moved(name, distance)`, `grip_released(name)`.

Working on it: `tests/test_fluid_page.py` plucks, taps and drags the grips with synthetic mouse events.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.added_mass import Body, flow
from ..course.style import colors, text_on
from ..view_models import live_fluid as lf
from ..view_models.text import fmt
from ..view_models.text import number as sig
from .animation import damper_path, spring_path
from .drag import Grabbable

VIEW = QtCore.QRectF(-0.25, -0.95, 3.0, 1.7)
REST_X = 1.45  # the cylinder's center at rest
RC = 0.2  # its radius, drawn
SPRING_Y, DAMPER_Y = 0.09, -0.09
SWING = 0.35  # display units the largest recent swing is drawn across
SURFACE_ROOM = 0.16  # and the surface's
MAX_DRAG = 0.45
GRIP_R = 0.06
DRAWN_GAP = 1.6  # a pipe's radius over the cylinder's, drawn at least: a narrower gap is drawn this wide
GRID = 121  # points across the flow
STREAMLINES = 12
GROUND = -0.6  # the held tank's floor
BLOCK = (0.75, -0.72, 1.6, 0.3)  # the structure: left, bottom, width, height
TANK_ROOM = 2.25, 1.15  # the held tank's width and height, at most
TANK_ON_ROOM = 1.5, 0.95
FREEBOARD = 0.22  # drawn above the water
SHALLOWEST = 0.2  # the water drawn at least this deep (a shallower tank is drawn deeper, and says so)
SCALE_Y = -0.85
TIP = (
    "<p>What runs, moving (magnified: the bar underneath is to scale).</p><p><b>The cylinder</b>, seen end on: drag "
    "it sideways and let go to pluck it. The fluid round it moves with it (its speed in color, its streamlines). "
    "Drag the handle on it (heavier up or right), on the spring or on the damper (up: more) to change it as it "
    "rings.</p><p><b>The tank</b>: drag the water at the far wall up or down and let go to tap it; on a structure, "
    "drag the structure sideways to pluck it, or its handle to change its mass.</p>"
)


def _length(m: float) -> str:
    return fmt(m, "m", largest="", smallest="µ")


def drawn_gap(p: lf.Params) -> float:
    """The pipe's radius over the cylinder's as drawn: at least DRAWN_GAP, so the cylinder has room to move."""
    return max(p.gap_ratio, DRAWN_GAP)


class FluidView(Grabbable, pg.PlotWidget):
    grabbed = QtCore.Signal(str)  # "body" or "surface"
    pulled = QtCore.Signal(float)  # m: the body from rest, or the surface at the far wall
    let_go = QtCore.Signal()
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)  # display units since taken (+ to grow)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("The body, moving")
        self.setToolTip(TIP)
        self.setMouseTracking(True)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setRange(VIEW, padding=0)
        self.params = lf.Params()
        self.gain = 1.0  # display units a meter: the body
        self.surface_gain = 1.0  # and the surface
        self.held: object = False  # "body", "surface", or a grip's name
        self._grip_from: QtCore.QPointF | None = None
        self._grab_dx = 0.0
        self._offset = 0.0  # the body's drawn offset now
        self._tank = (0.0, GROUND, 1.0, 0.0)  # left, floor, display units a meter, the water's drawn depth (at rest)
        self._flow_half = 0.8
        self._deeper = False

        def add(item, z: float = 0.0):
            item.setZValue(z)
            self.addItem(item)
            return item

        self.water_box = add(QtWidgets.QGraphicsRectItem(), -2)  # open water round the cylinder
        self.pipe_water = add(QtWidgets.QGraphicsEllipseItem(), -2)
        self.flow_image = add(pg.ImageItem(axisOrder="row-major"), -1)
        self.streamlines = [pg.IsocurveItem(axisOrder="row-major") for _ in range(STREAMLINES)]
        for line in self.streamlines:
            line.setParentItem(self.flow_image)
        self.pipe = add(QtWidgets.QGraphicsEllipseItem(), 3)
        self.wall = add(pg.PlotDataItem(), 1)
        self.hatch = add(pg.PlotDataItem(connect="finite"), 1)
        self.spring = add(pg.PlotDataItem(), 2)
        self.damper = add(pg.PlotDataItem(connect="finite"), 2)
        self.cylinder = add(QtWidgets.QGraphicsEllipseItem(), 5)
        self.block = add(QtWidgets.QGraphicsRectItem(), 5)
        self.water = add(QtWidgets.QGraphicsPolygonItem(), 4)
        self.surface = add(pg.PlotDataItem(), 6)
        self.level = add(pg.PlotDataItem(), 4)  # the surface at rest, dashed
        self.tank = add(pg.PlotDataItem(), 6)
        self.ground = add(pg.PlotDataItem(connect="finite"), 1)
        self.body_label = add(pg.TextItem(anchor=(0.5, 0.0)), 7)
        self.k_label = add(pg.TextItem(anchor=(0.5, 1.0)), 7)
        self.c_label = add(pg.TextItem(anchor=(0.5, 0.0)), 7)
        self.water_label = add(pg.TextItem(anchor=(0.5, 0.5)), 7)
        self.grips: dict[str, QtWidgets.QGraphicsEllipseItem] = {
            name: add(QtWidgets.QGraphicsEllipseItem(), 8) for name in lf.GRIPS
        }
        self.scale_bar = add(pg.PlotDataItem([0.0, SWING], [SCALE_Y, SCALE_Y]))
        self.scale_text = add(pg.TextItem(anchor=(0, 0.5)))
        self.scale_text.setPos(SWING + 0.05, SCALE_Y)
        self.apply_theme()

    # ------------------------------------------------------------- what it is
    def apply_theme(self) -> None:
        c = colors
        pen = pg.mkPen(c.structure, width=2)
        self.wall.setPen(pg.mkPen(c.structure, width=4))
        for item in (self.hatch, self.spring, self.damper, self.ground):
            item.setPen(pen)
        self.tank.setPen(pg.mkPen(c.structure, width=3))
        water = pg.mkColor(c.mass[0])
        water.setAlpha(45)
        for item in (self.water_box, self.pipe_water, self.water):
            item.setBrush(QtGui.QBrush(water))
            item.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
        self.pipe.setPen(pg.mkPen(c.structure, width=4))
        self.pipe.setBrush(QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush))
        clear = pg.mkColor(c.mass[0])
        clear.setAlpha(0)
        self.flow_image.setLookupTable(
            pg.ColorMap([0.0, 1.0], [clear, pg.mkColor(c.mass[0])]).getLookupTable(nPts=256, alpha=True)
        )
        for line in self.streamlines:
            line.setPen(pg.mkPen(c.strong, width=1))
        fill = c.mass[1]
        for item in (self.cylinder, self.block):
            item.setBrush(pg.mkBrush(fill))
            item.setPen(pg.mkPen(c.structure, width=1.5))
        self.surface.setPen(pg.mkPen(c.mass[0], width=3))
        self.level.setPen(pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DashLine))
        for label in (self.k_label, self.c_label, self.water_label):
            label.setColor(c.muted)
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        self.scale_bar.setPen(pg.mkPen(c.grey, width=2))
        self.scale_text.setColor(c.muted)
        if hasattr(self, "params"):  # the labels' colors depend on the body
            self.set_body(self.params)

    def set_body(self, p: lf.Params) -> None:
        """What runs (see the module): its parts shown, its fixed geometry and labels."""
        self.params = p
        cyl, on = p.body == lf.CYLINDER, p.body == lf.TANK_ON
        for item in (self.cylinder, self.flow_image, self.water_box):
            item.setVisible(cyl)
        walled = cyl and math.isfinite(p.gap_ratio)
        self.pipe.setVisible(walled)
        self.pipe_water.setVisible(walled)
        self.water_box.setVisible(cyl and not walled)
        for item in (self.water, self.surface, self.level, self.tank, self.water_label):
            item.setVisible(not cyl)
        self.block.setVisible(on)
        self.body_label.setVisible(p.body != lf.TANK_HELD)
        self.ground.setVisible(p.body == lf.TANK_HELD)
        sprung = cyl or on
        for item in (self.wall, self.hatch, self.spring, self.damper, self.k_label):
            item.setVisible(sprung)
        self.c_label.setVisible(cyl)
        self.body_label.setColor(text_on(colors.mass[1]) if on else colors.muted)
        for name, grip in self.grips.items():
            grip.setVisible(name in self._grip_names())
        if cyl:
            self._set_cylinder(p)
        else:
            self._set_tank(p)
        if cyl:
            self._wall(-0.45, 0.45)
        else:
            self._wall(BLOCK[1] - 0.05, BLOCK[1] + BLOCK[3] + 0.05)

    def _grip_names(self) -> tuple[str, ...]:
        body = self.params.body
        return (
            ("density", "stiffness", "damping")
            if body == lf.CYLINDER
            else ("structure_mass",)
            if body == lf.TANK_ON
            else ()
        )

    def _wall(self, bottom: float, top: float) -> None:
        self.wall.setData([0, 0], [bottom, top])
        hx, hy = [], []
        for yy in np.linspace(bottom + 0.05, top, 7):
            hx += [0, -0.1, np.nan]
            hy += [yy, yy - 0.1, np.nan]
        self.hatch.setData(hx, hy)

    def _set_cylinder(self, p: lf.Params) -> None:
        walled = math.isfinite(p.gap_ratio)
        Ro = RC * drawn_gap(p) if walled else math.inf
        self.water_box.setRect(QtCore.QRectF(0.6, -0.8, VIEW.right() - 0.6, 1.55))  # under all of the flow drawn
        if walled:
            for item in (self.pipe, self.pipe_water):
                item.setRect(QtCore.QRectF(REST_X - Ro, -Ro, 2 * Ro, 2 * Ro))
        half = 1.05 * Ro if walled and Ro < 0.75 else 0.75
        self._flow_half = half
        x = np.linspace(-half, half, GRID)
        f = flow(Body(radius=RC, outer=Ro), x, x)
        speed = np.nan_to_num(np.hypot(f.u, f.v), nan=0.0)
        top = max(float(speed.max()), 1e-9)
        self.flow_image.setImage(speed, levels=(0.1 * top, top), autoLevels=False)  # the far field clear
        reach = float(np.max(np.abs(f.contours)))
        levels = np.linspace(-reach, reach, STREAMLINES + 2)[1:-1]
        for line, level in zip(self.streamlines, levels):
            line.setData(f.contours)  # inside the body, under it
            line.setLevel(float(level))
        self.body_label.setText(f"m = {fmt(p.mass, 'kg')}/m")
        narrow = walled and p.gap_ratio < DRAWN_GAP
        self.water_label.setVisible(narrow)
        if narrow:
            self.water_label.setText(f"the gap, {fmt(p.radius * (p.gap_ratio - 1), 'm', smallest='m')}, drawn wider")
            self.water_label.setPos(REST_X, -RC * DRAWN_GAP - 0.07)
        self.k_label.setText(f"k = {fmt(p.stiffness, 'N/m', largest='M')}")
        self.c_label.setText(f"c = {fmt(p.damping, 'N·s/m', largest='k', smallest='m')}")

    def _set_tank(self, p: lf.Params) -> None:
        on = p.body == lf.TANK_ON
        width, height = TANK_ON_ROOM if on else TANK_ROOM
        depth = max(p.depth, 0.0)
        s = min(width / p.length, (height - FREEBOARD) / max(depth, 0.01))
        centre = BLOCK[0] + BLOCK[2] / 2 if on else 1.3
        floor = BLOCK[1] + BLOCK[3] if on else GROUND
        drawn = max(depth * s, SHALLOWEST) if depth > 0 else 0.0
        self._tank = (centre - p.length * s / 2, floor, s, drawn)
        self._deeper = depth * s < drawn
        if on:
            self.k_label.setText(f"k = {fmt(p.structure_stiffness, 'N/m', largest='M')}")
            self.body_label.setText(f"M = {sig(p.structure_mass / 1000)} t")
        else:
            gx = np.linspace(self._tank[0] - 0.2, self._tank[0] + p.length * s + 0.2, 12)
            hx, hy = [float(gx[0]), float(gx[-1]), np.nan], [GROUND, GROUND, np.nan]
            for xx in gx[1:]:
                hx += [float(xx), float(xx) - 0.1, np.nan]
                hy += [GROUND, GROUND - 0.1, np.nan]
            self.ground.setData(hx, hy)
        mass = p.tank().liquid_mass
        deeper = ", drawn deeper" if self._deeper else ""
        self.water_label.setText(f"{sig(mass)} kg of water{deeper}" if depth > 0 else "empty")

    # ------------------------------------------------------------- the motion
    def fit(self, peak: float, surface_peak: float, body_room: float, at_once: bool = False) -> None:
        """Magnify: the largest recent swing `peak` (m) to fill `body_room` (≤ SWING; a pipe's gap holds it
        less), the surface's to SURFACE_ROOM; at once if it grew, slowly as it dies; never under the hand."""
        if self.held is not False:
            return
        for name, value, room in (("gain", peak, body_room), ("surface_gain", surface_peak, SURFACE_ROOM)):
            target = room / max(value, 1e-6)
            now = getattr(self, name)
            setattr(self, name, target if at_once or target < now else now + 0.03 * (target - now))

    def body_room(self) -> float:
        """How far the body may be drawn from rest: SWING, or inside a pipe 60 % of its gap."""
        p = self.params
        if p.body == lf.CYLINDER and math.isfinite(p.gap_ratio):
            return min(SWING, 0.6 * RC * (drawn_gap(p) - 1))
        return SWING

    def show(self, x: float, heights: np.ndarray, flowing: float) -> None:
        """The body at x (m), the surface by its modes' heights, the flow at `flowing` (0 to 1) of its recent
        strongest."""
        p = self.params
        self._offset = off = self.gain * x
        if p.body == lf.CYLINDER:
            cx = REST_X + off
            self.cylinder.setRect(QtCore.QRectF(cx - RC, -RC, 2 * RC, 2 * RC))
            h = self._flow_half
            self.flow_image.setRect(QtCore.QRectF(cx - h, -h, 2 * h, 2 * h))
            self.flow_image.setOpacity(min(max(flowing, 0.0), 1.0))
            left = cx - RC
            self._springs(left, 0.0, REST_X - RC)
            self.body_label.setPos(cx, -0.64)
            self.k_label.setPos(0.45 * left, SPRING_Y + 0.15)
            self.c_label.setPos(0.45 * left, DAMPER_Y - 0.15)
        else:
            self._draw_tank(off if p.body == lf.TANK_ON else 0.0, heights)
        self._place_grips()
        body = f"= {_length(SWING / self.gain)}"
        surface = f"= {_length(SWING / self.surface_gain)} of the surface"
        text = body if p.body == lf.CYLINDER else surface if p.body == lf.TANK_HELD else f"{body}; {surface}"
        self.scale_text.setText(text)

    def _springs(self, left: float, base: float, rest_left: float) -> None:
        self.spring.setData(*spring_path(0.0, left, base + SPRING_Y))
        self.damper.setData(*damper_path(0.0, left, base + DAMPER_Y, rest_left))

    def _draw_tank(self, off: float, heights: np.ndarray) -> None:
        p = self.params
        x0, floor, s, d = self._tank
        x0 += off
        width = p.length * s
        top = floor + d + FREEBOARD
        self.tank.setData([x0, x0, x0 + width, x0 + width], [top, floor, floor, top])
        if p.body == lf.TANK_ON:
            bx, by, bw, bh = BLOCK
            self.block.setRect(QtCore.QRectF(bx + off, by, bw, bh))
            mid = by + bh / 2
            self._springs(bx + off, mid, bx)
            self.body_label.setPos(bx + off + bw / 2, by + bh - 0.02)
            self.k_label.setPos(0.45 * (bx + off), mid + SPRING_Y + 0.13)
        xs, eta = lf.surface(p, heights)
        sx = x0 + xs * s
        sy = np.maximum(floor + d + self.surface_gain * eta, floor) if d > 0 else np.full(xs.size, floor)
        self.surface.setData(sx, sy)
        self.level.setData([x0, x0 + width], [floor + d, floor + d])
        poly = [QtCore.QPointF(float(a), float(b)) for a, b in zip(sx, sy)]
        poly += [QtCore.QPointF(x0 + width, floor), QtCore.QPointF(x0, floor)]
        self.water.setPolygon(QtGui.QPolygonF(poly))
        self.water_label.setPos(x0 + width / 2, floor + d / 2 if d > 0 else floor + FREEBOARD / 2)

    def _grip_spots(self) -> dict[str, tuple[float, float]]:
        p = self.params
        if p.body == lf.CYLINDER:
            cx = REST_X + self._offset
            left = cx - RC
            return {
                "density": (cx + 0.7 * RC, 0.7 * RC),
                "stiffness": (0.5 * left, SPRING_Y),
                "damping": (0.3 * left, DAMPER_Y),
            }
        if p.body == lf.TANK_ON:
            bx, by, bw, _ = BLOCK
            return {"structure_mass": (bx + bw + self._offset, by)}
        return {}

    def _place_grips(self) -> None:
        for name, (gx, gy) in self._grip_spots().items():
            self.grips[name].setRect(QtCore.QRectF(gx - GRIP_R, gy - GRIP_R, 2 * GRIP_R, 2 * GRIP_R))

    # ------------------------------------------------------------- the hand
    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip, the body (`"body"`) or the surface at the far wall (`"surface"`) is (tests drag them)."""
        p = self.params
        if name == "body":
            if p.body == lf.CYLINDER:
                return QtCore.QPointF(REST_X + self._offset - 0.3 * RC, -0.3 * RC)
            bx, by, bw, bh = BLOCK
            return QtCore.QPointF(bx + self._offset + 0.25 * bw, by + 0.5 * bh)
        if name == "surface":
            x0, floor, s, d = self._tank
            off = self._offset if p.body == lf.TANK_ON else 0.0
            return QtCore.QPointF(x0 + off + 0.92 * p.length * s, floor + d)
        gx, gy = self._grip_spots()[name]
        return QtCore.QPointF(gx, gy)

    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        for name, (gx, gy) in self._grip_spots().items():
            if (pos.x() - gx) ** 2 + (pos.y() - gy) ** 2 <= (1.5 * GRIP_R) ** 2:
                return name
        p = self.params
        if p.body == lf.CYLINDER:
            cx = REST_X + self._offset
            return "body" if (pos.x() - cx) ** 2 + pos.y() ** 2 <= RC**2 else None
        x0, floor, s, d = self._tank
        off = self._offset if p.body == lf.TANK_ON else 0.0
        width = p.length * s
        if d > 0 and x0 + off + width / 2 <= pos.x() <= x0 + off + width and abs(pos.y() - (floor + d)) <= 0.15:
            return "surface"
        if p.body == lf.TANK_ON:
            bx, by, bw, bh = BLOCK
            if bx + self._offset <= pos.x() <= bx + self._offset + bw and by <= pos.y() <= by + bh:
                return "body"
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        if what not in ("body", "surface"):
            self._grip_from = pos
            self.grip_taken.emit(what)
            return
        self._grab_dx = pos.x() - (REST_X + self._offset) if self.params.body == lf.CYLINDER else pos.x() - self._offset
        self.grabbed.emit(what)
        self._pull(pos)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        if what == "surface":
            _, floor, _, d = self._tank
            eta = float(np.clip(pos.y() - floor - d, -SURFACE_ROOM, SURFACE_ROOM))
            self.pulled.emit(eta / self.surface_gain)
            return
        if what == "body":
            rest = REST_X if self.params.body == lf.CYLINDER else 0.0
            room = min(MAX_DRAG, 1.3 * self.body_room())
            offset = float(np.clip(pos.x() - self._grab_dx - rest, -room, room))
            self.pulled.emit(offset / self.gain)
            return
        start = self._grip_from
        assert isinstance(what, str) and start is not None, "a grip's drag starts where it was taken"
        dx, dy = pos.x() - start.x(), pos.y() - start.y()
        self.grip_moved.emit(what, dx + dy if what in ("density", "structure_mass") else dy)

    def _let_go(self, what: object) -> None:
        if what in ("body", "surface"):
            self.let_go.emit()
            return
        self._grip_from = None
        self.grip_released.emit(str(what))

    def start_pull(self, what: str, value: float) -> None:
        """Ready the scale for a pull from `value` (m): room to pull it, about 20 mm at rest (a surface 10 mm)."""
        if what == "body":
            self.gain = min(self.gain, self.body_room() / 0.02, 0.7 * self.body_room() / max(abs(value), 1e-9))
        else:
            self.surface_gain = min(self.surface_gain, SURFACE_ROOM / 0.01, 0.7 * SURFACE_ROOM / max(abs(value), 1e-9))
