"""Deriving the equations' bodies drawn (#478 Phase 4): the disc rolling on its sliding block, and the double
pendulum, each plucked and changed by its grips as it moves.

Both are drawn to scale in meters. They only draw and forward what the hand does; what a drag means is the view
model's (`view_models/deriving.py`'s `GRIPS`) and the live models' (`hold`/`let_go`, `set_system`):

- `DiscBlockView`: the wall and the floor, the block on its spring k₁ and damper c₁, the post on it and the disc on
  its spring k₂ and damper c₂, a spoke turning θ = s/r as it rolls. While the floor holds the block, a bar under it
  says so. **Pluck:** take the block or the disc and slide it: `grabbed("block" | "disc")`, `pulled(x, s)`
  (meters, the other kept where it was), `released()`. **Grips** (rings): the block's corner and the disc's axle
  (up: heavier), the disc's rim (out: wider), each spring and damper (up: stiffer). `grip_taken(name)`,
  `grip_moved(name, value)` (the rim's: the pointer's distance from the axle over where the grip was; the others:
  meters dragged up), `grip_released(name)`.
- `DoublePendulumView`: the pivot, the rods and bobs; the linear ghost (gray) and the twin (faint rings) from the
  same release. **Pluck:** take a bob and turn it: `grabbed("upper" | "lower")`, `turned(θ₁, θ₂)` (rad: the upper
  bob about the pivot with the lower rod's angle kept, or the lower about the upper bob), `released()`. **Grips**:
  on each rod (slid along it: its length) and each bob's edge (up: heavier).

The view fits the bodies, and holds still while a grip is dragged so the change is seen.

Working on it: `tests/test_deriving_page.py` plucks them and drags their grips.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.disc_block import DiscBlock, Shape
from ..core.double_pendulum import DoublePendulum
from ..course.style import colors
from ..view_models.grips import body_size
from ..view_models.text import fmt
from ..view_models.text import number as sig
from .drag import Grabbable

DISC_TIP = (
    "<p>The block on the floor, tied to the wall, and the disc rolling on it, tied to the post (drawn to scale). "
    "The spoke shows the disc turning, θ = s/r. A bar under the block shows the floor holding it still.</p>"
    "<p><b>Pluck it:</b> drag the block or the disc along and let go. <b>Change it as it runs:</b> drag the ring "
    "on the block's corner or on the disc's axle up for more mass, the ring on the disc's rim out for a wider "
    "disc, or the rings on the springs and dampers up for stiffer ones. The motion carries on.</p>"
)
PENDULUM_TIP = (
    "<p>The double pendulum (drawn to scale). The gray ghost is the linear model's swing from the same release; "
    "the faint rings are its twin, let go a millionth of a radian further over.</p>"
    "<p><b>Pluck it:</b> drag either bob round and let go. <b>Change it as it swings:</b> slide the ring on a rod "
    "to change its length, or drag the ring on a bob up for a heavier one.</p>"
)
GRIP_R = 0.012  # m: a grip's radius on the disc's drawing
WALL = -0.32  # m: the wall's face, the block's rest left edge at 0
BLOCK_W, BLOCK_H = 0.5, 0.12  # m: the 2 kg block's size
REST_ON_BLOCK = 0.33  # m: the disc's axle at rest from the block's left edge
POST_AT = 0.03  # m: the post from the block's left edge
PULL_LIMIT = 0.08  # m: the farthest a hand slides the block or the disc
SPAN_PAD = 0.04  # m


def _zigzag(x0: float, x1: float, y: float, turns: int = 6, amp: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """A spring from x0 to x1 at height y: straight leads, a zigzag between."""
    lead = 0.12 * (x1 - x0)
    a, b = x0 + lead, x1 - lead
    xs = [x0, a] + [a + (i + 0.5) * (b - a) / (2 * turns) for i in range(2 * turns)] + [b, x1]
    ys = [y, y] + [y + (amp if i % 2 == 0 else -amp) for i in range(2 * turns)] + [y, y]
    return np.array(xs), np.array(ys)


def _dashpot(x0: float, x1: float, y: float, half: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """A damper from x0 to x1 at height y: a cylinder open to the right and a piston in it (NaN breaks)."""
    mid = 0.5 * (x0 + x1)
    left, right = mid - 0.03, mid + 0.025
    n = np.nan
    xs = [x0, left, n, left, right, n, left, right, n, left, left, n, mid + 0.005, x1, n, mid + 0.005, mid + 0.005]
    ys = [
        y,
        y,
        n,
        y + half,
        y + half,
        n,
        y - half,
        y - half,
        n,
        y - half,
        y + half,
        n,
        y,
        y,
        n,
        y - 0.7 * half,
        y + 0.7 * half,
    ]
    return np.array(xs), np.array(ys)


def _hatch(x0: float, x1: float, y: float, below: bool) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [x0, x1, np.nan], [y, y, np.nan]
    step = 0.03
    sign = -1.0 if below else 1.0
    x = x0
    while x <= x1 + 1e-9:
        xs += [x, x - step, np.nan]
        ys += [y, y + sign * step, np.nan]
        x += step
    return np.array(xs), np.array(ys)


def _wall(x: float, y0: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [x, x, np.nan], [y0, y1, np.nan]
    y = y0
    while y <= y1 + 1e-9:
        xs += [x, x - 0.03, np.nan]
        ys += [y, y - 0.03, np.nan]
        y += 0.03
    return np.array(xs), np.array(ys)


def _circle(item: QtWidgets.QGraphicsEllipseItem, x: float, y: float, r: float) -> None:
    item.setRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))


def _view(widget: pg.PlotWidget, name: str, tip: str) -> None:
    widget.setAccessibleName(name)
    widget.setToolTip(tip)
    widget.setMouseTracking(True)
    widget.setMenuEnabled(False)
    widget.setMouseEnabled(x=False, y=False)
    widget.hideButtons()
    widget.hideAxis("left")
    widget.hideAxis("bottom")
    widget.setAspectLocked(True)


class DiscBlockView(Grabbable, pg.PlotWidget):
    grabbed = QtCore.Signal(str)
    pulled = QtCore.Signal(float, float)  # x, s (m)
    released = QtCore.Signal()
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        _view(self, "The disc rolling on the sliding block", DISC_TIP)
        self.system = DiscBlock()
        self.x = self.s = 0.0
        self.stuck = False
        self._from: QtCore.QPointF | None = None
        self._start = (0.0, 0.0)
        self._fitted: tuple | None = None
        self.ground = pg.PlotDataItem(connect="finite")
        self.springs = pg.PlotDataItem(connect="finite")
        self.dampers = pg.PlotDataItem(connect="finite")
        self.post = pg.PlotDataItem()
        self.spoke = pg.PlotDataItem()
        self.grip_bar = pg.PlotDataItem()
        self.block = QtWidgets.QGraphicsRectItem()
        self.disc = QtWidgets.QGraphicsEllipseItem()
        self.axle = QtWidgets.QGraphicsEllipseItem()
        self.values = pg.TextItem(anchor=(0.0, 0.0))
        self.grips = {n: QtWidgets.QGraphicsEllipseItem() for n in ("block", "disc", "radius", "k1", "c1", "k2", "c2")}
        for z, item in enumerate(
            (self.ground, self.springs, self.dampers, self.block, self.post, self.disc, self.spoke, self.axle)
        ):
            item.setZValue(z)
            self.addItem(item)
        self.grip_bar.setZValue(9)
        self.addItem(self.grip_bar)
        for grip in self.grips.values():
            grip.setZValue(30)
            self.addItem(grip)
        self.addItem(self.values)
        self.set_system(self.system)
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        for item in (self.ground, self.springs, self.dampers):
            item.setPen(pg.mkPen(c.structure, width=1.5))
        self.post.setPen(pg.mkPen(c.structure, width=4))
        self.spoke.setPen(pg.mkPen(c.background, width=2.5))
        self.grip_bar.setPen(pg.mkPen(c.energy["friction"], width=6))
        fill = pg.mkColor(c.mass[0])
        fill.setAlpha(70)
        self.block.setPen(pg.mkPen(c.mass[0], width=2))
        self.block.setBrush(pg.mkBrush(fill))
        self.disc.setPen(pg.mkPen(c.structure, width=1.5))
        self.disc.setBrush(pg.mkBrush(c.mass[1]))
        self.axle.setPen(pg.mkPen(c.structure, width=1))
        self.axle.setBrush(pg.mkBrush(c.background))
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        self.values.setColor(c.muted)
        self._draw()

    @property
    def gripping(self) -> bool:
        return isinstance(self.held, str) and not self.held.endswith("-body")

    def _block_size(self) -> tuple[float, float]:
        k = body_size(self.system.block, 2.0)
        return BLOCK_W * k, BLOCK_H * k

    def set_system(self, p: DiscBlock) -> None:
        self.system = p
        ring = p.shape is Shape.RING
        self.disc.setPen(pg.mkPen(colors.mass[1] if ring else colors.structure, width=6 if ring else 1.5))
        self.disc.setBrush(pg.mkBrush(None if ring else colors.mass[1]))
        self.values.setText(
            f"m₁ = {sig(p.block)} kg, m₂ = {sig(p.disc)} kg, r = {fmt(p.radius, 'm')}\n"
            f"k₁ = {sig(p.k1)} N/m, k₂ = {sig(p.k2)} N/m, μ = {sig(p.friction)}"
        )
        self._fit()  # drawn at the next `show`

    def _fit(self) -> None:
        if self.gripping:
            return
        w, h = self._block_size()
        r = self.system.radius
        right = max(w, REST_ON_BLOCK + r) + PULL_LIMIT + SPAN_PAD
        top = h + 2 * r + 0.1
        fitted = (round(right, 4), round(top, 4))
        if fitted == self._fitted:
            return
        self._fitted = fitted
        rect = QtCore.QRectF(WALL - 0.06, -0.06, right - WALL + 0.06, top + 0.06)
        self.setRange(rect, padding=0)
        self.values.setPos(WALL + 0.01, top)

    def show(self, x: float, s: float, stuck: bool = False) -> None:
        self.x, self.s, self.stuck = x, s, stuck
        self._draw()

    def _spots(self) -> dict[str, tuple[float, float]]:
        p = self.system
        w, h = self._block_size()
        x, s = self.x, self.s
        cx, cy = x + REST_ON_BLOCK + s, h + p.radius
        post = x + POST_AT
        a = math.radians(40.0)
        return {
            "block": (x + w, h),
            "disc": (cx, cy + 0.35 * p.radius),
            "radius": (cx + p.radius * math.cos(a), cy + p.radius * math.sin(a)),
            "k1": (0.5 * (WALL + x), 0.68 * h),
            "c1": (0.5 * (WALL + x) - 0.03, 0.3 * h + 0.016),
            "k2": (post + 0.35 * (cx - p.radius - post), cy + 0.016),
            "c2": (post + 0.3 * (cx - post), cy - 0.035 - 0.016),
        }

    def _draw(self) -> None:
        p = self.system
        w, h = self._block_size()
        x, s = self.x, self.s
        r = p.radius
        cx, cy = x + REST_ON_BLOCK + s, h + r
        post = x + POST_AT
        gx, gy = _hatch(WALL, WALL + 1.3, 0.0, below=True)
        wx, wy = _wall(WALL, 0.0, h + 0.05)
        self.ground.setData(np.concatenate([gx, wx]), np.concatenate([gy, wy]))
        sx1, sy1 = _zigzag(WALL, x, 0.68 * h)
        sx2, sy2 = _zigzag(post, cx, cy, turns=5, amp=0.01)
        self.springs.setData(np.concatenate([sx1, [np.nan], sx2]), np.concatenate([sy1, [np.nan], sy2]))
        dx1, dy1 = _dashpot(WALL, x, 0.3 * h)
        dx2, dy2 = _dashpot(post, cx - 0.4 * r, cy - 0.035, half=0.009)
        self.dampers.setData(np.concatenate([dx1, [np.nan], dx2]), np.concatenate([dy1, [np.nan], dy2]))
        self.post.setData([post, post], [h, cy + 0.01])
        self.block.setRect(QtCore.QRectF(x, 0.0, w, h))
        _circle(self.disc, cx, cy, r)
        _circle(self.axle, cx, cy, 0.008)
        theta = s / r if p.spin > 0 else 0.0  # rolling forward turns it clockwise
        self.spoke.setData([cx, cx + 0.85 * r * math.sin(theta)], [cy, cy + 0.85 * r * math.cos(theta)])
        self.grip_bar.setVisible(self.stuck)
        if self.stuck:
            self.grip_bar.setData([x + 0.1 * w, x + 0.9 * w], [-0.008, -0.008])
        for name, (gx_, gy_) in self._spots().items():
            _circle(self.grips[name], gx_, gy_, GRIP_R)

    # ------------------------------------------------------------------ the hand
    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        near = (1.5 * GRIP_R) ** 2
        for name, (gx, gy) in self._spots().items():
            if (pos.x() - gx) ** 2 + (pos.y() - gy) ** 2 <= near:
                return name
        p = self.system
        w, h = self._block_size()
        cx, cy = self.x + REST_ON_BLOCK + self.s, h + p.radius
        if math.hypot(pos.x() - cx, pos.y() - cy) <= p.radius:
            return "disc-body"
        if self.x <= pos.x() <= self.x + w and 0.0 <= pos.y() <= h:
            return "block-body"
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        self._from = pos
        self._start = (self.x, self.s)
        if what in ("disc-body", "block-body"):
            self.grabbed.emit(str(what).removesuffix("-body"))
            return
        assert isinstance(what, str), "a grip's name"
        self.grip_taken.emit(what)

    def _pull(self, pos: QtCore.QPointF) -> None:
        start = self._from
        assert start is not None, "a drag starts where it was taken"
        what = self.held
        dx = pos.x() - start.x()
        x0, s0 = self._start
        if what == "block-body":
            self.pulled.emit(max(-PULL_LIMIT, min(PULL_LIMIT, x0 + dx)), s0)
            return
        if what == "disc-body":
            self.pulled.emit(x0, max(-PULL_LIMIT, min(PULL_LIMIT, s0 + dx)))
            return
        assert isinstance(what, str), "a grip's name"
        if what == "radius":
            _, h = self._block_size()
            cx, cy = x0 + REST_ON_BLOCK + s0, h + self.system.radius
            value = math.hypot(pos.x() - cx, pos.y() - cy) / max(math.hypot(start.x() - cx, start.y() - cy), 1e-9)
        else:
            value = pos.y() - start.y()
        self.grip_moved.emit(what, value)

    def _let_go(self, what: object) -> None:
        self._from = None
        if what in ("block-body", "disc-body"):
            self.released.emit()
            return
        assert isinstance(what, str), "a grip's name"
        self.grip_released.emit(what)
        self._fit()

    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip is, or the block's or the disc's middle ("block-body", "disc-body"), in view coordinates."""
        if name == "block-body":
            w, h = self._block_size()
            return QtCore.QPointF(self.x + 0.6 * w, 0.4 * h)
        if name == "disc-body":
            w, h = self._block_size()
            return QtCore.QPointF(self.x + REST_ON_BLOCK + self.s - 0.4 * self.system.radius, h + self.system.radius)
        gx, gy = self._spots()[name]
        return QtCore.QPointF(gx, gy)


class DoublePendulumView(Grabbable, pg.PlotWidget):
    grabbed = QtCore.Signal(str)
    turned = QtCore.Signal(float, float)  # θ₁, θ₂ (rad)
    released = QtCore.Signal()
    grip_taken = QtCore.Signal(str)
    grip_moved = QtCore.Signal(str, float)
    grip_released = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        _view(self, "The double pendulum, swinging", PENDULUM_TIP)
        self.pendulum = DoublePendulum()
        self.angles = (0.0, 0.0)
        self._ghost: tuple[float, float] | None = None
        self._twin: tuple[float, float] | None = None
        self._from: QtCore.QPointF | None = None
        self._fitted: float | None = None
        self.support = pg.PlotDataItem(connect="finite")
        self.ghost = pg.PlotDataItem()
        self.twin = pg.PlotDataItem()
        self.rods = pg.PlotDataItem()
        self.bobs = [QtWidgets.QGraphicsEllipseItem() for _ in range(2)]
        self.twin_bobs = [QtWidgets.QGraphicsEllipseItem() for _ in range(2)]
        self.pivot = QtWidgets.QGraphicsEllipseItem()
        self.values = pg.TextItem(anchor=(0.0, 0.0))
        self.grips = {n: QtWidgets.QGraphicsEllipseItem() for n in ("upper_length", "lower_length", "upper", "lower")}
        for z, item in enumerate((self.support, self.ghost, self.twin, *self.twin_bobs, self.rods, *self.bobs)):
            item.setZValue(z)
            self.addItem(item)
        self.pivot.setZValue(20)
        self.addItem(self.pivot)
        for grip in self.grips.values():
            grip.setZValue(30)
            self.addItem(grip)
        self.addItem(self.values)
        self.set_pendulum(self.pendulum)
        self.apply_theme()

    def apply_theme(self) -> None:
        c = colors
        self.support.setPen(pg.mkPen(c.structure, width=1.5))
        self.ghost.setPen(pg.mkPen(c.grey, width=2))
        self.twin.setPen(pg.mkPen(c.faint, width=1))
        self.rods.setPen(pg.mkPen(c.structure, width=2.5))
        for i, bob in enumerate(self.bobs):
            bob.setPen(pg.mkPen(c.structure, width=1.5))
            bob.setBrush(pg.mkBrush(c.mass[i]))
        for bob in self.twin_bobs:
            bob.setPen(pg.mkPen(c.faint, width=1.5))
            bob.setBrush(pg.mkBrush(None))
        self.pivot.setPen(pg.mkPen(c.structure, width=1))
        self.pivot.setBrush(pg.mkBrush(c.background))
        for grip in self.grips.values():
            grip.setBrush(pg.mkBrush(c.background))
            grip.setPen(pg.mkPen(c.strong, width=2))
        self.values.setColor(c.muted)
        self._draw()

    @property
    def reach(self) -> float:
        return self.pendulum.upper_length + self.pendulum.lower_length

    @property
    def gripping(self) -> bool:
        return isinstance(self.held, str) and not self.held.endswith("-bob")

    def set_pendulum(self, p: DoublePendulum) -> None:
        self.pendulum = p
        R = self.reach
        self.support.setData(*_hatch(-0.2 * R, 0.2 * R, 0.0, below=False))
        _circle(self.pivot, 0.0, 0.0, 0.025 * R)
        self.values.setText(
            f"m₁ = {sig(p.upper)} kg, m₂ = {sig(p.lower)} kg\nL₁ = {fmt(p.upper_length, 'm')}, L₂ = "
            f"{fmt(p.lower_length, 'm')}"
        )
        self._fit()  # drawn at the next `show`

    def _fit(self) -> None:
        if self.gripping:
            return
        s = 1.12 * self.reach
        if self._fitted == s:
            return
        self._fitted = s
        self.setRange(QtCore.QRectF(-s, -s, 2 * s, 2 * s), padding=0)
        self.values.setPos(-s + 0.02 * s, s - 0.02 * s)

    def show(self, th1: float, th2: float, ghost: tuple[float, float] | None, twin: tuple[float, float] | None) -> None:
        self.angles, self._ghost, self._twin = (th1, th2), ghost, twin
        self._draw()

    def _points(self, th1: float, th2: float) -> tuple[float, float, float, float]:
        p = self.pendulum
        x1, y1 = p.upper_length * math.sin(th1), -p.upper_length * math.cos(th1)
        return x1, y1, x1 + p.lower_length * math.sin(th2), y1 - p.lower_length * math.cos(th2)

    def _radii(self) -> tuple[float, float]:
        base = 0.07 * self.reach
        return base * body_size(self.pendulum.upper, 1.0), base * body_size(self.pendulum.lower, 1.0)

    def _spots(self) -> dict[str, tuple[float, float]]:
        x1, y1, x2, y2 = self._points(*self.angles)
        r1, r2 = self._radii()
        return {
            "upper_length": (0.55 * x1, 0.55 * y1),
            "lower_length": (x1 + 0.55 * (x2 - x1), y1 + 0.55 * (y2 - y1)),
            "upper": (x1 + 0.7 * r1, y1 + 0.7 * r1),
            "lower": (x2 + 0.7 * r2, y2 + 0.7 * r2),
        }

    def _draw(self) -> None:
        x1, y1, x2, y2 = self._points(*self.angles)
        self.rods.setData([0.0, x1, x2], [0.0, y1, y2])
        r1, r2 = self._radii()
        _circle(self.bobs[0], x1, y1, r1)
        _circle(self.bobs[1], x2, y2, r2)
        holding = self.held is not False
        show_ghost = self._ghost is not None and not holding and all(math.isfinite(a) for a in self._ghost)
        self.ghost.setVisible(show_ghost)
        if show_ghost:
            assert self._ghost is not None, "shown only when given"
            gx1, gy1, gx2, gy2 = self._points(*self._ghost)
            self.ghost.setData([0.0, gx1, gx2], [0.0, gy1, gy2])
        show_twin = self._twin is not None and not holding
        self.twin.setVisible(show_twin)
        for bob in self.twin_bobs:
            bob.setVisible(show_twin)
        if show_twin:
            assert self._twin is not None, "shown only when given"
            tx1, ty1, tx2, ty2 = self._points(*self._twin)
            self.twin.setData([0.0, tx1, tx2], [0.0, ty1, ty2])
            _circle(self.twin_bobs[0], tx1, ty1, r1)
            _circle(self.twin_bobs[1], tx2, ty2, r2)
        g = 0.03 * self.reach
        for name, (gx, gy) in self._spots().items():
            _circle(self.grips[name], gx, gy, g)

    # ------------------------------------------------------------------ the hand
    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        near = (0.045 * self.reach) ** 2
        for name, (gx, gy) in self._spots().items():
            if (pos.x() - gx) ** 2 + (pos.y() - gy) ** 2 <= near:
                return name if name.endswith("_length") else f"{name}-grip"
        x1, y1, x2, y2 = self._points(*self.angles)
        reach = 0.12 * self.reach
        if math.hypot(pos.x() - x2, pos.y() - y2) <= reach:
            return "lower-bob"
        if math.hypot(pos.x() - x1, pos.y() - y1) <= reach:
            return "upper-bob"
        return None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        self._from = pos
        assert isinstance(what, str), "a bob or a grip"
        if what.endswith("-bob"):
            self.grabbed.emit(what.removesuffix("-bob"))
            self._pull(pos)
            return
        self.grip_taken.emit(what.removesuffix("-grip"))

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        assert isinstance(what, str), "a bob or a grip"
        th1, th2 = self.angles
        if what == "upper-bob":
            self.turned.emit(math.atan2(pos.x(), -pos.y()), th2)
            return
        if what == "lower-bob":
            x1, y1, _, _ = self._points(th1, th2)
            self.turned.emit(th1, math.atan2(pos.x() - x1, -(pos.y() - y1)))
            return
        start = self._from
        assert start is not None, "a drag starts where it was taken"
        name = what.removesuffix("-grip")
        if name == "upper_length":
            value = math.hypot(pos.x(), pos.y()) / max(math.hypot(start.x(), start.y()), 1e-9)
        elif name == "lower_length":
            x1, y1, _, _ = self._points(th1, th2)
            value = math.hypot(pos.x() - x1, pos.y() - y1) / max(math.hypot(start.x() - x1, start.y() - y1), 1e-9)
        else:
            value = (pos.y() - start.y()) / self.reach
        self.grip_moved.emit(name, value)

    def _let_go(self, what: object) -> None:
        self._from = None
        assert isinstance(what, str), "a bob or a grip"
        if what.endswith("-bob"):
            self.released.emit()
            return
        self.grip_released.emit(what.removesuffix("-grip"))
        self._fitted = None
        self._fit()

    def press_point(self, name: str) -> QtCore.QPointF:
        """Where a grip is, or a bob ("upper-bob", "lower-bob"), in view coordinates."""
        x1, y1, x2, y2 = self._points(*self.angles)
        if name == "upper-bob":
            return QtCore.QPointF(x1, y1)
        if name == "lower-bob":
            return QtCore.QPointF(x2, y2)
        gx, gy = self._spots()[name]
        return QtCore.QPointF(gx, gy)
