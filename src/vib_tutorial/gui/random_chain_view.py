"""Random vibration's chain drawn (#478 items 1, 2, 4): the chain shaken as it runs, its base moving with a base
input and a force's arrow as it acts, and handles on every mass, spring and damper that set its value by dragging.

`RandomChainView` is `animation.ChainView` (its masses, springs, dampers, base and scale bar) with grips: a handle
on each mass's corner (drag up: heavier), on each spring (up: stiffer) and on each damper (up: more damping).
A drag signals `grip_taken(name, i)`, `grip_moved(name, i, distance)` (display units since it was taken, + to
grow) and `grip_released(name, i)`; a click on an element that doesn't drag picks it (`picked(i)`), for the
page's boxes. What a drag means is the view model's (`view_models/grips.py`'s `Grip`): the view only draws and
forwards. The watched mass or spring is outlined (`watch`).

Working on it: `tests/test_random_page.py` drags the handles with synthetic mouse events and checks the page
follows.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import colors
from .animation import DAMPER_Y, MASS_WIDTH, SPRING_Y, ChainView

GRIP_R = 0.055  # a handle's radius, and how near a press must be
GRIPS = ("mass", "stiffness", "damping")


class RandomChainView(ChainView):
    grip_taken = QtCore.Signal(str, int)
    grip_moved = QtCore.Signal(str, int, float)
    grip_released = QtCore.Signal(str, int)
    picked = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        self._handles: list[QtWidgets.QGraphicsEllipseItem] = []
        self._spots: list[tuple[str, int, float, float]] = []
        self._grip_from: QtCore.QPointF | None = None
        self._moved = False
        self._watched: tuple[str, int] | None = None
        super().__init__(parent, draggable=True)
        self.setAccessibleName("The chain, shaken as it runs")

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        super().apply_theme()
        for handle in getattr(self, "_handles", ()):
            handle.setBrush(pg.mkBrush(colors.background))
            handle.setPen(pg.mkPen(colors.strong, width=2))
        self._outline()

    def set_masses(self, masses: np.ndarray) -> None:
        n_before = self._n
        super().set_masses(masses)
        if masses.size != n_before or len(self._handles) != 3 * masses.size:
            for handle in self._handles:
                self.removeItem(handle)
            self._handles = []
            for _ in range(3 * masses.size):
                handle = QtWidgets.QGraphicsEllipseItem()
                handle.setZValue(8)
                self.addItem(handle)
                self._handles.append(handle)
            self.apply_theme()

    def watch(self, quantity: str, i: int) -> None:
        """Outline what's watched: a mass ("mass") or a spring ("spring")."""
        self._watched = (quantity, i)
        self._outline()

    def _outline(self) -> None:
        if not getattr(self, "_rects", None) or self._watched is None:
            return
        what, i = self._watched
        for j, rect in enumerate(self._rects):
            on = what == "mass" and j == i
            rect.setPen(pg.mkPen(colors.strong if on else colors.structure, width=4 if on else 1.5))
        for j, spring in enumerate(self._springs):
            on = what == "spring" and j == i
            spring.setPen(pg.mkPen(colors.strong if on else colors.structure, width=4 if on else 2))

    def update_state(self, x, peak, force, force_target, force_scale, ground=0.0) -> None:
        super().update_state(x, peak, force, force_target, force_scale, ground)
        self._place_handles(ground)

    def _place_handles(self, ground: float) -> None:
        self._spots = []
        left_prev = self.gain * ground
        for i, xc in enumerate(self._centers):
            left = xc - MASS_WIDTH / 2
            mid = 0.5 * (left_prev + left)
            h = self._height(i)
            self._spots += [
                ("mass", i, left + MASS_WIDTH, h / 2),
                ("stiffness", i, mid, SPRING_Y + 0.1),
                ("damping", i, mid, DAMPER_Y - 0.1),
            ]
            left_prev = left + MASS_WIDTH
        for handle, (_, _, gx, gy) in zip(self._handles, self._spots, strict=False):
            handle.setRect(QtCore.QRectF(gx - GRIP_R, gy - GRIP_R, 2 * GRIP_R, 2 * GRIP_R))

    def spot(self, name: str, i: int) -> QtCore.QPointF:
        """Where a handle is, in view coordinates (tests drag them)."""
        gx, gy = next((x, y) for n, j, x, y in self._spots if n == name and j == i)
        return QtCore.QPointF(gx, gy)

    # ------------------------------------------------------------- the hand
    def grab_at(self, pos: QtCore.QPointF) -> object | None:
        for name, i, gx, gy in self._spots:
            if (pos.x() - gx) ** 2 + (pos.y() - gy) ** 2 <= (1.6 * GRIP_R) ** 2:
                return (name, i)
        mass = self.mass_at(pos)
        return ("pick", mass) if mass is not None else None

    def _take(self, what: object, pos: QtCore.QPointF) -> None:
        assert isinstance(what, tuple), "a handle or a mass"
        name, i = what
        self._grip_from, self._moved = pos, False
        if name != "pick":
            self.picked.emit(i)
            self.grip_taken.emit(name, i)

    def _pull(self, pos: QtCore.QPointF) -> None:
        what = self.held
        assert isinstance(what, tuple) and self._grip_from is not None, "pulled once taken"
        name, i = what
        if name == "pick":
            return
        dx, dy = pos.x() - self._grip_from.x(), pos.y() - self._grip_from.y()
        self._moved = True
        self.grip_moved.emit(name, i, dx + dy if name == "mass" else dy)

    def _let_go(self, what: object) -> None:
        assert isinstance(what, tuple), "a handle or a mass"
        name, i = what
        self._grip_from = None
        if name == "pick":
            self.picked.emit(i)
        else:
            self.grip_released.emit(name, i)
