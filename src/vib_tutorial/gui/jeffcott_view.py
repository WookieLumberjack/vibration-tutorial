"""The Jeffcott page's rotor (#478 Phase 5): `rotor_view.RotorView`, the shaft whirling in 3D, handled by hand.

Press the disk and drag to push it (`pushed`, the drag in the disk's plane, display units x + iy; `let_go` on
release): the push is `view_models/jeffcott.hand_force`'s. Press a bearing or the shaft to pick it (`picked`, an
index of `jeffcott.ELEMENTS`; the disk picks itself too). Anywhere else, a drag turns the view, as before.

Working on it: `tests/test_jeffcott_page.py` presses, drags and releases on it.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core.rotor_sweep import STATIONS
from ..view_models.jeffcott import in_plane
from .rotor_view import RotorView

GRAB = 1.1  # display units: a press within this many disk radii of its center grabs it
NEAR = 0.25  # display units: a press this near a bearing, or the shaft, picks it
DISK, SHAFT, BEARING_A, BEARING_B = range(4)

TIP = (
    "<p>The shaft's center line, the disk and the bearings, the whirl magnified (the scale is in the top corner). "
    "<b>Press the disk and drag</b> to push it, and let go: it rings. Press a bearing or the shaft to pick it for "
    "its boxes. Drag anywhere else to turn the view; double-click to reset it.</p>"
    "<p>The red dot on the disk is the heavy spot, where its unbalance is, turning with the shaft; the tick across "
    "the rim is the keyphasor mark angles are measured from; squares are balance weights. The thin lines are the "
    "orbits of the four stations (bearings, disk, midspan).</p>"
)


class JeffcottView(RotorView):
    picked = QtCore.Signal(int)
    pushed = QtCore.Signal(float, float)
    let_go = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setToolTip(TIP)
        self._here = np.zeros((len(STATIONS), 3))  # the stations, as drawn (display units)
        self._grip: QtCore.QPointF | None = None  # where the disk was pressed (view coordinates)

    def update_state(self, q: np.ndarray, phase: float, trails: list[np.ndarray], peak: float) -> None:
        super().update_state(q, phase, trails, peak)
        s = self.system
        zs = np.array([0.0, s.a, 0.5 * s.length, s.length])
        self._here = np.column_stack([s.deflection(q, zs) * self.gain, self._z(zs)])

    # ------------------------------------------------------------- handling
    def _at(self, event) -> QtCore.QPointF:
        return self.getPlotItem().getViewBox().mapSceneToView(self.mapToScene(event.position().toPoint()))

    def _screen(self, p: np.ndarray) -> np.ndarray:
        x, y = self.project(np.asarray(p, dtype=float)[None, :])
        return np.array([float(x[0]), float(y[0])])

    def hit(self, at: QtCore.QPointF) -> int | None:
        """What a press at `at` (view coordinates) lands on: the disk, a bearing, the shaft, or nothing."""
        p = np.array([at.x(), at.y()])
        if np.hypot(*(p - self._screen(self._here[1]))) <= GRAB * self.disc_radius:
            return DISK
        for station, element in ((0, BEARING_A), (3, BEARING_B)):
            if np.hypot(*(p - self._screen(self._here[station]))) <= NEAR:
                return element
        z0, z1 = self.system.extent
        line = np.column_stack([np.zeros((21, 2)), self._z(np.linspace(z0, z1, 21))])
        sx, sy = self.project(line)
        if np.min(np.hypot(sx - p[0], sy - p[1])) <= NEAR:
            return SHAFT
        return None

    def _in_plane(self, d: QtCore.QPointF) -> complex:
        """A drag on the screen as a displacement in the disk's plane (x + iy), through the view's turn."""
        o = self._screen(np.zeros(3))
        ex, ey = self._screen(np.array([1.0, 0.0, 0.0])) - o, self._screen(np.array([0.0, 1.0, 0.0])) - o
        return in_plane((d.x(), d.y()), (float(ex[0]), float(ex[1])), (float(ey[0]), float(ey[1])))

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            at = self._at(event)
            hit = self.hit(at)
            if hit is not None:
                self.picked.emit(hit)
                if hit == DISK:
                    self._grip = at
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._grip is None:
            super().mouseMoveEvent(event)
            return
        push = self._in_plane(self._at(event) - self._grip)
        self.pushed.emit(push.real, push.imag)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._grip is not None:
            self._grip = None
            self.let_go.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    @property
    def held(self) -> bool:
        return self._grip is not None
