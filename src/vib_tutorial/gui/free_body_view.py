"""The live free-body diagram (#478 item 2) in a pane of its own, beside the moving mass: the body held still, its
forces as arrows out of it, a row each, so it reads while the mass swings.

Each force keeps its row, and its words keep their places, in one column on the left: its symbol (`kx`, `cẋ`, `f`,
…, `arm` for a Zener element's k₁(x − y)) and its size. To their right the body, a slim outline, and its arrows:
each leaves the body's side at its row, toward where the force pushes, so only the arrows move: they turn round as
a force changes direction, and their lengths follow the forces on `free_body.ArrowScale`'s scale (the recent peak
fills the room either side). The net force, m·ẍ, is the last row, dashed, under a rule (what the forces above sum
to). A turning body's diagram is in moments about its pivot (Pendulums: the net Jθ̈), each size in its own unit,
and its `aside` rows (the string's pull, which has no moment) go under a second rule, on their own scale. The sizes are rewritten at most `TEXT_EVERY` s apart, so they can be read while it runs (the last always
shows within that).

The check-in's findings shaped it: on the moving mass, the arrows' labels swapped sides as each force turned; in
columns either side of the body, or written on a square mass, the words left the arrows too little room, and the
square outgrew the moving mass beside it.

A body that moves up and down (Vibration isolation's machine) takes `vertical=True`: the same diagram turned to
match, a column a force, its arrow up or down from a slim body across them, its symbol and size under it, the
net's column after a rule and the aside ones after another.

A body that moves in the plane (`FreeBody.outline`: a pendulum, a bob of the double pendulum) is drawn as it is
instead, in the middle of the pane (`PLANAR`), turning as it turns: its strings, rods, bobs and pivots, each force
an arrow from where it acts the way it pushes, each moment an arc about its point, the nets dashed. The words keep
their column on the left, the forces' rows, their net's after a rule, then the moments' after another.

Working on it: `tests/test_sdof_page.py` reads its rows, `tests/test_isolation_page.py` its columns. Colors are theme roles' (`style.role`), so `apply_theme`
redraws them. The view's width is in its own units, so the column and the arrows' room keep their shares of the
pane, the column wide enough for its words at the pane's narrowest (`setMinimumWidth`).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..course.style import colors, role
from ..view_models.free_body import Arrow, FreeBody, Outline
from ..view_models.text import fmt

HALF = 0.1  # the body's half-width
ROOM = 1.0  # the largest arrow's length, either side of the body
RIGHT = HALF + ROOM + 0.1  # the view's right edge
SIZES = -RIGHT  # the sizes' right edge, the column's
COLUMN = 1.55  # the words' column's width
LEFT = SIZES - COLUMN  # the view's left edge, the symbols'
GAP = 0.32  # between rows
COLUMN_GAP = 0.62  # between columns (vertical)
TEXT_EVERY = 0.2  # s between rewrites of the sizes
PLANAR = 1.15  # in the plane: the body's room either side of 0, arrows and all (the body ~1.2 across)
PLANAR_ROOM = 0.65  # the largest force's arrow there is 0.52, beside the body's 1.2
ROW_PX = 21  # in the plane, the words' rows are laid out in pixels: a row's height,
WORDS_GAP_PX = 14  # the room between a symbol and its size, and between the column and the body
ARC_POINTS = 40
TIP = (
    "<p>The forces on the mass now, a row each, its size on the left: the arrow leaves the side the force pushes "
    "the mass toward, its length the force's size (the largest of the last few seconds fills the room). The "
    "dashed row is their sum, the mass times its acceleration, m·ẍ. <i>arm</i> is a Zener element's arm pulling, "
    "k₁(x − y).</p>"
)


VERTICAL_TIP = (
    "<p>The forces on the body now, a column each, its symbol and size under it: the arrow leaves the side the force "
    "pushes the body toward, up or down as the body moves, its length the force's size (the largest of the last few "
    "seconds fills the room). The dashed column is their sum, the mass times its acceleration; after the second "
    "rule, a force that isn't on the body (the one on the floor).</p>"
)


class FreeBodyView(pg.PlotWidget):
    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        name: str = "The forces on the mass",
        tip: str | None = None,
        vertical: bool = False,
    ) -> None:
        super().__init__(parent)
        self.vertical = vertical
        tip = tip if tip is not None else VERTICAL_TIP if vertical else TIP
        self.setAccessibleName(name)
        self.setToolTip(tip)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setAspectLocked(True)
        self.setMinimumWidth(240)
        self.block = QtWidgets.QGraphicsRectItem()
        self.block.setZValue(2)
        self.addItem(self.block)
        self.rule = pg.PlotDataItem()
        self.addItem(self.rule)
        self.aside_rule = pg.PlotDataItem()
        self.addItem(self.aside_rule)
        self._aside = 0  # the aside rows, last
        self._planar = False  # drawn in the plane (`FreeBody.outline`)
        self._outline: list[Any] = []  # its lines (PlotDataItems), then its circles, boxes and pins
        self._first_outline: Outline | None = None
        self._body: FreeBody | None = None  # the last shown (redrawn on a theme change)
        self._parts: tuple[int, ...] | None = None  # the outline's parts, a count of each kind (None: not planar)
        self._rules: list[pg.PlotDataItem] = []  # in the plane, before each net and the moments
        self.shafts: list[pg.PlotDataItem] = []
        self.heads: list[pg.ArrowItem] = []
        self.symbols: list[pg.TextItem] = []
        self.sizes: list[pg.TextItem] = []
        self._arrows: tuple[Arrow, ...] = ()
        self._written = -1.0  # time.monotonic() the sizes were last written
        self._later = QtCore.QTimer(self)  # writes the last sizes when a rewrite was held back
        self._later.setSingleShot(True)
        self._later.timeout.connect(self._write_sizes)
        self.apply_theme()

    def apply_theme(self) -> None:
        fill = QtGui.QColor(colors.mass[0])
        fill.setAlphaF(0.25)
        self.block.setBrush(pg.mkBrush(fill))
        self.block.setPen(pg.mkPen(colors.mass[0], width=2))
        self.rule.setPen(pg.mkPen(colors.faint, width=1))
        self.aside_rule.setPen(pg.mkPen(colors.faint, width=1))
        if self._arrows:
            self._build(self._arrows)
            if self._body is not None and self._planar:
                self._show_planar(self._body, self._arrows)

    def rows(self) -> list[tuple[str, str]]:
        """Each row's (symbol, size) as shown (tests read them)."""
        return [(s.toPlainText(), z.toPlainText()) for s, z in zip(self.symbols, self.sizes)]

    def show(self, body: FreeBody) -> None:
        arrows = (*body.arrows, body.net, *body.aside)
        planar = body.outline is not None
        parts = _parts(body)
        if parts != self._parts or [(a.name, a.role) for a in arrows] != [(a.name, a.role) for a in self._arrows]:
            self._aside = len(body.aside)
            self._planar = planar
            self._parts = parts
            self._first_outline = body.outline
            self._build(arrows)
        self._body = body
        if planar:
            self._show_planar(body, arrows)
            return
        n = len(arrows)
        for i, (arrow, shaft, head) in enumerate(zip(arrows, self.shafts, self.heads)):
            y = self._row_y(i, n)
            aside = i >= n - self._aside
            length = (arrow.value * body.aside_scale if aside else float(body.length(arrow))) * ROOM
            start = HALF if length >= 0 else -HALF
            tip = start + length
            shown = abs(length) > 0.02
            head.setVisible(shown)
            if self.vertical:  # a column at x = -y: up is up
                shaft.setData([-y, -y], [start, tip])
                if shown:
                    head.setPos(-y, tip)
                    head.setStyle(angle=90 if length > 0 else -90)
                continue
            shaft.setData([start, tip], [y, y])
            if shown:
                head.setPos(tip, y)
                head.setStyle(angle=180 if length > 0 else 0)
        self._arrows = arrows
        wait = TEXT_EVERY - (time.monotonic() - self._written)
        if wait <= 0:
            self._write_sizes()
        elif not self._later.isActive():
            self._later.start(int(1000 * wait) + 1)

    def _write_sizes(self) -> None:
        self._written = time.monotonic()
        for arrow, text in zip(self._arrows, self.sizes):
            text.setText(_size(arrow, self._arrows))

    def _show_planar(self, body: FreeBody, arrows: tuple[Arrow, ...]) -> None:
        """The body as it is now, each force from where it acts and each moment's arc about its point."""
        outline = body.outline
        assert outline is not None, "drawn in the plane"
        self._draw_outline(outline)
        for arrow, shaft, head in zip(arrows, self.shafts, self.heads, strict=True):
            if arrow.at is None or arrow.direction is None:  # out of the plane: listed, not drawn
                shaft.setData([], [])
                head.setVisible(False)
                continue
            x0, y0 = arrow.at
            dx, dy = arrow.direction
            if arrow.unit == "N":
                length = arrow.value * body.scale * PLANAR_ROOM * outline.room
                shown = length > 0.02
                shaft.setData([x0, x0 + dx * length], [y0, y0 + dy * length])
                if shown:
                    head.setPos(x0 + dx * length, y0 + dy * length)
                    head.setStyle(angle=180.0 - math.degrees(math.atan2(dy, dx)))
            else:  # a moment: an arc from `direction`, + counterclockwise
                sweep = arrow.value * body.turn
                shown = abs(sweep) * arrow.radius > 0.02
                a0 = math.atan2(dy, dx)
                a = np.linspace(a0, a0 + sweep, ARC_POINTS)
                xs, ys = x0 + arrow.radius * np.cos(a), y0 + arrow.radius * np.sin(a)
                shaft.setData(xs, ys)
                if shown:
                    end = a[-1]
                    way = end + math.copysign(math.pi / 2, sweep)  # the arc's way at its end
                    head.setPos(float(xs[-1]), float(ys[-1]))
                    head.setStyle(angle=180.0 - math.degrees(way))
            head.setVisible(shown)
        self._arrows = arrows
        wait = TEXT_EVERY - (time.monotonic() - self._written)
        if wait <= 0:
            self._write_sizes()
        elif not self._later.isActive():
            self._later.start(int(1000 * wait) + 1)

    def _draw_outline(self, outline: Outline) -> None:
        items = iter(self._outline)
        for x0, y0, x1, y1 in outline.lines:
            next(items).setData([x0, x1], [y0, y1])
        for x0, y0, x1, y1 in outline.bars:
            next(items).setData([x0, x1], [y0, y1])
        for x, y, r in outline.circles:
            next(items).setRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))
        for x0, y0, x1, y1 in outline.boxes:
            next(items).setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        for x, y in outline.pins:
            r = 0.035
            next(items).setRect(QtCore.QRectF(x - r, y - r, 2 * r, 2 * r))

    def _row_y(self, i: int, n: int) -> float:
        """Row i of n from the top: the net's (the last but the aside rows) a half row further down, under the
        rule, and the aside rows another half row down, under theirs."""
        net = n - 1 - self._aside
        gap = COLUMN_GAP if self.vertical else GAP
        return -gap * (i + (0.5 if i >= net and net > 0 else 0.0) + (0.5 if i > net else 0.0))

    def _build(self, arrows: tuple[Arrow, ...]) -> None:
        for item in (*self.shafts, *self.heads, *self.symbols, *self.sizes):
            self.removeItem(item)
        self.shafts, self.heads, self.symbols, self.sizes = [], [], [], []
        n = len(arrows)
        for item in (*self._outline, *self._rules):
            self.removeItem(item)
        self._outline, self._rules = [], []
        self.block.setVisible(not self._planar)
        if self._planar:
            self._build_planar(arrows)
            return
        if self.vertical:
            self._build_columns(arrows)
            return
        for i, arrow in enumerate(arrows):
            colour = role(arrow.role)
            dash = QtCore.Qt.PenStyle.DashLine if arrow.name == "net" else QtCore.Qt.PenStyle.SolidLine
            y = self._row_y(i, n)
            shaft = pg.PlotDataItem(pen=pg.mkPen(colour, width=3, style=dash))
            head = pg.ArrowItem(angle=180, headLen=12, tipAngle=40, pen=None, brush=colour)
            symbol = pg.TextItem(arrow.symbol, color=colour, anchor=(0.0, 0.5))
            symbol.setPos(LEFT, y)
            size = pg.TextItem(_size(arrow, arrows), color=colour, anchor=(1.0, 0.5))
            size.setPos(SIZES, y)
            for item in (shaft, head, symbol, size):
                item.setZValue(4)
                self.addItem(item)
            self.shafts.append(shaft)
            self.heads.append(head)
            self.symbols.append(symbol)
            self.sizes.append(size)
        last = self._row_y(n - 1, n)
        net = n - 1 - self._aside
        bottom = self._row_y(net, n)
        self.block.setRect(QtCore.QRectF(-HALF, bottom - 0.5 * GAP, 2 * HALF, GAP - bottom))
        rule_y = 0.5 * (self._row_y(net - 1, n) + bottom) if net > 0 else bottom - GAP
        self.rule.setData([LEFT, RIGHT], [rule_y, rule_y])
        if self._aside:
            y = 0.5 * (bottom + self._row_y(net + 1, n))
            self.aside_rule.setData([LEFT, RIGHT], [y, y])
        else:
            self.aside_rule.setData([], [])
        self.setRange(QtCore.QRectF(LEFT - 0.05, last - GAP, RIGHT - LEFT + 0.1, 2 * GAP - last), padding=0)
        self._written = -1.0

    def _planar_rows(self, arrows: tuple[Arrow, ...]) -> tuple[list[float], list[float]]:
        """Each row's y in the plane's column, in rows down from the first (0, −1, ...), and the rules': a rule (and
        a half row) before each net and before the moments, which follow the forces' net."""
        ys: list[float] = []
        rules: list[float] = []
        y = 0.0
        first_aside = len(arrows) - self._aside
        for i, arrow in enumerate(arrows):
            if i and (arrow.name == "net" or i == first_aside):
                rules.append(y + 0.25)
                y -= 0.5
            ys.append(y)
            y -= 1.0
        return ys, rules

    def _build_planar(self, arrows: tuple[Arrow, ...]) -> None:
        """The words' column on the left, the body in the plane to its right (drawn by `_show_planar`), placed by
        `_fit_planar`."""
        for arrow in arrows:
            colour = role(arrow.role)
            dash = QtCore.Qt.PenStyle.DashLine if arrow.name == "net" else QtCore.Qt.PenStyle.SolidLine
            shaft = pg.PlotDataItem(pen=pg.mkPen(colour, width=3 if arrow.unit == "N" else 2, style=dash))
            head = pg.ArrowItem(angle=180, headLen=12 if arrow.unit == "N" else 9, tipAngle=40, pen=None, brush=colour)
            symbol = pg.TextItem(arrow.symbol, color=colour, anchor=(0.0, 0.5))
            size = pg.TextItem(_size(arrow, arrows), color=colour, anchor=(1.0, 0.5))
            for item in (shaft, head, symbol, size):
                item.setZValue(4)
                self.addItem(item)
            self.shafts.append(shaft)
            self.heads.append(head)
            self.symbols.append(symbol)
            self.sizes.append(size)
        self.rule.setData([], [])
        self.aside_rule.setData([], [])
        _, rules = self._planar_rows(arrows)
        for _ in rules:
            rule = pg.PlotDataItem(pen=pg.mkPen(colors.faint, width=1))
            self.addItem(rule)
            self._rules.append(rule)
        self._outline = self._outline_items()
        self._fit_planar(arrows)
        self._written = -1.0

    def _fit_planar(self, arrows: tuple[Arrow, ...]) -> None:
        """The column as wide as its words (measured, in pixels) and the body as large as the rest of the pane
        allows, the rows a fixed height in pixels: so a narrow pane shrinks the body, never the words."""
        metrics = QtGui.QFontMetricsF(self.symbols[0].textItem.font() if self.symbols else self.font())
        symbols = max((metrics.horizontalAdvance(a.symbol) for a in arrows), default=0.0)
        sizes = max((metrics.horizontalAdvance(f"888.8 m{a.unit}") for a in arrows), default=0.0)  # the widest
        column = symbols + sizes + 2 * WORDS_GAP_PX
        w, h = max(self.width(), 100), max(self.height(), 100)
        per = max(min((w - column) / (2 * PLANAR), h / (2 * PLANAR)), 10.0)  # pixels a unit
        edge = -(column + 0.5 * (w - column)) / per  # the pane's left edge: the body centered right of the words
        left = edge + WORDS_GAP_PX / per
        sizes_x = left + (symbols + WORDS_GAP_PX + sizes) / per
        half = 0.5 * h / per
        row = ROW_PX / per
        ys, rules = self._planar_rows(arrows)
        top = min(half, PLANAR + 0.5 * row) - row
        for y, symbol, size in zip(ys, self.symbols, self.sizes, strict=True):
            symbol.setPos(left, top + y * row)
            size.setPos(sizes_x, top + y * row)
        for y, rule in zip(rules, self._rules, strict=True):
            rule.setData([left, sizes_x], [top + y * row, top + y * row])
        self.setRange(QtCore.QRectF(edge, -half, w / per, 2 * half), padding=0)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if getattr(self, "_planar", False) and self._arrows:  # pyqtgraph resizes it before __init__ is done
            self._fit_planar(self._arrows)

    def _outline_items(self) -> list[Any]:
        """The body's lines, bars, circles and pins, in the order `_draw_outline` fills them (made for the arrows'
        first body: a body's outline keeps its parts while its rows do)."""
        body = self._first_outline
        assert body is not None, "built for a body in the plane"
        items: list[Any] = []
        for _ in body.lines:
            items.append(pg.PlotDataItem(pen=pg.mkPen(colors.structure, width=1.5)))
        for _ in body.bars:
            items.append(pg.PlotDataItem(pen=pg.mkPen(role(body.role), width=7)))
        fill = QtGui.QColor(role(body.role))
        fill.setAlphaF(0.35)
        for _ in body.circles:
            circle = QtWidgets.QGraphicsEllipseItem()
            circle.setBrush(pg.mkBrush(fill))
            circle.setPen(pg.mkPen(role(body.role), width=2))
            items.append(circle)
        for _ in body.boxes:
            box = QtWidgets.QGraphicsRectItem()
            box.setBrush(pg.mkBrush(fill))
            box.setPen(pg.mkPen(role(body.role), width=2))
            items.append(box)
        for _ in body.pins:
            pin = QtWidgets.QGraphicsEllipseItem()
            pin.setZValue(3.5)
            pin.setBrush(pg.mkBrush(colors.background))
            pin.setPen(pg.mkPen(colors.structure, width=1.5))
            items.append(pin)
        for item in items:
            if item.zValue() == 0:
                item.setZValue(3 if isinstance(item, pg.PlotDataItem) else 1)
            self.addItem(item)
        return items

    def _build_columns(self, arrows: tuple[Arrow, ...]) -> None:
        """`_build` turned (vertical): a column a force at x = −`_row_y`, its words under the arrows' room."""
        n = len(arrows)
        words = -HALF - ROOM - 0.08  # the symbols' top; the sizes a line under them
        for i, arrow in enumerate(arrows):
            colour = role(arrow.role)
            dash = QtCore.Qt.PenStyle.DashLine if arrow.name == "net" else QtCore.Qt.PenStyle.SolidLine
            x = -self._row_y(i, n)
            shaft = pg.PlotDataItem(pen=pg.mkPen(colour, width=3, style=dash))
            head = pg.ArrowItem(angle=90, headLen=12, tipAngle=40, pen=None, brush=colour)
            symbol = pg.TextItem(arrow.symbol, color=colour, anchor=(0.5, 0.0))
            symbol.setPos(x, words)
            size = pg.TextItem(_size(arrow, arrows), color=colour, anchor=(0.5, -1.0))
            size.setPos(x, words)
            for item in (shaft, head, symbol, size):
                item.setZValue(4)
                self.addItem(item)
            self.shafts.append(shaft)
            self.heads.append(head)
            self.symbols.append(symbol)
            self.sizes.append(size)
        net = n - 1 - self._aside
        first, end = -self._row_y(0, n), -self._row_y(net, n)
        half = 0.5 * COLUMN_GAP
        self.block.setRect(QtCore.QRectF(first - half, -HALF, end - first + 2 * half, 2 * HALF))
        low, high = words - 0.75, HALF + ROOM
        rule_x = 0.5 * (-self._row_y(net - 1, n) + end) if net > 0 else end - COLUMN_GAP
        self.rule.setData([rule_x, rule_x], [low, high])
        if self._aside:
            x = 0.5 * (end - self._row_y(net + 1, n))
            self.aside_rule.setData([x, x], [low, high])
        else:
            self.aside_rule.setData([], [])
        last = -self._row_y(n - 1, n)
        self.setRange(QtCore.QRectF(first - half, low, last - first + 2 * half, high + 0.05 - low), padding=0)
        self._written = -1.0


def _parts(body: FreeBody) -> tuple[int, ...] | None:
    """How many of each part the body's outline has (None: a body drawn as rows): a new count is built anew."""
    o = body.outline
    return None if o is None else (len(o.lines), len(o.bars), len(o.circles), len(o.boxes), len(o.pins))


ROUNDING = 1e-9  # a size this small beside the body's largest in its unit is what rounding left: shown as 0


def _size(arrow: Arrow, arrows: tuple[Arrow, ...]) -> str:
    """A row's size as printed: 0 where it's only rounding left over (a net force the hand balances to 1e-16 N),
    which `fmt` would write as a long power of ten over the next row."""
    largest = max((abs(a.value) for a in arrows if a.unit == arrow.unit), default=0.0)
    value = abs(arrow.value)
    return fmt(0.0 if value <= ROUNDING * largest else value, arrow.unit)
