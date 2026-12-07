"""A view model's tables and curves drawn in Qt: `view_models/table.py`'s rows into a QTableWidget, a curve's role,
width and style as a pen. The Modal coupling and Substructuring pages' (each the chain's, on the template).

Working on it: their pages' tests (`tests/smoke/test_smoke_building_models.py`) fill them.
"""

from __future__ import annotations

from typing import Protocol

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..course.style import role
from ..view_models.table import Row
from .layouts import FitColumns, header_tip

STYLES = {
    "solid": QtCore.Qt.PenStyle.SolidLine,
    "dash": QtCore.Qt.PenStyle.DashLine,
    "dot": QtCore.Qt.PenStyle.DotLine,
}


class Styled(Protocol):
    """A view model's curve: its color's role, width and style (frozen dataclasses, so read-only here)."""

    @property
    def role(self) -> str: ...

    @property
    def width(self) -> float: ...

    @property
    def style(self) -> str: ...


def pen(curve: Styled) -> pg.QtGui.QPen:
    """A curve's pen: its role's color in the theme showing, its width and style."""
    return pg.mkPen(role(curve.role), width=curve.width, style=STYLES[curve.style])


def fit_table(table: QtWidgets.QTableWidget) -> None:
    """The table as tall as its rows, so its pane scrolls rather than it."""
    # The header's size hint, not its height: a hidden table has not laid its header out yet.
    header = table.horizontalHeader()
    height = max(header.height(), header.sizeHint().height()) + 2 * table.frameWidth()
    height += sum(table.rowHeight(r) for r in range(table.rowCount()))
    table.setFixedHeight(height)


def setup_table(
    table: QtWidgets.QTableWidget, headers: tuple[str, ...] | list[str], tips, selectable: bool = False
) -> QtWidgets.QTableWidget:
    """Headers and their tooltips, read only, rows picked whole (if `selectable`), columns fitted."""
    table.setColumnCount(len(headers))
    set_headers(table, headers, tips)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    if selectable:
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    else:
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
    FitColumns(table)
    return table


def set_headers(table: QtWidgets.QTableWidget, headers, tips) -> None:
    table.setHorizontalHeaderLabels(list(headers))
    for col, tip in enumerate(tips):
        header_tip(table, col, tip)


def set_rows(table: QtWidgets.QTableWidget, rows: tuple[Row, ...]) -> None:
    """A view model's rows into `table`: each cell's text, its role's color, bold and tooltip."""
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for col, cell in enumerate(row.cells):
            item = QtWidgets.QTableWidgetItem(cell.text)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if cell.role:
                item.setForeground(pg.mkColor(role(cell.role)))
            if cell.bold:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            if cell.tip:
                item.setToolTip(cell.tip)
            table.setItem(r, col, item)
    fit_table(table)
