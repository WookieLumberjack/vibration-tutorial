"""A table's cells as a view model gives them (#478 item 9): text, a theme role's color and bold, row by row; and
the texts two chain pages' tables share (a damping ratio, a frequency error's color).

Working on it: Qt-free (the package's docstring); the Modal coupling and Substructuring pages' view models use it
(`tests/test_coupling_view.py`, `tests/test_cms_view.py`).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cell:
    text: str
    role: str | None = None  # its color, else the table's
    bold: bool = False
    tip: str = ""  # its tooltip, if any


@dataclass(frozen=True)
class Row:
    cells: tuple[Cell, ...]
    sub: str = ""  # a subsystem's or substructure's row: "A", "B", ...
    mode: int = 0  # its mode, 0-based


def zeta_text(zeta: float | None) -> str:
    return "overdamped" if zeta is None else f"{zeta:.4f}"


def error_role(err: float) -> str:
    """A frequency error's color: good under 0.1 %, fair under 5 %, poor beyond."""
    if abs(err) < 1e-3:
        return "good"
    return "fair" if abs(err) < 0.05 else "poor"
