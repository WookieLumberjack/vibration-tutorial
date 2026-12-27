"""The scripts in scripts/: they drive the GUI's widgets directly (private attributes too), so a refactor can break
them, and nothing else runs them (#278 and #279 broke both unnoticed). Each of mac_timings' scenarios sets up its
page here. The README's shots come from the egui app now (`scripts/egui_screenshots.py`, #950 A8)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _import(name: str):
    """A script as a module (it sets XDG_CONFIG_HOME for its own runs: put back)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    sys.path.insert(0, str(SCRIPTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(SCRIPTS))
        if xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = xdg


def _pump(*_args, **_kwargs) -> None:
    """What a wait does for the scenarios, at once: the events, and the windows closed since freed."""
    app = QtWidgets.QApplication.instance()
    assert app is not None, "the module's app"
    app.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_mac_timings_scenarios_set_up(main_window):
    timings = _import("mac_timings")
    w = main_window
    for scenario in timings.SCENARIOS:
        page, speed = scenario.setup(w)
        assert page is w.pages.currentWidget() and not speed <= 0, scenario.label  # nan: the page's own pace
        _pump()  # set up, not run: the loops are held still under the tests


def test_mac_timings_splits_the_paint_by_plot():
    timings = _import("mac_timings")
    frames = [{"paint_ms": "10"}, {"paint_ms": "6"}]
    row = timings.split_rows("Rub", {"Orbits": 6.0, "Push": 4.0, "Speed": 0.2}, frames, top=2)
    assert row == ["| Rub | 8.0 | Orbits 3.0; Push 2.0; 1 more plots 0.1; other 2.9 |"]
    assert timings.split_rows("None", {}, []) == []


def test_mac_timings_counts_held_curves_strokes_a_frame():
    timings = _import("mac_timings")
    assert timings.stroke_row("Sdof", [0, 0.0], [12, 20.0], 4) == "| Sdof | 0.0 | 0.0 | 3.0 | 5.0 |"
