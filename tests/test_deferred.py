"""tab_groups' Deferred: a panel or a tab is drawn only while it shows, once per change, whether or not its window
has been shown."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.gui.tab_groups import Deferred  # noqa: E402


@pytest.mark.parametrize("shown", [True, False])
def test_a_tabs_drawing_waits_until_it_shows(app, shown):
    """In a window shown or not: a tab is drawn at once while it shows, else marked stale and drawn when its tab is
    switched to (a window never shown gets no Show events: the tab switch's `catch_up`), once per change."""
    tabs = QtWidgets.QTabWidget()
    a, b = QtWidgets.QWidget(), QtWidgets.QWidget()
    tabs.addTab(a, "A")
    tabs.addTab(b, "B")
    if shown:
        tabs.show()
        app.processEvents()
    drawn: list[str] = []
    da, db = Deferred(a, lambda: drawn.append("a")), Deferred(b, lambda: drawn.append("b"))
    tabs.currentChanged.connect(db.catch_up)
    da.request()
    db.request()
    assert drawn == ["a"] and db.stale and not da.stale
    tabs.setCurrentWidget(b)
    app.processEvents()
    assert drawn == ["a", "b"]  # drawn once it shows, once
    tabs.setCurrentWidget(a)
    tabs.setCurrentWidget(b)
    app.processEvents()
    assert drawn == ["a", "b"]  # nothing changed: nothing drawn
    tabs.close()


def test_a_deferred_panel_draws_when_it_shows(app):
    window = QtWidgets.QWidget()
    panel = QtWidgets.QWidget(window)
    QtWidgets.QVBoxLayout(window).addWidget(panel)
    drawn = []
    deferred = Deferred(panel, lambda: drawn.append(1))
    window.show()
    app.processEvents()
    panel.hide()
    deferred.request()
    assert not drawn and deferred.stale
    panel.show()  # its Show event
    assert drawn == [1] and not deferred.stale
    deferred.request()
    assert drawn == [1, 1]
    window.close()


def test_a_tab_shown_mid_trial_draws_once_at_its_end(app):
    from vib_tutorial.gui import coalesce

    tabs = QtWidgets.QTabWidget()
    first, second = QtWidgets.QWidget(), QtWidgets.QWidget()
    tabs.addTab(first, "1")
    tabs.addTab(second, "2")
    drawn: list[str] = []
    d1, d2 = Deferred(first, lambda: drawn.append("1")), Deferred(second, lambda: drawn.append("2"))
    tabs.show()
    d1.request()
    d2.request()
    assert drawn == ["1"]  # the one showing, at once
    d1.request()
    with coalesce.batch():
        tabs.setCurrentWidget(second)  # a trial's tab, before its state
        d2.request()  # its state loaded
        assert drawn == ["1", "1"]
    assert drawn == ["1", "1", "2"]  # once, after both
    tabs.close()
