"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Nonlinear and flow group's pages: Fluid–structure (Duffing & Mathieu's own: test_duffing_page.py)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_fluid_plates_modes_work_on_their_worker(main_window, app):
    """A plate control changed with the Plate tab showing: its modes (0.3 s for a new plate) on the worker, the
    tab keeping its note and dots meanwhile; the tab picked after a change works them out now (#409 P-13)."""
    from vib_tutorial.gui.fluid_structure import TAB_BODY, TAB_PLATE

    w = main_window
    p = w.fluid_page
    w.pages.setCurrentWidget(p)
    p.tabs.setCurrentIndex(TAB_PLATE)
    app.processEvents()
    note = p.plate_note.text()
    p.side_a.setValue(p.side_a.value() * 1.3)
    assert p.plate_worker.busy and p.modes is None and p.plate_note.text() == note
    p.plate_worker.wait()
    assert p.modes is not None and p.plate_note.text() != note
    p.tabs.setCurrentIndex(TAB_BODY)
    p.side_b.setValue(p.side_b.value() * 1.2)  # hidden: nothing asked for until it shows
    assert not p.plate_worker.busy and p.modes is None
    p.tabs.setCurrentIndex(TAB_PLATE)
    assert p.modes is not None and not p.plate_worker.busy
