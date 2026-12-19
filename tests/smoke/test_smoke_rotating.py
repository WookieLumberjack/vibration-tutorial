"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Rotating machines group's pages not in a module of their own: Rotor builder."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_rotor_builder_by_hand(app, main_window):
    """Build a rotor with the side view's tools, edit it from the left, drag, undo and redo, and read its
    matrices."""

    from vib_tutorial.core.rotor_builder import DISC_LIBRARY, BearingKind, Theory
    from vib_tutorial.gui import rotor_builder as rb

    w = main_window
    page = w.rotor_builder_page
    w.pages.setCurrentWidget(page)
    c = page.canvas

    def use(tool):
        page.tool_buttons.button(rb.TOOLS.index(tool)).click()

    def at(z, y=0.0):
        return np.array([z, y])

    page.tabs.setCurrentIndex(rb.TAB_ASSEMBLY)
    page.clear_button.click()
    assert len(page.rotor.sections) == 1 and page.result is not None and page.result.rigid == 8
    use(rb.Tool.SELECT)
    c.press(at(0.25))
    c.release()
    assert c.selection == ("section", 0) and page.props.current() is page.props.section
    page.props.add_section.click()
    assert page.rotor.length == pytest.approx(1.0)
    use(rb.Tool.BEARING)
    c.press(at(0.0, -0.01))
    c.press(at(1.0, -0.01))
    use(rb.Tool.DISC)
    c.press(at(0.5))
    use(rb.Tool.SEAL)
    c.press(at(0.75))
    use(rb.Tool.SPLIT)
    c.press(at(0.25))
    r = page.rotor
    assert (len(r.sections), len(r.bearings), len(r.discs), len(r.seals)) == (3, 2, 1, 1)
    assert [b.z for b in r.bearings] == [0.0, 1.0] and r.discs[0].name == DISC_LIBRARY[0].name
    assert page.result is not None and page.result.rigid == 0 and page.table.rowCount() > 0
    assert "section 2's share" in page.assembly_note.text()  # the split's new half
    # a disk from the library, then dragged; undo puts it back
    use(rb.Tool.SELECT)
    c.press(at(0.5, 0.05))
    c.release()
    assert c.selection == ("disc", 0) and page.props.current() is page.props.disc
    page.props.library.setCurrentIndex(2)
    assert page.rotor.discs[0].name == DISC_LIBRARY[1].name
    c.press(at(0.5, 0.05))
    c.drag_to(at(0.7, 0.05))
    c.release()
    assert page.rotor.discs[0].z == pytest.approx(0.7)
    page.undo()
    assert page.rotor.discs[0].z == pytest.approx(0.5)
    page.redo()
    assert page.rotor.discs[0].z == pytest.approx(0.7)
    # a bearing turned into an oil film: its matrices under the Assembly tab's
    c.press(at(0.0, -0.05))
    c.release()
    assert c.selection == ("bearing", 0) and page.props.current() is page.props.bearing
    page.props.bearing_kind.setCurrentIndex(rb.BEARING_KINDS.index(BearingKind.FILM))
    b = page.rotor.bearings[0]
    assert b.kind is BearingKind.FILM and b.film.diameter == pytest.approx(0.05)
    page.rpm.setValue(3000.0)
    assert page.state.rpm == 3000.0 and page.live is not None and page.live.target == pytest.approx(3000 * rb.RPM)
    assert "Bearing 1" in page.assembly_view.toPlainText() and "ε" in page.assembly_view.toPlainText()
    page.matrix.setCurrentIndex(rb.MATRICES.index(rb.Matrix.G))
    assert "Gyroscopic" in page.assembly_note.text()
    # a section's diameter, then the beams' theory
    c.press(at(0.4))
    c.release()
    assert c.selection == ("section", 1)
    before = page.result.hz[0]
    page.props.outer.setValue(80.0)
    page.props.outer.editingFinished.emit()
    assert page.rotor.sections[1].outer == pytest.approx(0.08) and page.result.hz[0] != before
    page.theory.setCurrentIndex(rb.THEORIES.index(Theory.RAYLEIGH))
    assert page.rotor.theory is Theory.RAYLEIGH
    # delete the seal; a rotor with an oil film and one bearing can't be worked out, and has no run
    c.press(at(0.75, 0.03))
    c.release()
    assert c.selection == ("seal", 0)
    page.props.remove.click()
    assert not page.rotor.seals
    c.press(at(1.0, -0.05))
    c.release()
    page.props.remove.click()
    assert page.result is None and page.live is None and "two bearings" in page.readout.text()
    w.set_theme("Dark")
    page.step(0.1)
    page.undo()
    assert page.live is not None and page.result is not None


def test_rotor_builder_runs_live(app, main_window):
    """The rotor runs: the hand pulls and taps it, a mode's row sets it whirling, a value changed carries the run
    on, a part moved stops it; the run up builds its points on the Response tab; the sweeps go on the worker."""
    from vib_tutorial.gui import rotor_builder as rb
    from vib_tutorial.view_models.rotor_builder import TAP_REACH, Start, _reach

    w = main_window
    page = w.rotor_builder_page
    w.pages.setCurrentWidget(page)
    c = page.canvas
    assert not page.running and page.live is not None and page.live.t == 0.0  # it opens at rest, waiting
    assert "Still" in page.live_text.text()
    # the Hand: a tap rings it and starts it
    node = page.rotor.nodes.size // 2
    z = float(page.rotor.nodes[node])
    page.tool_buttons.button(rb.TOOLS.index(rb.Tool.HAND)).click()
    c.press(np.array([z, 0.0]))
    c.release()
    assert page.running and page.live.energy() > 0 and page._handled_at is not None
    page.step(0.05)
    # a pull holds the node there, its release lets it ring
    page.reset()
    assert not page.running and page.live.t == 0.0 and page.live.energy() == 0.0
    c.press(np.array([z, 0.0]))
    c.drag_to(np.array([z, 0.01]))
    assert page.running and page.live.held
    page.step(0.2)
    c.release()
    assert not page.live.held and page.live.energy() > 0
    # a mode's row: the rotor set whirling in it, at its full swing
    page.reset()
    page.table.selectRow(2)
    assert (
        page.running
        and page.state.mode == 2
        and _reach(page.live.q, page.live.rotor) == pytest.approx(TAP_REACH, rel=1e-4)
    )  # the mode as its Ritz basis holds it
    # a value changed carries the run on; a part moved stops it, at rest
    page.step(0.1)
    t = page.live.t
    page.internal.setValue(10.0)
    page.internal.editingFinished.emit()
    assert page.running and page.live.t >= t and page.rotor.internal == pytest.approx(1e-5)
    page.tool_buttons.button(rb.TOOLS.index(rb.Tool.DISC)).click()
    c.press(np.array([0.4, 0.0]))
    assert page.rotor.discs and not page.running and page.live.t == 0.0
    # the fan run up: its points build on the steady curve, and its sweeps were worked out at once
    fan = next(i for i, t in enumerate(rb.TRIALS) if t.name == "An overhung fan run up")
    page.load_trial(fan)
    assert page.running and page.state.start is Start.RUN_UP and page.tabs.currentIndex() == rb.TAB_RESPONSE
    assert page.response is not None and "peaks at" in page.response_note.text()
    page.step(4.0)
    rpm, _ = page.points[("orbit", False)].getData()
    assert rpm is not None and rpm.size > 10 and page.rpm_now > 1500
    page.tabs.setCurrentIndex(rb.TAB_CAMPBELL)
    assert page.sweep_result is not None and "4091 rpm backward" in page.campbell_note.text()
    page.top_rpm.setValue(6000.0)  # a control: swept on the worker, the tab keeping its curves meanwhile
    assert page.sweep_result is None and page.campbell_note.text() == rb.WORKING
    page.sweeper.wait()
    assert page.sweep_result is not None and "4091 rpm" in page.campbell_note.text()
    assert "9507" not in page.campbell_note.text()
    page.tabs.setCurrentIndex(rb.TAB_RESPONSE)
    page.responder.wait()
    page.probe.setValue(1)  # the free end, on the left bearing
    assert "node 1 " in page.response_note.text()
    w.pages.setCurrentWidget(w.sim_page)  # hidden, the page's frame loop stops
    assert not page.loop.timer.isActive()


def test_rotor_builder_pedestals(app, main_window):
    """A pedestal: drawn under its bearing and picked there, its free body, its values changed as it runs (the run
    carries on), switched off from the bearing's form (the run stops), and deleted on its own (its bearing
    stays)."""
    from vib_tutorial.gui import rotor_builder as rb
    from vib_tutorial.gui.rotor_builder_views import pedestal_box

    w = main_window
    page = w.rotor_builder_page
    w.pages.setCurrentWidget(page)
    c, p = page.canvas, page.props
    assert len(page.rotor.pedestals) == 2  # the opening rotor stands on them
    page.load_trial(next(i for i, t in enumerate(rb.TRIALS) if t.name == "A pedestal resonance"))
    assert page.running and c.selection == ("pedestal", 0) and p.current() is p.bearing
    assert p.on_pedestal.isChecked() and p.bearing.form.isRowVisible(p.ped_kx) and "pedestal" in p.bearing.title()
    page.step(0.3)
    assert "Pedestal 1 cut free" in page.forces_note.text()
    assert page.forces.isVisible()
    # picked in the side view, at its block
    page.tool_buttons.button(rb.TOOLS.index(rb.Tool.SELECT)).click()
    z0, z1, y0, y1 = pedestal_box(page.rotor, 1, c.height_m)
    c.press(np.array([0.5 * (z0 + z1), 0.5 * (y0 + y1)]))
    c.release()
    assert c.selection == ("pedestal", 1) and page.running
    # a value changed: the run carries on
    t = page.live.t
    p.ped_kx.setValue(50.0)
    p.ped_kx.editingFinished.emit()
    assert page.running and page.live.t >= t and page.rotor.bearings[1].pedestal.kx == pytest.approx(5e7)
    assert c.selection == ("pedestal", 1)
    # deleted on its own: the bearing stays, on the ground, and the run stops (a layout change)
    p.remove.click()
    assert page.rotor.bearings[1].pedestal is None and len(page.rotor.bearings) == 2
    assert c.selection == ("bearing", 1) and not page.running
    # switched on again from the bearing's form, and off
    p.on_pedestal.setChecked(True)
    assert page.rotor.bearings[1].pedestal is not None and c.selection == ("bearing", 1)
    p.on_pedestal.setChecked(False)
    assert page.rotor.bearings[1].pedestal is None and not p.bearing.form.isRowVisible(p.ped_kx)
    page.undo()
    assert page.rotor.bearings[1].pedestal is not None
