"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Continuous systems group's pages: the Frame builder."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_frame_builder_by_hand(app, main_window):
    """Build a frame with the canvas's tools, edit it from the left, undo and redo, and read its matrices."""

    from vib_tutorial.core.frame import Kind, Support
    from vib_tutorial.gui import frame_builder as fb

    w = main_window
    page = w.frame_page
    w.pages.setCurrentWidget(page)
    c = page.canvas

    def use(tool):
        page.tool_buttons.button(fb.TOOLS.index(tool)).click()

    page.tabs.setCurrentIndex(fb.TAB_ASSEMBLY)
    page.clear_button.click()
    assert not page.frame.nodes and "Nothing" in page.assembly_view.toPlainText()
    use(fb.Tool.BEAM)
    for point in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)):  # a beam, then on from its end
        c.press(np.array(point))
    c.press(np.array([0.0, 0.0]), right=True)
    assert len(page.frame.nodes) == 3 and [e.kind for e in page.frame.elements] == [Kind.BEAM] * 2
    use(fb.Tool.SUPPORT)
    c.press(np.array([0.0, 0.0]))
    assert page.frame.nodes[0].support is Support.PINNED
    page.support_kind.setCurrentIndex(fb.SUPPORTS.index(Support.CLAMPED) - 1)
    c.press(np.array([0.0, 0.0]))
    assert page.frame.nodes[0].support is Support.CLAMPED
    use(fb.Tool.MASS)
    c.press(np.array([1.0, 1.0]))
    use(fb.Tool.SPRING)
    c.press(np.array([1.0, 1.0]))
    c.press(np.array([2.0, 1.0]))  # to the ground there
    use(fb.Tool.BAR)
    c.press(np.array([0.0, 0.0]))
    c.press(np.array([1.0, 1.0]))
    kinds = [e.kind for e in page.frame.elements]
    assert kinds == [Kind.BEAM, Kind.BEAM, Kind.MASS, Kind.SPRING, Kind.BAR]
    assert page.frame.elements[3].anchor == (2.0, 1.0)
    assert page.result is not None and page.result.mechanisms == 0 and page.table.rowCount() == 6
    # the bar's share is tinted on the Assembly tab, its own matrices under the global one
    assert page.picked == 4 and "bar 5" in page.assembly_note.text()
    text = page.assembly_view.toPlainText()
    assert "Bar 5" in text and "Tᵀk'T" in text
    # select and edit: the node's mass, then a beam's section
    use(fb.Tool.SELECT)
    c.press(np.array([1.0, 1.0]))
    c.release()
    assert c.selection == ("node", 2) and page.props.current() is page.props.node
    page.props.mass.setValue(25.0)
    page.props.mass.editingFinished.emit()
    assert next(e for e in page.frame.elements if e.kind is Kind.MASS).value == 25.0
    c.press(np.array([0.5, 0.0]))
    assert c.selection == ("element", 0) and page.props.current() is page.props.member
    before = page.result.hz[0]
    page.props.section_depth.setValue(80.0)
    page.props.section_depth.editingFinished.emit()
    assert page.frame.elements[0].section.depth == pytest.approx(0.08) and page.result.hz[0] > before
    # drag a node; undo puts it back, redo moves it again
    c.press(np.array([1.0, 0.0]))
    c.drag_to(np.array([1.5, 0.0]))
    c.release()
    assert page.frame.nodes[1].x == 1.5
    page.undo()
    assert page.frame.nodes[1].x == 1.0
    page.redo()
    assert page.frame.nodes[1].x == 1.5
    # divide a member, then delete a node and everything on it
    c.press(np.array([0.75, 0.0]))
    page.props.parts.setValue(3)
    page.props.divide.click()
    assert len(page.frame.nodes) == 5
    c.press(np.array([1.0, 1.0]))
    page.props.remove.click()
    assert len(page.frame.nodes) == 4 and not any(e.kind is Kind.MASS for e in page.frame.elements)
    # the model's settings, and a frame that can't be solved
    page.lumped.setCurrentIndex(1)
    assert page.frame.lumped and page.result is not None and page.result.condensed > 0
    page.clear_button.click()
    use(fb.Tool.SPRING)
    c.press(np.array([0.0, 0.0]))
    c.press(np.array([1.0, 0.0]))
    assert page.result is None and "Nothing has mass" in page.readout.text()  # a spring to the ground, no mass
    page.step(0.1)
    page.load_trial(0)
    w.pages.setCurrentWidget(w.sim_page)  # hidden, the page's frame loop stops: no frames for the next test's stats
    assert not page.loop.timer.isActive()


def test_frame_builder_runs_live(app, main_window):
    """The hand plucks and taps; a mode's row sets it swinging; the shaker drives it, dragged on the Response tab; a
    value's change carries the run on and a node's stops it; the Formulations tab."""

    from vib_tutorial.gui import frame_builder as fb

    w = main_window
    page = w.frame_page
    w.pages.setCurrentWidget(page)
    c = page.canvas
    page.canvas.release()  # (a press without its release, as the test before may leave)
    names = [t.name for t in fb.TRIALS]
    page.load_trial(names.index("A cantilever in four beams"))
    assert page.running and page.live.displacements().any()  # it opens swinging in mode 1
    page.reset()
    assert not page.running and not page.live.displacements().any()
    # the hand: a pull holds the tip down, letting go plucks it
    page.tool_buttons.button(fb.TOOLS.index(fb.Tool.HAND)).click()
    c.press(np.array([1.0, 0.0]))
    c.drag_to(np.array([1.0, -0.05]))
    assert page.live._hand[0] == 4 and page.live.displacements()[13] < 0
    c.release()
    assert page.live.held is None and page.running and page.live.jumps[-1].cause == "pluck"
    page.step(0.2)
    assert page.live.t > 0 and "times larger" in page.live_text.text()
    # a tap
    page.reset()
    c.press(np.array([0.5, 0.0]))
    c.release()
    assert page.running and page.live.jumps[-1].cause == "tap"
    # the bending moment shades the beams, and the root's reaction pushes back
    page.step(0.1)
    assert c.strokes and c.reactions and c.reactions[0].node == 0
    # a mode's row sets it swinging in that mode
    page.table.selectRow(1)
    assert page.mode == 1 and page.running
    # a value's change carries on; a node's stops it at rest
    page.zeta.setValue(1.0)
    assert page.running and page.frame.zeta == 0.01 and page.live.displacements().any()
    page.tool_buttons.button(fb.TOOLS.index(fb.Tool.NODE)).click()
    c.press(np.array([0.5, 0.5]))
    assert not page.running and not page.live.displacements().any()
    page.undo()
    # the shaker, its frequency dragged on the Response tab
    page.tabs.setCurrentIndex(fb.TAB_RESPONSE)
    page.shake.setChecked(True)
    assert page.running and page.live.drive.on and c.shaker == (4, 1)
    page._on_freq_dragged(30.0)
    assert page.freq.value() == 30.0 and page.live.drive.hz == 30.0
    page.step(0.2)
    assert page.trace_curve.getData()[0].size > 0 and "agree" in page.response_note.text()
    page.drive_node.setValue(1)  # the clamped root
    assert "held by a support" in page.response_note.text()
    # the damper: the two models part, and a damped mode's row sets it swinging in it
    page.load_trial(names.index("A damper in the first story"))
    assert page.tabs.currentIndex() == fb.TAB_FORMULATIONS and page.running
    assert page.forms_table.rowCount() > 2 and "Not proportional" in page.forms_note.text()
    assert "MPC = 0.796" in page.argand_note.text()
    page.forms_table.selectRow(1)
    assert page.mode == 1 and "Mode 2" in page.argand_note.text()
    q0 = page.live.displacements()
    page.step(0.05)
    assert not np.allclose(q0, page.live.displacements())
    page.tabs.setCurrentIndex(fb.TAB_RESPONSE)
    assert "They part" in page.response_note.text()
    page.clear_button.click()
    assert not page.frame.nodes and not page.running
    page.load_trial(0)
    w.pages.setCurrentWidget(w.sim_page)
    assert not page.loop.timer.isActive()
