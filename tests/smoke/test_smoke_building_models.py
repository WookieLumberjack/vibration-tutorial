"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Building models group's pages: Modal coupling and Substructuring (CMS)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from helpers import frames_on  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_substructuring_page(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    app.processEvents()

    # N set on this page drives the shared chain; the interface starts in the middle.
    page.dof.setValue(8)
    assert w.sim_page.sim.system.n == 8 and w.sim_page.params.dof.value() == 8
    assert page.interfaces == [] and len(page.cut_buttons) == 7  # starts as one substructure
    assert page.model.labels == ["q_A1", "x8"]
    page.cut_buttons[3].click()  # cut at m4
    assert page.interfaces == [3] and page.cut_buttons[3].isChecked()
    assert page.model.labels == ["q_A1", "q_B1", "x4", "x8"]
    assert page.table.rowCount() == 8 and page.table.item(4, 3).text() == "not in model"
    assert page.table.horizontalHeaderItem(5).text() == "ζ CB" and page.table.item(0, 5).text() != "—"
    assert page.component_table.rowCount() == 6 and page.component_table.item(0, 0).text() == "A1"
    assert len(page.basis.plots.ci.items) == 4  # one shape per reduced coordinate
    page.component_table.selectRow(3)  # B1 alone, overlaid on the coupled mode it becomes
    assert page.component.substructure == "B" and page.table.currentRow() == page.component.closest - 1
    page.table.selectRow(0)
    assert page.component is None
    assert "4 DOFs" in page.summary.text()
    text = page.matrices.toPlainText()
    assert "Assemble the reduced model" in text and "Damping in the reduced model" in text

    # Guyan keeps only the boundary; "All modes" is exact.
    page.guyan_button.click()
    assert page.model.n_red == 2 and "Guyan" in page.summary.text()
    page.exact_button.click()
    assert page.model.n_red == 8
    assert all(c.error == pytest.approx(0.0, abs=1e-9) for c in page.comparisons)

    # Interface at the last possible mass: B has no interior DOFs, its spin is disabled.
    page.set_interfaces([len(page.cut_buttons) - 1])
    assert not page.kept[1].isEnabled() and page.model.substructures[1].ni == 0

    # A parameter edit on the Simulation page reaches this page; a floating interior is reported.
    w.sim_page.params.rows[0][2].setValue(0.0)
    w.sim_page.params.rows[1][2].setValue(0.0)
    assert page.model is None and "K_ii" in page.summary.text()
    w.sim_page.params.rows[1][2].setValue(400.0)
    assert page.model is not None

    # The simulation pauses behind this page and resumes on its own.
    t0 = w.sim_page.sim.t
    w.sim_page._sim_target = t0 + 0.5
    w.sim_page._tick()
    assert w.sim_page.sim.t == t0
    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page._tick()
    assert w.sim_page.sim.t > t0 + 0.1
    w.close()


def test_substructuring_time_response(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    page.dof.setValue(6)
    page.set_interfaces([2])
    frames_on(page)
    page.tabs.setCurrentWidget(page.time)
    app.processEvents()
    tv = page.time
    assert tv.loop.timer.isActive()  # runs while the tab shows

    # A step at the tip: both models move, and 1 mode each leaves a reduction error.
    tv.button.click()
    assert tv.force.on and tv.button.text() == "Stop force"
    for _ in range(5):
        tv.step(0.2)
    assert tv.sim.t >= 0.99  # (the tab's own timer may add a frame or two)
    t, y = tv.history.window(tv.time_window.value())
    assert t.size and np.abs(y[:, 0]).max() > 0.01  # the tip moves (m)
    assert 0 < np.abs(y[:, 2] - y[:, 0]).max() < 0.2 * np.abs(y[:, 0]).max()
    assert "tip error" in tv.error_note.text()
    assert "4 DOFs" in tv.red_view.plotItem.titleLabel.text

    # A theme change keeps the motion; a new model restarts from rest with the force still on.
    before = tv.sim.t
    w.set_theme("Dark")
    assert tv.sim.t == before
    page.exact_button.click()
    assert tv.sim.t == 0.0 and tv.force.on and tv.history.size == 0
    for _ in range(3):
        tv.step(0.2)
    t, y = tv.history.window(10.0)
    np.testing.assert_allclose(y[:, 2:], y[:, :2], atol=1e-9)  # nothing reduced: exact

    # Harmonic, tuned to a mode; then a pulse.
    tv.kind.setCurrentIndex(1)
    assert tv.freq.isVisibleTo(tv) and not tv.force.on
    tv.tune.activated.emit(2)
    assert tv.freq.value() == pytest.approx(w.sim_page.modal.modes[1].fn_hz, abs=1e-3)
    tv.kind.setCurrentIndex(2)
    tv.button.click()
    assert tv.force.active
    tv.step(0.2)
    tv.reset_button.click()
    assert tv.sim.t == 0.0 and not tv.force.active

    # One mass is one substructure of just the tip: exact, 1 DOF.
    page.dof.setValue(1)
    assert page.interfaces == [] and page.model.labels == ["x1"] and tv.sim is not None
    # No model at all (Craig-Bampton with a floating interior): the tab says why.
    page.dof.setValue(4)
    w.sim_page.params.rows[0][2].setValue(0.0)
    w.sim_page.params.rows[1][2].setValue(0.0)
    assert tv.sim is None and "K_ii" in tv.header.text()
    w.pages.setCurrentWidget(w.sim_page)
    assert not tv.loop.timer.isActive()
    w.set_theme("Light")
    w.close()


def test_substructuring_several_interfaces(app):
    import pyqtgraph as pg

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    page.dof.setValue(8)
    page.set_interfaces([3])
    app.processEvents()

    # Click m2 and m6 on as well: four substructures, one "modes kept" row each.
    page.cut_buttons[1].click()
    page.cut_buttons[5].click()
    assert page.interfaces == [1, 3, 5]
    assert [sub.name for sub in page.model.substructures] == ["A", "B", "C", "D"]
    assert len(page.kept) == 4 and "Modes kept in D:</b>" in page.kept_labels[3].text()
    assert page.model.labels == ["q_A1", "q_B1", "q_C1", "q_D1", "x2", "x4", "x6", "x8"]
    assert page.kept[3].maximum() == 1  # D is m7 (interior) and m8
    assert "A: keep 1 of 1" in [i.textItem.toPlainText() for i in page.schematic._items if isinstance(i, pg.TextItem)]
    assert page.compare.current["rubin"] is not None and page.compare.current["rubin"].n_red == 8

    # Fewer modes in C only; the other rows keep theirs.
    page.kept[2].setValue(0)
    assert [sub.n_kept for sub in page.model.substructures] == [1, 1, 0, 1]
    page.guyan_button.click()
    assert page.model.n_red == 4 and "Guyan" in page.summary.text()
    page.exact_button.click()
    assert all(c.error == pytest.approx(0.0, abs=1e-9) for c in page.comparisons)

    # The component table names every substructure; the FRF shows the tip and each interface.
    names = {page.component_table.item(r, 0).text()[0] for r in range(page.component_table.rowCount())}
    assert names == {"A", "B", "C", "D"}
    assert len(page.plots.frf_legend.items) == 8  # 4 masses, true and reduced

    # The time response follows the tip and all three interfaces.
    page.tabs.setCurrentWidget(page.time)
    page.guyan_button.click()
    tv = page.time
    assert tv._dofs == [7, 1, 3, 5] and len(tv.e_curves) == 4
    tv.button.click()
    tv.step(0.3)
    _t, y = tv.history.window(10.0)
    assert y.shape[1] == 8 and "interfaces" in tv.error_note.text()

    # No cut: the whole chain is one substructure, with the tip its only boundary DOF.
    page.set_interfaces([2])
    assert len(page.kept) == 2
    page.cut_buttons[2].click()
    assert page.interfaces == [] and not page.cut_buttons[2].isChecked()
    assert len(page.kept) == 1 and page.kept[0].maximum() == 7
    assert [sub.name for sub in page.model.substructures] == ["A"]
    assert "one substructure" in page.summary.text()
    assert "nothing to join" in page.matrices.toPlainText()
    page.guyan_button.click()
    assert page.model.labels == ["x8"] and page.comparisons[0].error > 0.05  # Guyan onto the tip alone
    assert tv._dofs == [7] and len(tv.e_curves) == 1
    tv.step(0.3)
    assert "interface" not in tv.error_note.text()
    page.method.setCurrentIndex(2)  # MacNeal keeps at least one mode, or it would have no mass
    assert page.kept[0].minimum() == 1 and page.model is not None
    page.method.setCurrentIndex(0)
    with pytest.raises(ValueError):
        page.set_interfaces([7])

    # A new N starts again from one cut in the middle.
    page.dof.setValue(6)
    assert page.interfaces == [] and len(page.cut_buttons) == 5
    w.close()


def test_substructuring_free_interface(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    page.dof.setValue(8)
    page.set_interfaces([3])
    app.processEvents()
    assert page.compare.table.rowCount() == 8
    cb_error = page.comparisons[0].error

    # Rubin: same size, B's rigid-body mode always kept, more accurate on mode 1.
    page.method.setCurrentIndex(page.method.findData("rubin"))
    assert page.model.method == "rubin" and page.model.labels == ["q_A1", "q_B1", "x4", "x8"]
    assert page.kept[1].minimum() == 1 and page.model.substructures[1].n_rigid == 1
    assert page.table.horizontalHeaderItem(5).text() == "ζ Rubin"
    assert 0 < page.comparisons[0].error < cb_error
    assert page.component_table.rowCount() == 9 and page.component_table.item(4, 1).text() == "0 (rigid)"
    assert "residual attachment" in page.basis.plots.ci.getItem(1, 0).titleLabel.text
    text = page.matrices.toPlainText()
    assert "Residual flexibility" in text and "split half and half" in text
    page.guyan_button.click()
    assert [s.value() for s in page.kept] == [0, 1] and page.guyan_button.text() == "Fewest modes"
    page.exact_button.click()
    assert all(c.error == pytest.approx(0.0, abs=1e-9) for c in page.comparisons)

    # MacNeal: massless boundary, so fewer modes than coordinates, and never exact.
    page.method.setCurrentIndex(page.method.findData("macneal"))
    assert page.model.n_red == 8 and page.model.omegas.size == 6 and "6 modes" in page.summary.text()
    assert page.exact_button.text() == "All modes"
    assert max(abs(c.error) for c in page.comparisons if c.error is not None) > 0.01

    # Compare methods: every method in the table, and a convergence curve for the selected mode.
    page.table.selectRow(2)
    assert all("%" in page.compare.table.item(2, col).text() for col in (2, 3, 4))
    assert len(page.compare.plot.getPlotItem().listDataItems()) >= 3
    assert "Mode 3" in page.compare.plot.getPlotItem().titleLabel.text

    # A floating interior (k1 = k2 = 0): Craig-Bampton fails, the free-interface methods do not.
    w.sim_page.params.rows[0][2].setValue(0.0)
    w.sim_page.params.rows[1][2].setValue(0.0)
    assert page.model is not None and page.model.substructures[0].n_rigid == 2
    assert page.compare.current["craig-bampton"] is None and "Craig–Bampton" in page.compare.header.text()
    page.method.setCurrentIndex(page.method.findData("craig-bampton"))
    assert page.model is None and "K_ii" in page.summary.text()
    w.close()


def test_substructuring_back_expansion(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    page.dof.setValue(6)
    page.set_interfaces([2])
    frames_on(page)
    page.tabs.setCurrentWidget(page.recovery)
    app.processEvents()
    v = page.recovery
    assert v.loop.timer.isActive() and not page.time.loop.timer.isActive()  # only the tab on show runs
    assert [v.mass_box.itemData(i) for i in range(v.mass_box.count())] == [0, 1, 3, 4]
    assert v.rec_view._recovered == {0, 1, 3, 4}
    assert "4 interior masses" in v.header.text()

    # Choosing a mass picks the spring on its left, among its substructure's springs.
    v.select(1)
    assert v.spring == 1 and v.spring_box.count() == 3  # A: k1, k2, k3
    v.select(4)
    assert v.spring == 4 and v.spring_box.count() == 3  # B: k4, k5, k6
    v.select(1, 2)
    assert v.spring == 2

    v.button.click()
    for _ in range(5):
        v.step(0.2)
    assert v.sim.t >= 0.99
    x_true = v.x_curves["true"].yData
    assert x_true.size and np.abs(x_true).max() > 1e-3
    for curve in (*v.e_curves.values(), *v.f_curves.values()):
        assert curve.yData.size == x_true.size
    np.testing.assert_allclose(
        v.x_curves["from_boundary"].yData + v.x_curves["from_modes"].yData, v.x_curves["coupled"].yData, atol=1e-12
    )
    assert "RMS error" in v.error_note.text() and "enhanced" in v.error_note.text()
    for i in range(v.chain_box.count()):
        v.chain_box.setCurrentIndex(i)
    assert "enhanced" in v.rec_view.plotItem.titleLabel.text

    # A theme change keeps the motion; Guyan restarts, and then the coupled recovery is the
    # boundary-only one.
    before = v.sim.t
    w.set_theme("Dark")
    assert v.sim.t == before
    page.guyan_button.click()
    assert v.sim.t == 0.0 and v.force.on and v.mass_dof == 1 and v.spring == 2
    for _ in range(3):
        v.step(0.2)
    np.testing.assert_allclose(v.e_curves["coupled"].yData, v.e_curves["boundary"].yData, atol=1e-12)
    assert not np.any(v.x_curves["from_modes"].yData)

    # Every mass a boundary DOF: nothing to recover.
    page.set_interfaces([0, 1, 2, 3, 4])
    assert v.mass_box.count() == 0 and "no interior" in v.header.text()
    v.step(0.2)
    # No model at all: the tab says why.
    page.set_interfaces([2])
    w.sim_page.params.rows[0][2].setValue(0.0)
    w.sim_page.params.rows[1][2].setValue(0.0)
    assert v.sim is None and "K_ii" in v.header.text()
    w.pages.setCurrentWidget(w.sim_page)
    assert not v.loop.timer.isActive()
    w.set_theme("Light")
    w.close()


def test_modal_coupling_page(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.coupling_page
    w.show()
    w.pages.setCurrentWidget(page)
    app.processEvents()

    # Four masses: split in the middle, the first modes of A and B coupled.
    assert page.split == 2 and len(page.split_buttons) == 3 and page.split_buttons[1].isChecked()
    assert page.model.split == 2 and (page.model.mode_a, page.model.mode_b) == (0, 0)
    assert page.sub_table.rowCount() == 4 and page.sub_table.item(0, 0).text().startswith("A1")
    assert page.result_table.rowCount() == 2 and page.result_table.item(0, 3).text() == "mode 1"
    assert "Rayleigh–Ritz" in page.result_note.text() and "strongly coupled" in page.summary.text()
    view = page.veering.view
    assert view is not None and sum(c.role.startswith("mode.") for c in view.curves) == 4  # the chain's modes
    # The result table is laid out in full, with no scroll bar.
    assert (
        page.result_table.height() >= page.result_table.horizontalHeader().height() + 2 * page.result_table.rowHeight(0)
    )

    # The step-by-step matrices follow the model: the tip modal mass is the generalized mass of
    # the tip-scaled shape, and the influence vector r comes out as ones.
    text = page.matrices.toPlainText()
    assert "Participation" in text and "r = [1, 1]" in text and "Notation" in text
    assert f"{page.model.osc_a.m:.4g} kg" in text and "These are the 2-DOF K and M" in text
    w.sim_page.params.rows[0][1].setValue(2.0)  # m1 = 2 kg
    assert page.matrices.toPlainText() != text

    # Split after m1, couple B's mode 2 by clicking its row.
    page.split_buttons[0].click()
    assert page.model.split == 1 and page.sub_table.rowCount() == 4
    page.sub_table.cellClicked.emit(2, 0)  # rows: A1, B1, B2, B3
    assert page.model.mode_b == 1 and page.mode_b.currentIndex() == 1
    page.set_modes(0, 0)

    # A's effective mass instead, and no residual mass: no longer Rayleigh-Ritz.
    page.a_mass.setCurrentIndex(1)
    assert page.model.a_mass == "effective" and page.model.rayleigh_ritz  # A is one mass: the same mass
    assert "A is one mass" in page.result_note.text()
    page.set_split(2)
    assert not page.model.rayleigh_ritz and "no longer a Rayleigh" in page.result_note.text()
    assert "These differ" in page.matrices.toPlainText()
    page.set_split(1)
    page.a_mass.setCurrentIndex(0)
    page.residual.setChecked(False)
    assert not page.model.residual and "no longer a Rayleigh" in page.result_note.text()
    page.residual.setChecked(True)

    # Sweep the mass ratio instead of the frequency.
    page.veering.kind.setCurrentIndex(1)
    assert page.veering.view.kind == "mass" and page.practice_state().sweep == "mass"
    for tab in range(page.tabs.count()):
        page.tabs.setCurrentIndex(tab)
        app.processEvents()

    # N changed on the Simulation page: the split follows, kept where it was.
    w.sim_page.params.dof.setValue(8)
    assert len(page.split_buttons) == 7 and page.split == 1 and page.model.B.dofs.size == 7
    page.set_split(6)
    page.set_modes(1, 0)
    assert page.model.split == 6 and page.model.mode_a == 1
    assert page.result_table.item(0, 3).text() != "mode 1"  # paired by shape with a higher mode

    # A parameter edit on the Simulation page reaches this page.
    k_before = page.model.osc_b.k
    w.sim_page.params.rows[6][2].setValue(800.0)
    assert page.model.osc_b.k != k_before

    # One mass cannot be split.
    w.sim_page.params.dof.setValue(1)
    assert page.model is None and "at least 2 masses" in page.summary.text()
    w.sim_page.params.dof.setValue(4)
    assert page.model is not None
    w.pages.setCurrentWidget(w.sim_page)
    w.close()


def test_modal_couplings_two_swings_share_one_frame_loop(main_window, app):
    """The chain's two modes swing in one frame loop, so the page paints once a frame, not once for each (#409
    P-17); a frame steps both."""
    from vib_tutorial.gui.frame_loop import FrameLoop

    w = main_window
    p = w.coupling_page
    w.pages.setCurrentWidget(p)
    from vib_tutorial.gui.modal_coupling import TAB_SHAPES

    p.load_trial(0)
    frames_on(p)
    p.tabs.setCurrentIndex(TAB_SHAPES)
    app.processEvents()
    running = [loop for loop in p.findChildren(FrameLoop) if loop._should_run()]
    assert len(running) == 1
    from vib_tutorial.gui.mode_swing import ModeSwing

    shapes = [s for s in p.findChildren(ModeSwing) if s.x.size]
    assert len(shapes) == 2 and all(s.loop is running[0] for s in shapes)
    before = [s.theta for s in shapes]
    running[0].enabled = False
    running[0]._call(running[0]._tick, 0.1)
    assert all(s.theta != b for s, b in zip(shapes, before))
