"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the Modes group's pages: Simulation & modal analysis (the chain, its run, modes and energy), FRF matrix, Complex modes."""

import math
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from helpers import pick_trial  # noqa: E402
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core import ForceKind  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_the_chain_drawing_labels_one_mass_m_and_keeps_its_scale_in_view(main_window):
    """The Single oscillator's drawing calls its mass m, as its notes do, a chain's m1, m2, …; and the scale's
    text ("= 6 mm") lies inside the view, descenders and all (#409 U-15)."""
    w = main_window
    assert [label.textItem.toPlainText() for label in w.sim_page.chain._labels] == ["m1", "m2", "m3", "m4"]
    w.resize(1280, 800)
    w.show_page("sdof_page")
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    view = w.sdof_page.body  # the live mass (#478): its label says what it is
    assert view.mass_label.textItem.toPlainText() == "m = 1 kg"
    scale = view.scale_text
    assert scale.textItem.toPlainText().startswith("= ")
    box = view.getPlotItem().vb.sceneBoundingRect()
    assert box.contains(scale.mapRectToScene(scale.boundingRect())), (box, scale.mapRectToScene(scale.boundingRect()))


def test_state_space_method(app):
    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import Method

    w = MainWindow()
    w.sim_page.params.rows[0][3].setValue(15.0)  # non-proportional
    n = w.sim_page.sim.system.n
    w.sim_page.method_combo.setCurrentIndex(list(Method).index(Method.STATE_SPACE))
    assert w.sim_page.table.rowCount() == 2 * n
    assert w.sim_page.phasor_plot.isVisibleTo(w) and "2N" in w.sim_page.modal_note.text()
    assert w.sim_page.table.item(1, 0).text() == "2 = λ1*"
    # Combos list one entry per conjugate pair, at the damped frequency.
    assert w.sim_page.force_panel.tune.count() == 1 + n
    assert w.sim_page.force_panel.tune.itemData(1) == pytest.approx(w.sim_page.modal.complex_modes[0].fd_hz)

    # Releasing a complex mode sets displacement Re(psi) and velocity Re(lambda psi);
    # its conjugate releases the same motion.
    w.sim_page.table.selectRow(2)
    w.sim_page._release_mode()
    m = w.sim_page.modal.complex_modes[2]
    amp = w.sim_page.release_amp.value() * 1e-3
    np.testing.assert_allclose(w.sim_page.sim.state, amp * m.state_vector.real)
    assert w.sim_page.controls.time_window.value() == pytest.approx(10 / m.fd_hz, abs=0.005)
    state = w.sim_page.sim.state.copy()
    w.sim_page.table.selectRow(3)
    w.sim_page._release_mode()
    np.testing.assert_allclose(w.sim_page.sim.state, state)
    assert w.sim_page.phasor_plot.table.rowCount() == n

    w.sim_page.animate_modes.setChecked(True)
    w.sim_page._tick()

    # Overdamped and rigid-body systems produce real eigenvalues; they must display.
    w.sim_page.params.rows[0][3].setValue(200.0)
    w.sim_page.params.rows[0][2].setValue(0.0)
    assert w.sim_page.table.rowCount() == 2 * n
    assert any("τ" in w.sim_page.table.item(r, 4).text() for r in range(2 * n))
    w.sim_page.table.selectRow(0)
    w.sim_page._release_mode()
    w.sim_page._tick()

    # Switching back restores the classical table.
    w.sim_page.method_combo.setCurrentIndex(list(Method).index(Method.CLASSICAL))
    assert w.sim_page.table.rowCount() == n and not w.sim_page.phasor_plot.isVisibleTo(w)
    assert w.sim_page.table.horizontalHeaderItem(2).text() == "ζ modal"
    w.close()


def test_damper_stays_connected():
    import numpy as np

    from vib_tutorial.gui.animation import damper_path

    rest = 0.6
    for x1 in np.linspace(-0.2, 2.0, 23):  # crushed ... stretched far past the cylinder
        xs, _ = damper_path(0.0, x1, 0.0, rest)
        segments = np.split(xs, np.where(np.isnan(xs))[0])
        piston_x = segments[2][~np.isnan(segments[2])][0]
        rod = segments[3][~np.isnan(segments[3])]
        assert rod[0] == piston_x and rod[-1] == x1  # rod joins piston to the mass


def test_auto_scale_gain_is_bounded(app):
    import numpy as np

    from vib_tutorial.gui.animation import MAX_SWING, MIN_AUTO_PEAK, ChainView

    view = ChainView()
    view.set_masses(np.ones(4))
    for _ in range(2000):  # vibration decayed to numerical noise
        view.update_state(np.full(4, 1e-20), 1e-20, 0.0, 0, 1.0)
    assert view.gain <= MAX_SWING / MIN_AUTO_PEAK * (1 + 1e-9)


def test_chain_view_fits_all_masses(app):
    import numpy as np

    from vib_tutorial.gui.animation import SPACING, ChainView

    view = ChainView()
    view.resize(700, 300)  # wide-but-short, like the app's animation pane
    for n in (4, 8, 2, 6):
        view.set_masses(np.ones(n))
        (x0, x1), _ = view.viewRange()
        assert x0 <= 0 and x1 >= n * SPACING + 0.2, f"n={n}: x-range {x0:.2f}..{x1:.2f} crops the chain"


def test_frf_matrix_page(app):
    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.frf_matrix import Expansion, Quantity

    w = MainWindow()
    page = w.frf_page
    w.show()
    w.pages.setCurrentWidget(page)
    app.processEvents()
    n = w.sim_page.sim.system.n
    assert len(page.grid.cells) == n and len(page.mode_checks) == n
    assert (page.output, page.inputs) == (0, {0})  # H11, the worked example's
    assert "none" in page.detail.header.text()  # all modes: the sum is the full solution
    assert "Shaded" not in page.detail.header.text() and "0% (exact)" in page.detail.header.text()
    assert "(1,1) entry only" in page.detail.header.text()

    # Truncate to mode 1: the driving-point sum now misses the full solution.
    page._check_all(False)
    page.mode_checks[0].setChecked(True)
    assert page.selected_terms().tolist() == [True] + [False] * (n - 1)
    assert "%" in page.detail.header.text() and "Shaded" in page.detail.header.text()
    # Static compliance of mode 1 alone, against K^-1.
    K = w.sim_page.sim.system.matrices()[2]
    phi = w.sim_page.modal.modes[0].shape_mass_normalized
    static = np.linalg.inv(K)[0, 0]
    one = phi[0] ** 2 / w.sim_page.modal.modes[0].omega_n ** 2
    assert f"{100 * (one - static) / static:+.3g}%" in page.detail.header.text()

    # Clicking selects a cell; Ctrl+click adds another force in the same row.
    page._on_cell(0, 1, False)
    page._on_cell(0, 2, True)
    assert page.output == 0 and page.inputs == {1, 2}
    assert [c.isChecked() for c in page.input_checks] == [False, True, True, False]
    assert "H<sub>12</sub> + H<sub>13</sub>" in page.detail.header.text()
    assert "entries (1,2), (1,3)" in page.detail.header.text()
    page._on_cell(0, 2, True)  # Ctrl+click again removes it
    assert page.inputs == {1}

    for q in Quantity:
        page.quantity.setCurrentIndex(list(Quantity).index(q))
    page.show_terms.setChecked(True)

    # Non-proportional damping: classical misses even with every mode; exact does not.
    page._check_all(True)
    w.sim_page.params.rows[0][3].setValue(15.0)
    page.expansion.setCurrentIndex(list(Expansion).index(Expansion.CLASSICAL))
    assert "none" not in page.detail.header.text()
    page.expansion.setCurrentIndex(list(Expansion).index(Expansion.EXACT))
    assert "none" in page.detail.header.text()

    # N set on this page drives the shared chain; the grid follows.
    page.dof.setValue(6)
    assert w.sim_page.sim.system.n == 6 and len(page.grid.cells) == 6 and len(page.input_checks) == 6
    np.testing.assert_allclose(page.H[:, 2, 4], page.H[:, 4, 2])

    # A free (rigid-body) chain falls back to the classical expansion.
    w.sim_page.params.rows[0][2].setValue(0.0)
    w.sim_page.params.rows[0][3].setValue(0.0)
    assert "not available" in page.detail.header.text() and "rigid body" in page.detail.header.text()
    app.processEvents()  # let queued axis relayouts run before teardown
    w.close()


def test_modal_coordinates_view(app):
    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import Method

    w = MainWindow()
    w.sim_page.params.rows[0][3].setValue(15.0)  # non-proportional: classical coordinates couple
    n = w.sim_page.sim.system.n
    w.sim_page.coords_combo.setCurrentIndex(1)
    assert w.sim_page.coords == "Modal" and len(w.sim_page.time_plot.x_curves) == n
    assert w.sim_page.time_plot.x_curves[0].name() == "Mode 1"

    def release_and_run(row):
        w.sim_page._reset()
        w.sim_page.table.selectRow(row)
        w.sim_page._release_mode()
        for _ in range(5):
            w.sim_page._sim_target = w.sim_page.sim.t + 0.2
            w.sim_page._tick()
        return np.array([np.abs(c.getData()[1]).max() for c in w.sim_page.time_plot.x_curves])

    # Classical release of mode 3 with coupled damping: the other coordinates pick up motion.
    amp = release_and_run(2)
    assert amp[2] > 0.015
    assert np.delete(amp, 2).max() > 1e-4

    # State-space: one curve per conjugate pair, and a released complex mode stays in its own.
    w.sim_page.method_combo.setCurrentIndex(list(Method).index(Method.STATE_SPACE))
    assert len(w.sim_page.time_plot.x_curves) == n
    assert w.sim_page.time_plot.x_curves[2].name() == "λ5,6"
    amp = release_and_run(4)
    assert amp[2] > 0.015 and np.delete(amp, 2).max() < 1e-9

    # Changing the number of masses rebuilds the modal curves.
    w.sim_page.params.dof.setValue(6)
    w.sim_page._tick()
    assert len(w.sim_page.time_plot.x_curves) == 6
    w.sim_page.coords_combo.setCurrentIndex(0)
    assert w.sim_page.time_plot.x_curves[0].name() == "x1"
    w.close()


def _energy_rows(w):
    """The energy curves' whole rows (not the decimated points each curve shows), checked against the curves."""
    import numpy as np

    t, *rows = w.sim_page.history.window(w.sim_page.controls.time_window.value())
    y = w.sim_page._plot_values(*rows)(slice(None))
    for i, c in enumerate(w.sim_page.time_plot.x_curves):
        tc, yc = c.getData()
        np.testing.assert_array_equal(yc, y[np.searchsorted(t, tc), i])
    return y[:, :-1].T


def test_energy_time_history(app):
    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import ENERGY_CURVES

    w = MainWindow()
    w.sim_page.coords_combo.setCurrentIndex(2)
    assert w.sim_page.coords == "Energy"
    assert [c.name() for c in w.sim_page.time_plot.x_curves] == [name for name, _ in ENERGY_CURVES]
    w.sim_page.table.selectRow(0)
    w.sim_page._release_mode()
    for _ in range(5):
        w.sim_page._sim_target = w.sim_page.sim.t + 0.2
        w.sim_page._tick()
    _, _, stored, added, work, dissipated, rubbed = _energy_rows(w)
    assert added.max() > 0 and np.abs(work).max() == 0.0 and dissipated[-1] > 0 and rubbed.max() == 0.0
    np.testing.assert_allclose(added + work, stored + dissipated, rtol=0, atol=1e-12)
    # The balance still closes across a parameter edit (T, V use the parameters of the time),
    # and with friction.
    w.sim_page.params.rows[0][2].setValue(800.0)
    w.sim_page.params.rows[1][4].setValue(0.05)
    for _ in range(3):
        w.sim_page._sim_target = w.sim_page.sim.t + 0.2
        w.sim_page._tick()
        w.sim_page._collect()  # with friction the steps run beside the frame: wait for them
    assert w.sim_page.sim.system.friction[1] == 0.05
    _T, _V, stored, added, work, dissipated, rubbed = _energy_rows(w)
    assert rubbed[-1] > 0
    np.testing.assert_allclose(added + work, stored + dissipated + rubbed, rtol=0, atol=1e-12)
    # Changing the number of masses keeps the energy curves.
    w.sim_page.params.dof.setValue(6)
    w.sim_page._tick()
    assert len(w.sim_page.time_plot.x_curves) == len(ENERGY_CURVES)
    w.close()


def test_static_friction_ratio_reaches_the_simulator(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    params = w.sim_page.params
    params.static_ratio.setValue(1.8)
    assert w.sim_page.sim.system.static_ratio == 1.8
    params.dof.setValue(3)  # kept when the chain is resized
    assert w.sim_page.sim.system.static_ratio == 1.8 and w.sim_page.sim.system.n == 3
    params.rows[0][4].setValue(0.4)
    params._copy_first_row()
    assert list(w.sim_page.sim.system.friction) == [0.4] * 3 and w.sim_page.sim.system.static_ratio == 1.8
    params._reset_defaults()
    assert w.sim_page.sim.system.static_ratio == 1.0 and not w.sim_page.sim.system.friction.any()
    w.close()


def test_modal_table_friction_column(app):
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import CLASSICAL_HEADERS, FRICTION_COLUMN, STATE_SPACE_HEADERS, Method

    w = MainWindow()
    table, column = w.sim_page.table, FRICTION_COLUMN
    assert table.isColumnHidden(column)  # no friction by default
    w.sim_page.params.rows[0][4].setValue(0.5)
    w.sim_page.params._copy_first_row()
    assert not table.isColumnHidden(column)
    zeta = float(table.item(0, column).text())
    w.sim_page.release_amp.setValue(2 * w.sim_page.release_amp.value())  # twice the amplitude, half the damping
    assert float(table.item(0, column).text()) == pytest.approx(zeta / 2, abs=1e-4)
    # The state-space table has one column fewer; coming back restores the friction column.
    w.sim_page.method_combo.setCurrentIndex(list(Method).index(Method.STATE_SPACE))
    assert table.columnCount() == len(STATE_SPACE_HEADERS)
    w.sim_page.method_combo.setCurrentIndex(list(Method).index(Method.CLASSICAL))
    assert table.columnCount() == len(CLASSICAL_HEADERS) and not table.isColumnHidden(column)
    w.close()


def test_element_forces_view(app):
    import numpy as np

    from vib_tutorial.core import ForceKind
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    assert not w.sim_page.element_combo.isVisibleTo(w)
    w.sim_page.coords_combo.setCurrentIndex(3)
    assert w.sim_page.practice_state().coords == "Element forces" and w.sim_page.element_combo.isVisibleTo(w)
    n = w.sim_page.sim.system.n
    assert [c.name() for c in w.sim_page.time_plot.x_curves] == [f"k{i + 1}" for i in range(n)]
    # A step force at the tip: once the motion settles, every spring carries it.
    w.sim_page.force.settings.kind = ForceKind.STEP
    w.sim_page.force.switch_on()
    while w.sim_page.sim.t < 150.0:  # mode 1 decays at zeta * omega_n = 0.12 1/s
        w.sim_page._sim_target = w.sim_page.sim.t + 2.0
        w.sim_page._tick()
    springs = np.array([c.getData()[1][-1] for c in w.sim_page.time_plot.x_curves])
    np.testing.assert_allclose(springs, w.sim_page.force.value(), rtol=1e-6)
    w.sim_page.element_combo.setCurrentIndex(1)
    w.sim_page._tick()  # new curves fill on the next frame
    assert w.sim_page.time_plot.x_curves[0].name() == "c1"
    assert max(abs(c.getData()[1][-1]) for c in w.sim_page.time_plot.x_curves) < 1e-6
    w.sim_page.element_combo.setCurrentIndex(2)
    assert w.sim_page.time_plot.x_curves[0].name() == "k1 + c1"
    # Changing the number of masses gives one curve per element.
    w.sim_page.params.dof.setValue(6)
    w.sim_page._tick()
    assert len(w.sim_page.time_plot.x_curves) == 6
    w.sim_page.coords_combo.setCurrentIndex(0)
    assert not w.sim_page.element_combo.isVisibleTo(w)
    w.close()


def test_energy_bars(app):
    import pytest

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    w.sim_page.force_panel.button.click()  # harmonic force on
    for _ in range(5):
        w.sim_page._sim_target = w.sim_page.sim.t + 0.2
        w.sim_page._tick()
    s = w.sim_page.energy.bars.state
    assert s.work > 0 and s.dissipated > 0 and s.stored > 0
    assert s.added + s.work == pytest.approx(s.stored + s.dissipated, rel=1e-9)
    assert s.modal.sum() == pytest.approx(s.stored, rel=1e-9)
    w.sim_page.energy.bars.grab()  # paints without error

    # Release mode 3 with coupled damping: energy moves to other modes.
    w.sim_page.params.rows[0][3].setValue(15.0)
    w.sim_page.energy.view.setCurrentIndex(1)
    assert w.sim_page.energy.bars.by_mode
    w.sim_page._reset()
    w.sim_page.table.selectRow(2)
    w.sim_page._release_mode()
    w.sim_page._sim_target = w.sim_page.sim.t + 0.02
    w.sim_page._tick()
    early = w.sim_page.energy.bars.state.modal / w.sim_page.energy.bars.state.stored
    for _ in range(4):
        w.sim_page._sim_target = w.sim_page.sim.t + 0.2
        w.sim_page._tick()
    late = w.sim_page.energy.bars.state.modal / w.sim_page.energy.bars.state.stored
    assert early[2] > 0.85 and late[0] > 0.5  # mode 3 loses ~10% to the others within 0.02 s
    w.sim_page.energy.bars.grab()
    w.close()


def test_basis_plots_survive_changes_of_n(app):
    # Rebuilding the basis PlotItems on every change of N segfaulted after ~13 changes
    # (freed C++ objects still painted); the plots are now pooled and reused.
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    page = w.cms_page
    w.show()
    w.pages.setCurrentWidget(page)
    page.tabs.setCurrentWidget(page.basis)
    for n in [5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 7, 8, 4, 8]:
        page.dof.setValue(n)
        app.processEvents()
        page.basis.plots.grab()  # paint
        expected = len(page.model.labels) if page.model else 0
        assert len(page.basis.plots.ci.items) == expected
    assert page.basis.shown == expected and len(page.basis._slots) <= 8  # reused, not rebuilt
    w.close()


def test_drag_a_mass_and_let_go(app):
    import numpy as np
    from PySide6.QtTest import QTest

    from vib_tutorial.gui.animation import MAX_DRAG, SPACING
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    w.sim_page.force_panel.button.click()  # a running force is switched off by the grab
    w.sim_page._sim_target = 0.5
    w.sim_page._tick()
    app.processEvents()
    view = w.sim_page.chain

    def pixel(x: float, y: float = 0.0) -> QtCore.QPoint:
        return view.mapFromScene(view.plotItem.vb.mapViewToScene(QtCore.QPointF(x, y)))

    # Grab m2 and pull it right, past the limit: it stops at MAX_DRAG.
    QTest.mousePress(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pixel(view._centers[1]))
    assert view.held == 1 and not w.sim_page.force.active
    QTest.mouseMove(view.viewport(), pixel(2 * SPACING + 2 * MAX_DRAG))
    x = w.sim_page.sim.displacement.copy()
    assert x[1] == pytest.approx(MAX_DRAG / view.gain) and np.all(w.sim_page.sim.velocity == 0)
    np.testing.assert_allclose(x[0], x[1] / 2)  # uniform chain: m1 halfway
    t_held = w.sim_page.sim.t
    w.sim_page._tick()
    assert w.sim_page.sim.t == t_held  # time stands still while the mass is held
    assert view._force_text.isVisible() and view._force_text.toPlainText().startswith("F = +")

    QTest.mouseRelease(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pixel(2 * SPACING + MAX_DRAG))
    assert view.held is None
    w.sim_page._sim_target = w.sim_page.sim.t + 0.2
    w.sim_page._tick()
    assert w.sim_page.sim.t > t_held and np.any(w.sim_page.sim.velocity != 0)
    assert w.sim_page.sim.energy_added + w.sim_page.sim.work == pytest.approx(
        w.sim_page.sim.stored_energy + w.sim_page.sim.dissipated
    )

    # A press away from the masses is not a grab.
    QTest.mousePress(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pixel(0.5 * SPACING, 0.4))
    assert view.held is None
    QTest.mouseRelease(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pixel(0.5 * SPACING, 0.4))
    w.close()


def test_a_live_change_carries_the_run_on_and_marks_the_strip_chart(app):

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    page = w.sim_page
    page.force_panel.button.click()  # the force is the page's Start
    for _ in range(3):
        page._sim_target = page.sim.t + 0.1
        page._tick()
    t, samples = page.sim.t, page.history.size
    m, v = page.sim.system.masses[1], page.sim.velocity[1]
    assert t > 0 and samples > 0 and page.time_plot.marks == ()

    _label, mass, spring, _c, _f = page.params.rows[1]
    spring.setValue(spring.value() * 2)
    assert page.sim.t == t and page.history.size == samples  # no reset: the trace keeps what came before
    assert page.sim.spring_work != 0.0 and page.time_plot.marks == (t,)
    mass.setValue(m * 2)
    assert page.sim.velocity[1] == pytest.approx(v / 2)  # captured at rest: momentum kept
    assert page.sim.capture_loss > 0 and page.time_plot.marks == (t, t)

    page._sim_target = page.sim.t + 0.1
    page._tick()
    assert page.sim.t > t and page.history.size > samples
    sim = page.sim
    assert sim.energy_added + sim.work == pytest.approx(sim.stored_energy + sim.dissipated)
    lines = [line for line in page.time_plot.mark_lines if line.isVisible()]
    assert len(lines) == 4 and all(line.value() == t for line in lines)  # one each on both plots

    page._reset()
    assert page.time_plot.marks == () and not any(line.isVisible() for line in page.time_plot.mark_lines)
    w.close()


def test_dragging_with_friction_leaves_the_chain_where_friction_holds_it(app):
    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    for row in w.sim_page.params.rows:
        row[4].setValue(2.0)
    w.sim_page.params.static_ratio.setValue(1.5)
    w.sim_page._on_mass_grabbed(3)
    for x in np.linspace(0.0, 0.05, 11):  # out and back, as a hand would
        w.sim_page._on_mass_dragged(3, x)
    for x in np.linspace(0.05, 0.0, 11):
        w.sim_page._on_mass_dragged(3, x)
    w.sim_page._on_mass_released(3)
    held = w.sim_page.sim.displacement.copy()
    assert held[3] == 0.0 and np.all(held[:3] > 0.0)  # the others stayed out
    # Let go: friction holds every mass, so nothing moves.
    w.sim_page._sim_target = w.sim_page.sim.t + 0.5
    w.sim_page._tick()
    np.testing.assert_array_equal(w.sim_page.sim.displacement, held)
    assert not w.sim_page.sim.velocity.any()
    w.close()


def test_base_excitation_and_chirp(app):

    import numpy as np

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.sim_page.force_panel
    p.button.click()  # a running force stops when the input changes
    p.input.setCurrentIndex(1)
    assert w.sim_page.force.settings.base and not w.sim_page.force.on
    assert not p.target.isVisibleTo(p) and p.base_amplitude.isVisibleTo(p) and not p.amplitude.isVisibleTo(p)
    assert p.button.text().startswith("Move ground")
    assert w.sim_page.frf_plot.mag.titleLabel.text.startswith("Ground motion")
    assert "Ground" in w.sim_page.time_plot.f_plot.getAxis("left").labelText

    p.base_amplitude.setValue(5.0)
    p.button.click()
    for _ in range(4):
        w.sim_page._sim_target = w.sim_page.sim.t + 0.1
        w.sim_page._tick()
    assert w.sim_page.force.settings.base_amplitude == 0.005 and w.sim_page.sim.ground != 0.0
    assert w.sim_page.chain._wall[0].pos().x() == pytest.approx(w.sim_page.chain.gain * w.sim_page.sim.ground)
    assert w.sim_page.sim.work != 0.0
    assert w.sim_page.sim.energy_added + w.sim_page.sim.work == pytest.approx(
        w.sim_page.sim.stored_energy + w.sim_page.sim.dissipated
    )
    for key in ("modal", "forces", "energy"):
        w.sim_page.coords_combo.setCurrentIndex(w.sim_page.coords_combo.findData(key))
        w.sim_page._tick()

    # A short chirp: the drive line follows it, and the panel notices when it ends.
    p.sweep_time.setValue(0.5)
    p.kind.setCurrentIndex(list(ForceKind).index(ForceKind.CHIRP))
    assert p.sweep_start.isVisibleTo(p) and not p.freq.isVisibleTo(p)
    p.button.click()
    assert "sweeping" in p.button.text()
    drive = w.sim_page.frf_plot.drive_lines[0]
    w.sim_page._sim_target = w.sim_page.sim.t + 0.25
    w.sim_page._tick()
    assert drive.isVisible()
    assert (
        10 ** drive.value() == pytest.approx(w.sim_page.force.frequency(), rel=1e-6)
        and w.sim_page.force.frequency() > 1.0
    )
    while w.sim_page.force.on:
        w.sim_page._sim_target = w.sim_page.sim.t + 0.1
        w.sim_page._tick()
    assert p.button.text().startswith("Start sweep") and not drive.isVisible()
    assert not math.isnan(w.sim_page.sim.stored_energy)

    # Back to a force: the ground returns and the FRF is a receptance again.
    p.input.setCurrentIndex(0)
    w.sim_page._sim_target = w.sim_page.sim.t + 0.1
    w.sim_page._tick()
    assert w.sim_page.sim.ground == 0.0 and w.sim_page.frf_plot.mag.titleLabel.text.startswith("Force at")
    assert np.isclose(
        w.sim_page.sim.energy_added + w.sim_page.sim.work, w.sim_page.sim.stored_energy + w.sim_page.sim.dissipated
    )
    w.close()


def test_load_presets(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    names = [w.sim_page.params.preset.itemText(i) for i in range(w.sim_page.params.preset.count())]
    tmd = names.index("Tuned mass damper (Den Hartog)")
    w.sim_page.force_panel.button.click()
    w.sim_page._sim_target = 0.5
    w.sim_page._tick()
    w.sim_page.params.preset.activated.emit(tmd)
    assert w.sim_page.params.preset.currentIndex() == 0  # a one-shot menu
    preset = w.sim_page.params.presets[tmd - 1]
    assert w.sim_page.sim.system.n == 2 and len(w.sim_page.params.rows) == 2
    assert list(w.sim_page.sim.system.stiffness) == pytest.approx(list(preset.system.stiffness), rel=1e-3)
    assert w.sim_page.sim.t == 0.0 and not w.sim_page.force.on  # starts from rest, force off
    assert w.sim_page.force.settings.target == 0 and w.sim_page.force.settings.freq_hz == pytest.approx(
        preset.force.freq_hz, abs=1e-3
    )
    assert w.sim_page.frf_compare.isChecked() and w.sim_page.tabs.currentWidget() is w.sim_page.frf_tab
    assert "without m2" in w.sim_page.frf_plot.mag.titleLabel.text
    assert len(w.sim_page.frf_plot.mag_curves) == 3  # x1, x2 and x1 without the absorber
    assert "Den Hartog" in w.sim_page.params.preset_note.text()

    # The building: ground motion, five masses.
    w.sim_page.params.preset.activated.emit(names.index("TMD on a 4-story building"))
    assert w.sim_page.sim.system.n == 5 and w.sim_page.force.settings.base
    assert w.sim_page.force_panel.target.isHidden()  # no mass to pick for ground motion
    w.sim_page.force_panel.button.click()
    w.sim_page._sim_target = 0.5
    w.sim_page._tick()
    assert w.sim_page.sim.t > 0.1

    # Back to the plain chain: no comparison.
    w.sim_page.params.preset.activated.emit(names.index("Uniform chain (4 masses)"))
    assert (
        w.sim_page.sim.system.n == 4 and not w.sim_page.force.settings.base and not w.sim_page.frf_compare.isChecked()
    )
    assert len(w.sim_page.frf_plot.mag_curves) == 4


def test_frequency_response_with_friction(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    plot = w.sim_page.frf_plot
    w.sim_page.params.rows[0][4].setValue(0.5)
    w.sim_page.params._copy_first_row()
    assert not plot.friction_curves  # the Modal analysis tab is in front: not worked out yet
    w.sim_page.tabs.setCurrentWidget(w.sim_page.frf_tab)
    assert len(plot.friction_curves) == 2 * w.sim_page.sim.system.n and w.sim_page.frf_friction_note.isVisible()
    assert "friction at 10 N" in plot.mag.titleLabel.text
    w.sim_page.force_panel.amplitude.setValue(2.0)
    assert "friction at 2 N" in plot.mag.titleLabel.text and len(plot.friction_curves) == 2 * w.sim_page.sim.system.n
    drawn = list(plot.friction_curves)
    w.sim_page.tabs.setCurrentIndex(0)
    w.sim_page.tabs.setCurrentWidget(w.sim_page.frf_tab)
    assert plot.friction_curves == drawn  # nothing changed while hidden: kept, not worked out again
    w.sim_page.tabs.setCurrentIndex(0)
    w.sim_page.force_panel.amplitude.setValue(3.0)
    assert plot.friction_curves == drawn  # changed while hidden: drawn when shown
    w.sim_page.tabs.setCurrentWidget(w.sim_page.frf_tab)
    assert plot.friction_curves != drawn and len(plot.friction_curves) == 2 * w.sim_page.sim.system.n
    w.sim_page.force_panel.input.setCurrentIndex(1)  # ground motion
    w.sim_page.force_panel.base_amplitude.setValue(5.0)
    assert "friction at 5 mm" in plot.mag.titleLabel.text
    w.sim_page.params._reset_defaults()
    assert not plot.friction_curves and "friction" not in plot.mag.titleLabel.text
    assert not w.sim_page.frf_friction_note.isVisible()
    w.close()


def test_simulation_page_steps_friction_beside_the_frame(app):
    """With friction the steps run in Rust on a worker thread: a frame starts them as it ends (so they run
    while it paints) and the next records them. A parameter edit records the steps in flight first, under
    the parameters they ran with; a reset drops them."""

    from vib_tutorial.core import native
    from vib_tutorial.core.forcing import ForceController
    from vib_tutorial.core.simulator import Simulator
    from vib_tutorial.gui.main_window import MainWindow

    if native.module is None:
        pytest.skip("Rust kernels not loaded")
    w = MainWindow()
    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page.params.rows[0][4].setValue(0.3)
    w.sim_page.params._copy_first_row()
    system = w.sim_page.sim.system
    w.sim_page.force_panel.button.click()
    w.sim_page.running = True
    w.sim_page._sim_target = 0.1
    w.sim_page._tick()
    assert w.sim_page._started is not None and w.sim_page.history.size == 0
    t = w.sim_page.sim.t
    while not w.sim_page.sim.ready:
        time.sleep(1e-3)
    w.sim_page.running = False
    w.sim_page._tick()  # records them, and starts no more
    w.sim_page.running = True
    assert w.sim_page._started is None and w.sim_page.history.size == round(t / w.sim_page.sim.step_size())

    ref = Simulator(system, ForceController(w.sim_page.force.settings))
    ref.force.switch_on()
    want = ref.advance(t)
    np.testing.assert_allclose(w.sim_page.history.window(1.0)[1], want[1], rtol=0, atol=1e-12)

    w.sim_page._sim_target = t + 0.05
    w.sim_page._tick()
    assert w.sim_page._started is not None
    w.sim_page.params.rows[0][1].setValue(2.0)  # a heavier first mass: the steps before it are recorded first
    assert w.sim_page._started is None and w.sim_page.history.size > round(t / w.sim_page.sim.step_size())
    w.sim_page._sim_target = w.sim_page.sim.t + 0.05
    w.sim_page._tick()
    w.sim_page._reset()
    assert w.sim_page._started is None and w.sim_page.history.size == 0 and w.sim_page.sim.t == 0.0
    w.close()


def test_history_keeps_every_stride_th_step_of_a_fast_chain(app):
    """A stiff chain's steps are short: the history keeps STORE_PER_PERIOD samples to its fastest period,
    evenly across advances, so it spans the plot window; the energy balance still closes on them."""
    import numpy as np

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import STORE_PER_PERIOD

    w = MainWindow()
    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page.coords_combo.setCurrentIndex(2)  # energy
    w.sim_page._on_system_changed(ChainSystem([0.01] * 4, [3.6e5] * 4, [0.1] * 4, [0.5] * 4))
    w.sim_page.force.settings.freq_hz, w.sim_page.force.settings.amplitude = 1000.0, 50.0
    w.sim_page.force_panel.button.click()
    h, stride = w.sim_page.sim.step_size(), w.sim_page._store_stride()
    assert stride > 1 and 1.0 / (stride * h * w.sim_page.sim.fastest_hz()) >= STORE_PER_PERIOD
    assert w.sim_page.history.capacity * stride * h > 9.0  # most of the 10 s window, not 2.3 s
    for steps in (7, 1, 3000, 2):  # advances shorter and longer than the stride
        w.sim_page._sim_target = w.sim_page.sim.t + (steps + 0.4) * h
        w.sim_page._start()
        w.sim_page._collect()
    t = w.sim_page.history.t[: w.sim_page.history.size]
    np.testing.assert_allclose(np.diff(t), stride * h, rtol=1e-9)
    assert t[-1] <= w.sim_page.sim.t < t[-1] + stride * h
    w.sim_page.running = False
    w.sim_page._tick()  # draws them
    _T, _V, stored, added, work, dissipated, rubbed = _energy_rows(w)
    assert rubbed[-1] > 0
    np.testing.assert_allclose(added + work, stored + dissipated + rubbed, rtol=0, atol=1e-12 * work.max())
    w.close()


def test_simulation_page_keeps_to_its_compute_budget(app, monkeypatch):
    """A frame takes no more simulator steps than FRAME_BUDGET allows at the cost of a step seen so far,
    so a slow simulation (friction on a stiff chain) falls behind real time instead of stalling the
    frames. A new system is measured afresh, with PROBE_STEPS; a dearer step counts at once."""

    from vib_tutorial.core.stepping import FRAME_BUDGET
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.simulation_page import PROBE_STEPS

    w = MainWindow()
    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page.running = True

    def tick():
        w.sim_page._last_wall = w.sim_page._clock.elapsed() / 1000.0 - 0.1
        w.sim_page._sim_target = w.sim_page.sim.t + 10.0  # far behind: only the caps hold it
        before = w.sim_page.sim.t
        w.sim_page._tick()
        return round((w.sim_page.sim.t - before) / w.sim_page.sim.step_size())

    w.sim_page._on_system_changed(w.sim_page.sim.system)
    assert w.sim_page.budget.cost == 0.0
    assert tick() <= PROBE_STEPS
    assert w.sim_page.budget.cost > 0.0

    collect = w.sim_page.sim.collect

    def slow():  # 1 ms per step
        out = collect()
        time.sleep(1e-3 * out[0].size)
        return out

    monkeypatch.setattr(w.sim_page.sim, "collect", slow)
    tick()
    assert w.sim_page.budget.cost >= 1e-3  # dearer: taken at once
    assert tick() <= FRAME_BUDGET / 1e-3 + 1
    slow_cost = w.sim_page.budget.cost  # ≥ 1 ms: more where sleeps overshoot (macOS runners)
    monkeypatch.setattr(w.sim_page.sim, "collect", collect)
    tick()
    assert 0.0 < w.sim_page.budget.cost < slow_cost  # cheaper: gradually
    w.close()


def test_complex_modes_page(app):
    """The complex modes page follows the chain, loads its trial chains into the Simulation page, makes the damping
    proportional, and draws every tab for every mode, an overdamped one included, through a theme switch."""
    from vib_tutorial.gui.complex_modes import TRIALS
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.complex_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert w.pages.tabText(w.pages.currentIndex()) == "Complex modes"
    assert "proportional" in p.coupling.text() and not p.make_proportional.isEnabled()
    assert p.table.rowCount() == 4 and "Every mode is real" in p.readout.text()
    assert "stays there" in p.decay_note.text() and "the same" in p.frf_note.text()

    names = [t.name for t in TRIALS]
    p.trials.combo.setCurrentIndex(1 + names.index("One damper, at the base"))
    app.processEvents()
    assert p.trials.combo.currentIndex() == 1 + names.index("One damper, at the base") and p.trials.note.isVisible()
    assert list(w.sim_page.sim.system.damping) == [20.0, 0, 0, 0]
    assert "not proportional" in p.coupling.text() and "mode 3, MPC 0.20" in p.readout.text()
    p.mode.setCurrentIndex(1)
    assert p.table.selectedItems()[0].row() == 1 and "45 %</b> of it reaches mode 1" in p.decay_note.text()
    p.table.selectRow(2)
    assert p.mode.currentIndex() == 2 and "MPC 0.200" in p.argand.getPlotItem().titleLabel.text
    for tab in (p.frf_tab, p.decay_tab, p.scatter_tab):
        p.tabs.setCurrentWidget(tab)
        app.processEvents()
    p.frf_in.setCurrentIndex(0)
    assert "%</b> of the exact FRF's peak" in p.frf_note.text()

    p.make_proportional.click()
    app.processEvents()
    assert w.sim_page.sim.system.damping == pytest.approx(
        w.sim_page.sim.system.damping[0] / 400.0 * w.sim_page.sim.system.stiffness
    )
    assert "proportional" in p.coupling.text() and not p.make_proportional.isEnabled()

    p.load_trial(names.index("A very strong damper"))
    app.processEvents()
    assert "Overdamped (no oscillating pole): mode 4." in p.readout.text()
    assert p.table.item(3, 1).text() == "overdamped"
    p.mode.setCurrentIndex(3)
    assert "real roots" in p.mode_info.text()
    p.trials.combo.setCurrentIndex(1 + names.index("Tuned mass damper"))
    app.processEvents()
    assert p.dof.value() == 5 and p.mode.count() == 5 and p.table.rowCount() == 5
    p.dof.setValue(2)
    app.processEvents()
    assert w.sim_page.sim.system.n == 2 and p.table.rowCount() == 2 and p.frf_in.count() == 2
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


def test_complex_modes_identification(app):
    """The complex modes page's Identification tab fits the FRF with real and complex modes, worked out only while
    it shows."""
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    p = w.complex_page
    w.pages.setCurrentWidget(p)
    pick_trial(p, "One damper, at the base")
    app.processEvents()
    assert p.ident_result is None  # not worked out while hidden
    p.tabs.setCurrentWidget(p.ident_tab)
    app.processEvents()
    assert p.ident_table.rowCount() == 4 and p.ident_table.item(2, 2).text() == "0.506"
    assert "<b>29 %</b> (real modes)" in p.ident_note.text()
    p.ident_noise.setValue(0.0)
    assert "<b>0 %</b> (complex modes)" in p.ident_note.text()
    p.ident_in.setCurrentIndex(3)
    p.ident_out.setCurrentIndex(0)
    assert p.ident_result.H.shape == (2000, 4)
    p.make_proportional.click()
    app.processEvents()
    assert "<b>0 %</b> (real modes)" in p.ident_note.text()
    w.set_theme("Dark")
    w.set_theme("Light")
    w.close()


def test_single_undamped_mass_draws_its_frf(app):
    """One mass and no damper (from a chain of several): the FRF must not be asked for at its natural frequency,
    where it is infinite, nor drawn with the previous chain's modes."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.sim_page.loop.enabled = False
    system = ChainSystem.uniform(1)
    system.damping[0] = 0.0
    w.sim_page.params.set_system(system)
    w.sim_page.tabs.setCurrentWidget(w.sim_page.frf_tab)
    app.processEvents()
    assert len(w.sim_page.modal.modes) == 1
    w.close()


def test_the_simulation_page_hidden_draws_a_chain_sent_from_elsewhere_when_it_shows(main_window, monkeypatch):
    """A trial on another page sends its chain through the Simulation page: hidden, it takes the chain (its
    modes, its size) but draws its FRF, chain and mode table only when it next shows, once (#409 P-11)."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.gui import plots

    drawn: list[int] = []
    set_view = plots.FrfPlot.set_view

    def counted(self, view):
        drawn.append(sum(c.style == "solid" for c in view.curves))  # a curve per mass
        return set_view(self, view)

    monkeypatch.setattr(plots.FrfPlot, "set_view", counted)
    w = main_window
    sim = w.sim_page
    w.pages.setCurrentWidget(w.frf_page)
    QtWidgets.QApplication.processEvents()
    sim.params.set_system(ChainSystem.uniform(6))
    assert sim.sim.system.n == 6 and len(sim.entries) == 6  # the state follows at once
    assert drawn == [] and sim.table.rowCount() != 6  # the views wait
    w.pages.setCurrentWidget(sim)
    QtWidgets.QApplication.processEvents()
    assert drawn == [6] and sim.table.rowCount() == 6
