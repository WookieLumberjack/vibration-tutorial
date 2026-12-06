"""The Simulation & modal analysis page's view model (`view_models/simulation.py`) and the page built on it: the
modes, the table and its note, the FRF, the strip chart's curves and rows, the energy bars and the state's round trip;
then on the page, Things to try after the controls and the bound controls put back by Defaults."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import ChainSystem, ForceKind, ForceSettings, modal_analysis, modal_coordinate_map
from vib_tutorial.core.presets import without_absorber
from vib_tutorial.course import sim_trials, style
from vib_tutorial.view_models import simulation as v


def test_every_theme_has_the_mode_colors_the_roles_name():
    for theme in style.THEMES.values():
        assert len(theme.mode) == v.MODE_COLORS, theme.name
        assert style.role(v.mode_role(9), theme) == theme.mode[1]


def test_the_table_on_the_default_chain():
    """The page as it opens: four modes at 1.105, 3.183, 4.877 and 5.982 Hz, proportionally damped."""
    system = ChainSystem.uniform(4)
    result = modal_analysis(system)
    t = v.table_view(result, v.Method.CLASSICAL)
    assert [row[1] for row in t.rows] == ["1.105", "3.183", "4.877", "5.982"]
    assert [row[2] for row in t.rows] == [row[3] for row in t.rows]  # ζ modal = ζ exact
    assert t.hidden == (v.FRICTION_COLUMN,) and t.colors == ("mode.0", "mode.1", "mode.2", "mode.3")
    assert "<b>proportional</b>" in v.modal_note(system, result, v.Method.CLASSICAL)
    s = v.table_view(result, v.Method.STATE_SPACE)
    assert len(s.rows) == 8 and s.headers == v.STATE_SPACE_HEADERS and "λ1*" in s.rows[1][0]
    entries = v.mode_entries(result, v.Method.STATE_SPACE)
    assert [e.color for e in entries][:4] == ["mode.0", "mode.0", "mode.1", "mode.1"]  # a pair shares one


def test_one_strong_damper_is_non_proportional():
    system = v.chain(v.SimTrial("", "", damping=((0, 15.0),)))
    result = modal_analysis(system)
    note = v.modal_note(system, result, v.Method.CLASSICAL)
    assert "<b>non-proportional</b>" in note and "coupling index" in note
    assert "complex" in v.modal_note(system, result, v.Method.STATE_SPACE)


def test_the_frf_with_and_without_the_absorber():
    system, force = v.setup(v.SimTrial("", "", preset="Vibration absorber"))
    result = modal_analysis(system)
    view = v.frf_view(system, result, force.target, reference=without_absorber(system))
    assert [c.style for c in view.curves] == ["solid", "solid", "dash"] and view.friction is None
    assert "Force at m1" in view.title and "without m2" in view.title and len(view.mode_lines) == 2
    on_absorber = v.frf_view(system, result, 1, reference=without_absorber(system))
    assert len(on_absorber.curves) == 2, "the chain without its absorber has no force on the absorber"
    ground = v.frf_view(system, result, 0, base=True)
    assert ground.label.startswith("|X / X<sub>g</sub>|") and ground.title.startswith("Ground motion")


def test_friction_adds_the_describing_function():
    system = v.chain(v.SimTrial("", "", friction=0.5))
    view = v.frf_view(system, modal_analysis(system), 3, friction_amplitude=10.0)
    assert view.friction is not None and "friction at 10 N" in view.title
    f, curves = v.friction_view(view.friction)
    assert len(curves) == 4 and f.size >= v.FRICTION_POINTS and all(c.style == "dashdot" for c in curves)


def test_the_strip_charts_curves_and_rows():
    system = ChainSystem.uniform(4)
    result = modal_analysis(system)
    entries = v.mode_entries(result, v.Method.CLASSICAL)
    assert v.plot_curves("Physical", 0, 4, entries).curves == ()
    assert [name for name, _ in v.plot_curves("Modal", 0, 4, entries).curves] == [f"Mode {r}" for r in range(1, 5)]
    forces = v.plot_curves("Element forces", 2, 4, entries)
    assert forces.title == "Tension: spring + damper" and forces.curves[0] == ("k1 + c1", "mass.0")
    assert v.plot_curves("Energy", 0, 4, entries).curves == v.ENERGY_CURVES

    rng = np.random.default_rng(1)
    n, samples = 4, 30
    x, vel = rng.normal(size=(samples, n)), rng.normal(size=(samples, n))
    f, e, s_el, g = rng.normal(size=samples), rng.normal(size=(samples, 6)), rng.normal(size=(samples, 8)), 0 * x[:, :2]
    modal_map = modal_coordinate_map(system, result)
    modal = v.plot_rows("Modal", 0, modal_map, x, vel, f, e, s_el, g)(slice(None))
    shapes = np.array([m.shape for m in result.modes]).T  # x = Σ φ_r q_r, each φ scaled to 1 at its largest
    assert np.allclose(modal[:, :n] @ shapes.T, x) and np.allclose(modal[:, n], f)
    energy = v.plot_rows("Energy", 0, modal_map, x, vel, f, e, s_el, g)(slice(None))
    assert np.allclose(energy[:, 2], e[:, 0] + e[:, 1])
    total = v.plot_rows("Element forces", 2, modal_map, x, vel, f, e, s_el, g)(np.arange(5))
    assert np.allclose(total[:, :n], s_el[:5, :n] + s_el[:5, n:])


def test_the_energy_bars():
    system = ChainSystem.uniform(4)
    x, vel = np.array([0.01, 0.0, 0.0, 0.0]), np.zeros(4)
    state = v.energy_state(system, modal_analysis(system), x, vel, 0.0, 0.0, (0.04, 0.0, 0.0, 0.0))
    assert state.potential == pytest.approx(0.5 * 800.0 * 0.01**2) and state.kinetic == 0.0
    assert state.modal.sum() == pytest.approx(state.stored) and not state.relative


def test_the_store_stride_and_the_clock():
    harmonic = ForceSettings()
    assert v.store_stride(1e-4, 0.0, harmonic) == 10  # STORE_DT
    assert v.store_stride(1e-4, 100.0, harmonic) == 6  # 16 samples a period of 100 Hz
    assert v.store_stride(1e-4, 0.0, ForceSettings(kind=ForceKind.PULSE, pulse_duration=0.005)) == 5
    assert v.clock_text(2.0, 1e-3) == "   2.000 s   (step 1 ms)"
    assert v.clock_text(2.0, 1e-3, 1.25).startswith("   1.250 s   (looking back")


@pytest.mark.parametrize("trial", [t for t in sim_trials.TRIALS if not t.preset], ids=lambda t: t.name)
def test_a_trials_chain_and_force_come_back_from_the_state(trial):
    system, force = v.setup(trial)
    state = v.state_of(system, force, v.SimTrial("", ""))
    again, force_again = v.setup(state)
    for a, b in ((system.masses, again.masses), (system.stiffness, again.stiffness), (system.damping, again.damping)):
        assert np.array_equal(a, b)
    assert force_again == force


# ------------------------------------------------------------------ on the page


@pytest.fixture
def page(main_window):
    return main_window.sim_page


def test_things_to_try_comes_after_the_controls(page):
    left = page.trials.parentWidget()
    order = [left.layout().itemAt(i).widget() for i in range(left.layout().count() - 1)]
    assert order == [page.params, page.force_panel, page.controls, page.trials]


def test_defaults_put_the_bound_controls_back(page, main_window):
    opening = page.practice_state()
    page.apply_trial(next(t for t in sim_trials.TRIALS if t.name.startswith("Non-proportional")))
    shown = page.practice_state()
    assert (shown.coords, shown.by_mode, shown.speed) == ("Modal", True, 0.25)
    main_window.restore_defaults()
    assert page.practice_state() == opening


def test_the_damping_tab_lands_a_point_for_each_value_and_comes_back_with_defaults(page, main_window):
    """Each value the picked damper takes while the tab shows lands a point (a value typed digit by digit, once);
    a trial sets the tab up, and Defaults puts it back."""
    opening = page.practice_state()
    assert not opening.damping_tab
    page.tabs.setCurrentWidget(page.damping)
    box = page.params.rows[0][3]  # c1
    for c in (5.0, 50.0):
        box.setValue(c)
        page._damping_work.wait()
    box.setValue(2.0)
    box.setValue(20.0)  # straight after: typed, so it replaces 2
    page._damping_work.wait()
    assert [p.c for p in page.damper_record.points] == [5.0, 50.0, 20.0]
    view = page.damping.view
    assert view is not None and not view.empty and view.marker == 20.0
    page.params.rows[1][2].setValue(500.0)  # k2: another chain, the points now hollow
    page._damping_work.wait()
    assert page.damping.view.modes[0].earlier[0].size == 3
    page.damping.clear.click()
    page._damping_work.wait()
    assert page.damper_record.points == ()

    stiff = next(t for t in sim_trials.TRIALS if t.name.startswith("A stiff damper"))
    page.apply_trial(stiff)
    shown = page.practice_state()
    assert (shown.damping_tab, shown.swept, shown.curves) == (True, 2, True)
    assert page.tabs.currentWidget() is page.damping and [p.c for p in page.damper_record.points] == [1000.0]
    assert "4.98 Hz" in page.damping.note.text()
    main_window.restore_defaults()
    back = page.practice_state()
    assert (back.damping_tab, back.swept, back.curves) == (False, 0, False)
