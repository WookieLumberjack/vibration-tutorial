"""The Modal coupling page's view model (`view_models/coupling.py`): its panels against the core they draw from."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core import ChainSystem, frf, modal_analysis
from vib_tutorial.core.modal_coupling import compare_coupled, coupled_model, sweep
from vib_tutorial.view_models import coupling as v
from vib_tutorial.view_models.coupling import CouplingTrial, chain


def couple(**fields) -> v.Coupling:
    state = CouplingTrial("", "", **fields)
    return v.couple(state, modal_analysis(state.system()))


def test_the_state_is_the_uniform_chain_split_in_the_middle():
    state = CouplingTrial("", "")
    assert state.system().same_as(ChainSystem.uniform(4)) and state.split == 2
    for kind in ("uniform", "light", "eight", "absorber"):
        assert CouplingTrial("", "", **chain(kind)).system().n == (
            8 if kind == "eight" else 4 if kind != "absorber" else 2
        )


def test_the_split_and_modes_are_clipped_to_the_chain_and_one_mass_cant_be_split():
    c = couple(split=9, mode_a=5, mode_b=5)
    assert (c.split, c.mode_a, c.mode_b) == (3, 2, 0) and c.model is not None
    one = couple(masses=(1.0,), springs=(400.0,), dampers=(2.0,))
    assert one.model is None and "at least 2 masses" in one.reason and v.subsystem_rows(one) == ()
    assert "at least 2 masses" in v.summary(one) and v.veering_view(one, "frequency") == one.reason
    assert v.shapes_view(one) == () and v.frf_view(one, "interface") is None


def test_the_model_and_its_comparisons_are_the_cores():
    c = couple(**chain("light"))
    model = coupled_model(c.system, 2)
    assert c.model is not None and c.model.fn_hz == pytest.approx(model.fn_hz)
    assert [k.fn_full for k in c.comparisons] == pytest.approx(
        [k.fn_full for k in compare_coupled(model, modal_analysis(c.system))]
    )


def test_the_tables_mark_the_mass_each_oscillator_takes():
    for a_mass, column in (("tip", 5), ("effective", 3)):
        rows = v.subsystem_rows(couple(**chain("light"), a_mass=a_mass))
        a1 = next(r for r in rows if (r.sub, r.mode) == ("A", 0))
        assert [i for i, cell in enumerate(a1.cells) if cell.bold] == [0, column]
        assert a1.cells[0].text.endswith("◀") and a1.cells[0].role == "sub.0"
    rows = v.subsystem_rows(couple())
    assert [(r.sub, r.mode) for r in rows] == [("A", 0), ("A", 1), ("B", 0), ("B", 1)]
    assert all(r.cells[5].text == "—" for r in rows if r.sub == "B")  # B has no modal mass at the interface


def test_the_results_color_their_errors_and_say_when_they_bound_the_chain():
    c = couple(**chain("light"))
    rows = v.result_rows(c.comparisons)
    assert [r.cells[3].text for r in rows] == ["mode 1", "mode 2"]
    assert all(r.cells[6].role == "fair" for r in rows)  # 0.2 % and 0.3 % high
    assert "Rayleigh–Ritz model" in v.result_note(c) and "strongly coupled" in v.summary(c)
    wrong = couple(**chain("light"), a_mass="effective")
    assert "no longer a Rayleigh–Ritz" in v.result_note(wrong)
    assert "B's residual mass" in v.result_note(couple(**chain("light"), residual=False))
    assert v.error_role(0.0005) == "good" and v.error_role(-0.2) == "poor"


def test_the_veering_tab_is_the_sweep_and_its_gap_at_tuning_is_about_root_mu():
    c = couple(**chain("light"))
    assert c.model is not None
    view = v.veering_view(c, "frequency")
    assert isinstance(view, v.VeeringView)
    s = sweep(c.model, "frequency")
    chain_curves = [k for k in view.curves if k.role.startswith("mode.")]
    assert len(chain_curves) == 4 and np.allclose(chain_curves[0].y, s.full[:, 0])
    assert [k.width for k in chain_curves] == [3.0, 3.0, 1.5, 1.5]  # the two the model stands for, thick
    gap = v.gap_at_tuning(s.x, s.two_dof, float(s.f_a[0]))
    assert gap is not None and gap == pytest.approx(math.sqrt(c.model.mass_ratio), rel=0.1)
    assert "√μ" in view.note and view.y_range[0] < min(view.now) < max(view.now) < view.y_range[1]
    mass = v.veering_view(c, "mass")
    assert isinstance(mass, v.VeeringView) and mass.kind == "mass" and "fixed" in mass.title


def test_the_shapes_are_the_chains_and_the_models_signed_alike():
    c = couple(**chain("eight"), split=6, mode_a=1)
    panels = v.shapes_view(c)
    assert len(panels) == 2
    for panel in panels:
        assert panel.chain[0] == panel.model[0] == 0  # the ground
        assert np.abs(panel.chain).max() == pytest.approx(1) and panel.chain @ panel.model > 0
        assert panel.split_at == 6.5 and "MAC" in panel.title


def test_the_frf_is_the_chains_at_the_point_picked():
    c = couple(**chain("light"))
    for point, dof in (("interface", 1), ("free", 3)):
        view = v.frf_view(c, point)
        assert view is not None
        np.testing.assert_allclose(view.curves[0].y, np.abs(frf(c.system, view.freqs, dof)[:, dof]))
        assert f"m{dof + 1}" in view.title and len(view.lines) == 2
