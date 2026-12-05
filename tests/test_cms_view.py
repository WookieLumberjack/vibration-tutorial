"""The Substructuring page's view model (`view_models/cms.py`): its panels against the core they draw from."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import ChainSystem, ModeComparison, frf, modal_analysis
from vib_tutorial.core.substructure import compare_modes, component_mode_synthesis, kept_ranges
from vib_tutorial.view_models import cms as v
from vib_tutorial.view_models.cms import CmsTrial, chain


def reduce(**fields) -> v.Cms:
    state = CmsTrial("", "", **fields)
    return v.reduce(state, modal_analysis(state.system()))


def test_the_state_is_the_uniform_eight_mass_chain_whole():
    state = CmsTrial("", "")
    assert state.system().same_as(ChainSystem.uniform(8)) and state.interfaces == () and state.method == v.CB
    floating = CmsTrial("", "", **chain(floating=True)).system()
    assert not floating.stiffness[:2].any() and floating.stiffness[2:].all()
    assert CmsTrial("", "", kept=(3, 1)).kept_in(3) == [3, 1, 1]


def test_the_cuts_and_modes_kept_are_fitted_to_the_chain():
    c = reduce(**chain(4), interfaces=(1, 5), kept=(9,))
    assert c.interfaces == (1,)  # m6 isn't in a 4-mass chain
    assert c.ranges == tuple(kept_ranges(c.system, [1], v.CB)) and c.kept == (1, 1)  # A has 1 interior, B 1
    rubin = reduce(**chain(floating=True), interfaces=(3,), kept=(0,), method="rubin")
    assert rubin.kept[1] >= 1  # the floating B keeps its rigid-body mode


def test_the_model_and_its_comparisons_are_the_cores():
    c = reduce(interfaces=(3,), kept=(2,))
    model = component_mode_synthesis(c.system, [3], [2, 2], v.CB)
    assert c.model is not None and c.model.fn_hz == pytest.approx(model.fn_hz)
    assert [k.fn_red for k in c.comparisons] == [k.fn_red for k in compare_modes(model, c.full)]
    assert len(c.components) == 6 and c.reason == ""  # A's 3 interior modes and B's 3


def test_no_model_says_why():
    c = reduce(**chain(floating=True), interfaces=(3,))  # A floats with its boundary held: K_ii is singular
    assert c.model is None and c.reason and v.summary(c).startswith('<span role="poor">')
    assert "K_ii" in c.reason and v.comparison_rows(c) == () and v.component_note(c) == ""
    assert v.basis_view(c) is None and v.shape_view(c, 0) is None and len(v.kept_rows(c)) == 2


def test_the_tables_color_their_errors():
    c = reduce(interfaces=(3,), kept=(0,))
    rows = v.comparison_rows(c)
    assert len(rows) == 8 and rows[4].cells[3].text == "not in model" and rows[4].cells[1].role == "grey"
    first = rows[0].cells
    assert first[0].role == "mode.0" and first[3].role == v.error_role(c.comparisons[0].error)
    assert first[5].tip.endswith("vs ζ true")
    assert v.error_role(0.0005) == "good" and v.error_role(0.01) == "fair" and v.error_role(-0.2) == "poor"
    components = v.component_rows(c)
    assert components[0].cells[0].text == "A1" and components[0].cells[0].role == "sub.0"
    assert all(r.cells[3].text == "no" and r.cells[3].role == "grey" for r in components)
    headers, tips = v.comparison_headers("rubin")
    assert headers[5] == "ζ Rubin" and "Rayleigh–Ritz" in tips[3]


def test_the_summary_names_the_reduction():
    assert "Guyan" in v.summary(reduce(kept=(0,)))
    assert "exact" in v.summary(reduce(interfaces=(3,), kept=(8,)))
    assert "one substructure" in v.summary(reduce())
    assert "6 modes" in v.summary(reduce(interfaces=(3,), kept=(8,), method="macneal"))
    rows = v.kept_rows(reduce(interfaces=(3,), kept=(2, 1)))
    assert [(r.value, r.hi) for r in rows] == [(2, 3), (1, 3)] and "Modes kept in B" in rows[1].label
    assert v.method_text("macneal").most == "All modes" and v.method_text(v.CB).fewest.startswith("Guyan")


def test_the_schematic_bands_each_substructure():
    view = v.schematic_view(reduce(interfaces=(2, 5)))
    assert [b.role for b in view.bands] == ["sub.0", "sub.1", "sub.2"] and view.boundary == (2, 5, 7)
    assert view.springs[:3] == ("sub.0",) * 3 and view.springs[3] == "sub.1"
    assert view.marks[2] == "x<sub>b</sub>" and view.marks[0] == "x<sub>i</sub>"  # 8 masses: too many for words
    small = v.schematic_view(reduce(**chain(4)))
    assert small.marks == ("interior",) * 3 + ("boundary",)
    assert v.schematic_view(reduce(**chain(floating=True), interfaces=(3,))).marks == ()  # no model


def test_the_shape_is_the_chains_and_a_component_draws_over_the_mode_it_becomes():
    c = reduce(interfaces=(3,))
    view = v.shape_view(c, 0)
    assert view is not None and view.interfaces == (4.0,) and len(view.curves) == 2
    true, red = view.curves
    assert true.y[0] == red.y[0] == 0 and np.abs(true.y).max() == pytest.approx(1)
    b1 = next(i for i, k in enumerate(c.components) if k.substructure == "B")
    over = v.shape_view(c, c.components[b1].closest - 1, b1)
    assert over is not None and over.curves[-1].role == "sub.1" and "B1 alone" in over.curves[-1].name
    other = 0 if c.components[b1].closest != 1 else 1
    assert len(v.shape_view(c, other, b1).curves) == 2  # not the mode it becomes: not drawn


def test_a_rigid_body_modes_title_has_no_error():
    shape = np.ones(3)
    c = reduce(**chain(3))
    rigid = v.Cms(
        c.system, c.full, v.CB, (), c.ranges, c.kept, None, (ModeComparison(1, 0.0, 0.0, 1.0, shape, shape),), (), ""
    )
    view = v.shape_view(rigid, 0)
    assert view is not None and "error —" in view.title  # error is None for f_true = 0


def test_the_frf_is_the_chains_at_the_tip_and_interfaces():
    c = reduce(interfaces=(3,))
    view = v.frf_view(c)
    np.testing.assert_allclose(view.curves[0].y, np.abs(frf(c.system, view.freqs, 7)[:, 7]))
    assert [k.name for k in view.curves] == ["x8 (tip) true", "x8 CB", "x4 (interface) true", "x4 CB"]
    assert view.span[0] < min(view.lines) and max(view.lines) < view.span[1]


def test_the_basis_is_every_column_of_t():
    c = reduce(interfaces=(3,), kept=(1,))
    view = v.basis_view(c)
    assert view is not None and len(view.columns) == c.model.n_red == 4
    constraint = view.columns[-1]
    assert constraint.role == "strong" and constraint.y[-1] == pytest.approx(1) and constraint.y[0] == 0
    assert view.columns[0].role == "sub.0" and "clamped mode" in view.columns[0].title


def test_the_methods_tab_reduces_all_three_and_sweeps_each():
    m = v.methods(reduce(interfaces=(3,), kept=(1,)))
    assert [model is not None for model in m.current] == [True, True, True]
    rows = v.methods_rows(m)
    assert len(rows) == 8 and all("%" in rows[0].cells[col].text for col in (2, 3, 4))
    assert "MacNeal's boundary coordinates have no mass" in v.methods_header(m)
    view = v.convergence_view(m, 2)
    assert view is not None and len(view.curves) == 3 and "Mode 3" in view.title
    assert min(view.ticks) == 2 and view.curves[0].y.min() >= 100 * v.ERROR_FLOOR
    floating = v.methods(reduce(**chain(floating=True), interfaces=(3,), kept=(0,)))
    assert floating.current[0] is None and "Craig–Bampton" in v.methods_header(floating)
