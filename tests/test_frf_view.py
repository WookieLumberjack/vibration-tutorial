"""The FRF matrix page's view model (view_models/frf_matrix.py): its panels against H, without Qt."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import ChainSystem, modal_analysis
from vib_tutorial.view_models import frf_matrix as v
from vib_tutorial.view_models.frf_matrix import Expansion, FrfTrial, Quantity


def _data(system: ChainSystem | None = None, expansion: Expansion = Expansion.EXACT) -> v.FrfData:
    system = system or ChainSystem.uniform(4)
    return v.frf_data(system, modal_analysis(system), expansion)


def test_every_term_summed_is_the_full_solution_in_every_cell():
    data = _data()
    sel = v.selected(data, ())
    grid = v.grid_view(data, Quantity.REAL, sel, show_terms=True)
    np.testing.assert_allclose(grid.total, grid.full, rtol=1e-9, atol=1e-12)
    assert all(t is not None for t in grid.terms) and grid.terms[1][0] == "mode.1"
    assert "sum of the 4 of 4" in grid.title and '<span role="strong">' in grid.title


def test_the_selected_cell_and_its_header():
    data = _data()
    view = v.detail_view(data, Quantity.PHASE, 3, (3,), v.selected(data, ()))
    assert [p.quantity for p in view.panels] == [Quantity.MAGNITUDE, Quantity.PHASE]  # magnitude above
    assert len(view.panels[0].terms) == 4 and view.worst is None
    assert "none (equal to rounding error)" in view.header and "0% (exact)" in view.header
    assert "(4,4) entry only" in view.header and "3 antiresonances" in view.header

    first = v.selected(data, (2, 3, 4))  # mode 1 alone: the static compliance's error is the rest's share
    view = v.detail_view(data, Quantity.REAL, 0, (0,), first)
    shares = v.static_text(data, 0, (0,), first)
    assert view.worst is not None and "Shaded" in view.header and "-56.9%" in shares
    assert '<span role="grey">Mode 2 33.3%</span>' in shares

    row = v.detail_view(data, Quantity.MAGNITUDE, 0, (1, 2), v.selected(data, ()))
    assert [c.role for c in row.panels[0].terms] == ["mass.1", "mass.2"]
    assert "H<sub>12</sub> + H<sub>13</sub>" in row.header and "entries (1,2), (1,3)" in row.header


def test_non_proportional_damping_and_a_free_chain():
    s = FrfTrial("", "", damping=(15.0, 2.0, 2.0, 2.0)).system()
    for expansion, exact in ((Expansion.CLASSICAL, False), (Expansion.EXACT, True)):
        data = _data(s, expansion)
        header = v.detail_view(data, Quantity.MAGNITUDE, 0, (0,), v.selected(data, ())).header
        assert ("rounding error" in header) is exact
    free = ChainSystem(np.ones(3), np.array([0.0, 400.0, 400.0]), np.zeros(3))
    data = _data(free)
    assert data.static is None and "not available" in data.note
    assert "rigid body" in v.static_text(data, 0, (0,), v.selected(data, ()))


def test_antiresonances_counted_from_the_cell():
    assert [v.antiresonance_count(4, j, k) for j, k in ((0, 0), (1, 1), (0, 3), (3, 0), (1, 2))] == [3, 3, 0, 0, 2]


def test_worst_band_brackets_the_largest_difference():
    f = np.linspace(1.0, 10.0, 901)
    full = np.ones(f.size, dtype=complex)
    partial = full + np.exp(-(((f - 6.0) / 0.5) ** 2))  # difference peaks at 6 Hz, half-height at +/-0.42
    lo, hi, peak = v.worst_band(f, full, partial)
    assert peak == pytest.approx(6.0)
    assert lo == pytest.approx(6.0 - 0.5 * np.sqrt(np.log(2)), abs=0.02)
    assert hi == pytest.approx(6.0 + 0.5 * np.sqrt(np.log(2)), abs=0.02)
    assert v.worst_band(f, full, full.copy()) is None


def test_tinted_words_are_painted_in_their_roles_colors():
    from vib_tutorial.course.style import THEMES, paint, role
    from vib_tutorial.view_models.text import tint

    theme = next(iter(THEMES.values()))
    html = paint(f"a {tint('force', 'b', bold=True)} c", theme)
    assert html == f"a <span style='color:{role('force', theme)}'><b>b</b></span> c"


def test_the_antiresonances_tab():
    """H22: three antiresonances, the chain held at m2; each where the undamped sum crosses zero. H33: mode 2's
    node leaves its term out. Several forces: nothing to show."""
    s = ChainSystem.uniform(4)
    result = modal_analysis(s)
    data = v.frf_data(s, result, Expansion.EXACT)
    view = v.antiresonance_view(s, result, data, 1, (1,))
    assert view.single and view.zeros == pytest.approx((1.967, 4.502, 5.150), abs=0.001)
    for z in view.zeros:  # the undamped sum changes sign there
        i = int(np.searchsorted(view.freqs, z))
        assert view.total[i - 1] * view.total[i] < 0
    assert "With m2 held still" in view.note and "1.97, 4.50 and 5.15 Hz" in view.note
    assert view.note.count("the same sign") == 3 and '<span role="mode.0">mode 1 +0.184</span>' in view.header

    h33 = v.antiresonance_view(s, result, data, 2, (2,))
    assert [c.name for c in h33.terms] == ["Mode 1", "Mode 3", "Mode 4"] and "node at m3" in h33.note
    h14 = v.antiresonance_view(s, result, data, 0, (3,))
    assert h14.zeros == () and "no antiresonances" in h14.note and h14.note.count("opposite signs") == 3

    several = v.antiresonance_view(s, result, data, 0, (1, 2))
    assert not several.single and "single cell" in several.header


# ------------------------------------------------------------------ the Forces tab (view_models/frf_forces.py)


def _force_trial(name: str) -> FrfTrial:
    from vib_tutorial.course.frf_trials import TRIALS

    return next(t for t in TRIALS if t.name.startswith(name))


def test_the_plain_inverse_blows_the_force_up_and_the_corner_brings_it_back():
    import dataclasses

    from vib_tutorial.core import force_id as fid
    from vib_tutorial.view_models import frf_forces as ff

    t = _force_trial("Which force made it?")
    for text in ("0.1 s", "2 %", "9.31 decades", "1.3 million", "39.7 %"):
        assert text in t.note, text
    found = ff.identify(t, t.system())
    assert (found.force, found.sensor) == (3, 0) and round(found.decades, 2) == 9.31
    assert round(float(np.abs(found.estimate).max() / np.abs(found.truth).max()) / 1e6, 1) == 1.3
    view = ff.force_view(t, found)
    assert view.y_range is not None and not view.smooth and "clipped" in view.note
    assert view.title.startswith("The force on m4, from m1's displacement with 2 % noise")
    corner = dataclasses.replace(t, method=fid.Method.TIKHONOV, log_lam=float(np.log10(found.curve.corner)))
    assert round(100 * ff.identify(corner, t.system()).error, 1) == 39.7
    assert ff.picard_view(t, found).lam is None and "dashed" not in ff.picard_view(t, found).note


def test_measuring_where_the_force_is():
    from vib_tutorial.view_models import frf_forces as ff

    t = _force_trial("Measure where the force is")
    for text in ("0.025", "5.06 %", "3.06 decades"):
        assert text in t.note, text
    found = ff.identify(t, t.system())
    assert round(100 * found.error, 2) == 5.06 and round(found.decades, 2) == 3.06
    assert found.lam == pytest.approx(0.025)
    view = ff.force_view(t, found)
    assert view.y_range is None and view.smooth and "Tikhonov, α = 0.025" in view.note
    lc = ff.lcurve_view(found)
    assert lc.now.x.size == 1 and lc.corner.x.size == 1 and "α = 0.00621" in lc.note
    picard = ff.picard_view(t, found)
    assert picard.lam == pytest.approx(0.025) and picard.singular.x.size == 300


def test_truncated_svd_keeps_q_directions():
    import dataclasses

    from vib_tutorial.core import force_id as fid
    from vib_tutorial.view_models import frf_forces as ff

    t = dataclasses.replace(_force_trial("Measure where the force is"), method=fid.Method.TSVD, keep=30)
    found = ff.identify(t, t.system())
    assert found.lam == pytest.approx(float(found.problem.s[29]))
    np.testing.assert_allclose(found.estimate, fid.tsvd(found.problem, 30))
    assert "truncated SVD, q = 30" in ff.force_view(t, found).note
