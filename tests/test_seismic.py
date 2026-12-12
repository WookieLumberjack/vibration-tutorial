"""Seismic response spectrum: effective masses, the rules, CQC's correlation, and the records against the spectrum."""

import numpy as np
import pytest

from vib_tutorial.core.random_vibration import G
from vib_tutorial.core.seismic import (
    Design,
    Rule,
    accelerogram,
    building,
    combine,
    correlation,
    design_sa,
    modal,
)


def test_effective_masses_add_up_to_the_mass():
    m = modal(building(6), Design())
    assert m.effective_mass.sum() == pytest.approx(m.total_mass)
    assert np.sum(m.base_shear) == pytest.approx(np.sum(m.effective_mass * m.sa))


def test_spectrum_corners():
    d = Design()
    S, TB, TC, TD = d.corners
    plateau = 2.5 * 0.3 * G * S
    assert design_sa(d, np.array([0.0, TB, TC, 2 * TC, 2 * TD])) == pytest.approx(
        [0.3 * G * S, plateau, plateau, plateau / 2, plateau * TC * TD / (4 * TD * TD)]
    )


def test_rules_agree_for_one_mode_and_order():
    peaks = np.array([[3.0, -4.0, 1.0]])
    rho = correlation(np.array([1.0, 3.0, 9.0]), 0.05)
    assert combine(peaks, Rule.SRSS)[0] == pytest.approx(np.sqrt(26))
    assert combine(peaks, Rule.ABS)[0] == 8
    assert combine(peaks, Rule.NRL)[0] == pytest.approx(4 + np.sqrt(10))
    assert combine(peaks, Rule.CQC, rho)[0] == pytest.approx(np.sqrt(26), rel=0.01)
    assert combine(peaks, Rule.CQC, np.ones((3, 3)))[0] == pytest.approx(0.0)  # fully correlated, signs kept


def test_correlation_is_one_on_the_diagonal_and_symmetric_for_equal_damping():
    rho = correlation(np.array([1.0, 1.1, 2.0]), 0.05)
    assert np.diag(rho) == pytest.approx(1.0)
    assert rho == pytest.approx(rho.T)


def test_the_record_matches_the_spectrum():
    d = Design()
    g = accelerogram(d, 3)
    err = g.spectrum / design_sa(d, 1 / g.f) - 1
    assert np.median(np.abs(err)) < 0.05


def test_the_records_are_made_at_one_g_and_scaled():
    """The synthesis is linear in a_g: the records kept at 1 g, scaled, are the ones made at the PGA itself."""
    from vib_tutorial.core.seismic import records

    d = Design(0.37)
    for kept, made in zip(records(d, 3), (accelerogram(d, seed) for seed in (1, 2, 3))):
        assert np.allclose(kept.a, made.a, rtol=1e-10, atol=1e-12 * np.max(np.abs(made.a)))
        assert np.allclose(kept.spectrum, made.spectrum, rtol=1e-10)
