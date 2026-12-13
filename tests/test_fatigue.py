"""The Fatigue page's model (core/fatigue.py): rainflow, the moments and the spectral damage estimates."""

import math

import numpy as np
import pytest

from vib_tutorial.core.fatigue import (
    Curve,
    Stress,
    dirlik_pdf_of,
    dirlik_rate,
    miner,
    narrow_band_rate,
    rainflow,
    rates_of,
    rayleigh_pdf_of,
    synthesize,
)


def rates(stress: Stress):
    return rates_of(stress.moments())


def test_rainflow_on_the_astm_example():
    # ASTM E1049-85 fig. 6: −2, 1, −3, 5, −1, 3, −4, 4, −2
    ranges, counts = rainflow(np.array([-2, 1, -3, 5, -1, 3, -4, 4, -2], dtype=float))
    got = sorted(zip(ranges, counts))
    want = sorted([(3, 0.5), (4, 0.5), (4, 1.0), (8, 0.5), (9, 0.5), (8, 0.5), (6, 0.5)])
    assert got == want


def test_a_sine_is_one_cycle_a_period():
    t = np.linspace(0, 10, 10001)
    ranges, counts = rainflow(3 * np.sin(2 * np.pi * t))
    assert counts[ranges > 5.99].sum() == pytest.approx(10, abs=0.5) and np.max(ranges) == pytest.approx(6, abs=1e-3)
    c = Curve()
    assert miner(ranges, counts, c) * c.cycles(np.array([6.0]))[0] == pytest.approx(10, abs=0.5)


def test_moments_and_record_agree():
    s = Stress(sigma2=10.0)
    r = rates(s)
    assert r.sigma == pytest.approx(math.sqrt(20**2 + 10**2), rel=1e-3)
    _t, x = synthesize(s, 600.0, 3)
    assert np.std(x) == pytest.approx(r.sigma, rel=0.01)
    ups = np.count_nonzero((x[:-1] < 0) & (x[1:] >= 0)) / 600.0
    assert ups == pytest.approx(r.nu0, rel=0.03)
    d = np.diff(x)
    assert np.count_nonzero((d[:-1] > 0) & (d[1:] <= 0)) / 600.0 == pytest.approx(r.nup, rel=0.03)


@pytest.mark.parametrize("stress", [Stress(), Stress(sigma2=10.0), Stress(zeta1=0.3)])
def test_the_range_densities_integrate_to_the_damage(stress):
    c = Curve(b=4.0)
    r = rates(stress)
    S = np.linspace(0, 20 * r.sigma, 200001)
    for pdf in (rayleigh_pdf_of(r.sigma, S), dirlik_pdf_of(r, S)):
        assert np.trapezoid(pdf, S) == pytest.approx(1.0, abs=1e-6)
    assert dirlik_rate(r, c) == pytest.approx(r.nup * np.trapezoid(S**c.b * dirlik_pdf_of(r, S), S) / c.K, rel=1e-6)
    assert narrow_band_rate(r, c) == pytest.approx(
        r.nu0 * np.trapezoid(S**c.b * rayleigh_pdf_of(r.sigma, S), S) / c.K, rel=1e-6
    )


def test_a_long_record_s_count_is_near_the_estimates():
    """A narrow band: all three agree; two peaks: the narrow band high, Dirlik near the count."""
    c = Curve()
    for stress, high in ((Stress(), 1.03), (Stress(sigma2=10.0), 1.7)):
        r = rates(stress)
        _, x = synthesize(stress, 600.0)
        counted = miner(*rainflow(x), c) / 600.0
        assert dirlik_rate(r, c) == pytest.approx(counted, rel=0.1)
        assert counted < narrow_band_rate(r, c) < high * counted
