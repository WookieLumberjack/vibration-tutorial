"""The numbers `theory/seismic.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_seismic_trials():
    from vib_tutorial.core.seismic import (
        GROUNDS,
        Design,
        Rule,
        building,
        combine,
        correlation,
        modal,
        suite,
        with_tank,
    )

    d = Design()
    five = building(5)
    m = modal(five, d)
    rho = correlation(m.f, d.zeta)
    assert m.T[0] == pytest.approx(0.99, abs=0.005)
    assert (m.mass_share[0], m.mass_share[:2].sum()) == pytest.approx(
        (quoted("seismic", "88.0 %") / 100, 0.97), abs=0.005
    )
    assert m.sa[0] / 9.81 == pytest.approx(0.52, abs=0.005)
    shear = {r: float(combine(m.shear, r, rho)[0]) for r in Rule}
    assert (shear[Rule.CQC], shear[Rule.SRSS], shear[Rule.ABS]) == pytest.approx((230e3, 229e3, 277e3), abs=500)
    records = suite(five, d).base_shear
    assert records == pytest.approx(235e3, abs=1e3)
    assert shear[Rule.ABS] / records - 1 == pytest.approx(0.18, abs=0.005)
    assert rho[0, 1] == pytest.approx(0.007, abs=5e-4)
    tank = with_tank(five, 0.01)
    mt = modal(tank, d)
    rt = correlation(mt.f, d.zeta)
    assert (mt.f[0], mt.f[1], rt[0, 1]) == pytest.approx((0.96, 1.06, 0.50), abs=0.005)
    vt = suite(tank, d).base_shear
    assert float(combine(mt.shear, Rule.SRSS, rt)[0]) / vt - 1 == pytest.approx(-0.21, abs=0.01)
    assert abs(float(combine(mt.shear, Rule.CQC, rt)[0]) / vt - 1) < 0.11
    swing = suite(tank, d).displacement[-1]
    assert float(combine(mt.displacement, Rule.SRSS, rt)[-1]) / swing - 1 == pytest.approx(0.54, abs=0.01)
    assert abs(float(combine(mt.displacement, Rule.CQC, rt)[-1]) / swing - 1) < 0.11
    soft = modal(five, Design(ground=GROUNDS[3]))
    assert soft.sa[0] / 9.81 == pytest.approx(0.82, abs=0.005)
    assert float(combine(soft.shear, Rule.CQC, correlation(soft.f, 0.05))[0]) == pytest.approx(357e3, abs=1e3)
    eight = modal(building(8), d)
    assert (eight.T[0], eight.mass_share[0]) == pytest.approx((1.52, 0.86), abs=0.005)
    assert eight.sa[0] / 9.81 == pytest.approx(0.34, abs=0.005)
    assert eight.sa[1:4] / 9.81 == pytest.approx(0.86, abs=0.005)
    total = combine(eight.shear, Rule.CQC, correlation(eight.f, 0.05))
    alone = abs(eight.shear[:, 0]) / total
    assert (alone[0], alone[-1]) == pytest.approx((0.96, 0.74), abs=0.005)
    assert Design(zeta=0.10).eta == pytest.approx(0.82, abs=0.005)


def test_seismic_worked_example():

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.seismic import Design, G, Rule, building, combine, correlation, design_sa, modal, suite

    d = Design()
    S, TB, TC, TD = d.corners
    assert (S, TB, TC) == (quoted("seismic", "1.15"), quoted("seismic", "0.2"), quoted("seismic", "0.6"))
    assert (TD, d.eta) == (2.0, 1.0)
    assert 100 * d.zeta == quoted("seismic", "5 %")
    assert d.pga_g == quoted("seismic", "0.3")
    plateau = quoted("seismic", "2.5") * d.eta * d.pga_g * S
    assert plateau == pytest.approx(quoted("seismic", "0.8625"), abs=1e-12)
    assert float(f"{2.5 * d.eta * S * d.pga_g:.3g}") == quoted("seismic", "0.862")  # the readout's, as it prints it
    assert float(design_sa(d, np.array([0.4]))[0]) / G == pytest.approx(plateau)  # on the plateau
    m = modal(building(5), d)
    w1 = 2 * math.sqrt(500) * math.sin(math.pi / 22)
    assert w1 == pytest.approx(6.36, abs=0.005) and 2 * math.pi / w1 == pytest.approx(m.T[0], rel=1e-9)
    assert m.T[0] == pytest.approx(quoted("seismic", "0.987"), abs=5e-4)
    assert 0.8625 * 0.6 / 0.987 == pytest.approx(quoted("seismic", "0.524"), abs=5e-4)
    assert m.sa[0] / 9.81 == pytest.approx(quoted("seismic", "0.524"), abs=5e-4)
    assert m.mass_share[0] == pytest.approx(quoted("seismic", "88.0 %") / 100, abs=5e-4)
    assert m.mass_share[0] * 50 == pytest.approx(quoted("seismic", "44.0"), abs=0.05)  # t, of the 50 t
    assert 44.0e3 * 0.524 * 9.81 == pytest.approx(226e3, abs=500)
    assert abs(m.base_shear[0]) == pytest.approx(226e3, abs=500)
    assert (m.T[1], m.mass_share[1], abs(m.base_shear[1])) == pytest.approx(
        (quoted("seismic", "0.338"), quoted("seismic", "8.7 %") / 100, 37e3), rel=0.01
    )
    rho = correlation(m.f, d.zeta)
    assert float(combine(m.shear, Rule.CQC, rho)[0]) == pytest.approx(230e3, abs=500)
    assert float(combine(m.shear, Rule.ABS, rho)[0]) == pytest.approx(277e3, abs=500)
    assert suite(building(5), d).base_shear == pytest.approx(235e3, abs=500)
    sd = m.sa[0] / (2 * math.pi * m.f[0]) ** 2
    assert (sd, m.gamma[0] * m.phi[-1, 0]) == pytest.approx((0.127, quoted("seismic", "1.25")), abs=5e-3)
    drift = combine(m.drift, Rule.CQC, rho)
    assert float(combine(m.displacement, Rule.CQC, rho)[-1]) == pytest.approx(0.159, abs=5e-4)
    assert drift[0] == pytest.approx(0.046, abs=5e-4)
    assert drift[0] / 3 == pytest.approx(quoted("seismic", "1.5 %") / 100, abs=5e-4)
    nu = quoted("seismic", "0.5")
    assert nu * drift[0] / 3 == pytest.approx(quoted("seismic", "0.77 %") / 100, abs=5e-5)
    # within the limit for partitions that don't feel it (0.010h), not for brittle (0.005h) or ductile (0.0075h) ones
    assert quoted("seismic", "0.005") < quoted("seismic", "0.0075") < nu * drift[0] / 3 < quoted("seismic", "0.010")
    assert 230 / 3 == pytest.approx(77, abs=0.5)
    # a soft story
    soft = ChainSystem(np.full(5, 1e4), np.array([1e6] + [5e6] * 4), np.zeros(5))
    ms = modal(soft, d)
    rs = correlation(ms.f, d.zeta)
    ds = combine(ms.drift, Rule.CQC, rs)
    top = float(combine(ms.displacement, Rule.CQC, rs)[-1])
    assert (ms.T[0], float(combine(ms.shear, Rule.CQC, rs)[0])) == pytest.approx((1.58, 159e3), rel=3e-3)
    assert (ds[0], top, ds[0] / top) == pytest.approx((0.159, 0.227, 0.70), abs=5e-3)
    # base isolation
    iso = ChainSystem(np.full(6, 1e4), np.array([3e5] + [5e6] * 5), np.zeros(6))
    di = Design(zeta=quoted("seismic", "15 %") / 100)
    mi = modal(iso, di)
    ri = correlation(mi.f, di.zeta)
    assert (mi.T[0], di.eta, mi.mass_share[0]) == pytest.approx(
        (quoted("seismic", "2.94"), quoted("seismic", "0.71"), 0.998), abs=5e-3
    )
    assert mi.T[0] > TD
    shear = combine(mi.shear, Rule.CQC, ri)
    drift_i = combine(mi.drift, Rule.CQC, ri)
    assert shear[1] == pytest.approx(42e3, abs=500) and max(drift_i[1:]) == pytest.approx(0.008, abs=5e-4)
    assert float(combine(mi.displacement, Rule.CQC, ri)[0]) == pytest.approx(0.166, abs=5e-4)
